"""Exploratory accounting and recovery of the paired cohort's gzip-labelled PDBs."""
import argparse
from collections import Counter
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from common import OUT, ROOT
from independent_modality_review import classify, structure_sequence
from probe_checkpoint import atomic_json


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def census(folder, sequences, paired):
    manifest = json.loads((folder / "manifest.json").read_text())
    available, failed = set(manifest["available"]), set(manifest["failed"])
    if (available & failed or available | failed != set(sequences) or not paired <= available
            or len(failed) != len(manifest["failed"])):
        raise ValueError("Unexpected membership in structure manifest")
    compressed = set()
    for pid in sorted(available):
        if not pid.isalnum():
            raise ValueError("Unexpected accession format")
        with (folder / (pid + ".pdb")).open("rb") as handle:
            if handle.read(2) == b"\x1f\x8b":
                compressed.add(pid)
    if compressed != available - paired:
        raise ValueError("Gzip membership and original exclusions differ")
    return sorted(compressed), dict(evaluation=len(sequences), downloaded=len(available),
                                    failed=len(failed), paired=len(paired), gzip=len(compressed))


def recover(folder, pids, sequences, scratch):
    from esm.sdk.api import ESMProtein
    proteins, info = {}, {}
    for pid in pids:
        name = pid + ".pdb"
        original, copy = folder / name, scratch / name
        row = info[pid] = {"input_sha256": digest(original)}
        try:
            ESMProtein.from_pdb(str(original))
            row["original_read"] = "parsed"
        except Exception as exc:
            row["original_read"] = type(exc).__name__
        try:
            copy.write_bytes(gzip.decompress(original.read_bytes()))
            protein = ESMProtein.from_pdb(str(copy))
            seq = protein.sequence
            if not seq or not (50 <= len(seq) <= 1022) or seq != structure_sequence(copy):
                raise ValueError("Invalid sequence or chain mismatch")
            row.update(length=len(seq), exact_evaluation_sequence=seq == sequences[pid],
                       decompressed_sha256=digest(copy))
            proteins[pid] = protein
        except Exception as exc:
            row["recovery_error"] = type(exc).__name__
    return proteins, info


@torch.no_grad()
def encode(protein, model, sae):
    from esm.sdk.api import ESMProtein
    from models.esm3_hooks import ESM3HookManager
    seq = model.encode(ESMProtein(sequence=protein.sequence))
    full = model.encode(protein)
    n = len(protein.sequence)
    if (not torch.equal(seq.sequence, full.sequence) or len(seq.sequence) != n + 2
            or full.structure is None or len(full.structure) != n + 2):
        raise ValueError("Token misalignment")
    track = full.structure[1:-1]
    if not torch.all((track >= 0) & (track < 4096)):
        raise ValueError("Missing or special structure tokens at residue positions")
    result = []
    for tokens in (seq, full):
        inputs = {"sequence_tokens": tokens.sequence.to(model.device)[None]}
        if tokens is full:
            inputs["structure_tokens"] = tokens.structure.to(model.device)[None]
        with ESM3HookManager(model, layers=[33], extract_attention=False) as hooks:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(**inputs)
            h = hooks.cache.residual_stream[33][0, 1:-1].cpu().half().float()
        if h.shape != (n, 1536) or not torch.isfinite(h).all():
            raise ValueError("Invalid residuals")
        z = sae.encode(h).double().mean(0).float().numpy()
        if not np.isfinite(z).all() or np.any(z < 0):
            raise ValueError("Invalid SAE means")
        result.append(z)
    return np.stack(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "structure_recovery")
    args = parser.parse_args()
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    report_path = dest / "summary.json"
    data = ROOT / "data/eval_expanded"
    folder = data / "structures"
    sequences = json.loads((data / "sequences.json").read_text())
    paired = OUT / "cross_modal_protein_means.npz"
    with np.load(paired) as f:
        ids, s, st = f["ids"].tolist(), f["s"], f["sst"]
    if len(set(ids)) != len(ids) or s.shape != st.shape or s.shape != (len(ids), 12288):
        raise ValueError("Invalid archived inputs")
    candidates, counts = census(folder, sequences, set(ids))
    with TemporaryDirectory() as temp:
        proteins, info = recover(folder, candidates, sequences, Path(temp))
    report = dict(complete=False, scope="Exploratory availability sensitivity, not primary data.",
                  counts=counts, extra_files=info, controls={}, script_sha256=digest(Path(__file__)),
                  original_reader=dict(Counter(r["original_read"] for r in info.values())),
                  recovered=len(proteins), exact_evaluation_sequences=sum(
                      r.get("exact_evaluation_sequence", False) for r in info.values()),
                  versions={name: version(name) for name in ("torch", "esm", "numpy", "scipy")})
    atomic_json(report_path, report)
    print(counts, report["original_reader"], "Recovered", len(proteins), flush=True)
    if not proteins:
        raise RuntimeError("No files could be recovered")
    from esm.sdk.api import ESMProtein
    from esm.utils.constants.esm3 import data_root
    from models.esm3_hooks import load_esm3
    from sae.model import build_sae
    torch.manual_seed(1204)
    torch.set_num_threads(3)
    weights = data_root("esm3") / "data/weights"
    checkpoint = ROOT / "models/sae_1.5M/esm3_residue_ef8_k64/best.pt"
    report["input_sha256"] = {p.name: digest(p) for p in [
        weights / "esm3_sm_open_v1.pth", weights / "esm3_structure_encoder_v0.pth",
        checkpoint, paired, data / "sequences.json", folder / "manifest.json",
        OUT / "cross_modal_complete.json", ROOT / "scripts/revision/independent_modality_review.py"]}
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sae = build_sae(state["sae_config"])
    sae.load_state_dict(state["model_state_dict"])
    sae.eval()
    model, _ = load_esm3(device="cuda")
    report["device"] = torch.cuda.get_device_name()
    for pid in sorted(ids)[:5]:
        path = folder / (pid + ".pdb")
        protein = ESMProtein.from_pdb(str(path))
        if structure_sequence(path) != protein.sequence:
            raise ValueError("Positive control chain mismatch")
        means = encode(protein, model, sae)
        row = report["controls"][pid] = {"length": len(protein.sequence), "input_sha256": digest(path)}
        for name, fresh, archive in zip(("s", "sst"), means, (s, st)):
            ref = archive[ids.index(pid)]
            r = float(np.corrcoef(fresh, ref)[0, 1])
            row[name] = dict(correlation=r, max_abs_error=float(abs(fresh - ref).max()))
        atomic_json(report_path, report)
        print("Control", pid, row["s"], row["sst"], flush=True)
    if not all(c[k]["correlation"] >= .999 for c in report["controls"].values() for k in ("s", "sst")):
        raise ValueError("Positive controls failed: no expansion")
    extra_ids, vectors = [], []
    for pid, protein in proteins.items():
        try:
            vector = encode(protein, model, sae)
        except ValueError as exc:
            info[pid]["inference_error"] = str(exc)
            continue
        vectors.append(vector)
        extra_ids.append(pid)
    means = np.stack(vectors)
    saved = dest / "additional_means.npz"
    np.savez_compressed(saved, ids=np.array(extra_ids), s=means[:, 0], sst=means[:, 1])
    report.update(encoded=len(extra_ids), additional_sha256=digest(saved))
    atomic_json(report_path, report)
    print("Encoded", len(extra_ids), "additional pairs", flush=True)
    del model, sae, state
    torch.cuda.empty_cache()
    original = json.loads((OUT / "cross_modal_complete.json").read_text())["per_feature"]
    orig = np.array([r["category"] for r in sorted(original, key=lambda r: r["feature_id"])])
    old, report["primary"] = classify(s, st, np.arange(len(s)))
    if not np.array_equal(old, orig):
        raise ValueError("Original categories not reproduced")
    for label, mask in [("expanded", np.ones(len(extra_ids), dtype=bool)),
                        ("expanded_exact_additions", np.array([info[p]["exact_evaluation_sequence"]
                                                               for p in extra_ids]))]:
        a = np.vstack((s, means[mask, 0]))
        b = np.vstack((st, means[mask, 1]))
        new, detail = classify(a, b, np.arange(len(a)))
        detail["transitions"] = dict(Counter("/".join(row) for row in zip(old, new)))
        detail["changed_coordinates"] = np.flatnonzero(old != new).tolist()
        report[label] = detail
        print(label, detail["counts"], detail["transitions"], flush=True)
    report["complete"] = True
    atomic_json(report_path, report)


if __name__ == "__main__":
    main()
