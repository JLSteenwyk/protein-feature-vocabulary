"""Recreate both sampled probe cohorts from the compact inputs retained in Figshare v4."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


PARTITIONS = ("train", "validation", "test")
SITES = {"Active site", "Binding site", "Metal binding", "Site"}


def read(path):
    return json.loads(path.read_text())


def positive_positions(length, annotations):
    selected = np.zeros(length, dtype=bool)
    for item in annotations:
        if item["type"] not in SITES:
            continue
        start, end = item["start"], item["end"]
        if start is not None and end is not None and max(start, 1) <= min(end, length):
            selected[max(start, 1) - 1:min(end, length)] = True
    return selected


def refit_controls(sequences, samples, seed):
    from scipy import sparse
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score

    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    composition = np.array([[s.count(a)/len(s) for a in alphabet] + [np.log(len(s))]
                            for s in sequences.values()], dtype=np.float32)
    mapping = np.full(256, 20, dtype=np.int8)
    mapping[list(alphabet.encode("ascii"))] = np.arange(len(alphabet))
    codes = mapping[np.frombuffer("".join(sequences.values()).encode("ascii"), dtype=np.uint8)]
    matrices = {"protein_composition_length": [], "residue_identity_plus_composition": []}
    for rows, proteins, _ in samples:
        comp = sparse.csr_matrix(composition[proteins])
        identity = sparse.csr_matrix((np.ones(len(rows)), (np.arange(len(rows)), codes[rows])),
                                     shape=(len(rows), 21))
        matrices["protein_composition_length"].append(comp)
        matrices["residue_identity_plus_composition"].append(sparse.hstack([identity, comp], format="csr"))
    y_train, y_valid, y_test = [sample[2].astype(np.int8) for sample in samples]
    mixed = [block for block in np.split(np.arange(len(y_test)), np.flatnonzero(np.diff(samples[2][1])) + 1)
             if 0 < y_test[block].sum() < len(block)]
    output = {}
    for name, (train, valid, test) in matrices.items():
        candidates = []
        for c in (1e-4, 1e-3, 1e-2, 1e-1):
            probe = LogisticRegression(solver="liblinear", class_weight="balanced", C=c, penalty="l1",
                                       max_iter=1000, random_state=seed).fit(train, y_train)
            candidates.append((float(roc_auc_score(y_valid, probe.decision_function(valid))), probe))
        # max returns the first candidate in the event of a tie.
        validation, best = max(candidates, key=lambda item: item[0])
        score = best.decision_function(test)
        output[name] = {
            "selected_C": best.C, "validation_auroc": validation,
            "selection_grid": {str(model.C): auc for auc, model in candidates},
            "auroc": float(roc_auc_score(y_test, score)),
            "average_precision": float(average_precision_score(y_test, score)),
            "macro_within_protein_auroc": float(np.mean([roc_auc_score(y_test[r], score[r]) for r in mixed])),
            "score_sha256_float64_le": hashlib.sha256(score.astype("<f8").tobytes()).hexdigest(),
        }
    return output


def cohort(split, sequences, clusters, labels, refit=False, *, rows_out=None):
    # The published sequence JSON preserves the ESM-3 residue storage order.
    ids = list(sequences)
    sizes = np.array([len(sequences[pid]) for pid in ids])
    ends = np.cumsum(sizes)
    rng = np.random.default_rng(split["seed"])
    groups = np.unique([clusters[pid] for pid in ids])
    rng.shuffle(groups)
    groups = np.split(groups, [int(.6 * len(groups)), int(.8 * len(groups))])
    excluded = set(split.get("excluded_training_homologs", []))
    if not excluded <= sequences.keys() or len(split["caps"]) != 3:
        raise ValueError("Unknown exclusions or invalid caps")
    used_sequences = set()
    samples = []
    result = {"excluded": len(excluded)}
    for name, cap, allowed in zip(PARTITIONS, split["caps"], groups):
        group_ids = set(allowed)
        members = [pid for pid in ids if pid not in excluded and clusters[pid] in group_ids]
        if not members or members != split[name]:
            raise ValueError(f"Seeded cluster assignment or order differs: {name}")
        seq_set = {sequences[pid] for pid in members}
        if used_sequences & seq_set:
            raise ValueError("Exact sequence leakage")
        used_sequences.update(seq_set)
        # Draw from the within-partition index, then restore global residue indices.
        set_members = set(members)
        eligible = np.flatnonzero(np.repeat([pid in set_members for pid in ids], sizes))
        chosen = np.sort(rng.choice(eligible.size, min(cap, eligible.size), replace=False))
        rows = eligible[chosen]
        y = labels[rows]
        indices = np.searchsorted(ends, rows, side="right")
        samples.append((rows, indices, y))
        positives = np.bincount(indices[y], minlength=len(ids))
        negatives = np.bincount(indices[~y], minlength=len(ids))
        result[name] = {
            "proteins": len(members), "clusters": len({clusters[p] for p in members}),
            "sampled_proteins": int(np.count_nonzero(positives + negatives)),
            "mixed_label_proteins": int(np.sum((positives > 0) & (negatives > 0))),
            "residues": int(rows.size), "positives": int(y.sum()),
            "row_sha256_int64_le": hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest(),
            "label_sha256_uint8": hashlib.sha256(y.astype("u1").tobytes()).hexdigest(),
        }
    if refit:
        result["controls"] = refit_controls(sequences, samples, split["seed"])
    if rows_out is not None:
        rows_out.update({key: sample[0] for key, sample in zip(PARTITIONS, samples)})
    return result


def inspect(root, refit=False, *, write_rows=None):
    data = root / "data/eval_expanded"
    records = root / "revision/analyses"
    sequences = read(data / "sequences.json")
    meta = read(data / "metadata.json")
    clusters = read(records / "clusters.json")
    if not (sequences.keys() == clusters.keys() == meta.keys()):
        raise ValueError("Mismatched evaluation accessions")
    go = [{g["id"] for g in meta[p].get("go_terms", []) if g.get("id")} for p in sequences]
    labels = np.concatenate([positive_positions(len(seq), meta[p]["features"])
                             for p, seq in sequences.items()])
    manifest = read(data / "structures/manifest.json")
    structures = {p.stem for p in (data / "structures").glob("*.pdb")}
    available, failed = set(manifest["available"]), set(manifest["failed"])
    if not structures <= available or available & failed or available | failed != set(sequences):
        raise ValueError("Unexpected structure membership")
    result = {
        "numpy": np.__version__, "evaluation": len(sequences), "clusters": len(set(clusters.values())),
        "direct_go_proteins": sum(bool(row) for row in go), "go_terms": len(set().union(*go)),
        "structure_files_present": len(structures), "historical_structure_list": len(available),
        "historical_download_failures": len(failed),
        "sae_files_present": len(list((root / "models").rglob("best.pt"))),
    }
    cohorts = {}
    for name, directory in [("primary", records), ("excluded", records / "probes_overlap_excluded")]:
        rows = {}
        path = directory / "probe_split.json"
        result[name] = cohort(read(path), sequences, clusters, labels, refit, rows_out=rows)
        cohorts[name] = path, rows
    if write_rows is not None:
        # Write only after both partitions pass. Never replace a canonical split.
        write_rows.mkdir(parents=True, exist_ok=False)
        for name, (path, rows) in cohorts.items():
            target = write_rows / name
            target.mkdir()
            (target / "probe_split.json").write_bytes(path.read_bytes())
            np.savez_compressed(target / "probe_rows.npz", **rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--refit-controls", action="store_true",
                        help="Also refit the two sequence-only controls in each cohort (requires SciPy and sklearn)")
    parser.add_argument("--write-rows", type=Path,
                        help="New directory for primary and excluded split/row files for portable refits")
    args = parser.parse_args()
    print(json.dumps(inspect(args.root, args.refit_controls, write_rows=args.write_rows), indent=2))
