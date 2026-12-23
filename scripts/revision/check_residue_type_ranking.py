"""Score same-protein, same-symbol test pairs without refitting any predictor."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from check_compact_inputs import positive_positions
from common import OUT, ROOT
from probe_checkpoint import atomic_json


def stratum_auc(y, scores):
    if not np.isfinite(scores).all() or not (0 < y.sum() < len(y)):
        raise ValueError("Invalid mixed group")
    a, b = scores[y, None], scores[~y]
    direct = (np.sum(a > b) + .5*np.sum(a == b)) / (a.size * b.size)
    ranks = rankdata(scores, method="average")
    rank_auc = (ranks[y].sum() - a.size*(a.size+1)/2) / (a.size*b.size)
    if abs(rank_auc - direct) > 1e-12:
        raise ValueError("Pairwise and rank-based AUC disagree")
    return direct


def make_strata(proteins, symbols, labels):
    groups = {}
    for i, key in enumerate(zip(proteins, symbols, strict=True)):
        groups.setdefault(key, []).append(i)
    eligible = {}
    for (pid, _), indices in groups.items():
        indices = np.array(indices)
        positives = labels[indices].sum()
        if 0 < positives < len(indices):
            eligible.setdefault(pid, []).append(indices)
    if not eligible:
        raise ValueError("No protein has a mixed amino-acid group")
    return eligible


def check(folder, seqs, annotations, cluster):
    with np.load(folder / "probe_rows.npz") as file:
        rows = file["test"]
    records = json.loads((folder / "combined_probe_controls.json").read_text())
    ids = np.array(list(seqs))
    ends = np.cumsum([len(seq) for seq in seqs.values()])
    proteins = ids[np.searchsorted(ends, rows, side="right")]
    symbols = np.frombuffer("".join(seqs.values()).encode("ascii"), dtype="S1")[rows]
    labels = np.concatenate([positive_positions(len(seq), annotations[pid]["features"])
                             for pid, seq in seqs.items()])[rows]
    test_groups = np.array([cluster[p] for p in proteins])
    eligible = make_strata(proteins, symbols, labels)
    indices = np.concatenate([ix for groups in eligible.values() for ix in groups])
    groups, gi = np.unique([cluster[p] for p in eligible], return_inverse=True)
    n_groups = len(groups)
    rng = np.random.default_rng(1204)
    weights = rng.multinomial(n_groups, np.full(n_groups, 1/n_groups), size=1000)
    # Draw intact sequence clusters; proteins receive equal weight in the point estimate.
    w = weights[:, gi]
    counts = w.sum(axis=1)
    result = {
        "test_rows": len(rows), "total_positives": int(labels.sum()),
        "mixed_proteins_before": len(set(proteins[labels]) & set(proteins[~labels])),
        "proteins": len(eligible), "clusters": n_groups, "strata": sum(map(len, eligible.values())),
        "residues": len(indices), "positives": int(labels[indices].sum()), "metrics": {},
        "baseline": "composition/residue_identity_plus_composition", "inputs": {},
    }
    scores_by_name = {}
    for model, predictions in records["prediction_files"].items():
        for name, identity in predictions.items():
            key = model + "/" + name
            path = ROOT / identity["path"]
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if sha != identity["sha256"]:
                raise ValueError("Changed test scores: " + key)
            result["inputs"][key] = sha
            with np.load(path) as f:
                if not (np.array_equal(f["y"], labels) and np.array_equal(f["protein"], proteins)
                        and np.array_equal(f["cluster"], test_groups)):
                    raise ValueError("Test membership mismatch: " + key)
                score = f["score"]
            protein_values = []
            for strata in eligible.values():
                if (model == "composition" or name == "protein_mean_only") and any(
                        np.ptp(score[ix]) != 0 for ix in strata):
                    raise ValueError("A same-symbol constant predictor varies within a stratum")
                protein_values.append(np.mean([stratum_auc(labels[ix], score[ix]) for ix in strata]))
            scores_by_name[key] = np.array(protein_values)
    baseline = scores_by_name[result["baseline"]]
    if len(scores_by_name) != 26 or not np.all(baseline == .5):
        raise ValueError("Missing control or nonconstant baseline")
    for key, values in scores_by_name.items():
        diff = values - baseline
        resampled = w @ values / counts
        result["metrics"][key] = {
            "auroc": float(values.mean()), "percentiles": np.quantile(resampled, [.025, .975]).tolist(),
            "gain": float(diff.mean()), "gain_percentiles": np.quantile(w @ diff / counts, [.025, .975]).tolist()}
    return result


def main():
    d = ROOT / "data/eval_expanded"
    args = [json.loads(p.read_text()) for p in (d/"sequences.json", d/"metadata.json", OUT/"clusters.json")]
    result = {"seed": 1204, "resamples": 1000, "scope": "Fitted probes; mixed protein-symbol groups only.",
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for cohort, folder in [("primary", OUT), ("excluded", OUT/"probes_overlap_excluded")]:
        record = result[cohort] = check(folder, *args)
        print(cohort, record["proteins"], record["strata"], record["metrics"]["esm3/intact"], flush=True)
    atomic_json(OUT / "residue_type_ranking.json", result)


if __name__ == "__main__":
    main()
