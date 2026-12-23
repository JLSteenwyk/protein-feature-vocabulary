"""Join the three portable model runs for each cohort in a new replay tree."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from build_probe_detail import validate_control_set
from check_compact_inputs import positive_positions, read
from combine_probe_runs import snapshot_json, validate_prediction, validate_selections
from common import OUT, ROOT


def combine(runs, sampled, destination):
    split = read(sampled / "probe_split.json")
    if split != read(destination / "probe_split.json"):
        raise ValueError("Refit split does not match published cohort")
    seqs = read(ROOT / "data/eval_expanded/sequences.json")
    metadata = read(ROOT / "data/eval_expanded/metadata.json")
    clusters = read(OUT / "clusters.json")
    with np.load(sampled / "probe_rows.npz") as f:
        rows = f["test"]
    ends = np.cumsum([len(s) for s in seqs.values()])
    proteins = np.asarray(list(seqs))[np.searchsorted(ends, rows, side="right")]
    labels = np.concatenate([positive_positions(len(s), metadata[p]["features"]) for p, s in seqs.items()])
    expected = {"y": labels[rows], "protein": proteins, "cluster": [clusters[p] for p in proteins]}
    report = {"seed": split["seed"], "source_snapshots": [], "models": {}, "prediction_files": {}}
    for model in ("esm3", "esm2", "composition"):
        directory = runs / model
        validate_selections(sampled, directory)
        record, identity = snapshot_json(directory / "probe_controls.json")
        if set(record["models"]) != {model} or record["seed"] != report["seed"]:
            raise ValueError("Wrong model or seed")
        if report.setdefault("sample_counts", record["sample_counts"]) != record["sample_counts"]:
            raise ValueError("Inconsistent refit counts")
        report["source_snapshots"].append(identity)
        report["models"][model] = record["models"][model]
        report["prediction_files"][model] = {}
    report["completed_controls"] = sum(len(rows) for rows in report["models"].values())
    validate_control_set(report)
    for model, names in report["models"].items():
        for name in names:
            path = (runs / model / f"probe_predictions_{model}_{name}.npz").resolve()
            with np.load(path) as pred:
                validate_prediction(expected, pred)
            report["prediction_files"][model][name] = {
                "path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    outputs = []
    for cohort, dest in [("primary", OUT), ("excluded", OUT / "probes_overlap_excluded")]:
        for name in ("combined_probe_controls.json", "probe_rows.npz"):
            if (dest / name).exists():
                raise FileExistsError(f"Use a fresh replay tree; refusing to replace {dest / name}")
        sampled = args.rows / cohort
        record = combine(args.runs / cohort, sampled, dest)
        outputs.append((dest, sampled, record))
    for dest, sampled, record in outputs:
        with (dest / "probe_rows.npz").open("xb") as fp:
            fp.write((sampled / "probe_rows.npz").read_bytes())
        with (dest / "combined_probe_controls.json").open("x") as fp:
            json.dump(record, fp, indent=2, allow_nan=False)
            fp.write("\n")
        print("Verified 26 aligned predictions in", dest)


if __name__ == "__main__":
    main()
