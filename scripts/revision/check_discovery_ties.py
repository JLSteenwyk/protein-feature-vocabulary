"""Bound the sensitivity of validation coverage to numerical ties on discovery."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import OUT, ROOT
from probe_checkpoint import atomic_json
from verify_representative_nulls import profiles, standardized, strata

GAP = 1.e-10


def directional(discovery, validation, left, right):
    # Inputs are sorted on both feature IDs. The first eligible target therefore
    # depends only on discovery, while min/max use all validation possibilities.
    if np.any(np.diff(left) <= 0) or np.any(np.diff(right) <= 0):
        raise ValueError("Must use increasing feature IDs")
    options = discovery >= discovery.max(axis=1, keepdims=True) - GAP
    choice = options.argmax(axis=1)
    rows = np.arange(len(choice))
    passes = validation > .3
    eligible = options.sum(axis=1)
    low = (passes | ~options).all(axis=1)
    high = (passes & options).any(axis=1)
    actual = passes[rows, choice]
    if np.any((low & ~actual) | (actual & ~high)):
        raise ValueError("Attainable range violated")
    outcome = {"n": len(rows), "multiple": int(sum(eligible > 1)),
               "max_candidates": int(eligible.max()), "n_pass": int(sum(actual)),
               "min_passing": int(sum(low)), "max_passing": int(sum(high)),
               "min_coverage": float(low.mean()), "max_coverage": float(high.mean()),
               "coverage": float(actual.mean()), "n_unique": int(sum(eligible == 1)),
               "n_unique_pass": int(sum((eligible == 1) & actual)),
               "constant_failures": int(np.isnan(validation[rows, choice]).sum()),
               "unique_only_coverage": float(actual[eligible == 1].mean()) if np.any(eligible == 1) else None}
    arrays = {"source": left, "chosen": right[choice], "options": eligible,
              "all_pass": low, "any_pass": high, "r": validation[rows, choice]}
    return outcome, arrays


def check(root, out):
    mapping = json.loads((root / "revision/analyses/clusters.json").read_text())
    first = {}
    for pid in sorted(mapping):
        first.setdefault(mapping[pid], pid)
    groups = np.asarray(sorted(first))
    n = len(groups) // 2
    training = set(np.random.default_rng(2288).permutation(groups)[:n])
    summary = {"seed": 2288, "gap": GAP, "scope": "Sensitivity bounds, not confidence intervals",
               "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    arrays = {}
    for name in ("all", "representatives", "centered"):
        ids = sorted(mapping) if name == "all" else [first[c] for c in groups]
        mask = np.asarray([mapping[i] in training for i in ids])
        a, length = profiles(root, ids, "esm3")
        b, other = profiles(root, ids, "esm2")
        np.testing.assert_array_equal(length, other)
        partitions = [strata(length[k]) if name == "centered" else [np.arange(k.sum())]
                      for k in (mask, ~mask)]
        x, source = standardized(a[mask], partitions[0])
        y, target = standardized(b[mask], partitions[0])
        disc = np.ascontiguousarray(x[:, source]).T @ np.ascontiguousarray(y[:, target])
        del x, y
        u, ma = standardized(a[~mask][:, source], partitions[1])
        v, mb = standardized(b[~mask][:, target], partitions[1])
        val = u.T @ v
        val[~ma] = np.nan
        val[:, ~mb] = np.nan
        del u, v
        left = np.flatnonzero(source)
        right = np.flatnonzero(target)
        section = summary[name] = {"discovery": int(mask.sum()), "validation": int((~mask).sum())}
        for key, matrices in [("forward", (disc, val, left, right)), ("reverse", (disc.T, val.T, right, left))]:
            section[key], items = directional(*matrices)
            arrays.update({f"{name}_{key}_{k}": v for k, v in items.items()})
        if name == "all":
            r, c = linear_sum_assignment(disc, maximize=True)
            assigned = val[r, c]
            section["assignment"] = {
                "pairs": len(r), "n_pass": int((assigned > .3).sum()),
                "coverage": float((assigned > .3).mean()), "constant_failures": int(np.isnan(assigned).sum()),
                "total_discovery_r": float(disc[r, c].sum())}
            arrays.update(assignment_source=left[r], assignment_target=right[c], assignment_r=assigned)
            del disc, val, matrices
            x, ma = standardized(a, [np.arange(len(a))])
            y, mb = standardized(b, [np.arange(len(b))])
            full = np.ascontiguousarray(x[:, ma]).T @ np.ascontiguousarray(y[:, mb])
            r, c = linear_sum_assignment(full, maximize=True)
            section["full_assignment"] = {
                "pairs": len(r), "n_pass": int((full[r, c] > .3).sum()),
                "coverage": float((full[r, c] > .3).mean()), "total_r": float(full[r, c].sum())}
            arrays.update(full_source=np.flatnonzero(ma)[r], full_target=np.flatnonzero(mb)[c],
                          full_r=full[r, c])
            del full, x, y
        else:
            del disc, val, matrices
        print(name, section, flush=True)
    path = out / "matching_tie_bounds.npz"
    np.savez_compressed(path, **arrays)
    summary["arrays_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    atomic_json(path.with_suffix(".json"), summary)


def compare_assignments(out):
    """Compare complete pairs, not just numbers above threshold."""
    summary = {}
    with np.load(out / "matching_tie_bounds.npz") as double:
        for name, prefix, file, ids, score in (
            ("full", "full", "matching_pairs.npz", "", "one_to_one_r"),
            ("heldout", "assignment", "matching_sensitivity/protein_max_activations_all_2288.npz",
             "_ids", "one_to_one_validation_r"),
        ):
            with np.load(out / file) as single:
                left = (single["one_to_one_source" + ids], single["one_to_one_target" + ids], single[score])
                right = tuple(double[prefix+"_"+key] for key in ("source", "target", "r"))
                if len(left[0]) != len(right[0]):
                    raise ValueError("Different assignment sizes")
                all_pairs, passing = [], []
                for src, tgt, r in (left, right):
                    if len(set(src)) != len(src) or len(set(tgt)) != len(tgt):
                        raise ValueError("Assignments must be one-to-one")
                    all_pairs.append(set(zip(src, tgt, strict=True)))
                    passing.append(set(zip(src[r>.3], tgt[r>.3], strict=True)))
                summary[name] = {
                    "n": len(left[0]), "common_all": len(set.intersection(*all_pairs)),
                    "single_passing": len(passing[0]), "double_passing": len(passing[1]),
                    "common_passing": len(set.intersection(*passing)),
                }
    atomic_json(out / "matching_assignment_precision.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--analyses", type=Path, default=OUT)
    parser.add_argument("--compare-assignments", action="store_true",
                        help="Also compare float32 pairs from run_matching and matching_sensitivity")
    args = parser.parse_args()
    check(args.inputs, args.analyses)
    if args.compare_assignments:
        compare_assignments(args.analyses)
