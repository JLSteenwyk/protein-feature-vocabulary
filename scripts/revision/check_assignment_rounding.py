"""Exploratory integer-objective assignment; unrounded scores determine coverage."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import OUT, ROOT
from probe_checkpoint import atomic_json
from verify_representative_nulls import profiles, standardized


def assignment(matrix):
    if not np.isfinite(matrix).all():
        raise ValueError("Discovery scores must be finite")
    integer = np.rint(matrix * 1e8)
    if np.max(abs(integer)) * min(integer.shape) >= 2**53:
        raise ValueError("Assignment weight sum not representable as exact integer")
    return linear_sum_assignment(integer, maximize=True)


def main(inputs, output):
    mapping = json.loads((inputs / "revision/analyses/clusters.json").read_text())
    groups = np.asarray(sorted(set(mapping.values())))
    discovery = set(np.random.default_rng(2288).permutation(groups)[:len(groups)//2])
    ids = sorted(mapping)
    training = np.asarray([mapping[i] in discovery for i in ids])
    a, length = profiles(inputs, ids, "esm3")
    b, other = profiles(inputs, ids, "esm2")
    np.testing.assert_array_equal(length, other)
    arrays, report = {}, {"scale": 100000000, "seed": 2288,
                          "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          "scope": "Rounded objective for sensitivity only. Unrounded assessment, not a uniqueness test."}
    baseline = json.loads((output / "matching_tie_bounds.json").read_text())
    for name, mask in [("heldout", training), ("full", np.ones(len(ids), dtype=bool))]:
        index = [np.arange(mask.sum())]
        x, left = standardized(a[mask], index)
        y, right = standardized(b[mask], index)
        scores = np.ascontiguousarray(x[:, left]).T @ np.ascontiguousarray(y[:, right])
        del x, y
        r, c = assignment(scores)
        source_ids, target_ids = np.flatnonzero(left)[r], np.flatnonzero(right)[c]
        total = float(scores[r, c].sum())
        if name == "heldout":
            test = [np.arange((~mask).sum())]
            u, v1 = standardized(a[~mask][:, source_ids], test)
            v, v2 = standardized(b[~mask][:, target_ids], test)
            validation = np.einsum("ij,ij->j", u, v)
            validation[~(v1 & v2)] = np.nan
            del u, v
            optimum = baseline["all"]["assignment"]["total_discovery_r"]
            path = output / "matching_sensitivity/protein_max_activations_all_2288.npz"
            keys = ("one_to_one_source_ids", "one_to_one_target_ids", "one_to_one_validation_r")
        else:
            validation = scores[r, c]
            optimum = baseline["all"]["full_assignment"]["total_r"]
            path = output / "matching_pairs.npz"
            keys = ("one_to_one_source", "one_to_one_target", "one_to_one_r")
        if not -1e-9 <= optimum-total <= len(r)*1e-8 + 1e-9:
            raise ValueError("Loss outside the rounding error bound")
        with np.load(path) as f:
            old_src, old_tgt, old_r = (f[k] for k in keys)
        common = set(zip(source_ids, target_ids)) & set(zip(old_src, old_tgt))
        ok = validation > .3
        old_ok = old_r > .3
        shared = (set(zip(source_ids[ok], target_ids[ok])) &
                  set(zip(old_src[old_ok], old_tgt[old_ok])))
        arrays.update({name+"_source": source_ids, name+"_target": target_ids,
                       name+"_r": validation, name+"_integer_score": np.rint(1e8*scores[r, c]).astype(np.int64)})
        report[name] = {"assigned": len(r), "passed": int(ok.sum()), "coverage": float(ok.mean()),
                        "loss_on_unrounded_objective": optimum-total, "overlap_with_original": len(common),
                        "passing_overlap": len(shared), "constant_failures": int(np.isnan(validation).sum())}
        print(name, report[name], flush=True)
        del scores
    record = output / "assignment_rounding.npz"
    np.savez_compressed(record, **arrays)
    report["arrays_sha256"] = hashlib.sha256(record.read_bytes()).hexdigest()
    atomic_json(record.with_suffix(".json"), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT)
    parser.add_argument("--analyses", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.inputs, args.analyses)
