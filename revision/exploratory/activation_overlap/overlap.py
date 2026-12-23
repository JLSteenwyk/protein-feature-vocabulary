"""Descriptive overlap for frozen ESM-3 to ESM-2 pairs. Run from any directory.

Requires the local protein summaries, cluster map and three saved matching runs.
Reads these inputs without changing them. Outputs JSON only to stdout.
"""
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ANALYSES = ROOT / "revision/analyses"
DATA = ROOT / "results/scaled_1.5M/sae_features"
SEEDS = (2288, 2289, 2290)
SHUFFLES = 199


def load(model):
    with h5py.File(DATA / model / "residue/protein_summaries.h5") as f:
        ids = f["protein_ids"].asstr()[:]
        lengths = f["offsets"][:, 1]
        values = f["protein_max_activations"][:]
    order = {key: i for i, key in enumerate(ids)}
    assert len(order) == len(ids) == len(lengths) == len(values)
    assert np.isfinite(values).all() and values.min() >= 0
    return order, lengths, values


def jaccard(both, total):
    union = total - both
    # Keep zero if just one side is active. Two empty sets are undefined.
    return np.divide(both, union, out=np.full(len(union), np.nan), where=union > 0)


def distribution(x):
    x = x[np.isfinite(x)]
    return {"n": len(x), "quartiles": np.quantile(x, [.25, .5, .75]).tolist()}


def paired_profiles(x, y, rows, source, target):
    n = len(rows[0])
    active = [np.empty((n, len(source)), bool) for _ in range(2)]
    corr = np.full(len(source), np.nan)
    for start in range(0, len(source), 256):
        s = slice(start, start + 256)
        a = x[np.ix_(rows[0], source[s])].astype(float)
        b = y[np.ix_(rows[1], target[s])].astype(float)
        active[0][:, s], active[1][:, s] = a > 0, b > 0
        a -= a.mean(0)
        b -= b.mean(0)
        norm = np.sqrt((a * a).sum(0) * (b * b).sum(0))
        np.divide((a * b).sum(0), norm, where=norm > 0, out=corr[s])
    return active[0], active[1], corr


def agreement(left, right):
    total = left.sum(0) + right.sum(0)
    both = np.count_nonzero(left & right, axis=0)
    return jaccard(both, total)


def length_bins(lengths):
    order = np.argsort(lengths, kind="stable")
    groups = np.split(order, np.arange(50, len(order), 50))
    if len(groups) > 1 and len(groups[-1]) < 25:
        groups[-2:] = [np.concatenate(groups[-2:])]
    return groups

def conditional_shuffle(left, right, lengths, representatives, seed):
    # The pairing is discovery-only. Freeze it and shuffle complete validation
    # rows, preserving prevalence and dependence among features within a model.
    a = left[representatives]
    b = right[representatives]
    groups = length_bins(lengths[representatives])
    total = a.sum(0) + b.sum(0)
    keep = total > 0

    def score(x):
        return jaccard((x & b).sum(0), total)[keep]

    observed = score(a)
    assert np.allclose(observed, agreement(a, b)[keep])
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(SHUFFLES):
        perm = np.arange(len(a))
        for g in groups:
            perm[g] = rng.permutation(g)
        values = score(a[perm])
        null.append([np.median(values), values.mean()])
    return {"n_proteins": len(a), "n_bins": len(groups),
            "J": distribution(observed), "mean_J": float(observed.mean()),
            "permutations": SHUFFLES, "seed": seed,
            "null_median_J_min_mean_max": [float(f(np.array(null)[:, 0])) for f in (np.min, np.mean, np.max)],
            "null_mean_J_min_mean_max": [float(f(np.array(null)[:, 1])) for f in (np.min, np.mean, np.max)]}

def evaluate(d, key, x, y, rows, lengths, representatives, seed):
    source = d["source_ids" if key == "best" else "one_to_one_source_ids"]
    target = d["best_target_ids" if key == "best" else "one_to_one_target_ids"]
    assert len(np.unique(source)) == len(source) == len(target)
    assert np.isin(source, d["source_ids"]).all() and np.isin(target, d["target_ids"]).all()
    if key == "one_to_one":
        assert len(np.unique(target)) == len(target) == len(d["target_ids"])
    left, right, r = paired_profiles(x, y, rows, source, target)
    saved = d[key + "_validation_r"]
    np.testing.assert_allclose(r, saved, atol=2e-4, rtol=0, equal_nan=True)
    assert np.array_equal(r > .3, saved > .3)
    j = agreement(left, right)
    obs = dict(n_pairs=len(r), n_all_sources=len(d["source_ids"]),
               n_distinct_targets=len(np.unique(target)), r=distribution(r),
               J=distribution(j), J_given_r_gt_03=distribution(j[r > .3]),
               n_shared_support=int(np.sum(j > 0)), n_empty=int(np.isnan(j).sum()),
               mean_J=float(np.nanmean(j)), n_J_gt_half=int(np.sum(j > .5)))
    obs["thresholds"] = {}
    for threshold in (.3, .5, .7):
        passed = r > threshold
        obs["thresholds"][str(threshold)] = {
            "n_pass": int(passed.sum()),
            "fraction_of_pairs": float(passed.mean()),
            "fraction_of_all_sources": float(passed.sum() / len(d["source_ids"])),
            "distinct_passing_targets": len(np.unique(target[passed])),
            "disagreements_with_stored_float32": int(np.sum(passed != (saved > threshold)))}
    if key == "best":
        obs["cluster_representatives"] = conditional_shuffle(
            left, right, lengths, representatives, seed + 10000)
    return obs


def main():
    i3, l3, x = load("esm3")
    i2, l2, y = load("esm2")
    groups = json.loads((ANALYSES / "clusters.json").read_text())
    assert i3.keys() == i2.keys() and all(l3[i3[k]] == l2[i2[k]] for k in i3)
    results = {}
    for seed in SEEDS:
        path = ANALYSES / f"matching_sensitivity/protein_max_activations_all_{seed}.npz"
        with np.load(path) as saved:
            d = {k: saved[k] for k in saved.files}
        ids = d["validation_ids"]
        disc = d["discovery_ids"]
        assert len(disc) + len(ids) == len(i3) and set(disc) | set(ids) == set(i3)
        grp = np.array([groups[k] for k in ids])
        assert set(grp).isdisjoint(groups[k] for k in disc)
        # Take the lexicographically first accession of each validation cluster.
        order = np.argsort(ids)
        reps = order[np.unique(grp[order], return_index=True)[1]]
        rows = [np.array([index[k] for k in ids]) for index in (i3, i2)]
        record = {"discovery": len(disc), "validation": len(ids), "validation_clusters": len(reps)}
        for method in ("best", "one_to_one"):
            record[method] = evaluate(d, method, x, y, rows, l3[rows[0]], reps, seed)
        results[seed] = record
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
