"""Independent NumPy check of representative selection and sampled search-null draws."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import beta


def strata(lengths):
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    parts = [order[i:i+50] for i in range(0, len(order), 50)]
    if len(parts) > 1 and len(parts[-1]) < 25:
        parts[-2].extend(parts.pop())
    return parts


def standardized(raw, blocks):
    z = np.ascontiguousarray(raw, dtype=np.float64)
    for ix in blocks:
        z[ix] -= np.sum(z[ix], axis=0) / len(ix)
    norms = np.sqrt(np.einsum("ij,ij->j", z, z))
    z /= np.where(norms > 0, norms, 1)
    return z, norms > 0


def permute(parts, rng):
    order = np.arange(sum(len(part) for part in parts))
    for ix in parts:
        shuffled = np.array(ix)
        rng.shuffle(shuffled)
        order[ix] = shuffled
    return order


def profiles(inputs, representatives, model):
    path = inputs / f"results/scaled_1.5M/sae_features/{model}/residue/protein_summaries.h5"
    with h5py.File(path) as fp:
        lookup = {p: i for i, p in enumerate(fp["protein_ids"].asstr()[:])}
        ids = [lookup[p] for p in representatives]
        if len(lookup) != len(fp["protein_ids"]):
            raise ValueError("Duplicated protein")
        return fp["protein_max_activations"][:][ids], fp["offsets"][:, 1][ids]


def search(a, b, x, y):
    # A validation-constant vector is all zeros here; it cannot pass a positive cutoff.
    c = a.T @ b
    if x is None:
        return None, (c.max(axis=1), c.max(axis=0))
    pair = ((c >= c.max(axis=1, keepdims=True)-1e-10).argmax(1),
            (c >= c.max(axis=0, keepdims=True)-1e-10).argmax(0))
    return pair, score(x, y, pair)


def score(x, y, pair):
    return (np.einsum("ij,ij->j", x, y[:, pair[0]]),
            np.einsum("ij,ij->j", x[:, pair[1]], y))


def counts(scores):
    return np.asarray([[np.count_nonzero(s > k/10) for k in range(1, 10)] for s in scores])


def validate_distribution(summary, draws, actual, denominators):
    if draws.shape != (199, 2, 9) or np.any(np.diff(draws, axis=2) > 0):
        raise ValueError("Missing or nonmonotonic draws")
    for i, name in enumerate(("esm3_to_esm2", "esm2_to_esm3")):
        item = summary[name]
        sampled = draws[:, i, 2]
        n = denominators[i]
        np.testing.assert_array_equal(sampled, item["permuted_counts"])
        np.testing.assert_array_equal(actual[i], item["counts"])
        k = int(sum(sampled >= actual[i, 2]))
        if n != item["sources"] or k != item["exceedances"]:
            raise ValueError("Source or exceedance count differs")
        np.testing.assert_allclose(
            [item["observed"], item["null_mean"], item["add_one_p"], item["null_min"],
             item["null_max"], *item["null_range95"], *item["monte_carlo_95"]],
            [actual[i, 2]/n, np.mean(sampled/n), (1+k)/200, min(sampled)/n,
             max(sampled)/n, *np.percentile(sampled/n, [2.5, 97.5]),
             0 if not k else beta.ppf(.025, k, 200-k), 1 if k == 199 else beta.ppf(.975, k+1, 199-k)],
            atol=1.e-12, rtol=1.e-11)


def check(inputs, results, trials):
    if not 1 <= trials <= 199:
        raise ValueError("Specify between 1 and 199 leading draws")
    source = results / "matching_stable_nulls.npz"
    report = json.loads(source.with_suffix(".json").read_text())
    if not report["complete"] or hashlib.sha256(source.read_bytes()).hexdigest() != report["arrays_sha256"]:
        raise ValueError("Missing or changed all-source draws")
    clusters = json.loads((inputs / "revision/analyses/clusters.json").read_text())
    first = {}
    for accession in sorted(clusters):
        first.setdefault(clusters[accession], accession)
    groups = sorted(first)
    representatives = [first[g] for g in groups]
    shuffled = np.asarray(groups)
    np.random.default_rng(2288).shuffle(shuffled)
    left = set(shuffled[:len(groups)//2])
    discovery = np.asarray([g in left for g in groups])
    with np.load(source) as f:
        arrays = {key: f[key] for key in f}
    np.testing.assert_array_equal(arrays["discovery"], discovery)
    np.testing.assert_array_equal(arrays["representatives"], representatives)
    np.testing.assert_array_equal(arrays["thresholds"], np.arange(1, 10)/10)
    raw_a, lengths = profiles(inputs, representatives, "esm3")
    raw_b, lengths2 = profiles(inputs, representatives, "esm2")
    np.testing.assert_array_equal(lengths2, lengths)
    summary = {"representatives": len(groups), "summary_draws_checked": 199,
               "independently_recomputed_draws_per_arm": trials, "seed_split": 2288,
               "method": "CPU float64 NumPy; new representative and cluster selection, normalization and search"}
    for key, seed in [("in_sample", 1204), ("heldout", 1205)]:
        heldout = key == "heldout"
        mask = discovery if heldout else np.ones(len(groups), dtype=bool)
        parts = strata(lengths[mask])
        center = parts if heldout else [np.arange(mask.sum())]
        a, ma = standardized(raw_a[mask], center)
        b, mb = standardized(raw_b[mask], center)
        for model, active in [("esm3", ma), ("esm2", mb)]:
            np.testing.assert_array_equal(np.flatnonzero(active), arrays[f"{key}_{model}"])
        a = np.ascontiguousarray(a[:, ma])
        b = np.ascontiguousarray(b[:, mb])
        x = y = None
        if heldout:
            test_parts = strata(lengths[~mask])
            x, mx = standardized(raw_a[~mask][:, ma], test_parts)
            y, my = standardized(raw_b[~mask][:, mb], test_parts)
        pair, observed = search(a, b, x, y)
        if heldout:
            for i, direction in enumerate(("forward", "reverse")):
                ids = np.flatnonzero((mb, ma)[i])[pair[i]]
                np.testing.assert_array_equal(ids, arrays[f"{key}_{direction}_target"])
            undefined = [~(mx & my[pair[0]]), ~(my & mx[pair[1]])]
            np.testing.assert_array_equal([v.sum() for v in undefined], report[key]["constant_failures"])
        for i, name in enumerate(("forward", "reverse")):
            original = arrays[f"{key}_{name}_r"]
            if heldout:
                np.testing.assert_array_equal(np.isnan(original), undefined[i])
            np.testing.assert_allclose(np.nan_to_num(original), observed[i], rtol=1e-9, atol=1e-11)
        actual = counts(observed)
        n = (a.shape[1], b.shape[1])
        validate_distribution(report[key]["reselect"], arrays[key+"_null_counts"], actual, n)
        if heldout:
            validate_distribution(report[key]["fixed"], arrays[key+"_fixed_counts"], actual, n)
        rng = np.random.default_rng(seed)
        summary[key] = {"source_counts": n, "observed_03": actual[:, 2].tolist(), "seed": seed,
                        "checked_thresholds": arrays["thresholds"].tolist(), "draws_03": []}
        for j in range(trials):
            ap = a[permute(parts, rng)]
            xp = x[permute(test_parts, rng)] if heldout else None
            _, permuted = search(ap, b, xp, y)
            random = counts(permuted)
            np.testing.assert_array_equal(random, arrays[key+"_null_counts"][j])
            summary[key]["draws_03"].append(random[:, 2].tolist())
            if heldout:
                np.testing.assert_array_equal(counts(score(xp, y, pair)), arrays[key+"_fixed_counts"][j])
            if (j+1) % 25 == 0:
                print(key, "draws checked:", j+1, flush=True)
        print(key, "verified", trials, "draws in both directions", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--analyses", type=Path, default=Path("revision/analyses"))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.inputs, args.analyses, args.trials)
    with args.report.open("x") as fp:
        json.dump(result, fp, indent=2, allow_nan=False)
        fp.write("\n")
