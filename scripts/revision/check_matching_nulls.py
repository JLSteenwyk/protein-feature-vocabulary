"""All-variable-source search nulls with independent held-out cluster validation."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
import torch

from common import OUT
from independent_matching_review import bins, load_profiles, normalized, THRESHOLDS
from probe_checkpoint import atomic_json


TIE_GAP = 1e-10


def permutation(groups, rng):
    p = np.arange(sum(map(len, groups)))
    for group in groups:
        p[group] = rng.permutation(group)
    return p


def prepared(x, y, groups=None):
    arrays, masks = zip(*(normalized(v, groups) for v in (x, y)))
    return arrays, masks


def search(a, b, *, resolve=False):
    matrix = a.T @ b
    forward, reverse = matrix.max(1), matrix.max(0)
    scores = forward.values, reverse.values
    if not resolve:
        return (forward.indices, reverse.indices), scores
    # Feature columns are in increasing canonical order. Include roundoff ties
    # before selecting; do not use any validation quantities for this decision.
    left = ((scores[0][:, None] - matrix) <= TIE_GAP).to(torch.uint8).max(1).indices
    right = ((scores[1][None, :] - matrix) <= TIE_GAP).to(torch.uint8).max(0).indices
    return (left, right), scores


def validation(a, b, valid, pairs):
    f, r = pairs
    scores = [(a * b[:, f]).sum(0), (a[:, r] * b).sum(0)]
    scores[0][~(valid[0] & valid[1][f])] = torch.nan
    scores[1][~(valid[1] & valid[0][r])] = torch.nan
    return scores


def as_array(t):
    return t.cpu().numpy()


def pass_counts(scores):
    return np.array([[(as_array(value) > t).sum() for t in THRESHOLDS] for value in scores])


def distribution(observed, random, n):
    # Both axes (direction, threshold) are retained; inference here is at r > 0.3.
    out = {}
    for i, key in enumerate(("esm3_to_esm2", "esm2_to_esm3")):
        v = random[:, i, 2]
        hits = int(np.sum(v >= observed[i, 2]))
        limits = binomtest(hits, len(v)).proportion_ci(method="exact")
        out[key] = {
            "sources": n[i], "counts": observed[i].tolist(), "observed": float(observed[i, 2]/n[i]),
            "null_mean": float(v.mean()/n[i]), "null_range95": np.quantile(v/n[i], [.025, .975]).tolist(),
            "null_min": float(v.min()/n[i]), "null_max": float(v.max()/n[i]),
            "exceedances": hits, "add_one_p": (1 + hits)/(len(v) + 1),
            "monte_carlo_95": list(map(float, limits)), "permuted_counts": v.tolist(),
        }
    return out


def run(data, fields, lengths, discovery, prior, *, full, arrays, n=199):
    seed = 1204 if full else 1205
    rng = np.random.default_rng(seed)
    key = "in_sample" if full else "heldout"
    rows = np.ones(len(discovery), dtype=bool) if full else discovery
    groups = bins(lengths[rows])
    discovery_data, masks = prepared(*(v[rows] for v in data), None if full else groups)
    a, b = [v[:, mask].contiguous() for v, mask in zip(discovery_data, masks)]
    source_ids, target_ids = [f[as_array(mask)] for mask, f in zip(masks, fields)]
    denom = (len(source_ids), len(target_ids))
    pairs, best = search(a, b, resolve=not full)
    arrays[key + "_esm3"] = source_ids
    arrays[key + "_esm2"] = target_ids
    arrays[key + "_forward_target"] = target_ids[as_array(pairs[0])]
    arrays[key + "_reverse_target"] = source_ids[as_array(pairs[1])]
    result = {"seed": seed, "n_permutations": n, "selection_n": len(a),
              "source_target_sizes": list(denom)}
    if full:
        obs = best
        for i, (scope, ids) in enumerate(zip(("esm3", "esm2"), (source_ids, target_ids))):
            old = prior["restricted_null_" + scope]
            selected = np.isin(ids, old["source_ids"])
            if selected.sum() != len(old["source_ids"]) or old["target_count"] != denom[1-i]:
                raise ValueError("Sample or universe mismatch")
            scores = as_array(obs[i])[selected]
            if any(np.mean(scores > t) != old["observed"][str(t)] for t in THRESHOLDS):
                raise ValueError("Prior sample coverage not reproduced")
    else:
        vg = bins(lengths[~rows])
        test, valid = prepared(*(v[~rows] for v in data), vg)
        x, y = [v[:, mask].contiguous() for v, mask in zip(test, masks)]
        valid = [v[mask] for v, mask in zip(valid, masks)]
        obs = validation(x, y, valid, pairs)
        result["validation_n"] = len(x)
        result["constant_failures"] = [int(torch.isnan(v).sum()) for v in obs]
        for i, old in enumerate(prior["heldout_centered"]):
            if old["eligible"] != denom[i]:
                raise ValueError("Discovery eligibility changed")
    actual = pass_counts(obs)
    for label, values in zip(("forward", "reverse"), obs):
        arrays[key + "_" + label + "_r"] = as_array(values)
    random, fixed = [], []
    print(key, "observed passing counts", actual[:, 2], denom, flush=True)
    for rep in range(n):
        p = permutation(groups, rng)
        choices, maxima = search(a[p], b, resolve=not full)
        if full:
            random.append(pass_counts(maxima))
        else:
            xp = x[permutation(vg, rng)]
            random.append(pass_counts(validation(xp, y, valid, choices)))
            fixed.append(pass_counts(validation(xp, y, valid, pairs)))
        if (rep + 1) % 25 == 0:
            print(key, rep + 1, "permutations", flush=True)
    arrays[key + "_null_counts"] = np.array(random)
    result["reselect"] = distribution(actual, np.array(random), denom)
    if fixed:
        arrays[key + "_fixed_counts"] = np.array(fixed)
        result["fixed"] = distribution(actual, np.array(fixed), denom)
    return result


def check_toy():
    x = torch.tensor([[1., 2.], [0., 3.], [0., 1.], [2., 5.]])
    y = x.flip(1)
    (a, b), mask = prepared(x, y)
    pairs, maxima = search(a, b)
    if not all(idx.tolist() == [1, 0] for idx in pairs):
        raise ValueError("Toy reverse pairing failed")
    if not np.all(pass_counts(maxima) == 2):
        raise ValueError("Known-perfect matches lost")
    x[:, 0] = 1
    (a, b), mask = prepared(x, y)
    checks = validation(a, b, mask, pairs)
    if not (np.all(pass_counts(checks) == 1) and torch.isnan(checks[0][0]) and torch.isnan(checks[1][1])):
        raise ValueError("Constant validation pair not treated as a failure")
    targets = torch.tensor([[1., 1.+TIE_GAP/2, 1.+2*TIE_GAP]], dtype=torch.float64)
    unit = torch.ones(1, 1, dtype=torch.float64)
    if (search(unit, targets[:, :2], resolve=True)[0][0].item() != 0 or
            search(unit, targets, resolve=True)[0][0].item() != 2):
        raise ValueError("Numerical tie rule changed")


@torch.no_grad()
def main():
    check_toy()
    torch.set_num_threads(4)
    pids, length, f3, a = load_profiles("esm3")
    other, length2, f2, b = load_profiles("esm2")
    if not np.array_equal(pids, other) or not np.array_equal(length, length2):
        raise ValueError("Mismatched protein identities or lengths")
    cluster = json.loads((OUT / "clusters.json").read_text())
    groups, indices = np.unique([cluster[p] for p in pids], return_index=True)
    discovery = np.isin(groups, np.random.default_rng(2288).permutation(groups)[:len(groups)//2])
    prior = json.loads((OUT / "independent_matching_review.json").read_text())
    arrays = {"representatives": pids[indices].astype(str), "discovery": discovery, "thresholds": THRESHOLDS}
    with np.load(OUT / "independent_matching_pairs.npz") as previous:
        if (not np.array_equal(previous["representative_ids"], arrays["representatives"])
                or not np.array_equal(previous["discovery"], discovery)):
            raise ValueError("Representative or split mismatch")
    report = {"complete": False, "thresholds": THRESHOLDS.tolist(), "split_seed": 2288,
              "tie_rule": "Held out: lowest target feature ID within absolute gap of discovery maximum",
              "discovery_gap": TIE_GAP, "device": str(a.device),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "scope": "Within-length-stratum permutation diagnostic on one representative per cluster."}
    data = a[indices], b[indices]
    for key, mode in [("in_sample", True), ("heldout", False)]:
        report[key] = run(data, (f3, f2), length[indices], discovery, prior, full=mode, arrays=arrays)
        atomic_json(OUT / "matching_stable_nulls.json", report)
    path = OUT / "matching_stable_nulls.npz"
    np.savez_compressed(path, **arrays)
    report.update(complete=True, arrays_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    atomic_json(OUT / "matching_stable_nulls.json", report)


if __name__ == "__main__":
    main()
