"""Leave-cluster-block-out sensitivity for the GO counts and both matches."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse, stats

from common import OUT, ROOT, summaries
from independent_modality_review import classify
from probe_checkpoint import atomic_json


def read(name):
    return json.loads((OUT / name).read_text())


def counts(x, membership):
    population = np.asarray(membership.sum(axis=0)).ravel()
    n_terms = int(np.count_nonzero(population))
    sizes = np.zeros(len(x), dtype=int)
    burden = np.zeros(len(x))
    outcomes = np.zeros(len(x), dtype=int)
    for i, values in enumerate(x):
        positive = values[values > 0]
        if len(positive) < 5:
            continue
        study = np.flatnonzero(values >= np.quantile(positive, .9))
        sizes[i] = len(study)
        if len(study) < 3:
            continue
        overlap = np.asarray(membership[study].sum(axis=0)).ravel()
        burden[i] = overlap.sum() / len(study)
        present = np.flatnonzero(overlap)
        # Missing terms in this background are not tested; other zero overlaps have p=1.
        p = np.ones(n_terms)
        p[:len(present)] = stats.hypergeom.sf(overlap[present] - 1, membership.shape[0],
                                              population[present], len(study))
        q = stats.false_discovery_control(p)
        outcomes[i] = np.sum((overlap[present] >= 2) & (q[:len(present)] < .05))
    return sizes, burden, outcomes, n_terms


def summary(a, b, sizes, burden, outcomes, paired):
    left, right = outcomes[a], outcomes[b]
    result = dict(n=[len(a), len(b)], medians=[float(np.median(left)), float(np.median(right))],
                  difference=float(np.median(left) - np.median(right)))
    if paired:
        result["paired_median"] = float(np.median(left - right))
    for name, values in [("log1p_size", np.log1p(sizes)), ("annotation_burden", burden)]:
        # Average burden is meaningful only for testable study sets.
        if name == "annotation_burden":
            i, j = a[sizes[a] >= 3], b[sizes[b] >= 3]
        else:
            i, j = a, b
        sd = np.sqrt((values[i].var(ddof=1) + values[j].var(ddof=1)) / 2)
        result[name + "_smd"] = float((values[i].mean() - values[j].mean()) / sd) if sd else None
    return result


def compare(ids, categories, sizes, burden, outcomes):
    a, b = [np.flatnonzero(categories == label) for label in ("enhanced", "unclassified")]
    raw = summary(a, b, sizes, burden, outcomes, False)
    # Preserve the primary export's stable record order for nearest-size ties.
    logsize = np.log1p(sizes)
    left = a[np.argsort(sizes[a], kind="stable")]
    distances = logsize[b].copy()
    right = []
    for i in left:
        j = np.argmin(np.abs(distances - logsize[i]))
        if not np.isfinite(distances[j]):
            raise ValueError("Controls exhausted")
        right.append(b[j])
        distances[j] = np.inf
    right = np.array(right)
    matched = summary(left, right, sizes, burden, outcomes, True)
    first = np.column_stack((ids[left], ids[right]))
    used = set()
    exact = []
    for i in sorted(a[sizes[a] >= 3], key=lambda i: (sizes[i], ids[i])):
        options = [j for j in b[sizes[b] == sizes[i]] if j not in used]
        if options:
            j = min(options, key=lambda j: (abs(burden[i] - burden[j]), ids[j]))
            used.add(j)
            exact.append((i, j))
    left, right = np.array(exact).T
    balanced = summary(left, right, sizes, burden, outcomes, True)
    second = np.column_stack((ids[left], ids[right]))
    return {"raw": raw, "size": matched, "exact_burden": balanced}, first, second


def expanded_categories():
    with np.load(OUT / "cross_modal_protein_means.npz") as base, \
            np.load(OUT / "structure_recovery/additional_means.npz") as ext:
        ids = np.r_[base["ids"], ext["ids"]]
        if len(np.unique(ids)) != len(ids):
            raise ValueError("Repeated accessions in expanded cohort")
        s, st = [np.vstack((base[k], ext[k])) for k in ("s", "sst")]
    result, desc = classify(s, st, np.arange(len(ids)))
    if desc["counts"] != read("structure_recovery/summary.json")["expanded"]["counts"]:
        raise ValueError("Expanded categories differ")
    return result


def main():
    meta = json.loads((ROOT / "data/eval_expanded/metadata.json").read_text())
    clusters = read("clusters.json")
    pids, x, _ = summaries("esm3")
    records = read("go_audit.json")["models"]["esm3"]["per_feature"]
    ids = np.array([r["feature_id"] for r in records])
    if not np.array_equal(np.sort(ids), np.flatnonzero((x > 0).any(0))):
        raise ValueError("Active GO universe has changed")
    cats = {r["feature_id"]: r["category"] for r in read("cross_modal_complete.json")["per_feature"]}
    categories = np.array([cats[i] for i in ids])
    annotations = [{g["id"] for g in meta[p]["go_terms"] if g.get("id")} for p in pids]
    terms = {t: i for i, t in enumerate(sorted(set().union(*annotations)))}
    ri, ci = zip(*[(i, terms[t]) for i, row in enumerate(annotations) for t in row])
    membership = sparse.csr_matrix((np.ones(len(ri), dtype=np.int32), (ri, ci)),
                                   shape=(len(pids), len(terms)))
    bg = membership.getnnz(axis=1) > 0
    groups = np.array([clusters[p] for p in pids])
    order = np.random.default_rng(1204).permutation(np.unique(groups))
    blocks = np.array_split(order, 10)
    report = {"complete": False, "seed": 1204, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "scope": "Descriptive overlapping cluster omissions conditional on fixed categories; not confidence intervals.",
              "omissions": []}
    arrays = {"feature_ids": ids, "omission_cluster_order": order}
    for idx, held_out in enumerate([[], *blocks]):
        keep = bg & ~np.isin(groups, held_out)
        sizes, burden, outcomes, n_terms = counts(x[np.ix_(keep, ids)].T.copy(), membership[keep])
        rec, first, second = compare(ids, categories, sizes, burden, outcomes)
        if idx == 0:
            ref = read("go_category_balance.json")["pairs"]
            expected = [[p["enhanced_feature_id"], p["unclassified_feature_id"]] for p in ref]
            if (not np.array_equal(sizes, [r["n_study_proteins"] for r in records])
                    or not np.array_equal(outcomes, [r["n_terms_all_background_bh"] for r in records])
                    or first.tolist() != expected or second.tolist() != read("independent_go_review.json")["pairs"]):
                raise ValueError("Primary GO counts or either set of matches differ")
            report["original"] = rec
            report["full_cohort_reconstruction_checked"] = True
            expanded, alt1, alt2 = compare(ids, expanded_categories()[ids], sizes, burden, outcomes)
            report["expanded_category_sensitivity"] = expanded
            arrays.update(expanded_nearest=alt1, expanded_exact=alt2)
        else:
            report["omissions"].append(rec)
        rec.update(omitted_clusters=len(held_out), annotated_proteins=int(keep.sum()), terms=n_terms)
        for name, value in dict(sizes=sizes, burden=burden, counts=outcomes,
                                nearest=first, exact=second).items():
            arrays[f"{idx}_{name}"] = value
        print(idx, rec["annotated_proteins"], n_terms,
              [rec[k]["difference"] for k in ("raw", "size", "exact_burden")], flush=True)
        atomic_json(OUT / "go_cohort_sensitivity.json", report)
    report["ranges"] = {}
    for k in ("raw", "size", "exact_burden"):
        report["ranges"][k] = {}
        for key in report["original"][k]:
            v = np.array([r[k][key] for r in report["omissions"]])
            report["ranges"][k][key] = [v.min(axis=0).tolist(), v.max(axis=0).tolist()]
    path = OUT / "go_cohort_sensitivity.npz"
    np.savez_compressed(path, **arrays)
    report.update(complete=True, array_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    atomic_json(OUT / "go_cohort_sensitivity.json", report)


if __name__ == "__main__":
    main()
