"""Reproduce the GO contrasts with published inputs; do not infer paired categories."""
from collections import Counter
import json

import numpy as np
from scipy import sparse

from check_go_cohort_sensitivity import counts, compare
from common import ROOT, RESULTS, OUT, summaries
from probe_checkpoint import atomic_json


def recorded_labels(features, selected):
    mapping = {"untested": "inactive", "invariant": "unclassified",
               "enhanced": "enhanced", "suppressed": "suppressed"}
    indexed = {row["feature_id"] - 1: mapping[row["cross_modal_category"]] for row in features}
    if len(indexed) != len(features) or sorted(indexed) != sorted(selected):
        raise ValueError("Published and sequence-active feature IDs differ")
    return np.asarray([indexed[i] for i in selected])


def main():
    data = json.loads((ROOT / "data/eval_expanded/metadata.json").read_text())
    legacy = json.loads((RESULTS / "decoder_pca.json").read_text())["feature_metadata"]
    proteins, x, _ = summaries("esm3")
    features = np.flatnonzero(x.max(axis=0) > 0)
    go = json.loads((OUT / "go_audit.json").read_text())["models"]["esm3"]["per_feature"]
    order = np.asarray([r["feature_id"] for r in go])
    np.testing.assert_array_equal(features, np.sort(order))
    labels = recorded_labels(legacy, order)
    entries = [(i, term) for i, p in enumerate(proteins)
               for term in sorted({g["id"] for g in data[p]["go_terms"] if g.get("id")})]
    rows, terms = zip(*entries)
    names, cols = np.unique(terms, return_inverse=True)
    membership = sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)),
                                   shape=(len(proteins), len(names)))
    bg = np.flatnonzero(membership.getnnz(axis=1))
    sizes, burden, observed, n = counts(x[np.ix_(bg, order)].T.copy(), membership[bg])
    np.testing.assert_array_equal(sizes, [r["n_study_proteins"] for r in go])
    np.testing.assert_array_equal(observed, [r["n_terms_all_background_bh"] for r in go])
    table, first, second = compare(order, labels, sizes, burden, observed)
    output = {
        "scope": "Conditional on the v1 category labels after ID conversion; not paired inference.",
        "categories": dict(Counter(labels.tolist())), "background": len(bg), "terms": n, "comparisons": table,
        "nearest": first.tolist(), "exact_burden": second.tolist(),
    }
    atomic_json(OUT / "public_go_replay.json", output)
    print(json.dumps(table, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
