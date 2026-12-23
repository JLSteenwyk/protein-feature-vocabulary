"""Public regression checks for held-out activating-protein overlap."""
import numpy as np

from revision.exploratory.activation_overlap import overlap


def test_overlap_excludes_empty_unions_but_keeps_one_sided_activity():
    left = np.array([[0, 1, 1, 1], [0, 0, 1, 0], [0, 0, 0, 0]], dtype=bool)
    right = np.array([[0, 0, 1, 1], [0, 0, 0, 0], [0, 0, 1, 0]], dtype=bool)
    result = overlap.agreement(left, right)
    np.testing.assert_allclose(result, [np.nan, 0, 1 / 3, 1], equal_nan=True)
    assert overlap.distribution(result)["n"] == 3


def test_length_bins_merge_only_final_groups_smaller_than_25():
    for n, sizes in [(24, [24]), (74, [74]), (75, [50, 25]), (124, [50, 74])]:
        lengths = np.arange(n)[::-1] // 2
        groups = overlap.length_bins(lengths)
        assert [len(g) for g in groups] == sizes
        np.testing.assert_array_equal(np.concatenate(groups), np.argsort(lengths, kind="stable"))


def test_shuffle_keeps_length_strata_and_uses_only_representatives(monkeypatch):
    monkeypatch.setattr(overlap, "SHUFFLES", 5)
    lengths = np.arange(101)
    left = np.column_stack([lengths < 50, lengths >= 50])
    right = left.copy()
    right[-1] = ~left[-1]
    # Each feature is constant within each length bin of the chosen representatives.
    result = overlap.conditional_shuffle(left, right, lengths, np.arange(100), seed=2288)
    assert result["n_proteins"] == 100 and result["n_bins"] == 2
    assert result["J"]["quartiles"] == [1, 1, 1]
    assert result["null_median_J_min_mean_max"] == [1, 1, 1]
