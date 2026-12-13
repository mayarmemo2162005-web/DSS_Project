"""
test_dss_core.py - a quick check that dss_core.py gives the same numbers as the Breadfast PDF
and the Al-Noor Hospital test problem.
Run it with:  python test_dss_core.py
"""
import numpy as np

import dss_core as core

# ---- Breadfast: the numbers come from the lecture and the PDF ----
BF_X = [[35, 8, 90], [30, 7, 75], [45, 6, 95]]
BF_BENEFIT = [False, True, True]
BF_JUDG = {(0, 1): 1 / 2, (0, 2): 1 / 3, (1, 2): 1 / 2}
BF_SCORES = [[4, 5, 4], [5, 3, 1], [1, 1, 5]]

# ---- Al-Noor Hospital: the extra test problem ----
HO_X = [[400, 8, 7], [500, 9, 8], [300, 6, 9]]
HO_SCORES = [[3, 4, 2], [1, 5, 4], [5, 2, 5]]


def test_ahp():
    ahp = core.ahp_weights(core.build_ahp_matrix(3, BF_JUDG))
    assert np.allclose(ahp["weights"], [0.1638, 0.2973, 0.5390], atol=1e-4)
    assert abs(ahp["CR"] - 0.008) < 0.001 and ahp["consistent"]


def test_breadfast_topsis_and_decision_matrix():
    w = core.ahp_weights(core.build_ahp_matrix(3, BF_JUDG))["weights"]
    t = core.topsis(BF_X, w, BF_BENEFIT)
    assert np.allclose(t["C"], [0.778, 0.375, 0.536], atol=2e-3)
    assert list(t["rank"]) == [1, 3, 2]
    d = core.decision_matrix(BF_SCORES, core.normalize_manual_weights([2, 3, 5]))
    assert np.allclose(d["totals"], [4.30, 2.40, 3.00], atol=1e-3)
    assert list(d["rank"]) == [1, 3, 2]


def test_hospital():
    w = core.ahp_weights(core.build_ahp_matrix(3, BF_JUDG))["weights"]
    t = core.topsis(HO_X, w, BF_BENEFIT)
    assert np.allclose(t["C"], [0.3733, 0.5598, 0.5764], atol=1e-3)
    assert list(t["rank"]) == [3, 2, 1]
    d = core.decision_matrix(HO_SCORES, core.normalize_manual_weights([2, 3, 5]))
    assert np.allclose(d["totals"], [2.8, 3.7, 4.1], atol=1e-9)


def test_auto_scores():
    w = core.ahp_weights(core.build_ahp_matrix(3, BF_JUDG))["weights"]
    minmax = core.decision_matrix(core.auto_scores(BF_X, BF_BENEFIT, "minmax"), w)["totals"]
    ratio = core.decision_matrix(core.auto_scores(BF_X, BF_BENEFIT, "ratio"), w)["totals"]
    assert np.allclose(minmax, [4.243, 2.250, 3.156], atol=1e-3)
    assert np.allclose(ratio, [4.741, 4.247, 4.355], atol=1e-3)


def test_ties_share_the_same_rank():
    assert list(core.rank_descending([5, 5, 1])) == [1, 1, 3]


def test_explanations_are_generated():
    w = core.ahp_weights(core.build_ahp_matrix(3, BF_JUDG))["weights"]
    alts, crits = ["Bosta", "Mylerz", "Aramex"], ["Cost", "Speed", "Coverage"]
    t = core.topsis(BF_X, w, BF_BENEFIT)
    assert "Bosta" in core.explain_topsis(t, 0, alts, crits, w, BF_X, BF_BENEFIT)[0]
    d = core.decision_matrix(BF_SCORES, core.normalize_manual_weights([2, 3, 5]))
    assert "Bosta" in core.explain_dm(d, 0, BF_SCORES, alts, crits, [0.2, 0.3, 0.5])[0]


def test_invalid_input_is_rejected():
    bad_calls = (
        lambda: core.normalize_manual_weights([0, 0]),
        lambda: core.validate_names(["A", "A"], "alternative"),
        lambda: core.validate_names(["A", " "], "alternative"),
        lambda: core.topsis([[0, 1], [0, 2]], [0.5, 0.5], [True, True]),
        lambda: core.auto_scores([[0, 1], [2, 3]], [True, True], "ratio"),
    )
    for call in bad_calls:
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("A ValueError was expected")


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("OK  ", test.__name__)
    print("\nAll checks passed.")