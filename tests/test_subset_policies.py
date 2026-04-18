from oscrc.calibration.subset_policy_window import select_window
from oscrc.calibration.subset_policy_weighted import select_weighted


def _hist(n):
    return [{"selector_score": float(i), "safe_mode": False, "y": 0, "probs": __import__("numpy").array([0.5, 0.5])} for i in range(n)]


def test_select_window_last_w():
    h = _hist(10)
    idx, w = select_window(h, {}, 3)
    assert idx == [7, 8, 9]
    assert w is None


def test_select_weighted_recency():
    h = _hist(5)
    idx, w = select_weighted(h, {"selector_score": 2.0}, decay=0.9, similarity_beta=0.0)
    assert len(idx) == 5
    assert w[-1] >= w[0]
