import numpy as np

from oscrc.calibration.online_crc import OnlineCRC


def _entry(p0, y):
    return {"probs": np.array([p0, 1 - p0]), "y": y, "selector_score": float(p0), "safe_mode": False}


def test_choose_lambda_in_grid():
    hist = [_entry(0.9, 0), _entry(0.85, 0), _entry(0.2, 1), _entry(0.25, 1)]
    crc = OnlineCRC(alpha=0.25, lambda_grid=[0.1, 0.3, 0.5, 0.7])
    dec = crc.choose_lambda(
        hist,
        {"selector_score": 0.5, "safe_mode": False},
        "naive",
        window_size=10,
        strict_min_size=2,
        strict_n_bins=4,
        weighted_decay=0.99,
        weighted_similarity_beta=1.0,
    )
    assert dec.lam in crc.lambda_grid.tolist()
