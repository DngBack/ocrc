from __future__ import annotations

import numpy as np


def compute_augrc(
    scores: np.ndarray,
    losses: np.ndarray,
    *,
    num_thresholds: int = 50,
) -> float:
    """Average generalized risk curve over acceptance thresholds (η grid on scores).

    For each threshold on selector score, accept if score >= eta; generalized risk
    approximated as mean loss on accepted points (1/T sum a_t l_t style on filtered prefix).
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    ell = np.asarray(losses, dtype=np.float64).ravel()
    if s.size == 0:
        return 0.0
    qs = np.linspace(s.min(), s.max(), num_thresholds)
    risks = []
    for eta in qs:
        m = s >= eta
        if not np.any(m):
            risks.append(0.0)
        else:
            risks.append(float(np.mean(ell[m])))
    return float(np.mean(risks))
