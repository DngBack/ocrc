from __future__ import annotations

from collections import deque
from typing import Any, List, Literal, Optional

import numpy as np
import pandas as pd

from oscrc.calibration.online_crc import CRCDecision, OnlineCRC, Method as CRCMethod
from oscrc.engine.logger import CSVLogger
from oscrc.models.wrappers import PredictorWrapper
from oscrc.monitoring.conformal_martingale import PowerMartingale
from oscrc.monitoring.drift_alarm import DriftAlarm
from oscrc.monitoring.safe_mode import SafeModeController
from oscrc.prediction_sets.class_threshold_set import class_threshold_set, true_label_miss_loss
from oscrc.selectors.confidence_selector import ConfidenceSelector, SelectorDecision
from oscrc.selectors.threshold_scheduler import AcceptanceThresholdScheduler

Method = Literal[
    "naive",
    "window",
    "strict",
    "weighted",
    "weighted_monitor",
    "oracle_regime",
    "aci_style",
    "no_selection",
]

History = List[dict[str, Any]]


def _nonconformity(probs: np.ndarray, y: int) -> float:
    p = np.asarray(probs, dtype=np.float64).ravel()
    py = float(p[int(y)])
    return 1.0 - py


def _conformal_p_value(subset: History, probs_t: np.ndarray, y_t: int) -> float:
    """Rank-based p-value from subset nonconformity scores vs current (with label)."""
    r_t = _nonconformity(probs_t, y_t)
    scores = np.array([_nonconformity(np.asarray(h["probs"]).ravel(), int(h["y"])) for h in subset], dtype=np.float64)
    n = scores.size
    if n == 0:
        return 0.5
    cnt = int(np.sum(scores >= r_t))
    return float((1 + cnt) / (n + 1))


def _crc_dispatch(method: Method) -> CRCMethod:
    if method == "no_selection":
        return "window"
    return method  # type: ignore[return-value]


class StreamRunner:
    def __init__(
        self,
        *,
        predictor: PredictorWrapper,
        selector: ConfidenceSelector,
        scheduler: AcceptanceThresholdScheduler,
        crc: OnlineCRC,
        method: Method,
        window_size: int,
        strict_min_size: int,
        strict_n_bins: int,
        weighted_decay: float,
        weighted_similarity_beta: float,
        martingale: Optional[PowerMartingale] = None,
        drift_alarm: Optional[DriftAlarm] = None,
        safe_mode: Optional[SafeModeController] = None,
        force_accept_warm_calib: bool = True,
        always_accept: bool = False,
        aci_gamma: float = 0.0,
        aci_window: int = 50,
    ):
        self.predictor = predictor
        self.selector = selector
        self.scheduler = scheduler
        self.crc = crc
        self.method = method
        self.window_size = window_size
        self.strict_min_size = strict_min_size
        self.strict_n_bins = strict_n_bins
        self.weighted_decay = weighted_decay
        self.weighted_similarity_beta = weighted_similarity_beta
        self.martingale = martingale
        self.drift_alarm = drift_alarm
        self.safe_mode = safe_mode
        self.force_accept_warm_calib = force_accept_warm_calib
        self.always_accept = bool(always_accept or method == "no_selection")
        self.aci_gamma = float(aci_gamma)
        self.aci_window = int(aci_window)
        self._aci_losses: deque[float] = deque(maxlen=self.aci_window)
        self.history: History = []
        self.logger = CSVLogger()

    def warm_start(self, x_calib: np.ndarray, y_calib: np.ndarray) -> None:
        """Seed calibration history with offline calibration points (regime_id=0)."""
        for i in range(x_calib.shape[0]):
            out = self.predictor(x_calib[i : i + 1])
            probs = out.probs[0]
            dec = self.selector.decide(probs, self.scheduler.eta)
            accepted = True if self.force_accept_warm_calib else dec.accepted
            self.history.append(
                {
                    "probs": probs.copy(),
                    "y": int(y_calib[i]),
                    "selector_score": float(dec.score if not self.force_accept_warm_calib else self.selector.score(probs)),
                    "safe_mode": False,
                    "accepted": accepted,
                    "regime_id": 0,
                }
            )

    def run(self, x_stream: np.ndarray, y_stream: np.ndarray, regime_ids: Optional[np.ndarray] = None) -> pd.DataFrame:
        if regime_ids is None:
            regime_ids = np.zeros(x_stream.shape[0], dtype=np.int64)
        use_monitor = self.method == "weighted_monitor" and self.martingale is not None
        alarm_flag = False
        mval = 1.0
        p_val = float("nan")

        for t in range(x_stream.shape[0]):
            x = x_stream[t : t + 1]
            y = int(y_stream[t])
            regime_id = int(regime_ids[t])
            if self.safe_mode:
                self.safe_mode.step()
            out = self.predictor(x)
            probs = out.probs[0]
            eta = self.scheduler.eta
            dec = self.selector.decide(probs, eta)
            if self.always_accept:
                dec = SelectorDecision(True, dec.score, dec.eta)
            safe_active = bool(self.safe_mode.active) if self.safe_mode else False

            if not dec.accepted:
                st = self.scheduler.update(False, None)
                self.logger.log(
                    {
                        "t": t,
                        "method": self.method,
                        "accepted": False,
                        "selector_score": dec.score,
                        "eta_t": st.eta,
                        "lambda_t": float("nan"),
                        "loss": float("nan"),
                        "set_size": float("nan"),
                        "subset_size": 0,
                        "ess": float("nan"),
                        "subset_avg_recency": float("nan"),
                        "subset_avg_similarity": float("nan"),
                        "weight_concentration": float("nan"),
                        "martingale_value": mval,
                        "alarm": alarm_flag,
                        "safe_mode": safe_active,
                        "regime_id": regime_id,
                        "used_fallback_subset": False,
                        "p_value": p_val,
                        "weighted_miss_aux": float("nan"),
                        "alpha_effective": float(self.crc.alpha),
                    }
                )
                continue

            meta = {
                "selector_score": dec.score,
                "safe_mode": safe_active,
                "regime_id": regime_id,
            }
            cap = self.safe_mode.safe_lambda_cap() if self.safe_mode else None

            alpha_eff: Optional[float] = None
            if self.method == "aci_style" and self.aci_gamma > 0 and len(self._aci_losses) > 0:
                rb = float(np.mean(self._aci_losses))
                alpha_eff = min(0.5, float(self.crc.alpha + self.aci_gamma * max(0.0, rb - self.crc.alpha)))

            decision: CRCDecision = self.crc.choose_lambda(
                self.history,
                meta,
                _crc_dispatch(self.method),
                window_size=self.window_size,
                strict_min_size=self.strict_min_size,
                strict_n_bins=self.strict_n_bins,
                weighted_decay=self.weighted_decay,
                weighted_similarity_beta=self.weighted_similarity_beta,
                safe_lambda_cap=cap,
                alpha_effective=alpha_eff,
            )
            lam = decision.lam
            pset = class_threshold_set(probs, lam)
            loss = true_label_miss_loss(probs, y, lam)
            n1 = max(1, sum(1 for h in self.history if int(h["y"]) == 1))
            n0 = max(1, sum(1 for h in self.history if int(h["y"]) == 0))
            w0, w1 = 1.0 / n0, 1.0 / n1
            aux = loss * (w1 if y == 1 else w0) / (w0 + w1) * 2.0

            subset_for_p = self.history[-self.window_size :] if len(self.history) else []
            if use_monitor and len(subset_for_p) > 0:
                p_val = _conformal_p_value(subset_for_p, probs, y)
                mval = self.martingale.update(p_val)  # type: ignore[union-attr]
                if self.drift_alarm and self.drift_alarm.check(mval):
                    alarm_flag = True
                    if self.safe_mode:
                        self.safe_mode.on_alarm()
                        self.scheduler.boost(self.safe_mode.eta_boost)

            st = self.scheduler.update(True, loss)
            self._aci_losses.append(float(loss))

            self.history.append(
                {
                    "probs": probs.copy(),
                    "y": y,
                    "selector_score": dec.score,
                    "safe_mode": bool(self.safe_mode.active) if self.safe_mode else False,
                    "accepted": True,
                    "regime_id": regime_id,
                }
            )

            self.logger.log(
                {
                    "t": t,
                    "method": self.method,
                    "accepted": True,
                    "selector_score": dec.score,
                    "eta_t": st.eta,
                    "lambda_t": lam,
                    "loss": loss,
                    "set_size": len(pset),
                    "subset_size": decision.subset_size,
                    "ess": decision.ess,
                    "subset_avg_recency": decision.subset_avg_recency,
                    "subset_avg_similarity": decision.subset_avg_similarity,
                    "weight_concentration": decision.weight_concentration,
                    "martingale_value": mval,
                    "alarm": alarm_flag,
                    "safe_mode": bool(self.safe_mode.active) if self.safe_mode else False,
                    "regime_id": regime_id,
                    "used_fallback_subset": decision.used_fallback,
                    "p_value": p_val,
                    "weighted_miss_aux": aux,
                    "alpha_effective": float(alpha_eff if alpha_eff is not None else self.crc.alpha),
                }
            )

        return self.logger.to_frame()
