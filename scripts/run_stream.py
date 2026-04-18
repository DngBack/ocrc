from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import sys

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from oscrc.calibration.online_crc import OnlineCRC
from oscrc.data.cifar10c_stream import Cifar10CStreamConfig, build_cifar10c_like_stream
from oscrc.data.electricity_stream import ElectricityConfig, build_electricity_stream
from oscrc.data.synthetic_stream import SyntheticStreamBuilder, SyntheticStreamConfig
from oscrc.engine.stream_runner import StreamRunner
from oscrc.models.image_resnet import CifarResNet18
from oscrc.models.tabular_mlp import TabularMLP
from oscrc.models.wrappers import PredictorWrapper
from oscrc.monitoring.conformal_martingale import PowerMartingale
from oscrc.monitoring.drift_alarm import DriftAlarm
from oscrc.monitoring.safe_mode import SafeModeController
from oscrc.selectors.confidence_selector import ConfidenceSelector
from oscrc.selectors.threshold_scheduler import AcceptanceThresholdScheduler
from oscrc.utils.config import load_yaml
from oscrc.utils.repro import set_seed


def _load_data_and_model(cfg: dict, meta_path: Path):
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    dtype = meta["data"]
    if dtype == "synthetic":
        scfg = SyntheticStreamConfig(
            seed=int(cfg.get("seed", 0)),
            dim=int(cfg["data"].get("dim", 8)),
            n_train=int(cfg["data"].get("n_train", 4000)),
            n_calib=int(cfg["data"].get("n_calib", 1500)),
            n_stream=int(cfg["data"].get("n_stream", 5000)),
            drift_period=int(cfg["data"].get("drift_period", 800)),
            shift_strength=float(cfg["data"].get("shift_strength", 1.2)),
            label_shift_strength=float(cfg["data"].get("label_shift_strength", 0.8)),
            concept_rotation_deg=float(cfg["data"].get("concept_rotation_deg", 25.0)),
            noise_std=float(cfg["data"].get("noise_std", 0.35)),
            enable_covariate_drift=bool(cfg["data"].get("enable_covariate_drift", True)),
            enable_label_shift=bool(cfg["data"].get("enable_label_shift", True)),
            enable_concept_drift=bool(cfg["data"].get("enable_concept_drift", True)),
            drift_mode=str(cfg["data"].get("drift_mode", "full")),
        )
        data = SyntheticStreamBuilder(scfg).build()
        m = TabularMLP.load(meta_path.parent / "model.pt")
        pred = PredictorWrapper(m)
    elif dtype == "electricity":
        ecfg = ElectricityConfig(
            seed=int(cfg.get("seed", 0)),
            train_frac=float(cfg["data"].get("train_frac", 0.1)),
            calib_frac=float(cfg["data"].get("calib_frac", 0.1)),
        )
        data = build_electricity_stream(ecfg)
        m = TabularMLP.load(meta_path.parent / "model.pt")
        pred = PredictorWrapper(m)
    elif dtype == "cifar10c":
        cc = Cifar10CStreamConfig(
            seed=int(cfg.get("seed", 0)),
            n_calib=int(cfg["data"].get("n_calib", 5000)),
            block_size=int(cfg["data"].get("block_size", 2000)),
            severities=tuple(int(x) for x in cfg["data"].get("severities", [1, 2, 3, 4, 5])),
            noise_std_base=float(cfg["data"].get("noise_std_base", 0.02)),
        )
        data = build_cifar10c_like_stream(cc)
        m = CifarResNet18.load(meta_path.parent / "model.pt", num_classes=int(meta.get("num_classes", 10)))
        pred = PredictorWrapper(m)
    else:
        raise ValueError(f"Unknown meta.data={dtype}")
    return data, pred


def _build_runner(cfg: dict, method: str, pred: PredictorWrapper):
    stream = cfg["stream"]
    cal = cfg["calibration"]
    mon = cfg.get("monitoring", {})
    selector = ConfidenceSelector(score_type=stream.get("score_type", "max_softmax"))
    scheduler = AcceptanceThresholdScheduler(
        float(stream.get("eta_init", 0.35)),
        window=int(stream.get("scheduler_window", 200)),
        risk_high=float(stream.get("scheduler_risk_high", 0.15)),
        increase_on_high_risk=float(stream.get("scheduler_increase", 0.02)),
        decay=float(stream.get("scheduler_decay", 0.001)),
    )
    crc = OnlineCRC(float(cal["alpha"]), list(cal["lambda_grid"]))
    martingale = PowerMartingale(beta=float(mon.get("martingale_beta", 0.05))) if method == "weighted_monitor" else None
    drift = (
        DriftAlarm(float(mon.get("alarm_threshold", 50.0)), min_updates=int(mon.get("alarm_min_updates", 30)))
        if method == "weighted_monitor"
        else None
    )
    safe = (
        SafeModeController(
            eta_boost=float(mon.get("safe_eta_boost", 0.08)),
            lambda_cap=float(mon.get("safe_lambda_cap", 0.35)),
            cooldown=int(mon.get("safe_cooldown", 120)),
        )
        if method == "weighted_monitor"
        else None
    )
    return StreamRunner(
        predictor=pred,
        selector=selector,
        scheduler=scheduler,
        crc=crc,
        method=method,  # type: ignore[arg-type]
        window_size=int(cal.get("window_size", 400)),
        strict_min_size=int(cal.get("strict_min_size", 80)),
        strict_n_bins=int(cal.get("strict_n_bins", 8)),
        weighted_decay=float(cal.get("weighted_decay", 0.995)),
        weighted_similarity_beta=float(cal.get("weighted_similarity_beta", 2.0)),
        martingale=martingale,
        drift_alarm=drift,
        safe_mode=safe,
        always_accept=(method == "no_selection"),
        aci_gamma=float(stream.get("aci_gamma", 0.0)),
        aci_window=int(stream.get("aci_window", 50)),
    )


ALL_METHODS = [
    "naive",
    "window",
    "strict",
    "weighted",
    "weighted_monitor",
    "oracle_regime",
    "aci_style",
    "no_selection",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--method", type=str, default="naive")
    args = ap.parse_args()
    cfg_path = Path(args.config)
    cfg = load_yaml(cfg_path)
    set_seed(int(cfg.get("seed", 0)))

    out_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    exp = cfg.get("experiment_name", "exp")
    exp_dir = out_root / exp
    meta_path = exp_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}; run scripts/train_base.py first")

    data, pred = _load_data_and_model(cfg, meta_path)
    methods = ALL_METHODS if args.method == "all" else [args.method]

    for method in methods:
        runner = _build_runner(cfg, method, pred)
        runner.warm_start(data.x_calib, data.y_calib)
        df = runner.run(data.x_stream, data.y_stream, data.regime_ids)
        out_m = exp_dir / method
        out_m.mkdir(parents=True, exist_ok=True)
        shutil.copy(cfg_path, out_m / "config_snapshot.yaml")
        runner.logger.save(out_m / "stream_log.csv")
        print(f"Saved {out_m / 'stream_log.csv'}")


if __name__ == "__main__":
    main()
