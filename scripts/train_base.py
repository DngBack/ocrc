from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import sys

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from oscrc.data.cifar10c_stream import Cifar10CStreamConfig, build_cifar10c_like_stream
from oscrc.data.electricity_stream import ElectricityConfig, build_electricity_stream
from oscrc.data.synthetic_stream import SyntheticStreamBuilder, SyntheticStreamConfig
from oscrc.models.image_resnet import CifarResNet18
from oscrc.models.tabular_mlp import TabularMLP
from oscrc.utils.config import load_yaml
from oscrc.utils.repro import set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    out_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    exp = cfg.get("experiment_name", "exp")
    out_dir = out_root / exp
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out_dir / "config.yaml")

    dtype = cfg.get("data", {}).get("type", "synthetic")

    if dtype == "synthetic":
        scfg = SyntheticStreamConfig(
            seed=seed,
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
        model_cfg = cfg["model"]
        m = TabularMLP(
            input_dim=data.x_train.shape[1],
            num_classes=int(model_cfg.get("num_classes", 2)),
            hidden=int(model_cfg.get("hidden", 64)),
        )
        m.fit(
            data.x_train,
            data.y_train,
            epochs=int(model_cfg.get("train_epochs", 30)),
            batch_size=int(model_cfg.get("batch_size", 256)),
            lr=float(model_cfg.get("lr", 1e-3)),
            verbose=True,
        )
        m.save(out_dir / "model.pt")
        meta = {"data": "synthetic", "input_dim": data.x_train.shape[1], "num_classes": int(model_cfg.get("num_classes", 2))}

    elif dtype == "electricity":
        ecfg = ElectricityConfig(seed=seed, train_frac=float(cfg["data"].get("train_frac", 0.1)), calib_frac=float(cfg["data"].get("calib_frac", 0.1)))
        data = build_electricity_stream(ecfg)
        model_cfg = cfg["model"]
        m = TabularMLP(
            input_dim=data.x_train.shape[1],
            num_classes=int(model_cfg.get("num_classes", len(set(data.y_train.tolist())))),
            hidden=int(model_cfg.get("hidden", 64)),
        )
        m.fit(
            data.x_train,
            data.y_train,
            epochs=int(model_cfg.get("train_epochs", 25)),
            batch_size=int(model_cfg.get("batch_size", 256)),
            lr=float(model_cfg.get("lr", 1e-3)),
            verbose=True,
        )
        m.save(out_dir / "model.pt")
        meta = {"data": "electricity", "input_dim": data.x_train.shape[1], "num_classes": int(model_cfg.get("num_classes", 2))}

    elif dtype == "cifar10c":
        cc = Cifar10CStreamConfig(
            seed=seed,
            n_calib=int(cfg["data"].get("n_calib", 5000)),
            block_size=int(cfg["data"].get("block_size", 2000)),
            severities=tuple(int(x) for x in cfg["data"].get("severities", [1, 2, 3, 4, 5])),
            noise_std_base=float(cfg["data"].get("noise_std_base", 0.02)),
        )
        data = build_cifar10c_like_stream(cc)
        model_cfg = cfg["model"]
        m = CifarResNet18(num_classes=int(model_cfg.get("num_classes", 10)))
        m.fit(
            data.x_train,
            data.y_train,
            epochs=int(model_cfg.get("train_epochs", 5)),
            batch_size=int(model_cfg.get("batch_size", 128)),
            lr=float(model_cfg.get("lr", 0.1)),
            verbose=True,
        )
        m.save(out_dir / "model.pt")
        meta = {"data": "cifar10c", "num_classes": int(model_cfg.get("num_classes", 10))}

    else:
        raise ValueError(f"Unknown data.type={dtype}")

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote model and meta to {out_dir}")


if __name__ == "__main__":
    main()
