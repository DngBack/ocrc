from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from oscrc.data.synthetic_stream import SplitData


@dataclass
class Cifar10CStreamConfig:
    seed: int = 0
    n_calib: int = 5000
    block_size: int = 2000
    severities: Tuple[int, ...] = (1, 2, 3, 4, 5)
    noise_std_base: float = 0.02


def _add_noise(x: np.ndarray, severity: int, rng: np.random.Generator, base: float) -> np.ndarray:
    std = base * float(severity)
    noise = rng.normal(0, std, size=x.shape).astype(np.float32)
    return np.clip(x + noise, 0.0, 1.0)


def build_cifar10c_like_stream(cfg: Cifar10CStreamConfig) -> SplitData:
    """CIFAR-10 test stream with block-wise increasing Gaussian corruption (proxy for CIFAR-10-C)."""
    try:
        import torchvision
        from torchvision import datasets, transforms
    except ImportError as e:  # pragma: no cover
        raise ImportError("torchvision required for CIFAR stream") from e

    rng = np.random.default_rng(cfg.seed)
    tfm = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.CIFAR10(root="./data", train=True, download=True, transform=tfm)
    test_ds = datasets.CIFAR10(root="./data", train=False, download=True, transform=tfm)

    def to_arrays(ds):
        xs, ys = [], []
        for i in range(len(ds)):
            im, y = ds[i]
            xs.append(np.asarray(im, dtype=np.float32).transpose(1, 2, 0))  # HWC
            ys.append(y)
        return np.stack(xs), np.array(ys, dtype=np.int64)

    x_tr, y_tr = to_arrays(train_ds)
    x_te, y_te = to_arrays(test_ds)

    # calib from train tail
    perm = rng.permutation(len(x_tr))
    cal_idx = perm[: cfg.n_calib]
    x_calib = x_tr[cal_idx].copy()
    y_calib = y_tr[cal_idx].copy()

    # stream from test with corruption blocks
    xs, ys, regimes = [], [], []
    regime_id = 0
    t = 0
    while t < len(x_te):
        sev = cfg.severities[regime_id % len(cfg.severities)]
        take = min(cfg.block_size, len(x_te) - t)
        xb = _add_noise(x_te[t : t + take], sev, rng, cfg.noise_std_base)
        xs.append(xb)
        ys.append(y_te[t : t + take])
        regimes.append(np.full(take, regime_id, dtype=np.int64))
        t += take
        regime_id += 1

    x_stream = np.concatenate(xs, axis=0)
    y_stream = np.concatenate(ys, axis=0)
    regime_ids = np.concatenate(regimes, axis=0)
    return SplitData(x_tr, y_tr, x_calib, y_calib, x_stream, y_stream, regime_ids)
