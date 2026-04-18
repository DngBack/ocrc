from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TrainResult:
    final_loss: float
    epochs: int


class TabularMLP(nn.Module):
    """Small MLP for tabular/binary or multi-class classification."""

    def __init__(self, input_dim: int, num_classes: int = 2, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        epochs: int = 30,
        batch_size: int = 256,
        lr: float = 1e-3,
        device: Optional[str] = None,
        verbose: bool = False,
    ) -> TrainResult:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.to(device)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()
        ds = TensorDataset(
            torch.tensor(x, dtype=torch.float32, device=device),
            torch.tensor(y, dtype=torch.long, device=device),
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
        last = 0.0
        for ep in range(epochs):
            self.train()
            for xb, yb in loader:
                opt.zero_grad()
                logits = self(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()
                last = float(loss.detach().cpu())
            if verbose and (ep % 10 == 0 or ep == epochs - 1):
                print(f"epoch {ep+1}/{epochs} loss={last:.4f}")
        return TrainResult(final_loss=last, epochs=epochs)

    @torch.no_grad()
    def predict_proba(self, x: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        self.eval()
        device = next(self.parameters()).device
        outs = []
        n = x.shape[0]
        for i in range(0, n, batch_size):
            xb = torch.tensor(x[i : i + batch_size], dtype=torch.float32, device=device)
            logits = self(xb)
            p = torch.softmax(logits, dim=-1).cpu().numpy()
            outs.append(p)
        return np.concatenate(outs, axis=0)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        in_dim = self.net[0].in_features  # type: ignore[index]
        out_dim = self.net[-1].out_features  # type: ignore[index]
        hidden = self.net[0].out_features  # type: ignore[index]
        torch.save(
            {
                "state_dict": self.state_dict(),
                "input_dim": in_dim,
                "num_classes": out_dim,
                "hidden": hidden,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, input_dim: int | None = None, num_classes: int | None = None, hidden: int | None = None) -> "TabularMLP":
        path = Path(path)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        in_d = int(ckpt.get("input_dim", input_dim or 8))
        nc = int(ckpt.get("num_classes", num_classes or 2))
        h = int(ckpt.get("hidden", hidden or 64))
        m = cls(input_dim=in_d, num_classes=nc, hidden=h)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        return m
