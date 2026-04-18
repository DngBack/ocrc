from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class CifarResNet18(nn.Module):
    """ResNet18 with CIFAR-friendly stem (3x3 stride 1, no initial maxpool)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        from torchvision.models import resnet18

        m = resnet18(weights=None)
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        self.backbone = m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        epochs: int = 5,
        batch_size: int = 128,
        lr: float = 0.1,
        device: Optional[str] = None,
        verbose: bool = False,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.to(device)
        opt = torch.optim.SGD(self.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        xt = torch.tensor(np.transpose(x, (0, 3, 1, 2)), dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.long)
        ds = TensorDataset(xt, yt)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)
        loss_fn = nn.CrossEntropyLoss()
        for ep in range(epochs):
            self.train()
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                opt.zero_grad()
                logits = self(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()
            sched.step()
            if verbose:
                print(f"epoch {ep+1}/{epochs} done")

    @torch.no_grad()
    def predict_proba(self, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
        self.eval()
        device = next(self.parameters()).device
        outs = []
        n = x.shape[0]
        xt = np.transpose(x, (0, 3, 1, 2))
        for i in range(0, n, batch_size):
            xb = torch.tensor(xt[i : i + batch_size], dtype=torch.float32, device=device)
            logits = self(xb)
            p = torch.softmax(logits, dim=-1).cpu().numpy()
            outs.append(p)
        return np.concatenate(outs, axis=0)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path, num_classes: int = 10) -> "CifarResNet18":
        m = cls(num_classes=num_classes)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        return m
