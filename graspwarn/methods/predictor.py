"""Method 2: direct failure predictor (decision 5, 2026-12-05).

Learns P(this attempt ends in a slip or miss | everything sensed so far). Two encoders over the
same per-step features (methods/features.py), compared against each other:
  B  WindowMLP: the last WINDOW steps (500 ms), flattened, through a 2-layer MLP (~14k params).
  C  GRU:       reads the whole history step by step (hidden 48, ~10k params).
Training target (choice A): every step in the scoring window gets the attempt's final outcome.

A trained detector is an ensemble of the 5 cross-validation fold models (average probability).
Input scaling (mean/std) comes from training rows only and is stored with the weights.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..detector_base import Detector
from .features import N_FEATURES, step_features

WINDOW = 10
CLIP = 5.0          # normalized features are clipped to +/- CLIP standard deviations
STD_FLOOR = 1e-3    # features that are (nearly) constant in the scoring window don't get blown up


def fit_scaling(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean/std from TRAINING rows inside the scoring window (the steps the score is judged on)."""
    return rows.mean(0).astype(np.float32), np.maximum(rows.std(0), STD_FLOOR).astype(np.float32)


def normalize(F: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.clip((F - mean) / std, -CLIP, CLIP).astype(np.float32)


def windows(F: np.ndarray, w: int = WINDOW) -> np.ndarray:
    """(T, F) -> (T, w*F): row t holds rows t-w+1..t, padded by repeating row 0. Causal."""
    idx = np.clip(np.arange(len(F))[:, None] + np.arange(-w + 1, 1)[None, :], 0, None)
    return F[idx].reshape(len(F), -1)


class WindowMLP(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(WINDOW * N_FEATURES, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):            # x: (..., T, F) normalized per-step features
        return self.net(windows_torch(x)).squeeze(-1)


def windows_torch(x: torch.Tensor, w: int = WINDOW) -> torch.Tensor:
    T = x.shape[-2]
    idx = torch.clamp(torch.arange(T)[:, None] + torch.arange(-w + 1, 1)[None, :], min=0)
    return x[..., idx, :].flatten(-2)


class GRUNet(nn.Module):
    def __init__(self, hidden: int = 48):
        super().__init__()
        self.gru = nn.GRU(N_FEATURES, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, h=None, return_state=False):   # x: (B, T, F)
        out, h = self.gru(x, h)
        y = self.head(out).squeeze(-1)
        return (y, h) if return_state else y


ARCHS = {"mlp": WindowMLP, "gru": GRUNet}


class FailurePredictor(Detector):
    """Streaming detector wrapping an ensemble of trained nets. Score = mean predicted P(failure)."""

    def __init__(self, arch: str, nets: list[nn.Module] | None = None,
                 mean: np.ndarray | None = None, std: np.ndarray | None = None):
        self.arch, self.name = arch, f"failure_predictor_{arch}"
        if nets is None:                      # untrained stand-in (used by the information-rule tests)
            torch.manual_seed(0)
            nets = [ARCHS[arch]()]
        self.nets = [n.eval() for n in nets]
        self.mean = np.zeros(N_FEATURES, np.float32) if mean is None else mean.astype(np.float32)
        self.std = np.ones(N_FEATURES, np.float32) if std is None else std.astype(np.float32)
        self.reset()

    def _norm(self, F):
        return torch.from_numpy(normalize(F, self.mean, self.std))

    def reset(self):
        self._h = [None] * len(self.nets)     # GRU hidden state per net, carried across steps
        self._n = 0                           # number of steps already consumed

    @torch.no_grad()
    def score(self, view):
        F = step_features(view)
        if self.arch == "mlp":
            x = self._norm(F[-WINDOW:])[None]
            p = [torch.sigmoid(n(x))[0, -1].item() for n in self.nets]
        else:                                 # feed only the new rows; the hidden state holds the past
            x = self._norm(F[self._n:])[None]
            p = []
            for i, n in enumerate(self.nets):
                y, self._h[i] = n(x, self._h[i], return_state=True)
                p.append(torch.sigmoid(y[0, -1]).item())
            self._n = len(F)
        return float(np.mean(p))

    @torch.no_grad()
    def score_all(self, obs: dict) -> np.ndarray:
        """Batch path for speed; tests check it equals run_detector (the streaming path)."""
        x = self._norm(step_features(obs))[None]
        return np.mean([torch.sigmoid(n(x))[0].numpy() for n in self.nets], axis=0).astype(float)

    def save(self, path):
        torch.save({"arch": self.arch, "mean": self.mean, "std": self.std,
                    "states": [n.state_dict() for n in self.nets]}, path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, weights_only=False)
        nets = []
        for s in d["states"]:
            n = ARCHS[d["arch"]]()
            n.load_state_dict(s)
            nets.append(n)
        return cls(d["arch"], nets, d["mean"], d["std"])
