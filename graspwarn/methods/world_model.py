"""Method 3: action-conditioned world model (decisions 5 and 7, 2026-12-06).

Same inputs and size as method 2's window MLP (the last 500 ms of the shared per-step features),
plus the robot's PLANNED motion for the next H steps (features.plan_ahead). It is trained to forecast
the tracked cube position relative to the gripper at t, t+1, ..., t+H (choice 1A: noisy tracked
positions as targets, not the simulator's exact ones). It never sees success/failure labels.

Score (choice 3A): the largest predicted drop of the cube relative to the gripper within the forecast,
    score(t) = max_j  [ z_hat(t) - z_hat(t+j) ],  j = 1..H   (metres)
where z_hat(t) is the model's own denoised estimate of the current relative height.
Horizons compared (choice 2): H = 5, 10, 20 steps (250 ms, 500 ms, 1 s).
""" 
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..detector_base import Detector
from .features import N_FEATURES, cube_rel, plan_ahead, step_features
from .predictor import WINDOW, normalize, windows


class ForecastMLP(nn.Module):
    def __init__(self, H: int, hidden: int = 64):
        super().__init__()
        self.H = H
        self.net = nn.Sequential(nn.Linear(WINDOW * N_FEATURES + 2 * H, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3 * (H + 1)))

    def forward(self, x):            # x: (N, WINDOW*F + 2H) -> (N, H+1, 3) normalized forecast
        return self.net(x).view(-1, self.H + 1, 3)


def model_inputs(obs: dict, H: int, mean, std) -> np.ndarray:
    """(T, WINDOW*F + 2H) inputs for every step of a prefix/observation. Row t is causal."""
    return np.concatenate([windows(normalize(step_features(obs), mean, std)), plan_ahead(obs, H)], axis=1)


class WorldModel(Detector):
    """Streaming detector: ensemble-average forecast -> largest predicted relative drop."""

    def __init__(self, H: int, nets: list[nn.Module] | None = None, mean=None, std=None,
                 tmean=None, tstd=None):
        self.H, self.name = H, f"world_model_h{H}"
        if nets is None:                      # untrained stand-in for the information-rule tests
            torch.manual_seed(0)
            nets = [ForecastMLP(H)]
        self.nets = [n.eval() for n in nets]
        self.mean = np.zeros(N_FEATURES, np.float32) if mean is None else np.asarray(mean, np.float32)
        self.std = np.ones(N_FEATURES, np.float32) if std is None else np.asarray(std, np.float32)
        self.tmean = np.zeros(3, np.float32) if tmean is None else np.asarray(tmean, np.float32)
        self.tstd = np.ones(3, np.float32) if tstd is None else np.asarray(tstd, np.float32)

    @torch.no_grad()
    def forecast(self, x: np.ndarray) -> np.ndarray:
        """(N, H+1, 3) forecast of cube-minus-gripper position, metres."""
        y = np.mean([n(torch.from_numpy(x)).numpy() for n in self.nets], axis=0)
        return y * self.tstd + self.tmean

    def _scores(self, x):
        z = self.forecast(x)[:, :, 2]
        return (z[:, :1] - z[:, 1:]).max(1)

    def score(self, view):
        return float(self._scores(model_inputs(view, self.H, self.mean, self.std)[-1:])[0])

    def score_all(self, obs: dict) -> np.ndarray:
        """Batch path for speed; tests check it equals run_detector (the streaming path)."""
        return self._scores(model_inputs(obs, self.H, self.mean, self.std)).astype(float)

    def save(self, path):
        torch.save({"H": self.H, "mean": self.mean, "std": self.std, "tmean": self.tmean,
                    "tstd": self.tstd, "states": [n.state_dict() for n in self.nets]}, path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, weights_only=False)
        nets = []
        for s in d["states"]:
            n = ForecastMLP(d["H"])
            n.load_state_dict(s)
            nets.append(n)
        return cls(d["H"], nets, d["mean"], d["std"], d["tmean"], d["tstd"])
