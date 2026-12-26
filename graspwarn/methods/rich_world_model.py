"""Method 3 with richer forecasts (decision 14, 2026-12-26).

Same inputs, hidden size and planned-motion conditioning as the original world model. Two changes:
  channels  forecasts features.RICH_CHANNELS (cube xyz relative to the gripper, arm sag, finger gap)
  futures   M = 1 (one average future) or M = 2 (a "holds / falls" mixture over whole trajectories)

With M futures the network outputs a weight w_m and a mean trajectory mu_m for each. The spread is a
learned constant per future, step and channel. It does not depend on the input. Training minimises
    -log sum_m w_m prod_{step, channel} Normal(y | mu_m, sigma_m).
M = 1 can also be trained on plain squared error, where the spread is unused.

Score: expected largest predicted drop of the cube relative to the gripper (metres),
    score(t) = sum_m w_m max_j [ z_m(t) - z_m(t+j) ],  j = 1..H.
No success/failure labels are used anywhere, and futures are never told which one is "falls".
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..detector_base import Detector
from .features import N_FEATURES, RICH_CHANNELS
from .predictor import WINDOW
from .world_model import model_inputs

C = len(RICH_CHANNELS)
Z, SAG, GAP = (RICH_CHANNELS.index(n) for n in ("cube_rel_z", "sag", "finger_gap"))


class RichForecastMLP(nn.Module):
    def __init__(self, H: int, M: int, hidden: int = 64):
        super().__init__()
        self.H, self.M = H, M
        self.body = nn.Sequential(nn.Linear(WINDOW * N_FEATURES + 2 * H, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, M * (H + 1) * C)
        self.logit = nn.Linear(hidden, M)
        self.log_var = nn.Parameter(torch.zeros(M, H + 1, C))

    def forward(self, x):       # -> weights' logits (N, M), means (N, M, H+1, C), log-variances (M, H+1, C)
        h = self.body(x)
        return self.logit(h), self.mu(h).view(-1, self.M, self.H + 1, C), self.log_var.clamp(-10, 6)


def mixture_nll(out, y):
    """Mean negative log-likelihood per forecast number, up to the constant 0.5 log(2 pi)."""
    logit, mu, lv = out
    ll = -0.5 * (lv + (y[:, None] - mu) ** 2 / lv.exp()).sum((2, 3))         # (N, M), whole trajectory
    return -torch.logsumexp(torch.log_softmax(logit, 1) + ll, 1).mean() / y[0].numel()


def squared_error(out, y):
    _, mu, _ = out
    assert mu.shape[1] == 1, "squared error is only defined for one future"
    return ((mu[:, 0] - y) ** 2).mean()


def expected_drop(w: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """(N,) weighted average over futures of each future's largest cube drop. mu: (N, M, H+1, C)."""
    z = mu[..., Z]
    return (w * (z[..., :1] - z[..., 1:]).max(-1)).sum(1)


class RichWorldModel(Detector):
    """Streaming detector. Several nets are combined by averaging their scores, because the order of
    the futures is arbitrary in each net."""

    def __init__(self, H: int, M: int, nets=None, mean=None, std=None, tmean=None, tstd=None):
        self.H, self.M, self.name = H, M, f"rich_world_model_m{M}_h{H}"
        if nets is None:                      # untrained stand-in for the information-rule tests
            torch.manual_seed(0)
            nets = [RichForecastMLP(H, M)]
        self.nets = [n.eval() for n in nets]
        f32 = lambda v, default: np.asarray(default if v is None else v, np.float32)  # noqa: E731
        self.mean, self.std = f32(mean, np.zeros(N_FEATURES)), f32(std, np.ones(N_FEATURES))
        self.tmean, self.tstd = f32(tmean, np.zeros(C)), f32(tstd, np.ones(C))

    @torch.no_grad()
    def forecast(self, x: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per net: weights (N, M) and mean trajectories (N, M, H+1, C) in metres."""
        out = []
        for n in self.nets:
            logit, mu, _ = n(torch.from_numpy(x))
            out.append((torch.softmax(logit, 1).numpy(), mu.numpy() * self.tstd + self.tmean))
        return out

    def forecast_all(self, obs: dict):
        return self.forecast(model_inputs(obs, self.H, self.mean, self.std))

    def _scores(self, x):
        return np.mean([expected_drop(w, mu) for w, mu in self.forecast(x)], axis=0)

    def score(self, view):
        return float(self._scores(model_inputs(view, self.H, self.mean, self.std)[-1:])[0])

    def score_all(self, obs: dict) -> np.ndarray:
        """Batch path for speed; tests check it equals run_detector (the streaming path)."""
        return self._scores(model_inputs(obs, self.H, self.mean, self.std)).astype(float)

    def save(self, path):
        torch.save({"H": self.H, "M": self.M, "mean": self.mean, "std": self.std, "tmean": self.tmean,
                    "tstd": self.tstd, "states": [n.state_dict() for n in self.nets]}, path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, weights_only=False)
        nets = []
        for s in d["states"]:
            n = RichForecastMLP(d["H"], d["M"])
            n.load_state_dict(s)
            nets.append(n)
        return cls(d["H"], d["M"], nets, d["mean"], d["std"], d["tmean"], d["tstd"])
