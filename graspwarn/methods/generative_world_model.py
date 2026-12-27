"""Generative world model, small DreamZero-style (decision 13, 2026-12-27), by flow matching.

Same inputs and forecast signals as the richer world model (features.RICH_CHANNELS at t..t+H), but instead
of one or two fixed trajectories it generates as many futures as we ask for.

Training: draw noise e ~ N(0, I), a real future y and a time s in [0, 1]. The network v learns the
direction from noise to data at the point between them:  | v(s e->y, s, inputs) - (y - e) |^2.
Generating: start from noise and follow v from s = 0 to 1 in N_ODE small steps.

Scores (mode), from N_FUTURES futures started from the same fixed noise at every step:
  drop    average over futures of the largest cube drop, metres (the candidate; same rule as M = 2)
  share   share of futures that drop more than drop_cm (diagnostic)
Outcome labels are never used. Outside the scoring window scores are 0.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..detector_base import Detector
from ..evaluate import DEADLINE_STEP, WINDOW_START
from .features import N_FEATURES, RICH_CHANNELS
from .predictor import WINDOW
from .world_model import model_inputs

C, Z = len(RICH_CHANNELS), RICH_CHANNELS.index("cube_rel_z")
N_FUTURES, N_ODE, NOISE_SEED = 64, 20, 0


class FlowNet(nn.Module):
    def __init__(self, H: int, hidden: int = 128):
        super().__init__()
        self.H, self.n_in, n_y = H, WINDOW * N_FEATURES + 2 * H, (H + 1) * C
        self.cond = nn.Sequential(nn.Linear(self.n_in, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.net = nn.Sequential(nn.Linear(n_y + 7 + 64, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_y))

    def velocity(self, y, s, h):        # y: (N, H+1, C), s: (N, 1), h: (N, 64)
        w = s * torch.tensor([1.0, 2.0, 4.0]) * np.pi
        return self.net(torch.cat([y.flatten(1), s, w.sin(), w.cos(), h], 1)).view_as(y)


def flow_loss(net, x, y, e=None, s=None):
    e = torch.randn_like(y) if e is None else e
    s = torch.rand(len(y), 1) if s is None else s
    between = (1 - s[..., None]) * e + s[..., None] * y
    return ((net.velocity(between, s, net.cond(x)) - (y - e)) ** 2).mean()


@torch.no_grad()
def generate(net, x: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """x: (N, n_in), noise: (K, H+1, C) -> K futures per row, (N, K, H+1, C), normalized units."""
    N, K = len(x), len(noise)
    h = net.cond(x).repeat_interleave(K, 0)
    y = noise.repeat(N, 1, 1)
    for i in range(N_ODE):
        y = y + net.velocity(y, torch.full((N * K, 1), (i + 0.5) / N_ODE), h) / N_ODE
    return y.view(N, K, net.H + 1, C)


class GenerativeWorldModel(Detector):
    def __init__(self, H: int, net=None, mean=None, std=None, tmean=None, tstd=None, mode="drop", drop_cm=3.0):
        assert mode in ("drop", "share")
        if net is None:                             # untrained stand-in for the information-rule tests
            torch.manual_seed(0)
            net = FlowNet(H)
        self.H, self.net, self.mode, self.drop_cm = H, net.eval(), mode, drop_cm
        self.name = f"generative_world_model_h{H}"
        f32 = lambda v, default: np.asarray(default if v is None else v, np.float32)  # noqa: E731
        self.mean, self.std = f32(mean, np.zeros(N_FEATURES)), f32(std, np.ones(N_FEATURES))
        self.tmean, self.tstd = f32(tmean, np.zeros((H + 1, C))), f32(tstd, np.ones((H + 1, C)))   # per step
        self.noise = torch.randn(N_FUTURES, H + 1, C, generator=torch.Generator().manual_seed(NOISE_SEED))

    def futures(self, x: np.ndarray) -> np.ndarray:
        """(N, N_FUTURES, H+1, C) generated futures in metres."""
        return generate(self.net, torch.from_numpy(x), self.noise).numpy() * self.tstd + self.tmean

    def drops(self, x: np.ndarray) -> np.ndarray:
        """(N, N_FUTURES) largest cube drop relative to the gripper in each future, metres."""
        z = self.futures(x)[..., Z]
        return (z[..., :1] - z[..., 1:]).max(-1)

    def score_from_drops(self, d):
        return (d if self.mode == "drop" else d > self.drop_cm / 100).mean(1).astype(float)

    def score_all(self, obs: dict) -> np.ndarray:
        """Batch path for speed; tests check it equals run_detector (the streaming path)."""
        x = model_inputs(obs, self.H, self.mean, self.std)
        out = np.zeros(len(x))
        live = slice(WINDOW_START, DEADLINE_STEP + 1)
        out[live] = self.score_from_drops(self.drops(x[live]))
        return out

    def score(self, view):
        t = len(view["t"]) - 1
        if not WINDOW_START <= t <= DEADLINE_STEP:
            return 0.0
        return float(self.score_from_drops(self.drops(model_inputs(view, self.H, self.mean, self.std)[-1:]))[0])

    def save(self, path):
        torch.save({"H": self.H, "state": self.net.state_dict(), "mean": self.mean, "std": self.std,
                    "tmean": self.tmean, "tstd": self.tstd}, path)

    @classmethod
    def load(cls, path, **kw):
        d = torch.load(path, weights_only=False)
        net = FlowNet(d["H"])
        net.load_state_dict(d["state"])
        return cls(d["H"], net, d["mean"], d["std"], d["tmean"], d["tstd"], **kw)
