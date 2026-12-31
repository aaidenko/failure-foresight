"""Decision 16: two models that rate a recovery option at decision step d, from the same inputs.

Input   the last 500 ms of per-step features (features.py) plus two flags: does the option re-grasp, does it squeeze.
HoldNet     method 2 for recoveries: P(cube held at the end). Trained on the outcome.
FutureNet   world model: M possible futures of what the sensors will read at 4 moments, up to the end of the option.
            Trained on sensor readings only, never on the outcome. P(held) is read off its last moment.

Each future has a weight, 20 means and 20 spreads (all depend on the input). Training minimises
    -log sum_m w_m prod_i Normal(y_i | mu_mi, sigma_mi).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..evaluate import WINDOW_START
from ..labels import HELD_MAX_DIST, HELD_MIN_RISE
from ..recovery import OPTIONS
from ..sim import CUBE_HALF, LIFT_START
from .features import N_FEATURES, step_features
from .predictor import WINDOW, fit_scaling, normalize

FLAGS = np.array([[o.startswith("regrasp"), o.endswith("squeeze")] for o in OPTIONS], np.float32)
CHANNELS = ("cube_rel_x", "cube_rel_y", "cube_rel_z", "cube_height", "finger_gap")
C, MOMENTS, SMOOTH = len(CHANNELS), 4, 5
N_IN = WINDOW * N_FEATURES + 2


def history(view: dict) -> np.ndarray:
    """(WINDOW, N_FEATURES): what both models see. `view` must come from recovery.decision_view."""
    return step_features(view)[-WINDOW:]


def moments(d: int, option: str, n: int) -> np.ndarray:
    """500 ms after the decision; 1.5 s and 4 s into the final lift; the end. n = number of steps in the attempt."""
    from ..recovery import AFTER_LIFT
    lift = n - AFTER_LIFT if option.startswith("regrasp") else LIFT_START
    return np.array([d + 10, lift + 29, lift + 79, n - 1])


def sensed_future(obs: dict, d: int, option: str) -> np.ndarray:
    """TRAINING TARGET ONLY. (MOMENTS, C) sensor readings, each averaged over the 250 ms ending at that moment."""
    y = np.column_stack([obs["tracked_cube"] - obs["tcp"], obs["tracked_cube"][:, 2] - CUBE_HALF, obs["fingers"].sum(1)])
    return np.stack([y[k - SMOOTH + 1: k + 1].mean(0) for k in moments(d, option, len(y))]).astype(np.float32)


def in_hand(end: np.ndarray) -> np.ndarray:
    """The 'held at the end' rule applied to sensor readings (..., C)."""
    return (end[..., 3] >= HELD_MIN_RISE) & (np.linalg.norm(end[..., :3], axis=-1) <= HELD_MAX_DIST)


def body(hidden):
    return [nn.Linear(N_IN, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU()]


class HoldNet(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(*body(hidden), nn.Linear(hidden, 1))

    def loss(self, x, y, reduction="mean"):
        return nn.functional.binary_cross_entropy_with_logits(self.net(x)[:, 0], y, reduction=reduction)

    @torch.no_grad()
    def p_held(self, x, tmean=None, tstd=None):
        return torch.sigmoid(self.net(x)[:, 0]).numpy()


class FutureNet(nn.Module):
    def __init__(self, hidden=64, M=2):
        super().__init__()
        self.M, self.n = M, MOMENTS * C
        self.net = nn.Sequential(*body(hidden), nn.Linear(hidden, M * (1 + 2 * self.n)))

    def forward(self, x):
        o = self.net(x).view(len(x), self.M, -1)
        return o[..., 0], o[..., 1:1 + self.n], o[..., 1 + self.n:].clamp(-6, 4)      # logits, means, log-variances

    def loss(self, x, y, reduction="mean"):
        logit, mu, lv = self(x)
        ll = -0.5 * (lv + (y[:, None] - mu) ** 2 / lv.exp()).sum(2)
        nll = -torch.logsumexp(torch.log_softmax(logit, 1) + ll, 1) / self.n
        return nll.mean() if reduction == "mean" else nll

    @torch.no_grad()
    def p_held(self, x, tmean, tstd, draws=256):
        """Share of imagined endings with the cube in the hand. The same random draws are used for every option."""
        logit, mu, lv = (q.numpy() for q in self(x))
        e = np.random.default_rng(0).standard_normal((draws, C)).astype(np.float32)
        end = mu[:, :, None, -C:] + np.exp(0.5 * lv[:, :, None, -C:]) * e             # (N, M, draws, C)
        w = np.exp(logit - logit.max(1, keepdims=True))
        return (w / w.sum(1, keepdims=True) * in_hand(end * tstd[-1] + tmean[-1]).mean(2)).sum(1)


class Fitted:
    """A trained net with its input and target scaling."""

    def __init__(self, net, mean, std, tmean=None, tstd=None):
        self.net, self.mean, self.std, self.tmean, self.tstd = net, mean, std, tmean, tstd

    def inputs(self, H: np.ndarray, flags: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.concatenate([normalize(H, self.mean, self.std).reshape(len(H), -1), flags], 1).astype(np.float32))

    def p_held(self, H: np.ndarray) -> np.ndarray:
        """H: (N, WINDOW, F) -> (N, 4), the chance that each option ends with the cube in the hand."""
        return np.stack([self.net.p_held(self.inputs(H, np.repeat(f[None], len(H), 0)), self.tmean, self.tstd) for f in FLAGS], 1)


def fit(kind: str, train: dict, held_out: dict, cfg: dict, seed: int, steps=3000, every=50, batch=256):
    """Train one net; returns (loss on held_out every `every` steps, one saved state per check, Fitted).
    train/held_out: H (N, WINDOW, F), flags (N, 2) and target. For 'world' the target is sensed futures, for 'direct' the outcome."""
    mean, std = fit_scaling(train["H"].reshape(-1, N_FEATURES))
    torch.manual_seed(seed)
    if kind == "world":
        tm, ts = train["target"].mean(0), np.maximum(train["target"].std(0), 1e-3)
        net, scale = FutureNet(cfg["hidden"], cfg["M"]), lambda y: ((y - tm) / ts).reshape(len(y), -1)
    else:
        tm = ts = None
        net, scale = HoldNet(cfg["hidden"]), lambda y: y
    f = Fitted(net, mean, std, tm, ts)
    x, y = f.inputs(train["H"], train["flags"]), torch.from_numpy(scale(train["target"]).astype(np.float32))
    xv, yv = f.inputs(held_out["H"], held_out["flags"]), torch.from_numpy(scale(held_out["target"]).astype(np.float32))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=cfg["wd"])
    g = torch.Generator().manual_seed(seed)
    curve, states = [], []
    for s in range(1, steps + 1):
        b = torch.randint(len(x), (batch,), generator=g)
        loss = net.loss(x[b], y[b])
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if s % every == 0:
            with torch.no_grad():
                curve.append(net.loss(xv, yv).item())
            states.append({k: v.clone() for k, v in net.state_dict().items()})
    return np.array(curve), states, f


def simple_rule(view: dict, threshold: float = 1.0001525243370482) -> str:
    """No learning: fingers closed narrower than the cube -> re-grasp; cube not following -> squeeze; else continue.
    Uses the checker's frozen 5% threshold (decision 17) and every step from the start of closing up to now."""
    from ..detectors import GapFollowChecker
    from ..observe import stream
    chk = GapFollowChecker()
    gap = follow = -np.inf
    for t, v in stream(view):
        if t >= WINDOW_START:
            gap, follow = max(gap, chk.gap_score(v) / chk.gap_scale), max(follow, chk._follow.score(v) / chk.follow_scale)
    return "regrasp" if gap > threshold else "squeeze" if follow > threshold else "continue"
