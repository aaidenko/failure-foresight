"""Latent world model, small JEPA-style (decision 15, 2026-12-27).

  summary    z_t = enc(sensed channels and commands, last 500 ms)                  D numbers
  forecast   p_t = pred(z_t, time, plan, planned motion for the next H steps)      predicts z_{t+H}
  target     enc_slow(window ending at t+H), where enc_slow is a slowly updated copy of enc

Training (no outcome labels) minimises
    25 |p_t - target|^2 / D  +  25 vary(z)  +  1 duplicate(z)
where vary = mean_d max(0, 1 - std(z_d)) and duplicate = sum of squared off-diagonal covariances / D.
Both use z after removing a per-step quadratic in lift speed, so a summary that only encodes the clock
and the plan counts as collapsed.

Scores (mode):
  forecast   distance of p_t from the healthy range at this step and lift speed (the candidate)
  now        the same for z_t, i.e. no look-ahead (diagnostic)
  drop       decode z_t and p_t to cube height relative to the gripper, score the drop (diagnostic)
"Healthy" is fitted on training successes only. Outside the scoring window distances are 0.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from ..detector_base import Detector
from ..evaluate import DEADLINE_STEP, WINDOW_START
from .features import FEATURE_NAMES, N_FEATURES, plan_ahead, step_features
from .predictor import WINDOW, normalize, windows

KNOWN = [i for i, n in enumerate(FEATURE_NAMES) if n.startswith(("t_", "plan_"))]
SENSED = [i for i in range(N_FEATURES) if i not in KNOWN]
D = 16
N_STEPS = DEADLINE_STEP - WINDOW_START + 1
MODES = ("forecast", "now", "drop")


def mlp(n_in, n_out, hidden=64):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, n_out))


class LatentNet(nn.Module):
    def __init__(self, H: int):
        super().__init__()
        self.H = H
        self.enc = mlp(WINDOW * len(SENSED), D)
        self.pred = mlp(D + len(KNOWN) + 2 * H, D)
        self.slow = copy.deepcopy(self.enc).requires_grad_(False)
        self.readout = mlp(D, 1)                    # summary -> normalized cube height (diagnostic only)

    def forward(self, sensed, known):
        z = self.enc(sensed)
        return z, self.pred(torch.cat([z, known], -1))

    @torch.no_grad()
    def update_slow(self, decay=0.99):
        for a, b in zip(self.slow.parameters(), self.enc.parameters()):
            a.lerp_(b, 1 - decay)


def _poly(v):
    v = v / 0.01                                    # lift speed in cm per step: keeps the fit well scaled
    return [v * 0 + 1, v, v * v]


def residual(z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Remove a quadratic in lift speed, separately per step. z: (steps, attempts, D), v: (steps, attempts)."""
    Q, _ = torch.linalg.qr(torch.stack(_poly(v), -1))
    return z - Q @ (Q.transpose(1, 2) @ z)


def variation_penalty(r: torch.Tensor):
    r = r.flatten(0, 1)
    vary = torch.relu(1 - torch.sqrt(r.var(0) + 1e-4)).mean()
    cov = torch.cov(r.T)
    dup = (cov - torch.diag(torch.diag(cov))).pow(2).sum() / r.shape[1]
    return vary, dup


class Healthy:
    """Per step: mean summary as a quadratic in lift speed, plus the covariance around it."""

    def __init__(self, coef=None, whiten=None):
        self.coef = np.zeros((N_STEPS, 3, D)) if coef is None else coef
        self.whiten = np.stack([np.eye(D)] * N_STEPS) if whiten is None else whiten

    @classmethod
    def fit(cls, Z: np.ndarray, v: np.ndarray) -> "Healthy":
        """Z: (attempts, steps, D) summaries of training successes; v: their lift speeds."""
        P, Z = np.stack(_poly(v), -1), Z.astype(np.float64)
        coef, wh = [], []
        for s in range(Z.shape[1]):
            c = np.linalg.lstsq(P, Z[:, s], rcond=None)[0]
            S = np.cov((Z[:, s] - P @ c).T)
            S += 1e-3 * np.trace(S) / len(S) * np.eye(len(S))
            coef.append(c)
            wh.append(np.linalg.inv(np.linalg.cholesky(S)))
        return cls(np.array(coef), np.array(wh))

    def distance(self, z: np.ndarray, s: np.ndarray, v: float) -> np.ndarray:
        """Mahalanobis distance / sqrt(D): about 1 for a typical success. z: (n, D), s: step indices."""
        r = z - np.einsum("p,npd->nd", np.array(_poly(v)), self.coef[s])
        return np.sqrt((np.einsum("nij,nj->ni", self.whiten[s], r) ** 2).mean(1))


def model_inputs(obs: dict, H: int, mean, std):
    """(T, WINDOW*S) sensed windows and (T, K + 2H) known inputs. Row t is causal."""
    F = normalize(step_features(obs), mean, std)
    return windows(F[:, SENSED]), np.concatenate([F[:, KNOWN], plan_ahead(obs, H)], 1)


class LatentWorldModel(Detector):
    def __init__(self, H: int, net=None, mean=None, std=None, healthy=None, mode="forecast"):
        assert mode in MODES
        if net is None:                             # untrained stand-in for the information-rule tests
            torch.manual_seed(0)
            net = LatentNet(H)
        self.H, self.net, self.mode, self.name = H, net.eval(), mode, f"latent_world_model_h{H}"
        self.mean = np.zeros(N_FEATURES, np.float32) if mean is None else np.asarray(mean, np.float32)
        self.std = np.ones(N_FEATURES, np.float32) if std is None else np.asarray(std, np.float32)
        self.healthy = healthy or {"forecast": Healthy(), "now": Healthy()}

    @torch.no_grad()
    def summaries(self, sensed, known):
        z, p = self.net(torch.from_numpy(sensed), torch.from_numpy(known))
        return z.numpy(), p.numpy()

    @torch.no_grad()
    def _scores(self, sensed, known, k, v):
        z, p = self.summaries(sensed, known)
        if self.mode == "drop":
            i = FEATURE_NAMES.index("cube_rel_z")
            h = [self.net.readout(torch.from_numpy(q)).numpy()[:, 0] for q in (z, p)]
            return (h[0] - h[1]).astype(float) * float(self.std[i])
        live = (k >= WINDOW_START) & (k <= DEADLINE_STEP)
        s = np.clip(k - WINDOW_START, 0, N_STEPS - 1)
        q = p if self.mode == "forecast" else z
        return np.where(live, self.healthy[self.mode].distance(q, s, v), 0.0)

    def score_all(self, obs: dict) -> np.ndarray:
        """Batch path for speed; tests check it equals run_detector (the streaming path)."""
        a, b = model_inputs(obs, self.H, self.mean, self.std)
        return self._scores(a, b, np.arange(len(a)), obs["plan"]["lift_speed"])

    def score(self, view):
        a, b = model_inputs(view, self.H, self.mean, self.std)
        return float(self._scores(a[-1:], b[-1:], np.array([len(a) - 1]), view["plan"]["lift_speed"])[0])

    def save(self, path):
        torch.save({"H": self.H, "state": self.net.state_dict(), "mean": self.mean, "std": self.std,
                    "healthy": {m: (h.coef, h.whiten) for m, h in self.healthy.items()}}, path)

    @classmethod
    def load(cls, path, mode="forecast"):
        d = torch.load(path, weights_only=False)
        net = LatentNet(d["H"])
        net.load_state_dict(d["state"])
        return cls(d["H"], net, d["mean"], d["std"], {m: Healthy(*h) for m, h in d["healthy"].items()}, mode)
