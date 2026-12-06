"""The information boundary: turn a ground-truth recording into what a detector may see.

INFORMATION RULES (2026-12-03, enforced by tests/test_information_rules.py)
  Ground truth: simulator-only, used ONLY for labels. Never in a detector's input:
      true cube pose/orientation, mass, friction, COM offset, the perception error itself,
      ManiSkill's is_grasped flag, the outcome label.
  Allowed: anything a real robot could sense, know, or compute from those:
      its own estimated cube xy and aim point, its plan/commands/actions, proprioception
      (gripper position, finger gap), and the noisy tracked cube position.
  Causal: at step t a detector sees only steps 0..t. `stream()` enforces this by handing
      detectors fresh copies of the prefix, never the full arrays.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sim import PLAN_FIELDS

# Per-step observation channels (shape (T, ...)).
STEP_KEYS = ("t", "tcp", "fingers", "tracked_cube", "action")
# Per-attempt constants the robot knows before acting.
CONST_KEYS = ("est_cube_xy", "aim", "plan")
ALLOWED_KEYS = frozenset(STEP_KEYS + CONST_KEYS)
GROUND_TRUTH_KEYS = frozenset({"cube", "cube_q", "is_grasped", "params", "label", "label_v0"})


@dataclass
class NoiseModel:
    tcp_std: float = 0.0001     # m. Encoder-level (decision 6, 2026-12-05); was 1 mm through experiment 07 v1
    finger_std: float = 0.0005  # m
    cube_std: float = 0.004     # m, per axis, independent per step (stand-in for a tracker)


def observe(rec: dict, noise: NoiseModel, rng: np.random.Generator) -> dict:
    """Build the detector-visible observation of one attempt. Only ALLOWED_KEYS come out."""
    T = len(rec["t"])
    plan = {k: rec["params"][k] for k in PLAN_FIELDS}
    obs = {
        "t": rec["t"].copy(),
        "tcp": rec["tcp"] + rng.normal(0, noise.tcp_std, (T, 3)),
        "fingers": rec["fingers"] + rng.normal(0, noise.finger_std, (T, 2)),
        "tracked_cube": rec["cube"] + rng.normal(0, noise.cube_std, (T, 3)),
        "action": rec["action"].copy(),
        "est_cube_xy": np.asarray(rec["est_cube_xy"]).copy(),
        "aim": np.asarray(rec["aim"]).copy(),
        "plan": plan,
    }
    assert set(obs) == ALLOWED_KEYS
    return obs


def stream(obs: dict):
    """Yield (t, view) for t = 0..T-1, where view holds copies of steps 0..t only."""
    assert set(obs) <= ALLOWED_KEYS, f"non-observable keys: {set(obs) - ALLOWED_KEYS}"
    T = len(obs["t"])
    consts = {k: (dict(obs[k]) if isinstance(obs[k], dict) else np.array(obs[k])) for k in CONST_KEYS}
    for t in range(T):
        view = {k: np.array(obs[k][: t + 1]) for k in STEP_KEYS}
        view.update({k: (dict(v) if isinstance(v, dict) else v.copy()) for k, v in consts.items()})
        yield t, view
