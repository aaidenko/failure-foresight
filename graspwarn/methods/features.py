"""Per-step input features shared by methods 2 and 3 (decision 5: same inputs, same size, different target).

Row k depends only on observation step k, the plan, and (for k >= close start) the gripper height at
close start, which is already in the past. So the features of a prefix are causal by construction,
and the features of the full observation equal the stacked streaming features.
"""
from __future__ import annotations

import numpy as np

from ..sim import LIFT_START, PHASE_START

CUBE_WIDTH = 0.04
REF = PHASE_START["close"]
FEATURE_NAMES = ("tcp_rise", "cube_rel_x", "cube_rel_y", "cube_rel_z", "finger_l", "finger_r",
                 "gap_deficit", "act_x", "act_y", "act_z", "act_grip", "t_close", "t_lift",
                 "plan_lift_speed", "plan_lift_height", "plan_close_cmd")
N_FEATURES = len(FEATURE_NAMES)


def step_features(view: dict) -> np.ndarray:
    """(t+1, N_FEATURES) array for the steps in `view` (a prefix or a full observation)."""
    tcp, cube, fing, act = view["tcp"], view["tracked_cube"], view["fingers"], view["action"]
    T = len(tcp)
    k = np.arange(T)
    z = tcp[:, 2]
    rise = np.where(k >= REF, z - z[min(REF, T - 1)], 0.0)
    plan = view["plan"]
    const = np.array([plan["lift_speed"], plan["lift_height"], plan["close_cmd"]], dtype=float)
    return np.column_stack([
        rise, cube - tcp, fing, CUBE_WIDTH - fing.sum(1), act,
        (k - REF) * 0.05, (k - LIFT_START) * 0.05,
        np.broadcast_to(const, (T, 3)),
    ]).astype(np.float32)
