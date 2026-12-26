"""Per-step input features shared by methods 2 and 3 (decision 5: same inputs, same size, different target).

Row k depends only on observation step k, the plan, and (for k >= close start) the gripper height at
close start, which is already in the past. So the features of a prefix are causal by construction,
and the features of the full observation equal the stacked streaming features.
"""
from __future__ import annotations

import numpy as np

from ..sim import CUBE_HALF, LIFT_START, PHASE_START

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


def planned_target(plan: dict, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The robot's own planned gripper height and grip command at steps k (known before acting).

    Mirrors the scripted plan in sim.run_attempt: hover 10 cm above the cube during approach,
    descend to cube height, close in place, then raise the target at lift_speed up to lift_height.
    Uses only the plan, the fixed phase timings, and the nominal cube size: never recorded future data.
    """
    k = np.asarray(k)
    z = np.where(k < PHASE_START["descend"], CUBE_HALF + 0.10, CUBE_HALF).astype(float)
    lifting = k >= LIFT_START
    z = np.where(lifting, CUBE_HALF + np.minimum(plan["lift_speed"] * (k - LIFT_START + 1), plan["lift_height"]), z)
    grip = np.where(k >= PHASE_START["close"], plan["close_cmd"], 1.0)
    return z, grip


def plan_ahead(view_or_obs: dict, H: int) -> np.ndarray:
    """(T, 2H) planned motion for the next H steps after each step t, relative to the gripper's measured
    height at t: [z_target(t+1..t+H) - tcp_z(t), grip(t+1..t+H)]. Row t uses only step t + the plan."""
    tcp_z = view_or_obs["tcp"][:, 2]
    T = len(tcp_z)
    k = np.arange(T)[:, None] + np.arange(1, H + 1)[None, :]
    z, grip = planned_target(view_or_obs["plan"], k)
    return np.concatenate([(z - tcp_z[:, None]) / 0.05, grip], axis=1).astype(np.float32)


def cube_rel(view_or_obs: dict) -> np.ndarray:
    """(T, 3) tracked cube position relative to the gripper: what the world model forecasts."""
    return (view_or_obs["tracked_cube"] - view_or_obs["tcp"]).astype(np.float32)


RICH_CHANNELS = ("cube_rel_x", "cube_rel_y", "cube_rel_z", "sag", "finger_gap")


def rich_state(view_or_obs: dict) -> np.ndarray:
    """(T, 5) what the richer world model forecasts (decision 14a), metres: tracked cube relative to the
    gripper, arm sag (planned minus measured gripper height), and finger gap. All sensed or planned."""
    tcp_z = view_or_obs["tcp"][:, 2]
    z_plan, _ = planned_target(view_or_obs["plan"], np.arange(len(tcp_z)))
    return np.column_stack([cube_rel(view_or_obs), z_plan - tcp_z,
                            view_or_obs["fingers"].sum(1)]).astype(np.float32)
