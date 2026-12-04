"""Hidden-factor randomization for the main dataset (decisions of 2026-12-03, see PROGRESS.md).

Every attempt runs the SAME nominal plan; only hidden factors (and the lift-speed action) vary.
The outcome emerges from the draw: we never choose it.
"""
from __future__ import annotations

import numpy as np

from .sim import AttemptParams, CONTROL_HZ

# The chosen ranges. Change them here only, and log any change in PROGRESS.md.
RANGES = {
    "perception_sigma": 0.010,            # m, Gaussian per axis on estimated cube xy
    "cube_mass": (0.05, 0.5),             # kg, log-uniform
    "cube_friction": (0.1, 0.6),          # uniform; fingers fixed below
    "finger_friction": 0.6,               # fixed robot property (PhysX averages cube and finger mu)
    "com_offset": 0.0075,                 # m, uniform +/- per axis, cube frame
    "cube_xy": 0.10,                      # m, uniform +/- per axis
    "cube_yaw_deg": 45.0,                 # uniform [-45, 45): every distinct orientation of a cube
    "lift_speed_mps": (0.06, 0.24),       # m/s, uniform (ACTION: robot-known)
}
# close_cmd -0.05 ~ 5 N per finger, a gentle force-limited grasp. Full close (-1, ~28 N) produced
# almost no slips in the simulator (see experiments/04_tune_slips.py and PROGRESS.md, 2026-12-04).
NOMINAL = {"lift_height": 0.15, "close_cmd": -0.05}


def sample_params(rng: np.random.Generator, seed: int, ranges: dict = RANGES) -> AttemptParams:
    r = ranges
    lo, hi = r["cube_mass"]
    return AttemptParams(
        seed=seed,
        lift_height=NOMINAL["lift_height"],
        close_cmd=float(r.get("close_cmd", NOMINAL["close_cmd"])),   # plan: same for every attempt
        lift_speed=float(rng.uniform(*r["lift_speed_mps"])) / CONTROL_HZ,
        cube_xy=tuple(float(v) for v in rng.uniform(-r["cube_xy"], r["cube_xy"], 2)),
        cube_yaw=float(np.deg2rad(rng.uniform(-r["cube_yaw_deg"], r["cube_yaw_deg"]))),
        perception_error=tuple(float(v) for v in rng.normal(0, r["perception_sigma"], 2)),
        cube_mass=float(np.exp(rng.uniform(np.log(lo), np.log(hi)))),
        cube_friction=float(rng.uniform(*r["cube_friction"])),
        finger_friction=float(r["finger_friction"]),
        com_offset=tuple(float(v) for v in rng.uniform(-r["com_offset"], r["com_offset"], 3)),
    )
