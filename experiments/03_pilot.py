"""Milestone 3 pilot: ~100 attempts, same nominal plan, randomized hidden factors (graspwarn/randomize.py).

Purpose: check the failure rate and the slip share before generating the full dataset.
Target (2026-12-03 decision): ~30% failures, slips >= half of failures.

  python experiments/03_pilot.py [N]
  python -m graspwarn.relabel 03_pilot      # after you implement graspwarn/labels.py
"""
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graspwarn.randomize import RANGES, sample_params  # noqa: E402
from graspwarn.sim import CONTROL_HZ, make_env, run_attempt  # noqa: E402
from graspwarn.store import save_attempt  # noqa: E402

EXPERIMENT = "03_pilot"
MASTER_SEED = 20261203


def flat_factors(p) -> dict:
    """Hidden factors as plain numbers, for the dashboard's outcome-vs-factor scatter."""
    return {
        "h_perr_x_cm": round(p.perception_error[0] * 100, 3),
        "h_perr_y_cm": round(p.perception_error[1] * 100, 3),
        "h_perr_norm_cm": round(float(np.hypot(*p.perception_error)) * 100, 3),
        "h_cube_x_cm": round(p.cube_xy[0] * 100, 2),
        "h_cube_y_cm": round(p.cube_xy[1] * 100, 2),
        "h_yaw_deg": round(float(np.rad2deg(p.cube_yaw)), 1),
        "h_mass_kg": round(p.cube_mass, 4),
        "h_cube_friction": round(p.cube_friction, 3),
        "h_com_x_mm": round(p.com_offset[0] * 1000, 2),
        "h_com_y_mm": round(p.com_offset[1] * 1000, 2),
        "h_com_z_mm": round(p.com_offset[2] * 1000, 2),
        "a_lift_speed_mps": round(p.lift_speed * CONTROL_HZ, 4),
    }


def main(n: int):
    rng = np.random.default_rng(MASTER_SEED)
    env = make_env()
    t0 = time.time()
    for i in range(n):
        p = sample_params(rng, seed=i)
        rec = run_attempt(env, p)
        save_attempt(EXPERIMENT, f"p{i:04d}", rec, flat_factors(p))
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{n} attempts, {time.time() - t0:.0f} s")
    print(f"done: runs/{EXPERIMENT}/  (ranges: {RANGES})")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
