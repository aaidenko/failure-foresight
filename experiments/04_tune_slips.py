"""Tune the randomization so slips make up >= half of ~30% failures (infrastructure, not results).

Each candidate config overrides a few RANGES entries and runs a small batch with its own seed.
Tuning batches are design data: they never enter the main dataset.

  python experiments/04_tune_slips.py            # all candidates, 60 attempts each
  python experiments/04_tune_slips.py C2 100     # one candidate, 100 attempts
"""
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graspwarn.randomize import RANGES, sample_params  # noqa: E402
from graspwarn.sim import LIFT_START, make_env, run_attempt  # noqa: E402
from graspwarn.store import save_attempt  # noqa: E402

sys.path.insert(0, str(ROOT / "experiments"))
from importlib import import_module  # noqa: E402
flat_factors = import_module("03_pilot").flat_factors

CANDIDATES = {
    "C1": {"finger_friction": 0.3},
    "C2": {"finger_friction": 0.3, "cube_mass": (0.05, 1.0)},
    "C3": {"cube_mass": (0.1, 1.0)},
    "C4": {"finger_friction": 0.2},
    # grip force (plan setting, same every attempt): cmd -1 ~ 28 N/finger; each +0.2 ~ -10 N
    "C5": {"close_cmd": -0.5},
    "C6": {"close_cmd": -0.3},
    "C7": {"close_cmd": -0.1},
    "C8": {"close_cmd": -0.3, "cube_mass": (0.05, 1.0)},
    "C9": {"close_cmd": -0.1, "cube_mass": (0.05, 1.0)},
    "C10": {"close_cmd": 0.0},
    "C11": {"close_cmd": -0.05},
}


def tilt_deg(q_rel):
    """Rotation angle (deg) of a unit quaternion (wxyz)."""
    return float(np.degrees(2 * np.arccos(np.clip(abs(q_rel[0]), 0, 1))))


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def slip_type(rec):
    """For a slip: did the cube mostly SLIDE down the fingers or SWING (rotate) out?

    Looks at the moment the cube has dropped 1 cm relative to the gripper: if it has rotated
    more than 15 degrees since lift onset by then, call it a swing; otherwise a slide.
    """
    rel = rec["tcp"][:, 2] - rec["cube"][:, 2]
    drop = rel - rel[LIFT_START]
    idx = np.where(drop[LIFT_START:] > 0.01)[0]
    if len(idx) == 0:
        return "?"
    t = LIFT_START + idx[0]
    q0 = rec["cube_q"][LIFT_START] * np.array([1, -1, -1, -1])  # conjugate
    return "swing" if tilt_deg(quat_mul(rec["cube_q"][t], q0)) > 15 else "slide"


def run(name, n, seed):
    ranges = {**RANGES, **CANDIDATES[name]}
    rng = np.random.default_rng(seed)
    env = make_env()
    counts, types = {}, {}
    t0 = time.time()
    for i in range(n):
        p = sample_params(rng, seed=i, ranges=ranges)
        rec = run_attempt(env, p)
        lab = rec["label_v0"]
        st = slip_type(rec) if lab == "slip" else ""
        save_attempt(f"04_tune_{name}", f"t{i:04d}", rec, {**flat_factors(p), "slip_type": st})
        counts[lab] = counts.get(lab, 0) + 1
        if st:
            types[st] = types.get(st, 0) + 1
    fail = counts.get("miss", 0) + counts.get("slip", 0)
    print(f"{name} {CANDIDATES[name]}: n={n}  success {counts.get('success', 0)}  "
          f"miss {counts.get('miss', 0)}  slip {counts.get('slip', 0)} {types}  "
          f"-> failure {fail / n:.0%}, slip share {counts.get('slip', 0) / max(fail, 1):.0%}  "
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    names = [sys.argv[1]] if len(sys.argv) > 1 else list(CANDIDATES)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else None   # pass a new seed for a fresh confirmation
    for k, name in enumerate(names):
        run(name, n, seed=seed if seed is not None else 4000 + 100 * k + (len(sys.argv) > 1) * 7)
