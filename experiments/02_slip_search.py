"""Milestone 2: find physics settings that produce slips (cube rises, then is lost).

LEGACY (hand-picked failure settings, labels = label_outcome_v0). Superseded by 03_pilot.

Sweeps cube mass x contact friction x grip command x lift speed, and saves every attempt
to runs/02_slip_search/ (browse it in the dashboard).

  python experiments/02_slip_search.py
"""
import itertools
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graspwarn.sim import AttemptParams, CONTROL_HZ, LIFT_START, make_env, run_attempt  # noqa: E402
from graspwarn.store import save_attempt  # noqa: E402

GRID = dict(
    cube_mass=[0.064, 0.25, 0.5, 1.0],
    friction=[-1.0, 0.3, 0.1, 0.05],   # -1 = ManiSkill default (cube 0.3, fingers 2.0)
    close_cmd=[-1.0, 0.0],
    lift_speed=[0.006, 0.012],
)


def slip_onset(rec, tol=0.01):
    """First step after lift onset where the cube has dropped `tol` below its grasped height
    relative to the gripper (exact state). Used to describe slips, not by any detector."""
    rel = rec["tcp"][:, 2] - rec["cube"][:, 2]
    drift = rel - rel[LIFT_START]
    idx = np.where(drift[LIFT_START:] > tol)[0]
    return None if len(idx) == 0 else int(LIFT_START + idx[0])


def main():
    env = make_env()
    keys = list(GRID)
    combos = list(itertools.product(*GRID.values()))
    t0 = time.time()
    counts = {}
    for i, vals in enumerate(combos):
        p = AttemptParams(seed=i, **dict(zip(keys, vals)))
        rec = run_attempt(env, p)
        onset = slip_onset(rec)
        save_attempt("02_slip_search", f"a{i:03d}", rec,
                     {"slip_onset_ms_after_lift": "" if onset is None else (onset - LIFT_START) * 1000 // CONTROL_HZ})
        counts[rec["label_v0"]] = counts.get(rec["label_v0"], 0) + 1
        if rec["label_v0"] != "success":
            print(f"a{i:03d} {rec['label_v0']:7s} " + " ".join(f"{k}={v}" for k, v in zip(keys, vals)) +
                  f"  max rise {(rec['cube'][:, 2].max() - 0.02) * 100:.1f} cm" +
                  ("" if onset is None else f"  drift onset {(onset - LIFT_START) * 50} ms after lift"))
    print(f"{len(combos)} attempts in {time.time() - t0:.0f} s: {counts}")


if __name__ == "__main__":
    main()
