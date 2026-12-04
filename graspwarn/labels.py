"""Outcome labels (decision 1, 2026-12-04). Claude's older reference version is sim.label_outcome_v0.

Labels are computed from stored ground truth, so changing this function relabels old runs
without re-simulating:   python -m graspwarn.relabel 03_pilot
"""
from __future__ import annotations

import numpy as np

from .sim import CUBE_HALF, LIFT_START

LABELS = ("success", "miss", "slip", "unstable")

# Thresholds (changing any of these is a design decision: log it in PROGRESS.md)
HELD_MIN_RISE = 0.05      # m: cube centre at least 5 cm above its resting height at the end
HELD_MAX_DIST = 0.03      # m: cube centre within 3 cm of the gripper's tool point at the end
UNSTABLE_CREEP = 0.015    # m: slid more than 1.5 cm down the fingers during lift + hold


def creep(gt: dict) -> float:
    """Largest drop of the cube relative to the gripper since lift onset (m, exact state)."""
    rel = gt["tcp"][:, 2] - gt["cube"][:, 2]
    return float(np.max(rel[LIFT_START:] - rel[LIFT_START]))


def label_outcome(gt: dict) -> str:
    """Ground-truth outcome of one attempt, from exact simulator state only.

    1a. Grasp-based miss vs slip (decision 2026-12-04):
        grasped = ManiSkill's contact flag (both fingers in contact, enough force) at the last step
                  before the lift begins.
        miss    = not grasped when the lift began.
        slip    = grasped when the lift began, but not held at the end.
        Cubes that slide out before rising at all count as SLIPS (immediate slips).
        Edge case: a corner pinch (fingers touch a yawed cube's tapered corner, contact lost
        within a step) also counts as a slip under this rule (4/100 in the C11 tuning batch).
    1b. Horizon and creep:
        held     = at the final step (end of the 6 s hold), the cube is >= 5 cm above its resting
                   height AND within 3 cm of the gripper.
        success  = held, and it crept <= 1.5 cm down the fingers.
        unstable = held, but crept > 1.5 cm. It is ambiguous whether it would have fallen, so it
                   is left out of both catch and false-alarm counts.
    Circularity check: the label never uses any detector's input or output, or the decision deadline.
    """
    grasped = bool(gt["is_grasped"][LIFT_START - 1])
    rise = gt["cube"][-1, 2] - CUBE_HALF
    dist = float(np.linalg.norm(gt["tcp"][-1] - gt["cube"][-1]))
    held = rise >= HELD_MIN_RISE and dist <= HELD_MAX_DIST
    if not grasped:
        return "miss"
    if not held:
        return "slip"
    return "unstable" if creep(gt) > UNSTABLE_CREEP else "success"


def try_label(gt: dict) -> str:
    """Used by the simulator: returns "" if label_outcome isn't implemented."""
    try:
        lab = label_outcome(gt)
    except NotImplementedError:
        return ""
    if lab not in LABELS:
        raise ValueError(f"label_outcome returned {lab!r}; expected one of {LABELS}")
    return lab
