"""Outcome labels: YOURS to write.  (Claude's reference version is sim.label_outcome_v0.)

Labels are computed from stored ground truth, so changing this function relabels old runs
without re-simulating:   python -m graspwarn.relabel runs/03_pilot
"""
from __future__ import annotations

import numpy as np  # noqa: F401  (you'll likely want it)

from .sim import CUBE_HALF, LIFT_START, PHASE_START, EPISODE_STEPS, CONTROL_HZ  # noqa: F401

LABELS = ("success", "miss", "slip")


def label_outcome(gt: dict) -> str:
    """Return the ground-truth outcome of one attempt: one of LABELS.

    You may use anything in `gt`. This is the ONE place ground truth is allowed:
      gt["t"]          (T,)   seconds
      gt["tcp"]        (T,3)  exact gripper (tool centre point) position, m
      gt["cube"]       (T,3)  exact cube centre position, m      <- ground truth
      gt["cube_q"]     (T,4)  exact cube orientation (wxyz)      <- ground truth
      gt["fingers"]    (T,2)  finger joint positions, m (gap = sum)
      gt["is_grasped"] (T,)   ManiSkill's contact-based grasp flag <- ground truth
      gt["params"]     dict   every hidden factor (mass, friction, COM, perception error, ...)
    Useful constants: LIFT_START (step lift begins), PHASE_START, EPISODE_STEPS, CONTROL_HZ.

    Questions your definition has to answer (write your answers in the docstring):
      1. Over what horizon is "success" judged? End of the hold phase? Does a cube still
         creeping at the end count as a success? (02_slips.png has two of these.)
      2. Where is the line between "miss" and "slip"? A cube that rises 3 mm, then drops?
         A cube gripped but too heavy to rise at all: miss, slip, or a fourth class?
      3. What does "held" mean: height above the table, distance to the gripper, contact,
         or orientation? What if the cube is still in the hand but has rotated 60 degrees?
      4. Should the label depend on anything a deadline-based evaluation will also use?
         (Hint: think about circularity between the label and the decision deadline.)
    """
    raise NotImplementedError("label_outcome: write your definition here (see docstring)")


def try_label(gt: dict) -> str:
    """Used by the simulator: returns "" until label_outcome is implemented."""
    try:
        lab = label_outcome(gt)
    except NotImplementedError:
        return ""
    if lab not in LABELS:
        raise ValueError(f"label_outcome returned {lab!r}; expected one of {LABELS}")
    return lab
