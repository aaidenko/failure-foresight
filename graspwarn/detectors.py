"""Detector interface + registry. The detectors themselves are YOURS to write.

A detector is a streaming scorer: at every step t it gets the observation prefix 0..t and
returns a failure score (higher = more likely to fail). It never returns a yes/no alarm:
the evaluation turns scores into alarms by picking a threshold that hits the target
false-alarm rate, so every method is compared at the same false-alarm rate.

Every detector in REGISTRY is checked by tests/test_information_rules.py for
(a) only seeing allowed keys and (b) its score at t not changing when the future changes.
"""
from __future__ import annotations

import numpy as np

from .observe import stream
from .sim import LIFT_START


class Detector:
    name = "base"

    def reset(self) -> None:
        """Called before each attempt. Clear any per-attempt state here."""

    def score(self, view: dict) -> float:
        """view: observation prefix (steps 0..t) plus per-attempt constants. Return a float."""
        raise NotImplementedError


def run_detector(det: Detector, obs: dict) -> np.ndarray:
    det.reset()
    return np.array([float(det.score(view)) for _, view in stream(obs)])


class FollowCheckerV0(Detector):
    """Claude's reference version of method 1 (the experiment 01 checker) as a streaming scorer.

    score(t) = min over the last `persist` steps of (gripper rise - tracked cube rise) since lift
    onset, in metres. "Alarm when score > threshold" == "lag above threshold for `persist`
    consecutive steps".
    """
    name = "follow_checker_v0"

    def __init__(self, persist: int = 2):
        self.persist = persist

    def score(self, view):
        t = len(view["t"]) - 1
        if t < LIFT_START:
            return 0.0
        g = view["tcp"][:, 2] - view["tcp"][LIFT_START, 2]
        c = view["tracked_cube"][:, 2] - view["tracked_cube"][LIFT_START, 2]
        lag = (g - c)[LIFT_START:]
        return float(lag[-self.persist:].min())


REGISTRY: dict[str, Detector] = {
    FollowCheckerV0.name: FollowCheckerV0(),
    # add yours here, e.g.  "follow_checker": MyFollowChecker(),
}
