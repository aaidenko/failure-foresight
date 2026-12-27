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

from .sim import LIFT_START, PHASE_START


from .detector_base import Detector, run_detector  # noqa: E402,F401  (re-exported)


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


CUBE_WIDTH = 0.04   # nominal size of the object being picked: known to the robot, same for every attempt


class GapFollowChecker(Detector):
    """Method 1, strong version (decision 4, 2026-12-05): gap rule OR follow rule.

    gap(t)    = cube width - finger gap, held for `persist` steps (from close start). > 0 means the
                fingers closed narrower than the cube, i.e. on an edge or on nothing.
    follow(t) = FollowCheckerV0 lag (gripper rise - tracked cube rise), held for `persist` steps.
    score     = max(gap / gap_scale, follow / follow_scale)

    Equal split: each scale is the 97.5th percentile of that rule's window max over TRAINING successes,
    so on its own each rule would interrupt ~2.5% of them. The overall 5% threshold is then set by
    evaluate.threshold_for_far like every other method. `fit` receives success observations only;
    the defaults are the values fit on the 05_main training set.
    """
    name = "gap_follow_checker"

    def __init__(self, persist: int = 2, gap_scale: float = 0.0017, follow_scale: float = 0.0113):
        self.persist, self.gap_scale, self.follow_scale = persist, gap_scale, follow_scale
        self._follow = FollowCheckerV0(persist)

    def gap_score(self, view):
        t = len(view["t"]) - 1
        if t < PHASE_START["close"]:
            return -1.0
        deficit = CUBE_WIDTH - view["fingers"].sum(1)
        return float(deficit[max(PHASE_START["close"], t - self.persist + 1): t + 1].min())

    def score(self, view):
        return max(self.gap_score(view) / self.gap_scale, self._follow.score(view) / self.follow_scale)

    def fit(self, success_observations: list[dict], q: float = 0.975) -> "GapFollowChecker":
        from .evaluate import DEADLINE_STEP, WINDOW_START
        from .observe import stream
        gaps, follows = [], []
        for obs in success_observations:
            g, f = zip(*[(self.gap_score(v), self._follow.score(v)) for _, v in stream(obs)])
            gaps.append(max(g[WINDOW_START: DEADLINE_STEP + 1]))
            follows.append(max(f[WINDOW_START: DEADLINE_STEP + 1]))
        self.gap_scale, self.follow_scale = float(np.quantile(gaps, q)), float(np.quantile(follows, q))
        return self


REGISTRY: dict[str, Detector] = {
    FollowCheckerV0.name: FollowCheckerV0(),
    GapFollowChecker.name: GapFollowChecker(),
    # add yours here, e.g.  "follow_checker": MyFollowChecker(),
}


def _register_learned():
    from .methods.predictor import FailurePredictor   # untrained stand-ins: the tests check wiring + causality
    from .methods.physics import PhysicsChecker
    from .methods.generative_world_model import GenerativeWorldModel
    from .methods.latent_world_model import LatentWorldModel
    from .methods.rich_world_model import RichWorldModel
    from .methods.world_model import ProbWorldModel, WorldModel
    for d in ([FailurePredictor(a) for a in ("mlp", "gru")] + [WorldModel(H) for H in (5, 10, 20)]
              + [ProbWorldModel(H) for H in (5, 10, 20)] + [PhysicsChecker()]
              + [RichWorldModel(H, M) for M in (1, 2) for H in (5, 10, 20)]
              + [LatentWorldModel(H) for H in (5, 10, 20)] + [GenerativeWorldModel(H) for H in (5, 10, 20)]):
        REGISTRY[d.name] = d


_register_learned()
