"""Method 4: physics-informed checker (decision 10, 2026-12-06).

Slip physics for a two-finger grip: the cube slips when the load m(g + a) exceeds the grip's
friction capacity 2 mu N. Here N (grip command) and the finger material are the same for every
attempt, so the safety factor SF = 2 mu N / (m (g + a)) falls exactly as the estimated mass rises,
and the threshold absorbs the unknown sag-to-kg gain (choice 1A: no ground-truth calibration).

Three rules, each scaled to an equal share of the false-alarm budget (1/3 each), alarm if any fires:
  gap        fingers closed narrower than the 4 cm cube        -> missed grasp (same as the checker)
  micro-slip cube falling behind the gripper (the follow rule) -> friction lower than assumed (choice 2B)
  mass       residual arm sag once lifting                     -> heavy cube, low safety factor
Residual sag = (planned height - measured gripper height) - controller lag expected for this lift
speed at this step. The expected lag is a per-step quadratic in lift speed, fit over training
attempts WITHOUT labels or true masses. The mass rule is active from lift onset, because before
that the cube rests on the table and the arm carries no load.
The torque / off-centring term is left out (choice 3B): it barely drives slips in this dataset.
It stays a planned later ablation.
"""
from __future__ import annotations

import numpy as np

from ..detector_base import Detector
from ..sim import EPISODE_STEPS, LIFT_START
from .features import planned_target

N_RULES = 3


def _poly(v):
    return np.array([1.0, v, v * v])


class PhysicsChecker(Detector):
    name = "physics_checker"

    def __init__(self, persist: int = 2, lag_coef: np.ndarray | None = None,
                 scales: tuple[float, float, float] = (1.0, 1.0, 1.0)):
        self.persist = persist
        self.lag_coef = np.zeros((EPISODE_STEPS - LIFT_START, 3)) if lag_coef is None else np.asarray(lag_coef)
        self.scales = tuple(scales)
        from ..detectors import FollowCheckerV0, GapFollowChecker   # lazy: detectors registers this class
        self._gap = GapFollowChecker(persist)
        self._follow = FollowCheckerV0(persist)

    # ---- rules (each causal: uses only the prefix and the plan) ----
    def raw_sag(self, view) -> np.ndarray:
        k = np.arange(len(view["t"]))
        z_plan, _ = planned_target(view["plan"], k)
        return z_plan - view["tcp"][:, 2]

    def mass_score(self, view) -> float:
        t = len(view["t"]) - 1
        if t < LIFT_START:
            return -1.0
        lo = max(LIFT_START, t - self.persist + 1)
        steps = np.arange(lo, t + 1)
        expected = self.lag_coef[steps - LIFT_START] @ _poly(view["plan"]["lift_speed"])
        return float((self.raw_sag(view)[steps] - expected).min())

    def rule_scores(self, view) -> tuple[float, float, float]:
        return self._gap.gap_score(view), self._follow.score(view), self.mass_score(view)

    def score(self, view):
        return max(s / c for s, c in zip(self.rule_scores(view), self.scales))

    def _rules_all(self, obs: dict) -> np.ndarray:
        """(3, T) raw rule scores for every step: gap, micro-slip, mass."""
        from ..sim import PHASE_START
        from .features import CUBE_WIDTH
        T, p = len(obs["t"]), self.persist
        def held(x, start):          # min over the last p steps, never reaching back before `start`
            out = np.empty(T)
            for t in range(T):
                out[t] = x[max(start, t - p + 1): t + 1].min() if t >= start else np.nan
            return out
        gap = held(CUBE_WIDTH - obs["fingers"].sum(1), PHASE_START["close"])
        gap = np.where(np.isnan(gap), -1.0, gap)
        g = obs["tcp"][:, 2] - obs["tcp"][min(LIFT_START, T - 1), 2]
        c = obs["tracked_cube"][:, 2] - obs["tracked_cube"][min(LIFT_START, T - 1), 2]
        fol = np.where(np.arange(T) >= LIFT_START, held(g - c, LIFT_START), 0.0)
        resid = np.full(T, np.nan)
        resid[LIFT_START:] = self.raw_sag(obs)[LIFT_START:] - self.lag_coef[: T - LIFT_START] @ _poly(obs["plan"]["lift_speed"])
        mass = np.where(np.arange(T) >= LIFT_START, held(resid, LIFT_START), -1.0)
        return np.array([gap, fol, mass])

    def score_all(self, obs: dict) -> np.ndarray:
        """Batch path for speed; tests check it equals run_detector (the streaming path)."""
        return (self._rules_all(obs) / np.array(self.scales)[:, None]).max(0)

    # ---- fitting (training data only) ----
    def fit(self, observations: list[dict], success_observations: list[dict]) -> "PhysicsChecker":
        """observations: any training attempts (no labels used) for the controller-lag model.
        success_observations: training successes, for the equal-split rule scales."""
        from ..evaluate import DEADLINE_STEP, WINDOW_START
        V = np.stack([_poly(o["plan"]["lift_speed"]) for o in observations])
        S = np.stack([self.raw_sag(o)[LIFT_START:] for o in observations])
        self.lag_coef = np.linalg.lstsq(V, S, rcond=None)[0].T          # (steps, 3)
        q = 1 - (1 - 0.95) / N_RULES     # alone, each rule interrupts ~1/3 of the 5% budget
        saved, self.scales = self.scales, (1.0, 1.0, 1.0)
        maxima = []
        for o in success_observations:      # per-rule window maxima via the (tested) batch path
            rs = self._rules_all(o)[:, WINDOW_START: DEADLINE_STEP + 1]
            maxima.append(rs.max(1))
        maxima = np.array(maxima)
        self.scales = saved
        self.scales = tuple(float(np.quantile(maxima[:, i], q)) for i in range(N_RULES))
        return self
