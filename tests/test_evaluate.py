"""The evaluation rule on hand-built score traces (no simulator needed)."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from graspwarn.evaluate import (DEADLINE_STEP, PRIMARY_FAR, SECONDARY_FARS, WINDOW_START, evaluate, first_alarm,  # noqa: E402
                                ms_since_lift, threshold_for_far)
from graspwarn.sim import EPISODE_STEPS, LIFT_START  # noqa: E402


def trace(spike_at=None, value=1.0):
    s = np.zeros(EPISODE_STEPS)
    if spike_at is not None:
        s[spike_at:] = value
    return s


def test_time_convention_and_deadline():
    assert ms_since_lift(LIFT_START) == 50          # first recorded lift state is 50 ms in
    assert ms_since_lift(LIFT_START - 1) == 0
    assert ms_since_lift(DEADLINE_STEP) == 300


def test_alarm_window_bounds():
    assert first_alarm(trace(WINDOW_START - 1), 0.5) == WINDOW_START   # already high when window opens
    assert first_alarm(trace(DEADLINE_STEP), 0.5) == DEADLINE_STEP     # last step that still counts
    assert first_alarm(trace(DEADLINE_STEP + 1), 0.5) is None          # too late: neither catch nor FA


def test_threshold_hits_target_false_alarm_rate():
    succ = [trace(WINDOW_START, v) for v in np.linspace(0, 1, 100)]
    thr = threshold_for_far(succ, far=0.05)
    assert np.mean([first_alarm(s, thr) is not None for s in succ]) <= 0.05


def test_evaluate_counts_and_excludes_unstable():
    scores = {"s1": trace(), "s2": trace(LIFT_START, 2), "f1": trace(LIFT_START, 2),
              "f2": trace(DEADLINE_STEP + 3, 2), "m1": trace(WINDOW_START, 2), "u1": trace(LIFT_START, 2)}
    labels = {"s1": "success", "s2": "success", "f1": "slip", "f2": "slip", "m1": "miss", "u1": "unstable"}
    r = evaluate(scores, labels, threshold=1.0)
    assert r["n_success"] == 2 and r["false_alarm_rate"] == 0.5
    assert r["catch_rate_slip"] == 0.5          # f2 alarms after the deadline
    assert r["catch_rate_miss"] == 1.0
    assert r["median_alarm_ms_slip"] == 50


def test_false_alarm_budget_is_pre_registered():
    assert PRIMARY_FAR == 0.05 and SECONDARY_FARS == (0.01,)   # change only with a logged decision
