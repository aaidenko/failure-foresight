"""Evaluation rule (decision 2, 2026-12-04): how detector scores become catches and false alarms.

Window: alarms count from the start of the close phase up to the DEADLINE, 300 ms after lift
onset. Alarms after the deadline are too late to act on, so they count as neither catches nor
false alarms.
Matched false-alarm rate: each method's threshold is chosen on TRAINING successes so that a
target fraction of them would be interrupted. That threshold is then applied unchanged to the
test set (choosing it on the test set would flatter every method).
Unstable attempts are excluded from scoring (decision 1).

False-alarm budget (decision 3, 2026-12-04): the PRIMARY budget is 5% (1 in 20 training successes
interrupted). It's used for tuning and for the headline comparison, because 442 training / 176 test
successes can actually pin it down. 1% is reported only as a SECONDARY point on the trade-off
curve: its threshold rests on ~4 training successes and its test rate (~2 expected false alarms)
can't be verified, so no conclusion hangs on it.

Time convention: the state recorded at step index k (k >= LIFT_START) is (k - LIFT_START + 1) x 50 ms
after lift onset, because index LIFT_START is recorded *after* the first lift command is applied.
Negative values = before the lift.
"""
from __future__ import annotations

import numpy as np

from .sim import CONTROL_HZ, LIFT_START, PHASE_START

STEP_MS = 1000 // CONTROL_HZ
DEADLINE_MS = 300
WINDOW_START = PHASE_START["close"]
DEADLINE_STEP = LIFT_START + DEADLINE_MS // STEP_MS - 1   # last step whose alarm still counts
PRIMARY_FAR = 0.05                 # decision 3: headline comparison + tuning
SECONDARY_FARS = (0.01,)           # reported on the trade-off curve only, flagged low-confidence


def ms_since_lift(step: int) -> int:
    return (step - LIFT_START + 1) * STEP_MS


def first_alarm(scores: np.ndarray, threshold: float) -> int | None:
    """First step in [WINDOW_START, DEADLINE_STEP] with score > threshold, else None."""
    w = np.asarray(scores)[WINDOW_START: DEADLINE_STEP + 1]
    idx = np.flatnonzero(w > threshold)
    return None if len(idx) == 0 else int(WINDOW_START + idx[0])


def window_max(scores: np.ndarray) -> float:
    return float(np.max(np.asarray(scores)[WINDOW_START: DEADLINE_STEP + 1]))


def threshold_for_far(success_scores: list[np.ndarray], far: float) -> float:
    """Smallest threshold at which at most `far` of these successes would raise an alarm in the window."""
    m = np.sort([window_max(s) for s in success_scores])
    if len(m) == 0:
        raise ValueError("need training successes to set a threshold")
    k = int(np.floor(far * len(m)))          # number of successes we're allowed to interrupt
    return float(m[len(m) - k - 1]) if k < len(m) else -np.inf


def evaluate(scores: dict[str, np.ndarray], labels: dict[str, str], threshold: float) -> dict:
    """Catch rates (by failure type), false-alarm rate, and alarm times at a fixed threshold."""
    out = {"threshold": threshold}
    alarms = {a: first_alarm(s, threshold) for a, s in scores.items() if labels[a] != "unstable"}
    succ = [a for a in alarms if labels[a] == "success"]
    out["n_success"] = len(succ)
    out["false_alarm_rate"] = float(np.mean([alarms[a] is not None for a in succ])) if succ else float("nan")
    for group, members in (("slip", ("slip",)), ("miss", ("miss",)), ("failure", ("slip", "miss"))):
        ids = [a for a in alarms if labels[a] in members]
        caught = [a for a in ids if alarms[a] is not None]
        out[f"n_{group}"] = len(ids)
        out[f"catch_rate_{group}"] = len(caught) / len(ids) if ids else float("nan")
        out[f"median_alarm_ms_{group}"] = (float(np.median([ms_since_lift(alarms[a]) for a in caught]))
                                          if caught else float("nan"))
    return out


def catch_curve(scores: dict[str, np.ndarray], labels: dict[str, str], threshold: float,
                group=("slip", "miss")) -> tuple[np.ndarray, np.ndarray]:
    """Fraction of failures in `group` alarmed by each time (ms since lift onset), at a fixed threshold.

    Extends past the deadline (up to the end of the episode) so the deadline's sensitivity is visible.
    """
    ids = [a for a, l in labels.items() if l in group]
    T = len(next(iter(scores.values())))
    steps = np.arange(WINDOW_START, T)
    first = []
    for a in ids:
        idx = np.flatnonzero(np.asarray(scores[a])[WINDOW_START:] > threshold)
        first.append(np.inf if len(idx) == 0 else WINDOW_START + idx[0])
    first = np.asarray(first)
    frac = np.array([(first <= s).mean() if len(first) else np.nan for s in steps])
    return np.array([ms_since_lift(s) for s in steps]), frac
