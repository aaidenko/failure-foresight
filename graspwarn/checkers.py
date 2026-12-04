"""Method 1: a simple checker that watches whether the cube moves with the gripper.

After lift onset, if the cube is held its height change should match the
gripper's. We track the lag  = (gripper rise) - (cube rise)  and alarm when it
exceeds `threshold` for `persist` consecutive steps. `persist` is a crude
low-pass filter: it trades a little delay for robustness to single noisy frames.
Both knobs set the false-alarm rate; later we tune them to match the other methods.
"""
import numpy as np

from .sim import LIFT_START


def height_lag(obs: dict, lift_start: int = LIFT_START) -> np.ndarray:
    g = obs["tcp"][:, 2] - obs["tcp"][lift_start, 2]
    c = obs["tracked_cube"][:, 2] - obs["tracked_cube"][lift_start, 2]
    lag = g - c
    lag[:lift_start] = 0.0
    return lag


def follow_checker(obs: dict, threshold: float = 0.015, persist: int = 2,
                   lift_start: int = LIFT_START):
    """Return (alarm_step or None, lag signal)."""
    lag = height_lag(obs, lift_start)
    run = 0
    for t in range(lift_start, len(lag)):
        run = run + 1 if lag[t] > threshold else 0
        if run >= persist:
            return t, lag
    return None, lag
