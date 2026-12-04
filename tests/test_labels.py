"""Your labeller. This FAILS until graspwarn.labels.label_outcome is implemented.

Add your own cases here once you've decided the definitions, e.g. a hand-built
recording where the cube creeps but never falls, and the label you want for it.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from graspwarn.labels import LABELS, label_outcome  # noqa: E402
from graspwarn.sim import AttemptParams, make_env, run_attempt  # noqa: E402


def test_label_outcome_is_implemented_and_returns_a_label():
    rec = run_attempt(make_env(), AttemptParams(seed=0))  # nominal aligned grasp
    assert label_outcome(rec) in LABELS
