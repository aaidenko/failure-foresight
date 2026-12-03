"""An attempt's outcome must depend only on its own parameters, not on what ran before it.

  python -m pytest tests/      (or: python tests/test_determinism.py)
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from graspwarn.sim import AttemptParams, make_env, run_attempt  # noqa: E402


def test_no_state_leaks_between_attempts():
    env = make_env()
    a = AttemptParams(seed=32, cube_mass=0.5)
    first = run_attempt(env, a)
    run_attempt(env, AttemptParams(seed=31, cube_mass=0.25, friction=0.05, close_cmd=0.0))
    again = run_attempt(env, a)
    assert first["label"] == again["label"]
    np.testing.assert_allclose(first["cube"], again["cube"], atol=1e-6)


if __name__ == "__main__":
    test_no_state_leaks_between_attempts()
    print("ok")
