"""Decision 16: the recovery simulator matches the original, branches share one past, and models see only that past."""
import pathlib
import sys
from importlib import import_module

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from graspwarn import recovery as R  # noqa: E402
from graspwarn.observe import ALLOWED_KEYS, GROUND_TRUTH_KEYS, NoiseModel  # noqa: E402
from graspwarn.randomize import sample_params  # noqa: E402
from graspwarn.sim import make_env, run_attempt  # noqa: E402

ERR = (0.004, -0.006)


@pytest.fixture(scope="module")
def runs():
    env, rng = make_env(), np.random.default_rng(5)
    out = []
    for i in range(3):
        p = sample_params(rng, seed=900 + i)
        env.reset(seed=0, options={"reconfigure": True})        # clear contact data left by the previous run
        out.append((run_attempt(env, p), {o: R.run_recovery(env, p, o, 90, ERR) for o in R.OPTIONS}))
    return out


def test_continue_reproduces_the_original_simulator(runs):
    for old, new in runs:
        for k in R.STEPS:
            np.testing.assert_array_equal(old[k], new["continue"][k])


def test_all_options_share_the_past_and_then_differ(runs):
    for _, new in runs:
        for o in R.OPTIONS[1:]:
            for k in R.STEPS:
                np.testing.assert_array_equal(new["continue"][k][:91], new[o][k][:91])
            assert not np.array_equal(new["continue"]["action"][91:130], new[o]["action"][91:130])
        assert (new["squeeze"]["action"][91:, 3] == R.HARD).all()


def test_regrasp_lifts_again_for_as_long(runs):
    for _, new in runs:
        n = 91 + R.LOWER + R.OPEN + R.UP + R.OVER + R.DOWN + R.CLOSE + R.AFTER_LIFT
        assert len(new["regrasp"]["t"]) == len(new["regrasp_squeeze"]["t"]) == n
        assert (new["regrasp"]["action"][103:111, 3] == 1).all()


def test_decision_view_has_no_future_and_no_ground_truth(runs):
    for _, new in runs:
        views = [R.decision_view(new[o], NoiseModel(), np.random.default_rng(3)) for o in R.OPTIONS]
        for v in views:
            assert set(v) == ALLOWED_KEYS and not set(v) & GROUND_TRUTH_KEYS
            assert all(len(v[k]) == 91 for k in ("t", "tcp", "fingers", "tracked_cube", "action"))
            for k in ("tcp", "fingers", "tracked_cube", "action", "aim", "est_cube_xy"):   # what happens next can't show
                np.testing.assert_array_equal(v[k], views[0][k])
        garbage = {**new["regrasp"], "held": not new["regrasp"]["held"], "second_aim": np.full(2, 9.0)}
        for k in R.STEPS:
            garbage[k] = np.array(garbage[k]); garbage[k][91:] = 1
        w = R.decision_view(garbage, NoiseModel(), np.random.default_rng(3))
        np.testing.assert_array_equal(w["tracked_cube"], views[0]["tracked_cube"])


def test_save_and_load(runs, tmp_path):
    recs = [r for _, new in runs for r in new.values()]
    R.save_batch(tmp_path / "x.npz", recs, list(range(len(recs))))
    for a, b in zip(recs, R.load_batch(tmp_path / "x.npz")):
        np.testing.assert_allclose(a["cube"], b["cube"], atol=1e-6)
        assert (a["option"], a["held"], a["d"], a["params"]["lift_speed"]) == (b["option"], b["held"], b["d"], b["params"]["lift_speed"])


def test_costs():
    assert [R.cost(o) for o in R.OPTIONS] == pytest.approx([0, 0.2, 0.1, 0.3])


def test_new_draws_are_new():
    g = import_module("16_recovery_data")
    used = {20261203, 20261205, 20261224}
    assert not used & {s["master"] for s in g.SETS.values()}
    J = g.jobs("train")
    assert len(J) == 20000
    n = g.SETS["train"]["n"]
    g.SETS["train"]["n"] = 6000
    try:
        assert g.jobs("train") == J[:6000]            # growing the set left the first 6,000 alone
    finally:
        g.SETS["train"]["n"] = n
    seeds = [{j[1].seed for j in g.jobs(s)} for s in g.SETS]
    assert not (seeds[0] & seeds[1] or seeds[0] & seeds[2] or seeds[1] & seeds[2])
    J = J[:6000]
    d = np.array([j[4] for j in J])
    assert len(J) == 6000 and d.min() == 70 and d.max() == 90 and 0.47 < (d == 90).mean() < 0.53
    share = np.unique([j[3][0] for j in J], return_counts=True)[1] / len(J)
    assert (abs(share - 0.25) < 0.02).all()
