"""Information rules (see graspwarn/observe.py): detectors get no ground truth and no future data.

  python -m pytest tests/test_information_rules.py -q
"""
import pathlib
import re
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graspwarn.detectors import REGISTRY, run_detector  # noqa: E402
from graspwarn.observe import (ALLOWED_KEYS, GROUND_TRUTH_KEYS, NoiseModel, STEP_KEYS,  # noqa: E402
                               observe, stream)
from graspwarn.randomize import sample_params  # noqa: E402
from graspwarn.sim import LIFT_START, PLAN_FIELDS, make_env, run_attempt  # noqa: E402

HIDDEN_FIELDS = ("cube_xy", "cube_yaw", "perception_error", "cube_mass", "cube_friction",
                 "finger_friction", "com_offset")


@pytest.fixture(scope="module")
def attempt():
    p = sample_params(np.random.default_rng(123), seed=0)
    rec = run_attempt(make_env(), p)
    obs = observe(rec, NoiseModel(), np.random.default_rng(0))
    return rec, obs


def _numbers(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _numbers(v)
    else:
        yield from np.asarray(x, dtype=float).ravel()


# ---------- no ground truth ----------
def test_observation_keys_are_allowed_and_not_ground_truth(attempt):
    _, obs = attempt
    assert set(obs) == ALLOWED_KEYS
    assert not (set(obs) & GROUND_TRUTH_KEYS)


def test_plan_contains_only_plan_fields(attempt):
    _, obs = attempt
    assert set(obs["plan"]) == set(PLAN_FIELDS)


def test_no_hidden_factor_value_appears_in_observation(attempt):
    """Value-matching is a coarse leak check (coincidences happen: t = 12/20 s = 0.6 once matched
    finger_friction = 0.6). The time grid is fixed and known, so it is excluded."""
    rec, obs = attempt
    seen = np.fromiter(_numbers({k: v for k, v in obs.items() if k != "t"}), float)
    for f in HIDDEN_FIELDS:
        for v in np.ravel(rec["params"][f]):
            assert not np.any(np.isclose(seen, v, rtol=0, atol=1e-12)), f"hidden {f}={v} leaked"


def test_tracked_cube_and_estimate_are_not_truth(attempt):
    rec, obs = attempt
    assert not np.allclose(obs["tracked_cube"], rec["cube"])
    true_xy = rec["cube"][0, :2]
    assert not np.allclose(obs["est_cube_xy"], true_xy, atol=1e-6)


def test_observation_is_a_copy(attempt):
    rec, obs = attempt
    before = rec["action"].copy()
    obs["action"][:] = 99
    np.testing.assert_array_equal(rec["action"], before)
    obs["action"][:] = before  # restore for other tests


# ---------- no future data ----------
def test_stream_views_are_prefixes(attempt):
    _, obs = attempt
    for t, view in stream(obs):
        for k in STEP_KEYS:
            assert len(view[k]) == t + 1


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_detector_score_ignores_the_future(attempt, name):
    """Scrambling everything after step t0 must not change any score at steps <= t0."""
    _, obs = attempt
    det = REGISTRY[name]
    base = run_detector(det, obs)
    rng = np.random.default_rng(1)
    for t0 in (LIFT_START - 1, LIFT_START + 5, LIFT_START + 30):
        fake = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs.items()}
        for k in STEP_KEYS:
            if k != "t":
                fake[k][t0 + 1:] = rng.normal(0, 1, fake[k][t0 + 1:].shape)
        np.testing.assert_array_equal(run_detector(det, fake)[: t0 + 1], base[: t0 + 1],
                                      err_msg=f"{name} used data after step {t0}")


# ---------- lint: detector code must not reach for ground truth ----------
FORBIDDEN = [r"""\[\s*['"](cube|cube_q|is_grasped|params|label|label_v0)['"]\s*\]""",
             r"load_attempt", r"label_outcome", r"\bu\.cube\b", r"\.unwrapped"]


def test_detector_source_does_not_touch_ground_truth():
    files = [ROOT / "graspwarn" / "detectors.py"] + sorted((ROOT / "graspwarn" / "methods").glob("*.py"))
    for f in files:
        src = f.read_text()
        for pat in FORBIDDEN:
            m = re.search(pat, src)
            assert m is None, f"{f.name}: forbidden ground-truth access {m.group(0)!r}"


@pytest.mark.parametrize("arch", ["mlp", "gru"])
def test_learned_batch_path_matches_streaming(attempt, arch):
    """score_all (used for speed in training/eval) must equal the causal streaming scores."""
    from graspwarn.methods.predictor import FailurePredictor
    _, obs = attempt
    det = FailurePredictor(arch)
    np.testing.assert_allclose(det.score_all(obs), run_detector(det, obs), rtol=1e-4, atol=1e-6)



@pytest.mark.parametrize("H", [5, 20])
@pytest.mark.parametrize("prob", [False, True])
def test_world_model_batch_path_matches_streaming(attempt, H, prob):
    from graspwarn.methods.world_model import ProbWorldModel, WorldModel
    _, obs = attempt
    det = ProbWorldModel(H) if prob else WorldModel(H)
    np.testing.assert_allclose(det.score_all(obs), run_detector(det, obs), rtol=1e-4, atol=1e-7)


def test_planned_target_matches_the_simulated_plan(attempt):
    """The world model's 'planned motion' input must equal what the script actually targeted."""
    from graspwarn.methods.features import planned_target
    rec, obs = attempt
    k = np.arange(len(rec["t"]))
    z, grip = planned_target(obs["plan"], k)
    # the recorded command is (target - tcp_before) / 0.1 (unclipped while small); its grip part is exact
    np.testing.assert_allclose(grip, rec["action"][:, 3], atol=1e-6)
    lifting = k >= LIFT_START
    tcp_before = np.vstack([rec["tcp"][:1], rec["tcp"][:-1]])
    small = np.abs(rec["action"][:, 2]) < 0.99
    np.testing.assert_allclose((z - tcp_before[:, 2])[small & lifting] / 0.1, rec["action"][small & lifting, 2], atol=2e-3)



def test_physics_checker_batch_path_matches_streaming(attempt):
    from graspwarn.methods.physics import PhysicsChecker
    _, obs = attempt
    rng = np.random.default_rng(3)
    det = PhysicsChecker(lag_coef=rng.normal(0, 1e-3, (235 - LIFT_START, 3)), scales=(0.002, 0.01, 0.001))
    np.testing.assert_allclose(det.score_all(obs), run_detector(det, obs), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("H", [5, 20])
@pytest.mark.parametrize("M", [1, 2])
def test_rich_world_model_batch_path_matches_streaming(attempt, H, M):
    from graspwarn.methods.rich_world_model import RichWorldModel
    _, obs = attempt
    det = RichWorldModel(H, M)
    np.testing.assert_allclose(det.score_all(obs), run_detector(det, obs), rtol=1e-4, atol=1e-6)


def test_mixture_score_and_likelihood_by_hand():
    """Two futures, weights 1/4 and 3/4: one holds, one drops 2 cm. Expected score 1.5 cm."""
    import torch
    from graspwarn.methods.rich_world_model import expected_drop, mixture_nll
    mu = np.zeros((1, 2, 3, 5), np.float32)
    mu[0, 1, :, 2] = [0.0, -0.01, -0.02]
    np.testing.assert_allclose(expected_drop(np.array([[0.25, 0.75]]), mu), [0.015], atol=1e-7)
    # against torch's own mixture distribution
    torch.manual_seed(0)
    logit, m, lv, y = torch.randn(4, 2), torch.randn(4, 2, 3, 5), torch.randn(2, 3, 5), torch.randn(4, 3, 5)
    D = torch.distributions
    comp = D.Independent(D.Normal(m, (0.5 * lv).exp().expand_as(m)), 2)
    ref = -D.MixtureSameFamily(D.Categorical(logits=logit), comp).log_prob(y).mean() / 15
    got = mixture_nll((logit, m, lv), y)
    np.testing.assert_allclose(got.item() + 0.5 * np.log(2 * np.pi), ref.item(), rtol=1e-5)


@pytest.mark.parametrize("H", [5, 20])
@pytest.mark.parametrize("mode", ["forecast", "now", "drop"])
def test_latent_world_model_batch_path_matches_streaming(attempt, H, mode):
    from graspwarn.methods.latent_world_model import LatentWorldModel
    _, obs = attempt
    det = LatentWorldModel(H, mode=mode)
    batch = det.score_all(obs)
    assert np.ptp(batch) > 0
    np.testing.assert_allclose(batch, run_detector(det, obs), rtol=1e-3, atol=1e-5)


def test_latent_penalty_ignores_a_clock_and_punishes_collapse():
    """A summary that only encodes the step and lift speed must score as badly as a constant one."""
    import torch
    from graspwarn.methods.latent_world_model import residual, variation_penalty
    torch.manual_seed(0)
    v = torch.rand(4, 256) * 0.01 + 0.003
    clock = torch.stack([torch.arange(4.)[:, None] + 300 * v, 1e4 * v ** 2], -1)
    var_clock, _ = variation_penalty(residual(clock, v))
    var_const, _ = variation_penalty(residual(torch.ones(4, 256, 2), v))
    var_good, cov_good = variation_penalty(residual(1.2 * torch.randn(4, 256, 2), v))
    x = 1.2 * torch.randn(4, 256, 1)
    _, cov_dup = variation_penalty(residual(torch.cat([x, x], -1), v))
    assert var_clock > 0.9 and var_const > 0.9 and var_good < 0.05
    assert cov_dup > 20 * cov_good


def test_healthy_distance_flags_only_departures_beyond_speed():
    from graspwarn.methods.latent_world_model import Healthy
    rng = np.random.default_rng(0)
    v = rng.uniform(0.003, 0.012, 2000)
    Z = rng.normal(0, 1, (2000, 21, 3)) + 500 * v[:, None, None]
    h = Healthy.fit(Z, v)
    s = np.arange(21)
    typical = h.distance(np.tile(500 * 0.011, (21, 3)), s, 0.011)
    odd = h.distance(np.tile(500 * 0.011 + 5, (21, 3)), s, 0.011)
    assert typical.max() < 0.3 and odd.min() > 4


@pytest.mark.parametrize("H", [5, 20])
@pytest.mark.parametrize("mode", ["drop", "share"])
def test_generative_world_model_batch_path_matches_streaming(attempt, H, mode):
    from graspwarn.methods.generative_world_model import GenerativeWorldModel
    _, obs = attempt
    det = GenerativeWorldModel(H, mode=mode, drop_cm=0.5)      # low cutoff: the untrained net's futures are small
    det.tstd = det.tstd * 0.01
    batch = det.score_all(obs)
    assert np.ptp(batch) > 0
    np.testing.assert_allclose(batch, run_detector(det, obs), rtol=1e-3, atol=1e-5)
    np.testing.assert_array_equal(batch, det.score_all(obs))    # fixed noise: repeatable


def test_flow_matching_learns_a_branching_future():
    """Toy check of the loss and sampler: from identical inputs, 30% of futures end at -4, the rest at 0."""
    import torch
    from graspwarn.methods.generative_world_model import FlowNet, flow_loss, generate
    torch.manual_seed(0)
    net = FlowNet(1)
    x = torch.zeros(4096, net.n_in)
    y = 0.1 * torch.randn(4096, 2, 5)
    y[torch.rand(4096) < 0.3, 1, 2] -= 4
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    for _ in range(1200):
        b = torch.randint(4096, (512,))
        opt.zero_grad(); flow_loss(net, x[b], y[b]).backward(); opt.step()
    out = generate(net, x[:1], torch.randn(1000, 2, 5))[0]
    end = out[:, 1, 2].numpy()
    assert 0.2 < (end < -2).mean() < 0.4
    assert ((end < -1) & (end > -3)).mean() < 0.1               # few futures stuck in between
