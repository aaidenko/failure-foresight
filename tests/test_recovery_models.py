"""Decision 16 models: what they see, what they are trained on, and the hold-chance arithmetic."""
import inspect
import pathlib
import sys
from importlib import import_module

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from graspwarn import recovery as R  # noqa: E402
from graspwarn.methods import recovery_models as M  # noqa: E402
from graspwarn.observe import NoiseModel  # noqa: E402
from graspwarn.randomize import sample_params  # noqa: E402
from graspwarn.sim import make_env  # noqa: E402

E = import_module("16c_recovery_models")


def test_inputs_and_rule_ignore_the_future_and_the_truth():
    r = R.run_recovery(make_env(), sample_params(np.random.default_rng(8), seed=950), "regrasp", 88, (0.004, 0.002))
    view = lambda q: R.decision_view(q, NoiseModel(), np.random.default_rng(1))  # noqa: E731
    bad = {**r, "held": not r["held"], "second_aim": np.full(2, 9.0), "cube_q": np.ones_like(r["cube_q"])}
    for k in ("tcp", "cube", "fingers", "action"):
        bad[k] = r[k].copy(); bad[k][89:] = 7
    np.testing.assert_array_equal(M.history(view(r)), M.history(view(bad)))
    assert M.simple_rule(view(r)) == M.simple_rule(view(bad))
    k = M.moments(88, "regrasp", len(r["t"]))
    assert (np.diff(k) > 0).all() and k[0] == 98 and k[-1] == len(r["t"]) - 1


def test_world_model_targets_never_include_the_outcome():
    assert "held" not in inspect.getsource(M.sensed_future).split('"""')[-1]
    z = {"H": np.zeros((4, 3, 10, 16)), "Y": np.random.rand(4, 3, 4, 5), "option": np.arange(4), "held": np.array([1, 0, 1, 0], bool)}
    a = E.rows(z, np.arange(4), "world")
    b = E.rows({**z, "held": ~z["held"]}, np.arange(4), "world")
    assert all(np.array_equal(a[k], b[k]) for k in a) and a["target"].shape == (12, 4, 5)
    np.testing.assert_array_equal(a["target"][3:6], z["Y"][1])
    np.testing.assert_array_equal(a["flags"][9:], np.ones((3, 2)))           # option 3 = re-grasp and squeeze


def test_mixture_loss_and_hold_chance_by_hand():
    net = M.FutureNet(8, 2)
    for p in net.parameters():
        torch.nn.init.zeros_(p)
    n, last = net.n, net.net[-1]
    with torch.no_grad():
        o = last.bias.data.view(2, -1)
        o[0, 0], o[1, 0] = np.log(3.0), 0.0                                  # weights 0.75 / 0.25
        o[:, 1 + n:] = -6
        o[0, n - 1], o[1, n - 1] = 0.15, 0.0                                 # future 0 ends 15 cm up, future 1 on the table
    x = torch.zeros(1, M.N_IN)
    y = torch.zeros(1, n)
    d = torch.distributions
    sd = np.exp(-3)
    lp = [np.log(w) + d.Normal(o[m, 1:1 + n].detach(), sd).log_prob(y[0]).sum().item() for m, w in ((0, .75), (1, .25))]
    want = -(np.logaddexp(*lp) + 0.5 * n * np.log(2 * np.pi)) / n
    assert abs(net.loss(x, y).item() - want) < 1e-5
    tstd = np.full((4, 5), 0.02); tstd[:, 3] = 1.0
    above = lambda m: 1 - d.Normal(m, sd).cdf(torch.tensor(0.05)).item()     # chance of ending over 5 cm up  # noqa: E731
    assert abs(net.p_held(x, np.zeros((4, 5)), tstd, draws=20000)[0] - (0.75 * above(0.15) + 0.25 * above(0.0))) < 0.01


def test_saved_models_reload_exactly(tmp_path):
    rng = np.random.default_rng(0)
    H = rng.normal(size=(60, 10, 16)).astype(np.float32)
    for kind, t in (("direct", rng.integers(0, 2, 60).astype(np.float32)), ("world", rng.normal(size=(60, 4, 5)).astype(np.float32))):
        d = {"H": H, "flags": M.FLAGS[np.arange(60) % 4], "target": t}
        f = M.fit(kind, d, d, dict(hidden=8, wd=0, M=3), 0, steps=4, every=2)[2]
        torch.save([(f.net.state_dict(), f.mean, f.std, f.tmean, f.tstd)], tmp_path / kind)
        np.testing.assert_array_equal(E.load_fitted(tmp_path / kind, kind)[0].p_held(H), f.p_held(H))


def test_subsets_are_nested_and_unseen_leaves_the_combination_out():
    z = {"id": np.arange(6000), "option": np.arange(6000) % 4}
    for run in range(3):
        s = [set(E.subset(z, n, run)) for n in ("500", "1000", "2000", "all")]
        assert [len(q) for q in s] == [500, 1000, 2000, 6000] and s[0] < s[1] < s[2] < s[3]
    big = {"id": np.arange(20000), "option": np.arange(20000) % 4}
    for s in ("500", "all", "unseen"):                # adding data must not change the original settings
        np.testing.assert_array_equal(E.subset(z, s, 1), E.subset(big, s, 1))
    assert len(E.subset(big, "20000", 0)) == 20000 and len(E.subset(big, "unseen20000", 0)) == 15000
    assert set(z["option"][E.subset(z, "unseen", 0)]) == set(big["option"][E.subset(big, "unseen20000", 0)]) == {0, 1, 2}
    assert len(E.GRID["world"]) == len(E.GRID["direct"]) == 6
