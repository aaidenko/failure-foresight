"""Decision 16: train the world model and method 2 to rate recoveries. Uses the 6,000 one-option attempts; the
development set is only scored, never trained or tuned on.

  python experiments/16c_recovery_models.py prepare            # noisy sensor views and targets (once)
  python experiments/16c_recovery_models.py fit world 1000 0   # kind, setting, run (0-2)

Added 2026-12-31: settings 20000 and unseen20000 (all 20,000 attempts, 24,000 steps), and load_fitted for scoring saved
models on new attempts.

Settings: 500, 1000, 2000 (nested subsets, a different draw per run), all, unseen (all, minus re-grasp + squeeze).
Both kinds get 6 configurations, chosen by their own 5-fold held-out loss inside the setting's own data, and the
same step budget. The 5 fold nets of the best configuration are averaged. Saves dev P(held) to runs/16_recovery/pred/.
"""
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspwarn.methods.recovery_models import (C, FLAGS, MOMENTS, Fitted, FutureNet, HoldNet, fit,  # noqa: E402
                                               history, sensed_future, simple_rule)  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402
from graspwarn.recovery import OPTIONS, decision_view, load_batch  # noqa: E402

D = ROOT / "runs/16_recovery"
SEED, K, N_AUG = 20261231, 5, 3
SETTINGS = ("500", "1000", "2000", "all", "unseen")
FIRST = 6000                                          # those settings only use the original 6,000 attempts
BIG = {"20000": 24000, "unseen20000": 24000}          # setting -> steps
STEPS = int(os.environ.get("STEPS", 3000))             # STEPS=12000: diagnostic, longer training for both; saves to pred_12000/
GRID = {"direct": [dict(hidden=h, wd=w) for h in (64, 128, 256) for w in (1e-3, 3e-2)],
        "world": [dict(hidden=h, wd=1e-3, M=m) for h in (64, 128, 256) for m in (2, 4)]}


def load(name):
    return [r for f in sorted((D / name).glob("[0-9]*.npz")) for r in load_batch(f)]


def prepare():
    noise = NoiseModel()
    tr = load("train")
    H, Y = [], []
    for r in tr:
        rng = np.random.default_rng([SEED, r["id"]])
        H.append([history(decision_view(r, noise, rng)) for _ in range(N_AUG)])
        Y.append([sensed_future(observe(r, noise, rng), r["d"], r["option"]) for _ in range(N_AUG)])
    np.savez(D / "train_inputs.npz", H=np.array(H, np.float32), Y=np.array(Y), option=[OPTIONS.index(r["option"]) for r in tr],
             held=[r["held"] for r in tr], d=[r["d"] for r in tr], id=[r["id"] for r in tr])
    for name, s in (("dev", SEED + 1), ("dev2", SEED + 3)):
        prepare_dev(name, s, noise)


def prepare_dev(name, s, noise):
    dev = load(name)
    first = [r for r in dev if r["option"] == "continue"]
    views = [decision_view(r, noise, np.random.default_rng([s, r["id"]])) for r in first]
    held = {(r["id"], r["option"]): r["held"] for r in dev}
    Yd = {(r["id"], r["option"]): sensed_future(observe(r, noise, np.random.default_rng([s + 1, r["id"]])), r["d"], r["option"]) for r in dev}
    np.savez(D / f"{name}_inputs.npz", H=np.array([history(v) for v in views]), id=[r["id"] for r in first],
             held=[[held[r["id"], o] for o in OPTIONS] for r in first], Y=np.array([[Yd[r["id"], o] for o in OPTIONS] for r in first]),
             rule=[OPTIONS.index(simple_rule(v)) for v in views])


def rows(z, i, kind):
    """All noise draws of attempts i, flattened."""
    t = z["Y"][i].reshape(-1, *z["Y"].shape[2:]) if kind == "world" else np.repeat(z["held"][i], N_AUG).astype(np.float32)
    return {"H": z["H"][i].reshape(-1, *z["H"].shape[2:]), "flags": np.repeat(FLAGS[z["option"][i]], N_AUG, 0), "target": t}


def subset(z, setting, run):
    n = len(z["id"]) if setting in BIG else FIRST
    assert (z["id"] == np.arange(len(z["id"]))).all() and n in (FIRST, 20_000)
    if setting.startswith("unseen"):
        return np.flatnonzero(z["option"][:n] != OPTIONS.index("regrasp_squeeze"))
    order = np.random.default_rng([SEED, run]).permutation(n)
    if setting in BIG:
        return order
    return order if setting == "all" else order[: int(setting)]


def load_fitted(path, kind):
    """The 5 fold nets saved by main()."""
    out = []
    for state, *scaling in torch.load(path, weights_only=False):
        h, n_out = state["net.0.weight"].shape[0], state["net.4.weight"].shape[0]
        net = HoldNet(h) if kind == "direct" else FutureNet(h, n_out // (1 + 2 * MOMENTS * C))
        net.load_state_dict(state)
        out.append(Fitted(net, *scaling))
    return out


def main(kind, setting, run):
    torch.set_num_threads(1)
    steps, every = (BIG[setting], 200) if setting in BIG else (STEPS, 50)
    t0 = time.time()
    z = dict(np.load(D / "train_inputs.npz"))
    use = subset(z, setting, run)
    fold = np.random.default_rng([SEED, run, 9]).permutation(len(use)) % K
    best, log = None, []
    for cfg in GRID[kind]:
        res = [fit(kind, rows(z, use[fold != k], kind), rows(z, use[fold == k], kind), cfg, SEED + 100 * run + k, steps=steps, every=every) for k in range(K)]
        curve = np.mean([r[0] for r in res], 0)
        s = int(curve.argmin())
        log.append({**cfg, "steps": every * (s + 1), "held_out_loss": float(curve[s])})
        if best is None or curve[s] < best[0]:
            for r in res:
                r[2].net.load_state_dict(r[1][s])
            best = (curve[s], [r[2] for r in res], log[-1])
    Hd = np.load(D / "dev_inputs.npz")["H"]
    out = D / ("pred" if STEPS == 3000 else f"pred_{STEPS}")
    out.mkdir(exist_ok=True)
    np.savez(out / f"{kind}_{setting}_{run}.npz", p=np.mean([f.p_held(Hd) for f in best[1]], 0), log=json.dumps(log), best=json.dumps(best[2]))
    torch.save([(f.net.state_dict(), f.mean, f.std, f.tmean, f.tstd) for f in best[1]], out / f"{kind}_{setting}_{run}.pt")
    print(f"{kind} {setting} run {run}: {time.time() - t0:.0f} s, best {best[2]}", flush=True)


if __name__ == "__main__":
    prepare() if sys.argv[1] == "prepare" else main(sys.argv[2], sys.argv[3], int(sys.argv[4]))
