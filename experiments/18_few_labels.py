"""Decision 18: few labelled failures, the rest mistakenly counted as successes. TRAINING split only.

  python experiments/18_few_labels.py method2 20    # train method 2 with 20 labelled failures per training fold (or 'all')
  python experiments/18_few_labels.py removed 20    # the same, but the other failures are left out of training
  python experiments/18_few_labels.py removed20 20  # diagnostic: the same with a fixed 20 epochs
  python experiments/18_few_labels.py latent        # refit the latent model's healthy range for every label count
  python experiments/18_few_labels.py check         # the faster training code must match the original method 2

Saves out-of-fold scores to runs/fewlabels/. 18b_compare_few_labels.py reads them.
"""
import copy
import json
import pathlib
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspwarn import store  # noqa: E402
from graspwarn.evaluate import DEADLINE_STEP, WINDOW_START  # noqa: E402
from graspwarn.methods.features import N_FEATURES, step_features  # noqa: E402
from graspwarn.methods.latent_world_model import Healthy, LatentWorldModel, model_inputs  # noqa: E402
from graspwarn.methods.predictor import (WINDOW, FailurePredictor, WindowMLP, fit_scaling, normalize,  # noqa: E402
                                         windows)
from graspwarn.observe import NoiseModel, observe  # noqa: E402

SEED, K, N_AUG, N_PICKS, MAX_EPOCHS = 20261205, 5, 3, 5, 40
COUNTS, LATENT_SEEDS = [5, 10, 20, 50, 100, "all"], (0, 7, 11)
OUT = ROOT / "runs/fewlabels"
NOW = np.arange(WINDOW_START, DEADLINE_STEP + 1)


def load():
    df = store.read_index("05_main")
    tr = df[(df.split == "train") & (df.label != "unstable")].reset_index(drop=True)
    fold = np.array([json.load(open(ROOT / "runs/models/method2_meta.json"))["fold"][a] for a in tr.attempt_id])
    return list(tr.attempt_id), tr.label.to_numpy(), fold


def labelled(labels, fold, k, n, pick):
    """Which failures carry a label for fold k. n of them in the training part; the same share of the
    held-out part. Picks are nested: a smaller n is always a subset of a larger one."""
    rng = np.random.default_rng([SEED, k, pick])
    known = np.zeros(len(labels), bool)
    fails = [np.flatnonzero((labels != "success") & part) for part in (fold != k, fold == k)]
    order = [rng.permutation(f) for f in fails]
    n_train = len(fails[0]) if n == "all" else n
    known[order[0][:n_train]] = True
    known[order[1][: max(1, round(n_train / len(fails[0]) * len(fails[1]))) if n_train else 0]] = True
    return known


def available(labels, known):
    """The 'failures are rare' version: unlabelled failures don't exist for training. Successes and labelled ones do."""
    return (labels == "success") | known


def observations(ids, seed_offset=0):
    recs = [store.load_attempt("05_main", a) for a in ids]
    ev, au = np.random.default_rng(0), np.random.default_rng(SEED + seed_offset)
    return [observe(r, NoiseModel(), ev) for r in recs], [[observe(r, NoiseModel(), au) for _ in range(N_AUG)] for r in recs]


def method2(n, weighted=True, picks=N_PICKS, removed=False, epoch=None):
    torch.set_num_threads(2)
    ids, labels, fold = load()
    ev, au = observations(ids)
    T = DEADLINE_STEP + 1
    Fe = np.stack([step_features(o)[:T] for o in ev])
    Fa = np.stack([[step_features(o)[:T] for o in os] for os in au])

    def rows(F, mean, std):          # the 21 window steps' flattened look-back windows, (attempts, 21, WINDOW*F)
        return torch.from_numpy(np.stack([windows(normalize(f, mean, std))[NOW] for f in F]))

    def prepare(k, use):             # training rows come from `use` only; every held-out attempt gets scored
        t = (fold != k) & use
        mean, std = fit_scaling(Fa[t][:, :, NOW].reshape(-1, N_FEATURES))
        return rows(Fa[t].reshape(-1, T, N_FEATURES), mean, std), rows(Fe[fold == k], mean, std)

    everyone = np.ones(len(ids), bool)
    data = None if removed else [prepare(k, everyone) for k in range(K)]
    out = {}
    for pick in range(picks):
        t0, curves, states, held = time.time(), [], [], []
        for k in range(K):
            known = labelled(labels, fold, k, n, pick)
            use = available(labels, known) if removed else everyone
            xt, x_all = prepare(k, use) if removed else data[k]
            held.append(x_all)
            xv = x_all[torch.from_numpy(use[fold == k])]          # epoch choice: only attempts that exist for training
            y = known.astype(np.float32)
            yt, yv = torch.from_numpy(np.repeat(y[(fold != k) & use], N_AUG)), torch.from_numpy(y[(fold == k) & use])
            w = (1 - yt).sum() / yt.sum() if weighted else torch.tensor(1.0)
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=w)
            torch.manual_seed(SEED + k + 1000 * pick)
            net = WindowMLP()
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
            g = torch.Generator().manual_seed(SEED + k + 1000 * pick)
            curve, st = [], []
            for _ in range(MAX_EPOCHS):
                for b in torch.randperm(len(xt), generator=g).split(64):
                    z = net.net(xt[b]).squeeze(-1)
                    loss = loss_fn(z, yt[b][:, None].expand_as(z))
                    opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    z = net.net(xv).squeeze(-1)
                    curve.append(loss_fn(z, yv[:, None].expand_as(z)).item())
                st.append(copy.deepcopy(net.state_dict()))
            curves.append(curve); states.append(st)
        best = int(np.argmin(np.mean(curves, 0))) if epoch is None else epoch - 1
        s = np.zeros((len(ids), T))
        for k, xv in enumerate(held):
            net.load_state_dict(states[k][best])
            with torch.no_grad():
                # the raw output, not the probability: same ranking, no ties when probabilities saturate at 1
                s[np.ix_(fold == k, NOW)] = net.net(xv).squeeze(-1).numpy()
        out[f"p{pick}"] = s
        print(f"method 2{' (others removed)' if removed else ''}, {n} labels, pick {pick}: epoch {best + 1}, {time.time() - t0:.0f} s", flush=True)
    return out


def check():
    """The faster training code (only the 21 window rows) against the original. In single precision, rounding
    differences grow during training, so weights are compared in double and results by catch rate."""
    from graspwarn.evaluate import PRIMARY_FAR, evaluate, threshold_for_far
    from graspwarn.methods.predictor import windows_torch
    ids, labels, fold = load()
    ev, au = observations(ids)
    T, t = DEADLINE_STEP + 1, fold != 0
    X = np.stack([step_features(o)[:T] for i in np.flatnonzero(t) for o in au[i]])
    mean, std = fit_scaling(X[:, NOW].reshape(-1, N_FEATURES))
    full = torch.from_numpy(normalize(X, mean, std)).double()
    fast = torch.from_numpy(np.stack([windows(normalize(f, mean, std))[NOW] for f in X])).double()
    assert torch.equal(windows_torch(full)[:, NOW], fast)
    y = torch.from_numpy(np.repeat((labels[t] != "success").astype(float), N_AUG))
    weights = []
    for quick in (False, True):
        torch.manual_seed(SEED)
        net, g = WindowMLP().double(), torch.Generator().manual_seed(SEED)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        for _ in range(5):
            for b in torch.randperm(len(y), generator=g).split(64):
                z = net.net(fast[b]).squeeze(-1) if quick else net(full[b])[:, NOW]
                loss = nn.functional.binary_cross_entropy_with_logits(z, y[b][:, None].expand_as(z))
                opt.zero_grad(); loss.backward(); opt.step()
        weights.append(torch.cat([q.detach().flatten() for q in net.parameters()]))
    d = (weights[0] - weights[1]).abs().max().item()
    print(f"largest weight difference after 5 epochs, double precision: {d:.2g}")
    assert d < 1e-10
    dets = [FailurePredictor.load(ROOT / f"runs/models/method2_mlp_fold{k}.pt") for k in range(K)]
    old = np.stack([dets[f].score_all(o)[: T] for f, o in zip(fold, ev)])
    lab = dict(zip(ids, labels))
    for name, s in (("original", old), ("new code, all labels, no weighting", method2("all", weighted=False, picks=1)["p0"])):
        thr = threshold_for_far(list(s[labels == "success"]), PRIMARY_FAR)
        print(f"{name}: {evaluate(dict(zip(ids, s)), lab, thr)['catch_rate_slip']:.0%} of slips")


def latent():
    ids, labels, fold = load()
    out, T = {}, DEADLINE_STEP + 1
    for seed in LATENT_SEEDS:
        ev, au = observations(ids, seed)
        folder = ROOT / (f"runs/models_seed{seed}" if seed else "runs/models")
        res = {(n, p): np.zeros((len(ids), T)) for n in [0] + COUNTS for p in range(N_PICKS)}
        for k in range(K):
            det = LatentWorldModel.load(folder / f"method5_h5_fold{k}.pt")

            def forecast(o):
                a, b = model_inputs(o, det.H, det.mean, det.std)
                return det.summaries(a[NOW], b[NOW])[1]

            tr = np.flatnonzero(fold != k)
            P = np.stack([[forecast(o) for o in au[i]] for i in tr])                     # (attempts, N_AUG, 21, D)
            v = np.array([au[i][0]["plan"]["lift_speed"] for i in tr])
            va = [(i, forecast(ev[i]), ev[i]["plan"]["lift_speed"]) for i in np.flatnonzero(fold == k)]
            for (n, p), s in res.items():
                keep = ~labelled(labels, fold, k, n, p)[tr]                              # everything counted as a success
                h = Healthy.fit(P[keep].reshape(-1, *P.shape[2:]), np.repeat(v[keep], N_AUG))
                for i, z, vi in va:
                    s[i, NOW] = h.distance(z, NOW - WINDOW_START, vi)
                if n == "all":
                    assert np.allclose(h.coef, det.healthy["forecast"].coef, atol=1e-3), "all labels must give the original range"
        for (n, p), s in res.items():
            out[f"{n}_s{seed}_p{p}"] = s
        print(f"latent seed {seed} done", flush=True)
    np.savez_compressed(OUT / "latent.npz", **out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] in ("method2", "removed", "removed20"):
        n = sys.argv[2] if sys.argv[2] == "all" else int(sys.argv[2])
        np.savez_compressed(OUT / f"{sys.argv[1]}_{n}.npz", **method2(n, removed=sys.argv[1] != "method2",
                                                                               epoch=20 if sys.argv[1] == "removed20" else None))
    else:
        {"latent": latent, "check": check}[sys.argv[1]]()
