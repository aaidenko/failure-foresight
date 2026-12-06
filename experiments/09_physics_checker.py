"""Method 4 (physics-informed checker) on the TRAINING split: out-of-fold scores + learning curves.

Same 5 folds, same seed-0 observation draw as methods 2-3. For each training-set size n
(50 / 100 / 200 / all attempts of the 4 training folds), method 4, the checker and method 2's
window MLP are fit on the same n attempts, score the held-out fold, and one 5% threshold is set on
the pooled out-of-fold scores of training successes. Method 2 picks its epochs from the held-out
loss curve at each size, as in experiment 07.

  python experiments/09_physics_checker.py
  python experiments/09_physics_checker.py --plot-only    # redraw the figure from saved results
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspwarn import store  # noqa: E402
from graspwarn.detectors import GapFollowChecker, run_detector  # noqa: E402
from graspwarn.evaluate import DEADLINE_STEP, PRIMARY_FAR, SECONDARY_FARS, WINDOW_START, evaluate, threshold_for_far  # noqa: E402
from graspwarn.methods.features import step_features  # noqa: E402
from graspwarn.methods.physics import PhysicsChecker  # noqa: E402
from graspwarn.methods.predictor import FailurePredictor, WindowMLP, fit_scaling, normalize  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402

SEED, K, N_AUG = 20261205, 5, 3
SIZES = (50, 100, 200, None)                 # None = all attempts in the 4 training folds
T_USE = DEADLINE_STEP + 1
M = ROOT / "runs/models"
torch.set_num_threads(4)

df = pd.read_csv(ROOT / "runs/05_main/index.csv", keep_default_na=False)
tr = df[(df.split == "train") & (df.label != "unstable")].reset_index(drop=True)
ids, labels = list(tr.attempt_id), dict(zip(tr.attempt_id, tr.label))
fold = np.array([json.load(open(M / "method2_meta.json"))["fold"][a] for a in ids])
y_att = np.array([labels[a] != "success" for a in ids], np.float32)
recs = {a: store.load_attempt("05_main", a) for a in ids}
rng = np.random.default_rng(0)
obs = [observe(recs[a], NoiseModel(), rng) for a in ids]
aug_rng = np.random.default_rng(SEED)
X_aug = np.stack([[step_features(observe(recs[a], NoiseModel(), aug_rng))[:T_USE] for _ in range(N_AUG)] for a in ids])
X_eval = np.stack([step_features(o)[:T_USE] for o in obs])
order = np.random.default_rng(SEED + 2).permutation(len(ids))   # fixed nested subsets


def subset(k, n):
    pool = [i for i in order if fold[i] != k]
    return np.array(pool if n is None else pool[:n])


def train_mlp(tr_idx, va_idx):
    mean, std = fit_scaling(X_aug[tr_idx][:, :, WINDOW_START:T_USE].reshape(-1, X_aug.shape[-1]))
    xt = torch.from_numpy(normalize(X_aug[tr_idx].reshape(-1, T_USE, X_aug.shape[-1]), mean, std))
    yt = torch.from_numpy(np.repeat(y_att[tr_idx], N_AUG))
    xv = torch.from_numpy(normalize(X_eval[va_idx], mean, std))
    yv = torch.from_numpy(y_att[va_idx])
    max_epochs = int(min(600, 80 * 545 / len(tr_idx)))     # similar number of gradient steps at every size
    loss_fn = nn.BCEWithLogitsLoss()

    def run(epochs):
        torch.manual_seed(SEED)
        net = WindowMLP()
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
        g = torch.Generator().manual_seed(SEED)
        curve = []
        for _ in range(epochs):
            net.train()
            for b in torch.randperm(len(xt), generator=g).split(64):
                lo = net(xt[b])[:, WINDOW_START:T_USE]
                loss = loss_fn(lo, yt[b][:, None].expand_as(lo))
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                lv = net(xv)[:, WINDOW_START:T_USE]
                curve.append(loss_fn(lv, yv[:, None].expand_as(lv)).item())
        return net, curve
    _, curve = run(max_epochs)
    net, _ = run(int(np.argmin(curve)) + 1)
    return FailurePredictor("mlp", [net], mean, std)


results = {}
REPLOT = "--plot-only" in sys.argv
if REPLOT:
    results = {(int(k) if k.isdigit() else k): v for k, v in json.load(open(M / "learning_curves.json")).items()}
for n in ([] if REPLOT else SIZES):
    S = {"checker": {}, "method 4": {}, "method 2": {}}
    for k in range(K):
        sub = subset(k, n)
        va = np.flatnonzero(fold == k)
        succ = [obs[i] for i in sub if labels[ids[i]] == "success"]
        chk = GapFollowChecker().fit(succ)
        phy = PhysicsChecker().fit([obs[i] for i in sub], succ)
        m2 = train_mlp(sub, va)
        for i in va:
            S["checker"][ids[i]] = run_detector(chk, obs[i])
            S["method 4"][ids[i]] = phy.score_all(obs[i])
            S["method 2"][ids[i]] = m2.score_all(obs[i])
        if n is None:
            print(f"fold {k}: method 4 rule scales gap {phy.scales[0] * 100:.2f} cm, micro-slip "
                  f"{phy.scales[1] * 100:.2f} cm, mass (residual sag) {phy.scales[2] * 1000:.2f} mm")
    label_n = "all" if n is None else n
    results[label_n] = {}
    for name, s in S.items():
        succ_s = [s[a] for a in ids if labels[a] == "success"]
        r = evaluate(s, labels, threshold_for_far(succ_s, PRIMARY_FAR))
        r1 = evaluate(s, labels, threshold_for_far(succ_s, SECONDARY_FARS[0]))
        results[label_n][name] = (r["catch_rate_slip"], r["catch_rate_miss"], r["median_alarm_ms_slip"], r1["catch_rate_slip"])
        print(f"n={str(label_n):>4s} {name:9s} slips {r['catch_rate_slip']:4.0%} ({r['median_alarm_ms_slip']:+.0f} ms) "
              f"| misses {r['catch_rate_miss']:4.0%} | slips @1% {r1['catch_rate_slip']:4.0%}", flush=True)
    if n is None:
        np.savez(M / "method4_oof.npz", **S["method 4"])

json.dump({str(k): v for k, v in results.items()}, open(M / "learning_curves.json", "w"), indent=1)

# learning-curve figure
xs = [50, 100, 200, int(np.mean([len(subset(k, None)) for k in range(K)]))]
colors = {"checker": "#52514e", "method 2": "#2a78d6", "method 4": "#1baf7a"}
names = {"checker": "checker (gap + follow)", "method 2": "method 2: failure predictor", "method 4": "method 4: physics-informed"}
fig, ax = plt.subplots(figsize=(6.5, 4), dpi=150)
for m in colors:
    ys = [results[k][m][0] * 100 for k in (50, 100, 200, "all")]
    ax.plot(xs, ys, color=colors[m], lw=2, marker="o", ms=5, label=names[m])
ax.set_xscale("log")
ax.set_xticks(xs, [str(x) for x in xs])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xlabel("training attempts used to fit (log scale)")
ax.set_ylabel("slips caught before deadline (%)")
ax.set_ylim(0, 100)
ax.set_title("Learning curves on training folds, 5% false alarms", fontsize=10, loc="left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#ecebe7", lw=0.8)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(ROOT / "figures/09_learning_curves_train.png")
print("wrote figures/09_learning_curves_train.png")
