"""Compare all methods on TRAINING out-of-fold scores (the test split is still untouched).

Checker: fit on training successes. Method 2: window MLP fold models. Method 3: world model fold
models at H = 5, 10, 20. Same seed-0 observation draw for everyone. Writes figures/08_train_catch_vs_time.png.

  python experiments/08b_compare_train.py
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspwarn import store  # noqa: E402
from graspwarn.detectors import GapFollowChecker, run_detector  # noqa: E402
from graspwarn.evaluate import (DEADLINE_MS, PRIMARY_FAR, SECONDARY_FARS, catch_curve, evaluate,  # noqa: E402
                                first_alarm, threshold_for_far)
from graspwarn.methods.predictor import FailurePredictor  # noqa: E402
from graspwarn.methods.world_model import ProbWorldModel  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402

M = ROOT / "runs/models"
df = pd.read_csv(ROOT / "runs/05_main/index.csv", keep_default_na=False)
tr = df[(df.split == "train") & (df.label != "unstable")]
ids, labels = list(tr.attempt_id), dict(zip(tr.attempt_id, tr.label))
fold = json.load(open(M / "method2_meta.json"))["fold"]
rng = np.random.default_rng(0)
obs = {a: observe(store.load_attempt("05_main", a), NoiseModel(), rng) for a in ids}

S = {}
chk = GapFollowChecker().fit([obs[a] for a in ids if labels[a] == "success"])
S["checker (gap + follow)"] = {a: run_detector(chk, obs[a]) for a in ids}
m2 = [FailurePredictor.load(M / f"method2_mlp_fold{k}.pt") for k in range(5)]
S["method 2: failure predictor"] = {a: m2[fold[a]].score_all(obs[a]) for a in ids}
for H in (5, 10, 20):
    z = np.load(M / f"method3_h{H}_oof.npz")
    S[f"method 3: world model, {H * 50} ms"] = {a: z[a] for a in ids}
for H in (5, 10, 20):
    z = np.load(M / f"method3prob_h{H}_oof.npz")
    S[f"method 3B: P(drop>1cm), {H * 50} ms"] = {a: z[a] for a in ids}

succ = [a for a in ids if labels[a] == "success"]
thr = {n: threshold_for_far([s[a] for a in succ], PRIMARY_FAR) for n, s in S.items()}
print(f"{'':36s} {'misses':>14s} {'slips @5%':>16s} {'slips @1%':>10s}")
for n, s in S.items():
    r = evaluate(s, labels, thr[n])
    r1 = evaluate(s, labels, threshold_for_far([s[a] for a in succ], SECONDARY_FARS[0]))
    print(f"{n:36s} {r['catch_rate_miss']:5.0%} ({r['median_alarm_ms_miss']:+5.0f} ms) "
          f"{r['catch_rate_slip']:5.0%} ({r['median_alarm_ms_slip']:+4.0f} ms) {r1['catch_rate_slip']:8.0%}")

slips = [a for a in ids if labels[a] == "slip"]
caught = {n: {a for a in slips if first_alarm(S[n][a], thr[n]) is not None} for n in S}
names = list(S)
print("\nPaired, slips at 5% (row catches, column misses):")
print(" " * 36 + "".join(f"{i:>6d}" for i in range(len(names))))
for i, a in enumerate(names):
    print(f"{i} {a:34s}" + "".join(f"{len(caught[a] - caught[b]):6d}" for b in names))

# sensitivity of option B to the "big drop" line (not used to pick anything)
print("\nOption B sensitivity, slips caught at 5% (0.5 / 1 / 2 cm):")
for H in (5, 10, 20):
    row = []
    for d in (0.5, 1.0, 2.0):
        dets = [ProbWorldModel.load(M / f"method3prob_h{H}_fold{k}.pt", drop_cm=d) for k in range(5)]
        sc = {a: dets[fold[a]].score_all(obs[a]) for a in ids}
        row.append(evaluate(sc, labels, threshold_for_far([sc[a] for a in succ], PRIMARY_FAR))["catch_rate_slip"])
    print(f"  {H * 50:4d} ms: " + " / ".join(f"{v:.0%}" for v in row))

# figure: fraction of slips alarmed by each time, at the 5% threshold
colors = {"checker (gap + follow)": "#52514e", "method 2: failure predictor": "#2a78d6",
          "method 3: world model, 250 ms": "#f2a07c", "method 3: world model, 500 ms": "#eb6834",
          "method 3: world model, 1000 ms": "#a3441d",
          "method 3B: P(drop>1cm), 250 ms": "#f2a07c", "method 3B: P(drop>1cm), 500 ms": "#eb6834",
          "method 3B: P(drop>1cm), 1000 ms": "#a3441d"}
fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
for n in S:
    ms, frac = catch_curve(S[n], labels, thr[n], group=("slip",))
    keep = ms <= 1500
    ax.plot(ms[keep], frac[keep] * 100, color=colors[n], lw=2 if "3B" not in n else 1.5,
            ls="--" if "3B" in n else "-", label=n)
ax.axvline(0, color="#d6d5d0", lw=1)
ax.axvline(DEADLINE_MS, color="#52514e", lw=1, ls=":")
ax.text(DEADLINE_MS + 15, 3, "deadline (300 ms)", fontsize=8, color="#52514e")
ax.text(15, 3, "lift onset", fontsize=8, color="#898781")
ax.set_xlabel("time since lift onset (ms)")
ax.set_ylabel("slips alarmed so far (%)")
ax.set_ylim(0, 100)
ax.set_title(f"Training slips (n={len(slips)}, out-of-fold), all methods at 5% false alarms", fontsize=10, loc="left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#ecebe7", lw=0.8)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(ROOT / "figures/08_train_catch_vs_time.png")
print("\nwrote figures/08_train_catch_vs_time.png")
