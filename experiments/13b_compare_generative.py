"""Decision 13: compare the generative world models on TRAINING out-of-fold scores and pick a horizon.

Candidate score: average over 64 futures of the largest cube drop. Diagnostic: share of futures that drop
more than 3 cm. Averages over 3 seeds. Also checks whether that share matches how often cubes really drop.
Writes results/13_generative_world_model.json and figures/13_generative.png.

  python experiments/13b_compare_generative.py
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspwarn import store  # noqa: E402
from graspwarn.detectors import GapFollowChecker, run_detector  # noqa: E402
from graspwarn.evaluate import (PRIMARY_FAR, SECONDARY_FARS, WINDOW_START, catch_curve, evaluate,  # noqa: E402
                                first_alarm, ms_since_lift, threshold_for_far)
from graspwarn.methods.features import cube_rel  # noqa: E402
from graspwarn.methods.predictor import FailurePredictor  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402
from graspwarn.sim import LIFT_START  # noqa: E402

M, HS, SEEDS, CUT = ROOT / "runs/models", (5, 10, 20), (0, 7, 11), 0.03
df = pd.read_csv(ROOT / "runs/05_main/index.csv", keep_default_na=False)
tr = df[(df.split == "train") & (df.label != "unstable")]
ids, labels = list(tr.attempt_id), dict(zip(tr.attempt_id, tr.label))
succ, slips = [[a for a in ids if labels[a] == q] for q in ("success", "slip")]
fold = json.load(open(M / "method2_meta.json"))["fold"]
rng = np.random.default_rng(0)
obs = {a: observe(store.load_attempt("05_main", a), NoiseModel(), rng) for a in ids}


def oof(tag, seed=0):
    z = np.load((ROOT / f"runs/models_seed{seed}" if seed else M) / f"{tag}_oof.npz")
    return {a: z[a] for a in ids}


def judge(s):
    thr = threshold_for_far([s[a] for a in succ], PRIMARY_FAR)
    r = evaluate(s, labels, thr)
    r1 = evaluate(s, labels, threshold_for_far([s[a] for a in succ], SECONDARY_FARS[0]))
    caught = {a for a in slips if first_alarm(s[a], thr) is not None}
    return {"n_slip": len(caught), "slip": r["catch_rate_slip"], "ms": r["median_alarm_ms_slip"],
            "slip_at_1pct": r1["catch_rate_slip"], "miss": r["catch_rate_miss"], "far": r["false_alarm_rate"],
            "thr": thr, "caught": caught}


chk = GapFollowChecker().fit([obs[a] for a in succ])
m2 = [FailurePredictor.load(M / f"method2_mlp_fold{k}.pt") for k in range(5)]
S = {"checker": {a: run_detector(chk, obs[a]) for a in ids},
     "2 futures, window-only, 1 s": oof("method3richwin_two_h20"),
     "latent, 250 ms": oof("method5_h5_forecast"),
     "method 2": {a: m2[fold[a]].score_all(obs[a]) for a in ids}}
R = {n: judge(s) for n, s in S.items()}
for n, r in R.items():
    print(f"{n:30s} slips {r['slip']:4.0%} ({r['ms']:+4.0f} ms)  @1% {r['slip_at_1pct']:4.0%}  misses {r['miss']:4.0%}")

L, summary = {}, {}
for mode, what in (("drop", "average drop (candidate)"), ("share", "share dropping > 3 cm")):
    print(f"\n{what}: slips at 5%, seeds 0 / 7 / 11")
    for H in HS:
        rs = L[mode, H] = [judge(oof(f"method6_h{H}_{mode}", s)) for s in SEEDS]
        avg = {q: float(np.mean([r[q] for r in rs])) for q in ("slip", "n_slip", "ms", "slip_at_1pct", "miss", "far")}
        summary[f"{mode}, {H * 50} ms"] = {**avg, "slip_by_seed": [r["slip"] for r in rs]}
        print(f"  {H * 50:4d} ms  " + " / ".join(f"{r['slip']:.0%}" for r in rs) + f"   mean {avg['slip']:.0%} "
              f"({avg['ms']:+.0f} ms)  @1% {avg['slip_at_1pct']:.0%}  misses {avg['miss']:.0%}  false alarms {avg['far']:.1%}")
q = lambda H: summary[f"drop, {H * 50} ms"]  # noqa: E731
pick = max(HS, key=lambda H: (q(H)["n_slip"], -q(H)["ms"], q(H)["slip_at_1pct"]))
print(f"\nPicked horizon: {pick * 50} ms")

print("\nPaired on slips (only generative / only other) per seed, exact McNemar, uncorrected:")
pairs = []
for n in R:
    row = []
    for r in L["drop", pick]:
        x, y = len(r["caught"] - R[n]["caught"]), len(R[n]["caught"] - r["caught"])
        row.append([x, y, binomtest(x, x + y).pvalue if x + y else 1.0])
    pairs.append({"vs": n, "by_seed": row})
    print(f"  vs {n:30s} " + "   ".join(f"{x}/{y} p={p:.2g}" for x, y, p in row))

# ---- realism: share of generated futures that drop > 3 cm vs how often the tracked cube really did ----
t0 = LIFT_START + 2
print(f"\nFrom {ms_since_lift(t0)} ms into the lift, seed 0: predicted share of futures dropping > 3 cm vs reality")
realism = {}
for H in HS:
    fut = oof(f"method6_h{H}_futures")
    share = np.array([(fut[a][t0 - WINDOW_START] > CUT).mean() for a in ids])
    real = np.array([(lambda z: (z[t0] - z[t0 + 1: t0 + H + 1]).max() > CUT)(cube_rel(obs[a])[:, 2]) for a in ids])
    rows = []
    for lo, hi in ((0, 0.05), (0.05, 0.25), (0.25, 0.75), (0.75, 1.01)):
        m = (share >= lo) & (share < hi)
        rows.append([int(m.sum()), float(share[m].mean()) if m.any() else None, float(real[m].mean()) if m.any() else None])
    med = {lab: float(np.median([s for a, s in zip(ids, share) if labels[a] == lab])) for lab in ("success", "slip")}
    realism[f"{H * 50} ms"] = {"bins_n_predicted_actual": rows, "overall": [float(share.mean()), float(real.mean())], "median_share": med}
    print(f"  {H * 50:4d} ms  overall {share.mean():.0%} vs {real.mean():.0%} | " + "  ".join(
        f"n={n}: {p:.0%} vs {r:.0%}" for n, p, r in rows if n) + f" | median share: slips {med['slip']:.0%}, successes {med['success']:.0%}")

(ROOT / "results/13_generative_world_model.json").write_text(json.dumps(
    {"data": "training split, out-of-fold", "n_slips": len(slips), "seeds": SEEDS,
     "references": {n: {k: v for k, v in r.items() if k not in ("caught", "thr")} for n, r in R.items()},
     "generative": summary, "picked_H": pick, "paired": pairs, "realism_150ms": realism}, indent=1) + "\n")

fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
for n, c in (("checker", "#52514e"), ("2 futures, window-only, 1 s", "#1baf7a"), ("latent, 250 ms", "#4a3aa7"), ("method 2", "#2a78d6")):
    ms, f = catch_curve(S[n], labels, R[n]["thr"], group=("slip",))
    ax.plot(ms[ms <= 300], f[ms <= 300] * 100, color=c, lw=2, label=n)
for i, s in enumerate(SEEDS):
    ms, f = catch_curve(oof(f"method6_h{pick}_drop", s), labels, L["drop", pick][i]["thr"], group=("slip",))
    ax.plot(ms[ms <= 300], f[ms <= 300] * 100, color="#e34948", lw=2 if s == 0 else 1, alpha=1 if s == 0 else 0.5,
            label=f"generative, {pick * 50} ms (3 seeds)" if s == 0 else None)
ax.axvline(0, color="#d6d5d0", lw=1)
ax.text(8, 96, "lift onset", fontsize=8, color="#898781", va="top")
ax.set(xlabel="time since lift onset (ms); the deadline is 300 ms", ylabel="slips alarmed so far (%)", ylim=(0, 100), xlim=(-700, 300))
ax.set_title(f"Training slips (n={len(slips)}, out-of-fold), 5% false alarms", fontsize=10, loc="left")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.grid(axis="y", color="#ecebe7", lw=0.8)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(ROOT / "figures/13_generative.png")
print("\nwrote results/13_generative_world_model.json, figures/13_generative.png")
