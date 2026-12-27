"""Decision 15: compare the latent world models on TRAINING out-of-fold scores and pick a horizon.

Candidate score: distance of the forecast summary from healthy. Diagnostics: the same with no look-ahead
("now") and a predicted cube drop decoded from the summaries ("drop"). Averages over 3 seeds.
Writes results/15_latent_world_model.json and figures/15_train_catch_vs_time.png.

  python experiments/15b_compare_latent.py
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
from graspwarn.evaluate import (PRIMARY_FAR, SECONDARY_FARS, catch_curve, evaluate, first_alarm,  # noqa: E402
                                threshold_for_far, window_max)
from graspwarn.methods.predictor import FailurePredictor  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402

M, HS, SEEDS = ROOT / "runs/models", (5, 10, 20), (0, 7, 11)
df = pd.read_csv(ROOT / "runs/05_main/index.csv", keep_default_na=False)
tr = df[(df.split == "train") & (df.label != "unstable")]
ids, labels = list(tr.attempt_id), dict(zip(tr.attempt_id, tr.label))
succ, slips = [[a for a in ids if labels[a] == q] for q in ("success", "slip")]
fold = json.load(open(M / "method2_meta.json"))["fold"]
rng = np.random.default_rng(0)
obs = {a: observe(store.load_attempt("05_main", a), NoiseModel(), rng) for a in ids}


def folder(seed):
    return ROOT / f"runs/models_seed{seed}" if seed else M


def oof(tag, seed=0):
    z = np.load(folder(seed) / f"{tag}_oof.npz")
    return {a: z[a] for a in ids}


def judge(s):
    thr = threshold_for_far([s[a] for a in succ], PRIMARY_FAR)
    r = evaluate(s, labels, thr)
    r1 = evaluate(s, labels, threshold_for_far([s[a] for a in succ], SECONDARY_FARS[0]))
    return {"n_slip": round(r["catch_rate_slip"] * len(slips)), "slip": r["catch_rate_slip"], "ms": r["median_alarm_ms_slip"],
            "slip_at_1pct": r1["catch_rate_slip"], "miss": r["catch_rate_miss"], "thr": thr,
            "caught": {a for a in slips if first_alarm(s[a], thr) is not None}}


chk = GapFollowChecker().fit([obs[a] for a in succ])
m2 = [FailurePredictor.load(M / f"method2_mlp_fold{k}.pt") for k in range(5)]
S = {"checker": {a: run_detector(chk, obs[a]) for a in ids},
     "method 4 (physics)": oof("method4"),
     "method 2": {a: m2[fold[a]].score_all(obs[a]) for a in ids},
     "2 futures, window-only, 1 s": oof("method3richwin_two_h20")}
R = {n: judge(s) for n, s in S.items()}
for n, r in R.items():
    print(f"{n:30s} slips {r['slip']:4.0%} ({r['ms']:+4.0f} ms)  @1% {r['slip_at_1pct']:4.0%}  misses {r['miss']:4.0%}")

L, summary = {}, {}
for mode, what in (("forecast", "distance, forecast (candidate)"), ("now", "distance, no look-ahead"), ("drop", "decoded cube drop")):
    print(f"\n{what}: slips at 5%, seeds 0 / 7 / 11")
    for H in HS:
        rs = [judge(oof(f"method5_h{H}_{mode}", s)) for s in SEEDS]
        L[mode, H] = rs
        avg = {q: float(np.mean([r[q] for r in rs])) for q in ("slip", "n_slip", "ms", "slip_at_1pct", "miss")}
        summary[f"{mode}, {H * 50} ms"] = {**avg, "slip_by_seed": [r["slip"] for r in rs]}
        print(f"  {H * 50:4d} ms  " + " / ".join(f"{r['slip']:.0%}" for r in rs) + f"   mean {avg['slip']:.0%} "
              f"({avg['ms']:+.0f} ms)  @1% {avg['slip_at_1pct']:.0%}  misses {avg['miss']:.0%}")
q = lambda H: summary[f"forecast, {H * 50} ms"]  # noqa: E731
pick = max(HS, key=lambda H: (q(H)["n_slip"], -q(H)["ms"], q(H)["slip_at_1pct"]))
print(f"\nPicked horizon: {pick * 50} ms")

print("\nPaired on slips (only latent / only other) per seed, exact McNemar, uncorrected:")
pairs = []
for n in R:
    row = []
    for r in L["forecast", pick]:
        x, y = len(r["caught"] - R[n]["caught"]), len(R[n]["caught"] - r["caught"])
        row.append([x, y, binomtest(x, x + y).pvalue if x + y else 1.0])
    pairs.append({"vs": n, "by_seed": row})
    print(f"  vs {n:30s} " + "   ".join(f"{x}/{y} p={p:.2g}" for x, y, p in row))

print("\nCollapse and forecast checks (held-out, mean over folds):")
checks = {}
for H in HS:
    for s in SEEDS:
        c = json.load(open(folder(s) / f"method5_h{H}_checks.json"))
        checks[f"{H * 50} ms, seed {s}"] = c
        print(f"  {H * 50:4d} ms seed {s:2d}  " + "  ".join(f"{a} {b:.2f}" for a, b in c.items()))

# Ground truth used for ANALYSIS only: are false alarms the heavy cubes that hold?
mass = dict(zip(tr.attempt_id, tr.h_mass_kg.astype(float)))
s0, r0 = oof(f"method5_h{pick}_forecast"), L["forecast", pick][0]
fa = [a for a in succ if window_max(s0[a]) > r0["thr"]]
missed = [a for a in slips if a not in r0["caught"]]
mm = {n: float(np.median([mass[a] for a in g])) for n, g in
      (("successes", succ), ("false alarms", fa), ("slips caught", r0["caught"]), ("slips not caught", missed))}
perr = dict(zip(tr.attempt_id, tr.h_perr_norm_cm.astype(float)))
fa_seeds = [{a for a in succ if window_max(o[a]) > r["thr"]}
            for o, r in ((oof(f"method5_h{pick}_forecast", s), L["forecast", pick][i]) for i, s in enumerate(SEEDS))]
aim = {"successes": float(np.median([perr[a] for a in succ])),
       "false alarms, by seed": [float(np.median([perr[a] for a in f])) for f in fa_seeds],
       "distinct false alarms": len(set.union(*fa_seeds)), "in all seeds": len(set.intersection(*fa_seeds))}
print("\nMedian aiming error, cm (analysis only):", aim)
print("\nMedian true mass, kg (analysis only): " + ", ".join(f"{n} {v:.2f}" for n, v in mm.items()))

(ROOT / "results/15_latent_world_model.json").write_text(json.dumps(
    {"data": "training split, out-of-fold", "n_slips": len(slips), "seeds": SEEDS,
     "references": {n: {k: v for k, v in r.items() if k not in ("caught", "thr")} for n, r in R.items()},
     "latent": summary, "picked_H": pick, "paired": pairs, "checks": checks, "median_mass_kg": mm, "aiming_error_cm": aim}, indent=1) + "\n")

fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
lat = f"latent world model, {pick * 50} ms (3 seeds)"
for n, c in (("checker", "#52514e"), ("method 4 (physics)", "#eda100"), ("2 futures, window-only, 1 s", "#1baf7a"),
             ("method 2", "#2a78d6")):
    ms, f = catch_curve(S[n], labels, R[n]["thr"], group=("slip",))
    ax.plot(ms[ms <= 300], f[ms <= 300] * 100, color=c, lw=2, label=n)
for i, s in enumerate(SEEDS):
    ms, f = catch_curve(oof(f"method5_h{pick}_forecast", s), labels, L["forecast", pick][i]["thr"], group=("slip",))
    ax.plot(ms[ms <= 300], f[ms <= 300] * 100, color="#4a3aa7", lw=2 if s == 0 else 1, alpha=1 if s == 0 else 0.5,
            label=lat if s == 0 else None)
ax.axvline(0, color="#d6d5d0", lw=1)
ax.text(8, 96, "lift onset", fontsize=8, color="#898781", va="top")
ax.set(xlabel="time since lift onset (ms); the deadline is 300 ms", ylabel="slips alarmed so far (%)", ylim=(0, 100), xlim=(-700, 300))
ax.set_title(f"Training slips (n={len(slips)}, out-of-fold), 5% false alarms", fontsize=10, loc="left")
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.grid(axis="y", color="#ecebe7", lw=0.8)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(ROOT / "figures/15_train_catch_vs_time.png")
print("\nwrote results/15_latent_world_model.json, figures/15_train_catch_vs_time.png")
