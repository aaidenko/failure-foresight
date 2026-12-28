"""Decision 18, 'failures are rare' version: unlabelled failures removed from training. TRAINING out-of-fold scores.

Thresholds at 5% (and 1%) of training successes, all of which are genuine here. Writes
results/18c_few_labels_removed.json and figures/18c_few_labels_removed.png.

  python experiments/18c_compare_removed.py
"""
import json
import pathlib
import sys
from importlib import import_module

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from graspwarn.detectors import GapFollowChecker, run_detector  # noqa: E402
from graspwarn.evaluate import DEADLINE_STEP, first_alarm, threshold_for_far  # noqa: E402

F = import_module("18_few_labels")
mcnemar = import_module("10_final_test").mcnemar_exact
ids, labels, fold = F.load()
ok, slip, miss = labels == "success", labels == "slip", labels == "miss"
T, SEEDS = DEADLINE_STEP + 1, (0, 7, 11, 0, 7)


def judge(s, far=0.05):
    thr = threshold_for_far(list(s[ok]), far)
    a = np.array([first_alarm(q, thr) is not None for q in s])
    return {"alarm": a, "slip": a[slip].mean(), "miss": a[miss].mean(), "false_alarms": a[ok].mean()}


def latent(n):
    if n == "all":                                   # the original models, 3 seeds
        paths = [ROOT / (f"runs/models_seed{s}" if s else "runs/models") for s in F.LATENT_SEEDS]
    elif n == 0:
        paths = [F.OUT / f"removed_latent/0_p0_s{s}" for s in F.LATENT_SEEDS]
    else:
        paths = [F.OUT / f"removed_latent/{n}_p{p}_s{s}" for p, s in enumerate(SEEDS)]
    out = []
    for q in paths:
        z = np.load(q / "method5_h5_forecast_oof.npz")
        out.append(np.stack([z[a][:T] for a in ids]))
    return out


def method2(n):
    z = np.load(F.OUT / (f"method2_{n}.npz" if n == "all" else f"removed_{n}.npz"))
    return [z[f"p{p}"] for p in range(F.N_PICKS)]


ev, _ = F.observations(ids)
chk = GapFollowChecker().fit([o for o, g in zip(ev, ok) if g])
checker = {far: judge(np.stack([run_detector(chk, o)[:T] for o in ev]), far) for far in (0.05, 0.01)}
runs = {("latent", n): latent(n) for n in [0] + F.COUNTS} | {("method 2", n): method2(n) for n in F.COUNTS}
J = {q: [judge(s) for s in v] for q, v in runs.items()}
mean = lambda q, k: float(np.mean([r[k] for r in q]))  # noqa: E731
R = {}
print(f"checker: slips {checker[0.05]['slip']:.0%} at 5%, {checker[0.01]['slip']:.0%} at 1%, misses {checker[0.05]['miss']:.0%}\n")
print(f"{'':10s}{'labels':>7s} {'slips @5% (min-max)':>20s} {'misses':>8s} {'false al.':>9s} {'slips @1%':>10s}")
for (m, n), a in J.items():
    v, one = [r["slip"] for r in a], mean([judge(s, 0.01) for s in runs[m, n]], "slip")
    R[f"{m}, {n}"] = {"slip": mean(a, "slip"), "slip_min": float(min(v)), "slip_max": float(max(v)), "miss": mean(a, "miss"),
                      "false_alarms": mean(a, "false_alarms"), "slip_at_1pct": one}
    print(f"{m:10s}{n!s:>7s} {mean(a, 'slip'):8.0%} ({min(v):.0%}-{max(v):.0%}) {mean(a, 'miss'):8.0%} {mean(a, 'false_alarms'):9.1%} {one:10.0%}")


def paired(a, b, who):
    x, y = int((a["alarm"] & ~b["alarm"])[who].sum()), int((b["alarm"] & ~a["alarm"])[who].sum())
    return [x, y, mcnemar(x, y)]


show = lambda row: "   ".join(f"{x}/{y} p={p:.2g}" for x, y, p in row)  # noqa: E731
P = {}
print("\nPer pick, only latent / only method 2 (exact McNemar)")
for n in F.COUNTS[:-1]:
    P[str(n)] = {w: [paired(a, b, g) for a, b in zip(J["latent", n], J["method 2", n])] for w, g in (("slips", slip), ("false_alarms", ok))}
    print(f"  {n:>4d} slips: {show(P[str(n)]['slips'])}\n       false: {show(P[str(n)]['false_alarms'])}")
C = {}
print("\nPer run vs checker, slips: only model / only checker")
for (m, n) in J:
    C[f"{m}, {n}"] = [paired(a, checker[0.05], slip) for a in J[m, n]]
    print(f"  {m:9s}{n!s:>4s}: {show(C[f'{m}, {n}'])}")
D20 = {}
print("\nDiagnostic, added after seeing the results: method 2 with a fixed 20 epochs instead of its own stopping rule")
for n in F.COUNTS[:-1]:
    z = np.load(F.OUT / f"removed20_{n}.npz")
    a = [judge(z[f"p{p}"]) for p in range(F.N_PICKS)]
    D20[str(n)] = {"slip": mean(a, "slip"), "slips_latent_vs_method2": [paired(u, v, slip) for u, v in zip(J["latent", n], a)]}
    print(f"  {n:>4d}: {mean(a, 'slip'):.0%}  only latent / only method 2: {show(D20[str(n)]['slips_latent_vs_method2'])}")
(ROOT / "results/18c_few_labels_removed.json").write_text(json.dumps(
    {"data": "training split, out-of-fold", "checker_slip": float(checker[0.05]["slip"]), "checker_slip_at_1pct": float(checker[0.01]["slip"]),
     "methods": R, "paired_latent_vs_method2": P, "paired_slips_vs_checker": C,
     "method2_fixed_20_epochs": D20}, indent=1) + "\n")

fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
x = {n: i for i, n in enumerate([0] + F.COUNTS)}
for m, c, name in (("method 2", "#2a78d6", "method 2"), ("latent", "#eb6834", "latent world model")):
    q = [(x[n], *(100 * R[f"{m}, {n}"][k] for k in ("slip", "slip_min", "slip_max"))) for n in x if (m, n) in J]
    px, y, lo, hi = zip(*q)
    ax.plot(px, y, "o-", color=c, lw=2, label=name)
    ax.fill_between(px, lo, hi, color=c, alpha=0.12, lw=0)
ax.plot([x[int(n)] for n in D20], [100 * q["slip"] for q in D20.values()], "o:", color="#2a78d6", lw=1.5, ms=4,
        label="method 2, fixed 20 epochs (added afterwards)")
ax.axhline(100 * checker[0.05]["slip"], color="#52514e", lw=1.5, ls="--", label="checker (no learning)")
ax.set_xticks(list(x.values()), ["0", "5", "10", "20", "50", "100", "all\n(~190)"])
ax.set(xlabel="failures available for training, per fold (with ~354 successes)", ylabel="slips caught (%)", ylim=(0, 100))
ax.grid(axis="y", color="#ecebe7", lw=0.8)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title("When failures are rare: slips caught at 5% false alarms\n(training, out-of-fold; bands = range over runs)", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(ROOT / "figures/18c_few_labels_removed.png")
