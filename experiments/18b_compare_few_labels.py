"""Decision 18: latent model vs method 2 as labelled failures get scarce. TRAINING out-of-fold scores.

Main numbers: thresholds at 5% of genuine successes. Also: thresholds from the corrupted pool, where hidden
failures count as successes. Writes results/18_few_labels.json and figures/18_few_labels.png.

  python experiments/18b_compare_few_labels.py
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
from graspwarn.evaluate import WINDOW_START, first_alarm, threshold_for_far  # noqa: E402

F = import_module("18_few_labels")
mcnemar = import_module("10_final_test").mcnemar_exact
ids, labels, fold = F.load()
ok, slip, miss = labels == "success", labels == "slip", labels == "miss"
W = slice(WINDOW_START, None)


def known(n, p):
    y = np.zeros(len(ids), bool)
    for k in range(F.K):
        y |= F.labelled(labels, fold, k, n, p) & (fold == k)       # labels as seen when a fold is held out
    return y


def judge(s, far=0.05, pool=None):
    """Alarms with the threshold at `far` of genuine successes, or of `pool` (attempts counted as successes)."""
    thr = threshold_for_far(list(s[ok if pool is None else pool]), far)
    a = np.array([first_alarm(q, thr) is not None for q in s])
    return {"alarm": a, "slip": a[slip].mean(), "miss": a[miss].mean(), "false_alarms": a[ok].mean()}


lat = np.load(F.OUT / "latent.npz")
m2 = {n: np.load(F.OUT / f"method2_{n}.npz") for n in F.COUNTS}
runs = {("latent", n): [(p, lat[f"{n}_s{s}_p{p}"]) for s in F.LATENT_SEEDS for p in range(F.N_PICKS)] for n in [0] + F.COUNTS}
runs |= {("method 2", n): [(p, m2[n][f"p{p}"]) for p in range(F.N_PICKS)] for n in F.COUNTS}
ev, _ = F.observations(ids)
chk = GapFollowChecker().fit([o for o, g in zip(ev, ok) if g])
cs = np.stack([run_detector(chk, o)[: lat["0_s0_p0"].shape[1]] for o in ev])
checker = judge(cs)
print(f"checker (clean): slips {checker['slip']:.0%}\n")
T = {}
print(f"{'':10s}{'labels':>7s} {'slips @5% (min-max)':>22s} {'misses':>7s} {'slips @1%':>10s}   corrupted threshold: slips, misses, false alarms")
for (m, n), rs in runs.items():
    a, b, c = [judge(s) for _, s in rs], [judge(s, 0.01) for _, s in rs], [judge(s, 0.05, ~known(n, p)) for p, s in rs]
    f = lambda q, k: float(np.mean([r[k] for r in q]))  # noqa: E731
    v = [r["slip"] for r in a]
    T[f"{m}, {n}"] = {"slip": f(a, "slip"), "slip_min": min(v), "slip_max": max(v), "miss": f(a, "miss"), "slip_at_1pct": f(b, "slip"),
                      "corrupted_threshold": {k: f(c, k) for k in ("slip", "miss", "false_alarms")}}
    print(f"{m:10s}{n!s:>7s} {f(a, 'slip'):9.0%} ({min(v):.0%}-{max(v):.0%})  {f(a, 'miss'):7.0%} {f(b, 'slip'):10.0%}   "
          f"{f(c, 'slip'):15.0%} {f(c, 'miss'):6.0%} {f(c, 'false_alarms'):6.1%}")

print("\nPaired per pick (latent = original seed): slips only latent / only method 2, exact McNemar; false alarms likewise")
pairs = {}
for n in F.COUNTS:
    row = []
    for p in range(F.N_PICKS):
        a, b = judge(lat[f"{n}_s0_p{p}"])["alarm"], judge(m2[n][f"p{p}"])["alarm"]
        x, y = int((a & ~b)[slip].sum()), int((b & ~a)[slip].sum())
        row.append([x, y, mcnemar(x, y)])
    pairs[str(n)] = row
    print(f"  {n!s:>4s}: " + "   ".join(f"{x}/{y} p={q:.2g}" for x, y, q in row))
print("\nPaired vs checker, only model / only checker, at 20 labels:")
for m, get in (("latent", lambda p: lat[f"20_s0_p{p}"]), ("method 2", lambda p: m2[20][f"p{p}"])):
    row = []
    for p in range(F.N_PICKS):
        a = judge(get(p))["alarm"]
        row.append((int((a & ~checker["alarm"])[slip].sum()), int((checker["alarm"] & ~a)[slip].sum())))
    print(f"  {m}: " + "  ".join(f"{x}/{y}" for x, y in row))
(ROOT / "results/18_few_labels.json").write_text(json.dumps(
    {"data": "training split, out-of-fold", "checker_slip": float(checker["slip"]), "methods": T, "paired_latent_vs_method2": pairs}, indent=1) + "\n")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=150, sharey=True)
x = {n: i for i, n in enumerate([0] + F.COUNTS)}
for ax, corrupted in zip(axes, (False, True)):
    for m, c in (("method 2", "#2a78d6"), ("latent", "#eb6834")):
        ns = [n for n in x if (m, n) in runs]
        y = [100 * (T[f"{m}, {n}"]["corrupted_threshold"]["slip"] if corrupted else T[f"{m}, {n}"]["slip"]) for n in ns]
        ax.plot([x[n] for n in ns], y, "o-", color=c, lw=2, label={"latent": "latent world model"}.get(m, m))
        if not corrupted:
            ax.fill_between([x[n] for n in ns], [100 * T[f"{m}, {n}"]["slip_min"] for n in ns],
                            [100 * T[f"{m}, {n}"]["slip_max"] for n in ns], color=c, alpha=0.12, lw=0)
    ax.set_xticks(list(x.values()), ["0", "5", "10", "20", "50", "100", "all\n(~190)"])
    ax.set(xlabel="labelled failures per training fold", ylim=(0, 100))
    ax.set_title("Threshold from genuine successes" if not corrupted else "Threshold from the corrupted pool", fontsize=10, loc="left")
    ax.grid(axis="y", color="#ecebe7", lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].axhline(100 * checker["slip"], color="#52514e", lw=1.5, ls="--", label="checker (clean data)")
axes[0].set_ylabel("slips caught (%)")
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle("Unlabelled failures counted as successes: slips caught at 5% (training, out-of-fold; bands = range over picks)", fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(ROOT / "figures/18_few_labels.png")
