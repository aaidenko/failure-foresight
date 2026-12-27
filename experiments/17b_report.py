"""Figure and descriptive follow-ups for the final run. Reads saved scores and results; scores nothing new.

  GRASPWARN_UNSEAL=12_fresh_test python experiments/17b_report.py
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
from graspwarn import store  # noqa: E402
from graspwarn.evaluate import first_alarm, threshold_for_far  # noqa: E402

F = import_module("17_final_run")
mcnemar = import_module("10_final_test").mcnemar_exact
res = json.load(open(F.RESULTS))
df = store.read_index(F.SEALED)
lab = {a: l for a, l in zip(df.attempt_id, df.label) if l != "unstable"}
z = np.load(F.M / "17_final_scores.npz")
S = {n: {a: z[f"{n}|{a}"] for a in lab} for n in (F.LATENT, F.MLP, F.CHECKER, F.NO_LOOK)}
succ, slips = [[a for a in lab if lab[a] == q] for q in ("success", "slip")]
fz = json.load(open(F.FROZEN))["thresholds"]


def caught(n, thr):
    return {a for a in slips if first_alarm(S[n][a], thr) is not None}


out = {}
print("Descriptive only (not pre-registered tests), slips, only first / only second:")
for title, thr in (("exactly 5% on fresh successes", {n: threshold_for_far([S[n][a] for a in succ], 0.05) for n in S}),
                   ("1% setting, frozen thresholds", {n: fz[n]["0.01"] for n in S}),
                   ("exactly 1% on fresh successes", {n: threshold_for_far([S[n][a] for a in succ], 0.01) for n in S})):
    c = {n: caught(n, thr[n]) for n in S}
    for b in (F.MLP, F.CHECKER, F.NO_LOOK):
        x, y = len(c[F.LATENT] - c[b]), len(c[b] - c[F.LATENT])
        out[f"{title}: latent vs {b}"] = [len(c[F.LATENT]), len(c[b]), x, y, mcnemar(x, y)]
        print(f"  {title}: latent {len(c[F.LATENT]) / len(slips):.0%} vs {b} {len(c[b]) / len(slips):.0%}, {x}/{y}, p = {mcnemar(x, y):.2g}")
c = {n: caught(n, fz[n]["0.05"]) for n in S}
out["slips caught by latent or method 2"] = len(c[F.LATENT] | c[F.MLP])
print(f"  slips caught by latent or method 2 at 5%: {len(c[F.LATENT] | c[F.MLP])} of {len(slips)}")
(ROOT / "results/17_descriptive.json").write_text(json.dumps(out, indent=1) + "\n")

R = res["by_far"]["0.05"]
names = sorted(F.METHODS, key=lambda n: R[n]["catch_rate_slip"])
hue = lambda n: "#2a78d6" if n.startswith("method 2") else "#52514e" if n in (F.CHECKER, F.PHYSICS) else "#eb6834"  # noqa: E731
fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
for i, n in enumerate(names):
    lo, hi = [100 * q for q in R[n]["slip_ci"]]
    v = 100 * R[n]["catch_rate_slip"]
    ax.plot([lo, hi], [i, i], color=hue(n), lw=2)
    ax.plot(v, i, "o", color=hue(n), ms=9 if n in (F.CHECKER, F.MLP, F.LATENT) else 6)
    ax.text(88, i, f"{v:.0f}%", va="center", fontsize=9, color="#0b0b0b")
    ax.text(95, i, f"{R[n]['false_alarm_rate']:.1%}", va="center", fontsize=9, color="#52514e")
ax.text(88, len(names) - 0.2, "slips", fontsize=8, color="#898781")
ax.text(95, len(names) - 0.2, "false alarms", fontsize=8, color="#898781")
ax.set_yticks(range(len(names)), [n.replace("method 3 (", "original (") for n in names], fontsize=9)
ax.axvline(100 * R[F.CHECKER]["catch_rate_slip"], color="#d6d5d0", lw=1, zorder=0)
ax.set(xlim=(40, 103), ylim=(-0.6, len(names) + 0.3), xlabel="slips caught by the deadline (%), with 95% interval", xticks=range(40, 90, 10))
for h, l in (("#eb6834", "world models"), ("#2a78d6", "failure predictors"), ("#52514e", "rule-based checkers")):
    ax.plot([], [], "o-", color=h, label=l)
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.14), ncol=3)
ax.set_title(f"Final run: {len(slips)} fresh slips, thresholds frozen at 5% false alarms on training", fontsize=10, loc="left", pad=14)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color="#ecebe7", lw=0.8)
fig.tight_layout()
fig.savefig(ROOT / "figures/17_final_results.png")
