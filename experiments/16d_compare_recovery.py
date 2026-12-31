"""Decision 16: score of the recoveries each model picks, on the 500 development attempts.

  python experiments/16d_compare_recovery.py    # writes results/16d_recovery_models.json, figures/16d_recovery.png
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspwarn.recovery import OPTIONS, cost  # noqa: E402

D = ROOT / "runs/16_recovery"
SETTINGS, KINDS = ("500", "1000", "2000", "all", "unseen"), {"world": "world model", "direct": "method 2"}
z = np.load(D / "dev_inputs.npz")
held, N, RS = z["held"].astype(float), len(z["id"]), OPTIONS.index("regrasp_squeeze")
B = np.random.default_rng(0).integers(N, size=(10000, N))
costs = lambda cs=0.2, cr=0.1: np.array([cost(o, cs, cr) for o in OPTIONS])  # noqa: E731
P = {(k, s): np.stack([np.load(D / f"pred/{k}_{s}_{r}.npz")["p"] for r in range(3)]) for k in KINDS for s in SETTINGS}


def earned(p, c):
    """(N,) score of the picked option per attempt; p: (N, 4) predicted hold chances."""
    a = (p - c).argmax(1)
    return held[np.arange(N), a] - c[a]


def ci(d):
    return [float(d.mean()), *np.percentile(d[B].mean(1), [2.5, 97.5]).tolist()]


show = lambda q: f"{q[0]:+.3f} ({q[1]:+.3f} to {q[2]:+.3f})"  # noqa: E731
c = costs()
rule = held[np.arange(N), z["rule"]] - c[z["rule"]]
E = {q: np.stack([earned(p, c) for p in v]) for q, v in P.items()}                       # (runs, N)
brier = {q: ((v - held) ** 2) for q, v in P.items()}                                      # (runs, N, 4)
out = {"data": "development set", "always_continue": float(held[:, 0].mean()), "simple_rule": ci(rule),
       "perfect": float((held - c).max(1).mean()), "settings": {}}
print(f"always continue {out['always_continue']:.3f}, simple rule {rule.mean():.3f}, perfect {out['perfect']:.3f}\n")
for s in SETTINGS:
    w, m = E["world", s], E["direct", s]
    r = {"score": {k: {"mean": float(E[k, s].mean()), "runs": E[k, s].mean(1).tolist()} for k in KINDS},
         "world_minus_method2": ci((w - m).mean(0)), "world_minus_rule": ci(w.mean(0) - rule), "method2_minus_rule": ci(m.mean(0) - rule),
         "brier_all_options": {k: float(brier[k, s].mean()) for k in KINDS},
         "brier_regrasp_squeeze": {k: float(brier[k, s][..., RS].mean()) for k in KINDS},
         "brier_regrasp_squeeze_world_minus_method2": ci((brier["world", s] - brier["direct", s])[..., RS].mean(0)),
         "mean_predicted_regrasp_squeeze": {k: float(P[k, s][..., RS].mean()) for k in KINDS},
         "picks": {k: np.bincount(np.concatenate([(p - c).argmax(1) for p in P[k, s]]), minlength=4).tolist() for k in KINDS}}
    out["settings"][s] = r
    print(f"{s:>7s}: " + "  ".join(f"{KINDS[k]} {r['score'][k]['mean']:.3f} [{' '.join(f'{v:.3f}' for v in r['score'][k]['runs'])}]" for k in KINDS))
    print(f"         world - method 2 {show(r['world_minus_method2'])}   world - rule {show(r['world_minus_rule'])}   method 2 - rule {show(r['method2_minus_rule'])}")
    print("         Brier all options: " + ", ".join(f"{KINDS[k]} {r['brier_all_options'][k]:.4f}" for k in KINDS) +
          " | re-grasp + squeeze: " + ", ".join(f"{KINDS[k]} {r['brier_regrasp_squeeze'][k]:.4f} (predicts {r['mean_predicted_regrasp_squeeze'][k]:.0%})" for k in KINDS) +
          f", difference {show(r['brier_regrasp_squeeze_world_minus_method2'])}")
    print(f"         picks (continue, squeeze, re-grasp, both) over 3 runs: " + ", ".join(f"{KINDS[k]} {r['picks'][k]}" for k in KINDS))
print(f"\nre-grasp + squeeze really holds {held[:, RS].mean():.0%}; always guessing that rate has Brier {held[:, RS].var():.4f}")
print("\nOther costs (squeeze, re-grasp), all data / unseen:")
out["other_costs"] = {}
for cs, cr in ((0.1, 0.1), (0.3, 0.1), (0.5, 0.2), (0.1, 0.05)):
    q = costs(cs, cr)
    row = {"best_habit": float((held - q).mean(0).max()), "rule": float((held[np.arange(N), z["rule"]] - q[z["rule"]]).mean()), "perfect": float((held - q).max(1).mean())}
    for s in ("all", "unseen"):
        a = {k: np.stack([earned(p, q) for p in P[k, s]]).mean(0) for k in KINDS}
        row[s] = {**{k: float(v.mean()) for k, v in a.items()}, "world_minus_method2": ci(a["world"] - a["direct"])}
    out["other_costs"][f"{cs},{cr}"] = row
    print(f"  {cs}, {cr}: habit {row['best_habit']:.2f}, rule {row['rule']:.2f}, perfect {row['perfect']:.2f} | " +
          " | ".join(f"{s}: world {row[s]['world']:.3f}, method 2 {row[s]['direct']:.3f}, diff {show(row[s]['world_minus_method2'])}" for s in ("all", "unseen")))
print("\nDiagnostic, added after seeing the results: 12,000 training steps for both instead of 3,000")
out["diagnostic_12000_steps"] = {}
for s in ("all", "unseen"):
    q = {k: np.stack([np.load(D / f"pred_12000/{k}_{s}_{r}.npz")["p"] for r in range(3)]) for k in KINDS}
    a = {k: np.stack([earned(p, c) for p in v]) for k, v in q.items()}
    b = {k: ((v - held) ** 2) for k, v in q.items()}
    out["diagnostic_12000_steps"][s] = r = {
        "score": {k: a[k].mean(1).tolist() for k in KINDS}, "world_minus_method2": ci((a["world"] - a["direct"]).mean(0)),
        "world_long_minus_short": ci((a["world"] - E["world", s]).mean(0)), "brier_all_options": {k: float(b[k].mean()) for k in KINDS},
        "brier_regrasp_squeeze_world_minus_method2": ci((b["world"] - b["direct"])[..., RS].mean(0))}
    print(f"  {s}: world {a['world'].mean():.3f} {a['world'].mean(1).round(3)}, method 2 {a['direct'].mean():.3f}, diff {show(r['world_minus_method2'])}, "
          f"world long - short {show(r['world_long_minus_short'])}, Brier {r['brier_all_options']}, unseen-option Brier diff {show(r['brier_regrasp_squeeze_world_minus_method2'])}")
slips = (held[:, 0] == 0) & (held[:, 1] == 1)
print(f"\nCarrying on fails but squeezing works ({slips.sum()} attempts): true vs predicted hold chance per option {OPTIONS}")
print("  truth", held[slips].mean(0).round(2), *(f"| {KINDS[k]} {P[k, 'all'].mean(0)[slips].mean(0).round(2)}" for k in KINDS))
(ROOT / "results/16d_recovery_models.json").write_text(json.dumps(out, indent=1) + "\n")

fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
x = np.arange(4)
for k, col in (("direct", "#2a78d6"), ("world", "#eb6834")):
    r = np.array([E[k, s].mean(1) for s in SETTINGS[:4]])
    ax.plot(x, r.mean(1), "o-", color=col, lw=2, label=KINDS[k])
    ax.fill_between(x, r.min(1), r.max(1), color=col, alpha=0.12, lw=0)
for v, name, ls in ((out["perfect"], "perfect choices (not reachable)", ":"), (rule.mean(), "simple rule, no learning", "--"), (out["always_continue"], "always continue", "-.")):
    ax.axhline(v, color="#52514e", lw=1.3, ls=ls, label=name)
ax.set_xticks(x, ["500", "1,000", "2,000", "6,000"])
ax.set(xlabel="training attempts, one option tried in each", ylabel="average score (held = 1, minus costs)", ylim=(0.6, 1.0))
ax.grid(axis="y", color="#ecebe7", lw=0.8)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
ax.set_title("Choosing a recovery at 300 ms (500 development attempts; bands = range over 3 runs)", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(ROOT / "figures/16d_recovery.png")
