"""Decision 16 follow-up: 6,000 vs 20,000 training attempts, scored on 1,000 fresh attempts (dev2).

  python experiments/16e_more_data.py     # writes results/16e_more_data.json, figures/16e_more_data.png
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
from graspwarn.recovery import OPTIONS, cost  # noqa: E402

T = import_module("16c_recovery_models")
D, KINDS, RS = T.D, {"world": "world model", "direct": "method 2"}, OPTIONS.index("regrasp_squeeze")
z = np.load(D / "dev2_inputs.npz")
held, N = z["held"].astype(float), len(z["id"])
assert N == 1000
c = np.array([cost(o) for o in OPTIONS])
B = np.random.default_rng(0).integers(N, size=(10000, N))
# name: (folder, setting). 6,000-attempt models are the saved ones, not retrained. Planned: 12,000 steps (both kinds) and 20,000 attempts.
SETS = {"500": ("pred", "500"), "1000": ("pred", "1000"), "2000": ("pred", "2000"), "6000, 3,000 steps": ("pred", "all"),
        "6000": ("pred_12000", "all"), "20000": ("pred", "20000"),
        "unseen 6000, 3,000 steps": ("pred", "unseen"), "unseen 6000": ("pred_12000", "unseen"), "unseen 20000": ("pred", "unseen20000")}


def ci(d):
    return [float(d.mean()), *np.percentile(d[B].mean(1), [2.5, 97.5]).tolist()]


show = lambda q: f"{q[0]:+.3f} ({q[1]:+.3f} to {q[2]:+.3f})"  # noqa: E731
rule = held[np.arange(N), z["rule"]] - c[z["rule"]]
P = {(k, s): np.stack([np.mean([f.p_held(z["H"]) for f in T.load_fitted(D / f"{d}/{k}_{q}_{r}.pt", k)], 0) for r in range(3)])
     for k in KINDS for s, (d, q) in SETS.items()}
E = {q: held[np.arange(N), (p - c).argmax(2)] - c[(p - c).argmax(2)] for q, p in P.items()}      # (runs, N)
Q = {q: (p - held) ** 2 for q, p in P.items()}
out = {"data": "dev2, 1,000 fresh development attempts", "always_continue": float(held[:, 0].mean()), "simple_rule": float(rule.mean()),
       "perfect": float((held - c).max(1).mean()), "held_rate_regrasp_squeeze": float(held[:, RS].mean()), "settings": {}}
print(f"always continue {out['always_continue']:.3f}, simple rule {out['simple_rule']:.3f}, perfect {out['perfect']:.3f}; re-grasp + squeeze holds "
      f"{held[:, RS].mean():.0%}, always guessing that has Brier {held[:, RS].var():.4f}\n")
for s in SETS:
    r = {"score": {k: E[k, s].mean(1).tolist() for k in KINDS}, "world_minus_method2": ci((E["world", s] - E["direct", s]).mean(0)),
         "vs_rule": {k: ci(E[k, s].mean(0) - rule) for k in KINDS}, "brier_all": {k: float(Q[k, s].mean()) for k in KINDS},
         "brier_regrasp_squeeze": {k: float(Q[k, s][..., RS].mean()) for k in KINDS},
         "brier_regrasp_squeeze_world_minus_method2": ci((Q["world", s] - Q["direct", s])[..., RS].mean(0))}
    out["settings"][s] = r
    print(f"{s:>25s}: world {np.mean(r['score']['world']):.3f} {np.round(r['score']['world'], 3)}  method 2 {np.mean(r['score']['direct']):.3f} "
          f"{np.round(r['score']['direct'], 3)}  diff {show(r['world_minus_method2'])}\n{'':27s}Brier all: {r['brier_all']['world']:.4f} vs {r['brier_all']['direct']:.4f}; "
          f"re-grasp + squeeze: {r['brier_regrasp_squeeze']['world']:.4f} vs {r['brier_regrasp_squeeze']['direct']:.4f}, diff {show(r['brier_regrasp_squeeze_world_minus_method2'])}")
out["gain_6000_to_20000"] = {k: ci((E[k, "20000"] - E[k, "6000"]).mean(0)) for k in KINDS}
d6, d20 = ((E["world", s] - E["direct", s]).mean(0) for s in ("6000", "20000"))
out["gap_change_6000_to_20000"] = ci(d20 - d6)
print("\ngain from 6,000 to 20,000: " + ", ".join(f"{KINDS[k]} {show(v)}" for k, v in out["gain_6000_to_20000"].items()) + f"; change in gap {show(out['gap_change_6000_to_20000'])}")
g = out["settings"]["20000"]["world_minus_method2"]
out["verdict"] = "world model ahead" if g[1] > 0 else "gap closed" if g[1] <= 0 <= g[2] and abs(g[0]) < 0.005 else "gap not closed"
u = out["settings"]["unseen 6000"]["brier_regrasp_squeeze_world_minus_method2"]
out["hint_holds_up"] = u[2] < 0
print(f"verdict by the rule set beforehand: {out['verdict']}; unseen-combination hint holds up: {out['hint_holds_up']}")
(ROOT / "results/16e_more_data.json").write_text(json.dumps(out, indent=1) + "\n")

fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
names, x = ["500", "1000", "2000", "6000", "20000"], np.arange(5)
for k, col in (("direct", "#2a78d6"), ("world", "#eb6834")):
    r = np.array([E[k, s].mean(1) for s in names])
    ax.plot(x, r.mean(1), "o-", color=col, lw=2, label=KINDS[k])
    ax.fill_between(x, r.min(1), r.max(1), color=col, alpha=0.12, lw=0)
for v, name, ls in ((out["perfect"], "perfect choices (not reachable)", ":"), (rule.mean(), "simple rule, no learning", "--"), (out["always_continue"], "always continue", "-.")):
    ax.axhline(v, color="#52514e", lw=1.3, ls=ls, label=name)
ax.set_xticks(x, ["500", "1,000", "2,000", "6,000", "20,000"])
ax.set(xlabel="training attempts, one option tried in each", ylabel="average score (held = 1, minus costs)", ylim=(0.6, 1.0))
ax.grid(axis="y", color="#ecebe7", lw=0.8)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
ax.set_title("Choosing a recovery at 300 ms (1,000 fresh attempts; bands = range over 3 runs)", fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(ROOT / "figures/16e_more_data.png")
