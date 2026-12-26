"""Decision 14: compare the richer world models on TRAINING out-of-fold scores and pick horizons.

The fresh test set stays sealed. Everything here uses the same folds and seed-0 observation draw as
08b. Writes results/14_rich_world_model.json and figures/14_train_catch_vs_time.png.

  python experiments/14b_compare_rich.py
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
from graspwarn.evaluate import (DEADLINE_MS, DEADLINE_STEP, PRIMARY_FAR, SECONDARY_FARS, WINDOW_START,  # noqa: E402
                                catch_curve, evaluate, first_alarm, ms_since_lift, threshold_for_far)
from graspwarn.methods.features import CUBE_WIDTH, rich_state  # noqa: E402
from graspwarn.methods.physics import PhysicsChecker  # noqa: E402
from graspwarn.methods.predictor import FailurePredictor  # noqa: E402
from graspwarn.methods.rich_world_model import GAP, SAG, Z, RichWorldModel  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402
from graspwarn.sim import LIFT_START  # noqa: E402

M = ROOT / "runs/models"
HS = (5, 10, 20)
VARIANTS = {"one": "1 future", "two": "2 futures", "onenll": "control: 1 future, likelihood"}
df = pd.read_csv(ROOT / "runs/05_main/index.csv", keep_default_na=False)
tr = df[(df.split == "train") & (df.label != "unstable")]
ids, labels = list(tr.attempt_id), dict(zip(tr.attempt_id, tr.label))
fold = json.load(open(M / "method2_meta.json"))["fold"]
rng = np.random.default_rng(0)
obs = {a: observe(store.load_attempt("05_main", a), NoiseModel(), rng) for a in ids}
succ = [a for a in ids if labels[a] == "success"]
slips = [a for a in ids if labels[a] == "slip"]


def load_oof(tag):
    z = np.load(M / f"{tag}_oof.npz")
    return {a: z[a] for a in ids}


S = {}
chk = GapFollowChecker().fit([obs[a] for a in succ])
S["checker"] = {a: run_detector(chk, obs[a]) for a in ids}
m2 = [FailurePredictor.load(M / f"method2_mlp_fold{k}.pt") for k in range(5)]
S["method 2"] = {a: m2[fold[a]].score_all(obs[a]) for a in ids}
for H in HS:
    S[f"old world model, {H * 50} ms"] = load_oof(f"method3_h{H}")
for v, name in VARIANTS.items():
    for H in HS:
        S[f"{name}, {H * 50} ms"] = load_oof(f"method3rich_{v}_h{H}")

thr = {n: threshold_for_far([s[a] for a in succ], PRIMARY_FAR) for n, s in S.items()}
res, caught = {}, {}
print(f"{'':40s} {'misses':>7s} {'slips @5%':>18s} {'slips @1%':>10s}")
for n, s in S.items():
    r = evaluate(s, labels, thr[n])
    r1 = evaluate(s, labels, threshold_for_far([s[a] for a in succ], SECONDARY_FARS[0]))
    caught[n] = {a for a in slips if first_alarm(s[a], thr[n]) is not None}
    res[n] = {"slip": r["catch_rate_slip"], "miss": r["catch_rate_miss"], "slip_ms": r["median_alarm_ms_slip"],
              "slip_at_1pct": r1["catch_rate_slip"], "n_slip_caught": len(caught[n])}
    print(f"{n:40s} {r['catch_rate_miss']:7.0%} {r['catch_rate_slip']:7.0%} ({r['median_alarm_ms_slip']:+4.0f} ms) "
          f"{r1['catch_rate_slip']:9.0%}")

# pre-stated rule: most slips at 5%, then earlier median alarm, then more slips at 1%
picks = {}
for v in ("one", "two"):
    key = lambda H: (lambda r: (r["n_slip_caught"], -r["slip_ms"], r["slip_at_1pct"]))(res[f"{VARIANTS[v]}, {H * 50} ms"])  # noqa: E731
    picks[v] = max(HS, key=key)
print("\nPicked horizons:", {VARIANTS[v]: f"{H * 50} ms" for v, H in picks.items()})
P = {v: f"{VARIANTS[v]}, {H * 50} ms" for v, H in picks.items()}
OLD_BEST = max((f"old world model, {H * 50} ms" for H in HS), key=lambda n: res[n]["n_slip_caught"])   # fair: best vs best


def paired(a, b):
    x, y = len(caught[a] - caught[b]), len(caught[b] - caught[a])
    p = binomtest(x, x + y).pvalue if x + y else 1.0
    print(f"  {a} vs {b}: {x} / {y}, p = {p:.2g}")
    return {"a": a, "b": b, "only_a": x, "only_b": y, "p": p}


print("\nPaired on slips (only first catches / only second catches), exact McNemar, uncorrected:")
pairs = [paired(P[v], b) for v in P for b in ("checker", "method 2", OLD_BEST)]
pairs += [paired(P["two"], P["one"])]
pairs += [paired(f"{VARIANTS['two']}, {H * 50} ms", f"{VARIANTS[o]}, {H * 50} ms") for H in HS for o in ("one", "onenll")]
pairs += [paired(f"{VARIANTS['one']}, {H * 50} ms", f"old world model, {H * 50} ms") for H in HS]

# ---- sensitivity (14c option B, not a candidate): also alarm on predicted excess sag and gap deficit ----
lag = PhysicsChecker().fit([obs[a] for a in ids], [obs[a] for a in succ]).lag_coef   # speed-only lag, no labels
T = len(next(iter(obs.values()))["t"])


def three_scores(det, o):
    """(3, T): expected largest predicted cube drop, excess sag, gap deficit."""
    (w, mu), = det.forecast_all(o)
    v = o["plan"]["lift_speed"]
    k = np.arange(T)[:, None] + np.arange(1, det.H + 1)[None, :]
    expected = lag[np.clip(k - LIFT_START, 0, len(lag) - 1)] @ np.array([1.0, v, v * v])
    live = ((k >= LIFT_START) & (k < T))[:, None]          # (T, 1, H), broadcasts over futures
    excess = np.where(live, mu[:, :, 1:, SAG] - expected[:, None], -1.0).max(-1)
    drop = (mu[..., :1, Z] - mu[..., 1:, Z]).max(-1)
    gap = (CUBE_WIDTH - mu[..., 1:, GAP]).max(-1)
    assert drop.shape == excess.shape == gap.shape == w.shape
    return np.stack([(w * q).sum(1) for q in (drop, excess, gap)])


print("\nSensitivity, also alarming on predicted sag and gap (training only, not a candidate):")
sens = {}
for v in ("one", "two"):
    for H in HS:
        dets = [RichWorldModel.load(M / f"method3rich_{v}_h{H}_fold{k}.pt") for k in range(5)]
        raw = {a: three_scores(dets[fold[a]], obs[a]) for a in ids}
        wm = np.array([raw[a][:, WINDOW_START: DEADLINE_STEP + 1].max(1) for a in succ])
        scale = np.quantile(wm, 1 - PRIMARY_FAR / 3, axis=0)
        assert (scale > 0).all(), scale
        sc = {a: (raw[a] / scale[:, None]).max(0) for a in ids}
        r = evaluate(sc, labels, threshold_for_far([sc[a] for a in succ], PRIMARY_FAR))
        n = f"{VARIANTS[v]}, {H * 50} ms"
        sens[n] = {"slip": r["catch_rate_slip"], "slip_ms": r["median_alarm_ms_slip"]}
        print(f"  {n:24s} {r['catch_rate_slip']:.0%} ({r['median_alarm_ms_slip']:+.0f} ms)")

# ---- what do the two futures mean, and how good are the forecasts? ----
print("\nTwo futures 150 ms into the lift (out-of-fold medians):")
t0, branch = LIFT_START + 2, {}
for H in HS:
    dets = [RichWorldModel.load(M / f"method3rich_two_h{H}_fold{k}.pt") for k in range(5)]
    for lab in ("success", "slip"):
        rows = []
        for a in (a for a in ids if labels[a] == lab):
            (w, mu), = dets[fold[a]].forecast_all(obs[a])
            d = (mu[t0, :, :1, Z] - mu[t0, :, 1:, Z]).max(1) * 100
            f = int(d.argmax())
            rows.append((d[f], d[1 - f], w[t0, f]))
        m = np.median(rows, 0)
        branch[f"{H * 50} ms, {lab}"] = {"bigger_drop_cm": m[0], "smaller_drop_cm": m[1], "weight_on_bigger": m[2]}
        print(f"  {H * 50:4d} ms {lab:8s} bigger drop {m[0]:5.2f} cm, smaller {m[1]:5.2f} cm, weight on bigger {m[2]:.2f}")

print(f"\nForecast error at the end of the horizon, slips, from {ms_since_lift(t0)} ms (RMSE, mm; 'stay put' in brackets):")
rmse = {}
for v in ("one", "two"):
    for H in HS:
        dets = [RichWorldModel.load(M / f"method3rich_{v}_h{H}_fold{k}.pt") for k in range(5)]
        e, e0 = [], []
        for a in slips:
            (w, mu), = dets[fold[a]].forecast_all(obs[a])
            y = rich_state(obs[a])
            e.append((w[t0][:, None] * mu[t0, :, H]).sum(0) - y[t0 + H]); e0.append(y[t0] - y[t0 + H])
        e, e0 = [np.sqrt(np.mean(np.square(q), 0)) * 1000 for q in (e, e0)]
        n = f"{VARIANTS[v]}, {H * 50} ms"
        rmse[n] = {c: [float(e[i]), float(e0[i])] for c, i in (("cube_z", Z), ("sag", SAG), ("gap", GAP))}
        print(f"  {n:20s} " + "  ".join(f"{c} {x[0]:.1f} ({x[1]:.1f})" for c, x in rmse[n].items()))

(ROOT / "results/14_rich_world_model.json").write_text(json.dumps(
    {"data": "training split, out-of-fold", "n_slips": len(slips), "n_success": len(succ), "methods": res,
     "picked_H": picks, "paired": pairs, "sensitivity_sag_gap_alarm": sens, "branches_150ms": branch,
     "rmse_mm": rmse}, indent=1, default=float) + "\n")

show = [("checker", "#52514e", "-"), ("method 2", "#2a78d6", "-"),
        (OLD_BEST, "#eb6834", "--"), (P["one"], "#eb6834", "-"), (P["two"], "#1baf7a", "-")]
fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
for n, c, ls in show:
    ms, frac = catch_curve(S[n], labels, thr[n], group=("slip",))
    keep = ms <= 1500
    ax.plot(ms[keep], frac[keep] * 100, color=c, ls=ls, lw=2,
            label={"checker": "checker (gap + follow)", "method 2": "method 2: failure predictor"}.get(
                n, n if n.startswith("old") else f"richer world model: {n}"))
ax.axvline(0, color="#d6d5d0", lw=1)
ax.axvline(DEADLINE_MS, color="#52514e", lw=1, ls=":")
ax.text(DEADLINE_MS + 15, 3, "deadline (300 ms)", fontsize=8, color="#52514e")
ax.text(15, 3, "lift onset", fontsize=8, color="#898781")
ax.set(xlabel="time since lift onset (ms)", ylabel="slips alarmed so far (%)", ylim=(0, 100))
ax.set_title(f"Training slips (n={len(slips)}, out-of-fold), 5% false alarms", fontsize=10, loc="left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#ecebe7", lw=0.8)
ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.08))
fig.tight_layout()
fig.savefig(ROOT / "figures/14_train_catch_vs_time.png")
print("\nwrote results/14_rich_world_model.json, figures/14_train_catch_vs_time.png")
