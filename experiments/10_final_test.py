"""The one-time test-set evaluation (decision 11, 2026-12-06).

Two stages, so the frozen setup can be committed before any test attempt is scored:

  python experiments/10_final_test.py freeze   # TRAINING only: fit/load every method, set thresholds
  python experiments/10_final_test.py run      # score the 300 test attempts with the frozen setup

Frozen methods: checker (gap + follow); method 2 window MLP (B) and GRU (C); method 3 world model,
option A, at 250 ms / 500 ms / 1 s; method 4 physics-informed checker.
- Learned methods (2, 3): ensemble = mean score of the 5 cross-validation fold models. Thresholds
  come from out-of-fold scores of training successes (in-sample scores are overconfident). The
  ensemble is somewhat smoother than any single fold model, so the measured test false-alarm rate
  may come out below the target; it is reported, not adjusted.
- Rule-based methods (checker, method 4): fit on all training attempts; thresholds from their
  training successes (they have too few parameters to overfit).
- One observation-noise draw for the test set, the same for every method (seed fixed below).
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspwarn import store  # noqa: E402
from graspwarn.detectors import GapFollowChecker, run_detector  # noqa: E402
from graspwarn.evaluate import PRIMARY_FAR, SECONDARY_FARS, threshold_for_far  # noqa: E402
from graspwarn.methods.physics import PhysicsChecker  # noqa: E402
from graspwarn.methods.predictor import FailurePredictor  # noqa: E402
from graspwarn.methods.world_model import WorldModel  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402

M = ROOT / "runs/models"
FROZEN = M / "final_frozen.json"
TEST_NOISE_SEED = 20261207
FARS = (PRIMARY_FAR,) + SECONDARY_FARS
METHODS = ["checker", "method 2 (window MLP)", "method 2 (GRU)", "method 3 (world model, 250 ms)",
           "method 3 (world model, 500 ms)", "method 3 (world model, 1 s)", "method 4 (physics-informed)"]
WM_H = {"method 3 (world model, 250 ms)": 5, "method 3 (world model, 500 ms)": 10, "method 3 (world model, 1 s)": 20}

df = pd.read_csv(ROOT / "runs/05_main/index.csv", keep_default_na=False)


def split(name):
    d = df[(df.split == name) & (df.label != "unstable")]
    return list(d.attempt_id), dict(zip(d.attempt_id, d.label))


def fold_models(name):
    if name.startswith("method 2"):
        arch = "mlp" if "MLP" in name else "gru"
        return [FailurePredictor.load(M / f"method2_{arch}_fold{k}.pt") for k in range(5)]
    return [WorldModel.load(M / f"method3_h{WM_H[name]}_fold{k}.pt") for k in range(5)]


def train_rule_methods(tr_ids, tr_lab, tr_obs):
    succ = [tr_obs[a] for a in tr_ids if tr_lab[a] == "success"]
    return {"checker": GapFollowChecker().fit(succ),
            "method 4 (physics-informed)": PhysicsChecker().fit([tr_obs[a] for a in tr_ids], succ)}


def freeze():
    tr_ids, tr_lab = split("train")
    rng = np.random.default_rng(0)                    # the training draw used throughout
    tr_obs = {a: observe(store.load_attempt("05_main", a), NoiseModel(), rng) for a in tr_ids}
    fold = json.load(open(M / "method2_meta.json"))["fold"]
    rules = train_rule_methods(tr_ids, tr_lab, tr_obs)
    succ = [a for a in tr_ids if tr_lab[a] == "success"]
    out = {"test_noise_seed": TEST_NOISE_SEED, "thresholds": {}, "rule_params": {}}
    for name in METHODS:
        if name in rules:
            det = rules[name]
            sc = {a: det.score_all(tr_obs[a]) if hasattr(det, "score_all") else run_detector(det, tr_obs[a]) for a in succ}
        else:
            dets = fold_models(name)
            sc = {a: dets[fold[a]].score_all(tr_obs[a]) for a in succ}   # out-of-fold
        out["thresholds"][name] = {str(f): threshold_for_far([sc[a] for a in succ], f) for f in FARS}
    out["rule_params"]["checker"] = [rules["checker"].gap_scale, rules["checker"].follow_scale]
    out["rule_params"]["method 4"] = {"scales": list(rules["method 4 (physics-informed)"].scales),
                                      "lag_coef": rules["method 4 (physics-informed)"].lag_coef.tolist()}
    json.dump(out, open(FROZEN, "w"), indent=1)
    for n, t in out["thresholds"].items():
        print(f"{n:32s} threshold @5% {t[str(PRIMARY_FAR)]:.5g}   @1% {t[str(SECONDARY_FARS[0])]:.5g}")
    print(f"frozen -> {FROZEN.relative_to(ROOT)}")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def mcnemar_exact(b, c):
    """Two-sided exact p-value for b vs c discordant pairs (binomial, p = 0.5)."""
    from math import comb
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def run():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from graspwarn.evaluate import DEADLINE_MS, catch_curve, evaluate, first_alarm
    fz = json.load(open(FROZEN))
    te_ids, te_lab = split("test")
    rng = np.random.default_rng(fz["test_noise_seed"])
    te_obs = {a: observe(store.load_attempt("05_main", a), NoiseModel(), rng) for a in te_ids}
    chk = GapFollowChecker(gap_scale=fz["rule_params"]["checker"][0], follow_scale=fz["rule_params"]["checker"][1])
    phy = PhysicsChecker(lag_coef=np.array(fz["rule_params"]["method 4"]["lag_coef"]),
                         scales=tuple(fz["rule_params"]["method 4"]["scales"]))
    S = {}
    for name in METHODS:
        if name == "checker":
            S[name] = {a: run_detector(chk, te_obs[a]) for a in te_ids}
        elif name.startswith("method 4"):
            S[name] = {a: phy.score_all(te_obs[a]) for a in te_ids}
        else:
            dets = fold_models(name)
            S[name] = {a: np.mean([d.score_all(te_obs[a]) for d in dets], axis=0) for a in te_ids}
    res = {}
    n_slip = sum(te_lab[a] == "slip" for a in te_ids)
    n_miss = sum(te_lab[a] == "miss" for a in te_ids)
    print(f"TEST SET: {sum(te_lab[a] == 'success' for a in te_ids)} successes, {n_miss} misses, {n_slip} slips\n")
    for far in FARS:
        print(f"--- target false-alarm rate {far:.0%} (thresholds frozen from training) ---")
        print(f"{'method':32s} {'false alarms':>13s} {'misses caught':>14s} {'slips caught [95% CI]':>24s} {'median alarm':>13s}")
        for name in METHODS:
            r = evaluate(S[name], te_lab, fz["thresholds"][name][str(far)])
            k = round(r["catch_rate_slip"] * n_slip)
            lo, hi = wilson(k, n_slip)
            res.setdefault(str(far), {})[name] = {**r, "slip_ci": [lo, hi]}
            print(f"{name:32s} {r['false_alarm_rate']:13.1%} {r['catch_rate_miss']:14.0%} "
                  f"{r['catch_rate_slip']:9.0%} [{lo:.0%}–{hi:.0%}]      {r['median_alarm_ms_slip']:+6.0f} ms")
        print()
    thr = {n: fz["thresholds"][n][str(PRIMARY_FAR)] for n in METHODS}
    slips = [a for a in te_ids if te_lab[a] == "slip"]
    caught = {n: {a for a in slips if first_alarm(S[n][a], thr[n]) is not None} for n in METHODS}
    print("Paired comparisons on test slips at 5% (A-only / B-only catches, exact McNemar p):")
    pairs = [(m, "checker") for m in METHODS[1:]] + [(m, "method 2 (window MLP)") for m in METHODS[2:]]
    res["paired"] = {}
    for a, b in pairs:
        x, y = len(caught[a] - caught[b]), len(caught[b] - caught[a])
        pv = mcnemar_exact(x, y)
        res["paired"][f"{a} vs {b}"] = [x, y, pv]
        print(f"  {a:32s} vs {b:22s}: {x:3d} / {y:3d}   p = {pv:.2g}")
    json.dump(res, open(ROOT / "results/test_results.json", "w"), indent=1, default=float)

    colors = {"checker": "#52514e", "method 2 (window MLP)": "#2a78d6", "method 2 (GRU)": "#86b6ef",
              "method 3 (world model, 250 ms)": "#f2a07c", "method 3 (world model, 500 ms)": "#eb6834",
              "method 3 (world model, 1 s)": "#a3441d", "method 4 (physics-informed)": "#1baf7a"}
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    for n in METHODS:
        ms, frac = catch_curve(S[n], te_lab, thr[n], group=("slip",))
        keep = ms <= 1500
        ax.plot(ms[keep], frac[keep] * 100, color=colors[n], lw=2, label=n)
    ax.axvline(0, color="#d6d5d0", lw=1)
    ax.axvline(DEADLINE_MS, color="#52514e", lw=1, ls=":")
    ax.text(DEADLINE_MS + 15, 3, "deadline (300 ms)", fontsize=8, color="#52514e")
    ax.text(15, 3, "lift onset", fontsize=8, color="#898781")
    ax.set_xlabel("time since lift onset (ms)")
    ax.set_ylabel("slips alarmed so far (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"TEST set slips (n={n_slip}), thresholds frozen at 5% false alarms on training", fontsize=10, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#ecebe7", lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/10_test_catch_vs_time.png")
    print("\nwrote figures/10_test_catch_vs_time.png and results/test_results.json")


if __name__ == "__main__":
    {"freeze": freeze, "run": run}[sys.argv[1]]()
