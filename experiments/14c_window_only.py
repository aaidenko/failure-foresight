"""Decision 14 follow-up: does training only on the decision window help the richer world model?

TRAINING out-of-fold scores only. Compares each window-only model with its all-steps twin.
Writes results/14c_window_only.json.
The seed check needs SEED_OFFSET=7 and 11 runs of 14_rich_world_model.py (see README).

  python experiments/14c_window_only.py
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspwarn import store  # noqa: E402
from graspwarn.detectors import GapFollowChecker, run_detector  # noqa: E402
from graspwarn.evaluate import (PRIMARY_FAR, SECONDARY_FARS, evaluate, first_alarm,  # noqa: E402
                                threshold_for_far)
from graspwarn.methods.predictor import FailurePredictor  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402

M = ROOT / "runs/models"
df = pd.read_csv(ROOT / "runs/05_main/index.csv", keep_default_na=False)
tr = df[(df.split == "train") & (df.label != "unstable")]
ids, labels = list(tr.attempt_id), dict(zip(tr.attempt_id, tr.label))
succ = [a for a in ids if labels[a] == "success"]
slips = [a for a in ids if labels[a] == "slip"]
fold = json.load(open(M / "method2_meta.json"))["fold"]
rng = np.random.default_rng(0)
obs = {a: observe(store.load_attempt("05_main", a), NoiseModel(), rng) for a in ids}
chk = GapFollowChecker().fit([obs[a] for a in succ])
m2 = [FailurePredictor.load(M / f"method2_mlp_fold{k}.pt") for k in range(5)]
S = {"checker": {a: run_detector(chk, obs[a]) for a in ids},
     "method 2": {a: m2[fold[a]].score_all(obs[a]) for a in ids}}
CONF = [(v, H) for v in ("one", "two", "onenll") for H in (5, 10, 20)]
for v, H in CONF:
    for tag in ("", "win"):
        z = np.load(M / f"method3rich{tag}_{v}_h{H}_oof.npz")
        S[f"{v}, {H * 50} ms, {'window' if tag else 'all steps'}"] = {a: z[a] for a in ids}

res, caught = {}, {}
for n, s in S.items():
    thr = threshold_for_far([s[a] for a in succ], PRIMARY_FAR)
    r = evaluate(s, labels, thr)
    r1 = evaluate(s, labels, threshold_for_far([s[a] for a in succ], SECONDARY_FARS[0]))
    caught[n] = {a for a in slips if first_alarm(s[a], thr) is not None}
    res[n] = {"slip": r["catch_rate_slip"], "n_slip_caught": len(caught[n]), "slip_ms": r["median_alarm_ms_slip"],
              "slip_at_1pct": r1["catch_rate_slip"], "miss": r["catch_rate_miss"]}
    print(f"{n:28s} slips {r['catch_rate_slip']:4.0%} ({len(caught[n]):3d}, {r['median_alarm_ms_slip']:+4.0f} ms)  "
          f"@1% {r1['catch_rate_slip']:4.0%}  misses {r['catch_rate_miss']:4.0%}")


def paired(a, b):
    x, y = len(caught[a] - caught[b]), len(caught[b] - caught[a])
    return {"a": a, "b": b, "only_a": x, "only_b": y, "p": binomtest(x, x + y).pvalue if x + y else 1.0}


pairs = []
for v, H in CONF:
    w = f"{v}, {H * 50} ms, window"
    pairs += [paired(w, b) for b in (f"{v}, {H * 50} ms, all steps", "checker", "method 2")]
print("\nPaired on slips (only window model / only other), exact McNemar, uncorrected:")
for q in pairs:
    print(f"  {q['a']:24s} vs {q['b']:28s} {q['only_a']:3d} / {q['only_b']:3d}  p = {q['p']:.2g}")
# ---- seed check for the two-future models (new weights, batch order and noise draws; same folds) ----
print("\nSeed check, 2 futures, slips caught (seeds 0 / +7 / +11):")
seeds = {}
for H in (5, 20):
    for tag in ("", "win"):
        n = f"two, {H * 50} ms, {'window' if tag else 'all steps'}"
        row = [res[n]["n_slip_caught"]]
        for d in ("models_seed7", "models_seed11"):
            z = np.load(ROOT / "runs" / d / f"method3rich{tag}_two_h{H}_oof.npz")
            t = threshold_for_far([z[a] for a in succ], PRIMARY_FAR)
            row.append(sum(first_alarm(z[a], t) is not None for a in slips))
        seeds[n] = row
        print(f"  {n:26s} " + " / ".join(f"{c} ({c / len(slips):.0%})" for c in row) + f"   mean {np.mean(row) / len(slips):.0%}")
(ROOT / "results/14c_window_only.json").write_text(json.dumps(
    {"data": "training split, out-of-fold", "n_slips": len(slips), "methods": res, "paired": pairs, "seed_check_slips_caught": seeds}, indent=1) + "\n")
