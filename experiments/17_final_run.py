"""The final run on the sealed fresh test set (decisions 12-15 and 17, 2026-12-28).

  python experiments/17_final_run.py freeze      # TRAINING only: thresholds, rule parameters, weight hashes
  python experiments/17_final_run.py rehearse    # full pipeline on data that is already used; never the sealed set
  GRASPWARN_UNSEAL=12_fresh_test python experiments/17_final_run.py run      # ONCE

11 methods: the 7 frozen in decision 11 (thresholds copied, not refitted) and 4 new world models. Learned
methods average the scores of their 5 fold models; their thresholds come from out-of-fold training scores.

Main comparisons, slips caught by the deadline at the 5% setting (exact McNemar, Holm over the two):
  1. latent model vs checker     2. latent model vs method 2 (window MLP)
A method "wins" only if it catches significantly more AND does not raise significantly more false alarms.
Secondary: every other method vs the checker, Holm over those nine. Diagnostic: latent with no look-ahead.
Also reported: every method re-thresholded to exactly 5% false alarms on the fresh successes, to show
whether a gap comes from drifting false-alarm rates. That uses test labels, so it is descriptive only.
"""
import hashlib
import json
import os
import pathlib
import subprocess
import sys
from importlib import import_module

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from graspwarn import store  # noqa: E402
from graspwarn.detectors import GapFollowChecker, run_detector  # noqa: E402
from graspwarn.evaluate import (PRIMARY_FAR, SECONDARY_FARS, catch_curve, evaluate, first_alarm,  # noqa: E402
                                threshold_for_far)
from graspwarn.methods.generative_world_model import GenerativeWorldModel  # noqa: E402
from graspwarn.methods.latent_world_model import LatentWorldModel  # noqa: E402
from graspwarn.methods.physics import PhysicsChecker  # noqa: E402
from graspwarn.methods.predictor import FailurePredictor  # noqa: E402
from graspwarn.methods.rich_world_model import RichWorldModel  # noqa: E402
from graspwarn.methods.world_model import WorldModel  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402

M = ROOT / "runs/models"
SEALED = "12_fresh_test"
FROZEN, RESULTS = ROOT / "results/17_final_frozen.json", ROOT / "results/17_final_results.json"
NOISE_SEED = 20261228
FARS = (PRIMARY_FAR,) + SECONDARY_FARS
CHECKER, MLP, LATENT = "checker", "method 2 (window MLP)", "latent world model, 250 ms"
NO_LOOK = "diagnostic: latent, no look-ahead"
# name -> (weight-file prefix, loader, out-of-fold scores or None if the threshold is copied from decision 11)
LEARNED = {
    MLP: ("method2_mlp", FailurePredictor.load, None),
    "method 2 (GRU)": ("method2_gru", FailurePredictor.load, None),
    "method 3 (world model, 250 ms)": ("method3_h5", WorldModel.load, None),
    "method 3 (world model, 500 ms)": ("method3_h10", WorldModel.load, None),
    "method 3 (world model, 1 s)": ("method3_h20", WorldModel.load, None),
    "1 future, 500 ms": ("method3rich_one_h10", RichWorldModel.load, "method3rich_one_h10"),
    "2 futures, window-only, 1 s": ("method3richwin_two_h20", RichWorldModel.load, "method3richwin_two_h20"),
    LATENT: ("method5_h5", LatentWorldModel.load, "method5_h5_forecast"),
    "generative world model, 500 ms": ("method6_h10", GenerativeWorldModel.load, "method6_h10_drop"),
    NO_LOOK: ("method5_h5", lambda p: LatentWorldModel.load(p, mode="now"), "method5_h5_now"),
}
PHYSICS = "method 4 (physics-informed)"
METHODS = [CHECKER, PHYSICS] + [n for n in LEARNED if n != NO_LOOK]
OLD = [CHECKER, PHYSICS] + [n for n, v in LEARNED.items() if v[2] is None]
MAIN = [(LATENT, CHECKER), (LATENT, MLP)]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def weight_files():
    return sorted({f"{v[0]}_fold{k}.pt" for v in LEARNED.values() for k in range(5)})


def freeze():
    if FROZEN.exists():
        sys.exit(f"{FROZEN.name} already exists: the frozen setup is not refitted.")
    old = json.load(open(ROOT / "results/final_frozen.json"))
    rules = json.load(open(M / "final_frozen.json"))["rule_params"]
    assert np.allclose(rules["checker"], old["checker_scales"], rtol=0) and np.allclose(rules["method 4"]["scales"], old["method4_scales"], rtol=0)
    df = store.read_index("05_main")
    succ = list(df[(df.split == "train") & (df.label == "success")].attempt_id)
    thr = {n: old["thresholds"][n] for n in OLD}
    for n, (_, _, tag) in LEARNED.items():
        if tag:
            z = np.load(M / f"{tag}_oof.npz")
            thr[n] = {str(f): threshold_for_far([z[a] for a in succ], f) for f in FARS}
    FROZEN.write_text(json.dumps({"noise_seed": NOISE_SEED, "main_comparisons": MAIN, "thresholds": thr, "rule_params": rules,
                                  "weights_sha256": {f: sha(M / f) for f in weight_files()}}, indent=1) + "\n")
    for n, t in thr.items():
        print(f"{n:36s} @5% {t[str(PRIMARY_FAR)]:.5g}   @1% {t[str(SECONDARY_FARS[0])]:.5g}")


def score_all_methods(fz, obs, names):
    for f, h in fz["weights_sha256"].items():
        assert sha(M / f) == h, f"{f} changed since the freeze"
    r = fz["rule_params"]
    chk = GapFollowChecker(gap_scale=r["checker"][0], follow_scale=r["checker"][1])
    phy = PhysicsChecker(lag_coef=np.array(r["method 4"]["lag_coef"]), scales=tuple(r["method 4"]["scales"]))
    S = {}
    for n in names:
        if n == CHECKER:
            S[n] = {a: run_detector(chk, o) for a, o in obs.items()}
        elif n == PHYSICS:
            S[n] = {a: phy.score_all(o) for a, o in obs.items()}
        else:
            prefix, load, _ = LEARNED[n]
            dets = [load(M / f"{prefix}_fold{k}.pt") for k in range(5)]
            S[n] = {a: np.mean([d.score_all(o) for d in dets], axis=0) for a, o in obs.items()}
    return S


def holm(ps):
    order, out, worst = np.argsort(ps), [0.0] * len(ps), 0.0
    for i, j in enumerate(order):
        worst = max(worst, min(1.0, ps[j] * (len(ps) - i)))
        out[j] = worst
    return out


def analyse(S, lab, fz):
    first = import_module("10_final_test")
    succ, slips = [[a for a in lab if lab[a] == q] for q in ("success", "slip")]
    n_slip = len(slips)
    res = {"n": {q: sum(v == q for v in lab.values()) for q in ("success", "miss", "slip")}, "by_far": {}}
    print("  ".join(f"{k} {v}" for k, v in res["n"].items()))
    for far in FARS:
        print(f"\n--- {far:.0%} setting, thresholds frozen on training ---")
        for n in S:
            r = evaluate(S[n], lab, fz["thresholds"][n][str(far)])
            r["slip_ci"] = first.wilson(round(r["catch_rate_slip"] * n_slip), n_slip)
            r["false_alarm_ci"] = first.wilson(round(r["false_alarm_rate"] * len(succ)), len(succ))
            if far == PRIMARY_FAR:
                r["slip_at_exactly_5pct"] = evaluate(S[n], lab, threshold_for_far([S[n][a] for a in succ], far))["catch_rate_slip"]
            res["by_far"].setdefault(str(far), {})[n] = r
            print(f"{n:36s} false alarms {r['false_alarm_rate']:5.1%}  misses {r['catch_rate_miss']:4.0%}  slips {r['catch_rate_slip']:4.0%} "
                  f"[{r['slip_ci'][0]:.0%}-{r['slip_ci'][1]:.0%}] {r['median_alarm_ms_slip']:+4.0f} ms"
                  + (f"  (at exactly 5%: {r['slip_at_exactly_5pct']:.0%})" if far == PRIMARY_FAR else ""))
    alarms = {n: {a for a in lab if first_alarm(S[n][a], fz["thresholds"][n][str(PRIMARY_FAR)]) is not None} for n in S}

    def pair(a, b, pool):
        A, B = alarms[a] & set(pool), alarms[b] & set(pool)
        x, y = len(A - B), len(B - A)
        return [x, y, first.mcnemar_exact(x, y)]

    def family(pairs, title):
        pairs = [q for q in pairs if q[0] in S and q[1] in S]
        rows = [{"a": a, "b": b, "slips": pair(a, b, slips), "false_alarms": pair(a, b, succ)} for a, b in pairs]
        print(f"\n{title}")
        for r, p in zip(rows, holm([r["slips"][2] for r in rows])):
            (x, y, _), (fx, fy, fp) = r["slips"], r["false_alarms"]
            more, less = (r["a"], r["b"]) if x > y else (r["b"], r["a"])
            noisier = fp < 0.05 and (fx > fy) == (x > y)
            r["holm_p"] = p
            r["verdict"] = "no clear difference" if p >= 0.05 else (f"{more} catches more, but also alarms more" if noisier else f"{more} wins")
            print(f"  {r['a']} vs {r['b']}: slips {x}/{y}, Holm p = {p:.2g}; false alarms {fx}/{fy}, p = {fp:.2g} -> {r['verdict']}")
        return rows

    res["main"] = family(MAIN, "MAIN comparisons (only first / only second)")
    res["secondary"] = family([(n, CHECKER) for n in METHODS if n not in (CHECKER, LATENT)], "Secondary, vs checker")
    res["diagnostic"] = family([(LATENT, NO_LOOK)], "Diagnostic: does looking ahead help?")
    return res


def rehearse():
    fz = json.load(open(FROZEN))
    df = store.read_index("05_main")
    df = df[df.label != "unstable"]
    # 1. the 7 old methods on the first test set (already used) must reproduce the published numbers
    te = df[df.split == "test"]
    rng = np.random.default_rng(20261207)
    obs = {a: observe(store.load_attempt("05_main", a), NoiseModel(), rng) for a in te.attempt_id}
    lab, S = dict(zip(te.attempt_id, te.label)), score_all_methods(fz, obs, OLD)
    pub = json.load(open(ROOT / "results/test_results.json"))
    for far in FARS:
        for n in OLD:
            r = evaluate(S[n], lab, fz["thresholds"][n][str(far)])
            for q in ("false_alarm_rate", "catch_rate_slip", "catch_rate_miss"):
                assert np.isclose(r[q], pub[str(far)][n][q]), (n, far, q, r[q], pub[str(far)][n][q])
    print(f"OK: all {len(OLD)} old methods reproduce the published first-test numbers\n")
    # 2. all methods end to end on training attempts. In-sample, so the numbers mean nothing.
    tr = df[df.split == "train"].iloc[::3]
    rng = np.random.default_rng(1)
    obs = {a: observe(store.load_attempt("05_main", a), NoiseModel(), rng) for a in tr.attempt_id}
    print("PLUMBING CHECK on training attempts (in-sample: do not interpret)")
    res = analyse(score_all_methods(fz, obs, METHODS + [NO_LOOK]), dict(zip(tr.attempt_id, tr.label)), fz)
    json.dumps(res, default=float)


def run():
    if RESULTS.exists():
        sys.exit("The final run has already happened. It is not repeated.")
    store.check_unsealed(SEALED)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "experiments", "graspwarn", "results"], cwd=ROOT, capture_output=True, text=True).stdout
    assert not dirty, f"commit everything before the final run:\n{dirty}"
    seal, gen = json.load(open(ROOT / f"results/{SEALED}_seal.json")), import_module(SEALED)
    assert gen.fingerprint(store.RUNS / SEALED) == (seal["fingerprint_sha256"], seal["n_files"]), "sealed data changed"
    fz = json.load(open(FROZEN))
    df = store.read_index(SEALED)
    print(f"FRESH TEST SET: {len(df)} attempts, {(df.label == 'unstable').sum()} unstable (excluded)")
    df = df[df.label != "unstable"]
    rng = np.random.default_rng(fz["noise_seed"])
    obs = {a: observe(store.load_attempt(SEALED, a), NoiseModel(), rng) for a in df.attempt_id}
    lab, S = dict(zip(df.attempt_id, df.label)), score_all_methods(fz, obs, METHODS + [NO_LOOK])
    np.savez_compressed(M / "17_final_scores.npz", **{f"{n}|{a}": s for n in S for a, s in S[n].items()})
    res = analyse(S, lab, fz)
    res["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    res["slip_curves"] = {n: [c.tolist() for c in catch_curve(S[n], lab, fz["thresholds"][n][str(PRIMARY_FAR)], group=("slip",))] for n in S}
    RESULTS.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"\nwrote {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    {"freeze": freeze, "rehearse": rehearse, "run": run}[sys.argv[1]]()
