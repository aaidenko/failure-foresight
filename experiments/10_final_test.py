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


if __name__ == "__main__":
    {"freeze": freeze}[sys.argv[1]]()
