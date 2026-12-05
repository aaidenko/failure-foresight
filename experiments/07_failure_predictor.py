"""Method 2: train the direct failure predictor (window MLP vs GRU) on the TRAINING split only.

5-fold cross-validation by attempt (stratified by outcome) inside the training split:
  - each fold model is trained on 4/5 of training attempts, with 3 fresh noise draws per attempt
    (the sensors are noisy, so the model shouldn't memorise one particular noise pattern);
  - it scores the held-out 1/5 with the SAME noise draw (seed 0) that experiment 06 used for the
    checker, so all three are compared on identical observations;
  - the number of epochs is picked from the mean held-out loss curve, then folds are retrained.
Out-of-fold (OOF) scores are honest estimates: no training attempt is scored by a model that saw it.
The 5% threshold for each final detector (ensemble of the 5 fold models) is set on OOF scores of
training successes, because in-sample scores would be overconfident and give a wrong threshold.
The test split is not touched.

  python experiments/07_failure_predictor.py          # main run -> runs/models/
  python experiments/07_failure_predictor.py 7        # robustness rerun with another seed -> runs/models_seed7/
  ABLATE=act_x,act_y,act_z ONLY=mlp python experiments/07_failure_predictor.py 0   # feature ablation
"""
import json
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspwarn import store  # noqa: E402
from graspwarn.detectors import GapFollowChecker, run_detector  # noqa: E402
from graspwarn.evaluate import (DEADLINE_STEP, PRIMARY_FAR, SECONDARY_FARS, WINDOW_START,  # noqa: E402
                                evaluate, first_alarm, threshold_for_far)
from graspwarn.methods.features import FEATURE_NAMES, step_features  # noqa: E402
from graspwarn.methods.predictor import ARCHS, FailurePredictor, fit_scaling, normalize  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402

K, N_AUG, MAX_EPOCHS = 5, 3, 80
SEED = 20261205 + (int(sys.argv[1]) if len(sys.argv) > 1 else 0)
T_USE = DEADLINE_STEP + 1                    # nothing after the deadline is needed for training
OUT = ROOT / ("runs/models" if len(sys.argv) == 1 else f"runs/models_seed{sys.argv[1]}")
torch.set_num_threads(4)

df = pd.read_csv(ROOT / "runs/05_main/index.csv", keep_default_na=False)
tr = df[(df.split == "train") & (df.label != "unstable")].reset_index(drop=True)
ids, labels = list(tr.attempt_id), dict(zip(tr.attempt_id, tr.label))
y_att = np.array([labels[a] != "success" for a in ids], np.float32)

recs = {a: store.load_attempt("05_main", a) for a in ids}
eval_rng = np.random.default_rng(0)          # same draw order as experiment 06
eval_obs = {a: observe(recs[a], NoiseModel(), eval_rng) for a in ids}
aug_rng = np.random.default_rng(SEED)
X_aug = np.stack([[step_features(observe(recs[a], NoiseModel(), aug_rng))[:T_USE] for _ in range(N_AUG)]
                  for a in ids])             # (N, N_AUG, T_USE, F)
X_eval = np.stack([step_features(eval_obs[a])[:T_USE] for a in ids])
ABLATE = [f for f in os.environ.get("ABLATE", "").split(",") if f]
if ABLATE:                                   # ablation: replace features with a constant (zero after scaling)
    cols = [FEATURE_NAMES.index(f) for f in ABLATE]
    X_aug[..., cols] = 0.0
    X_eval[..., cols] = 0.0
    OUT = OUT.with_name(OUT.name + "_ablate_" + "_".join(ABLATE))
    print("ablated:", ABLATE)
RUN_ARCHS = os.environ.get("ONLY", "mlp,gru").split(",")

# stratified folds by attempt
frng = np.random.default_rng(SEED + 1)
fold = np.empty(len(ids), int)
for lab in ("success", "miss", "slip"):
    idx = frng.permutation(np.flatnonzero(tr.label == lab))
    fold[idx] = np.arange(len(idx)) % K


def train_fold(arch, tr_idx, va_idx, epochs, seed):
    # scaling from training-fold rows inside the scoring window; std floor + clipping keep rows outside
    # the window (which the GRU and the MLP's look-back also see) from exploding
    mean, std = fit_scaling(X_aug[tr_idx][:, :, WINDOW_START:T_USE].reshape(-1, X_aug.shape[-1]))
    xt = torch.from_numpy(normalize(X_aug[tr_idx].reshape(-1, T_USE, X_aug.shape[-1]), mean, std))
    yt = torch.from_numpy(np.repeat(y_att[tr_idx], N_AUG))
    xv = torch.from_numpy(normalize(X_eval[va_idx], mean, std))
    yv = torch.from_numpy(y_att[va_idx])
    torch.manual_seed(seed)
    net = ARCHS[arch]()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    curve = []
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(xt), generator=g).split(64):
            logits = net(xt[b])[:, WINDOW_START:T_USE]
            loss = loss_fn(logits, yt[b][:, None].expand_as(logits))
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            lv = net(xv)[:, WINDOW_START:T_USE]
            curve.append(loss_fn(lv, yv[:, None].expand_as(lv)).item())
    return net, mean, std, curve


def report(name, scores):
    succ = [scores[a] for a in ids if labels[a] == "success"]
    out = {}
    for far in (PRIMARY_FAR,) + SECONDARY_FARS:
        r = evaluate(scores, labels, threshold_for_far(succ, far))
        out[far] = r
        print(f"  {name:24s} @{far:.0%}: FA {r['false_alarm_rate']:.1%} | miss {r['catch_rate_miss']:.0%} "
              f"({r['median_alarm_ms_miss']:+.0f} ms) | slip {r['catch_rate_slip']:.0%} "
              f"({r['median_alarm_ms_slip']:+.0f} ms)")
    return out


OUT.mkdir(parents=True, exist_ok=True)
oof, summary = {}, {}
for arch in RUN_ARCHS:
    t0 = time.time()
    curves = [train_fold(arch, np.flatnonzero(fold != k), np.flatnonzero(fold == k), MAX_EPOCHS, SEED + k)[3]
              for k in range(K)]
    mean_curve = np.mean(curves, 0)
    best = int(np.argmin(mean_curve)) + 1
    print(f"{arch}: held-out loss {mean_curve[0]:.3f} (epoch 1) -> {mean_curve[best - 1]:.3f} (best, epoch {best})"
          f" -> {mean_curve[-1]:.3f} (epoch {MAX_EPOCHS})")
    nets, stats, s = [], [], {}
    for k in range(K):
        va = np.flatnonzero(fold == k)
        net, mean, std, _ = train_fold(arch, np.flatnonzero(fold != k), va, best, SEED + k)
        det = FailurePredictor(arch, [net], mean, std)
        for i in va:
            s[ids[i]] = det.score_all(eval_obs[ids[i]])
        nets.append(net); stats.append((mean, std))
    oof[arch] = s
    # final detector: ensemble of fold models. Each fold has its own scaling, so we keep one detector per fold.
    for k, (net, (mean, std)) in enumerate(zip(nets, stats)):
        FailurePredictor(arch, [net], mean, std).save(OUT / f"method2_{arch}_fold{k}.pt")
    summary[arch] = {"epochs": best, "seconds": round(time.time() - t0)}

checker = GapFollowChecker().fit([eval_obs[a] for a in ids if labels[a] == "success"])
oof["checker"] = {a: run_detector(checker, eval_obs[a]) for a in ids}

print("\nTraining split, out-of-fold scores (checker: 2 scales fit on all training successes):")
res = {n: report(n, oof[k]) for n, k in (("gap+follow checker", "checker"),
                                         ("predictor B (window MLP)", "mlp"), ("predictor C (GRU)", "gru"))
       if k in oof}

# paired comparison on slips at the primary budget: who catches what
succ_of = lambda k: [oof[k][a] for a in ids if labels[a] == "success"]
caught = {k: {a for a in ids if labels[a] == "slip"
              and first_alarm(oof[k][a], threshold_for_far(succ_of(k), PRIMARY_FAR)) is not None}
          for k in oof}
print("\nSlips caught by one but not the other (5% budget):")
for a, b in (p for p in (("mlp", "checker"), ("gru", "checker"), ("gru", "mlp")) if p[0] in oof and p[1] in oof):
    print(f"  {a} only: {len(caught[a] - caught[b]):3d}   {b} only: {len(caught[b] - caught[a]):3d}")

json.dump({"summary": summary, "fold": dict(zip(ids, map(int, fold))),
           "thresholds_oof": {k: threshold_for_far(succ_of(k), PRIMARY_FAR) for k in oof}},
          open(OUT / "method2_meta.json", "w"), indent=1)
print("\n", summary)
