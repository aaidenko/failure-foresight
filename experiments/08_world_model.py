"""Method 3: train the world model at one horizon on the TRAINING split only (5-fold CV by attempt).

Uses the same folds as method 2 (runs/models/method2_meta.json), the same 3 noise draws per training
attempt for augmentation, and the same seed-0 evaluation draw. Targets are the noisy tracked cube
position relative to the gripper at t..t+H (no labels). Epochs are picked from the mean held-out
forecast loss, then the folds are retrained. Saves fold models + out-of-fold scores for 08b.

  python experiments/08_world_model.py 10          # option A, H = 10 steps (500 ms); also run 5 and 20
  PROB=1 python experiments/08_world_model.py 10   # option B: mean + variance, Gaussian likelihood loss
"""
import json
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspwarn import store  # noqa: E402
from graspwarn.evaluate import WINDOW_START  # noqa: E402
from graspwarn.methods.features import cube_rel, plan_ahead, step_features  # noqa: E402
from graspwarn.methods.predictor import fit_scaling, normalize, windows  # noqa: E402
from graspwarn.methods.world_model import ForecastMLP, ProbForecastMLP, ProbWorldModel, WorldModel  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402

H = int(sys.argv[1])
PROB = os.environ.get("PROB") == "1"
TAG = f"method3{'prob' if PROB else ''}_h{H}"
SEED, K, N_AUG, MAX_EPOCHS = 20261205, 5, 3, 40
T_LAST = 75 + WINDOW_START                   # train on forecast origins t = close start .. 3.75 s
OUT = ROOT / "runs/models"
torch.set_num_threads(2)

df = pd.read_csv(ROOT / "runs/05_main/index.csv", keep_default_na=False)
tr = df[(df.split == "train") & (df.label != "unstable")].reset_index(drop=True)
ids = list(tr.attempt_id)
fold_of = json.load(open(OUT / "method2_meta.json"))["fold"]
fold = np.array([fold_of[a] for a in ids])

recs = {a: store.load_attempt("05_main", a) for a in ids}
eval_rng = np.random.default_rng(0)
eval_obs = [observe(recs[a], NoiseModel(), eval_rng) for a in ids]
aug_rng = np.random.default_rng(SEED)        # same augmentation draws as method 2
aug_obs = [[observe(recs[a], NoiseModel(), aug_rng) for _ in range(N_AUG)] for a in ids]
origins = np.arange(WINDOW_START, T_LAST + 1)
offsets = origins[:, None] + np.arange(H + 1)[None, :]


def arrays(obs_list, mean, std, tmean, tstd):
    X = np.stack([np.concatenate([windows(normalize(step_features(o), mean, std)), plan_ahead(o, H)], 1)[origins]
                  for o in obs_list])
    Y = np.stack([(cube_rel(o)[offsets] - tmean) / tstd for o in obs_list])
    return X.reshape(-1, X.shape[-1]), Y.reshape(-1, H + 1, 3).astype(np.float32)


def train_fold(k, epochs):
    tr_idx, va_idx = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    tr_obs = [o for i in tr_idx for o in aug_obs[i]]
    F = np.stack([step_features(o)[WINDOW_START: WINDOW_START + 21] for o in tr_obs])   # same rows as method 2
    mean, std = fit_scaling(F.reshape(-1, F.shape[-1]))
    R = np.stack([cube_rel(o)[origins] for o in tr_obs]).reshape(-1, 3)
    tmean, tstd = R.mean(0).astype(np.float32), R.std(0).astype(np.float32)
    xt, yt = map(torch.from_numpy, arrays(tr_obs, mean, std, tmean, tstd))
    xv, yv = map(torch.from_numpy, arrays([eval_obs[i] for i in va_idx], mean, std, tmean, tstd))
    torch.manual_seed(SEED + k)
    net = ProbForecastMLP(H) if PROB else ForecastMLP(H)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    g = torch.Generator().manual_seed(SEED + k)
    curve = []
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(xt), generator=g).split(512):
            loss = loss_fn(net(xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            curve.append(loss_fn(net(xv), yv).item())
    return (ProbWorldModel if PROB else WorldModel)(H, [net], mean, std, tmean, tstd), curve


def loss_fn(out, y):
    if not PROB:
        return ((out - y) ** 2).mean()
    mu, log_var = out                        # Gaussian negative log-likelihood (up to a constant)
    return (0.5 * (log_var + (y - mu) ** 2 / log_var.exp())).mean()


t0 = time.time()
curves = [train_fold(k, MAX_EPOCHS)[1] for k in range(K)]
mc = np.mean(curves, 0)
best = int(np.argmin(mc)) + 1
print(f"{TAG}: held-out forecast loss {mc[0]:.3f} -> {mc[best - 1]:.3f} (best, epoch {best}) -> {mc[-1]:.3f}")
oof = {}
for k in range(K):
    det, _ = train_fold(k, best)
    det.save(OUT / f"{TAG}_fold{k}.pt")
    for i in np.flatnonzero(fold == k):
        oof[ids[i]] = det.score_all(eval_obs[i])
np.savez(OUT / f"{TAG}_oof.npz", **oof)
print(f"{TAG}: done in {time.time() - t0:.0f} s, epochs {best}")
