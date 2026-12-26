"""Decision 14: train the richer world model for one configuration, TRAINING split only (5-fold CV).

Same folds, noise draws, forecast origins and optimiser settings as experiments/08_world_model.py.
Epochs are picked from the mean held-out forecast loss; each fold keeps its weights from that epoch.
Saves fold models and out-of-fold scores to runs/models/method3rich_<variant>_h<H>_*.

  python experiments/14_rich_world_model.py one 5       # 1 future, squared error, 250 ms (also 10, 20)
  python experiments/14_rich_world_model.py two 5       # 2 futures, likelihood
  python experiments/14_rich_world_model.py onenll 5    # control: 1 future, likelihood (not a candidate)
  WINDOW_ONLY=1 python experiments/14_rich_world_model.py one 5   # follow-up: train only on the 21
      # steps where an alarm counts (as method 2 does); epoch cap scaled to allow as many updates
"""
import copy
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
from graspwarn.evaluate import DEADLINE_STEP, WINDOW_START  # noqa: E402
from graspwarn.methods.features import rich_state, step_features  # noqa: E402
from graspwarn.methods.predictor import fit_scaling  # noqa: E402
from graspwarn.methods.rich_world_model import (C, RichForecastMLP, RichWorldModel, mixture_nll,  # noqa: E402
                                                squared_error)
from graspwarn.methods.world_model import model_inputs  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402

VARIANTS = {"one": (1, squared_error), "two": (2, mixture_nll), "onenll": (1, mixture_nll)}
variant, H = sys.argv[1], int(sys.argv[2])
M, loss_fn = VARIANTS[variant]
WINDOW_ONLY = os.environ.get("WINDOW_ONLY") == "1"
TAG = f"method3rich{'win' if WINDOW_ONLY else ''}_{variant}_h{H}"
SEED, K, N_AUG, MAX_EPOCHS = 20261205, 5, 3, 40
T_LAST = 75 + WINDOW_START
if WINDOW_ONLY:
    MAX_EPOCHS = round(MAX_EPOCHS * (T_LAST - WINDOW_START + 1) / (DEADLINE_STEP - WINDOW_START + 1))
    T_LAST = DEADLINE_STEP
OUT = ROOT / "runs/models"
SAVE = pathlib.Path(os.environ.get("SAVE_DIR", OUT))
SEED += int(os.environ.get("SEED_OFFSET", 0))        # seed check: new weights, batches and noise draws, same folds
torch.set_num_threads(2)

df = pd.read_csv(ROOT / "runs/05_main/index.csv", keep_default_na=False)
tr = df[(df.split == "train") & (df.label != "unstable")].reset_index(drop=True)
ids = list(tr.attempt_id)
fold_of = json.load(open(OUT / "method2_meta.json"))["fold"]
fold = np.array([fold_of[a] for a in ids])

recs = {a: store.load_attempt("05_main", a) for a in ids}
eval_rng = np.random.default_rng(0)
eval_obs = [observe(recs[a], NoiseModel(), eval_rng) for a in ids]
aug_rng = np.random.default_rng(SEED)
aug_obs = [[observe(recs[a], NoiseModel(), aug_rng) for _ in range(N_AUG)] for a in ids]
origins = np.arange(WINDOW_START, T_LAST + 1)
offsets = origins[:, None] + np.arange(H + 1)[None, :]


def arrays(obs_list, mean, std, tmean, tstd):
    X = np.stack([model_inputs(o, H, mean, std)[origins] for o in obs_list])
    Y = np.stack([(rich_state(o)[offsets] - tmean) / tstd for o in obs_list])
    return (torch.from_numpy(X.reshape(-1, X.shape[-1])),
            torch.from_numpy(Y.reshape(-1, H + 1, C).astype(np.float32)))


def train_fold(k, epochs):
    """Detector (untrained shell), held-out loss after each epoch, and the weights after each epoch."""
    tr_obs = [o for i in np.flatnonzero(fold != k) for o in aug_obs[i]]
    F = np.stack([step_features(o)[WINDOW_START: WINDOW_START + 21] for o in tr_obs])
    mean, std = fit_scaling(F.reshape(-1, F.shape[-1]))
    R = np.stack([rich_state(o)[origins] for o in tr_obs]).reshape(-1, C)
    tmean, tstd = R.mean(0).astype(np.float32), R.std(0).astype(np.float32)
    xt, yt = arrays(tr_obs, mean, std, tmean, tstd)
    xv, yv = arrays([eval_obs[i] for i in np.flatnonzero(fold == k)], mean, std, tmean, tstd)
    torch.manual_seed(SEED + k)
    net = RichForecastMLP(H, M)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    g = torch.Generator().manual_seed(SEED + k)
    curve, states = [], []
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(len(xt), generator=g).split(512):
            loss = loss_fn(net(xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            curve.append(loss_fn(net(xv), yv).item())
        states.append(copy.deepcopy(net.state_dict()))
    return RichWorldModel(H, M, [net], mean, std, tmean, tstd), curve, states


t0 = time.time()
runs = [train_fold(k, MAX_EPOCHS) for k in range(K)]
mc = np.mean([r[1] for r in runs], 0)
assert np.isfinite(mc).all(), mc
best = int(np.argmin(mc)) + 1
print(f"{TAG}: held-out loss {mc[0]:.3f} -> {mc[best - 1]:.3f} (best, epoch {best}) -> {mc[-1]:.3f}", flush=True)
oof = {}
for k in range(K):
    det, _, states = runs[k]
    det.nets[0].load_state_dict(states[best - 1])
    det.save(SAVE / f"{TAG}_fold{k}.pt")
    for i in np.flatnonzero(fold == k):
        oof[ids[i]] = det.score_all(eval_obs[i])
np.savez(SAVE / f"{TAG}_oof.npz", **oof)
print(f"{TAG}: done in {time.time() - t0:.0f} s, epochs {best}", flush=True)
