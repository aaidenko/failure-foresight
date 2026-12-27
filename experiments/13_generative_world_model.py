"""Decision 13: train the generative world model at one horizon and seed, TRAINING split only (5-fold CV).

Same inputs, folds and noise draws as decision 14's window-only runs. Saves fold models, out-of-fold scores
(both score modes) and out-of-fold per-future drops to runs/models*/method6_h<H>_*.

  python experiments/13_generative_world_model.py 5 0      # H = 5 steps (250 ms), seed offset 0 (also 7, 11)
"""
import copy
import json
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
from graspwarn.methods.generative_world_model import C, FlowNet, GenerativeWorldModel, flow_loss  # noqa: E402
from graspwarn.methods.predictor import fit_scaling  # noqa: E402
from graspwarn.methods.world_model import model_inputs  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402

H, OFFSET = int(sys.argv[1]), int(sys.argv[2])
SEED, K, N_AUG, EPOCHS = 20261205 + OFFSET, 5, 3, 145
MODELS = ROOT / "runs/models"
OUT = ROOT / (f"runs/models_seed{OFFSET}" if OFFSET else "runs/models")
OUT.mkdir(parents=True, exist_ok=True)
TAG = f"method6_h{H}"
torch.set_num_threads(2)

df = pd.read_csv(ROOT / "runs/05_main/index.csv", keep_default_na=False)
tr = df[(df.split == "train") & (df.label != "unstable")].reset_index(drop=True)
ids = list(tr.attempt_id)
fold = np.array([json.load(open(MODELS / "method2_meta.json"))["fold"][a] for a in ids])
recs = {a: store.load_attempt("05_main", a) for a in ids}
eval_rng, aug_rng = np.random.default_rng(0), np.random.default_rng(SEED)
eval_obs = [observe(recs[a], NoiseModel(), eval_rng) for a in ids]
aug_obs = [[observe(recs[a], NoiseModel(), aug_rng) for _ in range(N_AUG)] for a in ids]
now = np.arange(WINDOW_START, DEADLINE_STEP + 1)
ahead = now[:, None] + np.arange(H + 1)[None, :]


def train_fold(k):
    obs = [o for i in np.flatnonzero(fold != k) for o in aug_obs[i]]
    F = np.stack([step_features(o)[now] for o in obs])
    mean, std = fit_scaling(F.reshape(-1, F.shape[-1]))
    raw = np.stack([rich_state(o)[ahead] for o in obs]).reshape(-1, H + 1, C)
    tmean, tstd = raw.mean(0), raw.std(0)

    def xy(os):
        X = np.concatenate([model_inputs(o, H, mean, std)[now] for o in os])
        Y = np.concatenate([(rich_state(o)[ahead] - tmean) / tstd for o in os])
        return torch.from_numpy(X), torch.from_numpy(Y.astype(np.float32))

    xt, yt = xy(obs)
    xv, yv = xy([eval_obs[i] for i in np.flatnonzero(fold == k)])
    gv = torch.Generator().manual_seed(1)
    xv, yv = xv.repeat(4, 1), yv.repeat(4, 1, 1)                  # 4 fixed noise draws per held-out row
    ev, sv = torch.randn(yv.shape, generator=gv), torch.rand(len(yv), 1, generator=gv)
    torch.manual_seed(SEED + k)
    net = FlowNet(H)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    curve, states = [], []
    for _ in range(EPOCHS):
        for b in torch.randperm(len(xt)).split(512):
            loss = flow_loss(net, xt[b], yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            curve.append(flow_loss(net, xv, yv, ev, sv).item())
        states.append(copy.deepcopy(net.state_dict()))
    return GenerativeWorldModel(H, net, mean, std, tmean, tstd), curve, states


t0 = time.time()
runs = [train_fold(k) for k in range(K)]
mc = np.mean([r[1] for r in runs], 0)
assert np.isfinite(mc).all()
best = int(np.argmin(mc)) + 1
oof, drops = {"drop": {}, "share": {}}, {}
for k, (det, _, states) in enumerate(runs):
    det.net.load_state_dict(states[best - 1])
    det.save(OUT / f"{TAG}_fold{k}.pt")
    for i in np.flatnonzero(fold == k):
        d = det.drops(model_inputs(eval_obs[i], H, det.mean, det.std)[now])
        drops[ids[i]] = d.astype(np.float32)
        for det.mode in oof:
            s = np.zeros(len(eval_obs[i]["t"]))
            s[now] = det.score_from_drops(d)
            oof[det.mode][ids[i]] = s
for m in oof:
    assert all(np.isfinite(s).all() for s in oof[m].values())
    np.savez(OUT / f"{TAG}_{m}_oof.npz", **oof[m])
np.savez(OUT / f"{TAG}_futures_oof.npz", **drops)
print(f"{TAG} seed+{OFFSET}: held-out loss {mc[0]:.3f} -> {mc[best - 1]:.3f} (best, epoch {best}) -> {mc[-1]:.3f}, "
      f"{time.time() - t0:.0f} s", flush=True)
