"""Decision 15: train the latent world model at one horizon and seed, TRAINING split only (5-fold CV).

Same folds, noise draws (for seed offset 0) and evaluation draw as the other learned methods. Trains on
the 21 decision-window steps. Saves fold models, out-of-fold scores for all three score modes, and
collapse checks to runs/models*/method5_h<H>_*.

  python experiments/15_latent_world_model.py 5 0      # H = 5 steps (250 ms), seed offset 0 (also 7, 11)

FEW=<labels>:<pick> (decision 18, 'failures are rare'): train without the unlabelled failures of
18_few_labels.py; saves to runs/fewlabels/removed_latent/<labels>_p<pick>_s<seed>/.
"""
import json
import os
import pathlib
import sys
import time
from importlib import import_module

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspwarn import store  # noqa: E402
from graspwarn.evaluate import DEADLINE_STEP, WINDOW_START  # noqa: E402
from graspwarn.methods.features import FEATURE_NAMES, step_features  # noqa: E402
from graspwarn.methods.latent_world_model import (MODES, D, Healthy, LatentNet, LatentWorldModel,  # noqa: E402
                                                  model_inputs, residual, variation_penalty)
from graspwarn.methods.predictor import fit_scaling, normalize  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402

H, OFFSET = int(sys.argv[1]), int(sys.argv[2])
SEED, K, N_AUG, EPOCHS = 20261205 + OFFSET, 5, 3, 100
STEPS_PER_BATCH, ATTEMPTS_PER_STEP = 4, 128
W_MATCH, W_VARY, W_DUP = 25.0, 25.0, 1.0
MODELS = ROOT / "runs/models"
OUT = ROOT / (f"runs/models_seed{OFFSET}" if OFFSET else "runs/models")
FEW = os.environ.get("FEW")
if FEW:
    sys.path.insert(0, str(ROOT / "experiments"))
    few = import_module("18_few_labels")
    n_few, pick = FEW.split(":")
    n_few, pick = n_few if n_few == "all" else int(n_few), int(pick)
    OUT = few.OUT / f"removed_latent/{n_few}_p{pick}_s{OFFSET}"
OUT.mkdir(parents=True, exist_ok=True)
TAG = f"method5_h{H}"
CUBE_Z = FEATURE_NAMES.index("cube_rel_z")
torch.set_num_threads(2)

df = pd.read_csv(ROOT / "runs/05_main/index.csv", keep_default_na=False)
tr = df[(df.split == "train") & (df.label != "unstable")].reset_index(drop=True)
ids = list(tr.attempt_id)
is_success = (tr.label == "success").to_numpy()        # used only to fit the healthy range
fold = np.array([json.load(open(MODELS / "method2_meta.json"))["fold"][a] for a in ids])
recs = {a: store.load_attempt("05_main", a) for a in ids}
eval_rng, aug_rng = np.random.default_rng(0), np.random.default_rng(SEED)
eval_obs = [observe(recs[a], NoiseModel(), eval_rng) for a in ids]
aug_obs = [[observe(recs[a], NoiseModel(), aug_rng) for _ in range(N_AUG)] for a in ids]
now = np.arange(WINDOW_START, DEADLINE_STEP + 1)


def tensors(obs_list, mean, std):
    """sensed now, known, sensed at t+H, normalized cube height now and at t+H; each (steps, attempts, ...)."""
    out = []
    for o in obs_list:
        a, b = model_inputs(o, H, mean, std)
        cz = normalize(step_features(o), mean, std)[:, CUBE_Z]
        out.append((a[now], b[now], a[now + H], cz[now], cz[now + H]))
    return [torch.from_numpy(np.stack(q, 1)) for q in zip(*out)]


def train_fold(k):
    use = fold != k
    if FEW:
        labels = tr.label.to_numpy()
        use = use & few.available(labels, few.labelled(labels, fold, k, n_few, pick))
        print(f"fold {k}: {(use & is_success).sum()} successes, {(use & ~is_success).sum()} failures", flush=True)
    idx = np.flatnonzero(use)
    obs = [o for i in idx for o in aug_obs[i]]
    succ = np.repeat(is_success[idx], N_AUG)
    F = np.stack([step_features(o)[now] for o in obs])
    mean, std = fit_scaling(F.reshape(-1, F.shape[-1]))
    v = np.array([o["plan"]["lift_speed"] for o in obs])
    vt = torch.from_numpy(v.astype(np.float32))
    A, B, A2, cz, cz2 = tensors(obs, mean, std)
    torch.manual_seed(SEED + k)
    net = LatentNet(H)
    opt = torch.optim.AdamW([*net.enc.parameters(), *net.pred.parameters()], lr=2e-3, weight_decay=1e-3)
    g = torch.Generator().manual_seed(SEED + k)
    n_batches = A.shape[0] * A.shape[1] // (STEPS_PER_BATCH * ATTEMPTS_PER_STEP)
    for _ in range(EPOCHS * n_batches):
        s = torch.randint(A.shape[0], (STEPS_PER_BATCH, 1), generator=g)
        a = torch.randint(A.shape[1], (STEPS_PER_BATCH, ATTEMPTS_PER_STEP), generator=g)
        z, p = net(A[s, a], B[s, a])
        with torch.no_grad():
            target = net.slow(A2[s, a])
        vary, dup = variation_penalty(residual(z, vt[a]))
        loss = W_MATCH * ((p - target) ** 2).mean() + W_VARY * vary + W_DUP * dup
        opt.zero_grad(); loss.backward(); opt.step()
        net.update_slow()
    # diagnostic readout: summary -> cube height, trained afterwards on frozen summaries
    with torch.no_grad():
        Z = torch.cat([net.enc(A).flatten(0, 1), net.enc(A2).flatten(0, 1)])
    y = torch.cat([cz.flatten(), cz2.flatten()])
    ropt = torch.optim.AdamW(net.readout.parameters(), lr=2e-3)
    for _ in range(1500):
        b = torch.randint(len(Z), (1024,), generator=g)
        l = ((net.readout(Z[b])[:, 0] - y[b]) ** 2).mean()
        ropt.zero_grad(); l.backward(); ropt.step()
    with torch.no_grad():
        z, p = net(A, B)
    healthy = {m: Healthy.fit(q.numpy().transpose(1, 0, 2)[succ], v[succ]) for m, q in (("forecast", p), ("now", z))}
    det = LatentWorldModel(H, net, mean, std, healthy)

    # held-out checks: collapse, and is the forecast better than "the summary stays as it is"?
    va = [eval_obs[i] for i in np.flatnonzero(fold == k)]
    A, B, A2, cz, cz2 = tensors(va, mean, std)
    vv = torch.tensor([o["plan"]["lift_speed"] for o in va]).float().expand(A.shape[0], -1)
    with torch.no_grad():
        z, p = net(A, B)
        target = net.slow(A2)
        r = residual(z, vv).flatten(0, 1)
        ev = torch.linalg.eigvalsh(torch.cov(r.T)).clamp(min=0)
        chk = {"min_std": r.std(0).min().item(), "effective_dims": (ev.sum() ** 2 / (ev ** 2).sum()).item(),
               "forecast_r2": (1 - ((p - target) ** 2).mean() / target.flatten(0, 1).var(0).mean()).item(),
               "stay_put_r2": (1 - ((net.slow(A) - target) ** 2).mean() / target.flatten(0, 1).var(0).mean()).item(),
               "readout_r2": (1 - ((net.readout(net.enc(A2))[..., 0] - cz2) ** 2).mean() / cz2.var()).item()}
    return det, chk


t0 = time.time()
oof, checks = {m: {} for m in MODES}, []
for k in range(K):
    det, chk = train_fold(k)
    checks.append(chk)
    det.save(OUT / f"{TAG}_fold{k}.pt")
    for m in MODES:
        det.mode = m
        for i in np.flatnonzero(fold == k):
            oof[m][ids[i]] = det.score_all(eval_obs[i])
for m in MODES:
    assert all(np.isfinite(s).all() for s in oof[m].values())
    np.savez(OUT / f"{TAG}_{m}_oof.npz", **oof[m])
mean_chk = {c: float(np.mean([q[c] for q in checks])) for c in checks[0]}
json.dump(mean_chk, open(OUT / f"{TAG}_checks.json", "w"))
print(f"{TAG} seed+{OFFSET}: {time.time() - t0:.0f} s  " + "  ".join(f"{a} {b:.2f}" for a, b in mean_chk.items()), flush=True)
