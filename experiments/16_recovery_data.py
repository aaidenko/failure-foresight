"""Decision 16: data for choosing a recovery. New draws, same hidden-factor ranges as the main dataset.

  python experiments/16_recovery_data.py train   # 20,000 attempts (the first 6,000 were used alone at first), ONE random option each (what a real robot could log)
  python experiments/16_recovery_data.py dev     # 500 attempts, all 4 options replayed from the same state, decided at 300 ms

train: half the attempts decide at the 300 ms deadline (step 90), half at a random earlier step from the start of closing.
  python experiments/16_recovery_data.py dev2    # 1,000 more like dev, unseen when the 20,000-attempt test was designed

dev and dev2 are for development only. A sealed test set comes later, once the methods are frozen.
Runs 5 processes; finished chunks are kept, so it can be stopped and restarted.
"""
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspwarn.evaluate import DEADLINE_STEP, WINDOW_START  # noqa: E402
from graspwarn.randomize import RANGES, sample_params  # noqa: E402
from graspwarn.recovery import OPTIONS  # noqa: E402

# train grew from 6,000 to 20,000 on 2026-12-31. Draws are sequential, so the first 6,000 are unchanged.
SETS = {"train": dict(n=20_000, master=20261229, env=200_000), "dev": dict(n=500, master=20261230, env=300_000),
        "dev2": dict(n=1000, master=20270101, env=400_000)}
OUT = ROOT / "runs/16_recovery"
CHUNK = 50


def jobs(name):
    """Every attempt's hidden draw, option(s) and decision step, fixed up front (independent of chunking)."""
    s = SETS[name]
    rng, choice = np.random.default_rng(s["master"]), np.random.default_rng([s["master"], 1])
    out = []
    for i in range(s["n"]):
        p = sample_params(rng, seed=s["env"] + i)
        err = tuple(rng.normal(0, RANGES["perception_sigma"], 2))
        if name == "train":
            late, early = choice.random() < 0.5, int(choice.integers(WINDOW_START, DEADLINE_STEP))
            out.append((i, p, err, [OPTIONS[choice.integers(4)]], DEADLINE_STEP if late else early))
        else:
            out.append((i, p, err, list(OPTIONS), DEADLINE_STEP))
    return out


def work(arg):
    path, chunk = arg
    from graspwarn.recovery import run_recovery, save_batch
    from graspwarn.sim import make_env
    global ENV
    if "ENV" not in globals():
        ENV = make_env()
    recs, ids = [], []
    for i, p, err, options, d in chunk:
        for o in options:
            recs.append(run_recovery(ENV, p, o, d, err)); ids.append(i)
    tmp = path.with_name("tmp_" + path.name)
    save_batch(tmp, recs, ids)
    tmp.rename(path)
    return len(recs)


if __name__ == "__main__":
    name = sys.argv[1]
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    J = jobs(name)
    size = CHUNK if name == "train" else CHUNK // 5
    todo = [(d / f"{i:05d}.npz", J[i:i + size]) for i in range(0, len(J), size)]
    todo = [t for t in todo if not t[0].exists()]
    t0, n = time.time(), 0
    with mp.get_context("spawn").Pool(5) as pool:
        for k, m in enumerate(pool.imap_unordered(work, todo), 1):
            n += m
            if k % 10 == 0 or k == len(todo):
                print(f"{k}/{len(todo)} chunks, {n} runs, {time.time() - t0:.0f} s", flush=True)
