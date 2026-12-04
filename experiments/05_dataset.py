"""Main dataset: 1,000 attempts, same nominal plan, randomized hidden factors, 70/30 split BY ATTEMPT.

The split is fixed by a random permutation of attempt ids BEFORE anything is simulated, so it
cannot depend on outcomes. Every timestep of an attempt lives in the same split (no leakage).
Fresh seed: none of these draws overlap the pilot or tuning batches.

  python experiments/05_dataset.py          # ~11 min on an M1 laptop
  python experiments/05_dataset.py 50       # quick smoke test (writes runs/05_main_smoke)
"""
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from importlib import import_module  # noqa: E402

from graspwarn.randomize import NOMINAL, RANGES, sample_params  # noqa: E402
from graspwarn.sim import make_env, run_attempt  # noqa: E402
from graspwarn.store import save_attempt  # noqa: E402

flat_factors = import_module("03_pilot").flat_factors
MASTER_SEED = 20261205
TRAIN_FRACTION = 0.7


def main(n: int):
    experiment = "05_main" if n == 1000 else "05_main_smoke"
    split_rng = np.random.default_rng(MASTER_SEED + 1)
    order = split_rng.permutation(n)
    split = np.where(np.isin(np.arange(n), order[: int(TRAIN_FRACTION * n)]), "train", "test")

    rng = np.random.default_rng(MASTER_SEED)
    env = make_env()
    t0 = time.time()
    for i in range(n):
        p = sample_params(rng, seed=i)
        rec = run_attempt(env, p)
        save_attempt(experiment, f"m{i:04d}", rec, {**flat_factors(p), "split": split[i]})
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{n} attempts, {time.time() - t0:.0f} s", flush=True)
    print(f"done: runs/{experiment}/  nominal={NOMINAL}  ranges={RANGES}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
