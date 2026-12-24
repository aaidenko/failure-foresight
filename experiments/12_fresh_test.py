"""Fresh, sealed test set (decision 12, 2026-12-24).

1,000 new attempts, drawn exactly like the main dataset (same simulator code, same hidden-factor
ranges, same nominal plan) but from new seeds, so none overlap the pilot, tuning or main draws.
Every attempt is held out: there is no training part.

The set is SEALED as soon as it exists:
- graspwarn.store refuses to load it (or list it in the dashboard) unless GRASPWARN_UNSEAL=12_fresh_test.
- This script prints progress only: no outcome counts, no summaries. Nobody looks inside.
- A fingerprint (SHA-256 over every file) and the hashes of the simulator code are written to
  results/12_fresh_test_seal.json and committed, so the final run can prove it used the untouched set.

It is opened ONCE, after every method it will compare (decisions 13-15 plus the 7 methods frozen
in decision 11) is frozen and committed. Generated now, so later code changes can't shift it away
from the conditions the training data was made under.

  python experiments/12_fresh_test.py           # ~11 min on an M1 laptop; refuses to overwrite
  python experiments/12_fresh_test.py verify    # recompute the fingerprint, compare with the seal
"""
import datetime
import hashlib
import json
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from importlib import import_module  # noqa: E402

from graspwarn.randomize import sample_params  # noqa: E402
from graspwarn.sim import make_env, run_attempt  # noqa: E402
from graspwarn.store import RUNS, save_attempt  # noqa: E402

flat_factors = import_module("03_pilot").flat_factors
EXPERIMENT = "12_fresh_test"
N_ATTEMPTS = 1000
MASTER_SEED = 20261224          # new: main used 20261205, pilot 20261203
ENV_SEED_OFFSET = 100_000       # env.reset seeds 100000..100999 (earlier sets used 0..999)
SEAL = ROOT / "results" / f"{EXPERIMENT}_seal.json"
# The code that decides what an attempt looks like. Must match what made runs/05_main.
GENERATION_CODE = ["graspwarn/sim.py", "graspwarn/randomize.py", "graspwarn/labels.py",
                   "experiments/03_pilot.py"]


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(d: pathlib.Path) -> tuple[str, int]:
    """SHA-256 over (name, file hash) of every file, in name order. Reads raw bytes only."""
    files = sorted(p for p in d.iterdir() if p.is_file())
    h = hashlib.sha256()
    for p in files:
        h.update(f"{p.name}:{sha256(p)}\n".encode())
    return h.hexdigest(), len(files)


def generate():
    d = RUNS / EXPERIMENT
    if d.exists() or SEAL.exists():
        sys.exit(f"{d} or {SEAL} already exists: a sealed set is never regenerated or overwritten.")
    rng = np.random.default_rng(MASTER_SEED)
    env = make_env()
    t0 = time.time()
    for i in range(N_ATTEMPTS):
        p = sample_params(rng, seed=ENV_SEED_OFFSET + i)
        rec = run_attempt(env, p)
        save_attempt(EXPERIMENT, f"f{i:04d}", rec, {**flat_factors(p), "split": "fresh_test"})
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{N_ATTEMPTS} attempts, {time.time() - t0:.0f} s", flush=True)

    fp, n_files = fingerprint(d)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    SEAL.parent.mkdir(exist_ok=True)
    SEAL.write_text(json.dumps({
        "experiment": EXPERIMENT, "decision": 12, "n_attempts": N_ATTEMPTS,
        "master_seed": MASTER_SEED, "env_seed_offset": ENV_SEED_OFFSET,
        "generated": datetime.date.today().isoformat(), "git_commit": commit,
        "generation_code_sha256": {f: sha256(ROOT / f) for f in GENERATION_CODE},
        "n_files": n_files, "fingerprint_sha256": fp,
        "opened": False,
    }, indent=2) + "\n")
    print(f"sealed: {n_files} files, fingerprint {fp[:16]}..., written to {SEAL.relative_to(ROOT)}")


def verify():
    seal = json.loads(SEAL.read_text())
    fp, n_files = fingerprint(RUNS / EXPERIMENT)
    ok = fp == seal["fingerprint_sha256"] and n_files == seal["n_files"]
    print(f"fingerprint {'matches' if ok else 'DOES NOT MATCH'} the seal ({n_files} files)")
    for f, h in seal["generation_code_sha256"].items():
        print(f"  {f}: {'unchanged' if sha256(ROOT / f) == h else 'CHANGED since generation'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    verify() if sys.argv[1:] == ["verify"] else generate()
