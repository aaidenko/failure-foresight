"""Method 1, strong version (decision 4): fit the gap+follow checker on TRAINING data only.

Fits each rule's scale on training successes (equal 2.5% split), sets the 5% threshold on training
successes, and reports training catch rates. The test set is not touched here.

  python experiments/06_strong_checker.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspwarn import store  # noqa: E402
from graspwarn.detectors import FollowCheckerV0, GapFollowChecker, run_detector  # noqa: E402
from graspwarn.evaluate import PRIMARY_FAR, evaluate, threshold_for_far  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402

df = pd.read_csv(ROOT / "runs/05_main/index.csv", keep_default_na=False)
tr = df[(df.split == "train") & (df.label != "unstable")]
rng = np.random.default_rng(0)
obs = {a: observe(store.load_attempt("05_main", a), NoiseModel(), rng) for a in tr.attempt_id}
labels = dict(zip(tr.attempt_id, tr.label))
succ = [a for a in obs if labels[a] == "success"]

strong = GapFollowChecker().fit([obs[a] for a in succ])
print(f"fit scales: gap {strong.gap_scale * 100:.2f} cm, follow {strong.follow_scale * 100:.2f} cm")
for det in (FollowCheckerV0(), strong):
    scores = {a: run_detector(det, o) for a, o in obs.items()}
    thr = threshold_for_far([scores[a] for a in succ], PRIMARY_FAR)
    r = evaluate(scores, labels, thr)
    print(f"{det.name:20s} train FA {r['false_alarm_rate']:.1%} | miss {r['catch_rate_miss']:.0%} "
          f"({r['median_alarm_ms_miss']:+.0f} ms) | slip {r['catch_rate_slip']:.0%} ({r['median_alarm_ms_slip']:+.0f} ms)")
