"""Re-apply graspwarn.labels.label_outcome to stored attempts (no re-simulation needed).

  python -m graspwarn.relabel 03_pilot
Prints a confusion table of your labels vs. label_outcome_v0.
"""
import csv
import sys

import numpy as np
import pandas as pd

from . import store
from .labels import try_label


def main(experiment: str):
    d = store.RUNS / experiment
    df = pd.read_csv(d / "index.csv", keep_default_na=False)
    new = []
    for aid in df["attempt_id"]:
        rec = store.load_attempt(experiment, str(aid))
        lab = try_label(rec)
        z = dict(np.load(d / f"{aid}.npz"))
        z["label"] = lab
        np.savez_compressed(d / f"{aid}.npz", **z)
        new.append(lab)
    df["label"] = new
    df.to_csv(d / "index.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    if all(new):
        print(pd.crosstab(df["label"], df["label_v0"], margins=True))
    else:
        print("label_outcome not implemented yet; labels left empty.")


if __name__ == "__main__":
    main(sys.argv[1])
