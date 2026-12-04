"""Summarize the main dataset: outcome mix per split vs. targets, and split balance.

  python experiments/05b_summarize.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "runs/05_main/index.csv", keep_default_na=False)


def mix(d):
    n_unst = int((d.label == "unstable").sum())
    scorable = d[d.label != "unstable"]
    n_fail = int(scorable.label.isin(["miss", "slip"]).sum())
    n_slip = int((scorable.label == "slip").sum())
    return {"attempts": len(d), "success": int((d.label == "success").sum()),
            "miss": int((d.label == "miss").sum()), "slip": n_slip, "unstable": n_unst,
            "failure_rate": f"{n_fail / len(scorable):.1%}", "slip_share": f"{n_slip / max(n_fail, 1):.0%}"}


print(pd.DataFrame({s: mix(df[df.split == s]) for s in ("train", "test")} | {"all": mix(df)}).to_string())

print("\nSplit balance (medians of hidden factors; should be similar):")
cols = ["h_mass_kg", "h_cube_friction", "h_perr_norm_cm", "h_yaw_deg", "a_lift_speed_mps"]
print(df.groupby("split")[cols].median().round(3).to_string())

# Uncertainty on test-set catch rates is driven by how many test failures there are.
t = df[df.split == "test"]
for lab in ("slip", "miss"):
    k = int((t.label == lab).sum())
    se = np.sqrt(0.5 * 0.5 / max(k, 1))
    print(f"test {lab}{'es' if lab == 'miss' else 's'}: {k} -> a catch rate near 50% has a 95% interval of about +/-{1.96 * se:.0%}")
