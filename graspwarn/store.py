"""One on-disk format for every attempt, so experiments and the dashboard share data.

runs/<experiment>/<attempt_id>.npz   per-step arrays + params + label
runs/<experiment>/index.csv          one row per attempt (params, label, summary numbers)
runs/<experiment>/videos/<id>.mp4    optional replay

runs/ is git-ignored: it is regenerable from the experiment scripts.
"""
from __future__ import annotations

import csv
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
ARRAY_KEYS = ("t", "tcp", "cube", "cube_q", "fingers", "action", "is_grasped", "est_cube_xy", "aim")


def _summary(rec: dict) -> dict:
    from .sim import LIFT_START
    rise = rec["cube"][:, 2] - rec["cube"][0, 2]
    return {
        "max_cube_rise_cm": round(float(rise.max() * 100), 2),
        "final_cube_rise_cm": round(float(rise[-1] * 100), 2),
        "finger_gap_at_lift_cm": round(float(rec["fingers"][LIFT_START].sum() * 100), 2),
    }


def save_attempt(experiment: str, attempt_id: str, rec: dict, extra: dict | None = None) -> pathlib.Path:
    d = RUNS / experiment
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{attempt_id}.npz"
    np.savez_compressed(path, **{k: rec[k] for k in ARRAY_KEYS},
                        params=json.dumps(rec["params"]), label=rec["label"],
                        label_v0=rec.get("label_v0", rec["label"]))
    row = {"attempt_id": attempt_id, "label": rec["label"],
           "label_v0": rec.get("label_v0", rec["label"]), **_summary(rec),
           **{f"p_{k}": (json.dumps(v) if isinstance(v, (list, tuple)) else v)
              for k, v in rec["params"].items()},
           **(extra or {})}
    _upsert_index(d / "index.csv", row)
    return path


def _upsert_index(path: pathlib.Path, row: dict):
    rows = []
    if path.exists():
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if r["attempt_id"] != row["attempt_id"]]
    rows.append({k: str(v) for k, v in row.items()})
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_attempt(experiment: str, attempt_id: str) -> dict:
    z = np.load(RUNS / experiment / f"{attempt_id}.npz")
    rec = {k: z[k] for k in ARRAY_KEYS}
    rec["params"] = json.loads(str(z["params"]))
    rec["label"] = str(z["label"])
    rec["label_v0"] = str(z["label_v0"]) if "label_v0" in z else rec["label"]
    return rec


def list_experiments() -> list[str]:
    return sorted(p.name for p in RUNS.glob("*") if (p / "index.csv").exists())


def video_path(experiment: str, attempt_id: str) -> pathlib.Path:
    return RUNS / experiment / "videos" / f"{attempt_id}.mp4"
