"""Decision 16: what the recovery data looks like, and how much a good choice could be worth. Ground truth only, no models.

  python experiments/16b_describe_recovery.py     # writes results/16b_recovery_data.json
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graspwarn.labels import label_outcome  # noqa: E402
from graspwarn.recovery import OPTIONS, cost, load_batch  # noqa: E402


def table(name):
    rows = []
    for f in sorted((ROOT / "runs/16_recovery" / name).glob("[0-9]*.npz")):
        for r in load_batch(f):
            rows.append({"id": r["id"], "option": r["option"], "d": r["d"], "held": r["held"],
                         "label": label_outcome(r) if r["option"] == "continue" else ""})
    return pd.DataFrame(rows)


dev, tr = table("dev"), table("train")
tr = tr[tr.id < 6000].copy()                    # the original training set
assert len(dev) == 2000 and len(tr) == 6000 and tr.id.is_unique and (dev.groupby("id").size() == 4).all()
H = dev.pivot(index="id", columns="option", values="held")[list(OPTIONS)].astype(float)
lab = dev[dev.option == "continue"].set_index("id").label.loc[H.index]
out = {"dev_labels_if_continued": lab.value_counts().to_dict(), "held_by_label": {}, "scores": {}}
print("dev, outcome if the robot carries on:", out["dev_labels_if_continued"])
for g, q in list(H.groupby(lab)) + [("all", H)]:
    out["held_by_label"][g] = q.mean().to_dict()
    print(f"  {g:9s} held: " + "  ".join(f"{o} {q[o].mean():.0%}" for o in OPTIONS))
rng = np.random.default_rng(0)
B = rng.integers(len(H), size=(4000, len(H)))
print("\ncosts (squeeze, re-grasp): score of always doing one thing | perfect choice | room, 95% bootstrap")
for cs, cr in ((0.2, 0.1), (0.1, 0.1), (0.3, 0.1), (0.5, 0.2), (0.1, 0.05), (0, 0)):
    V = H.values - np.array([cost(o, cs, cr) for o in OPTIONS])
    fixed, best = V.mean(0), V.max(1)
    room = best[B].mean(1) - V[B].mean(1).max(1)
    pick = pd.crosstab(lab, pd.Series([OPTIONS[i] for i in V.argmax(1)], index=H.index)).reindex(columns=OPTIONS, fill_value=0)
    out["scores"][f"{cs},{cr}"] = {"fixed": dict(zip(OPTIONS, fixed)), "perfect": best.mean(), "room_95": np.percentile(room, [2.5, 97.5]).tolist(),
                                   "best_option_by_label": pick.to_dict("index")}
    print(f"  {cs}, {cr}: " + " ".join(f"{o} {v:.2f}" for o, v in zip(OPTIONS, fixed)) +
          f" | {best.mean():.2f} | {best.mean() - fixed.max():.2f} ({np.percentile(room, 2.5):.2f}-{np.percentile(room, 97.5):.2f})")
    if (cs, cr) == (0.2, 0.1):
        print(pick.to_string())
tr["when"] = np.where(tr.d == 90, "300 ms", np.where(tr.d >= 85, "50-250 ms", "closing"))
t = tr.pivot_table(index="when", columns="option", values="held", aggfunc=["mean", "size"])
print("\ntrain, held by when the robot switched (different attempts per cell)\n", t.round(2).to_string())
out["train_held_by_time"] = tr.groupby(["when", "option"]).held.mean().unstack().to_dict("index")
(ROOT / "results/16b_recovery_data.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
