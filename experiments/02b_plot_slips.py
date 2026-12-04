"""Plot how slips from the 02_slip_search sweep unfold, and when the follow-checker fires.

  python experiments/02_slip_search.py   # first
  python experiments/02b_plot_slips.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graspwarn import store  # noqa: E402
from graspwarn.checkers import follow_checker  # noqa: E402
from graspwarn.observe import NoiseModel, observe  # noqa: E402
from graspwarn.sim import CONTROL_HZ, LIFT_START  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SLIP, OK = "#6250d6", "#2a78d6"


def main():
    df = pd.read_csv(store.RUNS / "02_slip_search" / "index.csv")
    slips = df[df.label_v0 == "slip"]
    succ = df[df.label_v0 == "success"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    rng = np.random.default_rng(0)
    rows = []
    for ax, group, color in ((ax1, succ, OK), (ax2, slips, SLIP)):
        for _, r in group.iterrows():
            rec = store.load_attempt("02_slip_search", r.attempt_id)
            t = (np.arange(len(rec["t"])) - LIFT_START) / CONTROL_HZ
            rel = rec["tcp"][:, 2] - rec["cube"][:, 2]
            drop = (rel - rel[LIFT_START]) * 100       # how far the cube has slid down in the grip (cm)
            ax.plot(t, drop, color=color, lw=1.5, alpha=0.8)
            alarm, _ = follow_checker(observe(rec, NoiseModel(), rng))
            if alarm is not None:
                ax.plot(t[alarm], drop[alarm], "o", color=INK, ms=5, zorder=5)
            if r.label_v0 == "slip":
                rows.append((r.attempt_id, r.p_cube_mass, r.p_friction, r.p_close_cmd, r.p_lift_speed,
                             r.slip_onset_ms_after_lift,
                             None if alarm is None else (alarm - LIFT_START) * 1000 // CONTROL_HZ))
    for ax, title in ((ax1, f"successes (n={len(succ)})"), (ax2, f"slips (n={len(slips)})")):
        ax.axvline(0, color=GRID, lw=1)
        ax.axhline(1.5, color=INK2, lw=1, ls=":")
        ax.set_xlim(-0.3, t[-1])
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("time since lift onset (s)")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    ax1.set_ylabel("cube slid down in grip (cm, exact)")
    ax2.plot([], [], "o", color=INK, ms=5, label="checker alarm (noisy obs)")
    ax2.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Slips creep: the cube slides gradually before it falls", x=0.02, ha="left",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/02_slips.png", dpi=150)
    print(pd.DataFrame(rows, columns=["id", "mass", "friction", "close", "lift_speed",
                                      "drift_onset_ms", "checker_alarm_ms"]).to_string(index=False))
    print("wrote figures/02_slips.png")


if __name__ == "__main__":
    main()
