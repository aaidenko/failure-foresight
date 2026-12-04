"""Milestone 1: one successful lift, one outright miss, and when a simple checker can tell.

Run:  python experiments/01_first_lift.py
Out:  data/01_first_lift.npz   (raw recordings, git-ignored)
      figures/01_first_lift.png
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graspwarn.sim import (AttemptParams, CONTROL_HZ, LIFT_START, PHASES,  # noqa: E402
                           PHASE_START, make_env, run_attempt)
from graspwarn.observe import NoiseModel, observe  # noqa: E402
from graspwarn.checkers import follow_checker  # noqa: E402
from graspwarn.store import save_attempt  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"success": "#2a78d6", "miss": "#eb6834"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
THRESH, PERSIST = 0.015, 2


def main():
    env = make_env()
    attempts = {
        "success": AttemptParams(seed=0, grasp_offset=(0.0, 0.0)),
        "miss": AttemptParams(seed=1, grasp_offset=(0.06, 0.0)),  # aim 6 cm past the cube
    }
    rng = np.random.default_rng(0)
    noise = NoiseModel()
    recs, obss, alarms = {}, {}, {}
    for name, p in attempts.items():
        r = run_attempt(env, p)
        assert r["label_v0"] == name, f"expected {name}, v0 labelled {r['label_v0']}"
        o = observe(r, noise, rng)
        recs[name], obss[name] = r, o
        alarms[name] = {
            "exact": follow_checker(observe(r, NoiseModel(0, 0, 0), np.random.default_rng()), THRESH, PERSIST)[0],  # noiseless
            "noisy": follow_checker(o, THRESH, PERSIST)[0],   # checker on noisy observations
        }
        save_attempt("01_first_lift", name, r, {"checker_alarm_step": alarms[name]["noisy"]})

    (ROOT / "data").mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "data/01_first_lift.npz",
                        **{f"{n}_{k}": v for n, r in recs.items() for k, v in r.items()
                           if isinstance(v, np.ndarray)})

    # ---- report ----
    for name in attempts:
        for kind, a in alarms[name].items():
            msg = "no alarm" if a is None else (
                f"alarm at step {a} = {(a - LIFT_START) / CONTROL_HZ * 1000:.0f} ms after lift onset")
            print(f"{name:8s} checker[{kind}]: {msg}")
    f = recs["miss"]["fingers"].sum(1)
    print(f"finger gap at end of close phase: success {recs['success']['fingers'].sum(1)[LIFT_START-1]*100:.1f} cm,"
          f" miss {f[LIFT_START-1]*100:.1f} cm")

    # ---- plot ----
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})
    t = recs["success"]["t"]
    for ax in (ax1, ax2):
        for name, n in PHASES:
            s = PHASE_START[name] / CONTROL_HZ
            ax.axvline(s, color=GRID, lw=1, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    for name, n in PHASES:
        ax1.text((PHASE_START[name] + n / 2) / CONTROL_HZ, 0.205, name, ha="center",
                 color=INK2, fontsize=9)

    for name in attempts:
        c, r, o = COLORS[name], recs[name], obss[name]
        ax1.plot(t, r["tcp"][:, 2] * 100, color=c, lw=2, label=f"{name}: gripper")
        ax1.plot(t, r["cube"][:, 2] * 100, color=c, lw=2, ls="--", label=f"{name}: cube (exact)")
        ax1.scatter(t, o["tracked_cube"][:, 2] * 100, color=c, s=6, alpha=0.35, lw=0,
                    label=f"{name}: cube (noisy obs)")
        _, lag = follow_checker(o, THRESH, PERSIST)
        ax2.plot(t, lag * 100, color=c, lw=2, label=name)

    ax2.axhline(THRESH * 100, color=INK2, lw=1, ls=":")
    ax2.text(t[-1], THRESH * 100 + 0.3, f"threshold {THRESH*100:.1f} cm", ha="right",
             color=INK2, fontsize=9)
    a = alarms["miss"]["noisy"]
    if a is not None:
        ta = t[a]
        for ax in (ax1, ax2):
            ax.axvline(ta, color=INK, lw=1.2)
        ax2.annotate(f"checker alarm: {(a - LIFT_START) * 1000 // CONTROL_HZ} ms after lift onset",
                     xy=(ta, THRESH * 100), xytext=(ta + 0.25, 8), color=INK, fontsize=9,
                     arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))

    ax1.set_ylabel("height above table (cm)")
    ax1.set_ylim(-1, 22)
    ax1.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    ax2.set_ylabel("gripper rise − cube rise (cm)")
    ax2.set_xlabel("time (s)")
    ax2.legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle("A clean lift vs. an outright miss: when can a 'does the cube follow?' checker tell?",
                 color=INK, fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures/01_first_lift.png", dpi=150)
    print("wrote figures/01_first_lift.png")


if __name__ == "__main__":
    main()
