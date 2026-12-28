"""Recoveries (decision 16): run the nominal grasp, then switch to one of four options.

  continue        carry on with the plan
  squeeze         close hard (command -1, ~28 N per finger instead of ~5 N) and carry on
  regrasp         set the cube down, open, rise, look again, grasp again with the same gentle grip
  regrasp_squeeze the same, but close hard the second time

The robot decides after seeing steps 0..d, so the option acts from step d+1. sim.py is left untouched
(the sealed set's fingerprint covers it); tests check that `continue` reproduces it exactly.
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np

from .observe import ALLOWED_KEYS, STEP_KEYS, NoiseModel, observe
from .labels import HELD_MAX_DIST, HELD_MIN_RISE
from .sim import CONTROL_HZ, CUBE_HALF, EPISODE_STEPS, LIFT_START, PHASE_START, AttemptParams, _apply_physics, _np, sapien

OPTIONS = ("continue", "squeeze", "regrasp", "regrasp_squeeze")
HARD = -1.0
COST_SQUEEZE, COST_REGRASP = 0.2, 0.1          # decision 16b
# Re-grasp phases in steps. Lowering at 6 mm/step undoes the largest possible rise by step 90 (7.2 cm).
LOWER, OPEN, UP, OVER, DOWN, CLOSE = 12, 8, 20, 20, 30, 15
LOWER_RATE = 0.006
AFTER_LIFT = EPISODE_STEPS - LIFT_START        # every lift is watched equally long (7.5 s from its start)
STEPS = ("tcp", "cube", "cube_q", "fingers", "action", "is_grasped")


def cost(option: str, squeeze=COST_SQUEEZE, regrasp=COST_REGRASP) -> float:
    return squeeze * option.endswith("squeeze") + regrasp * option.startswith("regrasp")


def held(rec: dict) -> bool:
    """Ground truth: same 'held at the end' rule as labels.py (creep is not penalised here)."""
    c, g = rec["cube"][-1], rec["tcp"][-1]
    return bool(c[2] - CUBE_HALF >= HELD_MIN_RISE and np.linalg.norm(g - c) <= HELD_MAX_DIST)


def run_recovery(env, p: AttemptParams, option: str, d: int, second_look_error) -> dict:
    """One attempt that switches to `option` after step d. second_look_error (m, xy) is hidden, like p.perception_error."""
    assert option in OPTIONS and PHASE_START["close"] <= d < EPISODE_STEPS
    # A plain reset keeps contact data from the previous run, enough to shift a borderline grasp by millimetres.
    # Rebuilding the scene makes repeats exact, so all options really start from the same state.
    env.reset(seed=p.seed, options={"reconfigure": True})
    u = env.unwrapped
    q = [np.cos(p.cube_yaw / 2), 0, 0, np.sin(p.cube_yaw / 2)]
    u.cube.set_pose(sapien.Pose(p=[p.cube_xy[0], p.cube_xy[1], CUBE_HALF], q=q))
    u.goal_site.set_pose(sapien.Pose(p=[0, 0, -10]))
    _apply_physics(u, p)
    for _ in range(5):
        env.step(np.array([0, 0, 0, 1.0], dtype=np.float32))
    est = _np(u.cube.pose.p)[:2] + np.asarray(p.perception_error)
    aim = est + np.asarray(p.grasp_offset)
    rec = {k: [] for k in STEPS}

    def step(xy, z, grip):
        delta = np.clip((np.r_[xy, z] - _np(u.agent.tcp.pose.p)) / 0.1, -1, 1)
        a = np.r_[delta, grip].astype(np.float32)
        info = env.step(a)[4]
        for k, v in (("tcp", _np(u.agent.tcp.pose.p)), ("cube", _np(u.cube.pose.p)), ("cube_q", _np(u.cube.pose.q)),
                     ("fingers", _np(u.agent.robot.get_qpos())[-2:]), ("action", a), ("is_grasped", bool(_np(info["is_grasped"])[0]))):
            rec[k].append(v)

    def nominal(t, grip):
        rise = min(p.lift_speed * max(0, t - LIFT_START + 1), p.lift_height)
        z = CUBE_HALF + 0.10 if t < PHASE_START["descend"] else CUBE_HALF + rise
        step(aim, z, 1.0 if t < PHASE_START["close"] else grip)
        return rise

    for t in range(d + 1):
        rise = nominal(t, p.close_cmd)
    second = None
    if option.startswith("regrasp"):
        for _ in range(LOWER):
            rise = max(0.0, rise - LOWER_RATE)
            step(aim, CUBE_HALF + rise, p.close_cmd)
        for _ in range(OPEN):
            step(aim, CUBE_HALF, 1.0)
        for _ in range(UP):
            step(aim, CUBE_HALF + 0.10, 1.0)
        second = _np(u.cube.pose.p)[:2] + np.asarray(second_look_error)
        grip = HARD if option == "regrasp_squeeze" else p.close_cmd
        for _ in range(OVER):
            step(second, CUBE_HALF + 0.10, 1.0)
        for _ in range(DOWN):
            step(second, CUBE_HALF, 1.0)
        for _ in range(CLOSE):
            step(second, CUBE_HALF, grip)
        for k in range(AFTER_LIFT):
            step(second, CUBE_HALF + min(p.lift_speed * (k + 1), p.lift_height), grip)
    else:
        for t in range(d + 1, EPISODE_STEPS):
            nominal(t, HARD if option == "squeeze" else p.close_cmd)
    out = {k: np.asarray(v) for k, v in rec.items()}
    out |= {"t": np.arange(len(out["tcp"])) / CONTROL_HZ, "est_cube_xy": est, "aim": aim, "params": asdict(p),
            "option": option, "d": d, "second_aim": np.full(2, np.nan) if second is None else second}
    out["held"] = held(out)
    return out


def decision_view(rec: dict, noise: NoiseModel, rng: np.random.Generator) -> dict:
    """All a model may use to rate the options: sensed steps 0..d. The recording is cut BEFORE noise is added,
    so nothing later can leak in. The candidate option is passed separately."""
    cut = {k: (rec[k][: rec["d"] + 1] if k in STEP_KEYS or k == "cube" else rec[k])
           for k in ("t", "tcp", "fingers", "cube", "action", "est_cube_xy", "aim", "params")}
    v = observe(cut, noise, rng)
    assert set(v) == ALLOWED_KEYS
    return v


# --- storage: many attempts of different lengths in one file, padded with NaN --------------------------------
CONST = ("est_cube_xy", "aim", "second_aim", "d", "option", "held")


def save_batch(path, recs: list[dict], ids: list[int]):
    import json
    n = max(len(r["t"]) for r in recs)
    arr = {}
    for k in STEPS:
        shape = np.asarray(recs[0][k]).shape[1:]
        arr[k] = np.full((len(recs), n, *shape), np.nan, np.float32)
        for i, r in enumerate(recs):
            arr[k][i, : len(r[k])] = r[k]
    np.savez_compressed(path, **arr, **{k: np.array([r[k] for r in recs]) for k in CONST}, id=np.array(ids),
                        length=np.array([len(r["t"]) for r in recs]), params=np.array([json.dumps(r["params"]) for r in recs]))


def load_batch(path) -> list[dict]:
    import json
    z = {k: v for k, v in np.load(path).items()}
    out = []
    for i, n in enumerate(z["length"]):
        r = {k: z[k][i, :n] for k in STEPS} | {k: z[k][i] for k in CONST}
        r |= {"t": np.arange(n) / CONTROL_HZ, "params": json.loads(str(z["params"][i])), "id": int(z["id"][i]),
              "d": int(z["d"][i]), "option": str(z["option"][i]), "held": bool(z["held"][i])}
        out.append(r)
    return out
