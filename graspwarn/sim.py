"""Simulator wrapper and scripted grasp -> lift -> hold attempt.

One attempt = one episode with fixed phase durations, so every attempt starts
lifting at the same control step (LIFT_START). That shared time origin is what
lets us compare "how early" different failure detectors fire.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, asdict

import numpy as np

# macOS has no native Vulkan; SAPIEN needs MoltenVK (brew install molten-vk).
if sys.platform == "darwin" and "VK_ICD_FILENAMES" not in os.environ:
    for p in ("/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json",
              "/usr/local/etc/vulkan/icd.d/MoltenVK_icd.json"):
        if os.path.exists(p):
            os.environ["VK_ICD_FILENAMES"] = p
            break

import gymnasium as gym  # noqa: E402
import mani_skill.envs  # noqa: E402,F401  (registers PickCube-v1)
import sapien  # noqa: E402
import torch  # noqa: E402

CONTROL_HZ = 20          # PickCube default control frequency
CUBE_HALF = 0.02         # m
# Phase durations in control steps (fixed => aligned time axes across attempts)
PHASES = [("approach", 40), ("descend", 30), ("close", 15), ("lift", 30), ("hold", 120)]
PHASE_START = {}
_t = 0
for _name, _n in PHASES:
    PHASE_START[_name] = _t
    _t += _n
EPISODE_STEPS = _t
LIFT_START = PHASE_START["lift"]


@dataclass
class AttemptParams:
    """Everything that defines one attempt. Saved alongside the recording."""
    seed: int = 0
    cube_xy: tuple = (0.0, 0.0)      # cube position on table (m)
    cube_yaw: float = 0.0            # rad
    grasp_offset: tuple = (0.0, 0.0) # where the gripper aims, relative to cube (m)
    lift_height: float = 0.15        # m, total commanded rise
    lift_speed: float = 0.006        # m per control step (0.12 m/s at 20 Hz)
    close_cmd: float = -1.0          # gripper command during grasp (-1 = fully closed)
    # --- physics knobs used to produce slips ---
    cube_mass: float = 0.064         # kg (default: 4 cm cube of water density)
    friction: float = -1.0           # if >= 0, static=dynamic friction for cube AND finger shapes
    loosen_step: int = -1            # if >= 0, steps after lift onset at which the grip changes...
    loosen_cmd: float = -1.0         # ...to this gripper command (simulates a weakening grasp)


# ManiSkill defaults, set explicitly every attempt. (Don't cache/restore materials: SAPIEN returns
# fresh wrapper objects, so state can leak from one attempt into the next.)
DEFAULT_CUBE_FRICTION = 0.3
DEFAULT_FINGER_FRICTION = 2.0


def _apply_physics(u, p: AttemptParams):
    """Set cube mass/inertia and contact friction for this attempt (reset every attempt)."""
    rb = u.cube._objs[0].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    rb.set_mass(p.cube_mass)
    I = p.cube_mass * (2 * CUBE_HALF) ** 2 / 6      # solid cube; set_mass alone leaves inertia stale
    rb.set_inertia([I, I, I])
    cube_mu = p.friction if p.friction >= 0 else DEFAULT_CUBE_FRICTION
    finger_mu = p.friction if p.friction >= 0 else DEFAULT_FINGER_FRICTION
    for sh in rb.collision_shapes:
        sh.set_physical_material(sapien.physx.PhysxMaterial(cube_mu, cube_mu, 0.0))
    for link in u.agent.robot.get_links():
        if "finger" in link.name:
            for sh in getattr(link._objs[0], "collision_shapes", []) or []:
                sh.set_physical_material(sapien.physx.PhysxMaterial(finger_mu, finger_mu, 0.0))


def make_env(render_mode=None):
    """render_mode: None (fastest), "rgb_array" (offscreen frames), or "human" (live window)."""
    return gym.make("PickCube-v1", obs_mode="state_dict",
                    control_mode="pd_ee_delta_pos", sim_backend="cpu",
                    render_mode=render_mode, max_episode_steps=10_000)


def _np(x):
    return x.detach().cpu().numpy().reshape(-1) if torch.is_tensor(x) else np.asarray(x)


def run_attempt(env, p: AttemptParams, on_step=None) -> dict:
    """Run one scripted attempt and return a dict of per-step arrays (exact sim state).

    on_step(env, t, phase_name) is called after every control step (used for rendering).
    """
    env.reset(seed=p.seed)
    u = env.unwrapped
    # Override PickCube's random cube placement so the attempt is fully specified by p.
    yaw = p.cube_yaw
    q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    u.cube.set_pose(sapien.Pose(p=[p.cube_xy[0], p.cube_xy[1], CUBE_HALF], q=q))
    u.goal_site.set_pose(sapien.Pose(p=[0, 0, -10]))  # PickCube's goal marker: unused, hide it
    _apply_physics(u, p)
    for _ in range(5):  # let things settle without moving the arm
        env.step(np.array([0, 0, 0, 1.0], dtype=np.float32))

    cube0 = _np(u.cube.pose.p)
    aim = cube0[:2] + np.asarray(p.grasp_offset)
    rec = {k: [] for k in ("tcp", "cube", "cube_q", "fingers", "action", "is_grasped")}
    lift_z0 = None
    t = 0
    for name, n in PHASES:
        for k in range(n):
            tcp = _np(u.agent.tcp.pose.p)
            if name == "approach":
                target, grip = np.r_[aim, CUBE_HALF + 0.10], 1.0
            elif name == "descend":
                target, grip = np.r_[aim, CUBE_HALF], 1.0
            elif name == "close":
                target, grip = np.r_[aim, CUBE_HALF], p.close_cmd
            else:  # lift / hold: ramp the target height at lift_speed
                if lift_z0 is None:
                    lift_z0 = CUBE_HALF
                rise = min(p.lift_speed * (t - LIFT_START + 1), p.lift_height)
                grip = p.close_cmd
                if p.loosen_step >= 0 and t - LIFT_START >= p.loosen_step:
                    grip = p.loosen_cmd
                target = np.r_[aim, lift_z0 + rise]
            # Proportional control: action is a normalized delta (1.0 == 10 cm).
            dxyz = np.clip((target - tcp) / 0.1, -1, 1)
            a = np.r_[dxyz, grip].astype(np.float32)
            _, _, _, _, info = env.step(a)

            # Read every signal AFTER the step so they share a timestamp.
            rec["tcp"].append(_np(u.agent.tcp.pose.p))
            rec["cube"].append(_np(u.cube.pose.p))
            rec["cube_q"].append(_np(u.cube.pose.q))
            rec["fingers"].append(_np(u.agent.robot.get_qpos())[-2:])
            rec["action"].append(a)
            rec["is_grasped"].append(bool(_np(info["is_grasped"])[0]))
            if on_step is not None:
                on_step(env, t, name)
            t += 1

    out = {k: np.asarray(v) for k, v in rec.items()}
    out["t"] = np.arange(EPISODE_STEPS) / CONTROL_HZ
    out["params"] = asdict(p)
    out["label"] = label_outcome(out)
    return out


def label_outcome(rec: dict) -> str:
    """Ground-truth outcome from exact simulator state (never from noisy observations).

    success: cube ends the hold phase raised >= 5 cm and still between the fingers
    miss:    cube never rose more than 1 cm during the attempt
    slip:    cube rose >= 1 cm at some point but did not end up held
    """
    cube_z = rec["cube"][:, 2]
    rise = cube_z - CUBE_HALF
    end_rel = rec["tcp"][-1] - rec["cube"][-1]
    held_at_end = rise[-1] > 0.05 and np.linalg.norm(end_rel) < 0.03
    if held_at_end:
        return "success"
    if rise[LIFT_START:].max() < 0.01:
        return "miss"
    return "slip"
