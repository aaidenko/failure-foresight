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


# Fields of AttemptParams that are the robot's own PLAN / ACTION. Everything else is hidden
# ground truth (the world, or errors the robot doesn't know it made).
PLAN_FIELDS = ("lift_height", "lift_speed", "close_cmd")


@dataclass
class AttemptParams:
    """Everything that defines one attempt. Saved alongside the recording.

    Only PLAN_FIELDS are known to the robot. The rest are hidden factors used for simulation and
    labelling, and must never reach a detector (enforced by tests/test_information_rules.py).
    """
    seed: int = 0
    # --- plan / action (robot-known) ---
    lift_height: float = 0.15        # m, total commanded rise
    lift_speed: float = 0.006        # m per control step (0.12 m/s at 20 Hz)
    close_cmd: float = -1.0          # gripper command during grasp (-1 = fully closed)
    # --- hidden: true cube placement ---
    cube_xy: tuple = (0.0, 0.0)      # m
    cube_yaw: float = 0.0            # rad
    # --- hidden: perception error. The robot aims at (true xy + perception_error). ---
    perception_error: tuple = (0.0, 0.0)  # m
    # --- hidden: cube physics ---
    cube_mass: float = 0.064         # kg (default: 4 cm cube of water density)
    cube_friction: float = 0.3       # static = dynamic (ManiSkill default 0.3)
    finger_friction: float = 2.0     # robot property, fixed per experiment (ManiSkill default 2.0)
    com_offset: tuple = (0.0, 0.0, 0.0)  # m, centre of mass in the cube's own frame
    # --- legacy knobs from experiments 01-02 (hand-picked failures; unused by the randomized design) ---
    grasp_offset: tuple = (0.0, 0.0) # deliberate aim offset (m), added to the estimate
    friction: float = -1.0           # if >= 0, overrides cube AND finger friction
    loosen_step: int = -1            # if >= 0, steps after lift onset at which the grip changes...
    loosen_cmd: float = -1.0         # ...to this gripper command


def _apply_physics(u, p: AttemptParams):
    """Set cube mass/inertia/COM and contact friction for this attempt (set fresh every attempt).

    Don't cache/restore materials: SAPIEN returns fresh wrapper objects, so state can leak from
    one attempt into the next (see PROGRESS.md, 2026-12-02).
    """
    rb = u.cube._objs[0].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    rb.set_mass(p.cube_mass)
    I = p.cube_mass * (2 * CUBE_HALF) ** 2 / 6      # solid-cube inertia (approximation once COM moves)
    rb.set_inertia([I, I, I])
    rb.set_cmass_local_pose(sapien.Pose(list(p.com_offset)))
    cube_mu = p.friction if p.friction >= 0 else p.cube_friction
    finger_mu = p.friction if p.friction >= 0 else p.finger_friction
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

    # The robot never sees the true pose: it plans from its perception estimate.
    true_xy = _np(u.cube.pose.p)[:2]
    est_cube_xy = true_xy + np.asarray(p.perception_error)
    aim = est_cube_xy + np.asarray(p.grasp_offset)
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
    out["est_cube_xy"] = est_cube_xy   # robot-known
    out["aim"] = aim                   # robot-known
    out["params"] = asdict(p)
    out["label_v0"] = label_outcome_v0(out)
    from .labels import try_label
    out["label"] = try_label(out)      # your label_outcome; "" until implemented
    return out


def label_outcome_v0(rec: dict) -> str:
    """Claude's original labeller, kept as a reference to compare against graspwarn/labels.py.

    Ground-truth outcome from exact simulator state (never from noisy observations).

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
