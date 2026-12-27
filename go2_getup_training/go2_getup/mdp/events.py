"""Reset-event implementation: arbitrary initial poses and mixed-terrain placement."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

from .utils import as_env_ids

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

RECOVERY_MODES: tuple[str, ...] = (
    "standing",
    "prone",
    "side_left",
    "side_right",
    "back",
    "arbitrary",
    "falling",
)
"""Initial conditions: upright perturbation, belly, either side, back, uniform SO(3), mid-air."""

# Mixtures at difficulty 0 and 1.  The curricula blend them linearly.
# Easy start: 70% near-upright collapses (standing + prone), 20% side rolls, only
# 4% back, 6% arbitrary orientation and no mid-air falling.  Large-angle starts
# grow steadily until the full arbitrary-pose mixture is reached at difficulty 1.
_EASY_WEIGHTS = (0.30, 0.40, 0.10, 0.10, 0.04, 0.06, 0.00)
_HARD_WEIGHTS = (0.05, 0.10, 0.12, 0.12, 0.26, 0.25, 0.10)

# Must match Go2GetUpMixedEnvCfg: columns are [flat x3, rough x3, boxes x3, stairs x3].
MIXED_COLUMNS_PER_TERRAIN = 3
MIXED_TERRAIN_KINDS: tuple[str, ...] = ("flat", "rough", "boxes", "stairs")


def _terrain_kind(env: ManagerBasedEnv, ids: torch.Tensor) -> torch.Tensor:
    """Return 0=flat, 1=rough, 2=boxes, 3=stairs for each env id."""
    terrain = env.scene.terrain
    if terrain.cfg.terrain_type == "plane":
        return torch.zeros(ids.numel(), dtype=torch.long, device=env.device)
    cols = terrain.terrain_types[ids].to(dtype=torch.long)
    gen = terrain.cfg.terrain_generator
    n_cols = int(getattr(gen, "num_cols", 0))
    n_kinds = len(MIXED_TERRAIN_KINDS)
    if n_cols == 3:
        # Go2-GetUp-Flat: three identical flat tiles.
        return torch.zeros(ids.numel(), dtype=torch.long, device=env.device)
    if n_cols == 12:
        # Main mixed task: three consecutive columns per terrain kind.
        return torch.clamp(cols // MIXED_COLUMNS_PER_TERRAIN, 0, n_kinds - 1)
    # Compact showcase grid (3 rows x 4 columns): one terrain kind per column.
    return torch.clamp(cols * n_kinds // max(n_cols, 1), 0, n_kinds - 1)


def reset_recovery_pose(
    env: ManagerBasedEnv,
    env_ids: Sequence[int] | torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    difficulty: float = 0.0,
    forced_mode: str | None = None,
    prefer_step: bool = False,
) -> None:
    """Reset Go2 into an upright, fallen, arbitrary or mid-air pose.

    ``difficulty`` blends easy near-standing collapses into the full mixture containing
    uniformly random SO(3) orientations, fully random joint configurations, and dynamic
    releases.  It also blends the joint perturbation from a small neighbourhood of the
    default stance (d=0) to the full 80%-of-soft-limits range (d=1).  ``forced_mode`` is
    used by the evaluator.  On generated terrain, reset
    positions span the mixed tiles; stair resets prefer actual step rings instead of
    the top platform when ``prefer_step`` is True.
    """
    ids = as_env_ids(env, env_ids)
    n = ids.numel()
    if n == 0:
        return

    robot: Articulation = env.scene[asset_cfg.name]
    device = env.device
    d = float(max(0.0, min(1.0, difficulty)))

    if forced_mode is not None:
        if forced_mode not in RECOVERY_MODES:
            raise ValueError(f"Unknown forced_mode={forced_mode!r}; expected one of {RECOVERY_MODES}")
        mode = torch.full((n,), RECOVERY_MODES.index(forced_mode), dtype=torch.long, device=device)
    else:
        easy = torch.tensor(_EASY_WEIGHTS, device=device)
        hard = torch.tensor(_HARD_WEIGHTS, device=device)
        mode = torch.multinomial((1.0 - d) * easy + d * hard, n, replacement=True)

    origin = env.scene.env_origins[ids]
    kind = _terrain_kind(env, ids)  # 0=flat, 1=rough, 2=boxes, 3=stairs
    is_generated = env.scene.terrain.cfg.terrain_type != "plane"

    # --- position: local XY and safe spawn height --------------------------------
    xy = torch.empty(n, 2, device=device).uniform_(-0.18, 0.18)
    stairs = kind == 3
    if stairs.any():
        n_stairs = int(stairs.sum())
        on_step = torch.ones(n_stairs, dtype=torch.bool, device=device)
        if not prefer_step:
            on_step = torch.rand(n_stairs, device=device) < 0.65
        angle = torch.empty(n_stairs, device=device).uniform_(0.0, 2.0 * math.pi)
        radius = torch.empty(n_stairs, device=device).uniform_(0.82, 1.12)
        step_xy = torch.stack((radius * torch.cos(angle), radius * torch.sin(angle)), dim=-1)
        center_xy = torch.empty((n_stairs, 2), device=device).uniform_(-0.25, 0.25)
        stairs_xy = torch.where(on_step[:, None], step_xy, center_xy)
        xy[stairs] = stairs_xy
    elif is_generated:
        # Keep the non-stair resets near their tile centre, where the origin height
        # is the local surface height.
        xy = torch.empty(n, 2, device=device).uniform_(-0.32, 0.32)

    target_up = {
        0: 0.34,  # standing (link origin height at default pose)
        1: 0.19,  # prone / belly
        2: 0.22,  # side
        3: 0.22,
        4: 0.25,  # back
        5: 0.30,  # arbitrary SO(3)
        6: 0.42,  # falling / mid-air
    }
    target_z = torch.tensor([target_up[int(m)] for m in mode.tolist()], dtype=torch.float, device=device)

    # Drop clearance.  On stairs, add room for the one or two step rings crossed by
    # the reset radius so the robot never spawns inside a step.
    clearance = torch.full((n,), 0.045, device=device)
    if is_generated:
        clearance = torch.where(kind == 1, torch.full_like(clearance, 0.10), clearance)
        clearance = torch.where(kind == 2, torch.full_like(clearance, 0.11), clearance)
        if stairs.any():
            step_clear = torch.where(
                torch.linalg.norm(xy[stairs], dim=-1) > 0.70,
                torch.full((int(stairs.sum()),), 0.22, device=device),
                torch.full((int(stairs.sum()),), 0.10, device=device),
            )
            clearance[stairs] = step_clear
    clearance = clearance + (mode == 6).float() * (0.07 + 0.10 * d)

    root_pos = torch.empty((n, 3), device=device)
    root_pos[:, :2] = origin[:, :2] + xy
    root_pos[:, 2] = origin[:, 2] + target_z + clearance

    # --- orientations -------------------------------------------------------------
    roll = torch.zeros(n, device=device)
    pitch = torch.zeros(n, device=device)
    yaw = torch.empty(n, device=device).uniform_(-math.pi, math.pi)
    quat = torch.zeros((n, 4), device=device)

    for mode_idx in range(5):
        m = mode == mode_idx
        if not m.any():
            continue
        if mode_idx == 0:  # standing
            roll[m] = torch.empty(int(m.sum()), device=device).uniform_(-0.15, 0.15)
            pitch[m] = torch.empty(int(m.sum()), device=device).uniform_(-0.15, 0.15)
        elif mode_idx == 1:  # prone
            roll[m] = torch.empty(int(m.sum()), device=device).uniform_(-0.25, 0.25)
            pitch[m] = torch.empty(int(m.sum()), device=device).uniform_(-0.25, 0.25)
        elif mode_idx == 2:  # left side
            roll[m] = 0.5 * math.pi + torch.empty(int(m.sum()), device=device).uniform_(-0.25, 0.25)
            pitch[m] = torch.empty(int(m.sum()), device=device).uniform_(-0.25, 0.25)
        elif mode_idx == 3:  # right side
            roll[m] = -0.5 * math.pi + torch.empty(int(m.sum()), device=device).uniform_(-0.25, 0.25)
            pitch[m] = torch.empty(int(m.sum()), device=device).uniform_(-0.25, 0.25)
        elif mode_idx == 4:  # back
            roll[m] = math.pi + torch.empty(int(m.sum()), device=device).uniform_(-0.25, 0.25)
            pitch[m] = torch.empty(int(m.sum()), device=device).uniform_(-0.25, 0.25)
        quat[m] = math_utils.quat_from_euler_xyz(roll[m], pitch[m], yaw[m])

    free = mode >= 5  # arbitrary SO(3) and falling
    if free.any():
        n_free = int(free.sum())
        quat[free] = math_utils.random_orientation(n_free, device=device)

    # --- joints -------------------------------------------------------------------
    default_joint = robot.data.default_joint_pos.torch[ids]
    soft_limits = robot.data.soft_joint_pos_limits.torch[ids]
    low = soft_limits[:, :, 0]
    high = soft_limits[:, :, 1]
    mid = 0.5 * (low + high)
    half = 0.5 * (high - low)
    # Joint-configuration curriculum: near the default stance at d=0, full
    # 80% soft-limit coverage at d=1.  At d=1 this is distributionally identical to
    # the original hard reset, so all evaluation/demo results use the same hard set.
    r_full = torch.rand_like(default_joint)
    r_near = torch.rand_like(default_joint)
    joint_full = low + (0.10 + 0.80 * r_full) * (high - low)
    joint_near = torch.clamp(default_joint + (2.0 * r_near - 1.0) * half * 0.16, min=low, max=high)
    joint_pos = joint_near + d * (joint_full - joint_near)

    standing = mode == 0
    if standing.any():
        ns = int(standing.sum())
        noise = torch.empty((ns, default_joint.shape[1]), device=device).uniform_(-0.16, 0.16)
        joint_pos[standing] = torch.clamp(
            default_joint[standing] + noise,
            min=soft_limits[standing, :, 0],
            max=soft_limits[standing, :, 1],
        )

    joint_vel = torch.zeros_like(joint_pos)

    # --- initial velocity: only the falling mode carries momentum ------------------
    root_vel = torch.zeros((n, 6), device=device)
    falling = mode == 6
    if falling.any():
        nf = int(falling.sum())
        scale = 0.25 + 0.75 * d
        root_vel[falling, :2] = torch.empty((nf, 2), device=device).uniform_(-0.45, 0.45) * scale
        root_vel[falling, 2] = torch.empty(nf, device=device).uniform_(-0.12, 0.12) * scale
        root_vel[falling, 3:6] = torch.empty((nf, 3), device=device).uniform_(-1.0, 1.0) * scale

    root_pose = torch.cat((root_pos, quat), dim=-1)
    robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=root_vel, env_ids=ids)
    robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=ids)
