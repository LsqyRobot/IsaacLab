"""Dense recovery rewards plus explicit smoothness and safety costs.

Positive terms are gated on uprightness and/or standing height so that they cannot
be farmed while lying on the back or floating with the legs tucked.  Smoothness is
enforced at three levels: action first/second differences, joint acceleration and
applied-torque rate, in addition to soft limits on speeds, torque and contact force.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg

from .utils import foot_contact_states, height_gate, relative_height, upright_gate

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


# ---------------------------------------------------------------------------
# Positive recovery terms
# ---------------------------------------------------------------------------


def upright_orientation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Dense geodesic uprightness: 1 upright, 0.5 on the side, 0 on the back."""
    robot: Articulation = env.scene[asset_cfg.name]
    g_z = robot.data.projected_gravity_b.torch[:, 2]
    theta = torch.acos(torch.clamp(-g_z, -1.0 + 1e-6, 1.0 - 1e-6))
    return 1.0 - theta / math.pi


def upright_orientation_controlled(
    env: ManagerBasedRLEnv,
    ang_std: float = 3.0,
    joint_std: float = 10.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Upright progress gated by a smooth, speed-dependent exploration credit.

    A fast kip-up receives almost no orientation reward while it spins quickly;
    the same change of uprightness earns full credit when it happens at a calm
    angular/ joint speed.  Unlike a pure per-step speed cost (which can favour a
    shorter fast flip), this directly reshapes the value of gentle progress.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    g_z = robot.data.projected_gravity_b.torch[:, 2]
    theta = torch.acos(torch.clamp(-g_z, -1.0 + 1e-6, 1.0 - 1e-6))
    orient = 1.0 - theta / math.pi
    ang_speed = torch.linalg.norm(robot.data.root_ang_vel_b.torch, dim=1)
    joint_rms = torch.sqrt(torch.mean(torch.square(robot.data.joint_vel.torch), dim=1))
    gate = torch.exp(-torch.square(ang_speed / ang_std) - torch.square(joint_rms / joint_std))
    return orient * gate


def roll_off_back(
    env: ManagerBasedRLEnv,
    inverted_threshold: float = 0.3,
    max_ang_vel: float = 2.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Small symmetry-breaking reward for rolling off the back at a controlled rate."""
    robot: Articulation = env.scene[asset_cfg.name]
    g_b = robot.data.projected_gravity_b.torch
    g_y, g_z = g_b[:, 1], g_b[:, 2]
    omega_x = robot.data.root_ang_vel_b.torch[:, 0]
    inverted = (g_z > inverted_threshold).float()
    # Roll towards the side the robot is already leaning to; break the exact
    # belly-up symmetry by preferring positive roll, as the policy can learn both.
    direction = torch.where(torch.abs(g_y) < 0.05, torch.ones_like(g_y), torch.sign(g_y))
    return inverted * torch.clamp(direction * omega_x, 0.0, max_ang_vel) / max_ang_vel


def base_height_gated(
    env: ManagerBasedRLEnv,
    target_height: float = 0.34,
    std: float = 0.10,
    upright_threshold: float = 0.5,
    sensor_name: str = "height_scanner",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Gaussian height reward relative to local ground, gated on uprightness."""
    h = relative_height(env, sensor_name=sensor_name, asset_name=asset_cfg.name)
    height_reward = torch.exp(-torch.square(h - target_height) / (std**2))
    return upright_gate(env, upright_threshold, asset_cfg.name) * height_reward


def standing_pose_gated(
    env: ManagerBasedRLEnv,
    std: float = 0.5,
    upright_threshold: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward a predictable, default-like standing joint posture once upright."""
    robot: Articulation = env.scene[asset_cfg.name]
    joint_error = (
        robot.data.joint_pos.torch[:, asset_cfg.joint_ids]
        - robot.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    )
    fit = torch.exp(-torch.mean(torch.square(joint_error), dim=1) / (std**2))
    return upright_gate(env, upright_threshold, asset_cfg.name) * fit


def four_feet_contact_gated(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    threshold: float = 1.0,
    upright_threshold: float = 0.6,
    min_height: float = 0.22,
    full_height: float = 0.30,
    height_sensor_name: str = "height_scanner",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward the squared fraction of feet in contact while upright and tall."""
    contact = foot_contact_states(env, sensor_cfg, threshold=threshold).float()
    gate = upright_gate(env, upright_threshold, asset_cfg.name) * height_gate(
        env, min_height, full_height, height_sensor_name
    )
    return gate * torch.square(torch.mean(contact, dim=1))


def base_stillness_gated(
    env: ManagerBasedRLEnv,
    lin_std: float = 0.5,
    ang_std: float = 1.0,
    upright_threshold: float = 0.85,
    min_height: float = 0.28,
    full_height: float = 0.32,
    height_sensor_name: str = "height_scanner",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward a calm final stance with no residual rocking or sliding."""
    robot: Articulation = env.scene[asset_cfg.name]
    lin_sq = torch.sum(torch.square(robot.data.root_lin_vel_b.torch), dim=1)
    ang_sq = torch.sum(torch.square(robot.data.root_ang_vel_b.torch), dim=1)
    calm = torch.exp(-lin_sq / (lin_std**2) - ang_sq / (ang_std**2))
    gate = upright_gate(env, upright_threshold, asset_cfg.name) * height_gate(
        env, min_height, full_height, height_sensor_name
    )
    return gate * calm


def stay_close_to_origin_gated(
    env: ManagerBasedRLEnv,
    std: float = 1.5,
    upright_threshold: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Weakly discourage wandering across the tile once the robot is up."""
    robot: Articulation = env.scene[asset_cfg.name]
    dist_sq = torch.sum(torch.square(robot.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]), dim=1)
    return upright_gate(env, upright_threshold, asset_cfg.name) * torch.exp(-dist_sq / (std**2))


# ---------------------------------------------------------------------------
# Negative recovery and hardware-safety terms
# ---------------------------------------------------------------------------


def feet_stumble_gated(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    ratio: float = 4.0,
    force_threshold: float = 1.0,
    upright_threshold: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise dragging a foot sideways once upright."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    f_xy = torch.linalg.norm(forces[:, :, :2], dim=-1)
    stumble = torch.any((f_xy > ratio * torch.abs(forces[:, :, 2])) & (f_xy > force_threshold), dim=1)
    return upright_gate(env, upright_threshold, asset_cfg.name) * stumble.float()


def not_standing_penalty(
    env: ManagerBasedRLEnv,
    upright_threshold: float = 0.7,
    min_height: float = 0.25,
    full_height: float = 0.32,
    height_sensor_name: str = "height_scanner",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Time pressure while the robot is neither upright nor at standing height."""
    standing = upright_gate(env, upright_threshold, asset_cfg.name) * height_gate(
        env, min_height, full_height, height_sensor_name
    )
    return 1.0 - standing


def base_ang_vel_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Mild whole-body angular-rate penalty to keep rollovers from becoming flips."""
    robot: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(robot.data.root_ang_vel_b.torch), dim=1)


def base_ang_vel_soft_limit(
    env: ManagerBasedRLEnv,
    threshold: float = 3.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Squared excess of base angular speed above a gentle-rollover threshold [rad/s]."""
    robot: Articulation = env.scene[asset_cfg.name]
    speed = torch.linalg.norm(robot.data.root_ang_vel_b.torch, dim=1)
    return torch.square(torch.clamp(speed - threshold, min=0.0))


def standing_base_vel_l2_gated(
    env: ManagerBasedRLEnv,
    ang_vel_scale: float = 0.25,
    upright_threshold: float = 0.7,
    min_height: float = 0.25,
    full_height: float = 0.32,
    height_sensor_name: str = "height_scanner",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Extra velocity damping once upright and tall."""
    robot: Articulation = env.scene[asset_cfg.name]
    lin_sq = torch.sum(torch.square(robot.data.root_lin_vel_b.torch), dim=1)
    ang_sq = torch.sum(torch.square(robot.data.root_ang_vel_b.torch), dim=1)
    gate = upright_gate(env, upright_threshold, asset_cfg.name) * height_gate(
        env, min_height, full_height, height_sensor_name
    )
    return gate * (lin_sq + ang_vel_scale * ang_sq)


def standing_joint_vel_l2_gated(
    env: ManagerBasedRLEnv,
    upright_threshold: float = 0.7,
    min_height: float = 0.25,
    full_height: float = 0.32,
    height_sensor_name: str = "height_scanner",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Stop residual foot shuffling in the final stance."""
    robot: Articulation = env.scene[asset_cfg.name]
    gate = upright_gate(env, upright_threshold, asset_cfg.name) * height_gate(
        env, min_height, full_height, height_sensor_name
    )
    return gate * torch.mean(torch.square(robot.data.joint_vel.torch[:, asset_cfg.joint_ids]), dim=1)


def undesired_contacts_gated(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    upright_threshold: float = 0.7,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalise trunk and leg links resting on the ground once nearly upright."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force_norm = torch.linalg.norm(sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :], dim=-1)
    contact = (force_norm > threshold).float()
    load = torch.clamp(force_norm - threshold, min=0.0) / 50.0
    return upright_gate(env, upright_threshold, asset_cfg.name) * torch.sum(contact + load, dim=1)


def joint_power_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Sum of absolute mechanical power |torque * joint velocity| over all joints."""
    robot: Articulation = env.scene[asset_cfg.name]
    torque = robot.actuators.applied_effort.torch[:, asset_cfg.joint_ids]
    joint_vel = robot.data.joint_vel.torch[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(torque * joint_vel), dim=1)


def joint_vel_soft_limit(
    env: ManagerBasedRLEnv,
    limit: float = 8.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Squared excess over a conservative joint-speed soft limit [rad/s]."""
    robot: Articulation = env.scene[asset_cfg.name]
    excess = torch.clamp(torch.abs(robot.data.joint_vel.torch[:, asset_cfg.joint_ids]) - limit, min=0.0)
    return torch.sum(torch.square(excess), dim=1)


def applied_torque_soft_limit(
    env: ManagerBasedRLEnv,
    ratio: float = 0.75,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """L1 excess of computed motor effort over ``ratio * hardware_limit`` [N m]."""
    robot: Articulation = env.scene[asset_cfg.name]
    computed = robot.actuators.computed_effort.torch[:, asset_cfg.joint_ids]
    limit = robot.data.joint_effort_limits.torch[:, asset_cfg.joint_ids]
    return torch.sum(torch.clamp(torch.abs(computed) - ratio * limit, min=0.0), dim=1)


def contact_impact_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    force_threshold: float = 60.0,
) -> torch.Tensor:
    """Normalised excess of contact force above ``force_threshold`` [N]."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force_norm = torch.linalg.norm(sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :], dim=-1)
    return torch.sum(torch.clamp(force_norm - force_threshold, min=0.0) / force_threshold, dim=1)


class ActionAccL2(ManagerTermBase):
    """Second-order action smoothness: sum over joints of (a_t - 2a_{t-1} + a_{t-2})^2."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        action_dim = env.action_manager.total_action_dim
        self._prev = torch.zeros(env.num_envs, action_dim, device=env.device)
        self._prev_prev = torch.zeros_like(self._prev)
        self._count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._prev.zero_()
            self._prev_prev.zero_()
            self._count.zero_()
        else:
            self._prev[env_ids] = 0.0
            self._prev_prev[env_ids] = 0.0
            self._count[env_ids] = 0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        action = env.action_manager.action
        acc = action - 2.0 * self._prev + self._prev_prev
        penalty = torch.sum(torch.square(acc), dim=1) * (self._count >= 2).float()
        self._prev_prev.copy_(self._prev)
        self._prev.copy_(action)
        self._count += 1
        return penalty


class TorqueRateL2(ManagerTermBase):
    """Applied torque-rate penalty to suppress motor chatter and abrupt load spikes."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        self._has_prev = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._prev.zero_()
            self._has_prev.zero_()
        else:
            self._prev[env_ids] = 0.0
            self._has_prev[env_ids] = False

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        torque = env.scene["robot"].actuators.applied_effort.torch
        penalty = torch.sum(torch.square(torque - self._prev), dim=1) * self._has_prev.float()
        self._prev.copy_(torque)
        self._has_prev.fill_(True)
        return penalty
