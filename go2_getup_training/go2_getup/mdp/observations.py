"""Observations for the asymmetric actor-critic recovery policy.

The actor is blind to terrain and uses only quantities available from the Go2 IMU,
joint encoders and the previous action.  A five-step history gives it enough
information to infer contacts and motion while remaining independent of simulator
ground-truth state.  The critic alone receives privileged contact and terrain state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from .utils import relative_height

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def base_height_rel_terrain(
    env: ManagerBasedRLEnv,
    sensor_name: str = "height_scanner",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Privileged base height above the local terrain. Shape: (N, 1)."""
    return relative_height(env, sensor_name=sensor_name, asset_name=asset_cfg.name).unsqueeze(-1)


def base_pos_xy_rel_origin(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Base position in the environment tile frame. Shape: (N, 2)."""
    robot = env.scene[asset_cfg.name]
    return robot.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]


def body_contact_forces_norm(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
    scale: float = 0.01,
    clip: float = 5.0,
) -> torch.Tensor:
    """Clipped, scaled contact-force norm for every robot link. Shape: (N, num_bodies)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    return torch.clamp(torch.linalg.norm(forces, dim=-1) * scale, min=0.0, max=clip)


def feet_contact_state(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    threshold: float = 1.0,
) -> torch.Tensor:
    """Binary foot contact sensors. Shape: (N, 4)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    return (torch.linalg.norm(forces, dim=-1) > threshold).float()
