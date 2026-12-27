"""Shared state helpers for the Go2 recovery MDP."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def as_env_ids(env: ManagerBasedRLEnv, env_ids: Sequence[int] | slice | torch.Tensor | None) -> torch.Tensor:
    """Convert an env-id selection to a long tensor on the environment device."""
    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=env.device, dtype=torch.long)
    return torch.as_tensor(env_ids, device=env.device, dtype=torch.long)


def upright_gate(env: ManagerBasedRLEnv, threshold: float, asset_name: str = "robot") -> torch.Tensor:
    """Smooth 0-to-1 gate on the vertical component of projected gravity."""
    robot: Articulation = env.scene[asset_name]
    g_z = robot.data.projected_gravity_b.torch[:, 2]
    return torch.clamp((-g_z - threshold) / max(1.0 - threshold, 1e-6), 0.0, 1.0)


def local_ground_height(env: ManagerBasedRLEnv, sensor_name: str = "height_scanner") -> torch.Tensor:
    """Height of the terrain directly below/around each robot.

    On the flat task the terrain origin is the ground plane.  On generated terrain a
    downward ray grid provides the local ground height, so stairs and bumps do not bias
    the height reward as they would with the tile-centre origin.
    """
    origin_z = env.scene.env_origins[:, 2]
    sensors = getattr(env.scene, "sensors", {})
    if sensor_name not in sensors:
        return origin_z

    ray_z = sensors[sensor_name].data.ray_hits_w.torch[..., 2]
    finite = torch.isfinite(ray_z)
    safe = torch.where(finite, ray_z, origin_z[:, None])
    finite_count = finite.sum(dim=1)
    mean_z = safe.sum(dim=1) / finite_count.clamp(min=1).to(safe.dtype)
    # With a centred odd-sized grid, the middle ray is directly under the base.
    center = ray_z.shape[1] // 2
    center_z = ray_z[:, center]
    center_ok = torch.isfinite(center_z)
    return torch.where(center_ok, center_z, torch.where(finite_count > 0, mean_z, origin_z))


def relative_height(env: ManagerBasedRLEnv, sensor_name: str = "height_scanner", asset_name: str = "robot") -> torch.Tensor:
    """Base-link height above the local terrain [m]."""
    robot: Articulation = env.scene[asset_name]
    return robot.data.root_pos_w.torch[:, 2] - local_ground_height(env, sensor_name)


def height_gate(env: ManagerBasedRLEnv, min_height: float, full_height: float, sensor_name: str = "height_scanner") -> torch.Tensor:
    """Smooth 0-to-1 gate on base height above the local terrain."""
    h = relative_height(env, sensor_name)
    return torch.clamp((h - min_height) / max(full_height - min_height, 1e-6), 0.0, 1.0)


def foot_contact_states(
    env: ManagerBasedRLEnv,
    sensor_cfg,
    threshold: float = 1.0,
    use_history: bool = False,
) -> torch.Tensor:
    """Boolean contact state for each selected foot."""
    sensor = env.scene.sensors[sensor_cfg.name]
    if use_history and getattr(sensor.data, "net_forces_w_history", None) is not None:
        forces = sensor.data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids, :]
        force_norm = torch.linalg.norm(forces, dim=-1).amax(dim=1)
    else:
        forces = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
        force_norm = torch.linalg.norm(forces, dim=-1)
    return force_norm > threshold
