"""Early-success truncation for training on sustained standing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg, TerminationTermCfg
from isaaclab.managers.manager_base import ManagerTermBase

from .utils import foot_contact_states, relative_height, upright_gate

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


class StableStandingTermination(ManagerTermBase):
    """Truncate a training episode after ``duration_s`` of calm, upright standing.

    This is a success truncation (the term is configured with ``time_out=True``), so
    PPO bootstraps from the terminal value instead of treating recovery as a failure.
    The evaluator disables this term and keeps a fixed, longer horizon.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._hold_time = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._hold_time.zero_()
        else:
            self._hold_time[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        duration_s: float = 0.5,
        upright_threshold: float = 0.92,
        min_height: float = 0.26,
        max_height: float = 0.44,
        max_lin_vel: float = 0.35,
        max_ang_vel: float = 0.65,
        max_joint_rms_vel: float = 2.0,
        foot_force_threshold: float = 1.0,
        min_contact_feet: int = 4,
        sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
        height_sensor_name: str = "height_scanner",
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        robot: Articulation = env.scene[asset_cfg.name]
        upright = upright_gate(env, upright_threshold, asset_cfg.name)
        h = relative_height(env, height_sensor_name, asset_cfg.name)
        lin_speed = torch.linalg.norm(robot.data.root_lin_vel_b.torch, dim=1)
        ang_speed = torch.linalg.norm(robot.data.root_ang_vel_b.torch, dim=1)
        joint_rms = torch.sqrt(torch.mean(torch.square(robot.data.joint_vel.torch), dim=1))
        contacts = foot_contact_states(env, sensor_cfg, threshold=foot_force_threshold, use_history=True)
        supported = contacts.sum(dim=1) >= min_contact_feet

        is_planted = (upright > 0.0) & (h >= min_height) & (h <= max_height)
        is_stable = (
            is_planted
            & (lin_speed < max_lin_vel)
            & (ang_speed < max_ang_vel)
            & (joint_rms < max_joint_rms_vel)
            & supported
        )
        # Minor contact/velocity flickers decay the timer gently; losing uprightness
        # or dropping out of the height band clears it immediately.
        decayed = torch.where(
            is_planted,
            torch.clamp(self._hold_time - 2.0 * env.step_dt, min=0.0),
            torch.zeros_like(self._hold_time),
        )
        self._hold_time = torch.where(is_stable, self._hold_time + env.step_dt, decayed)
        return self._hold_time >= duration_s


class SpeedLimitTermination(ManagerTermBase):
    """Failure termination when the robot moves faster than a gentle-motion cap.

    Used only by the slow-recovery fine-tune task (``Go2-GetUp-Slow``).  After a
    short post-reset grace period, exceeding either the base angular speed or the
    largest absolute joint speed ends the episode as a failure (``time_out=False``).
    Reaching the calm standing rewards therefore requires the policy to actually
    slow its rollover instead of merely being nudged by a weak per-step penalty.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        pass

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        max_base_ang_vel: float = 4.5,
        max_joint_vel: float = 22.0,
        grace_steps: int = 3,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        robot: Articulation = env.scene[asset_cfg.name]
        base_ang = torch.linalg.norm(robot.data.root_ang_vel_b.torch, dim=1)
        joint_peak = torch.abs(robot.data.joint_vel.torch).amax(dim=1)
        violation = (base_ang > max_base_ang_vel) | (joint_peak > max_joint_vel)
        return violation & (env.episode_length_buf > grace_steps)
