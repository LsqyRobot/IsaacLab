"""Low-pass-filtered joint-position action with a configurable EMA smoothing constant."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass


class SmoothJointPositionAction(JointPositionAction):
    """Joint-position target with first-order exponential smoothing.

    The policy still outputs the same 12 scaled joint offsets, but the target sent
    to the PD actuators moves toward the requested target by at most ``ema_alpha``
    per 50 Hz control step.  This acts as a deployable output filter: it removes
    step-to-step target jumps and the associated torque/velocity spikes, especially
    from the first action after reset.  The filter state is reset to the default
    stance on every episode reset.
    """

    def __init__(self, cfg: JointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._ema_alpha = float(getattr(cfg, "ema_alpha", 0.35))
        self._smoothed_targets = torch.zeros_like(self._processed_actions)
        self._processed_actions.copy_(self._smoothed_targets)
        # On the first action after a reset the current (randomly initialized) joint
        # positions become the filter state, so the first command does not snap the
        # legs towards the default stance.
        self._needs_init = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        if self._needs_init.any():
            current = self._asset.data.joint_pos.torch[:, self._joint_ids]
            self._smoothed_targets[self._needs_init] = current[self._needs_init]
            self._processed_actions[self._needs_init] = current[self._needs_init]
            self._needs_init[:] = False
        target = self._raw_actions * self._scale + self._offset
        if self.cfg.clip is not None:
            target = torch.clamp(target, min=self._clip[:, :, 0], max=self._clip[:, :, 1])
        self._processed_actions.copy_(
            self._smoothed_targets + self._ema_alpha * (target - self._smoothed_targets)
        )
        self._smoothed_targets.copy_(self._processed_actions)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None):
        super().reset(env_ids)
        if env_ids is None:
            self._needs_init[:] = True
            return
        ids = env_ids if isinstance(env_ids, (slice, torch.Tensor)) else torch.as_tensor(list(env_ids), device=self.device)
        self._needs_init[ids] = True


@configclass
class SmoothJointPositionActionCfg(JointPositionActionCfg):
    """Config for :class:`SmoothJointPositionAction`."""

    class_type: type = SmoothJointPositionAction
    ema_alpha: float = 0.6
    """Target tracking factor per control step (0 = frozen, 1 = no smoothing)."""
