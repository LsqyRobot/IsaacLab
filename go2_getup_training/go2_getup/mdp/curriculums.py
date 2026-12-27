"""Reset-difficulty curriculum driven by completed recovery episodes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

from .utils import as_env_ids

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class RecoveryDifficultyCurriculum(ManagerTermBase):
    """Blend easy collapses towards arbitrary SO(3) starts as recovery succeeds.

    Outcomes are counted over windows of reset events to keep the estimate stable.
    Successful recoveries finish earlier than failures and therefore reset more
    often; a cooldown of ``min_env_steps_between_raises`` paces promotions so that
    a burst of easy successes cannot immediately push the curriculum to difficulty
    1.  The scalar difficulty is stored in the reset event parameters and logged
    by the curriculum manager.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._successes = 0
        self._resets = 0
        self._last_success_rate = 0.0
        self._last_outcome: torch.Tensor | None = None
        self._last_raise_step = 0

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        # Accumulate across calls; only window completion clears the counters.
        pass

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int] | slice | torch.Tensor | None,
        event_term_name: str = "reset_pose",
        termination_term_name: str = "recovered_stable",
        up_threshold: float = 0.65,
        down_threshold: float = 0.30,
        step_up: float = 0.05,
        step_down: float = 0.02,
        min_difficulty: float = 0.0,
        max_difficulty: float = 1.0,
        window_size: int | None = None,
        min_env_steps_between_raises: int = 600,
    ) -> dict[str, torch.Tensor]:
        event_cfg = env.event_manager.get_term_cfg(event_term_name)
        difficulty = float(event_cfg.params.get("difficulty", min_difficulty))

        ids = as_env_ids(env, env_ids)
        if ids.numel() == 0 or int(env.common_step_counter) == 0:
            return {
                "difficulty": torch.tensor(difficulty, device=env.device),
                "success_rate": torch.tensor(self._last_success_rate, device=env.device),
            }

        terminated_stable = env.termination_manager.get_term(termination_term_name)[ids].bool()
        self._successes += int(terminated_stable.sum().item())
        self._resets += ids.numel()
        self._last_outcome = terminated_stable

        target = env.num_envs if window_size is None else window_size
        if self._resets >= target:
            self._last_success_rate = self._successes / max(self._resets, 1)
            common_step = int(env.common_step_counter)
            cooldown_elapsed = common_step - self._last_raise_step >= min_env_steps_between_raises
            if self._last_success_rate > up_threshold and difficulty < max_difficulty and cooldown_elapsed:
                difficulty = min(max_difficulty, difficulty + step_up)
                self._last_raise_step = common_step
            elif self._last_success_rate < down_threshold:
                difficulty = max(min_difficulty, difficulty - step_down)
                # A demotion also starts a fresh cooldown window to avoid oscillation.
                self._last_raise_step = common_step
            event_cfg.params["difficulty"] = difficulty
            self._successes = 0
            self._resets = 0

        return {
            "difficulty": torch.tensor(difficulty, device=env.device),
            "success_rate": torch.tensor(self._last_success_rate, device=env.device),
        }
