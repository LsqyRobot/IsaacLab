"""Gymnasium registration for the Go2-getup tasks."""

import gymnasium as gym

from . import agents
from .env_cfg import (
    Go2GetUpFlatEnvCfg,
    Go2GetUpMixedEnvCfg,
    Go2GetUpMixedFullEnvCfg,
    Go2GetUpShowcaseEnvCfg,
    Go2GetUpSlowEnvCfg,
)

gym.register(
    id="Go2-GetUp-Flat",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Go2GetUpFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2GetUpFlatPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Go2-GetUp-Mixed",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Go2GetUpMixedEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2GetUpMixedPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Go2-GetUp-Showcase",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Go2GetUpShowcaseEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2GetUpMixedPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Go2-GetUp-Mixed-Full",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Go2GetUpMixedFullEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2GetUpMixedFullPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Go2-GetUp-Slow",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Go2GetUpSlowEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go2GetUpSlowPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

__all__ = []
