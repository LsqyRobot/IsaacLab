"""RSL-RL PPO settings for the asymmetric recovery policy."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class Go2GetUpPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "go2_getup"
    clip_actions = 5.0
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class Go2GetUpFlatPPORunnerCfg(Go2GetUpPPORunnerCfg):
    experiment_name = "go2_getup_flat"

    def __post_init__(self):
        # The flat skill-acquisition stage keeps slightly more exploration.
        self.algorithm.entropy_coef = 0.007


@configclass
class Go2GetUpMixedPPORunnerCfg(Go2GetUpPPORunnerCfg):
    experiment_name = "go2_getup_mixed"


@configclass
class Go2GetUpMixedFullPPORunnerCfg(Go2GetUpMixedPPORunnerCfg):
    experiment_name = "go2_getup_mixed_full"


@configclass
class Go2GetUpSlowPPORunnerCfg(Go2GetUpMixedFullPPORunnerCfg):
    experiment_name = "go2_getup_slow"

    def __post_init__(self):
        # Slightly more exploration is useful when leaving the fast local optimum.
        self.algorithm.entropy_coef = 0.004
