"""Environment configurations for smooth Go2 self-righting in Isaac Lab 3.1.

Two task variants share one policy architecture:

* ``Go2-GetUp-Flat``  - flat plane, useful as a first curriculum stage.
* ``Go2-GetUp-Mixed`` - 5 m tiles containing flat ground, uniform rough terrain,
  grid boxes and pyramid stairs, shuffled per environment column.

The reward, reset, termination and curriculum code is shared.  Only the terrain
scene differs.  Both tasks accept all arbitrary-start modes at difficulty 1.0.
"""

from __future__ import annotations

import os
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import (
    MeshPlaneTerrainCfg,
    MeshPyramidStairsTerrainCfg,
    MeshRandomGridTerrainCfg,
    HfRandomUniformTerrainCfg,
    TerrainGeneratorCfg,
    TerrainImporterCfg,
)
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

import isaaclab.envs.mdp as base_mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg

from go2_getup import mdp
from go2_getup.robot import STANDING_HEIGHT, make_go2_cfg

from go2_getup.mdp.events import MIXED_COLUMNS_PER_TERRAIN, MIXED_TERRAIN_KINDS


@configclass
class Go2GetUpPhysicsCfg(RoughPhysicsCfg):
    """Newton MJWarp contact solver with a bounded terrain narrow-phase buffer."""

    def __post_init__(self):
        super().__post_init__()
        # The mixed world is only 12 small tiles; this bounds triangle-pair memory
        # while leaving ample room for simultaneous full-body contacts.
        self.newton_mjwarp.collision_cfg.max_triangle_pairs = 500_000
        # RoughPhysicsCfg defaults (1000 constraints / 300 contacts per world) make
        # the dense MJWarp solve needlessly expensive for a 12-joint robot.  160
        # constraints and 64 contacts leave >2x headroom even for full-body contacts
        # while keeping the per-environment constraint work small.
        self.newton_mjwarp.solver_cfg.njmax = 160
        self.newton_mjwarp.solver_cfg.nconmax = 64
        self.default = self.newton_mjwarp


def make_mixed_terrain_cfg() -> TerrainGeneratorCfg:
    """One row x twelve columns = three consecutive tiles of each terrain kind.

    ``curriculum=True`` makes column assignment deterministic, which both the reset
    event and evaluator rely on.  It only controls which generator branch is used;
    terrain difficulty is sampled inside the configured range for the single row.
    """
    return TerrainGeneratorCfg(
        size=(5.0, 5.0),
        border_width=0.0,
        num_rows=1,
        num_cols=MIXED_COLUMNS_PER_TERRAIN * len(MIXED_TERRAIN_KINDS),
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        curriculum=True,
        color_scheme="height",
        difficulty_range=(0.55, 1.0),
        sub_terrains={
            "flat": MeshPlaneTerrainCfg(proportion=0.25),
            "random_rough": HfRandomUniformTerrainCfg(
                proportion=0.25,
                noise_range=(0.015, 0.045),
                noise_step=0.01,
                border_width=0.0,
            ),
            "boxes": MeshRandomGridTerrainCfg(
                proportion=0.25,
                grid_width=0.35,
                grid_height_range=(0.03, 0.055),
                platform_width=0.8,
            ),
            "stairs": MeshPyramidStairsTerrainCfg(
                proportion=0.25,
                step_height_range=(0.055, 0.085),
                step_width=0.30,
                platform_width=1.6,
                border_width=0.0,
                holes=False,
            ),
        },
    )


MIXED_TERRAIN_CFG = make_mixed_terrain_cfg()


def make_showcase_terrain_cfg() -> TerrainGeneratorCfg:
    """Compact 1 x 4 tile world for human-viewable Newton playback/video.

    Columns are flat / rough / boxes / stairs, so the whole mixed world is
    5 m x 20 m instead of a 5 m x 60 m strip.  This task
    is for playback only; the trained/evaluated tasks use ``make_mixed_terrain_cfg``.
    """
    src = make_mixed_terrain_cfg()
    return TerrainGeneratorCfg(
        size=(5.0, 5.0),
        border_width=0.0,
        num_rows=1,
        num_cols=len(MIXED_TERRAIN_KINDS),
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        curriculum=True,
        color_scheme="height",
        difficulty_range=(0.55, 1.0),
        sub_terrains=src.sub_terrains,
    )


def make_flat_terrain_cfg() -> TerrainGeneratorCfg:
    """Three identical flat tiles, so the flat task shares the generated-terrain path."""
    return TerrainGeneratorCfg(
        size=(5.0, 5.0),
        border_width=0.0,
        num_rows=1,
        num_cols=MIXED_COLUMNS_PER_TERRAIN,
        use_cache=False,
        curriculum=True,
        difficulty_range=(0.55, 1.0),
        sub_terrains={"flat": MeshPlaneTerrainCfg(proportion=1.0)},
    )


@configclass
class Go2GetUpSceneCfg(InteractiveSceneCfg):
    """Terrain, Go2, downward range finder (critic only), contact sensor and light."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=MIXED_TERRAIN_CFG,
        max_init_terrain_level=None,
        collision_group=-1,
        physics_material=sim_utils.PhysxRigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        # Procedural material: no Nucleus/MDL download is required for headless or
        # Newton-GL runs, and it renders reliably on the local machine.
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.30, 0.37, 0.44),
            roughness=0.82,
            metallic=0.0,
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = MISSING

    # 5 x 5 rays, 20 cm apart.  Used only by rewards, termination and the critic;
    # the actor never sees a height map, making the recovery controller blind.
    height_scanner: RayCasterCfg | None = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        update_period=0.02,
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.2, size=(0.8, 0.8)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",
        history_length=3,
        track_air_time=False,
        update_period=0.005,
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=1200.0,
            color=(0.88, 0.94, 1.0),
        ),
    )


@configclass
class Go2GetUpCommandsCfg:
    """No velocity commands: this task is pure self-righting."""


@configclass
class Go2GetUpActionsCfg:
    """12 joint-position increments around the stock standing joint pose."""

    joint_pos = mdp.SmoothJointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.5,
        use_default_offset=True,
        ema_alpha=0.6,
    )


@configclass
class Go2GetUpObservationsCfg:
    """Blind actor with 5-step history; a privileged, noise-free critic."""

    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=base_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        joint_pos = ObsTerm(func=base_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=base_mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 5
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=base_mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=base_mdp.projected_gravity)
        joint_pos = ObsTerm(func=base_mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel)
        actions = ObsTerm(func=base_mdp.last_action)
        base_height = ObsTerm(
            func=mdp.base_height_rel_terrain,
            params={"sensor_name": "height_scanner", "asset_cfg": SceneEntityCfg("robot")},
        )
        base_pos_xy = ObsTerm(func=mdp.base_pos_xy_rel_origin)
        body_contact_forces = ObsTerm(
            func=mdp.body_contact_forces_norm,
            params={"sensor_cfg": SceneEntityCfg("contact_forces")},
        )
        feet_contact = ObsTerm(
            func=mdp.feet_contact_state,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 5
            self.flatten_history_dim = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class Go2GetUpEventsCfg:
    """Startup domain randomization, arbitrary fallen resets and occasional pushes."""

    physics_material = EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.45, 1.35),
            "dynamic_friction_range": (0.35, 1.15),
            "restitution_range": (0.0, 0.08),
            "num_buckets": 64,
        },
    )
    randomize_link_mass = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.88, 1.12),
            "operation": "scale",
        },
    )
    add_base_mass = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-1.5, 1.5),
            "operation": "add",
        },
    )
    base_com = EventTerm(
        func=base_mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.04, 0.04), "y": (-0.04, 0.04), "z": (-0.02, 0.02)},
        },
    )
    reset_pose = EventTerm(
        func=mdp.reset_recovery_pose,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "difficulty": 0.0,
            "forced_mode": None,
            "prefer_step": False,
        },
    )
    push_robot = EventTerm(
        func=base_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 8.0),
        params={"velocity_range": {"x": (-0.35, 0.35), "y": (-0.35, 0.35)}},
    )


@configclass
class Go2GetUpRewardsCfg:
    """Fine-tune rewards: recovery progress plus strong smoothness / safety costs."""

    # -- task progress
    upright_orientation = RewTerm(func=mdp.upright_orientation, weight=4.0)
    roll_off_back = RewTerm(
        func=mdp.roll_off_back,
        weight=1.5,
        params={"inverted_threshold": 0.3, "max_ang_vel": 2.0},
    )
    base_height_gated = RewTerm(
        func=mdp.base_height_gated,
        weight=2.5,
        params={"target_height": STANDING_HEIGHT, "std": 0.10, "upright_threshold": 0.5},
    )
    standing_pose_gated = RewTerm(
        func=mdp.standing_pose_gated,
        weight=1.8,
        params={"std": 0.5, "upright_threshold": 0.5},
    )
    four_feet_contact_gated = RewTerm(
        func=mdp.four_feet_contact_gated,
        weight=2.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "upright_threshold": 0.6,
        },
    )
    base_stillness_gated = RewTerm(
        func=mdp.base_stillness_gated,
        weight=3.0,
        params={
            "lin_std": 0.5,
            "ang_std": 1.0,
            "upright_threshold": 0.85,
            "min_height": 0.28,
            "full_height": 0.32,
        },
    )
    stay_close_to_origin = RewTerm(
        func=mdp.stay_close_to_origin_gated,
        weight=0.20,
        params={"std": 1.5, "upright_threshold": 0.5},
    )

    # -- smoothness and hardware safety (always active where appropriate)
    # Fine-tune weights (the first flat stage used gentler versions of these costs).
    joint_power = RewTerm(func=mdp.joint_power_l1, weight=-5.0e-4)
    joint_vel_soft_limit = RewTerm(func=mdp.joint_vel_soft_limit, weight=-0.018, params={"limit": 8.0})
    joint_vel_hard_limit = RewTerm(func=mdp.joint_vel_soft_limit, weight=-0.06, params={"limit": 12.0})
    torque_soft_limit = RewTerm(func=mdp.applied_torque_soft_limit, weight=-0.08, params={"ratio": 0.75})
    dof_torques_l2 = RewTerm(func=base_mdp.joint_torques_l2, weight=-2.0e-4)
    dof_acc_l2 = RewTerm(func=base_mdp.joint_acc_l2, weight=-2.0e-7)
    action_rate_l2 = RewTerm(func=base_mdp.action_rate_l2, weight=-0.025)
    action_acc_l2 = RewTerm(func=mdp.ActionAccL2, weight=-0.008)
    torque_rate_l2 = RewTerm(func=mdp.TorqueRateL2, weight=-5.0e-5)
    dof_pos_limits = RewTerm(func=base_mdp.joint_pos_limits, weight=-2.0)
    base_ang_vel_l2 = RewTerm(func=mdp.base_ang_vel_l2, weight=-0.15)
    base_ang_vel_soft_limit = RewTerm(func=mdp.base_ang_vel_soft_limit, weight=-0.30, params={"threshold": 2.5})
    base_impact = RewTerm(
        func=mdp.contact_impact_penalty,
        weight=-0.6,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "force_threshold": 60.0},
    )
    limb_impact = RewTerm(
        func=mdp.contact_impact_penalty,
        weight=-0.4,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_hip|.*_thigh|.*_calf"),
            "force_threshold": 60.0,
        },
    )
    feet_impact = RewTerm(
        func=mdp.contact_impact_penalty,
        weight=-0.4,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"), "force_threshold": 120.0},
    )

    # -- posture / calmness once upright
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts_gated,
        weight=-3.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base|.*_hip|.*_thigh|.*_calf"),
            "threshold": 1.0,
            "upright_threshold": 0.4,
        },
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble_gated,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "ratio": 4.0,
            "force_threshold": 1.0,
            "upright_threshold": 0.5,
        },
    )
    standing_base_vel_l2 = RewTerm(
        func=mdp.standing_base_vel_l2_gated,
        weight=-0.5,
        params={"ang_vel_scale": 0.25, "upright_threshold": 0.85, "min_height": 0.28, "full_height": 0.32},
    )
    standing_joint_vel_l2 = RewTerm(
        func=mdp.standing_joint_vel_l2_gated,
        weight=-0.10,
        params={"upright_threshold": 0.85, "min_height": 0.28, "full_height": 0.32},
    )
    not_standing = RewTerm(
        func=mdp.not_standing_penalty,
        weight=-0.10,
        params={"upright_threshold": 0.7, "min_height": 0.25, "full_height": 0.32},
    )


@configclass
class Go2GetUpFlatRewardsCfg(Go2GetUpRewardsCfg):
    """Stage-1 flat rewards with lighter smoothness costs for faster skill acquisition.

    These are the weights used to obtain the public flat-stage checkpoint.  Once the
    robot can roll off its back and stand on the flat plane, ``Go2-GetUp-Mixed``
    switches to the stronger :class:`Go2GetUpRewardsCfg` costs for the gentle,
    multi-terrain fine-tune.
    """

    upright_orientation = RewTerm(func=mdp.upright_orientation, weight=4.0)
    four_feet_contact_gated = RewTerm(
        func=mdp.four_feet_contact_gated,
        weight=2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "upright_threshold": 0.6,
        },
    )
    base_stillness_gated = RewTerm(
        func=mdp.base_stillness_gated,
        weight=2.0,
        params={
            "lin_std": 0.5,
            "ang_std": 1.0,
            "upright_threshold": 0.85,
            "min_height": 0.28,
            "full_height": 0.32,
        },
    )
    standing_pose_gated = RewTerm(
        func=mdp.standing_pose_gated,
        weight=1.5,
        params={"std": 0.5, "upright_threshold": 0.5},
    )
    joint_power = RewTerm(func=mdp.joint_power_l1, weight=-2.5e-4)
    joint_vel_soft_limit = RewTerm(func=mdp.joint_vel_soft_limit, weight=-0.005, params={"limit": 8.0})
    joint_vel_hard_limit = None
    torque_soft_limit = RewTerm(func=mdp.applied_torque_soft_limit, weight=-0.025, params={"ratio": 0.75})
    dof_torques_l2 = RewTerm(func=base_mdp.joint_torques_l2, weight=-1.0e-4)
    dof_acc_l2 = RewTerm(func=base_mdp.joint_acc_l2, weight=-2.5e-8)
    action_rate_l2 = RewTerm(func=base_mdp.action_rate_l2, weight=-0.008)
    action_acc_l2 = RewTerm(func=mdp.ActionAccL2, weight=-0.0025)
    torque_rate_l2 = RewTerm(func=mdp.TorqueRateL2, weight=-1.5e-5)
    base_ang_vel_l2 = RewTerm(func=mdp.base_ang_vel_l2, weight=-0.03)
    base_ang_vel_soft_limit = None
    base_impact = RewTerm(
        func=mdp.contact_impact_penalty,
        weight=-0.25,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "force_threshold": 60.0},
    )
    limb_impact = RewTerm(
        func=mdp.contact_impact_penalty,
        weight=-0.20,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_hip|.*_thigh|.*_calf"),
            "force_threshold": 60.0,
        },
    )
    feet_impact = RewTerm(
        func=mdp.contact_impact_penalty,
        weight=-0.20,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"), "force_threshold": 120.0},
    )
    not_standing = RewTerm(
        func=mdp.not_standing_penalty,
        weight=-0.25,
        params={"upright_threshold": 0.7, "min_height": 0.25, "full_height": 0.32},
    )


@configclass
class Go2GetUpSlowRewardsCfg(Go2GetUpRewardsCfg):
    """Rewards for the deliberately slower recovery fine-tune.

    Time pressure is removed, and over-speed motion is both penalised smoothly and
    rejected by :class:`mdp.SpeedLimitTermination`.  Everything else keeps the
    proven balanced rewards from the final Go2-getup policy.
    """

    base_stillness_gated = RewTerm(
        func=mdp.base_stillness_gated,
        weight=4.0,
        params={
            "lin_std": 0.5,
            "ang_std": 1.0,
            "upright_threshold": 0.85,
            "min_height": 0.28,
            "full_height": 0.32,
        },
    )
    base_ang_vel_l2 = RewTerm(func=mdp.base_ang_vel_l2, weight=-0.20)
    base_ang_vel_soft_limit = RewTerm(func=mdp.base_ang_vel_soft_limit, weight=-0.50, params={"threshold": 2.5})
    joint_vel_soft_limit = RewTerm(func=mdp.joint_vel_soft_limit, weight=-0.020, params={"limit": 6.0})
    joint_vel_hard_limit = RewTerm(func=mdp.joint_vel_soft_limit, weight=-0.10, params={"limit": 10.0})
    action_rate_l2 = RewTerm(func=base_mdp.action_rate_l2, weight=-0.040)
    action_acc_l2 = RewTerm(func=mdp.ActionAccL2, weight=-0.012)
    not_standing = RewTerm(
        func=mdp.not_standing_penalty,
        weight=0.0,
        params={"upright_threshold": 0.7, "min_height": 0.25, "full_height": 0.32},
    )


@configclass
class Go2GetUpTerminationsCfg:
    """Timeout plus a success truncation after a sustained calm stance."""

    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    recovered_stable = DoneTerm(
        func=mdp.StableStandingTermination,
        time_out=True,
        params={
            # Training-only *structural* recovery gate.  It must fire under PPO's
            # stochastic exploration noise, otherwise no sampled episode ever
            # succeeds and the reset curriculum cannot advance.  A noisy Gaussian
            # policy keeps the base jittery even when upright on all four feet, so
            # calmness is handled by the reward terms, not by this gate.
            # Evaluation uses strict fixed calmness criteria and disables this term
            # (see scripts/evaluate.py).
            "duration_s": 0.30,
            "upright_threshold": 0.90,
            "min_height": 0.25,
            "max_height": 0.46,
            "max_lin_vel": 1.2,
            "max_ang_vel": 20.0,
            "max_joint_rms_vel": 40.0,
            "foot_force_threshold": 1.0,
            "min_contact_feet": 3,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "height_sensor_name": "height_scanner",
        },
    )


@configclass
class Go2GetUpCurriculumCfg:
    reset_difficulty: CurrTerm | None = CurrTerm(
        func=mdp.RecoveryDifficultyCurriculum,
        params={
            "event_term_name": "reset_pose",
            "termination_term_name": "recovered_stable",
            "up_threshold": 0.65,
            "down_threshold": 0.30,
            "step_up": 0.05,
            "step_down": 0.02,
            "min_difficulty": 0.0,
            "max_difficulty": 1.0,
            "window_size": 4096,
            "min_env_steps_between_raises": 600,
        },
    )


GETUP_SIM_CFG = SimulationCfg(
    dt=0.005,
    render_interval=4,
    physics=Go2GetUpPhysicsCfg(),
    use_newton_actuators=True,
)


@configclass
class Go2GetUpEnvCfg(ManagerBasedRLEnvCfg):
    """Base training configuration with the easy-to-hard curriculum enabled."""

    sim: SimulationCfg = GETUP_SIM_CFG
    decimation: int = 4
    episode_length_s: float = 6.5

    scene: Go2GetUpSceneCfg = Go2GetUpSceneCfg(num_envs=4096, env_spacing=3.0)
    observations: Go2GetUpObservationsCfg = Go2GetUpObservationsCfg()
    actions: Go2GetUpActionsCfg = Go2GetUpActionsCfg()
    commands: Go2GetUpCommandsCfg = Go2GetUpCommandsCfg()
    rewards: Go2GetUpRewardsCfg = Go2GetUpRewardsCfg()
    terminations: Go2GetUpTerminationsCfg = Go2GetUpTerminationsCfg()
    events: Go2GetUpEventsCfg = Go2GetUpEventsCfg()
    curriculum: Go2GetUpCurriculumCfg = Go2GetUpCurriculumCfg()

    def __post_init__(self):
        self.scene.robot = make_go2_cfg()
        if self.scene.terrain is not None and self.scene.terrain.physics_material is not None:
            self.sim.physics_material = self.scene.terrain.physics_material
        # Optional ablation override for the deployable action low-pass filter.
        # 1.0 disables smoothing; the default 0.6 is a deliberately mild filter
        # (alpha=0.35 was tested and slowed rollover learning without enough benefit).
        alpha = os.environ.get("GO2_GETUP_EMA_ALPHA")
        if alpha:
            self.actions.joint_pos.ema_alpha = float(alpha)
        action_scale = os.environ.get("GO2_GETUP_ACTION_SCALE")
        if action_scale:
            self.actions.joint_pos.scale = float(action_scale)
        # Optional training start override (e.g. resume terrain transfer at 0.5):
        # GO2_GETUP_INITIAL_DIFFICULTY=0.5.  The curriculum never drops below it.
        start = os.environ.get("GO2_GETUP_INITIAL_DIFFICULTY")
        if start is not None and self.curriculum.reset_difficulty is not None:
            d0 = float(max(0.0, min(1.0, float(start))))
            self.events.reset_pose.params["difficulty"] = d0
            self.curriculum.reset_difficulty.params["min_difficulty"] = d0

    def eval_mode(self) -> None:
        """Turn off training-only shortcuts/noise; keep a fixed 8+ s evaluation horizon."""
        for group_name in ("policy", "critic"):
            group = getattr(self.observations, group_name)
            if hasattr(group, "enable_corruption"):
                group.enable_corruption = False
        self.events.push_robot = None
        self.events.reset_pose.params["difficulty"] = 1.0
        self.events.reset_pose.params["forced_mode"] = None
        self.events.reset_pose.params["prefer_step"] = False
        self.curriculum.reset_difficulty = None
        self.terminations.recovered_stable = None
        if hasattr(self.terminations, "slow_speed_limit"):
            self.terminations.slow_speed_limit = None
        self.episode_length_s = max(float(self.episode_length_s), 12.0)

    def play_mode(self):
        """Interactive playback: full-difficulty starts, no curriculum/noise/pushes."""
        super().play_mode()
        self.scene.num_envs = 12
        self.eval_mode()
        self.episode_length_s = max(float(self.episode_length_s), 12.0)


@configclass
class Go2GetUpMixedEnvCfg(Go2GetUpEnvCfg):
    """All-terrain curriculum task: easy-to-hard pose/joint curriculum + strong smoothness."""


@configclass
class Go2GetUpMixedFullEnvCfg(Go2GetUpMixedEnvCfg):
    """Full-difficulty mixed-terrain fine-tuning task (fixed difficulty 1.0, no curriculum).

    Use this after a curriculum run has reached a strong policy and you want to
    spend samples only on the hardest mixture and the smoothness costs.
    """

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_pose.params["difficulty"] = 1.0
        self.curriculum.reset_difficulty = None


@configclass
class Go2GetUpSlowEnvCfg(Go2GetUpMixedFullEnvCfg):
    """Slow-recovery fine-tune: full-difficulty mixed terrain with speed-cap failure.

    Starting from a fast checkpoint, episodes terminate as failures whenever the
    base angular speed exceeds 4.5 rad/s or any joint exceeds 22 rad/s after a
    three-step post-reset grace.  Re-trained with 4096 envs and a fresh optimizer.
    """

    rewards: Go2GetUpSlowRewardsCfg = Go2GetUpSlowRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 6.5
        self.terminations.slow_speed_limit = DoneTerm(
            func=mdp.SpeedLimitTermination,
            time_out=False,
            params={
                "max_base_ang_vel": 4.5,
                "max_joint_vel": 22.0,
                "grace_steps": 3,
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )


@configclass
class Go2GetUpShowcaseEnvCfg(Go2GetUpMixedEnvCfg):
    """Compact-world playback-only variant used for the demo video."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = make_showcase_terrain_cfg()
        # Registered by default only for this showcase task.  A close diagonal camera
        # and a dark background make the 15 m x 20 m mixed terrain readable at 1080p.
        from isaaclab.visualizers import VisualizerCfg
        from isaaclab.visualizers.visualizer_cfg import WindowCfg
        from isaaclab_visualizers.newton import NewtonGLBackendCfg

        self.sim.visualizer_cfgs = VisualizerCfg(
            backend=NewtonGLBackendCfg(
                enable_sky=False,
                enable_shadows=True,
                enable_picking=False,
                show_joints=False,
            ),
            headless=True,
            eye=(10.5, -12.5, 8.0),
            lookat=(0.0, -0.5, 0.15),
            focal_length=30.0,
            background_color=(0.045, 0.065, 0.095),
            window=WindowCfg(size=(1600, 900), fps=50.0),
        )

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = 8


@configclass
class Go2GetUpFlatEnvCfg(Go2GetUpEnvCfg):
    """Stage-1 flat-plane variant sharing all MDP terms with the mixed task."""

    rewards: Go2GetUpFlatRewardsCfg = Go2GetUpFlatRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # A generated flat mesh avoids the ground-plane USD asset and exercises the
        # exact same terrain importer, reset placement and local-height code as the
        # mixed task.  All three columns are flat (col // 3 == 0).
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = make_flat_terrain_cfg()
        self.scene.terrain.max_init_terrain_level = None
        self.scene.env_spacing = 3.0
        # The skill-acquisition stage deliberately uses unfiltered joint targets;
        # the mixed fine-tune switches on the mild deployable output filter (0.6).
        self.actions.joint_pos.ema_alpha = 1.0
