"""Unitree Go2 setup used by the self-righting task.

The stock Go2 USD has full collision geometry on the trunk and legs.  The locomotion
tasks switch to the "minimal" collider variant, which is not appropriate for rolling
over and getting up.  Here the full colliders and self collisions are kept enabled.
"""

from __future__ import annotations

from pathlib import Path

from isaaclab.assets import ArticulationCfg
from isaaclab.utils import clone
from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG

GO2_USD_PATH = Path(__file__).resolve().parents[1] / "assets" / "unitree_go2" / "go2.usd"
"""Vendored copy of the official Go2 USD referenced by the stock asset config."""

STANDING_HEIGHT = 0.34
"""Nominal base-link height above the supporting surface at the default joint pose [m]."""


def make_go2_cfg(self_collision: bool = True, minimal_colliders: bool = False) -> ArticulationCfg:
    """Return an independent Go2 config with full colliders and self collisions."""
    cfg = clone(UNITREE_GO2_CFG)
    cfg.prim_path = "{ENV_REGEX_NS}/Robot"
    # Use the vendored USD so runs do not depend on a Nucleus cache or network
    # (the stock asset URL would otherwise be localized on every fresh machine).
    cfg.spawn.usd_path = GO2_USD_PATH.as_posix()
    cfg.joint_ordering = "physx"
    cfg.body_ordering = "physx"
    cfg.spawn.articulation_props = [
        PhysxArticulationCfg(
            enabled_self_collisions=self_collision,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
        NewtonArticulationCfg(self_collision_enabled=self_collision),
    ]
    if minimal_colliders:
        cfg.spawn.variants = {"Colliders": "minimal"}
    cfg.init_state.pos = (0.0, 0.0, STANDING_HEIGHT)
    cfg.init_state.rot = (0.0, 0.0, 0.0, 1.0)  # XYZW identity quaternion in Isaac Lab 3.1.
    return cfg
