"""Cause-isolation benchmark for environment throughput (development diagnostic)."""

from __future__ import annotations

import argparse
import contextlib
import time

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab_rl.entrypoints.common import close_env, set_hydra_args  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli  # noqa: E402

import go2_getup  # noqa: E402, F401
from go2_getup.robot import make_go2_cfg  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="Go2-GetUp-Flat")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--measure_rewards", action="store_true")
    add_launcher_args(parser)
    args, remaining = setup_preset_cli(parser)
    set_hydra_args(remaining)

    cfg, _ = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.eval_mode()
    cfg.seed = args.seed
    if args.variant == "no_self":
        cfg.scene.robot = make_go2_cfg(self_collision=False)
    elif args.variant == "minimal":
        cfg.scene.robot = make_go2_cfg(self_collision=False, minimal_colliders=True)
    elif args.variant == "no_scanner":
        cfg.scene.height_scanner = None
    elif args.variant == "standing_reset":
        cfg.events.reset_pose.params["forced_mode"] = "standing"
    elif args.variant == "few_rewards":
        for name in list(vars(cfg.rewards).keys()):
            if name not in (
                "upright_orientation",
                "base_height_gated",
                "base_stillness_gated",
                "four_feet_contact_gated",
                "action_rate_l2",
                "dof_acc_l2",
                "not_standing",
            ):
                setattr(cfg.rewards, name, None)
    elif args.variant == "no_termination":
        cfg.terminations.recovered_stable = None
    elif args.variant == "python_actuators":
        cfg.sim.use_newton_actuators = False
    elif args.variant != "baseline":
        raise ValueError(args.variant)

    with launch_simulation(cfg, args), contextlib.ExitStack() as stack:
        env = gym.make(args.task, cfg=cfg)
        stack.callback(lambda: close_env(env))
        env.reset()
        u = env.unwrapped
        actions = torch.zeros((cfg.scene.num_envs, u.action_manager.total_action_dim), device=u.device)
        # Warm-up a few steps (graph/kernels/per-step allocations).
        for _ in range(3):
            env.step(actions)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.steps):
            env.step(actions)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        print(
            f"BENCH variant={args.variant} task={args.task} envs={args.num_envs} steps={args.steps} "
            f"wall={elapsed:.3f}s ms/step={elapsed / args.steps * 1000:.1f} "
            f"env_steps_per_s={args.steps * args.num_envs / elapsed:.0f}"
        )


if __name__ == "__main__":
    main()
