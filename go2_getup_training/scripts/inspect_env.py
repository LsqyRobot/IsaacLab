"""Small diagnostic: build an env, reset it, print shapes/state and time random steps."""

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
from go2_getup.mdp.utils import local_ground_height, relative_height  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="Go2-GetUp-Mixed")
    parser.add_argument("--num_envs", type=int, default=96)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--forced_mode", default=None)
    parser.add_argument("--difficulty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=17)
    add_launcher_args(parser)
    args_cli, remaining = setup_preset_cli(parser)
    set_hydra_args(remaining)

    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.eval_mode()
    env_cfg.events.reset_pose.params["difficulty"] = args_cli.difficulty
    env_cfg.seed = args_cli.seed
    env_cfg.events.reset_pose.params["forced_mode"] = args_cli.forced_mode
    env_cfg.events.reset_pose.params["prefer_step"] = True

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as stack:
        env = gym.make(args_cli.task, cfg=env_cfg)
        stack.callback(lambda: close_env(env))
        obs, _ = env.reset()
        unwrapped = env.unwrapped
        robot = unwrapped.scene["robot"]
        sn = getattr(unwrapped, "step_dt", 0.02)
        policy_obs = unwrapped.observation_manager.compute_group("policy")
        critic_obs = unwrapped.observation_manager.compute_group("critic")
        print(f"task={args_cli.task} envs={env_cfg.scene.num_envs} step_dt={sn}")
        print("obs policy:", tuple(policy_obs.shape), "critic:", tuple(critic_obs.shape))
        print("action dim:", unwrapped.action_manager.total_action_dim)
        print("joint names:", robot.joint_names)
        print("body names:", robot.body_names)
        print("terrain cols:", unwrapped.scene.terrain.terrain_types[:12].tolist())
        gz = robot.data.projected_gravity_b.torch[:, 2]
        print("initial gravity z min/mean/max:", gz.min().item(), gz.mean().item(), gz.max().item())
        print("initial root z rel origin min/max:", (robot.data.root_pos_w.torch[:, 2] - unwrapped.scene.env_origins[:, 2]).min().item(), (robot.data.root_pos_w.torch[:, 2] - unwrapped.scene.env_origins[:, 2]).max().item())
        h = relative_height(unwrapped)
        print("initial local height min/mean/max:", h.min().item(), h.mean().item(), h.max().item())
        print("ground scanner height min/max:", local_ground_height(unwrapped).min().item(), local_ground_height(unwrapped).max().item())
        joint_err = (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch).abs()
        print("initial joint deviation mean/max:", joint_err.mean().item(), joint_err.max().item())

        gen = torch.Generator(device=unwrapped.device).manual_seed(123)
        t0 = time.perf_counter()
        actions = torch.zeros((env_cfg.scene.num_envs, unwrapped.action_manager.total_action_dim), device=unwrapped.device)
        for _ in range(args_cli.steps):
            actions.uniform_(-0.3, 0.3, generator=gen)
            env.step(actions)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(f"random steps={args_cli.steps} wall={dt:.3f}s total_steps/s={args_cli.steps*env_cfg.scene.num_envs/dt:.0f}")
        for name, tensor in (
            ("root_pos", robot.data.root_pos_w.torch),
            ("root_lin_vel", robot.data.root_lin_vel_w.torch),
            ("root_ang_vel", robot.data.root_ang_vel_w.torch),
            ("joint_pos", robot.data.joint_pos.torch),
            ("joint_vel", robot.data.joint_vel.torch),
        ):
            print(f"{name}: finite={bool(torch.isfinite(tensor).all())} absmax={tensor.abs().max().item():.3f}")


if __name__ == "__main__":
    main()
