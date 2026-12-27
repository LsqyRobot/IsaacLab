"""Diagnostic: when do the largest base/joint speeds occur during a rollout?"""

from __future__ import annotations

import argparse
import contextlib

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import configure_rsl_rl_env_cfg, create_rsl_rl_runner, wrap_rsl_rl_env  # noqa: E402
from isaaclab_rl.entrypoints.common import close_env, set_hydra_args  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli  # noqa: E402

import go2_getup  # noqa: E402, F401
from go2_getup.mdp.events import MIXED_COLUMNS_PER_TERRAIN, MIXED_TERRAIN_KINDS  # noqa: E402


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_envs", type=int, default=384)
    parser.add_argument("--cases", nargs="+", default=["flat:back", "stairs:falling", "flat:prone"])
    parser.add_argument("--settle_steps", type=int, default=0)
    add_launcher_args(parser)
    args, remaining = setup_preset_cli(parser)
    set_hydra_args(remaining)
    cfg, agent_cfg = resolve_task_config("Go2-GetUp-Mixed", "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.eval_mode()
    cfg.episode_length_s = 12.0
    configure_rsl_rl_env_cfg(cfg, agent_cfg, inference=True)
    with launch_simulation(cfg, args), contextlib.ExitStack() as stack:
        base = gym.make("Go2-GetUp-Mixed", cfg=cfg)
        stack.callback(lambda: close_env(base))
        env = wrap_rsl_rl_env(base, agent_cfg)
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None, inference=True)
        runner.load(args.checkpoint, map_location=agent_cfg.device)
        policy = runner.get_inference_policy(device=agent_cfg.device)
        u = env.unwrapped
        terrain = u.scene.terrain
        robot = u.scene["robot"]
        contact = u.scene.sensors["contact_forces"]
        n = u.num_envs
        dt = u.step_dt
        for case in args.cases:
            tname, mode = case.split(":")
            k = list(MIXED_TERRAIN_KINDS).index(tname)
            cols = torch.arange(n, device=u.device) % MIXED_COLUMNS_PER_TERRAIN + k * MIXED_COLUMNS_PER_TERRAIN
            terrain.terrain_types.copy_(cols)
            terrain.env_origins.copy_(terrain.terrain_origins[0, cols])
            cfg.events.reset_pose.params.update(difficulty=1.0, forced_mode=mode, prefer_step=True)
            obs, _ = env.reset()
            if hasattr(policy, "reset"):
                policy.reset(torch.ones(n, dtype=torch.bool, device=u.device))
            for _ in range(args.settle_steps):
                # Hold the default joint targets (zero policy action) while the fall settles.
                obs, _, dones, _ = env.step(torch.zeros((n, u.action_manager.total_action_dim), device=u.device))
                if hasattr(policy, "reset"):
                    policy.reset(dones)
            jpeak = torch.zeros(n, device=u.device)
            jstep = torch.zeros(n, dtype=torch.long, device=u.device)
            apeak = torch.zeros(n, device=u.device)
            astep = torch.zeros(n, dtype=torch.long, device=u.device)
            for step in range(1, 301):
                obs, _, dones, _ = env.step(policy(obs))
                if hasattr(policy, "reset"):
                    policy.reset(dones)
                jv = torch.abs(robot.data.joint_vel.torch).amax(dim=1)
                av = torch.linalg.norm(robot.data.root_ang_vel_b.torch, dim=1)
                better = jv > jpeak
                jpeak = torch.where(better, jv, jpeak)
                jstep = torch.where(better, torch.full_like(jstep, step), jstep)
                better = av > apeak
                apeak = torch.where(better, av, apeak)
                astep = torch.where(better, torch.full_like(astep, step), astep)
            early_j = (jstep <= 10).float().mean().item() * 100
            early_a = (astep <= 10).float().mean().item() * 100
            print(f"CASE {case} n={n}")
            for name, peak, st in (("joint_vel", jpeak, jstep), ("ang_vel", apeak, astep)):
                t = st.float() * dt
                print(
                    f"  {name}: peak p50={torch.quantile(peak, .5).item():.2f} p95={torch.quantile(peak, .95).item():.2f} "
                    f"| peak_time p50={torch.median(t).item():.2f}s p90={torch.quantile(t, .9).item():.2f}s "
                    f"| peak in first 0.2s={100 * ((st <= 10).float().mean().item()):.1f}%"
                )


if __name__ == "__main__":
    main()
