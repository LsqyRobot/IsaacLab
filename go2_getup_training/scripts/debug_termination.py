"""Diagnostic: verify that the success truncation fires under a known-good checkpoint."""

from __future__ import annotations

import argparse
import contextlib

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import wrap_rsl_rl_env  # noqa: E402
from isaaclab_rl.entrypoints.common import close_env, set_hydra_args  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli  # noqa: E402

import go2_getup  # noqa: E402, F401
from go2_getup.mdp.utils import foot_contact_states, relative_height, upright_gate  # noqa: E402


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--mode", default="prone")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--action_std", type=float, default=0.0)
    parser.add_argument("--difficulty", type=float, default=1.0)
    add_launcher_args(parser)
    args, remaining = setup_preset_cli(parser)
    set_hydra_args(remaining)
    cfg, agent_cfg = resolve_task_config("Go2-GetUp-Flat", "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.curriculum.reset_difficulty = None
    forced = None if args.mode == "none" else args.mode
    cfg.events.reset_pose.params.update(difficulty=args.difficulty, forced_mode=forced, prefer_step=False)
    cfg.events.push_robot = None
    cfg.observations.policy.enable_corruption = False
    cfg.episode_length_s = 20.0
    with launch_simulation(cfg, args), contextlib.ExitStack() as stack:
        base = gym.make("Go2-GetUp-Flat", cfg=cfg)
        stack.callback(lambda: close_env(base))
        env = wrap_rsl_rl_env(base, agent_cfg)
        from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner

        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None, inference=True)
        runner.load(args.checkpoint, map_location=agent_cfg.device)
        policy = runner.get_inference_policy(device=agent_cfg.device)
        obs, _ = env.reset()
        u = env.unwrapped
        robot = u.scene["robot"]
        term = u.termination_manager
        term_func = term.get_term_cfg("recovered_stable").func
        print("term_func type", type(term_func), "has hold", hasattr(term_func, "_hold_time"))
        sensor_cfg = SceneEntityCfg("contact_forces", body_names=".*_foot")
        sensor_cfg.resolve(u.scene)
        print("resolved foot ids:", sensor_cfg.body_ids, "sensor foot ids", u.scene.sensors["contact_forces"].find_bodies(".*_foot"))
        total_done = 0
        total_stable = 0
        for step in range(1, args.steps + 1):
            action = policy(obs)
            if args.action_std > 0.0:
                action = action + args.action_std * torch.randn_like(action)
            obs, _, dones, extras = env.step(action)
            if hasattr(policy, "reset"):
                policy.reset(dones)
            stable = term.get_term("recovered_stable")
            total_stable += int(stable.sum().item())
            total_done += int(dones.bool().sum().item())
            if step % 20 == 0 or int(stable.sum()) > 0:
                ug = upright_gate(u, 0.92)
                h = relative_height(u)
                feet = foot_contact_states(u, sensor_cfg, threshold=1.0, use_history=True)
                lin = torch.linalg.norm(robot.data.root_lin_vel_b.torch, dim=1)
                ang = torch.linalg.norm(robot.data.root_ang_vel_b.torch, dim=1)
                jr = torch.sqrt(torch.mean(robot.data.joint_vel.torch**2, dim=1))
                hold = term_func._hold_time if hasattr(term_func, "_hold_time") else None
                print(
                    f"step={step} stable={int(stable.sum())} done_total={total_done} stable_total={total_stable} "
                    f"ug>0={int((ug>0).sum())} h_ok={int(((h>=.26)&(h<=.44)).sum())} "
                    f"all4={int(torch.all(feet,dim=1).sum())} feet_frac_mean={feet.float().mean().item():.3f} "
                    f"lin_ok={int((lin<.35).sum())} ang_ok={int((ang<.65).sum())} jr_ok={int((jr<2).sum())} "
                    f"hold_max={(float(hold.max()) if hold is not None else -1):.3f}"
                )
        print("FINAL total_done", total_done, "total_stable", total_stable)


if __name__ == "__main__":
    main()
