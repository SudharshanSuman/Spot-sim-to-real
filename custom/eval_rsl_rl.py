"""Evaluate an RSL-RL checkpoint: tracking error and falls, first episode of each environment."""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import os

import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.envs import DirectMARLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.math import quat_apply_inverse, yaw_quat
from isaaclab.utils.seed import configure_seed
from isaaclab.utils.string import list_intersection

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path, resolve_task_config, setup_preset_cli

from ...rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)
from ..common import (
    add_common_play_args,
    apply_env_overrides,
    close_env,
    create_isaaclab_env,
    enable_cameras_for_video,
    pre_launch_video_config,
    set_hydra_args,
    show_run_summary,
    startup_screen,
)
from . import cli_args_rsl_rl as cli_args

with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401


def _parse_args(argv):
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint of an RL agent from RSL-RL.")
    add_common_play_args(parser, agent_default="rsl_rl_cfg_entry_point", agent_help="RL agent config entry point.")
    parser.add_argument("--results_dir", default="results")
    cli_args.add_rsl_rl_args(parser)
    add_launcher_args(parser)
    remaining_args_env_registration = cli_args.register_external_tasks(argv)
    args_cli, remaining_args = setup_preset_cli(parser, argv)
    enable_cameras_for_video(args_cli)
    set_hydra_args(list_intersection(remaining_args, remaining_args_env_registration))
    return args_cli


def run(argv):
    args_cli = _parse_args(argv)
    installed_version = check_rsl_rl_version()
    with startup_screen(args_cli, num_stages=3) as screen:
        env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=not args_cli.train_env_cfg)
        pre_launch_video_config(env_cfg, args_cli)
        show_run_summary(screen, args_cli, env_cfg, library="rsl_rl", action="play")
        screen.stage("Launching simulation")
        with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
            agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
            agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
            apply_env_overrides(args_cli, env_cfg)
            env_cfg.seed = agent_cfg.seed

            resume_path = retrieve_file_path(args_cli.checkpoint)
            screen.stage("Creating environment")
            env = create_isaaclab_env(
                args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=isinstance(env_cfg, DirectMARLEnvCfg)
            )
            cleanup.callback(lambda: close_env(env))

            screen.stage("Loading policy")
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            print(f"[INFO]: Loading model checkpoint from: {resume_path}")
            runner = create_rsl_rl_runner(env, agent_cfg)
            if args_cli.deterministic:
                configure_seed(env_cfg.seed, torch_deterministic=True)
            runner.load(resume_path)
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            screen.close()

            obs = env.get_observations()
            base = env.unwrapped
            dev = base.device
            n = base.num_envs
            robot = base.scene["robot"]
            max_steps = int(base.max_episode_length)
            step_dt = float(base.step_dt)
            terrain = getattr(base.scene, "terrain", None)
            terrain_levels = getattr(terrain, "terrain_levels", None)
            terrain_types = getattr(terrain, "terrain_types", None)
            z = lambda: torch.zeros(n, device=dev)  # noqa: E731
            lin_sum, yaw_sum, cmd_sum, alive_steps = z(), z(), z(), z()
            ep_len = torch.zeros(n, dtype=torch.long, device=dev)
            recorded = torch.zeros(n, dtype=torch.bool, device=dev)
            rows = []

            for _ in range(max_steps + 5):
                with torch.inference_mode():
                    obs, _, dones, extras = env.step(policy(obs))
                    policy.reset(dones)
                    done = dones.bool()
                    cmd = base.command_manager.get_command("base_velocity")
                    vel_yaw = quat_apply_inverse(
                        yaw_quat(robot.data.root_quat_w.torch), robot.data.root_lin_vel_w.torch[:, :3]
                    )
                    lin_err = torch.linalg.norm(cmd[:, :2] - vel_yaw[:, :2], dim=1)
                    yaw_err = torch.abs(cmd[:, 2] - robot.data.root_ang_vel_w.torch[:, 2])
                    cmd_speed = torch.linalg.norm(cmd[:, :2], dim=1)
                    track = (~done) & (~recorded)
                    lin_sum += lin_err * track
                    yaw_sum += yaw_err * track
                    cmd_sum += cmd_speed * track
                    alive_steps += track.float()
                    ep_len += (~recorded).long()
                    time_outs = extras.get("time_outs", None)
                    if time_outs is None:
                        time_outs = base.termination_manager.time_outs
                    finished = done & (~recorded)
                    for i in torch.nonzero(finished).flatten().tolist():
                        steps = max(float(alive_steps[i]), 1.0)
                        fell = not bool(time_outs[i])
                        rows.append(
                            {
                                "episode": len(rows) + 1,
                                "steps": int(ep_len[i]),
                                "seconds": round(int(ep_len[i]) * step_dt, 2),
                                "success": int(not fell),
                                "reached_full_limit": int(int(ep_len[i]) >= max_steps),
                                "mean_lin_vel_err_mps": float(lin_sum[i]) / steps,
                                "mean_yaw_rate_err_radps": float(yaw_sum[i]) / steps,
                                "mean_cmd_speed_mps": float(cmd_sum[i]) / steps,
                                "terrain_level": (
                                    int(terrain_levels[i].item()) if terrain_levels is not None else -1
                                ),
                                "terrain_column": (
                                    int(terrain_types[i].item()) if terrain_types is not None else -1
                                ),
                            }
                        )
                    recorded |= finished
                if bool(recorded.all()):
                    break

            os.makedirs(args_cli.results_dir, exist_ok=True)
            path = os.path.join(args_cli.results_dir, f"eval_{datetime.date.today():%Y%m%d}.csv")
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

            t = lambda key: torch.tensor([r[key] for r in rows], dtype=torch.float32)  # noqa: E731
            print(f"\n[EVAL] checkpoint: {resume_path}")
            print(f"[EVAL] episodes recorded: {len(rows)} of {n} environments")
            print(f"[EVAL] success rate (no body/leg contact): {t('success').mean().item():.3f}")
            print(f"[EVAL] reached full {max_steps * step_dt:.0f}s: {t('reached_full_limit').mean().item():.3f}")
            for key in ("mean_lin_vel_err_mps", "mean_yaw_rate_err_radps"):
                v = t(key)
                print(f"[EVAL] {key}: mean {v.mean().item():.4f}  std {v.std().item():.4f}")
            print(f"[EVAL] saved: {os.path.abspath(path)}")


if __name__ == "__main__":
    import sys

    run(sys.argv[1:])
