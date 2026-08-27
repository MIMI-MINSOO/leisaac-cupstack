# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Stage-rate evaluator for the CupStack v3 reward redesign.

Independent of the reward/training logic: reads env state directly each step (via the same
grasp_candidate_state/secure_grasp_state/safe_clearance_state/xy_aligned_state/marker_in_cup
predicates mdp/rewards.py and mdp/terminations.py use, imported rather than redefined, so stage
definitions here can never drift from what the reward actually optimizes for) and tracks, per
episode, whether each task stage was ever reached and how many steps it took:

    reach -> secure_grasp -> safe_lift -> above_cup -> insertion -> success

`Episode_Reward/*` (skrl/TensorBoard) is a horizon-normalized reward sum, not a stage-occurrence
rate, and doesn't tell you *where* a policy is getting stuck -- this does. Works with no
checkpoint (--checkpoint omitted -> uniform random actions, useful as a pipeline/mechanism check)
or with a trained skrl checkpoint (--checkpoint path/to/agent_N.pt -> that policy's actions,
deterministic mean action, no exploration noise).

Stage definitions (see mdp/rewards.py for the exact predicates):
    reach        : jaw-to-marker distance ever < --reach_threshold
    secure_grasp : grasp_candidate AND marker risen resting_z+lift_epsilon, ever True
    safe_lift    : secure_grasp AND safe_clearance (marker_lowest_z clears the cup rim), ever True
    above_cup    : secure_grasp AND safe_clearance AND xy_aligned, ever True (stricter than
                   safe_lift -- also requires being horizontally over the cup)
    insertion    : secure_grasp AND xy_aligned, ever True (does NOT require safe_clearance --
                   matches insertion_progress's gate, since clearance is expected to go False
                   while descending into the cup)
    success      : the `success` termination fired (marker_in_cup), exact -- read directly from
                   `terminated` rather than re-derived, since IsaacLab's TerminationManager
                   already computes it precisely at the moment it happens.

With --tb_log_dir, writes Stage/<name>_rate and Stage/mean_steps_to_<name> scalars via a
SummaryWriter pointed at the SAME directory skrl's own Episode_Reward/*/Episode_Termination/*
write to, so they land on the same TensorBoard dashboard. global_step is parsed from the
checkpoint filename (agent_<timesteps>.pt) so it lines up on the same x-axis as skrl's own plots
(which use raw timesteps, not iterations).
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Stage-rate evaluator for CupStack.")
parser.add_argument("--task", type=str, default="LeIsaac-SO101-CupStack-Rewarded-State-v0", help="Name of the task.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint. Omit for random actions.")
parser.add_argument("--agent", type=str, default="skrl_cfg_entry_point", help="Agent config entry point.")
parser.add_argument("--num_envs", type=int, default=4, help="Number of parallel environments.")
parser.add_argument("--num_episodes", type=int, default=20, help="Stop once this many episodes have completed.")
parser.add_argument(
    "--max_steps", type=int, default=200, help="Hard cap on total env.step() calls, regardless of --num_episodes."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
parser.add_argument("--reach_threshold", type=float, default=0.05, help="Jaw-marker distance counted as 'reached'.")
parser.add_argument(
    "--tb_log_dir", type=str, default=None, help="If set, write Stage/* scalars here (see module docstring)."
)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import re

import gymnasium as gym
import torch

from isaaclab_tasks.utils import parse_env_cfg

import leisaac  # noqa: F401 -- registers LeIsaac-* gym ids
from leisaac.tasks.cup_stack.cup_stack_env_cfg import (
    CUP_HEIGHT,
    GRASP_DIST_THRESHOLD,
    GRASP_GRIPPER_CLOSED_THRESHOLD,
    GRASP_LIFT_EPSILON,
    MARKER_HALF_LENGTH,
    MARKER_RADIUS,
    SAFE_CLEARANCE_MARGIN,
    XY_ALIGN_THRESHOLD,
)
from leisaac.tasks.cup_stack.mdp.rewards import (
    capture_cup_rim_z,
    capture_marker_resting_z,
    safe_clearance_state,
    secure_grasp_state,
    xy_aligned_state,
)

STAGE_NAMES = ["reach", "secure_grasp", "safe_lift", "above_cup", "insertion", "success"]


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
    env_cfg.recorders = {}  # evaluator doesn't need demo recording

    print("[eval] making env...", flush=True)
    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped = raw_env.unwrapped  # direct scene access -- same underlying env regardless of wrapping below
    print(f"[eval] env made (num_envs={unwrapped.num_envs})", flush=True)

    device = unwrapped.device
    marker = unwrapped.scene["marker"]
    ee_frame = unwrapped.scene["ee_frame"]
    num_envs = unwrapped.num_envs
    action_dim = unwrapped.action_space.shape[1]

    agent = None
    if args_cli.checkpoint is not None:
        from skrl.utils.runner.torch import Runner

        from isaaclab_rl.skrl import SkrlVecEnvWrapper
        from isaaclab_tasks.utils import load_cfg_from_registry

        agent_cfg = load_cfg_from_registry(args_cli.task, args_cli.agent)
        agent_cfg["trainer"]["close_environment_at_exit"] = False
        agent_cfg["agent"]["experiment"]["write_interval"] = 0
        agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
        step_env = SkrlVecEnvWrapper(raw_env, ml_framework="torch")
        runner = Runner(step_env, agent_cfg)
        runner.agent.load(args_cli.checkpoint)
        runner.agent.enable_training_mode(False, apply_to_models=True)
        agent = runner.agent
        print(f"[eval] loaded checkpoint: {args_cli.checkpoint}", flush=True)
        obs, _ = step_env.reset()
        states = step_env.state()
    else:
        step_env = unwrapped
        print("[eval] no checkpoint given -- using uniform random actions", flush=True)
        step_env.reset()

    print("[eval] reset done", flush=True)

    def sample_action():
        return torch.empty(num_envs, action_dim, device=device).uniform_(-1.0, 1.0)

    # per-env episode-tracking state
    resting_z = capture_marker_resting_z(unwrapped, torch.arange(num_envs, device=device))
    cup_rim_z = capture_cup_rim_z(unwrapped, torch.arange(num_envs, device=device), CUP_HEIGHT)
    achieved = {name: torch.zeros(num_envs, dtype=torch.bool, device=device) for name in STAGE_NAMES}
    step_of = {name: torch.full((num_envs,), -1, dtype=torch.long, device=device) for name in STAGE_NAMES}
    episode_step_count = torch.zeros(num_envs, dtype=torch.long, device=device)

    results = []

    def finalize_episode(env_ids):
        for i in env_ids.tolist():
            row = {"episode_length": int(episode_step_count[i].item())}
            for name in STAGE_NAMES:
                row[name] = bool(achieved[name][i].item())
                row[f"steps_to_{name}"] = int(step_of[name][i].item())
            results.append(row)

    def reset_tracking(env_ids):
        resting_z[env_ids] = capture_marker_resting_z(unwrapped, env_ids)
        cup_rim_z[env_ids] = capture_cup_rim_z(unwrapped, env_ids, CUP_HEIGHT)
        for name in STAGE_NAMES:
            achieved[name][env_ids] = False
            step_of[name][env_ids] = -1
        episode_step_count[env_ids] = 0

    step = 0
    crashed = False
    try:
        while step < args_cli.max_steps and len(results) < args_cli.num_episodes:
            # --- check stage predicates on CURRENT (pre-step) state ---
            jaw_pos = ee_frame.data.target_pos_w[:, 1, :]
            dist = torch.linalg.vector_norm(marker.data.root_pos_w - jaw_pos, dim=1)
            reach_now = dist < args_cli.reach_threshold

            secure_grasp_now = secure_grasp_state(
                unwrapped, GRASP_DIST_THRESHOLD, GRASP_GRIPPER_CLOSED_THRESHOLD, GRASP_LIFT_EPSILON, resting_z
            )
            safe_clearance_now = safe_clearance_state(
                unwrapped, MARKER_HALF_LENGTH, MARKER_RADIUS, SAFE_CLEARANCE_MARGIN, cup_rim_z
            )
            xy_aligned_now = xy_aligned_state(unwrapped, XY_ALIGN_THRESHOLD)
            safe_lift_now = secure_grasp_now & safe_clearance_now
            above_cup_now = secure_grasp_now & safe_clearance_now & xy_aligned_now
            insertion_now = secure_grasp_now & xy_aligned_now

            now_by_stage = {
                "reach": reach_now,
                "secure_grasp": secure_grasp_now,
                "safe_lift": safe_lift_now,
                "above_cup": above_cup_now,
                "insertion": insertion_now,
            }
            for name, now in now_by_stage.items():
                newly = now & (~achieved[name])
                step_of[name][newly] = episode_step_count[newly]
                achieved[name] |= now

            # --- step (policy action if a checkpoint was loaded, else random) ---
            if agent is not None:
                with torch.inference_mode():
                    raw_actions, outputs = agent.act(obs, states, timestep=step, timesteps=args_cli.max_steps)
                    action = outputs.get("mean_actions", raw_actions)
                obs, rew, terminated, truncated, extras = step_env.step(action)
                states = step_env.state()
            else:
                action = sample_action()
                obs_, rew, terminated, truncated, extras = step_env.step(action)

            # SkrlVecEnvWrapper.step() returns terminated/truncated as (num_envs, 1); the raw
            # ManagerBasedRLEnv returns (num_envs,) already -- normalize to 1D either way so
            # downstream boolean indexing doesn't silently broadcast to (num_envs, num_envs).
            terminated = terminated.view(-1)
            truncated = truncated.view(-1)

            episode_step_count += 1
            step += 1

            success_now = terminated  # this task's only non-timeout termination is `success`
            newly_success = success_now & (~achieved["success"])
            step_of["success"][newly_success] = episode_step_count[newly_success] - 1
            achieved["success"] |= success_now

            done = terminated | truncated
            if done.any():
                done_ids = done.nonzero(as_tuple=True)[0]
                finalize_episode(done_ids)
                reset_tracking(done_ids)  # scene state for these envs is already the new episode's (auto-reset)

            if step % 20 == 0:
                print(f"[eval] step {step}, episodes completed so far: {len(results)}", flush=True)
    except Exception:
        import traceback

        crashed = True
        print("[eval] EXCEPTION during rollout:", flush=True)
        traceback.print_exc()

    print(f"\n[eval] stopped at step {step} (max_steps={args_cli.max_steps}), crashed={crashed}", flush=True)
    print(f"[eval] episodes completed: {len(results)}", flush=True)

    stage_rates = {}
    if results:
        print("\n=== Stage achievement rates (out of completed episodes) ===")
        for name in STAGE_NAMES:
            n = sum(r[name] for r in results)
            steps = [r[f"steps_to_{name}"] for r in results if r[name]]
            mean_steps = sum(steps) / len(steps) if steps else float("nan")
            rate = n / len(results)
            stage_rates[name] = (rate, mean_steps)
            print(f"  {name:14s}: {n}/{len(results)} ({100*rate:.1f}%)  mean steps-to-achieve: {mean_steps:.1f}")
    else:
        print(
            "[eval] no episodes completed within the step budget (expected for a short run with long episodes"
            " and/or a weak policy) -- nothing to log to TensorBoard this pass."
        )

    if args_cli.tb_log_dir and stage_rates:
        from torch.utils.tensorboard import SummaryWriter

        global_step = 0
        if args_cli.checkpoint is not None:
            m = re.search(r"(\d+)\.pt$", os.path.basename(args_cli.checkpoint))
            if m:
                global_step = int(m.group(1))
        writer = SummaryWriter(log_dir=args_cli.tb_log_dir)
        for name, (rate, mean_steps) in stage_rates.items():
            writer.add_scalar(f"Stage/{name}_rate", rate, global_step)
            if mean_steps == mean_steps:  # not NaN
                writer.add_scalar(f"Stage/mean_steps_to_{name}", mean_steps, global_step)
        writer.add_scalar("Stage/episodes_evaluated", len(results), global_step)
        writer.close()
        print(f"[eval] wrote Stage/* scalars to {args_cli.tb_log_dir} at global_step={global_step}", flush=True)

    print("\nSANITY_OK", flush=True)
    step_env.close() if agent is not None else unwrapped.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
