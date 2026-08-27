# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Per-step diagnostic dump for a trained CupStack skrl PPO checkpoint.

Not a general-purpose tool -- built to answer one question: when the arm "jitters in place" after
a missed/loose grasp, is the *policy* oscillating its output (action/joint_pos_target flip-flopping
step to step), or is the *physics/PD controller* unstable under a steady commanded target
(action/joint_pos_target roughly constant but actual joint_pos still oscillating)? Also logs the
marker_grasped() predicate alongside marker/EE positions, since a mismatch between "predicate says
grasped" and "marker visibly isn't held" would mean the grasp reward itself is being gamed.

A first pass with a bounded (JointPositionToLimitsActionCfg) arm action confirmed this is
oscillation, not just saturation: the raw action's sign flips almost every control step, and the
processed joint target bounced lower<->upper limit in lockstep. arm_action is now
EMAJointPositionToLimitsActionCfg (see cup_stack_env_cfg.py), which exponentially smooths the
*applied* target -- so this script also reconstructs the pre-EMA rescaled target (same clamp+
unscale_transform math the action term applies internally, replicated here since the term
overwrites its own intermediate value before exposing it) alongside the actual (EMA'd)
robot.data.joint_pos_target, to see the smoothing actually take effect: raw should still swing,
pre-EMA-target should mirror raw, and the EMA'd joint_tgt should visibly lag/smooth relative to
both.

Runs headless with num_envs=1 by default and just prints -- pair with the GUI (play.py, same
checkpoint) to see the behavior this is quantifying.
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Per-step diagnostic dump for a CupStack skrl checkpoint.")
parser.add_argument("--task", type=str, default="LeIsaac-SO101-CupStack-Rewarded-State-v0", help="Name of the task.")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint.")
parser.add_argument("--agent", type=str, default="skrl_cfg_entry_point", help="Agent config entry point.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments (keep at 1 for readable logs).")
parser.add_argument("--steps", type=int, default=300, help="Total steps to run (300 @ 60Hz ~= 5s sim time).")
parser.add_argument("--log_interval", type=int, default=15, help="Print diagnostics every N steps.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True  # text diagnostic only; use play.py alongside for the visual

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os

import gymnasium as gym
import torch
from skrl.utils.runner.torch import Runner

from isaaclab.utils.math import unscale_transform
from isaaclab_tasks.utils import load_cfg_from_registry
from isaaclab_rl.skrl import SkrlVecEnvWrapper

import leisaac  # noqa: F401 -- registers LeIsaac-* gym ids, see train.py's comment for why this is needed
from leisaac.tasks.cup_stack.mdp.observations import marker_grasped


def main():
    env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
    env_cfg.log_dir = os.path.dirname(os.path.dirname(os.path.abspath(args_cli.checkpoint)))
    # RecorderManager (always active, see SingleArmTaskEnvCfg.recorders) writes an HDF5 file at
    # env creation to a *fixed* default path (/tmp/isaaclab/logs/dataset.hdf5) regardless of
    # log_dir -- every train.py/play.py/this-script invocation targets the same file, so running
    # two at once (e.g. this alongside a play.py GUI session) hits a BlockingIOError file lock.
    # Give this process its own path so it never collides with a concurrently running session.
    env_cfg.recorders.dataset_export_dir_path = f"/tmp/isaaclab/logs/diagnose_{os.getpid()}"

    agent_cfg = load_cfg_from_registry(args_cli.task, args_cli.agent)

    env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped = env.unwrapped  # ManagerBasedRLEnv -- direct scene access for diagnostics below

    env = SkrlVecEnvWrapper(env, ml_framework="torch")

    agent_cfg["trainer"]["close_environment_at_exit"] = False
    agent_cfg["agent"]["experiment"]["write_interval"] = 0
    agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
    runner = Runner(env, agent_cfg)

    print(f"[INFO] Loading model checkpoint from: {args_cli.checkpoint}")
    runner.agent.load(args_cli.checkpoint)
    runner.agent.enable_training_mode(False, apply_to_models=True)

    robot = unwrapped.scene["robot"]
    marker = unwrapped.scene["marker"]
    ee_frame = unwrapped.scene["ee_frame"]

    # arm_action's 5 joints (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll) are
    # indices 0:5 in robot.data's joint ordering -- matches SO101_FOLLOWER_CFG.init_state.joint_pos
    # and every joint_pos/joint_tgt[0:6] row already printed below (gripper is index 5, unaffected
    # by EMA/rescale, so it's left out of this reconstruction).
    arm_ids = slice(0, 5)
    arm_lower = robot.data.soft_joint_pos_limits[:, arm_ids, 0]
    arm_upper = robot.data.soft_joint_pos_limits[:, arm_ids, 1]

    obs, _ = env.reset()
    states = env.state()

    header = (
        f"{'step':>5} {'dist':>7} {'grasp':>6} | "
        f"{'raw_action[0:6]':<48} | {'pre-EMA_tgt[0:5](arm)':<40} | "
        f"{'joint_tgt[0:6](EMA applied)':<48} | {'joint_pos[0:6]':<48}"
    )
    print(header)
    print("-" * len(header))

    for step in range(args_cli.steps):
        with torch.inference_mode():
            actions, outputs = runner.agent.act(obs, states, timestep=step, timesteps=args_cli.steps)
            actions = outputs.get("mean_actions", actions)
            obs, _, terminated, truncated, _ = env.step(actions)
            states = env.state()

        if step % args_cli.log_interval == 0:
            marker_pos = marker.data.root_pos_w[0]
            ee_pos = ee_frame.data.target_pos_w[0, 1, :]
            dist = torch.linalg.vector_norm(marker_pos - ee_pos).item()
            grasped = bool(marker_grasped(unwrapped)[0].item())

            # what the target would be with the clamp+rescale alone, before EMA smoothing --
            # same math as JointPositionToLimitsAction.process_actions, replicated here since the
            # EMA subclass overwrites its own intermediate before it's exposed on robot.data.
            raw_arm_clamped = actions[:, :5].clamp(-1.0, 1.0)
            pre_ema_target = unscale_transform(raw_arm_clamped, arm_lower, arm_upper)

            action_row = " ".join(f"{v:+.3f}" for v in actions[0, :6].tolist())
            pre_ema_row = " ".join(f"{v:+.3f}" for v in pre_ema_target[0].tolist())
            joint_tgt_row = " ".join(f"{v:+.3f}" for v in robot.data.joint_pos_target[0, :6].tolist())
            joint_pos_row = " ".join(f"{v:+.3f}" for v in robot.data.joint_pos[0, :6].tolist())

            print(
                f"{step:>5} {dist:>7.4f} {str(grasped):>6} | "
                f"{action_row:<48} | {pre_ema_row:<40} | {joint_tgt_row:<48} | {joint_pos_row:<48}"
            )

        if terminated[0] or truncated[0]:
            print(f"[step {step}] episode ended (terminated={bool(terminated[0])}, truncated={bool(truncated[0])})")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
