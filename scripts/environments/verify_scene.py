"""Headless scene verification: build a task env, step a few times, dump camera frames to PNG.

Usage (inside container):
    /isaac-sim/python.sh scripts/environments/verify_scene.py --task=LeIsaac-SO101-CupStack-v0 \
        --device=cuda:0 --enable_cameras
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--steps", type=int, default=60)
parser.add_argument("--out_dir", type=str, default="/workspace/isaaclab/source/leisaac/debug_camera_frames")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

import os

import gymnasium as gym
import numpy as np
import torch
from PIL import Image

import leisaac  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from leisaac.utils.env_utils import get_task_type


def save_frame(obs_policy: dict, idx: int, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    for key in ("front", "wrist"):
        if key not in obs_policy:
            continue
        img = obs_policy[key][0].detach().cpu().numpy()
        if np.issubdtype(img.dtype, np.floating):
            img = (255 * img.clip(0, 1)).astype(np.uint8)
        Image.fromarray(img).save(f"{out_dir}/verify_{idx:04d}_{key}.png")


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    # actions.arm_action/gripper_action are MISSING until a teleop device is selected
    # (teleop_se3_agent.py and policy_inference.py do this too before gym.make).
    env_cfg.use_teleop_device(get_task_type(args_cli.task))
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    obs_dict, _ = env.reset()
    action = torch.zeros_like(env.action_manager.action)
    for i in range(args_cli.steps):
        obs_dict, _, _, _, _ = env.step(action)
        if i % 10 == 0 or i == args_cli.steps - 1:
            save_frame(obs_dict["policy"], i, args_cli.out_dir)
            print(f"[verify] saved frame {i}")

    print("[verify] done")
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
