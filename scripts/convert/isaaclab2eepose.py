"""This script extracts an end-effector-pose + gripper only dataset from an IsaacLab HDF5 dataset.

Unlike isaaclab2lerobot.py / isaaclab2lerobotv3.py (which build the full LeRobot schema with
joint states, joint/eef actions, and camera videos), this script drops everything except the
end-effector pose and gripper information. The output keeps the standard IsaacLab episode
layout (data/demo_i groups) but each episode only contains two datasets:

  - state:   (T-1, 8) = [x, y, z, qw, qx, qy, qz, gripper_state]
             Absolute EE pose (robot-base frame, from obs/ee_frame_state) + measured gripper
             joint position (last column of obs/joint_pos), at time t.
  - actions: (T-1, 7) = [dx, dy, dz, droll, dpitch, dyaw, gripper_action]
             Delta EE pose from t to t+1 (position delta + relative rotation as XYZ-extrinsic
             euler angles, both in the robot-base frame) + commanded gripper action at time t
             (last column of actions).

state[t] together with actions[t] describes the transition state[t] -> state[t+1], so both
arrays are trimmed to length T-1 (the last frame has no "next" pose to compute a delta
against). The first `--skip_frames` frames of each episode are dropped to skip the initial
settling period (matches the convention used in isaaclab2lerobot.py).

This assumes a single-arm SO101-style action/observation layout where the last column is the
gripper (5 arm joints + 1 gripper). It is not intended for bi-arm tasks.

Example:
    python source/leisaac/scripts/convert/isaaclab2eepose.py \
        --input_file ./source/leisaac/datasets/cup_stack.hdf5 \
        --output_file ./source/leisaac/datasets/cup_stack_eepose.hdf5
"""

import argparse
import os

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Extract EE pose + gripper only dataset from an IsaacLab HDF5 dataset.")
parser.add_argument("--input_file", type=str, required=True, help="Path to the source IsaacLab HDF5 dataset.")
parser.add_argument("--output_file", type=str, required=True, help="Path to write the EE-pose+gripper HDF5 dataset.")
parser.add_argument(
    "--skip_frames", type=int, default=5, help="Number of leading frames to drop per episode (initial settling)."
)
parser.add_argument(
    "--include_failed", action="store_true", help="Also include episodes not marked successful."
)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

app_launcher_args = vars(args_cli)
app_launcher_args.update({"headless": True})

# launch omniverse app
app_launcher = AppLauncher(app_launcher_args)
simulation_app = app_launcher.app

import torch
from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler
from isaaclab.utils.math import euler_xyz_from_quat, quat_inv, quat_mul
from tqdm import tqdm


def extract_ee_pose_gripper(episode_data: EpisodeData, skip_frames: int) -> dict[str, torch.Tensor] | None:
    """Build the (state, actions) pair of EE-pose + gripper arrays from one episode.

    Returns None if the episode has fewer than 2 usable frames after skipping.
    """
    data = episode_data.data
    if "obs" not in data or "ee_frame_state" not in data["obs"] or "actions" not in data:
        return None

    ee_frame_state = data["obs"]["ee_frame_state"][skip_frames:]  # (T, 7): x,y,z,qw,qx,qy,qz
    gripper_state = data["obs"]["joint_pos"][skip_frames:, -1:]  # (T, 1): measured gripper joint position
    gripper_action = data["actions"][skip_frames:, -1:]  # (T, 1): commanded gripper action

    num_frames = ee_frame_state.shape[0]
    if num_frames < 2:
        return None

    pos = ee_frame_state[:, :3]
    quat = ee_frame_state[:, 3:7]

    # drop the dangling last frame, which has no next-step pose to pair with
    state = torch.cat([pos, quat, gripper_state], dim=1)[:-1]  # (T-1, 8)

    delta_pos = pos[1:] - pos[:-1]  # (T-1, 3)
    delta_quat = quat_mul(quat[1:], quat_inv(quat[:-1]))  # rotation from t to t+1, robot-base frame
    roll, pitch, yaw = euler_xyz_from_quat(delta_quat)
    delta_rpy = torch.stack([roll, pitch, yaw], dim=1)  # (T-1, 3)
    action = torch.cat([delta_pos, delta_rpy, gripper_action[:-1]], dim=1)  # (T-1, 7)

    return {"state": state, "actions": action}


def main():
    if not os.path.exists(args_cli.input_file):
        raise FileNotFoundError(f"The dataset file {args_cli.input_file} does not exist.")

    input_handler = HDF5DatasetFileHandler()
    input_handler.open(args_cli.input_file)

    output_handler = HDF5DatasetFileHandler()
    output_handler.create(args_cli.output_file, env_name=input_handler.get_env_name())

    episode_names = list(input_handler.get_episode_names())
    num_written, num_skipped = 0, 0
    for episode_name in tqdm(episode_names, desc="Extracting EE pose + gripper"):
        episode_data = input_handler.load_episode(episode_name, device=args_cli.device)
        if episode_data.success is not None and not episode_data.success and not args_cli.include_failed:
            num_skipped += 1
            continue

        extracted = extract_ee_pose_gripper(episode_data, args_cli.skip_frames)
        if extracted is None:
            print(f"Episode {episode_name} has no usable data or too few frames after skipping, skip it")
            num_skipped += 1
            continue

        new_episode = EpisodeData()
        new_episode.data = extracted
        new_episode.seed = episode_data.seed
        new_episode.success = episode_data.success
        output_handler.write_episode(new_episode)
        num_written += 1

    input_handler.close()
    output_handler.flush()
    output_handler.close()

    print(f"Done. Wrote {num_written} episodes, skipped {num_skipped}, to {args_cli.output_file}")


if __name__ == "__main__":
    main()
