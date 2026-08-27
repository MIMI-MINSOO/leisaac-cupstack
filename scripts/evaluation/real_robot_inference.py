"""Run a trained openpi (pi0) policy on the real SO101 follower robot.

Mirrors what scripts/evaluation/policy_inference.py does in simulation, but the
observation/action loop talks to real hardware (LeRobot's SO101Follower) instead of
an IsaacLab env. Uses the same openpi websocket protocol as the sim client, so it
connects to the exact same `serve_policy.py` server.

Example:
    python scripts/evaluation/real_robot_inference.py \
        --robot_port=/dev/ttyACM0 \
        --front_camera_index=2 \
        --wrist_camera_index=0 \
        --policy_host=localhost \
        --policy_port=8000 \
        --language_instruction="Pick up the marker and place it into the cup, then reset the arm to rest state." \
        --num_episodes=5
"""

import argparse
import time
from pathlib import Path

import numpy as np
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig

from leisaac.policy.base import WebsocketServicePolicy
from leisaac.policy.openpi import image_tools
from leisaac.utils.constant import SINGLE_ARM_JOINT_NAMES


def camera_index_or_path(value: str) -> int | str:
    """Accept either a numeric OpenCV index or a device path.

    /dev/videoN numbers are handed out in enumeration order and shift whenever a camera is
    replugged, which silently swaps 'front' and 'wrist'. Passing a
    /dev/v4l/by-path/...-video-index0 path instead pins each role to a physical USB port.
    (by-id is not usable here: both cameras report the same USB serial, so udev only ever
    creates one by-id symlink.)
    """
    try:
        return int(value)
    except ValueError:
        pass
    # An unset shell variable expands to "", which OpenCV reports only as an opaque
    # "Failed to open OpenCVCamera()" much later, after the arm has already connected.
    if not value.strip():
        raise argparse.ArgumentTypeError(
            "camera is empty -- an unset shell variable? Pass the index or /dev/v4l/by-path/... path directly."
        )
    if not Path(value).exists():
        raise argparse.ArgumentTypeError(f"camera device does not exist: {value}")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an openpi policy on the real SO101 follower robot.")
    parser.add_argument("--robot_port", type=str, default="/dev/ttyACM0", help="Serial port of the follower arm.")
    parser.add_argument(
        "--front_camera_index",
        type=camera_index_or_path,
        default=2,
        help="OpenCV index or device path for the front camera. Prefer a /dev/v4l/by-path/... path.",
    )
    parser.add_argument(
        "--wrist_camera_index",
        type=camera_index_or_path,
        default=0,
        help="OpenCV index or device path for the wrist camera. Prefer a /dev/v4l/by-path/... path.",
    )
    parser.add_argument("--camera_width", type=int, default=640)
    parser.add_argument("--camera_height", type=int, default=480)
    parser.add_argument("--camera_fps", type=int, default=30)
    parser.add_argument("--policy_host", type=str, default="localhost")
    parser.add_argument("--policy_port", type=int, default=8000)
    parser.add_argument("--language_instruction", type=str, required=True)
    parser.add_argument(
        "--action_horizon",
        type=int,
        default=10,
        help="How many actions from each predicted chunk to execute before re-querying the server.",
    )
    parser.add_argument("--step_hz", type=float, default=30.0, help="Rate at which actions are sent to the robot.")
    parser.add_argument("--episode_length_s", type=float, default=30.0, help="Max duration of one episode.")
    parser.add_argument("--num_episodes", type=int, default=5)
    parser.add_argument(
        "--max_relative_target",
        type=float,
        default=15.0,
        help=(
            "Safety clamp (same -100..100 / 0..100 motor units as the joint state) on how far a single step "
            "can move a joint. Protects the arm if the policy predicts a large/erratic jump."
        ),
    )
    return parser.parse_args()


def build_robot(args: argparse.Namespace) -> SO101Follower:
    cameras = {
        "front": OpenCVCameraConfig(
            index_or_path=args.front_camera_index,
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
        ),
        "wrist": OpenCVCameraConfig(
            index_or_path=args.wrist_camera_index,
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
        ),
    }
    config = SO101FollowerConfig(
        port=args.robot_port,
        cameras=cameras,
        max_relative_target=args.max_relative_target,
    )
    robot = SO101Follower(config)
    robot.connect()
    return robot


class RealRobotOpenPIClient(WebsocketServicePolicy):
    """Thin concrete subclass -- WebsocketServicePolicy is abstract (Policy.get_action);
    this script calls .infer() directly, so get_action is just a required stub."""

    def get_action(self, *args, **kwargs):
        raise NotImplementedError("call .infer() directly")


def get_action_chunk(policy: WebsocketServicePolicy, robot_obs: dict, language_instruction: str) -> np.ndarray:
    front = image_tools.convert_to_uint8(image_tools.resize_with_pad(robot_obs["front"], 224, 224))
    wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(robot_obs["wrist"], 224, 224))
    state = np.array([robot_obs[f"{name}.pos"] for name in SINGLE_ARM_JOINT_NAMES], dtype=np.float64)

    obs_dict = {
        "images/front": front,
        "images/wrist": wrist,
        "state": state,
        "prompt": language_instruction,
    }
    result = policy.infer(obs_dict)
    return np.asarray(result["actions"])  # (action_horizon, 6)


def release_for_reset(robot: SO101Follower) -> None:
    """Go limp so the arm can be repositioned by hand between episodes."""
    robot.bus.disable_torque()


def hold_current_pose(robot: SO101Follower) -> None:
    """Re-engage torque where the arm actually is now.

    Feetech servos keep driving toward whatever was last written to Goal_Position, and
    `enable_torque()` only flips Torque_Enable -- it does not touch that register. After the
    arm has been moved by hand, the stored goal is stale, so enabling torque on its own makes
    the arm snap back to its pre-reset pose. Writing the present position first makes the
    re-engage a no-op move.
    """
    present = robot.bus.sync_read("Present_Position", normalize=False)
    robot.bus.sync_write("Goal_Position", present, normalize=False)
    robot.bus.enable_torque()


def warmup_policy(robot: SO101Follower, policy: WebsocketServicePolicy, args: argparse.Namespace) -> None:
    """Pay the server's JIT compilation cost before the first episode starts.

    openpi wraps the model in `nnx_utils.module_jit`, so the very first infer() call
    compiles the graph -- tens of seconds for pi0 -- and serve_policy.py does no warmup
    of its own. Left inside run_episode(), that compile burns the whole episode budget:
    the elapsed-time check would fire right after the first chunk came back, so episode 1
    sent a single action and returned while every later episode ran normally.

    The returned actions are deliberately discarded; the arm is never commanded here.
    """
    print("Warming up the policy (the server compiles on first inference, ~1 min)...")
    started = time.time()
    get_action_chunk(policy, robot.get_observation(), args.language_instruction)
    print(f"Policy ready after {time.time() - started:.1f}s.")


def run_episode(robot: SO101Follower, policy: WebsocketServicePolicy, args: argparse.Namespace) -> None:
    step_period = 1.0 / args.step_hz
    episode_start = time.time()
    while time.time() - episode_start < args.episode_length_s:
        obs = robot.get_observation()
        action_chunk = get_action_chunk(policy, obs, args.language_instruction)
        for i in range(min(args.action_horizon, action_chunk.shape[0])):
            step_start = time.time()
            action = {f"{name}.pos": float(action_chunk[i, j]) for j, name in enumerate(SINGLE_ARM_JOINT_NAMES)}
            robot.send_action(action)
            elapsed = time.time() - step_start
            if elapsed < step_period:
                time.sleep(step_period - elapsed)
            if time.time() - episode_start >= args.episode_length_s:
                return


def main() -> None:
    args = parse_args()

    print("Connecting to the SO101 follower robot...")
    robot = build_robot(args)
    print("Robot connected.")

    print(f"Connecting to policy server at ws://{args.policy_host}:{args.policy_port} ...")
    policy = RealRobotOpenPIClient(host=args.policy_host, port=args.policy_port)
    print("Policy server connected.")

    try:
        warmup_policy(robot, policy, args)

        for episode in range(1, args.num_episodes + 1):
            release_for_reset(robot)
            print(f"\n[Episode {episode}/{args.num_episodes}] Torque is OFF -- support the arm, it will sag.")
            input("Reset the scene, put the arm in its start pose, then press Enter to start...")
            hold_current_pose(robot)
            print("Running... (Ctrl+C stops this episode early and moves to the next)")
            try:
                run_episode(robot, policy, args)
            except KeyboardInterrupt:
                print("Episode stopped early.")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        print("Disconnecting robot...")
        robot.disconnect()


if __name__ == "__main__":
    main()
