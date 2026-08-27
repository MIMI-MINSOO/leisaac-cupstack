"""Render the SO101 follower in the simulator's ZERO pose (every joint at 0 degrees).

calibrate_from_sim.py asks you to hold the real arm in the sim's zero pose so the
homing offset lands there. That pose is easy to confuse with the rest/parked pose --
they differ by ~100 deg at the shoulder and ~90 deg at the elbow -- so this script
renders it from several angles to PNG, to be opened next to the real arm.

Optionally renders the rest pose too, for an unambiguous side-by-side.

Usage:
    python scripts/evaluation/render_zero_pose.py --headless --enable_cameras
    python scripts/evaluation/render_zero_pose.py --headless --enable_cameras --also_rest
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Render the SO101 follower's zero pose.")
parser.add_argument("--out_dir", type=str, default="./zero_pose_render", help="Where to write the PNGs.")
parser.add_argument("--width", type=int, default=960)
parser.add_argument("--height", type=int, default=720)
parser.add_argument(
    "--also_rest",
    action="store_true",
    help="Also render the rest pose (SO101_FOLLOWER_REST_POSE_RANGE centers) for comparison.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

import os

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.assets import Articulation
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from PIL import Image

from leisaac.assets.robots.lerobot import SO101_FOLLOWER_CFG

# Joint order the config declares; also the order used everywhere else in leisaac.
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

# Rest pose centers, from SO101_FOLLOWER_REST_POSE_RANGE (degrees).
REST_POSE_DEG = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -100.0,
    "elbow_flex": 90.0,
    "wrist_flex": 50.0,
    "wrist_roll": 0.0,
    "gripper": -10.0,
}

# Cameras ringed around the arm. "world" convention: pos is absolute, and the rotation
# is derived by looking at the arm, so only the position matters here.
# Pulled well back: in the zero pose the arm reaches out nearly horizontally, so a tight
# framing crops the gripper -- the very part you need to see to match the pose by hand.
VIEWPOINTS = {
    "front": (0.0, -1.5, 0.35),
    "side": (1.5, 0.0, 0.35),
    "iso": (1.1, -1.1, 0.8),
}
LOOK_AT = (0.0, 0.0, 0.2)


def look_at_quat(eye: tuple[float, float, float], target: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """Quaternion (w, x, y, z) for a ROS-convention camera at `eye` pointing at `target`.

    ROS camera convention: +z forward, +x right, -y up.
    """
    eye_v = np.array(eye, dtype=np.float64)
    fwd = np.array(target, dtype=np.float64) - eye_v
    fwd /= np.linalg.norm(fwd)
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    # columns are the camera axes expressed in world coordinates
    rot = np.column_stack([right, down, fwd])

    trace = np.trace(rot)
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (rot[2, 1] - rot[1, 2]) * s
        y = (rot[0, 2] - rot[2, 0]) * s
        z = (rot[1, 0] - rot[0, 1]) * s
    else:
        i = int(np.argmax(np.diag(rot)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + rot[i, i] - rot[j, j] - rot[k, k])
        q = [0.0, 0.0, 0.0]
        q[i] = 0.25 * s
        q[j] = (rot[j, i] + rot[i, j]) / s
        q[k] = (rot[k, i] + rot[i, k]) / s
        w = (rot[k, j] - rot[j, k]) / s
        x, y, z = q
    return (float(w), float(x), float(y), float(z))


def build_scene() -> tuple[Articulation, dict[str, Camera]]:
    sim_utils.GroundPlaneCfg().func("/World/GroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=3000.0).func(
        "/World/Light", sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=3000.0)
    )

    # Base at the origin, upright -- the task's mounted offset would only get in the way here.
    robot_cfg = SO101_FOLLOWER_CFG.replace(prim_path="/World/Robot")
    robot_cfg.init_state = robot_cfg.init_state.replace(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0))
    robot = Articulation(robot_cfg)

    cameras = {}
    for name, eye in VIEWPOINTS.items():
        cameras[name] = Camera(
            CameraCfg(
                prim_path=f"/World/Camera_{name}",
                offset=CameraCfg.OffsetCfg(pos=eye, rot=look_at_quat(eye, LOOK_AT), convention="ros"),
                data_types=["rgb"],
                width=args_cli.width,
                height=args_cli.height,
                spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955),
            )
        )
    return robot, cameras


def hold_pose(sim: SimulationContext, robot: Articulation, cameras: dict[str, Camera], joint_deg: dict[str, float]):
    """Drive every joint to `joint_deg` and let the sim settle so the render is static."""
    order = robot.joint_names
    target = torch.tensor(
        [[np.deg2rad(joint_deg[name]) for name in order]],
        dtype=torch.float32,
        device=robot.device,
    )
    velocity = torch.zeros_like(target)

    robot.write_joint_state_to_sim(target, velocity)
    robot.set_joint_position_target(target)
    robot.write_data_to_sim()

    for _ in range(60):
        # Re-pin each step: the actuators alone would sag under gravity and the render
        # would show a pose a few degrees off the one being calibrated against.
        robot.write_joint_state_to_sim(target, velocity)
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim.get_physics_dt())
        for camera in cameras.values():
            camera.update(sim.get_physics_dt())


def save_renders(cameras: dict[str, Camera], out_dir: str, tag: str):
    os.makedirs(out_dir, exist_ok=True)
    for name, camera in cameras.items():
        rgb = camera.data.output["rgb"][0].detach().cpu().numpy()
        if rgb.shape[-1] == 4:
            rgb = rgb[..., :3]
        if np.issubdtype(rgb.dtype, np.floating):
            rgb = (255 * rgb.clip(0, 1)).astype(np.uint8)
        path = os.path.join(out_dir, f"{tag}_{name}.png")
        Image.fromarray(rgb.astype(np.uint8)).save(path)
        print(f"  wrote {path}")


def main():
    sim = SimulationContext(SimulationCfg(device=args_cli.device, dt=1.0 / 60.0))
    robot, cameras = build_scene()
    sim.reset()

    print(f"Articulation joint order: {robot.joint_names}")

    print("\nZero pose (every joint 0 deg) -- this is what the real arm must match:")
    hold_pose(sim, robot, cameras, dict.fromkeys(JOINT_NAMES, 0.0))
    save_renders(cameras, args_cli.out_dir, "zero")

    if args_cli.also_rest:
        print("\nRest pose (for comparison -- do NOT calibrate against this one):")
        hold_pose(sim, robot, cameras, REST_POSE_DEG)
        save_renders(cameras, args_cli.out_dir, "rest")

    simulation_app.close()


if __name__ == "__main__":
    main()
