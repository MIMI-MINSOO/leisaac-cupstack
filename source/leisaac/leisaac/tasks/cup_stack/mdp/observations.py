import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.utils.math import subtract_frame_transforms


def marker_grasped(
    env: ManagerBasedRLEnv | DirectRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
    diff_threshold: float = 0.06,
    grasp_threshold: float = 0.60,
) -> torch.Tensor:
    """Check if the marker is grasped by the robot (end-effector near the marker and gripper closed)."""
    robot: Articulation = env.scene[robot_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]

    obj_pos = obj.data.root_pos_w
    ee_pos = ee_frame.data.target_pos_w[:, 1, :]
    pos_diff = torch.linalg.vector_norm(obj_pos - ee_pos, dim=1)

    grasped = torch.logical_and(pos_diff < diff_threshold, robot.data.joint_pos[:, -1] < grasp_threshold)
    return grasped


# Object-state observations (privileged, world-simulator-only info) -- the state-only Phase-0 PPO
# check (CupStackStateObservationsCfg) has no cameras, so without these the policy literally
# cannot see the marker/cup: its 43D observation was pure robot proprioception (joint state + EE
# pose), nothing about where the object it's supposed to manipulate actually is. That's enough to
# memorize an open-loop trajectory toward the marker's near-fixed spawn point, but gives no way to
# react if a miscued grasp pushes the marker somewhere else -- which is exactly the "reaches once,
# then jitters in place after a miss" behavior observed in GUI playback. Same
# subtract_frame_transforms pattern IsaacLab's own Lift-cube task uses for its
# object_position_in_robot_root_frame (isaaclab_tasks/manager_based/manipulation/lift/mdp/
# observations.py). Base-frame (not world-frame) so the values mean the same thing regardless of
# which cloned env/env_origin a given observation came from.
#
# Only added to CupStackStateObservationsCfg, not the image-based CupStackRewardedEnvCfg used for
# the actual VLA (pi0) policy -- that one is meant to see the marker/cup through its camera images
# the way the real deployed policy will, not through privileged simulator state.
def marker_pos_b(
    env: ManagerBasedRLEnv | DirectRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
) -> torch.Tensor:
    """Marker position in the robot's root (base) frame."""
    robot: Articulation = env.scene[robot_cfg.name]
    marker: RigidObject = env.scene[marker_cfg.name]
    pos_b, _ = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, marker.data.root_pos_w)
    return pos_b


def marker_quat_b(
    env: ManagerBasedRLEnv | DirectRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
) -> torch.Tensor:
    """Marker orientation (w, x, y, z) in the robot's root (base) frame.

    Matters because a miscued grasp attempt can spin/tip the marker (see terminations.py's
    marker_in_cup tilt check) -- position alone doesn't tell the policy which way it's lying, which
    matters for planning a regrasp.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    marker: RigidObject = env.scene[marker_cfg.name]
    _, quat_b = subtract_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, marker.data.root_pos_w, marker.data.root_quat_w
    )
    return quat_b


def cup_pos_b(
    env: ManagerBasedRLEnv | DirectRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cup_cfg: SceneEntityCfg = SceneEntityCfg("cup1"),
) -> torch.Tensor:
    """Cup position in the robot's root (base) frame."""
    robot: Articulation = env.scene[robot_cfg.name]
    cup: RigidObject = env.scene[cup_cfg.name]
    pos_b, _ = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, cup.data.root_pos_w)
    return pos_b
