from __future__ import annotations

import torch
from isaaclab.assets import RigidObject
from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from leisaac.utils.robot_utils import is_so101_at_rest_pose


def marker_in_cup(
    env: ManagerBasedRLEnv | DirectRLEnv,
    marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
    cup_cfg: SceneEntityCfg = SceneEntityCfg("cup1"),
    xy_threshold: float = 0.04,
    z_range: tuple[float, float] = (-0.02, 0.08),
    require_rest_pose: bool = True,
) -> torch.Tensor:
    """Determine if the marker-in-cup task is complete.

    Success conditions:
    1. The marker is horizontally within the cup's opening (close to the cup's center).
    2. The marker sits at a height consistent with resting inside the cup (not on the table,
       not floating above the rim).
    3. (optional) The robot has returned to its rest pose, i.e. the marker was released.

    Args:
        env: The RL environment instance.
        marker_cfg: The marker that gets placed into the cup.
        cup_cfg: The stationary cup.
        xy_threshold: Max horizontal distance between marker and cup centers for a valid placement.
        z_range: Valid (min, max) height difference (marker_z - cup_z).
        require_rest_pose: Whether to also require the arm to return to rest.
    """
    marker: RigidObject = env.scene[marker_cfg.name]
    cup: RigidObject = env.scene[cup_cfg.name]

    marker_pos = marker.data.root_pos_w - env.scene.env_origins
    cup_pos = cup.data.root_pos_w - env.scene.env_origins

    xy_dist = torch.linalg.vector_norm(marker_pos[:, :2] - cup_pos[:, :2], dim=1)
    z_diff = marker_pos[:, 2] - cup_pos[:, 2]

    done = xy_dist < xy_threshold
    done = torch.logical_and(done, z_diff > z_range[0])
    done = torch.logical_and(done, z_diff < z_range[1])

    if require_rest_pose:
        joint_pos = env.scene["robot"].data.joint_pos
        joint_names = env.scene["robot"].data.joint_names
        done = torch.logical_and(done, is_so101_at_rest_pose(joint_pos, joint_names))

    return done
