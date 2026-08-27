from __future__ import annotations

import torch
from isaaclab.assets import RigidObject
from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from leisaac.utils.robot_utils import is_so101_at_rest_pose

# Remembers the last (placed, done) per env so verbose mode can log transitions instead of
# reprinting the same line every physics step.
_LAST_STATE: dict[int, tuple[bool, bool]] = {}


def marker_in_cup(
    env: ManagerBasedRLEnv | DirectRLEnv,
    marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
    cup_cfg: SceneEntityCfg = SceneEntityCfg("cup1"),
    xy_threshold: float = 0.035,
    z_range: tuple[float, float] = (0.03, 0.09),
    max_tilt_deg: float = 45.0,
    require_rest_pose: bool = True,
    verbose: bool = False,
) -> torch.Tensor:
    """Determine if the marker-in-cup task is complete.

    Success conditions:
    1. The marker's center is horizontally within the cup's mouth.
    2. The marker sits at a height consistent with resting inside the cup, rather than on the table.
    3. The marker is standing rather than lying down.
    4. (optional) The robot has returned to its rest pose, i.e. the marker was actually released
       rather than still being held over the cup.

    Thresholds are measured from the assets in the running scene:

        cup     7cm across (radius 0.035), 9.5cm tall, root at its base -> rim at z = +0.095
        marker  14cm long, 1.8cm across, root at its center, long axis along its local X

        marker standing in the cup      dz = +0.074   tilt = 13 deg
        marker lying across the rim     dz = +0.105   tilt = 90 deg
        marker lying on the table       dz = +0.009   tilt = 90 deg

    Condition 3 exists because height alone cannot tell the first two apart: a marker balanced
    flat across the cup's mouth sits at nearly the same height as one standing inside it, and
    would otherwise be scored as a successful placement. Tilt separates them cleanly (13 vs 90
    degrees), so `max_tilt_deg` sits midway at 45.

    Args:
        env: The RL environment instance.
        marker_cfg: The marker that gets placed into the cup.
        cup_cfg: The stationary cup.
        xy_threshold: Max horizontal distance between marker and cup centers for a valid placement.
        z_range: Valid (min, max) height difference (marker_z - cup_z).
        max_tilt_deg: Max angle between the marker's long axis and vertical.
        require_rest_pose: Whether to also require the arm to return to rest.
        verbose: Log each condition when the placement or success state changes. Useful when an
            episode looks successful on screen but never terminates.
    """
    marker: RigidObject = env.scene[marker_cfg.name]
    cup: RigidObject = env.scene[cup_cfg.name]

    marker_pos = marker.data.root_pos_w - env.scene.env_origins
    cup_pos = cup.data.root_pos_w - env.scene.env_origins

    xy_dist = torch.linalg.vector_norm(marker_pos[:, :2] - cup_pos[:, :2], dim=1)
    z_diff = marker_pos[:, 2] - cup_pos[:, 2]

    # World z-component of the marker's long axis (its local X), straight from the (w,x,y,z)
    # quaternion: |z| = 1 when the marker stands upright, 0 when it lies flat.
    quat = marker.data.root_quat_w
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    axis_z = (2.0 * (x * z - w * y)).abs().clamp(max=1.0)
    tilt_deg = torch.rad2deg(torch.acos(axis_z))

    xy_ok = xy_dist < xy_threshold
    z_ok = torch.logical_and(z_diff > z_range[0], z_diff < z_range[1])
    tilt_ok = tilt_deg < max_tilt_deg
    placed = torch.logical_and(torch.logical_and(xy_ok, z_ok), tilt_ok)

    if require_rest_pose:
        at_rest = is_so101_at_rest_pose(env.scene["robot"].data.joint_pos, env.scene["robot"].data.joint_names)
        done = torch.logical_and(placed, at_rest)
    else:
        at_rest = torch.ones_like(placed)
        done = placed

    if verbose:
        key = id(env)
        state = (bool(placed[0]), bool(done[0]))
        if _LAST_STATE.get(key) != state:
            _LAST_STATE[key] = state
            mark = lambda ok: "O" if ok else "X"  # noqa: E731
            print(
                f"[success] xy={xy_dist[0]:.4f} {mark(xy_ok[0])} (<{xy_threshold})  "
                f"dz={z_diff[0]:+.4f} {mark(z_ok[0])} ({z_range[0]}~{z_range[1]})  "
                f"tilt={tilt_deg[0]:5.1f} {mark(tilt_ok[0])} (<{max_tilt_deg})  "
                f"rest={mark(at_rest[0])}  => {'SUCCESS' if state[1] else 'not yet'}"
            )

    return done
