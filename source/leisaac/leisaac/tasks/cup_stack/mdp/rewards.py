from __future__ import annotations

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.utils.math import quat_apply

# -----------------------------------------------------------------------------------------------
# Stateless helpers, shared by several of the classes below (and reusable by evaluate_cupstack_
# stages.py so stage definitions don't drift from what the reward actually optimizes for).
# -----------------------------------------------------------------------------------------------


def grasp_candidate_state(
    env,
    dist_threshold: float,
    gripper_closed_threshold: float,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Loose geometric grasp proxy: gripper closed AND jaw (ee_frame index 1, offset for object
    detection) close to the marker. Does NOT confirm the marker is actually held -- see
    secure_grasp usage in the classes below, which additionally requires the marker to have
    risen above its resting height. A false-positive here (gripper closes near the marker but
    misses it) only leaks into `lift_progress`, and only for the single step where marker height
    doesn't change -- Δheight~0 means ~0 reward regardless, so this loose gate is safe by
    construction; see the diagnostic check for `lift_progress` false-positives before trusting it
    in a real run.

    Thresholds calibrated by replaying real teleop demos (source/leisaac/datasets/cup_stack.hdf5
    for positive grasp-onset frames, cupstack_mimic_failed.hdf5 for hard-negative near-miss
    frames) through a live sim and reading the true jaw (index-1) position -- NOT the `ee_frame_
    state` observation term recorded in those datasets, which uses index 0 ("gripper" link, no
    offset) and is a different, less precise reference point. Measured: jaw-to-marker distance at
    real grasp onset ~0.004-0.025m (vs ~0.02-0.15m+ for near-miss/failed frames), gripper joint
    ~0.03-0.11 at grasp onset.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    marker: RigidObject = env.scene[marker_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    jaw_pos = ee_frame.data.target_pos_w[:, 1, :]
    dist = torch.linalg.vector_norm(marker.data.root_pos_w - jaw_pos, dim=1)
    gripper_closed = robot.data.joint_pos[:, -1] < gripper_closed_threshold
    return torch.logical_and(dist < dist_threshold, gripper_closed)


def marker_lowest_z(
    env,
    half_length: float,
    radius: float,
    marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
) -> torch.Tensor:
    """Orientation-aware lowest point of the marker, approximated as a finite cylinder (NOT a
    capsule) of half-length `half_length` along its local X axis and cross-section `radius`.

    lowest_z = center_z - half_length*|a_z| - radius*sqrt(1 - a_z^2), where a_z is the
    z-component of the marker's long axis rotated into world frame. Sanity check: lying flat
    (a_z=0) -> lowest_z = center_z - radius; standing vertical (a_z=1) -> lowest_z =
    center_z - half_length. This is the vertical support extent of a finite cylinder tilted by
    that axis.

    Caveat: PhysX's actual collision geometry for the marker is an auto-generated convexHull
    fallback around a raw scanned mesh (see the recurring "falling back to convexHull
    approximation" warning), not an exact cylinder -- so this is an approximation of an
    approximation. Good enough for reward-shaping geometry, not a substitute for the real
    collision shape.
    """
    marker: RigidObject = env.scene[marker_cfg.name]
    local_x = torch.zeros_like(marker.data.root_pos_w)
    local_x[:, 0] = 1.0
    axis_w = quat_apply(marker.data.root_quat_w, local_x)
    a_z = axis_w[:, 2]
    support = half_length * a_z.abs() + radius * torch.sqrt(torch.clamp(1.0 - a_z**2, min=0.0))
    return marker.data.root_pos_w[:, 2] - support


def capture_marker_resting_z(env, env_ids, marker_cfg: SceneEntityCfg = SceneEntityCfg("marker")) -> torch.Tensor:
    """Read the marker's current world-Z for `env_ids`. Called from each stateful term's own
    `reset()` (and by evaluate_cupstack_stages.py, which tracks the same per-env state
    independently) to capture the *actual* per-env resting height for that episode, rather than a
    fixed global constant -- EventManager reset events (incl. any position randomization) run
    before RewardManager.reset() in ManagerBasedRLEnv._reset_idx, so this reads the post-
    randomization pose. Each caller captures independently (no shared buffer) since IsaacLab does
    not guarantee reset-call ordering between sibling reward terms."""
    marker: RigidObject = env.scene[marker_cfg.name]
    return marker.data.root_pos_w[env_ids, 2].clone()


def capture_cup_rim_z(env, env_ids, cup_height: float, cup_cfg: SceneEntityCfg = SceneEntityCfg("cup1")) -> torch.Tensor:
    """Per-env cup rim world-Z = live cup root Z + the cup's own local rim height above its root
    (`cup_height`, a shape constant). Reading the root Z live (not a hardcoded world constant)
    keeps this correct even if cup spawn position is randomized later. Same reset-ordering
    rationale as `capture_marker_resting_z`."""
    cup: RigidObject = env.scene[cup_cfg.name]
    return cup.data.root_pos_w[env_ids, 2].clone() + cup_height


def secure_grasp_state(
    env,
    dist_threshold: float,
    gripper_closed_threshold: float,
    lift_epsilon: float,
    resting_z: torch.Tensor,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """grasp_candidate AND the marker has risen `lift_epsilon` above its own per-env resting
    height (`resting_z`, caller-owned state -- see capture_marker_resting_z). This is the
    "confirmed real grasp" predicate used to gate/latch every stage past Reach."""
    candidate = grasp_candidate_state(env, dist_threshold, gripper_closed_threshold, robot_cfg, marker_cfg, ee_frame_cfg)
    marker: RigidObject = env.scene[marker_cfg.name]
    return candidate & (marker.data.root_pos_w[:, 2] > resting_z + lift_epsilon)


def safe_clearance_state(
    env,
    marker_half_length: float,
    marker_radius: float,
    clearance_margin: float,
    cup_rim_z: torch.Tensor,
    marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
) -> torch.Tensor:
    """Whether the marker's lowest point (orientation-aware, see marker_lowest_z) clears the cup
    rim (`cup_rim_z`, caller-owned per-env state -- see capture_cup_rim_z) by at least
    `clearance_margin`."""
    lowest_z = marker_lowest_z(env, marker_half_length, marker_radius, marker_cfg)
    return lowest_z > (cup_rim_z + clearance_margin)


def xy_aligned_state(
    env,
    xy_align_threshold: float,
    marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
    cup_cfg: SceneEntityCfg = SceneEntityCfg("cup1"),
) -> torch.Tensor:
    """Whether the marker is horizontally within `xy_align_threshold` of the cup's center. Fully
    stateless -- no per-env buffer needed."""
    marker: RigidObject = env.scene[marker_cfg.name]
    cup: RigidObject = env.scene[cup_cfg.name]
    xy_dist = torch.linalg.vector_norm(marker.data.root_pos_w[:, :2] - cup.data.root_pos_w[:, :2], dim=1)
    return xy_dist < xy_align_threshold


def time_penalty(env) -> torch.Tensor:
    """Constant per-step signal. RewardManager multiplies by `weight * dt`, so with this raw
    value fixed at 1, the configured RewTerm weight directly means "reward per second" (not per
    step) -- e.g. weight=-0.03 costs exactly -0.03 per second of episode time regardless of
    physics rate."""
    return torch.ones(env.num_envs, device=env.device)


# -----------------------------------------------------------------------------------------------
# Stateful (ManagerTermBase) potential-based / latched-event reward terms.
#
# Pattern follows isaaclab_tasks' classic-humanoid `progress_reward` (manager_based/classic/
# humanoid/mdp/rewards.py): store phi(t)/phi(t-1) (or a boolean latch) as a per-env buffer,
# return the delta each step. RewardManager.compute() does `raw * weight * dt`; dividing by
# env.step_dt inside `__call__` cancels that `dt` so `weight` ends up multiplying the potential
# delta directly (or, for one-shot events, delivering exactly `weight` once), independent of
# simulation frequency.
#
# Each class captures whatever per-env geometry it needs (resting_z, cup_rim_z, ...) in its own
# `reset(env_ids)` rather than sharing a buffer across terms -- IsaacLab does not guarantee the
# order in which sibling reward terms' reset() gets called, so cross-term shared state could read
# stale values depending on registration order. Self-contained state avoids that entirely.
# -----------------------------------------------------------------------------------------------


class ReachProgress(ManagerTermBase):
    """v4: best-so-far Δ(1 - tanh(dist(jaw, marker)/std)) per step, permanently latched off once
    secure_grasp fires.

    v3 compared each step's phi only to the PREVIOUS step's phi, so a push-away-then-re-approach
    cycle (15cm -> 10cm [paid] -> 9cm -> 15cm [push, unpaid] -> 10cm [paid AGAIN, same distance as
    before]) could farm this term repeatedly without ever making net progress. Tracking
    `best_phi` (episode-max phi so far, equivalently "closest approach so far" since phi is
    monotonically decreasing in distance) and only paying `clamp(phi_now - best_phi, min=0)`
    closes this: only a genuinely NEW closest approach pays out; a push back out and returning to
    the same or a worse distance pays exactly 0.

    Also permanently gates to 0 for the rest of the episode once `secure_grasp` (grasp_candidate
    AND marker risen `lift_epsilon` above its resting height, see secure_grasp_state) fires even
    once -- latched via `secured_ever`, not just a per-step gate, so a grasp -> drop -> regrasp
    cycle can't re-open this term. Once the marker is actually held, "closing the reach gap"
    is meaningless (the gripper is already there) and continuing to pay it out would let the
    policy farm reach_progress by jittering near the marker instead of moving on to lift/insert.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.best_phi = torch.zeros(env.num_envs, device=env.device)
        self.resting_z = torch.zeros(env.num_envs, device=env.device)
        self.secured_ever = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def _phi(self, env, std, marker_cfg, ee_frame_cfg) -> torch.Tensor:
        marker: RigidObject = env.scene[marker_cfg.name]
        ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
        jaw_pos = ee_frame.data.target_pos_w[:, 1, :]
        dist = torch.linalg.vector_norm(marker.data.root_pos_w - jaw_pos, dim=1)
        return 1.0 - torch.tanh(dist / std)

    def reset(self, env_ids):
        p = self.cfg.params
        marker_cfg = p.get("marker_cfg", SceneEntityCfg("marker"))
        ee_frame_cfg = p.get("ee_frame_cfg", SceneEntityCfg("ee_frame"))
        self.best_phi[env_ids] = self._phi(self._env, p["std"], marker_cfg, ee_frame_cfg)[env_ids]
        self.resting_z[env_ids] = capture_marker_resting_z(self._env, env_ids, marker_cfg)
        self.secured_ever[env_ids] = False

    def __call__(
        self,
        env,
        std: float,
        dist_threshold: float,
        gripper_closed_threshold: float,
        lift_epsilon: float,
        marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    ) -> torch.Tensor:
        phi_now = self._phi(env, std, marker_cfg, ee_frame_cfg)
        improvement = torch.clamp(phi_now - self.best_phi, min=0.0)
        self.best_phi = torch.maximum(self.best_phi, phi_now)

        secure_now = secure_grasp_state(
            env, dist_threshold, gripper_closed_threshold, lift_epsilon, self.resting_z, robot_cfg, marker_cfg, ee_frame_cfg
        )
        self.secured_ever |= secure_now
        gate = (~self.secured_ever).float()

        return gate * improvement / env.step_dt


class SecureGraspEvent(ManagerTermBase):
    """One-shot, episode-latched bonus the first time the marker is securely grasped
    (grasp_candidate AND the marker has risen resting_z + lift_epsilon). Latched via `achieved`
    (not just a rising-edge check) so a grasp->drop->regrasp cycle within one episode cannot farm
    this reward more than once -- `achieved` only ever flips False->True, reset back to False on
    the next episode."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.achieved = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.resting_z = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids):
        marker_cfg = self.cfg.params.get("marker_cfg", SceneEntityCfg("marker"))
        self.achieved[env_ids] = False
        self.resting_z[env_ids] = capture_marker_resting_z(self._env, env_ids, marker_cfg)

    def __call__(
        self,
        env,
        dist_threshold: float,
        gripper_closed_threshold: float,
        lift_epsilon: float,
        marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    ) -> torch.Tensor:
        now = secure_grasp_state(
            env, dist_threshold, gripper_closed_threshold, lift_epsilon, self.resting_z, robot_cfg, marker_cfg, ee_frame_cfg
        )
        trigger = now & (~self.achieved)
        self.achieved |= now
        return trigger.float() / env.step_dt


class LiftProgress(ManagerTermBase):
    """v4: best-so-far Δclamp((marker_z - resting_z)/target_lift, 0, 1) per step, gated by
    `grasp_candidate` so an accidental bump/collision (marker moving without ever being grasped)
    can't earn reward.

    `target_lift` (the capped potential's ceiling, i.e. `z_safe` in the plan) is captured per-env
    at reset from the SAME geometry `safe_clearance` uses (cup_rim_z + marker_radius +
    clearance_margin), not a separately hardcoded constant (e.g. NOT a fixed "+15cm") -- so the
    lift target and the safe-lift gate can't drift apart from each other, and this automatically
    tracks wherever the cup actually is instead of an arbitrary fixed height.

    v3 compared each step's phi only to the PREVIOUS step's phi (same class of exploit as v3
    ReachProgress): rising paid out, but so did re-rising to a height already reached earlier in
    the episode after an intervening drop. Tracking `best_phi` (episode-max lift fraction so far)
    and paying only `clamp(phi_now - best_phi, min=0)` means only a genuinely NEW maximum height
    pays out -- rising is rewarded, falling is not penalized (Δ=0, not negative, since we gate on
    the improvement not the raw delta), and re-reaching a previously-attained height pays 0."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.best_phi = torch.zeros(env.num_envs, device=env.device)
        self.resting_z = torch.zeros(env.num_envs, device=env.device)
        self.target_lift = torch.ones(env.num_envs, device=env.device)

    def reset(self, env_ids):
        p = self.cfg.params
        marker_cfg = p.get("marker_cfg", SceneEntityCfg("marker"))
        cup_cfg = p.get("cup_cfg", SceneEntityCfg("cup1"))
        self.resting_z[env_ids] = capture_marker_resting_z(self._env, env_ids, marker_cfg)
        cup_rim_z = capture_cup_rim_z(self._env, env_ids, p["cup_height"], cup_cfg)
        target_center_z = cup_rim_z + p["marker_radius"] + p["clearance_margin"]
        self.target_lift[env_ids] = (target_center_z - self.resting_z[env_ids]).clamp(min=1e-3)
        self.best_phi[env_ids] = 0.0

    def __call__(
        self,
        env,
        dist_threshold: float,
        gripper_closed_threshold: float,
        cup_height: float,
        marker_radius: float,
        clearance_margin: float,
        marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
        cup_cfg: SceneEntityCfg = SceneEntityCfg("cup1"),
    ) -> torch.Tensor:
        marker: RigidObject = env.scene[marker_cfg.name]
        phi_now = torch.clamp((marker.data.root_pos_w[:, 2] - self.resting_z) / self.target_lift, 0.0, 1.0)
        improvement = torch.clamp(phi_now - self.best_phi, min=0.0)
        self.best_phi = torch.maximum(self.best_phi, phi_now)

        gate = grasp_candidate_state(env, dist_threshold, gripper_closed_threshold, robot_cfg, marker_cfg, ee_frame_cfg)
        return gate.float() * improvement / env.step_dt


class SafeLiftEvent(ManagerTermBase):
    """One-shot, episode-latched bonus the first time the marker is both securely grasped AND
    clears the cup rim with margin (`safe_clearance`, using orientation-aware `marker_lowest_z`,
    not just the marker's center height)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.achieved = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.resting_z = torch.zeros(env.num_envs, device=env.device)
        self.cup_rim_z = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids):
        p = self.cfg.params
        marker_cfg = p.get("marker_cfg", SceneEntityCfg("marker"))
        cup_cfg = p.get("cup_cfg", SceneEntityCfg("cup1"))
        self.achieved[env_ids] = False
        self.resting_z[env_ids] = capture_marker_resting_z(self._env, env_ids, marker_cfg)
        self.cup_rim_z[env_ids] = capture_cup_rim_z(self._env, env_ids, p["cup_height"], cup_cfg)

    def __call__(
        self,
        env,
        dist_threshold: float,
        gripper_closed_threshold: float,
        lift_epsilon: float,
        marker_half_length: float,
        marker_radius: float,
        clearance_margin: float,
        cup_height: float,
        marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
        cup_cfg: SceneEntityCfg = SceneEntityCfg("cup1"),
    ) -> torch.Tensor:
        secure_grasp = secure_grasp_state(
            env, dist_threshold, gripper_closed_threshold, lift_epsilon, self.resting_z, robot_cfg, marker_cfg, ee_frame_cfg
        )
        safe_clearance = safe_clearance_state(env, marker_half_length, marker_radius, clearance_margin, self.cup_rim_z, marker_cfg)

        now = secure_grasp & safe_clearance
        trigger = now & (~self.achieved)
        self.achieved |= now
        return trigger.float() / env.step_dt


class AboveCupProgress(ManagerTermBase):
    """Δ(1 - tanh(xy_dist(marker,cup)/std)) per step, gated on `secure_grasp AND safe_clearance`.
    XY-only (not full 3D) so this specifically rewards *carrying* the marker toward the cup while
    safely above the rim -- dragging it there along the table keeps the gate at 0 the whole time,
    since safe_clearance requires clearing the rim. phi/prev_phi update every step regardless of
    the gate, so a gate that flips back on never releases a backlog of accumulated-but-unpaid
    progress -- only the instantaneous per-step delta at the moment the gate is actually on ever
    pays out."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.phi = torch.zeros(env.num_envs, device=env.device)
        self.resting_z = torch.zeros(env.num_envs, device=env.device)
        self.cup_rim_z = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids):
        p = self.cfg.params
        marker_cfg = p.get("marker_cfg", SceneEntityCfg("marker"))
        cup_cfg = p.get("cup_cfg", SceneEntityCfg("cup1"))
        self.resting_z[env_ids] = capture_marker_resting_z(self._env, env_ids, marker_cfg)
        self.cup_rim_z[env_ids] = capture_cup_rim_z(self._env, env_ids, p["cup_height"], cup_cfg)

        marker: RigidObject = self._env.scene[marker_cfg.name]
        cup: RigidObject = self._env.scene[cup_cfg.name]
        xy_dist = torch.linalg.vector_norm(marker.data.root_pos_w[:, :2] - cup.data.root_pos_w[:, :2], dim=1)
        self.phi[env_ids] = (1.0 - torch.tanh(xy_dist / p["std"]))[env_ids]

    def __call__(
        self,
        env,
        std: float,
        dist_threshold: float,
        gripper_closed_threshold: float,
        lift_epsilon: float,
        marker_half_length: float,
        marker_radius: float,
        clearance_margin: float,
        cup_height: float,
        marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
        cup_cfg: SceneEntityCfg = SceneEntityCfg("cup1"),
    ) -> torch.Tensor:
        marker: RigidObject = env.scene[marker_cfg.name]
        cup: RigidObject = env.scene[cup_cfg.name]
        xy_dist = torch.linalg.vector_norm(marker.data.root_pos_w[:, :2] - cup.data.root_pos_w[:, :2], dim=1)
        phi_now = 1.0 - torch.tanh(xy_dist / std)
        prev_phi = self.phi.clone()
        self.phi[:] = phi_now

        secure_grasp = secure_grasp_state(
            env, dist_threshold, gripper_closed_threshold, lift_epsilon, self.resting_z, robot_cfg, marker_cfg, ee_frame_cfg
        )
        safe_clearance = safe_clearance_state(env, marker_half_length, marker_radius, clearance_margin, self.cup_rim_z, marker_cfg)
        gate = secure_grasp & safe_clearance

        raw = (self.phi - prev_phi) / env.step_dt
        return gate.float() * raw


class InsertionProgress(ManagerTermBase):
    """Δ(1 - tanh(|marker_z - target_insert_z|/std_z)) per step, gated on `secure_grasp AND
    xy_aligned`. `target_insert_z` is read from the SAME success `z_range`
    `terminations.marker_in_cup` uses (its midpoint), not a separately hardcoded number, so the
    shaping target and the termination's success geometry can't drift apart.

    Deliberately does NOT also require `safe_clearance`: right before a real success the marker
    is descending *into* the cup, so safe_clearance (which requires clearing the rim) goes False
    by design at exactly the moment insertion should be rewarded. Gating on it here would
    silently kill the reward right when it matters most -- this omission is intentional, not an
    oversight."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.phi = torch.zeros(env.num_envs, device=env.device)
        self.resting_z = torch.zeros(env.num_envs, device=env.device)
        self.target_z = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids):
        p = self.cfg.params
        marker_cfg = p.get("marker_cfg", SceneEntityCfg("marker"))
        cup_cfg = p.get("cup_cfg", SceneEntityCfg("cup1"))
        z_min, z_max = p["success_z_range"]
        self.resting_z[env_ids] = capture_marker_resting_z(self._env, env_ids, marker_cfg)

        cup: RigidObject = self._env.scene[cup_cfg.name]
        self.target_z[env_ids] = cup.data.root_pos_w[env_ids, 2] + 0.5 * (z_min + z_max)

        marker: RigidObject = self._env.scene[marker_cfg.name]
        phi_all = 1.0 - torch.tanh((marker.data.root_pos_w[:, 2] - self.target_z).abs() / p["std_z"])
        self.phi[env_ids] = phi_all[env_ids]

    def __call__(
        self,
        env,
        std_z: float,
        success_z_range: tuple[float, float],
        xy_align_threshold: float,
        dist_threshold: float,
        gripper_closed_threshold: float,
        lift_epsilon: float,
        marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
        cup_cfg: SceneEntityCfg = SceneEntityCfg("cup1"),
    ) -> torch.Tensor:
        marker: RigidObject = env.scene[marker_cfg.name]
        phi_now = 1.0 - torch.tanh((marker.data.root_pos_w[:, 2] - self.target_z).abs() / std_z)
        prev_phi = self.phi.clone()
        self.phi[:] = phi_now

        secure_grasp = secure_grasp_state(
            env, dist_threshold, gripper_closed_threshold, lift_epsilon, self.resting_z, robot_cfg, marker_cfg, ee_frame_cfg
        )
        xy_aligned = xy_aligned_state(env, xy_align_threshold, marker_cfg, cup_cfg)
        gate = secure_grasp & xy_aligned

        raw = (self.phi - prev_phi) / env.step_dt
        return gate.float() * raw
