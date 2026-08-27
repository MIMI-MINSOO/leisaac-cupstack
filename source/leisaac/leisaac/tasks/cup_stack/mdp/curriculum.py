"""Phase 8: mixture-of-regions curriculum for the marker's reset placement.

Design (see the squishy-dreaming-sun plan, section D): `reset_root_state_uniform` only supports a
single uniform range, so a mixture (weighted choice among several regions, expanding as training
progresses) needs a custom EventTerm -- that's `MarkerRegionReset` below. Stage advancement reuses
IsaacLab's own `mdp.modify_env_param` CurriculumTerm (iteration-count based, via
`env.common_step_counter`) rather than a bespoke counter, per the plan's explicit recommendation.

Regions are defined as (dx, dy) offsets from the FIXED cup position (cup1 is kinematic, never
randomized -- see cup_stack_env_cfg.py's domain_randomization call), not absolute world
coordinates, so the curriculum stays correct if CUP1_POS ever changes. Cross-object overlap is
enforced by rejection sampling against `min_distance` (see cup_stack_env_cfg.py's
MARKER_CUP_MIN_DISTANCE -- 13cm, derived from marker half-length 7cm + cup radius 3.5cm + ~2.5cm
grasp/insertion clearance, NOT the originally-proposed 8-10cm which risks body overlap).

Measured vs estimated, explicitly separated:
  - Stage 0 region == the CURRENT (already-shipped, already-training-validated) +-3cm/+-60deg
    range around the demo marker position. Not a new claim.
  - Stage 1 region (+-8cm, full +-180deg yaw) is bounded well inside the single-height jaw
    reachability arc measured by check_workspace_coords.py (jaw_pos_b x in [-0.15,0.20], y in
    [-0.21,-0.37] at the default arm height) with a safety margin -- reasonably confident, but
    that sweep only varied shoulder_pan at one fixed shoulder_lift/elbow_flex, so it is NOT a full
    multi-joint reachability proof.
    ESTIMATED, not fully measured; revalidate empirically before relying on it for a long run.
  - Stages 2+ (wider table coverage, eventual cup randomization) are deliberately NOT implemented
    here -- they need the fuller multi-joint reachability sweep the plan calls for before any
    concrete range can be justified. `MarkerRegionReset.stage` is written to accept more stages
    (`_STAGE_REGIONS` is the single place to extend), so adding them later is a config-only change,
    not a code change.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz, sample_uniform

# (weight, dx_range, dy_range, yaw_range) mixture components per stage. dx/dy are offsets from the
# cup's current xy (not the marker's demo position), so a component's own range is centered on 0.
_STAGE_REGIONS: dict[int, list[tuple[float, tuple[float, float], tuple[float, float], tuple[float, float]]]] = {
    # Stage 0: identical to the pre-curriculum domain_randomize_0 range (measured/shipped, not new).
    0: [(1.0, (0.13, 0.19), (-0.06, 0.0), (-1.0472, 1.0472))],
    # Stage 1: widen around the same demo-local anchor. ESTIMATED-safe per the reachability note
    # above -- narrower than the full measured jaw arc, with margin, but not itself re-measured.
    1: [(1.0, (0.08, 0.24), (-0.11, 0.05), (-3.14159, 3.14159))],
}
_MAX_STAGE = max(_STAGE_REGIONS)


class MarkerRegionReset(ManagerTermBase):
    """EventTerm (mode="reset"): samples the marker's xy from the current stage's region mixture,
    offset from the cup's live position, rejecting draws closer than `min_distance` to the cup.
    `self.stage` is a plain mutable int attribute -- the curriculum term below writes it directly
    via `mdp.modify_env_param`'s dotted-address setter, no extra plumbing needed.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stage: int = 0

    def __call__(
        self,
        env,
        env_ids: torch.Tensor,
        min_distance: float,
        marker_z: float,
        marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
        cup_cfg: SceneEntityCfg = SceneEntityCfg("cup1"),
        max_resample_attempts: int = 16,
    ) -> None:
        marker: RigidObject = env.scene[marker_cfg.name]
        cup: RigidObject = env.scene[cup_cfg.name]
        device = env.device
        n = env_ids.numel()
        if n == 0:
            return

        stage = min(self.stage, _MAX_STAGE)
        components = _STAGE_REGIONS[stage]
        weights = torch.tensor([w for w, *_ in components], device=device)
        comp_idx = torch.multinomial(weights, n, replacement=True)

        cup_xy = cup.data.root_pos_w[env_ids, :2]
        dx = torch.zeros(n, device=device)
        dy = torch.zeros(n, device=device)
        yaw = torch.zeros(n, device=device)
        for i, (_, dx_range, dy_range, yaw_range) in enumerate(components):
            mask = comp_idx == i
            cnt = int(mask.sum().item())
            if cnt == 0:
                continue
            dx[mask] = sample_uniform(dx_range[0], dx_range[1], (cnt,), device)
            dy[mask] = sample_uniform(dy_range[0], dy_range[1], (cnt,), device)
            yaw[mask] = sample_uniform(yaw_range[0], yaw_range[1], (cnt,), device)

        # rejection-resample any draw that lands closer than min_distance to the cup
        for _ in range(max_resample_attempts):
            dist = torch.linalg.vector_norm(torch.stack([dx, dy], dim=-1), dim=-1)
            too_close = dist < min_distance
            if not bool(too_close.any()):
                break
            bad = too_close.nonzero(as_tuple=True)[0]
            comp_idx_bad = comp_idx[bad]
            for i, (_, dx_range, dy_range, yaw_range) in enumerate(components):
                mask = comp_idx_bad == i
                cnt = int(mask.sum().item())
                if cnt == 0:
                    continue
                idx = bad[mask]
                dx[idx] = sample_uniform(dx_range[0], dx_range[1], (cnt,), device)
                dy[idx] = sample_uniform(dy_range[0], dy_range[1], (cnt,), device)
                yaw[idx] = sample_uniform(yaw_range[0], yaw_range[1], (cnt,), device)
        else:
            # exhausted attempts -- clamp remaining offenders radially out to min_distance rather
            # than risk a body-overlapping spawn.
            dist = torch.linalg.vector_norm(torch.stack([dx, dy], dim=-1), dim=-1)
            too_close = dist < min_distance
            if bool(too_close.any()):
                scale = min_distance / dist[too_close].clamp(min=1e-6)
                dx[too_close] *= scale
                dy[too_close] *= scale

        # cup_xy is already world-frame (root_pos_w includes each env's origin offset) -- no
        # separate env_origins add needed here.
        pos = torch.zeros(n, 3, device=device)
        pos[:, 0] = cup_xy[:, 0] + dx
        pos[:, 1] = cup_xy[:, 1] + dy
        pos[:, 2] = marker_z

        quat = quat_from_euler_xyz(
            torch.zeros(n, device=device), torch.zeros(n, device=device), yaw
        )
        root_state = torch.zeros(n, 13, device=device)
        root_state[:, 0:3] = pos
        root_state[:, 3:7] = quat
        marker.write_root_state_to_sim(root_state, env_ids=env_ids)


def marker_curriculum_stage(
    env,
    env_ids,
    old_value: Any,
    num_steps_stage1: int,
) -> Any:
    """`modify_fn` for `mdp.modify_env_param`, targeting
    `event_manager.cfg.marker_region_reset.func.stage`. Advances Stage 0 -> Stage 1 once
    `env.common_step_counter` crosses `num_steps_stage1`; NO_CHANGE otherwise (see
    `modify_env_param`'s docstring for why NO_CHANGE, not returning old_value, is used)."""
    from isaaclab.envs.mdp.curriculums import modify_env_param

    target_stage = 1 if env.common_step_counter > num_steps_stage1 else 0
    if target_stage == old_value:
        return modify_env_param.NO_CHANGE
    return target_stage
