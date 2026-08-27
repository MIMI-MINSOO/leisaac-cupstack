from pathlib import Path

import isaaclab.envs.mdp as isaaclab_mdp
import isaaclab.sim as sim_utils
import leisaac.enhance.envs.mdp as enhance_mdp
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass
from leisaac.utils.constant import ASSETS_ROOT

from ..template import (
    SingleArmObservationsCfg,
    SingleArmTaskEnvCfg,
    SingleArmTaskSceneCfg,
    SingleArmTerminationsCfg,
)
from . import mdp

CUP_USD_PATH = str(Path(ASSETS_ROOT) / "objects" / "cup.usd")
MARKER_USD_PATH = str(Path(ASSETS_ROOT) / "objects" / "marker" / "marker.usd")

# --- workspace layout (meters). Table top surface sits at z = 0.0 ---
TABLE_SIZE = (2.2, 2.6, 0.4)
TABLE_POS = (0.0, -0.1, -0.2)  # center; top face at z = 0.0
GROUND_Z = -0.4
ROBOT_POS = (0.0, -0.35, 0.0)  # mounted on the table, facing +y
CUP1_POS = (0.0, -0.05, 0.0)  # the cup the marker gets placed into; fixed 0.3m from the robot base along +y

# The SO101 USD puts its root origin 3.01cm above the underside of the base plate (measured:
# the `base` link's bbox runs z = +0.0301 .. +0.1021 in the robot's own frame). Placing the
# root at z = 0 therefore leaves the arm hovering that far above the table -- which is how all
# of the recorded demonstrations were captured, and fix_root_link keeps it there.
# Rather than move the robot (which would invalidate that data), this riser fills the gap, so
# the sim shows the same spacer that sits under the real arm during inference.
# Footprint matches the base plate: x -0.0347..+0.0763, y -0.0489..+0.0467.
RISER_HEIGHT = 0.0301
RISER_SIZE = (0.111, 0.096, RISER_HEIGHT)
RISER_POS = (ROBOT_POS[0] + 0.0208, ROBOT_POS[1] - 0.0011, RISER_HEIGHT / 2.0)

# marker: converted from a scanned board-marker mesh (raw asset is ~4.98m long along local X).
# Scaled down to a real board-marker length (~14cm); the mesh is centered on its own axis, so
# it already rests flat on the table with an identity rotation.
_MARKER_RAW_LENGTH = 4.983917951583862
_MARKER_RAW_RADIUS = 0.3200559914112091
MARKER_LENGTH = 0.14
MARKER_SCALE = MARKER_LENGTH / _MARKER_RAW_LENGTH
MARKER_RADIUS = _MARKER_RAW_RADIUS * MARKER_SCALE
MARKER_POS = (0.16, -0.08, MARKER_RADIUS)  # resting on its side; kept clear of the cup

# Reward shaping (CupStackRewardsCfg v3): marker rests on its side with its root (center) at
# z == MARKER_RADIUS, so that -- not 0 -- is the "on the table" baseline.
MARKER_HALF_LENGTH = MARKER_LENGTH / 2.0

# cup: 7cm across (radius 0.035), 9.5cm tall, root at its base -> rim at CUP_HEIGHT above the
# root (see mdp/terminations.py's marker_in_cup docstring for the measurement). Read live per-env
# from the cup's actual root Z at runtime (mdp/rewards.py's _capture_cup_rim_z), not a hardcoded
# world-frame constant -- this is only the shape constant.
CUP_HEIGHT = 0.095

# "Safe" lift/transport height: the marker's lowest point (mdp.marker_lowest_z, orientation-aware)
# must clear the cup rim by this much before above_cup_progress/insertion_progress/safe_lift_event
# activate. lift_progress's per-env target is derived from this same margin (see LiftProgress.
# reset in mdp/rewards.py) so the two can't drift apart.
SAFE_CLEARANCE_MARGIN = 0.01

# XY alignment gate for insertion_progress -- deliberately looser than the success termination's
# own xy_threshold (0.035, the cup radius) so descent-toward-the-target-Z gets rewarded slightly
# before the marker is already precisely centered, instead of only once it already meets final
# placement precision.
XY_ALIGN_THRESHOLD = 0.05

# Grasp thresholds -- calibrated by replaying real teleop demos through a live sim and reading the
# true jaw position (ee_frame target index 1, "jaw" + object-detection offset -- NOT the index-0
# "gripper" link that the recorded `ee_frame_state` *observation* term uses, a different frame).
# Positive (source/leisaac/datasets/cup_stack.hdf5, marker starts rising): jaw-to-marker distance
# 0.004-0.025m, gripper joint 0.029-0.110. Hard-negative (cupstack_mimic_failed.hdf5, gripper
# closes near the marker but it never rises): distance mostly >0.08m (median 0.119), gripper
# values overlap positives less cleanly (some over-closed past -0.13, past where a held marker
# would stop it) -- distance is the primary discriminator, gripper a secondary one.
GRASP_DIST_THRESHOLD = 0.03
GRASP_GRIPPER_CLOSED_THRESHOLD = 0.15
GRASP_LIFT_EPSILON = 0.005  # marker must rise this much above its own resting Z to count as held

# Phase 8 curriculum (mdp/curriculum.py): min center-to-center xy distance enforced between marker
# and cup reset positions. 7cm marker half-length + 3.5cm cup radius (bodies just touching) + ~2.5cm
# grasp/insertion clearance margin -- NOT the originally-proposed 8-10cm, which risks body overlap.
MARKER_CUP_MIN_DISTANCE = 0.13
# common_step_counter threshold for Stage 0 -> Stage 1.
# Set to 0 = start directly in Stage 1 (the WIDE randomization range). Phase 10 measured GRPO's
# real throughput at ~27s/step, which makes the original 50_000 placeholder ~16 days of wall
# clock -- unusable. More importantly, the project's goal is to widen the policy's in-distribution
# range, and the SFT checkpoint already supplies the warm start a curriculum would otherwise
# build up to, so training directly on the wide range is both faster and a more direct test.
# Restore a nonzero value here to re-enable the staged curriculum.
CURRICULUM_STAGE1_STEPS = 0

# task_success RewTerm weight = SUCCESS_REWARD_SCALE / step_dt (see CupStackRewardedEnvCfg.
# __post_init__) so the one-shot success bonus is worth exactly this many points, independent of
# sim frequency -- same rescale trick as the shaping terms' internal /env.step_dt.
SUCCESS_REWARD_SCALE = 8.0

# enclosing "room" so every camera (especially the wrist camera, which can point in any
# direction during manipulation) always renders a surface instead of true empty void/black.
ROOM_HALF_EXTENT = 10.0  # room footprint is (2*ROOM_HALF_EXTENT) x (2*ROOM_HALF_EXTENT) meters
ROOM_WALL_THICKNESS = 0.2
CEILING_Z = 5.0
_ROOM_WALL_HEIGHT = CEILING_Z - GROUND_Z
_ROOM_WALL_CENTER_Z = (CEILING_Z + GROUND_Z) / 2.0
_ROOM_MATERIAL = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 1.0), roughness=0.9)


def _wall_cfg(prim_suffix: str, pos: tuple[float, float, float], size: tuple[float, float, float]) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=f"/World/{prim_suffix}",
        spawn=sim_utils.CuboidCfg(size=size, visual_material=_ROOM_MATERIAL),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
    )


def _cup_cfg(prim_suffix: str, pos: tuple[float, float, float]) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_suffix}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=CUP_USD_PATH,
            # kinematic: pinned to the table, immune to being pushed/knocked over by the gripper.
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, kinematic_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=(1.0, 0.0, 0.0, 0.0)),
    )


def _marker_cfg() -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Marker",
        spawn=sim_utils.UsdFileCfg(
            usd_path=MARKER_USD_PATH,
            scale=(MARKER_SCALE, MARKER_SCALE, MARKER_SCALE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                # Without an explicit max_depenetration_velocity, PhysX resolves any detected
                # interpenetration (e.g. an untrained policy's gripper clipping into the marker)
                # by pushing the bodies apart at up to its (large) global default speed. Combined
                # with the marker's tiny mass (0.02kg, so the same impulse -> much more speed than
                # a heavier object) and its collision shape being an automatic convexHull fallback
                # around a raw scanned mesh (see the recurring "falling back to convexHull
                # approximation" PhysX warning -- not a clean primitive, so penetration can read
                # deeper than the visual shape suggests), this is exactly the combination that
                # produces PhysX's "object launched meters away" failure mode -- which is what was
                # observed in the GUI (marker ending up ~1m from a ±2cm-range spawn).
                #
                # Values below mirror IsaacLab's own Franka Lift-cube RewardsCfg reference
                # (isaaclab_tasks/manager_based/manipulation/lift/config/franka/joint_pos_env_cfg.py:53-59),
                # which sets exactly this to keep its manipulated cube stable under contact --
                # max_depenetration_velocity lowered further here (5.0 -> 2.0) since our marker is
                # lighter and mesh-based rather than a clean box collider.
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0,
                max_linear_velocity=1000.0,
                max_depenetration_velocity=2.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.02),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=MARKER_POS, rot=(1.0, 0.0, 0.0, 0.0)),
    )


@configclass
class CupStackSceneCfg(SingleArmTaskSceneCfg):
    """Scene configuration for the marker-in-cup task: a simple table, a cup, and a marker."""

    scene: AssetBaseCfg = AssetBaseCfg(
        # A plain white cuboid instead of GroundPlaneCfg: GroundPlaneCfg's "color" is only a tint
        # multiplied on top of its baked-in grid texture, so it can never actually look solid white.
        # Kept at a fixed global path, not the per-env "{ENV_REGEX_NS}" template -- one large plane
        # comfortably covers every cloned env regardless of env_spacing.
        prim_path="/World/Ground",
        spawn=sim_utils.CuboidCfg(
            size=(100.0, 100.0, 0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 1.0), roughness=0.9),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, GROUND_Z - 0.05)),
    )

    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Light",
        spawn=sim_utils.DomeLightCfg(color=(1.0, 1.0, 1.0), intensity=3000.0),
    )

    # the enclosing room blocks the DomeLight's path to its "infinite sky", so add a ceiling-mounted
    # panel light (like a real fluorescent fixture) as the room's actual primary light source.
    ceiling_light: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/CeilingLight",
        spawn=sim_utils.DiskLightCfg(color=(1.0, 1.0, 1.0), intensity=15000.0, radius=3.0),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, CEILING_Z - 0.1), rot=(1.0, 0.0, 0.0, 0.0)),
    )

    # enclosing room (walls + ceiling) so the wrist camera never sees empty void, matching the
    # always-something-visible background a real camera would have. White to match the floor.
    wall_north: AssetBaseCfg = _wall_cfg(
        "WallNorth",
        pos=(0.0, ROOM_HALF_EXTENT, _ROOM_WALL_CENTER_Z),
        size=(2 * ROOM_HALF_EXTENT, ROOM_WALL_THICKNESS, _ROOM_WALL_HEIGHT),
    )
    wall_south: AssetBaseCfg = _wall_cfg(
        "WallSouth",
        pos=(0.0, -ROOM_HALF_EXTENT, _ROOM_WALL_CENTER_Z),
        size=(2 * ROOM_HALF_EXTENT, ROOM_WALL_THICKNESS, _ROOM_WALL_HEIGHT),
    )
    wall_east: AssetBaseCfg = _wall_cfg(
        "WallEast",
        pos=(ROOM_HALF_EXTENT, 0.0, _ROOM_WALL_CENTER_Z),
        size=(ROOM_WALL_THICKNESS, 2 * ROOM_HALF_EXTENT, _ROOM_WALL_HEIGHT),
    )
    wall_west: AssetBaseCfg = _wall_cfg(
        "WallWest",
        pos=(-ROOM_HALF_EXTENT, 0.0, _ROOM_WALL_CENTER_Z),
        size=(ROOM_WALL_THICKNESS, 2 * ROOM_HALF_EXTENT, _ROOM_WALL_HEIGHT),
    )
    ceiling: AssetBaseCfg = _wall_cfg(
        "Ceiling",
        pos=(0.0, 0.0, CEILING_Z),
        size=(2 * ROOM_HALF_EXTENT, 2 * ROOM_HALF_EXTENT, ROOM_WALL_THICKNESS),
    )

    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=TABLE_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.45, 0.30), roughness=0.7),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_POS),
    )

    # Spacer under the robot, filling the 3.01cm the USD's origin offset leaves open (see
    # RISER_*). Visual only -- the robot's root is fixed, so nothing needs to be held up, and a
    # collider flush against the base would only generate contacts.
    robot_riser: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/RobotRiser",
        spawn=sim_utils.CuboidCfg(
            size=RISER_SIZE,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.25, 0.28), roughness=0.8),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=RISER_POS),
    )

    cup1: RigidObjectCfg = _cup_cfg("Cup1", CUP1_POS)
    marker: RigidObjectCfg = _marker_cfg()


@configclass
class CupStackStateSceneCfg(CupStackSceneCfg):
    """CupStackSceneCfg with the wrist/front TiledCameras dropped.

    Excluding images from CupStackStateObservationsCfg alone is not enough -- InteractiveScene
    still spawns and renders every camera *in the scene*, regardless of which observation terms
    read them. At num_envs=512 that tiles all 512 cameras into one giant render target (e.g.
    ~14720x11040 for 640x480 cams) and OOMs a 24GB GPU well before any RL step runs. Setting a
    scene field to None is the actual "don't spawn this" switch -- InteractiveScene skips None
    fields (isaaclab/scene/interactive_scene.py:_add_entities_from_cfg).
    """

    wrist: TiledCameraCfg | None = None
    front: TiledCameraCfg | None = None


# Thresholds measured from the assets in the running scene -- see marker_in_cup's docstring.
# A marker standing in the cup sits at dz = +0.074 / tilt 13deg; one balanced flat across the
# rim reaches nearly the same height (dz = +0.105) but tilt 90deg, so the tilt term is what
# keeps that from counting as a placement.
#
# Shared (not duplicated) between TerminationsCfg.success and CupStackRewardsCfg.task_success
# below, at module level: @configclass rewrites mutable field defaults like DoneTerm(...) into
# `field(default_factory=...)` (see isaaclab/utils/configclass.py), so class-level attribute
# access such as `TerminationsCfg.success` doesn't work -- only an *instance*'s does.
MARKER_IN_CUP_SUCCESS_PARAMS = {
    "marker_cfg": SceneEntityCfg("marker"),
    "cup_cfg": SceneEntityCfg("cup1"),
    "xy_threshold": 0.035,  # cup radius
    "z_range": (0.03, 0.09),
    "max_tilt_deg": 45.0,
    "require_rest_pose": False,  # placing the marker counts; returning to rest is not required
}


@configclass
class TerminationsCfg(SingleArmTerminationsCfg):
    """Termination configuration: success when the marker is placed inside the cup."""

    success = DoneTerm(func=mdp.marker_in_cup, params={**MARKER_IN_CUP_SUCCESS_PARAMS, "verbose": True})


_GRASP_PARAMS = {
    "dist_threshold": GRASP_DIST_THRESHOLD,
    "gripper_closed_threshold": GRASP_GRIPPER_CLOSED_THRESHOLD,
}
_CLEARANCE_PARAMS = {
    "marker_half_length": MARKER_HALF_LENGTH,
    "marker_radius": MARKER_RADIUS,
    "clearance_margin": SAFE_CLEARANCE_MARGIN,
    "cup_height": CUP_HEIGHT,
}


@configclass
class CupStackRewardsCfg:
    """Progress-based reward shaping (v3): rewards *improvement* toward each stage, not sitting in
    a good state, following the sequence Reach -> Secure Grasp -> Lift -> Safe Lift -> Above-Cup
    XY Align -> Insertion -> Success (+ a small per-second time penalty).

    v2 (Clean Baseline v2 diagnosis) had already dropped a `grasping_marker` state reward for the
    same class of exploit (paid out every step a geometric condition held, regardless of whether
    the marker was actually supported -- a 100K-step run converged to exactly that: the predicate
    saturated while the marker never left the table). v3 goes further: v2's remaining
    `reaching_marker`/`cup_progress` were themselves still absolute-state (tanh-kernel) rewards
    that keep paying out for standing still in a good spot, and `cup_progress`'s single 3D
    root-to-root distance let the policy earn "transport" reward by dragging the marker along the
    table instead of actually lifting it. v3 replaces every shaping term with a *potential-based
    delta* (Δphi/dt, see mdp.rewards' ManagerTermBase classes) so holding a good state nets zero,
    and splits grasp/lift/transport/insertion into physically-gated stages so each one can only be
    farmed by the specific behavior it's meant to reward:

    - `lift_progress` gated on `grasp_candidate` (gripper closed + jaw near marker) so an
      accidental bump can't earn lift reward.
    - `above_cup_progress`/`insertion_progress`/`safe_lift_event` additionally gated on
      `secure_grasp` (grasp_candidate AND the marker has actually risen) and/or `safe_clearance`
      (orientation-aware marker_lowest_z clears the cup rim) -- dragging the marker to the cup
      along the table keeps these gates off the whole time.
    - `secure_grasp_event`/`safe_lift_event` are one-shot, episode-latched (not just rising-edge),
      so a grasp/drop/regrasp cycle can't be farmed for repeat bonuses.

    See GRPO_PI0_HANDOFF.md and the squishy-dreaming-sun plan for the full design rationale.
    """

    reach_progress = RewTerm(
        func=mdp.ReachProgress,
        params={"std": 0.1, **_GRASP_PARAMS, "lift_epsilon": GRASP_LIFT_EPSILON},
        weight=2.0,
    )

    secure_grasp_event = RewTerm(
        func=mdp.SecureGraspEvent,
        params={**_GRASP_PARAMS, "lift_epsilon": GRASP_LIFT_EPSILON},
        weight=3.0,
    )

    lift_progress = RewTerm(
        func=mdp.LiftProgress,
        params={**_GRASP_PARAMS, "cup_height": CUP_HEIGHT, "marker_radius": MARKER_RADIUS, "clearance_margin": SAFE_CLEARANCE_MARGIN},
        weight=4.0,
    )

    safe_lift_event = RewTerm(
        func=mdp.SafeLiftEvent,
        params={**_GRASP_PARAMS, "lift_epsilon": GRASP_LIFT_EPSILON, **_CLEARANCE_PARAMS},
        weight=2.0,
    )

    above_cup_progress = RewTerm(
        func=mdp.AboveCupProgress,
        params={"std": 0.15, **_GRASP_PARAMS, "lift_epsilon": GRASP_LIFT_EPSILON, **_CLEARANCE_PARAMS},
        weight=3.0,
    )

    insertion_progress = RewTerm(
        func=mdp.InsertionProgress,
        params={
            "std_z": 0.03,
            "success_z_range": MARKER_IN_CUP_SUCCESS_PARAMS["z_range"],
            "xy_align_threshold": XY_ALIGN_THRESHOLD,
            **_GRASP_PARAMS,
            "lift_epsilon": GRASP_LIFT_EPSILON,
        },
        weight=3.0,
    )

    # Same success predicate as TerminationsCfg.success (shares MARKER_IN_CUP_SUCCESS_PARAMS so
    # the two can't drift apart) -- verbose=False since the termination's own copy already logs.
    task_success = RewTerm(
        func=mdp.marker_in_cup,
        params={**MARKER_IN_CUP_SUCCESS_PARAMS, "verbose": False},
        weight=1.0,  # rescaled to SUCCESS_REWARD_SCALE/step_dt in CupStackRewardedEnvCfg.__post_init__
    )

    # Constant per-step signal; weight is "reward per second" directly (see mdp.time_penalty).
    time_penalty = RewTerm(func=mdp.time_penalty, weight=-0.03)

    action_rate = RewTerm(func=isaaclab_mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=isaaclab_mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": SceneEntityCfg("robot")})


@configclass
class CupStackCurriculumCfg:
    """Phase 8: advances mdp.MarkerRegionReset.stage (0 -> 1) once training has run past
    CURRICULUM_STAGE1_STEPS env steps. Reuses IsaacLab's own mdp.modify_env_param (dotted-address
    getter/setter on the event term instance) instead of a bespoke counter -- see mdp/curriculum.py
    for why, and for why stages 2+ aren't defined yet."""

    marker_region_stage = CurrTerm(
        func=isaaclab_mdp.modify_env_param,
        params={
            "address": "event_manager.cfg.marker_region_reset.func.stage",
            "modify_fn": mdp.marker_curriculum_stage,
            "modify_params": {"num_steps_stage1": CURRICULUM_STAGE1_STEPS},
        },
    )


@configclass
class CupStackEnvCfg(SingleArmTaskEnvCfg):
    """Configuration for the marker-in-cup environment."""

    scene: CupStackSceneCfg = CupStackSceneCfg(env_spacing=8.0)

    observations: SingleArmObservationsCfg = SingleArmObservationsCfg()

    terminations: TerminationsCfg = TerminationsCfg()

    curriculum: CupStackCurriculumCfg = CupStackCurriculumCfg()

    task_description: str = "Pick up the marker and place it into the cup, then reset the arm to rest state."

    def __post_init__(self) -> None:
        super().__post_init__()

        # viewport when launching this task in the Isaac Sim UI / stream
        self.viewer.eye = (0.6, -0.9, 0.5)
        self.viewer.lookat = (0.0, -0.1, 0.0)

        # mount the robot on the table
        self.scene.robot.init_state.pos = ROBOT_POS

        # front camera pose tuned by hand in the Isaac Sim GUI: raw local Translate/Orient
        # (quatd) off the Robot/base prim, read directly from the Property panel.
        # convention="opengl" == USD's native camera convention, so this raw quaternion is used as-is.
        # Guarded: CupStackStateSceneCfg sets scene.front = None to drop the camera entirely
        # (see its docstring -- avoids a 512-env TiledCamera render-target OOM for the state-only
        # skrl PPO variant, which doesn't observe images anyway).
        if self.scene.front is not None:
            self.scene.front.offset.pos = (0.0, 0.0, 0.75)
            self.scene.front.offset.rot = (0.0, 0.0, 0.21644, 0.9763)
            self.scene.front.offset.convention = "opengl"

        # cup1 is kinematic and fixed in place (see _cup_cfg) -- no pose randomization for it.
        # Marker placement comes from the Phase 8 mixture-of-regions curriculum (mdp/curriculum.py)
        # instead of a single fixed reset_root_state_uniform range: Stage 0 reproduces the
        # previous +-3cm/+-60deg range exactly (not a behavior change at training start), and
        # CupStackCurriculumCfg advances to wider stages via env.common_step_counter.
        self.events.marker_region_reset = EventTerm(
            func=mdp.MarkerRegionReset,
            mode="reset",
            params={"min_distance": MARKER_CUP_MIN_DISTANCE, "marker_z": MARKER_POS[2]},
        )


@configclass
class CupStackRewardedEnvCfg(CupStackEnvCfg):
    """CupStackEnvCfg + CupStackRewardsCfg, for RL (GRPO/PPO) fine-tuning.

    Kept separate from CupStackEnvCfg (used for teleop data collection, no reward terms) so the
    added reward terms only take effect under this variant's own gym id.
    """

    rewards: CupStackRewardsCfg = CupStackRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()

        # CupStackEnvCfg leaves actions.arm_action/gripper_action MISSING -- teleop scripts fill
        # them in via use_teleop_device() after construction based on which input device is
        # connected. RL calls gym.make() directly with no such step, so pick a fixed action space
        # here: "so101leader" gives plain per-joint JointPositionActionCfg (5 arm joints +
        # gripper), matching the real leader-arm teleop hardware and thus the action space the
        # HDF5 demos / SFT checkpoint were trained on -- not the IK-based keyboard/gamepad one.
        self.use_teleop_device("so101leader")

        # use_teleop_device("so101leader") sets arm_action to a plain JointPositionActionCfg,
        # which passes the raw policy output straight through as an *absolute* joint-position
        # target with no bound (scale=1.0, no clip). The diagnostic script
        # (scripts/reinforcement_learning/skrl/diagnose_cupstack.py) caught a trained policy
        # outputting targets like +12.98 rad on elbow_flex against a real ~+-1.75 rad joint
        # limit -- raw outputs anywhere from ~2 to ~20+ rad all collapse to the same
        # hard-limit-saturated PD behavior, so very different policy outputs are
        # indistinguishable to the simulator. That's a bad action contract for PPO to learn
        # through regardless of the reward design.
        #
        # Replace arm_action with IsaacLab's own bounded action term: raw output is clamped to
        # [-1,1] then linearly rescaled to the joint's real soft_joint_pos_limits (== hard limits
        # here, SO101_FOLLOWER_CFG sets soft_joint_pos_limit_factor=1.0). Now every raw output
        # maps into the joint's actual reachable range, no saturated dead zone. (gripper_action
        # was deliberately left alone here -- separate variable -- see below for why it needed
        # the same fix once the arm's own oscillation was resolved.)
        #
        # That fixed the *magnitude* problem but not a second one the diagnostic script then
        # caught: the raw policy output flips sign almost every control step (60Hz), so even
        # bounded, the commanded target bounces lower<->upper limit every ~16ms -- exactly the
        # GUI "jitter". This isn't an actuator/PD problem, it's that the actuator is faithfully
        # tracking a genuinely discontinuous target. EMAJointPositionToLimitsActionCfg (same
        # clamp+rescale, plus an exponential moving average over the applied target:
        # applied_t = alpha*rescaled_t + (1-alpha)*applied_{t-1}) smooths what actually reaches
        # the joint without requiring the policy's raw output to stop oscillating on its own.
        # alpha=0.2 as a first value -- lower = stronger smoothing, at some cost to
        # responsiveness; see diagnose_cupstack.py to check the applied trajectory is actually
        # smooth before trusting this on a fresh training run.
        self.actions.arm_action = isaaclab_mdp.EMAJointPositionToLimitsActionCfg(
            asset_name="robot",
            joint_names=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
            scale=1.0,
            rescale_to_limits=True,
            alpha=0.2,
        )

        # Exp.4: gripper_action had the exact same unbounded-raw-target problem as arm_action, just
        # not yet fixed because it was left as a separate variable while the arm's oscillation was
        # being diagnosed. The Exp.3 (EMA arm) checkpoint's GUI behavior -- approaches the marker
        # cleanly now, but just "taps"/"flicks" the gripper against it rather than a deliberate
        # squeeze-and-hold -- is explained directly by diagnose_cupstack.py's log: raw gripper
        # action still swings roughly -2.5..+4.1, and with no bound that goes straight through as
        # an absolute target, so the actual joint (soft_joint_pos_limit_factor=1.0, hard limits
        # ~-0.175..+1.745 rad / -10..100 deg) just saturates at fully-closed or fully-open --
        # observed pinned at exactly those two values for many consecutive steps. A gripper that
        # can only ever be fully open or fully closed can't hold a stable partial grip width
        # matched to the marker's ~1.8cm diameter, independent of how much more training happens.
        #
        # Bounded only (no EMA yet -- one variable at a time; gripper open/close doesn't need
        # inter-step smoothing the way a 5-DOF arm trajectory does, and adding EMA here at the same
        # time as the bounding fix would conflate two changes in one experiment). If the policy
        # still drives this to the extremes even once it's bounded to [-1,1], that's evidence for
        # switching to an explicit BinaryJointPositionActionCfg instead of continuous -- but that's
        # a bigger action-space change, worth trying only after this simpler fix is ruled out.
        self.actions.gripper_action = isaaclab_mdp.JointPositionToLimitsActionCfg(
            asset_name="robot",
            joint_names=["gripper"],
            scale=1.0,
            rescale_to_limits=True,
        )

        # RewardManager.compute() returns func(...) * weight * dt (isaaclab/managers/
        # reward_manager.py) -- rescale so a task_success step is worth exactly SUCCESS_REWARD_
        # SCALE, not SUCCESS_REWARD_SCALE*dt, independent of sim frequency.
        self.rewards.task_success.weight = SUCCESS_REWARD_SCALE / (self.sim.dt * self.decimation)

        # 50s (up from the SingleArmTaskEnvCfg default of 25s): current priority is validating the
        # v3 reward/environment redesign itself, not an episode-length ablation, so that's kept as
        # a single fixed value rather than an A/B axis to reduce experimental variables. 50s gives
        # a scratch PPO policy more room for recovery/retries during early training; if trained
        # results show most successes landing well inside 20-25s, shortening the horizon is a
        # reasonable follow-up experiment on its own, not bundled with this one. step_dt logged
        # explicitly so the actual step-count is never ambiguous at launch time.
        self.episode_length_s = 50.0
        step_dt = self.sim.dt * self.decimation
        print(
            f"[CupStack] episode_length_s={self.episode_length_s} -> "
            f"{round(self.episode_length_s / step_dt)} steps (step_dt={step_dt:.6f}s)"
        )

        # SO101_FOLLOWER_CFG's "sts3215-arm" actuator (leisaac/assets/robots/lerobot.py) sets
        # velocity_limit_sim=10 rad/s -- about 95 RPM at the joint, well above the STS3215's own
        # ~52 RPM (~5.45 rad/s) catalog no-load speed. Fine for teleop (bounded by human motion
        # speed), but an RL policy issuing large, uncorrelated joint-position targets every
        # control step can actually drive the arm at that speed, which is what was flinging the
        # marker via fast, wild swings rather than deliberate motion. Diagnostic value (not yet
        # measured from the real arm): 3.0 rad/s, about half the servo's catalog max -- lower
        # since manipulation loads/contact slow it further versus an unloaded catalog spec.
        #
        # Overridden here (Rewarded* variants only, not the global SO101_FOLLOWER_CFG) so teleop
        # data collection (CupStackEnvCfg) and every other leisaac SO101 task keep the original
        # limit -- only .replace()'d copies are touched, the shared global config object and its
        # nested actuators dict are never mutated in place. gripper_action is left at 10 rad/s;
        # this is about the arm swinging, not the gripper.
        arm_actuator = self.scene.robot.actuators["sts3215-arm"]
        new_actuators = dict(self.scene.robot.actuators)
        new_actuators["sts3215-arm"] = arm_actuator.replace(velocity_limit_sim=3.0)
        self.scene.robot = self.scene.robot.replace(actuators=new_actuators)


@configclass
class CupStackStateObservationsCfg:
    """Low-dimensional, image-free observation group for the Phase-0 skrl PPO reward-shaping
    check -- an MLP policy doesn't need (and would only be slowed by) the wrist/front image
    terms used for the actual VLA (pi0) policy.

    Includes privileged marker/cup state (marker_pos_b/marker_quat_b/cup_pos_b) -- without it the
    policy has no way to see the object it's manipulating at all (pure robot proprioception), which
    caused exactly the "reaches once, then can't recover from a miscued grasp" behavior seen in
    GUI playback: a state-only PPO with no vision and no object state can only memorize an
    open-loop trajectory toward the marker's near-fixed spawn point, not actually track it. This is
    fine (deliberately privileged, not something the deployed image-based VLA policy gets) since
    Phase-0's job is validating that the reward shaping *can* solve the task given full state, not
    approximating the final VLA's observation space.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        joint_pos = ObsTerm(func=isaaclab_mdp.joint_pos)
        joint_vel = ObsTerm(func=isaaclab_mdp.joint_vel)
        joint_pos_rel = ObsTerm(func=isaaclab_mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=isaaclab_mdp.joint_vel_rel)
        actions = ObsTerm(func=isaaclab_mdp.last_action)
        ee_frame_state = ObsTerm(
            func=enhance_mdp.ee_frame_state,
            params={"ee_frame_cfg": SceneEntityCfg("ee_frame"), "robot_cfg": SceneEntityCfg("robot")},
        )
        joint_pos_target = ObsTerm(func=enhance_mdp.joint_pos_target, params={"asset_cfg": SceneEntityCfg("robot")})
        marker_pos_b = ObsTerm(func=mdp.marker_pos_b)
        marker_quat_b = ObsTerm(func=mdp.marker_quat_b)
        cup_pos_b = ObsTerm(func=mdp.cup_pos_b)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True  # flat vector, as skrl's default MLP policy expects

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class CupStackRewardedStateEnvCfg(CupStackRewardedEnvCfg):
    """CupStackRewardedEnvCfg with image observations *and* the underlying camera sensors
    stripped -- for the cheap skrl PPO reward-shaping validation described in the Phase-0 plan,
    before spending GPU time on pi0/RLinf/GRPO. Same reward terms and success condition as the
    image-based variant, so a validated reward design here carries over unchanged.

    Both observations and scene must be overridden: dropping the wrist/front terms from
    CupStackStateObservationsCfg only stops the *policy* from reading them -- CupStackSceneCfg's
    cameras would still be spawned and rendered by InteractiveScene regardless, and at
    num_envs=512 tiling 512 unused 640x480 renders is what OOM'd a 24GB GPU before any RL step.
    """

    scene: CupStackStateSceneCfg = CupStackStateSceneCfg(env_spacing=8.0)
    observations: CupStackStateObservationsCfg = CupStackStateObservationsCfg()
