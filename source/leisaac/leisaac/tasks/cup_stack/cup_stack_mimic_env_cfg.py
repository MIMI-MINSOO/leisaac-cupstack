from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from leisaac.utils.domain_randomization import randomize_object_uniform

from .cup_stack_env_cfg import CupStackEnvCfg
from .mdp.observations import marker_grasped
from .mdp.terminations import marker_in_cup


def marker_placed_in_cup(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    marker_cfg: SceneEntityCfg = SceneEntityCfg("marker"),
    cup_cfg: SceneEntityCfg = SceneEntityCfg("cup1"),
    xy_threshold: float = 0.04,
    z_range: tuple[float, float] = (-0.02, 0.08),
    grasp_threshold: float = 0.40,
):
    """Subtask termination signal: marker is placed inside the cup and the gripper is open.

    Reuses the `marker_in_cup` termination check (with `require_rest_pose=False`, since here we
    only care about the placement itself, not the arm returning to rest) and adds a gripper-open
    check so the signal doesn't fire while the marker is still held above the cup.

    grasp_threshold=0.40 (down from the marker_grasped-style 0.60, ~34deg on the -10..100deg
    joint range) is picked from measured replay data: after eef_action_process --to_ik, the
    gripper joint reaches at most ~0.41-0.60 rad while the marker is correctly positioned in the
    cup (never the full ~1.75 rad open limit), so 0.60 was too strict and rejected demos where
    placement genuinely succeeded.
    """
    placed = marker_in_cup(env, marker_cfg, cup_cfg, xy_threshold, z_range, require_rest_pose=False)
    robot = env.scene[robot_cfg.name]
    gripper_open = robot.data.joint_pos[:, -1] > grasp_threshold
    return placed & gripper_open


@configclass
class SubtaskCfg(ObsGroup):
    """Observations for subtask group."""

    grasp_marker = ObsTerm(func=marker_grasped, params={"object_cfg": SceneEntityCfg("marker")})
    place_marker_in_cup = ObsTerm(
        func=marker_placed_in_cup,
        params={"marker_cfg": SceneEntityCfg("marker"), "cup_cfg": SceneEntityCfg("cup1")},
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = False


@configclass
class CupStackMimicEnvCfg(CupStackEnvCfg, MimicEnvCfg):
    """
    Configuration for the marker-in-cup task with mimic environment.
    """

    def __post_init__(self):
        super().__post_init__()

        # attach the subtask_terms observation group without touching CupStackEnvCfg itself
        self.observations.subtask_terms = SubtaskCfg()

        # Override success to not require the arm to return to a specific rest joint-angle
        # range. Diagnosed empirically: after eef_action_process --to_ik converts the recorded
        # joint-position demos into IK-pose actions, the IK solver reaches the same fingertip
        # pose via a different (redundant) joint configuration than the original teleop, so
        # `is_so101_at_rest_pose` never fires even when the marker is placed correctly (observed
        # xy_dist as low as 0.5cm, but rest_pose stayed False for the entire replayed episode).
        # The terminal "rest robot" subtask still replays the original demo's return-to-rest
        # segment, so arm behavior is unaffected -- this only relaxes the pass/fail gate used by
        # annotate_demos.py / generate_dataset.py to just "did the marker land in the cup".
        self.terminations.success = DoneTerm(
            func=marker_in_cup,
            params={
                "marker_cfg": SceneEntityCfg("marker"),
                "cup_cfg": SceneEntityCfg("cup1"),
                "xy_threshold": 0.04,
                "z_range": (-0.02, 0.08),
                "require_rest_pose": False,
            },
        )

        # Experiment 1: randomize only cup1 (previously fixed in place). marker keeps the
        # original range set by CupStackEnvCfg.__post_init__ (domain_randomize_0), so any
        # change in generation success rate can be attributed to the cup alone.
        # +-10cm was too large (0/6 generations succeeded) and let the cup drift toward +x,
        # i.e. toward the marker's side (marker sits at x=+0.16 vs cup's x=0) -- clutter/overlap
        # there likely contributed to failures. Narrowed to 5cm and capped x at 0 so the cup can
        # only move left/up/down, away from the marker, never toward it.
        self.events.domain_randomize_1 = randomize_object_uniform(
            "cup1", pose_range={"x": (-0.05, 0.0), "y": (-0.05, 0.05), "z": (0.0, 0.0)}
        )

        self.datagen_config.name = "cup_stack_leisaac_task_v0"
        self.datagen_config.generation_guarantee = True
        self.datagen_config.generation_keep_failed = True
        self.datagen_config.generation_num_trials = 10
        self.datagen_config.generation_select_src_per_subtask = True
        self.datagen_config.generation_transform_first_robot_pose = False
        self.datagen_config.generation_interpolate_from_last_target_pose = True
        self.datagen_config.max_num_failures = 25
        self.datagen_config.seed = 42

        subtask_configs = []
        """
        subtask: grasp_marker -> place_marker_in_cup -> rest robot
        """
        subtask_configs.append(
            SubTaskConfig(
                object_ref="marker",
                subtask_term_signal="grasp_marker",
                # (10, 20) from pick_orange caused a sanity-check crash: with only demo_0
                # available (place_marker_in_cup detected at step 399/410, just 11 steps of
                # tail left), a 20-step max offset overruns the recorded episode length. Use a
                # smaller range that fits the thin single-demo pilot dataset.
                subtask_term_offset_range=(0, 5),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 3},
                # Experiment: 0.003 -> 0.001 still visibly trembled. Testing 0.0 (no injected
                # noise at all) to isolate whether action_noise is the cause, vs. the DLS IK
                # controller's low default damping (lambda_val=0.01, see action_process.py's
                # mimic_so101leader vs so101_state_machine's explicit 0.04).
                action_noise=0.0,
                num_interpolation_steps=5,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description="Grasp marker",
                next_subtask_description="Place marker into cup",
            )
        )
        subtask_configs.append(
            SubTaskConfig(
                object_ref="cup1",
                subtask_term_signal="place_marker_in_cup",
                subtask_term_offset_range=(0, 5),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 3},
                # Experiment: 0.003 -> 0.001 still visibly trembled. Testing 0.0 (no injected
                # noise at all) to isolate whether action_noise is the cause, vs. the DLS IK
                # controller's low default damping (lambda_val=0.01, see action_process.py's
                # mimic_so101leader vs so101_state_machine's explicit 0.04).
                action_noise=0.0,
                num_interpolation_steps=5,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                next_subtask_description="Rest robot",
            )
        )
        subtask_configs.append(
            SubTaskConfig(
                object_ref=None,
                subtask_term_signal=None,
                subtask_term_offset_range=(0, 0),
                selection_strategy="random",
                selection_strategy_kwargs={},
                action_noise=0.0001,
                num_interpolation_steps=5,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
            )
        )
        self.subtask_configs["so101_follower"] = subtask_configs
