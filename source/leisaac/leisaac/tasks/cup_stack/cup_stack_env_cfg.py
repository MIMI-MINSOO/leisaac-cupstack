from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from leisaac.utils.constant import ASSETS_ROOT
from leisaac.utils.domain_randomization import domain_randomization, randomize_object_uniform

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
TABLE_SIZE = (0.8, 1.0, 0.4)
TABLE_POS = (0.0, -0.1, -0.2)  # center; top face at z = 0.0
GROUND_Z = -0.4
ROBOT_POS = (0.0, -0.35, 0.0)  # mounted on the table, facing +y
CUP1_POS = (0.0, -0.08, 0.0)  # the cup the marker gets placed into; kept clear of the robot mount

# marker: converted from a scanned board-marker mesh (raw asset is ~4.98m long along local X).
# Scaled down to a real board-marker length (~14cm); the mesh is centered on its own axis, so
# it already rests flat on the table with an identity rotation.
_MARKER_RAW_LENGTH = 4.983917951583862
_MARKER_RAW_RADIUS = 0.3200559914112091
MARKER_LENGTH = 0.14
MARKER_SCALE = MARKER_LENGTH / _MARKER_RAW_LENGTH
MARKER_RADIUS = _MARKER_RAW_RADIUS * MARKER_SCALE
MARKER_POS = (0.16, -0.08, MARKER_RADIUS)  # resting on its side; kept clear of the cup


def _cup_cfg(prim_suffix: str, pos: tuple[float, float, float]) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim_suffix}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=CUP_USD_PATH,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=(1.0, 0.0, 0.0, 0.0)),
    )


def _marker_cfg() -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Marker",
        spawn=sim_utils.UsdFileCfg(
            usd_path=MARKER_USD_PATH,
            scale=(MARKER_SCALE, MARKER_SCALE, MARKER_SCALE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.02),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=MARKER_POS, rot=(1.0, 0.0, 0.0, 0.0)),
    )


@configclass
class CupStackSceneCfg(SingleArmTaskSceneCfg):
    """Scene configuration for the marker-in-cup task: a simple table, a cup, and a marker."""

    scene: AssetBaseCfg = AssetBaseCfg(
        # GroundPlaneCfg must be spawned at a fixed global path, not the per-env "{ENV_REGEX_NS}"
        # template -- it isn't cloned per environment like the other assets here.
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, GROUND_Z)),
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

    cup1: RigidObjectCfg = _cup_cfg("Cup1", CUP1_POS)
    marker: RigidObjectCfg = _marker_cfg()


@configclass
class TerminationsCfg(SingleArmTerminationsCfg):
    """Termination configuration: success when the marker is placed inside the cup."""

    success = DoneTerm(
        func=mdp.marker_in_cup,
        params={
            "marker_cfg": SceneEntityCfg("marker"),
            "cup_cfg": SceneEntityCfg("cup1"),
            "xy_threshold": 0.04,
            "z_range": (-0.02, 0.08),
            "require_rest_pose": True,
        },
    )


@configclass
class CupStackEnvCfg(SingleArmTaskEnvCfg):
    """Configuration for the marker-in-cup environment."""

    scene: CupStackSceneCfg = CupStackSceneCfg(env_spacing=8.0)

    observations: SingleArmObservationsCfg = SingleArmObservationsCfg()

    terminations: TerminationsCfg = TerminationsCfg()

    task_description: str = "Pick up the marker and place it into the cup, then reset the arm to rest state."

    def __post_init__(self) -> None:
        super().__post_init__()

        # viewport when launching this task in the Isaac Sim UI / stream
        self.viewer.eye = (0.6, -0.9, 0.5)
        self.viewer.lookat = (0.0, -0.1, 0.0)

        # mount the robot on the table
        self.scene.robot.init_state.pos = ROBOT_POS

        domain_randomization(
            self,
            random_options=[
                randomize_object_uniform(
                    "cup1", pose_range={"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (0.0, 0.0)}
                ),
                randomize_object_uniform(
                    "marker", pose_range={"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (0.0, 0.0)}
                ),
            ],
        )
