"""Dump physics properties (rigid body, mass, collider, physics material) for CupStack prims.

Usage:
    ./isaaclab.sh -p source/leisaac/scripts/environments/inspect_physics.py \
        --task=LeIsaac-SO101-CupStack-v0 --headless
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="LeIsaac-SO101-CupStack-v0")
parser.add_argument("--out", type=str, default="/tmp/inspect_physics_result.txt")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

import gymnasium as gym
from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade

import isaaclab.sim as sim_utils
import leisaac  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from leisaac.utils.env_utils import get_task_type


def dump_prim_physics(stage: Usd.Stage, root_path: str, out) -> None:
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        out.write(f"{root_path}: NOT FOUND\n")
        return
    out.write(f"\n=== {root_path} ===\n")

    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rb = UsdPhysics.RigidBodyAPI(prim)
            out.write(f"  [{prim.GetPath()}] RigidBodyAPI: kinematic={rb.GetKinematicEnabledAttr().Get()}\n")
            if prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI):
                prb = PhysxSchema.PhysxRigidBodyAPI(prim)
                out.write(f"    PhysxRigidBodyAPI: disable_gravity={prb.GetDisableGravityAttr().Get()}\n")

        if prim.HasAPI(UsdPhysics.MassAPI):
            m = UsdPhysics.MassAPI(prim)
            out.write(
                f"  [{prim.GetPath()}] MassAPI: mass={m.GetMassAttr().Get()}, density={m.GetDensityAttr().Get()}\n"
            )

        if prim.HasAPI(UsdPhysics.CollisionAPI):
            out.write(f"  [{prim.GetPath()}] CollisionAPI enabled\n")
            bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose="physics")[0]
            if bound:
                mat_prim = bound.GetPrim()
                out.write(f"    bound physics material: {mat_prim.GetPath()}\n")
                if mat_prim.HasAPI(UsdPhysics.MaterialAPI):
                    pm = UsdPhysics.MaterialAPI(mat_prim)
                    out.write(
                        f"      static_friction={pm.GetStaticFrictionAttr().Get()}, "
                        f"dynamic_friction={pm.GetDynamicFrictionAttr().Get()}, "
                        f"restitution={pm.GetRestitutionAttr().Get()}\n"
                    )
            else:
                out.write("    no physics material bound -> uses PhysX scene defaults\n")
        out.flush()


def main():
    env_cfg = parse_env_cfg(args_cli.task, device="cpu", num_envs=1)
    env_cfg.use_teleop_device(get_task_type(args_cli.task))
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    # Skip env.reset(): it crashes PhysX by trying to write root velocity onto the kinematic
    # Cup1 body. USD-authored physics properties (mass/collider/material) are static and
    # already fully spawned by gym.make(), so no reset/physics-step is needed to read them.
    stage = sim_utils.get_current_stage()
    # Write to a plain file (not stdout): Kit's teardown can hard-exit the process without
    # flushing buffered stdout, which was silently dropping every print() in earlier runs.
    with open(args_cli.out, "w") as out:
        for prim_path in ("/World/envs/env_0/Cup1", "/World/envs/env_0/Marker"):
            dump_prim_physics(stage, prim_path, out)
        out.flush()
        os.fsync(out.fileno())

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
