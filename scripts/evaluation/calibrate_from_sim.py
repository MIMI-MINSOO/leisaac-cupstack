"""Write a real SO101 follower calibration that matches IsaacLab's joint convention.

Why this exists
---------------
The policy was trained on sim data whose actions were mapped to LeRobot's -100..100
units by `convert_leisaac_action_to_lerobot`:

    norm = (theta - joint_min) / (joint_max - joint_min) * 200 - 100      # sim

while the real arm interprets the very same numbers through its calibration file:

    norm = (raw - range_min) / (range_max - range_min) * 200 - 100        # real

Those two agree only when `range_min` is the raw encoder count at the sim's
`joint_min` and `range_max` the count at `joint_max`. A hand-swept calibration
(`lerobot-calibrate`) instead records wherever the operator happened to move the
joint, so the two conventions drift apart -- by tens of degrees in practice.

This script pins the real arm to the sim convention: you place the arm in the sim's
zero pose, it homes there (so zero reads 2048 counts), then derives range_min/max
analytically from SO101_FOLLOWER_USD_JOINT_LIMLITS.

The arm is never driven -- torque stays disabled the whole time.

Usage:
    python scripts/evaluation/calibrate_from_sim.py --port=/dev/ttyACM0
    python scripts/evaluation/calibrate_from_sim.py --port=/dev/ttyACM0 --dry_run
"""

import argparse
import datetime
import json
import shutil
from pathlib import Path

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

# Mirror of SO101_FOLLOWER_USD_JOINT_LIMLITS in
# source/leisaac/leisaac/assets/robots/lerobot.py. It is copied rather than imported
# because that module pulls in isaaclab.sim (and therefore pxr), which is unavailable
# when running real-robot-only scripts. _assert_matches_leisaac() below re-syncs the two
# whenever the import *does* work, so the copy cannot silently drift.
SO101_FOLLOWER_USD_JOINT_LIMLITS = {
    "shoulder_pan": (-110.0, 110.0),
    "shoulder_lift": (-100.0, 100.0),
    "elbow_flex": (-100.0, 90.0),
    "wrist_flex": (-95.0, 95.0),
    "wrist_roll": (-160.0, 160.0),
    "gripper": (-10.0, 100.0),
}


def _assert_matches_leisaac() -> None:
    """If Isaac Sim is importable, fail loudly when the copy above has gone stale."""
    try:
        from leisaac.assets.robots.lerobot import (
            SO101_FOLLOWER_USD_JOINT_LIMLITS as upstream,
        )
    except Exception:
        return  # no Isaac Sim here -- nothing to cross-check against
    if dict(upstream) != SO101_FOLLOWER_USD_JOINT_LIMLITS:
        raise RuntimeError(
            "SO101_FOLLOWER_USD_JOINT_LIMLITS in this script no longer matches leisaac's:\n"
            f"  leisaac    : {dict(upstream)}\n"
            f"  this script: {SO101_FOLLOWER_USD_JOINT_LIMLITS}"
        )


RESOLUTION = 4096  # STS3215 counts per full turn
TICKS_PER_DEG = RESOLUTION / 360.0
HALF_TURN = RESOLUTION // 2  # what set_half_turn_homings() makes the current pose read

DEFAULT_CALIB_PATH = (
    Path.home() / ".cache/huggingface/lerobot/calibration/robots/so101_follower/None.json"
)

MOTORS = {
    "shoulder_pan": Motor(1, "sts3215", MotorNormMode.RANGE_M100_100),
    "shoulder_lift": Motor(2, "sts3215", MotorNormMode.RANGE_M100_100),
    "elbow_flex": Motor(3, "sts3215", MotorNormMode.RANGE_M100_100),
    "wrist_flex": Motor(4, "sts3215", MotorNormMode.RANGE_M100_100),
    "wrist_roll": Motor(5, "sts3215", MotorNormMode.RANGE_M100_100),
    "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Derive a sim-consistent SO101 follower calibration.")
    parser.add_argument("--port", type=str, default="/dev/ttyACM0", help="Serial port of the follower arm.")
    parser.add_argument(
        "--calibration_path",
        type=Path,
        default=DEFAULT_CALIB_PATH,
        help="Where to write the calibration JSON (the id-less 'None.json' LeRobot picks up by default).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print what would be written, touch neither the motors' homing offsets nor the file.",
    )
    return parser.parse_args()


def sim_ranges() -> dict[str, tuple[int, int]]:
    """range_min/range_max in encoder counts, assuming the sim zero pose reads HALF_TURN."""
    ranges = {}
    for joint, (lo_deg, hi_deg) in SO101_FOLLOWER_USD_JOINT_LIMLITS.items():
        ranges[joint] = (
            round(HALF_TURN + lo_deg * TICKS_PER_DEG),
            round(HALF_TURN + hi_deg * TICKS_PER_DEG),
        )
    return ranges


def main() -> None:
    args = parse_args()
    _assert_matches_leisaac()
    ranges = sim_ranges()

    print("Derived from SO101_FOLLOWER_USD_JOINT_LIMLITS (sim zero pose == 2048 counts):")
    print(f"  {'joint':<15}{'sim limits (deg)':>20}{'range_min':>12}{'range_max':>12}")
    for joint, (lo_deg, hi_deg) in SO101_FOLLOWER_USD_JOINT_LIMLITS.items():
        lo, hi = ranges[joint]
        print(f"  {joint:<15}{f'{lo_deg} .. {hi_deg}':>20}{lo:>12}{hi:>12}")
    print()

    bus = FeetechMotorsBus(port=args.port, motors=MOTORS)
    print(f"Connecting to {args.port} ...")
    bus.connect(handshake=True)

    try:
        # Torque off throughout: the arm must stay back-driveable so it can be posed by hand,
        # and nothing here should ever command a motion.
        bus.disable_torque()

        print()
        print("=" * 78)
        print("Pose the arm in the SIMULATION'S ZERO POSE -- every joint at 0 degrees.")
        print("This is NOT the rest pose; it is the pose the USD model shows with all joint")
        print("values set to 0. Open the sim side by side and match it by eye.")
        print("=" * 78)
        input("Press ENTER once the arm is held in the zero pose...")

        raw_at_zero = bus.sync_read("Present_Position", normalize=False)
        print("\nRaw counts read at your zero pose (before homing):")
        for joint in MOTORS:
            print(f"  {joint:<15}{raw_at_zero[joint]:>8}")

        if args.dry_run:
            print("\n--dry_run: not writing homing offsets, not writing the calibration file.")
            return

        print("\nWriting homing offsets so this pose reads 2048 counts...")
        homing_offsets = bus.set_half_turn_homings()

        calibration = {}
        for joint, motor in MOTORS.items():
            lo, hi = ranges[joint]
            calibration[joint] = MotorCalibration(
                id=motor.id,
                drive_mode=0,
                homing_offset=homing_offsets[joint],
                range_min=lo,
                range_max=hi,
            )
        bus.write_calibration(calibration)

        path = args.calibration_path
        if path.exists():
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            backup = path.with_suffix(f".backup_{stamp}.json")
            shutil.copy2(path, backup)
            print(f"Backed up the previous calibration to {backup}")

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    joint: {
                        "id": c.id,
                        "drive_mode": c.drive_mode,
                        "homing_offset": c.homing_offset,
                        "range_min": c.range_min,
                        "range_max": c.range_max,
                    }
                    for joint, c in calibration.items()
                },
                indent=4,
            )
        )
        print(f"Calibration written to {path}")

        print("\nSanity check -- normalized readings in the zero pose:")
        print("(pan/lift/roll should read ~0; the asymmetric joints will not, see below)")
        normalized = bus.sync_read("Present_Position")
        for joint, (lo_deg, hi_deg) in SO101_FOLLOWER_USD_JOINT_LIMLITS.items():
            span = hi_deg - lo_deg
            expected = (
                (0.0 - lo_deg) / span * 100.0
                if MOTORS[joint].norm_mode is MotorNormMode.RANGE_0_100
                else (0.0 - lo_deg) / span * 200.0 - 100.0
            )
            print(f"  {joint:<15}measured {normalized[joint]:>8.2f}   expected {expected:>8.2f}")
    finally:
        print("\nDisconnecting...")
        bus.disconnect()


if __name__ == "__main__":
    main()
