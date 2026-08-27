"""Live preview of the front/wrist cameras used for real-robot policy inference.

For each camera it streams two views to a rerun viewer:
  - the raw frame as captured (640x480 by default)
  - the 224x224 letterboxed frame the policy actually receives, i.e. exactly what
    real_robot_inference.py feeds to the openpi server via resize_with_pad()

Use it to line the physical cameras up before running inference. The robot arm is
never touched -- this only opens the cameras.

rerun is used rather than cv2.imshow because the installed OpenCV is the headless
build, which has no GUI backend compiled in.

Example:
    python scripts/evaluation/preview_cameras.py --front_camera_index=2 --wrist_camera_index=0

Close the rerun window or press Ctrl+C to quit.
"""

import argparse
import time

import rerun as rr
from lerobot.cameras.opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

from leisaac.policy.openpi import image_tools


def camera_index_or_path(value: str) -> int | str:
    """Accept either a numeric OpenCV index or a device path.

    /dev/videoN numbers shift whenever a camera is replugged; a
    /dev/v4l/by-path/...-video-index0 path stays pinned to a physical USB port.
    """
    try:
        return int(value)
    except ValueError:
        return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview the cameras used for real-robot inference.")
    parser.add_argument(
        "--front_camera_index",
        type=camera_index_or_path,
        default=2,
        help="OpenCV index or device path for the front camera. Prefer a /dev/v4l/by-path/... path.",
    )
    parser.add_argument(
        "--wrist_camera_index",
        type=camera_index_or_path,
        default=0,
        help="OpenCV index or device path for the wrist camera. Prefer a /dev/v4l/by-path/... path.",
    )
    parser.add_argument("--camera_width", type=int, default=640)
    parser.add_argument("--camera_height", type=int, default=480)
    parser.add_argument("--camera_fps", type=int, default=30)
    return parser.parse_args()


def open_camera(index: int, args: argparse.Namespace) -> OpenCVCamera:
    camera = OpenCVCamera(
        OpenCVCameraConfig(
            index_or_path=index,
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
        )
    )
    camera.connect(warmup=True)
    return camera


def main() -> None:
    args = parse_args()

    cameras = {}
    for name, index in (("front", args.front_camera_index), ("wrist", args.wrist_camera_index)):
        print(f"Opening {name} camera (index {index})...")
        cameras[name] = open_camera(index, args)

    rr.init("leisaac_camera_preview", spawn=True)
    print("Cameras connected. Close the rerun window or press Ctrl+C to quit.")

    frame = 0
    try:
        while True:
            rr.set_time_sequence("frame", frame)
            for name, camera in cameras.items():
                # lerobot cameras hand back RGB, which is what rerun expects.
                rgb = camera.read()
                policy_view = image_tools.convert_to_uint8(image_tools.resize_with_pad(rgb, 224, 224))

                rr.log(f"{name}/raw", rr.Image(rgb))
                rr.log(f"{name}/policy_input_224", rr.Image(policy_view))
            frame += 1
            time.sleep(1.0 / args.camera_fps)
    except KeyboardInterrupt:
        pass
    finally:
        for name, camera in cameras.items():
            print(f"Disconnecting {name} camera...")
            camera.disconnect()


if __name__ == "__main__":
    main()
