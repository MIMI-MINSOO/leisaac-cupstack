"""Push an already-converted local LeRobot dataset to the Hugging Face Hub.

Usage:
    python scripts/convert/push_to_hub.py --repo_id=mimiminsoo/marker
"""

import argparse

from lerobot.datasets.lerobot_dataset import LeRobotDataset

parser = argparse.ArgumentParser()
parser.add_argument("--repo_id", type=str, required=True, help="Repository ID (must already exist locally)")
args = parser.parse_args()

dataset = LeRobotDataset(repo_id=args.repo_id)
dataset.push_to_hub()
print(f"Pushed {args.repo_id} to the Hub.")
