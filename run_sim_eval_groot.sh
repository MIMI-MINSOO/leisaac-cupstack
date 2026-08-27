#!/usr/bin/env bash
set -e
cd ~/IsaacLab
source env_isaaclab/bin/activate
cd source/leisaac
python scripts/evaluation/policy_inference.py \
    --task=LeIsaac-SO101-CupStack-v0 \
    --eval_rounds=10 \
    --seed=42 \
    --policy_type=gr00tn1.5 \
    --policy_host=localhost \
    --policy_port=5555 \
    --policy_timeout_ms=5000 \
    --policy_action_horizon=10 \
    --policy_language_instruction="Pick up the marker and place it into the cup, then reset the arm to rest state." \
    --device=cuda \
    --enable_cameras
