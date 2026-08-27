#!/usr/bin/env bash
# GUI evaluation for mimiminsoo/starvla-qwengr00t-so101-marker-bs8h10.
# Saves 10 episode MP4s, results.json, and logs under artifacts/starvla_eval/.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

# This workstation uses roughly 3.3 GiB for the desktop when idle. Keep a
# 5 GiB guard so an actual training job still prevents accidental evaluation.
export MODEL=bs8h10
export EVAL_ROUNDS="${EVAL_ROUNDS:-10}"
export MAX_INITIAL_GPU_MB="${MAX_INITIAL_GPU_MB:-5000}"

exec "${SCRIPT_DIR}/eval_starvla_marker_models.sh" "$@"
