#!/usr/bin/env bash
# Evaluate both SO-101 marker StarVLA checkpoints sequentially and save MP4s.
#
# Run after other GPU jobs finish:
#   ./eval_starvla_marker_models.sh
#   MODEL=pi EVAL_ROUNDS=1 ./eval_starvla_marker_models.sh
#   MODEL=groot EVAL_ROUNDS=1 ./eval_starvla_marker_models.sh
#   MODEL=bs8h10 EVAL_ROUNDS=10 ./eval_starvla_marker_models.sh
#   EVAL_ROUNDS=10 ./eval_starvla_marker_models.sh
#   HEADLESS=1 ./eval_starvla_marker_models.sh  # optional: run without a GUI
#   FORCE=1 ./eval_starvla_marker_models.sh  # bypass the GPU-usage guard
set -euo pipefail

ISAACLAB_DIR="${ISAACLAB_DIR:-/home/minsoo/IsaacLab}"
LEISAAC_DIR="${ISAACLAB_DIR}/source/leisaac"
STARVLA_DIR="${STARVLA_DIR:-/home/minsoo/starVLA}"
MODEL_ROOT="${MODEL_ROOT:-${ISAACLAB_DIR}/artifacts/starvla_models}"
RESULT_ROOT="${RESULT_ROOT:-${ISAACLAB_DIR}/artifacts/starvla_eval/$(date +%Y%m%d_%H%M%S)}"

TASK="${TASK:-LeIsaac-SO101-CupStack-v0}"
INSTRUCTION="${INSTRUCTION:-Pick up the marker and place it into the cup, then reset the arm to rest state.}"
EVAL_ROUNDS="${EVAL_ROUNDS:-3}"
EPISODE_LENGTH_S="${EPISODE_LENGTH_S:-60}"
# Empty means read the training horizon from each downloaded model's config.yaml.
ACTION_HORIZON="${ACTION_HORIZON:-}"
PORT="${PORT:-5555}"
MAX_INITIAL_GPU_MB="${MAX_INITIAL_GPU_MB:-6000}"

MODELS=(
  starvla-qwengr00t-so101-marker
  starvla-qwenpiv3-so101-marker
)

case "${MODEL:-both}" in
  both) ;;
  groot) MODELS=(starvla-qwengr00t-so101-marker) ;;
  pi) MODELS=(starvla-qwenpiv3-so101-marker) ;;
  bs8h10) MODELS=(starvla-qwengr00t-so101-marker-bs8h10) ;;
  rt1) MODELS=(starvla-qwenpiv3-so101-marker-rt1warmstart) ;;
  *)
    echo "Unknown MODEL=${MODEL}. Use MODEL=both, MODEL=groot, MODEL=pi, MODEL=bs8h10, or MODEL=rt1." >&2
    exit 2
    ;;
esac

mkdir -p "${RESULT_ROOT}"

if command -v nvidia-smi >/dev/null 2>&1; then
  used_mb=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')
  if [[ -z "${FORCE:-}" && "${used_mb}" -gt "${MAX_INITIAL_GPU_MB}" ]]; then
    echo "GPU is already using ${used_mb} MiB (limit: ${MAX_INITIAL_GPU_MB} MiB)." >&2
    echo "The RL job may still be running; evaluation was not started. Use FORCE=1 only if intentional." >&2
    exit 2
  fi
fi

server_pid=""
cleanup_server() {
  if [[ -n "${server_pid}" ]] && kill -0 "${server_pid}" 2>/dev/null; then
    kill "${server_pid}" 2>/dev/null || true
    wait "${server_pid}" 2>/dev/null || true
  fi
  server_pid=""
}
trap cleanup_server EXIT INT TERM

ISAAC_APP_ARGS=()
if [[ -n "${HEADLESS:-}" ]]; then
  ISAAC_APP_ARGS+=(--headless)
fi

for model_name in "${MODELS[@]}"; do
  model_dir="${MODEL_ROOT}/${model_name}"
  checkpoint=$(find "${model_dir}/checkpoints" -maxdepth 1 -type f -name 'steps_*_pytorch_model.pt' -print 2>/dev/null | sort -V | tail -n1)
  if [[ -z "${checkpoint}" || ! -f "${checkpoint}" ]]; then
    echo "Missing checkpoint under: ${model_dir}/checkpoints" >&2
    exit 1
  fi
  model_action_horizon="${ACTION_HORIZON}"
  if [[ -z "${model_action_horizon}" ]]; then
    model_action_horizon=$(awk '$1 == "action_horizon:" {print $2; exit}' "${model_dir}/config.yaml")
  fi
  if [[ -z "${model_action_horizon}" ]]; then
    echo "Could not determine action_horizon from ${model_dir}/config.yaml" >&2
    exit 1
  fi

  model_result_dir="${RESULT_ROOT}/${model_name}"
  video_dir="${model_result_dir}/videos"
  mkdir -p "${video_dir}"

  echo "Starting ${model_name} policy server (checkpoint=$(basename "${checkpoint}"), horizon=${model_action_horizon})..."
  (
    cd "${STARVLA_DIR}"
    exec .venv/bin/python deployment/model_server/server_policy_gr00t_zmq.py \
      --ckpt_path "${checkpoint}" \
      --port "${PORT}" \
      --use_bf16 \
      --fallback_instruction "${INSTRUCTION}"
  ) >"${model_result_dir}/server.log" 2>&1 &
  server_pid=$!

  ready=0
  for _ in $(seq 1 300); do
    if ! kill -0 "${server_pid}" 2>/dev/null; then
      echo "Policy server exited while loading: ${model_result_dir}/server.log" >&2
      tail -n 80 "${model_result_dir}/server.log" >&2
      exit 1
    fi
    if (echo >/dev/tcp/127.0.0.1/"${PORT}") 2>/dev/null; then
      ready=1
      break
    fi
    sleep 1
  done
  if [[ "${ready}" -ne 1 ]]; then
    echo "Policy server was not ready within 5 minutes." >&2
    exit 1
  fi

  echo "Evaluating ${model_name}; videos -> ${video_dir}"
  (
    cd "${LEISAAC_DIR}"
    source "${ISAACLAB_DIR}/env_isaaclab/bin/activate"
    OMNI_KIT_ACCEPT_EULA=Y python scripts/evaluation/policy_inference.py \
      --enable_cameras \
      --task "${TASK}" \
      --eval_rounds "${EVAL_ROUNDS}" \
      --episode_length_s "${EPISODE_LENGTH_S}" \
      --seed 42 \
      --policy_type gr00tn1.6 \
      --policy_host localhost \
      --policy_port "${PORT}" \
      --policy_timeout_ms 30000 \
      --policy_action_horizon "${model_action_horizon}" \
      --policy_language_instruction "${INSTRUCTION}" \
      --video_dir "${video_dir}" \
      --device cuda \
      "${ISAAC_APP_ARGS[@]}"
  ) 2>&1 | tee "${model_result_dir}/evaluation.log"

  cleanup_server
done

echo "Evaluation complete: ${RESULT_ROOT}"
