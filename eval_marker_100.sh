#!/usr/bin/env bash
# pi0_lora_marker_100 정책을 Isaac Sim(LeIsaac-SO101-CupStack-v0)에서 평가한다.
#
# openpi 정책 서버(websocket)와 leisaac 평가 클라이언트를 각각 자기 venv에서 띄운다.
# 서버는 백그라운드로 올리고 포트가 열릴 때까지 기다린 뒤 평가를 시작하며,
# 스크립트가 끝나거나 Ctrl-C를 누르면 서버도 같이 정리된다.
#
#   ./eval_marker_100.sh                    # 최신 체크포인트로 20 에피소드 평가
#   STEP=20000 ./eval_marker_100.sh         # 특정 스텝 체크포인트로
#   EVAL_ROUNDS=50 ./eval_marker_100.sh     # 에피소드 수 변경
#   HEADLESS=1 ./eval_marker_100.sh         # 렌더 창 없이 (더 빠름)
#   SKIP_SERVER=1 ./eval_marker_100.sh      # 서버가 이미 떠 있을 때 클라이언트만
set -euo pipefail
cd "$(dirname "$0")"

OPENPI_DIR="${OPENPI_DIR:-$HOME/openpi}"
CONFIG_NAME="${CONFIG_NAME:-pi0_lora_marker_100}"
EXP_NAME="${EXP_NAME:-marker100_h30}"
CKPT_ROOT="${OPENPI_DIR}/checkpoints/${CONFIG_NAME}/${EXP_NAME}"

TASK="${TASK:-LeIsaac-SO101-CupStack-v0}"
# 학습 데이터의 tasks.jsonl에 들어있는 문자열과 정확히 같아야 한다.
# (다르면 pi0가 학습 때 못 본 프롬프트를 받게 된다)
INSTRUCTION="${INSTRUCTION:-Pick up the marker and place it into the cup, then reset the arm to rest state.}"

PORT="${PORT:-8000}"
EVAL_ROUNDS="${EVAL_ROUNDS:-20}"
# 학습 시 action_horizon=30. 이 값만큼 청크를 open-loop로 실행한 뒤 다시 추론한다.
# 낮추면(예: 15) 더 자주 재추론 → closed-loop에 가까워지고 보통 성공률이 오른다.
ACTION_HORIZON="${ACTION_HORIZON:-30}"

# STEP 미지정 시 가장 큰 숫자 체크포인트를 자동 선택
if [ -z "${STEP:-}" ]; then
    STEP=$(ls -1 "${CKPT_ROOT}" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | tail -1)
    if [ -z "${STEP}" ]; then
        echo "체크포인트를 찾을 수 없음: ${CKPT_ROOT}" >&2
        exit 1
    fi
fi
CKPT_DIR="${CKPT_ROOT}/${STEP}"
[ -d "${CKPT_DIR}" ] || { echo "체크포인트 없음: ${CKPT_DIR}" >&2; exit 1; }

echo "=============================================="
echo " checkpoint : ${CKPT_DIR}"
echo " task       : ${TASK}"
echo " episodes   : ${EVAL_ROUNDS}"
echo " horizon    : ${ACTION_HORIZON}"
echo "=============================================="

# 학습이 아직 GPU를 잡고 있으면 Isaac Sim이 OOM으로 죽는다. 먼저 확인만 해준다.
USED_MB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${USED_MB}" -gt 8000 ]; then
    echo "경고: GPU가 이미 ${USED_MB}MiB 사용 중입니다(학습이 아직 돌고 있나요?)."
    echo "      정책 서버 + Isaac Sim을 함께 띄우려면 여유가 필요합니다. 계속하려면 Enter, 중단은 Ctrl-C."
    read -r _
fi

SERVER_PID=""
cleanup() {
    if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
        echo "정책 서버 종료 중 (pid ${SERVER_PID})..."
        kill "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

# ── 1. openpi 정책 서버 (websocket, openpi의 .venv) ────────────────────────────
if [ -z "${SKIP_SERVER:-}" ]; then
    SERVER_LOG="/tmp/openpi_serve_${CONFIG_NAME}_${STEP}.log"
    echo "[1/2] 정책 서버 기동 중... (로그: ${SERVER_LOG})"
    (
        cd "${OPENPI_DIR}"
        # JAX는 기본적으로 GPU 메모리의 75%를 선점한다. 그대로 두면 24GB 중 18GB를 서버가
        # 가져가서 Isaac Sim의 PhysX가 GPU 물리 씬을 못 만든다("Not enough GPU memory
        # available to create a PhysicsScene"). pi0 추론에는 8GB면 충분하므로 상한을 건다.
        export XLA_PYTHON_CLIENT_MEM_FRACTION="${JAX_MEM_FRACTION:-0.35}"
        exec uv run scripts/serve_policy.py \
            --port "${PORT}" \
            --default-prompt "${INSTRUCTION}" \
            policy:checkpoint \
            --policy.config="${CONFIG_NAME}" \
            --policy.dir="${CKPT_DIR}"
    ) > "${SERVER_LOG}" 2>&1 &
    SERVER_PID=$!

    # 모델 로딩에 수십 초 걸린다. 포트가 열릴 때까지 최대 5분 대기.
    for i in $(seq 1 300); do
        if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
            echo "정책 서버가 기동 중 종료됨. 로그 확인:" >&2
            tail -30 "${SERVER_LOG}" >&2
            exit 1
        fi
        if (echo > "/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null; then
            echo "정책 서버 준비 완료 (${i}s)"
            break
        fi
        sleep 1
        if [ "${i}" -eq 300 ]; then
            echo "정책 서버가 5분 안에 준비되지 않음. 로그 확인:" >&2
            tail -30 "${SERVER_LOG}" >&2
            exit 1
        fi
    done
else
    echo "[1/2] SKIP_SERVER 지정됨 - 기존 서버(포트 ${PORT}) 사용"
fi

# ── 2. Isaac Sim 평가 클라이언트 (env_isaaclab) ────────────────────────────────
echo "[2/2] 시뮬레이션 평가 시작..."
# shellcheck disable=SC1091
source "${HOME}/IsaacLab/env_isaaclab/bin/activate"

EXTRA_ARGS=()
[ -n "${HEADLESS:-}" ] && EXTRA_ARGS+=(--headless)
[ -n "${SEED:-}" ] && EXTRA_ARGS+=(--seed "${SEED}")

OMNI_KIT_ACCEPT_EULA=Y python scripts/evaluation/policy_inference.py \
    --task="${TASK}" \
    --eval_rounds="${EVAL_ROUNDS}" \
    --policy_type=openpi \
    --policy_host=localhost \
    --policy_port="${PORT}" \
    --policy_action_horizon="${ACTION_HORIZON}" \
    --policy_language_instruction="${INSTRUCTION}" \
    --device=cuda \
    --enable_cameras \
    "${EXTRA_ARGS[@]}" \
    "$@"
