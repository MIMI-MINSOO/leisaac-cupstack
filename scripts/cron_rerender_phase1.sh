#!/usr/bin/env bash
# 매일 19:00에 재렌더링 작업을 이어서 진행시키는 cron 래퍼.
#
# cron은 로그인 셸이 아니라서 PATH도 venv도 물려받지 못한다. 그래서 여기서 전부 명시한다.
# 설치:   crontab -l 2>/dev/null | { cat; echo "0 19 * * * /home/minsoo/IsaacLab/source/leisaac/scripts/cron_rerender_phase1.sh"; } | crontab -
# 해제:   crontab -e  로 해당 줄을 지우거나, 아래 KILL_SWITCH 파일을 만들면 즉시 무력화된다.
#           touch /home/minsoo/IsaacLab/source/leisaac/.rerender_cron_off
set -uo pipefail

REPO="/home/minsoo/IsaacLab/source/leisaac"
KILL_SWITCH="${REPO}/.rerender_cron_off"
LOG_DIR="${REPO}/outputs/cron_logs"
LOG="${LOG_DIR}/phase1_$(date +%Y%m%d_%H%M%S).log"

PROMPT="source/leisaac/RERENDER_HANDOFF.md 읽고 Phase 1부터 이어서 진행해"

mkdir -p "${LOG_DIR}"
exec >> "${LOG}" 2>&1

echo "=== $(date -Is) cron_rerender_phase1 시작 ==="

if [ -f "${KILL_SWITCH}" ]; then
    echo "KILL_SWITCH 존재(${KILL_SWITCH}) — 건너뜀."
    exit 0
fi

# GPU 여유 확인. 다른 세션(MimicGen 등)이 잡고 있으면 Isaac Sim이 PhysX GPU 씬 생성에
# 실패하므로, 무리하게 띄우지 않고 조용히 넘긴다.
USED_MB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ -z "${USED_MB}" ]; then
    echo "nvidia-smi 실패 — GPU 상태를 알 수 없어 중단."
    exit 1
fi
if [ "${USED_MB}" -gt 8000 ]; then
    echo "GPU가 ${USED_MB}MiB 사용 중(임계 8000) — 이번 회차 건너뜀."
    exit 0
fi
echo "GPU 사용량 ${USED_MB}MiB — 진행."

cd "${REPO}" || exit 1

# shellcheck disable=SC1091
source /home/minsoo/IsaacLab/env_isaaclab/bin/activate
export OMNI_KIT_ACCEPT_EULA=Y

# -p: 비대화형 1회 실행. cron에는 승인해 줄 사람이 없으므로 도구 승인을 건너뛴다.
# 이 스크립트는 위의 GPU 가드 + RERENDER_HANDOFF.md의 Phase 1 범위 안에서만 동작하도록
# 프롬프트가 한정되어 있다는 전제에서 안전하다.
/home/minsoo/.local/bin/claude -p "${PROMPT}" --dangerously-skip-permissions

echo "=== $(date -Is) 종료 (exit=$?) ==="
