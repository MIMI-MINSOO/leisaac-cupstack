# LeIsaac CupStack(마커-in-컵) 작업 핸드오프

이 문서는 원격 서버(cvml01)에서 Claude Code와 진행하던 작업을 로컬 PC(RTX 3090)로 이어받기 위한 요약입니다.

## 배경

- 베이스: [LightwheelAI/leisaac](https://github.com/LightwheelAI/leisaac) (LeIsaac) — IsaacLab 위에서 SO101 로봇 팔로 teleop 데이터 수집 → LeRobot 변환 → openpi(pi0/pi0.5) 파인튜닝/배포하는 파이프라인.
- 최종 목표: openpi(pi0.5) 정책을 시뮬레이션에서 파인튜닝/검증한 뒤 실물 SO101 팔에 배포.
- 로컬 PC 스펙: RTX 3090 (서버와 동일), Ubuntu.
- **중요 제약: conda 절대 사용 금지.** Docker 또는 venv/pip만 사용.

## 지금까지 한 것

### 1. openpi 연결 스모크 테스트 (PickOrange 태스크, 서버에서 진행)
- 서버에 이미 openpi(`/mnt/nvme0/summer2026/openpi`, `pi05_base`/`pi05_droid` 체크포인트 캐시)와 leisaac이 준비돼 있던 걸 확인.
- `policy_inference.py` ↔ openpi 서버(websocket) 연결 자체는 성공, 다만 `pi05_droid` 체크포인트는 DROID 임베디먼트 스키마라 SO101과 안 맞아 `KeyError` 발생 (예상된 결과, 배관 검증 목적은 달성).
- openpi에 `so101-experiment` 브랜치를 새로 파서, [EverNorif/openpi](https://github.com/EverNorif/openpi)의 `lerobot-v0.3.3` 브랜치에서 SO101용 config(`LeRobotSO101DataConfig`, `so101_policy.py`)를 가져와 이식.
- `LightwheelAI/leisaac-pick-orange` 공개 HF 데이터셋으로 `pi05_so101_pick_orange` config의 norm stats 계산 완료 (torchcodec가 시스템 ffmpeg 버전 문제로 깨져서 `pyav`로 폴백시킴).
- **여기서 중단됨**: `pi05_base` 가중치 + 새 SO101 config로 serve_policy.py 재기동 후 재연결 테스트까지는 안 감(CupStack 작업으로 전환됨). *재개 시 참고: norm_stats는 `pi05_base` 체크포인트의 `assets/LightwheelAI/leisaac-pick-orange/`에 복사해둠.*

### 2. CupStack 태스크 발견 및 버그 수정
사용자가 이미 만들어둔 (미완성) `cup_stack` 태스크를 검증하며 버그 3개 발견/수정:
1. `verify_scene.py`가 `env_cfg.use_teleop_device(...)` 호출을 빼먹어서 액션 필드 MISSING 에러 → 추가.
2. `GroundPlaneCfg`를 다른 애셋처럼 `{ENV_REGEX_NS}` 템플릿 경로에 스폰 → 바닥은 환경별 복제 대상이 아니므로 `/World/Ground` 고정 경로로 변경.
3. 이 서버가 GPU 2장이라 `--device=cuda`가 모호해서 크래시 → `--device=cuda:0` 명시.

### 3. CupStack → "마커를 컵에 넣기" 태스크로 재설계
컵 2개 쌓기는 그립/정렬 난이도가 높아서, 사용자 요청으로 컵 1개 + 보드마커 1개를 마커를 컵에 넣는 태스크로 변경:
- `cup_stack_env_cfg.py`: `cup2` 제거, `marker` 추가. `mdp/terminations.py`: `cups_stacked` → `marker_in_cup` (xy_threshold=4cm, z_range=(-0.02, 0.08), 팔 rest pose 복귀 옵션). `mdp/observations.py`: `cup_grasped` → `marker_grasped`.
- 컵/마커/로봇 간격이 너무 좁아서 위치 조정 (`CUP1_POS`, `MARKER_POS`).
- 사용자가 실제 보드마커 3D 애셋(`.rar`, 3ds Max 포맷)을 제공 → 서버에 sudo 없이 `unrar` 바이너리만 추출해서 압축 해제 → IsaacLab 내장 `MeshConverter`로 `.3ds → .usd` 변환 → 원본 텍스처 매핑은 유실되어 재질 3파츠(Cap/Marker/Marker_Tip)를 수동으로 재색칠(파랑/은색/검정) → 실측 비율로 스케일 계산해서 최종 연결.
- `verify_scene.py`로 최종 렌더링 시각 확인 완료 (정상 동작).

### 4. 텔레옵 데이터 수집 관련 안내/수정
- 원격 텔레옵 구조: 로컬 PC(리더팔) → `so101_joint_state_server.py`(ZMQ publish) → 서버(`teleop_se3_agent.py --remote_endpoint=tcp://<로컬IP>:5556 --livestream 2`).
- `N`=성공 표시+저장+리셋, `R`=실패+리셋. 원래 일반 HDF5 레코더는 `EXPORT_ALL`이라 `R`을 눌러도 저장됐었는데, `DatasetExportMode.EXPORT_SUCCEEDED_ONLY`로 바꿔서 **`R`을 누르면 그 에피소드는 디스크에 안 쓰이고 버려지게** 수정함 (`teleop_se3_agent.py`).
- 컵/마커 위치는 `EventTerm(mode="reset")` 기반 도메인 랜덤화(`randomize_object_uniform`, ±3cm)가 이미 걸려있어서 `N`/`R` 누를 때마다(=매 `env.reset()`마다) 자동으로 범위 내 랜덤 재배치됨. 별도 구현 불필요, 이미 동작 확인함.
- 사용자가 5개(실제로는 성공 5 + 실패 3 = 8개) 에피소드 수집 완료, `source/leisaac/datasets/cup_stack.hdf5`(1.8GB)에 저장 확인. 구조: `data/demo_N/{actions, obs/{front,wrist,joint_*,ee_frame_state}, initial_state, states, processed_actions}` + `attrs: {success, num_samples, seed}`.

### 5. 디스크 공간 이슈 (서버)
- `/home` 파티션이 여러 계정 공유 중이며 100% 사용(4GB만 여유) — 사용자 계정 자체는 6.9GB만 사용, 다른 계정들이 대부분 차지. **사용자가 만든 문제 아님, 손댈 수 없음.**
- `/mnt/ssd0`(501GB 여유), `/mnt/hdd0`(348GB 여유)에 여유 있음 — 앞으로 데이터셋은 여기로 저장 권장.

### 6. 로컬 PC 마이그레이션 (진행 중)
- 로컬 PC(RTX 3090, Ubuntu)로 Docker 기반 설치를 진행하기로 함 (conda 금지, 서버의 `isaac-lab-base`와 동일 레시피 재현).
- 서버 기준 버전: **IsaacLab v2.3.2**, **leisaac 커밋 `24d3bcd3f1e4585740fc79921782c41617237812`**.
- 커스텀 작업물(마커 태스크, `so101_follower.usd`, `cup.usd`, 수정된 `teleop_se3_agent.py`/`policy_inference.py`, `verify_scene.py`)을 GitHub 개인 레포로 옮김: **https://github.com/MIMI-MINSOO/leisaac-cupstack** (public, `LightwheelAI/leisaac` 원본 히스토리 위에 커밋 `7e72f12` 추가됨).
- 로컬에서 완료된 것:
  - `git clone --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git`
  - `IsaacLab/source/leisaac`에 `leisaac-cupstack` HTTPS로 clone 완료
- **다음 단계(로컬에서 지금 하려던 것)**: `cd ~/IsaacLab && python3 docker/container.py start` 로 도커 이미지 빌드/컨테이너 기동 — 새로 빌드하는 쪽으로 결정함(이미지 자체를 서버에서 옮기지 않음, `nvcr.io/nvidia/isaac-sim:5.1.0` 베이스라 NGC pull 인증이 필요할 수 있음 — 막히면 https://ngc.nvidia.com 무료 계정 + API 키로 `docker login nvcr.io`).

## 앞으로 해야 할 것 (로컬 PC 기준)

1. `python3 docker/container.py start` 완료 확인 (NGC 인증 이슈 있으면 해결).
2. `python3 docker/container.py enter`로 컨테이너 진입.
3. `pip3 install --user -e source/leisaac` (또는 컨테이너 내부에서).
4. `./isaaclab.sh -p source/leisaac/scripts/environments/verify_scene.py --task=LeIsaac-SO101-CupStack-v0 --steps=30 --out_dir=/tmp/verify --device=cuda:0 --enable_cameras --headless`로 씬이 로컬에서도 정상 렌더링되는지 확인.
5. 리더팔이 로컬 PC에 직접 연결되어 있으면 원격 텔레옵(ZMQ) 구조가 필요 없을 수 있음 — 로컬에서 바로 `--port=/dev/ttyACM0` 방식으로 teleop 가능한지 확인 필요 (서버 구조를 그대로 따라할 필요 없이 단순화 가능).
6. 데이터 50개 목표로 추가 수집 (현재 도메인 랜덤화 범위 ±3cm — 목표 궤적 다양성 확보에 충분한지 재검토, 필요시 넓히되 컵/마커/로봇 충돌 여부 확인).
7. **미완료**: openpi `pi05_so101_pick_orange` config로 실제 재연결 테스트 (서버에서 중단된 부분) — norm stats까지는 준비됐음.
8. 실제 파인튜닝: LoRA 권장(적은 데이터/단일 태스크에 forgetting 적음, 이전 대화에서 사용자가 이미 선호 표명).
9. Sim-to-real gap 점검 항목(사용자가 정리한 노트 기준): 시각(도메인 랜덤화), 관측(카메라 위치/전처리 sim=real 일치), 액션 공간(delta vs absolute, gripper 매핑 100% 일치 확인 — 가장 먼저 깨지는 지점), 동역학(질량/마찰/토크 실측치 반영).
10. (선택) `marker_grasped` observation이 정의만 되고 SubtaskCfg에 안 물려있음 — PickOrange처럼 subtask 진행 관측이 필요하면 나중에 연결.

## 주요 파일 위치
- 태스크: `source/leisaac/leisaac/tasks/cup_stack/`
- 애셋: `assets/objects/marker/marker.usd`, `assets/objects/cup.usd`, `assets/robots/so101_follower.usd`
- 검증 스크립트: `scripts/environments/verify_scene.py`
- 텔레옵: `scripts/environments/teleoperation/teleop_se3_agent.py`
- 평가(openpi 연결): `scripts/evaluation/policy_inference.py`
