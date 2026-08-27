# Replay 재렌더링 기반 시각 증강 — 인수인계

**재개 방법**: 새 세션에서 `source/leisaac/RERENDER_HANDOFF.md 읽고 Phase 1부터 이어서 진행해` 라고 지시.

목적: 수집된 SO-101 데모를 물리 없이 상태 주입으로 재생하며 조명/텍스처/카메라만 바꿔
재렌더링 → 액션 라벨 100% 보존, 픽셀만 변경. π0(openpi) LoRA 파인튜닝용 데이터 N배 증폭.
MimicGen(궤적 증강)은 **별도 작업**이며 다른 세션에서 병행 중.

---

## 현재 상태

| 단계 | 상태 |
|---|---|
| 1. 소스 분석 | ✅ 완료 |
| 2. `rerender.py` 작성 | ✅ 완료 (미실행) |
| 2b. `verify_rerender.py` 작성 | ✅ 완료, 자체 테스트 통과 |
| **3. Phase 1 베이스라인 실행** | ⏭️ **여기서 재개** |
| 4. `CupStackRerenderEnvCfg` + GUI 스모크 | ⬜ |
| 5. 조건 1개 정식 검증 | ⬜ |
| 6. 전체 배치 (4조건) | ⬜ |
| 7. 병합 → LeRobot 변환 | ⬜ |

작성된 파일 (둘 다 git 미추적):
- `scripts/environments/teleoperation/rerender.py`
- `scripts/environments/teleoperation/verify_rerender.py`

---

## 확정된 사실 (재조사 불필요)

**대상 데이터**: `datasets/Marker_97.hdf5` — 97 eps / 31,776 frames / 28.9 GB / `actions (T,6)` / 전부 `success=True`.
Marker_50(53) + Marker_B(44) 병합본. seed 분포 `{1785373056: 53, 1785377512: 44}`로 확인됨.
스모크 테스트용 소형 파일은 `datasets/cup_stack.hdf5` (5 eps / 1,711 frames / 0.85 GB).

⛔ `Marker_97_ik*.hdf5`, `Marker_97_annotated*.hdf5` 는 `actions (T,8)` — MimicGen IK 액션 공간.
`LeIsaac-SO101-CupStack-v0`(6D)와 호환되지 않으므로 재렌더링에 쓰면 안 됨.

**태스크**: `LeIsaac-SO101-CupStack-v0` / EnvCfg: `source/leisaac/leisaac/tasks/cup_stack/cup_stack_env_cfg.py`

**수집 디바이스**: `so101leader` (action 6D = arm 5 + gripper 1. keyboard였다면 8D).
`get_task_type()` 기본값과 같으므로 `--task_type` 생략 가능.

**실행 규약**:
```bash
cd /home/minsoo/IsaacLab/source/leisaac
source ~/IsaacLab/env_isaaclab/bin/activate      # venv. conda 사용 금지
OMNI_KIT_ACCEPT_EULA=Y python scripts/... --device=cuda --enable_cameras [--headless]
```

**디스크**: `/mnt/nvme0`는 존재하지 않음. 루트 1개(1.8T, ~1.3T 여유). 0.91 MB/frame.
조건당 28.9 GB, 4조건 115.6 GB → 여유 충분, 스트리밍 삭제 불필요.

---

## 핵심 설계 근거 (다시 유도하지 말 것)

1. **`replay.py --replay_mode=state`는 상태 주입이 아니다.** 기록된 joint_position을 *액션*으로
   `env.step()`에 넣어 물리를 재계산한다. 그래서 replay.py를 쓰지 않고 별도 루프를 작성했다.

2. **obs와 states는 1프레임 위상차가 있다.** 실측:
   `obs/joint_pos[1:] == states[:-1]` (Δ=0), `obs/joint_pos[0] == initial_state` (Δ=0),
   `obs/actions[1:] == actions[:-1]` (Δ=0).
   → 상태 주입은 루프 **하단**(obs 계산 후)에서 해야 한다. 상단에서 하면 전부 1프레임 앞선다.

3. **`ep.seed`는 에피소드별이 아니다.** `teleop_se3_agent.py`가 `env_cfg.seed = int(time.time())`을
   세션당 1회 설정하고 레코더가 모든 에피소드에 복사한다. 파일당 seed 1개(병합본은 2개).
   → `seed = ep.seed + CONDITION_STRIDE*cond + episode_index`. `episode_index`가 없으면
   한 조건 안의 모든 에피소드가 동일한 조명을 받아 다양성이 붕괴한다.

4. **`record_pre_reset`은 항상 success를 재판정해 덮어쓴다** (termination manager 기준, 우리는
   terminations를 비우므로 항상 False). → `export_in_record_pre_reset=False` + 에피소드 끝에서
   `set_success_to_episodes()` → `export_episodes()` 순서로 명시 export. 안 하면 전 에피소드가
   `success=False`가 되어 `isaaclab2lerobot.py`가 전부 버린다.

5. **`EpisodeData.add()`는 리스트에 append하고 `pre_export()`가 stack한다.** 시작 시 `env.reset()`이
   남긴 `initial_state`가 첫 에피소드에 중복 누적된다. → 루프 진입 전 `recorder_manager.reset()`.

6. **카메라는 30Hz, env는 60Hz** (`update_period=1/30`, `sim.dt=1/60`, `decimation=1`).
   원본의 duplicate-frame fraction = 0.508. `scene.update(dt=env.physics_dt)`로 재현된다.

7. **`processed_actions == actions`** (so101leader는 `JointPositionActionCfg(scale=1.0)` 패스스루).

8. **`randomize_visual_color`는 `AssetBaseCfg` 자산에 못 쓴다** — 내부에서 `asset.cfg.prim_path`를
   참조하는데 `AssetBaseCfg`는 씬에 `XformPrimView`로 저장되어 `.cfg`가 없다. 또 `replicate_physics=False`를
   강제한다. IsaacLab에 조명 랜덤화 event term은 아예 없다.
   → **`prim_path + USD 속성명 + 범위`를 받는 통합 커스텀 term 1개**로 해결 (Replicator 불필요).
   카메라 jitter는 기존 `leisaac.utils.domain_randomization.randomize_camera_uniform` 재사용.

---

## ⏭️ Phase 1 — 여기서 재개

```bash
chmod 444 datasets/Marker_97.hdf5 datasets/cup_stack.hdf5    # 원본 보호 (미실행)
mkdir -p datasets/rerender/{baseline,C1,C2,C3,C4}

OMNI_KIT_ACCEPT_EULA=Y python scripts/environments/teleoperation/rerender.py \
    --task LeIsaac-SO101-CupStack-v0 \
    --dataset_file datasets/cup_stack.hdf5 \
    --output_file datasets/rerender/baseline/cup_stack.hdf5 \
    --select_episodes 0 1 \
    --device cuda --enable_cameras --headless

python scripts/environments/teleoperation/verify_rerender.py \
    --original datasets/cup_stack.hdf5 \
    --rerendered datasets/rerender/baseline/cup_stack.hdf5 \
    --require_image_change 0
```

랜덤화를 얹지 않았으므로 **출력이 원본과 거의 동일해야 정답.** 통과 기준:

| # | 항목 | 기대값 |
|---|---|---|
| 1 | (a) 비이미지 배열 전수 | max\|Δ\| ≤ 1e-6 (특히 `obs/joint_pos`, `obs/actions` = 위상 검증) |
| 2 | (b) 이미지 | **`TOO SIMILAR`** ← 이번엔 이게 정답 |
| 3 | demo 개수 | 정확히 2개, 빈/중복 에피소드 없음 |
| 4 | `initial_state` shape | `(1, N)`. `(2,1,N)`이면 위 근거 5번 재발 |
| 5 | duplicate-frame fraction | 원본 0.508 ≈ 재렌더 |
| 6 | `success` | True 승계 |

여기서 **렌더 throughput을 측정**해 전체 소요시간을 산출할 것.

실패 시 분기: `obs/joint_pos`만 틀림 → 위상 오류 / `processed_actions`만 틀림 → `--task_type` 불일치 /
demo 3개 이상 → `export_in_record_pre_reset` 미적용 / shape 이상 → `recorder_manager.reset()` 누락.

---

## Phase 2 이후 요약

- **Phase 2**: 통합 커스텀 event term + `CupStackRerenderEnvCfg` 4종 + GUI 스모크(1 ep, 눈으로 조명 확인).
  대상 prim: `{ENV_REGEX_NS}/Light`(DomeLight), `{ENV_REGEX_NS}/CeilingLight`(DiskLight, 실질 주광원),
  `{ENV_REGEX_NS}/Table`(UsdPreviewSurface `inputs:diffuseColor`).
  ⚠️ 착수 전 `cup_stack_env_cfg.py`를 **다시 읽을 것** — 다른 세션이 +118줄 수정함.
  ⚠️ gym 등록은 `cup_stack/__init__.py` 대신 **별도 모듈**에 두어 편집 충돌 회피.
- **Phase 3**: 조건 1개(C1) × cup_stack 5 ep 검증. (a) ≤1e-6 **그리고** (b) changed ≥ 1% 둘 다 필요.
  추가로 에피소드 0/1/2의 밝기가 **서로 달라야** 함(seed에 episode_index 반영 확인).
- **Phase 4**: `Marker_97.hdf5` × 4조건 순차 배치.

| 조건 | gym id | `--randomize_seed` | 조명 | 배경 | 카메라 |
|---|---|---|---|---|---|
| C1 | `-Rerender-Dark-v0` | 1 | 어둡게 | 원본 | 원본 |
| C2 | `-Rerender-Bright-v0` | 2 | 밝게 | 원본 | 원본 |
| C3 | `-Rerender-Random-v0` | 3 | 중간 랜덤 | 색상 랜덤 | 원본 |
| C4 | `-Rerender-RandomCam-v0` | 4 | 중간 랜덤 | 색상 랜덤 | ±2cm |

- **Phase 5**: `isaaclab2lerobot.py --hdf5_files a.hdf5,b.hdf5,...`가 다중 파일을 이어붙이고
  `now_episode_index`도 파일을 가로질러 증가한다 → **별도 병합 스크립트가 불필요할 가능성이 높음.**
  최종 규모: 원본 97 + 증강 388 = **485 에피소드**.

---

## 주의사항

- **다른 Claude 세션이 같은 저장소에서 MimicGen 작업 중.** GPU 경합(3090 24GB)과
  `tasks/cup_stack/` 파일 편집 충돌에 유의. 실행 전 `nvidia-smi`로 여유 확인(8GB 미만 권장).
- 행이 걸리면 `scripts/kill_isaacsim.sh` — 단 PATTERN에 `rerender\.py` 추가 필요.
- 원본 HDF5는 절대 덮어쓰지 않는다. `rerender.py`는 출력 파일이 이미 있으면 거부한다.
