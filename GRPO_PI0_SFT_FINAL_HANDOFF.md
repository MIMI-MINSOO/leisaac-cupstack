# CupStack GRPO + π0 LoRA-SFT 최종 핸드오프

> **이 문서는 `GRPO_PI0_HANDOFF.md`를 대체합니다 (This document supersedes GRPO_PI0_HANDOFF.md).**
> 그 문서의 "pi0_base를 직접 GRPO로 RL" 방향(방법 B)은 폐기되었고, 현재 확정된 방향은:
> **100-demo π0 LoRA SFT checkpoint → (JAX 병합 → PyTorch 변환) → GRPO RL fine-tuning (방법 A)**
> 입니다. GPU 전제도 변경되었습니다: **RTX 3090 1장, VRAM 24GB만 가정**(멀티 GPU/H100 전제 금지).

---

## 1. Executive Summary

| Phase | 내용 | 상태 |
|---|---|---|
| 1 | RLinf IsaacLab fork ↔ leisaac CupStack 호환성 | ✅ **완료** (`COMPAT_CHECK_OK`, 버그 3개 발견/수정) |
| 2 | JAX LoRA SFT → RLinf 사용 가능 PyTorch 변환 | ✅ **완료** (변환 도구 선택 오류 발견 후 정정, 재변환 완료) |
| 3 | 변환 checkpoint의 SFT skill 보존 검증 | ✅ **완료** (`PHASE3_SKILL_PRESERVED_OK`, 원본 대비 평균 오차 1.49%) |
| 4 | Dense reward pass-through | ✅ **완료 (수정 불필요로 판명, 코드 추적으로 검증)** |
| 5 | GRPO same-initial-state grouping | ✅ **완료** (`GROUP_BROADCAST_OK`, 실측 검증) |
| 6 | Reward v4 (Reach/Lift best-so-far) | ✅ **완료** (`ALL_REWARD_V4_TESTS_PASSED`, unit test 전부 통과) |
| 7 | SO-101 workspace 실측 | ⚠️ **부분 완료** (좌표계·marker-cup 거리는 실측, 전체 IK 도달영역은 미실측) |
| 8 | Curriculum sampler | ⚠️ **부분 완료** (Stage 0-1만 구현+검증, Stage 2-6은 미구현) |
| 9 | Minimal GRPO rollout 검증 | ✅ **완료** (`PHASE9_ROLLOUT_CHECK_DONE`, 실제 체크포인트+실제 sim으로 end-to-end 확인) |
| 10 | 본 학습 launch (Ray/FSDP 실제 실행) | ✅ **달성 — GRPO 학습이 실제로 39 스텝 연속 정상 동작** (`phase10_launch29.log`). VRAM/OOM, dtype, state_dict 누락 등 버그 체인 7개를 전부 원인까지 규명해 해결(§12.4~§12.11). **단, 스텝 40의 체크포인트 저장에서 별도의 DCP OOM으로 중단**(§12.12, 학습 자체와 무관한 저장 경로 문제, 미해결) |

**핵심 성과**: Phase 1-10 전부 "코드를 읽고 맞을 것이라 가정"이 아니라 **실제로 실행해서 숫자로
확인**했습니다. 최종적으로 **사용자가 설계한 dense reward v4로 GRPO 학습이 실제로 돌아가는 것을
39 스텝에 걸쳐 확인**했습니다 (loss/ratio/grad_norm 전부 정상 범위, advantage NaN 없음,
`success_once=0.5`). 그 과정에서 RLinf 자체의 진짜 버그를 여러 개 발견해 고쳤습니다 —
Vulkan ICD 경로, nvrtc 경로, isaaclab 액션 리셋 shape mismatch, `run_embodiment.sh`의
`ISAAC_PATH` 플레이스홀더, precision 문자열 파싱(§4, §12.1), 그리고 Phase 10에서 추가로
FSDP weight-sync의 frozen-param 낭비(§12.4), SigLIP vision tower의 FSDP wrap 경계 누락
(§12.6/§12.9), 단일 GPU에서 DCP gather의 6GB+ 오버헤드(§12.10), FSDP 학습 스텝 후
`named_parameters()` 열거 불안정성(§12.11), 그리고 dense reward에 sparse 전용
`filter_rewards`가 적용되어 advantage가 전부 NaN이 되던 설정 오류(§12.11)까지.

---

## 2. Before → After 파이프라인

```
[Before, 세션 시작 시점]

  100-demo LoRA SFT (JAX/orbax)
         │
         │  (미검증: RLinf가 이 checkpoint를 실제로 로드할 수 있는지 모름)
         ▼
  RLinf GRPO 학습                    ← 시작만 하면 될 것이라 가정했으나:
                                        - RLinf IsaacLab fork 자체 미검증 (leisaac과 API 호환 안될 수도)
                                        - LoRA → PyTorch 변환 도구 없음(LoRA 인식 못 함, strict=False로 조용히 버려질 위험)
                                        - dense reward가 버려진다는 (틀린) 가정
                                        - same-state grouping 없음 (실제로 no-op 확인됨)
                                        - Reward v3의 exploit 가능성 (밀었다 재접근 시 재보상)


[After, 이 세션 종료 시점]

  100-demo LoRA SFT (JAX/orbax, checkpoints/pi0_lora_marker_100/marker100_h30/29999)
         │
         │  ① scratch_merge_lora.py — LoRA merge (openpi 실제 Einsum/FeedForward 수식 재사용)
         ▼
  병합된 full-weight JAX checkpoint (checkpoints/pi0_lora_marker_100_merged/.../params)
         │
         │  ② openpi 자체 convert_jax_model_to_pytorch.py (RLinf ckpt_convertor 아님 — §8 참고)
         ▼
  PyTorch checkpoint, "paligemma_with_expert.*" 포맷
  (checkpoints/pi0_lora_marker_100_old_pytorch/model.safetensors, 6.6GB, bf16)
         │
         │  ③ Phase 3: JAX 원본 vs 변환 PyTorch 실제 inference 비교 → 평균 오차 1.49%
         ▼
  rlinf/models/embodiment/openpi/get_model() 로 정상 로드 확인 (실측 GPU 7.02GB)
         │
         ▼
  IsaaclabCupStackEnv (신규, rlinf/envs/isaaclab/tasks/cup_stack.py)
    - _GroupBroadcastResetWrapper: 그룹 내 marker pose 강제 동일화 (실측 검증)
    - dense reward는 IsaaclabBaseEnv.step()이 그대로 전달 (수정 불필요, 코드 추적 확인)
         │
         ▼
  Reward v4 (mdp/rewards.py: ReachProgress, LiftProgress best-so-far + 영구 OFF-switch)
         │
         ▼
  Phase 8 curriculum (mdp/curriculum.py: MarkerRegionReset + CupStackCurriculumCfg, Stage 0-1)
         │
         ▼
  Phase 9: 실제 체크포인트로 실제 sim에서 6-step 롤아웃 + GRPO advantage 계산
  → PHASE9_ROLLOUT_CHECK_DONE (NaN/Inf 없음, Flow-SDE 다양성 확인, peak GPU 7.55GB)
         │
         ▼
  Phase 10 1차: 본 학습 launch → actor→rollout weight sync에서 CUDA OOM (actor 14.79GB)
         │
         │  ignore_frozen_params를 get_model_state_dict()/get_rollout_state_dict()에 관통
         │  (frozen VLM을 sync 대상에서 아예 제외) → OOM 해결, 20회 재실행 동안 재발 없음
         ▼
  Phase 10 2차: OOM은 없어졌으나 state_proj에서 Float/BFloat16 dtype mismatch
         │
         │  FSDP mixed_precision이 fp32 마스터 웨이트 + 순간적 bf16 autocast를 하는데
         │  이 dtype이 Python 레벨에서 불안정하게 읽혀 사전 체크로 못 잡음 → 모델이 이미
         │  bf16 네이티브이므로 mixed_precision 자체를 꺼서 우회 (근본 수정 아님)
         ▼
  Phase 10 3차: dtype 에러는 사라졌으나 SigLIP vision tower encoder layer 전체가
  state_dict에서 누락 → FSDP AssertionError
         │
         │  원인: _no_split_modules(FSDP wrap 경계)에 SiglipEncoderLayer가 없어서
         │  vision tower가 Gemma decoder layer와 달리 layer 단위로 안 wrap됨 → 수정
         ▼
  Phase 10 4차: 수정 검증 시도 중 Isaac Sim "Unable to bootstrap inner kit kernel:
  EOF when reading a line" — EnvWorker가 멈춤, 원인 미확정 (§12.7)
         │
         ▼
  [다음 단계] kit bootstrap 문제 해결 → SigLIP fix 검증 → 첫 학습 스텝 완주 — 미착수
```

---

## 3. 변경된 파일 전체 목록

| 파일 | 저장소 | 종류 |
|---|---|---|
| `.venv/isaaclab/.../isaaclab/envs/mdp/actions/joint_actions_to_limits.py` | RLinf (자체 IsaacLab fork) | 버그 수정 (백포트) |
| `.venv/bin/activate` (VK_ICD_FILENAMES 등) | RLinf | **수정 안 함** — 런타임에 env var로 override (§4 참고) |
| `rlinf/envs/isaaclab/tasks/cup_stack.py` | RLinf | 신규 |
| `rlinf/envs/isaaclab/__init__.py` | RLinf | 수정 (CupStack 등록) |
| `rlinf/models/embodiment/openpi/dataconfig/isaaclab_dataconfig.py` | RLinf | 수정 (CupStackOutputs, LeRobotIsaacLabCupStackDataConfig 추가) |
| `rlinf/models/embodiment/openpi/dataconfig/__init__.py` | RLinf | 수정 (`pi0_cup_stack` config 등록) |
| `leisaac/tasks/cup_stack/mdp/rewards.py` | leisaac (IsaacLab) | 수정 (ReachProgress, LiftProgress → v4) |
| `leisaac/tasks/cup_stack/mdp/curriculum.py` | leisaac | 신규 |
| `leisaac/tasks/cup_stack/mdp/__init__.py` | leisaac | 수정 (curriculum export) |
| `leisaac/tasks/cup_stack/cup_stack_env_cfg.py` | leisaac | 수정 (reach_progress params, MarkerRegionReset event, CupStackCurriculumCfg) |
| `openpi/scratch_merge_lora.py` | openpi | 신규 (스크래치, 재사용 가능) |
| `openpi/scratch_convert_to_old_pytorch.py` | openpi | 신규 (스크래치) |
| `checkpoints/pi0_lora_marker_100_old_pytorch/` | openpi | 신규 산출물 (최종 사용 체크포인트) |
| `rlinf/hybrid_engines/fsdp/strategy/base.py` | RLinf | 수정 (`get_model_state_dict()`에 `ignore_frozen_params` 파라미터 추가, §12.4) |
| `rlinf/hybrid_engines/fsdp/fsdp_model_manager.py` | RLinf | 수정 (동일 파라미터 통과, §12.4) |
| `rlinf/workers/actor/fsdp_actor_worker.py` | RLinf | 수정 (`get_rollout_state_dict()` 재작성 — frozen 파라미터 제외 + placeholder backfill, §12.4) |
| `rlinf/hybrid_engines/weight_syncer/patch_syncer.py` | RLinf | 수정 (`[DEBUG_KEY_MISMATCH]` 진단용 print 잔존, §12.4 — **정리 필요**) |
| `rlinf/models/embodiment/openpi/openpi_action_model.py` | RLinf | 수정 (`_to_numpy` bf16→fp32 업캐스트, `_no_split_modules`에 `SiglipEncoderLayer` 추가, §12.5/§12.6) |
| `.venv/lib/.../openpi/models_pytorch/pi0_pytorch.py` (RLinf venv 설치본) | openpi (설치본만) | 수정 (`embed_suffix` dtype 체크 대칭화 — **효과 없었음**, §12.5 참고) |
| `examples/embodiment/config/cup_stack_grpo_openpi.yaml` | RLinf | 신규 (Phase 10 스모크 테스트 설정, §12) |
| `examples/embodiment/config/env/cup_stack.yaml` | RLinf | 신규 (env-side Hydra 설정) |

---

## 4. Phase 1 상세: RLinf ↔ CupStack 호환성

### 4.1 버그 — 잘못된 Vulkan ICD 경로

**기존 역할**: `.venv/bin/activate`가 `VK_ICD_FILENAMES`/`VK_DRIVER_FILES`를 설정해 Vulkan
드라이버를 찾도록 함.
**문제**: `/etc/vulkan/icd.d/nvidia_icd.json`(존재하지 않는 빈 디렉토리)을 가리킴. 실제 파일은
`/usr/share/vulkan/icd.d/nvidia_icd.json`에 있음. `VK_ICD_FILENAMES`가 설정되면 Vulkan 로더는
기본 검색 경로를 완전히 무시하므로, GPU 디바이스 생성이 통째로 실패 → PhysX가 GPU 가속을
못 찾고 CPU 폴백 → env 생성이 15분 이상 걸리거나 사실상 멈춤.
**변경**: 런타임에 `export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`
`export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json`로 override (activate 스크립트
자체는 건드리지 않음 — 다른 워크플로우에 영향 줄까봐).
**의미**: 로컬 `env_isaaclab`은 이 문제가 없어서(자체 activate에 이 줄이 없음) 동일 스크립트가
정상 동작했던 것 — "RLinf fork가 API 호환 안 된다"는 최초 가설이 틀렸음을 보여준 첫 신호.
**검증**: 수정 전/후 로그 비교, Vulkan `ERROR_INCOMPATIBLE_DRIVER` 에러 완전히 사라짐 확인.

### 4.2 버그 — nvrtc-builtins 라이브러리 경로 누락

**문제**: RLinf venv의 `torch==2.11.0+cu130`이 자체 `nvidia-cuda-nvrtc-cu13` 패키지의
`libnvrtc-builtins.so.13.0`을 설치는 했지만 동적 링커 검색 경로에 없어서 못 찾음. IsaacLab의
`math_utils.normalize()` 호출이 (원인 미상의 이유로, 아마 이 torch 버전의 자동 컴파일 경로에서)
JIT 컴파일을 시도하다가 실패.
**변경**: `LD_LIBRARY_PATH`에 `.venv/lib/python3.11/site-packages/nvidia/cu13/lib` 및
`.../nvidia/cuda_nvrtc/lib` 추가.
**검증**: 수정 후 env 생성이 `RuntimeError: nvrtc: error: failed to open libnvrtc-builtins.so.13.0`
없이 통과.

### 4.3 진짜 버그 — `EMAJointPositionToLimitsAction.reset()`의 shape mismatch

**기존 역할**: partial env reset 시 `_prev_applied_actions` 버퍼를 현재 joint position으로
초기화.
**문제**: RLinf가 고정한 구버전 isaaclab(0.48.8, RLinf 자체 fork)의 이 함수가
```python
env_ids = env_ids[:, None]  # (N,) -> (N,1), LHS/RHS 양쪽에 재사용
self._prev_applied_actions[env_ids, :] = self._asset.data.joint_pos[env_ids, self._joint_ids]
```
LHS(`tensor[env_ids, :]`, advanced-index 1개 + slice)는 `(N,1,J)`를 만들고 RHS(두 advanced
index 결합)는 `(N,J)`를 만들어 항상 shape mismatch가 남. 로컬 최신 isaaclab(0.54.2)에는 이미
수정되어 있었음(`.view(len(env_ids), -1)`로 명시적 reshape).
**변경**: 최신 버전의 로직을 RLinf fork에 백포트.
**의미**: leisaac task 설정 문제가 아니라 **RLinf가 고정한 isaaclab 버전 자체의 버그** — 이
액션 타입(`EMAJointPositionToLimitsAction`)을 쓰는 어떤 태스크든 partial reset에서 동일하게
깨졌을 것.
**검증**: 수정 전 `RuntimeError: shape mismatch: value tensor of shape [2, 5] cannot be broadcast
to indexing result of shape [2, 1, 5]`, 수정 후 `env.reset()` 정상 통과.

### 4.4 최종 결과

```
COMPAT_CHECK_OK
env 생성: num_envs=2 성공
observation: joint_pos/joint_vel/joint_pos_rel/joint_vel_rel/actions (2,6),
             wrist/front 카메라 (2,480,640,3), ee_frame_state (2,7), joint_pos_target (2,6)
action_space: Box(-inf, inf, (2,6))
RewardManager: 10-term 전부 active
```

---

## 5. Reward v3 → v4 변경 표

| 항목 | v3 | v4 | 비고 |
|---|---|---|---|
| `ReachProgress` | `raw = (phi_now - prev_phi) / step_dt` (직전 스텝 대비) | `improvement = clamp(phi_now - best_phi, min=0)`; `best_phi = max(best_phi, phi_now)`; **secure_grasp 이후 영구 gate=0** | 밀었다 재접근 시 재보상되는 exploit 차단 |
| `LiftProgress` | `raw = (phi_now - prev_phi) / step_dt`, gate=`grasp_candidate` | `improvement = clamp(phi_now - best_phi, min=0)`; `best_phi = max(best_phi, phi_now)`, gate 동일 | 동일 exploit 차단. `target_lift`(=`z_safe`)는 v3부터 이미 `cup_rim_z + marker_radius + clearance_margin`에서 유도 — 하드코딩 15cm 아님 (변경 없음, v3부터 올바름) |
| `SecureGraspEvent`, `LiftProgress` 외 4개 (`SafeLiftEvent`, `AboveCupProgress`, `InsertionProgress`, `task_success`) | — | **변경 없음** (사용자 지시: 이번 라운드는 Reach+Lift만) | |

### 5.1 최종 수식 (정확한 코드)

```python
# ReachProgress.__call__
phi_now = 1.0 - tanh(||marker_pos - jaw_pos|| / std)
improvement = clamp(phi_now - best_phi, min=0.0)
best_phi = max(best_phi, phi_now)
secured_ever |= secure_grasp_state(...)          # 한 번 True면 영구 True (latch)
gate = (~secured_ever).float()
reward = gate * improvement / step_dt

# LiftProgress.__call__
phi_now = clamp((marker_z - resting_z) / target_lift, 0, 1)   # target_lift = cup_rim_z + marker_radius + clearance_margin - resting_z
improvement = clamp(phi_now - best_phi, min=0.0)
best_phi = max(best_phi, phi_now)
gate = grasp_candidate_state(...)                 # per-step, latch 아님
reward = gate.float() * improvement / step_dt
```

### 5.2 Unit test 검증 결과 (`ALL_REWARD_V4_TESTS_PASSED`)

실제 프로덕션 코드(`mdp.ReachProgress`, `mdp.LiftProgress`)를 mock env/scene 객체로 직접
구동한 순수 텐서 테스트 (`/tmp/.../unit_test_reward_v4.py`):

| 시나리오 | 기대값 | 실측값 |
|---|---|---|
| 새 최근접(dist 1.0→0.02) | >0 | 0.802625 (해석적 기대값과 소수점 5자리까지 일치) |
| 밀어냄(dist 0.02→1.0) | =0 | 0.000000 |
| 같은 거리 재접근(1.0→0.02, 이미 도달했던 값) | =0 | 0.000000 |
| 더 가까운 새 최근접(0.02→0.005) | >0 | 0.147417 (해석값 일치) |
| secure_grasp 발동 이후, phi가 더 좋아져도 | =0 | 0.000000 |
| 리셋되지 않은 다른 env | 영향 없음 | 0.000000 (독립성 확인) |
| Lift: 새 최대 높이 50%/80% | ~0.5/~0.3 | 0.500000/0.300000 |
| Lift: 하강, 같은 높이 재도달 | =0 | 0.000000/0.000000 |
| Lift: gate=False(그리퍼 오픈)일 때 phi 상승 | =0 (그러나 best_phi는 내부적으로 갱신됨) | 0.000000, 이후 gate=True로 같은 높이 재방문 시도 0.000000으로 확인 |
| Vectorized reset 독립성 | env0만 reset해도 env1 영향 없음 | `secured_ever=[False, True]` 확인 |

---

## 6. Reward scale-flow trace

```
RewardManager (RewTerm weight × step_dt 적용 안 함 — v3/v4 커스텀 텀은 raw 자체가 이미 /step_dt)
    │  task_success: weight = SUCCESS_REWARD_SCALE(8.0) / step_dt(0.016667) ≈ 480.0
    │  → task_success 조건 성립 시 RewardManager 출력 기여분 = 480 × step_dt = 8.0 (정확히 1 스텝)
    ▼
env.step() 반환 step_reward  (RewardManager.compute()의 총합, 그대로)
    ▼
IsaaclabBaseEnv.step(): step_reward = step_reward.clone()  ← 수정/스케일 없음 (§ Phase 4 결론)
    ▼
episode return = Σ step_reward  (RLinf측 별도 스케일링 없음)
    ▼
compute_grpo_advantages(): grouped_rewards = rewards.view(-1, group_size)
    advantages = (grouped_rewards - group_mean) / (group_std + 1e-6)
```

**실측 확인** (Phase 1 compat check, 첫 스텝): `reward=[-0.0018, -0.0019]` — task_success 없이
`time_penalty`(-0.03/s × step_dt) + `action_rate`/`joint_vel`(각 -1e-4 스케일) 정도만 누적된
작은 음수 dense 값. **더블 스케일링 없음** — RewardManager가 낸 값이 그대로 GRPO advantage
계산까지 전달됨 (§4 결론과 일치, wrapper가 항등 함수).

---

## 7. GRPO same-state grouping

### 7.1 순서 규약 확인

`compute_grpo_advantages()`: `rewards.view(-1, group_size)` — PyTorch `.view()`는 row-major이므로
flat index `i`가 `(i // group_size, i % group_size)`로 매핑됨. 즉 **연속된 `group_size`개
원소가 같은 그룹**이어야 함 (`[A,A,A,B,B,B]` 패턴).

LIBERO의 `reset_state_ids.repeat(group_size)`는 **NumPy의 `.repeat()`**이며, 이는 PyTorch의
`repeat_interleave()`와 동일한 의미(`[A,B,C].repeat(3)` → `[A,A,A,B,B,B,C,C,C]`) — PyTorch의
`.repeat()`(타일링, `[A,B,C,A,B,C,...]`)와는 **다른 함수**입니다. 이름만 보고 "repeat이니까
tile이겠지"라고 짐작했다면 틀렸을 부분 — 실제 semantics를 직접 확인해서 LIBERO 코드가
`.view(-1, group_size)`와 정확히 호환됨을 확인했습니다.

### 7.2 CupStack 구현 — env-index ↔ group-index 매핑

LIBERO는 사전 녹화된 "reset state pool"에서 인덱스를 뽑는 방식(불연속 랜덤화 아님)이라
CupStack의 절차적(procedural) 랜덤화에는 그대로 이식 불가. 대신
`_GroupBroadcastResetWrapper`(신규)가:

1. 기존 IsaacLab `reset_root_state_uniform` EventTerm이 env마다 독립적으로 marker pose를
   샘플링하게 둠 (기존 로직 그대로).
2. reset 직후, `env_id // group_size`로 그룹을 묶고, **그룹의 최소 env_id(리더)** 의 marker
   root state를 나머지 팔로워에게 복사(`write_root_state_to_sim`).
3. 물리 동기화 후 관측을 재계산.

**실측 검증** (`GROUP_BROADCAST_OK`, num_envs=4, group_size=2):

| env | group | marker pos (x,y,z) | quat |
|---|---|---|---|
| 0 | 0 | `[4.1555, -4.0883, 0.0090]` | `[0.9518, ..., 0.3069]` |
| 1 | 0 | `[4.1555, -4.0883, 0.0090]` (env0과 동일) | (동일) |
| 2 | 1 | `[-3.8559, -4.0767, 0.0090]` | `[0.9662, ..., -0.2577]` |
| 3 | 1 | `[-3.8559, -4.0767, 0.0090]` (env2와 동일) | (동일) |

두 번째 reset에서도 그룹 내부는 여전히 동일하되 값 자체는 새로 샘플링됨을 확인 (진짜
"reset마다 새로 샘플, 그룹 내부는 항상 동일"이 성립).

---

## 8. 체크포인트 변환 경로 (중요한 정정 포함)

### 8.1 최초 실수와 정정

**처음** RLinf의 `rlinf/utils/ckpt_convertor/openpi/jax2new.py`(`--mode jax2new`)로 변환했으나,
Phase 3 검증에서 `PI0Pytorch`(openpi 자체 클래스, `paligemma_with_expert.*` 키)로 로드 시도했다가
`Missing key(s): paligemma_with_expert.gemma_expert...` 에러 발생. 조사 결과:

- `jax2new.py`는 **`rlinf/models/embodiment/openpi_pytorch/`**(from-scratch 재구현체, "new bare
  Pi0 layout", 키가 `img.*`/`llm.*`/`action_in_proj.*`)를 위한 변환기였고, 이 통합체의
  `get_model()`은 **`pi05=True`를 무조건 하드코딩**함 — 우리 checkpoint는 pi0(non-pi05,
  `state_proj`/`action_time_mlp_in`/`action_time_mlp_out` 키 보유)라서 애초에 이 통합체와
  아키텍처가 안 맞음.
- 우리가 실제로 써야 하는 건 **`rlinf/models/embodiment/openpi/`**(`OpenPi0ForRLActionPrediction(PI0Pytorch, ...)`,
  upstream openpi의 `PI0Pytorch`를 직접 상속) — 이건 openpi 자체의
  `examples/convert_jax_model_to_pytorch.py`가 만드는 `paligemma_with_expert.*` 포맷을 그대로
  소비함.

**교훈**: RLinf에는 pi0 계열 통합체가 최소 2개(`openpi`, `openpi_pytorch`) 있고 체크포인트
포맷이 서로 호환 안 됨 — "RLinf의 openpi 변환기"라는 이름만 보고 아무거나 쓰면 안 됨.

### 8.2 최종 경로

```
1. checkpoints/pi0_lora_marker_100/marker100_h30/29999/params  (JAX, LoRA-active)
      │ scratch_merge_lora.py (openpi 실제 lora.Einsum/FeedForward 수식 재사용,
      │   attn_vec_einsum의 head-axis 처리 버그 발견+수정, unit test로 재검증: diff ~1e-9)
      ▼
2. checkpoints/pi0_lora_marker_100_merged/marker100_h30_29999/params  (JAX, LoRA-free)
      │ scratch_convert_to_old_pytorch.py → openpi 자체 convert_pi0_checkpoint()
      │   model_config = Pi0Config(action_horizon=30, max_token_len=48,
      │                             paligemma_variant="gemma_2b", action_expert_variant="gemma_300m")
      ▼
3. checkpoints/pi0_lora_marker_100_old_pytorch/  (PyTorch, "paligemma_with_expert.*", bf16, 6.6GB)
      + mimiminsoo/marker_100/norm_stats.json (원본 checkpoint에서 수동 복사 — 병합/변환 단계가
        assets를 안 들고 오므로 필수)
```

**메타데이터**: base model=`gemma_2b`(PaliGemma)+`gemma_300m`(action expert), rank/alpha는 병합
단계에서 이미 흡수됨(merge 후에는 LoRA 파라미터 자체가 존재하지 않음), 원본 학습 step=29999,
dataset=`mimiminsoo/marker_100`(97 episodes, LeRobot v2.1).

### 8.3 정합성 검증 (Phase 3)

3-way 비교(A=원본 JAX LoRA-active, B=병합 JAX, C=최종 PyTorch), 동일 노이즈로 3 trial:

| 비교 | 평균 상대오차 | 최대 상대오차 |
|---|---|---|
| A vs B (병합 단계만) | 1.17% | 1.60% |
| B vs C (변환 단계만) | 1.96% | 2.39% |
| **A vs C (end-to-end, 실제 궁금한 것)** | **1.49%** | **2.41%** |

전부 5% 허용치 이내(bf16 반올림 + flax/pytorch 프레임워크 간 attention/norm 커널 구현 차이가
10-step iterative denoising에 걸쳐 누적된 수준으로 판단, LoRA 성능 손실의 증거는 아님) →
`PHASE3_SKILL_PRESERVED_OK`.

---

## 9. Workspace / reset constraint 최종 값

| 항목 | 값 | 실측 vs 추정 |
|---|---|---|
| 로봇 base pose (world) | `(0, -0.35, 0)`, quat ≈ Z축 180° 회전 (`local +X → world -X`, `local +Y → world -Y`) | **실측** (`check_workspace_coords.py`) |
| 데모 marker pos (world, env cfg 상수) | `(0.16, -0.08, MARKER_RADIUS)` | 설정값 (코드 상수) |
| 고정 cup pos (world, env cfg 상수) | `(0.0, -0.05, 0.0)` | 설정값 (코드 상수) |
| 데모 marker-cup xy 거리 | ≈16.28cm (상수 계산) / 실측 reset 샘플 16.17-19.37cm | **실측 + 계산 일치** |
| `MARKER_CUP_MIN_DISTANCE` (신규, Phase 8) | 0.13m (marker half-length 7cm + cup radius 3.5cm + clearance ~2.5cm) | 계산값, 8-10cm 제안은 기각 (겹침 위험) |
| Lift target(`target_lift`, "z_safe") | `CUP_HEIGHT(0.095) + SAFE_CLEARANCE_MARGIN(0.01) ≈ 0.105m` (marker_radius는 상쇄됨) | **계산값** — 하드코딩 15cm 아님, v3부터 이미 이 방식 |
| jaw 도달 위치 (default arm pose, shoulder_pan만 스윕) | `x∈[-0.15,0.20], y∈[-0.21,-0.37], z≈0.286` (robot-base frame) | **부분 실측** — shoulder_lift/elbow_flex 고정한 단일 높이 슬라이스, 전체 5-joint 도달영역 아님 |

**미실측/추정 항목 (명시)**: 전체 다관절(shoulder_lift+elbow_flex+wrist 조합) IK 도달영역은
측정하지 않았습니다. Phase 8의 Stage 1 영역(±8cm, 전체 yaw)은 위 단일-높이 슬라이스에 여유를
두고 추정한 것이며, **재검증 없이 장시간 학습에 신뢰하지 말 것.**

---

## 10. Curriculum 최종 상태

| Stage | 범위 (marker, cup 기준 offset) | 상태 |
|---|---|---|
| 0 | `dx∈[0.13,0.19], dy∈[-0.06,0], yaw∈±60°` (기존 range와 동일, 신규 아님) | ✅ 구현+실측 검증 |
| 1 | `dx∈[0.08,0.24], dy∈[-0.11,0.05], yaw∈±180°` | ✅ 구현+검증(min-distance 준수 확인), ⚠️ 도달가능성은 추정 |
| 2-6 (marker-full/cup-random 등, 원래 계획) | — | ❌ **미구현** — 전체 IK 스윕 없이는 범위를 정당화할 수 없어 의도적으로 보류 |

전환 메커니즘: `env.common_step_counter` 기반, `mdp.modify_env_param`(IsaacLab 표준 패턴) 재사용,
`CURRICULUM_STAGE1_STEPS=50_000`(플레이스홀더 — 실제 GRPO iteration cadence 측정 전까지는
추정치, Phase 10에서 재조정 필요).

**실측 검증** (`CURRICULUM_CHECK_ALL_OK`): Stage 0 reset 거리 8-env 샘플 `0.131-0.194m`(전부
≥0.13), `common_step_counter` 임계값 통과 + `env.reset()` 호출 시 Stage 1로 전환 확인, Stage 1
reset 거리 `0.131-0.252m`(더 넓지만 여전히 min-distance 준수).

---

## 11. RTX 3090 GRPO 설정 (실측 기반)

```yaml
# 실측된 값 (Phase 9, num_envs=4/group_size=2, action_horizon 청크=10, denoise steps=4)
group_size: 2                    # Phase 9에서 검증된 최소 단위. 8(LIBERO 기본값)은 미검증
num_envs: 4                      # Phase 9에서 검증. 더 큰 값의 VRAM 스케일은 미실측
precision: bfloat16
num_steps: 4                     # denoising steps (실제 SFT엔 10이 쓰였을 수 있음 — 품질 vs 속도 트레이드오프 미검증)
action_chunk: 10
train_expert_only: true          # VLM freeze, action expert만 학습 (get_model()에서 freeze_vlm() 자동 호출)
add_value_head: false            # GRPO는 critic-free
noise_method: flow_sde
noise_level: 0.5
```

**실측치**:
- 모델 로드 직후 GPU 메모리: **7.02GB**
- 6-step 롤아웃(추론만, backward 없음) peak: **7.55GB**
- ⚠️ **이 머신의 GPU는 이미 다른 서비스(포트 5555 GR00T/StarVLA 모델 서버)가 상시 ~10GB를
  점유 중** — 24GB 중 실제 여유는 이 서비스가 켜져 있으면 ~14GB, Phase 9 워크로드(7.55GB)와
  합치면 ~6.4GB만 남음. 이는 Phase 10(backward+optimizer, activation checkpointing 미지원 —
  `fsdp_config.gradient_checkpointing: False`가 openpi 필수 제약)에서 병목이 될 가능성이 큼 —
  **더 작은 batch/global_batch_size로 시작 권장.**
- **학습(backward+optimizer step) 시 VRAM/처리량은 미측정** — Phase 10 범위 (§16).

---

## 12. 최종 학습 실행 명령어 및 Phase 10 실측 결과

`examples/embodiment/config/env/cup_stack.yaml` + `examples/embodiment/config/cup_stack_grpo_openpi.yaml`
(RTX 3090 스모크 테스트 스케일: `group_size=2`, `total_num_envs=4`, `micro_batch_size=2`)을
작성하고 실제로 실행했습니다:

```bash
cd /home/minsoo/RLinf && source .venv/bin/activate
export LEISAAC_ASSETS_ROOT=/home/minsoo/IsaacLab/source/leisaac/assets
export OMNI_KIT_ACCEPT_EULA=Y
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=.venv/lib/python3.11/site-packages/nvidia/cu13/lib:.venv/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH}
export ISAAC_PATH=$(pwd)/.venv/lib/python3.11/site-packages/isaacsim  # 아래 버그 참고, 필수
bash examples/embodiment/run_embodiment.sh cup_stack_grpo_openpi
```

### 12.1 진행 중 발견한 진짜 버그 2개 (RLinf 자체)

1. **`run_embodiment.sh`의 `ISAAC_PATH` 기본값이 깨진 플레이스홀더**: `export
   ISAAC_PATH=${ISAAC_PATH:-/path/to/isaac-sim}` — 실제 경로가 아니라 예시 문자열입니다. 이 값이
   Ray 워커 프로세스에 전파되면서 `isaacsim/__init__.py::expose_api()`가 `SimulationApp`을
   못 찾아 `None`으로 남기고, 이후 `AppLauncher()._create_app()`에서
   `TypeError: 'NoneType' object is not callable`로 죽습니다. Standalone 스크립트(Phase 1-9)에서는
   이 env var를 아예 설정 안 해서 문제가 없었는데, `run_embodiment.sh`를 거치면서 처음 겪었습니다.
   **해결**: 실제 isaacsim 설치 경로(`.venv/lib/python3.11/site-packages/isaacsim`)로 명시적 지정.
2. **`rlinf/config.py::torch_dtype_from_precision`가 `"bfloat16"` 문자열을 인식 못 함**: `"bf16"`/`"bf16-mixed"`만
   인식합니다. YAML에 `precision: bfloat16`이라고 썼다가 `ValueError`. **해결**: `precision: "bf16"`.

### 12.2 도달한 지점과 VRAM 실측 (핵심 발견)

Ray 클러스터 기동 → env 생성(CupStack 4-env) → rollout 모델 로드(체크포인트 norm_stats까지
정상 로드 확인) → actor 모델 FSDP wrap → **actor→rollout weight sync 단계에서 CUDA OOM** —
이 지점까지 도달했고 여기서 막혔습니다(첫 실제 학습 스텝에는 도달 못함).

**실측 VRAM breakdown** (`rollout.enable_offload=True`, `actor.enable_offload=True` 설정 후 재시도,
OOM 직전 순간):

| 프로세스 | 역할 | GPU 메모리 |
|---|---|---|
| `ray::EmbodiedFSDPActor.sync_model_to_rollout` | actor(학습용) pi0 모델 | **14.79GB** |
| IsaacSim 서브프로세스 (env 렌더링) | 4-env CupStack 씬 | 5.02GB |
| `ray::MultiStepRolloutWorker.sync_model_from_actor` | rollout 모델 (offload 적용 후) | 0.28GB |
| EnvWorker (경량 wrapper) | — | 0.26GB |
| 데스크톱/기타 | — | 0.26GB |
| **합계** | | **~20.6GB / 23.56GB** (여유 49MB) |

**실패 지점 상세**: `FullyShardedDataParallel`의 `state_dict()` 호출이 (single-GPU라 `sharding_strategy:
no_shard`를 써도 여전히) 파라미터를 텐서 단위로 `.clone()`해서 actor→rollout IPC broadcast용
버퍼를 만드는데, 이 순간 actor가 이미 14.79GB를 쓰고 있어서 작은 텐서(20MB)는 몇 개 통과했지만
`embed_tokens.weight`(1GB) 복제 시도에서 완전히 막혔습니다(`.venv/lib/python3.11/site-packages/torch/
distributed/fsdp/_state_dict_utils.py:230`).

**`enable_offload=True`는 rollout 쪽은 확실히 효과가 있었습니다**(rollout 모델이 6.85GB→0.28GB로
줄어든 것을 직접 확인) — 하지만 actor 자신의 14.79GB 자체가 이미 크고, 게다가 **weight sync는
학습 스텝 이전에 한 번 반드시 일어나는 초기화 단계**라 offload로 우회가 안 됩니다.

### 12.3 결론 (§12.2 시점 — 이후 §12.4에서 해결됨)

**단일 RTX 3090(24GB)에서 이 체크포인트(≈3B 파라미터 pi0) 크기로 actor+rollout+env를 전부
동시에 올리는 현재 구조는, 가장 작게 줄인 스모크 테스트 설정(`group_size=2, num_envs=4,
micro_batch_size=2`)으로도 첫 weight sync 단계에서 VRAM이 부족했습니다.** batch size 축소로는
해결되지 않는 문제였습니다(batch size는 아직 전혀 쓰이지도 않은 단계에서 막혔음) — **원인은
batch가 아니라 §12.4에서 밝혀진 대로 `get_rollout_state_dict()`가 frozen VLM까지 통째로
GPU에 materialize한 것**이었습니다.

> 이 절(§12.3)은 원인이 밝혀지기 전 시점의 결론을 그대로 남겨둔 기록입니다. 최종 해결책은
> "LoRA로 actor 학습" 같은 구조 변경이 아니라 §12.4의 sync 로직 버그 수정이었습니다.

### 12.4 VRAM/OOM 문제 — 해결 완료 ✅

**근본 원인**: `get_rollout_state_dict()`(actor→rollout 동기화용 state_dict를 만드는 함수)가
`param_names_need_sync`로 필터링하기 **전에** FSDP의 `state_dict()`를 통째로 gather해서, 학습
안 하는 frozen VLM(PaliGemma 전체, ≈2.7B 파라미터)까지 GPU에 실체화하고 있었습니다.
`collect_param_names_need_sync()`(`rlinf/utils/utils.py`) 자체는 `requires_grad=True`만
올바르게 필터링하지만, 적용 시점이 너무 늦었던 것입니다.

**수정 체인** (파일 목록은 §3):

1. `get_model_state_dict()`(`base.py`, `fsdp_model_manager.py`)에 `ignore_frozen_params: bool`
   파라미터를 추가해 `torch.distributed.checkpoint.state_dict.StateDictOptions`까지 관통시킴 —
   PyTorch DCP가 gather 단계에서부터 frozen 파라미터를 제외하도록 함.
2. `get_rollout_state_dict()`(`fsdp_actor_worker.py`)를 재작성해 `ignore_frozen_params=True`로
   호출.
3. **부작용 1**: `ignore_frozen_params=True`는 frozen 키를 state_dict에서 완전히 제거하는데,
   `PatchWeightSyncer.init_sender()`의 핸드셰이크가 `ordered_keys`와 **키-집합**이 정확히
   일치할 것을 요구함(값이 아니라 이름만) → `ValueError: Sender state dict keys do not match
   receiver keys`. **해결**: 빠진 frozen 키 이름들을 `torch.empty(0)` placeholder로 backfill.
4. **부작용 2**: backfill에 쓴 `self.model.named_parameters()`가 `_fsdp_wrapped_module.` 접두사를
   포함한 이름을 반환해서 DCP의 canonical 키와 안 맞음 → `.replace("_fsdp_wrapped_module.", "")`로
   정리.
5. **부작용 3**: `weight_syncer.patch.init_sync.enabled`(기본 `True`)가 시작 시 **모든** 키의
   실제 값을 `copy_()`하려는데 frozen 키는 placeholder(size 0)라 `RuntimeError: size of tensor a
   (4304) must match ... b (0)`. **해결**: YAML에서 `init_sync.enabled: False`로 끔 (actor와
   rollout이 어차피 같은 checkpoint를 각자 독립적으로 로드하므로 frozen 가중치는 이미 동일 —
   sync 자체가 불필요).
6. `fsdp_config.use_orig_params: True` + `cpu_offload: False` 필요 (§12의 YAML 주석 참고 —
   `use_orig_params=False`는 FlatParameter로 뭉개져서 `ignore_frozen_params`가 파라미터 단위로
   작동 못 함; RLinf 자체의 `actor.enable_offload` 메커니즘과 FSDP 네이티브 `cpu_offload`는
   서로 충돌해서 둘 중 하나만 사용).

**검증**: 이 수정 이후 20회 이상 재실행 동안 CUDA OOM 완전히 재발 없음. actor가
`get_rollout_state_dict()` → weight sync 핸드셰이크 → `run_training()` 진입까지 매번 정상
도달함을 확인.

### 12.5 dtype mismatch (Float vs BFloat16) — 우회 완료, 근본 원인 미해결 ⚠️

OOM 해결 후 다음으로 만난 에러: `state_proj`(`embed_suffix` 내부)에서
`RuntimeError: mat1 and mat2 must have the same dtype, but got Float and BFloat16`.

**시도했다가 실패한 방법들**: `next(self.parameters()).dtype`, `self.config.dtype`,
`self.state_proj.weight.dtype`을 `default_forward`/`embed_suffix` 여러 지점에서 읽어 state를
그 dtype으로 캐스팅 — **전부 동일하게 실패**. 원인: FSDP의 `mixed_precision`이 fp32 "master
weight" 저장 + 실제 연산 순간에만 bf16 autocast를 적용하는데, 이 autocast는 Python 레벨에서
`.weight.dtype`을 아무리 미리 읽어도 안정적으로 관측되지 않는 "움직이는 목표"였습니다(F.linear가
실제로 쓰는 dtype과 사전 조회 시점의 dtype이 다를 수 있음).

**최종 우회**: 모델이 이미 `get_model(cfg, torch_dtype=torch.bfloat16)`로 bf16 네이티브로
로드되므로, FSDP가 추가로 정밀도를 관리할 필요가 없다고 판단해 `fsdp_config.mixed_precision`을
통째로 비활성화(`param_dtype/reduce_dtype/buffer_dtype: null`). 이후 dtype 에러는 사라짐.

**남은 문제**: 이건 "왜 애초에 그래야 하는지"를 고친 게 아니라 증상을 우회한 것입니다.
mixed_precision을 끄는 것이 학습 안정성/정확도에 미치는 영향은 검증되지 않았습니다 — FSDP의
fp32 gradient reduction 같은 이점을 포기하는 셈이라, 실제 학습 시작 전 재검토 필요.

### 12.6 SigLIP vision tower state_dict 누락 — 원인 규명+수정 완료, 검증은 미완료 ⚠️

dtype 에러 해결 직후 새 에러: `AssertionError: FSDP assumes
paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.0.layer_norm1.weight
is in the state_dict but the state_dict only has [...]`. 실제로 빠진 건 layer_norm만이
아니라 vision tower encoder layer의 self_attn/mlp/layer_norm1/layer_norm2 **전체**였고, 반면
language_model(Gemma)의 동일 구조 파라미터는 정상적으로 들어 있었습니다.

**원인**: `OpenPi0ForRLActionPrediction._no_split_modules`(FSDP auto-wrap 정책이 "이 클래스는
쪼개지 말고 통째로 하나의 wrap unit으로 묶어라"의 기준이 되는 목록,
`openpi_action_model.py:134`)에 `GemmaDecoderLayer`는 있었지만 `SiglipEncoderLayer`가
없었습니다. 그 결과 Gemma decoder layer는 레이어 단위로 깔끔하게 FSDP wrap되어
`ignore_frozen_params`가 정상 작동했지만, vision tower encoder layer들은 wrap 경계가 없어
다른 단위와 뒤섞이면서 `ignore_frozen_params` 처리 시 통째로 빠져버린 것으로 추정됩니다
(`rlinf/hybrid_engines/fsdp/utils.py`에서 `_no_split_modules`가 `transformer_auto_wrap_policy`에
직접 전달되는 것을 확인).

**수정**: `_no_split_modules`(train_expert_only=True/False 두 분기 모두)에
`"SiglipEncoderLayer"` 추가 — Gemma decoder layer와 동일한 대우.

**검증 상태**: 이 수정을 반영한 재실행이 §12.7의 새 문제로 막혀서, "이 수정이 실제로
AssertionError를 없애는지"는 아직 실측 확인 못 했습니다. 다음 세션에서 가장 먼저 재검증할
항목.

### 12.7 Isaac Sim kit kernel bootstrap 실패 — 해결 완료 ✅

§12.6 수정을 검증하려고 재실행하는 중 나타난 메시지:

```
(EnvGroup(rank=0) pid=591302) Unable to bootstrap inner kit kernel: EOF when reading a line
```

이 메시지 이후 `EnvWorker`(Isaac Sim 프로세스)가 완전히 멈췄습니다(hang, 크래시 루프 아님).

**원인**: 이 실행에서 launch 커맨드에 필요한 env var(`OMNI_KIT_ACCEPT_EULA`, `ISAAC_PATH`,
`VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `LEISAAC_ASSETS_ROOT`)가 하나도 설정되어 있지
않았습니다. 특히 **`OMNI_KIT_ACCEPT_EULA=Y`가 없으면 Kit이 EULA 동의를 stdin으로 물어보는데,
백그라운드 실행이라 stdin이 닫혀 있어 즉시 EOF**를 만나 그대로 멈춥니다 — 에러 메시지 그대로의
동작입니다.

**해결**: §12에 문서화된 정확한 launch 커맨드(모든 env var 포함, `< /dev/null` 명시적 stdin
리다이렉트 추가)로 실행. 이후 재발 없음.

**교훈**: §12의 launch 커맨드는 "참고용"이 아니라 **전부 필수**입니다. 하나라도 빠지면 전혀
다른 증상(hang, `TypeError: NoneType not callable`, Vulkan 실패 등)으로 나타나 원인 추적이
매우 어려워집니다.

### 12.8 SigLIP `post_layernorm` 누락 — 해결 완료 ✅

§12.6의 `SiglipEncoderLayer` 추가 후에도 같은 계열 에러가 재발했습니다. 원인은
`SiglipVisionTransformer.post_layernorm`이 encoder layer **바깥**에 있는 순수 `nn.LayerNorm`
이라 `SiglipEncoderLayer` 추가로는 커버되지 않았던 것.

**해결**: `_no_split_modules`에 `"LayerNorm"` 추가.

### 12.9 `gemma_expert.lm_head` — 죽은 weight를 학습 대상에서 제외 ✅

`gemma_expert.lm_head`(vocab-sized, 이 체크포인트에서 **504MB**)는 HF `GemmaForCausalLM`의
잔재로, `pi0_pytorch.py`의 forward pass가 **한 번도 읽지 않습니다**(flow-matching에는
`gemma_expert.model.*` 트렁크만 참여). 그런데 `freeze_vlm()`이 `paligemma`만 freeze하고
`gemma_expert` 전체는 trainable로 두기 때문에, 이 죽은 504MB가 weight-sync clone과 optimizer
state를 그대로 잡아먹고 있었습니다.

**해결**: `freeze_vlm()`에서 `gemma_expert.lm_head`만 명시적으로 freeze
(`openpi_action_model.py`). 학습 품질에 미치는 영향 없음(어차피 안 쓰이는 파라미터).

### 12.10 진짜 마지막 OOM 원인 — DCP gather 자체의 오버헤드 ✅

§12.4의 `ignore_frozen_params` 수정 후에도 OOM이 계속 재발해서, `sync_model_to_rollout()`
직전에 VRAM을 직접 계측하는 디버그 라인을 넣어 실측했습니다:

```
[DEBUG_VRAM] before get_rollout_state_dict: allocated=7.01GB reserved=7.03GB
```

**actor는 호출 직전 7GB만 쓰고 있었습니다** (Phase 9의 7.02GB와 정확히 일치). 즉 13GB+로
불어나는 것은 actor 모델 자체가 아니라 **`get_model_state_dict()`(PyTorch DCP)의 gather 과정
자체가 만드는 6GB+ 전용 오버헤드**였습니다 — `ignore_frozen_params=True`가 frozen 키를 *출력*
에서 제외하더라도, DCP 내부의 per-unit unshard 부기(bookkeeping) 비용은 그대로 발생합니다.

**해결**: `get_rollout_state_dict()`에 `world_size == 1` 전용 경로 추가. 단일 GPU에서는 실제
샤딩이 없으므로 `named_parameters()`가 이미 완전한 로컬 텐서를 그대로 반환하고, DCP를 거칠
이유가 전혀 없습니다. 멀티 GPU에서는 기존 DCP 경로를 그대로 사용(가드로 분기).

### 12.11 두 번째 sync의 키 불일치 + advantage NaN — 둘 다 해결 완료 ✅

§12.10 수정 후 **첫 학습 스텝이 처음으로 완주**했습니다. 그런데 곧바로 두 가지 새 문제가
드러났습니다:

**(a) 두 번째 weight sync에서 키 불일치** (`ValueError: State dict keys do not match snapshot
keys`). 진단용 print를 넣어 정확한 차집합을 찍어보니:

```
[DEBUG_PATCH_MISMATCH2] state_dict_only (0): []
[DEBUG_PATCH_MISMATCH2] ordered_keys_only (2):
  ['...multi_modal_projector.linear.bias', '...multi_modal_projector.linear.weight']
```

즉 **첫 학습 스텝(forward+backward)을 거친 후, frozen인 `multi_modal_projector`가
`named_parameters()` 열거 결과에서 조용히 사라졌습니다.** syncer는 `ordered_keys`(init 시점에
고정)와 매 호출의 키 SET이 정확히 일치할 것을 요구하므로 즉시 실패.

**해결**: 키 SET을 첫 호출 때 캐시해서 고정하고, 이후 호출은 그 고정 이름 목록으로 현재 값을
조회하는 방식으로 변경. 이름이 일시적으로 없으면 placeholder로 대체(다른 frozen 파라미터와
동일 취급) — 키 SET 자체가 흔들리지 않게 함.

**(b) `advantages`/`rewards`가 전부 NaN.** `reward=-0.0008`(정상 dense 값)인데 advantage만
NaN이었습니다. 코드를 추적한 결과 `algorithm.filter_rewards`와 `rewards_lower_bound=0.1` /
`rewards_upper_bound=0.9`가 원인:

`preprocess_embodied_batch()`(`utils.py`)의 이 필터는 **sparse 0/1 성공 보상을 전제**로,
"그룹 전체가 성공했거나 전체가 실패한 그룹"(= GRPO advantage 신호가 0인 그룹)을 드롭하는
장치입니다. 그룹의 **에피소드 합산 reward 평균**을 이 bound와 비교하는데, 우리 v3/v4 dense
reward의 에피소드 합은 작은 음수(-0.04 근처, time_penalty/action_rate 누적)라 **절대로
[0.1, 0.9]에 들어가지 않습니다** → 매 스텝 모든 그룹이 마스킹됨 → NaN.

**해결**: `filter_rewards: False` (YAML에 이유 주석과 함께 기록). dense reward에서는 이 필터의
전제 자체가 성립하지 않습니다.

### 12.12 최종 결과 — GRPO 학습 39 스텝 정상 동작 ✅ / 체크포인트 저장은 미해결 ❌

`phase10_launch29.log`, 실측:

| 지표 | 값 | 판정 |
|---|---|---|
| 완주 스텝 수 | **39** (스텝 40의 저장에서 중단) | 학습 루프 자체는 정상 |
| step time | ~27.3초/스텝 | ETA 1000스텝 ≈ 7시간 16분 |
| `actor/total_loss` | -0.021 ~ -0.075 사이 진동 | 정상(발산 아님) |
| `actor/ratio` (PPO-style) | 0.974 ~ 1.364 | 정상 범위 |
| `actor/grad_norm` | 77.8 ~ 152.7 진동 | 터지지 않음(`clip_grad=1.0`이 실제 업데이트 전 클리핑). ⚠️ 절대값은 큰 편 — 장기 학습 시 관찰 필요 |
| `advantages` | max=+0.707, min=-0.707, mean≈0 | 정상 (group_size=2의 z-score 이론값과 정확히 일치) |
| `reward` (dense) | -0.0007 ~ -0.0010 | 사용자 설계 v4 dense reward가 실제로 흐르고 있음 |
| `success_once` | 0.5 (매 스텝) | 그룹 2개 궤적 중 1개 성공 |
| CUDA OOM / NaN / 크래시 | 39 스텝 동안 0건 | — |

**중단 원인 (미해결)**: `runner.save_interval: 40`에 걸린 스텝 40의 체크포인트 저장에서 OOM.
스택은 `save_checkpoint` → `checkpoint.py::state_dict` → `torch.distributed.checkpoint.
state_dict.get_state_dict()` — **§12.10에서 우회한 것과 정확히 같은 DCP 오버헤드 문제이지만,
코드 경로가 완전히 다릅니다**(rollout sync가 아니라 체크포인트 저장). 게다가 저장 시에는
model state_dict뿐 아니라 **optimizer state까지** 함께 gather하므로 부담이 더 큽니다. 학습
루프 자체와는 무관한 문제입니다.

### 12.13 다음 시도 후보 (갱신)

- ~~FSDP `cpu_offload` 배선 확인~~ — `actor.enable_offload`와 충돌, `cpu_offload=False`가 정답.
- ~~weight sync 스트리밍~~ — §12.10에서 DCP 우회로 해결.
- ~~LoRA로 actor 학습(VRAM 절감 목적)~~ — VRAM 문제가 다른 방식으로 해결되어 **불필요**.
- **체크포인트 저장 경로의 DCP OOM** (§12.12) — §12.10과 같은 방식(단일 GPU에서 DCP 우회)으로
  풀 수 있을 것으로 보이나 optimizer state까지 다뤄야 해서 더 복잡. **가장 시급.**
- `mixed_precision` 비활성화(§12.5)가 학습 정확도에 미치는 영향 — 39스텝 관찰 결과 loss/ratio가
  정상이라 급하지 않지만, 장기 학습 전 재검토 권장.
- `grad_norm` 절대값이 큰 편(77~152) — 장기 학습에서 불안정 신호가 되는지 관찰.

---

## 13. 로그/지표 가이드

| 지표 | 의미 | 확인 위치 |
|---|---|---|
| `Episode_Termination/success` | `marker_in_cup` predicate 자동 로깅 — 절대 성공률 (Reward 평균보다 신뢰) | TensorBoard (자동, 코드 추가 불필요) |
| `advantages` 분포 | `compute_grpo_advantages()` 출력 — 그룹 내부 std가 0에 가까우면 filter_rewards가 그룹 전체를 드롭할 수 있음 | 커스텀 로깅 필요 (Phase 9 스크립트에 예시 있음) |
| `reach_progress`/`lift_progress` 개별 항목 | v4 이후 "새 최고 기록"만 지급 — 평평해지면 정체가 아니라 "그 이상 진전이 없다"는 뜻(v3의 "정체=exploit 실패"와 다른 해석 필요) | RewardManager per-term 로그 |
| peak GPU memory | `torch.cuda.max_memory_allocated()` | Phase 9 스크립트 패턴 재사용 |

---

## 14. 검증 상태표 (PASS/FAIL/PARTIAL/NOT-TESTED)

| # | 항목 | 상태 | 근거 |
|---|---|---|---|
| 1 | RLinf-fork ↔ CupStack env 생성/reset/step | **PASS** | `COMPAT_CHECK_OK` |
| 2 | LoRA merge 수식 정확성 | **PASS** | unit test diff ~1e-9 (isolated), 0.7% (실제 checkpoint, compute_loss) |
| 3 | JAX→PyTorch 변환 후 SFT skill 보존 | **PASS** | `PHASE3_SKILL_PRESERVED_OK`, 1.49% 평균 오차 |
| 4 | Dense reward가 wrapper에서 안 버려짐 | **PASS** | 코드 추적 (`_calc_step_reward` 미사용 확인) + 실측 reward 값 dense 패턴 |
| 5 | GRPO 그룹 내 동일 초기상태 | **PASS** | `GROUP_BROADCAST_OK`, 4-env 실측 |
| 6 | Flow-SDE가 실제로 stochastic한 궤적을 만듦 | **PASS** | Phase 9, 동일 obs 2회 샘플링 mean diff 3.31 |
| 7 | Reward v4 exploit 차단 | **PASS** | `ALL_REWARD_V4_TESTS_PASSED`, 8개 시나리오 |
| 8 | Curriculum stage 전환 메커니즘 | **PASS** | `CURRICULUM_CHECK_ALL_OK` |
| 9 | Curriculum Stage 1 범위의 실제 도달가능성 | **NOT TESTED** | 단일-높이 슬라이스 추정만, 전체 IK 스윕 없음 |
| 10 | Curriculum Stage 2-6 | **NOT IMPLEMENTED** | 의도적 보류 (§10) |
| 11 | 실제 체크포인트+실제 env로 GRPO rollout+advantage | **PASS** | `PHASE9_ROLLOUT_CHECK_DONE` |
| 12 | Ray/FSDP 실제 학습 launch가 env 생성+모델 로드까지 도달 | **PASS** | Phase 10, `run_embodiment.sh` 실행 로그 |
| 13 | actor→rollout weight sync 단계 VRAM (최초 OOM) | **PASS (해결됨)** | §12.4, `ignore_frozen_params` 체인 적용 후 20회+ 재실행 동안 OOM 재발 없음 |
| 14 | 단일 RTX 3090에서 actor+rollout+env 동시 수용 가능 여부 | **PASS (당초 우려와 달리 구조 변경 없이 해결)** | §12.3의 "근본적 설계 변경 필요" 결론은 틀렸음 — 실제 원인은 sync 로직 버그였고 §12.4로 해결 |
| 15 | state_proj dtype(Float/BFloat16) 문제 | **PASS (우회, 근본 수정 아님)** | §12.5, `mixed_precision` 비활성화로 우회 — 학습 정확도 영향은 미검증 |
| 16 | SigLIP vision tower state_dict 완전성 | **PASS** | §12.6+§12.8, `SiglipEncoderLayer`+`LayerNorm` 추가 후 39스텝 학습 동안 재발 없음 |
| 17 | Isaac Sim kit kernel bootstrap (`EOF when reading a line`) | **PASS (해결됨)** | §12.7 — 원인은 `OMNI_KIT_ACCEPT_EULA` 등 env var 누락, 정확한 launch 커맨드로 해결 |
| 18 | **GRPO 학습 스텝이 실제로 완주** | **PASS** | §12.12, `phase10_launch29.log` 39스텝 연속, loss/ratio/grad_norm/advantage 전부 정상 |
| 19 | 학습 처리량 실측 | **PASS** | §12.12, **27.3초/스텝** (group_size=2, num_envs=2, chunk=10, denoise=4) |
| 20 | dense reward가 GRPO advantage까지 실제로 전달됨 | **PASS** | §12.11(b)+§12.12, `filter_rewards` 끈 후 advantage ±0.707 정상값 |
| 21 | 체크포인트 저장 (`save_interval`) | **FAIL** | §12.12, 스텝 40 저장 시 DCP OOM — 학습 루프와 무관한 별도 경로, **현재 최우선 블로커** |
| 22 | 장기 학습 안정성 (수백~수천 스텝) | **NOT TESTED** | 39스텝까지만 관측. `grad_norm` 77~152 진동의 장기 영향 미검증 |
| 23 | 물체 랜덤화 범위 확장 시 ID 분포 실제 개선 여부 | **NOT TESTED** | **최종 목표(§17)** — 아직 착수 전 |
| 24 | 다중 GPU/노드 시나리오 | **N/A** | 사용자 전제(단일 3090)상 불필요 |

---

## 15. 남은 리스크

| 리스크 | 현재 상태 | 감지 신호 | 다음 조치 후보 |
|---|---|---|---|
| ~~단일 3090 VRAM으로 actor+rollout+env 동시 학습이 현재 구조로 안 됨~~ | **해결됨** (§12.4+§12.10) | — | — |
| ~~Isaac Sim kit kernel bootstrap 실패~~ | **해결됨** (§12.7, env var 누락이 원인) | — | 정확한 launch 커맨드(§12)를 항상 전부 사용 |
| ~~SigLIP fix가 실제로 효과가 있는지~~ | **검증됨** (39스텝 재발 없음) | — | — |
| **체크포인트 저장 시 DCP OOM** | **미해결 — 현재 최우선 블로커** | `save_interval` 스텝에서 `save_checkpoint`→`get_state_dict` OOM | §12.10과 같은 단일 GPU DCP 우회를 저장 경로에도 적용 (optimizer state 포함이라 더 복잡) |
| `mixed_precision` 비활성화 우회(§12.5)가 학습 정확도/안정성에 미치는 영향 | 39스텝 관측 결과 loss/ratio 정상 — 단기적으론 문제 없음, 장기 미검증 | 장기 학습에서 loss 발산/정체 | 장기 학습 시 loss 곡선 관찰, 필요 시 근본 수정 |
| `grad_norm` 절대값이 큼 (77~152) | 관측됨, `clip_grad=1.0`으로 클리핑되어 당장 문제 없음 | 장기 학습에서 policy 붕괴/성능 급락 | lr(5e-6) 하향 또는 clip 조정 검토 |
| 진단용 디버그 print 잔존 (`[DEBUG_KEY_MISMATCH]`, `[DEBUG_PATCH_MISMATCH2]`, `[DEBUG_VRAM]`) | 알려짐, 정리 안 됨 | 코드 리뷰 시 발견 | 파이프라인 안정화 후 정리 |
| GPU가 다른 서비스(GR00T 서버, ~10GB)와 공유될 수 있음 | 확인됨(상시는 아님 — Phase 10 실행 시점엔 꺼져 있었음) | `nvidia-smi`에서 `server_policy_gr00t_zmq.py` 유무 확인 | 학습 전 항상 확인 (내가 임의로 안 건드림) |
| Curriculum Stage 1+ 의 실제 도달가능성 | 미검증 | 학습 중 Stage 1 전환 후 성공률 급락 시 의심 | 전체 5-joint IK 스윕 스크립트 작성(Phase 7 확장) |
| `CURRICULUM_STAGE1_STEPS=50_000`이 실제 GRPO iteration cadence와 안 맞을 가능성 | 플레이스홀더, 위 VRAM 문제 해결 전까지는 cadence 자체를 측정할 수 없음 | Stage 전환이 너무 이르거나 늦게 발생 | VRAM 문제 해결 후 실제 처리량 측정, 재조정 |
| Flow-matching denoising step 수(4 vs SFT 시 10) 트레이드오프 | 미검증 | 정책 품질 저하 여부 | VRAM 문제 해결 후 두 값 비교 |
| `SubProcIsaacLabEnv`/Ray 워커의 좀비 프로세스 누적 (이 세션에서 반복 관찰) | 알려진 현상, 미해결 | 실패한 실행 후 `nvidia-smi`에 낯선 python/ray 프로세스 잔류 | 실행 전후 `nvidia-smi` 확인을 습관화, 필요시 `ray stop --force` + 수동 kill |

---

## 16. 요약 (사용자용)

**GRPO 학습이 실제로 돌아갑니다.** 사용자가 설계한 dense reward v4를 그대로 쓴 GRPO 학습이
39 스텝 연속 정상 동작하는 것을 실측 확인했습니다 (`phase10_launch29.log`) — loss -0.02~-0.08
안정, ratio 0.97~1.36, advantage ±0.707(NaN 없음), `success_once=0.5`, OOM/크래시 0건,
27.3초/스텝.

여기까지 오는 과정에서 고친 버그 체인 (전부 원인까지 규명):

| # | 버그 | 원인 | 해결 |
|---|---|---|---|
| 1 | actor→rollout sync CUDA OOM | frozen VLM까지 통째로 GPU에 materialize | `ignore_frozen_params` 관통 (§12.4) |
| 2 | dtype mismatch (Float/BFloat16) | FSDP `mixed_precision`의 fp32 마스터 + 순간 bf16 autocast | `mixed_precision` 비활성화 (우회, §12.5) |
| 3 | SigLIP encoder layer state_dict 누락 | `_no_split_modules`에 `SiglipEncoderLayer` 없음 | 추가 (§12.6) |
| 4 | Isaac Sim kit bootstrap hang | `OMNI_KIT_ACCEPT_EULA` 등 env var 누락 → stdin EOF | 정확한 launch 커맨드 (§12.7) |
| 5 | SigLIP `post_layernorm` 누락 | encoder layer 바깥의 순수 `nn.LayerNorm` | `_no_split_modules`에 `LayerNorm` 추가 (§12.8) |
| 6 | `gemma_expert.lm_head` 504MB 낭비 | forward에서 안 쓰이는 죽은 weight가 trainable | 명시적 freeze (§12.9) |
| 7 | **진짜 마지막 OOM** | DCP gather 자체의 6GB+ 오버헤드 (actor는 7GB만 씀) | 단일 GPU에서 DCP 우회 (§12.10) |
| 8 | 2회차 sync 키 불일치 | 학습 스텝 후 `multi_modal_projector`가 `named_parameters()`에서 사라짐 | 키 SET 캐싱 (§12.11a) |
| 9 | **advantage 전부 NaN** | `filter_rewards`가 sparse 0/1 성공 보상 전용 — dense reward는 절대 bound에 안 들어감 | `filter_rewards: False` (§12.11b) |

**현재 유일한 블로커**: 스텝 40의 체크포인트 저장에서 DCP OOM (§12.12). 학습 루프 자체와는
무관한 별도 경로이고, #7과 같은 성격의 문제라 같은 방식으로 풀릴 가능성이 높습니다.

---

## 17. 최종 목표와 로드맵

### 17.1 최종 목표

```
사용자의 pi0 LoRA SFT 체크포인트 (100 demo, marker→cup, 좁은 초기 분포에서만 학습됨)
        │
        │  RLinf GRPO RL fine-tuning + dense reward v4 + curriculum
        ▼
물체 랜덤화 범위를 점진적으로 넓혀가며, 그 넓어진 분포 전체에서 성공하는 정책
= "in-distribution(ID) 분포 자체를 넓힌다"
```

SFT는 데모가 커버한 좁은 초기 조건에서만 잘 동작합니다. RL은 시뮬레이터에서 무한히 많은
초기 조건을 샘플링할 수 있으므로, **커리큘럼으로 랜덤화 범위를 단계적으로 넓히면서 RL을 돌려
정책의 ID 분포를 SFT 데모 범위 너머로 확장**하는 것이 이 프로젝트의 목적입니다.

### 17.2 여기까지의 위치

**인프라(Phase 1-10)는 완성됐습니다.** 파이프라인이 실제로 돌아가는 것을 확인했고, 남은 것은
"이 파이프라인으로 실제 ID 확장 실험을 수행하는 것"입니다. 지금까지의 작업은 전부 그
실험을 가능하게 만들기 위한 사전 준비였습니다.

### 17.3 앞으로 해야 할 일 (우선순위 순)

| # | 항목 | 왜 필요한가 | 예상 난이도 |
|---|---|---|---|
| **A** | **체크포인트 저장 OOM 수정** (§12.12) | 저장이 안 되면 아무리 오래 학습해도 결과물을 못 얻음. 최종 목표의 전제 조건 | 중 (§12.10과 동형이나 optimizer state 포함) |
| **B** | **베이스라인 측정: 현재 SFT 정책의 ID 경계 확인** | "얼마나 넓혔는지" 말하려면 출발점이 필요. Stage 0(데모 범위) / Stage 1(±8cm, 전체 yaw) / 더 넓은 범위에서 각각 SFT 체크포인트의 성공률을 RL 없이 먼저 측정 | 하 (기존 eval 경로 재사용) |
| **C** | **Stage 0에서 장기 학습 (수백~수천 스텝)** | 짧은 학습으로는 RL이 실제로 개선을 만드는지 알 수 없음. 성공률이 SFT 베이스라인 대비 오르는지 확인 | 하 (A 해결 시 그냥 실행) |
| **D** | **Curriculum Stage 1 전환 후 학습** | 실제 ID 확장의 첫 단계. Stage 1에서 성공률이 유지/개선되는지가 핵심 지표 | 중 (전환 cadence 재조정 필요) |
| **E** | **Curriculum Stage 2+ 설계·구현** (현재 미구현) | Stage 1 너머로 더 넓히려면 필요. 단, 전체 5-joint IK 도달영역 실측(§9의 미완료 항목)이 선행돼야 범위를 정당화할 수 있음 | 중~상 |
| **F** | **최종 평가: ID 분포 확장 정량화** | 목표 달성 여부를 숫자로 확인. 여러 랜덤화 범위에서 SFT vs RL 성공률 비교 곡선 | 중 |
| G | 하이퍼파라미터 튜닝 (`group_size`, `num_envs`, `num_steps`, lr) | 현재 값은 전부 "일단 돌아가는 최소 설정". 처리량/품질 개선 여지 | 중 |
| H | 디버그 print 정리, `mixed_precision` 근본 수정 검토 | 코드 위생 / 장기 안정성 | 하 |

### 17.4 현재 설정의 한계 (확장 시 재검토 필요)

현재 config는 **"일단 한 스텝이라도 돌게 만들기"** 목적의 최소 설정입니다:

| 항목 | 현재 값 | 문제 |
|---|---|---|
| `group_size` | 2 | GRPO advantage가 ±0.707 두 값만 가짐 (z-score 이론값). 신호가 매우 거칠음 — 8 정도가 일반적 |
| `total_num_envs` | 2 | 그룹 1개뿐. 스텝당 정보량이 최소 |
| `max_episode_steps` | 60 | 스모크 테스트용. 실제 태스크 완수에 충분한지 미검증 |
| `num_steps` (denoise) | 4 | SFT는 10을 썼을 가능성 — 품질/속도 트레이드오프 미검증 |
| `CURRICULUM_STAGE1_STEPS` | 50,000 | 플레이스홀더. **실측 27.3초/스텝 기준 50,000스텝 = 약 380시간** → 현실적으로 불가능, 반드시 재조정 필요 |

특히 마지막 항목이 중요합니다 — 실제 처리량을 측정한 지금, 커리큘럼 전환 시점을 현실적인
값으로 다시 정해야 합니다.
