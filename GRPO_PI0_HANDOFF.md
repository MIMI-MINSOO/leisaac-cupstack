# CupStack GRPO + pi0_base RL 핸드오프

목표: 100/150 episode로 LoRA-SFT한 pi0 대신, **pi0_base**를 CupStack(marker-in-cup) 태스크에
GRPO로 직접 RL 파인튜닝. 교수님 지도: 처음부터 성공/실패 sparse reward가 아니라
reach → grasp → lift → place로 이어지는 **단계적(staged/hierarchical) dense reward**로 설계해야
탐색 신호가 생긴다는 조언에 따라, IsaacLab 공식 Franka Lift cube 태스크의 reward 구조를
CupStack에 이식하는 방향으로 진행 중.

## 전체 파이프라인 (5단계)

```
Phase 0   IsaacLab 자체 skrl PPO로 reward shaping을 π0 없이 값싸게 검증 (state-only, MLP)  ← 지금 여기
Phase 1   RLinf ↔ CupStack 태스크 연동 (이미지 obs, pi0_base 로드)
Phase 2   GRPO 알고리즘 설정으로 전환 (group_size, filter_rewards 등)
Phase 3   Domain randomization을 좁은 범위 → 커리큘럼으로 단계적 확장
Phase 4   논문용 본 실험 / ablation (SFT-only vs pi0_base+sparse vs pi0_base+staged 등 비교)
```

레퍼런스: [RLinf/RLinf](https://github.com/RLinf/RLinf) (`/home/minsoo/RLinf`에 클론됨) — IsaacLab +
π0.5 + **PPO** 조합의 Franka stack-cube 예제가 있음. GRPO+IsaacLab 조합 예제는 레포에 없어서
직접 만들어야 함. RLinf는 공식 IsaacLab이 아니라 자체 포크(`github.com/RLinf/IsaacLab`)를
설치하므로, 로컬 v2.3.2 기반 leisaac과의 호환성은 Phase 1에서 실제로 확인해야 하는 리스크.

## 성공 기준 (레이어별)

1. **태스크 성공(ground truth)**: `cup_stack/mdp/terminations.py`의 `marker_in_cup` predicate.
   `MARKER_IN_CUP_SUCCESS_PARAMS`(env cfg 모듈 상수)로 관리: `xy_threshold=0.035`,
   `z_range=(0.03, 0.09)`, `max_tilt_deg=45.0`, `require_rest_pose=False`.
2. **Reward 신호**: `CupStackRewardsCfg.task_success` — 위 predicate 그대로 재사용, weight을
   `1/(sim.dt×decimation)`로 스케일해서 성공 스텝 기여가 정확히 1.0.
3. **자동 로깅되는 성공률**: `Episode_Termination/success` (IsaacLab `TerminationManager`가 코드
   추가 없이 자동 로깅) — `Episode_Reward/task_success`(보상 평균, 절대 수치로 성공률 오독하기
   쉬움)보다 이게 실제 성공률에 더 가까운 지표. **아직 이 패널을 실제로 확인한 적 없음** — 다음
   리뷰에서 우선 확인.
4. **진행 중 진단 기준(최종 성공 아님)**: `reaching_marker → grasping_marker → lifting_marker →
   marker_cup_tracking(+fine) → task_success` reward 순서로 어디서 막히는지 보는 용도.
5. **환경 유효성 전제조건(physics gate)**: 마커가 정상적으로 밀리는가/폭발적으로 안 튀는가 등 —
   이게 깨지면 위 지표들이 다 무의미해짐(오늘 두 번 실제로 이 이유로 재작업함).

## 지금까지 완료된 것

### 1. 이론 / 레퍼런스 조사 + Reward 설계
- GRPO advantage 계산(그룹 내 z-score) 이해, RLinf 레포 클론 후 코드 리딩
- 방법 A(LoRA-SFT + sparse) vs 방법 B(pi0_base + dense staged) 비교 후 **방법 B로 결정**
- IsaacLab 공식 Lift cube의 reach→lift→goal-tracking(gated) 패턴을 CupStack에 이식

**핵심 파일** (`source/leisaac/source/leisaac/leisaac/tasks/cup_stack/`):
- `mdp/rewards.py` — `marker_ee_distance`, `marker_is_lifted`, `marker_cup_distance`
- `mdp/observations.py` — `marker_grasped`(기존) + `marker_pos_b`/`marker_quat_b`/`cup_pos_b`(신규,
  §4 참고, robot base frame 기준, `subtract_frame_transforms` 사용 — Lift cube의
  `object_position_in_robot_root_frame`과 동일 패턴)
- `cup_stack_env_cfg.py` — `MARKER_IN_CUP_SUCCESS_PARAMS`(termination/reward 공유 상수),
  `CupStackRewardsCfg`(8 term: reach 1.0 / grasp 4.0 / lift 8.0 / cup-track 8.0+4.0 /
  success 1/dt / action_rate,joint_vel 각 -1e-4), `CupStackRewardedEnvCfg`(action space
  `so101leader` 고정 + **arm actuator velocity_limit_sim override**, §3 참고),
  `CupStackStateSceneCfg`(카메라 제거, §2), `CupStackStateObservationsCfg`(53D, §4)
- `__init__.py` — gym 등록: `LeIsaac-SO101-CupStack-Rewarded-v0`(이미지, RLinf용),
  `LeIsaac-SO101-CupStack-Rewarded-State-v0`(state, Phase 0 skrl용)
- `agents/skrl_ppo_cfg.yaml` — Franka Lift cube의 skrl PPO 설정 기반

### 2. Phase 0 실행 환경 디버깅 (전부 해결)
1. `scripts/reinforcement_learning/skrl/train.py`/`play.py`가 `leisaac`을 import 안 함 →
   `source/leisaac/scripts/reinforcement_learning/skrl/{train,play}.py` 신규(upstream과 diff는
   `import leisaac` 한 줄, "PLACEHOLDER: Extension template" 위치)
2. `@configclass`가 mutable default를 `field(default_factory=...)`로 바꿔서 클래스 레벨
   `TerminationsCfg.success` 접근 불가 → `MARKER_IN_CUP_SUCCESS_PARAMS` 모듈 상수로 해결
3. `actions.arm_action`/`gripper_action`이 `MISSING` (teleop 스크립트가 사후에 채워주는 구조) →
   `use_teleop_device("so101leader")` 명시 호출
4. `LEISAAC_ASSETS_ROOT` 필요 (git root auto-detect가 바깥 IsaacLab repo를 잡음)
5. **512 env에서 카메라 렌더링 OOM** → `CupStackStateSceneCfg`(wrist/front를 `None`으로, IsaacLab은
   `None` 필드는 스폰 자체를 스킵함)를 만들어서 state-only 변형은 카메라 자체가 없게 함. 결과:
   **`--enable_cameras` 플래그가 이제 필요 없음** (구버전 문서엔 있었는데 이후 제거됨), 속도도
   3~4배 빨라짐.
6. **skrl 2.1.0 API 불일치** — 설치된 skrl이 1.x 기준으로 작성된 upstream `play.py`와 안 맞음
   (`set_running_mode` 없음, `act()`가 `states` 필수 인자 요구하도록 변경). `set_running_mode` →
   `enable_training_mode`로 땜질하다가, 결국 skrl 2.x 공식 evaluation 진입점
   `runner.run(mode="eval")`로 수동 루프 전체를 교체.

### 3. 물리 버그 두 건 (실제 관찰 → 원인 규명 → 수정)

**A. Marker fling** — GUI에서 마커가 팔에 닿자마자 수십cm~1m 이상 튕겨나가는 현상 관찰.
원인: `_marker_cfg()`에 `max_depenetration_velocity` 미설정 → PhysX 전역 기본값(큼) 사용, 가벼운
물체(20g)+부정확한 자동 collision 근사(스캔 mesh → convexHull fallback) 조합에서 접촉 시
비정상적으로 큰 반발 속도 발생. IsaacLab 공식 Lift cube도 정확히 이 이유로 자기 큐브에
`max_depenetration_velocity=5.0`을 명시해둔 것 확인. 마커는 20g로 더 가볍고 mesh 기반이라 더
보수적인 `2.0`으로 설정 (`solver_position_iteration_count=16`, `max_linear/angular_velocity=1000`도
Lift cube 값 그대로 추가).

**B. Arm actuator velocity 과함** — 물리 fix 후에도 GUI에서 팔이 "배속한 것처럼" 빠르게 움직임.
원인: `SO101_FOLLOWER_CFG`(`leisaac/assets/robots/lerobot.py`, **leisaac 전체가 공유하는 전역
설정**)의 `sts3215-arm` 액추에이터가 `velocity_limit_sim=10 rad/s`(≈95RPM) — STS3215 서보 실제
카탈로그 no-load 속도(52RPM≈5.45rad/s)보다도 빠름. Teleop(사람 속도로 제한됨)에서는 안 드러나지만
RL 정책이 매 스텝 크게 다른 target을 낼 때는 실제로 이 속도까지 팔이 움직여서 마커를 침.
**해결**: 전역 `SO101_FOLLOWER_CFG`는 건드리지 않고 `CupStackRewardedEnvCfg.__post_init__`에서
`.replace()`로 arm만 3.0 rad/s로 낮춘 사본을 `self.scene.robot`에 할당 (gripper는 10 유지, teleop용
`CupStackEnvCfg`와 전역 설정에는 영향 없음 — 런타임에서 격리 확인 완료).

### 4. Observation 설계 결함 발견 및 수정

GUI 관찰: 마커에 접근은 하지만 못 잡거나 살짝 밀면, 그 이후 **마커를 다시 쫓아가지 못하고 그
자리에서 계속 떨림**. 원인: state-only observation(43D)이 순수 로봇 proprioception뿐이고 **마커/컵
위치가 전혀 포함되어 있지 않았음** — policy가 마커가 어디 있는지 관측할 방법이 없어서, 고정된 초기
스폰 위치를 향한 open-loop 궤적을 외웠을 가능성이 높고, 한 번 놓치면 그 사실 자체를 알 방법이 없어
recovery가 불가능. **해결**: `marker_pos_b`(3), `marker_quat_b`(4), `cup_pos_b`(3) observation term
추가, robot base frame 기준(env 간 비교 가능하도록). Observation shape 43D → **53D**. 이미지 기반
`CupStackRewardedEnvCfg`(나중에 pi0/RLinf용)에는 추가 안 함 — 그쪽은 카메라로 마커를 "보는" 게
맞는 설계라 privileged state를 넣지 않음.

### 5. 실험 이력

- **Exp.1** (marker physics fix만 변경, 나머지 baseline과 동일, seed 42, 512 env, 12K steps):
  reach/grasp reward는 끝까지 반복 발생했지만 lift는 사실상 collapse (~9K 부근에서 lift/cup
  tracking/success가 동시에 잠깐 튀는 구간 있었음 — 실제로 어느 정도 진행된 trajectory가 있었을
  가능성). **결론**: marker fling은 실제 버그였지만 학습 실패의 유일한 원인은 아니었음.
- Exp.1 최고 체크포인트(`agent_9600.pt`, 9K 부근) GUI 확인 → **actuator 과속 + observation 결함**
  두 가지 새 문제 발견 (§3-B, §4).
- **"Clean Baseline v2"**: marker physics + actuator velocity + object-state observation 세 가지를
  한 번에 정리 (reward 연구 변수가 아니라 전부 "환경 유효성" 문제라 A/B 안 하고 한 번에 처리하기로
  합의). `seed 42, 512 env, cap 없음`으로 실행, 밤새 실행되어 **2026-08-13 새벽 04:03에 완료**
  (`agent_100000.pt`까지, 목표했던 것보다 훨씬 길게 돎). `best_agent.pt`는 step 80000 시점.
  **아직 결과를 리뷰하지 않은 상태** — 다음 세션의 최우선 작업.

## 다음 스텝

1. **Clean Baseline v2 결과 리뷰** (최우선, 지금 바로 가능):
   - TensorBoard에서 `Episode_Termination/success`(진짜 성공률, 지금까지 한 번도 안 봄)와
     `reaching_marker`/`grasping_marker`/`lifting_marker`/`marker_cup_tracking(+fine)` 확인
   - `best_agent.pt`(step 80000) GUI 재생 — 확인 포인트: (a) 마커를 놓쳤을 때 이번엔 다시
     쫓아가는가(observation 수정 효과 검증), (b) 팔이 여전히 과격하게 움직이는가(actuator 수정
     효과 검증)
   ```bash
   export LEISAAC_ASSETS_ROOT=/home/minsoo/IsaacLab/source/leisaac/assets
   ./isaaclab.sh -p source/leisaac/scripts/reinforcement_learning/skrl/play.py \
       --task LeIsaac-SO101-CupStack-Rewarded-State-v0 \
       --checkpoint logs/skrl/cupstack_rewarded_state/2026-08-12_18-25-53_ppo_torch/checkpoints/best_agent.pt \
       --num_envs 8
   ```
2. **결과에 따른 분기**:
   - Lift/success가 안정적으로 살아남 → randomization 확대(§4 domain randomization 커리큘럼) 또는
     더 긴 학습으로 확장
   - Grasp까지는 잘 되는데 Lift에서 여전히 막힘 → **dense lift progress** reward 추가 (설계 완료,
     미구현: `marker_lift_progress(env, target_lift, resting_height)` — `dz/target_lift`를
     0~1로 clamp, `resting_height=MARKER_RADIUS`/`target_lift=MARKER_LIFT_MARGIN`을 쓰면 기존
     `lifting_marker` binary milestone이 켜지는 지점과 정확히 이어짐. **Grasp weight는 그대로
     유지**하고 이 항 하나만 추가하는 게 원칙(변수 분리).
   - 여전히 새로운 근본 문제가 보이면 → 그것부터 처리 (오늘 패턴 반복: 관찰 → 원인 규명 → 단일
     변수 수정 → 재검증)
3. (더 이후) Domain randomization 커리큘럼 구현 — 완전 랜덤 대신 로봇 base 기준 전방 반원
   15~25cm(안정권)에서 시작해 30cm까지 단계적 확장(사용자가 실물 로봇으로 실측), marker 먼저 →
   cup은 나중에 추가(변수 분리 원칙 동일 적용)
4. (더 이후) Phase 1: RLinf ↔ CupStack 연동 (`cup_stack.py` env wrapper, openpi dataconfig/policy
   transform, gym 등록, config yaml — action_dim=6, pi0_base 로드)
