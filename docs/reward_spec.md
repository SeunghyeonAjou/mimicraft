# 보상 명세(Reward Spec) 형식

자연어 명령 하나는 JSON 파일 하나(`specs/<id>.json`)로 표현됩니다. 이 파일은
`mimickit/envs/reward_engine/`이 읽어서 매 제어 스텝마다 Task 보상을 계산합니다.

## 1. 보상이 합쳐지는 방식

```
R_final = task_mimic_w × R_mimic + task_task_w × R_task          (기본 0.2 / 0.8)
R_task  = (1 − β) × Goal + β × Style − Quality                    (β = task_style_beta)
```

- **R_mimic**: 원본 DeepMimic 모방 보상(pose 0.5, velocity 0.1, root pose 0.15, root velocity 0.1,
  key body position 0.15). 계산식과 계수는 MimicKit 원본 그대로입니다.
- **Goal**: 무엇을 달성할지 (착지 거리, 최고점 높이 등).
- **Style**: 움직임의 모양 (손 위치, 팔 신전 등). 활성 항 가중치는 엔진이 합 1로 정규화합니다.
- **Quality**: 지켜야 할 품질. 페널티로 빠집니다 (발 정렬, 좌우 흔들림, 착지 충격, 착지 후 안정).
- `0.2 / 0.8`과 `β`는 서로 다른 단계의 가중치입니다.

자세 명령(06, 07)은 env 설정의 `mimic_release_bodies`로 양팔(상완·하완·손)을 모방 보상의
pose 오차와 key body 위치 항에서 제외합니다. 원본 동작이 팔을 다른 곳으로 끌어당기지 않게 하기 위해서입니다.
나머지 몸(다리·몸통·루트)은 계속 원본을 따라갑니다.

## 2. 최상위 필드

| 필드 | 의미 |
|---|---|
| `command` | 원래 자연어 명령 (엔진은 읽지 않음, 기록용) |
| `version` | 엔진 스키마 번호. 현재 `42` 고정 |
| `name`, `base_motion` | 명세 이름, 기반 동작 (`jump`) |
| `style_beta` | 기록용 β. 실제 학습은 env의 `task_style_beta`를 사용 |
| `goal_terms`, `style_terms`, `quality_terms` | 보상 항 목록 (아래) |
| `quality_constraints` | 진단용 모니터 (`monitor_only`). 학습 보상에 영향 없음 |
| `event_rules` | 사용자 정의 이벤트 (조건이 처음 만족된 순간) |
| `feature_bindings` | 측정량 정의 (예: 손−상완 상대 위치) |
| `rig_frame` | 쿼터니언 순서와 정면 축 (`{"quat_order": "xyzw", "forward_axis": "x"}`) |

## 3. 보상 항 하나

```json
{
  "name": "right_dense_forward",
  "feature": "right_hand_upperarm_x",
  "operator": "at_least",
  "target": 0.45,
  "sigma": 0.24,
  "weight": 0.065,
  "phase": "all",
  "timing": "per_step"
}
```

- `feature`: 측정량 이름. 기본 제공(아래) 또는 `feature_bindings`에서 정의한 것.
- `operator`: `match`(목표 주변 가우시안), `at_least` / `at_most`(하한·상한),
  `linear_at_least` / `linear_at_most`, `minimize`, `huber_minimize`, `vector_match_3d` 등. 전체 목록은 `core.py`의 `OPS`.
- `target`: 숫자, `{"baseline": "root_apex_dz_m", "scale": 1.3}`처럼 원본 대비 비율,
  `{"ramp_final": 0.5, "steps": 40}`처럼 시간에 따라 증가하는 목표.
- `phase`: 구간 이름(`all`, `before_takeoff`, `takeoff`, `flight`, `landing`, `after_landing`, `completion`,
  `after_completion`, `both_feet_contact`), 또는 `when` / `all_of` / `any_of` / `not` 조합 (`phases.py`).
- `timing`: `per_step`, `event_once`, `potential_delta`.

## 4. 기본 제공 측정량 (점프)

| 이름 | 의미 |
|---|---|
| `root_dx_m`, `root_dy_m` | 시작 위치 기준 루트 이동 (시작 방향 기준 전방/좌우) |
| `root_apex_dz_m` | 점프 최고점 높이 |
| `feet_dx_m` | 두 발의 전후 간격 |
| `root_vx_m_s`, `root_vy_m_s` | 루트 속도 |
| `landing_vz_abs_m_s` | 착지 순간 수직 속도 |
| `both_feet_contact` | 두 발만 땅에 닿아 있는지 |
| `root_dx_m_drift_after_completion` | 착지 완료 후 밀려난 거리 |

이륙·체공·착지 구간은 `jump_phase.py`가 발 접촉으로 판정합니다.

`feature_bindings`로 추가하는 측정량 예:

```json
"right_hand_upperarm_x": {"kind": "body_axis_delta", "a": "right_hand", "b": "right_upper_arm",
                          "axis": "x", "frame": "heading_current"}
```

손 링크 원점 − 상완 링크 원점의 차이이며, X/Y는 현재 몸의 진행 방향 기준, Z는 월드 기준입니다.
해부학적 어깨−손목 거리와 정확히 같지는 않습니다.

## 5. 검증

```bash
python tools/mimicraft/validate_spec.py specs/06_arms_forward.json
```

스키마 검사 후 실제 학습과 같은 방식으로 보상 계산기를 CPU에서 만들어 봅니다.
없는 측정량, 잘못된 연산자, 정의되지 않은 신체 부위가 있으면 학습 전에 실패합니다.
