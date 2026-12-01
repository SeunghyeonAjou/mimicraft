# 자연어 명령 → 보상 명세 프롬프트

`specs/`의 명세들은 LLM과 대화하면서 작성했습니다. 이 저장소에는 LLM API를 호출하는 코드가 없습니다.
아래는 그 대화에서 반복해서 쓴 절차를 하나의 프롬프트로 정리한 템플릿입니다.
LLM이 만든 JSON은 반드시 `tools/mimicraft/validate_spec.py`로 검사한 뒤 학습에 사용합니다.

---

당신은 휴머노이드 강화학습의 보상 설계자입니다. 원본 점프 동작(DeepMimic 모방 정책)을 유지하면서
아래 자연어 명령을 수행하도록 하는 Task 보상 명세(JSON)를 작성하세요.

**명령:** `{자연어 명령}`

## 1단계: 명령을 측정 가능한 목표로 나누기

먼저 JSON을 쓰지 말고 다음을 정리하세요.

1. 기반 동작과 바꾸려는 신체 부위 (예: `base_motion: jump`, `body_parts: [left_arm, right_arm]`)
2. 각 목표를 **직접 측정할 물리량**으로 표현 (거리, 최고점 높이, 손−상완 상대 위치 X/Y/Z, 접촉 등)
3. 좌표 의미: +X = 캐릭터 정면, +Y = 왼쪽, Z = 위
4. 목표값: 원본 정책의 측정값(`specs/profiles/jump_baseline.json`) 대비 비율, 또는 물리적으로 도달 가능한 절대값
5. 시점과 지속: 어느 구간(`all`, `takeoff`, `flight`, `landing`, `after_completion` …)에 줄지
6. 보존 제약: 원본 점프의 높이·착지 안정성 등 바꾸지 말아야 할 것

## 2단계: 세 그룹으로 나누기

- **Goal**: 명령이 직접 요구하는 결과 (거리, 높이). 자세 명령이면 원본 최고점 유지(`scale: 1.0`).
- **Style**: 움직임의 모양 (팔 방향·높이·신전). 연속적으로 가까워지는 신호(dense)와
  조건 만족 시 주는 신호(strict)를 함께 둡니다.
- **Quality**: 착지 안정성, 발 정렬, 좌우 흔들림, 착지 충격. 기존 명세의 Quality를 그대로 재사용합니다.

## 3단계: JSON 작성 규칙

- 형식은 `docs/reward_spec.md`를 따릅니다. 기존 명세(`specs/*.json`)를 복사해 바뀌는 항만 고칩니다.
- `version: 42`, `base_motion: "jump"`, `rig_frame: {"quat_order": "xyzw", "forward_axis": "x"}`를 유지합니다.
- 새 측정량은 `feature_bindings`에 정의하고, 정의하지 않은 이름을 `feature`에 쓰지 않습니다.
- 연산자는 `match`, `at_least`, `at_most`, `linear_at_least`, `linear_at_most`, `minimize`,
  `huber_minimize`, `vector_match_3d` 중에서 고릅니다.
- 자세 명령이면 env 설정에서 해당 신체 부위를 `mimic_release_bodies`로 풀고 `task_style_beta`를 0.6 안팎으로 둡니다.

## 4단계: 출력

1. 1단계 정리 (짧게)
2. 완성된 JSON 하나
3. 이 명세로 실패할 수 있는 지점 (예: 팔이 앞이 아니라 뒤로 가도 X 보상이 오르는지)

---

## 사용 예

명령 “양팔을 양옆으로 벌리고 점프해”에서 나온 정리:

```
base_motion: jump, body_parts: [left_arm, right_arm]
오른손: hand−upper_arm Y ≤ −0.45 (오른쪽), X ≈ 0, Z ≈ 0, 팔 펴짐 ≥ 0.43
왼손:   hand−upper_arm Y ≥ +0.45 (왼쪽),  X ≈ 0, Z ≈ 0, 팔 펴짐 ≥ 0.43
Goal: 원본 최고점 유지, Quality: 기존 점프와 동일
```

결과 명세: `specs/07_arms_wide.json`
