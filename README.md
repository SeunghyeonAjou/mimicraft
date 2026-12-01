# Mimicraft — 자연어 기반 보상 설계를 활용한 휴머노이드 캐릭터 모션 제어

> **English summary.** Mimicraft fine-tunes a DeepMimic jump policy so that a humanoid follows
> natural-language commands such as *"jump short"*, *"jump high"* or *"keep both arms stretched forward while jumping"*.
> Each command is written (with an LLM, in conversation) as a JSON reward spec of Goal / Style / Quality terms.
> A reward engine evaluates the spec every step and blends it with the original imitation reward.
> Built on [MimicKit](https://github.com/xbpeng/MimicKit) running on Isaac Lab 3.0.

<p align="center">
  <img src="docs/media/06_arms_forward.gif" width="45%">
  <img src="docs/media/07_arms_wide_compare.gif" width="53%"><br>
  <em>“양팔을 어깨 높이에서 앞으로 뻗고 점프 내내 유지해” / 원본 점프(왼쪽) vs “양팔을 양옆으로 벌리고 점프해”(오른쪽)</em>
</p>

## 개요

모방 학습(DeepMimic)으로 만든 캐릭터는 참조 모션을 잘 따라 하지만, “조금 더 높이”, “팔은 앞으로”처럼
동작을 바꾸려면 매번 보상 함수를 코드로 새로 짜야 합니다. 이 프로젝트는 그 과정을

1. 자연어 명령을 **측정 가능한 목표**로 나누고,
2. 이를 **JSON 보상 명세**로 적고,
3. 하나의 **공통 보상 엔진**이 명세를 읽어 학습하는

흐름으로 바꿨습니다. 명령이 바뀌어도 코드는 그대로이고 명세 파일만 바뀝니다.

```
자연어 명령 ──(LLM과 대화)──▶ specs/<id>.json ──▶ reward_engine ──▶ R_task
                                                                    │
원본 점프 참조 모션 ──▶ DeepMimic 모방 보상 R_mimic ──────────────────┤
                                                                    ▼
                         R = 0.2 · R_mimic + 0.8 · R_task  ──▶ PPO 미세조정 (100 iter)
```

```
R_task = (1 − β) · Goal + β · Style − Quality
```

- **Goal** 무엇을 달성할지 (착지 거리, 최고점 높이)
- **Style** 움직임의 모양 (손 위치, 팔 신전)
- **Quality** 지켜야 할 품질 (착지 안정, 발 정렬, 좌우 흔들림, 착지 충격)
- 자세 명령은 바꾸려는 부위(양팔)만 모방 보상에서 풀고(`mimic_release_bodies`), 나머지 몸은 원본을 따릅니다.

자세한 형식은 [docs/reward_spec.md](docs/reward_spec.md)를 보세요.

## 결과

원본 점프 정책(500 iteration)에서 명령마다 100 iteration씩 미세조정했습니다. 16 에피소드, 같은 초기 상태 기준.

| 명령 | 목표 | 결과 |
|---|---|---|
| 짧은 거리를 점프해 | 착지 0.5 m | **0.51 m** (원본 0.90 m) |
| 보통 거리로 점프해 | 착지 1.0 m | 0.91 m |
| 먼 거리를 점프해 | 착지 1.5 m | 1.24 m (+0.34 m, 넘어짐 1/16) |
| 낮게 점프해 | 최고점 × 0.75 | **× 0.79** (0.252 m) |
| 높게 점프해 | 최고점 × 1.3 | **× 1.30** (0.413 m) |
| 양팔을 어깨 높이에서 앞으로 뻗고 점프 내내 유지해 | 손 전방 ≥ 0.45 m | **0.46 m** (원본 0.22 m, × 2.1) |
| 양팔을 양옆으로 벌리고 점프해 | 손 좌우 ≥ 0.45 m | 0.28 m (원본 0.09 m, × 2.9) |

거리·높이 명령은 원본 자세 유사도 95–98%를 유지했고, 자세 명령은 팔을 풀었기 때문에 89–90%입니다.
전체 표와 측정 방법은 [docs/results.md](docs/results.md)에 있습니다.

![거리·높이 결과](docs/media/goal_results.png)
![자세 결과](docs/media/pose_results.png)

## 저장소 구조

```
mimickit/                      MimicKit (Apache-2.0) + 이 프로젝트의 수정
  envs/reward_engine/          보상 엔진 (명세 검증, 측정량, 구간·이벤트, Goal/Style/Quality 계산)
  envs/deepmimic_env.py        Task 보상 연결, mimic_release_bodies 추가
  engines/isaac_lab_engine.py  Isaac Lab 3.0 대응
  run.py                       테스트 모드 영상 저장 추가
specs/                         명령별 보상 명세 7개 + commands.json + 원본 점프 측정값(profiles/)
data/envs/mimicraft/           기반 정책 / 명령별 학습 환경 설정
tools/mimicraft/               train.sh, evaluate.py, validate_spec.py, models.csv
prompts/spec_prompt.md         자연어 → 명세 작성에 쓴 프롬프트 템플릿
tests/                         보상 엔진 단위 테스트 (CPU)
docs/                          명세 형식, 결과, 개발 과정, 원본 MimicKit 문서
```

## 설치

1. [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)을 설치합니다.
   이 프로젝트는 Isaac Lab 3.0 계열에서 실행했습니다.
2. 의존성을 설치합니다.
   ```bash
   pip install -r requirements.txt
   ```
3. MimicKit의 [에셋·모션 데이터](https://1sfu-my.sharepoint.com/:u:/g/personal/xbpeng_sfu_ca/EclKq9pwdOBAl-17SogfMW0Bved4sodZBQ_5eZCiz9O--w?e=bqXBaa)를
   받아 `data/`에 풉니다. 필요한 파일은 `data/motions/humanoid/humanoid_jump.pkl`입니다
   (휴머노이드 모델 `data/assets/humanoid/`는 저장소에 포함).

아래 명령은 모두 저장소 루트에서, Isaac Lab의 python으로 실행합니다 (`PYTHON=... bash ...`로 지정 가능).

## 사용법

```bash
# 1) 기반 점프 정책 학습 (500 iteration, 4096 envs)
bash tools/mimicraft/train.sh base

# 2) 명령 하나 미세조정 (기반 정책에서 시작, 100 iteration)
bash tools/mimicraft/train.sh 06_arms_forward
bash tools/mimicraft/train.sh all          # 7개 전부

# 3) 같은 조건으로 평가 -> output/mimicraft_eval/stoch_n16/summary.csv
python tools/mimicraft/evaluate.py --models tools/mimicraft/models.csv --n 16

# 4) 영상 확인 (output/.../test.mp4 저장)
python mimickit/run.py --mode test --num_envs 1 --test_episodes 1 \
  --engine_config data/engines/isaac_lab_engine.yaml \
  --env_config data/envs/mimicraft/06_arms_forward_env.yaml \
  --agent_config data/agents/deepmimic_humanoid_ppo_agent.yaml \
  --model_file output/mimicraft/06_arms_forward/model.pt \
  --visualize false --video true --out_dir output/mimicraft/06_arms_forward/test
```

### 새 명령 추가하기

1. [prompts/spec_prompt.md](prompts/spec_prompt.md)로 LLM과 함께 명세를 작성해 `specs/<id>.json`으로 저장합니다.
2. 검사합니다.
   ```bash
   python tools/mimicraft/validate_spec.py specs/<id>.json
   ```
3. 비슷한 명령의 `data/envs/mimicraft/<id>_env.yaml`을 복사해 `task_spec_file`을 바꿉니다
   (자세 명령이면 `mimic_release_bodies`, `task_style_beta`도 확인).
4. `bash tools/mimicraft/train.sh <id>`

### 테스트

```bash
python -m unittest discover -s tests -v     # torch만 있으면 됨 (시뮬레이터 불필요)
```

## LLM 사용에 대해

명세 7개는 LLM과 대화하면서 작성하고, 학습 결과(수치·영상)를 보며 사람이 고쳐 나갔습니다.
이 저장소에는 LLM API를 호출하는 코드가 없습니다. 대화에서 쓴 절차는 [prompts/spec_prompt.md](prompts/spec_prompt.md)에
템플릿으로 정리했고, 어떤 명세든 학습 전에 `validate_spec.py`로 검사하도록 했습니다.
실패한 시도를 포함한 과정은 [docs/development.md](docs/development.md)에 있습니다.

## 한계

- 기반 동작은 점프 하나입니다. 걷기·달리기 같은 다른 동작에는 아직 적용하지 않았습니다.
- 명령마다 따로 미세조정한 정책입니다. 하나의 정책이 여러 명령을 받는 구조는 아닙니다.
- “먼 거리”와 “양팔 옆으로”는 원본보다 크게 바뀌었지만 목표값에는 못 미쳤습니다.
- 손 위치는 링크 원점 차이로 측정하므로 실제 팔꿈치 각도를 직접 보장하지는 않습니다.

## 라이선스와 출처

- [MimicKit](https://github.com/xbpeng/MimicKit) (Xue Bin Peng, Apache-2.0)을 기반으로 합니다.
  수정한 파일에는 상단에 변경 사실을 적었고, 원본 README는 [docs/README_MimicKit.md](docs/README_MimicKit.md)에 있습니다.
- 이 저장소도 [Apache-2.0](LICENSE)을 따릅니다. 자세한 내용은 [NOTICE](NOTICE)를 보세요.
- 아주대학교 SOFTCON 자기주도연구 · 황승현
