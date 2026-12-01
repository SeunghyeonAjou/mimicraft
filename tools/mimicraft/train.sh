#!/usr/bin/env bash
# Mimicraft training.
#   bash tools/mimicraft/train.sh base             # 1) base DeepMimic jump policy (500 iterations)
#   bash tools/mimicraft/train.sh 06_arms_forward  # 2) fine-tune one command from the base (100 iterations)
#   bash tools/mimicraft/train.sh all              #    fine-tune every command in specs/commands.json
# Set PYTHON to Isaac Lab's python if needed (e.g. PYTHON=/workspace/isaaclab/_isaac_sim/python.sh).
set -Eeuo pipefail
cd "$(dirname "$0")/../.."

PYTHON=${PYTHON:-python}
NUM_ENVS=${NUM_ENVS:-4096}
STEPS_PER_ITER=32                                   # data/agents/deepmimic_humanoid_ppo_agent.yaml
BASE_ITERS=${BASE_ITERS:-500}
FINETUNE_ITERS=${FINETUNE_ITERS:-100}
ENGINE=data/engines/isaac_lab_engine.yaml
AGENT=data/agents/deepmimic_humanoid_ppo_agent.yaml
OUT=output/mimicraft
BASE_MODEL=$OUT/base/model.pt

run_train () {  # env_config out_dir iterations [init_model]
  local env=$1 out=$2 iters=$3 init=${4:-}
  if [[ -e "$out/model.pt" ]]; then echo "[mimicraft] $out/model.pt exists; remove it to retrain" >&2; exit 2; fi
  local samples=$(( NUM_ENVS * STEPS_PER_ITER * iters ))
  echo "[mimicraft] train $env -> $out ($iters iterations, $samples samples)"
  "$PYTHON" mimickit/run.py --mode train --num_envs "$NUM_ENVS" --max_samples "$samples" \
    --engine_config "$ENGINE" --env_config "$env" --agent_config "$AGENT" \
    ${init:+--model_file "$init"} --visualize false --save_int_models true --out_dir "$out"
}

target=${1:?usage: train.sh base|<command id>|all}
if [[ "$target" == base ]]; then
  run_train data/envs/mimicraft/jump_base_env.yaml "$OUT/base" "$BASE_ITERS"
  exit 0
fi

[[ -s "$BASE_MODEL" ]] || { echo "[mimicraft] base model missing: run 'train.sh base' first" >&2; exit 2; }
if [[ "$target" == all ]]; then
  ids=$(ls specs/[0-9]*.json | xargs -n1 basename | sed 's/\.json$//')
else
  ids=$target
fi
for id in $ids; do
  env=data/envs/mimicraft/${id}_env.yaml
  [[ -s "$env" ]] || { echo "[mimicraft] no env config: $env" >&2; exit 2; }
  "$PYTHON" tools/mimicraft/validate_spec.py "specs/${id}.json"
  run_train "$env" "$OUT/$id" "$FINETUNE_ITERS" "$BASE_MODEL"
done
