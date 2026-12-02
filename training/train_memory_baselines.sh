#!/usr/bin/env bash
# Memory baselines of the paper (Sec. "Spatial Memory"): same task, encoder, observations, reward and PPO settings
# as SRU-3.0, trained from scratch for 3000 iterations; only the memory cell differs. The paper used three seeds each.
#   bash training/train_memory_baselines.sh lstm 60        # plain LSTM, seed 60
#   bash training/train_memory_baselines.sh mlp 3          # memory-free
#   bash training/train_memory_baselines.sh transformer 20 # 32-step sliding-window transformer (about 23 GB GPU memory)
#   bash training/train_memory_baselines.sh sru 3          # the SRU itself, for the same seeds
# Run from your Isaac Lab folder. PY = Python with Isaac Lab.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${PY:-python}
case ${1:?cell: sru|lstm|mlp|transformer} in
  sru) TASK=V5SteerFix ;; lstm) TASK=V5SteerFixPlainLSTM ;; mlp) TASK=V5SteerFixMemoryFree ;; transformer) TASK=V5SteerFixTransformer ;;
  *) echo "unknown cell $1"; exit 1 ;;
esac
SEED=${2:-60}
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY "$REPO/scripts/rsl_rl/train.py" --task Isaac-Nav-PPO-ScoutMini-$TASK-v0 \
  --seed "$SEED" --logger tensorboard --num_envs 2048 --max_iterations 3000 --headless --run_name "${1}_seed${SEED}"
