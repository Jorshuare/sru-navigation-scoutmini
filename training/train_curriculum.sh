#!/usr/bin/env bash
# Reproduce the paper's policies, one stage after the other (each stage warm-starts from the previous one).
#
#   stage      task (Isaac-Nav-PPO-ScoutMini-...-v0)      iterations  envs  warm start          paper name
#   sru30      V5SteerFix                                 3000        2048  -                   SRU-3.0
#   sru12      V5SteerFixLin12                            1500        1024  sru30 model_2999    SRU-1.2
#   indoor1    V5SteerFixLin12IndoorPersistBack           750         2048  sru12 model_4498    indoor stage 1
#   indoor2    V5SteerFixLin12IndoorEasyPersistBack       750         2048  indoor1 model_5247  indoor stage 2
#   indoor3    V5SteerFixLin12IndoorDetourPersistBack     750         2048  indoor2 model_5996  SRU-Indoor
#
# Usage (from your Isaac Lab folder, so logs go to ./logs/rsl_rl/scout_mini_navigation_ppo):
#   bash /path/to/repo/training/train_curriculum.sh            # all stages
#   bash /path/to/repo/training/train_curriculum.sh indoor2    # from this stage on (needs the earlier runs in logs/)
# Environment: PY = Python with Isaac Lab (default: python), CUDA_VISIBLE_DEVICES to pick the GPU.
# All runs use seed 60. One RTX 4090: SRU-3.0 takes about 8 h; each indoor stage about 2 h.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${PY:-python}
TRAIN="$REPO/scripts/rsl_rl/train.py"
LOGS=logs/rsl_rl/scout_mini_navigation_ppo
T=Isaac-Nav-PPO-ScoutMini
START=${1:-sru30}

latest() { ls -dt $LOGS/*_"$1" 2>/dev/null | head -1 | xargs -r basename; }   # newest run folder with this run name

train() {  # $1 run name, $2 task, $3 iterations, $4 envs, [$5 warm-start run name, $6 checkpoint]
  local resume=()
  if [ -n "${5:-}" ]; then
    local r; r=$(latest "$5"); [ -n "$r" ] || { echo "no run '$5' in $LOGS"; exit 1; }
    resume=(--resume True --load_run "$r" --checkpoint "$6")
  fi
  echo "=== $(date +%T) $1: $2, $3 iterations ${resume[*]}"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY "$TRAIN" --task "$2" --seed 60 --logger tensorboard \
    --num_envs "$4" --max_iterations "$3" --headless --run_name "$1" "${resume[@]}"
}

stages=(sru30 sru12 indoor1 indoor2 indoor3); go=0
for s in "${stages[@]}"; do
  [ "$s" = "$START" ] && go=1; [ $go = 1 ] || continue
  case $s in
    sru30)   train sru30   $T-V5SteerFix-v0                             3000 2048 ;;
    sru12)   train sru12   $T-V5SteerFixLin12-v0                        1500 1024 sru30   model_2999.pt ;;
    indoor1) train indoor1 $T-V5SteerFixLin12IndoorPersistBack-v0        750 2048 sru12   model_4498.pt ;;
    indoor2) train indoor2 $T-V5SteerFixLin12IndoorEasyPersistBack-v0    750 2048 indoor1 model_5247.pt ;;
    indoor3) train indoor3 $T-V5SteerFixLin12IndoorDetourPersistBack-v0  750 2048 indoor2 model_5996.pt ;;
  esac
done
echo "=== done. Export the final policy:  python $REPO/scripts/export_policy.py --checkpoint $LOGS/$(latest indoor3)/model_6745.pt --out exported/sru_indoor"
