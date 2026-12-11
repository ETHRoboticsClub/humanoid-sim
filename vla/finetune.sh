#!/usr/bin/env bash
# GR00T N1.7 fine-tuned on a dataset of convert.py, for the robot's unitree_g1_sonic contract (motion tokens + Dex3).
#   DATA=~/ds/thermos STEPS=6000 BATCH=32 OUT=~/ckpt/thermos NAME=thermos bash vla/finetune.sh
# BASE: a checkpoint to continue from (default: the released GR00T N1.7-3B). DATA may name several datasets, ':'-separated.
set -uo pipefail
G=$HOME/Isaac-GR00T
DATA=${DATA:?}; OUT=${OUT:?}; NAME=${NAME:-vla}; STEPS=${STEPS:-6000}; BATCH=${BATCH:-32}
# GR00T asks the Hub about its gated backbone (nvidia/Cosmos-Reason2-2B) even when it is cached: the node's HF login
# (gpu_setup.sh writes it from the job's HF_TOKEN secret) must be in place
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
cd "$G"
IFS=: read -ra SETS <<< "$DATA"
for d in "${SETS[@]}"; do
  [ -f "$d/meta/stats.json" ] || uv run python gr00t/data/stats.py --dataset-path "$d" --embodiment-tag unitree_g1_sonic
done
NUM_GPUS=1 MAX_STEPS=$STEPS SAVE_STEPS=${SAVE_STEPS:-$((STEPS / 2))} USE_WANDB=0 GLOBAL_BATCH_SIZE=$BATCH \
  DATALOADER_NUM_WORKERS=${WORKERS:-6} uv run bash examples/finetune.sh --base-model-path "${BASE:-nvidia/GR00T-N1.7-3B}" \
  --dataset-path "$DATA" --embodiment-tag UNITREE_G1_SONIC --output-dir "$OUT" --experiment-name "$NAME" \
  --save-only-model
rc=$?
# the image crop the datasets were made with (convert.py) goes with the model, for serve.py
if [ -f "${SETS[0]}/meta/vla_image.json" ]; then
  for d in "$OUT/$NAME" "$OUT/$NAME"/checkpoint-*; do [ -d "$d" ] && cp "${SETS[0]}/meta/vla_image.json" "$d/"; done
fi
exit $rc
