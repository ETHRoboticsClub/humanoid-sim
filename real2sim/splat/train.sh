#!/usr/bin/env bash
# Real2Sim A3 inside the trainer image (real2sim/splat/Dockerfile), from the repository root: the scene for gsplat
# (colmap_bin.py), gsplat 1.5.3's simple_trainer with the poses held fixed and the world left in metres, then compare.py.
#   DATA                 ingest.py's output (images/, colmap/sparse/0/*.txt, frames.json)
#   OUT                  gets scene/ (images link + binary model), gsplat/ (stats, renders, ply, ckpts, videos, cfg.yml),
#                        compare/ (summary.json, held-out pairs), train.log
#   STEPS                training steps (default 30000); EVAL_STEPS the steps scored on the held-out frames (default STEPS)
#   CAMERA_ROTATION_DEG  turn every camera about its own axes first (default "0 0 0"; check_alignment.py's "-2.65 0 0")
#   INIT_PLY             start from these points (thin_map.py's whole-room LiDAR map) instead of the model's points3D
#   DEPTH_LOSS=1         supervise the rendered depth with the LiDAR: each image's visible points as tracks
#                        (colmap_bin.py --depth-tracks), gsplat's --depth-loss at its default weight (0.01)
#   MASKS                DATA/objects: leave the movable objects' pixels out (train_masked.py); GROW_PX their margin
set -euo pipefail
: "${DATA:?ingest.py output}" "${OUT:?output folder}"
STEPS=${STEPS:-30000}
EVAL_STEPS=${EVAL_STEPS:-$STEPS}
ROT=${CAMERA_ROTATION_DEG:-0 0 0}
REPO=$(pwd)
mkdir -p "$OUT"
python3 -c "import torch, gsplat; print('torch', torch.__version__, 'gsplat', gsplat.__version__, torch.cuda.get_device_name())"
init=()
[ -n "${INIT_PLY:-}" ] && init=(--points-ply "$INIT_PLY")
depth=()
[ "${DEPTH_LOSS:-0}" = 1 ] && init+=(--depth-tracks) && depth=(--depth-loss)
# shellcheck disable=SC2086
python3 real2sim/splat/colmap_bin.py "$DATA" "$OUT/scene" --camera-rotation-deg $ROT "${init[@]}" | tee "$OUT/scene.json"

# Upstream defaults (3DGS densification, SH degree 3, LPIPS on AlexNet) but: full resolution (1280 x 720), no world
# normalization (the PLY stays in the LiDAR map's frame, metres, floor at z = 0), the poses not optimized (pose_opt is
# off by default), every 8th image held out as ingest.py marks it, no viewer (it would keep the job running).
cd /opt/gsplat/examples
# shellcheck disable=SC2086
trainer=simple_trainer.py
[ -n "${MASKS:-}" ] && trainer=$REPO/real2sim/splat/train_masked.py
TQDM_MININTERVAL=30 python3 "$trainer" default --data-dir "$OUT/scene" --result-dir "$OUT/gsplat" \
  --data-factor 1 --no-normalize-world-space --test-every 8 --disable-viewer --save-ply \
  --max-steps "$STEPS" --eval-steps $EVAL_STEPS --save-steps "$STEPS" --ply-steps "$STEPS" "${depth[@]}" 2>&1 \
  | tee "$OUT/train.log"
cd "$REPO"
python3 real2sim/splat/compare.py --result-dir "$OUT/gsplat" --scene "$OUT/scene" --out "$OUT/compare"
