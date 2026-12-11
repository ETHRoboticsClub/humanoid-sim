#!/usr/bin/env bash
# Real2Sim A3 on a Sky GPU node (real2sim/sky/splat.sky.yaml's run), from the repository root (the job's workdir):
#  1. builds the trainer image (real2sim/splat/Dockerfile; cached after the first job),
#  2. trains, scores and compares in it (train.sh), logging the GPU's memory every 5 s,
#  3. writes the USD with humanoid-sim's own `splat-usd ... --half` in a Python 3.12 container (usd-core, no Isaac),
#  4. copies OUT to $ARTIFACTS/$RUN_ID on S3 and prints presigned links (2 days) to what a person looks at.
# On a failure the job holds the node HOLD_ON_FAIL_S, after a success HOLD_S, so the next job can be queued with
# sky exec and this one cancelled without the cluster going idle and down.
set -uo pipefail
NAME=${NAME:?a name for this run}
RUN_ID=${RUN_ID:-$(date -u +%Y-%m-%d)/$NAME}
DATA=${DATA:-/data/z18}
OUT=$HOME/outputs/splat/$NAME
ARTIFACTS=${ARTIFACTS:-s3://ethrc-g1-sim-artifacts-e7b63a50/runs/real2sim-splat}
AWS=${AWS:-$HOME/awsv/bin/aws}
rc=0
mkdir -p "$OUT" || exit 1

sudo docker build -q -t r2s-splat -f real2sim/splat/Dockerfile real2sim/splat | tail -1 || rc=1
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 > "$OUT/gpu.csv" &
smi=$!
t0=$(date +%s)
# Sky places a local file mount as a link to its own copy, which a container cannot follow: mount each entry of
# DATA at its own path from where it really is.
data_mounts=()
for p in "$DATA"/*; do data_mounts+=(-v "$(readlink -f "$p")":"$p":ro); done
if [ "$rc" = 0 ]; then
  sudo docker run --rm --gpus all --ipc host -e DATA="$DATA" -e OUT=/out -e STEPS="${STEPS:-30000}" \
    -e EVAL_STEPS="${EVAL_STEPS:-}" -e CAMERA_ROTATION_DEG="${CAMERA_ROTATION_DEG:-0 0 0}" -e INIT_PLY="${INIT_PLY:-}" \
    -e DEPTH_LOSS="${DEPTH_LOSS:-0}" -e MASKS="${MASKS:-}" -e GROW_PX="${GROW_PX:-10}" \
    -v "$PWD":/workspace:ro "${data_mounts[@]}" -v "$OUT":/out -w /workspace r2s-splat bash real2sim/splat/train.sh \
    || rc=1
fi
t1=$(date +%s)
kill "$smi" 2>/dev/null
sudo chown -R "$(id -u):$(id -g)" "$OUT"

PLY=$(find "$OUT/gsplat/ply" -name 'point_cloud_*.ply' 2>/dev/null | sort -V | tail -1)
if [ -n "$PLY" ]; then
  sudo docker run --rm -v "$PWD":/src:ro -v "$OUT":/out python:3.12-slim bash -c "set -e
    cp -r /src /tmp/hsim
    pip install -q --root-user-action=ignore --disable-pip-version-check usd-core==26.8 numpy pyyaml
    pip install -q --root-user-action=ignore --disable-pip-version-check --no-deps /tmp/hsim
    humanoid-sim splat-usd /out/gsplat/ply/$(basename "$PLY") /out/splat.usdc --half" > "$OUT/splat_usd.json" || rc=1
  sudo chown -R "$(id -u):$(id -g)" "$OUT"
  cat "$OUT/splat_usd.json"
fi

token=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
meta() { curl -s -m 2 -H "X-aws-ec2-metadata-token: $token" "http://169.254.169.254/latest/meta-data/$1"; }
peak=$(awk -F', ' 'BEGIN{m=0} $2+0>m{m=$2+0} END{print m}' "$OUT/gpu.csv")
cat > "$OUT/node.json" <<EOF
{"name": "$NAME", "rc": $rc, "steps": "${STEPS:-30000}", "camera_rotation_deg": "${CAMERA_ROTATION_DEG:-0 0 0}",
 "init_ply": "${INIT_PLY:-}", "depth_loss": "${DEPTH_LOSS:-0}", "masks": "${MASKS:-}",
 "train_job_s": $((t1 - t0)), "peak_gpu_memory_mib_nvidia_smi": $peak,
 "gpu": "$(nvidia-smi --query-gpu=name --format=csv,noheader)", "instance_type": "$(meta instance-type)",
 "lifecycle": "$(meta instance-life-cycle)", "zone": "$(meta placement/availability-zone)",
 "commit": "${COMMIT:-unknown}"}
EOF
cat "$OUT/node.json"

DEST="$ARTIFACTS/$RUN_ID"
"$AWS" s3 sync --only-show-errors --no-follow-symlinks "$OUT" "$DEST" || rc=1
echo "uploaded to $DEST"
for f in node.json compare/summary.json compare/heldout_montage.png compare/heldout.mp4 splat.usdc splat_usd.json \
         train.log gsplat/videos/*.mp4 gsplat/ply/*.ply; do
  for g in "$OUT"/$f; do
    [ -f "$g" ] || continue
    rel=${g#"$OUT"/}
    echo "LINK $rel $("$AWS" s3 presign "$DEST/$rel" --expires-in 172800)"
  done
done

if [ "$rc" != 0 ] && [ "${HOLD_ON_FAIL_S:-0}" -gt 0 ]; then
  echo "failed; holding the node ${HOLD_ON_FAIL_S} s for a fixed job (sky exec it, then cancel this one)"
  sleep "$HOLD_ON_FAIL_S"
elif [ "$rc" = 0 ] && [ "${HOLD_S:-0}" -gt 0 ]; then
  echo "done; holding the node ${HOLD_S} s for the next job (sky exec it, then cancel this one)"
  sleep "$HOLD_S"
fi
exit $rc
