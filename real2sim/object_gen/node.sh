#!/usr/bin/env bash
# Real2Sim B1 on a Sky GPU node (real2sim/sky/object.sky.yaml's run), from the repository root (the job's workdir):
#  1. RoboSnap's commit-pinned SAM 3 and SAM 3D Objects environments (its installer, robosnap-sam3 and robosnap-asset;
#     Lyra and the sim env skipped), built once and then cached on S3 as a tarball of the two conda envs;
#  2. the checkpoints (SAM 3D's are gated on Hugging Face: HF_TOKEN of an account that accepted the licence);
#  3. segment.py (SAM 3 masks of PROMPT in every frame; skipped, SAM 3's checkpoint too, when the dataset brings
#     masks, e.g. segment_sam2.py's), then generate.py (SAM 3D meshes from VIEWS frames);
#  4. the masks and meshes to $ARTIFACTS/$RUN_ID on S3, with presigned links (2 days).
# ENV_ONLY=1 stops after 1: the environments cached for a later run, which needs no Hugging Face access.
# object_fit.py then runs on the laptop. On a failure the job holds the node HOLD_ON_FAIL_S for a fixed job.
set -uo pipefail
NAME=${NAME:?a name for the object}
VIEWS=${VIEWS:-3}
DATA=${DATA:-/data/object}
MASKS=$DATA/objects/$NAME/masks.json
[ -f "$MASKS" ] || [ "${ENV_ONLY:-0}" = 1 ] || PROMPT=${PROMPT:?what the object is, for SAM 3}
PROMPT=${PROMPT:-}
RUN_ID=${RUN_ID:-$(date -u +%Y-%m-%d-%H%M)-$NAME}
ROBOSNAP_COMMIT=${ROBOSNAP_COMMIT:?}
ARTIFACTS=${ARTIFACTS:-s3://ethrc-g1-sim-artifacts-e7b63a50/runs/real2sim-object}
ENV_CACHE=${ENV_CACHE:-s3://ethrc-g1-sim-artifacts-e7b63a50/cache/robosnap-envs-$ROBOSNAP_COMMIT.tar}
AWS=${AWS:-$HOME/awsv/bin/aws}
RS=$HOME/robosnap
CONDA_HOME=$HOME/miniforge3
WORK=$HOME/outputs/object/$NAME
rc=0
t_start=$(date +%s)

# The dataset is read-only on the mount; segment and generate write under DATA/objects/NAME.
mkdir -p "$WORK" || exit 1
for p in "$DATA"/*; do [ "$(basename "$p")" = objects ] || ln -sfn "$(readlink -f "$p")" "$WORK/$(basename "$p")"; done
mkdir -p "$WORK/objects/$NAME"
[ ! -f "$MASKS" ] || cp -rL "$DATA/objects/$NAME/masks" "$MASKS" "$WORK/objects/$NAME/" || exit 1

if [ ! -x "$CONDA_HOME/bin/conda" ]; then
  curl -fsSL -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/miniforge.sh -b -p "$CONDA_HOME" > /dev/null || exit 1
fi
export CONDA_EXE=$CONDA_HOME/bin/conda PATH=$CONDA_HOME/bin:$PATH
[ -d "$RS/.git" ] || git clone -q https://github.com/robosnap/robosnap.git "$RS" || exit 1
git -C "$RS" fetch -q origin && git -C "$RS" checkout -q "$ROBOSNAP_COMMIT" || exit 1
t_env=$(date +%s)
READY=$CONDA_HOME/envs/.robosnap-ready  # a build that failed half way leaves the envs' folders: the installer goes on from them
if [ ! -f "$READY" ]; then
  if "$AWS" s3 ls "$ENV_CACHE" > /dev/null 2>&1; then
    echo "envs from $ENV_CACHE"
    "$AWS" s3 cp --only-show-errors "$ENV_CACHE" - | tar -x -C "$CONDA_HOME/envs" || exit 1
    (cd "$RS" && bash scripts/setup_auto_sources.sh --skip-vggt --skip-lyra --skip-hunyuan) || exit 1
  else
    echo "building the envs (RoboSnap's installer, about an hour the first time)"
    # Without the installer's other index, pypi.ngc.nvidia.com: its name no longer resolves (2026-12-09), and pip
    # waits through five retries of it for every package. And with pip below 25.3, as later ones build every package in
    # an isolated environment, where pytorch3d's setup.py does not find torch, and setuptools below 81, as SAM 3
    # imports pkg_resources.
    printf '%s\n' "pip<25.3" "setuptools<81" > "$WORK/pip-constraint.txt"
    # SAM 3 imports four packages its own install does not bring; the installer goes on from an env that exists.
    export PIP_CONSTRAINT="$WORK/pip-constraint.txt"
    [ -d "$CONDA_HOME/envs/robosnap-sam3" ] || "$CONDA_EXE" create -q -y -n robosnap-sam3 python=3.12 pip > /dev/null || exit 1
    "$CONDA_HOME/envs/robosnap-sam3/bin/python" -m pip install -q einops decord pycocotools psutil || exit 1
    built=0
    for try in 1 2 3; do  # the installer goes on from what is there; conda's server answers 503 now and then
      (cd "$RS" && PIP_EXTRA_INDEX_URLS=https://download.pytorch.org/whl/cu121 MAX_JOBS=${MAX_JOBS:-4} \
        bash scripts/install_auto_pipeline.sh -y --skip-lyra --skip-sim) > "$WORK/install.log" 2>&1 && { built=1; break; }
      tail -20 "$WORK/install.log"
      echo "try $try of the installer failed"
      sleep 20
    done
    [ "$built" = 1 ] || exit 1
    tar -C "$CONDA_HOME/envs" -cf - robosnap-sam3 robosnap-asset | "$AWS" s3 cp --only-show-errors - "$ENV_CACHE" \
      --expected-size 60000000000 || { echo "env cache upload failed"; [ "${ENV_ONLY:-0}" != 1 ] || exit 1; }
  fi
  touch "$READY"
fi
t_env_done=$(date +%s)
if [ "${ENV_ONLY:-0}" = 1 ]; then
  echo "envs ready after $((t_env_done - t_env)) s"
  "$AWS" s3 ls --human-readable "$ENV_CACHE"
  exit
fi
PY_SAM3=$CONDA_HOME/envs/robosnap-sam3/bin/python
PY_ASSET=$CONDA_HOME/envs/robosnap-asset/bin/python
WEIGHTS=(--sam3d)
[ -f "$MASKS" ] || WEIGHTS+=(--sam3)
(cd "$RS" && HF_TOKEN="$HF_TOKEN" "$PY_ASSET" scripts/download_auto_checkpoints.py "${WEIGHTS[@]}") \
  > "$WORK/checkpoints.log" 2>&1 || { tail -30 "$WORK/checkpoints.log"; rc=1; }

nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 > "$WORK/gpu.csv" &
smi=$!
t_seg=$(date +%s)
if [ "$rc" = 0 ] && [ ! -f "$MASKS" ]; then
  PYTHONPATH="$RS/third_party/sam3" "$PY_SAM3" real2sim/object_gen/segment.py "$WORK" "$NAME" --prompt "$PROMPT" \
    --checkpoint "$RS/checkpoints/sam3/sam3.pt" ${NEAR:+"--near=$NEAR"} 2>&1 | tail -5 || rc=1
  [ -f "$WORK/objects/$NAME/masks.json" ] || rc=1
fi
t_gen=$(date +%s)
if [ "$rc" = 0 ]; then
  (cd "$RS/third_party/sam-3d-objects" && LIDRA_SKIP_INIT=1 CONDA_PREFIX="$CONDA_HOME/envs/robosnap-asset" \
    "$PY_ASSET" "$OLDPWD/real2sim/object_gen/generate.py" \
    "$WORK" "$NAME" --config "$RS/checkpoints/sam-3d-objects/pipeline.yaml" --sam3d-dir . --views "$VIEWS") 2>&1 \
    | tail -8 || rc=1
  ls "$WORK/objects/$NAME/sam3d/"*.glb > /dev/null 2>&1 || rc=1
fi
t_end=$(date +%s)
kill "$smi" 2> /dev/null
peak=$(awk -F', ' 'BEGIN{m=0} $2+0>m{m=$2+0} END{print m}' "$WORK/gpu.csv")
token=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
meta() { curl -s -m 2 -H "X-aws-ec2-metadata-token: $token" "http://169.254.169.254/latest/meta-data/$1"; }
cat > "$WORK/objects/$NAME/node.json" <<EOF
{"name": "$NAME", "prompt": "$PROMPT", "views": $VIEWS, "rc": $rc, "robosnap_commit": "$ROBOSNAP_COMMIT",
 "env_s": $((t_env_done - t_env)), "segment_s": $((t_gen - t_seg)), "generate_s": $((t_end - t_gen)),
 "job_s": $((t_end - t_start)), "peak_gpu_memory_mib_nvidia_smi": $peak,
 "gpu": "$(nvidia-smi --query-gpu=name --format=csv,noheader)", "instance_type": "$(meta instance-type)",
 "lifecycle": "$(meta instance-life-cycle)", "commit": "${COMMIT:-unknown}"}
EOF
cat "$WORK/objects/$NAME/node.json"
DEST="$ARTIFACTS/$RUN_ID"
"$AWS" s3 sync --only-show-errors "$WORK/objects/$NAME" "$DEST/objects/$NAME" || rc=1
for f in "$WORK"/install.log "$WORK"/checkpoints.log; do [ -f "$f" ] && "$AWS" s3 cp --only-show-errors "$f" "$DEST/"; done
echo "uploaded to $DEST"
for f in "$WORK/objects/$NAME"/sam3d/*.glb "$WORK/objects/$NAME"/masks.json; do
  [ -f "$f" ] || continue
  rel=${f#"$WORK"/}
  echo "LINK $rel $("$AWS" s3 presign "$DEST/$rel" --expires-in 172800)"
done
if [ "$rc" = 0 ] && [ "${HOLD_S:-0}" -gt 0 ]; then
  echo "done; holding the node ${HOLD_S} s for the next job (sky exec it, then cancel this one)"
  sleep "$HOLD_S"
fi
if [ "$rc" != 0 ] && [ "${HOLD_ON_FAIL_S:-0}" -gt 0 ]; then
  echo "failed; holding the node ${HOLD_ON_FAIL_S} s for a fixed job (sky exec it, then cancel this one)"
  sleep "$HOLD_ON_FAIL_S"
fi
exit $rc
