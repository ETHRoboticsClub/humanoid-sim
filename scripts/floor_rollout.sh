#!/usr/bin/env bash
# Floor rollouts on every asset variant and drive-gain group (exp: gantry world model, step 1).
set -uo pipefail
export PATH="$HOME/.local/bin:$HOME/il-venv/bin:$PATH"
cd "$HOME/sky_workdir"
OUT=outputs/floor; mkdir -p $OUT
DATA=${DATA:-$HOME/data}
humanoid-sim build-asset --no-joint-give | tail -1
humanoid-sim build-asset | tail -1
humanoid-sim build-asset --ankle-compliance | tail -1
python scripts/floor_rollout.py --bags $DATA/bags --windows $DATA/windows.json --list-groups > $OUT/groups.json; cat $OUT/groups.json
G=$(python -c "import json;print(json.load(open('$OUT/groups.json'))['groups'])")
for v in ${VARIANTS:-rigid give give_ankle}; do
  for g in $(seq 0 $((G-1))); do
    python scripts/floor_rollout.py --bags $DATA/bags --windows $DATA/windows.json --variant $v --group $g --out $OUT 2>&1 | grep -v -E "^\[Warp\]|Warning" | tail -20
  done
done
ls -la $OUT
echo FLOORDONE
