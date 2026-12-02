#!/usr/bin/env bash
# Ankle spring grid on the give_ankle asset, each run with rope scales 0/0.5/1/1.5 (exp: gantry world model, step 2).
set -uo pipefail
export PATH="$HOME/.local/bin:$HOME/il-venv/bin:$PATH"
cd "$HOME/sky_workdir"
OUT=outputs/floorfit; mkdir -p $OUT
DATA=${DATA:-$HOME/data}
humanoid-sim build-asset --ankle-compliance | tail -1
python scripts/floor_rollout.py --bags $DATA/bags --windows $DATA/windows.json --list-groups > $OUT/groups.json; cat $OUT/groups.json
G=$(python -c "import json;print(json.load(open('$OUT/groups.json'))['groups'])")
for k in ${KS:-50 80 120 180 270 400}; do
  for c in ${CS:-0.1 1 5}; do
    for g in $(seq 0 $((G-1))); do
      python scripts/floor_rollout.py --bags $DATA/bags --windows $DATA/windows.json --variant give_ankle --group $g \
        --ankle-spring $k --ankle-damping $c --rope-scales 0,0.5,1,1.5 --max-envs 4096 --source drive \
        --tag _k${k}_c${c} --out $OUT 2>&1 | grep -a -E "^\[floor\]|Error|Traceback" | tail -5
    done
  done
done
ls $OUT | wc -l
echo FITDONE
