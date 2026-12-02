#!/usr/bin/env bash
# Soft end of the ankle spring grid + baselines (drive demand, rope scales), then stay up until the outputs are fetched.
set -uo pipefail
export PATH="$HOME/.local/bin:$HOME/il-venv/bin:$PATH"
cd "$HOME/sky_workdir"
OUT=outputs/floorfit; mkdir -p $OUT
DATA=${DATA:-$HOME/data}
humanoid-sim build-asset --ankle-compliance | tail -1
humanoid-sim build-asset --no-joint-give | tail -1
humanoid-sim build-asset | tail -1
for k in 20 30 50 80; do
  for g in 0 1; do
    python scripts/floor_rollout.py --bags $DATA/bags --windows $DATA/windows.json --variant give_ankle --group $g \
      --ankle-spring $k --ankle-damping 1 --rope-scales 0,0.5,1,1.5 --max-envs 4096 --source drive \
      --tag _k${k}_c1 --out $OUT 2>&1 | grep -a -E "^\[floor\]|Error|Traceback" | tail -5
  done
done
for v in rigid give; do
  for g in 0 1; do
    python scripts/floor_rollout.py --bags $DATA/bags --windows $DATA/windows.json --variant $v --group $g \
      --rope-scales 0,0.5,1,1.5 --max-envs 4096 --source drive --tag _base --out $OUT 2>&1 | grep -a -E "^\[floor\]|Error|Traceback" | tail -5
  done
done
ls $OUT | wc -l
echo FITDONE
# keep the node up (bounded) until the fetch is confirmed: touch ~/fetched from the client
for i in $(seq 1 90); do [ -f "$HOME/fetched" ] && break; sleep 30; done
