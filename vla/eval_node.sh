#!/usr/bin/env bash
# Closed-loop evaluation of a fine-tuned checkpoint on this node: the GR00T server (serve.py: Isaac-GR00T's, with the
# checkpoint's image crop), the head camera's render server (render_server.py in the gsplat image) and eval_mj.py
# (Controls' MuJoCo G1 + SONIC).
#   MODEL=~/ckpt/thermos/thermos TASKS="pick push_basket" EPISODES=20 VIDEO=4 OUT=~/eval/thermos bash vla/eval_node.sh
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
MODEL=${MODEL:?}; OUT=${OUT:-$HOME/eval}; EPISODES=${EPISODES:-20}; VIDEO=${VIDEO:-4}; TASKS=${TASKS:-pick}
EXTRA=${EXTRA:-}
mkdir -p "$OUT"
pkill -f "[v]la/serve.py" 2> /dev/null
pkill -f "[r]un_gr00t_server.py" 2> /dev/null
sudo docker rm -f vla-render > /dev/null 2>&1
(cd "$HOME/Isaac-GR00T" && nohup uv run python "$HOME/sky_workdir/vla/serve.py" --model-path "$MODEL" \
  --embodiment-tag UNITREE_G1_SONIC --device cuda:0 --host 127.0.0.1 --port 5550 > "$OUT/server.log" 2>&1 &)
sudo docker run -d --name vla-render --rm --gpus all --network host --shm-size 8g -v ~/room30k:/room30k:ro \
  -v ~/viz:/viz:ro -v ~/sky_workdir/vla:/vla --entrypoint bash r2s-splat \
  -c "pip install -q pyzmq msgpack msgpack-numpy && cd /vla && python3 render_server.py" > /dev/null
for i in $(seq 1 90); do
  grep -q -i "listening\|server is ready\|Server ready" "$OUT/server.log" 2> /dev/null && \
    sudo docker logs vla-render 2>&1 | grep -q "RENDER SERVER READY" && break
  sleep 10
done
echo "servers: $(grep -i -c "listening\|ready" "$OUT/server.log") gr00t, $(sudo docker logs vla-render 2>&1 | grep -c READY) render"
cd ~/sky_workdir
export ETHRC_ACTUATORS_YAML=$HOME/humanoid-urdf/g1_29dof_with_hand_rev_1_0/actuators.yaml
export ETHRC_ROBOT_DESCRIPTION=g1_29dof_with_hand_rev_1_0_description
for task in $TASKS; do
  ~/venv/bin/python vla/eval_mj.py --task "$task" --episodes "$EPISODES" --seed 9000 --video "$VIDEO" --out "$OUT" $EXTRA \
    2>&1 | grep -E "^EVAL|served|Traceback|Error" | tee "$OUT/eval_$task.log"
done
pkill -f "[v]la/serve.py"
sudo docker rm -f vla-render > /dev/null 2>&1
