#!/usr/bin/env bash
# Everything the GPU node needs after its image: run as a Sky job with GH_TOKEN and HF_TOKEN secrets, from ~/sky_workdir:
#   sky exec vla-gpu --secret GH_TOKEN --secret HF_TOKEN "bash vla/gpu_setup.sh"
# - Controls (master), the description at humanoid-sim's pin and NVIDIA's SONIC bundles: the closed-loop evaluation
# - GEAR-SONIC's exporter (ETHRC-Humanoid-WholeBodyControl) in a venv with its pinned lerobot: convert.py
# - Isaac-GR00T at the commit Controls' GR00T wire is written against (708617f), GR00T N1.7 and its backbone
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
URDF_PIN=caf36916811c9f6fd84db9a549ad16d47a1b152d
# Controls as v9's evaluations had it (2026-12-17): later masters moved ros2_ws/src
CONTROLS_PIN=${CONTROLS_PIN:-94c2cb0ea0bd1c23a4ef7585969b5e1ac3fde1c9}
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null
clone() {
  [ -d "$2/.git" ] || git clone -q "https://x-access-token:${GH_TOKEN}@github.com/ETHRoboticsClub/$1.git" "$2"
  git -C "$2" fetch -q origin && git -C "$2" checkout -q "${3:-origin/HEAD}"
}
clone ETHRC-Humanoid-Controls "$HOME/controls" "$CONTROLS_PIN"
clone humanoid-urdf "$HOME/humanoid-urdf" "$URDF_PIN"
clone ETHRC-Humanoid-WholeBodyControl "$HOME/wbc"
D=$HOME/controls/ros2_ws/src/description/humanoid-urdf
[ -L "$D" ] || { rmdir "$D" 2> /dev/null; ln -s "$HOME/humanoid-urdf" "$D"; }
# the simulation side (gen_mj.py, eval_mj.py): MuJoCo, onnxruntime
[ -x "$HOME/venv/bin/python" ] || uv venv -q -p 3.12 "$HOME/venv"
uv pip install -q -p "$HOME/venv/bin/python" mujoco onnxruntime numpy scipy pyyaml imageio imageio-ffmpeg msgpack \
  msgpack-numpy pyzmq opencv-python-headless
mkdir -p "$HOME/sonic"
(cd "$HOME/controls" && ETHRC_ROBOT_DESCRIPTION=g1_29dof_with_hand_rev_1_0_description \
  ETHRC_ACTUATORS_YAML="$HOME/humanoid-urdf/g1_29dof_with_hand_rev_1_0/actuators.yaml" \
  PYTHONPATH=$(find ros2_ws/src -maxdepth 2 -mindepth 2 -type d -name "ethrc_*" | tr "\n" ":") \
  "$HOME/venv/bin/python" scripts/policy/install_sonic.py --into "$HOME/sonic" \
  --description g1_29dof_with_hand_rev_1_0_description 2>&1 | tail -2)
echo "SETUP sim ok: $(ls "$HOME/sonic")"
# the exporter
[ -x "$HOME/exp/bin/python" ] || uv venv -q -p 3.10 "$HOME/exp"
uv pip install -q -p "$HOME/exp/bin/python" "torch==2.4.1" "torchvision==0.19.1" --index-url https://download.pytorch.org/whl/cpu
uv pip install -q -p "$HOME/exp/bin/python" \
  "lerobot @ git+https://github.com/huggingface/lerobot.git@a445d9c9da6bea99a8972daa4fe1fdd053d711d2" \
  "datasets==3.6.0" pin "av>=14.2" opencv-python-headless imageio imageio-ffmpeg scipy msgpack msgpack-numpy tyro
uv pip install -q -p "$HOME/exp/bin/python" --no-deps -e "$HOME/wbc/gear_sonic"
"$HOME/exp/bin/python" -c "from gear_sonic.data.exporter import Gr00tDataExporter; print('SETUP exporter ok')"
[ -n "${SKIP_GR00T:-}" ] && exit 0
# GR00T, and the node's HF login for its gated backbone (GR00T asks the Hub about it at every load)
mkdir -p "$HOME/.cache/huggingface" && (umask 077; printf %s "$HF_TOKEN" > "$HOME/.cache/huggingface/token")
G=$HOME/Isaac-GR00T
[ -d "$G/.git" ] || git clone -q https://github.com/NVIDIA/Isaac-GR00T.git "$G"
git -C "$G" checkout -q 708617f
(cd "$G" && git lfs install --local > /dev/null && git lfs pull && uv sync --python 3.12 2>&1 | tail -1)
(cd "$G" && uv run hf download nvidia/GR00T-N1.7-3B > /dev/null 2>&1 && uv run hf download nvidia/Cosmos-Reason2-2B > /dev/null 2>&1) \
  && echo "SETUP GR00T ok" || echo "SETUP GR00T FAILED (model download)"
