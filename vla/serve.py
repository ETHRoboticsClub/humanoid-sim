"""Isaac-GR00T's policy server for the VLA's checkpoints: the image the robot's bridge sends (the head camera's whole
640 x 400) cropped as the training images were, then GR00T. Use it instead of gr00t/eval/run_gr00t_server.py, in the
Isaac-GR00T venv; the crop is the checkpoint's vla_image.json (written by finetune.sh from policy_image.py). A checkpoint
without one (v1-v3, ZED images) is served as it is.

    cd ~/Isaac-GR00T && uv run python ~/sky_workdir/vla/serve.py --model-path CKPT [--host 127.0.0.1] [--port 5550]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from policy_image import crop  # noqa: E402


class CroppedPolicy:
    def __init__(self, policy, spec: dict):
        self.policy, self.spec = policy, spec

    def get_action(self, observation, options=None):
        obs = dict(observation)
        obs["video"] = {k: np.ascontiguousarray(crop(np.asarray(v), self.spec)) for k, v in observation["video"].items()}
        return self.policy.get_action(obs, options)

    def reset(self, options=None):
        return self.policy.reset(options)

    def get_modality_config(self):
        return self.policy.get_modality_config()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model-path", required=True)
    p.add_argument("--embodiment-tag", default="UNITREE_G1_SONIC")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=5555)
    a = p.parse_args()
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.policy.server_client import PolicyServer

    policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.resolve(a.embodiment_tag), model_path=a.model_path,
                         device=a.device, strict=True)
    sp = Path(a.model_path) / "vla_image.json"
    if sp.exists():
        spec = json.loads(sp.read_text())
        policy = CroppedPolicy(policy, spec)
        print("image crop:", spec, flush=True)
    else:
        print("no vla_image.json: images go to GR00T as sent", flush=True)
    with PolicyServer(policy=policy, host=a.host, port=a.port) as server:
        server.run()


if __name__ == "__main__":
    main()
