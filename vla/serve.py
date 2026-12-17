"""Isaac-GR00T's policy server for the VLA's checkpoints: the image the robot's bridge sends (the head camera's whole
640 x 400) cropped as the training images were, then GR00T. Use it instead of gr00t/eval/run_gr00t_server.py, in the
Isaac-GR00T venv; the crop is the checkpoint's vla_image.json (written by finetune.sh from policy_image.py). A checkpoint
without one (v1-v3, ZED images) is served as it is. The hand targets are clamped inside the joints' limits (hand_limits.py:
the bridge refuses a hand's whole frame for one value past them). An image robot_relay.py sent as a JPEG is unpacked.

--record DIR keeps what every call brought and what it answered, for a look at a run on the robot afterwards: the image
as the bridge sent it (NNNNNN.jpg) and the joint state, the instruction, the tokens and the hand targets (NNNNNN.npz).

    cd ~/Isaac-GR00T && uv run python ~/sky_workdir/vla/serve.py --model-path CKPT [--host 127.0.0.1] [--port 5550]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hand_limits  # noqa: E402
import numpy as np  # noqa: E402
import robot_relay  # noqa: E402
from policy_image import crop  # noqa: E402


class RobotPolicy:
    """GR00T with the checkpoint's image crop (spec; None: the images as sent) and the hands' limits."""

    def __init__(self, policy, spec: dict | None, record: Path | None = None):
        self.policy, self.spec, self.record = policy, spec, record
        self.limits = hand_limits.limits()
        self.calls = 0
        self.writer = ThreadPoolExecutor(1) if record else None  # the reply does not wait for the disk
        if record:
            record.mkdir(parents=True, exist_ok=True)

    def get_action(self, observation, options=None):
        t0 = time.time()
        obs = dict(observation)
        if self.spec is not None:
            obs["video"] = {k: np.ascontiguousarray(crop(np.asarray(v), self.spec)) for k, v in observation["video"].items()}
        action, info = self.policy.get_action(obs, options)
        raw = {k: np.asarray(v) for k, v in action.items()}
        action = dict(raw)
        for k, v in raw.items():
            name = k.removeprefix("action.")
            if name in self.limits:
                action[k] = hand_limits.clamp(v, self.limits[name])
        self.calls += 1
        if self.writer:
            self.writer.submit(self._write, self.calls, t0, time.time() - t0, observation, raw)
        return action, info

    def _write(self, n: int, t0: float, took_s: float, observation: dict, raw: dict) -> None:
        """Runs on the writer's thread; the hand targets are the model's own, before the clamp."""
        try:
            from PIL import Image

            for v in observation["video"].values():
                Image.fromarray(np.asarray(v)[0, -1]).save(self.record / f"{n:06d}.jpg", quality=95)
            text = [t for v in observation["language"].values() for t in v[0]]
            np.savez(self.record / f"{n:06d}.npz", time_s=t0, took_s=took_s, instruction=np.array(text),
                     **{f"state.{k}": np.asarray(v)[0, -1] for k, v in observation["state"].items()},
                     **{k.removeprefix("action."): v[0] for k, v in raw.items()})
        except Exception as e:  # noqa: BLE001  a full disk must not stop the robot's policy
            print(f"call {n} not recorded: {e!r}", flush=True)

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
    p.add_argument("--record", type=Path, default=None, help="keep every call's image, state and answer here")
    a = p.parse_args()
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.policy.server_client import MsgSerializer, PolicyServer

    decode = MsgSerializer._decode_custom
    MsgSerializer._decode_custom = staticmethod(lambda obj: decode(robot_relay.unpack(obj)))
    policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.resolve(a.embodiment_tag), model_path=a.model_path,
                         device=a.device, strict=True)
    sp = Path(a.model_path) / "vla_image.json"
    spec = json.loads(sp.read_text()) if sp.exists() else None
    print("image crop:", spec if spec else "no vla_image.json, images go to GR00T as sent", flush=True)
    policy = RobotPolicy(policy, spec, a.record)
    with PolicyServer(policy=policy, host=a.host, port=a.port) as server:
        server.run()


if __name__ == "__main__":
    main()
