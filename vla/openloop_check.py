"""Open loop on a converted dataset (convert.py): an episode's own observations sent to the GR00T server, packed as the
robot's bridge packs them (Controls' ethrc_gr00t_wire embodiment table, by joint name), next to the dataset's own
slicing (meta/modality.json); how far are the predicted motion tokens from the episode's?

    python vla/openloop_check.py DATASET [--episode 0] [--server tcp://127.0.0.1:5550]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--server", default="tcp://127.0.0.1:5550")
    p.add_argument("--controls", default=os.path.expanduser("~/controls/ros2_ws/src"))
    a = p.parse_args()
    src = Path(a.controls)
    sys.path[:0] = [str(src / "contracts/ethrc_gr00t_wire"), str(src / "contracts/ethrc_control_contract"),
                    str(src / "contracts/ethrc_ssot"), str(HERE)]
    import imageio.v2 as imageio
    import pyarrow.parquet as pq
    from ethrc_gr00t_wire import embodiments
    from ethrc_gr00t_wire.client import Endpoint, Gr00tClient
    from gen_mj import HANDS

    info = json.loads((a.dataset / "meta/info.json").read_text())
    modality = json.loads((a.dataset / "meta/modality.json").read_text())
    names = info["features"]["observation.state"]["names"]
    df = pq.read_table(a.dataset / f"data/chunk-000/episode_{a.episode:06d}.parquet").to_pandas()
    frames = [f for f in imageio.get_reader(a.dataset / f"videos/chunk-000/observation.images.ego_view/episode_{a.episode:06d}.mp4")]
    tasks = [json.loads(line) for line in (a.dataset / "meta/tasks.jsonl").read_text().splitlines()]
    prompt = next(t["task"] for t in tasks if t["task_index"] == int(df["task_index"].iloc[0]))
    body = [n for n in names if "hand" not in n]
    client = Gr00tClient(Endpoint.parse(a.server), None)
    configs = client.get_modality_config(10.0)
    robot = embodiments.Robot(
        tuple(embodiments.RobotJoint(j, j, "body") for j in body)
        + tuple(embodiments.RobotJoint(j, j, f"hand_{s}") for s in ("left", "right") for j in HANDS[s]),
        tuple(embodiments.RobotHand(s, "dex3-1", HANDS[s]) for s in ("left", "right")))
    layout = embodiments.layout(configs, robot)
    for g in layout.state_groups:
        sl = modality["state"][g.key]
        ds_cols = names[sl["start"]:sl["end"]]
        same = list(g.joint_ids) == ds_cols
        print(f"{g.key:11s} wire == dataset columns: {same}" + ("" if same else f"\n  wire {list(g.joint_ids)}\n  data {ds_cols}"))
    print("prompt:", prompt, "frames:", len(frames), len(df))
    client.reset(5.0)
    for t in range(0, len(df) - 40, 100):
        s = np.asarray(df["observation.state"].iloc[t])
        state = {g.key: np.asarray([s[names.index(j)] for j in g.joint_ids], np.float32).reshape(1, 1, -1)
                 for g in layout.state_groups}
        state[layout.projected_gravity_key] = np.asarray(df["observation.projected_gravity"].iloc[t], np.float32).reshape(1, 1, 3)
        msg = {"video": {k: np.ascontiguousarray(frames[t])[None, None] for k in layout.video_keys}, "state": state,
               "language": {layout.language_key: [[prompt]]}}
        tok = np.asarray(client.get_action(msg, layout.action_spec, 10.0)[layout.token_key]).reshape(-1, 64)
        ref = np.stack(df["action.motion_token"].iloc[t:t + len(tok)].to_numpy())
        print(f"t={t / 50:5.1f}s token error {np.abs(tok - ref).mean():.3f}; the episode's tokens move "
              f"{np.abs(ref - ref[0]).mean():.3f} over the chunk, scale {np.abs(ref).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
