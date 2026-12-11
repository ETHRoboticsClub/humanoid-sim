"""gen_mj.py's episodes with render.py's ZED view to a LeRobot v2.1 dataset written by the lab's SONIC VLA exporter
(gear_sonic.data.exporter.Gr00tDataExporter with get_features_sonic_vla / get_modality_config_sonic_vla): the schema of
real POSE-mode recordings, for Isaac-GR00T's unitree_g1_sonic embodiment (ego_view; leg/waist/arm/hand state and
projected gravity; SONIC motion token and Dex3 hand joints as actions), the robot's GR00T bridge's contract.

The ego view is the head camera's colour image at 640 x 400 (render.py; v1-v3: the ZED's 640 x 360) cropped to what the
policy sees (policy_image.py: rows 150-399, 640 x 250), not upstream's 480 x 640: the feature says so, and the dataset's
meta/vla_image.json names the crop (finetune.sh puts it next to the checkpoint, serve.py crops with it). Sim fields
with no teleop source are filled as the exporter fills a missing stream (zero SMPL, identity body quaternion).

    python vla/convert.py RUN_DIR [RUN_DIR ...] --out OUT_DATASET --wbc ~/wbc [--all]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_image  # noqa: E402

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("raw", nargs="+", help="folders of episodes (gen_mj.py --out, searched recursively)")
    p.add_argument("--out", required=True)
    p.add_argument("--wbc", required=True)
    p.add_argument("--all", action="store_true", help="every episode, whatever happened")
    args = p.parse_args()
    sys.path.insert(0, args.wbc)
    import imageio.v2 as imageio
    from gear_sonic.data.exporter import Gr00tDataExporter
    from gear_sonic.data.features_sonic_vla import (
        get_features_sonic_vla,
        get_g1_robot_model,
        get_modality_config_sonic_vla,
    )
    from gear_sonic.utils.data_collection.transforms import compute_projected_gravity, quat_to_rot6d
    from scipy.spatial.transform import Rotation as R

    rm = get_g1_robot_model()
    features = get_features_sonic_vla(rm)
    t, b, l, r = policy_image.CROP_TBLR
    features["observation.images.ego_view"]["shape"] = [b - t, r - l, 3]
    modality = get_modality_config_sonic_vla(rm)
    info = rm.supplemental_info
    metas = [m for r in args.raw for m in sorted(Path(r).rglob("ep_*.json"))
             if not m.name.endswith("_render.json") and m.with_name(m.stem + "_ego.mp4").exists()]
    metas = [m for m in metas if args.all or (json.loads(m.read_text())["success"] and not json.loads(m.read_text())["fell"])]
    first = json.loads(metas[0].read_text())
    exporter = Gr00tDataExporter.create(
        save_root=args.out, fps=50, features=features, modality_config=modality, task=first["prompt"],
        script_config={"source": "vla/gen_mj.py: scripted references tracked by SONIC on Controls' MuJoCo G1 at the "
                                 "filmed hangar table, ZED view rendered from the room's splat (vla/render.py)",
                       "sonic_bundle": "gear-sonic-v1.1", "record_wrist_cameras": False})
    body_order = list(info.body_actuated_joints)
    hand_order = {s: list(getattr(info, f"{s}_hand_actuated_joints")) for s in ("left", "right")}
    identity6 = quat_to_rot6d(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    zeros = {k: np.zeros(f["shape"], dtype=f["dtype"]) for k, f in features.items() if f["dtype"] != "video"}
    written = []
    for mpath in metas:
        meta = json.loads(mpath.read_text())
        ep = np.load(mpath.with_suffix(".npz"))
        n = len(ep["t"])
        frames = [policy_image.crop(f[..., :3]) for f in imageio.get_reader(mpath.with_name(mpath.stem + "_ego.mp4"))]
        if len(frames) < n:
            frames = [frames[0]] * (n - len(frames)) + frames
        bi = [meta["names_body"].index(j) for j in body_order]
        hi = {s: [meta[f"names_hand_{s}"].index(j) for j in hand_order[s]] for s in ("left", "right")}
        for k in range(n):
            body_q = ep["q_body"][k][bi]
            whole_q = rm.get_configuration_from_actuated_joints(
                body_actuated_joint_values=body_q,
                left_hand_actuated_joint_values=ep["q_hand_left"][k][hi["left"]],
                right_hand_actuated_joint_values=ep["q_hand_right"][k][hi["right"]])
            whole_a = rm.get_configuration_from_actuated_joints(
                body_actuated_joint_values=ep["target_body"][k][bi],
                left_hand_actuated_joint_values=ep["target_hand_left"][k][hi["left"]],
                right_hand_actuated_joint_values=ep["target_hand_right"][k][hi["right"]])
            rm.cache_forward_kinematics(whole_q)
            eef = []
            for side in ("left", "right"):
                pl = rm.frame_placement(info.hand_frame_names[side])
                eef.append(np.concatenate([pl.translation[:3], R.from_matrix(pl.rotation).as_quat(scalar_first=True)]))
            bq = ep["base_quat_wxyz"][k]
            frame = {key: v.copy() for key, v in zeros.items()}
            frame.update({
                "observation.state": whole_q.astype(np.float64),
                "observation.eef_state": np.concatenate(eef).astype(np.float64),
                "action.wbc": whole_a.astype(np.float64),
                "observation.root_orientation": bq.astype(np.float64),
                "observation.projected_gravity": compute_projected_gravity(bq).astype(np.float64),
                "observation.cpp_rotation_offset": ep["init_ref_quat"][k].astype(np.float64),
                "observation.init_base_quat": ep["init_base_quat"][k].astype(np.float64),
                "action.motion_token": ep["token"][k].astype(np.float64),
                "teleop.body_quat_w": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                "teleop.target_body_orientation": identity6.astype(np.float32),
                "teleop.left_hand_joints": ep["target_hand_left"][k][hi["left"]].astype(np.float32),
                "teleop.right_hand_joints": ep["target_hand_right"][k][hi["right"]].astype(np.float32),
                "teleop.stream_mode": np.array([0], dtype=np.int32),
                "observation.images.ego_view": np.ascontiguousarray(frames[k][..., :3]),
                "task": meta["prompt"],
            })
            exporter.add_frame(frame)
        exporter.save_episode()
        written.append(f"{mpath.parent.parent.name}/{mpath.parent.name}/{meta['episode']}")
        print(f"{mpath.parent.name} episode {meta['episode']}: {n} frames, {meta['prompt']!r}", flush=True)
    exporter.stop_video_writers() if hasattr(exporter, "stop_video_writers") else None
    (Path(args.out) / "meta" / "vla_image.json").write_text(json.dumps(policy_image.spec(), indent=1))
    print(json.dumps({"episodes": len(written), "out": args.out}))


if __name__ == "__main__":
    main()
