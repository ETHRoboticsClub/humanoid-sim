"""A robot standing among a scene's static boxes, recorded to Rerun: for looking at a robot in a room such as Controls'
hangar, drawn as its photo-textured scan or as its boxes.

    H=<controls>/ros2_ws/src/sim/ethrc_sim/environments/hangar
    python examples/scene_stand.py --scene $H/hangar_proxy.npz --spawn -4.42 3.48 \\
        --scan-mesh $H/hangar_visual.obj --scan-texture $H/hangar_visual.png --scan-floor-texture $H/hangar_floor.png \\
        --seconds 6 --rrd outputs/hangar_v1_scan.rrd
    python examples/scene_stand.py --robot g1_29dof_with_hand_rev_1_0 --fixed-base --scene $H/hangar_proxy.npz \\
        --spawn -4.42 3.48 --scan-mesh ... --rrd outputs/hangar_g1_scan_fixed_base.rrd

The robot starts at the spawn point (the world origin) in its home pose on a free base (or a welded one with
`--fixed-base`) and holds it at the baseline gains. The recording shows the robot and the scan with its floor (or,
without the scan or with `--draw boxes`, the boxes on the ground), at `--detail full` (every triangle and the whole
texture, about 150 MB for the hangar) or `live` (about 3 MB). `-4.42 3.48` is Controls' `HANGAR_SPAWN`
(`ethrc_sim/environments.py`), open floor 1.35 m from the nearest box. Runs in the Isaac Lab image (Warp's CPU
device works, slowly).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--robot", default="ethrc_v1")
    p.add_argument("--room", default=None, help="a whole room (USD, src/humanoid_sim/world/room.py) in place of the "
                   "scene, collision, spawn and scan options: the robot starts at its --spawn-at point, turned and "
                   "posed as the point says")
    p.add_argument("--spawn-at", default=None, metavar="NAME", help="the room's spawn point (default: its default)")
    p.add_argument("--scene", default=None, help="static boxes, an .npz as src/humanoid_sim/world/boxes.py describes")
    p.add_argument("--collision", default=None, help="the room's convex collision pieces (world/hulls.py); the boxes "
                   "then do not collide")
    p.add_argument("--spawn", nargs=2, type=float, default=(0.0, 0.0), metavar=("X", "Y"))
    p.add_argument("--seconds", type=float, default=4.0)
    p.add_argument("--fixed-base", action="store_true", help="weld the base where it starts, feet just above the floor")
    p.add_argument("--scan-mesh", default=None, help="the room's textured scan (an OBJ), drawn instead of the boxes")
    p.add_argument("--scan-texture", default=None, help="the scan's texture (PNG)")
    p.add_argument("--scan-floor-texture", default=None, help="the floor seen from above (PNG), over floor_corners")
    p.add_argument("--draw", choices=("scan", "boxes"), default=None, help="default: the scan when given")
    p.add_argument("--detail", choices=("full", "live"), default="full", help="the scan's detail")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--rrd", required=True)
    p.add_argument("--assets", default=str(REPO / "outputs" / "assets"))
    args = p.parse_args()

    from humanoid_sim.devices.demand import DriveDemand
    from humanoid_sim.model.asset import asset_dir, load_profile
    from humanoid_sim.model.description import Description
    from humanoid_sim.model.poses import STANDING_CLEARANCE_M, initial_pose
    from humanoid_sim.signals.scene import SceneRecorder
    from humanoid_sim.sim import SimCore
    from humanoid_sim.world.boxes import StaticBoxes
    from humanoid_sim.world.hulls import StaticHulls
    from humanoid_sim.world.room import Room
    from humanoid_sim.world.scan import ScanFiles

    out = asset_dir(Description.load(args.robot), load_profile(args.robot), Path(args.assets))
    usd = out / json.loads((out / "asset.json").read_text())["usd"]
    room = None
    if args.room is not None:
        if args.scene or args.collision or args.scan_mesh or tuple(args.spawn) != (0.0, 0.0):
            p.error("--room holds the scene, collision, spawn and scan")
        room = Room.load(args.room, args.spawn_at)
        scene, collision = room.boxes, room.hulls
    else:
        if args.scene is None:
            p.error("give a --scene or a --room")
        scan = None if args.scan_mesh is None else ScanFiles.of(args.scan_mesh, args.scan_texture,
                                                                  args.scan_floor_texture)
        scene = StaticBoxes.load(args.scene, args.spawn, scan=scan)
        collision = None if args.collision is None else StaticHulls.load(args.collision, args.spawn)
    print(json.dumps({"room": None if room is None else room.describe(),
                      "scene": None if scene is None else scene.describe(),
                      "collision": None if collision is None else collision.describe()}))
    pose, height = initial_pose(usd, args.robot, "home" if room is None else room.spawn.pose)
    sim = SimCore(usd, device=args.device, robot=args.robot, base_height_m=height + STANDING_CLEARANCE_M,
                  fixed_base=args.fixed_base, contacts=True, scene=scene,
                  collision=collision)
    recorder = SceneRecorder(sim.backend, usd, rrd=args.rrd, app_id="humanoid-sim scene", scene=scene, draw=args.draw,
                             detail=args.detail, gantry=sim.gantry)
    try:
        plant = sim.plant
        q = pose.to(device=plant.cfg.device, dtype=sim.joint_state()[0].dtype).unsqueeze(0)
        sim.write_joint_state(q, torch.zeros_like(q))
        if room is not None and room.spawn.yaw_rad:  # facing the spawn point's heading
            yaw = room.spawn.yaw_rad
            root = sim.backend.robot.data.root_link_pose_w.torch.clone()
            root[0, 3:] = torch.tensor([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)], device=root.device)
            sim.backend.robot.write_root_pose_to_sim_index(root_pose=root)
        hold, _, _ = plant.map.drive_state(q, torch.zeros_like(q))
        plant.submit(DriveDemand.pd(hold, plant.drive_stiffness.expand(1, -1), plant.drive_damping.expand(1, -1)),
                     torch.zeros(1, dtype=torch.long, device=hold.device))
        every = max(1, 20_000_000 // sim.period_ns)  # a frame every 20 ms
        for k in range(int(args.seconds * 1e9) // sim.period_ns):
            if k % every == 0:
                recorder.frame(sim.t_ns)
            sim.step()
        root = sim.backend.robot.data.root_link_pose_w.torch[0].tolist()
        print(json.dumps({"rrd": args.rrd, "seconds": sim.t_ns / 1e9, "root_pose_w": root}))
    finally:
        recorder.close()
        sim.close()


if __name__ == "__main__":
    main()
