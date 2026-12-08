"""humanoid-sim command line.

    humanoid-sim [--solver mjwarp|kamino] <command>  Newton solver for the commands that step physics
                                                   (default: the profile's)
    humanoid-sim build-asset [--base-joints] [--ankle-compliance] [--joint-give JOINT ... | --no-joint-give]
                                                   [--load-tilt JOINT ...]
                                                   robot USD from the description (Isaac Lab image)
    humanoid-sim replay <exc-dir|bag-dir> [--period-ms PERIOD] [--base yaw|orientation|fixed] [--terrain FILE]
                                                   drive-level replay, scored against the capture;
                                                   base following the capture's IMU yaw (default), or fixed;
                                                   a rosbag2 directory is replayed from its COMMAND frames
                                                   (--window A B), with the metrics of `regress`
    humanoid-sim regress [--cases FILE] [--case ID ...] [--propose]
                                                   every sim-vs-robot case of regression/cases.yaml, pass or fail
                                                   per metric
    humanoid-sim view-replay <replay-dir> --save x.rrd   sim and real robot + every drive signal in Rerun
    humanoid-sim view-runtime <segment> [--save x.rrd]   watch a running `serve` in Rerun (read-only)
    humanoid-sim bench --num-envs N [--train]      real-time factor / throughput (Isaac Lab / Newton); --train runs
                                                   the Train-Time API scene (sensors, randomization); --runtime
                                                   the real-time host's step
    humanoid-sim serve --segment PATH [--support suspended|free] [--terrain FILE]
                                                   one robot in real time behind the runtime segment, for
                                                   Controls' plant host"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

DEFAULT_ASSETS = Path("outputs/assets")


def compile_without_precompiled_headers() -> None:
    """Have Warp compile CUDA kernels without NVRTC's precompiled header. With one, NVRTC keeps a 256 MB heap mapped
    for the process and maps it again, with the header, for every later compile; when that mapping fails ("unable to
    obtain mapped memory") Warp raises instead of compiling without the header, so a fresh kernel cache (a new
    container) could end `serve` at start. Without it a fresh cache compiles about 10% slower; a warm cache is
    unaffected. Set before any kernel is loaded; a no-op where Warp is not installed."""
    try:
        import warp
    except ImportError:
        return
    warp.config.use_precompiled_headers = False


PCH_BUILD_ATTEMPTS = 3
PCH_RETRY_DELAY_S = 2.0
_PCH_FAILURE_MARKERS = ("unable to obtain mapped memory", "kernel build failed with error code 6")


def is_precompiled_header_failure(error: BaseException) -> bool:
    """Whether a Warp kernel build failed the way a NVRTC precompiled header that cannot be mapped does."""
    text = str(error)
    return any(marker in text for marker in _PCH_FAILURE_MARKERS)


def retry_kernel_build(build, *, attempts: int = PCH_BUILD_ATTEMPTS, delay_s: float = PCH_RETRY_DELAY_S,
                       sleep=time.sleep):
    """Call build(), trying again (at most `attempts` calls in all) when it fails with the intermittent NVRTC
    precompiled-header mapping error; any other failure, and the last one, propagate. Warp builds the kernels a
    second time from scratch, which usually passes."""
    for attempt in range(1, attempts + 1):
        try:
            return build()
        except Exception as error:  # noqa: BLE001 - only the one known build failure is retried
            if attempt == attempts or not is_precompiled_header_failure(error):
                raise
            print(f"warp kernel build failed with the NVRTC precompiled header mapping error "
                  f"(attempt {attempt}/{attempts}): {error}; retrying in {delay_s:g} s", file=sys.stderr, flush=True)
            sleep(delay_s)


def _usd(args, *, base_joints: bool = False) -> Path:
    if args.usd:
        return Path(args.usd)
    from humanoid_sim.model.asset import asset_dir, load_profile
    from humanoid_sim.model.description import Description

    out = asset_dir(Description.load(args.robot), load_profile(args.robot), Path(args.assets),
                    base_joints=base_joints)
    meta = out / "asset.json"
    if not meta.exists():
        flag = " --base-joints" if base_joints else ""
        raise SystemExit(f"asset {out} is not built for this description and profile; "
                         f"run `humanoid-sim build-asset{flag}` in the Isaac Lab image")
    return out / json.loads(meta.read_text())["usd"]


def cmd_build_asset(args) -> int:
    from humanoid_sim.model.asset import build_asset, load_profile
    from humanoid_sim.model.description import Description
    from humanoid_sim.transmissions.compliance import resolve_give, resolve_tilt

    desc = Description.load(args.robot)
    if args.no_joint_give and args.joint_give:
        raise SystemExit("build-asset: --no-joint-give and --joint-give exclude each other")
    profile = load_profile(args.robot)
    give = () if args.no_joint_give else resolve_give(desc, args.joint_give) if args.joint_give else None  # None: the profile's
    tilt = resolve_tilt(desc, profile, args.load_tilt) if args.load_tilt else ()
    usd = build_asset(desc, profile, Path(args.assets), force=args.force,
                      base_joints=args.base_joints, ankle_compliance=args.ankle_compliance, joint_give=give,
                      load_tilt=tilt)
    print(usd)
    return 0


def cmd_replay(args) -> int:
    from humanoid_sim.replay.regress_cli import is_bag, replay_bag

    if is_bag(args.capture):
        args.base = args.base or "orientation"
        return replay_bag(args, _usd(args, base_joints=True))
    args.base = args.base or "yaw"
    import numpy as np

    from humanoid_sim.model.asset import plant_identity
    from humanoid_sim.model.description import Description
    from humanoid_sim.replay.coordinates import CaptureCoordinates
    from humanoid_sim.replay.effort import effort_config
    from humanoid_sim.replay.exc import ExcitationCapture
    from humanoid_sim.replay.inertial import acceleration_config
    from humanoid_sim.replay.replay import replay
    from humanoid_sim.sim import SimCore

    desc = Description.load(args.robot)
    coordinates = CaptureCoordinates.load(args.capture_coordinates, desc) if args.capture_coordinates else None
    cap = ExcitationCapture(Path(args.capture), coordinates=coordinates)
    acceleration = acceleration_config(args)
    effort = effort_config(args)
    moving = args.base != "fixed"
    usd = _usd(args, base_joints=moving)
    terrain = _terrain(args)
    sim = SimCore(usd, device=args.device, robot=args.robot,
                  period_ns=None if args.period_ms is None else int(round(args.period_ms * 1e6)),
                  fixed_base=not moving, base_joints=moving, solver=args.solver, integrator=args.integrator,
                  self_collision=False if args.no_self_collision else None, contacts=acceleration is not None,
                  terrain=terrain)
    period_ns = sim.period_ns
    t = time.time()
    res = replay(cap, sim, duration_s=args.duration, base_motion=args.base if moving else None,
                 demand_delay_ns=int(round(args.demand_delay_ms * 1e6)), base_acceleration=acceleration, effort=effort,
                 solver_gains=args.solver_gains)
    wall = time.time() - t
    integrator = sim.integrator
    delay = f"_demand{args.demand_delay_ms:+g}ms" if args.demand_delay_ms else ""
    selfcol = "_noselfcol" if args.no_self_collision else ""
    gains = "" if args.solver_gains == "capture" else f"_gains-{args.solver_gains}"
    out = Path(args.out) / (f"{cap.dataset_id}_{sim.solver}_{integrator}_{period_ns // 1000}us_base-{args.base}"
                            f"{delay}{selfcol}{gains}")
    if acceleration is not None or effort is not None or coordinates is not None:
        out = out / "explicit-inputs"
        if out.exists():
            raise ValueError(f"replay output already exists: {out}")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "trace.npz", t_ns=res.t_ns, demand=res.demand,
                        **{f"sim_{k}": v for k, v in res.sim.items()}, **{f"real_{k}": v for k, v in res.real.items()},
                        **{f"motion_{k}": v for k, v in res.motion.items()},
                        **{f"effort_{k}": v for k, v in res.effort.items()})
    summary = {"dataset_id": cap.dataset_id, "name": cap.name, "period_ns": period_ns,
               "physics": f"isaaclab/{sim.solver}", "device": args.device, "integrator": integrator, "base": args.base,
               "self_collision": not args.no_self_collision and bool(sim.profile["physics"]["self_collision"]),
               "terrain": None if terrain is None else terrain.describe(),
               **plant_identity(sim, usd),
               "wall_s": wall,
               "sim_s": len(res.t_ns) * period_ns / 1e9, "drives": res.drives,
               "rms_position_rad": res.rms("position"), "rms_velocity_rad_s": res.rms("velocity"),
               "rms_torque_nm": res.rms("torque"), "tracking_rms_rad": res.tracking_rms(), **res.meta}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("dataset_id", "period_ns", "wall_s", "sim_s")}))
    for d in res.drives:
        print(f"{d:22s} {summary['rms_position_rad'][d] * 1e3:7.2f} mrad  (real-demand "
              f"{summary['tracking_rms_rad'][d] * 1e3:6.2f})")
    return 0


def cmd_regress(args) -> int:
    from humanoid_sim.replay.regress_cli import regress

    return regress(args, None if args.propose else _usd(args, base_joints=True))


def cmd_view_runtime(args) -> int:
    from humanoid_sim.runtime.view import view_runtime

    frames = view_runtime(args.segment, _usd(args), rrd=args.save, connect=args.connect, fps=args.fps,
                          seconds=args.seconds, wait_s=args.wait, robot=args.robot, draw=args.draw,
                          detail=args.detail)
    print(f"{frames} frames" + (f" -> {args.save}" if args.save else ""))
    return 0


def cmd_view_replay(args) -> int:
    from humanoid_sim.replay.view import view_replay

    view_replay(Path(args.trace), _usd(args), args.save, fps=args.fps, robot=args.robot, connect=args.connect)
    if args.save:
        print(args.save)
    return 0


def cmd_bench(args) -> int:
    if args.runtime:
        from humanoid_sim.bench.runner import run_runtime_bench

        print(json.dumps(run_runtime_bench(args, _usd(args), scene=_scene(args), objects=_objects(args),
                                                         collision=_collision(args)), indent=1))
        return 0
    if args.train:
        from humanoid_sim.bench.train import run_train_bench

        print(json.dumps(run_train_bench(args, _usd(args), scene=_scene(args), objects=_objects(args),
                                                       collision=_collision(args)), indent=1))
        return 0
    from humanoid_sim.bench.runner import run_bench

    print(json.dumps(run_bench(args, _usd(args), scene=_scene(args), objects=_objects(args),
                                 collision=_collision(args)), indent=1))
    return 0


def _revision() -> str:
    import subprocess

    try:
        return subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


ROOM_REPLACES = ("scene", "collision", "spawn", "scan_mesh", "scan_texture", "scan_floor_texture", "gantry", "splat",
                 "lights")  # the separate room inputs a --room file holds


def _room(args, *, files: bool = False):
    """The room of ``--room`` at its ``--spawn-at`` point (default: the room's), or None. A room replaces the
    separate room inputs. With ``files`` its scan's and splat's files are checked against their digests."""
    if getattr(args, "room", None) is None:
        if getattr(args, "spawn_at", None) is not None:
            raise SystemExit("--spawn-at names a spawn point of a --room")
        return None
    given = [f"--{name.replace('_', '-')}" for name in ROOM_REPLACES if getattr(args, name, None) is not None]
    if given:
        raise SystemExit(f"--room holds the room: no {', '.join(given)} with it")
    cached = getattr(args, "_room_loaded", None)
    if cached is None or cached[1] != files:
        from humanoid_sim.world.room import Room

        try:
            args._room_loaded = Room.load(args.room, args.spawn_at, files=files), files
        except ValueError as e:
            raise SystemExit(str(e)) from None
    return args._room_loaded[0]


def _scene(args):
    """The static boxes of ``--scene`` (or of the ``--room``) with ``--spawn`` at the world origin, or None."""
    if (room := _room(args)) is not None:
        return room.boxes
    if args.scene is None:
        if args.spawn is not None or getattr(args, "scan_mesh", None) is not None:
            raise SystemExit("--spawn and --scan-* go with a --scene")
        return None
    from humanoid_sim.world.boxes import StaticBoxes
    from humanoid_sim.world.scan import ScanFiles

    scan = getattr(args, "scan_mesh", None)
    if (scan is None) != (getattr(args, "scan_texture", None) is None):
        raise SystemExit("--scan-mesh and --scan-texture go together")
    if scan is None and getattr(args, "scan_floor_texture", None) is not None:
        raise SystemExit("--scan-floor-texture comes with --scan-mesh and --scan-texture")
    files = None if scan is None else ScanFiles.of(scan, args.scan_texture, args.scan_floor_texture)
    return StaticBoxes.load(args.scene, args.spawn or (0.0, 0.0), scan=files)


def _collision(args):
    """The convex pieces of ``--collision`` (or of the ``--room``) with ``--spawn`` at the world origin, or None."""
    if (room := _room(args)) is not None:
        return room.hulls
    if getattr(args, "collision", None) is None:
        return None
    if args.scene is None and args.spawn is None:
        raise SystemExit("--collision is a room's: give its --spawn (and its --scene for rays and drawing)")
    from humanoid_sim.world.hulls import StaticHulls

    return StaticHulls.load(args.collision, args.spawn or (0.0, 0.0))


def _add_scene_args(parser) -> None:
    parser.add_argument("--scene", default=None, help="static boxes (walls, furniture) around the robot: an .npz as "
                        "world/boxes.py describes, such as Controls' hangar_proxy.npz")
    parser.add_argument("--collision", default=None, help="the room's collision as convex pieces fitted to its scan "
                        "(an .npz as world/hulls.py describes); the --scene boxes then stay for rays and drawing only")
    parser.add_argument("--spawn", nargs=2, type=float, default=None, metavar=("X", "Y"),
                        help="the scene point (m) the robot starts at, placed at the world origin (default 0 0)")
    parser.add_argument("--room", default=None, help="a whole room in one USD file (world/room.py, `room-usd`): its "
                        "collision, scan, splat, lights, gantry and named spawn points, in place of the separate "
                        "room options")
    parser.add_argument("--spawn-at", default=None, metavar="NAME",
                        help="the --room's spawn point to start at (default: the room's default); it gives the yaw and "
                             "the pose, which --pose overrides")


def _terrain(args):
    """The terrain of ``--terrain`` (a heights ``.npz`` or a tile-spec ``.json``, world/terrain_io.py), or None."""
    if args.terrain is None:
        return None
    from humanoid_sim.world.terrain_io import load_terrain

    return load_terrain(args.terrain)


def _add_terrain_arg(parser) -> None:
    parser.add_argument("--terrain", default=None, help="a heightfield in place of the flat ground, built as training "
                        "builds its terrain: an .npz of heights or a .json of tiles, as world/terrain_io.py describes")


def _add_objects_arg(parser) -> None:
    parser.add_argument("--objects", default=None, help="bodies on scripted paths and free bodies to push (JSON, "
                        "world/objects.py's WorldObjects.load), in the world frame; none by default")


def _objects(args):
    """The objects of ``--objects``, or None."""
    if args.objects is None:
        return None
    from humanoid_sim.world.objects import WorldObjects

    return WorldObjects.load(args.objects)


def _gantry(args):
    """The crane of ``--gantry`` (or of the ``--room``), placed with ``--spawn`` like the scene, or None."""
    if (room := _room(args)) is not None:
        return room.gantry
    if args.gantry is None:
        return None
    from humanoid_sim.world.trolley import GantryRig

    return GantryRig.load(args.gantry).placed(tuple(args.spawn or (0.0, 0.0)))


def cmd_serve(args) -> int:
    from humanoid_sim.runtime.host import EXIT_CLIENT_LOST, EXIT_DETACHED, RuntimeHost

    if args.truth_every is not None and (args.truth_every < 1 or (args.trajectory and args.truth_every != 1)):
        raise SystemExit("--truth-every must be at least 1, and 1 with --trajectory (it records every step)")
    usd, scene, gantry, terrain, objects = _usd(args), _scene(args), _gantry(args), _terrain(args), _objects(args)
    host = retry_kernel_build(lambda: RuntimeHost(
        args.segment, usd, device=args.device, robot=args.robot, solver=args.solver,
        support=args.support, pose=args.pose, scene=scene, gantry=gantry, terrain=terrain, objects=objects,
        collision=_collision(args), room=_room(args),
        client_timeout_ns=int(args.client_timeout_ms * 1_000_000), seed=args.seed,
        sim_revision=_revision(),
        truth_every=args.truth_every or (1 if args.trajectory else 5), trajectory=args.trajectory,
        extra_rig=args.sensors))
    try:
        while True:
            print(json.dumps({"segment": str(args.segment), "session_id": host.session_id, "ready": True}),
                  flush=True)
            code = host.run(max_steps=args.max_steps)
            print(json.dumps(host.status() | {"exit": code}), flush=True)
            if not (args.persist and code in (EXIT_CLIENT_LOST, EXIT_DETACHED)):
                break
            host.new_session()
    finally:
        host.close()
    return 0 if code == EXIT_DETACHED else code


def _camera_effects(text: str) -> tuple[str, ...]:
    from humanoid_sim.sensors.imaging import parse_effects

    try:
        return parse_effects(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _add_camera_effect_args(parser) -> None:
    parser.add_argument("--camera-effects", type=_camera_effects, default=(),
                        help="the cameras' effects (comma-separated, or all): exposure (time, gain, the device's auto "
                             "exposure) and noise (shot and read; sensors/imaging.py), latency and drops (each frame's "
                             "arrival and losses; sensors/delivery.py); default: the RTX render, delivered at once")
    parser.add_argument("--camera-latency-ms", nargs="+", type=float, default=None, metavar="MS",
                        help="every camera's frame latency in place of its rig's: one value, or LOW HIGH drawn "
                             "uniformly per frame (needs the latency effect)")
    parser.add_argument("--camera-drop-probability", type=float, default=None, metavar="P",
                        help="every camera's chance of losing a frame in place of its rig's (needs the drops effect)")


def _camera_delivery(args) -> dict:
    """The session's camera delivery overrides from ``--camera-latency-ms`` and ``--camera-drop-probability``."""
    from humanoid_sim.sensors.delivery import check_overrides, latency_from_ms

    latency = latency_from_ms(args.camera_latency_ms)
    check_overrides(args.camera_effects, latency, args.camera_drop_probability)
    return {"camera_latency_ns": latency, "camera_drop_probability": args.camera_drop_probability}


def cmd_render_runtime(args) -> int:
    from humanoid_sim.runtime.render import render_runtime
    from humanoid_sim.runtime.render_workers import render_runtime_workers
    from humanoid_sim.sensors.session import SessionCfg

    cfg = SessionCfg(robot=args.robot, sensors=args.sensors, splat=args.splat, splat_intensity=args.splat_intensity,
                     scan_mesh=args.scan_mesh, lights=args.lights, cameras=not args.no_cameras,
                     lidar=not args.no_lidar, feeds=args.feeds, lidar_domain=args.lidar_domain, rrd=args.rrd, images=args.images,
                     depth_noise=args.depth_noise, camera_effects=args.camera_effects, **_camera_delivery(args),
                     device=args.device, assets=args.assets)
    render = render_runtime if args.combined else render_runtime_workers
    render(args.segment, cfg, seconds=args.seconds, wait_s=args.wait, summary=args.summary, window=args.window)
    return 0


def cmd_render_trajectory(args) -> int:
    from humanoid_sim.runtime.offline import render_trajectory
    from humanoid_sim.runtime.trajectory import read_header
    from humanoid_sim.sensors.session import SessionCfg

    _room(args, files=True)  # checks a --room before Kit starts
    cfg = SessionCfg(robot=read_header(args.trajectory)["robot"], sensors=args.sensors, scene=args.scene,
                     room=args.room, spawn=args.spawn_at,
                     spawn_m=tuple(args.spawn or (0.0, 0.0)), splat=args.splat, splat_intensity=args.splat_intensity,
                     scan_mesh=args.scan_mesh, lights=args.lights, cameras=not args.no_cameras,
                     lidar=not args.no_lidar, camera_effects=args.camera_effects, **_camera_delivery(args),
                     device=args.device, assets=args.assets)
    render_trajectory(args.trajectory, cfg, args.out, start_s=args.start, end_s=args.end, window=args.window)
    return 0


def cmd_export_truth(args) -> int:
    from humanoid_sim.model.description import Description
    from humanoid_sim.model.frames import frame_poses, write_tum
    from humanoid_sim.runtime.trajectory import Trajectory

    traj = Trajectory.load(args.trajectory)
    desc = Description.load(traj.robot)
    if traj.header["description_digest"] != desc.digest:
        raise SystemExit(f"the trajectory was recorded on another description of {desc.robot} than this one")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for frame in args.frames:
        write_tum(frame_poses(traj, desc.urdf_path, frame, welded=desc.unactuated_joints), out / f"{frame}.tum")
    print(json.dumps({"frames": args.frames, "out": str(out), "records": len(traj.records)}))
    return 0


def cmd_room_usd(args) -> int:
    from humanoid_sim.sensors.lights import Lighting
    from humanoid_sim.world.boxes import StaticBoxes
    from humanoid_sim.world.hulls import StaticHulls
    from humanoid_sim.world.room import Room, SpawnPoint, write_room
    from humanoid_sim.world.scan import ScanFiles
    from humanoid_sim.world.trolley import GantryRig

    if (args.scan_mesh is None) != (args.scan_texture is None) or (
            args.scan_floor_texture is not None and args.scan_mesh is None):
        raise SystemExit("--scan-mesh and --scan-texture go together, and --scan-floor-texture with them")
    spawns = []
    for name, x, y, yaw, pose in args.spawn_point:
        try:
            spawns.append(SpawnPoint(name, (float(x), float(y)), float(yaw), pose))
        except ValueError as e:
            raise SystemExit(f"--spawn-point {name}: {e}") from None
    scan = None if args.scan_mesh is None else ScanFiles.of(args.scan_mesh, args.scan_texture, args.scan_floor_texture)
    try:
        out = write_room(args.out, spawns, default_spawn=args.default_spawn,
                         boxes=None if args.boxes is None else StaticBoxes.load(args.boxes),
                         hulls=None if args.collision is None else StaticHulls.load(args.collision), scan=scan,
                         splat=args.splat, lighting=None if args.lights is None else Lighting.load(args.lights),
                         gantry=None if args.gantry is None else GantryRig.load(args.gantry))
        room = Room.load(out)  # read back: every spawn point clear of the collision
        for name in room.spawns:
            Room.load(out, name, files=False)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    print(json.dumps(room.describe(), indent=1))
    return 0


def cmd_splat_usd(args) -> int:
    from humanoid_sim.world.splat import convert

    spawn = (0.0, 0.0) if args.spawn is None else tuple(args.spawn)
    print(json.dumps(convert(args.ply, args.out, spawn_m=spawn, sh_degree=args.sh_degree, half=args.half,
                             parts=args.parts, crop_boxes=args.crop), indent=1))
    return 0










def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="humanoid-sim", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--robot", default="ethrc_v1")
    p.add_argument("--solver", default=None, help="Newton solver: mjwarp or kamino (default: the profile's)")
    p.add_argument("--assets", default=str(DEFAULT_ASSETS))
    p.add_argument("--usd", default=None, help="robot USD (default: the asset built for this description and profile)")
    sub = p.add_subparsers(dest="command")

    b = sub.add_parser("build-asset")
    b.add_argument("--force", action="store_true")
    b.add_argument("--base-joints", action="store_true",
                   help="the variant with yaw/pitch/roll joints above the base, for replays with a moving base")
    b.add_argument("--ankle-compliance", action="store_true",
                   help="the variant with a spring between each ankle crank drive and its crank arm (physics."
                        "ankle_compliance gives its stiffness and damping)")
    b.add_argument("--joint-give", nargs="+", metavar="JOINT",
                   help="a spring between each named drive joint's encoder side and its link: joint names or regexes "
                        "over them, in place of the profile's model.joint_give (physics.joint_give, else the "
                        "description, gives the stiffness and damping)")
    b.add_argument("--no-joint-give", action="store_true",
                   help="the variant without joint give (build_asset(joint_give=())), for a plant without it")
    b.add_argument("--load-tilt", nargs="+", metavar="JOINT",
                   help="the variant with a tilt behind each named leg joint that the leg's vertical load sets: joint "
                        "names or regexes over the leg's 1:1 drive joints (physics.load_tilt gives the joint's "
                        "gains and the nominal angle; the plant's load_tilt_* knobs the per-env values); a named joint "
                        "has no joint give (one compliance per joint), and the build says which it dropped")
    b.set_defaults(func=cmd_build_asset)

    r = sub.add_parser("replay")
    r.add_argument("capture")
    r.add_argument("--period-ms", type=float, default=None, help="physics period (default: the profile's)")
    r.add_argument("--no-self-collision", action="store_true",
                   help="no collisions between the robot's own bodies (a diagnostic: the profile's setting is what a "
                        "deployable plant runs)")
    r.add_argument("--integrator", default=None)
    r.add_argument("--device", default="cuda:0", help="cuda:N, or cpu (Warp's CPU device: slow)")
    r.add_argument("--duration", type=float, default=None)
    r.add_argument("--base", choices=("yaw", "orientation", "fixed"), default=None,
                   help="base yaw or full orientation from the capture's IMU (asset built with --base-joints), "
                        "or a fixed base (default: yaw; orientation for a bag)")
    r.add_argument("--window", nargs=2, type=float, default=None, metavar=("START", "END"),
                   help="a bag: the seconds after the bag's start to replay and score (default: from its first "
                        "complete COMMAND frame to the end)")
    r.add_argument("--warmup", type=float, default=2.0,
                   help="a bag: seconds replayed before the window, so the start-up transient is not scored")
    r.add_argument("--demand-delay-ms", type=float, default=0.0,
                   help="apply each recorded demand this much after its stamp (negative: before)")
    r.add_argument("--solver-gains", choices=("capture", "baseline"), default="capture",
                   help="the solver PD's gains: the capture's own (default), or the description's baseline with the "
                        "capture's gains target-shaped on top, as the training plant runs by default")
    r.add_argument("--out", default="outputs/replay")
    from humanoid_sim.replay.effort import add_effort_args
    from humanoid_sim.replay.inertial import add_acceleration_args

    add_acceleration_args(r)
    add_effort_args(r)
    r.add_argument("--capture-coordinates")
    _add_terrain_arg(r)
    r.set_defaults(func=cmd_replay)

    g = sub.add_parser("regress", help="every sim-vs-robot case on the recorded bags: pass or fail per metric")
    g.add_argument("--cases", default="regression/cases.yaml")
    g.add_argument("--case", nargs="+", default=None, help="only these case ids")
    g.add_argument("--recordings", default=None,
                   help="the directory the cases' bag paths are under (default: $HUMANOID_SIM_RECORDINGS, else "
                        "../../data/recordings)")
    g.add_argument("--propose", action="store_true",
                   help="rewrite the cases' bands from the robot's values and the file's tolerances (no sim)")
    g.add_argument("--period-ms", type=float, default=None, help="physics period (default: the profile's)")
    g.add_argument("--integrator", default=None)
    g.add_argument("--device", default="cuda:0")
    g.add_argument("--out", default="outputs/regress")
    g.set_defaults(func=cmd_regress)

    v = sub.add_parser("view-replay", help="Rerun recording of a replay: sim and real robot, all drive signals")
    v.add_argument("trace", help="replay output directory (trace.npz + summary.json)")
    v.add_argument("--save", default=None, help="write an .rrd file instead of spawning a viewer")
    v.add_argument("--connect", default=None, help="stream to a running viewer, e.g. rerun+http://127.0.0.1:9876/proxy")
    v.add_argument("--fps", type=float, default=50.0)
    v.set_defaults(func=cmd_view_replay)

    vr = sub.add_parser("view-runtime", help="watch a running `serve` in Rerun: the robot and its signals (read-only)")
    vr.add_argument("segment", help="the segment file `serve --segment` publishes")
    vr.add_argument("--save", default=None, help="write an .rrd file instead of spawning a viewer")
    vr.add_argument("--connect", default=None, help="stream to a running viewer, e.g. rerun+http://127.0.0.1:9876/proxy")
    vr.add_argument("--fps", type=float, default=30.0, help="frames read from the segment per second")
    vr.add_argument("--seconds", type=float, default=None, help="stop after this long (default: until the server goes)")
    vr.add_argument("--wait", type=float, default=60.0,
                    help="seconds to wait for the segment to appear (the next session of a --persist host is "
                         "followed if it starts within 10 s)")
    vr.add_argument("--draw", choices=("scan", "boxes"), default=None,
                    help="the host's scene as its textured scan or its boxes (default: the scan when it has one)")
    vr.add_argument("--detail", choices=("full", "live"), default=None,
                    help="the scan's detail (default: full with --save, live otherwise)")
    vr.set_defaults(func=cmd_view_runtime)

    rr_ = sub.add_parser("render-runtime", help="the rig's RTX cameras and lidars on a running `serve`, published as "
                         "Controls reads them (Isaac Sim image, RTX GPU; read-only)")
    rr_.add_argument("segment", help="the segment file `serve --segment` publishes")
    rr_.add_argument("--sensors", default=None, help="an extra rig whose sensors join the robot's (e.g. g1-cameras)")
    rr_.add_argument("--splat", default=None, help="the room's Gaussian splat as USD (`splat-usd`), for the cameras")
    rr_.add_argument("--splat-intensity", type=float, default=1.0, help="scale the splat's emission")
    rr_.add_argument("--scan-mesh", default=None,
                     help="the room's scan (OBJ) for the lidar (default: the host's, when readable here); added only "
                          "with a lidar, so without --splat --no-lidar changes the cameras' depth")
    rr_.add_argument("--lights", default=None,
                     help="the room's lighting (JSON): ceiling lights in the scan's frame (placed with the host's "
                          "spawn), dome intensity and colour temperature, the ambient light, a sun")
    rr_.add_argument("--no-cameras", action="store_true")
    rr_.add_argument("--no-lidar", action="store_true")
    rr_.add_argument("--combined", action="store_true",
                     help="render cameras and lidar in one Kit process instead of independent workers")
    rr_.add_argument("--depth-noise", action="store_true",
                     help="the stereo cameras' depth errors (noise, occlusion and texture holes); off: exact depth")
    _add_camera_effect_args(rr_)
    rr_.add_argument("--feeds", default=None, help="camera feed root (ethrc-camera-sim-feed/v1)")
    rr_.add_argument("--lidar-domain", type=int, default=None, help="publish the Mid-360 on Unitree's DDS domain")
    rr_.add_argument("--rrd", default=None)
    rr_.add_argument("--images", default=None, help="save every stream's first and last frame here (PNG)")
    rr_.add_argument("--summary", default=None, help="write the summary here (JSON)")
    rr_.add_argument("--device", default="cuda:0")
    rr_.add_argument("--seconds", type=float, default=None, help="stop after this long (default: until the server goes)")
    rr_.add_argument("--wait", type=float, default=60.0, help="seconds to wait for the segment to appear")
    rr_.add_argument("--window", action="store_true",
                     help="show Kit's window and viewport on $DISPLAY (e.g. a VNC display) instead of headless")
    rr_.set_defaults(func=cmd_render_runtime)

    rt = sub.add_parser("render-trajectory", help="render the rig's RTX cameras and lidars along a `serve --trajectory` "
                        "recording at their nominal rates, stamped in plant time, into a dataset directory "
                        "(Isaac Sim image, RTX GPU)")
    rt.add_argument("trajectory", help="the file `serve --trajectory` wrote")
    rt.add_argument("--out", required=True, help="the dataset directory")
    rt.add_argument("--sensors", default=None, help="an extra rig whose sensors join the robot's (e.g. g1-cameras)")
    _add_scene_args(rt)
    rt.add_argument("--splat", default=None, help="the room's Gaussian splat as USD (`splat-usd`), for the cameras")
    rt.add_argument("--splat-intensity", type=float, default=1.0)
    rt.add_argument("--scan-mesh", default=None, help="the room's scan (OBJ) for the lidar (default: the host's)")
    rt.add_argument("--lights", default=None,
                    help="the room's lighting (JSON): ceiling lights, dome intensity and colour temperature, the "
                         "ambient light, a sun")
    rt.add_argument("--no-cameras", action="store_true")
    rt.add_argument("--no-lidar", action="store_true")
    _add_camera_effect_args(rt)
    rt.add_argument("--start", type=float, default=None, help="first plant time to render (s)")
    rt.add_argument("--end", type=float, default=None, help="last plant time to render (s)")
    rt.add_argument("--device", default="cuda:0")
    rt.add_argument("--window", action="store_true", help="show Kit's window instead of headless")
    rt.set_defaults(func=cmd_render_trajectory)

    et = sub.add_parser("export-truth", help="ground-truth world poses of description frames along a recording, one "
                        "TUM file (t x y z qx qy qz qw) per frame")
    et.add_argument("trajectory")
    et.add_argument("--frames", nargs="+", required=True, metavar="LINK",
                    help="description links, e.g. the rig's sensor frames")
    et.add_argument("--out", required=True)
    et.set_defaults(func=cmd_export_truth)

    be = sub.add_parser("bench")
    be.add_argument("--num-envs", type=int, default=1)
    be.add_argument("--steps", type=int, default=1000)
    be.add_argument("--device", default="cuda:0")
    be.add_argument("--integrator", default=None)
    be.add_argument("--period-ms", type=float, default=None,
                    help="physics period for --train (default: the profile's); must divide the 20 ms policy period")
    be.add_argument("--no-self-collision", action="store_true")
    be.add_argument("--tilt", nargs=2, type=float, metavar=("ANGLE_RAD", "SATURATION_N"), default=None,
                    help="for --train on an asset with load tilt (--usd): the nominal angle and saturation load; the "
                         "workload then draws both per env around them")
    be.add_argument("--train", action="store_true", help="Train-Time API scene: RobotPlant, IMU, contacts")
    be.add_argument("--runtime", action="store_true", help="the real-time host's whole step, unpaced")
    _add_scene_args(be)
    _add_objects_arg(be)
    be.set_defaults(func=cmd_bench)

    sv = sub.add_parser("serve", help="one robot in real time behind the runtime segment")
    sv.add_argument("--segment", required=True, help="segment file (on a volume shared with the plant host)")
    sv.add_argument("--support", choices=("suspended", "free"), default="suspended",
                    help="suspended hangs it from the lab gantry's harness cable; free stands it on the ground (gantry by command)")
    sv.add_argument("--pose", choices=("home", "standing"), default=None,
                    help="the pose every session starts in (default: the profile's poses.start)")
    sv.add_argument("--device", default="cuda:0")
    sv.add_argument("--client-timeout-ms", type=float, default=500.0,
                    help="end the session when an attached client's demands are this old")
    sv.add_argument("--truth-every", type=int, default=None, help="publish the truth every this many steps (and after "
                    "every command); default 5, or 1 with --trajectory; 1 for test oracles that track maxima")
    sv.add_argument("--trajectory", default=None, metavar="FILE", help="record the truth of every step to FILE (base "
                    "pose and twist, joints, gantry hook; plant time in ns): the run's ground truth and what "
                    "`render-trajectory` renders the sensors from")
    sv.add_argument("--sensors", default=None, help="an extra rig (e.g. g1-cameras) whose IMUs are simulated besides "
                    "the body IMU: declared in the descriptor's extra_imus and, with --trajectory, recorded as "
                    "FILE.<name>.imu")
    sv.add_argument("--persist", action="store_true", help="when a client detaches or is lost, reset the robot "
                    "and serve the next client on a new session, until stopped")
    sv.add_argument("--max-steps", type=int, default=None, help="periods per session")
    sv.add_argument("--seed", type=int, default=0)
    _add_scene_args(sv)
    _add_objects_arg(sv)
    sv.add_argument("--scan-mesh", default=None, help="with --scene: the room's textured scan (an OBJ), for viewers "
                    "only; the descriptor names it and its digest")
    sv.add_argument("--scan-texture", default=None, help="the scan's texture (PNG)")
    sv.add_argument("--scan-floor-texture", default=None, help="the scan's floor seen from above (PNG), drawn over "
                    "the scene file's floor_corners")
    _add_terrain_arg(sv)
    sv.add_argument("--gantry", default=None, help="a gantry crane over the scene (JSON, world/trolley.py's "
                    "GantryRig, in the scene file's frame): MOVE_GANTRY moves it, a hoist rope hangs from it")
    sv.set_defaults(func=cmd_serve)

    sp = sub.add_parser("splat-usd", help="convert a 3D Gaussian Splatting PLY (a scanned room) to a USD splat for "
                        "cameras to render, placed like the room's boxes")
    sp.add_argument("ply")
    sp.add_argument("out", help="the USD file to write (.usdc for a large splat)")
    sp.add_argument("--spawn", nargs=2, type=float, default=None, metavar=("X", "Y"),
                    help="the scene point (m) placed at the world origin, as for --scene (default 0 0)")
    sp.add_argument("--parts", default=None, help="JSON: part names to boxes in the PLY's frame ({center, half, "
                    "yaw}); each part is written as a prim of its own that a renderer moves, 'drop' boxes are cut")
    sp.add_argument("--crop", default=None, help="JSON: a list of boxes in the PLY's frame ({center, half, yaw}); "
                    "only the Gaussians in one of them are kept, before --parts cuts its parts")
    sp.add_argument("--sh-degree", type=int, default=None, help="keep spherical harmonics up to this degree "
                    "(default: all the PLY has; 0 keeps each Gaussian's base colour only)")
    sp.add_argument("--half", action="store_true", help="store the coefficients as half floats")
    sp.set_defaults(func=cmd_splat_usd)

    ro = sub.add_parser("room-usd", help="write a whole room as one USD file (world/room.py) from its separate files, "
                        "all in the room's (the scan's) frame, for --room")
    ro.add_argument("out", help="the room file to write (.usda)")
    ro.add_argument("--spawn-point", nargs=5, action="append", required=True,
                    metavar=("NAME", "X", "Y", "YAW", "POSE"),
                    help="a point the robot can start at (m, rad, in the room's frame) and its pose (home or "
                         "standing); repeat for more")
    ro.add_argument("--default-spawn", default=None, metavar="NAME", help="the spawn point used when none is named "
                    "(default: the first)")
    ro.add_argument("--boxes", default=None, help="static boxes (.npz, world/boxes.py)")
    ro.add_argument("--collision", default=None, help="convex collision pieces (.npz, world/hulls.py); the boxes then "
                    "stay for rays and drawing only")
    ro.add_argument("--scan-mesh", default=None, help="the room's textured scan (OBJ)")
    ro.add_argument("--scan-texture", default=None, help="the scan's texture (PNG)")
    ro.add_argument("--scan-floor-texture", default=None, help="the scan's floor seen from above (PNG)")
    ro.add_argument("--splat", default=None, help="the room's splat, written by `splat-usd` without --spawn")
    ro.add_argument("--lights", default=None, help="the room's lighting (JSON, sensors/lights.py)")
    ro.add_argument("--gantry", default=None, help="the gantry crane (JSON, world/trolley.py's GantryRig)")
    ro.set_defaults(func=cmd_room_usd)

    args = p.parse_args(argv)
    if args.command is None:
        p.print_help()
        return 0
    compile_without_precompiled_headers()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
