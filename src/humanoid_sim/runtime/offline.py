"""Render the rig's sensors along a recorded run (``serve --trajectory``), in lockstep with plant time.

The live run has no render in its loop: the host keeps real time and writes its truth every step to a trajectory file.
This module then poses the robot at each render time (the trajectory interpolated to it) and renders the cameras and
lidars at exactly their nominal rates, as slowly as the GPU needs, into a dataset (:mod:`humanoid_sim.sensors.dataset`)
stamped in plant time. Nothing here steps physics or reads a segment, so a render is repeatable and its speed does not
change what the sensors see. Needs the Isaac Sim image (``docker/Dockerfile.kit``) on an RTX GPU.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from humanoid_sim.runtime.trajectory import Trajectory


def render_times(start_ns: int, end_ns: int, period_ns: int) -> np.ndarray:
    """Plant times ``start, start + period, ...`` up to ``end``."""
    if period_ns <= 0:
        raise ValueError("the rig has no camera or lidar to render")
    return start_ns + period_ns * np.arange((end_ns - start_ns) // period_ns + 1, dtype=np.int64)


def check_trajectory(traj: Trajectory, desc) -> list[int]:
    """The index of each of the description's joints in the trajectory's, refusing a trajectory of another robot."""
    if traj.robot != desc.robot or traj.header["description_digest"] != desc.digest:
        raise ValueError(f"the trajectory is of {traj.robot} (description {traj.header['description_digest'][:12]}), "
                         f"not of {desc.robot} ({desc.digest[:12]}): render it with the description it was recorded on")
    missing = [j for j in desc.joints if j not in traj.joints]
    if missing:
        raise ValueError(f"the trajectory lacks joints {missing}")
    return [traj.joints.index(j) for j in desc.joints]


def render_trajectory(trajectory: str | Path, cfg, out: str | Path, *, start_s: float | None = None,
                      end_s: float | None = None, window: bool = False, log=print) -> dict:
    """Render ``trajectory`` with the sensors of ``cfg`` (a :class:`~humanoid_sim.sensors.session.SessionCfg`) into the
    dataset directory ``out``. ``start_s`` / ``end_s`` bound the plant time (default: the whole run). The room's boxes
    and scan and the crane are the host's, as the trajectory's header recorded them, unless ``cfg`` names its own.
    Returns the summary. A render that produces nothing is an error.

    Kit runs inside a ``with``: Isaac Lab picks the process's exit status from the exception its context is left with,
    which ``ExitStack.close()`` would hide, ending the process with status 0 whatever went wrong."""
    from humanoid_sim.model.description import Description
    from humanoid_sim.runtime.render import host_room, host_scene
    from humanoid_sim.sensors.rtx import start_kit
    from humanoid_sim.world.trolley import GantryRig

    traj = Trajectory.load(trajectory)
    if traj.header.get("terrain"):
        raise ValueError(f"{trajectory} was recorded on a terrain; the sensor render scene has the flat ground only")
    desc = Description.load(cfg.robot)
    order = check_trajectory(traj, desc)
    if cfg.room is None and (room := host_room(traj.header.get("room"))) is not None:
        cfg = dataclasses.replace(cfg, room=room[0], spawn=room[1])
    elif cfg.room is None:
        scene, spawn, scan_mesh = host_scene(traj.header.get("scene"))
        recorded = traj.header.get("scene")
        if recorded and not cfg.scene and scene is None:
            raise ValueError(f"the recording's scene {recorded['file']} is not readable here: pass --scene (and "
                             "--spawn) or mount the file at the same path")
        cfg = dataclasses.replace(cfg, scene=cfg.scene or scene, spawn_m=cfg.spawn_m if cfg.scene else spawn,
                                  scan_mesh=cfg.scan_mesh or scan_mesh)
    host_gantry = traj.header.get("gantry")
    gantry = GantryRig.from_dict(host_gantry) if host_gantry else None
    with start_kit(cfg.device, window=window):
        return _render(traj, Path(trajectory).name, desc, order, cfg, out, start_s, end_s, gantry, log,
                       trajectory_file=Path(trajectory))


def visual_links(urdf: str | Path) -> list[str]:
    """The description's links with a visual mesh: what a ray can hit of the robot, as the asset keeps them."""
    import xml.etree.ElementTree as ET

    return sorted(link.get("name") for link in ET.parse(urdf).getroot().findall("link")
                  if link.find("visual") is not None)


def describe_sensors(writer, session, robot_links: list[str] | None = None) -> None:
    """The manifest's cameras (calibration, mount, and the frames' latency and loss when modeled) and lidars (frame, period, mount), each with what its rays can hit
    besides the room: whether the splat is on the stage, and the robot's links (a sensor sits among the robot's own
    meshes and traces them: the Mid-360's head and shoulders occlude it, as the meshes are)."""
    from humanoid_sim.sensors import feeds

    stage = {"splat": bool(session.cfg.splat), "robot_links_traced": robot_links or []}

    for spec in session.camera_specs:
        name = spec.camera_id.removeprefix("sim-")  # the session's mounts are by the rig's sensor name
        if name not in session.mounts:
            raise KeyError(f"no mount for camera {spec.camera_id!r} (mounts: {sorted(session.mounts)})")
        record = feeds.descriptor(spec, "dataset")
        record.pop("session", None)
        delivery = session.delivery.get(spec.camera_id)
        writer.describe_camera(spec.camera_id, {**record, "mount": _mount(session, name), "stage": stage,
                                                "delivery": None if delivery is None else {
                                                    "latency_ns": list(delivery.latency_ns),
                                                    "drop_probability": delivery.drop_probability}})
    for lidar in session.lidars:
        writer.describe_lidar(lidar.sensor.name, {
            "model": lidar.sensor.model, "product": lidar.sensor.product, "frame": lidar.sensor.frame,
            "period_ns": int(lidar.period_ns), "range_min_m": lidar.sensor.range_min_m,
            "range_max_m": lidar.sensor.range_max_m, "horizontal_fov_rad": lidar.sensor.horizontal_fov_rad,
            "elevation_min_rad": lidar.sensor.elevation_min_rad, "elevation_max_rad": lidar.sensor.elevation_max_rad,
            "range_noise_m": lidar.sensor.range_sigma_m, "angular_noise_rad": lidar.sensor.angular_sigma_rad,
            "mount": _mount(session, lidar.sensor.name), "stage": stage})


def expected_sensors(session) -> list[str]:
    """The data sets a render of ``session`` writes: ``<camera_id>/<stream>`` per stream, a lidar's name."""
    return [f"{c.camera_id}/{s.name}" for c in session.camera_specs for s in c.streams] + [
        lidar.sensor.name for lidar in session.lidars]


def frame_arrival(session, camera_id: str, stream: str, t_ns: int) -> int | None:
    """When the stream's frame rendered at plant time ``t_ns`` reaches the robot's stack: ``t_ns`` without a modeled
    delivery, None when it was lost (``sensors/delivery.py``)."""
    if camera_id not in session.delivery:
        return t_ns
    stamp, arrival = session.last_delivery[(camera_id, stream)]
    if stamp != t_ns:
        raise RuntimeError(f"{camera_id}/{stream}: the last delivery is of {stamp} ns, not of the render at {t_ns} ns")
    return arrival


def missing_data(session, counts: dict[str, int]) -> list[str]:
    """The sensors of ``session`` that wrote nothing."""
    return [name for name in expected_sensors(session) if not counts.get(name)]


def _render(traj, name, desc, order, cfg, out, start_s, end_s, gantry, log, *, trajectory_file: Path) -> dict:
    import torch

    from humanoid_sim.runtime.render import crane_parts, move_crane
    from humanoid_sim.sensors import feeds
    from humanoid_sim.sensors.dataset import DatasetWriter
    from humanoid_sim.sensors.session import SensorSession

    session = SensorSession(dataclasses.replace(cfg, physics=False, feeds=None, lidar_domain=None, keep_sweeps=16))
    writer = None
    try:
        if not session.camera_specs and not session.lidars:
            raise ValueError(f"nothing to render: {desc.robot}'s rig with sensors={cfg.sensors!r} has no camera or "
                             f"lidar the RTX sensors simulate (unsimulated: {session.unsimulated})")
        cfg = session.cfg  # with a room's splat and lights
        if cfg.splat and session.lidars:
            raise ValueError("the lidar would trace the splat (RTX hides it from camera rays only): render the lidar "
                             "in its own pass without --splat (--no-cameras) and the cameras with it (--no-lidar)")
        if len(session.lidars) > 1:
            raise ValueError("a dataset holds one lidar's sweeps: the session has " + str(len(session.lidars)))
        crane = crane_parts(gantry) if cfg.splat else {}
        t0 = traj.start_ns if start_s is None else max(traj.start_ns, int(start_s * 1e9))
        t1 = traj.end_ns if end_s is None else min(traj.end_ns, int(end_s * 1e9))
        if t1 <= t0:
            raise ValueError(f"nothing to render between {t0} and {t1} ns of the trajectory "
                             f"{traj.start_ns}..{traj.end_ns} ns")
        times = render_times(t0, t1, session.render_ns)
        writer = DatasetWriter(out, {
            "robot": desc.robot, "description_digest": desc.digest, "trajectory": name,
            "trajectory_sha256": file_sha256(trajectory_file), "start_ns": int(t0), "end_ns": int(t1),
            "stamps": "plant time, ns"})
        describe_sensors(writer, session, visual_links(desc.urdf_path))
        write_replay_inputs(writer, traj, desc, trajectory_file)
        writer.begin_pass({"sensors": expected_sensors(session), "render_period_ns": int(session.render_ns),
                           "unsimulated": session.unsimulated})
        device = session.sim.plant.cfg.device
        due = {(c.camera_id, s.name): t0 for c in session.camera_specs for s in c.streams}
        seen = 0
        wall = time.perf_counter()
        for i, t in enumerate(times):
            tr = traj.at(int(t))
            q = tr["joint_pos_rad"][0][order]
            base = np.concatenate([tr["base_position_m"][0], tr["base_quat_xyzw"][0]])
            session.pose(int(t), torch.as_tensor(q, device=device)[None], torch.as_tensor(base, device=device)[None])
            move_crane(crane, tr["gantry_position_m"][0])
            session.clock = None  # Offline stamps follow the posed plant time, independent of wall time.
            session.render_at(int(t), int(session.render_ns))
            for spec in session.camera_specs:
                for s in spec.streams:
                    if t < due[(spec.camera_id, s.name)]:
                        continue
                    due[(spec.camera_id, s.name)] += int(round(1e9 / s.rate_hz))
                    arrival = frame_arrival(session, spec.camera_id, s.name, int(t))
                    if arrival is None:
                        continue  # lost on its way: never written
                    image = session.last_images[(spec.camera_id, s.name)]
                    writer.camera_frame(spec.camera_id, s.name, int(t),
                                        feeds.depth_mm(image, s.range_m) if s.kind == "depth" else image,
                                        arrival_ns=arrival)
            total = session.counts["lidar_sweeps"]
            if total > seen:
                for sweep in list(session.sweeps)[max(0, len(session.sweeps) - (total - seen)):]:
                    writer.lidar_sweep(session.lidars[0].sensor.name, sweep)
            seen = total
            if i % 100 == 0:
                log(f"rendered {i + 1}/{len(times)} (plant {(t - t0) / 1e9:.2f} s)")
        wall = time.perf_counter() - wall
        counts = writer.counts()
        empty = missing_data(session, counts)
        if empty:
            raise RuntimeError(f"the render produced no data for {empty} (frames and sweeps written: {counts})")
        summary = {"renders": len(times), "plant_s": float((t1 - t0) / 1e9), "wall_s": wall, "counts": counts,
                   "render_ms": _median(session.ms["render"]), "camera_effects": list(session.camera_effects)}
        writer.finish_pass(summary)  # in the manifest, written below before Kit closes (which may end the process)
        log(json.dumps(summary, indent=1))
        return summary
    finally:
        if writer is not None:
            writer.close()
        session.close()


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def _mount(session, name: str) -> dict:
    m = session.mounts[name]
    return {"body": m.link, "sensor_link": m.sensor_link, "translation_m": list(m.translation_m),
            "rotation": [list(row) for row in m.rotation]}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_replay_inputs(writer, trajectory, desc, trajectory_file: Path) -> None:
    """Export measured joint positions and the description for input-only ROS replay.

    Base/world truth is deliberately absent. The evaluator reads the original
    trajectory separately; publishing it into SLAM would leak the answer.
    """
    if desc.usd_model is not None:
        raise ValueError("sensor replay metadata currently requires a URDF-backed description")
    urdf = writer.root / "robot.urdf"
    shutil.copyfile(desc.urdf_path, urdf)
    kinematics = writer.root / "kinematics.npz"
    np.savez_compressed(kinematics, sim_time_ns=trajectory.records["sim_time_ns"],
                        joint_pos_rad=trajectory.records["joint_pos_rad"],
                        joint_names=np.asarray(trajectory.joints, dtype=str))
    imus = {}
    from humanoid_sim.runtime.trajectory import read_imu

    sources = [trajectory_file.with_name(trajectory_file.name + ".imu")]
    sources += sorted(trajectory_file.parent.glob(trajectory_file.name + ".*.imu"))
    for source in sources:
        if not source.exists():
            continue
        header, _ = read_imu(source)
        if (header["description_digest"] != desc.digest or header["robot"] != desc.robot
                or header["joints"] != trajectory.joints
                or not trajectory.header.get("recording_id")
                or header.get("recording_id") != trajectory.header["recording_id"]):
            raise ValueError(f"{source}: IMU identity does not match the trajectory")
        target = writer.root / source.name
        shutil.copyfile(source, target)
        imus[source.name] = {"file": source.name, "sha256": file_sha256(target), "sensor": header["imu"]}
    writer.manifest["replay"] = {
        "base_frame": trajectory.base_frame,
        "urdf": {"file": urdf.name, "sha256": file_sha256(urdf)},
        "kinematics": {"file": kinematics.name, "sha256": file_sha256(kinematics)},
        "imus": imus,
    }
