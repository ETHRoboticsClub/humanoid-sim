"""The rig's RTX sensors on a running runtime segment: Kit renders the robot where the real-time host (``serve``) has
it, and the frames and sweeps go out as Controls reads them (its camera feed, Unitree's lidar topic).

The renderer never steps physics and never writes to the segment. Each render it takes the latest truth (base pose
and joint positions), poses the robot there by forward kinematics (``SensorSession.pose``) and renders at that plant
time. It renders as fast as Kit allows, at most once per camera period (the lidar's sweep period without cameras);
the host keeps real time on its own, and a render that falls behind skips to the latest truth. Stamps map plant time
onto the realtime clock through the host's own mapping (``plant_abi``: the feedback region's ``written_mono_ns``
at ``sim_time_ns``). With a camera latency (``sensors/delivery.py``) each frame goes to its feed once the host's
plant reaches its arrival, checked every pass of the loop while the host runs.

The scene is the host's: its static boxes and scan (from the descriptor, when the files are readable here with the
same digests), and the room's splat for the cameras when one is given. With a gantry crane (the descriptor's ``gantry``,
with ``scan_m``) and a splat whose crane parts were cut out (``splat-usd --parts``: ``bridge``, ``trolley``, ``hook``),
each render moves those parts to where the truth has the crane. Needs the Isaac Sim image
(``docker/Dockerfile.kit``) on an RTX GPU, like ``sensors/session.py``.
"""

from __future__ import annotations

import dataclasses
import signal
import time
from pathlib import Path

import numpy as np

from humanoid_sim.runtime.abi import plant_abi as abi
from humanoid_sim.sensors.feeds import ClockMapping

FOLLOW_S = 10.0  # how long to wait for the next session of a `serve --persist` host
VIEWPORT_PERIOD_NS = 1_000_000_000 // 30  # 30 Hz window refresh when no sensor defines a render period
EDITOR_PANELS = ("Stage", "Layer", "Render Settings", "Property", "Content", "Console")  # hidden in the window


def plant_now_ns(feedback, mono_now_ns: int) -> int:
    """Where the host's plant is now, from its last feedback write (``plant_abi``: plant time ``t`` is at
    ``written_mono_ns - (sim_time_ns - t)``)."""
    return ClockMapping(int(feedback["sim_time_ns"]), int(feedback["written_mono_ns"])).plant_at(mono_now_ns)


def host_scene(record: dict | None) -> tuple[str | None, tuple[float, float], str | None]:
    """The host's spawn point, and its boxes file and scan mesh as far as they are readable here."""
    if not record:
        return None, (0.0, 0.0), None
    spawn = tuple(record["spawn_m"])
    if not Path(record["file"]).is_file():
        return None, spawn, None
    mesh = ((record.get("scan") or {}).get("mesh") or {}).get("file")
    return record["file"], spawn, mesh if mesh and Path(mesh).is_file() else None


def host_room(record: dict | None) -> tuple[str, str] | None:
    """The host's room file and spawn point (its descriptor's or trajectory header's ``room``), or None without one.
    The room file must be readable here with the host's digest: the render's scene is the room's."""
    if not record:
        return None
    from humanoid_sim.world.scan import file_sha256

    path = Path(record["file"])
    if not path.is_file():
        raise ValueError(f"the host's room {path} is not readable here: mount it at the same path")
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"the room {path} is not the host's: its digest differs")
    return str(path), record["spawn"]["name"]


def with_host_scene(cfg, record: dict):
    """``cfg`` with the host's room, else its boxes, spawn point and scan mesh unless ``cfg`` names its own."""
    if (room := host_room(record.get("room"))) is not None:
        return dataclasses.replace(cfg, room=room[0], spawn=room[1])
    scene, spawn, scan_mesh = host_scene(record.get("scene"))
    return dataclasses.replace(cfg, scene=cfg.scene or scene, spawn_m=cfg.spawn_m if cfg.scene else spawn,
                               scan_mesh=cfg.scan_mesh or scan_mesh)


def crane_parts(rig) -> dict:
    """The rig and the translate op of each crane part the splat has (``splat-usd --parts``), for a rig with a
    ``scan_m``."""
    if rig is None or rig.scan_m is None:
        return {}
    import isaaclab.sim as sim_utils
    from pxr import UsdGeom

    from humanoid_sim.sensors.rtx import SPLAT_PRIM

    stage = sim_utils.get_current_stage()
    ops = {}
    for name in ("bridge", "trolley", "hook"):
        prim = stage.GetPrimAtPath(f"{SPLAT_PRIM}/{name}")
        if prim.IsValid():
            translate = [op for op in UsdGeom.Xformable(prim).GetOrderedXformOps()
                         if op.GetOpType() == UsdGeom.XformOp.TypeTranslate]
            if translate:
                ops[name] = translate[0]
    return {"rig": rig, "ops": ops} if ops else {}


def move_crane(crane: dict, position_m) -> None:
    """Move the splat's crane parts to where the hook is (a NaN position: no crane, nothing moves)."""
    position = np.asarray(position_m, dtype=np.float64)
    if not crane or not np.isfinite(position).all():
        return
    from pxr import Gf

    offsets = crane["rig"].part_offsets(position)
    for name, op in crane["ops"].items():
        op.Set(Gf.Vec3d(*map(float, offsets[name])))


class RuntimeRender:
    """Renders one segment's robot; :meth:`frame` renders once if a render is due."""

    def __init__(self, segment: str | Path, cfg, *, wait_s: float = 60.0, window: bool = False):
        from humanoid_sim.model.description import Description
        from humanoid_sim.sensors.session import SensorSession

        self.path = Path(segment)
        desc = Description.load(cfg.robot)
        self._identity = {"robot_id": desc.robot, "description_digest": desc.digest}
        self.seg = abi.Segment.open(self.path, wait_s=wait_s,
                                    max_heartbeat_age_ns=abi.HEARTBEAT_TIMEOUT_NS, **self._identity)
        record = self.seg.descriptor()
        if record.get("terrain"):
            raise ValueError("the host runs on a terrain; the sensor render scene has the flat ground only")
        self.session = SensorSession(with_host_scene(dataclasses.replace(cfg, physics=False), record))
        self._crane = self._crane_parts(record.get("gantry")) if self.session.cfg.splat else {}
        self.gantry = record.get("gantry")
        joints = record["joints"]
        self._order = [joints.index(n) for n in desc.joints]  # the description's order, from the host's
        self.session_id = self.seg.session_id
        self._last_t = None
        self._window = window
        self._last_present_ns: int | None = None
        self.lag_ms: list[float] = []  # plant time now minus the render's, when its frames are out
        self.host_keeping_up: list[bool] = []

    @staticmethod
    def _crane_parts(gantry: dict | None) -> dict:
        """The rig and the translate op of each crane part the splat has, when the host has a crane."""
        if not gantry or gantry.get("scan_m") is None:
            return {}
        from humanoid_sim.world.trolley import GantryRig

        return crane_parts(GantryRig.from_dict(gantry))

    def _move_crane(self, truth) -> None:
        move_crane(self._crane, truth["gantry_position_m"])

    def _read(self, region: str):
        try:
            return self.seg.regions[region].read()
        except abi.StaleRead:
            return None

    def frame(self) -> bool:
        """Render the latest truth if a render is due; False once the session has ended."""
        import torch

        age = self.seg.heartbeat_age_ns()
        if (self.seg.state != abi.STATE_READY or self.seg.session_id != self.session_id
                or not 0 <= age <= abi.HEARTBEAT_TIMEOUT_NS):
            return False
        truth, fb = self._read("truth"), self._read("feedback")
        if truth is None or fb is None:
            return True
        t_ns = int(truth[1]["sim_time_ns"])
        session = self.session
        paused = bool(fb[1]["paused"])
        present_ns = abi.mono_ns()
        if not paused:
            session.deliver(plant_now_ns(fb[1], present_ns))
        if paused:
            if not self._window:
                return True
            period_ns = session.render_ns or VIEWPORT_PERIOD_NS
            if self._last_present_ns is not None and present_ns - self._last_present_ns < period_ns:
                return True
        elif self._last_t is not None and t_ns - self._last_t < session.render_ns:
            return True
        tr = truth[1]
        device = session.sim.plant.cfg.device
        q = np.asarray(tr["joint_pos_rad"], dtype=np.float64)[self._order]
        base = np.concatenate([tr["base_position_m"], tr["base_quat_xyzw"]])
        session.pose(t_ns, torch.as_tensor(q, device=device)[None], torch.as_tensor(base, device=device)[None])
        self._move_crane(tr)
        self._last_present_ns = present_ns
        if paused:
            # A reset can change the pose without advancing plant time. Refresh Kit, not sensor outputs.
            session.render(t_ns)
            return True
        session.clock = ClockMapping(int(fb[1]["sim_time_ns"]), int(fb[1]["written_mono_ns"]))
        dt = session.render_ns if self._last_t is None else t_ns - self._last_t
        session.render_at(t_ns, dt)
        self._last_t = t_ns
        self.lag_ms.append((plant_now_ns(fb[1], abi.mono_ns()) - t_ns) / 1e6)
        self.host_keeping_up.append(bool(fb[1]["keeping_up"]))
        return True

    def reopen(self, wait_s: float) -> None:
        """Follow the next session at the same path (``serve --persist``)."""
        if self.seg.buf is not None:
            self.seg.close()
        self.seg = abi.Segment.open(self.path, wait_s=wait_s,
                                    max_heartbeat_age_ns=abi.HEARTBEAT_TIMEOUT_NS, **self._identity)
        self.session_id = self.seg.session_id
        self._last_t = None
        self._last_present_ns = None
        self.session.drop_pending()

    def summary(self, wall_s: float) -> dict:
        out = self.session.summary(wall_s)
        lag = np.asarray(self.lag_ms) if self.lag_ms else None
        out["render_rate_hz"] = self.session.counts["renders"] / wall_s
        out["lag_ms"] = None if lag is None else {"median": float(np.median(lag)), "p95": float(np.percentile(lag, 95)),
                                                   "max": float(lag.max())}
        out["host_keeping_up"] = (sum(self.host_keeping_up) / len(self.host_keeping_up)
                                  if self.host_keeping_up else None)
        return out

    def close(self) -> None:
        self.session.close()
        if self.seg.buf is not None:
            self.seg.close()


def _viewport_only(gantry: dict | None) -> None:
    """Kit's window as the viewport alone, opening on the crane's long side when there is one; the view is the
    user's from then on, across sessions."""
    import omni.ui

    for title in EDITOR_PANELS:
        omni.ui.Workspace.show_window(title, False)
    if gantry:
        import isaaclab.sim as sim_utils

        from humanoid_sim.world.trolley import GantryRig

        eye, target = GantryRig.from_dict(gantry).front_view()
        sim_utils.SimulationContext.instance().set_camera_view(tuple(map(float, eye)), tuple(map(float, target)))


def render_runtime(segment: str | Path, cfg, *, seconds: float | None = None, wait_s: float = 60.0,
                   summary: str | None = None, window: bool = False) -> dict:
    """Render ``segment``'s robot (waiting up to ``wait_s`` for it) until its host is gone or for ``seconds``,
    following a ``serve --persist`` host's next session; with ``window`` Kit shows its viewport on ``$DISPLAY``. The
    summary is printed (and written to ``summary``) before Kit closes, which may end the process."""
    import json

    from humanoid_sim.sensors.rtx import start_kit

    with start_kit(cfg.device, window=window):
        stopped = False

        def stop(_signum, _frame):
            nonlocal stopped
            stopped = True  # Kit may swallow KeyboardInterrupt inside its callbacks.
            raise KeyboardInterrupt

        previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            render = RuntimeRender(segment, cfg, wait_s=wait_s, window=window)
            start = time.monotonic()
            end = None if seconds is None else start + seconds
            try:
                if window:
                    _viewport_only(render.gantry)
                while not stopped and (end is None or time.monotonic() < end):
                    if not render.frame():
                        try:
                            render.reopen(FOLLOW_S)
                        except (abi.AbiError, FileNotFoundError):
                            break  # the host is gone
                    time.sleep(0.001)
            except KeyboardInterrupt:
                pass
            finally:
                out = render.summary(time.monotonic() - start)
                text = json.dumps(out, indent=1)
                if summary:
                    Path(summary).write_text(text)
                print(text, flush=True)
                render.close()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)

    return out


__all__ = ["RuntimeRender", "crane_parts", "host_scene", "move_crane", "plant_now_ns", "render_runtime"]
