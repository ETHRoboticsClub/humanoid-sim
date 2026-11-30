"""A room file (``world/room.py``) in the physics front ends: the runtime host and the training scene start the
robot at the room's spawn point, turned to its yaw and in its pose, among the room's convex pieces as the solver
holds them. The room's values are the test's own. Runs in the Isaac Lab image."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
from conftest import built_usd

from humanoid_sim.world.hulls import STATIC_HULLS_PRIM, StaticHulls
from humanoid_sim.world.room import Room, SpawnPoint, write_room

pytestmark = pytest.mark.physics
YAW = 0.6


def _cube(center, half) -> np.ndarray:
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
    return np.asarray(center) + signs * np.asarray(half)


@pytest.fixture
def room_file(tmp_path):
    """Two cube pieces in the room's frame, and a spawn point 2 m clear of both, turned YAW, in the home pose."""
    pieces = tmp_path / "pieces.npz"
    np.savez(pieces, points=np.concatenate([_cube([4.0, 1.0, 0.5], [0.5, 1.0, 0.5]),
                                            _cube([1.0, 5.0, 0.4], [1.0, 0.3, 0.4])]), counts=np.array([8, 8]))
    return write_room(tmp_path / "room.usda", [SpawnPoint("clear", (1.0, 1.0), YAW, "home")],
                      hulls=StaticHulls.load(pieces))


def _yaw(quat_xyzw) -> float:
    x, y, z, w = (float(v) for v in quat_xyzw)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def test_the_runtime_host_starts_at_the_rooms_spawn_point(tmp_path, room_file):
    from isaaclab_newton.physics import NewtonManager

    from humanoid_sim.model.description import Description
    from humanoid_sim.runtime.abi import plant_abi as abi
    from humanoid_sim.runtime.host import RuntimeHost

    room = Room.load(room_file)
    host = RuntimeHost(tmp_path / "plant", built_usd("ethrc_v1"), device="cpu", support="free", compile=False,
                       truth_every=1, scene=room.boxes, collision=room.hulls, gantry=room.gantry, room=room)
    try:
        client = abi.Segment.open(tmp_path / "plant", robot_id="ethrc_v1",
                                  description_digest=Description.load("ethrc_v1").digest, wait_s=1)
        info = client.descriptor()
        assert info["room"] == json.loads(json.dumps(room.describe()))
        assert info["collision"]["sha256"] == room.sha256 and host.start_pose == "home"
        q, base = host._named_pose("home")  # every session's start and a RESET to a named pose
        assert base[0, :2].abs().max() == 0.0 and _yaw(base[0, 3:]) == pytest.approx(YAW, abs=1e-6)
        desc = Description.load("ethrc_v1")
        hold = host.sim.plant.map.drive_state(q.to(host.sim.plant.cfg.dtype), torch.zeros_like(q))[0][0].numpy()
        demand = abi.pd_demand(hold, [desc.drives[d].baseline_stiffness for d in info["drives"]],
                               [desc.drives[d].baseline_damping for d in info["drives"]])
        for cycle in range(1, 6):
            client.write_demands(demand, cycle=cycle)
            host.step()
        root = host.robot.data.root_link_pose_w.torch[0]
        assert float(root[:2].abs().max()) < 0.02  # standing at the world origin, the spawn point
        assert _yaw(root[3:]) == pytest.approx(YAW, abs=0.02)
        # The solver has one static shape per piece, and the stage's pieces are the room's where the room places
        # them (a piece's points are in the world frame, its prim untransformed).
        import isaaclab.sim as sim_utils
        from pxr import UsdGeom

        model = NewtonManager.get_model()
        ours = [i for i, label in enumerate(model.shape_label) if label.startswith(STATIC_HULLS_PRIM)]
        assert len(ours) == len(room.hulls)
        stage = sim_utils.get_current_stage()
        meshes = [UsdGeom.Mesh(p) for p in stage.GetPrimAtPath(STATIC_HULLS_PRIM).GetChildren() if p.IsA(UsdGeom.Mesh)]
        got = np.sort([np.asarray(m.GetPointsAttr().Get()).mean(axis=0) for m in meshes], axis=0)
        expected = np.sort([p.mean(axis=0) for p in room.hulls.pieces()], axis=0)
        np.testing.assert_allclose(got, expected, atol=1e-5)  # a cube's corners are all its hull's vertices
    finally:
        host.close()


def test_the_training_scene_turns_the_robot_to_the_spawn_point(room_file):
    pytest.importorskip("isaaclab")
    from humanoid_sim.train.scene import robot_scene_cfg

    room = Room.load(room_file)
    cfg = robot_scene_cfg(2, built_usd("ethrc_v1"), room=room)
    assert cfg.env_spacing == 0.0 and cfg.static_hulls is not None
    assert _yaw(cfg.robot.init_state.rot) == pytest.approx(YAW)
    with pytest.raises(ValueError, match="no scene or collision"):
        robot_scene_cfg(2, built_usd("ethrc_v1"), room=room, collision=room.hulls)
