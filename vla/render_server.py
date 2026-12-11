"""render.py's ZED view as a service for eval_mj.py, inside the gsplat image: a ZMQ REP socket that takes the robot's
bodies and the objects' poses (msgpack with numpy arrays) and answers an RGB image.

    python vla/render_server.py [--port 5560]
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import msgpack
import msgpack_numpy
import numpy as np
import zmq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from render import ZedView  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--port", type=int, default=5560)
    p.add_argument("--assets", type=Path, default=HERE / "assets")
    a = p.parse_args()
    view = ZedView(a.assets)
    sock = zmq.Context().socket(zmq.REP)
    sock.bind(f"tcp://127.0.0.1:{a.port}")
    print("RENDER SERVER READY", flush=True)
    while True:
        req = msgpack.unpackb(sock.recv(), object_hook=msgpack_numpy.decode, raw=False)
        try:
            img = view.frame(np.asarray(req["bodies"]), list(req["body_names"]),
                             {k: np.asarray(v) for k, v in req["objects"].items()}, np.asarray(req["rfr"]),
                             req["task"], math.radians(float(req["head_deg"])), look=req.get("look"),
                             observer=bool(req.get("observer")))
            sock.send(msgpack.packb({"image": img}, default=msgpack_numpy.encode))
        except Exception as e:  # noqa: BLE001
            sock.send(msgpack.packb({"error": repr(e)}, default=msgpack_numpy.encode))


if __name__ == "__main__":
    main()
