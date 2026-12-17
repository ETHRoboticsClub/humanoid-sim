# /// script
# requires-python = ">=3.10"
# dependencies = ["pyzmq>=26", "msgpack>=1", "pillow>=11"]
# ///
"""On the robot, between its inference bridge and serve.py: sends the head camera's image as a JPEG.

The bridge sends each call's 640 x 400 image uncompressed, 768 kB, and drops an answer that takes longer than the frames
it asks for (0.8 s). From a busy Wi-Fi the image alone took 300 ms (2026-12-17). Here it becomes ~60 kB; everything else
passes as it came, and serve.py undoes it. A server that is gone looks to the bridge as it would without the relay. Prints
the round trips every 10 s.

    uv run robot_relay.py --server tcp://127.0.0.1:5556 [--listen tcp://127.0.0.1:5555]
"""
from __future__ import annotations

import argparse
import io
import time

KEY = "__jpeg__"


def pack(message: bytes, quality: int) -> bytes:
    """The bridge's request with every uint8 image in it (msgpack-numpy's [1, 1, H, W, 3]) as a JPEG."""
    import msgpack
    from PIL import Image

    def walk(x):
        if isinstance(x, list):
            return [walk(v) for v in x]
        if not isinstance(x, dict):
            return x
        shape = x.get(b"shape")
        if x.get(b"nd") is True and x.get(b"type") in ("|u1", b"|u1") and len(shape) >= 3 and shape[-1] == 3 \
                and len(x[b"data"]) == shape[-3] * shape[-2] * 3 >= 30_000:
            f = io.BytesIO()
            Image.frombytes("RGB", (shape[-2], shape[-3]), bytes(x[b"data"])).save(f, "JPEG", quality=quality)
            return {KEY: f.getvalue(), "shape": list(shape)}
        return {k: walk(v) for k, v in x.items()}

    return msgpack.packb(walk(msgpack.unpackb(message, raw=False, strict_map_key=False)), use_bin_type=True)


def unpack(obj):
    """serve.py's side: an object of the request, with a JPEG of pack() back as its array."""
    if not (isinstance(obj, dict) and KEY in obj):
        return obj
    import numpy as np
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(obj[KEY])).convert("RGB")).reshape(obj["shape"])


def main() -> None:
    import zmq

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--listen", default="tcp://127.0.0.1:5555", help="where the robot registers the server")
    p.add_argument("--server", default="tcp://127.0.0.1:5556", help="serve.py, as this machine reaches it")
    p.add_argument("--quality", type=int, default=95)
    a = p.parse_args()
    ctx = zmq.Context()
    front = ctx.socket(zmq.ROUTER)
    front.bind(a.listen)

    def connect():
        s = ctx.socket(zmq.REQ)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(a.server)
        return s

    back, waiting, sent = connect(), None, 0.0
    took, late, kb, shown = [], 0, 0, time.monotonic()
    print(f"relay: {a.listen} -> {a.server}, images as JPEG {a.quality}", flush=True)
    while True:
        poller = zmq.Poller()
        poller.register(front, zmq.POLLIN)
        poller.register(back, zmq.POLLIN)
        ready = dict(poller.poll(1000))
        if back in ready:
            reply = back.recv()
            front.send_multipart([*waiting, reply])  # dropped by ZMQ when the asker has gone
            took.append(time.monotonic() - sent)
            waiting = None
        if front in ready:
            *envelope, message = front.recv_multipart()
            if waiting is not None:  # the bridge gave up on that call; a REQ socket cannot ask twice
                back.close(linger=0)
                back, late = connect(), late + 1
            waiting, sent = envelope, time.monotonic()
            message = pack(message, a.quality)
            kb = max(kb, len(message) // 1000)
            back.send(message)
        if time.monotonic() - shown > 10:
            if took or late:
                t = sorted(took) or [float("nan")]
                print(f"{time.strftime('%H:%M:%S')} {len(took)} answers, round trip {1000 * t[len(t) // 2]:.0f} ms"
                      f" (median) {1000 * t[-1]:.0f} ms (worst), {late} given up by the bridge, {kb} kB a call", flush=True)
            took, late, kb, shown = [], 0, 0, time.monotonic()


if __name__ == "__main__":
    main()
