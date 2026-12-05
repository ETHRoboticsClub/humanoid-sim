"""Real2Sim A3: ingest.py's LiDAR map thinned to one point per voxel, to start a splat from the whole room.

ingest.py's COLMAP model holds the 300,000 most often hit map voxels; on a walk those are mostly the floor near the
path (the 11-18 walk: half of them within 30 cm of the floor, none above 2.7 m), so a splat started from them has no
Gaussians on the upper walls and the roof. This keeps the centroid (and mean gray) of the map's points in each
--voxel-m cube instead, for colmap_bin.py --points-ply. Writes a binary PLY: x, y, z (float), red, green, blue (uchar).

    python3 real2sim/splat/thin_map.py DATA/lidar/map.ply OUT.ply [--voxel-m 0.1]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "uint": "<u4",
         "uint32": "<u4", "int": "<i4", "ushort": "<u2", "short": "<i2"}


def read_ply(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += f.readline()
        offset = f.tell()
    lines = header.decode().splitlines()
    n = int(next(x for x in lines if x.startswith("element vertex")).split()[-1])
    dtype = np.dtype([(x.split()[2], TYPES[x.split()[1]]) for x in lines if x.startswith("property")])
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(n,))


def write_ply(path: Path, xyz: np.ndarray, gray: np.ndarray) -> None:
    out = np.zeros(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"),
                                     ("blue", "u1")])
    out["x"], out["y"], out["z"] = xyz.T
    out["red"] = out["green"] = out["blue"] = gray
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n" f"element vertex {len(out)}\n"
                 + "".join(f"property {t} {c}\n" for t, c in (("float", "x"), ("float", "y"), ("float", "z"),
                                                            ("uchar", "red"), ("uchar", "green"), ("uchar", "blue")))
                 + "end_header\n").encode())
        f.write(out.tobytes())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ply", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--voxel-m", type=float, default=0.1)
    args = ap.parse_args()
    d = read_ply(args.ply)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1).astype(np.float64)
    gray = d["red"].astype(np.float64) if "red" in d.dtype.names else np.full(len(xyz), 128.0)
    key = np.floor(xyz / args.voxel_m).astype(np.int64)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    centroid = np.stack([np.bincount(inverse, weights=xyz[:, i]) for i in range(3)], axis=1) / counts[:, None]
    g = np.bincount(inverse, weights=gray) / counts
    write_ply(args.out, centroid, np.clip(np.round(g), 0, 255).astype(np.uint8))
    print(f"{len(xyz)} points -> {len(centroid)} at {args.voxel_m} m; z from {centroid[:, 2].min():.2f} to "
          f"{centroid[:, 2].max():.2f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
