# Real2Sim A3: a Gaussian splat from the G1's own recording, with the GLIM poses held fixed

A first splat of the 11-18 G1 walk through the ETHRC hangar (part A3 of the Real2Sim brief), trained with
[gsplat](https://github.com/nerfstudio-project/gsplat) 1.5.3 (Apache-2.0) on the dataset `real2sim/ingest.py` makes
(`z18`: 594 undistorted frames, 1280 x 720, a grayscale camera written as three equal channels, 3 per second along
145 m in 198 s; each camera pose is GLIM's LiDAR pose times the recording's camera mount). The poses are not
optimized and the world is not normalized, so the splat is in the LiDAR map's frame: metres, z up, the floor at z = 0.
Every 8th frame (75) is held out, as ingest.py marks them, and scored. The splat is exported as a standard 3DGS PLY
and as USD with `humanoid-sim splat-usd --half`, which Isaac Sim's RTX cameras render.

## Pieces

| File | What it does |
|---|---|
| `thin_map.py` | ingest.py's LiDAR map (`lidar/map.ply`, 8.9 M voxels) thinned to one point per 10 cm (1.08 M, 16 MB), the whole room |
| `colmap_bin.py` | the COLMAP text model as the binary model gsplat reads (its pycolmap fork's text readers fail under Python 3); `--points-ply` other start points, `--camera-rotation-deg` turns the cameras, `--depth-tracks` gives each image the map points it sees, for gsplat's depth loss |
| `train.sh` | in the trainer image: the scene, `simple_trainer.py`, `compare.py` |
| `compare.py` | held-out metrics, per-frame PSNR, best/median/worst real-vs-splat pairs and a video, the PLY against the LiDAR |
| `Dockerfile` | CUDA 12.4, torch 2.4.1, gsplat's prebuilt 1.5.3 wheel, its examples cloned at `v1.5.3` (not vendored) |
| `node.sh`, `../sky/splat.sky.yaml` | the Sky job: build, train, USD, S3 |

## Commands

From the repository root. Once, on the Mac (the yaml mounts the result; the other inputs are ingest.py's output):

```bash
uv run --no-project --python 3.12 --with 'numpy<2' python real2sim/splat/thin_map.py \
  ~/Documents/ETHRC/results/real2sim/z18/lidar/map.ply ~/Documents/ETHRC/results/real2sim-splat/map_10cm.ply
```

The recommended run (about 30 minutes on an L4 after a 10-minute image build):

```bash
sky launch -y -d -c r2s-splat -i 10 --down --env NAME=rot-room-depth-30k --env STEPS=30000 \
  --env "EVAL_STEPS=7000 30000" --env INIT_PLY=/data/z18/map_10cm.ply --env DEPTH_LOSS=1 \
  --env "CAMERA_ROTATION_DEG=-2.65 0 0" --env COMMIT=$(git rev-parse --short HEAD) real2sim/sky/splat.sky.yaml
```

A further run on the same node: `sky exec r2s-splat -d --gpus L4:1 --env NAME=... real2sim/sky/splat.sky.yaml`.
The job writes `s3://ethrc-g1-sim-artifacts-e7b63a50/runs/real2sim-splat/<UTC date>/<NAME>/` and ends its log with
presigned links. Inside, train.sh runs:

```bash
python3 real2sim/splat/colmap_bin.py DATA OUT/scene --camera-rotation-deg -2.65 0 0 \
  --points-ply DATA/map_10cm.ply --depth-tracks
cd /opt/gsplat/examples && python3 simple_trainer.py default --data-dir OUT/scene --result-dir OUT/gsplat \
  --data-factor 1 --no-normalize-world-space --test-every 8 --disable-viewer --save-ply --max-steps 30000 \
  --eval-steps 7000 30000 --save-steps 30000 --ply-steps 30000 --depth-loss
python3 real2sim/splat/compare.py --result-dir OUT/gsplat --scene OUT/scene --out OUT/compare
```

and node.sh then writes the USD in a `python:3.12-slim` container (`pip install usd-core==26.8 numpy pyyaml`,
this package with `--no-deps`; no Isaac needed):
`humanoid-sim splat-usd OUT/gsplat/ply/point_cloud_29999.ply OUT/splat.usdc --half`. It is in the map's frame, so
it goes into a scene as written (`--spawn` left at 0 0).

## Results

Held-out frames (75), as gsplat reports them (LPIPS on AlexNet), one L4 (g6.xlarge), 1280 x 720, upstream defaults
otherwise (3DGS densification, SH degree 3). "Start": ingest.py's 300 k most often hit voxels (`points3D`) or the whole
map at 10 cm. "Cameras": nominal mount or turned -2.65 deg about the camera's x axis (check_alignment.py's refined
mount, 14.6 px against 16.4 px). "Near LiDAR": opaque Gaussians (opacity > 0.5) within 10 cm of the 10 cm map.

| Run (S3 name) | Start | Cameras | Depth loss | PSNR / SSIM / LPIPS at 7 k | at 30 k | Gaussians | Near LiDAR | Train | Peak VRAM |
|---|---|---|---|---|---|---|---|---|---|
| test-3k | points3D | nominal | no | 16.63 / 0.755 / 0.556 at 3 k | | 0.37 M | | 1.0 min | 0.6 GiB |
| nominal-30k | points3D | nominal | no | 14.35 / 0.675 / 0.611 | 14.69 / 0.680 / 0.574 | 0.54 M | 53 % | 13.0 min | 0.9 GiB |
| rot-2.65-30k | points3D | -2.65 deg | no | 15.43 / 0.718 / 0.578 | 15.21 / 0.701 / 0.546 | 0.59 M | 53 % | 13.8 min | 0.9 GiB |
| room-init-30k | map 10 cm | nominal | no | 12.90 / 0.653 / 0.625 | 13.54 / 0.662 / 0.597 | 1.09 M | 66 % | 23.4 min | 1.7 GiB |
| room-init-depth-30k | map 10 cm | nominal | yes | 18.18 / 0.781 / 0.510 | 19.52 / 0.787 / 0.418 | 1.21 M | 58 % | 27.3 min | 1.9 GiB |
| **rot-room-depth-30k** | map 10 cm | -2.65 deg | yes | 18.66 / 0.783 / 0.492 | **20.13 / 0.796 / 0.390** | 1.26 M | 61 % | 28.6 min | 2.0 GiB |

Peak VRAM is torch's peak allocation; nvidia-smi saw at most 3.1 GiB of the L4's 23 GiB. The 8-bit per-frame PSNR of
the recommended run spans 15.0 to 33.2 dB (best, median and worst pairs in `compare/heldout_montage.png`). Code:
test-3k and nominal-30k ran 4739ec8, rot-2.65-30k and room-init-30k 8aeee4b, room-init-depth-30k 192a9fe (its
comparison failed on the depth tracks and was rerun with 6ab0230's reader), rot-room-depth-30k 6ab0230; the later
commits only add options, so every run's recipe is the one in its row.

Cost: one g6.xlarge on demand ($0.805/h, us-east-1) up 2 h 20 min for all six runs, about $1.9; 1.8 GPU-hours of
training in that. One run of the recommended recipe takes about 45 minutes of node time with the image build
(about $0.6).

## What we learned

- With photometric loss only, held-out quality fell while training went on (16.6 dB at 3 k steps, 14.7 at 30 k).
  The walk mostly moves forward, so each held-out camera stands just ahead of a training camera, where Gaussians that
  only explain that training view sit: whole held-out frames rendered as flat gray, white or black. Starting from the
  whole room made it worse (13.5): more Gaussians to overfit with.
- Supervising the rendered depth with the LiDAR (gsplat's depth loss, at its default weight, on about 7,000 map points
  per image that pass an occlusion test) removes those: +6 dB over the same start without it, no flat frames left
  (worst held-out frame 15.0 dB; 5.0 and 7.4 without the depth loss).
- The -2.65 deg camera rotation that check_alignment.py found is better on held-out frames in both pairs tried (+0.5
  and +0.6 dB, and better SSIM and LPIPS). Here colmap_bin.py --camera-rotation-deg applies it to an ingested dataset;
  ingest.py --camera-rotation-deg puts it into the camera mount at ingest (use one, not both).
- The 300 k points that ingest.py writes for COLMAP are the most often hit voxels: on a walk, half of them are floor
  near the path and none is above 2.7 m. For a splat, start from the thinned whole map instead (with the depth loss).
- Still wrong: people who walk through the hangar (in the frames, not in the static map), glass (the LiDAR sees
  through it, the camera sees reflections), the grayscale camera's exposure changes, and few views of anything away
  from the path; held-out PSNR stays below 20 dB, far from an orbit capture's.

## For the color capture

- Run ingest.py and check_alignment.py --search on the new bag first, and train with the refined mount
  (ingest.py `--camera-rotation-deg` and `--camera-time-offset-s`, or `CAMERA_ROTATION_DEG` on a
  dataset ingested without them).
- Train with the recommended run above; nothing in the code assumes gray images (RGB goes through as is).
- Capture for it: walk slowly, circle the table and the object, look around rather than only ahead, keep people out,
  and fix the camera's exposure if the driver allows it. More images per second than 3 (ingest.py `--image-hz`) on a
  short capture costs little.
- Leave movable objects out of the room splat with part B's masks (gsplat's trainer takes no masks for COLMAP data
  yet: zero those pixels' loss, or cut the object's Gaussians out with `splat-usd --parts`), and crop the room to the
  station with `splat-usd --crop`.
