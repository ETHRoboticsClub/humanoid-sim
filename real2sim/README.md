# Real2Sim for the G1

Turning a G1 recording (head MID-360 LiDAR, head camera, GLIM poses) into a scene humanoid-sim loads: static
collision, the room's look, and objects with their own physics. This folder is the team's first version of the
Real2Sim brief: A (static scene), B (movable objects) and C (assemble and check in the sim).

Everything here works in one frame: GLIM's odom frame turned so that the floor is z = 0, in metres. Camera poses are
GLIM's LiDAR poses times the fixed LiDAR-to-camera transform of the recording's /tf_static (both sensors are on the
torso), so cameras, LiDAR map, collision and objects share that frame without any registration step.

## Steps

| Step | Script | Runs on | In | Out |
|---|---|---|---|---|
| A1 ingest | `ingest.py` | laptop CPU (45 s for 200 s of walk) | rosbag2 + GLIM trajectory | undistorted frames with poses (frames.json, transforms.json, COLMAP text), deskewed sweeps, 3 cm map, LiDAR trajectory |
| A2 alignment | `check_alignment.py` | laptop CPU | the dataset | LiDAR-on-image overlays, an edge score (px), optional rotation/time-offset search |
| A3 static map | `lidar_map.py` | laptop CPU (1 min) | the sweeps | static and moved returns (free-space carving), floor flatness, surface heights |
| A4 collision | `collision.py` | laptop CPU | the static map | convex pieces (world/hulls.py .npz) via the #154 fitter, a room USD with a spawn point |
| A5 splat | `splat/`, `sky/splat.sky.yaml` | GPU node (L4, 30 min) | the dataset | a 3DGS PLY (gsplat 1.5.3) trained with the GLIM poses fixed and the LiDAR as depth, scored on held-out frames, as USD (details: `splat/README.md`) |
| A without the robot | `phone_ingest.py --frames-only`, `phone_sfm.py poses`, `phone_room.py`, `sky/room.sky.yaml` | laptop CPU, then a GPU node (L40S, 30 min) | a phone video around a table, the table's length | the room in metres (table, wall, what stands there as convex pieces), the object's masks, the splat with the object left out |
| B1 object capture | `phone_ingest.py` (with the printed board of `board.py`), or `phone_ingest.py --frames-only` and `phone_sfm.py` (any video, the scale from one known dimension) | laptop CPU | a phone video around the object | a dataset in A1's format |
| B2 masks | `object_gen/segment.py` (SAM 3, GPU node), or `object_gen/segment_sam2.py` (SAM 2.1, laptop) | see left | the dataset | the object's mask in every frame |
| B3 shape | `object_gen/generate.py` (SAM 3D Objects, GPU node), or `object_fit.py --turned` for a round object | see left | frames and masks | a mesh; from SAM 3D without a size |
| B4 fit | `object_fit.py`, `object_physics.py`, `object_turned.py` | laptop CPU (40 s; about 4 min more per SAM 3D mesh) | dataset, masks, meshes | the object at scale, textured, with a convex collider, mass properties, held-out checks, rest and tilt tests |
| B5 export | `object_usd.py` | laptop CPU | the fit | the file humanoid-sim spawns (`world/mesh_object.py`) and `prop.json` for the station |
| C station + pick | `sim/`, `sky/pick.sky.yaml` | GPU node (Kit image) | the hangar splat + a prop | a saved station scene, a scripted Dex3 pick, renders |
| C in a filmed room | `sim/room_station.py` (`sky/pick.sky.yaml` with ROOM) | GPU node (Kit image) | the filmed room, its splat, the fitted object | the same scene and pick, in the room of the video |
| C composite check | `sim/composite.py` | GPU node | the station's views, the splat's PLY | how Kit's picture compares with a splat render and the meshes put together by depth |

Trajectories ingest.py takes (GLIM is the SLAM we use):

- GLIM's own `odom.csv` (the MID-360 IMU frame), as the offline GLIM runs write it;
- a TUM file of any frame of the recording's /tf tree (`--trajectory-frame nav_base`, `lidar`, `imu`); a base
  frame is carried to the LiDAR through the live waist joints in /tf;
- `bag:/slam/odometry`: the robot's live GLIM odometry recorded in the same bag (its child frame is the tracked
  frame). On capture day this needs no offline SLAM run.

Set up nothing: every script runs with `uv run --no-project` and the packages its docstring lists, without
installing humanoid-sim (collision.py needs `PYTHONPATH=src` for world/hulls.py and world/room.py).

```sh
D=~/Documents/ETHRC/results/real2sim/z18   # outputs stay out of git
uv run --no-project --python 3.12 --with 'rosbags>=0.11,<0.12' --with numpy --with scipy \
    --with opencv-python-headless --with zstandard python real2sim/ingest.py BAG odom.csv --out $D
uv run --no-project --python 3.12 --with numpy --with scipy --with opencv-python-headless \
    python real2sim/check_alignment.py $D --frames 40 --window 2.0 [--search]
uv run --no-project --python 3.12 --with numpy --with scipy python real2sim/lidar_map.py $D \
    [--surface table:X0,X1,Y0,Y1]
PYTHONPATH=src uv run --no-project --python 3.12 --with numpy --with scipy --with scikit-image --with trimesh \
    --with coacd --with usd-core --with pyyaml python real2sim/collision.py $D [--crop X0,X1,Y0,Y1]
```

## First results: the 11-18 G1 walk (no new capture)

The 202 s walk from HF `ETHRC/live-g1-dataset` (branch `zed-camera-loop`) goes through the ETHRC hangar and
the rooms next to it: ZED-M left eye (greyscale, fisheye, 30 Hz), MID-360 (10 Hz), /tf with the waist joints, and
GLIM's offline odometry from 11-18.

| Check | Result |
|---|---|
| Ingest | 1971 sweeps, 28.2 M returns, 594 frames kept at 3 Hz (75 held out), 45 s on a laptop |
| Floor fit | GLIM odom.csv: tilt 0.79 deg removed, floor within 4.4 cm (p50) / 8 cm (p95) of one plane over the 145 m loop. The floor node's re-levelled nav_base trajectory: 2.0 / 6.1 cm |
| Same frames, two routes | odom.csv (IMU frame) vs re-levelled nav_base TUM through /tf: camera centres agree to 3.3 cm p50, 8.4 cm p95, rotations to 1.0 deg p50 (the re-levelling's own corrections) |
| LiDAR on image | edge score 16.4 px at the nominal (uncalibrated) mount; a search finds -2.65 deg about the camera's x axis at 14.6 px (a weak signal: the inverted MID-360 sees the floor and furniture below the camera, little of what is above). The splat confirms it: +0.5 and +0.6 dB held-out in two pairs of runs. `ingest.py --camera-rotation-deg -2.65 0 0` applies it |
| Collision cleanups | heights are taken above a 0.5 m local floor map (the mapped floor wanders 0-17 cm, p5-p95); nothing is solid within 0.3 m of the walked path up to 1.4 m (1554 cells cleared: floor ghosts from drift) |
| Splat (75 held-out frames) | PSNR 20.1, SSIM 0.80, LPIPS 0.39 with the whole LiDAR map as start points, the LiDAR as a depth loss and the camera turned -2.65 deg; 14.7 from 300 k start points without depth (floaters in front of the training cameras). 61 % of the opaque Gaussians lie within 10 cm of the LiDAR map: metric, no rescaling |
| Moved things | free-space carving takes out 2.2 M of 28.2 M returns: the operator's trail along the path, and ghosts of furniture from odometry drift between the outbound and return legs (no loop closure in GLIM's odometry) |
| Collision (24 x 26 m crop, 0.1 m cells, CoACD 0.3) | re-levelled nav_base route: 406 convex pieces, 97.0 % of the static returns within 3 cm of a piece (98.8 % within 10 cm), a spawn on the path accepted by Room.load, 80 s on a laptop. odom.csv route: 491 pieces, 94.9 % within 3 cm. 72 % of the hulls' surface lies over 10 cm from any return: hulls fill in what the LiDAR did not see |

What this walk cannot test: colour (the eye is grey), a graspable object, measured heights (nothing was measured),
and loop-closed poses (GLIM ran without global mapping).

## C: the table station and the scripted pick (on master's hangar splat)

`sim/` builds the hangar table station as a saved scene (room USD with the splat and a spawn point, the prop's
object file, a manifest with digests) and runs a scripted Dex3 pick with the pelvis fixed, MJWarp at a 5 ms period.
Results (L4, 2026-12-05): 5 of 5 picks from the reopened scene, can lifted 14.5 cm and held 2 s without slip, palm,
index, middle and thumb in contact; the can's final position spreads 0.1 mm over the 5 runs. The can slides about
3.8 cm and tips 6 deg as the fingers close. The head D435 sees table, can and hand; the ZED Mini looks over the table
and misses the can. The room's collision there is only the table slab and the floor; `build_station.py --hulls`
merges a fitted collision file such as collision.py's.

```sh
GH_TOKEN="$(gh auth token)" sky launch -y -d -c r2s-pick -i 10 --down --secret GH_TOKEN real2sim/sky/pick.sky.yaml
```

## B and C on an object filmed by phone (2026-12-09)

A patterned mug without a handle, filmed with a phone on a bedroom table with no board in view, put on the hangar table
and picked by the G1. A proof of concept: the mug's height (95 mm), mass (0.3 kg), wall (4 mm), floor (6 mm) and friction
(0.8) are assumed, not measured, and everything metric scales with that height.

| Check | Result |
|---|---|
| Camera poses (`phone_sfm.py`, COLMAP) | 117 of 120 frames, 0.91 px reprojection, table plane 1.6 deg from level |
| Masks (`segment_sam2.py`) | all 117 frames, median score 0.99; frames under 0.97 are left out of the fit (a few miss the base) |
| Shape (`object_fit.py --turned`) | 14 held-out frames: IoU 0.978 mean, 0.953 min, outline 0.5 px off. With its base left free it lands 0.4 mm from the table plane. A plain cylinder reaches IoU 0.84 |
| Texture | 76 % of it seen in the video; the cup's floor and underside are filled in from their surroundings. `--white 0.8` divides the room's warm light out; without it the mug is dark brown in the hangar |
| Rest and tilt (MuJoCo) | stays put to 0.01 mm; tips at 25 deg, 29 deg from its geometry |
| Pick (L40S, MJWarp, 5 ms) | 3 of 3, lifted 17.9 cm and held 2 s. The closing fingers tip the mug 11 deg, and it ends at 15 deg |

The mug has its own grip, `--grip '{"height_m": 0.06, "pitch_rad": 0.25}'`, found in a MuJoCo copy of the pick. It held there
with friction 0.3 to 1.0, at 0.3 and 0.45 kg, and with the mug up to 15 mm off.

**SAM 3 and SAM 3D Objects on the same video (2026-12-10).** The whole job took 153 s on an L40S with the environments
built, and needs 27 GB of its memory. Both fits below use SAM 3's masks and the same 15 held-out frames.

| Check | Result |
|---|---|
| SAM 3 masks, prompt "mug" | all 117 frames in 29 s; IoU 0.984 (median) with SAM 2.1's, 0.85 at worst, on frames where SAM 2.1 missed the base |
| `--turned` | IoU 0.980 mean, 0.953 min, outline 0.5 px off, 86 mm across |
| SAM 3D mesh, only scaled and placed | IoU 0.85 to 0.92 over the three meshes, outline 2.1 to 4.5 px off |
| SAM 3D mesh, proportions fitted too | IoU 0.957 to 0.964; the one kept (lowest training cost): 0.957 mean, 0.941 min, outline 1.1 px off, 93 x 91 mm across |
| Rest and tilt (MuJoCo) of the one kept | settles by 0.5 mm and 0.7 deg; tips at 23 to 25 deg |
| Pick (L4, MJWarp, 5 ms), the grip above | 3 of 3, lifted 19.7 cm and held 2 s; it ends at 11.5 deg |

- One image does not show an object's depth: the three meshes had to be stretched by up to 20 % along an axis, so
  `object_fit.py` fits the proportions from the other views.
- `object_usd.py` thins the mesh from 1.3 million faces to 20 000 (a 59 MB file to 4 MB) and bakes the vertices' colours
  into a texture. As filmed, the mug is olive in the hangar; `--white 0.8` takes the room's light out of the texture, but
  that version was not rendered in Isaac.
- SAM 3D makes up the sides its image does not show: there the mug's pattern is a guess. `--turned` takes all of it
  from the video. For a round object without a handle `--turned` is the better of the two; SAM 3D is for the others.

**Kit's picture against a depth composite** (`sim/composite.py`, two observers, before the reach and at the end of the
hold). RoboSnap renders the splat on its own and lays the meshes over it by depth. Here Kit's single pass is the better of
the two, and the one to use:

- Kit shows the whole mug standing on the table, and the table in front of the robot's legs.
- The composite sinks the mug into the table: it loses up to its lowest 6 cm from the front and 3 cm from behind. The
  table's Gaussians are blurred in depth, and gsplat's expected depth comes out in front of the real surface.
- The splat alone looks the same in both: 30.7 dB PSNR from behind, 22.7 dB from the front (26.2 dB after a gain and
  offset per channel).
- `summary.json`'s robot figures for the front view (80 % agreement) are too low. The robot is nearly the colour of the
  floor there and the meshes are lit differently without the splat, so pixels of a plainly visible robot count as hidden.

## A, B and C from one phone video of a room (2026-12-10)

One phone video around a table in the hangar, with a thermos on it: the room, the thermos as an object of its own, and the
G1 picking it up where it stood. No robot recording, no LiDAR, no board. A proof of concept: the one length that sets the
scale, the table's 1400 mm, is assumed, and so are the thermos' mass (0.5 kg) and friction (0.8).

| Check | Result |
|---|---|
| Camera poses (`phone_sfm.py`, COLMAP) | 204 of 204 frames, 0.65 px reprojection |
| Room (`phone_room.py`) | table 1400 x 806 x 736 mm, 6 mm deeper and 4 mm lower than the usual 1400 x 800 x 740; 0.25 deg between table and floor |
| Masks (`segment_sam2.py --at`) | 142 of 204 frames, median score 0.95; in the others the thermos is hidden or out of the picture |
| Thermos (`object_fit.py --turned --closed --min-mask-score 0.9`) | 15 held-out frames: IoU 0.958 mean, 0.935 min, outline 0.37 px off; 78 mm wide, 269 mm tall |
| Splat without the thermos (30 000 steps) | held out: PSNR 30.0, SSIM 0.92, LPIPS 0.15; 3.3 M Gaussians |
| Pick (L40S, MJWarp, 5 ms) | 3 of 3, lifted 14.1 cm and held 2 s, index, middle and thumb in contact, 0.6 deg tilt at the end |

The robot's pelvis is fixed, as at the hangar table. The grip, `{"point_in_palm": [0.1, 0.06, 0.0], "height_m": 0.09,
"approach_m": 0.22, "yaw_rad": -0.3}` with REACH 0.47,-0.12, comes from a MuJoCo copy of the pick.

```sh
python real2sim/phone_ingest.py VIDEO.mov --frames-only --out FRAMES      # each script's docstring has its uv line
python real2sim/phone_sfm.py poses FRAMES --out SFM
python real2sim/phone_room.py SFM --out DATA --table-length-mm 1400 [--assumed] [--expect-mm 800,740]
sky launch -y -d -c r2s-room -i 10 --down --env AT=X,Y,Z --env OBJECT=thermos --secret GH_TOKEN="$(gh auth token)" \
    real2sim/sky/room.sky.yaml                                            # AT: room.json's thing to take out
python real2sim/object_fit.py DATA thermos --turned --closed --min-mask-score 0.9 --physics    # with the node's masks
python real2sim/object_usd.py DATA/objects/thermos/fit --out USD
sky exec r2s-room -d --env ROOM=... --env OBJECT=... --env HEADING_DEG=90 --env REACH=0.47,-0.12 --env GRIP=... \
    --secret GH_TOKEN="$(gh auth token)" real2sim/sky/pick.sky.yaml
```

- The splat looks right only from where the phone was. Behind the table and the robot it is a blur, so both observers stand
  on the phone's side.
- The thermos' lowest few centimetres are whitish: its texture takes in some of the table there.
- Everything else on the table is fixed: part of the splat, with convex pieces for collision.

## Capture for the shared benchmark

One small area of the hangar with a table and one graspable object, about a minute, overlapping views of both.

- Unit env: `ETHRC_CAMERA_ZED_LEFT_COLOR=1` (the ZED's left eye in colour, bgr8, on the same topic), SLAM on with
  GLIM, so `/slam/odometry` is live.
- Topics: `/sensors/mid360/points`, `/sensors/mid360_imu/imu`, `/sensors/camera0_left/image_raw`,
  `/sensors/camera0_left/camera_info`, `/tf`, `/tf_static`, `/slam/odometry`; per-message zstd. No
  `/rt/*` topics. The dashboard's raw capture (512 MiB cap) fills in seconds with colour images, so record with
  an explicit topic list.
- Path: stand 1.5-2 m from the table, walk slowly around it once with the head turned to it, then a slower close pass
  (the LiDAR sees the tabletop from about 1 m). Keep people out of the camera's view.
- Measure by hand: table height, the object's dimensions and its position on the table (held-out checks).
- Check before comparing methods: ingest.py, then check_alignment.py (edge score, overlays) and coverage of the
  table in frames.json.

Open: the camera-to-LiDAR transform is the description's design value (humanoid-urdf #78 added pitch and roll mount
joints) plus the -2.65 deg turn check_alignment.py --search and the splat agree on; a target-based calibration would
settle it.

## Not done yet

- B for an object that is not round: the SAM 3D route has only run on the mug.
- Measured sizes and masses: the mug's and the thermos' are assumed, and so is the filmed room's scale.
- More than one free object in a filmed room: the masks, the fit and the cut each take one object at a time.
- C on our own scene: the station and pick run on master's hangar splat; the 11-18 room (collision.py's room.usda,
  the splat's USD) is not assembled into a pick scene yet, and the USD was not opened in Kit.
- A comparison of collision.py's pieces with the hangar collision on master (same hall, other frame).
