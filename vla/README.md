# A G1 VLA trained only on the filmed table (Real2Sim, LEGS-style)

Demonstrations for Isaac-GR00T's `unitree_g1_sonic` embodiment, the contract of the robot's GR00T bridge in Controls
(`ethrc_decoupled_inference_bridge`, `ethrc_gr00t_wire`): SONIC motion tokens and Dex3 hand targets as actions, the
head camera as `ego_view`. No teleoperation and no real-robot data. The approach is LEGS (Kim et al., CoRL 2026,
arXiv 2606.01458): scripted episodes simulated first, rendered afterwards over a Gaussian splat of the real scene.

Tasks at the hangar table filmed by phone (`real2sim/phone_room.py`, results/real2sim-room):

| Task | Prompt (one of three) | Scene |
|---|---|---|
| pick | put the blue bottle in the orange basket | the table's edge 0.37 m ahead of the pelvis, the thermos 0.51 m ahead in front of the right shoulder, the basket 28 cm to its left |
| push_basket | push the basket to the left | the empty basket lengthwise 0.58 m ahead, pushed 6+ cm left by the near half of its right wall, the palm open |
| pick, walking up | as pick | the robot starts 0.6-1.0 m back, up to 0.2 m aside and 15 deg turned, walks to the table |

## Pipeline

| Step | Script | Runs on |
|---|---|---|
| Scene | `make_assets.py`: table, wall and objects' collision from the filmed room | laptop |
| Physics | `gen_mj.py` (`plan.py`, `run_batch.sh`): Controls' MuJoCo G1 (ethrc_sim UnitreePlant) at 5 ms with SONIC (gear-sonic-v1.1, Controls' SonicRuntime) tracking scripted references | CPU (one SONIC thread per episode, ~2 GB each) |
| Render | `render.py` (`splat_scene.py`, `robot_points.py`): the head camera, the OAK-D W's colour imager in the crown mount (640 x 400, 129 x 81 deg, the unit's calibration; v1-v3: the ZED Mini's left eye, 640 x 360), from the room's splat with the objects moved and the robot drawn as surface Gaussians, 25 frames a second | GPU, the gsplat image (`real2sim/splat/Dockerfile`) |
| Dataset | `convert.py`: LeRobot v2.1 through GEAR-SONIC's exporter, the image cropped to the policy's view (`policy_image.py`) | CPU |
| Fine-tune | `finetune.sh`: GR00T N1.7-3B at Isaac-GR00T 708617f (the commit Controls' wire is written against) | L40S (an L4 runs out of memory) |
| Evaluate | `eval_mj.py` + `render_server.py` (`eval_node.sh`): the policy (`serve.py`) in the loop through Controls' GR00T wire, at 2.5 Hz with latency | GPU |

Nodes: `sky/node.sky.yaml` (CPU), `sky/gpu.sky.yaml` (renders, GR00T), then `gpu_setup.sh` as a job with the
GH_TOKEN and HF_TOKEN secrets. `assets/robot_points.npz` (not in git) comes from `robot_points.py` on the description's
MJCF (humanoid-urdf at gpu_setup.sh's pin); `assets/thermos_points.npz` (not in git) from `thermos_bake.py` on real2sim's
outputs for the filmed room (its frames and the thermos' masks and fitted mesh). Neither is synced by Sky (gitignored):
rsync `vla/assets` to the node. A second GPU node can take shards from their ends (`render.py --reverse`):
each node skips the episodes whose video is already there.

What each episode randomizes (from the run after v3; v3's in brackets):
- **Stance and objects:** drawn wide, then kept only where the scripted arm can do the task from where the robot stands
  (`scene.py`: a plan check every 0.2 s of the motion, 1-1.5 s a draw, which agreed with the full plan on 69 of 70
  draws). Draws: the stance 0.34-0.46 m from the table's edge, ±15 cm aside, ±15 deg; the thermos ±10 / ±12 cm, the
  basket ±8 / ±10 cm and ±30 deg, the pushed basket ±6 / ±12 cm and ±25 deg; objects on the table and the thermos
  3 cm or more from the basket's rim. 11 % of pick draws and 9 % of push draws are kept. What the kept ones span
  (5-95 %): the table's edge 0.34-0.41 m ahead, the robot 20 cm aside and turned 28 deg; the thermos 0.42-0.54 m
  ahead and over 30 cm across, the basket over 34 cm across and 50 deg of turn; the pushed basket 29 cm across.
  [v3: stance ±2 cm, ±4 cm aside, ±3 deg; thermos ±3 cm, basket ±2 cm and ±8 deg, pushed basket ±1.5 / 2.5 cm and
  ±8 deg.] Beyond the arm's reach the robot has to step: the walk-up episodes (`--walk`) start 0.6-1.0 m back and
  stand wherever the walk stops (within 6 cm and 5 deg).
- **Physics:** mass and friction (the thermos is empty: 0.22-0.38 kg). Contact uses MuJoCo's elliptic friction cone with
  impratio 10: under the default pyramidal cone a squeezed thermos creeps out of the fingers.
- **Grasp:** half the picks arrive up to 3 cm off the thermos and correct on the way down, so the data shows the
  correction a policy needs.
- **Grip:** height, yaw and pitch.
- **Timing:** phase durations.
- **Camera:** the head on its measured seat ±4 deg (the seat's and the mount's play), roll ±2 deg, place ±4 mm, the
  image 20-60 ms older than the joint state [the ZED with the head pitched 20 ±3 deg down, roll ±1 deg, 40-100 ms].
- **Thermos:** its look turned about its axis, any angle (the run after v3; it is round, so only the look turns): the
  label and the logo anywhere, and the side no frame of the video saw (its height's colour) [v1-v3: as filmed].
- **Look:** the robot as the lab's G1 looks (Unitree's photos): matte black Dex3 hands, silver-grey anodised arms and
  torso with highlights, the wrist's clevises grey, the wrist roll motor's ring, the waist, pelvis, hip pitch, feet
  and head dark [v1-v3: wrist pitch and yaw links dark, waist grey]; their shades, the highlights and the light are
  randomized, as are image gain, offset, contrast and noise. GR00T adds its own colour jitter in training.

What a demonstration must pass to be kept: the task's own check; the thermos never within 20 cm of the camera and the
hands never within 15 cm; the thermos moved at most 3 cm by the closing fingers and tilted at most 25 deg in the hand;
no fall; and no contact but the feet on the floor and the right hand on the task's object (any penetration of the
table, its legs, the wall, the other object or the robot itself rejects the episode; since v3). The basket push must
move the basket 6+ cm left, upright, at most 8 cm forward or back.

## Findings on the way

- SONIC moves the hips back when the waist leans (10 cm at 0.45 rad), so the reach is replanned from the measured
  pelvis every 0.2 s on the way down; the grip is set 14 cm up the thermos with the fingers tipped down, so the arm
  reaches it with ~0.1 rad of lean.
- A joint-mode reference injected into SONIC must re-anchor its heading (`_reinitialize_heading`), or after a walk the
  robot turns back to where it faced at the start.
- The Dex3 fingers need armature and implicit damping at 5 ms; an explicit 0.2 N m s/rad diverges.
- The ZED looks 18 deg down from the crown and sees 53 deg vertically: with the head joint at its 20 deg limit, objects
  must be ~0.5 m out to be in view at the grasp, and the view's top edge is 12 deg below the horizon. Carried over the
  basket's 22.5 cm rim, the thermos is at the camera's height: its upper half leaves the image during the carry
  (palm in view 66-94 % of the carry and release, the thermos' middle 6-80 %; everything before the lift ~100 %).
  Tilting the camera itself ~15 deg more would fix both.
- The description's head pitch joint turns about a provisional point 0.33 m below the head's seat; at 20 deg that puts
  the ZED 10 cm too far forward and 6 cm too low. `camera.py` turns the head on its seat (the head mesh's lowest point).
- gsplat sorts Gaussians by their centres' depth, so the table's wide flat Gaussians in front of a thing veil its foot
  (the thermos looked sunk into the table). `splat_scene.py` rasterizes the room and the things apart and composites
  them by depth, and darkens the table under the things (contact shadows). The ZED view is rendered at twice its size
  and area-averaged, as the camera halves its HD720 frames.
- v1's scripted pick succeeded 62 % of the time: 88 of 395 thermoses slipped out at the lift (pyramidal friction), the
  closing fingers shoved the thermos ~3 cm, and the open hand retreated up towards the ZED (13 cm from it). v2 uses the
  elliptic cone, drives the fingers to their joint limits, retreats the open hand to the right, and filters as above.

- v2's demonstrations touched the table in every episode: the stance put the table's edge 0.30 m ahead of the pelvis
  (0.22 m for the push), and SONIC's standing fingertips reach 0.345 m at the height of its underside, so the index
  finger rested on the top (8 mm deep, 13 of 13 picks checked) and the push wrists lay on it. The settle phase also
  swung the arm to the pre-grasp and back in its first 0.6 s (a jerk at every start), and the left hand brushed the
  hip and the table. v3 stands 0.36 m back, relaxes both arms out and down, plays the settle in joint space, and
  rejects any contact (above). The first v3 pushes still touched the table's edge on the way out or home (80 of 158):
  the hand now rises behind the edge before it comes forward, fingers down, and crosses it 18 cm up.
- v3's motion: the waist may not lean back (it leant 12-20 deg, the camera on the wall, on the way to and from the
  table); lift, carry and lower are one motion, carried 3-4.5 cm over the rim and let go 5-7 cm below it (about 15 cm
  of drop instead of 25) over the basket's nearest quarter; the waist turns 9-25 deg instead of 30; the thermos tilts
  13 deg in the hand (median) instead of 15.
- Frame rates: the robot's camera gives 30 Hz; the policy is given one image per query, 2.5 times a second, as the
  bridge queries it, and returns 40 frames (0.8 s) at 50 Hz. The training videos had a frame every 3 ticks (16.7 Hz),
  now every 2 (25 Hz); the review videos played 3x too fast (observer) or at 10 fps with the camera pane changing at
  2.5 Hz (evaluation); both are now real time at 25 fps. v1-v3's evaluation videos marked the policy's frames with a
  green border, which flashed 2.5 times a second; gone since, and what the policy's crop leaves out is darkened instead.
- The OAK-D W sees 129 x 81 deg: with the head upright the thermos stays in view through the carry, but the top third
  of the image is above what the phone filmed (black, with stray Gaussians), where the robot will see the room. The
  policy gets rows 150-399 of the 640 x 400 image (`policy_image.py`): the table, the things and the hands are below,
  at the top of the carry only the thermos' lid goes above the cut. `convert.py` crops the training images, and
  `serve.py` (Isaac-GR00T's server with the checkpoint's `vla_image.json`) crops what the bridge sends, so the robot
  side is unchanged.
- The thermos (v1-v3) was the fitted mesh's texture: the side no frame saw smeared into streaks, the steel band pink
  from the basket and the screwdriver reflected in it, the lid's top speckled, and one flat colour from every side.
  `thermos_bake.py` colours the mesh's samples from the frames themselves (a robust mean over the frames that see each
  sample squarely: 125 frames, 11 per sample in the median), gives the band and the lid their neutral grey, and fits
  how each height shines with the view (spherical harmonics of degree 2 per 4 mm of height, pooled round the axis), so
  the paint's sheen and the band's glints follow the camera and the thermos may be turned.

## Results, v1 (2026-12-11, glue push, before the fixes above)

**Data:**
- Pick: 251 episodes of 406 attempts (62 %).
- Push: 248 of 300 (83 %).
- Walk-up pick: 77 of 256 (30 %; misses are mostly stops too far for the reach, or a dropped thermos).

No falls in any of them.

**Policy:** GR00T N1.7-3B fine-tuned on pick + push for 6000 steps at batch 32 on one L40S (82 min, loss 1.32 to 0.05),
then 2000 more steps on pick + walk-up for the walking model (loss 0.034). Closed loop in `eval_mj.py`, through Controls' GR00T wire with the hand state as the exporter writes it (Controls #596). Seeds 9000+, never trained on.

| Task | Model | Success | Partial |
|---|---|---|---|
| thermos into the basket | pick + push | 5 / 20 (two runs of 10) | lifted it 12 / 20 |
| glue pushed 4+ cm left | pick + push | 4 / 10 | glue moved 8 / 10 |
| walk up 0.6-1.0 m, then thermos into the basket | + 2000 steps on pick + walk-up | 1 / 10 | lifted it 4 / 10 |

No falls in any evaluation. The policy is sampled, so repeated runs on the same seeds differ.

With the wire's old hand-state order (thumb, middle, index) the same model scored 0 / 30. It got the finger readings
shuffled, and its first reach collapsed (open-loop token error 0.15 against 0.02-0.08 otherwise). Replaying a recorded
token stream through SONIC's latent input reproduces the episode to 1-3 deg, so the deployment path itself is sound.

**Known limits:**
- **Push camera view:** in the glue push the ZED sees almost none of the near table, so the glue is mostly out of view and the policy pushes largely blind (v2 pushes the basket instead).
- **Fill patches:** where hidden objects stood in the splat there are pale patches, visible in the push view.

Checkpoints, datasets, raw episodes and evaluation videos: `s3://ethrc-g1-sim-artifacts-e7b63a50/runs/vla-thermos/2026-12-11/`
(`ckpt/pickpush/pickpush`, `ckpt/walkft/walkft/checkpoint-2000`, `ds/{pick,push,walk}`, `data/`, `eval/`).

## Results, v2, v2.1, v3 (2026-12-11, basket push)

Same model and evaluation as v1 (GR00T N1.7-3B from its base, pick + push, 6000 steps at batch 32; 20 episodes per task,
seeds never trained on, no pushes, the objects and stance drawn as in training).

| Data | Code | Pick: thermos in the basket | Basket pushed 6+ cm left |
|---|---|---|---|
| v2: ~200 per task | eaccd80 | 15 / 20 | 5 / 20 |
| v2.1: v2's picks, the pushes made again | eaccd80 | 16 / 20 | 10 / 20 |
| v3: 185 picks, 200 pushes, contact-clean | dec2c32 | 20 / 20 | 15 / 20 |

No falls in any of them. v3's five push misses all moved the basket 8-17 cm left, upright, but also 9-15 cm away from
the robot, past the 8 cm the check allows. v3 trained 82 min on one L40S (loss 0.048).

v3's picks were planned with the straight reach of dec2c32's parent (the hand rising and coming forward together); its
pushes with dec2c32's (rising first). Datasets, checkpoints, episodes, renders and evaluation videos:
`s3://ethrc-g1-sim-artifacts-e7b63a50/runs/vla-thermos/2026-12-11/{v2,v3}/` (`data`, `ds`, `ckpt`, `eval`).

## Deploying

- **Wire fix first:** Controls #596 must be merged first. Before it, the robot's bridge sends the hand state in another order than every unitree_g1_sonic dataset has.

- **Camera:** v1-v3 are trained on the ZED Mini's left eye in colour (`ETHRC_CAMERA_ZED_LEFT_COLOR=1`) with the head
  pitched 20 deg down; the head now carries the OAK-D W in the crown mount (humanoid-urdf camera0, the camera SLAM
  uses), which the run after v3 is rendered for: its colour stream as the bridge's `camera/head`, the head on its seat.
- **Placement:** stand the robot with the table's edge 0.36-0.37 m ahead of the pelvis (nearer, the standing fingertips
  rest on the table), the objects as in the table above.
- **SONIC bundle:** `gear-sonic-v1.1`, latent space `sonic.nvidia.com/v1.1`. The tokens are that decoder's; the low-latency bundle has another space.
- **Server:** run the checkpoint with `vla/serve.py --model-path CKPT` (in Isaac-GR00T's venv) on a GPU reachable from
  the robot: Isaac-GR00T's server, which crops the head camera's image as the training images were (the checkpoint's
  `vla_image.json`; the bridge keeps sending the whole 640 x 400). v1-v3 have no crop and also run with
  `run_gr00t_server.py --embodiment-tag UNITREE_G1_SONIC`. A checkpoint with a `vla_image.json` must not: it would see
  the whole image.
- **Registration:** register it as a `gr00t/v1` task policy and start it with RUN_TASK_POLICY over the running SONIC operation.
