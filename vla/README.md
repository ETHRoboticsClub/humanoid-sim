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
| Thermos | `thermos_bake.py` (its fitted mesh's samples coloured from the frames), then `object_splat.py`: its own Gaussian splat trained on the video inside its SAM2 masks | GPU, the gsplat image |
| Render | `render.py` (`splat_scene.py`, `robot_points.py`): the head camera, the OAK-D W's colour imager in the crown mount (640 x 400, 129 x 81 deg, the unit's calibration; v1-v3: the ZED Mini's left eye, 640 x 360), from the room's splat with the objects moved and the robot drawn as surface Gaussians, 25 frames a second | GPU, the gsplat image (`real2sim/splat/Dockerfile`) |
| Dataset | `convert.py`: LeRobot v2.1 through GEAR-SONIC's exporter, the image cropped to the policy's view (`policy_image.py`) | CPU |
| Fine-tune | `finetune.sh`: GR00T N1.7-3B at Isaac-GR00T 708617f (the commit Controls' wire is written against) | L40S (an L4 runs out of memory) |
| Evaluate | `eval_mj.py` + `render_server.py` (`eval_node.sh`): the policy (`serve.py`) in the loop through Controls' GR00T wire, at 2.5 Hz with latency | GPU |

Nodes: `sky/node.sky.yaml` (CPU), `sky/gpu.sky.yaml` (renders, GR00T), then `gpu_setup.sh` as a job with the
GH_TOKEN and HF_TOKEN secrets. `assets/robot_points.npz` (not in git) comes from `robot_points.py` on the description's
MJCF (humanoid-urdf at gpu_setup.sh's pin); `assets/thermos_points.npz` (not in git) from `thermos_bake.py` on real2sim's
outputs for the filmed room (its frames and the thermos' masks and fitted mesh), and `assets/thermos_splat.npz` (not in
git) from `object_splat.py` on those and the bake. None is synced by Sky (gitignored):
rsync `vla/assets` to the node. A second GPU node can take shards from their ends (`render.py --reverse`):
each node skips the episodes whose video is already there.

What each episode randomizes (from the run after v3; v3's in brackets):
- **Stance and objects:** drawn wide, then kept only where the scripted arm can do the task from where the robot stands
  (`scene.py`: a plan check every 0.2 s of the motion, 1-1.5 s a draw, which agreed with the full plan on 69 of 70
  draws). Draws: the stance 0.34-0.46 m from the table's edge, ±15 cm aside, ±15 deg; the thermos ±10 / ±12 cm, the
  basket ±8 / ±10 cm and ±30 deg, the pushed basket ±6 / ±12 cm and ±25 deg; objects on the table and the thermos
  3 cm or more from the basket's rim (5 cm since v4). 11 % of pick draws and 9 % of push draws are kept. What the kept ones span
  (5-95 %): the table's edge 0.34-0.41 m ahead, the robot 20 cm aside and turned 28 deg; the thermos 0.42-0.54 m
  ahead and over 30 cm across, the basket over 34 cm across and 50 deg of turn; the pushed basket 29 cm across.
  [v3: stance ±2 cm, ±4 cm aside, ±3 deg; thermos ±3 cm, basket ±2 cm and ±8 deg, pushed basket ±1.5 / 2.5 cm and
  ±8 deg.] v4 also keeps each object inside a robot-frame zone where the scripted demonstration works in physics,
  not only in the plan (`robot_zone` in scene.json: the thermos 0.47-0.64 m ahead and -0.28-0.05 m aside, the basket
  -0.12-0.15 m aside; the pushed basket -0.07-0.12 m aside and turned -18-15 deg), and a third of its picks stand in
  the stance range's far half (`gen_mj.py --stance-x -0.06 0`: 0.40-0.46 m from the edge). Beyond the arm's reach
  the robot has to step: the walk-up episodes (`--walk`, v1) start 0.6-1.0 m back and stand wherever the walk stops
  (within 6 cm and 5 deg).
- **Physics:** mass and friction (the thermos is empty: 0.22-0.38 kg). Contact uses MuJoCo's elliptic friction cone with
  impratio 10: under the default pyramidal cone a squeezed thermos creeps out of the fingers.
- **Grasp:** half the picks arrive up to 3 cm off the thermos and correct on the way down, so the data shows the
  correction a policy needs.
- **Grip:** height, yaw and pitch.
- **Timing:** phase durations.
- **Camera:** the head on its measured seat ±4 deg (the seat's and the mount's play), roll ±2 deg, place ±4 mm, the
  image 20-60 ms older than the joint state [the ZED with the head pitched 20 ±3 deg down, roll ±1 deg, 40-100 ms].
- **Thermos:** its look turned about its axis (v4; it is round, so only the look turns), within the side the video saw
  well: the robot's camera faces its side at -75 to 45 deg of turn (`object_splat.py`'s spin_deg) [v1-v3: as filmed].
- **Look:** the robot as the lab's G1 looks (Unitree's photos): matte black Dex3 hands, silver-grey anodised arms and
  torso with highlights, the wrist's clevises grey, the wrist roll motor's ring, the waist, pelvis, hip pitch, feet
  and head dark [v1-v3: wrist pitch and yaw links dark, waist grey]; their shades, the highlights and the light are
  randomized, as are image gain, offset, contrast and noise. GR00T adds its own colour jitter in training.
- **Camera colours:** with `assets/camera_color.json` (`camera_color.py`, from a colour chart photographed by the phone
  and by the head camera, as LEGS calibrates its renders), every head-camera image is mapped to the robot camera's
  colours before the augmentation above. Not made yet (needs the photo pair); without it the images keep the phone's.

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
- The baked thermos still looked like a game asset next to the room: flat discs on a perfect surface, no texture finer
  than the samples. `object_splat.py` trains the thermos' own Gaussians (starting from the bake's) against the 125
  train frames that see it, inside its SAM2 masks, the render composited over a random colour (so it must be opaque
  exactly where the mask is), each frame with its own colour gain and offset (the phone's exposure, dropped after);
  the Gaussians stay within 5 mm of the fitted shape the physics uses. Held-out frames inside the mask: 22.0 dB
  (bake) to 28.0 dB. The Gaussians at the outline also learnt the table and the wall behind the mask's edge and
  showed them as white streaks when the thermos turned, so a 3 px band at the mask's edge is left out (25.7 dB, no
  streaks); Gaussians no frame saw straight on (31 %, the far side) go back to the bake's smooth colours, and the
  spin keeps the robot's camera on the seen side. Training only the Gaussians that face each frame (22.4 dB) did not
  help. v3's policy, trained on the mesh-textured thermos with the ZED view, still put the new thermos in the basket
  20 of 20 times (its own evaluation's seeds).
- The basket is already the room splat's own Gaussians, trained on the video. Training them alone inside the basket's
  SAM2 masks changed nothing (held-out 27.0 dB before and after), so the basket stays as it is.
- How far from the table: the stance is bounded by the arm. Nearer than 0.34 m (pelvis to the table's edge) the
  standing fingertips rest on the table; the far end is the reach, ~0.44 m for the pick and ~0.40 m for the push in
  v4's data (successful episodes per 2 cm of distance stay at 65-76 % for the pick up to 0.44 m). Letting the waist
  lean 0.3 rad instead of 0.2 in the pick did not do better (63 % against 71 %). Short walk-ins (10-50 cm back) did
  not work: below ~0.25 m/s SONIC's planner does not step, above it each start goes 15-30 cm, and it stops 5 cm and
  5 deg off, after which the plan from where it stands fails for most draws.
- The plan check passes places where the demonstration then fails in physics: the first v4 batch slipped or dropped
  the thermos when it stood nearer than 0.47 m or further right than -0.28 m (29 of 41 picks), and pushed the basket
  forward when it stood right of -0.07 m or turned past -18 deg. The robot-frame zones above raised the successful
  share from 46 % to 71 % (pick) and 29 % to 55 % (push).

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

## Results, v4 (2026-12-12): the OAK-D W, wide draws, the trained thermos

GR00T N1.7-3B from its base, pick + push at batch 32; 20 episodes per task on seeds 9000+ (never trained on), no pushes,
the camera, look and physics randomized as in training. "Wide": the objects and stance drawn as v4's data
(0.34-0.46 m from the table, ±15 cm aside, ±15 deg, the objects as above); "narrow": as v3 (0.36 m, ±2 cm, ±4 cm aside,
±3 deg, the objects ±2-3 cm).

| Data (rendered for the OAK-D W, v4's renderer) | Steps | Pick, wide | Push, wide | Pick, narrow | Push, narrow |
|---|---|---|---|---|---|
| v4: 250 picks, 202 pushes, wide draws | 2500 | 11 / 20 | 17 / 20 | 10 / 20 | 19 / 20 |
| v4 | 6000 | 8 / 20 | 15 / 20 | | |
| v3's episodes: 185 picks, 234 pushes, narrow draws | 2500 | | | 17 / 20 | 17 / 20 |
| v4's episodes, rendered with the fix below (v4fix) | 2500 | 13 / 20 | 15 / 20 | 14 / 20 | 16 / 20 |
| v4fix's and v3's episodes together (v5) | 2500 | 4 / 20 | 16 / 20 | 9 / 20 | 14 / 20 |
| v4fix's and 296 more wide picks: 546 picks, 202 pushes (v6) | 2500 | 15 / 40 | 15 / 20 | 9 / 20 | 13 / 20 |
| v6's episodes, the table top redrawn (v7, 3def88e) | 2500 | 22 / 40 | 17 / 20 | 13 / 20 | 14 / 20 |
| 393 picks, 298 pushes of the reworked demonstrations below, rendered as v7 (v8, 84c9209) | 2500 | 32 / 40 | 11 / 20 | 17 / 20 | 20 / 20 |
| v8's picks, the pushes regenerated with 19-25 cm of palm travel (v9, ab7ed65) | 2500 | 36 / 40 | 19 / 20 | 19 / 20 | 20 / 20 |

No falls. The missed picks knock the thermos 5-10 cm and never lift it. More steps did not help (loss 0.061 at 2500,
0.047 at 6000); v3's narrow episodes rendered the same way pick 17 / 20 at v3's placement where v4's wide ones pick
10 / 20: the wide draws thin the demonstrations near any one placement, and the policy's grasp is not yet precise
across them.

The rows above v4fix were rendered with the table drawn over the things' lower parts (next finding). With it fixed
the picks rose (27 of 40 against 21 of 40) and the pushes fell (31 of 40 against 36 of 40); with 20 episodes a cell
these moves are within what repeated runs give.

The table top redrawn (the grey-stain finding below) raised v6's picks from 15 to 22 of 40 (v7). Neither more of the
same kind of data helped: v3's narrow episodes mixed in (v5) and 296 more wide picks (v6, the
wide picks counted on 40 episodes) both picked less often than v4fix. 22 of v6's 25 missed picks never lifted the
thermos. The scripted demonstrations themselves were the next suspect (the next finding).

v8, trained on the reworked demonstrations (fewer picks than v7: 393 against 546), picks 32 of 40 wide and 17 of 20
narrow (v7: 22 and 13). The picks that never lift the thermos fell from 16 to 6 of 40 (wide) and from 7 to 1 of 20
(narrow): the grasp is what improved. The pushes went the other way on the wide draws (11 of 20 against 17 on the same
scenes) and up on the narrow ones (20 of 20 against 14). On 40 more wide scenes (seeds 9020+) v8 pushed 27 and v7 29
(10 scenes only v8 managed, 12 only v7): 38 of 60 against 46 of 60 wide, 58 of 80 against 60 of 80 over everything,
within what repeated runs give. The misses differ: every one of v8's 22 missed wide pushes moved the basket 3-5 cm left
where 6 are needed, while 10 of v7's 14 shoved it more than 8 cm forward or back. The push demonstrations do not explain
the short pushes: their stances spread as v7's (pelvis 0.34-0.38 m from the edge, 10th-90th percentile) and they move
the basket 10 cm (median) against v7's 9.5; the policy pushes more gently than they do. v9 pushes with 19-25 cm of palm
travel instead of 15-21 (ab7ed65; a 21-episode pilot moved the basket 10-15 cm, 12 median).

v9 (v8's picks as they were, the pushes regenerated so) pushes 19 of 20 and 37 of 40 on the wide scenes: 56 of 60
against v8's 38 and v7's 46, and 20 of 20 narrow. Of its 4 missed wide pushes 3 fell short and 1 shoved the basket
forward. Its picks, from the same pick data as v8, came out 36 of 40 wide and 19 of 20 narrow (v8: 32, 17), within
what repeated trainings give; the 4 missed wide picks never lifted the thermos. No falls.

- **Robotic, abrupt demonstrations and a fingertip grasp:** each phase of a scripted pick eased in and out on its own,
  so the hand stopped at every phase's end (13-16 stops in a pick), and the inverse kinematics flung the arm between
  the relaxed pose and the first grip pose: reference joint speeds of 9-12 rad/s, 6-7 rad/s measured. The grip point
  was 10 cm along the palm, past its end (8.7 cm): the fingertips met the thermos first and dragged it into the hand
  (2.6 cm median shove, 3.9 cm at the 90th percentile) and it slipped out on the way to the basket in 62 of 370 picks
  (b5). Now (`plan.py`) the arm goes from its relaxed pose to above the grip and back in joint space, one cubic each,
  straight or with the elbow bent further as it leaves and arrives (the hand comes up near the body first), else
  through a raised posture with the waist held, keeping the open hand 4 cm clear of the table and the basket; each of
  these runs, with the descent or the retreat, is one minimum-jerk motion under 3 rad/s; closed-loop corrections fade
  in instead of stepping the targets and leave these joint-space runs alone; and the hand comes down beside the
  thermos, its axis 6.2 cm along the palm, and moves the palm onto it as the fingers close. Over 274 picks (v8's
  batch c): reference peaks of 4 rad/s instead of 12 and an RMS jerk of 110 rad/s³ instead of 2700 (measured, with
  SONIC's own tracking: peaks 3.3 rad/s instead of 6.9); the median shove 1.7 cm (2.6 cm at the 90th percentile); 255
  of 274 planned picks put the thermos in the basket (93%, against 70%; none slipped out); a pick takes 13 s (12.7 s
  before). Most reaches still swing the elbow out and roll the wrist on the way and back (the raised-posture route).
  v8 is trained on these.
- **The table drawn over the things:** the renderer puts the room and the things together by depth, and the room's
  expected depth over the table is pulled towards the camera by the table's wide Gaussians and the haze above it.
  From the OAK's upright head the view grazes the table and the pull exceeds 10 cm, more than the 5 cm allowed: the
  table showed over the basket's floor and inner walls (white sheets inside it) and over the thermos' foot, as if both
  sat in the table (the ZED, 20 deg further down, saw less of it). `splat_scene.py` now draws whatever of a thing is
  nearer than where the ray meets the table's top in front of the room, drops the room's Gaussians standing on the
  table (haze; nothing of the room stands there), and clears and refills the table 5 cm round the basket's filmed
  place.
- **Grey stains on the table:** from the robot's head the view grazes the table's top, from lower and nearer than the
  phone ever filmed it. There the view-dependent colour of the top's flat Gaussians turns grey, and the big Gaussians
  under and beside the top, sorted by their centres, are drawn over it: grey streaks and blotches the real table does
  not have (splats are only reliable near the views they were trained from). `splat_scene.py` (`retop`) draws the top
  again as one opaque layer of 2 mm Gaussians, rasterized on its own and covering the room wherever the ray meets the
  top. Its colour is the room seen from above (as the video saw it): the tape kept as rendered, everything else the
  render's smooth trend (a quadratic in x and y), so the top is one plain material with its lighting gradient.

Checkpoints, datasets, episodes and evaluations: `s3://ethrc-g1-sim-artifacts-e7b63a50/runs/vla-thermos/2026-12-12/`
(`v4`: `ckpt`, `ckpt_6k`, `ds`, `data`, `eval`, `eval_6k`, `eval_narrow`; `v3oak`; `v4fix`).

## Deploying

- **Wire fix first:** the robot's checkout must have Controls #596 (merged 2026-12-11). Before it, the robot's bridge sends the hand state in another order than every unitree_g1_sonic dataset has.
- **Hand limits:** the bridge checks every hand frame against the joints' limits and sends none when one value is outside;
  it never clamps. The demonstrations close index_0 and middle_0 to 1.571 rad, and their limit is 1.5708, so the closed
  hand is refused whole. `serve.py` clamps the hand targets 0.001 rad inside the limits (`hand_limits.py`), and
  `eval_mj.py` refuses frames as the bridge does (`hand_frames_refused`).
- **Camera:** v1-v3 are trained on the ZED Mini's left eye in colour (`ETHRC_CAMERA_ZED_LEFT_COLOR=1`) with the head
  pitched 20 deg down; the head now carries the OAK-D W in the crown mount (humanoid-urdf camera0, the camera SLAM
  uses), which the run after v3 is rendered for: its colour stream as the bridge's `camera/head`, the head on its seat.
- **Placement:** stand the robot with the table's edge 0.36-0.37 m ahead of the pelvis for v1-v3 (nearer, the standing
  fingertips rest on the table), the objects as in the table above; v4 is trained for 0.34-0.44 m (pick) and
  0.34-0.40 m (push), ±15 cm aside and ±15 deg. Tape marks for v9's pick (`ood.py`, `at_tape`): the toes of the
  idling robot 24 cm from the table's edge (the pelvis 35-36 cm) and square to it; the bottle 14 cm in from the edge and
  20 cm to the robot's right; the basket's middle 25 cm in and 8 cm to the left, turned 10 deg clockwise. Nearer the
  table is better than further: over 100 picks (2026-12-17), 60 of 71 with the pelvis under 38 cm from the edge, 13 of 29
  further away.
- **Start:** on the robot a task starts from SONIC's idle stand (legs nearly straight, torso 6 deg forward, arms hanging);
  the demonstrations start from its default pose. From the idle stand v9 picked the bottle 11 times in 72. `serve.py`
  therefore answers the first 3 s of each task with `assets/entry_tokens.npy` (`entry_tokens.py`), which move the robot
  to the demonstrations' stand, and then lets GR00T go on (results below).
- **Latency:** 240 ms from image to frames works, 480 ms does not (results below). Keep the round trip under 300 ms.
- **Results as the robot runs it (2026-12-17, MuJoCo at 5 ms, physics and look randomized, pushes off, 18 s for the policy;
  from SONIC's idle stand, image through `robot_relay.py` as a JPEG, hand frames past a limit refused; no falls):**

  | Pick, v9 | Image to frames | In the basket |
  |---|---|---|
  | no entry, things 37 cm marks | 160-320 ms | 11 / 72 |
  | entry, 37 cm marks | 240 ms | 29 / 40 |
  | entry, 37 cm marks | 320 ms | 14 / 20 |
  | entry, 37 cm marks | 480 ms | 1 / 20 |
  | entry, the marks above (35.5 cm) | 240 ms | 29 / 35 |
  | entry, v9's own wide draws | 240 ms | 13 / 20 |
  | started in the demonstrations' stand, 37 cm marks | 240 ms | 17 / 20 |
  | push the basket 6+ cm left, entry | 240 ms | 14 / 20 |
- **SONIC bundle:** `gear-sonic-v1.1`, latent space `sonic.nvidia.com/v1.1`. The tokens are that decoder's; the low-latency bundle has another space.
- **Server:** run the checkpoint with `vla/serve.py --model-path CKPT` (in Isaac-GR00T's venv) on a GPU reachable from
  the robot: Isaac-GR00T's server, which crops the head camera's image as the training images were (the checkpoint's
  `vla_image.json`; the bridge keeps sending the whole 640 x 400). v1-v3 have no crop and also run with
  `run_gr00t_server.py --embodiment-tag UNITREE_G1_SONIC`. A checkpoint with a `vla_image.json` must not: it would see
  the whole image.
- **Server on Sky:** `vla/sky/serve.sky.yaml` (an L4 in Frankfurt) serves v9 on the node's own 127.0.0.1:5555 and keeps
  each call's image, state and answer. GR00T's server has no encryption and no login, so the robot reaches it through
  its own SSH tunnel, and registers `tcp://127.0.0.1:5555` (the bridge and the robot API run on the host's network).
- **Image as a JPEG:** the bridge sends each image uncompressed (768 kB) and drops answers that take longer than 0.8 s.
  `robot_relay.py` runs on the robot between the bridge (port 5555) and the tunnel (5556) and sends a JPEG. Measured
  from a laptop on the lab's 2.4 GHz Wi-Fi to the L4 in Frankfurt, 2026-12-17: 439 ms (median) and 15 of 100 calls too
  late without it, 222 ms and 4 of 150 with it; 137 ms of either is the server's.
- **Registration:** register it as a `gr00t/v1` task policy and start it with RUN_TASK_POLICY over the running SONIC operation.
