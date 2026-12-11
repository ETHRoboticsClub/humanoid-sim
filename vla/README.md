# A G1 VLA trained only on the filmed table (Real2Sim, LEGS-style)

Demonstrations for Isaac-GR00T's `unitree_g1_sonic` embodiment, the contract of the robot's GR00T bridge in Controls
(`ethrc_decoupled_inference_bridge`, `ethrc_gr00t_wire`): SONIC motion tokens and Dex3 hand targets as actions, the
head camera as `ego_view`. No teleoperation and no real-robot data. The approach is LEGS (Kim et al., CoRL 2026,
arXiv 2606.01458): scripted episodes simulated first, rendered afterwards over a Gaussian splat of the real scene.

Tasks at the hangar table filmed by phone (`real2sim/phone_room.py`, results/real2sim-room):

| Task | Prompt (one of three) | Scene |
|---|---|---|
| pick | put the blue bottle in the orange basket | thermos 0.50 m in front of the pelvis, basket to its left |
| push | push the glue stick to the left | glue stick 0.47 m in front, lying |
| pick, walking up | as pick | the robot starts 0.6-1.0 m back, up to 0.2 m aside and 15 deg turned, walks to the table |

## Pipeline

| Step | Script | Runs on |
|---|---|---|
| Scene | `make_assets.py`: table, wall and objects' collision from the filmed room | laptop |
| Physics | `gen_mj.py` (`plan.py`, `run_batch.sh`): Controls' MuJoCo G1 (ethrc_sim UnitreePlant) at 5 ms with SONIC (gear-sonic-v1.1, Controls' SonicRuntime) tracking scripted references | CPU (one SONIC thread per episode, ~2 GB each) |
| Render | `render.py` (`splat_scene.py`, `robot_points.py`): the ZED's left eye, 640 x 360 fisheye, from the room's splat with the objects moved and the robot drawn as surface Gaussians | GPU, the gsplat image (`real2sim/splat/Dockerfile`) |
| Dataset | `convert.py`: LeRobot v2.1 through GEAR-SONIC's exporter | CPU |
| Fine-tune | `finetune.sh`: GR00T N1.7-3B at Isaac-GR00T 708617f (the commit Controls' wire is written against) | L40S (an L4 runs out of memory) |
| Evaluate | `eval_mj.py` + `render_server.py` (`eval_node.sh`): the policy in the loop through Controls' GR00T wire, at 2.5 Hz with latency | GPU |

Nodes: `sky/node.sky.yaml` (CPU), `sky/gpu.sky.yaml` (renders, GR00T), then `gpu_setup.sh` as a job with the
GH_TOKEN and HF_TOKEN secrets.

What each episode randomizes:
- **Stance:** ±4 cm and ±5 deg (walking: wherever the walk stops, within 6 cm and 5 deg).
- **Objects:** places ±3-4 cm, basket turned ±8 deg, glue ±25 deg.
- **Physics:** mass and friction.
- **Grip:** height, yaw and pitch.
- **Timing:** phase durations.
- **Camera:** head pitch 20 ±3 deg, ZED roll ±1 deg and place ±4 mm, the image 40-100 ms older than the joint state (the ZED's latency).
- **Look:** robot shell and joint colours, light on the robot, image gain, offset, contrast and noise. GR00T adds its own colour jitter in training.

## Findings on the way

- SONIC moves the hips back when the waist leans (10 cm at 0.45 rad), so the reach is replanned from the measured
  pelvis every 0.2 s on the way down; the grip is set 14 cm up the thermos with the fingers tipped down, so the arm
  reaches it with ~0.1 rad of lean.
- A joint-mode reference injected into SONIC must re-anchor its heading (`_reinitialize_heading`), or after a walk the
  robot turns back to where it faced at the start.
- The Dex3 fingers need armature and implicit damping at 5 ms; an explicit 0.2 N m s/rad diverges.
- The ZED looks 18 deg down from the crown and sees 53 deg vertically: with the head joint at its 20 deg limit, objects
  must be ~0.5 m out to be in view at the grasp. Tilting the camera itself ~15 deg more would quadruple the margins.

## Results (2026-12-11)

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
- **Push camera view:** in the glue push the ZED sees almost none of the near table, so the glue is mostly out of view and the policy pushes largely blind. Put the glue ~0.55 m out, or tilt the camera more.
- **Fill patches:** where hidden objects stood in the splat there are pale patches, visible in the push view.
- **Robot colours:** the robot's look is randomized, not yet matched to ZED frames of the real arms.

Checkpoints, datasets, raw episodes and evaluation videos: `s3://ethrc-g1-sim-artifacts-e7b63a50/runs/vla-thermos/2026-12-11/`
(`ckpt/pickpush/pickpush`, `ckpt/walkft/walkft/checkpoint-2000`, `ds/{pick,push,walk}`, `data/`, `eval/`).

## Deploying

- **Wire fix first:** Controls #596 must be merged first. Before it, the robot's bridge sends the hand state in another order than every unitree_g1_sonic dataset has.

- **Camera:** `ETHRC_CAMERA_ZED_LEFT_COLOR=1` in the G1's unit env. The bridge needs a colour stream; humanoid-sim #195 does the same in the sim.
- **Head:** lock the head at 20 deg down.
- **Placement:** stand the robot ~0.30 m from the table's edge, with the objects as in the table above.
- **SONIC bundle:** `gear-sonic-v1.1`, latent space `sonic.nvidia.com/v1.1`. The tokens are that decoder's; the low-latency bundle has another space.
- **Server:** run the checkpoint with Isaac-GR00T's `run_gr00t_server.py --embodiment-tag UNITREE_G1_SONIC` on a GPU reachable from the robot.
- **Registration:** register it as a `gr00t/v1` task policy and start it with RUN_TASK_POLICY over the running SONIC operation.
