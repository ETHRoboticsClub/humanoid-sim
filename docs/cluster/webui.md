# Using humanoid-webui with the G1 Isaac Lab simulation

Run the `sky/cluster` commands from a humanoid-sim checkout with `CONTROLS_DIR` set to the
Controls checkout ([cluster setup](README.md)).

The WebUI controls policies and simulation through the instance's Robot API.
**Isaac** embeds its live noVNC viewport; PICO tracking uses a separate SSH
tunnel. Start the instance, WebUI and tunnels using
[cloud teleop setup](README.md) before following this guide.
For the ETHRC V1, including the current policy-compatibility gate, use
[V1 Isaac Lab simulation, policy validation and dataset export](v1-setup.md).

## Connect and find the controls

Open **http://127.0.0.1:5173/** and connect to **https://127.0.0.1:8082**.
Accept the instance's self-signed certificate at the HTTPS address if prompted.
Confirm **Connected** and **Simulation** before operating.

| WebUI area | Use it for |
| --- | --- |
| Control-status menu | Acquire/release the lease and Arm/back-drive. Only the lease owner can command the robot. |
| Run | Start SONIC, follow its state, start XRoboToolkit and assign teleop input. |
| Monitor → Isaac | Watch the live Isaac/noVNC viewport. |
| Sim Tools | Watch Isaac, lower/raise the gantry, release the rope and Reset. |
| System | Inspect components and reported blockers. |

The Run page's 3D model is separate from noVNC. **Model unavailable** there does
not by itself mean Isaac stopped; check **Monitor → Isaac**.

## Start teleoperation

1. **Acquire the lease**, unless your browser already owns it. In **Run →
   Teleop**, select **XRoboToolkit** and click **Start XRoboToolkit** if stopped.
2. **Connect the PICO.** Use the PC's `teleop-sim` 5 GHz hotspot. In the headset's
   XRoboToolkit app, enter **10.42.0.1**, enable **Send**, and disable **Switch
   w/ A Button**. Wake both controllers and set up the body/feet trackers.
   Wait for tracked inputs in the WebUI; “running” alone does not confirm tracking.
3. **Arm.** Wait for **Lease, armed**. Arming resumes physics after Reset.
4. **Start SONIC.** Select **gear-sonic-v1.1 → Rollout**. Keep the default
   checkpoint starting pose, read the runtime's notices/checks and confirm
   **Yes**. Wait for the policy to report **Running**.
5. **Put the robot on the ground.** Open **Sim Tools → Isaac**. Hold **Lower**
   until both feet contact the floor and the rope is slack, then click
   **Release**. Confirm the policy remains running. **PageDown** also lowers
   while Sim Tools has focus; **Raise/PageUp** reverses it. No `9` shortcut is
   needed. Release unhooks the rope; it does not lower the robot.
6. **Assign the input.** Return to **Run → Teleop** and click **Drive
   gear-sonic-v1.1 from teleop**; this assignment is not automatic.
7. **Calibrate and start Walk.** Stand upright with arms at your sides. Press
   **A+B+X+Y together once**, then release. Wait for **Walk**, and check that a
   small joystick command produces corresponding movement in noVNC.
8. **Optionally switch to Whole body.** Press **A+X** from Walk, with body
   tracking available. It changes mode; it is not a second start command.

| Controller combination | Effect |
| --- | --- |
| A+B+X+Y while OFF | Calibrate and enter Walk. |
| A+X from Walk | Switch to Whole body. |
| A+B+X+Y while active | Request Stop of the policy. |

Confirm the reported mode and actual motion. Both controllers must be tracked
for reliable button input. Keep the browser connected to renew its lease.

## Record and upload a take

The recording backend lives in Controls, not humanoid-webui. A visible Record
button is therefore not proof that the deployed Robot API supports recording.
Start the stack from a Controls revision that includes the dataset backend, and
start it with `HF_TOKEN_DIR` as described in the
[upload-token setup](g1-setup.md#5-start-g1-physics-controls-sonic-services-and-novnc).

1. Open **Data** and create a dataset. Review the declared streams and any
   blockers before continuing. Dataset creation fixes that stream schema; exclude
   an optional unavailable stream deliberately instead of ignoring its warning.
2. Acquire control, arm and start the policy or teleoperation workflow. A policy
   is useful here because it establishes a complete applied reference for every
   body joint.
3. In the **Episode** section on **Run** or **Data**, select the dataset, enter a
   non-empty task label and start recording. The execution strip must change from
   waiting to recording and its frame count must increase while the robot moves.
4. Stop the motion and choose **Save episode**. Wait for **SAVED** and verify that
   the saved episode has more than zero frames. A take with zero frames is a
   failed validation: read the displayed blocker, restore the missing joint or
   sensor stream, and record a new take.
5. On **Data**, set a new Hugging Face repository such as
   `your-account/v1-policy-validation`, keep it private unless publication is
   intended, and upload. Wait for **COMPLETED**, then open the returned Hub URL
   and use the dataset visualizer to verify that joint motion and policy state
   match the Isaac viewport.

Recording does not command the robot. It keeps the first uninterrupted sequence
of valid frames: disarming, a stop, a lost sensor or an unavailable commanded
joint ends that episode segment. Policy start and stop do not end it; the
`policy_running` column records those transitions. Never paste or commit the
Hugging Face token.

## Stop, reset and retry

Use **Stop** and verify the operation ends. Stop XRoboToolkit and release the
lease when finished. Shut down the cloud instance separately using the setup guide.

If the simulated robot fell or needs a fresh starting pose:

1. Acquire control if needed and click **Sim Tools → Reset** once.
2. Wait for the upright, paused robot and the WebUI to reconnect. Reset replaces
   the runtime and ends its old lease; this is expected.
3. Acquire a new lease, then resume at **Arm** above. Check XRoboToolkit tracking
   and restart/reconnect it if needed. Another Reset would repeat the cycle.

Read reported blockers before retrying failed commands. Known WAN lease and
stopped-policy recovery issues are in the
[setup guide](g1-setup.md#9-change-scenes-or-recover-a-session).

## Change the scene

The current default is **empty**, a flat ground plane with a simulated gantry.
There is no WebUI scene selector. Switching to the mapped **hangar** requires
restarting the remote stack with `SIM_ENVIRONMENT=hangar`; see the
[scene-change procedure](g1-setup.md#9-change-scenes-or-recover-a-session).
Camera navigation in noVNC only changes the view and needs no restart.
