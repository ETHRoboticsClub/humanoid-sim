# Ordered authority and command frame consumed by the joint controller. One
# authority publisher emits every lifecycle and command frame for its runtime.
std_msgs/Header header

# Every receiver refuses a frame other than a stop whose header.stamp is unset, ahead of
# its clock, or older than this when it takes the frame: the frame no longer states the
# authority's current intent. A receiver that takes plant time on its own /clock
# subscription admits the lead ethrc_control_contract.body.PLANT_STAMP_LEAD_S allows.
# The robot API streams at 50 Hz, far inside the bound.
uint64 MAX_STAMP_AGE_NS=500000000

# A receiver holds one grant. A GRANT naming the active one (same runtime,
# session, grant and source, newer sequence) reinstalls it at the final
# controller, which drops its grant during a native joint zero; any other is refused.
uint8 KIND_GRANT=1
uint8 KIND_COMMAND=2
uint8 KIND_REVOKE=3
uint8 KIND_HOLD=4
# Ends any grant and fences commands. Receivers check only robot_id and
# stop_profile_id: no session, grant, stamp age or sequence order refuses a stop,
# and an out-of-order one never lowers the sequence floor.
uint8 KIND_STOP=7
uint8 KIND_MODE=8
uint8 KIND_ARM=9
uint8 KIND_MANUAL=10
# Releases the body emergency-stop latch the final controller owns (BodyEstop.srv
# sets it). Validated like ARM: it must name the live receiver grant, and it
# carries no command, mode, stop, lifetime or clear_latches field. Clearing
# never arms; the robot API sends it as the first step of an ARM with
# clear_latches. The controller answers APPLIED once the release is durably
# recorded (or no latch stood), REJECTED with the cause otherwise.
uint8 KIND_CLEAR_ESTOP=11
# Powers off only the named control scope through its safety lane.
uint8 KIND_POWER_OFF=12
# Binds the receiver's live grant to the sending authority runtime: it names the live
# grant (grant_id, component_session_id, source_id) under the new authority_runtime_id.
# Refused while no grant is live or it names another grant. Nothing is fenced and the
# reference is kept: what runs under the grant runs on. The sequence floor restarts at
# this frame for the new runtime, and every later frame must carry that runtime. A
# grant has no lifetime: it ends only by REVOKE, STOP, or a receiver restart, so a
# restarted authority adopts it. A loop session whose ADOPT a receiver refused sends
# another ADOPT naming its previous runtime, rebinding any receiver that took the first.
# Carries no command, mode, stop or clear_latches field.
uint8 KIND_ADOPT=13

uint8 MODE_POWERED=1
uint8 MODE_STIFF=2
# MODE captures feedback in the controller, never browser-supplied positions.
uint8 body_mode
uint8 kind
# ARM only: operator-approved trip clearing for this armed session. A trip (a
# command outside the drive's window, a sustained torque overload or another
# master guard; the final controller owns them all) lasts at most one armed
# session: with clear_latches the Arm releases every such trip and re-enables
# the drive; without it the Arm is refused while any trip stands, naming the
# tripped drives (identity arm_error). Neither touches lost feedback, drive
# faults or failed gain writes, which keep their own gates. While the body
# emergency-stop latch stands every Arm is refused whatever clear_latches says;
# only KIND_CLEAR_ESTOP releases it.
bool clear_latches

string robot_id
string authority_runtime_id
string component_session_id
string grant_id
string source_id
# Independent Joint Host control domain. Body and each hand keep separate grants,
# sequence floors, Arm and power state. Emergency stop remains robot-wide.
string control_scope "body"

# Strictly increasing for every frame in one authority runtime. Zero is invalid.
uint64 sequence

# Client input sequence for MANUAL_CONTROL; zero for non-input commands.
uint64 input_sequence

# Present on COMMAND or MANUAL. MANUAL carries only explicitly selected joints.
# Joint coordinates are semantic radians. A COMMAND is a stream (a policy's targets, a
# planned path): where the description sets a runaway rule, once a joint's reference has
# caught up with it, each frame's position is the reference at once, as in the simulators
# policies are trained in, and a position farther than the runaway step from the joint's
# last target trips its mechanism (frozen) and refuses the frame. A MANUAL target, every
# frame until the reference catches up (a mechanism's first command, after a stop, hold
# or revoke, after a MANUAL frame), and every frame without a runaway rule moves at
# the joint's velocity limit. Either way, where the description sets a runaway rule, the
# reference stays within its step of the measured position.
string[] joint_ids
float64[] positions_rad
# COMMAND and MANUAL, optional: each joint's velocity at positions_rad in rad/s, in joint_ids
# order; empty is zero for every joint, and a hold joint's entry is zero. The receiver
# admits it against the joint's velocity limits, feeds it forward, and advances the
# joint's reference along it from positions_rad until the next frame, for at most its
# own bounded interval (JointHost: kVelocityExtrapolationS). A sender streaming a path
# sends frames well inside that interval.
float64[] velocities_rad_s
# COMMAND only: the final receiver refuses the complete frame if any safety
# projection would substitute a different endpoint. It never bypasses a gate.
bool require_exact_positions
# COMMAND only: the subset of joint_ids carried at their existing reference to
# keep uncommanded drives steady. The receiver drops a hold joint
# whose drive (or mechanism partner) is tripped or latched and refuses the frame
# only when a requested joint touches such a drive.
string[] hold_joint_ids

# Present on REVOKE and STOP. The receiver implements HOLD locally; other profiles
# still fence commands here and are confirmed by their mechanism readback.
string stop_profile_id
