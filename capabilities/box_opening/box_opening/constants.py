"""Shared constants: arm facts and runner defaults (spec §3, §6)."""

import os
from collections import namedtuple
from pathlib import Path


def state_dir(env=None):
    """Where run logs, captures, generated worlds and calibration residuals
    are kept: ~/.ros/box_opening, or $BOX_OPENING_STATE. The
    stub harnesses point it at their own folder — their synthetic runs once
    filled the real residuals file (2026-09-17), and the every-run captures
    are pruned to the newest few, real or not."""
    env = os.environ if env is None else env
    return Path(env.get("BOX_OPENING_STATE") or Path.home() / ".ros" / "box_opening")


def load_yaml(f):
    """yaml.safe_load of the open file `f`, through libyaml's C loader where this PyYAML has it,
    else the pure-Python SafeLoader: the same documents (every config file compared), parsed
    ~25x faster (ankou_pink.yaml 33.5 ms -> 1.2 ms on the Jetson, before the scene look)."""
    import yaml

    return yaml.load(f, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


VIZ_ENV = "BOX_OPENING_VIZ"  # 1 (or on, true, yes): a Foxglove view of the run (perception/viz)
# 1 (or on, true, yes): each --execute mission keeps its camera frames (detection_set.MissionFrames)
MISSION_FRAMES_ENV = "BOX_OPENING_MISSION_FRAMES"
# The scene camera checked against the wrist camera within a run (perception/camera_check; the node's
# camera_check): "run" (unset and any unknown word too), the two cameras' disagreement about where the
# container is is measured wherever both are known to have the same one, and box opening's own reading of
# the scene camera is turned by it for the rest of that run; "none", the scene camera as its mount has it,
# as before 2026-11-20. Nothing is carried from one run to the next.
CAMERA_CHECK_ENV = "BOX_OPENING_CAMERA_CHECK"
# The look's aim taken while the arm flies (the node's `aim_moving`, tasks/reach_press.aim_moving_mode; owner
# 2026-12-07: "create ... 24"): "shadow" (unset, or anything else, too), the aim taken in flight computed and recorded
# beside the standing aim, which decides as before; "on", the one taken in flight decides where it proves itself,
# else the standing aim; "off", none taken in flight, as before 2026-12-07
AIM_MOVING_ENV = "BOX_OPENING_AIM_MOVING"


def _env_on(name, env=None):
    env = os.environ if env is None else env
    return str(env.get(name, "")).strip().lower() in ("1", "on", "true", "yes")


def mission_frames_enabled(env=None):
    """Whether an --execute mission keeps what its cameras saw (detection_set.MissionFrames):
    only where $BOX_OPENING_MISSION_FRAMES says 1 (or on, true, yes). A debug switch, off by
    default: a mission's frames are about 10 MB, written uncompressed, and only the newest
    detection_set.MISSIONS_KEPT are kept."""
    return _env_on(MISSION_FRAMES_ENV, env)


def viz_enabled(env=None):
    """Whether a run draws its perception for Foxglove (perception/viz):
    only where $BOX_OPENING_VIZ says 1 (or on, true, yes). Off by
    default: it has not yet been watched on the robot (2026-10-28), and its
    longest step no checkpoint breaks, the marker type's ~27 ms import (a
    mission thread waking inside it waited 3-5 ms for the GIL, up to 17
    with the Jetson loaded), lands once a run in the mission's first quiet
    second, which may be a motion. Off, a run is what it was without it.
    Here, not in viz: a run with it off never imports that module
    (press_demo.start_viz)."""
    return _env_on(VIZ_ENV, env)


# Gen3 home joints in controller order. TEMPORARY HOME (owner, 2026-11-09): flatbot's arm now sits 8 in
# (0.2032 m) further forward on the chair, and the old HOME (2026-10-21: [0.067, -1.897, -3.137, -2.269,
# -0.211, -0.683, 1.725]) and the pose the arm was left in both stand inside the measured arm-side
# armrest box (rammp-deployments #151, its boxes moved back 0.2032 m). This one holds the hand where
# that pose had it (x 0.330, y 0.077, z 0.560 in arm_mount) with the elbow swung 1.4 rad out along the
# arm's self-motion, away from the chair: every planner sphere 11 mm outside the padded chair and user
# boxes; the arm's meshes 49 mm from the armrest and 42 mm from the user. joint_3 is written in
# (-pi, pi], as the arm reports it (every comparison uses ang_diff).
HOME = [0.4425, -1.5718, -2.9033, -2.1048, -0.7412, -0.9194, 2.1631]
# The pose above is the BUILT-IN rest pose: flatbot's. A robot's own comes from its config at a run's start
# (runtime/rest: the arm driver's presets.home in the robot's arm_presets.yaml) and is written INTO this
# list, never bound to another one. 2026-11-19: the same arm on the Gen1.5 chair (rammp-deployments
# gen_1_5) stands 33 mm inside that chair's padded arm-side armrest at the pose above, and the planner
# plans nothing from there. Every module that imports HOME holds this one list and reads it when it is
# called, never at import (test_rest_pose holds the package to that), so the look, the wrist's front
# views, the planner's branch and the reach grids' key all follow the robot's pose.
HOME_BUILT_IN = tuple(HOME)
JOINTS = ["joint_%d" % i for i in range(1, 8)]

NODE_NAMESPACE = "/rammp_curobo"  # the planner container's actions and service
REQUIRED_RMW = "rmw_cyclonedds_cpp"  # driver and planner containers speak Cyclone
# The kinova-gen3-ros2 driver (sheppy's `arm` node): trajectories and the gripper.
EXECUTE_ACTION = "/execute_joint_trajectory"
GRIPPER_SETPOINT_TOPIC = "/setpoint/gripper"
GRIPPER_STATE_TOPIC = "/gripper_state"
# Sent with every gripper setpoint — the driver keeps neither between commands.
# speed: fraction of the maximum closing speed. force: a CURRENT CEILING
# (fraction of 1.0 A) the fingers stall at, not a force setpoint. Both are the
# driver's defaults; tune at the bench against open_box.grip_band.
GRIPPER_SPEED = 1.0
GRIPPER_FORCE = 0.5

# Cruise fraction for free-air motion, NOT a time dilation: a leg's speed
# scales the per-joint velocity cap it cruises at (0.9 x the joint limit,
# RetimeParams.vmax_margin), and the re-timed profile eases out of rest and
# into the arrival on its own — which is what gives a full-speed cruise the
# settled arrival a uniform 0.75 was once bought for (owner, 2026-09-16).
# The press stroke has its own speed (press_demo.speed).
TRANSIT_SPEED = 1.0
# The base sweep that looks for the box. Slower than a transit because it
# exists to SEE, not to arrive: the coarse detector needs frames it can lift
# through TF while the arm is moving, and the leg is cancelled the instant
# one of them commits (runtime/legs.py stop_when).
SEARCH_SPEED = 0.35
CONTACT_SPEED = 0.15
# A drag-guarded straight line in free air that moves up or away from
# anything it could touch, flown only after an at-rest check (or in place,
# pivoting about the fingertip): the reach-out's rise, slide out and back
# off, the depth press's turn, rise and centring. Every line toward the lid,
# or loaded, stays at CONTACT_SPEED in a guarded run; a compliant run, which
# nothing it reads stops, flies its free-air lines faster still
# (COMPLIANT_FREE_LINE_SPEED). Run 2026-10-22 20:04 flew its turn, rise and
# back off at 0.15: 18 s of a 45 s press; the compliant 2026-10-27 16:23 its
# re-aim, slide in and clear: 10.5 s.
FREE_LINE_SPEED = 0.3
# A compliant run's free-air lines (reach_press.free_line_speed): the re-aim,
# the slide in or the walk, the turn, the rise off the hold, the way down
# backwards, the grip's way back up, the clears and the retreat from the lid:
# the same plan-free lines, the same positions, at 1.8x FREE_LINE_SPEED. Only
# there: a compliant run is re-timed under the wrist's ceiling
# (COMPLIANT_QD_CEILING, Runner.retime_params), and without it these lines
# would ask arm_joint_6 0.51-0.60 rad/s at 0.55, past the ~0.54 it makes.
# 2026-10-28 16:23 walked between the tilted look and the hand turned down
# 60 mm over the button four times (the way in, the way back, the grip's way
# in, its back out): the walks were 15.9 s of the run's 29.4 s from the scene
# fix to home, at 0.3. Offline, under the ceiling, the compliant ease and the
# junction ceiling (COMPLIANT_JUNCTION_SPEED), on flatbot's URDF with the
# mission's own legs: 16:23's way in 7.26 -> 5.65 s, way back 5.11 -> 3.49,
# grip in 5.28 -> 3.75, back out 4.91 -> 3.39, lift and clear 1.74 -> 1.44,
# retreat and home 3.97 -> 3.70; 15:45's way in 8.40 -> 7.09, way out
# 7.35 -> 6.28. The shoulder and elbow then run up to 0.69 rad/s
# (0.55 x 0.9 x 1.396), the wrist at most its 0.45; 15:45's looks ran
# arm_joint_2 at 1.50-1.62 without a fault. The lines meet each other and
# the legs around them as they did at 0.3 (COMPLIANT_JUNCTION_SPEED); the
# legs that meet the button, the knob or the table keep their own speeds.
# Nothing plans or collision-checks these lines at any speed (rammp-curobo
# #23, #43): they fly where the proof put them, faster.
# 0.55 -> 0.8 (owner 2026-12-04: "implement all changes and fixes", the
# faster cruise of every free-air line away from the user): run 4 of 12-04
# (21:31, flown at 0.25x) spent ~1.8 s of full-speed time on the retreat and
# ~2.6 s on the grip's rise. Joints 1-4 then cruise at up to 1.005 rad/s
# (0.8 x 0.9 x 1.396), under the 1.255 the look's arm_joint_2 is asked at
# TRANSIT_SPEED in the same impedance (11-11..11-20, its lag 75-78 mrad, no
# fault); the wrist joints stay at their COMPLIANT_QD_CEILING, the junctions
# at COMPLIANT_JUNCTION_SPEED and every sphere near the user at the body's
# near_user speed (config/robot_body.yaml), whatever this is.
COMPLIANT_FREE_LINE_SPEED = 0.8
# A compliant run's junctions (RetimeParams.junction_cruise,
# Runner.retime_params): the sample two chained legs share, and the one on
# either side of it, cruise no faster than this, whatever the legs' speeds.
# A junction otherwise takes the lower of its two legs' fractions, and the
# re-timer's corner bounds budget its turn over both adjacent intervals
# while the driver's quintic turns it inside the shorter one. At
# COMPLIANT_FREE_LINE_SPEED without it (offline 2026-10-28, flatbot's URDF,
# the full run's executions at 30 boxes 0.50-0.80 m out) 79 of 393 junctions
# flowed faster than at 0.3, up to 1.83x: the slide in into the turn at
# (0.68, -0.35) 0.50 -> 0.92 rad/s, the quintic asking arm_joint_6 for 65
# rad/s^2 where 0.3 asked 19; the rise into the walk back at (0.56, -0.25)
# 0.53 -> 0.72, arm_joint_1 101 where 55; at 16:23's box the three 142 deg
# turns (the rise or the grip's way up into the walk back, the grip's walk
# into its approach; joints 1, 4 and 6 reversing) 0.52-0.53 -> 0.57, 59-62
# where 16:23 flew them at 47-51 without a fault. At FREE_LINE_SPEED's 0.3 the
# lines meet as they did: no junction at the 30 boxes faster, 16:23's within
# 2 %, the quintic's peak, where over 10 rad/s^2, within 6 % (16:23's
# 48.6-50.8); 16:23's and 15:45's ways in and back, grip in and back out give
# back 0.04-0.17 s each of the 1.35-1.74 s they gain at 0.55 without it. The
# one junction of two legs faster than 0.3 that is not a free-air line's, the
# carry into the set-down (TRANSIT_SPEED into setdown_speed 0.35, never
# flown), meets at it too: up to 0.55 -> 0.51 rad/s, 0-0.08 s longer.
# FREE_LINE_SPEED's value, written as its own: the junction ceiling must not follow
# a change to the free-air lines' speed it was measured against (sweep motion_timing-g-02)
# Kept at 0.3 when the lines went to 0.8 (owner 2026-12-04, all speed-ups; "COMPLIANT_JUNCTION_SPEED likewise"):
# at 0.3 16:23's 142 deg turns asked the driver's quintic 47-51 rad/s^2, the most any flown junction has, and
# the M*qdd feed-forward of the joint impedance carries such a peak into the motors' torque; a junction faster
# than this asks more than has flown (0.55 asked 59-65). The time it costs is a few hundredths of a second a
# junction (above: 0.04-0.17 s of an execution, all its junctions together); the lines' cruise is where the time is.
COMPLIANT_JUNCTION_SPEED = 0.3
# A compliant run's fold (RetimeParams.fold_deg and fold_chord,
# Runner.retime_params): where the way in's slide in or turn meets the
# stroke's approach (Leg.fold, reach_press.way_in_legs) the joint path folds
# back 151-174 deg while the hand turns only 36-67 deg — still turning toward
# straight down as the approach starts straight down — and past the re-timer's
# 150 deg every such junction stopped at rest inside the one execution: 20 of
# the 33 way ins recorded 10-29..11-04 (the kparam study 11-05 and its checks,
# I-M1/I-M10). Re-timed by retime_group offline (which gives those 33 as flown
# to 0.1 ms), flowed through up to 175 deg there and thinned to 0.03 rad
# chords: no stop at the approach on those 33 nor on the study's 103 way ins
# on flatbot's URDF (65 stopped), a way in 0.25 s quicker (median; up to 0.48
# and 0.53, none more than 0.02 s slower), the driver's quintic at that
# junction at most 17 rad/s^2 (today's 21 and 25), arm_joint_5/6 no faster
# than today. A reversal_deg of 175 at every corner flowed the slide in into
# the turn too, and there asked them 0.64 rad/s, past COMPLIANT_QD_CEILING
# (11-02 21:19, 5 of the 103); chords of 0.03 at every junction made 3 of the
# 103 up to 0.22 s slower; 0.015 at the fold doubled its quintic (35)
COMPLIANT_FOLD_DEG = 175.0
COMPLIANT_FOLD_CHORD = 0.03
DRIFT_REPLAN_RAD = 0.04  # < START_GATE_RAD: replan before the gate would refuse
# The driver commands a trajectory's first waypoint at once, wherever the arm
# is; runtime/driver.py refuses a goal whose start is farther than this from
# the live joints (the old planner-side executor's own start gate).
START_GATE_RAD = 0.05
SANITY_MARGIN_RAD = 0.35  # per-joint excursion allowance beyond |start->end|
# rammp-curobo plans inside the URDF joint limits narrowed by this much
# (its configs/gen3.yaml joint_limit_margin_rad) and refuses a start or a
# goal inside it: START_IN_LIMIT_MARGIN / GOAL_IN_LIMIT_MARGIN
PLANNER_LIMIT_MARGIN_RAD = 0.10
# A mission must START near HOME: every legit run begins there, so a
# distant start means the last run ended badly. Refuse before any motion
# instead of planning something dramatic from wreckage (field
# 2026-09-01: a plan from a failure-held pose swung the arm half upside
# down). This is the ONLY start-shape guard: a per-leg joint-sweep cap
# was tried and measured wrong the same day — wrap-aware endpoint sweep
# saturates at pi, and six live HOME->scan plans legitimately swept
# 2.4-2.9 rad on wrist/elbow joints for the tool-down reorientation.
HOME_START_TOL_RAD = 1.2

GRIPPER_CMD_CLOSED = 0.8  # knuckle rad at full close (the driver's setpoint 1.0)
GRIPPER_CMD_OPEN = 0.0  # ~85 mm aperture

REST_TOL_RAD = 0.05  # "already there": the start gate's tolerance

# Joint velocity limits the planner plans against (cuRobo gen3_real.yaml, the
# URDF's): the re-timer caps every joint below these and runtime/driver.py
# refuses a goal above them — two independent gates on the same numbers.
JOINT_VMAX = [1.396, 1.396, 1.396, 1.396, 1.222, 1.222, 1.222]

# A compliant run re-times every motion to what the arm follows in the driver's
# joint impedance (runtime/runner.py Runner.retime_params): the robot's, not
# the scene's. Measured under RIGID at zeta 0.7 on the 2026-10-28 15:45
# /joint_states bag (49 Hz, two runs), against a reference rebuilt with
# retime_group.
# The wrist's speed ceiling, rad/s, ABSOLUTE (RetimeParams.qd_ceiling): it
# caps what a leg's cruise fraction leaves and no fraction scales it, so a 0.3
# line whose wrist runs under it is not slowed. On both 15:45 way homes
# arm_joint_6 held a median 0.536 / 0.541 rad/s for 1.75 s, its command at the
# 9 N·m clamp and its link torque at its rest value, against the 0.9 x 1.222 =
# 1.10 the re-timer allows: it stood 0.25 rad short when the goal ended (the
# tool 86-88 mm off), overshot 56 mrad and was within 2 mm only 1.15 s later.
# 15:41:58's POSITION home drove it to 0.738 and arrived 0.7 mm off.
# arm_joint_5 was seen at 0.51. 0.45 keeps the re-timer's 0.9 margin under
# the ~0.5 those two make. arm_joint_7, the hand's own turn with the least
# behind it, was capped like them until a flight log measured it: on
# 2026-10-29 12:02's carry it turned the hand 2.64 rad at its 0.45 ceiling
# (6.0 of the carry's 7.8 s), 22 mrad median behind its reference while it
# cruised, 96 at most, spurting to 0.70 rad/s — so it gets 0.9 (owner
# 2026-10-29: "we also need to speed up the lid placement"). Joints 1-4 have
# none of their own (0.9 x JOINT_VMAX).
COMPLIANT_QD_CEILING = (float("inf"),) * 4 + (0.45, 0.45, 0.9)
# Out of rest, rad/s^2 along the path (RetimeParams.accel 6). The 15:45 look's
# reference asked arm_joint_2 for ~4.2 rad/s^2; it made ~3, fell 101-123 mrad
# behind, caught up at 1.50-1.62 rad/s — over the 1.257 cruise and the URDF's
# 1.396 — and stood 45-47 mrad PAST its end when the goal ended (the tool 14 mm
# off), creeping back for 0.55 s. At 3 the look asks it 2.2-2.4: inside what
# it made.
# 3.0 -> 3.5 (owner 2026-12-04: implement all speed-ups, the accelerations as far as the arm's measured lag
# allows). The flight files of 11-11..11-20 (RIGID at zeta 1.0, full speed): at 3 the look's reference asked
# arm_joint_2 2.75-3.04 rad/s^2 and 11-12's re-aim and depth:rise up to 3.5, and its lag stayed within 56 mrad
# (net of the 19 ms the feedback lags the arm in position too), no spurt; it fell 101-123 mrad behind only
# where asked 4.2 (10-28 15:45, zeta 0.7). 3.5 asks the look's arm_joint_2 3.2-3.5: what it followed on
# 11-12, not more. Every joint's lag grows ~2-7 mrad per rad/s^2 of its own; the time it buys is small
# (~0.02 s a start at 1 rad/s), which is why it goes no further.
COMPLIANT_ACCEL = 3.5
# Into rest (RetimeParams.decel 3), still half the ease out, so the arrival
# stays the long half. Every fast stop of those runs ended with the arm past its
# end: the look 45-47 mrad, the way home 56 mrad after its short arrival. How
# much the two cut that is unmeasured (no model of the arm gets the look's sign
# right): the first logged run tells. Offline the three cost the look 0.4-0.5 s
# (16:23: 1.36 -> 1.82 s), a 0.3 line 0.0-0.2 s, 15:45's way out 1.0 s.
# 1.5 -> 1.75 (owner 2026-12-04: implement all speed-ups, as far as the measured lag allows). The logged runs
# told: at 1.5 (11-11..11-20, RIGID at zeta 1.0, full speed) every arrival still ended PAST its end, the
# look's arm_joint_2 by 21-29 mrad, the retreat's arm_joint_6 by 27-29, the rises' arm_joint_4 by 16-20: 16-29
# mrad per rad/s^2 of the joint's own deceleration over its last 0.3 s (the joints move as if heavier than the
# driver's model: that inertia overruns the reference by its deceleration over Kq). At 1.75 the worst is ~34
# mrad, still under DRIFT_REPLAN_RAD's 40, past which the next leg is planned again or, a plan-free line,
# refused until rebuilt from where the arm stands; at 2.0 it would be ~39. The time it buys is ~0.05 s an
# arrival at 1 rad/s, and the longer creep back is waited out where a camera or the fingers need the arm still.
COMPLIANT_DECEL = 1.75

# Reflex recoil after a press trip: how much of the descent's own path to
# reverse, and at what cruise fraction. Measured with the real planner and
# FK at two bench placements (2026-09-03): 0.085 rad of joint arc lifts
# the tool 20.7-21.0 mm, 0.05 rad lifts 13.3-13.9 mm — the mapping barely
# moves with the box, so a joint-arc budget is a fair stand-in for the
# Cartesian lift this TF tree cannot measure. 0.09 rad ~ 22 mm: enough to
# unload the contact while the considered retreat is planned.
# A reflex, not a considered move: brisk, short, no planning.
RECOIL_ARC_RAD = 0.09
RECOIL_SPEED = 0.5

# The planner is commanded in tool_frame, but the FINGERTIPS reach past it.
# Measured two independent ways (2026-09-03), agreeing to 0.7 mm:
#   - cuRobo's own model: the *_inner_finger_pad link sits 10.3 mm beyond
#     tool_frame (sphere index API on robot_gen3_2f85.yaml);
#   - the arm's own contact event: replaying run-20260903-123629's press,
#     tool_frame was at z 0.0941 when the guard tripped on a button top the
#     depth had measured at 0.0831 -> 11.0 mm.
# Nothing accounted for it, so every fingertip-referenced target was that
# much too deep: grip:down, commanded to button + 5 mm, put the pads at
# button - 6 mm — INSIDE the lid (its logged peak torque was 1.5-1.7 Nm
# where free air reads ~0), so the fingers could not close on the knob.
# Note the real robot's description does not even define tool_frame once a
# gripper is attached; it is cuRobo's own frame. Command tool_frame this
# much HIGHER than where the fingertips should land.
# 2026-11-19: what this is today is THE POINT THE HEIGHTS WERE TUNED BY, 0.131 m out of the flange
# (HEIGHTS_POINT_FROM_FLANGE_M below), not where this hand's pads end (PADS_FROM_FLANGE_M): every hover,
# stroke, grip and set-down height in the package was settled by flight against it, on flatbot, with the
# real pads further out all the while. It stays where it is on every description of the arm.
TCP_OFFSET_M = 0.011

# THE HAND, stated once (2026-11-19): how far out of the flange (arm_end_effector_link, the last frame every
# description of this arm agrees on) the shut pads end. A fact of the robot's body, whatever its description
# puts between the flange and the gripper. Everything that is about where the fingers really are is worked out
# from this one number: what they reach past the point the heights go by (FINGERS_PAST_MODEL_M: the press's
# contact band), the fingertips' spheres (config/robot_body.yaml fingertips_151mm: written back from the pads'
# ends, from the flange) and how near the wrist's lens the hand itself is seen (WRIST_NEAREST_M). The heights
# the arm is FLOWN at are not: they go by a point that stays where it was tuned (TCP_OFFSET_M).
# The fingers were changed between 2026-11-03 and 11-12 (the wrist's videos: two plain black tips on 11-03,
# wider black tips with a green part beside them since; the owner: "the green thing is just part the gripper,
# and yes, they do reach deeper now"), and the arm's description gained the sensor puck it had lacked.
# 0.151 is 2026-11-17's figure, kept until a ruler says otherwise: the 0.131 the heights go by and the 20 mm
# the press band has had since that day.
# What the recorded runs say of it, re-read 2026-11-19 against one lens mount (the measurements and their
# scripts: ~/rammp-wt/night-1116/gen15/hand/NOTES.md):
#   - the puck was on the arm before the fingers were changed: the scene camera's side view of 2026-11-03's
#     press shows a plate between the bracelet and the gripper with the wrist camera on its tab, and the five
#     straight-down touches of 10-22 to 10-28 put the old tips 123-128 mm in front of the lens, 145-150 mm out
#     of the flange with the lens where both calibrations have it (z 0.0225): the stock fingers' 131 mm and the
#     puck's 14;
#   - "20 mm further than before" (2026-11-17) compared the pads' holds with the SCENE camera's lid top before
#     11-10 and with the wrist's own after, under two lens mounts. Against the wrist's top under one mount the
#     holds stood 155 mm out of the flange on the 10 presses of 10-30 to 11-04 (147-161) and 160 on the 9 of
#     11-12 to 11-17 (156-162): 5 mm; 10-29's five read 146. The button's seam in the wrist's own frames with
#     the pads standing on it (no depth, no mount) is 8 % smaller since: the lens 9-10 mm further from the lid;
#   - so the new fingers end 5-14 mm past the old ones, 150-161 mm out of the flange. 0.151 is inside that, at
#     its short end; 0.165 (20 mm on top of the puck) is not.
# A ruler settles it to the millimetre: the fingers shut, from the flange's face (where the puck's disc meets
# the arm's last link) to the pads' ends, along the hand. Change this one number then.
PADS_FROM_FLANGE_M = 0.151
# Box opening's own tool frame, this far out of the flange on EVERY description of the arm
# (kinematics.TOOL_FROM_EE_M, with the why): where cuRobo's ee_link stands with the 2F-85 bolted on the
# flange (robot_gen3_2f85.yaml), which is what the arm's description said while every height here was tuned.
TOOL_FROM_FLANGE_STOCK_M = 0.120
# The point the heights go by, from the flange: the tool frame and TCP_OFFSET_M. Where the stock pads would end
# with the gripper bolted on the flange; on this arm, with the puck under the gripper and the fingers it has
# now, a point 20 mm short of the pads' ends. It is kept for what it is: where it stood through every flown run.
HEIGHTS_POINT_FROM_FLANGE_M = round(TOOL_FROM_FLANGE_STOCK_M + TCP_OFFSET_M, 6)
# What this hand's fingers reach past that point: 20 mm (2026-11-17's figure). Read where a contact is JUDGED
# (the press's band, depth_press.watch_press), never where a height is flown: the press finds the button by touch.
FINGERS_PAST_MODEL_M = round(PADS_FROM_FLANGE_M - HEIGHTS_POINT_FROM_FLANGE_M, 6)
# Depth nearer the wrist's lens than this is the hand itself (perception/clear_table, wrist_finder: such points
# are dropped). The pads' ends are PADS_FROM_FLANGE_M less the lens's own stand-off out of the flange in front
# of the lens: no mount on record has the lens nearer the flange than 15 mm (the 2026-10-22 fit; the
# calibrations of 11-09 and 11-18 have it 22.5 mm out), so the pads are at most 136 mm of depth away, and the
# cutoff keeps 34 mm over that (41.5 on gen_1_5's mount). It was 0.15 for the fingers before 2026-11-10, whose
# touches read 123-128 mm, and 0.17 since 2026-11-17: this, worked out.
WRIST_NEAREST_PAST_PADS_M = 0.019
WRIST_NEAREST_M = round(PADS_FROM_FLANGE_M + WRIST_NEAREST_PAST_PADS_M, 6)

# The fingertip links, for measuring a contact with the arm's own
# kinematics. These EXIST in the live TF tree (kinova_gen3_description:
# kortex_description's arm macro plus robotiq_description); tool_frame does
# not once a gripper is attached.
FINGERTIP_FRAMES = (
    "robotiq_85_left_finger_tip_link",
    "robotiq_85_right_finger_tip_link",
)

# The finger-tip LINK origin sits this far above tool_frame along the tool
# axis (real URDF: tip link at EE + 0.1118 m closed, tool_frame at
# EE + 0.120; cross-checked on two bench runs where the tip TF at the
# trip and the replayed tool_frame differed by 8.0-8.3 mm). Converts a
# fingertip TF reading into the frame the planner is commanded in.
# The tip links ride the gripper and box opening's tool frame the flange: on a description that
# puts the gripper further out (the sensor puck: 14 mm) the tip links stand that much further
# along the hand, 6 mm PAST the tool frame. runtime/fingers.tip_to_tool_m(chain) is the figure
# for the description a run is on; this one is the gripper on the flange.
TIP_TO_TOOL_M = 0.008

# Joint-space arc per metre of tool travel along a vertical descent at the
# press pose: 0.085 rad lifted the tool 20.7-21.0 mm at two placements
# (recoil calibration, 2026-09-03). Lets a short vertical move be cut
# from an already-planned trajectory without FK.
JOINT_ARC_PER_M = 4.05

# The reach-out (press_demo's run) runs COMPLIANT by default (owner 2026-10-27:
# "with impedance mode, lets remove the safety check for now that stops the
# arm when there's a bad reading or it thinks it hit or is going to hit
# something"): every leg in the driver's joint impedance, nothing the run
# reads stops it. press_demo --guarded flies it guarded, as before.
COMPLIANT_DEFAULT = True

# The driver's named joint-impedance tunings (ImpedanceGains.profile;
# kinova-gen3-driver interface/gains.cpp kSoft/kMedium/kStiff): the robot's,
# not the scene's. A goal that names none (PROFILE_SESSION_DEFAULT, 0) flies
# the driver's session default, MEDIUM, since nothing calls /set_gains.
GAINS_SOFT, GAINS_MEDIUM, GAINS_STIFF = 1, 2, 3
# Their joint stiffness Kq, N·m/rad on joints 1-4 / 5-7. Damping follows from
# zeta (0.4 / 0.5 / 0.7), and each spring's leash is 0.45 / 0.35 / 0.25 rad.
IMPEDANCE_KQ = {
    GAINS_SOFT: (40.0,) * 4 + (15.0,) * 3,
    GAINS_MEDIUM: (80.0,) * 4 + (30.0,) * 3,
    GAINS_STIFF: (160.0,) * 4 + (60.0,) * 3,
}
IMPEDANCE_NAMES = {GAINS_SOFT: "SOFT", GAINS_MEDIUM: "MEDIUM", GAINS_STIFF: "STIFF"}
# ImpedanceGains.PROFILE_CUSTOM: the goal carries its own kq, zeta and
# torque_limit, bounds-checked by the driver when it accepts the goal (Kq
# 1-400 N·m/rad on every joint, zeta 0.05-2.0, each torque limit between the
# floor that holds gravity and 39/39/39/39/9/9/9 N·m: kinova-gen3-driver
# interface/gains.cpp validate_custom), refused with a reason, never clamped.
# Its leash is the session default's, MEDIUM's 0.35 rad.
GAINS_CUSTOM = 4


class CustomGains(namedtuple("CustomGains", "name kq zeta torque_limit")):
    """A PROFILE_CUSTOM gains spec: tuples, so legs compare it (legs.can_merge)
    and IMPEDANCE_KQ / IMPEDANCE_NAMES key it as they key a profile."""

    __slots__ = ()


# Owner 2026-10-28, after 13:43's press under STIFF held its pads 6.4 mm off
# the aimed point: "impedance mode is still too loose. can we ramp up the gain
# when we go to press the button by a lot so it's extreamly rigid and doesn't
# miss the button". The driver's ceiling on joints 1-4 (2.5x STIFF) and 200 on
# the wrist (3.3x STIFF). On flatbot's URDF at 15:19's, 16:23's and 13:43's
# buttons the pads stand 560-890 N/m stiff sideways (STIFF: 210-320) and
# 1050-1160 N/m straight down (STIFF: 420-460), so 1.5 N·m of friction or
# model error on each of joints 1-4 and 0.5 on 5-7 puts them 3-4 mm off
# (STIFF: 8-11). 400 on the wrist too buys only 0.3-0.5 mm more, on the
# joints with the least inertia, where nothing above 60 had flown. The torque
# limits are STIFF's.
# Owner 2026-10-29, after that day's full runs: "we need to double the spring
# coefficient when in impedance mode because it's still too loose". The wrist
# doubles, 200 -> 400 (flown at 200 since 10-28 14:21). Joints 1-4 stay at
# 400: it is the driver's ceiling for a custom spec (kinova-gen3-driver
# interface/gains.h kKqMax), and a goal asking more is refused, not clamped.
# The wrist's 9 N·m torque limit, its ceiling too, is now reached 22 mrad
# off its reference instead of 45.
# zeta 1.0, above STIFF's 0.7 (owner 2026-10-28: "the impedance mode may be
# too loose still, it's very bouncy, maybe we can adjust or offset the
# bounciness through our motions"; 2026-10-29: "commit 76"): the damping is
# the one gain left to raise, every Kq at the driver's ceiling, and STIFF was
# worse (13:43: the look 29.6 mm off when its trajectory ran out, the way home
# 179.7 mm). The driver damps the velocity ERROR, D_i (qd_i - qd_ref_i),
# D_i = 2 zeta sqrt(Kq_i M_ii(q)) on the URDF's inertia
# (kinova-gen3-driver joint_impedance_mode.cpp), but the joints move as if
# 6-11 kg·m² heavier (fitted on 15:45's bag; joint 2 made ~3 rad/s² of the
# look's 4.2), so the damping ratio D buys them is a fraction of zeta: ~0.2 on
# joint 2 at 0.7, ~0.3 at 1.0. On 15:45's looks joint 2 fell 101-123 mrad
# behind, caught up at 1.50-1.62 rad/s against its reference's 1.26, stood
# 45-47 mrad past the look when the trajectory ran out (the tool 14 mm) and
# crept back for 0.55 s: 1.0 brakes that spurt with 37-40 N·m·s/rad on
# joint 2 instead of 26-28. The bounce model (whose look ends short, where the
# arm's ran past) puts the look 12.2 mm off at its end instead of 16.8,
# settled within 2 mm no sooner: a guess until the arm flies it.
# The press: while the pads stand on the lid and the stroke's reference moves
# on, the damper pushes them down too, c_z v_z at the pads (c_z = 1 / (J_z
# D^-1 J_z^T), v_z the reference's speed down there): on flatbot's URDF 4.3 N
# where 16:23's stroke runs straight down at 25 mm/s and 7.2 N on its bend at
# 41, 1.7 and 6.0 N on 15:45's at 19 and 68 (0.7: 3.0, 5.0, 1.2, 4.2), with
# the wrist at 200. With the lid rigid, that puts the force 3-4 N above the
# hold's for the stroke's last 0.10-0.13 s (0.7: 1.5-2.3 N). The set-down's
# place:touch (reach_lid_off) meets the table the same way: the damper pushes
# 6.5-11.9 N as the lid touches at the old touch speed (0.7: 4.6-8.4), more at
# today's PLACE_TOUCH_SPEED, for the line's last ~0.1 s.
# depth_press's model is Kq's alone: k, the bend and the overshoot are planned
# on it, and press_n reads the arm at rest, where the damper pushes nothing.
# 1.3 only if the flown look and home still overshoot (the driver takes
# 0.05-2.0).
GAINS_RIGID = CustomGains("RIGID", (400.0,) * 7, 1.0, (39.0,) * 4 + (9.0,) * 3)
IMPEDANCE_KQ[GAINS_RIGID] = GAINS_RIGID.kq
IMPEDANCE_NAMES[GAINS_RIGID] = GAINS_RIGID.name
# Every compliant goal that names no gains flies this (PlannerClient
# .compliant_gains), and so does every leg of the compliant reach-out
# (depth_press.COMPLIANT_GAINS): one spec, so the one-motion way in and way
# home still merge, and the press model (depth_press.COMPLIANT_KQ) is the
# spring that flies. Owner 2026-10-27, after 16:23 flew all six of its goals
# at MEDIUM: "impedance mode needs to be firmer" (STIFF, first flown 13:43);
# 2026-10-28: RIGID (above), flown at zeta 0.7 from 14:21 to 16:23 (ten
# runs); zeta 1.0 has not flown: the first attended run is its test.
COMPLIANT_RUN_GAINS = GAINS_RIGID
# Every way home: home_arm's, and a run's (its end, a stop's, the home first at its start; core.as_home).
# Owner 2026-12-04 ("implement all changes and fixes": home at full speed, in position): run 4 of 12-04 (21:31)
# spent ~5.6 s of full-speed time on its home at the 0.4 below, in MEDIUM. Where the run holds the chair and
# user's body model (body_layers; runtime/approach.body_model) a home flies at HOME_SPEED of each joint's limit
# in POSITION control: the planner then plans it round that same chair and user (gen_1_5's planner.yaml
# composes its seat and person layers into every world, set_world pushes included, and a run that moves the arm
# starts only on a planner started on that config: cli_common.planner_body_or_exit), every sphere of the arm
# near the user is slowed to the body's near_user speed (runtime/body), and in position the hand ends where it
# was sent (a position leg hung 2 mm and ended 0.3 mm off, 2026-11-12, where the MEDIUM homes hung 26-33 mm and
# ended 25-29 mm off). Its step out of the padding first stays as it was (core.EscapeBodyFree: ESCAPE_SPEED in
# ESCAPE_GAINS). HOME_SPEED is a cruise fraction, as TRANSIT_SPEED (runtime/legs.Leg.speed).
HOME_SPEED = 1.0
# With no body model (body_layers "": a bench, or a robot whose chair is not configured) nothing tells box
# opening what the planner's world holds, and a home flies as every home did from 2026-11-02 to 12-04: slow, in
# the driver's MEDIUM joint impedance, whatever the run's own mode. Owner 2026-11-02, after 16:20's home
# (POSITION control, full speed, 2.38 s) "almost hit the flat bot": the planner held no flatbot body (it
# started on world_empty.yaml), so nothing kept a home's sweep off it. Slower gives the operator the time to
# stop it; MEDIUM (Kq 80/30, a fifth of RIGID's) gives way where the arm meets something.
HOME_NO_BODY_SPEED = 0.4
HOME_NO_BODY_GAINS = GAINS_MEDIUM
# The free air before the press in POSITION control, the springs only for the press (owner 2026-11-16,
# of the arm on its way to the button, "a little floppy": "do 1 and 3", slow the free-air part and fly it
# in position). On the two runs that opened the box (2026-11-12 20:52, 20:53; their flight files, the tool
# by FK against its reference) the look and the way in, in the joint impedance under RIGID, flew 7-10 mm
# behind their reference (20-28 at most), hung 4-8 mm under their path and ended the look 8-10 mm off;
# the one leg those runs flew in position, the wrist look's turn, hung 2 mm and ended 0.3 mm off.
# With BOX_OPENING_AIR_CONTROL=position (the node's air_control; unset or "impedance": as flown on
# 2026-11-12, every leg in the joint impedance, one motion from the look pose to under the button):
#   - the look (reach:look) flies in position at AIR_LOOK_SPEED of each joint's limit, where it had
#     TRANSIT_SPEED; the way in's free-air lines (re-aim, slide-in, turn) in position at AIR_LINE_SPEED,
#     where they had COMPLIANT_FREE_LINE_SPEED (0.3 is FREE_LINE_SPEED, the position runs' own); both
#     ease out of rest at AIR_ACCEL and into it at AIR_DECEL, where a position leg has 6 and 3;
#   - the arm then stands at the stroke's start, the driver is put in its joint impedance there
#     (client.prime_compliant) and AIR_SWITCH_S waited: its switch (mode_settle_s 0.25 s) and the fade-in
#     of its spring (gain_ramp_s 0.5 s). A stroke begun on a spring still fading in would fly behind its
#     reference, which is what the press's contact watch reads as a box met early;
#   - the stroke (depth:approach, depth:press) and everything after it fly as they did.
# It costs the one motion its flow (owner 2026-10-28's goal): a stop of about a second before the stroke.
# And in position the arm does not give way to what it meets in the air as the spring does: these legs
# carry no guard (a position run's guarded lines flew at CONTACT_SPEED). Not flown.
# Owner 2026-12-04 ("implement all changes and fixes"): position is the node's air_control from now on (its
# PARAMS and the capability's fragment; a run started by hand with the variable unset still flies impedance,
# reach_press.air_position), and it flies no slower than the impedance it replaces. In position the hand
# tracks its reference to ~2 mm, which removes the reason these legs were slowed: AIR_LOOK_SPEED and
# AIR_LINE_SPEED are the free-air lines' own cruise (COMPLIANT_FREE_LINE_SPEED, 0.8), and AIR_ACCEL / AIR_DECEL
# the position profile's own (RetimeParams: 6 / 3 rad/s^2 along the path; the planner plans at 25): the wrist
# survey's position looks of 11-11..11-13 asked joints 1, 5 and 7 4-7.7 rad/s^2 at up to 1.1 rad/s and their
# feedback trailed by only its own ~19 ms (7-22 mrad), where the joint impedance's lag is 2-7 mrad per rad/s^2
# on top. The look and the way in were ~2.2 s and ~3.5 s of run 4's full-speed time (2026-12-04 21:31).
# The near-user speed (runtime/body) caps both, as it caps every re-timed motion.
AIR_CONTROL_ENV = "BOX_OPENING_AIR_CONTROL"
AIR_LOOK_SPEED = COMPLIANT_FREE_LINE_SPEED
AIR_LINE_SPEED = COMPLIANT_FREE_LINE_SPEED
AIR_ACCEL = 6.0
AIR_DECEL = 3.0
# The arm's switch into its joint impedance at the stroke's start (fly_way_in: client.prime_compliant's hold,
# then this): 0.8 was written for a driver whose spring faded in over gain_ramp_s 0.5 s. The arm's driver since
# 2026-12-03 (kinova-gen3-driver v2.0.0, the kinova-gen3-ros2 nightly) takes a goal in another mode by switching
# at once, fading the spring in over gain_ramp_s 0.1 s from that switch (JointImpedanceParams), waiting
# mode_settle_s 0.25 s, and then running the hold's own 0.05 s; and it refuses a goal queued behind one still
# running ("queueing is disabled", driver #84), so the stroke's goal must find the hold over: ~0.30 s after the
# hold reached the driver. 0.45 (owner 2026-12-04, all speed-ups): 0.25 + 0.1, and 0.1 s more for the two goals'
# trips and the Jetson's scheduling, 0.15 s past the hold's end.
AIR_SWITCH_S = 0.45
# A look turns the hand where the user sits, to SEE and not to arrive, and it must read as gentle
# (owner 2026-11-16, of the wrist look: "we need to make the arm look more docile here because it looks
# snappy and scary"). Until then a view flew as a transit: full cruise (the wrist joints at their 0.45 and
# 0.9 rad/s ceilings) out of rest at COMPLIANT_ACCEL. On the two runs that opened the box (2026-11-12
# 20:52, 20:53) that turn's reference was over in 0.75 s and the hand flew 51-57 mm behind it (72 at
# most, arm_joint_5 0.24 rad behind), catching up at the end: the snap. A look (primitives.core.as_look)
# cruised at LOOK_SPEED 0.25 of each joint's limit (no joint over 0.31 rad/s, the wrist's 0.27) and eased
# out of rest at 0.8 rad/s^2 and into it at 0.6 (LOOK_ACCEL, LOOK_DECEL until 2026-12-04): a pace the arm
# follows. Re-timed offline, as flown
# before and as a look: the three wrist joints turned 0.6 rad, 1.74 s at 0.45 rad/s and 3.0 rad/s^2
# against 2.90 s at 0.27 and 0.8; the hand's own turn of 1.0 rad, 1.58 s at 0.90 rad/s and 5.1 rad/s^2
# against 4.06 s at 0.27 and 1.4. Not yet flown.
# It keeps the run's own stiffness (RIGID in a compliant run), never a softer one: gentle is slow, not
# loose. Those runs' homes, under MEDIUM, hung 26-33 mm under their path and ended 25-29 mm off it, where
# their RIGID legs hung 4-8 mm (owner 2026-11-16: "doesn't the arm kinda look a little floppy").
# Owner 2026-12-04 ("implement all changes and fixes": the looks' speed raised with the free-air lines'): the
# snap was the spring's lag caught up at the end, and a look now flies in POSITION control whatever the run's
# mode (core.as_look; the line-up's, the wrist's front look and the survey's flew in position already, before
# the run turns its springs on), never softer than the run's own: the hand tracks its reference. It
# cruises at the free-air lines' LOOK_SPEED and eases on the position profile (6 / 3 rad/s^2), as the look of the
# free air before the press does (AIR_LOOK_SPEED, AIR_ACCEL). Re-timed offline: the three wrist joints turned 0.6
# rad in 1.08 s (2.90 s at 0.25 and 0.8 / 0.6; the snapping reference of 11-12 was over in 0.75 s), the hand's own
# turn of 1.0 rad in 1.38 s (4.06). Every sphere near the user is still slowed to the body's near_user speed.
LOOK_SPEED = COMPLIANT_FREE_LINE_SPEED
# ... with air_control "position" alone (review of #139, 2026-12-08). With "impedance" a look flies as it flew to
# 2026-12-04, in the run's own mode under its own gains: a quarter of each joint's limit, easing out of rest at
# 0.8 rad/s^2 and into it at 0.6 (owner 2026-11-16: the look at full pace was "snappy and scary")
LOOK_FLOWN_SPEED = 0.25
LOOK_FLOWN_ACCEL = 0.8
LOOK_FLOWN_DECEL = 0.6
