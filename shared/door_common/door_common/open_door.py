"""Open a door: detect the handle, plan the whole open, grasp it, swing the door open -- what every appliance's open
shares. The capability sets what differs at startup (`configure`) and says what follows the swing (`AfterSwing`).

1. Detect (`detect_handle`, the capability's detector): looks until two agree within 3 cm (handle and hinge).
2. Plan everything before any motion (plan_open), searching the arm's configurations: for each nose-down tilt, the
   grasp IK seeded from the start joints (_config_seeds) and from fixed seeds aimed at the handle
   (GRASP_EXTRA_SEEDS_DEG); for each configuration, a line-up point 25 cm out (or less), straight in along the door
   normal, and the largest swing whose whole arc passes the sim gates (IK, reach, joint jump, J4/J6 guards, the chair
   and user boxes with CHAIR_SIM_MARGIN_M to spare where the capability enables them). cuRobo can't be asked for a
   line or an arc, so the straight-in and the swing are joint paths planned and checked here. With CUROBO_PATHS
   those joints are cuRobo's targets (go_to_joint_configs), and each candidate, best first, is asked of cuRobo
   (_CuroboFirst): one it can't plan, or plans with a detour, is passed over for the next; refused only when none of
   SEARCH_AFTER_SWING_MAX passes, with where the appliance would work (_placement_advice). The leg from the start to
   the line-up is cuRobo's alone: only its goal is checked.
3. Execute: cuRobo to the line-up point and straight in (with CUROBO_PATHS one blended motion), close, one blended
   swing. The hand stays on the handle at the end.

Refusals raise common.Refused: the arm holds where it is.
"""

import multiprocessing
import signal
import threading
import time

import numpy as np
import pybullet as p
import rammp_arm
from capability_engine import sim
from capability_engine.cornell_commands import CloseGripperCommand, OpenGripperCommand
from scipy.spatial.transform import Rotation as R

from . import common as dc
from .common import (
    ARM,
    Pose,
    Refused,
    curobo_knots,
    curobo_path_problem,
    door_arc_waypoints,
    ee_pose,
    fit_circle_xy,
    keep_out_message,
    make_sim,
    multiply_poses,
    plan_cartesian,
    quiet,
    record_door_angle,
    run_cartesian_trajectory,
    save_door_geometry,
    save_frame,
    say,
    short_delta,
    through_curobo,
    through_curobo_knots,
    trajectory_keep_out,
)

# --- detection ---
MAX_LOOKS = 5  # keep looking until two detections agree within DETECT_AGREE
MAX_EMPTY_RETRIES = 8  # per look: retries on an empty read (viewpoint-dependent YOLO misses)
DETECT_AGREE = 0.03
HINGE_AGREE = 0.03  # the two agreeing looks' hinges must agree this well too (horizontal)
NORMAL_AGREE_DEG = None  # ... and their door normals this well (deg). None: not compared (a detected hinge says it)
# where the handle is expected (lo, hi) in the arm's frame: a refusal outside. None: no gate (the planner's reach, IK
# and collision checks decide). The microwave's bench values; the fridge sets None
PLAUSIBLE_X = (0.30, 0.90)  # snorlax 10-30: was 0.85; the planner checks reach itself
PLAUSIBLE_Y = (-0.50, 0.20)
PLAUSIBLE_Z = (
    0.05,
    0.65,
)  # was 0.15 (rchi-cpu-5); Jetson+sheppy 10-07: handle z 0.142, microwave ~4 cm above the arm base
MAX_FACE_YAW_DEG = 70.0  # beyond this the plane fit is more likely wrong than the door

# mock (mock: true) only: a stand-in for detect_handle's real wrist-camera + depth read (neither is mock-aware of
# its own, as arm.* is). Plausible for a front-loading door -- within PLAUSIBLE_X/Y/Z and HINGE_RADIUS_RANGE -- so
# plan_open's sim gates (reach, IK, the swing arc) still run for real on the real URDF (make_sim() -- with
# mock_urdf set, per capability's launch file). Tune per rig if they don't reach here; geometry past this point
# (plan_open, grasp, swing) runs completely unchanged, same as a real detection would
MOCK_HANDLE = np.array([0.45, 0.0, 0.4])  # handle position, arm frame (m)
MOCK_HANDLE_QUAT = np.array([0.0, 0.0, 0.0, 1.0])  # handle orientation (grasp_pose reads it; identity: level)
MOCK_NORMAL = np.array([-1.0, 0.0, 0.0])  # door normal, pointing back out at the arm
MOCK_DOOR_Z = np.array([0.20, 0.60])  # door's vertical extent (door_z): 40 cm tall, the handle inside it
MOCK_DOOR_MID = np.array([0.45, 0.0])  # door face's (x, y) middle
MOCK_HINGE = np.array([0.45, 0.4, 0.4])  # hinge position: 40 cm to the handle's side (within HINGE_RADIUS_RANGE)
# 11-25: moved near the view pose's hand height (z~0.60) and closer to the arm's reach (x=0.45, not 0.55) so the
# view->line-up free move (door_common.common.FREE_MOVE_MAX_JOINT_DEG) doesn't need a big single-joint swing --
# the old [0.55, 0.05, 0.25]/[0.55, 0.45, 0.25] passed the swing search but every candidate's line-up needed 70-184
# deg of reconfiguration from VIEW_JOINTS_DEG, refusing before any motion

# mock (mock: true) only: force what follows the swing-feasibility search (the candidate's reconfiguration check AND
# whatever the capability chains after it, e.g. microwave's push-open plannability) to pass or fail, instead of
# asking cuRobo for real against a test URDF that wasn't built to agree with it. Both outcomes still land on the
# same UI panel (door_common.open_door's "-- refusing before any motion" message, or the capability's success
# panel) regardless of which of those checks would have been the one to say no for real -- so one pass/fail knob
# here is enough to exercise the UI both ways; it doesn't need the real geometry to satisfy every check.
# None (default): not forced -- the checks run for real, same as without this. A real candidate (swing-feasible,
# from the search above) is still required either way: this only skips what runs *after* that candidate is found.
MOCK_AFTER_SWING = None  # True / False / None


# --- grasp ---
# the capability's corrections from the detected handle to the grasp (grasp_pose); no defaults, see `configure`
GRIP_EXT = None  # along the approach axis (negative = past the detected handle)
VERTICAL_CORR = None  # world z
GRASP_X_ADJUST = None  # along the approach axis
# middle of the finger pads, past the tool point along the approach: ~2 cm in from the fingertips (FINGERTIP_PAST_TOOL,
# measured). An estimate -- what a tilted grasp keeps on the handle (grasp_pose)
GRASP_PADS_PAST_TOOL = 0.042
PREGRASP_STANDOFFS = (0.25, 0.20, 0.15, 0.10)  # line up this far straight out from the grasp (door normal, level),
# already squared, then go straight in along the normal; the largest that passes the gates
# (10 cm still looked diagonal on 10-21: most of the approach was the view -> line-up leg)
GRASP_PITCHES_DEG = (0, 10, 14, 17, 25)  # snorlax 10-30: level first, up to 25. Was (14, 10, 17, 25, 30, 35, 0)
# TEMPORARY 14 first (10-21): the arm's base is tilted a little on this rig, so the user's hand-placed grasp
# "perpendicular to the door" was 14 deg nose-down (demos/user_grasp_pose_2026-10-21.json). REAL DEPLOYMENT: the
# base will be level -> go back to (0, 10, 17, 25, 30, 35) (level first).
# Nose-down tilts tried about the finger axis, IN ORDER (fingers stay
# horizontal across the vertical bar); the smallest reaching the largest swing wins. A low
# handle needs one: 10-07, handle z ~0.14, level -> swing max 25-35 deg (J6 hits its guard),
# 17 -> 70, 25 -> 75 with J6 ending at 92 (sim); the user's hand-placed touches were ~17.
MAX_REACH, MIN_Z, MAX_Z = 0.915, 0.15, 0.75  # MIN_Z / MAX_Z (grasp and line-up height) None: no height gate
GRASP_TRACK_ABORT = 0.03


# --- swing ---
SWING_WAYPOINT_SPACING_M = 0.02  # sim-checked spacing
SWING_DONE_TOL_M = 0.02  # the swing counts as done with the hand this close to its last waypoint
SWING_SEND_EVERY = 4  # Kortex slows at every waypoint: send every 4th (8 cm chords) + the last
SWING_DIRECTION = -1
SWING_MAX_TRY_DEG = 75  # tries this down to 45 in 5-deg steps; 80 dragged the microwave (09-29)
SWING_MIN_DEG = 45
SWING_MAX_JUMP_DEG = 25.0
SWING_MAX_REACH = 0.90
SWING_IK_PROBE_M = 0.01  # 200-iteration IK must get within 1 cm (else Kortex hits SINGULARITY_REGION)
GRASP_FORCE = 0.25  # gripper current ceiling on the handle (self.arm default 0.5): a looser hold lets the
# bar turn/shift in the fingers instead of tipping the microwave forward (10-07)
SWING_FIT_MIN_DEG = 15  # fit a hinge to the measured path only over at least this much arc
HINGE_RADIUS_RANGE = (0.25, 0.45)  # None: no gate (a measured hinge's radius is the measurement)

# --- release ---
BACK_OFF_M = 0.20

# --- what differs per appliance ---
MAKE_DETECTOR = None  # () -> the detector (perception.HandleDetector's detect()); one per detect_handle
FIND_HINGE = None  # hinge_detected(...) or hinge_measured(...)
HANDLE_SOURCE = "depth"  # the node's handle_source: "depth" (what sticks out of the door), "sam3" (SAM 3's mask) or
#   "model" (the detector's own learned model, its model_handle_mask; a look it finds no handle on goes to SAM 3)
SAM3_ELSE_DEPTH = False  # handle_source "sam3": a look SAM 3 gives no mask for takes the handle from depth instead
PLACEMENT_NOTE = None  # (handle, door normal, start joints) -> how to place the appliance, printed after detection and
#   added to the refusals. None: nothing
DOOR_MODEL = {}  # door-model geometry written into the door file (common.door_dims). Empty: common's defaults
DOOR_FACE_BEHIND_HANDLE = None  # the door's front face this far behind the detected handle (m, along the normal): the
#   door file's face_behind_grasp is then worked out from each grasp (the tool point stands ~5 cm in front of the
#   handle, more when tilted). None: DOOR_MODEL's face_behind_grasp, measured from the grasp itself
DOOR_Z_FROM_HANDLE = None  # door bottom / top relative to the handle, when it is taller than any detection sees
KEEP_ARM_IN_FRAMES = False  # each saved detection frame also keeps the arm's joints + tool pose
LAST_DETECTION = None  # the last open_task's detection: {handle, normal, hinge, door_z} in the arm base's frame
LAST_PLAN = None  # the last open_task's chosen plan: {q0 (start joints), plan (plan_open's), geom} -- e.g. to save a
#   dry run's plan for rendering
GRASPED_GAINS = None  # joint impedance {kq, zeta, torque_limit} from the grasp on (the swing, what follows it); None:
#   stiff position control. The approach (line-up, straight in) stays in position control either way
SWING_SPEED_SCALE = 1.0  # the swing's speed as a fraction of the free-air one (CART_SPEED x the goal's speed)
APPROACH_END_TOL = (0.005, 2.0)  # the direct approach may end on other joints if the tool is within (m, deg) of the
# grasp: the swing is re-planned from the real joints after the grasp (REPLAN_SWING_DEG). 11-10: 4.4 deg off, refused
IN_FRONT_TOL_M = -0.01  # the direct approach's tool may pass the grasp's plane into the door by at most 1 cm
SWING_EXACT = False  # True: the swing runs on its checked joints at every waypoint (move_joints, GRASPED_GAINS),
# checked against the keep-out as sent -- not through cuRobo, which leaves an arc by 1.5-9 cm (11-07) and so pulls the
# appliance instead of turning the door (11-10, the microwave: it dragged the base, then slipped off the bar)
APPROACH_EXACT = False  # True (with CUROBO_PATHS): the straight-in planned and checked here (the keep-out, timed as
# sent) and run exactly as checked (move_joints), not through cuRobo -- after the line-up, before the swing. 11-10:
# cuRobo's own way in from the line-up swung J1 39 deg round the user's lap, its straight-in pieces took detours
APPROACH_STRAIGHT = True  # False (with CUROBO_PATHS): from the line-up, cuRobo's own path to the grasp joints -- no
# straight line in (11-10, the microwave: cuRobo planned the straight-in's short pieces with 3-5x detours beside the
# user's lap, and refused them). True: the straight-in planned and checked here, cuRobo given its waypoints
CUROBO_PATHS = False  # the straight-in and the swing through cuRobo (go_to_joint_configs; the capability passes it
#   to release_and_back_off for the back-off legs too). False: move_joints
PREFER_NEAR_START = False  # plan_open's pick among plans with the largest swing: False, most margin to the J4/J6
#   guards; True, line-up joints in the nearest NEAR_START_BUCKET_DEG of the start joints first (least for cuRobo to
#   reconfigure: 11-04's picks moved J1 by up to 112 deg, and the driver rejected them), then most margin
NEAR_START_BUCKET_DEG = 45.0
CHECKPOINT = None  # () -> None, raising to stop: called between planning steps (the running action's ctx.checkpoint,
#   so a cancel stops a long plan). None: never
REQUIRED = ("MAKE_DETECTOR", "FIND_HINGE", "GRIP_EXT", "VERTICAL_CORR", "GRASP_X_ADJUST")


def configure(**values):
    """Set this module's constants at startup (the capability's process, the capability's values)."""
    dc.set_constants(globals(), values, REQUIRED)


def grasped_impedance():
    """self.arm's `impedance` for a move holding or pushing the door: GRASPED_GAINS with the usual tracking tolerance,
    or None (stiff position control)."""
    return None if GRASPED_GAINS is None else {**GRASPED_GAINS, "path_tol": rammp_arm.PATH_TOL_RAD}


def _swing_waypoints(start_pose, hinge, deg):
    """Door-arc waypoints [x, y, z, qx, qy, qz, qw] from `start_pose` about `hinge`."""
    radius = float(np.linalg.norm(np.asarray(start_pose.position)[:2] - np.asarray(hinge)[:2]))
    wps = door_arc_waypoints(
        start_pose=start_pose,
        hinge_position=tuple(hinge),
        arc_length_m=radius * np.radians(deg),
        waypoint_spacing_m=SWING_WAYPOINT_SPACING_M,
        direction=SWING_DIRECTION,
        rotate_orientation=True,
    )
    return [list(w.position) + list(w.orientation) for w in wps]


class AfterSwing:
    """What follows the swing, planned with it: a capability subclasses this. This default: nothing."""

    # True: a real run checks the chosen candidate while the arm goes to its line-up and in, not before any motion
    # (_line_up_while_checking): a failed check backs the hand out to the line-up, the gripper untouched
    ON_THE_WAY = False

    def check(self, scene, rb, geom, cand, explain):
        """Plan what follows from candidate `cand` (plan_open's dict: its "wps"[-1] and "arc"[-1] are the swing's end)
        before any motion. `geom`: the detection. `explain`: if it fails, print why in full. Returns (ok, message)."""
        return True, ""

    def recheck(self, scene, rb, geom, cand, advice):
        """After the grasp, before the swing, from what the swing will really run. Raises Refused to stop there."""

    def during_swing(self, cand, q_end):
        """Called as the swing starts, the planner free while it runs: `q_end` the joints it ends on. Nothing here
        may use the sim (the swing's move_joints checks the keep-out in it meanwhile)."""


def _direct():
    """The approach is cuRobo's own path from the line-up to the grasp joints (APPROACH_STRAIGHT off, CUROBO_PATHS)."""
    return CUROBO_PATHS and not APPROACH_STRAIGHT


def _curobo_legs(cand):
    """_curobo_legs_all without the swing when it runs exactly as checked (SWING_EXACT)."""
    return tuple(leg for leg in _curobo_legs_all(cand) if not (SWING_EXACT and leg[2] == "the swing"))


def _curobo_legs_all(cand):
    """A candidate's joint paths that go through cuRobo: (start joints, path, label)."""
    swing = (cand["leg"][-1], cand["arc"], "the swing", None)
    if APPROACH_EXACT:  # the straight-in runs as checked here (move_joints): only the swing is cuRobo's
        return (swing,)
    if _direct():  # the tool kept in front of the door's plane through the grasp
        return ((cand["q_pre"], cand["leg"][-1:], "the approach", cand.get("in_front")), swing)
    return ((cand["q_pre"], cand["leg"], "the straight-in", None), swing)


class _CuroboFirst(AfterSwing):
    """cuRobo is asked for a candidate's straight-in and swing (_check_curobo_path) before `inner` plans what follows,
    so a candidate cuRobo can't run is passed over for the next instead of the whole open being refused. 11-10: the
    chosen line-up was 2 mm into cuRobo's person/lap (its arm is padded spheres, fatter than the sim's meshes)."""

    def __init__(self, ai, inner, defer=False):
        self.ai, self.inner = ai, inner
        self._line_ups_asked = set()  # (side, tilt, swing) whose cuRobo line-ups _other_approach has been through
        self.defer = defer  # `inner` is not asked here: open_task asks it on the way to the line-up

    def check(self, scene, rb, geom, cand, explain):
        why = self._refused(cand)
        if why:
            other = self._other_approach(scene, rb, cand, why)
            if other is None:
                return False, why
            cand.update(other)
        cand["curobo_ok"] = True
        if self.defer:
            return True, "what follows the swing is checked on the way to the line-up"
        return self.inner.check(scene, rb, geom, cand, explain)

    def during_swing(self, cand, q_end):
        self.inner.during_swing(cand, q_end)

    def _refused(self, cand):
        """Why cuRobo can't run the candidate's move to the line-up (previewed as checked_curobo_move will run it),
        straight-in or swing, or None."""
        if hasattr(self.ai, "raw_joints") and hasattr(self.ai, "plan_to_joints"):
            pl, why = dc.free_move_problem(self.ai, self.ai.raw_joints(), cand["q_pre"])
            cand["to_line_up"] = None if why else pl  # checked from where the arm is: open_task runs it as it is
            direct = dc.direct_move_problem(self.ai.raw_joints(), cand["q_pre"]) if why else ""
            if direct:  # neither cuRobo's path nor the direct one (checked_curobo_move runs whichever passes)
                return f"the move to the line-up: {why}; {direct}"
        for start, path, label, in_front in _curobo_legs(cand):
            why = _check_curobo_path(self.ai, start, path, label, in_front)
            if why:
                return why
        return None

    def _other_approach(self, scene, rb, cand, why):
        """cuRobo refused the candidate (11-10: every line-up 25 cm out was 1-10 mm into its person/lap): the same
        grasp and swing from a closer line-up (further from the user), then from line-up joints cuRobo's own IK picks
        (_curobo_line_up). The candidate's new approach and swing, or None."""
        closer = [(s, False) for s in PREGRASP_STANDOFFS if s < cand["standoff"]]
        # (standoff, cuRobo's line-up): asked CUROBO_LINE_UP_TRIES times each, its IK varies; every one checked.
        # Its line-up, the straight-in from it and the swing after depend on the grasp and the swing alone, not on
        # the candidate's own joints: once every one was asked and none passed, not asked again for that (side, tilt,
        # swing). 12-08: ten candidates of two tilts each asked the same twelve plans, 13 s a candidate, and the open
        # ran out its two minutes
        key = (cand["side"], cand["pitch"], cand["swing"])
        again = _direct() or key not in self._line_ups_asked  # _direct: the approach ends on the candidate's joints
        tries = closer + [(s, True) for s in PREGRASP_STANDOFFS for _ in range(CUROBO_LINE_UP_TRIES) if again]
        no_joints = set()  # standoffs where cuRobo finds no joints at the line-up (IK_FAIL): the same answer again
        for standoff, curobos in tries:
            _checkpoint()
            q_pre = None
            if curobos:
                if standoff in no_joints:
                    continue
                q_pre, ik_fail = _curobo_line_up(self.ai, scene, rb, cand["grasp"], standoff, cand["q0"])
                if ik_fail:
                    no_joints.add(standoff)
                if q_pre is None:
                    continue
            with quiet():
                appr = _approach_from(scene, rb, cand["grasp"], cand["q_g"], (standoff,), q_pre)
                new = None if appr is None else _with_approach(scene, rb, cand, appr)
            if new is not None and self._refused(new) is None:
                how = "cuRobo's own line-up joints" if curobos else "the sim's"
                say(
                    f"  tilt {cand['pitch']} deg: cuRobo refused the line-up {cand['standoff'] * 100:.0f} cm out "
                    f"({why.split(': ', 1)[-1][:80]}); {standoff * 100:.0f} cm out, {how}, passes"
                )
                return new
        if again:
            self._line_ups_asked.add(key)
        return None

    def recheck(self, scene, rb, geom, cand, advice):
        return self.inner.recheck(scene, rb, geom, cand, advice)


def _check_arc(scene, rb, wps, q0):
    """Chained sim IK over every swing waypoint from joints `q0`. Returns (ok, q_end, message, joints at each waypoint
    -- what the swing sends, so the arm runs exactly what was checked)."""
    q, qs = np.asarray(q0, dtype=float), []
    for i, w in enumerate(wps):
        pos, quat = w[:3], w[3:]
        for j, jj in enumerate(ARM):
            p.resetJointState(rb.robot_id, jj, float(q[j]), physicsClientId=rb.physics_client_id)
        wpose = multiply_poses(scene.robot_base_pose, Pose(tuple(pos), tuple(quat)))
        sol = p.calculateInverseKinematics(
            rb.robot_id,
            rb.end_effector_id,
            list(wpose.position),
            list(wpose.orientation),
            physicsClientId=rb.physics_client_id,
            maxNumIterations=200,
        )
        nq = np.array(sol[:7])
        for j, jj in enumerate(ARM):
            p.resetJointState(rb.robot_id, jj, float(nq[j]), physicsClientId=rb.physics_client_id)
        ikerr = np.linalg.norm(np.array(ee_pose(rb).position) - np.array(wpose.position))
        jump = float(np.max(np.degrees(np.abs(nq - q))))
        j6 = float(np.degrees(nq[5]))
        if (
            ikerr > SWING_IK_PROBE_M
            or np.linalg.norm(pos) > SWING_MAX_REACH
            or jump > SWING_MAX_JUMP_DEG
            or sim.limit_message(nq)
        ):
            return (
                False,
                q,
                (
                    f"waypoint {i + 1}: ik_err {ikerr * 100:.2f}cm, reach {np.linalg.norm(pos):.3f}, "
                    f"jump {jump:.1f}deg, J4 {np.degrees(nq[3]):.1f}deg, J6 {j6:.1f}deg"
                ),
                qs,
            )
        ko = keep_out_message(rb, nq)  # None unless the capability enabled the keep-out
        if ko is not None:
            return False, q, f"waypoint {i + 1}: {ko}", qs
        q = nq
        qs.append(nq)
    return True, q, f"all {len(wps)} waypoints OK, final J6 {np.degrees(q[5]):.1f}deg", qs


FRAME_ARM = None  # KEEP_ARM_IN_FRAMES: the arm, so each saved detection frame also keeps its joints + tool pose
LOOK_HOOK = None  # (frame, tag, attempt, detection or None, detector) after every try of a look: a live view. Its
#   errors are swallowed; None: nothing is called


def _save_frame(frame, tag, attempt, det):
    """Keep every detection's colour + depth frame (and the result) for looking at misses afterwards: real
    depth (uint16 mm), K and the camera pose (common.save_frame). Until 10-21 the depth was written
    as a float32 PNG, which saturated to 0/255 -- those older frames have no usable depth. Only with
    common.DEBUG_FILES on."""
    if not dc.DEBUG_FILES:
        return
    try:
        arm_state = None
        if FRAME_ARM is not None:
            try:
                arm_state = FRAME_ARM.get_state()
            except Exception as e:
                say(f"  (could not read the arm for the detection frame: {e})")
        save_frame(frame, f"look{tag}_try{attempt}", dc.DETECT_FRAMES_DIR, result=det, arm_state=arm_state)
    except Exception as e:  # never let debugging output stop a run
        say(f"  (could not save the detection frame: {e})")


def _rounded(x, decimals):
    return "-" if x is None else np.round(x, decimals)


def _normal_angle_deg(na, nb):
    return float(np.degrees(np.arccos(np.clip(np.dot(na, nb) / (np.linalg.norm(na) * np.linalg.norm(nb)), -1, 1))))


def _looks_agree(a, b):
    """Two looks (detect_handle's tuples) on one handle: within DETECT_AGREE, and their door normals within
    NORMAL_AGREE_DEG when set."""
    if np.linalg.norm(a[0] - b[0]) > DETECT_AGREE:
        return False
    return NORMAL_AGREE_DEG is None or _normal_angle_deg(a[2], b[2]) <= NORMAL_AGREE_DEG


def detect_handle(mock=False):
    """Two agreeing looks. Returns (handle position, handle orientation, door normal, door_z, door_mid, hinge).
    `mock`: skip the camera + detector entirely, returning the MOCK_* geometry above -- open_task's grasp, swing
    and door-file save all run on it exactly as on a real detection."""
    if mock:
        say("mock: using MOCK_HANDLE/MOCK_NORMAL/MOCK_HINGE in place of the wrist camera's detection")
        return (
            MOCK_HANDLE.copy(),
            MOCK_HANDLE_QUAT.copy(),
            MOCK_NORMAL.copy(),
            MOCK_DOOR_Z.copy(),
            MOCK_DOOR_MID.copy(),
            MOCK_HINGE.copy(),
        )
    cam = dc.camera()
    if not cam.wait_for_frames(30.0):
        raise Refused("No RGB-D frames")
    detector = MAKE_DETECTOR()

    def look(tag):
        for attempt in range(1, MAX_EMPTY_RETRIES + 1):
            instances, source, own = None, HANDLE_SOURCE, None
            if source == "model":  # the detector's own model, on the newest frame
                f = cam.grab()
                own = detector.model_handle_mask(f)
                if own is None:
                    say(f"  no handle from the detector's model on look {tag}: SAM 3's")
                    source = "sam3"
            if own is not None:
                pass
            elif source == "sam3" and hasattr(cam, "sam3_detect"):
                # SAM 3 segments the newest image when asked: detect on that very frame (its depth, its camera pose)
                instances, f = cam.sam3_detect()
                if f is None and SAM3_ELSE_DEPTH:
                    say(f"  no SAM 3 mask with its RGB-D frame on look {tag}: the handle from depth")
                    instances, source, f = None, "depth", cam.grab()
                elif f is None:
                    say(f"  no SAM 3 mask with its RGB-D frame on look {tag} (retry {attempt}/{MAX_EMPTY_RETRIES})")
                    time.sleep(0.5)
                    continue
            else:
                f = cam.grab()
            if getattr(cam, "box_topic", "") and f["box"] is None:
                det = None  # boxer has no usable microwave box yet (grab said why): retry, never YOLO instead
            else:
                # handle_source "sam3": SAM 3 masks the handle on the wrist image (the door still comes from depth).
                # A detector with pick_handle_mask chooses among SAM 3's instances (with the frame: its depth); else the
                # best-scoring one
                mask = own
                if own is not None:
                    pass
                elif instances is not None:  # SAM 3's instances on this frame (sam3_detect)
                    if hasattr(detector, "pick_handle_mask"):
                        mask = detector.pick_handle_mask(instances, f)
                    elif instances:  # the best-scoring, as sam3_handle_mask
                        score, mask, label = instances[0]
                        say(f"  SAM 3: '{label}' {score:.2f} (best of {len(instances)})")
                elif source == "sam3":
                    if hasattr(detector, "pick_handle_mask") and hasattr(cam, "sam3_handle_instances"):
                        mask = detector.pick_handle_mask(cam.sam3_handle_instances(), f)
                    else:
                        mask = cam.sam3_handle_mask()
                f["handle_mask"] = mask  # kept with the saved frame
                det = (
                    None
                    if source == "sam3" and mask is None
                    else detector.detect(
                        f["rgb"], f["K"], f["depth_mm"], f["base_T_cam"], box=f.get("box"), handle_mask=mask
                    )
                )
            _save_frame(f, tag, attempt, det)
            if LOOK_HOOK is not None:
                try:
                    LOOK_HOOK(f, tag, attempt, det, detector)
                except Exception as e:  # noqa: BLE001 -- a view must never stop a look
                    say(f"  (look hook failed: {e!r})")
            if det is not None:
                break
            say(f"  no detection on look {tag} (retry {attempt}/{MAX_EMPTY_RETRIES})")
            time.sleep(0.5)
        else:
            why = getattr(detector, "last_miss", "")
            raise Refused(f"NO DETECTION ({tag}) after {MAX_EMPTY_RETRIES} retries{': ' + why if why else ''}")
        say(
            f"  look {tag}: handle {np.round(det['handle'], 4)}  hinge {_rounded(det['hinge'], 4)}  "
            f"door normal {np.round(det['normal'], 3)}  door z {_rounded(det['door_z'], 3)}"
        )
        return det["handle"], det["quat"], det["normal"], det["door_z"], det["door_mid"], det["hinge"]

    looks, pair = [], None
    for i in range(1, MAX_LOOKS + 1):
        _checkpoint()
        looks.append(look(str(i)))
        pair = next((looks[j] for j in range(len(looks) - 1) if _looks_agree(looks[j], looks[-1])), None)
        if pair is not None:
            break
    if pair is None:
        door = "" if NORMAL_AGREE_DEG is None else f" (and their doors within {NORMAL_AGREE_DEG:g} deg)"
        raise Refused(f"No two of {len(looks)} detections agreed within {DETECT_AGREE * 100:.0f} cm{door} -- refusing.")
    (ha, _, na, zra, mida, hga), (hb, orient, nb, zrb, midb, hgb) = pair, looks[-1]
    say(
        f"detections agree to {np.linalg.norm(ha - hb) * 100:.1f} cm, doors to {_normal_angle_deg(na, nb):.0f} deg, "
        f"after {len(looks)} look(s); "
        + (f"hinges to {np.linalg.norm(hga[:2] - hgb[:2]) * 100:.1f} cm" if hga is not None else "no hinge detected")
    )
    if hga is not None and np.linalg.norm(hga[:2] - hgb[:2]) > HINGE_AGREE:
        raise Refused(f"the two hinge detections differ by more than {HINGE_AGREE * 100:.0f} cm -- refusing.")
    h = (ha + hb) / 2.0
    hinge = None if hga is None else (hga + hgb) / 2.0  # None: the detector sees no door
    n = (na + nb) / np.linalg.norm(na + nb)
    # either look may have no door face (the fridge's door_square_to_arm fits none when the bar has depth)
    door_z = None if zra is None or zrb is None else np.mean([zra, zrb], axis=0)
    door_mid = None if mida is None or midb is None else np.mean([mida, midb], axis=0)
    if door_z is not None and not (door_z[0] < h[2] < door_z[1] and 0.15 <= door_z[1] - door_z[0] <= 0.60):
        say(f"door z range {np.round(door_z, 3)} doesn't fit a door around the handle -- not saving it")
        door_z = None
    for nm, v, rng in (("x", h[0], PLAUSIBLE_X), ("y", h[1], PLAUSIBLE_Y), ("z", h[2], PLAUSIBLE_Z)):
        if rng is None:
            continue
        lo, hi = rng
        if not lo <= v <= hi:
            raise Refused(f"handle {nm}={v:.3f} outside plausible {(lo, hi)} -- refusing.")
    say(f"handle (mean) {np.round(h, 4)}  hinge (mean) {_rounded(hinge, 4)}")
    return h, orient, n, door_z, door_mid, hinge


# the grasp also turned this far about the vertical handle bar (deg), the hand coming in from the arm's left (+y,
# away from the user): its line-up and straight-in follow it, away from the user's lap. Tried in this order, each
# with every tilt; the least turn wins a tie. 11-10: with the handle 39 cm to the user's side every straight-on
# line-up put the elbow in the lap box
GRASP_SIDES_DEG = (0, 15, 30)
GRASP_SIDE_FACE_CLEAR_M = 0.01  # an angled grasp's finger links stay this far in front of the door face (no door
# model in the open: a turned hand brings one fingertip nearer the door)


def _fingers_in_front(rb, q, face_pt, n):
    """The smallest distance (m) of the gripper's finger link origins in front of the door face (the plane through
    `face_pt`, outward normal `n`) at joints `q`."""
    c = rb.physics_client_id
    for j, jj in enumerate(ARM):
        p.resetJointState(rb.robot_id, jj, float(q[j]), physicsClientId=c)
    base = make_sim()[0].robot_base_pose
    inv_pos, inv_orn = p.invertTransform(base.position, base.orientation)
    nn = np.r_[np.asarray(n, dtype=float)[:2], 0.0]
    nn /= np.linalg.norm(nn)
    best = np.inf
    for k in range(p.getNumJoints(rb.robot_id, physicsClientId=c)):
        if "finger" not in p.getJointInfo(rb.robot_id, k, physicsClientId=c)[12].decode():
            continue
        ls = p.getLinkState(rb.robot_id, k, computeForwardKinematics=True, physicsClientId=c)
        pt = np.asarray(p.multiplyTransforms(inv_pos, inv_orn, ls[4], ls[5])[0])
        best = min(best, float(np.dot(pt - np.asarray(face_pt, dtype=float), nn)))
    return best


def grasp_pose(h, orient, n, pitch_deg=0.0, side_deg=0.0):
    """Grasp pose for handle position `h` (vertical-corrected here), squared to the door face, tilted
    `pitch_deg` nose-down about the finger axis. The tool point doesn't depend on the tilt."""
    h = h + np.array([0.0, 0.0, VERTICAL_CORR])
    quat = R.from_quat(orient) * R.from_euler("y", np.pi)
    # The detector's orientation is a fixed constant (right only for a door facing the arm
    # head-on); yaw it about world z so the approach axis points into the face (-normal).
    # Yaw only, so the roll -- fingers closing across the vertical bar -- is kept.
    z0, into = quat.as_matrix()[:, 2], -n
    yaw = float(np.arctan2(z0[0] * into[1] - z0[1] * into[0], z0[0] * into[0] + z0[1] * into[1]))
    say(f"door normal {np.round(n, 3)} -> yaw {np.degrees(yaw):+.1f} deg to face the door square")
    if abs(np.degrees(yaw)) > MAX_FACE_YAW_DEG:
        raise Refused(
            f"Face yaw {np.degrees(yaw):.1f} deg > {MAX_FACE_YAW_DEG} deg -- implausible plane fit? Refusing."
        )
    quat = (R.from_euler("z", yaw) * quat * R.from_euler("x", pitch_deg, degrees=True)).as_quat()
    tilted = R.from_quat(quat).as_matrix()[:, 2]
    # the LEVEL grasp is where the touch check put it; tilted, the finger pads must stay there (10-30: placing the
    # tool point there instead left the pads ~2 cm low and ~0.4 cm short at 25 deg), so the tool point backs out
    # along the tilted approach
    approach = np.r_[tilted[:2], 0.0] / np.linalg.norm(tilted[:2])
    pos = h + approach * (GRASP_X_ADJUST - GRIP_EXT) + (approach - tilted) * GRASP_PADS_PAST_TOOL
    if side_deg:  # turned about the vertical bar through `h`: the pads stay on it, the hand from the arm's left
        rz = R.from_euler("z", -side_deg, degrees=True)
        quat = (rz * R.from_quat(quat)).as_quat()
        pos = h + rz.apply(pos - h)
    say(f"grasp {np.round(pos, 4)}  range {np.linalg.norm(pos):.3f}")
    if np.linalg.norm(pos) > MAX_REACH or not _height_ok(pos[2]):
        raise Refused(
            f"GATE FAILED at grasp: range {np.linalg.norm(pos):.3f} (max {MAX_REACH}), "
            f"z {pos[2]:.3f} ({_height_limits()})"
        )
    return h, Pose(tuple(pos), tuple(quat))


def _height_limits():
    """MIN_Z / MAX_Z in words, for a refusal."""
    if MIN_Z is not None and MAX_Z is not None:
        return f"range {MIN_Z}-{MAX_Z}"
    if MIN_Z is not None:
        return f"min {MIN_Z}, no max"
    if MAX_Z is not None:
        return f"max {MAX_Z}, no min"
    return "no height limit"


def _height_ok(z):
    """Within MIN_Z..MAX_Z (either None: no bound that side)."""
    return (MIN_Z is None or z >= MIN_Z) and (MAX_Z is None or z <= MAX_Z)


def _checkpoint():
    if CHECKPOINT is not None:
        CHECKPOINT()


def door_model(n, grasp_pos, handle):
    """DOOR_MODEL for a door file whose closed grasp is `grasp_pos` on `handle` (door normal `n`, outward): with
    DOOR_FACE_BEHIND_HANDLE, face_behind_grasp worked out from this grasp so the face is that far behind the handle."""
    if DOOR_FACE_BEHIND_HANDLE is None:
        return dict(DOOR_MODEL)
    out = np.r_[np.asarray(n, float)[:2], 0.0]
    out /= np.linalg.norm(out)
    ahead = float(np.dot(np.asarray(grasp_pos, float) - np.asarray(handle, float), out))  # grasp in front of handle
    return {**DOOR_MODEL, "face_behind_grasp": ahead + float(DOOR_FACE_BEHIND_HANDLE)}


def pregrasp_point(grasp, standoff):
    """`standoff` straight back from the grasp along its level approach axis (= into the door face)."""
    approach = R.from_quat(grasp.orientation).as_matrix()[:, 2]
    approach[2] = 0.0
    approach /= np.linalg.norm(approach)
    return np.asarray(grasp.position) - approach * standoff


def hinge_detected(behind_face, past_edge):
    """The hinge from the detected door edge: the real pivot sits `behind_face` behind the face and `past_edge` beyond
    the visible edge, away from the handle. For FIND_HINGE, which returns (pivot, handle, grasp, what the door file
    saves)."""

    def find(h_raw, orient, n, hinge_seen):
        # the real pivot sits behind the face and beyond the visible edge, expressed in the door's own frame
        away = np.r_[hinge_seen[:2] - h_raw[:2], 0.0]
        away /= np.linalg.norm(away)
        hinge = hinge_seen - np.r_[n[:2], 0.0] / np.linalg.norm(n[:2]) * behind_face + away * past_edge
        say(
            f"hinge: detected edge {np.round(hinge_seen, 4)} -> corrected pivot {np.round(hinge, 4)} "
            f"({behind_face * 100:.1f} cm behind the face, {past_edge * 100:.1f} cm past the edge)"
        )
        h, grasp = grasp_pose(h_raw, orient, n)  # runs the grasp gates once, prints the grasp point
        # demos + door model use the detected edge; swing uses the pivot
        return hinge, h, grasp, dict(hinge=hinge_seen, hinge_pivot=hinge)

    return find


def hinge_measured(offset, from_handle=False):
    """The hinge from a measured `offset` from the closed-door grasp point (`from_handle`: from the handle, where the
    fingers close -- the tool point stands ~5 cm in front of it), in the door's frame: into it, along it toward the
    hinge, up. For FIND_HINGE, as hinge_detected."""

    def find(h_raw, orient, n, hinge_seen):
        h, grasp = grasp_pose(h_raw, orient, n)
        into, along = -np.r_[n[:2], 0.0] / np.linalg.norm(n[:2]), np.cross(np.r_[n[:2], 0.0], [0.0, 0.0, 1.0])
        along /= np.linalg.norm(along)
        if hinge_seen is not None:
            say(f"detected door edge {np.round(hinge_seen, 4)} (not used: measured hinge)")
        base = np.asarray(h, float) if from_handle else np.asarray(grasp.position)
        hinge = base + into * offset[0] + along * offset[1] + np.array([0.0, 0.0, offset[2]])
        say(
            f"hinge: {'handle' if from_handle else 'grasp'} + measured offset {np.round(offset, 3)} (door frame) = "
            f"{np.round(hinge, 4)}"
        )
        # the door model turns about the measured pivot too
        return hinge, h, grasp, dict(hinge=hinge, hinge_pivot=hinge, detected_edge=hinge_seen)

    return find


# --- the planner's search (plan_open): which arm configurations to try for each grasp, and how far to shift the
# appliance when looking for a placement that works ---
# Grasp IK seeds that don't depend on where the arm starts (J1 None: aimed at the handle), tried after _config_seeds.
# 11-10: from the view pose's joints no seed found a grasp within the J4/J6 guards (0.87 m out); from an odd start, 10.
# cuRobo's own check (CUROBO_PATHS) still passes over any of these it won't run
GRASP_EXTRA_SEEDS_DEG = (
    (None, 15.0, 180.0, -130.0, 0.0, 55.0, 90.0),  # Kinova's Home, the elbow the usual way
    (None, 40.0, 180.0, -90.0, 0.0, 50.0, 90.0),  # reaching out
    (None, 60.0, 180.0, -50.0, 0.0, 70.0, 90.0),  # nearly stretched
    (None, 30.0, 180.0, -110.0, 0.0, -60.0, 90.0),  # the wrist the other way
)
SEARCH_J3_OFFSETS_DEG = (0.0, -30.0, 30.0, -60.0, 60.0)  # the 7-DOF arm's redundant elbow angle, about the start's
# J3; each also with the wrist flipped (J5 + 180, -J6, J7 + 180: the same hand, the other wrist branch)
SEARCH_AFTER_SWING_MAX = 10  # how many swing-feasible candidates (best first) to try cuRobo and the push-open on
# (11-10: 6 -> 10, now that cuRobo's own checks can pass a candidate over too)
SAME_CONFIG_DEG = 10.0  # grasp IK solutions closer than this (every joint) are one configuration
REPLAN_SWING_DEG = 3.0  # after the grasp, re-plan the swing from the real joints if they are further than this off
PLACEMENT_SHIFTS_M = ((0.05, 0.0), (0.10, 0.0), (-0.05, 0.0), (0.0, 0.05), (0.0, -0.05), (0.05, 0.05), (0.05, -0.05))
# (x away from the arm, y to the arm's left), tried on a refusal to say where the appliance would work


CUROBO_LIMIT_MARGIN_DEG = 6.0  # cuRobo refuses to plan to or from joints this close to a limit (its


# joint_limit_margin_rad 0.1 = 5.7 deg, 10-28 START_IN_LIMIT_MARGIN) -- the line-up joints are a cuRobo goal
def _check_curobo_path(ai, start, path, label, in_front=None):
    """curobo_path_problem when CUROBO_PATHS is on, else None (the path goes through move_joints)."""
    return curobo_path_problem(ai, start, path, label, in_front) if CUROBO_PATHS else None


def _near_limit(rb, q, margin_deg):
    """Which joint of `q` is within `margin_deg` of its limit in the model (continuous joints have none), or ""."""
    for j, jj in enumerate(ARM):
        info = p.getJointInfo(rb.robot_id, jj, physicsClientId=rb.physics_client_id)
        lo, hi = info[8], info[9]
        if lo < hi and not (lo + np.radians(margin_deg) <= q[j] <= hi - np.radians(margin_deg)):
            return f"J{j + 1} {np.degrees(q[j]):.1f} deg is within {margin_deg:g} deg of its limit"
    return ""


def _config_seeds(q0, quick=False):
    """IK seeds spanning the arm's configurations: the start joints with J3 offset (SEARCH_J3_OFFSETS_DEG), each with
    and without the wrist flipped. `quick`: the first three."""
    seeds = []
    for flip in (False, True):
        for d3 in SEARCH_J3_OFFSETS_DEG:
            q = np.array(q0, dtype=float)
            q[2] += np.radians(d3)
            if flip:
                q[4], q[5], q[6] = q[4] + np.pi, -q[5], q[6] + np.pi
            seeds.append(q)
    return seeds[:3] if quick else seeds


def _guard_margin(qs):
    """Smallest distance (deg) inside cuRobo's joint-limit band over joint configurations `qs` (< 0: outside)."""
    return float(np.degrees(min(sim.limit_room(q) for q in qs)))


def _approach_from(scene, rb, grasp, q_g, standoffs=PREGRASP_STANDOFFS, q_pre_given=None):
    """Line-up point -> straight in to `grasp`, on the configuration of grasp joints `q_g` (the line-up IK is seeded
    there; `q_pre_given`: these line-up joints instead), for the largest of `standoffs` that passes. The line-up
    joints are a cuRobo goal, so they must also clear cuRobo's own limit margin. Returns (standoff, line-up point,
    line-up joints, straight-in joint plan), or None."""
    g_p, g_q = np.asarray(grasp.position), np.asarray(grasp.orientation)
    for standoff in standoffs:
        pre_p = pregrasp_point(grasp, standoff)
        if not _height_ok(pre_p[2]):
            continue
        if q_pre_given is None:
            q_pre, why = dc._ik_within_guards(scene, rb, pre_p, g_q, q_g)
        else:
            q_pre = np.asarray(q_pre_given, dtype=float)
            why = "too near a joint limit for cuRobo" if _guard_margin([q_pre]) < 0 else None
            q_pre = None if why else q_pre
        if q_pre is None:
            say(f"  to line-up {standoff * 100:.0f} cm out: {why}")
            continue
        if keep_out_message(rb, q_pre) is not None:
            continue
        near = _near_limit(rb, q_pre, CUROBO_LIMIT_MARGIN_DEG)
        if near:
            say(f"  to line-up {standoff * 100:.0f} cm out: {near} -- cuRobo refuses goals that close")
            continue
        if _direct():  # no straight line in: the "leg" is the grasp joints alone, cuRobo's path to them checked later
            return standoff, pre_p, q_pre, [np.asarray(q_g, dtype=float)]
        leg = plan_cartesian(scene, rb, pre_p, g_q, g_p, g_q, q_pre, "straight in")
        if leg is None:
            continue
        lengths = _approach_lengths(g_p, pre_p, leg)
        ko = trajectory_keep_out(q_pre, leg, lengths) if APPROACH_EXACT else _sent_keep_out(q_pre, leg, lengths)
        if ko is not None:  # the arm would refuse it, though every planned step passed
            say(f"  straight in from {standoff * 100:.0f} cm out: the trajectory: {ko}")
            continue
        return standoff, pre_p, q_pre, leg
    return None


LINE_UP_AT_START_DEG = (
    0.5  # the line-up's plan checked while planning runs as it is with the arm this close to its start
)
CUROBO_LINE_UP_TRIES = 3  # cuRobo's IK varies: its line-up is asked this many times per standoff (11-10)
CUROBO_LINE_UP_TOL_M, CUROBO_LINE_UP_TOL_DEG = 0.01, 5.0  # cuRobo's line-up must end this close to the asked pose
# (it can fall back to another goal and end elsewhere, 11-10)


def _curobo_line_up(ai, scene, rb, grasp, standoff, q0):
    """Line-up joints `standoff` out from `grasp` chosen by cuRobo's own IK (plan_to_pose from `q0`, nothing moves):
    its arm and world, so clear of its padded person/lap. Returns (the joints, or None without a planner, on a failed
    plan, or when the plan ends off the asked pose; whether cuRobo found no joints at the pose at all -- IK_FAIL,
    from none of its seeds: asking again gives the same)."""
    if not hasattr(ai, "plan_to_pose"):
        return None, False
    pre_p, g_q = pregrasp_point(grasp, standoff), np.asarray(grasp.orientation)
    pl = ai.plan_to_pose(pre_p, g_q, q0)
    if not pl.success or len(pl.q) == 0:
        return None, "IK_FAIL" in str(pl.message)
    if dc.path_below_floor(pl.q):  # its way there dips toward the table: not this line-up
        return None, False
    q = np.asarray(pl.q[-1], dtype=float)
    pos, quat = sim.tool_pose(scene, rb, q)
    off_deg = np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(quat, g_q))))))
    if np.linalg.norm(pos - pre_p) > CUROBO_LINE_UP_TOL_M or off_deg > CUROBO_LINE_UP_TOL_DEG:
        return None, False
    return q, False


def _with_approach(scene, rb, cand, appr):
    """Candidate `cand` with approach `appr` (_approach_from) and its swing re-planned from the new grasp joints, or
    None when that swing fails the sim gates."""
    standoff, pre_p, q_pre, leg = appr
    ok, _, msg, arc = _check_arc(scene, rb, cand["wps"], leg[-1])
    if not ok or _swing_keep_out(leg[-1], arc) is not None:
        return None
    margin = _guard_margin([q_pre, *leg, *arc])
    return dict(standoff=standoff, pre_p=pre_p, q_pre=q_pre, leg=leg, arc=arc, msg=msg, margin=margin)


def _approach_lengths(g_p, pre_p, leg):
    """The straight-in leg's cart_lengths, as open_task sends it: the line's length split evenly over its steps."""
    return [float(np.linalg.norm(np.asarray(g_p) - np.asarray(pre_p))) / len(leg)] * len(leg)


def _sent_keep_out(q0, knots, cart_lengths, speed_scale=1.0):
    """trajectory_keep_out for what move_joints would send. None with CUROBO_PATHS: cuRobo checks its own path."""
    return None if CUROBO_PATHS else trajectory_keep_out(q0, knots, cart_lengths, speed_scale)


def _swing_keep_out(q0, arc):
    """_sent_keep_out for the swing's joints `arc` from `q0`, timed as open_task sends them."""
    lengths = [SWING_WAYPOINT_SPACING_M] * len(arc)
    if SWING_EXACT:  # it runs through move_joints: checked as that sends it
        return trajectory_keep_out(q0, arc, lengths, SWING_SPEED_SCALE)
    return _sent_keep_out(q0, arc, lengths, SWING_SPEED_SCALE)


def _joint_dist_deg(qa, qb):
    """Largest single-joint move (deg) from `qa` to `qb`, the short way round."""
    return float(np.degrees(np.max(np.abs(short_delta(qa, qb)))))


CUROBO_GRASP_TRIES = 3  # cuRobo's IK is asked this many times per tilt for grasp arm shapes the sim's seeds miss


def _curobo_grasp_shapes(ai, scene, rb, grasp, q0):
    """Grasp joints from cuRobo's own IK (plan_to_pose from `q0`, nothing moves; asked CUROBO_GRASP_TRIES times, its
    IK varies): each reaching `grasp` (within CUROBO_LINE_UP_TOL_*), within the J4/J6 guards and cuRobo's limit margin,
    and clear of the chair and user (keep_out_message). Empty without a planner."""
    if not hasattr(ai, "plan_to_pose"):
        return []
    g_p, g_q = np.asarray(grasp.position, dtype=float), np.asarray(grasp.orientation, dtype=float)
    shapes = []
    for _ in range(CUROBO_GRASP_TRIES):
        pl = ai.plan_to_pose(g_p, g_q, q0)
        if not pl.success or len(pl.q) == 0:
            continue
        q = np.asarray(pl.q[-1], dtype=float)
        pos, quat = sim.tool_pose(scene, rb, q)
        off_deg = np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(quat, g_q))))))
        if np.linalg.norm(pos - g_p) > CUROBO_LINE_UP_TOL_M or off_deg > CUROBO_LINE_UP_TOL_DEG:
            continue
        if _guard_margin([q]) < 0 or _near_limit(rb, q, CUROBO_LIMIT_MARGIN_DEG) or keep_out_message(rb, q):
            continue
        shapes.append(q)
    return shapes


def _after_swing_result(after_swing, scene, rb, geom, cand, explain, force):
    """A candidate's (ok, message) from `after_swing.check(...)`, or MOCK_AFTER_SWING's forced result when `force`
    (mock and not quick) and MOCK_AFTER_SWING is set -- the real check (cuRobo reconfiguration, push-open, ...) is
    skipped entirely, not just its answer substituted, so this never touches `scene`/`rb` in that case."""
    if force and MOCK_AFTER_SWING is not None:
        return MOCK_AFTER_SWING, "mock: after-swing forced to " + ("pass" if MOCK_AFTER_SWING else "fail")
    return after_swing.check(scene, rb, geom, cand, explain)


def _tilt_candidates(scene, rb, geom, q0, side, pitch, swings, quick, ai_planner, face_pt, explained):
    """plan_open's search for one grasp tilt (`pitch`) and side angle: every arm configuration, its approach and the
    largest swing that fits. Prints the tilt's line. Returns (candidates, explained, how many configurations)."""
    h_raw, orient, n, hinge = geom["h_raw"], geom["orient"], geom["n"], geom["hinge"]
    cands = []
    _checkpoint()
    tag = f"tilt {pitch:2d} deg" + (f", {side} deg from the left" if side else "")
    try:
        with quiet():
            h, g = grasp_pose(h_raw, orient, n, pitch, side)
    except Refused as e:
        say(f"  {tag}: {e}")
        return [], explained, 0
    g_p, g_q = np.asarray(g.position), np.asarray(g.orientation)
    configs = []
    aim = float(np.degrees(np.arctan2(g_p[1], g_p[0])))
    extra = [] if quick else [np.radians([aim if v is None else v for v in s]) for s in GRASP_EXTRA_SEEDS_DEG]
    for seed in _config_seeds(q0, quick) + extra:
        q_g, _ = dc._ik_within_guards(scene, rb, g_p, g_q, seed)
        if q_g is not None and all(np.degrees(np.max(np.abs(short_delta(c, q_g)))) > SAME_CONFIG_DEG for c in configs):
            if not side or _fingers_in_front(rb, q_g, face_pt, n) >= GRASP_SIDE_FACE_CLEAR_M:
                configs.append(q_g)
    from_curobo = 0
    if not quick and ai_planner is not None and not configs:  # cuRobo's own IK: where the sim's seeds miss
        with quiet():
            for q_c in _curobo_grasp_shapes(ai_planner, scene, rb, g, q0):
                if side and _fingers_in_front(rb, q_c, face_pt, n) < GRASP_SIDE_FACE_CLEAR_M:
                    continue
                if all(np.degrees(np.max(np.abs(short_delta(c, q_c)))) > SAME_CONFIG_DEG for c in configs):
                    configs.append(q_c)
                    from_curobo += 1
    best, why = None, "no grasp configuration within the J4/J6 guards"
    for q_g in configs:
        _checkpoint()
        with quiet():
            appr = _approach_from(scene, rb, g, q_g)
        if appr is None:
            why = "no line-up + straight-in passes"
            if not explained:  # once, out loud: which standoff, step and check fail
                say(f"  {tag}: no line-up + straight-in passes -- why, the first configuration's:")
                _approach_from(scene, rb, g, q_g)
                explained = True
            continue
        standoff, pre_p, q_pre, leg = appr
        for d in swings:
            wps = _swing_waypoints(g, hinge, d)
            ok, q_end, msg, arc = _check_arc(scene, rb, wps, leg[-1])
            ko = _swing_keep_out(leg[-1], arc) if ok else None
            if ko is not None:  # every waypoint passed, but the arm would refuse the trajectory between them
                ok, msg = False, f"the trajectory: {ko}"
            if ok:
                c = dict(
                    pitch=pitch,
                    side=side,
                    swing=d,
                    grasp=g,
                    h=h,
                    standoff=standoff,
                    pre_p=pre_p,
                    q_pre=q_pre,
                    leg=leg,
                    wps=wps,
                    arc=arc,
                    margin=_guard_margin([q_pre, *leg, *arc]),
                    msg=msg,
                    q_g=q_g,
                    q0=q0,
                    in_front=(g_p, n, IN_FRONT_TOL_M),
                )
                cands.append(c)
                if best is None or (c["swing"], c["margin"]) > (best["swing"], best["margin"]):
                    best = c
                break
            why = f"swing: {msg}"
    say(
        f"  {tag}: {len(configs)} arm configuration(s)"
        + (f" ({from_curobo} from cuRobo)" if from_curobo else "")
        + " -> "
        + (f"swing {best['swing']} deg fits, {best['margin']:.0f} deg from the J4/J6 guards" if best else why)
    )
    return cands, explained, len(configs)


PLAN_WORKERS = 1  # plan_open searches its tilts in this many forked processes (each a copy of the sim); 1: in this one
PLAN_RESULT_TIMEOUT_S = 60.0  # no tilt's result from the workers for this long: one is lost (the pool never says)


def _worker_init():
    """A forked worker dies on SIGTERM, which is how the pool ends it: the node's own handler, inherited, only begins
    the node's stop."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def _tilt_in_worker(job):
    """_tilt_candidates in a forked worker, without cuRobo (only the parent can call the planner) and without the cancel
    hook (the parent checks it while it waits): (candidates, configurations, the tilt's say() lines)."""
    global CHECKPOINT
    CHECKPOINT = None
    kw, side, pitch = job
    lines = []
    dc.set_output(lines.append)
    try:
        cands, _, n_cfg = _tilt_candidates(side=side, pitch=pitch, ai_planner=None, explained=True, **kw)
    finally:
        dc.set_output(None)
    return cands, n_cfg, lines


def _search_tilts(tilts, kw, ai_planner, explained):
    """Every (side, pitch) of `tilts` through _tilt_candidates, in PLAN_WORKERS processes when that's more than one.
    The candidates come back in `tilts` order either way, so the pick is the same. In parallel, a tilt that finds no
    configuration with the sim is searched again here when there is a planner (cuRobo's IK fallback), and the full
    explanation of the first failing approach isn't printed."""
    cands = []
    if PLAN_WORKERS <= 1 or len(tilts) < 2:
        for side, pitch in tilts:
            found, explained, _ = _tilt_candidates(
                side=side, pitch=pitch, ai_planner=ai_planner, explained=explained, **kw
            )
            cands += found
        return cands
    with multiprocessing.get_context("fork").Pool(min(PLAN_WORKERS, len(tilts)), _worker_init) as pool:
        results = pool.imap(_tilt_in_worker, [(kw, sd, pt) for sd, pt in tilts])
        for side, pitch in tilts:
            asked = time.monotonic()
            while True:  # a cancel raises here, and leaving the block ends the workers
                _checkpoint()
                try:
                    found, n_cfg, lines = results.next(timeout=0.2)
                    break
                except multiprocessing.TimeoutError:
                    if time.monotonic() - asked > PLAN_RESULT_TIMEOUT_S:
                        raise Refused(
                            f"the plan search stopped answering ({PLAN_RESULT_TIMEOUT_S:.0f} s without a tilt's "
                            "result: a worker lost?) -- nothing moved."
                        ) from None
            if n_cfg == 0 and ai_planner is not None:
                found, _, _ = _tilt_candidates(side=side, pitch=pitch, ai_planner=ai_planner, explained=True, **kw)
            else:
                for line in lines:
                    say(line)
            cands += found
    return cands


def plan_open(scene, rb, geom, q0, max_swing, min_swing, after_swing, quick=False, mock=False):
    """Plan the whole open before any motion, searching the arm's configurations: for each nose-down tilt
    (GRASP_PITCHES_DEG), each distinct grasp configuration from _config_seeds, its approach and the largest swing that
    fits; then, best first (largest swing, then most margin to the J4/J6 guards over the whole path), what follows the
    swing (`after_swing`). `geom`: the detection (h_raw, orient, n, hinge, hinge_seen, door_z). `mock`: honors
    MOCK_AFTER_SWING (forces `after_swing`'s result instead of asking it for real) when set and `quick` is False --
    `quick`'s own re-plans (_placement_advice) are never forced, so the advice they give stays real. Prints a
    line per tilt. Returns (plan dict, or None; the reason when None)."""
    swings = list(range(max_swing, min(min_swing, max_swing) - 1, -10 if quick else -5))
    if swings[-1] != min(min_swing, max_swing):
        swings.append(min(min_swing, max_swing))
    explained = quick  # explained: the first failing approach has been printed in full
    ai_planner = getattr(after_swing, "ai", None)  # _CuroboFirst carries the arm; plain AfterSwing has none
    face_pt = geom.get("hinge_seen")  # on the door face (the detected edge): angled grasps need it
    sides = (0,) if quick or face_pt is None else GRASP_SIDES_DEG
    kw = dict(scene=scene, rb=rb, geom=geom, q0=q0, swings=swings, quick=quick, face_pt=face_pt)
    free = ai_planner is not None and hasattr(ai_planner, "raw_joints") and hasattr(ai_planner, "plan_to_joints")

    def best_first(c):
        if PREFER_NEAR_START:  # largest swing; then least reconfiguration (in NEAR_START_BUCKET_DEG steps); then margin
            return (-c["swing"], c["side"], _joint_dist_deg(q0, c["q_pre"]) // NEAR_START_BUCKET_DEG, -c["margin"])
        # the least turn wins a tie; then, with cuRobo to ask, a line-up the arm reaches in the shape it has: cuRobo's
        # free move refuses the others outright (dc.reconfiguration), and finding each another line-up is a dozen
        # plans. 12-08: the ten tried were all such, the five that kept the shape never reached
        return (-c["swing"], c["side"], bool(free and dc.reconfiguration(q0, c["q_pre"])), -c["margin"])

    # The straight-on grasps (the first side) are searched first, and those with the largest swing asked for what
    # follows: whatever the angled grasps would find sorts after them, so the pick is the same, and the angled ones
    # are searched only when none of those passes (12-08: 3 s for the first side, 5 to 6 for all three)
    cands, asked, reason, limit = [], [], None, 3 if quick else SEARCH_AFTER_SWING_MAX
    for k, group in enumerate((sides[:1], sides[1:]) if len(sides) > 1 else (sides,)):
        last = k > 0 or len(sides) == 1
        cands += _search_tilts(
            [(sd, pt) for sd in group for pt in GRASP_PITCHES_DEG], kw, ai_planner, explained or k > 0
        )
        cands.sort(key=best_first)
        for c in cands[:limit]:
            if not last and c["swing"] < swings[0]:  # an angled grasp may swing further than this one: search them
                break
            if any(c is a for a in asked):
                continue
            if len(asked) >= limit:  # the angled ones sorted in among the first ten: ten asked in all
                break
            asked.append(c)
            ok, m = _after_swing_result(
                after_swing, scene, rb, geom, c, reason is None and not quick, mock and not quick
            )
            c["after"] = m
            if ok:
                return c, None
            reason = reason or f"tilt {c['pitch']} deg, swing {c['swing']} deg fits but {m}"
        if len(asked) >= limit:
            break
    if not cands:
        return None, "no tilt and arm configuration gives a grasp + swing that passes the sim checks"
    return None, reason


def _placement_advice(scene, rb, geom, q0, max_swing, min_swing, after_swing):
    """Where the appliance would work: the open re-planned (quick) with the detection shifted by PLACEMENT_SHIFTS_M."""
    works = []
    for dx, dy in PLACEMENT_SHIFTS_M:
        _checkpoint()
        shift = np.array([dx, dy, 0.0])
        # hinge / hinge_seen may be None (a detector that reports no hinge, e.g. the fridge: it measures the hinge
        # from the grasp instead). plan_open uses geom["hinge"], never geom["hinge_seen"]; shift what is there, leave
        # None as None.
        g2 = dict(
            geom,
            h_raw=geom["h_raw"] + shift,
            hinge=None if geom["hinge"] is None else geom["hinge"] + shift,
            hinge_seen=None if geom["hinge_seen"] is None else geom["hinge_seen"] + shift,
        )
        with quiet():
            plan, _ = plan_open(scene, rb, g2, q0, max_swing, min_swing, after_swing, quick=True)
        if plan is not None:
            where = []
            if dx:
                where.append(f"{abs(dx) * 100:.0f} cm {'further from' if dx > 0 else 'closer to'} the arm")
            if dy:
                where.append(f"{abs(dy) * 100:.0f} cm to the arm's {'left' if dy > 0 else 'right'}")
            works.append(f"{' and '.join(where)} (tilt {plan['pitch']} deg, swing {plan['swing']} deg)")
    if not works:
        return f"\nNo shift of the {dc.APPLIANCE} tried (up to 10 cm) makes it work from here."
    return f"\nWould work with the {dc.APPLIANCE} moved: " + "; or ".join(works) + "."


def _on_the_move(fn, name):
    """Start fn() in a thread (self.arm may be called from any thread during an action). Returns wait(): blocks until
    it has ended, re-raises what it raised, returns its result."""
    out = {}

    def run():
        try:
            out["result"] = fn()
        except BaseException as e:  # noqa: BLE001 -- handed to wait(), which re-raises it in the caller's thread
            out["error"] = e

    t = threading.Thread(target=run, name=name, daemon=True)
    t.start()

    def wait():
        t.join()
        if "error" in out:
            raise out["error"]
        return out["result"]

    return wait


def _kept_line_up(ai, plan):
    """_CuroboFirst's checked plan to `plan`'s line-up, if the arm is still where it was planned from; else None."""
    pl = plan.get("to_line_up")
    if pl is not None and _joint_dist_deg(ai.raw_joints(), np.asarray(pl.q, dtype=float)[0]) > LINE_UP_AT_START_DEG:
        return None
    return pl


def _to_line_up(ai, plan):
    """The arm to `plan`'s line-up: the kept plan run as it is, else dc.checked_curobo_move. Whether it got there."""
    pl = _kept_line_up(ai, plan)
    if pl is not None:
        return dc.run_checked_plan(ai, pl, "to line-up")
    return dc.checked_curobo_move(ai, plan["q_pre"], "to line-up")


def _straight_in_ahead(plan, start):
    """`plan`'s straight-in (APPROACH_EXACT) as move_joints would send it from joints `start` -- the line-up's planned
    end -- as driver points [(t, q, qd)], keep-out checked here, so it can run while another thread uses the sim (it
    is the process's one PyBullet copy: move_joints would check it there, at the same time). None when it is not
    APPROACH_EXACT's or the keep-out refuses it: it then runs once the check is done, as before."""
    if not APPROACH_EXACT:
        return None
    lengths = _approach_lengths(plan["grasp"].position, plan["pre_p"], plan["leg"])
    if trajectory_keep_out(start, plan["leg"], lengths) is not None:
        return None
    samples = rammp_arm.joint_trajectory(start, list(plan["leg"]), lengths)
    return None if samples is None else [(float(t), q, qd) for t, q, qd in zip(*samples, strict=True)]


def _line_up_while_checking(ai, scene, rb, geom, q0, plan, after_swing, plan_again):
    """The arm to `plan`'s line-up and in to the handle while what follows the swing (`after_swing`, ON_THE_WAY) is
    checked for it: the planner is free while the driver runs the moves. The plan to the line-up that _CuroboFirst
    checked (_kept_line_up) is run exactly in a thread, then the straight-in as checked (_straight_in_ahead), the
    gripper still open; the check's asks follow in this one. 12-08: the five asks held the arm at the line-up 4 s.
    Without such a plan the check comes first and the move after it, as dc.checked_curobo_move runs it (it asks the
    planner too: one ask at a time).
    A failed check backs the hand out of the straight-in to the line-up, the gripper untouched, and the open is
    planned again from there with every candidate checked in full (`plan_again()` -> (start joints, plan_open's
    result)) -- a candidate further down the list may still pass -- then the arm goes to that plan's line-up.
    Returns (the start joints, the plan, whether the hand is already in at the handle) to go on with, the arm at the
    plan's line-up or in at its handle; raises Refused."""
    not_reached = "Did not reach the line-up point -- ABORT before touching the handle, gripper untouched."
    pl = _kept_line_up(ai, plan)
    wait = None
    if pl is not None:
        start = np.asarray(pl.q, dtype=float)[-1]
        points = _straight_in_ahead(plan, start)

        def move():
            """(reached the line-up, went in to the handle)."""
            if not dc.run_checked_plan(ai, pl, "to line-up"):
                return False, False
            if points is None or _joint_dist_deg(ai.raw_joints(), start) > LINE_UP_AT_START_DEG:
                return True, False
            say("  straight in while the check finishes ...")
            res = ai.execute_joint_trajectory(
                list(rammp_arm.JOINTS), points, path_tolerance=rammp_arm.PATH_TOL_RAD
            )  # fmt: skip
            if res.error_code != 0:
                raise Refused(f"the straight-in stopped ({res.error_string or res.error_code}) -- ABORT, gripper open.")
            return True, True

        say("to line-up while what follows the swing is checked ...")
        wait = _on_the_move(move, "to line-up")
    try:
        ok, m = after_swing.check(scene, rb, geom, plan, True)
    except BaseException:
        if wait is not None:
            try:  # never left running; the check's own error is the one raised
                wait()
            except BaseException:  # noqa: BLE001
                pass
        raise
    went_in = False
    if wait is not None:
        lined_up, went_in = wait()
        if not lined_up:
            raise Refused(not_reached)
    elif ok and not dc.checked_curobo_move(ai, plan["q_pre"], "to line-up"):
        raise Refused(not_reached)
    if ok:
        plan["after"] = m
        return q0, plan, went_in
    if went_in:  # back out the way it went in, the open fingers round the bar
        say(f"  {m} -- backing out to the line-up, gripper untouched")
        leg = list(plan["leg"])
        lengths = _approach_lengths(plan["grasp"].position, plan["pre_p"], leg)
        ai.move_joints([*leg[-2::-1], plan["q_pre"]], cart_lengths=lengths[::-1])
    where = "at the line-up" if wait is not None else "where it started"
    say(f"  {m} -- the arm is {where}, gripper untouched: planning again from here, every candidate checked in full")
    q0, (plan, why) = plan_again()
    if plan is None:
        raise Refused(f"{why} -- stopping {where}, before touching the handle, gripper untouched.")
    if not _to_line_up(ai, plan):
        raise Refused(not_reached)
    return q0, plan, False


def open_task(
    ai,
    execute,
    max_swing=SWING_MAX_TRY_DEG,
    min_swing=SWING_MIN_DEG,
    after_swing=None,
    before_detect=None,
    on_grasp=None,
    mock=False,
    before_grasp=None,
):
    """Detect, plan, grasp, swing. `before_detect` `(ai, scene, rb, execute)`: runs first; returning True ends the task
    there. `after_swing`: what follows the swing (AfterSwing), planned with it before any motion. `before_grasp()`:
    called with the hand at the handle, before the gripper closes on it (the first contact with the door). `on_grasp()`:
    called once the gripper has closed on the handle -- from then on a stop leaves the hand holding it. `mock`:
    detect_handle's MOCK_* geometry instead of the wrist camera; everything from there (ai.* motion, the sim gates)
    runs unchanged, already mock-aware of its own.
    Returns True when the swing finished (or the dry run passed); raises Refused on any refusal."""
    scene, rb = make_sim()
    after_swing = after_swing or AfterSwing()
    plain_after_swing = after_swing  # the placement advice's quick re-plans skip cuRobo (7 shifts x candidates)
    on_the_way = False
    if CUROBO_PATHS:
        on_the_way = (
            execute
            and not mock
            and after_swing.ON_THE_WAY
            and hasattr(ai, "execute_joint_trajectory")
            and hasattr(ai, "raw_joints")
        )
        after_swing = _CuroboFirst(ai, after_swing, defer=on_the_way)
    if before_detect is not None and before_detect(ai, scene, rb, execute):
        return True

    st = ai.get_state()
    q0 = np.asarray(st["position"], dtype=float)
    if float(st["gripper_pos"]) > 0.2:
        say("gripper is closed -- " + ("opening it first" if execute else "the real run opens it first"))
        if execute:
            ai.execute_command(OpenGripperCommand())  # self.arm's returns once the fingers have stopped
            t0 = time.time()
            while float(ai.get_state()["gripper_pos"]) > 0.2 and time.time() - t0 < 1.5:
                time.sleep(0.02)
            if float(ai.get_state()["gripper_pos"]) > 0.2:
                raise Refused("Gripper still closed after opening -- refusing to grasp.")

    global FRAME_ARM
    if KEEP_ARM_IN_FRAMES:
        FRAME_ARM = ai
    h_raw, orient, n, door_z, door_mid, hinge_seen = detect_handle(mock=mock)
    global LAST_DETECTION
    LAST_DETECTION = dict(handle=h_raw, normal=n, hinge=hinge_seen, door_z=door_z)
    advice = ""
    if PLACEMENT_NOTE is not None:
        advice = "\n" + PLACEMENT_NOTE(h_raw, n, q0)
        say(advice[1:])
    try:
        hinge, h, grasp, hinge_fields = FIND_HINGE(h_raw, orient, n, hinge_seen)
    except Refused as e:
        raise Refused(f"{e}{advice}") from e
    radius = float(np.linalg.norm(np.asarray(grasp.position)[:2] - hinge[:2]))
    say(f"hinge (detected) {np.round(hinge, 4)}  radius {radius * 100:.1f} cm")
    if HINGE_RADIUS_RANGE is not None and not HINGE_RADIUS_RANGE[0] <= radius <= HINGE_RADIUS_RANGE[1]:
        raise Refused(f"hinge radius {radius * 100:.1f} cm is implausible (door ~35 cm) -- refusing.{advice}")

    # --- plan everything before any motion: tilts x arm configurations x swings, then what follows the swing ---
    geom = dict(h_raw=h_raw, orient=orient, n=n, hinge=hinge, hinge_seen=hinge_seen, door_z=door_z)
    t0 = time.perf_counter()
    plan, why = plan_open(scene, rb, geom, q0, max_swing, min_swing, after_swing, mock=mock)
    say(f"planned in {time.perf_counter() - t0:.2f} s ({PLAN_WORKERS} process(es))")
    if plan is None:
        say(f"  (refused -- looking for a {dc.APPLIANCE} placement that works ...)")
        advice += _placement_advice(scene, rb, geom, q0, max_swing, min_swing, plain_after_swing)
        raise Refused(f"{why} -- refusing before any motion. Start joints {np.round(np.degrees(q0), 1)}.{advice}")
    lined_up = went_in = False
    if on_the_way:  # the arm goes to the line-up, and in, while what follows the swing is checked (ON_THE_WAY)

        def plan_again():
            q = np.asarray(ai.get_state()["position"], dtype=float)
            full = _CuroboFirst(ai, plain_after_swing)
            return q, plan_open(scene, rb, geom, q, max_swing, min_swing, full)

        q0, plan, went_in = _line_up_while_checking(ai, scene, rb, geom, q0, plan, plain_after_swing, plan_again)
        lined_up = True
    global LAST_PLAN
    LAST_PLAN = dict(q0=q0, plan=plan, geom=geom)
    deg, pitch, grasp, h = plan["swing"], plan["pitch"], plan["grasp"], plan["h"]
    g_p, g_q = np.asarray(grasp.position), np.asarray(grasp.orientation)
    say(
        f"chosen: tilt {pitch} deg nose-down, {plan.get('side', 0)} deg from the left, swing {deg} deg, "
        f"line-up {plan['standoff'] * 100:.0f} cm out, "
        f"{plan['margin']:.0f} deg from the J4/J6 guards; grasp {np.round(g_p, 4)}; line-up joints "
        f"{np.round(np.degrees(plan['q_pre']), 1)}{'; ' + plan['after'] if plan.get('after') else ''}"
    )
    for start, path, label in () if plan.get("curobo_ok") else _curobo_legs(plan):  # asked in plan_open already
        why = _check_curobo_path(ai, start, path, label)
        if why:
            raise Refused(f"{why} -- refusing before any motion.{advice}")

    if not execute:
        say(f"\nDRY RUN -- would grasp, then swing {deg} deg. Nothing commanded.")
        return True

    # --- grasp: cuRobo to the planned line-up JOINTS, then through the planned straight-in joints ---
    if CUROBO_PATHS and hasattr(ai, "go_to_joint_configs"):  # the line-up checked and run as planned, then in
        checked = hasattr(ai, "execute_joint_trajectory") and hasattr(ai, "raw_joints")
        if checked and not lined_up and not _to_line_up(ai, plan):
            raise Refused("Did not reach the line-up point -- ABORT before touching the handle, gripper untouched.")
        rest = [plan["leg"][-1]] if _direct() else curobo_knots(plan["leg"])
        knots = ([] if checked else [plan["q_pre"]]) + rest
        if went_in:  # run already, as move_joints would have, while what follows the swing was checked
            moved = True
        elif APPROACH_EXACT and checked:  # the checked straight-in joints, timed as the line they are, not re-planned
            ai.move_joints(list(plan["leg"]), cart_lengths=_approach_lengths(g_p, plan["pre_p"], plan["leg"]))
            moved = True
        elif checked and _direct():  # cuRobo's own way in, checked (the floor, in front of the door), run as planned
            moved = dc.checked_curobo_move(
                ai, plan["leg"][-1], "approach", in_front=plan.get("in_front"), end_tool_tol=APPROACH_END_TOL
            )
        else:
            moved = through_curobo_knots(ai, knots, "approach" if _direct() else "straight in")
        if not moved:
            why = getattr(ai, "last_error", "")
            raise Refused(f"cuRobo's line-up + straight-in stopped ({why}) -- ABORT, gripper untouched.")
        time.sleep(0.3)
        e = float(np.linalg.norm(np.asarray(ai.get_state()["ee_pos"][:3]) - g_p))
    elif not ai.go_to_joint_config(plan["q_pre"], "to line-up"):
        raise Refused("Did not reach the line-up point -- ABORT before touching the handle, gripper untouched.")
    elif hasattr(ai, "move_joints"):  # the checked joint path itself, timed as the straight line it is
        ai.move_joints(list(plan["leg"]), cart_lengths=_approach_lengths(g_p, plan["pre_p"], plan["leg"]))
        time.sleep(0.3)
        e = float(np.linalg.norm(np.asarray(ai.get_state()["ee_pos"][:3]) - g_p))
    else:
        _, e, _ = run_cartesian_trajectory(ai, [(list(g_p), list(g_q))])
    say(f"grasp: tracking {e * 100:.1f} cm")
    if e > GRASP_TRACK_ABORT:
        raise Refused(f"Tracking {e * 100:.1f} cm at the grasp -- ABORT, gripper untouched.")
    # closed-door geometry for the close task (door_z/door_mid written even when None, so stale ones can't linger)
    if DOOR_Z_FROM_HANDLE is not None:  # the camera sees only part of the door's height
        door_z = h[2] + np.asarray(DOOR_Z_FROM_HANDLE)
    save_door_geometry(
        closed_normal=n,
        closed_grasp_pos=g_p,
        closed_handle=h,
        door_z=door_z,
        door_mid=door_mid,
        **door_model(n, g_p, h),
    )
    if before_grasp is not None:
        before_grasp()
    if hasattr(ai, "gripper"):
        ai.gripper(1.0, force=GRASP_FORCE)  # looser hold (sheppy); returns once the fingers stop, or its time is up
    else:
        ai.execute_command(CloseGripperCommand())
        time.sleep(0.6)
    t0, last = time.time(), -1.0
    while time.time() - t0 < 3.5:  # until the fingers stop closing
        g = float(ai.get_state()["gripper_pos"])
        if abs(g - last) < 0.003:
            break
        last = g
        time.sleep(0.2)
    say(f"gripper after close: {g:.4f} (can't confirm a grasp on this rig -- watch it)")
    if g < 0.2:
        raise Refused("Gripper is OPEN -- nothing grasped. Refusing to swing.")
    if on_grasp is not None:
        on_grasp()

    # --- swing: the planned joints, unless the arm isn't where the plan put it -- then re-planned from where it is ---
    st = ai.get_state()
    ee = list(st["ee_pos"])
    off = float(np.degrees(np.max(np.abs(short_delta(plan["leg"][-1], st["position"])))))
    if off <= REPLAN_SWING_DEG:
        wps, arc = plan["wps"], plan["arc"]
    else:
        say(f"  the grasp joints are {off:.1f} deg off the plan's -- re-planning the swing from them")
        wps = _swing_waypoints(Pose(tuple(ee[:3]), tuple(ee[3:7])), hinge, deg)
        ok, _, msg, arc = _check_arc(scene, rb, wps, st["position"])
        ko = _swing_keep_out(st["position"], arc) if ok else None
        if ko is not None:
            ok, msg = False, f"the trajectory: {ko}"
        if not ok:
            raise Refused(f"swing re-check from the real grasp failed ({msg}) -- stopping, still holding the handle.")
        why = _check_curobo_path(ai, st["position"], arc, "the swing")
        if why:
            raise Refused(f"{why} -- stopping, still holding the handle.")
    after_swing.recheck(scene, rb, geom, {**plan, "wps": wps, "arc": arc}, advice)
    after_swing.during_swing(plan, arc[-1])
    save_door_geometry(**hinge_fields)
    if CUROBO_PATHS and not SWING_EXACT and hasattr(ai, "go_to_joint_configs"):  # checked joints as cuRobo targets
        say(f"swing {deg} deg: cuRobo through {len(curobo_knots(arc))} of the {len(arc)} checked waypoints' joints ...")
        moved = through_curobo(
            ai, arc, f"swing {deg} deg", rammp_arm.GO_TO_SPEED_SCALE * SWING_SPEED_SCALE, GRASPED_GAINS
        )
        time.sleep(0.3)
        err = float(np.linalg.norm(np.asarray(ai.get_state()["ee_pos"][:3]) - np.asarray(wps[-1][:3])))
        ok = moved and err <= SWING_DONE_TOL_M
    elif hasattr(ai, "move_joints"):  # the checked joints at every waypoint, as one smooth trajectory
        say(f"swing {deg} deg: sending the {len(arc)} checked waypoints' joints ...")
        ai.move_joints(
            list(arc),
            cart_lengths=[SWING_WAYPOINT_SPACING_M] * len(arc),
            speed_scale=SWING_SPEED_SCALE,
            impedance=grasped_impedance(),
        )
        time.sleep(0.3)
        err = float(np.linalg.norm(np.asarray(ai.get_state()["ee_pos"][:3]) - np.asarray(wps[-1][:3])))
        ok = err <= SWING_DONE_TOL_M
    else:
        sent = wps[SWING_SEND_EVERY - 1 :: SWING_SEND_EVERY]
        if sent[-1] is not wps[-1]:
            sent.append(wps[-1])
        say(f"swing {deg} deg: {len(wps)} waypoints checked, sending {len(sent)} ...")
        ok, err, _ = run_cartesian_trajectory(
            ai, [(w[:3], w[3:]) for w in sent], impedance=grasped_impedance(), speed_scale=SWING_SPEED_SCALE
        )
    path = np.array([p_[1:] for p_ in getattr(ai, "last_path", [])])
    final = ai.get_state()
    arc_deg = 0.0
    if len(path) > 1:
        a0, a1 = path[0, :2] - hinge[:2], path[-1, :2] - hinge[:2]
        arc_deg = abs(np.degrees(np.arctan2(a0[0] * a1[1] - a0[1] * a1[0], a0 @ a1)))
    if len(path) > 20 and arc_deg >= SWING_FIT_MIN_DEG:
        c, r, rms = fit_circle_xy(path[:, :2])
        cmd = np.array([w[:3] for w in wps])
        dev = np.max(np.linalg.norm(path[:, None, :2] - cmd[None, :, :2], axis=2).min(axis=1))
        say(
            f"  measured hand path: {len(path)} samples, max {dev * 100:.1f} cm off the commanded arc; circle fit "
            f"hinge {np.round(c, 4)} r {r * 100:.1f} cm (rms {rms * 1000:.1f} mm) vs detected hinge "
            f"{np.round(hinge[:2], 4)} r {np.linalg.norm(np.asarray(ee[:2]) - hinge[:2]) * 100:.1f} cm -- "
            f"off by {np.linalg.norm(c - hinge[:2]) * 100:.1f} cm"
        )
    say(
        f"SWING {'DONE' if ok else 'STOPPED SHORT'}: EE {np.round(final['ee_pos'][:3], 4)} "
        f"({err * 100:.1f} cm from the last waypoint)"
    )
    record_door_angle(final["ee_pos"])
    return bool(ok)
