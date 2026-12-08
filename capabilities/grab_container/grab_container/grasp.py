"""Grab the tupperware by its brim, on self.arm.

Ported from dhyi-svg/feeding-deployment@8f5a3352 (rammp_grasp_tupperware/grasp_tupperware.py and
park.py), which ran on the button press's RammpArm. The grasp geometry is the students'; the arm
calls moved:

    RammpArm(execute, acquire_control) / take_control()   -> self.arm (the orchestrator's token)
    arm.status() problems                                  -> self.arm.not_ready()
    set_gripper(): GripperSetpoint on /setpoint/gripper    -> self.arm.gripper()
    arm.curobo_move(p, R, name, log)                       -> self.arm.go_to_ee_pose(p, quat, name)
    dry run: curobo_move plans + gates                     -> self.arm.plan_to_pose()
    park: min-jerk joint trajectory via arm._send()        -> self.arm.move_joints()
    base_link                                              -> rammp_arm.FRAME (arm_mount)

The grasp point comes from the ring detector below, or (grasp_source "gpd", opt-in) from GPD first (gpd.detect:
Grasp Pose Detection on the wrist camera's depth, kept in the gripper's plane), the ring detector only when GPD
finds no coplanar grasp (GRASP_SOURCES). Both give the
brim's outer edge facing the approach; grasp_targets makes the pose from it the same way.

The ring detector's point is new too. The students took the nearest-depth slice of the brim's mask. On the
flatbot's OAK that is the brim's inner edge (depth on the thin black brim bleeds in from the
container wall), and it wanders 1-4 cm between frames. detect_ring fits a circle to the mask's
outline on the brim's plane instead: the outer edge facing the approach holds to ~2 mm, and the
radius must be the brim's (RING_RADIUS_M), which rejects partial and wrong masks.
"""

import time
from collections import Counter

import cv2
import numpy as np
from capability_engine.arm import HOLD_FIXED, PoseTarget
from scipy.spatial.transform import Rotation

from . import gpd, stream

GRAB_CLASS = "grabber"

# ============================================================
#  CALIBRATE / tune
# ============================================================
# ---- SIDE PINCH of the flat black brim: reach in horizontally, one finger above
#      the brim, one below. Tune these three while watching a dry/slow run. ----
GRASP_AROUND_DEG = -45.0  # clockwise from the nearest point on the brim, toward the arm's side of the chair
APPROACH_TILT_DEG = 80.0  # 0 = straight top-down pinch, 90 = pure horizontal side approach.
#   Was 75; 80 is the hand-placed grasp that held the brim on gen_1_5 (2026-12-02, 79.8).
FINGER_ROLL_DEG = 90.0  # roll the fingers about the approach axis. If they come out stacked
#   the WRONG way (side-by-side instead of top/bottom), set this to 90.
# Fine-nudge the grasp target off the detected point, BASE frame [dx, dy, dz] meters (z up): the wrist
# camera's calibration error. gen_1_5 (2026-12-02, #84) reads the brim ~2 cm high and ~1 cm far.
GRASP_OFFSET_BASE = np.array([-0.008, 0.0, -0.021])
# The tool point along the approach from the brim's outer edge (negative: short of it). On the
# flatbot 2026-10-28, -0.003 grasped cleanly and +0.003 went too deep; on 2026-10-29 -0.003
# still bumped the container's inside. gen_1_5 2026-12-02 (tilt 80, GRIP_OPEN 0.35): -0.005 held,
# a centimetre deeper than a hand-placed grasp that held too shallow.
GRASP_DEPTH_M = -0.005

STANDOFF_M = 0.10
# the planned route's pre-grasp is closer: 10 cm back along the near-horizontal approach the flange is
# ~48 cm out and cuRobo finds no IK for a container ~0.75 m out (gen_1_5 2026-12-02: 8 cm none, 6 cm 3/3)
PLANNED_STANDOFF_M = 0.06
RAISE_M = 0.06

N_FRAMES = 5
# the frames' outer edges agree to this. A still arm: ~2 mm; the chair shakes with a person in it (gen_1_5 2026-12-07:
# refused at 7 mm), so 12 mm
AGREE_M = 0.012
CONF = 0.5
DEPTH_MIN = 0.2
DEPTH_MAX = 2.0
MIN_PTS = 30
RING_RADIUS_M = 0.0843  # the brim's outer radius (measured: 8.40-8.46 cm)
RADIUS_TOL_M = 0.005  # a fit off by more is a partial or wrong mask (5 mm: the chair's shake, motion blur)
# the outline's rms distance from its circle (good views: 1.5-2 mm; 6 mm: the chair's shake, motion blur)
FIT_RMS_M = 0.006
FRAME_WAIT_S = 0.5  # a frame wait's slices: the action's checkpoint runs between them (Stop is not held up)
DETECT_TIMEOUT_S = 3.0  # N_FRAMES good frames within this, or grab refuses

# mock (mock: true) only: a stand-in for detect_ring's real wrist camera + YOLO model (neither is
# mock-aware of its own). grasp_targets/level's geometry then runs completely unchanged on this, same as
# it would on a real detection -- nothing here is read off a real sensor.
MOCK_EDGE_M = np.array([0.42, 0.0, 0.08])
MOCK_RING = {"radius": RING_RADIUS_M, "spread_m": 0.001, "fit_rms_m": 0.0015, "conf": 0.95, "rejected": "none"}

# gripper
GRIP_OPEN = 0.35  # part open. Fully open (0.0) the lower finger hangs ~6.8 cm below the tool, below the
#   counter with the brim 5.5 cm up (gen_1_5 2026-12-02); 0.35 clears it and still spans the brim
GRIP_CLOSE = 1.0  # CLOSE stalls on the ring at the force ceiling
GRIP_SPEED = 1.0
GRIP_FORCE = 0.5  # force = motor-current ceiling, not a force setpoint
GRIP_SETTLE_S = 2.0
BLEND_M = 0.02  # view -> pre-grasp -> grasp is one motion (go_to_ee_poses): the pre-grasp corner cut
APPROACH_SPEED_SCALE = 0.6  # that approach's speed_scale; the free-space moves run at arm.go_to_speed_scale
# ---- grab's routes from the view into the grasp:
#   planned: cuRobo, view -> pre-grasp -> grasp blended (go_to_ee_poses), the last leg HOLD_FIXED, then a
#            planned raise. Needs a world without the counter: with it, cuRobo refuses the grasp (the
#            open fingers are inside its padding).
#   streamed: one streamed move (stream.stream_move) from the view along view -> pre-grasp -> grasp with
#            the pre-grasp corner rounded by a fillet of `approach_radius_m` (shrunk to fit), the last
#            APPROACH_STRAIGHT_M at least straight in; then a streamed raise. Nothing near the counter
#            is planned, so it works with the counter in the world too.
#   hybrid: cuRobo plans view -> pre-grasp as a joint goal (HYBRID_STANDOFF_M back along the approach; the joints are
#            the IK solution nearest the view's, nearest_pre, so the wrist does not swing round), then a streamed
#            straight push pre-grasp -> grasp (no turn; the force stop watches the one leg that can touch what cuRobo's
#            world lacks: the container, the counter, a fork holder), close, and a streamed raise straight up.
ROUTES = ("streamed", "planned", "hybrid")
HYBRID_STANDOFF_M = 0.08  # the hybrid route's streamed push (planned 0.06, streamed 0.10)
# shorter pushes when the arm cannot fold to the 8 cm pre-grasp (a container near the arm: J4 past its limit)
HYBRID_STANDOFFS_M = (HYBRID_STANDOFF_M, 0.06, 0.04)
# the hybrid route's raise: straight up on the ee_twist stream, the tool's orientation as it gripped (the bowl stays
# as it sat), clear of a fork holder (~13 cm) beside it. cuRobo's planned raise swung 4.7 cm sideways and turned 10 deg
# to level the gripper (gen_1_5 2026-12-07 19:51 bag), into the fork holder. Its force stop: the held bowl's weight and
# the chair's shake read 11-13 N on earlier streamed raises, so the raise alone stops at HYBRID_RAISE_STOP_FORCE_N.
HYBRID_RAISE_M = 0.15
HYBRID_RAISE_STOP_FORCE_N = 20.0
# What the grab grips (grab's `target`): "brim", the tupperware's brim, the fingers above and below it; "can", a soda
# can's side on the hybrid route: the fingers rolled 90 deg to close side to side, no wrist detection (the grasp point
# from the can's tracked box, the scene camera's), the gripper fully open (a 66 mm can; GRIP_OPEN's 0.35 is ~55 mm)
# and closed slowly at the least force, no further than CAN_GRIP_CLOSE (0.4 force crushed a can, gen_1_5 2026-12-07).
TARGETS = ("brim", "can")
CAN_FINGER_ROLL_DEG = FINGER_ROLL_DEG - 90.0
CAN_GRIP_OPEN = 0.0
CAN_GRIP_FORCE = 0.0  # the force ceiling, 0..1 (the 2F-85's 20..235 N if linear)
CAN_GRIP_CLOSE = 0.30  # the fingers close no further (0 open .. 1 closed; ~60 mm if linear over its 85 mm)
CAN_GRIP_SPEED = 0.2  # a fraction of the closing speed: the pads meet the can gently
# the grasp point off the can's tracked centre: CAN_DEPTH_M along the approach (odom3d's box is of the side the scene
# camera sees: its centre is near the can's front) and CAN_LATERAL_M across it (+ = left, seen along the approach)
CAN_DEPTH_M = 0.061
CAN_LATERAL_M = -0.021
# Where the brim's edge comes from: "gpd" (GPD in the gripper's plane, the ring detector when it finds no grasp) or
# "ring" (the YOLO ring detector only)
GRASP_SOURCES = ("ring", "gpd")  # the first is the default: GPD is opt-in until attended runs confirm it
APPROACH_RADIUS_M = 0.10  # the fillet: large, so the default is as near one arc as the lines allow
APPROACH_STRAIGHT_M = 0.04  # the approach's last straight stretch, square to the brim
STREAM_APPROACH_SPEED_MPS = 0.02  # average; a min-jerk move peaks at 1.875x
STREAM_RAISE_SPEED_MPS = 0.015
STREAM_SPEED_SCALE = 1.0  # scales both streamed speeds above and stream.ROT_SPEED_RADPS

# Custom scan pose, captured from /joint_states (already in RADIANS — no np.radians()).
# Camera looks at the box; joints are mid-range (joint 4 off its limit). To change it:
# hand-guide the arm, then `ros2 topic echo /joint_states --once` and paste joint_1..7.
SCAN_JOINTS = np.array(
    [
        -0.06594519491254225,  # joint_1
        -0.3247426675309537,  # joint_2
        3.124004871434801,  # joint_3
        -2.309249351760864,  # joint_4
        -0.02458630318361177,  # joint_5
        -0.39356993537518026,  # joint_6
        1.582662973138126,  # joint_7
    ]
)


class Abort(Exception):
    """A check failed: nothing more is sent and the arm holds where it is."""


def fit_circle(xy):
    """Least-squares circle through 2D points: (centre, radius, rms distance from it)."""
    A = np.column_stack([2 * xy, np.ones(len(xy))])
    (a, b, k), *_ = np.linalg.lstsq(A, (xy**2).sum(axis=1), rcond=None)
    r = np.sqrt(k + a * a + b * b)
    return np.array([a, b]), r, float(np.sqrt(np.mean((np.linalg.norm(xy - [a, b], axis=1) - r) ** 2)))


def ring_in_frame(m, dm, K, R, t):
    """The brim from one frame's ring mask `m` and depth `dm` (metres), the camera's intrinsics K and
    pose (R, t) in the base frame: (centre xy, outer radius, height, fit rms), or a reason string."""
    fx, fy, cx, cy = K
    ys, xs = np.nonzero(m)
    z = dm[ys, xs]
    ok = (z > DEPTH_MIN) & (z < DEPTH_MAX)
    if ok.sum() < MIN_PTS:
        return f"{int(ok.sum())} ring pixels with depth"
    xs, ys, z = xs[ok], ys[ok], z[ok]
    P = np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z], axis=1)
    h = float(np.median((P @ R.T + t)[:, 2]))  # the brim is flat: one height, robust to its noisy depth
    # The convex hull is the outer edge: the mask's ring is often broken, and its contour then runs
    # round the inner edge too.
    contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    uv = cv2.convexHull(np.vstack(contours))[:, 0, :].astype(float)
    rays = np.stack([(uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fy, np.ones(len(uv))], axis=1) @ R.T
    if np.any(rays[:, 2] >= 0):
        return "outline above the horizon"
    c, r, rms = fit_circle((t + ((h - t[2]) / rays[:, 2])[:, None] * rays)[:, :2])
    if rms > FIT_RMS_M:
        return f"outline {rms * 1000:.0f} mm off a circle"
    if abs(r - RING_RADIUS_M) > RADIUS_TOL_M:
        return f"radius {r * 100:.1f} cm, not {RING_RADIUS_M * 100:.1f}"
    return c, r, h, rms


def detect_ring(camera, model, yaw_deg, checkpoint=lambda: None):
    """The brim's outer edge facing the approach at `yaw_deg` (base frame), agreed by N_FRAMES new frames, and the
    numbers behind it. Abort when the ring is not seen, fits badly, or the frames disagree. `checkpoint()` (the
    action's ctx.checkpoint) runs between frames, and the frame wait is cut into FRAME_WAIT_S slices."""
    a = grasp_orientation(yaw_deg)[:2, 2]
    a /= np.linalg.norm(a)  # the approach, horizontal
    rings, confs, rejected = [], [], Counter()
    after = None
    deadline = time.monotonic() + DETECT_TIMEOUT_S
    while len(rings) < N_FRAMES and time.monotonic() < deadline:
        checkpoint()
        frame = camera.frame(min(FRAME_WAIT_S, deadline - time.monotonic()), after)
        if frame is None:
            continue
        bgr, dm = frame
        after = camera.stamp
        r = model.predict(bgr, conf=CONF, retina_masks=True, verbose=False)[0]
        classes = [] if r.masks is None else r.boxes.cls.tolist()
        idx = [i for i, c in enumerate(classes) if r.names[int(c)] == GRAB_CLASS]
        if not idx:
            rejected["no ring detected"] += 1
            continue
        best = max(idx, key=lambda i: float(r.boxes.conf[i]))
        m = r.masks.data[best].cpu().numpy() > 0.5  # retina_masks: the image's size, as is the depth
        ring = ring_in_frame(m, dm, camera.intrinsics(), *camera.pose_in_base(camera.stamp))
        if isinstance(ring, str):
            rejected[ring] += 1
            continue
        rings.append(ring)
        confs.append(float(r.boxes.conf[best]))
    why = "; ".join(f"{k} x{n}" for k, n in rejected.items()) or "none"
    if len(rings) < N_FRAMES:
        raise Abort(f"ring not seen stably ({len(rings)}/{N_FRAMES} good frames; rejected: {why})")
    edges = np.array([[*(c - r * a), h] for c, r, h, _ in rings])
    edge = np.median(edges, axis=0)
    spread = float(np.max(np.linalg.norm(edges - edge, axis=1)))
    if spread > AGREE_M:
        raise Abort(f"frames disagree by {spread * 1000:.0f} mm (> {AGREE_M * 1000:.0f}) -- not grasping")
    return edge, {
        "radius": float(np.median([r for _, r, *_ in rings])),
        "spread_m": spread,
        "fit_rms_m": max(rms for *_, rms in rings),
        "conf": min(confs),
        "rejected": why,
    }


def locate_edge(
    camera,
    model,
    yaw_deg,
    container,
    view,
    source,
    log,
    get_model=None,
    gpd_threads=gpd.THREADS,
    checkpoint=lambda: None,
):
    """The brim's outer edge facing the approach (base frame) and the evidence: (edge, source used, gpd evidence,
    ring evidence). `source` "gpd": GPD in the gripper's plane (through the tool at `view`), the ring detector when
    it finds none; "ring": the ring detector only. `model` (or `get_model()`, called only if the ring detector
    runs): the YOLO detector. `checkpoint()` (the action's ctx.checkpoint) is polled while GPD runs. Abort when
    neither finds the edge."""
    gpd_ev = None
    if source == "gpd":
        if container is None:
            gpd_ev = {"failed": "no coarse container point"}
        else:
            try:
                edge, gpd_ev = gpd.detect(camera, container, view, yaw_deg, gpd_threads, checkpoint)
                log(
                    f"gpd: {gpd_ev['coplanar']} coplanar of {gpd_ev['selected']} grasps ({gpd_ev['candidates']} "
                    f"candidates, {gpd_ev['points']} points), {gpd_ev['off_plane_m'] * 100:.1f} cm off the plane, "
                    f"{gpd_ev['width_m'] * 100:.1f} cm between the fingers, {gpd_ev['time_s']:.1f} s"
                )
                return edge, "gpd", gpd_ev, None
            except gpd.GpdFailed as e:
                gpd_ev = {"failed": str(e)}
            except (OSError, ValueError, IndexError) as e:  # GPD could not run, or a degenerate cloud: fall back.
                # Not `except Exception`: the action's Cancelled (from checkpoint()) must propagate.
                gpd_ev = {"failed": f"{type(e).__name__}: {e}"}
        log(f"gpd: {gpd_ev['failed']} -- the ring detector instead")
    checkpoint()  # a Stop during GPD's last poll is honoured before the ring detector starts
    if model is None and get_model is not None:
        model = get_model()
    try:
        edge, ring = detect_ring(camera, model, yaw_deg, checkpoint)
    except Abort as e:
        raise Abort(f"{e}{'; gpd: ' + gpd_ev['failed'] if gpd_ev else ''}") from e
    log(
        f"ring: radius {ring['radius'] * 100:.2f} cm, {N_FRAMES} frames agree to {ring['spread_m'] * 1000:.1f} mm, "
        f"fit rms <= {ring['fit_rms_m'] * 1000:.1f} mm, conf >= {ring['conf']:.2f} (rejected: {ring['rejected']})"
    )
    return edge, "ring", gpd_ev, ring


def approach_yaw(c, around_deg=None):
    """The approach's yaw (deg, base frame) for a container at `c`: GRASP_AROUND_DEG round the brim
    from the point nearest the base."""
    return float(np.degrees(np.arctan2(c[1], c[0]))) + (GRASP_AROUND_DEG if around_deg is None else around_deg)


def grasp_orientation(yaw_deg, roll_deg=FINGER_ROLL_DEG):
    """Build the grasp rotation for a SIDE pinch of the flat brim, reaching along `yaw_deg`.
    Tool axes: z = approach (into object), y = finger separation, x = the third.
    yaw/tilt aim the approach; roll spins the fingers about it (CAN_FINGER_ROLL_DEG for a can)."""
    yaw, tilt, roll = np.radians([yaw_deg, APPROACH_TILT_DEG, roll_deg])
    a = np.array(
        [np.sin(tilt) * np.cos(yaw), np.sin(tilt) * np.sin(yaw), -np.cos(tilt)]
    )  # approach: tilt=0 -> straight down, 90 -> horizontal
    a /= np.linalg.norm(a)
    up = np.array([0.0, 0.0, 1.0])
    s0 = up - np.dot(up, a) * a  # "as vertical as possible" finger-separation axis
    if np.linalg.norm(s0) < 1e-6:  # approach was vertical; pick any perpendicular
        s0 = np.array([1.0, 0.0, 0.0])
    s0 /= np.linalg.norm(s0)
    s = np.cos(roll) * s0 + np.sin(roll) * np.cross(a, s0)  # roll fingers about the approach axis
    s /= np.linalg.norm(s)
    t = np.cross(s, a)
    return np.column_stack([t, s, a])  # columns = world dirs of tool x, y(sep), z(approach)


def can_targets(centre, yaw_deg):
    """(pre-grasp, grasp, raise) tool positions and the grasp rotation for a can at its tracked `centre`: the fingers
    rolled to CAN_FINGER_ROLL_DEG, the grasp point CAN_DEPTH_M along the approach and CAN_LATERAL_M to its left."""
    R = grasp_orientation(yaw_deg, CAN_FINGER_ROLL_DEG)
    a_h = np.array([R[0, 2], R[1, 2], 0.0]) / np.linalg.norm(R[:2, 2])
    left = np.array([-a_h[1], a_h[0], 0.0])  # the approach turned 90 deg counter-clockwise, seen from above
    p = np.asarray(centre, dtype=float) + CAN_DEPTH_M * R[:, 2] + CAN_LATERAL_M * left
    return p - STANDOFF_M * R[:, 2], p, p + np.array([0.0, 0.0, RAISE_M]), R


def grasp_targets(p_detected, yaw_deg):
    """(pre-grasp, grasp, raise) tool positions and the grasp rotation, from the detected
    outer edge of the brim (detect_ring) in the base frame."""
    p_base = np.asarray(p_detected, dtype=float) + GRASP_OFFSET_BASE
    R = grasp_orientation(yaw_deg)
    approach = R @ np.array([0, 0, 1.0])
    p_base = p_base + GRASP_DEPTH_M * approach
    pre = p_base - STANDOFF_M * approach
    return pre, p_base, p_base + np.array([0, 0, RAISE_M]), R


def view_joints(arm, view_pos, view_quat, c, yaw_deg, start, log):
    """The view pose's joints on the grasp's IK branch, or None: cuRobo's IK for the grasp at the
    scene's container point `c` (planned from `start`), then a plan from there back to the view; its
    last point. The approach (streamed: the driver's local IK from wherever the view left the arm)
    then starts on the branch it ends on, and the wrist need not swing through q6 = 0 on the way
    (gen_1_5 2026-12-02: a view on another branch tripped the force stop mid-turn, twice). `c` is a
    few cm off the brim edge the wrist camera finds later; near enough to pick the branch."""
    _, p_grasp, _, R = grasp_targets(c, yaw_deg)
    to_grasp = arm.plan_to_pose(p_grasp, Rotation.from_matrix(R).as_quat(), start)
    if not to_grasp.success or not len(to_grasp.q):  # no samples: the mock arm's plans
        log(f"view joints: no grasp IK from the scene point ({to_grasp.message}) -- the view by pose")
        return None
    back = arm.plan_to_pose(view_pos, view_quat, to_grasp.q[-1])
    if not back.success or not len(back.q):
        log(f"view joints: no plan grasp -> view ({back.message}) -- the view by pose")
        return None
    q = back.q[-1]
    deg = [np.round(np.degrees(x)).astype(int).tolist() for x in (q, to_grasp.q[-1])]
    log(f"view joints from the grasp's branch (deg): {deg[0]} at the view, {deg[1]} at the grasp")
    return [float(x) for x in q]


def level(R):
    """`R` turned about a horizontal axis until its approach (tool z) is horizontal: the raise
    ends with the gripper level with the world (the held container turns with it)."""
    a = R[:, 2]
    k = np.cross(a, [a[0], a[1], 0.0])
    if np.linalg.norm(k) < 1e-9:  # already level
        return R
    angle = np.arcsin(abs(a[2]))
    return Rotation.from_rotvec(k / np.linalg.norm(k) * angle).as_matrix() @ R


def grab(
    arm,
    camera,
    model,
    execute,
    log,
    progress,
    view,
    route="streamed",
    radius=APPROACH_RADIUS_M,
    yaw_deg=0.0,
    mock=False,
    mock_outcome=None,
    pace=lambda: None,
    held=lambda: None,
    check_route=None,
    container=None,
    grasp_source=GRASP_SOURCES[0],
    get_model=None,
    gpd_threads=gpd.THREADS,
    checkpoint=lambda: None,
    target=TARGETS[0],
    **motion,
):
    """Detect the ring from the view (the arm at tool position `view`), open to GRIP_OPEN, go into the
    grasp by `route` (ROUTES), close, and raise RAISE_M. planned: cuRobo blends view -> pre-grasp ->
    grasp (the last leg HOLD_FIXED) and plans the raise, the gripper turned level. streamed: one
    streamed move from the view through the pre-grasp corner (a fillet of `radius`) into the grasp,
    and a streamed raise straight up. Dry run (`execute` False): detect and plan (planned) or lay out
    (streamed) the moves, nothing moves. `motion`: the planned moves' keyword arguments (control_mode,
    gains); the streams use ee_twist. Returns the result payload.

    The brim's edge: locate_edge by `grasp_source` (GRASP_SOURCES), GPD round the coarse `container` point in the
    gripper's plane through `view`, or the ring detector (`model`, or `get_model()` only when it runs).

    mock (mock: true, mock_outcome: one MOCK_OUTCOME_CYCLE entry from node.py, or None): the SAME checks
    run, in the SAME order, as a real call -- `arm`'s own calls stay unconditional (ArmInterface is itself
    mock-aware), only detect_ring's real camera + model read is swapped for MOCK_EDGE_M/MOCK_RING at
    exactly the point the real one would be read, and the streamed moves are skipped (the mock arm does
    not move under a stream, so its /ee_state never reaches the path's end). mock_outcome's check sits
    immediately beside each step's real one, raising Abort just as it would. `pace` (node.py's
    mock_phase_s wait): called after every step that doesn't fail; a no-op by default, so a real
    (non-mock) call need not pass one. `held` (node.py's world-state write): called once, right after the
    gripper closes on the brim -- before that step's own `pace()`, so a cancel right after the grip still
    leaves it written; a no-op by default, so a real (non-mock) call, or a dry run, need not pass one."""
    if route not in ROUTES:
        raise Abort(f"route {route!r}: not one of {ROUTES}")
    if target not in TARGETS or (target == "can" and route != "hybrid"):
        raise Abort(f"target {target!r} / route {route!r}: target is one of {TARGETS}; a can takes the hybrid route")
    if grasp_source not in GRASP_SOURCES:
        raise Abort(f"grasp_source {grasp_source!r}: not one of {GRASP_SOURCES}")
    why = arm.not_ready()
    if why is not None:
        raise Abort(why)
    progress("detect", 0.0)
    if mock_outcome is not None and mock_outcome.step == "detect":
        raise Abort(mock_outcome.message)
    if target == "can":  # no wrist detection: the can's tracked centre, as the node located it
        if container is None:
            raise Abort("can: no position for it")
        pre, p_grasp, p_raise, R = can_targets(container, yaw_deg)
        source, gpd_ev, ring = "scene", None, None
        log(
            f"can: grasp {CAN_DEPTH_M * 100:.1f} cm past and {CAN_LATERAL_M * 100:+.1f} cm left of its tracked centre "
            f"{np.round(np.asarray(container), 3)}, fingers rolled to {CAN_FINGER_ROLL_DEG:.0f} deg"
        )
    else:
        if mock:
            edge, source, gpd_ev, ring = MOCK_EDGE_M, "mock", None, MOCK_RING
        else:
            edge, source, gpd_ev, ring = locate_edge(
                camera, model, yaw_deg, container, view, grasp_source, log, get_model, gpd_threads, checkpoint
            )
        pre, p_grasp, p_raise, R = grasp_targets(edge, yaw_deg)
    quat = Rotation.from_matrix(R).as_quat()
    log(f"grab point base xyz {np.round(p_grasp, 3)}  approach {np.round(R[:, 2], 2)}  route {route}")
    result = {
        "executed": execute,
        "route": route,
        "grasp_point": p_grasp.tolist(),
        "approach": R[:, 2].tolist(),
        "target": target,
        "grasp_source": source,
        "gpd": gpd_ev,
        "ring": ring,
    }
    if route == "streamed":
        checked = None
        if check_route is not None:
            checked = check_route(pre, p_grasp, p_raise, R)
            result["checked_stream_min_abs_j6_deg"] = checked.wrist_deg
        return _grab_streamed(
            arm,
            execute,
            log,
            progress,
            result,
            view,
            pre,
            p_grasp,
            p_raise,
            quat,
            radius,
            mock,
            mock_outcome,
            pace,
            held,
            checked,
        )
    if route == "hybrid":
        return _grab_hybrid(
            arm, execute, log, progress, result, p_grasp, R, mock, mock_outcome, pace, held, motion, target
        )
    quat_raise = Rotation.from_matrix(level(R)).as_quat()
    pre = p_grasp - PLANNED_STANDOFF_M * R[:, 2]
    through = [
        PoseTarget(tuple(pre), tuple(quat), blend_radius=BLEND_M, speed_scale=APPROACH_SPEED_SCALE),
        PoseTarget(tuple(p_grasp), tuple(quat), hold=HOLD_FIXED, speed_scale=APPROACH_SPEED_SCALE),
    ]
    pace()

    if not execute:
        progress("approach", 30.0, "dry run: planning")
        plan = None  # each leg on its own, from where the last ends (the driver blends them on execute)
        for t in through:
            plan = arm.plan_to_pose(t.pos, t.quat, arm.raw_joints() if plan is None else plan.q[-1], t.hold)
            if not plan.success:
                raise Abort(f"approach: cuRobo found no path ({plan.message}) -- arm not commanded")
            log(f"approach leg     cuRobo {len(plan.t):3d} pts  {plan.t[-1]:.1f} s")
        progress("raise", 70.0, "dry run: planning")
        plan = arm.plan_to_pose(p_raise, quat_raise, plan.q[-1])  # from where the approach ends
        if not plan.success:
            raise Abort(f"raise: cuRobo found no path ({plan.message}) -- arm not commanded")
        log(f"raise            cuRobo {len(plan.t):3d} pts  {plan.t[-1]:.1f} s")
        log("DRY: planned only")
        return result

    progress("grasp", 10.0, "opening")
    arm.gripper(GRIP_OPEN, timeout_s=GRIP_SETTLE_S, force=GRIP_FORCE, speed=GRIP_SPEED)
    pace()
    progress("approach", 30.0, "view -> pre-grasp -> grasp, one motion")
    if mock_outcome is not None and mock_outcome.step == "approach":
        raise Abort(mock_outcome.message)
    if not arm.go_to_ee_poses(through, "approach", **motion):
        raise Abort(f"approach: {arm.last_error} -- HOLDING HERE")
    pace()
    progress("grasp", 70.0, "closing")
    arm.gripper(GRIP_CLOSE, timeout_s=GRIP_SETTLE_S, force=GRIP_FORCE, speed=GRIP_SPEED)
    held()
    pace()

    # One gentle raise, then HOLD. No re-detect check and no auto-reopen:
    # the wrist camera moves with the arm, so a re-detect after lifting isn't
    # reliable -- we just lift a little and keep the grip, confirm by eye.
    progress("raise", 85.0)
    result["raised"] = arm.go_to_ee_pose(p_raise, quat_raise, "raise", **motion)
    log("raised + holding" if result["raised"] else f"raise skipped ({arm.last_error}) -- holding in place")
    return result


def approach_path(view, pre, target, radius):
    return stream.FilletPath(view, pre, target, radius, APPROACH_STRAIGHT_M)


def _grab_streamed(
    arm,
    execute,
    log,
    progress,
    result,
    view,
    pre,
    p_grasp,
    p_raise,
    quat,
    radius,
    mock,
    mock_outcome,
    pace,
    held,
    checked,
):
    """grab's streamed route from the view: one move view -> (pre-grasp, rounded) -> grasp, close, and a
    straight raise, using the validated joints when checked. mock, mock_outcome, pace,
    held: grab's."""
    approach = approach_path(view, pre, p_grasp, radius)
    lift = stream.FilletPath(p_grasp, None, p_raise)
    result["approach_path"] = {"length_m": approach.length, "radius_m": approach.radius}
    if not execute:
        log(
            f"DRY: streamed approach {approach.length * 100:.1f} cm (fillet r {approach.radius * 100:.1f} cm), "
            f"raise {lift.length * 100:.1f} cm -- streamed moves are not planned"
        )
        return result
    pace()
    progress("grasp", 10.0, "opening")
    arm.gripper(GRIP_OPEN, timeout_s=GRIP_SETTLE_S, force=GRIP_FORCE, speed=GRIP_SPEED)
    pace()
    progress("approach", 30.0, "view -> grasp, one streamed arc", pausable=False)  # a stream runs to its end or stops
    if mock_outcome is not None and mock_outcome.step == "approach":
        raise Abort(mock_outcome.message)
    try:
        k = STREAM_SPEED_SCALE
        result["approach_stream"] = (
            {"mock": True}
            if mock
            else stream.stream_move(
                arm,
                approach,
                quat,
                k * STREAM_APPROACH_SPEED_MPS,
                "approach",
                log,
                k * stream.ROT_SPEED_RADPS,
                **({"checked": checked.approach} if checked is not None else {}),
            )
        )
    except stream.Abort as e:
        raise Abort(str(e)) from e
    pace()
    progress("grasp", 70.0, "closing")
    arm.gripper(GRIP_CLOSE, timeout_s=GRIP_SETTLE_S, force=GRIP_FORCE, speed=GRIP_SPEED)
    held()
    pace()
    progress("raise", 85.0, pausable=False)
    try:  # a stop on the raise (a heavy container trips the force stop) holds the grip where it is
        result["raise_stream"] = (
            {"mock": True}
            if mock
            else stream.stream_move(
                arm,
                lift,
                quat,
                STREAM_SPEED_SCALE * STREAM_RAISE_SPEED_MPS,
                "raise",
                log,
                **({"checked": checked.raise_plan} if checked is not None else {}),
            )
        )
        result["raised"] = True
        log("raised + holding")
    except stream.Abort as e:
        result["raised"] = False
        log(f"raise stopped ({e}) -- holding in place")
    return result


PRE_SEEDS = 24  # IK seeds round the arm's joints for nearest_pre
PRE_MAX_CHANGE_DEG = 100.0  # the most any joint may turn from the view to the pre-grasp (cuRobo's pose goal: 177)
# cuRobo's limits: the URDF's (J2 128.3, J4 147.3, J6 119.7 deg) less its joint_limit_margin_rad 0.100 (5.7 deg),
# less 0.1 deg. A goal inside that margin is refused (GOAL_IN_LIMIT_MARGIN, gen_1_5 2026-12-07 19:32: J4 at -145)
PRE_LIMIT_DEG = np.array([np.inf, 122.4, np.inf, 141.4, np.inf, 113.8, np.inf])
# the arm shape that grabs: the shoulder pitched back (J2 negative). Every pre-grasp that worked had J2 -93..-100;
# the one 99 deg from the view with J2 +46 (shoulder forward and down) drove the arm into the table (2026-12-07 20:07)
PRE_J2_MAX_DEG = -40.0
VIEW_J2_MAX_DEG = -15.0  # a view with the shoulder further forward than this is re-solved in the grabbing shape


def _wrap(dq):
    return (np.asarray(dq) + np.pi) % (2 * np.pi) - np.pi


def _ik(model, p, R, seed, lo, hi):
    """One least-squares IK solve on route_check.ToolModel from `seed` within [lo, hi], or None when it misses."""
    from scipy.optimize import least_squares

    seed = np.clip(np.asarray(seed, dtype=float), lo + 1e-6, hi - 1e-6)
    args = (np.asarray(p, dtype=float), R.inv(), seed)
    fit = least_squares(model._residual, seed, jac=model._jacobian, bounds=(lo, hi), max_nfev=60, args=args)
    err = model._residual(fit.x, *args)
    if np.linalg.norm(err[:3]) > 0.001 or np.linalg.norm(err[3:6]) > 0.15 * np.radians(0.5):
        return None
    return fit.x


def ik_near(model, p, quat, q_ref, seeds=PRE_SEEDS, rng=None, j2_max_deg=None, spread=0.6, free_j7=False):
    """(joints, largest change rad from `q_ref`) of the IK solution for (p, quat) nearest `q_ref`, inside
    PRE_LIMIT_DEG and with J2 at most `j2_max_deg`; None when none is found. Seeds: `q_ref`, then normal round it
    (`spread` rad), then uniform over the joints (a far start)."""
    rng = np.random.default_rng(0) if rng is None else rng
    hi = np.radians(PRE_LIMIT_DEG)
    lo = -hi
    if j2_max_deg is not None:
        hi = hi.copy()
        hi[1] = min(hi[1], np.radians(j2_max_deg))
    q_ref = np.asarray(q_ref, dtype=float)
    R = Rotation.from_quat(quat)
    best = None
    for k in range(seeds):
        if k == 0:
            seed = q_ref
        elif k < seeds * 2 // 3:
            seed = q_ref + rng.normal(0.0, spread, 7)
        else:
            seed = rng.uniform(np.where(np.isfinite(lo), lo, -np.pi), np.where(np.isfinite(hi), hi, np.pi))
        q = _ik(model, p, R, seed, lo, hi)
        if q is None:
            continue
        dq = np.abs(_wrap(q - q_ref))
        change = float(np.max(dq[:6] if free_j7 else dq))  # free_j7: J7's roll is not counted
        if best is None or change < best[1]:
            best = (q, change)
    if best is None:
        return None
    return [float(x) for x in q_ref + _wrap(best[0] - q_ref)], best[1]  # the short way round on the free joints


def nearest_pre(model, pre, quat, q_now, seeds=PRE_SEEDS, rng=None, free_j7=False):
    """(joints, largest change rad) of the pre-grasp IK solution nearest the arm's joints `q_now`, in the grabbing
    shape (J2 <= PRE_J2_MAX_DEG). Abort when none is within PRE_MAX_CHANGE_DEG. cuRobo's own pose goal took a solution
    177 deg away (J5; J7 146) at the view of gen_1_5 2026-12-07 plswork, and the wrist spun in place before the push."""
    found = ik_near(model, pre, quat, q_now, seeds, rng, j2_max_deg=PRE_J2_MAX_DEG, free_j7=free_j7)
    if found is None or found[1] > np.radians(PRE_MAX_CHANGE_DEG):
        got = "none solved" if found is None else f"the nearest {np.degrees(found[1]):.0f} deg away"
        raise Abort(
            f"approach: no pre-grasp within {PRE_MAX_CHANGE_DEG:.0f} deg of the view's joints ({got}) -- HOLDING HERE"
        )
    return found


def _grab_hybrid(
    arm, execute, log, progress, result, p_grasp, R, mock, mock_outcome, pace, held, motion, target="brim"
):
    """grab's hybrid route: cuRobo to the pre-grasp (a joint goal, nearest_pre at the longest of HYBRID_STANDOFFS_M
    that has one), a streamed straight push into the grasp, close, and a streamed raise HYBRID_RAISE_M straight up with
    the tool as it gripped. A refused plan or a stop on the push holds where the arm is; a stop on the raise holds the
    grip where it stopped."""
    quat = Rotation.from_matrix(R).as_quat()
    pre, q_pre, change = p_grasp - HYBRID_STANDOFF_M * R[:, 2], None, None
    if execute and not mock:
        # the pre-grasp's joints nearest the view's (a joint goal for cuRobo), at the longest push that has one
        from . import route_check  # route_check imports this module

        t0, model, why = time.monotonic(), route_check.ToolModel(arm.robot_description()), None
        for standoff in HYBRID_STANDOFFS_M:
            try:
                pre = p_grasp - standoff * R[:, 2]
                # a can's grasp is rolled 90 deg from the view (the view keeps the brim's roll, the camera upright
                # on the can): J7 turns that far on the way, and is not counted
                q_pre, change = nearest_pre(model, pre, quat, arm.raw_joints(), free_j7=target == "can")
                break
            except Abort as e:
                why = e
        if q_pre is None:
            if "none solved" in str(why):  # no IK at all at any push: the elbow cannot fold that far
                raise Abort(
                    f"approach: the container is too close to reach with the gripper this level (grab point "
                    f"{np.linalg.norm(np.asarray(p_grasp)[:2]):.2f} m from the arm; about 0.70 m is needed) -- move it "
                    "further out -- HOLDING HERE"
                )
            raise why
        log(
            f"pre-grasp {standoff * 100:.0f} cm back, joints (deg) {np.round(np.degrees(q_pre)).astype(int).tolist()}, "
            f"at most {np.degrees(change):.0f} deg from the view ({time.monotonic() - t0:.1f} s)"
        )
    push = stream.FilletPath(pre, None, p_grasp)
    result["approach_path"] = {"planned_to_pre_grasp": True, "push_m": push.length}
    if not execute:
        progress("approach", 30.0, "dry run: planning")
        plan = arm.plan_to_pose(pre, quat, arm.raw_joints())
        if not plan.success:
            raise Abort(f"approach: cuRobo found no path to the pre-grasp ({plan.message}) -- arm not commanded")
        log(
            f"DRY: view -> pre-grasp cuRobo {len(plan.t)} pts {plan.t[-1]:.1f} s; streamed push "
            f"{push.length * 100:.1f} cm, streamed raise {HYBRID_RAISE_M * 100:.0f} cm"
        )
        return result
    progress("grasp", 10.0, "opening")
    can = target == "can"
    arm.gripper(CAN_GRIP_OPEN if can else GRIP_OPEN, timeout_s=GRIP_SETTLE_S, force=GRIP_FORCE, speed=GRIP_SPEED)
    pace()
    progress("approach", 25.0, "view -> pre-grasp, planned")
    if mock_outcome is not None and mock_outcome.step == "approach":
        raise Abort(mock_outcome.message)
    if q_pre is None:  # mock
        ok = arm.go_to_ee_pose(pre, quat, "approach: view -> pre-grasp", **motion)
    else:
        # a joint goal: a pose goal let cuRobo take another IK solution, and the wrist spun ~180 deg (J5, J7) right
        # before the push (gen_1_5 2026-12-07 plswork)
        ok = arm.go_to_joint_config(q_pre, "approach: view -> pre-grasp", **motion)
    if not ok:
        raise Abort(f"approach: {arm.last_error} -- HOLDING HERE")
    pace()
    progress("approach", 45.0, f"pre-grasp -> grasp, a {push.length * 100:.0f} cm streamed push", pausable=False)
    try:
        result["approach_stream"] = (
            {"mock": True}
            if mock
            else stream.stream_move(arm, push, quat, STREAM_SPEED_SCALE * STREAM_APPROACH_SPEED_MPS, "push", log)
        )
    except stream.Abort as e:
        raise Abort(str(e)) from e
    pace()
    progress("grasp", 70.0, "closing")
    f_before = None
    if can:
        f_before = None if mock else np.asarray(arm.ee_state().force, dtype=float)
        arm.gripper(CAN_GRIP_CLOSE, timeout_s=GRIP_SETTLE_S + 2.0, force=CAN_GRIP_FORCE, speed=CAN_GRIP_SPEED)
        if not mock:
            g = float(arm.gripper_state().position)
            result["gripper_closed_at"] = g
            if g >= CAN_GRIP_CLOSE - 0.01:
                log(
                    f"can: the fingers reached their limit {CAN_GRIP_CLOSE:.2f}: no can between them, or a narrower "
                    "one -- check by eye"
                )
            else:
                log(
                    f"can: the fingers stopped on it at {g:.3f} "
                    f"(limit {CAN_GRIP_CLOSE:.2f}, force {CAN_GRIP_FORCE:.2f})"
                )
    else:
        arm.gripper(GRIP_CLOSE, timeout_s=GRIP_SETTLE_S, force=GRIP_FORCE, speed=GRIP_SPEED)
    held()
    pace()
    progress("raise", 85.0, f"{HYBRID_RAISE_M * 100:.0f} cm straight up, streamed", pausable=False)
    lift = stream.FilletPath(p_grasp, None, p_grasp + np.array([0.0, 0.0, HYBRID_RAISE_M]))
    stop_force = stream.STOP_FORCE_N
    try:
        stream.STOP_FORCE_N = HYBRID_RAISE_STOP_FORCE_N  # the raise only (stream_move reads it per move)
        result["raise_stream"] = (
            {"mock": True}
            if mock
            else stream.stream_move(arm, lift, quat, STREAM_SPEED_SCALE * STREAM_RAISE_SPEED_MPS, "raise", log)
        )
        result["raised"] = True
        log("raised + holding")
        if f_before is not None:  # the can's weight on the tool after the lift (the driver's force estimate: rough)
            df = np.asarray(arm.ee_state().force, dtype=float) - f_before
            result["can_force_change_n"] = df.tolist()
            log(
                f"can: force change after the lift [{df[0]:+.1f} {df[1]:+.1f} {df[2]:+.1f}] N "
                "(a full can ~3.7 N down); "
                f"fingers {float(arm.gripper_state().position):.3f}"
            )
    except stream.Abort as e:
        result["raised"] = False
        log(f"raise stopped ({e}) -- holding in place")
    finally:
        stream.STOP_FORCE_N = stop_force
    return result


def park(arm, execute, log):
    """The scan pose by a DIRECT joint move (no cuRobo): works even when cuRobo refuses the start
    state (INVALID_START_STATE). NOT collision-checked: keep the area clear and watch it."""
    q0 = arm.raw_joints()
    log(f"from {np.round(np.degrees(q0), 1)} deg")
    log(f"to   {np.round(np.degrees(SCAN_JOINTS), 1)} deg (scan pose)")
    if not execute:
        log("DRY: not moving")
        return {"executed": False}
    if not arm.move_joints([SCAN_JOINTS]):
        raise Abort(f"park: {arm.last_error} -- HOLDING HERE")
    log("parked at scan pose")
    return {"executed": True}
