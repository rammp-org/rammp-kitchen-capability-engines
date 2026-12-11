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

import math
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait

import cv2
import numpy as np
import rammp_arm
from capability_engine.arm import HOLD_FIXED, PoseTarget, Refused
from capability_engine.arm_messages import GripperTarget
from scipy.spatial.transform import Rotation

from . import floor, gpd, stream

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
GRIP_MOVE_S = 1.5  # at most this long after the arm sets off, hybrid's fingers are at GRIP_OPEN from wherever they were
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
# its average speed: STREAM_MAX_MPS, 3 s for the 15 cm. A min-jerk move peaks
# at 1.875x (9.4 cm/s); its peak acceleration (0.10 m/s^2) adds ~0.02 N on a held bowl, against the force stop above
# (gen_1_5 2026-12-08 17:11: the raise read 14.7 N at 1.5 cm/s)
HYBRID_RAISE_SPEED_MPS = 0.05
# Where the brim's edge comes from: "gpd" (GPD in the gripper's plane, the ring detector when it finds no grasp) or
# "ring" (the YOLO ring detector only)
GRASP_SOURCES = ("ring", "gpd")  # the first is the default: GPD is opt-in until attended runs confirm it
APPROACH_RADIUS_M = 0.10  # the fillet: large, so the default is as near one arc as the lines allow
APPROACH_STRAIGHT_M = 0.04  # the approach's last straight stretch, square to the brim
STREAM_APPROACH_SPEED_MPS = 0.03  # average; a min-jerk move peaks at 1.875x
STREAM_RAISE_SPEED_MPS = 0.015
STREAM_SPEED_SCALE = 1.0  # scales both streamed speeds above and stream.ROT_SPEED_RADPS
# the fastest any streamed move may go on average, scaled: the approach at stream_speed_scale's limit 2.5 (3x, 6 cm/s,
# tripped the tracking stop on gen_1_5)
STREAM_MAX_MPS = 0.05


def check_stream_speed_scale(scale):
    """ValueError unless stream_speed_scale `scale` is in (0, the largest scale, to 0.01 rounded down, that keeps every
    streamed move's average speed at most STREAM_MAX_MPS]: 1.0, with the hybrid raise the fastest."""
    name, fastest = max(
        [
            ("the streamed approach", STREAM_APPROACH_SPEED_MPS),
            ("the streamed raise", STREAM_RAISE_SPEED_MPS),
            ("the hybrid raise", HYBRID_RAISE_SPEED_MPS),
        ],
        key=lambda item: item[1],
    )
    top = math.floor(STREAM_MAX_MPS / fastest * 100 + 1e-9) / 100
    if not 0 < scale <= top:
        raise ValueError(
            f"stream_speed_scale {scale}: must be in (0, {top:.2f}]: at {top:.2f} {name} streams at "
            f"{top * fastest * 100:.2f} cm/s on average, and over {STREAM_MAX_MPS * 100:.0f} cm/s (the approach at 3x, "
            "6 cm/s, tripped the tracking stop on gen_1_5) is refused"
        )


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
        # the brim's circle (median of the frames): any other point on it for the hybrid route's alternatives
        "centre": np.median([c for c, *_ in rings], axis=0).tolist(),
        "height": float(np.median([h for _, _, h, _ in rings])),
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


def grasp_orientation(yaw_deg):
    """Build the grasp rotation for a SIDE pinch of the flat brim, reaching along `yaw_deg`.
    Tool axes: z = approach (into object), y = finger separation, x = the third.
    yaw/tilt aim the approach; roll spins the fingers about it."""
    yaw, tilt, roll = np.radians([yaw_deg, APPROACH_TILT_DEG, FINGER_ROLL_DEG])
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
    free_yaws=None,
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
    `free_yaws`: the approach yaws the table's free space leaves (None: not asked); hybrid's other brim points are
    only those within half AROUND_STEP_DEG of one.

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
    if grasp_source not in GRASP_SOURCES:
        raise Abort(f"grasp_source {grasp_source!r}: not one of {GRASP_SOURCES}")
    why = arm.not_ready()
    if why is not None:
        raise Abort(why)
    progress("detect", 0.0)
    if mock_outcome is not None and mock_outcome.step == "detect":
        raise Abort(mock_outcome.message)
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
        points = None if not ring or "centre" not in ring else brim_points(ring, yaw_deg, edge, view)
        if points is not None and free_yaws is not None:
            near = []  # each other point's angle to the nearest free one
            for _, yaw, _ in points[1:]:
                near.append(min((abs((f - yaw + 180) % 360 - 180) for f in free_yaws), default=180.0))
            points = points[:1] + [pt for pt, off in zip(points[1:], near, strict=True) if off <= AROUND_STEP_DEG / 2]
        return _grab_hybrid(
            arm, execute, log, progress, result, p_grasp, R, mock, mock_outcome, pace, held, motion, points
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


PRE_SEEDS = 64  # IK seeds round the arm's joints for nearest_pre (solved in one batch, _ik_many: ~0.14 s on the Orin)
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


IK_ITERATIONS = 100  # the most Levenberg-Marquardt steps per batch
IK_POSITION_TOL_M = 0.001  # a solution puts the tool within this of the goal ...
IK_ROTATION_TOL_RAD = np.radians(0.5)  # ... and turned within this of it
_ROT_WEIGHT = 0.15  # rotation error's weight against position (m per rad), as route_check.ToolModel._residual
_SEED_WEIGHT = 0.001  # the pull toward each seed, as route_check.ToolModel._residual


def _ik_many(model, p, R, seeds, lo, hi, iterations=None):
    """IK on route_check.ToolModel from every row of `seeds` (n, 7) at once within [lo, hi]: the joints (n, 7) and
    whether each row reached (p, R), one for all or one per row, within IK_POSITION_TOL_M / IK_ROTATION_TOL_RAD. Each
    row minimises route_check.ToolModel._residual (position, weighted rotation, a small pull to its seed) by
    Levenberg-Marquardt steps clipped to the bounds; all rows step together, so the cost is one numpy pass per step, not
    per seed, and a row that is done leaves the batch."""
    q_all = np.clip(np.asarray(seeds, dtype=float), lo + 1e-6, hi - 1e-6)
    n = len(q_all)
    p_all = np.broadcast_to(np.asarray(p, dtype=float), (n, 3))
    inv_all = np.broadcast_to(R.inv().as_matrix(), (n, 3, 3))
    r_all = np.empty((n, 13))
    eye = np.eye(7)

    def evaluate(q, rows):
        position, rotation, linear, angular = model.fk_many(q)
        r = np.concatenate(
            (
                position - p_all[rows],
                _ROT_WEIGHT * Rotation.from_matrix(rotation @ inv_all[rows]).as_rotvec(),
                _SEED_WEIGHT * (q - anchor[rows]),
            ),
            axis=1,
        )
        J = np.concatenate(
            (linear, _ROT_WEIGHT * angular, np.broadcast_to(_SEED_WEIGHT * eye, (len(q), 7, 7))),
            axis=1,
        )
        return r, J

    anchor, rows, q = q_all.copy(), np.arange(n), q_all.copy()
    r, J = evaluate(q, rows)
    cost = np.einsum("ij,ij->i", r, r)
    damping = np.full(n, 1e-2)
    done = np.zeros(n, dtype=bool)
    for _ in range(IK_ITERATIONS if iterations is None else iterations):
        JT = J.transpose(0, 2, 1)
        JTJ = JT @ J
        g = (JT @ r[:, :, None])[:, :, 0]
        # a joint on its bound whose descent direction points out of the bounds stays there this step
        free = ~(((q <= lo + 1e-9) & (g > 0)) | ((q >= hi - 1e-9) & (g < 0)))
        both = free[:, :, None] & free[:, None, :]
        A = np.where(both, JTJ + damping[:, None, None] * (JTJ * eye + 1e-9 * eye), eye)
        step = -np.linalg.solve(A, np.where(free, g, 0.0)[:, :, None])[:, :, 0]
        q_new = np.clip(q + step, lo, hi)
        r_new, J_new = evaluate(q_new, rows)
        cost_new = np.einsum("ij,ij->i", r_new, r_new)
        better = (cost_new < cost) & ~done
        q[better], r[better], J[better] = q_new[better], r_new[better], J_new[better]
        gain = np.where(better, cost - cost_new, 0.0)
        cost[better] = cost_new[better]
        damping = np.where(better, np.maximum(damping * 0.3, 1e-7), np.minimum(damping * 10.0, 1e7))
        # a row is done once its cost stops falling (converged, its pull to the seed included) or its steps are all
        # refused (damped out); the rest keep stepping
        done |= (better & (gain <= 1e-12 * np.maximum(cost, 1e-12))) | (better & (np.abs(step).max(axis=1) < 1e-9))
        done |= damping >= 1e7
        if done.all():
            break
        if 4 * done.sum() >= len(rows):
            q_all[rows[done]], r_all[rows[done]] = q[done], r[done]
            keep = ~done
            rows, q, r, J, cost, damping = rows[keep], q[keep], r[keep], J[keep], cost[keep], damping[keep]
            done = np.zeros(len(rows), dtype=bool)
    q_all[rows], r_all[rows] = q, r
    reached = (np.linalg.norm(r_all[:, :3], axis=1) <= IK_POSITION_TOL_M) & (
        np.linalg.norm(r_all[:, 3:6], axis=1) <= _ROT_WEIGHT * IK_ROTATION_TOL_RAD
    )
    return q_all, reached


def ik_near(model, p, quat, q_ref, seeds=PRE_SEEDS, rng=None, j2_max_deg=None, spread=0.6):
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
    starts = []
    for k in range(seeds):
        if k == 0:
            starts.append(q_ref)
        elif k < seeds * 2 // 3:
            starts.append(q_ref + rng.normal(0.0, spread, 7))
        else:
            starts.append(rng.uniform(np.where(np.isfinite(lo), lo, -np.pi), np.where(np.isfinite(hi), hi, np.pi)))
    q, ok = _ik_many(model, p, Rotation.from_quat(quat), np.array(starts), lo, hi)
    if not ok.any():
        return None
    change = np.max(np.abs(_wrap(q[ok] - q_ref)), axis=1)
    best = int(np.argmin(change))
    nearest = q[ok][best]
    return [float(x) for x in q_ref + _wrap(nearest - q_ref)], float(change[best])  # the short way round (free joints)


def nearest_pre(model, pre, quat, q_now, seeds=PRE_SEEDS, rng=None):
    """(joints, largest change rad) of the pre-grasp IK solution nearest the arm's joints `q_now`, in the grabbing
    shape (J2 <= PRE_J2_MAX_DEG). Abort when none is within PRE_MAX_CHANGE_DEG. cuRobo's own pose goal took a solution
    177 deg away (J5; J7 146) at the view of gen_1_5 2026-12-07 plswork, and the wrist spun in place before the push."""
    found = ik_near(model, pre, quat, q_now, seeds, rng, j2_max_deg=PRE_J2_MAX_DEG)
    if found is None or found[1] > np.radians(PRE_MAX_CHANGE_DEG):
        got = "none solved" if found is None else f"the nearest {np.degrees(found[1]):.0f} deg away"
        raise Abort(
            f"approach: no pre-grasp within {PRE_MAX_CHANGE_DEG:.0f} deg of the view's joints ({got}) -- HOLDING HERE"
        )
    return found


# The hybrid route's alternatives when the brim point it aims at has no pre-grasp cuRobo plans (the view near the
# brim: 8 cm back from it is behind the hand, or the arm can't fold there): other points round the same circle,
# AROUND_STEP_DEG apart up to AROUND_MAX_DEG either side of the approach; the first one first, then the nearest the hand
AROUND_STEP_DEG = 15.0
AROUND_MAX_DEG = 90.0
OPTION_SEEDS = 24  # IK seeds for the detected brim point
ALTERNATIVE_SEEDS = 16  # ... and per brim point for the others, all in ONE batch (_ik_many), solved while cuRobo plans
#   the detected point's
OPTION_ITERATIONS = 30  # the pre-grasps' IK steps: more find the same ones, only later
PUSH_MAX_CHANGE_DEG = 30.0  # the grasp's joints within this of the pre-grasp's: the straight push stays on that shape
# cuRobo, in the background
_BACKGROUND = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pre-grasp search")
_ALTERNATIVES = ThreadPoolExecutor(max_workers=1, thread_name_prefix="brim points IK")  # ... and the other points' IK
SEARCH_BEAT_S = 20.0  # s: while the search is still planning, progress this often


def brim_points(ring, yaw_deg, edge, tool):
    """[(around offset deg, approach yaw deg, brim edge xyz)] round the detected circle (`ring`: detect_ring's evidence,
    its centre, radius and height), AROUND_STEP_DEG apart within AROUND_MAX_DEG of `yaw_deg`: the detected `edge`
    (offset 0) first, then the rest by their distance from the hand (`tool`, its position), nearest first."""
    c, r, h = np.asarray(ring["centre"], dtype=float), float(ring["radius"]), float(ring["height"])
    others = []
    n = int(round(AROUND_MAX_DEG / AROUND_STEP_DEG))
    for k in range(-n, n + 1):
        if k == 0:
            continue
        yaw = yaw_deg + k * AROUND_STEP_DEG
        a = grasp_orientation(yaw)[:2, 2]
        others.append((k * AROUND_STEP_DEG, yaw, np.r_[c - r * a / np.linalg.norm(a), h]))
    tool = np.asarray(tool, dtype=float)
    others.sort(key=lambda o: (float(np.linalg.norm(o[2] - tool)), abs(o[0])))
    return [(0.0, float(yaw_deg), np.asarray(edge, dtype=float)), *others]


def pre_grasp_options(model, points, q_now, standoffs=HYBRID_STANDOFFS_M, seeds=OPTION_SEEDS, rng=None):
    """The brim points (brim_points) that have a pre-grasp, in their order: for each, the longest of `standoffs` whose
    pre-grasp has IK joints in the grabbing shape (J2 <= PRE_J2_MAX_DEG, within PRE_LIMIT_DEG) within PRE_MAX_CHANGE_DEG
    of `q_now` (the nearest), and whose grasp is reached from them within PUSH_MAX_CHANGE_DEG (the push stays on that
    shape). All the points solved together, one _ik_many batch per push length, the longest first: a shorter one only
    for the points that have none yet.
    [dict(around, yaw, p_grasp, R, standoff, q_pre, change)]."""
    rng = np.random.default_rng(0) if rng is None else rng
    hi = np.radians(PRE_LIMIT_DEG).copy()
    lo = -hi
    hi[1] = min(hi[1], np.radians(PRE_J2_MAX_DEG))
    q_now = np.asarray(q_now, dtype=float)
    span_lo, span_hi = np.where(np.isfinite(lo), lo, -np.pi), np.where(np.isfinite(hi), hi, np.pi)
    aims = [grasp_targets(edge, yaw)[1::2] for _, yaw, edge in points]  # (grasp position, rotation)
    found = {}  # point -> its option

    def seed(k):
        if k == 0:
            return q_now
        return q_now + rng.normal(0.0, 0.6, 7) if k < seeds * 2 // 3 else rng.uniform(span_lo, span_hi)

    for s in standoffs:
        left = [i for i in range(len(points)) if i not in found]
        if not left:
            break
        starts = [seed(k) for _ in left for k in range(seeds)]
        p, R = np.array([aims[i][0] for i in left]), np.array([aims[i][1] for i in left])
        pre = np.repeat(p - s * R[:, :, 2], seeds, axis=0)
        rot = Rotation.from_matrix(np.repeat(R, seeds, axis=0))
        q, ok = _ik_many(model, pre, rot, np.array(starts), lo, hi, OPTION_ITERATIONS)
        q, ok = q.reshape(len(left), seeds, 7), ok.reshape(len(left), seeds)
        change = np.where(ok, np.max(np.abs(_wrap(q - q_now)), axis=2), np.inf)
        nearest = np.argmin(change, axis=1)
        near = [n for n in range(len(left)) if change[n, nearest[n]] <= np.radians(PRE_MAX_CHANGE_DEG)]
        if not near:
            continue
        q_pre = np.array([q_now + _wrap(q[n, nearest[n]] - q_now) for n in near])
        # the pushes: the grasp's IK from each pre-grasp found (one seed each)
        q_grasp, ok = _ik_many(model, p[near], Rotation.from_matrix(R[near]), q_pre, lo, hi)
        turned = np.max(np.abs(_wrap(q_grasp - q_pre)), axis=1)
        for m, n in enumerate(near):
            if ok[m] and turned[m] <= np.radians(PUSH_MAX_CHANGE_DEG):
                around, yaw, _ = points[left[n]]
                found[left[n]] = dict(
                    around=around,
                    yaw=yaw,
                    p_grasp=p[n],
                    R=R[n],
                    standoff=s,
                    q_pre=[float(x) for x in q_pre[m]],
                    change=float(change[n, nearest[n]]),
                )
    return [found[i] for i in sorted(found)]


LINE_STEP_M = 0.01  # the push and the lift are solved at points this far apart ...
LINE_STEP_MAX_DEG = 10.0  # ... and neighbours further apart than this in a joint are not one smooth move


def _line_joints(model, q, start, end, R):
    """The arm's joints along straight lines, the tool's rotation kept, as the streamed moves go: from `start` (m, 3),
    where it is at joints `q` (m, 7), to `end` (m, 3), rotations `R` (m, 3, 3). One batch for every point of every line.
    A list of (n, 7) arrays, None for a line the arm can't follow."""
    q, start, end, R = (np.asarray(a, dtype=float) for a in (q, start, end, R))
    hi = np.radians(PRE_LIMIT_DEG)
    n = max(1, int(np.ceil(np.max(np.linalg.norm(end - start, axis=1)) / LINE_STEP_M)))
    part = np.arange(1, n + 1)[None, :, None] / n
    goals = start[:, None] + (end - start)[:, None] * part
    at, ok = _ik_many(
        model, goals.reshape(-1, 3), Rotation.from_matrix(np.repeat(R, n, axis=0)), np.repeat(q, n, axis=0), -hi, hi
    )
    at, ok = at.reshape(len(q), n, 7), ok.reshape(len(q), n)
    lines = [np.vstack([a, b]) for a, b in zip(q, at, strict=True)]
    smooth = [np.degrees(np.max(np.abs(_wrap(np.diff(x, axis=0))))) <= LINE_STEP_MAX_DEG for x in lines]
    return [x if o.all() and s else None for x, o, s in zip(lines, ok, smooth, strict=True)]


def _add_pick_ups(model, options):
    """`options` (pre_grasp_options), each with the joints of its pick-up: at the grasp (q_grasp, None when there are
    none), on the push (from the grasp back to the pre-grasp) and on the lift (None: the arm can't follow it). All of
    them solved together."""
    if not options:
        return options
    hi = np.radians(PRE_LIMIT_DEG)
    p = np.array([o["p_grasp"] for o in options], dtype=float)
    R = np.array([o["R"] for o in options], dtype=float)
    back = np.array([o["standoff"] for o in options])[:, None] * R[:, :, 2]
    q, ok = _ik_many(model, p, Rotation.from_matrix(R), np.array([o["q_pre"] for o in options], dtype=float), -hi, hi)
    m = len(options)
    lines = _line_joints(
        model,
        np.vstack([q, q]),
        np.vstack([p, p]),
        np.vstack([p - back, p + [0.0, 0.0, HYBRID_RAISE_M]]),
        np.concatenate([R, R]),
    )
    for i, o in enumerate(options):
        o.update(q_grasp=q[i] if ok[i] else None, push=lines[i], lift=lines[m + i])
    return options


def _pick_up_low(o):
    """Why option `o`'s pick-up (_add_pick_ups) may not be done, or None: the hand under the lowest point it has at the
    grasp itself (floor.py), which is put in `o`, on the push or the lift."""
    if o["q_grasp"] is None:
        return "no joints for the pick-up itself"
    if o["push"] is None or o["lift"] is None:
        return "no joints for the straight push and lift"
    R = np.asarray(o["R"], dtype=float)
    ahead = np.r_[R[:2, 2] / np.linalg.norm(R[:2, 2]), 0.0]
    o["floor"] = dict(
        z=floor.hand_low(o["q_grasp"], GRIP_OPEN)[0],
        container=(np.asarray(o["p_grasp"], dtype=float) + floor.BASE_AHEAD_M * ahead).tolist(),
    )
    try:
        with floor.Floor(**o["floor"]) as lowest:
            lowest.check(o["push"][::-1], GRIP_OPEN, "the push")
            lowest.check(o["lift"], 1.0, "the lift", floor.held_points(R))
    except floor.TooLow as e:
        return str(e)
    return None


def _way_low(o, plan, gripper):
    """Why cuRobo's `plan` to option `o`'s pre-grasp may not run, or None: the hand under o's floor (_pick_up_low). The
    fingers go from `gripper` (where they are now) to GRIP_OPEN as the arm sets off: its first GRIP_MOVE_S is checked at
    both. Wider open they hang lower."""
    setting_off = np.asarray(plan.t, dtype=float) <= GRIP_MOVE_S * float(rammp_arm.GO_TO_SPEED_SCALE)
    n = min(int(np.count_nonzero(setting_off)) + 1, len(plan.q))  # ... to the first point after it
    try:
        with floor.Floor(**o["floor"]) as lowest:
            lowest.check(plan.q[:n], gripper, "the start of the way to the brim")
            lowest.check(plan.q, GRIP_OPEN, "the way to the brim")
    except floor.TooLow as e:
        return str(e)
    return None


def _grab_hybrid(arm, execute, log, progress, result, p_grasp, R, mock, mock_outcome, pace, held, motion, points=None):
    """grab's hybrid route: cuRobo to the pre-grasp (a joint goal), a streamed straight push into the grasp, close, and
    a streamed raise HYBRID_RAISE_M straight up with the tool as it gripped. The pre-grasp: of the brim `points`
    (brim_points: the detected one first, then the others round the brim nearest the hand; None: the detected one only)
    those with one (pre_grasp_options: solved together, the longest of HYBRID_STANDOFFS_M each) are tried in that order
    until one's pick-up and cuRobo's way to it stay over the floor: a refused one (the arm not moved) goes on to the
    next. A move that fails once started, or a stop on the push, holds where the arm is; a stop on the raise holds the
    grip where it stopped."""
    quat = Rotation.from_matrix(R).as_quat()
    pre, options, change, standoff = p_grasp - HYBRID_STANDOFF_M * R[:, 2], None, None, HYBRID_STANDOFF_M
    alternatives_done, model, t0 = points is None, None, time.monotonic()
    if execute and not mock:
        from . import route_check  # route_check imports this module

        model = route_check.ToolModel(arm.robot_description())
        if points is None:
            points = [(0.0, float(np.degrees(np.arctan2(R[1, 2], R[0, 2]))), None)]
            options = []
            for s in HYBRID_STANDOFFS_M:  # the detected point only (no circle: GPD's grasp): as before
                try:
                    q_pre, change = nearest_pre(model, p_grasp - s * R[:, 2], quat, arm.raw_joints())
                    options = [
                        dict(around=0.0, yaw=points[0][1], p_grasp=p_grasp, R=R, standoff=s, q_pre=q_pre, change=change)
                    ]
                    break
                except Abort:
                    continue
        else:  # the detected point first (fast); the others only when it has none (more below, if cuRobo refuses it)
            options = pre_grasp_options(model, points[:1], arm.raw_joints())
            if not options:
                options = pre_grasp_options(model, points[1:], arm.raw_joints(), seeds=ALTERNATIVE_SEEDS)
                alternatives_done = True
        if not options:
            log(
                f"approach: no pre-grasp on any of {len(points)} brim points, pushes "
                f"{', '.join(f'{s * 100:.0f}' for s in HYBRID_STANDOFFS_M)} cm (grab point "
                f"{np.linalg.norm(np.asarray(p_grasp)[:2]):.2f} m from the arm; about 0.70 m is needed)"
            )
            raise Abort("approach: the arm can't reach the brim this close -- move it further out -- HOLDING HERE")
        log(
            f"pre-grasps: {len(options)} ({time.monotonic() - t0:.2f} s)"
            f"{'' if alternatives_done else ' for the detected brim point'}"
            "; in order: "
            + ", ".join(
                f"{o['around']:+.0f} deg ({o['standoff'] * 100:.0f} cm, {np.degrees(o['change']):.0f} deg)"
                for o in options
            )
        )

    quit_search = threading.Event()  # this grab ended some other way: the search stops at its next brim point

    def others(q_now):
        return _add_pick_ups(model, pre_grasp_options(model, points[1:], q_now, seeds=ALTERNATIVE_SEEDS))

    def search(options, alternatives_done):
        """The brim points' pre-grasps in order until cuRobo plans a way to one that stays over the floor (in the
        background). Every point is tried, with no time limit on the whole search (each plan has
        arm.PLAN_TIMEOUT_S; a Stop ends it). A point whose push or lift goes under the floor (_pick_up_low) costs no
        cuRobo plan."""
        # cuRobo asked directly (plan_to_joints: nothing moves while it plans), then exactly the plan it returned runs
        # (execute_joint_trajectory)
        refused, k, t_plan, options = [], 0, time.monotonic(), _add_pick_ups(model, list(options))
        gripper = float(arm.gripper_state().position)
        # the other brim points' IK (this process's CPU) solved while cuRobo (the planner's GPU) plans the first: ready
        # at once if it is refused
        alternatives = None if alternatives_done else _ALTERNATIVES.submit(others, arm.raw_joints())
        while True:
            if k == len(options) and alternatives is not None:  # the detected point refused: the others, one batch
                t1 = time.monotonic()
                more, alternatives = alternatives.result(), None
                options += more
                log(
                    f"pre-grasps round the brim: {len(more)} of {len(points) - 1} other points have one "
                    f"(waited {time.monotonic() - t1:.2f} s: solved alongside cuRobo); in order: "
                    + ", ".join(f"{m['around']:+.0f} deg ({m['standoff'] * 100:.0f} cm)" for m in more)
                )
            if k == len(options) or quit_search.is_set():
                break
            o, t1 = options[k], time.monotonic()
            k += 1
            who, why, planning = "the floor", _pick_up_low(o), 0.0
            if why is None:
                t2 = time.monotonic()
                plan = arm.plan_to_joints(o["q_pre"], arm.raw_joints())
                planning = time.monotonic() - t2
                if not plan.success or len(plan.q) < 2:
                    who, why = "cuRobo", plan.message
                else:
                    why = _way_low(o, plan, gripper)
            took = f"cuRobo {planning:.2f} s, checks {time.monotonic() - t1 - planning:.2f} s"
            if why is None:
                log(
                    f"approach: cuRobo planned the pre-grasp at {o['around']:+.0f} deg round the brim ({took}), "
                    f"{time.monotonic() - t_plan:.2f} s in all ({len(refused)} refused before it)"
                )
                return o, plan
            refused.append(f"{o['around']:+.0f} deg: {why}")
            log(f"approach: {who} refused the pre-grasp at {o['around']:+.0f} deg round the brim ({why}) -- {took}")
        log(
            f"approach: no safe way to the pre-grasp of any of the {len(refused)} brim points tried in "
            f"{time.monotonic() - t_plan:.1f} s (" + "; ".join(refused) + ")"
        )
        raise Abort("approach: no safe way to the brim from here -- move the container -- HOLDING HERE")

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
    searched = None if options is None else _BACKGROUND.submit(search, options, alternatives_done)
    pace()
    progress("approach", 25.0, "view -> pre-grasp, planning")
    # the fingers go to GRIP_OPEN as the arm sets off for the pre-grasp, not before it: the arm doesn't stand still for
    # them. The move ends once they have stopped too, so the push starts with them there.
    fingers = GripperTarget(GRIP_OPEN, force=GRIP_FORCE, speed=GRIP_SPEED)
    if mock_outcome is not None and mock_outcome.step == "approach":
        raise Abort(mock_outcome.message)
    if options is None:  # mock
        if not arm.go_to_ee_pose(pre, quat, "approach: view -> pre-grasp", gripper=fingers, **motion):
            raise Abort(f"approach: {arm.last_error} -- HOLDING HERE")
    else:
        # a joint goal: a pose goal let cuRobo take another IK solution, and the wrist spun ~180 deg (J5, J7) right
        # before the push (gen_1_5 2026-12-07 plswork). The brim points in order until cuRobo plans one.
        # while it plans: progress, which keeps the orchestrator from ending a quiet action (120 s)
        try:
            while not wait([searched], timeout=SEARCH_BEAT_S).done:
                progress("approach", 25.0, "view -> pre-grasp, still planning")
        except BaseException:  # this grab ended some other way: so does the search, at its next brim point
            quit_search.set()
            wait([searched])
            raise
        o, plan = searched.result()
        try:
            run = arm.execute_joint_trajectory(
                rammp_arm.JOINTS,
                zip(plan.t, plan.q, plan.qd, strict=True),
                speed_scale=float(rammp_arm.GO_TO_SPEED_SCALE),  # as a go_to goal's (arm.go_to_speed_scale)
                gripper=fingers,
                **motion,
            )
        except Refused as e:
            raise Abort(f"approach: the driver refused the pre-grasp move ({e}) -- HOLDING HERE") from e
        if run.error_code != 0:
            raise Abort(f"approach: {run.error_string or run.error_code} -- HOLDING HERE")
        p_grasp, R, standoff = np.asarray(o["p_grasp"], dtype=float), o["R"], o["standoff"]
        quat, pre = Rotation.from_matrix(R).as_quat(), p_grasp - standoff * R[:, 2]
        result.update(
            grasp_point=p_grasp.tolist(),
            approach=R[:, 2].tolist(),
            around_deg=o["around"],
            floor=o["floor"],
            grasp_rotation=np.asarray(R).tolist(),
        )
        log(
            f"pre-grasp at {o['around']:+.0f} deg round the brim, {standoff * 100:.0f} cm back, joints (deg) "
            f"{np.round(np.degrees(o['q_pre'])).astype(int).tolist()}, at most {np.degrees(o['change']):.0f} deg from "
            f"the view; grab point {np.round(p_grasp, 3).tolist()}"
        )
    pace()
    push = stream.FilletPath(pre, None, p_grasp)
    result["approach_path"] = {"planned_to_pre_grasp": True, "push_m": push.length}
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
            else stream.stream_move(arm, lift, quat, STREAM_SPEED_SCALE * HYBRID_RAISE_SPEED_MPS, "raise", log)
        )
        result["raised"] = True
        log("raised + holding")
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
