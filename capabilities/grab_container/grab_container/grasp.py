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
GRASP_AROUND_DEG = 30.0  # where round the brim to grasp when the table's free space is not used
#   (approach_free_space false): this far from the point nearest the arm's base, counter-clockwise seen from
#   above. The gripper reaches radially, so its approach yaw is the base -> container direction plus this. At 0
#   the elbow folds to joint 4's limit for a container ~0.8 m out (gen_1_5 2026-12-02, cuRobo: no IK at 0, 0.10
#   rad margin at -15, ~0.5 rad at +30). With free space, free_space.free_angles picks it from 0..90.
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
AGREE_M = 0.005  # the frames' outer edges agree to this (a still arm: ~2 mm)
CONF = 0.5
DEPTH_MIN = 0.2
DEPTH_MAX = 2.0
MIN_PTS = 30
RING_RADIUS_M = 0.0843  # the brim's outer radius (measured: 8.40-8.46 cm)
RADIUS_TOL_M = 0.003  # a fit off by more is a partial or wrong mask
FIT_RMS_M = 0.004  # the outline's rms distance from its circle (good views: 1.5-2 mm)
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
ROUTES = ("streamed", "planned")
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
    container=None,
    grasp_source=GRASP_SOURCES[0],
    get_model=None,
    gpd_threads=gpd.THREADS,
    checkpoint=lambda: None,
    check_route=None,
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
