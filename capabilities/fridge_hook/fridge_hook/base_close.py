"""Action `close_base`: close the fridge door with the arm and the wheelchair base together (the 12-02 chair runs).

One look with the scene camera (vertical planes: the door and the cabinet front), backing the chair up first until the
whole door is in its image; then the hand reaches round the door's free end to its inner side (one blended motion), and
pushes it shut along a straight line to the middle of the fridge front while the base drives forward, as far as the
chair's front stays clear of the door and the cabinet (the hand stays on its room-fixed line throughout); then the hand
backs off and the arm goes home.

cuRobo plans the reach-round with the door in its world (door_box, through the node's PlannerWorld), as the look saw
it. 12-06: with no door in the world, the reach-round's plan from home took the wrist through the open door and shoved
it further open. The back-off and the way home are planned without it: the hand starts them on the door, where the
planner refuses a start (a replay of the 12-06 runs: 3 and 72 mm inside the box after the back-off).

The push (Close): a joint-velocity impedance stream at 100 Hz. The line is fixed in the room through the base's pose,
taken from a smooth estimate (BaseEstimate: the commanded base profile, delayed by the base's measured start-up lag, run
forward and pulled slowly onto odometry), not from raw odometry: the 12-02 runs, on raw odometry, swung the hand's room
speed between -5 and +15 cm/s and lurched it when the base stopped. The base drives a trapezoid (BASE_ACCEL) to its
distance and is not corrected after. Until contact the hand's room speed along the line never goes negative (the
correction may only slow it), so it never backs off the door early. Once the force passes hold_force_n (the door
seating) or the line ends, the hand stops advancing and backs BACK_OFF_M straight off the door along its line, in the
room, while the base stops; then the push ends and the arm goes home (a planned back-off only where the push ended
without its own). The gripper is level for the push. Stops: force over force_stop_n for 50 ms (after the hold it still
stops, reported as the hold's: the door seated),
no progress, a tracking error, stale state, the MIB leaving AUTONOMOUS (BaseError). The base alone stops (the hand goes
on) where the chair, the base CLEAR_STOP_S further on, would come within CHAIR_MARGIN_M of the door as the hand has it
now. The controller steps by the time each tick took: the loop does not hold 100 Hz (12-06 ~80, 12-08 ~48).
"""

import csv
import json
import math
import threading
import time
from datetime import datetime

import numpy as np
from scipy.spatial.transform import Rotation as R

# -- the fridge and the chair (12-02, sheppy / gen_1_5) ----------------------------------------------------------------
DOOR_WIDTH_M = 0.438  # hinge to free edge, measured
DOOR_BACK_M = -0.070  # the back skin behind the door's front face (along the face normal, toward the camera = +)
# the 12-02 17:40 touch on the door's back skin: the tool in the door frame (door_frame()), the pose every pre-push is
# planned from (its height is replaced by CONTACT_Z_M)
CONTACT_IN_DOOR = np.array(
    [
        [0.67931, 0.13455, 0.72141, 0.06515],
        [0.73262, -0.18123, -0.65606, 0.01101],
        [0.04247, 0.97419, -0.22168, 0.49298],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
CONTACT_Z_M = 0.62  # arm_mount z of the push: above the handle bar (z 0.24-0.49)
PRE_M = 0.06  # pre-push: this far off the back skin
# the door's box in cuRobo's world stops this far short of the back skin, where the hand comes to push: with the
# planner's 2 cm padding and its hand model, a box out to the skin leaves the pre-push pose no valid goal (12-06 runs
# replayed on the chair's planner: no goal at 0 and 1 cm, a 2-3 s detour or none at 2 cm, the direct 0.6 s leg from 3)
BOX_BACK_M = 0.03
WAYPOINT_PAST_M = 0.12  # the reach-round passes this far beyond the free edge
WAYPOINT_BLEND_M = 0.06
# the reach round the door runs at most at this speed_scale (12-10 on the chair: asked slower than the 0.7 of the rest)
REACH_SPEED = 0.6
# the chair's outline in arm_mount (x forward, y left), from the twin's chair boxes (casters, footrest), and the
# clearance kept from it to the door and the cabinet while the base drives
# boxes (x0, x1, y0, y1, z0, z1) from door_common/chair's layers (gen_1_5; the floor is at z -0.50): the body back to
# the left drive wheel and seat (y to 0.06, x to 0.09); in front of it the casters and footrest, low (y to -0.04, z to
# -0.33); and the legs, lap and armrest (y to -0.17). The open door is checked against the boxes at its height only
CHAIR_BOXES = (
    (-0.97, 0.09, -0.64, 0.06, -0.51, 1.10),
    (0.09, 0.27, -0.64, -0.04, -0.51, -0.33),
    (0.09, 0.27, -0.64, -0.17, -0.52, 0.41),
)
CHAIR_MARGIN_M = 0.08
# Pad the clearance timeline for odometry sampling/transport and for detecting the start through the plant lag.
CLEAR_ODOM_PAD_S = 0.15
# Allow the actual hand to trail its nominal room-frame progress.
CLEAR_HAND_LAG_M = 0.02
# The push's live check looks this far ahead at the base's speed: its stop (zero twists at 20 Hz, the plant's lag).
# The base ran on ~2 cm after its zero at ~0.1 m/s (12-06 and 12-08 runs, at base_cap); 0.5 s stopped the 12-06 run
# that shut the door (10 cm from the door at the closest), replayed on its log.
CLEAR_STOP_S = 0.25
# the push's joint impedance (the 12-01 chair pull's stiff set) and its lead cap
KQ = [400.0, 400.0, 400.0, 400.0, 60.0, 60.0, 60.0]
GAINS = {"kq": KQ, "zeta": 1.0, "torque_limit": [39.0, 39.0, 39.0, 39.0, 9.0, 9.0, 9.0]}
LEAD_M = 0.014
SEAT_M, V_SEAT, V_CAP = 0.05, 0.02, 0.15  # the last SEAT_M before the seat at V_SEAT; the hand never over V_CAP
EXT_M = 0.12  # the line goes on past the fridge front: it ends on the force stop
BACK_OFF_M = 0.06  # on contact (or the line's end) the hand backs this far off the door, in the push's stream
# The way home. The twin's park 039 (12-10: the base stopped early on the chair clearance, the hand beside the handle)
# went home through the handle 24 mm deep, in one run of three pulling the shut door back open to 5.7 deg; backing
# straight off first did not avoid it (the joint path home crosses the handle). So the hand first backs straight off
# the door to HOME_CLEAR_M, then the shut door with its handle (shut_door_box: out to HANDLE_OUT_M off the front) is in
# the planner for the move home. HANDLE_OUT_M: world.HANDLE_PROTRUSION_M (8.9 cm) + 1 cm (this module imports none of
# the package's). HOME_CLEAR_M: the tool point this far out from the cabinet front, along its normal, before the move
# home (_go_home), measured from the box itself, not from where the push ended. It leaves room for the fingertips
# (4.1 cm past the tool point), the planner's 2 cm padding and its spheres: at + 4 cm the twin's planner refused the
# move home, the start colliding with the box (12-10, 3 of 3 empty closes); at + 10 cm along the push's slanted line
# the robot's refused it, the start 11 mm in the box (12-10 10 pm). The microwave's close backs off to 12 cm off its
# door for the same refusal (its BACK_OFF_M, 12-09).
HANDLE_OUT_M = 3.5 * 0.0254 + 0.01
HOME_CLEAR_M = HANDLE_OUT_M + 0.14
HOME_BACK_MAX_M = 0.30  # the straight back-off before the move home goes at most this far
HOME_BACK_STEP_M = 0.05  # a start still deep in the box: the hand backs this much further, then home again
HOME_TRIES = 4  # the move home asked this many times round the shut door, then once without it (_go_home)
SHUT_BOX_IN_M = 0.03  # the shut door's box reaches this far behind the cabinet front (the door, not the bins)
V_BACK = 0.08  # m/s, that back-off
# Holding the container, contact (hold_force_n) counts only within this of the seat: the container's first touch on the
# door rings over hold_force_n for 2-3 ticks in the twin (21-57 N at 0.07 m/s, 12-08), where the empty hand's read 8 N
# for one; the force stop still guards the whole line.
HOLD_CONTACT_WITHIN_M = 0.15
HOLD_MAX_S = 8.0  # the hand holds its room position after contact at most this long (the base finishing its ramp)
# The push's ends on the seated door: the hand met it (contact) or its line ran out past the seat (line end). A force
# stop, or a stall (no progress), with the hand's furthest point along the line within SEATED_WITHIN_M of the seat
# counts as well: the hand got to where the shut door is. Tight on purpose: the empty hand's line goes to the shut
# door's plane, and the twin's empty closes that shut the door met it ~5-16 cm short of that seat (12-10, their end
# gaps less the 6 cm back-off), so a wider window would call a door still ~20 deg open shut. A force stop or a
# stall further out stays a failure, as before.
SEATED_ENDS = ("contact", "line end")
SEATED_NEAR = ("force", "no progress")
SEATED_WITHIN_M = 0.03
SETTLE_S = 0.5  # zero joint velocities on the impedance before the line is anchored

DT = 0.01  # the loop's period; the controller steps by the time each tick actually took (12-08: 48 Hz), up to DT_MAX
DT_MAX = 0.1
HAND_ACCEL = 0.3  # m/s^2
BASE_ACCEL = 0.08  # m/s^2, the base's commanded trapezoid (0.04 never reached 10 cm/s in a 14 cm drive)
MOVED_M = 0.005  # the base has started once odometry shows this
STILL_M, STILL_S = 0.0005, 0.2  # the base is still once odometry has moved no more than STILL_M for STILL_S
TAU_POS, TAU_YAW = 0.25, 1.5  # s: the estimate's pull onto odometry (position, heading)
TAU_PLANT = 0.25  # s: the base's lag behind its command
KP, KR, QD_MAX, EMAX = 4.0, 1.5, 0.6, 0.04
M_IN_BASE = np.array([0.6017, 0.2817, 0.502])  # base_link -> arm_mount (static, no rotation)

# goal settings (the action's schema) -> default
SETTINGS = {
    "base_speed": 0.10,  # m/s cruise (12-03: at 4 cm/s it crept 1 cm in 2.5 s; at 6 it reached ~4 cm/s)
    "base_max_m": 0.30,  # the base never drives further than this in the push (12-10: 0.40 drove 41.5 cm, too far)
    "force_stop_n": 12.0,
    "hold_force_n": 8.0,  # contact: from here the hand holds its room position (12-02: the free swing took <= 7 N)
    "arm_speed": 0.7,  # speed_scale of the back-off and home, and of the reach-round up to REACH_SPEED
    # arm_mount height of the push on the door: above the handle bar, which was extended (12-06: at 0.45 the hand was
    # at the bar's height and the arm stopped on contact going home; 0.60 is the tool height the user set on the arm)
    "push_z_m": 0.60,
    "home": True,
    "look_back_max_m": 0.30,  # back up at most this far to see the whole door
}
LOOK_BACK_STEP_M = 0.10


# -- the look ------------------------------------------------------------------------------------------------------
def cloud(frame, step=2):
    """A frame (WristCamera.grab()) as points in its base frame (N, 3) and their pixels (N, 2: u, v)."""
    d = np.asarray(frame["depth_mm"], float)[::step, ::step] / 1000.0
    K, T = frame["K"], frame["base_T_cam"]
    v, u = np.mgrid[0 : d.shape[0], 0 : d.shape[1]] * step
    ok = (d > 0.3) & (d < 2.5)
    cam = np.stack([(u - K[0, 2]) * d / K[0, 0], (v - K[1, 2]) * d / K[1, 1], d], -1)[ok]
    return cam @ T[:3, :3].T + T[:3, 3], np.stack([u[ok], v[ok]], -1)


def fit_planes(P, cam_pos, n_planes=6, seed=0):
    """Sequential RANSAC of vertical planes (12 mm), each cut to its largest run along the plane (8 cm gaps): one
    surface each. Returns dicts: normal (toward the camera), centre, width, z, rect (4 corners), idx (into P)."""
    rng = np.random.default_rng(seed)
    left, planes = np.ones(len(P), bool), []
    for _ in range(n_planes):
        idx, best = np.flatnonzero(left), None
        if len(idx) < 3:
            break
        for _ in range(1500):
            s3 = P[rng.choice(idx, 3, replace=False)]
            nn = np.cross(s3[1] - s3[0], s3[2] - s3[0])
            nl = np.linalg.norm(nn)
            if nl < 1e-9 or abs(nn[2]) / nl > math.sin(math.radians(8)):
                continue
            nn /= nl
            # This dot product is too narrow to benefit from a threaded BLAS call.
            inl = left & (np.abs(np.einsum("ij,j->i", P, nn) - s3[0] @ nn) < 0.012)
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < 800:
            break
        ids = np.flatnonzero(best)
        Q = P[ids]
        c0 = Q.mean(0)
        nn = _facing(np.linalg.svd(Q - c0, full_matrices=False)[2][2], cam_pos - c0)
        ax = _across(nn)
        a = (Q - c0) @ ax
        o = np.argsort(a)
        ids = ids[max(np.split(o, np.flatnonzero(np.diff(a[o]) > 0.08) + 1), key=len)]
        Q = P[ids]
        c0 = Q.mean(0)
        nn = _facing(np.linalg.svd(Q - c0, full_matrices=False)[2][2], cam_pos - c0)
        ax = _across(nn)
        a0, a1 = np.percentile((Q - c0) @ ax, [1, 99])
        z0, z1 = np.percentile(Q[:, 2], [1, 99])
        rect = [[*(c0 + ax * a)[:2], z] for a, z in ((a0, z0), (a1, z0), (a1, z1), (a0, z1))]
        planes.append({"normal": nn, "centre": c0, "width": a1 - a0, "z": (z0, z1), "rect": np.array(rect), "idx": ids})
        d = P - c0
        left &= ~(
            (np.abs(d @ nn) < 0.02)
            & (d @ ax >= a0 - 0.02)
            & (d @ ax <= a1 + 0.02)
            & (P[:, 2] >= z0 - 0.02)
            & (P[:, 2] <= z1 + 0.02)
        )
    return planes


def _facing(n, toward):
    return n if n @ toward > 0 else -n


def _across(n):
    ax = np.cross([0.0, 0.0, 1.0], n)
    return ax / np.linalg.norm(ax)


def find_door(planes):
    """The door (the plane with most points facing along y, over 30 cm wide) and the cabinet front (the nearest facing
    along x) -> the door's geometry in the cloud's frame: H (its front-face line on the cabinet front: the hinge side),
    E (its free edge, DOOR_WIDTH_M from H), n (its face normal, toward the camera), hinge (H on the back skin),
    open_deg, shut (the closed door's direction from H along the front), front_c / front_n, front_span (the cabinet
    front seen, from H along shut), z, F (door_frame). None when either is missing."""
    doors = [p for p in planes if abs(p["normal"][1]) > 0.8 and p["width"] > 0.3]
    fronts = [p for p in planes if abs(p["normal"][0]) > 0.9 and p["width"] > 0.3]
    if not doors or not fronts:
        return None
    dp = max(doors, key=lambda p: len(p["idx"]))
    fp = min(fronts, key=lambda p: p["centre"][0])
    c, n, cf, nf = dp["centre"], dp["normal"], fp["centre"], fp["normal"]
    r = dp["rect"]
    a, b = (r[0], r[1]) if r[0][0] < r[1][0] else (r[1], r[0])
    ax = (b - a)[:2] / np.linalg.norm((b - a)[:2])  # along the door, toward the cabinet
    a2 = a[:2] + n[:2] * ((c - a) @ n)
    H = a2 + ax * (((cf - a)[:2] @ nf[:2]) / (ax @ nf[:2]))
    E = H - ax * DOOR_WIDTH_M
    shut = np.array([-nf[1], nf[0]])
    shut = shut if shut[1] < 0 else -shut
    span = (fp["rect"][:, :2] - H) @ shut  # the cabinet front seen, along the front from H (the door spans 0..width)
    free = (E - H) / np.linalg.norm(E - H)
    th = float(np.degrees(np.arctan2(free[0] * shut[1] - free[1] * shut[0], free @ shut)))
    F = np.eye(4)
    x = np.array([*ax, 0.0])
    y = -np.array([n[0], n[1], 0.0])
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    F[:3, 0], F[:3, 1], F[:3, 2] = x, y, np.cross(x, y)
    F[:2, 3] = E + n[:2] * DOOR_BACK_M
    return {
        "E": E,
        "H": H,
        "n": n,
        "hinge": H + n[:2] * DOOR_BACK_M,
        "open_deg": th,
        "shut": shut,
        "front_c": cf,
        "front_n": nf,
        "front_span": (float(span.min()), float(span.max())),
        "z": dp["z"],
        "F": F,
        "idx": dp["idx"],
    }


def door_cut_off(uv, idx, shape, edge_px=8, frac=0.02):
    """The image sides (left/right/top/bottom) the door's points run into: more than `frac` of them within `edge_px`."""
    h, w = shape[:2]
    u, v = uv[idx, 0], uv[idx, 1]
    near = {"left": u < edge_px, "right": u > w - 1 - edge_px, "top": v < edge_px, "bottom": v > h - 1 - edge_px}
    return [k for k, m in near.items() if m.mean() > frac]


def shifted(door, dx):
    """`door` seen after the base has driven dx forward (arm_mount x): the room moves -dx."""
    d = dict(door)
    for k in ("E", "H", "hinge"):
        d[k] = door[k] - [dx, 0.0]
    d["front_c"] = door["front_c"] - [dx, 0.0, 0.0]
    d["F"] = door["F"].copy()
    d["F"][0, 3] -= dx
    return d


# -- the plan ------------------------------------------------------------------------------------------------------
def ik(fk, T, q_seed, n_seeds=16, margin_deg=8.0):
    """Joints for tool pose T (4x4) nearest `q_seed` among n_seeds seeds, each joint margin_deg inside its limits;
    None if none."""
    seeds = np.array([q_seed] + [q_seed + np.random.default_rng(i).normal(0, 0.4, 7) for i in range(n_seeds - 1)])
    qs, ok = fk.ik_batch(
        np.tile(T[:3, 3], (len(seeds), 1)), np.tile(R.from_matrix(T[:3, :3]).as_quat(), (len(seeds), 1)), seeds, 200
    )
    best = None
    for q, o in zip(qs, ok, strict=True):
        margin = np.degrees(np.min(np.minimum(q - fk.lower, fk.upper - q)))
        if o and margin >= margin_deg:
            step = np.max(np.abs(q - q_seed))
            if best is None or step < best[0]:
                best = (step, q)
    return None if best is None else best[1]


def ik_many(fk, Ts, q_seed, n_seeds=16, margin_deg=8.0):
    """ik() for many tool poses `Ts` (N, 4, 4) in one batched solve (the same seeds, margin and choice): a joint
    vector or None per pose."""
    if not len(Ts):
        return []
    q_seed = np.asarray(q_seed, float)
    seeds = np.array([q_seed] + [q_seed + np.random.default_rng(i).normal(0, 0.4, 7) for i in range(n_seeds - 1)])
    Ts = np.asarray(Ts, float)
    pos = np.repeat(Ts[:, :3, 3], n_seeds, axis=0)
    quat = np.repeat(R.from_matrix(Ts[:, :3, :3]).as_quat(), n_seeds, axis=0)
    qs, ok = fk.ik_batch(pos, quat, np.tile(seeds, (len(Ts), 1)), 200)
    qs, ok = np.asarray(qs).reshape(len(Ts), n_seeds, -1), np.asarray(ok).reshape(len(Ts), n_seeds)
    out = []
    for q_k, ok_k in zip(qs, ok, strict=True):
        margin = np.degrees(np.min(np.minimum(q_k - fk.lower, fk.upper - q_k), axis=1))
        good = ok_k & (margin >= margin_deg)
        if not good.any():
            out.append(None)
            continue
        step = np.where(good, np.max(np.abs(q_k - q_seed), axis=1), np.inf)
        out.append(q_k[int(np.argmin(step))])
    return out


def level(rot):
    """`rot` (3x3) turned the least that makes its approach axis (z) horizontal: the same heading, no pitch."""
    rot = R.from_matrix(rot).as_matrix()  # the nearest rotation (CONTACT_IN_DOOR is recorded to 5 decimals)
    z = rot[:, 2]
    flat = np.array([z[0], z[1], 0.0]) / math.hypot(z[0], z[1])
    axis = np.cross(z, flat)
    sin = np.linalg.norm(axis)
    if sin < 1e-9:
        return rot
    return R.from_rotvec(axis / sin * math.asin(min(sin, 1.0))).as_matrix() @ rot


def plan_prepush(door, fk, q0, z=CONTACT_Z_M):
    """The pre-push (the touch re-applied to this door, PRE_M off its back skin, the gripper level) and the
    reach-round waypoint past the free edge. Returns {pre (4x4), pre_q, waypoint (3,), quat} or None if the pre-push
    has no IK."""
    contact = door["F"] @ CONTACT_IN_DOOR
    contact[2, 3] = z
    # level: the recorded touch had the tool 12.8 deg nose-down; level, the finger face meets the door square (12-10)
    contact[:3, :3] = level(contact[:3, :3])
    pre = contact.copy()
    pre[:3, 3] += door["F"][:3, 1] * PRE_M
    q = ik(fk, pre, np.asarray(q0, float))
    if q is None:
        return None
    ax = (door["H"] - door["E"]) / np.linalg.norm(door["H"] - door["E"])
    wp = pre[:3, 3].copy()
    wp[:2] -= ax * (float((pre[:2, 3] - door["E"]) @ ax) + WAYPOINT_PAST_M)
    return {"pre": pre, "pre_q": q, "waypoint": wp, "quat": R.from_matrix(pre[:3, :3]).as_quat()}


def plan_line(door, start):
    """The push: from `start` (the tool) straight to the middle of the fridge front (the closed door's span) at the
    tool's height. Returns (goal, length)."""
    mid = door["H"] + door["shut"] * DOOR_WIDTH_M / 2
    goal = np.array([*mid, start[2]])
    return goal, float(np.linalg.norm(goal - start))


def door_points(door, alpha_deg):
    """The door's outline (2D points, both skins and a little more) at alpha_deg open."""
    th = math.radians(math.copysign(alpha_deg, door["open_deg"]))
    c, s = math.cos(-th), math.sin(-th)
    d = np.array([[c, -s], [s, c]]) @ door["shut"]
    perp = np.array([-d[1], d[0]])
    opened = door["E"] - door["H"]
    front_side = math.copysign(1.0, np.array([-opened[1], opened[0]]) @ door["n"][:2])
    # The hinge is on the back skin. The measured thickness extends toward the front skin.
    t, w = np.meshgrid(np.linspace(0, DOOR_WIDTH_M + 0.02, 24), front_side * np.linspace(-0.01, -DOOR_BACK_M + 0.01, 5))
    return door["hinge"] + t.reshape(-1, 1) * d + w.reshape(-1, 1) * perp


def hand_angle_deg(door, p):
    """How far open (deg) the door is when its inner side touches the hand at p (2D)."""
    v = np.asarray(p[:2]) - door["hinge"]
    sh = door["shut"]
    a = math.degrees(math.atan2(v[0] * sh[1] - v[1] * sh[0], v @ sh)) * math.copysign(1, door["open_deg"])
    return float(np.clip(a, 0.0, abs(door["open_deg"])))


def door_box(door):
    """The door as the look saw it, as a box of cuRobo's world (arm_mount; the planner pads it): from the hinge to the
    free edge, from the front face to BOX_BACK_M short of the back skin, over the height the look saw."""
    along = (door["E"] - door["H"]) / DOOR_WIDTH_M
    front = np.array([-along[1], along[0]])
    front *= math.copysign(1.0, front @ door["n"][:2])
    depth = -DOOR_BACK_M - BOX_BACK_M
    centre = door["H"] + along * DOOR_WIDTH_M / 2 - front * depth / 2
    z0, z1 = door["z"]
    return {
        "name": "door",
        "position": [float(centre[0]), float(centre[1]), float(z0 + z1) / 2],
        "rpy_deg": [0.0, 0.0, math.degrees(math.atan2(front[1], front[0]))],
        "dims": [depth, DOOR_WIDTH_M, float(z1 - z0)],
    }


def chair_clear(door, start, goal, base_m, base_speed=SETTINGS["base_speed"]):
    """Check the chair against the door and cabinet as the base runs ahead of the hand during ramp-up."""
    profile = Trapezoid(base_m, base_speed)
    length = float(np.linalg.norm(goal - start))
    seat = length - SEAT_M
    cruise = _hand_cruise(seat, profile) if seat > 0 and base_m else V_CAP
    head_start = profile.time_to(MOVED_M) + TAU_PLANT + CLEAR_ODOM_PAD_S
    for f in np.linspace(0, 1, 51):
        progress = f * length
        # The straight-line cruise with half a ramp added bounds the time to any progress in the ramp.
        elapsed = head_start + (progress + CLEAR_HAND_LAG_M) / cruise + cruise / (2 * HAND_ACCEL)
        dx = base_m if progress >= seat else profile.travel(elapsed)
        if not _chair_clear_at(door, start + f * (goal - start), dx):
            return False
    return True


def _chair_clear_at(door, hand, dx):
    pts = door_points(door, hand_angle_deg(door, hand))
    m = CHAIR_MARGIN_M
    for x0, x1, y0, y1, z0, z1 in CHAIR_BOXES:
        x0, x1, y0, y1 = x0 - m + dx, x1 + m + dx, y0 - m, y1 + m
        level = z1 + m > door["z"][0] and z0 - m < door["z"][1]
        if level and np.any((pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)):
            return False
        corners = np.array([[x1, y0, 0.0], [x1, y1, 0.0]])
        distance = (corners - door["front_c"]) @ door["front_n"]
        if not np.all(distance >= 0 if door["front_n"][0] < 0 else distance <= 0):
            return False
    return True


def base_distance(door, start, goal, base_max, base_speed=SETTINGS["base_speed"]):
    """The furthest the base may drive (2 cm steps, up to base_max) with chair_clear."""
    if not chair_clear(door, start, goal, 0.0, base_speed):
        return 0.0
    best = 0.0
    while best < base_max:
        distance = min(best + 0.02, base_max)
        if not chair_clear(door, start, goal, distance, base_speed):
            break
        best = distance
    return best


def reach(fk, q0, start, goal, quat, base_m, ext=EXT_M):
    """How far along the line (+ ext; m) IK holds the tool, orientation held, with the base base_m forward at the
    seat (in proportion before it)."""
    L = float(np.linalg.norm(goal - start))
    u = (goal - start) / L
    q, got = np.asarray(q0, float), 0.0
    for s in np.arange(0.0, L + ext + 1e-9, 0.01):
        p = start + u * s - [base_m * min(1.0, s / max(L - SEAT_M, 1e-6)), 0.0, 0.0]
        sol, ok = fk.ik_batch(p[None], np.asarray(quat)[None], q[None], iters=60)
        if not ok[0]:
            break
        q, got = sol[0], float(s)
    return got


# -- holding the container -----------------------------------------------------------------------------------------
# With the container in the hand (the gripper closed past CLOSE_HOLDING_GRIPPER at the start, read by the node as
# close_door.run reads it) the hand keeps its tilt all the way, so the container stays upright. The pre-push is the hand
# as it is, turned only about vertical (HOLD_YAWS_DEG, the smallest turn first), placed PRE_M off the back skin with
# whatever of it is nearest the door HOLD_CONTACT_IN_M in from the free edge. Turns whose hand box meets the door before
# the container are tried first; then those where the container pushes (as the close lets it: CLOSE_YAWS_DEG' note).
# The line is aimed so whatever of the hand or the container meets the door last does so mid-span (HOLD_SEAT_R_M), and
# ends where the door shuts as it swings it (holding_line), so the seat comes at V_SEAT and inside the contact window
# (HOLD_CONTACT_WITHIN_M). The push is raised so the container's bottom passes HOLD_HANDLE_CLEAR_M over the handle
# (HOLD_HANDLE_Z_M). A turn is kept only if, over the whole push (the door swung by whatever of the hand or the
# container it meets: body_angle_deg), the container (close_door's sphere, which cuRobo doesn't see) stays
# CONTAINER_CLEARANCE_M clear of the cabinet front (and of the door, when the hand pushes) and HOLD_HANDLE_CLEAR_M clear
# of the handle (container_handle_gap), and the arm's links (the hand left out) stay clear of the door. The reach-round
# is two level legs (plan_to_pose, HOLD_LEVEL) blended, checked for the container (the handle too) and the tilt and run
# as planned. After the push the hand backs off holding its
# orientation and the arm stays there: home is a joint move that would tip the container.
HOLD_YAWS_DEG = tuple(sorted(range(-180, 180, 15), key=lambda a: (abs(a), a < 0)))
HOLD_CONTACT_IN_M = 0.10  # where the hand meets the back skin, in from the free edge (the empty hand's touch: 6.5 cm)
HOLD_BODY_PAST_M = 0.06  # the reach-round's waypoint: all of the hand and the container this far past the free edge
HOLD_ARM_SKIP_M = 0.02  # the arm's links within this of the hand's box are the hand (it pushes): not checked
HOLD_PLAN_TRIES = 3  # cuRobo's routes are random and it doesn't see the container: the reach-round is planned up to
# this many times for one that passes
HOLD_STEP_M = 0.01  # the push's checks, every this far along the line
# Where (out from the hinge) whatever pushes meets the door as it shuts: mid-span, where the empty hand's line
# (plan_line) seats it. The tool aimed there put the container 5-13 cm from the hinge in the twin (12-08): the hinge's
# friction then took over 12 N there (005 stopped on it at 14 deg), and a centimetre of the look's hinge error was tens
# of degrees of door, so the door shut up to 6 cm before the line's seat at full speed (001, 034).
HOLD_SEAT_R_M = DOOR_WIDTH_M / 2
HOLD_SEAT_MIN_R_M = 0.15  # a turn whose line can't have the door met this far out is refused (the hinge's 0.85 N m
# of friction in the twin is 5.7 N there, under hold_force_n)
HOLD_AIM_TRIES, HOLD_AIM_TOL_M = 6, 0.005  # holding_line's aim: moved this many times at most, until within this
# The handle, as fixed numbers (not seen: the look finds the door's planes, not its handle): wherever it can be as the
# door turns about its hinge, the close's handle ring (close_door.CloseGeometry.handle_ring) on the 12-09 door file --
# its box (the 13 in bar and its mounts, 40 cm; HANDLE_PROTRUSION_M off the face) between these distances from the
# hinge axis and these arm_mount heights. Whatever of the container is outside either can't touch it at any door angle.
HOLD_HANDLE_SPAN_M = (0.340, 0.405)
HOLD_HANDLE_Z_M = (0.154, 0.555)
# The container is kept this far from the handle: the push raised so its bottom passes this far over the handle's top,
# and every turn refused whose container comes nearer it in the push or on the reach-round. 12-09 17:14 on the chair: a
# container that met the bar's side swung the door from 89 to 46 deg on the bar and came out of the hand. Offline
# (data/close_speed, the 12-09 door's height, 216 chair positions): 1.27 cm planned 78, 3 cm 50, 5 cm 14 (the push then
# at 0.725 m, a centimetre under the door's top)
HOLD_HANDLE_CLEAR_M = 0.03
HOLD_HANDLE_RAISE_M = 0.01  # the raise goes this far past the clearance: the push starts at the IK's pose, mm off


def shut_door_box(door, close=None, back_m=0.0):
    """The shut door with its handle as a box of cuRobo's world (arm_mount): along the cabinet front from the hinge to
    the free edge, from SHUT_BOX_IN_M behind the front plane to HANDLE_OUT_M in front of it, over the height the look
    saw. Wherever the handle is on the door, it is inside. `door` is the look's, in the mount where the push started;
    with the push's `close`, the box is moved into the mount where the base is now (it drove during the push: 13 cm at
    the twin's park 039, which left a box built in the look's frame 13 cm behind the handle). `back_m`: the box slid
    this far into the fridge (the move home's retry, _go_home)."""
    shut = np.asarray(door["shut"], float)[:2]
    shut = shut / np.linalg.norm(shut)
    out = np.asarray(door["front_n"], float)[:2]
    out = out / np.linalg.norm(out)  # the cabinet front's outward normal, toward the chair
    hinge = np.asarray(door["hinge"], float)[:2]
    on_front = hinge - out * float((hinge - np.asarray(door["front_c"], float)[:2]) @ out)  # the hinge on the plane
    centre = on_front + shut * DOOR_WIDTH_M / 2 + out * ((HANDLE_OUT_M - SHUT_BOX_IN_M) / 2 - back_m)
    z0, z1 = door["z"]
    c = np.array([centre[0], centre[1], (z0 + z1) / 2])
    yaw = math.atan2(shut[1], shut[0])
    if close is not None:  # the look's mount -> the room -> the mount now
        Rm, pm = close.mount_pose()
        c = Rm.T @ (close.R0 @ c + close.p0 - pm)
        yaw += math.atan2(close.R0[1, 0], close.R0[0, 0]) - math.atan2(Rm[1, 0], Rm[0, 0])
    return {
        "name": "door_shut",
        "position": [float(c[0]), float(c[1]), float(c[2])],
        "rpy_deg": [0.0, 0.0, math.degrees(yaw)],
        "dims": [DOOR_WIDTH_M, HANDLE_OUT_M + SHUT_BOX_IN_M, float(z1 - z0)],
    }


def slab(door, alpha_deg):
    """The door open alpha_deg as a box (an obstacle dict, as door_box): from the hinge to the free edge, from the back
    skin to the front face (door_points' slab without its margins), over the height the look saw."""
    th = math.radians(math.copysign(alpha_deg, door["open_deg"]))
    c, s = math.cos(-th), math.sin(-th)
    d = np.array([[c, -s], [s, c]]) @ door["shut"]
    perp = np.array([-d[1], d[0]])
    opened = door["E"] - door["H"]
    front_side = math.copysign(1.0, np.array([-opened[1], opened[0]]) @ door["n"][:2])
    centre = door["hinge"] + d * DOOR_WIDTH_M / 2 + front_side * perp * (-DOOR_BACK_M / 2)
    z0, z1 = door["z"]
    return {
        "name": "door_slab",
        "position": [float(centre[0]), float(centre[1]), float(z0 + z1) / 2],
        "rpy_deg": [0.0, 0.0, math.degrees(math.atan2(d[1], d[0]))],
        "dims": [DOOR_WIDTH_M, -DOOR_BACK_M, float(z1 - z0)],
    }


def _door_meets(door, pts):
    """body_angle_deg's: the door's angle (deg) at which its back skin meets the first of `pts` (N, 3), and how far out
    from the hinge that point is (m); (open_deg, nan) if it meets none."""
    v = np.asarray(pts, float)[:, :2] - door["hinge"]
    sh = door["shut"]
    raw = np.degrees(np.arctan2(v[:, 0] * sh[1] - v[:, 1] * sh[0], v @ sh)) * math.copysign(1, door["open_deg"])
    a = np.where((raw < 0.0) & (raw > -90.0), 0.0, raw)
    r = np.linalg.norm(v, axis=1)
    met = np.flatnonzero((r >= -DOOR_BACK_M) & (r <= DOOR_WIDTH_M + 0.02) & (a >= 0.0))
    if not len(met):
        return abs(float(door["open_deg"])), math.nan
    first = met[np.argmin(raw[met])]
    return float(min(abs(door["open_deg"]), a[first])), float(r[first])


def body_angle_deg(door, pts):
    """How far open (deg) the door is once its back skin has met the first of `pts` (N, 3) it reaches: hand_angle_deg
    for many points (those from the door's thickness to its width out from the hinge, on the door's side of shut or
    up to 90 deg past it), the smallest. A point past the shut plane has shut the door (0), as hand_angle_deg clips it:
    a sweep's step can carry a point from just short of shut to just past it. Further round than 90 deg past shut is
    behind the hinge, where the angle wraps: not met. Nor is a point within the door's thickness (-DOOR_BACK_M) of the
    pin: that is inside the slab or the hinge corner (a collision, for the clearance checks), and its angle about the
    pin jumps tens of degrees for a few millimetres' move."""
    return _door_meets(door, pts)[0]


def container_gap(door, alpha_deg, centres, with_door=True):
    """How far (m) the container centred at `centres` (N, 3) comes to the cabinet front (its plane, upright, where the
    look saw it beside the door's span: front_span; over the span the door itself is what is there) and, with
    `with_door`, to the door open alpha_deg: the smallest gap."""
    from . import close_door as cd
    from . import constants as F

    centres = np.atleast_2d(np.asarray(centres, float))
    r = F.CONTAINER_M / 2
    n = np.array([door["front_n"][0], door["front_n"][1], 0.0])
    along = (centres[:, :2] - door["H"]) @ door["shut"]
    lo, hi = door.get("front_span", (-math.inf, math.inf))
    beside = (along >= lo - r) & (along <= hi + r) & ((along <= 0.0) | (along >= DOOR_WIDTH_M))
    gap = math.inf
    if beside.any():
        gap = float(((centres[beside] - np.asarray(door["front_c"], float)) @ (n / np.linalg.norm(n))).min() - r)
    if with_door:
        gap = min(gap, float(cd._box_gaps(centres[:, None, :], slab(door, alpha_deg)).min() - r))
    return gap


def container_handle_gap(door, centres):
    """How far (m) the container centred at `centres` (N, 3) comes to the handle (HOLD_HANDLE_SPAN_M round the hinge
    axis, HOLD_HANDLE_Z_M high): above or below its band, where the container is within its span; inf where it never is
    (negative: the container overlaps the band there)."""
    from . import constants as F

    cs = np.atleast_2d(np.asarray(centres, float))
    r = F.CONTAINER_M / 2
    rho = np.linalg.norm(cs[:, :2] - np.asarray(door["hinge"], float)[:2], axis=1)
    lo, hi = HOLD_HANDLE_SPAN_M
    within = (rho + r + HOLD_HANDLE_CLEAR_M > lo) & (rho - r - HOLD_HANDLE_CLEAR_M < hi)
    if not within.any():
        return math.inf
    z = cs[within, 2]
    z_lo, z_hi = HOLD_HANDLE_Z_M
    return float(np.maximum(z_lo - (z + r), (z - r) - z_hi).min())


def arm_gap(fk, q, box, shift=0.0):
    """How far (m) the arm at joints `q` -- its links as capsules CLOSE_ARM_RADIUS_M thick, from the shoulder, less what
    is within HOLD_ARM_SKIP_M of the hand's box -- is from `box`, the arm `shift` forward (the base's drive)."""
    from . import close_door as cd
    from . import constants as F

    pts = fk.joint_points(q)[1:]
    samples = np.vstack(
        [
            a + (b - a) * np.linspace(0.0, 1.0, max(2, int(np.ceil(np.linalg.norm(b - a) / 0.03)) + 1))[:, None]
            for a, b in zip(pts[:-1], pts[1:], strict=True)
        ]
    )
    pos, quat = fk.pose(q)
    local = R.from_quat(quat).inv().apply(samples - pos)
    grow = HOLD_ARM_SKIP_M + F.CLOSE_ARM_RADIUS_M
    lo = np.array([b[0] for b in F.HAND_BOX_TOOL_M]) - grow
    hi = np.array([b[1] for b in F.HAND_BOX_TOOL_M]) + grow
    keep = ~np.all((local >= lo) & (local <= hi), axis=1)
    if not keep.any():
        return math.inf
    return cd._box_gap(samples[keep] + [shift, 0.0, 0.0], box) - F.CLOSE_ARM_RADIUS_M


def holding_prepushes(door, fk, q0, quat0, z=CONTACT_Z_M, skipped=None):
    """The holding pre-pushes (plan_prepush's dict, the turn `yaw` (deg) and `push_by`: "hand" or "container"), one per
    turn of the hand about vertical that works: HOLD_YAWS_DEG in order, those whose hand meets the door first, then
    those whose container does. Each has IK (every turn's solved in one batch: ik_many) and leaves the container clear
    of the cabinet front and the arm clear of the open door there. `skipped` (yaw -> why) collects the rest."""
    from . import close_door as cd
    from . import constants as F

    rot_d = door["F"][:3, :3]
    ax = (door["H"] - door["E"]) / np.linalg.norm(door["H"] - door["E"])
    n_hand = len(cd.body_points(np.zeros(3), [0.0, 0.0, 0.0, 1.0], False))
    skipped = {} if skipped is None else skipped
    cands = {"hand": [], "container": []}
    for yaw in HOLD_YAWS_DEG:
        quat = (R.from_euler("z", yaw, degrees=True) * R.from_quat(quat0)).as_quat()
        offsets = cd.body_points(np.zeros(3), quat, True)
        local = offsets @ rot_d  # in the door's frame: x in from the free edge, y off the back skin
        hand_y, cont_y = local[:n_hand, 1].min(), local[n_hand:, 1].min()
        near = local[local[:, 1] < min(hand_y, cont_y) + 0.01]  # what meets the door: the hand's face or the sphere
        pre = np.eye(4)
        pre[:3, :3] = R.from_quat(quat).as_matrix()
        pre[:3, 3] = door["F"][:3, 3] + rot_d @ [HOLD_CONTACT_IN_M - near[:, 0].mean(), PRE_M - near[:, 1].min(), 0]
        bottom = cd.container_centre(np.zeros(3), quat)[2] - F.CONTAINER_M / 2  # below the tool
        pre[2, 3] = max(z, HOLD_HANDLE_Z_M[1] + HOLD_HANDLE_CLEAR_M + HOLD_HANDLE_RAISE_M - bottom)
        by = "hand" if cont_y >= hand_y + F.CONTAINER_CLEARANCE_M else "container"
        cands[by].append((by, yaw, quat, offsets, pre))
    ordered = cands["hand"] + cands["container"]
    joints = ik_many(fk, [c[4] for c in ordered], q0)
    for (by, yaw, quat, offsets, pre), q in zip(ordered, joints, strict=True):
        if q is None:
            skipped[yaw] = f"{by} pushing: no IK"
            continue
        centre = cd.container_centre(pre[:3, 3], quat)
        if container_gap(door, abs(door["open_deg"]), centre, by == "hand") < F.CONTAINER_CLEARANCE_M:
            skipped[yaw] = f"{by} pushing: the container against the door or the cabinet front"
            continue
        if arm_gap(fk, q, slab(door, abs(door["open_deg"]))) < 0.0:
            skipped[yaw] = f"{by} pushing: the arm through the door"
            continue
        wp = pre[:3, 3].copy()
        # all of the hand and the container HOLD_BODY_PAST_M past the free edge, and the tool WAYPOINT_PAST_M
        past = max(WAYPOINT_PAST_M, HOLD_BODY_PAST_M + float((offsets[:, :2] @ ax).max()))
        wp[:2] -= ax * (float((pre[:2, 3] - door["E"]) @ ax) + past)
        yield {"pre": pre, "pre_q": q, "waypoint": wp, "quat": quat, "yaw": float(yaw), "push_by": by}


def holding_line(door, start, quat):
    """The holding push's line from `start` (the tool, at `quat`), aimed so that whatever of the hand or the container
    meets the door last, as it shuts, does so HOLD_SEAT_R_M out from the hinge, and ending there (the seat: the door
    shut, body_angle_deg, every HOLD_STEP_M as push_clearance sweeps it). plan_line aims the tool at that point: right
    for the empty hand; holding, what meets the door may be well to one side of the tool (the container's centre is
    CONTAINER_CENTRE_TOOL_M out along it). The aim moves along the fridge front by the miss, a few times, and the one
    that came nearest is kept. Returns (goal, length, how far out from the hinge the door is met at the seat (m): nan
    when the door doesn't shut on the line)."""
    from . import close_door as cd

    sh = door["shut"]
    out, best = DOOR_WIDTH_M / 2, None
    for _ in range(HOLD_AIM_TRIES):
        aim = np.array([*(door["H"] + sh * out), start[2]])
        L = float(np.linalg.norm(aim - start))
        u = (aim - start) / L
        seat = None
        for s in np.arange(0.0, L + EXT_M + 1e-9, HOLD_STEP_M):
            alpha, r = _door_meets(door, cd.body_points(start + u * s, quat, True))
            if alpha <= 0.5:
                seat = (start + u * s, float(s), r)
                break
        if seat is None:
            return best or (aim, L, math.nan)
        miss = HOLD_SEAT_R_M - seat[2]
        if best is None or abs(miss) < abs(HOLD_SEAT_R_M - best[2]):
            best = seat
        if abs(miss) < HOLD_AIM_TOL_M:
            break
        out = float(np.clip(out + miss, 0.0, DOOR_WIDTH_M))
    return best


def push_clearance(fk, door, q_pre, start, goal, quat, base_m, ext=EXT_M, with_door=True):
    """The push, holding the container, checked in the room at its start (where its line is fixed): every HOLD_STEP_M
    along the line (+ ext; the base base_m forward by the seat, as reach), the door swung by whatever of the hand or the
    container it meets, until it is shut. Returns (the container's smallest gap to the cabinet front and, `with_door`
    (the hand pushes), to the door; the arm's smallest gap to the door; the container's smallest gap to the handle:
    container_handle_gap; m) or None where IK fails before the door is shut."""
    from . import close_door as cd

    L = float(np.linalg.norm(goal - start))
    u = (goal - start) / L
    q, quat = np.asarray(q_pre, float), np.asarray(quat, float)
    c_gap = a_gap = h_gap = math.inf
    for s in np.arange(0.0, L + ext + 1e-9, HOLD_STEP_M):
        dx = base_m * min(1.0, s / max(L - SEAT_M, 1e-6))
        p = start + u * s
        sol, ok = fk.ik_batch((p - [dx, 0.0, 0.0])[None], quat[None], q[None], iters=60)
        if not ok[0]:
            return None
        q = sol[0]
        alpha = body_angle_deg(door, cd.body_points(p, quat, True))
        c_gap = min(c_gap, container_gap(door, alpha, cd.container_centre(p, quat), with_door))
        h_gap = min(h_gap, container_handle_gap(door, cd.container_centre(p, quat)))
        a_gap = min(a_gap, arm_gap(fk, q, slab(door, alpha), dx))
        if alpha <= 0.5:  # shut: the hand holds there (the seat)
            break
    return c_gap, a_gap, h_gap


def plan_reach_round(arm, fk, pre, q0, arm_speed):
    """The holding reach-round: two level legs (plan_to_pose, HOLD_LEVEL: the container stays upright) to the waypoint
    and the pre-push, blended (WAYPOINT_BLEND_M), at arm_speed; nothing moves. Checked: the tilt within
    CLOSE_MAX_TILT_DEG of where it starts. Up to HOLD_PLAN_TRIES plans. Returns (Plan, None) or (None, why)."""
    from capability_engine.arm_messages import HOLD_LEVEL

    from . import close_door as cd
    from . import constants as F

    quat0 = fk.pose(np.asarray(q0, float))[1]
    why = "not planned"
    for _ in range(HOLD_PLAN_TRIES):
        legs, q = [], [float(x) for x in q0]
        for target in (pre["waypoint"], pre["pre"][:3, 3]):
            leg = arm.plan_to_pose(target, pre["quat"], q, hold=HOLD_LEVEL)
            if not leg.success:
                break
            legs.append(leg)
            q = [float(x) for x in leg.q[-1]]
        if len(legs) < 2:
            why = f"no level plan to the {'waypoint' if not legs else 'pre-push'}: {leg.message[:120]}"
            continue
        plan = arm.blend(
            legs,
            [WAYPOINT_BLEND_M],
            speed_scale=[arm_speed] * 2,
            hold=[HOLD_LEVEL] * 2,
            hold_orientation=[pre["quat"]] * 2,
        )
        if not plan.success:
            why = f"the blend failed: {plan.message[:120]}"
            continue
        tilt = cd.max_tilt_deg(fk, np.asarray(plan.q), quat0)
        if tilt > F.CLOSE_MAX_TILT_DEG:
            why = f"it tilts the hand {tilt:.1f} deg"
            continue
        return plan, None
    return None, why


def route_container_gap(fk, door, qs):
    """The container's smallest gaps (m) over joints `qs` (a planned route): (to the open door and the cabinet front, to
    the handle: container_handle_gap)."""
    from . import close_door as cd

    qs = np.asarray(qs, float)
    pos, quats = fk.poses(qs[:: max(1, len(qs) // 60)])
    centres = [cd.container_centre(p, q) for p, q in zip(pos, quats, strict=True)]
    return container_gap(door, abs(door["open_deg"]), centres), container_handle_gap(door, centres)


# -- the push ------------------------------------------------------------------------------------------------------
class Trapezoid:
    """The base's commanded speed: up at BASE_ACCEL to v, on, and down so it has covered dist."""

    def __init__(self, dist, v, accel=BASE_ACCEL):
        self.dist = dist
        self.v = min(v, math.sqrt(dist * accel)) if dist > 0 else 0.0
        self.a = accel
        self.t_ramp = self.v / accel if self.v else 0.0
        self.t_end = (dist / self.v + self.t_ramp) if self.v else 0.0

    def speed(self, t):
        if t <= 0 or t >= self.t_end:
            return 0.0
        return min(self.v, self.a * t, self.a * (self.t_end - t))

    def travel(self, t):
        """Distance consumed by the commanded profile through time t."""
        t = min(max(t, 0.0), self.t_end)
        if t <= self.t_ramp:
            return 0.5 * self.a * t**2
        distance = self.v * (t - 0.5 * self.t_ramp)
        return distance - 0.5 * self.a * max(0.0, t - (self.t_end - self.t_ramp)) ** 2

    def time_to(self, dist):
        """When the profile has covered dist (in its ramp)."""
        return math.sqrt(2 * dist / self.a)


def _hand_cruise(seat, profile):
    """Cruise speed that brings the hand to the seat near the end of the profile."""
    left = profile.t_end - profile.time_to(MOVED_M)
    return min(V_CAP, seat / max(left, 1e-3))


class BaseEstimate:
    """The base's 2D pose (odom frame), smooth: the commanded profile, delayed by the measured start-up lag and lagged
    TAU_PLANT, run forward, pulled onto (latency-corrected) odometry with TAU_POS / TAU_YAW."""

    def __init__(self, x, y, h):
        self.x, self.y, self.h, self.v = x, y, h, 0.0

    def step(self, v_model, odom, odom_age, dt=DT):
        """v_model: the model's forward speed now; odom (x, y, yaw), odom_age (s since it was measured); dt (s) since
        the last step. Returns the estimate's forward speed (m/s)."""
        self.v += (v_model - self.v) * dt / (TAU_PLANT + dt)
        ox = odom[0] + self.v * math.cos(self.h) * odom_age
        oy = odom[1] + self.v * math.sin(self.h) * odom_age
        dx = self.v * math.cos(self.h) * dt + (ox - self.x) * dt / TAU_POS
        dy = self.v * math.sin(self.h) * dt + (oy - self.y) * dt / TAU_POS
        self.x, self.y = self.x + dx, self.y + dy
        self.h += math.remainder(odom[2] - self.h, 2 * math.pi) * dt / TAU_YAW
        return (dx * math.cos(self.h) + dy * math.sin(self.h)) / dt


def _rot_z(h):
    c, s = math.cos(h), math.sin(h)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Close:
    """The push, one tick at a time (tick()), no I/O: the loop (stream_close) or a test feeds it.

    The line (start -> goal, arm_mount at the start, + EXT_M) and the tool's orientation are fixed in the room at the
    base's pose when made. With base_m the base drives that far at base_speed (a Trapezoid); the hand waits until
    odometry shows the base moving (MOVED_M), then goes at the speed that reaches the seat as the base ends."""

    def __init__(
        self,
        fk,
        start,
        goal,
        quat,
        odom,
        base_m,
        base_speed,
        force_stop,
        hold_force=None,
        base_cap=None,
        contact_within=None,
        door=None,
    ):
        self.fk, self.force_stop, self.goal = fk, force_stop, np.asarray(goal, float)
        self.contact_within = contact_within  # contact counts only this close to the seat (None: anywhere)
        self.door = door  # the look's door: the chair's clearance from it is checked every tick (none: not checked)
        self.base_stop = None  # why the base stopped before the hand ended (the chair's clearance)
        # The base cruises on past base_m (which only times the hand) until contact or the line's end; base_cap stops it
        # if neither comes.
        self.base_cap = base_m if base_cap is None else max(base_cap, base_m)
        self.hold_force = force_stop if hold_force is None else hold_force
        self.hold, self.touch, self.base_done = (
            None,
            0,
            False,
        )  # why the hand holds its room position (contact or the line's end)
        self.est = BaseEstimate(*odom)
        self.odom0 = odom
        self.base = Trapezoid(base_m, base_speed) if base_m > 0 else None
        self.anchor(start, quat)
        self.t_cmd = None  # when the base was first commanded
        self.t_prev = None  # the last tick's time
        self.lag = None  # the base's start-up lag (s), once it moved
        self.moving = self.base is None
        self.s_cmd = self.v = 0.0
        self.f0, self.over, self.prog, self.why = None, 0, None, None
        self.still_at, self.still_t = None, None  # odometry's last move of over STILL_M, and when
        self.backed_off = False  # the hand backed BACK_OFF_M off the door after contact, in the stream
        self.trace = []

    def anchor(self, start, quat):
        """The line from `start` (arm_mount, the base where odom0 has it) to the goal, the tool's orientation `quat`
        held, both fixed in the room. stream_close calls it again once the impedance has settled the arm."""
        x0, y0, h0 = self.odom0
        R0 = self.R0 = _rot_z(h0)  # the mount at the start (the look's frame) in the room: R0, p0
        self.quat_o = R.from_quat(quat)
        self.p0 = np.array([x0, y0, 0.0]) + R0 @ M_IN_BASE
        self.start_o, self.u_o = R0 @ start + self.p0, R0 @ ((self.goal - start) / np.linalg.norm(self.goal - start))
        self.rot_o = R.from_matrix(R0) * self.quat_o
        self.L_seat = float(np.linalg.norm(self.goal - start)) - SEAT_M
        self.L = self.L_seat + SEAT_M + EXT_M
        self.v_hand = _hand_cruise(self.L_seat, self.base) if self.base else V_CAP

    def _near_seat(self, s):
        return self.contact_within is None or s >= self.L_seat + SEAT_M - self.contact_within

    def mount_pose(self):
        R_ = _rot_z(self.est.h)
        return R_, np.array([self.est.x, self.est.y, 0.0]) + R_ @ M_IN_BASE

    def tick(self, now, odom, odom_age, q, force):
        """One tick (DT nominal; it steps by the time since the last): odom (x, y, yaw) and its age (s), joints q, the
        tool's force (3,). Returns (qd (7,), base forward speed to command). Sets self.why when it should stop (then qd
        holds the hand and the base is zero)."""
        if self.t_cmd is None:
            self.t_cmd = now
        dt = DT if self.t_prev is None else min(max(now - self.t_prev, 1e-3), DT_MAX)
        self.t_prev = now
        if self.prog is None:
            self.prog = (now, 0.0)
        x0, y0, h0 = self.odom0
        sb = (odom[0] - x0) * math.cos(h0) + (odom[1] - y0) * math.sin(h0)
        if self.still_at is None or math.hypot(odom[0] - self.still_at[0], odom[1] - self.still_at[1]) > STILL_M:
            self.still_at, self.still_t = (odom[0], odom[1]), now
        if not self.moving and sb > MOVED_M:
            self.moving = True
            self.lag = now - self.t_cmd - self.base.time_to(MOVED_M)
            self.prog = (now, self.prog[1])
        if self.base and (self.hold is not None or sb >= self.base_cap):
            self.base_done = True  # the arm has the door shut (contact or line end), or the cap: zero twists from now
        v_model = (
            min(self.base.v, self.base.a * (now - self.t_cmd - self.lag))
            if (self.base and self.lag is not None)
            else 0.0
        )
        if self.why or self.base_done:
            v_model = 0.0
        vb = self.est.step(v_model, odom, odom_age, dt)
        Rm, pm = self.mount_pose()
        pos, quat = self.fk.pose(q)
        f = np.asarray(force, float)
        self.f0 = f.copy() if self.f0 is None else self.f0
        fmag = float(np.linalg.norm(f - self.f0))
        s = float((Rm @ pos + pm - self.start_o) @ self.u_o)
        if self.door is not None and self.base and not self.base_done:
            # the chair's clearance from the door where the hand has it now (the plan's frame: the mount at odom0),
            # the base CLEAR_STOP_S further on: the plan's check assumed the hand on time and stopped at base_m
            hand = _rot_z(h0).T @ (Rm @ pos + pm - self.p0)
            if not _chair_clear_at(self.door, hand, sb + max(vb, 0.0) * CLEAR_STOP_S):
                self.base_done, self.base_stop = True, f"chair clearance at {100 * sb:.1f} cm of base travel"
        if not self.why:
            self.over = self.over + 1 if fmag > self.force_stop else 0
            self.touch = self.touch + 1 if fmag > self.hold_force else 0
            if self.over >= 5:
                # after the hold (the door seated) a force stop still stops, and says the door seated first
                self.why = f"force {fmag:.1f} N" if self.hold is None else f"{self.hold}, then force {fmag:.1f} N"
            elif (
                self.hold is None and self.moving and ((self.touch >= 3 and self._near_seat(s)) or s >= self.L - 0.005)
            ):
                # contact: stop pushing at once and hold where the hand is, in the room, while the base finishes
                self.hold = f"contact {fmag:.1f} N" if self.touch >= 3 else "line end"
                self.s_cmd, self.t_hold = min(self.s_cmd, s), now
                self.s_back = self.s_cmd - BACK_OFF_M
            elif self.hold is not None:
                ended = self.base is None or self.base_done
                self.backed_off = self.backed_off or (self.s_cmd <= self.s_back and s <= self.s_back + 0.01)
                if (ended and abs(self.est.v) < 0.003 and self.backed_off) or now - self.t_hold > HOLD_MAX_S:
                    self.why = self.hold
            elif s > self.prog[1] + 0.005:
                self.prog = (now, s)
            elif self.moving and now - self.prog[0] > 3.0:
                self.why = f"no progress at {100 * s:.1f} cm"
            elif not self.moving and now - self.t_cmd > 6.0:
                self.why = "the base did not move in 6 s"
            if self.why:
                self.s_cmd = min(self.s_cmd, s)
        if self.moving and not self.why and self.hold is None:
            v_to = self.v_hand if s < self.L_seat else min(self.v_hand, V_SEAT)
            self.v = min(v_to, self.v + HAND_ACCEL * dt)
            self.s_cmd = min(self.s_cmd + self.v * dt, s + LEAD_M, self.L)
        elif self.hold is not None and not self.why and self.s_cmd > self.s_back:
            # off the door: straight back along the line, in the room, while the base stops
            self.v = -V_BACK
            self.s_cmd = max(self.s_cmd - V_BACK * dt, self.s_back)
        else:
            self.v = 0.0
        target = Rm.T @ (self.start_o + self.u_o * self.s_cmd - pm)
        err = target - pos
        if np.linalg.norm(err) > EMAX + LEAD_M and not self.why:
            self.why = f"tracking error {100 * np.linalg.norm(err):.1f} cm"
            self.s_cmd = s
        u_m = Rm.T @ self.u_o
        base_v = np.array([vb, 0.0, 0.0])  # the room's speed past the mount is -base_v
        lin = self.v * u_m * (self.s_cmd < self.L) - base_v + KP * err
        room = float((lin + base_v) @ u_m)  # the hand's commanded room speed along the line: never back
        if room < 0 and (self.hold is None or self.why):  # never back off the door, but in the back-off after contact
            lin -= room * u_m
        lin = np.clip(lin, -0.25, 0.25)
        ang = np.clip(KR * ((R.from_matrix(Rm.T) * self.rot_o) * R.from_quat(quat).inv()).as_rotvec(), -0.3, 0.3)
        Jq = self.fk.jacobian(q)[:6]
        qd = np.clip(Jq.T @ np.linalg.solve(Jq @ Jq.T + 1e-4 * np.eye(6), np.r_[lin, ang]), -QD_MAX, QD_MAX)
        cmd = 0.0
        if self.base and not self.why and not self.base_done:
            if self.lag is None:  # ramp up and hold cruise until it has moved (12-03: ~1.2 s start-up)
                cmd = min(self.base.v, self.base.a * (now - self.t_cmd))
            else:  # then cruise on until the arm has the door shut
                cmd = v_model
        if (self.why or (self.hold is not None and self.backed_off)) and cmd == 0.0 and now - self.still_t >= STILL_S:
            # Stopped (or holding, backed off the seat) with the base still: the mount is the room now, so the hand
            # holds still on the arm. Holding the room position through the estimate would move it as the estimate
            # settles onto odometry: in the twin (12-08) its 4-6 mm settling pushed the container 2 mm on into the
            # shut door.
            qd = np.zeros(7)
        self.trace.append(
            (now, s, self.s_cmd, fmag, sb, vb, self.est.x, self.est.y, self.est.h, *odom, cmd, *pos, *target, *lin)
        )
        return qd, cmd


def seated(why, seat_gap_m):
    """Whether the push ended on the shut door: SEATED_ENDS anywhere (contact counts only near the seat with the
    container, Close.contact_within), SEATED_NEAR within SEATED_WITHIN_M of the seat. `seat_gap_m`: how far short of
    the seat the hand's furthest point along the line was (negative: past it)."""
    why = str(why or "")
    return why.startswith(SEATED_ENDS) or (why.startswith(SEATED_NEAR) and seat_gap_m <= SEATED_WITHIN_M)


TRACE_HEADER = (
    "t,s,s_cmd,force,base_s,base_v_est,est_x,est_y,est_yaw,odom_x,odom_y,odom_yaw,base_cmd,"
    "x,y,z,tx,ty,tz,lin_x,lin_y,lin_z"
)


def odom_pose(msg):
    p, o = msg.pose.pose.position, msg.pose.pose.orientation
    return p.x, p.y, math.atan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y * o.y + o.z * o.z))


def stream_close(arm, base, close, clock=time, paused=lambda: False):
    """Run `close` on a joint_velocity_impedance stream: a tick every DT until it stops, then hold while the base
    stops (up to 3 s). The base is commanded every 5th tick (20 Hz) and zeroed at the end. Returns close.why."""
    from capability_engine import BaseError

    with arm.stream("joint_velocity_impedance", gains=GAINS, timeout_s=0.2) as stream:
        for _ in range(round(SETTLE_S / DT)):  # the impedance takes the arm's weight (it sags ~15 mm): then anchor
            stream.send(np.zeros(7))
            clock.sleep(DT)
        close.anchor(*close.fk.pose(np.asarray(arm.joint_states().position, float)))
        k, stopping, last_stamp, odom_t = 0, None, None, clock.monotonic()
        try:
            while True:
                if paused():
                    # A resumed stream would have skipped part of the time-based base profile.
                    raise BaseError("the coordinated close was paused")
                now = clock.monotonic()
                msg = base.odometry()
                stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
                if stamp != last_stamp:
                    last_stamp, odom_t = stamp, now
                js, ee = arm.joint_states(), arm.ee_state()
                if max(float(js.age_s), float(ee.age_s)) > 0.2 and not close.why:
                    close.why = "stale arm state"
                qd, vb = close.tick(now, odom_pose(msg), now - odom_t, np.asarray(js.position, float), ee.force[:3])
                stream.send(qd)
                if close.why:
                    stopping = stopping or now
                    base.stop()
                    if (abs(close.est.v) < 0.003 and now - stopping > 0.5) or now - stopping > 3.0:
                        break
                elif k % 5 == 0:
                    if arm.control_status().estopped:
                        raise BaseError("the arm is e-stopped: base stopped")
                    if close.base_done:
                        base.stop()  # zero twists in AUTONOMOUS until the task ends (keep_still), not DISABLE
                    else:
                        base.send_twist(vb, 0.0)  # BaseError once the MIB left AUTONOMOUS (a joystick touch)
                k += 1
                clock.sleep(max(0.0, DT - (clock.monotonic() - now)))
        finally:
            base.stop()
        for _ in range(5):
            stream.send(np.zeros(7))
            clock.sleep(DT)
    return close.why


# The empty-hand reach-round is planned and run by the driver (go_to_ee_poses). cuRobo sometimes rejects the path it
# just solved in its own post-check (LIBRARY_VALIDATION_FAILED: a joint's velocity or acceleration a little over its
# limit: 2 of ~260 twin closes and 1 of 120 bench placements on 12-10; the bench one planned 4 of 4 times when run
# again, the twin's park 001 on its next run). With the arm still where it was, one more try is safe: the same world,
# the same targets.
REACH_RETRIES = 1
UNMOVED_RAD = math.radians(0.5)  # every joint within this of where it started: the arm never left


def _retryable(why):
    return "VALIDATION" in why or "post-validation" in why


def reach_round(arm, targets, retries=REACH_RETRIES):
    """go_to_ee_poses(targets), tried again (up to `retries`) when the planner refused it and the arm never moved.
    Raises dc.Refused when it doesn't get there."""
    from capability_engine import ArmError

    from fridge_hook._door import common as dc

    q0 = np.asarray(arm.joint_states().position, float)
    for attempt in range(retries + 1):
        try:
            if arm.go_to_ee_poses(targets):
                return
            why = "no plan"
        except ArmError as e:
            why = str(e)
        moved = float(np.max(np.abs(np.asarray(arm.joint_states().position, float) - q0)))
        if attempt < retries and moved < UNMOVED_RAD and (why == "no plan" or _retryable(why)):
            dc.say(f"close_base: the reach-round was refused before the arm moved ({why}); planning it again")
            continue
        if moved < UNMOVED_RAD:
            raise dc.Refused(f"no plan for the reach around the door ({why}); the arm didn't move")
        raise dc.Refused(f"the arm stopped during the reach around the door ({why})")


def _holding_try(arm, fk, door, q0, pre, base_max_m, base_speed, arm_speed):
    """One turn of the hand (holding_prepushes' `pre`): (why it fails, None), or (None, (start, goal, length, base
    distance, reach, the reach-round's Plan, push gaps, route gap, route handle gap, seat radius))."""
    from . import constants as F

    start = fk.pose(pre["pre_q"])[0]
    goal, length, seat_r = holding_line(door, start, pre["quat"])  # ends where the door shuts: the seat
    if length <= SEAT_M:
        return f"the line is only {100 * length:.1f} cm", None
    if seat_r < HOLD_SEAT_MIN_R_M:
        return f"the {pre['push_by']} meets the door {100 * seat_r:.1f} cm from the hinge as it shuts", None
    if not chair_clear(door, start, goal, 0.0):
        return "the chair inside the door's clearance", None
    distance = base_distance(door, start, goal, base_max_m, base_speed)
    reachable = reach(fk, pre["pre_q"], start, goal, pre["quat"], distance)
    if reachable < length:
        return f"reach {100 * reachable:.1f} cm of {100 * length:.1f}", None
    gaps = push_clearance(
        fk, door, pre["pre_q"], start, goal, pre["quat"], distance, with_door=pre["push_by"] == "hand"
    )
    if gaps is None:
        return "no IK along the push", None
    if gaps[0] < F.CONTAINER_CLEARANCE_M:
        return f"the container {100 * gaps[0]:.1f} cm from the cabinet front (or the door) in the push", None
    if gaps[1] < 0.0:
        return f"the arm {100 * -gaps[1]:.1f} cm into the door in the push", None
    if gaps[2] < HOLD_HANDLE_CLEAR_M:
        return f"the container {100 * gaps[2]:.1f} cm from the handle in the push", None
    route, failed = plan_reach_round(arm, fk, pre, q0, arm_speed)
    if route is None:
        return f"reach-round: {failed}", None
    gap, h_route = route_container_gap(fk, door, route.q)
    if gap < F.CONTAINER_CLEARANCE_M:
        return f"reach-round: the container {100 * gap:.1f} cm from the door or the cabinet", None
    if h_route < HOLD_HANDLE_CLEAR_M:
        return f"reach-round: the container {100 * h_route:.1f} cm from the handle", None
    return None, (start, goal, length, distance, reachable, route, gaps, gap, h_route, seat_r)


def _holding_plan(arm, fk, door, q0, quat0, push_z_m, base_max_m, base_speed, arm_speed, ctx, report, view=None):
    """The holding close's plan: the first turn of the hand (holding_prepushes) whose line, chair clearance, reach and
    push clearance (push_clearance) pass and whose level reach-round plans and keeps the container clear (planned with
    the door in cuRobo's world). Returns (pre, start, goal, length, base distance, reach, the reach-round's Plan);
    raises Refused naming why each turn failed. `view` (the UI's planning view, or None) is shown each turn's route:
    refused, then the chosen one."""
    from fridge_hook._door import common as dc

    view = view or NO_VIEW
    why, skipped = {}, {}
    for option, pre in enumerate(holding_prepushes(door, fk, q0, quat0, push_z_m, skipped), 1):
        ctx.checkpoint()
        yaw = pre["yaw"]
        failed, found = _holding_try(arm, fk, door, q0, pre, base_max_m, base_speed, arm_speed)
        if found is None:
            why[yaw] = failed
            view.leg(route_points(fk, q0, pre), False)
            dc.say(f"close_base: option {option} declined (the hand turned {yaw:+.0f} deg): {failed}")
            continue
        start, goal, length, distance, reachable, route, gaps, gap, h_route, seat_r = found
        view.leg(route_points(fk, q0, pre, start, goal, route), True)
        report.update(
            hand_yaw_deg=yaw,
            push_by=pre["push_by"],
            push_z_m=float(start[2]),
            seat_r_m=None if math.isnan(seat_r) else seat_r,
            push_container_gap_m=gaps[0],
            push_arm_gap_m=gaps[1],
            route_container_gap_m=gap,
            push_handle_gap_m=None if math.isinf(gaps[2]) else gaps[2],
            route_handle_gap_m=None if math.isinf(h_route) else h_route,
        )
        dc.say(
            f"close_base holding the container: the hand turned {yaw:+.0f} deg (level), the {pre['push_by']} pushes at "
            f"z {start[2]:.3f}; container gap "
            f"{100 * gaps[0]:.1f} cm in the push, {100 * gap:.1f} cm on the reach-round; arm gap {100 * gaps[1]:.1f} cm"
        )
        return pre, start, goal, length, distance, reachable, route
    report["holding_refusals"] = {f"{k:+.0f}": v for k, v in {**skipped, **why}.items()}
    tried = "; ".join(f"{k:+.0f} deg: {v}" for k, v in list(why.items())[:6]) or "no turn of the hand placed it"
    raise dc.Refused(f"no level close holding the container ({tried})")


def route_points(fk, q0, pre, start=None, goal=None, route=None, samples=24):
    """The tool's way for the UI's planning view, in the arm's base frame: the reach-round (the planned route's tool
    points, `samples` of them; without one, from where the tool is through the waypoint to the pre-push), then the push
    line from `start` to `goal` (when known)."""
    if route is not None and len(route.q):
        q = np.asarray(route.q, float)
        points = [fk.pose(q[i])[0] for i in np.unique(np.linspace(0, len(q) - 1, samples).round().astype(int))]
    else:
        points = [fk.pose(np.asarray(q0, float))[0], pre["waypoint"], pre["pre"][:3, 3]]
    if start is not None and goal is not None:
        points += [start, goal]
    return [np.asarray(p, float)[:3] for p in points]


def view_door(door, z):
    """The door as the UI's planning view takes a look (UiView.on_look's det), in the arm's base frame at height `z`:
    its free edge (the view's ring: where the hand reaches round), its face normal and its hinge-side line on the
    cabinet front."""
    return {
        "handle": np.array([*door["E"], z]),
        "normal": np.asarray(door["n"], float),
        "hinge": np.array([*door["H"], z]),
    }


class _NoView:
    """No planning view: its hooks do nothing."""

    def on_look(self, *args):
        pass

    def leg(self, points, ok):
        pass


NO_VIEW = _NoView()


def shut_box_front(door, close=None):
    """The shut door's box's outer face (toward the chair: HANDLE_OUT_M off the cabinet front) as (a point on it
    (2,), its outward normal (2,)) in arm_mount; with the push's `close`, in the mount where the base is now
    (shut_door_box)."""
    out = np.asarray(door["front_n"], float)[:2]
    out = out / np.linalg.norm(out)
    hinge = np.asarray(door["hinge"], float)[:2]
    face = hinge - out * float((hinge - np.asarray(door["front_c"], float)[:2]) @ out) + out * HANDLE_OUT_M
    p, n = np.r_[face, 0.0], np.r_[out, 0.0]
    if close is not None:
        Rm, pm = close.mount_pose()
        p, n = Rm.T @ (close.R0 @ p + close.p0 - pm), Rm.T @ (close.R0 @ n)
    return p[:2], n[:2] / np.linalg.norm(n[:2])


def _go_home(arm, fk, world, door, close, arm_speed):
    """After the push, always home: the hand backs straight out along the cabinet front's normal until the tool point
    is HOME_CLEAR_M off the front (the box's own face, wherever the push ended), then the home preset with the shut
    door and its handle in the planner. A start cuRobo finds inside that box (the look's error: the arm just moved
    there freely) slides the box back by the depth (up to SHUT_SLIDE_MAX_MM), or backs the hand HOME_BACK_STEP_M
    further; after HOME_TRIES, home without the box (the hand is then well clear of the handle). Returns None once
    home; raises dc.Refused (or the arm's ArmError: an abort, an e-stop) if the arm doesn't get there."""
    from capability_engine import ArmError

    from fridge_hook._door import common as dc

    def back_off(by, why):
        world.push([], f"close_base: {why}, no door (the hand is at it)")
        pos, quat = fk.pose(np.asarray(arm.joint_states().position, float))
        face, out = shut_box_front(door, close)
        step = min(HOME_BACK_MAX_M, by(float((pos[:2] - face) @ out)))
        if step <= 0.005:
            return
        if not arm.go_to_ee_pose(pos + np.r_[out * step, 0.0], quat, speed_scale=arm_speed):
            dc.say(f"close_base: couldn't back {100 * step:.0f} cm off the door ({why}); home from here")

    back_off(lambda off: HOME_CLEAR_M - HANDLE_OUT_M - off, "backing clear of the handle")
    back = 0.0
    for _ in range(HOME_TRIES):
        world.push(
            [shut_door_box(door, close, back_m=back)],
            "close_base: home, round the shut door and its handle"
            + (f" (its box {100 * back:.1f} cm further in)" if back else ""),
        )
        try:
            if arm.go_to_preset("home", speed_scale=arm_speed):
                return None
            raise dc.Refused("the arm stopped on the way home")
        except ArmError as e:
            inside = start_inside_mm(str(e), "door_shut")
            if inside is None:
                raise
            dc.say(f"close_base: home refused, the arm's start {inside:.0f} mm inside the shut door's box")
        if inside <= SHUT_SLIDE_MAX_MM:
            back += inside / 1000.0 + SHUT_SLIDE_PAD_M  # the box is the look's: slid back until the arm is clear
        else:
            back_off(lambda off: HOME_BACK_STEP_M, "backing further off the door")
    world.push([], "close_base: home without the shut door's box (the hand is clear of the handle)")
    if not arm.go_to_preset("home", speed_scale=arm_speed):
        raise dc.Refused("the arm stopped on the way home")
    return None


# The move home's start check (12-10 10 pm, robot): after a close that shut the door and the straight back-off, cuRobo
# refused the home preset, "start collides with fridge_hook_door_shut (11 mm)" -- the box built from the scene look sat
# 11 mm into an arm that had just moved there freely. Slid back by that much and SHUT_SLIDE_PAD_M more, it is planned
# again; a start deeper than SHUT_SLIDE_MAX_MM in the box backs the hand further off instead (_go_home).
SHUT_SLIDE_PAD_M = 0.015
SHUT_SLIDE_MAX_MM = 40.0


def start_inside_mm(message, box):
    """How deep (mm) the arm's start stands in world box `box` by a planner refusal's message, or None."""
    import re

    if "START_STATE_WORLD_COLLISION" not in message:
        return None
    for name, depth in re.findall(r"([^,\[\]]+) \(([0-9.]+) mm\)", message.partition("start collides with ")[2]):
        if name.strip().endswith(box):
            return float(depth)
    return None


def run(
    node,
    ctx,
    fk,
    camera,
    execute,
    *,
    base_speed,
    base_max_m,
    force_stop_n,
    hold_force_n,
    arm_speed,
    home,
    look_back_max_m,
    push_z_m,
    container=False,
    view=None,
):
    """Look, plan and optionally execute the coordinated close. Record the plan and the push trace. `container`: the
    hand holds the container (the node reads the gripper): the close keeps it upright and clear (holding_prepushes).
    `view`: the UI's planning view (close_view; None: none), shown the look and every route checked; it hears the
    steps through the lines said (dc.say, "close_base: ...")."""
    # Keep the geometry and controller importable without the driver or ROS.
    from capability_engine import ArmError
    from capability_engine.arm import HOLD_FIXED, PoseTarget

    from fridge_hook._door import common as dc

    from . import base_drive, motion
    from .kinematics import JOINTS

    arm, base = node.arm, node.base
    view = view or NO_VIEW
    base_drive.check(base, arm)
    base_cfg = {k: node.cfg[k] for k in base_drive.PARAMS}
    run_dir = None  # the plan, the push trace (dc.DEBUG_FILES) and the rosbag (motion.BAG): none of them, no folder
    if dc.DEBUG_FILES or motion.BAG is not None:
        run_dir = dc.RUNS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_close_base"
        if run_dir.exists():
            run_dir = run_dir.with_name(f"{datetime.now():%Y%m%d_%H%M%S_%f}_close_base")
        run_dir.mkdir(parents=True)
    report = {
        "executed": execute,
        "backed_m": 0.0,
        "container": bool(container),
        "runs_dir": str(dc.RUNS_DIR),
        "run_dir": str(run_dir or ""),
    }
    plan = {
        "settings": dict(
            base_speed=base_speed,
            base_max_m=base_max_m,
            force_stop_n=force_stop_n,
            hold_force_n=hold_force_n,
            push_z_m=push_z_m,
            arm_speed=arm_speed,
            home=home,
            look_back_max_m=look_back_max_m,
        )
    }
    close = None
    world = node._planner_world()
    still = threading.Event()

    def keep_still():
        """Zero twists at 20 Hz from the push to the end of the task (back-off and home included); end_action()
        DISABLEs after. 12-03: DISABLE right after the push still let the chair roll back 0.3-4 cm."""
        while not still.wait(0.05):
            try:
                base.stop()
            except Exception:
                return

    def move_chair(distance):
        node._drove = True  # the UI's Stopped and failure notices then say the wheelchair moved, and never retry
        return base_drive.move_chair(base, arm, ctx, distance, speed=base_speed, cfg=base_cfg, execute=execute)

    bag = motion._start_bag(run_dir) if run_dir is not None else None
    try:
        backed = 0.0
        back_budget = look_back_max_m
        while True:
            ctx.checkpoint()
            dc.say("close_base: looking at the open door (scene camera)")
            try:
                frame = camera.grab()
            except RuntimeError as e:
                raise dc.Refused(str(e)) from e
            transform = frame["base_T_cam"]
            if transform is None:
                raise dc.Refused("no transform from the scene camera to the arm mount")
            points, pixels = cloud(frame)
            door = find_door(fit_planes(points, transform[:3, 3]))
            if door is None:
                raise dc.Refused("could not find the fridge door and cabinet front in the scene camera")
            cut = door_cut_off(pixels, door["idx"], frame["depth_mm"].shape)
            step = min(LOOK_BACK_STEP_M, look_back_max_m - backed, back_budget)
            plan.update(door={k: v for k, v in door.items() if k != "idx"}, cut_off=cut)
            if not cut or step < base_cfg["base_tolerance"]:
                break
            if not execute:
                report["would_back_m"] = step
                ctx.progress("close_base", 25.0, f"Would back up {100 * step:.0f} cm to see the full door")
                break
            backed += move_chair(step)
            back_budget -= step
            report["backed_m"] = backed

        ctx.checkpoint()
        dc.say(f"close_base: planning round the door (open {door['open_deg']:.0f} deg)")
        view.on_look(frame, "scene", 1, view_door(door, push_z_m), None)
        t_plan = time.monotonic()
        q0 = np.asarray(arm.joint_states().position, float)
        if container:
            quat0 = fk.pose(q0)[1]
            pre = next(holding_prepushes(door, fk, q0, quat0, push_z_m), None)
        else:
            pre = plan_prepush(door, fk, q0, push_z_m)
        if pre is None and backed > 0.0:
            for forward in [*np.arange(0.02, backed, 0.02), backed]:
                ctx.checkpoint()
                ahead = shifted(door, forward)
                if container:
                    found = next(holding_prepushes(ahead, fk, q0, quat0, push_z_m), None) is not None
                else:
                    found = plan_prepush(ahead, fk, q0, push_z_m) is not None
                if found:  # move_chair: + backs away from the fridge, so forward is negative (#105 had it backing)
                    moved = -move_chair(-forward)
                    report["backed_m"] -= moved
                    door = shifted(door, moved)
                    if container:
                        pre = next(holding_prepushes(door, fk, q0, quat0, push_z_m), None)
                    else:
                        pre = plan_prepush(door, fk, q0, push_z_m)
                    break
        if pre is None:
            raise dc.Refused("move the chair closer")

        ctx.checkpoint()
        route = None
        if container:  # the first turn of the hand whose push and reach-round pass (holding_prepushes)
            world.push([door_box(door)], "close_base: the reach-round, the door as the look saw it")
            reach_speed = min(arm_speed, REACH_SPEED)
            pre, start, goal, length, distance, reachable, route = _holding_plan(
                arm, fk, door, q0, quat0, push_z_m, base_max_m, base_speed, reach_speed, ctx, report, view
            )
        else:
            start = fk.pose(pre["pre_q"])[0]
            goal, length = plan_line(door, start)
            refused = None
            if length <= SEAT_M:
                refused = f"the planned close line is only {100 * length:.1f} cm"
            elif not chair_clear(door, start, goal, 0.0):
                refused = "the chair is inside the planned door clearance; move the chair back"
            if refused is not None:
                view.leg(route_points(fk, q0, pre, start, goal), False)
                raise dc.Refused(refused)
            distance = base_distance(door, start, goal, base_max_m, base_speed)
            reachable = reach(fk, pre["pre_q"], start, goal, pre["quat"], distance)
            view.leg(route_points(fk, q0, pre, start, goal), reachable >= length)
        plan.update(door={k: v for k, v in door.items() if k != "idx"}, **pre, start=start, goal=goal)
        report.update(base_m=distance, line_m=length, reach_m=reachable, plan_s=round(time.monotonic() - t_plan, 2))
        if reachable < length:
            raise dc.Refused(f"reach {100 * reachable:.1f} cm is short of the {100 * length:.1f} cm close line")
        summary = f"Close line {100 * length:.1f} cm with {100 * distance:.1f} cm of forward base travel"
        if container:
            summary += f", holding the container (the hand turned {pre['yaw']:+.0f} deg, level)"
        dc.say(f"close_base: plan: {summary}")
        if not execute:
            report["why"] = "dry run"
            ctx.progress("close_base", 100.0, summary)
            return report

        ctx.progress("close_base", 50.0, summary)
        ctx.checkpoint()
        dc.say("close_base: reaching round the door")
        if container:  # the checked level reach-round (planned at REACH_SPEED), run as planned
            points = [(float(t), q, qd) for t, q, qd in zip(route.t, route.q, route.qd, strict=True)]
            if arm.execute_joint_trajectory(list(JOINTS), points).error_code != 0:
                raise dc.Refused("the arm stopped during the reach around the door")
        else:
            world.push([door_box(door)], "close_base: the reach-round, the door as the look saw it")
            reach_speed = min(arm_speed, REACH_SPEED)
            reach_round(
                arm,
                [
                    PoseTarget(pre["waypoint"], pre["quat"], blend_radius=WAYPOINT_BLEND_M, speed_scale=reach_speed),
                    PoseTarget(pre["pre"][:3, 3], pre["quat"], speed_scale=reach_speed),
                ],
            )
        world.push([], "close_base: the push, the back-off and home, no door (the hand is on it)")
        ctx.checkpoint()
        actual, quat = fk.pose(np.asarray(arm.joint_states().position, float))
        offset = np.linalg.norm(actual - pre["pre"][:3, 3])
        if offset > 0.02:
            raise dc.Refused(f"the tool is {100 * offset:.1f} cm from the planned pre-push pose")
        if not chair_clear(door, actual, goal, distance, base_speed):
            raise dc.Refused("the actual pre-push pose does not give the planned chair clearance")
        base.request_mode("autonomous", profile=node.cfg["base_profile"])
        close = Close(
            fk,
            actual,
            goal,
            quat,
            odom_pose(base.odometry()),
            distance,
            base_speed,
            force_stop_n,
            hold_force_n,
            base_cap=base_max_m,
            contact_within=HOLD_CONTACT_WITHIN_M if container else None,
            door=door,
        )
        node._drove = True
        dc.say("close_base: pushing the door shut, the wheelchair driving forward")
        with node._contact_expected(execute, "close_base"):  # the push, and the back-off off the door it pressed on
            why = stream_close(arm, base, close, paused=ctx.paused)
            threading.Thread(target=keep_still, daemon=True).start()
            report["why"] = why
            report["base_travel_m"] = close.trace[-1][4]
            report["base_stop"] = close.base_stop
            report["backed_off"] = close.backed_off
            # from the hand's furthest point along the line: the trace ends after the back-off off the door
            report["seat_gap_m"] = round(close.L_seat + SEAT_M - max(row[1] for row in close.trace), 4)
            report["seated"] = seated(why, report["seat_gap_m"])
            go_home = home and why.startswith(("contact", "force", "line end", "no progress"))
            if go_home and not close.backed_off:  # a push that ended without its own back-off off the door
                ctx.checkpoint()
                pos, quat = fk.pose(np.asarray(arm.joint_states().position, float))
                mount_rot, _ = close.mount_pose()
                back = pos - BACK_OFF_M * (mount_rot.T @ close.u_o)
                hold = {"orientation_hold": HOLD_FIXED} if container else {}  # the container stays upright
                try:
                    if not arm.go_to_ee_pose(back, quat, speed_scale=arm_speed, **hold):
                        raise dc.Refused("the arm stopped during the back-off")
                except (dc.Refused, ArmError) as e:
                    if not report["seated"]:
                        raise
                    dc.say(f"close_base: the door is shut, but the arm stopped backing off it: {e}")
                    report["home"] = f"not taken: the arm stopped backing off the shut door ({e}); it stays there"
                    report["arm_not_home"] = f"the arm stopped backing off the shut door: {e}"
                    go_home = False
        if go_home and container:
            report["home"] = "not taken: the container is in the hand (a joint move would tip it); the arm stays"
        elif go_home:
            ctx.checkpoint()
            dc.say("close_base: moving the arm back home")
            try:
                _go_home(arm, fk, world, door, close, arm_speed)
            except (dc.Refused, ArmError) as e:
                if not report["seated"]:
                    raise
                # the door is shut but the arm isn't home: the node fails the goal with arm_not_home (not
                # recoverable: the orchestrator must not go on as if the arm were home); the UI says the door shut
                dc.say(f"close_base: the door is shut, but the arm stopped on the way home: {e}")
                report["home"] = f"stopped on the way home ({e}); the arm stays where it stopped"
                report["arm_not_home"] = f"the arm stopped on the way home: {e}"
        ctx.progress("close_base", 100.0, why)
        return report
    except Exception as error:
        plan["error"] = str(error)
        raise
    finally:
        still.set()
        try:
            if dc.DEBUG_FILES:
                plan.update(report)
                (run_dir / "plan.json").write_text(json.dumps(plan, indent=2, default=lambda a: a.tolist()) + "\n")
                with (run_dir / "close.csv").open("w") as trace:
                    trace.write(TRACE_HEADER + "\n")
                    if close is not None:
                        csv.writer(trace).writerows(close.trace)
        except Exception as e:  # noqa: BLE001 -- a debug file must not fail the close or replace its outcome
            dc.say(f"  (close_base: could not write its plan and trace: {e!r})")
        finally:
            try:
                world.clear()
            finally:
                motion._stop_bag(bag)
