"""Action `close_base`: close the fridge door with the arm and the wheelchair base together (the 12-02 chair runs).

One look with the scene camera (vertical planes: the door and the cabinet front), backing the chair up first until the
whole door is in its image; then the hand reaches round the door's free end to its inner side (one blended motion), and
pushes it shut along a straight line to the middle of the fridge front while the base drives forward, as far as the
chair's front stays clear of the door and the cabinet (the hand stays on its room-fixed line throughout); then the hand
backs off and the arm goes home.

The push (Close): a joint-velocity impedance stream at 100 Hz. The line is fixed in the room through the base's pose,
taken from a smooth estimate (BaseEstimate: the commanded base profile, delayed by the base's measured start-up lag, run
forward and pulled slowly onto odometry), not from raw odometry: the 12-02 runs, on raw odometry, swung the hand's room
speed between -5 and +15 cm/s and lurched it when the base stopped. The base drives a trapezoid (BASE_ACCEL) to its
distance and is not corrected after. The hand's room speed along the line never goes negative (the correction may only
slow it), so it never backs off the door. Stops: force over force_stop_n for 50 ms (the door seated), the line's end,
no progress, a tracking error, stale state, the MIB leaving AUTONOMOUS (BaseError).
"""

import math
import time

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
WAYPOINT_PAST_M = 0.12  # the reach-round passes this far beyond the free edge
WAYPOINT_BLEND_M = 0.06
# the chair's outline in arm_mount (x forward, y left), from the twin's chair boxes (casters, footrest), and the
# clearance kept from it to the door and the cabinet while the base drives
CHAIR_X = (-0.97, 0.27)
CHAIR_Y = (-0.64, 0.06)
CHAIR_MARGIN_M = 0.08
# the push's joint impedance (the 12-01 chair pull's stiff set) and its lead cap
KQ = [400.0, 400.0, 400.0, 400.0, 60.0, 60.0, 60.0]
GAINS = {"kq": KQ, "zeta": 1.0, "torque_limit": [39.0, 39.0, 39.0, 39.0, 9.0, 9.0, 9.0]}
LEAD_M = 0.014
SEAT_M, V_SEAT, V_CAP = 0.05, 0.02, 0.08  # the last SEAT_M before the seat at V_SEAT; the hand never over V_CAP
EXT_M = 0.12  # the line goes on past the fridge front: it ends on the force stop
BACK_OFF_M = 0.06

DT = 0.01
HAND_ACCEL = 0.15  # m/s^2
BASE_ACCEL = 0.04  # m/s^2, the base's commanded trapezoid
MOVED_M = 0.005  # the base has started once odometry shows this
TAU_POS, TAU_YAW = 0.5, 1.5  # s: the estimate's pull onto odometry (position, heading)
TAU_PLANT = 0.25  # s: the base's lag behind its command
KP, KR, QD_MAX, EMAX = 2.0, 1.5, 0.4, 0.04
M_IN_BASE = np.array([0.6017, 0.2817, 0.502])  # base_link -> arm_mount (static, no rotation)

# goal settings (the action's schema) -> default
SETTINGS = {
    "base_speed": 0.06,  # m/s, the base's cruise
    "base_max_m": 0.40,  # the base never drives further than this in the push
    "force_stop_n": 12.0,
    "arm_speed": 0.5,  # speed_scale of the reach-round, the back-off and home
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
            inl = left & (np.abs((P - s3[0]) @ (nn / nl)) < 0.012)
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < 800:
            break
        ids = np.flatnonzero(best)
        Q = P[ids]
        c0 = Q.mean(0)
        nn = _facing(np.linalg.svd(Q - c0)[2][2], cam_pos - c0)
        ax = _across(nn)
        a = (Q - c0) @ ax
        o = np.argsort(a)
        ids = ids[max(np.split(o, np.flatnonzero(np.diff(a[o]) > 0.08) + 1), key=len)]
        Q = P[ids]
        c0 = Q.mean(0)
        nn = _facing(np.linalg.svd(Q - c0)[2][2], cam_pos - c0)
        ax = _across(nn)
        a0, a1 = np.percentile((Q - c0) @ ax, [1, 99])
        z0, z1 = np.percentile(Q[:, 2], [1, 99])
        rect = [[*(c0 + ax * a)[:2], z] for a, z in ((a0, z0), (a1, z0), (a1, z1), (a0, z1))]
        planes.append(
            {"normal": nn, "centre": c0, "width": a1 - a0, "z": (z0, z1), "rect": np.array(rect), "idx": ids}
        )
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
    open_deg, shut (the closed door's direction from H along the front), front_c / front_n, z, F (door_frame).
    None when either is missing."""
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


def plan_prepush(door, fk, q0):
    """The pre-push (the touch re-applied to this door, PRE_M off its back skin) and the reach-round waypoint past the
    free edge. Returns {pre (4x4), pre_q, waypoint (3,), quat} or None if the pre-push has no IK."""
    contact = door["F"] @ CONTACT_IN_DOOR
    contact[2, 3] = CONTACT_Z_M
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
    t, w = np.meshgrid(np.linspace(0, DOOR_WIDTH_M + 0.02, 24), np.linspace(-0.08, 0.08, 5))
    return door["hinge"] + t.reshape(-1, 1) * d + w.reshape(-1, 1) * perp


def hand_angle_deg(door, p):
    """How far open (deg) the door is when its inner side touches the hand at p (2D)."""
    v = np.asarray(p[:2]) - door["hinge"]
    sh = door["shut"]
    a = math.degrees(math.atan2(v[0] * sh[1] - v[1] * sh[0], v @ sh)) * math.copysign(1, door["open_deg"])
    return float(np.clip(a, 0.0, abs(door["open_deg"])))


def chair_clear(door, start, goal, base_m):
    """Whether the chair, driving base_m forward while the hand pushes from start to goal (both in step: base f*base_m
    when the hand is at f of the line), keeps CHAIR_MARGIN_M from the door (no more open than the hand lets it be) and
    from the cabinet front."""
    x0, x1 = CHAIR_X[0] - CHAIR_MARGIN_M, CHAIR_X[1] + CHAIR_MARGIN_M
    y0, y1 = CHAIR_Y[0] - CHAIR_MARGIN_M, CHAIR_Y[1] + CHAIR_MARGIN_M
    corners = np.array([[x1, y0], [x1, y1]])
    for f in np.linspace(0, 1, 26):
        dx = f * base_m
        pts = door_points(door, hand_angle_deg(door, start + f * (goal - start)))
        if np.any((pts[:, 0] > x0 + dx) & (pts[:, 0] < x1 + dx) & (pts[:, 1] > y0) & (pts[:, 1] < y1)):
            return False
        inside = (np.c_[corners + [dx, 0.0], np.zeros(2)] - door["front_c"]) @ door["front_n"]
        if np.any(inside > 0 if door["front_n"][0] > 0 else inside < 0):  # past the cabinet front
            return False
    return True


def base_distance(door, start, goal, base_max):
    """The furthest the base may drive (2 cm steps, up to base_max) with chair_clear."""
    best = 0.0
    for d in np.arange(0.0, base_max + 1e-9, 0.02):
        if not chair_clear(door, start, goal, d):
            break
        best = float(d)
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


# -- the push ------------------------------------------------------------------------------------------------------
class Trapezoid:
    """The base's commanded speed: up at BASE_ACCEL to v, on, and down so it has covered dist."""

    def __init__(self, dist, v, accel=BASE_ACCEL):
        self.v = min(v, math.sqrt(dist * accel)) if dist > 0 else 0.0
        self.a = accel
        self.t_ramp = self.v / accel if self.v else 0.0
        self.t_end = (dist / self.v + self.t_ramp) if self.v else 0.0

    def speed(self, t):
        if t <= 0 or t >= self.t_end:
            return 0.0
        return min(self.v, self.a * t, self.a * (self.t_end - t))

    def time_to(self, dist):
        """When the profile has covered dist (in its ramp)."""
        return math.sqrt(2 * dist / self.a)


class BaseEstimate:
    """The base's 2D pose (odom frame), smooth: the commanded profile, delayed by the measured start-up lag and lagged
    TAU_PLANT, run forward, pulled onto (latency-corrected) odometry with TAU_POS / TAU_YAW."""

    def __init__(self, x, y, h):
        self.x, self.y, self.h, self.v = x, y, h, 0.0

    def step(self, v_model, odom, odom_age):
        """v_model: the model's forward speed now; odom (x, y, yaw), odom_age (s since it was measured). Returns the
        estimate's forward speed (m/s)."""
        self.v += (v_model - self.v) * DT / (TAU_PLANT + DT)
        ox = odom[0] + self.v * math.cos(self.h) * odom_age
        oy = odom[1] + self.v * math.sin(self.h) * odom_age
        dx = self.v * math.cos(self.h) * DT + (ox - self.x) * DT / TAU_POS
        dy = self.v * math.sin(self.h) * DT + (oy - self.y) * DT / TAU_POS
        self.x, self.y = self.x + dx, self.y + dy
        self.h += math.remainder(odom[2] - self.h, 2 * math.pi) * DT / TAU_YAW
        return dx * math.cos(self.h) + dy * math.sin(self.h)


def _rot_z(h):
    c, s = math.cos(h), math.sin(h)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Close:
    """The push, one tick at a time (tick()), no I/O: the loop (stream_close) or a test feeds it.

    The line (start -> goal, arm_mount at the start, + EXT_M) and the tool's orientation are fixed in the room at the
    base's pose when made. With base_m the base drives that far at base_speed (a Trapezoid); the hand waits until
    odometry shows the base moving (MOVED_M), then goes at the speed that reaches the seat as the base ends."""

    def __init__(self, fk, start, goal, quat, odom, base_m, base_speed, force_stop):
        self.fk, self.quat_o, self.force_stop = fk, R.from_quat(quat), force_stop
        self.est = BaseEstimate(*odom)
        x0, y0, h0 = odom
        R0 = _rot_z(h0)
        self.p0 = np.array([x0, y0, 0.0]) + R0 @ M_IN_BASE
        self.start_o, self.u_o = R0 @ start + self.p0, R0 @ ((goal - start) / np.linalg.norm(goal - start))
        self.rot_o = R.from_matrix(R0) * self.quat_o
        self.L_seat = float(np.linalg.norm(goal - start)) - SEAT_M
        self.L = self.L_seat + SEAT_M + EXT_M
        self.base = Trapezoid(base_m, base_speed) if base_m > 0 else None
        self.odom0 = odom
        self.v_hand = V_CAP
        if self.base:  # the hand's run from the base's first MOVED_M to the seat takes what the base has left
            left = self.base.t_end - self.base.time_to(MOVED_M)
            self.v_hand = min(V_CAP, self.L_seat / max(left, 1e-3))
        self.t_cmd = None  # when the base was first commanded
        self.lag = None  # the base's start-up lag (s), once it moved
        self.moving = self.base is None
        self.s_cmd = self.v = 0.0
        self.f0, self.over, self.prog, self.why = None, 0, None, None
        self.trace = []

    def mount_pose(self):
        R_ = _rot_z(self.est.h)
        return R_, np.array([self.est.x, self.est.y, 0.0]) + R_ @ M_IN_BASE

    def tick(self, now, odom, odom_age, q, force):
        """One DT: odom (x, y, yaw) and its age (s), joints q, the tool's force (3,). Returns (qd (7,), base forward
        speed to command). Sets self.why when it should stop (then qd holds the hand and the base is zero)."""
        if self.t_cmd is None:
            self.t_cmd = now
        if self.prog is None:
            self.prog = (now, 0.0)
        x0, y0, h0 = self.odom0
        sb = (odom[0] - x0) * math.cos(h0) + (odom[1] - y0) * math.sin(h0)
        if not self.moving and abs(sb) > MOVED_M:
            self.moving = True
            self.lag = now - self.t_cmd - self.base.time_to(MOVED_M)
            self.prog = (now, self.prog[1])
        v_model = self.base.speed(now - self.t_cmd - self.lag) if (self.base and self.lag is not None) else 0.0
        if self.why:
            v_model = 0.0
        vb = self.est.step(v_model, odom, odom_age)
        Rm, pm = self.mount_pose()
        pos, quat = self.fk.pose(q)
        f = np.asarray(force, float)
        self.f0 = f.copy() if self.f0 is None else self.f0
        fmag = float(np.linalg.norm(f - self.f0))
        s = float((Rm @ pos + pm - self.start_o) @ self.u_o)
        if not self.why:
            self.over = self.over + 1 if fmag > self.force_stop else 0
            if self.over >= 5:
                self.why = f"force {fmag:.1f} N"
            elif s >= self.L - 0.005:
                self.why = "line end"
            elif s > self.prog[1] + 0.005:
                self.prog = (now, s)
            elif self.moving and now - self.prog[0] > 3.0:
                self.why = f"no progress at {100 * s:.1f} cm"
            elif not self.moving and now - self.t_cmd > 6.0:
                self.why = "the base did not move in 6 s"
            if self.why:
                self.s_cmd = min(self.s_cmd, s)
        if self.moving and not self.why:
            v_to = self.v_hand if s < self.L_seat else min(self.v_hand, V_SEAT)
            self.v = min(v_to, self.v + HAND_ACCEL * DT)
            self.s_cmd = min(self.s_cmd + self.v * DT, s + LEAD_M, self.L)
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
        if room < 0:
            lin -= room * u_m
        lin = np.clip(lin, -0.15, 0.15)
        ang = np.clip(KR * ((R.from_matrix(Rm.T) * self.rot_o) * R.from_quat(quat).inv()).as_rotvec(), -0.3, 0.3)
        Jq = self.fk.jacobian(q)[:6]
        qd = np.clip(Jq.T @ np.linalg.solve(Jq @ Jq.T + 1e-4 * np.eye(6), np.r_[lin, ang]), -QD_MAX, QD_MAX)
        cmd = 0.0
        if self.base and not self.why:
            cmd = self.base.speed(now - self.t_cmd)
            if self.lag is None and now - self.t_cmd >= self.base.t_ramp:  # hold cruise until it has moved
                cmd = self.base.v
        self.trace.append(
            (now, s, self.s_cmd, fmag, sb, vb, self.est.x, self.est.y, self.est.h, *odom, cmd, *pos, *target, *lin)
        )
        return qd, cmd


TRACE_HEADER = (
    "t,s,s_cmd,force,base_s,base_v_est,est_x,est_y,est_yaw,odom_x,odom_y,odom_yaw,base_cmd,"
    "x,y,z,tx,ty,tz,lin_x,lin_y,lin_z"
)


def odom_pose(msg):
    p, o = msg.pose.pose.position, msg.pose.pose.orientation
    return p.x, p.y, math.atan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y * o.y + o.z * o.z))


def stream_close(arm, base, close, clock=time):
    """Run `close` on a joint_velocity_impedance stream: a tick every DT until it stops, then hold while the base
    stops (up to 3 s). The base is commanded every 5th tick (20 Hz) and zeroed at the end. Returns close.why."""
    with arm.stream("joint_velocity_impedance", gains=GAINS, timeout_s=0.2) as stream:
        k, stopping, last_stamp, odom_t = 0, None, None, clock.monotonic()
        try:
            while True:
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
                    base.send_twist(vb, 0.0)  # BaseError once the MIB left AUTONOMOUS (a joystick touch)
                k += 1
                clock.sleep(max(0.0, DT - (clock.monotonic() - now)))
        finally:
            base.stop()
        for _ in range(5):
            stream.send(np.zeros(7))
            clock.sleep(DT)
    return close.why
