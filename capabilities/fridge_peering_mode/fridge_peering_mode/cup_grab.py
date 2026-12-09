"""Shelf view's cup: the RAMMP drinking task's handle grasp (rammp_drinking, run as a library).

The cup is the drinking task's (a white tumbler with black straps and a blue handle,
rammp-drinking docs/snorlax-site.md). It stands in the fridge with its handle pointing LEFT as
the user sees it, so the handle's window faces the arm (the drinking task's own layout:
drinking.mug.handle_to_axis_m [0, -0.0853, 0], the cup's axis 8.5 cm to the handle's right).

    detect   at the last look, one SAM 3 segmentation of the wrist camera with drinking's handle
             prompts (drinking.handle.prompts: "blue handle", ...). Masks whose points are not on a
             ring round the selected cup (the handle is 4-14 cm from its axis, between its bottom
             and its top) are dropped first: the blue bowl in the fridge, another cup's handle
             (on Snorlax the fork's stand is blue too; it is on the table, not in the fridge).
             What is left goes to rammp_drinking.handle.find unchanged: its mask scoring, the
             front face's plane, the window placed from its top bar and nearer post
             (handle.window_m, the window's measured 107 x 64 mm), its refusals.
    check    the handle's face turned at most grab_cup_turn_ok_deg from facing the arm (about
             the vertical, + anticlockwise from above), and the cup to its right: else "turn the
             cup so its handle points left".
    grasp    drinking's grasp poses (handle.grasp_poses: its offsets in the handle's frame, the
             tool levelled, roll 90; Snorlax's site values, SITE): the fingers closed to 0.9, a
             cuRobo plan to pre (14.5 cm in front of the window, 3.4 cm over its centre: no hover
             above it, the shelf over it is in the way), the straight line into the window at
             grab_cup_in_mps, the fingers opened (0.0, slowly) so their outer faces lock on the
             window's posts, the stop position judged by drinking's seat_verdict
             (drinking.grasp.seat), then straight up grab_cup_lift_m (a cm or two: the cup's
             bottom clears the shelf's lip; the chair backs it out, wheels first, as a can).
    checks   every in-fridge line (in, up) is planned by dense IK (microwave_grab's plan_line)
             and checked at true size (place_motion.Checker: the arm's and the 2F-85's meshes)
             against the fridge, the door and the shelves (PATH_CLEAR_M) with the fingers closed,
             and the line in also against the cup itself (an octagon round it: no contact). The
             plan to pre is cuRobo's, its world the fridge's boxes, the shelves and the cup. With
             a body check on the arm (move_guard.GuardedArm) the plan and both lines are checked
             against the user and the seat before anything moves.

Refusals (GrabRefused: nothing moved) say what to do; a failure after the arm moved (GrabFailed)
leaves the fingers closed and backed out of the handle where that is possible, the arm holding.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from .items import from_front, to_front
from .obstacles import _box, front_axes

# The drinking cup in use, measured (rammp-drinking docs/snorlax-site.md, 2026-12-07). Its heights
# are parameters (grab_cup_handle_above_bottom_m, grab_cup_height_m) with these as defaults.
# rammp-feeding's CAD (sim/assets/cad cup_*_upright, the twin's) is another cup: its window's
# centre 0.150, its lid 0.205, its straw's top 0.270 (docs/shelf_view.md, "The cup").
CUP_RADIUS_M = 0.0445
CUP_TOP_M = 0.170  # drinking.mug.height_m: the rim 0.144, the straw's end 0.164, plus 6 mm
HANDLE_ABOVE_BOTTOM_M = 0.058  # the window's centre (the handle point drinking's finder reports)
HANDLE_TO_AXIS_M = 0.0853  # drinking.mug.handle_to_axis_m [0, -0.0853, 0]: the axis to its right
STRAW_OUT_M = 0.127  # the straw's end from the axis, away from the handle (0.123; the CAD 0.127)
STRAW_THICK_M = 0.025  # the straw and its bracket across
# a mask is the cup's handle only when its points' median is this far from the cup's axis (level)
# and between its bottom and its top (+ HANDLE_RING_UP_M)
HANDLE_RING_M = (0.03, 0.15)
HANDLE_RING_UP_M = 0.03
# drinking's settings this grab runs with: Snorlax's site file (docs/snorlax-site.md, the values
# its 2026-12-07 picks ran with), over drinking's config/drinking.yaml
SITE = {
    "drinking.handle.window_m": [0.107, 0.064],
    "drinking.handle.inlier_m": 0.12,
    "drinking.grasp.pre_m": [0.0343, 0.0067, 0.145],
    "drinking.grasp.inside_bottom_m": [0.0343, 0.0067, 0.012],
    "drinking.grasp.inside_top_m": [0.0343, 0.0067, 0.012],
    "drinking.grasp.gripper_closed": 0.9,
    "drinking.grasp.open_speed": 0.2,
    "drinking.grasp.open_force": 0.2,
}
# rammp_feeding's state folder for the library (it reads its site file there): an empty one, so
# nothing of Snorlax's feeding site leaks in. RAMMP_* set only where the process has none.
STATE_DIR = "/tmp/fpm_drinking_state"
PATH_CLEAR_M = 0.01  # the true-size boxes (shelf_grab.PATH_CLEAR_M)
CUP_CLEAR_M = 0.0  # the closed fingers pass the cup's wall (by design: the window's post is 8.5 mm
#                   off it); the octagon is up to 8 % past the cylinder
LINE_SPEED_MAX = 1.0
LIFT_SPEED_MPS = 0.03
HELD_TOL = 0.05  # drinking.grasp.held_check.tol: the fingers this far from where they stopped
GRIP_FORCE = 0.2  # drinking.grasp.gripper_force (Snorlax)
GRIP_SPEED = 0.2


class _Libs(SimpleNamespace):
    """rammp_drinking's handle and pick_checks, its D(), microwave_grab's motion helpers."""


_LIBS = None


def drinking():
    """rammp_drinking (and rammp_feeding under it), loaded once for this process with SITE set on
    its config and the wrist camera's mount the identity: our adapter's tool pose IS the colour
    camera's optical frame (WristLook). ImportError when the libraries are not installed."""
    global _LIBS
    if _LIBS is not None:
        return _LIBS
    for k, v in (("RAMMP_STATE_DIR", STATE_DIR), ("RAMMP_NO_LOCAL", "1"), ("RAMMP_NO_DEV", "1")):
        os.environ.setdefault(k, v)
    from rammp_drinking import config, handle, pick_checks
    from rammp_feeding import scene

    for dotted, value in SITE.items():
        node = config.cfg
        *path, last = dotted.split(".")
        for part in path:
            node = node.setdefault(part, {})
        node[last] = value
    config.cfg["camera"]["mount"].update(
        camera_in_tool_m=[0.0, 0.0, 0.0], rotation_quat_xyzw=[0.0, 0.0, 0.0, 1.0]
    )
    scene.refresh_mount()
    _LIBS = _Libs(handle=handle, checks=pick_checks, D=config.D)
    return _LIBS


# ------------------------------------------------------------------ the cup's place (pure)


def cup_axis(item, front) -> np.ndarray:
    """The cup's axis at its bottom, in S: the item's centre (half its depth behind its face) down
    to its bottom."""
    q = to_front(front, np.asarray(item.center, dtype=float))
    return from_front(front, (q[0], q[1], float(item.bottom)))


def handle_height(cfg=None) -> float:
    """The window's centre over the cup's bottom (m): grab_cup_handle_above_bottom_m."""
    return float((cfg or {}).get("grab_cup_handle_above_bottom_m", HANDLE_ABOVE_BOTTOM_M))


def cup_height(cfg=None) -> float:
    """The cup's top, its straw's, over its bottom (m): grab_cup_height_m."""
    return float((cfg or {}).get("grab_cup_height_m", CUP_TOP_M))


def nominal_handle(item, front, psi_deg: float = 0.0, cfg=None):
    """drinking's Handle (p, R) where the scan's cup puts it, the handle pointing left: R's x up,
    y to the robot's left turned psi_deg, z out of the window toward the arm; the window's centre
    grab_cup_handle_above_bottom_m over the scan's bottom."""
    n, a, up = front_axes(front)
    c, s = math.cos(math.radians(psi_deg)), math.sin(math.radians(psi_deg))
    z = c * -n + s * -a
    R = np.column_stack([up, np.cross(z, up), z])
    p = cup_axis(item, front) + up * handle_height(cfg) + R[:, 1] * HANDLE_TO_AXIS_M
    return p, R


def handle_turn_deg(R, front) -> float:
    """How far the handle's window is turned from facing the arm (straight out of the fridge, -n),
    about the vertical, + anticlockwise from above (drinking's handle_turn_deg, on the fridge's
    normal instead of the arm's -x)."""
    n, a, _ = front_axes(front)
    z = np.asarray(R, dtype=float)[:, 2]
    return float(math.degrees(math.atan2(-float(z @ a), -float(z @ n))))


def grasp_point(item, front, cfg) -> np.ndarray:
    """Where the tool goes, the fingers in the window (drinking's inside_top offset on the nominal
    handle): the target the approach and Grab ready measure before the handle is seen."""
    p, R = nominal_handle(item, front, cfg=cfg)
    off = np.asarray(SITE["drinking.grasp.inside_top_m"], dtype=float)
    return p + R @ off


def headroom_need(cfg) -> float:
    """Room (m) the cup needs between its shelf and the next one's underside: its top (the
    straw's, grab_cup_height_m) lifted grab_cup_lift_m, plus grab_headroom_margin_m."""
    return cup_height(cfg) + float(cfg["grab_cup_lift_m"]) + float(cfg["grab_headroom_margin_m"])


def left_limit(front, cfg) -> tuple:
    """(lateral of what bounds the gripper on the handle's side, its name): the fridge's left wall's
    inside, or the open door's bins when the door is hinged left and they stand further in (open
    95 deg, its 10.7 cm bins reach 8.8 cm into the opening's left side; folded flat, none)."""
    hw = float(front["width"]) / 2.0
    inside = hw - float(cfg["obstacle_wall_m"])
    if cfg.get("door_hinge_side", "left") != "left":
        return inside, "the fridge's left wall"
    th = math.radians(float(cfg["door_open_deg"]))
    bins = float(cfg["door_depth_m"]) - float(cfg["door_pin_behind_face_m"])
    door = hw - max(0.0, bins * math.sin(th))
    if door < inside:
        return door, "the open door's bins"
    return inside, "the fridge's left wall"


def wall_room(item, front, cfg) -> str:
    """'' or why the gripper doesn't fit beside the cup: the handle (8.5 cm left of the axis) and
    the gripper round it (GRIPPER_HALF_M across) must keep PATH_CLEAR_M off the left wall or the
    open door's bins (left_limit); the cup's right side off the right wall. Geometry only: the
    true-size check decides."""
    _, a, _ = front_axes(front)
    lateral = float((cup_axis(item, front) - np.asarray(front["origin"], dtype=float)) @ a)
    left, what = left_limit(front, cfg)
    inside = float(front["width"]) / 2.0 - float(cfg["obstacle_wall_m"])
    room = left - (lateral + HANDLE_TO_AXIS_M + GRIPPER_HALF_M)
    if room < PATH_CLEAR_M:
        return (
            f"the cup's handle is {(left - lateral - HANDLE_TO_AXIS_M) * 100:.1f} cm from "
            f"{what}; the gripper beside it needs {(GRIPPER_HALF_M + PATH_CLEAR_M) * 100:.1f} cm: "
            f"move the cup {(PATH_CLEAR_M - room) * 100:.0f} cm to the right"
        )
    right = inside + lateral - CUP_RADIUS_M
    if right < PATH_CLEAR_M:
        return f"the cup is {right * 100:.1f} cm from the fridge's right wall"
    return ""


# how far left of the handle's centre the arm needs room (m) on its way in and out, for Grab
# ready's geometry: the closed fingers' links are 47 mm out from the tool axis (gen_1_5 at
# drinking's 0.9), cuRobo's spheres round them and its 20 mm padding further. Measured with the
# grab's own checks (feasible; docs/shelf_view.md, "The cup"), the 12-07 cup on the top shelf, door
# 95 deg: the cup's axis 3.5 cm right of centre clears at true size but cuRobo refuses every shape
# in front of the handle (its spheres 3 mm into the door's padding; 5 cm right: 12 of 20 mm; twin
# 12-08, f316e0a: GRAPH_FAIL, the goal on the door); 6 cm right is the first that passes. This
# puts PATH_CLEAR_M at 5.5 cm right (it was 0.075, the true size alone: 3.4 cm)
GRIPPER_HALF_M = 0.097


def cup_boxes(axis, R, top=CUP_TOP_M, name="cup", straw=None):
    """The round cup as four boxes turned 0 / 45 / 90 / 135 deg about its axis: their union holds
    the octagon round it (at most 8 % past the cylinder). `axis`: its bottom's centre; `top` its
    body's top. `straw` (its top over the bottom, above `top`): one more box from `top` to it,
    STRAW_OUT_M out from the axis away from the handle (R's -y)."""
    up = np.array([0.0, 0.0, 1.0])
    out = []
    for k in range(4):
        t = math.radians(45.0 * k)
        x = math.cos(t) * R[:, 1] + math.sin(t) * R[:, 2]
        x = x - float(x @ up) * up
        x /= np.linalg.norm(x)
        B = np.column_stack([x, np.cross(up, x), up])
        dims = (2 * CUP_RADIUS_M, 2 * CUP_RADIUS_M * math.tan(math.pi / 8), top)
        out.append(_box(f"{name}{k}", np.asarray(axis) + up * top / 2, B, dims))
    if straw is not None and straw > top:
        x = -np.asarray(R, dtype=float)[:, 1]
        x = x - float(x @ up) * up
        x /= np.linalg.norm(x)
        B = np.column_stack([x, np.cross(up, x), up])
        c = np.asarray(axis) + x * STRAW_OUT_M / 2 + up * (top + straw) / 2
        out.append(_box(f"{name}_straw", c, B, (STRAW_OUT_M, STRAW_THICK_M, straw - top)))
    return out


# ------------------------------------------------------------------ the handle (drinking's finder)


@dataclass
class WristLook:
    """One SAM 3 segmentation of the wrist camera, the arm still (arm_views.Scanner.segment)."""

    labels: np.ndarray  # SAM 3's label image (mask ids), the colour image's size
    dets: list  # [(mask_id, label, score, box)], box on the colour image
    depth_m: np.ndarray  # the median depth (m), registered to the colour camera, its own size
    K: np.ndarray  # colour intrinsics at the label image's size
    K_depth: np.ndarray  # the same camera at the depth image's size
    T_S_cam: np.ndarray  # the colour optical frame in S


class _Cam:
    def __init__(self, look):
        self._look = look

    def frame(self, after=None):
        return 0.0, None  # find() records the colour image only (record off: out None)

    def depth_median(self, n, since=None, wait_s=None):
        d = np.nan_to_num(np.asarray(self._look.depth_m, dtype=float), nan=0.0) * 1000.0
        return np.where(d > 0.0, d, 0.0)


class _Robot:
    """rammp_feeding's robot as handle.find uses it: one camera, SAM 3's masks of one look, those
    not on the cup's handle ring dropped (`keep`)."""

    def __init__(self, look, keep):
        self.cameras = {"camera": _Cam(look)}
        self._look, self._keep = look, keep

    def detect(self, camera, prompts, threshold):
        out = []
        for mid, label, score, box in self._look.dets:
            if float(score) < float(threshold):
                continue
            mask = np.asarray(self._look.labels) == int(mid)
            if self._keep(mask, label, score):
                out.append(SimpleNamespace(label=label, score=float(score), box=list(box),
                                           mask=mask))  # fmt: skip
        return out


class _Arm:
    """rammp_feeding's arm as handle.find uses it: q(), tool(q) (the camera's optical frame: the
    mount is the identity, drinking()) and cam (aligned depth: d2c the identity)."""

    def __init__(self, look):
        from rammp_feeding.camera import CameraModel, Intrinsics

        def intr(K, shape):
            return Intrinsics(float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]),
                              int(shape[1]), int(shape[0]))  # fmt: skip

        self._T = np.asarray(look.T_S_cam, dtype=float)
        self.cam = CameraModel(
            intr(look.K, np.shape(look.labels)),
            intr(look.K_depth, np.shape(look.depth_m)),
            np.eye(4),
        )

    def q(self):
        return None

    def tool(self, q=None):
        return self._T[:3, 3].copy(), self._T[:3, :3].copy()


def mask_centre(look, mask):
    """The median of the mask's depth points in S, or None (no depth under it)."""
    from .items import mask_points, resample_mask

    D = np.asarray(look.depth_m, dtype=float)
    mask = resample_mask(np.asarray(mask), D.shape)
    pts = mask_points(D, mask, look.K_depth, (0.1, 3.0), max_points=2000)
    if not len(pts):
        return None
    T = np.asarray(look.T_S_cam, dtype=float)
    return np.median(pts @ T[:3, :3].T + T[:3, 3], axis=0)


def on_ring(item, front, look, log):
    """keep(mask, label, score) for _Robot: the mask's points' median on the ring round the cup
    where its handle can be (HANDLE_RING_M from its axis, its bottom to its top + 3 cm)."""
    axis = cup_axis(item, front)
    top = float(item.size[2])

    def keep(mask, label, score):
        c = mask_centre(look, mask)
        if c is None:
            log(f"grab: SAM 3 {label!r} {score:.2f}: no depth under it, not the cup's handle")
            return False
        d = c - axis
        r, h = float(np.hypot(d[0], d[1])), float(d[2])
        if HANDLE_RING_M[0] <= r <= HANDLE_RING_M[1] and -0.01 <= h <= top + HANDLE_RING_UP_M:
            return True
        log(
            f"grab: SAM 3 {label!r} {score:.2f} at {np.round(c, 3).tolist()}: {r * 100:.0f} cm "
            f"from the cup's axis, {h * 100:.0f} cm over its bottom: not this cup's handle"
        )
        return False

    return keep


def find_handle(item, front, cfg, look, log, lib=None):
    """drinking's Handle on the selected cup from `look`, checked for the grasp. GrabRefused with
    what to do when it can't be used. `lib`: drinking()'s stand-in."""
    from .shelf_grab import GrabRefused

    lib = lib or drinking()
    robot = _Robot(look, on_ring(item, front, look, log))
    try:
        h = lib.handle.find(robot, getattr(lib, "arm", _Arm)(look), None)
    except (RuntimeError, ValueError) as e:
        raise GrabRefused(
            f"no handle to grasp on the cup ({e}): turn the cup so its handle points left"
        ) from e
    turn = handle_turn_deg(h.R, front)
    lo, hi = (float(v) for v in cfg["grab_cup_turn_ok_deg"])
    side = float((cup_axis(item, front) - h.p)[:2] @ np.asarray(h.R)[:2, 1])
    log(
        f"grab: the cup's handle at {np.round(h.p, 3).tolist()}, SAM 3 {h.score:.2f}, "
        f"{h.points} points, its window turned {turn:+.0f} deg from facing the arm (ok "
        f"{lo:+.0f}..{hi:+.0f}), the cup {abs(side) * 100:.1f} cm to its "
        f"{'right' if side < 0 else 'left'}"
    )
    if side >= 0.0:
        raise GrabRefused("turn the cup so its handle points left (it points right)")
    if not lo <= turn <= hi:
        way = "clockwise" if turn > hi else "anticlockwise"
        by = turn - hi if turn > hi else lo - turn
        raise GrabRefused(
            f"turn the cup about {5 * max(1, round(by / 5)):.0f} deg {way} (seen from above) so "
            f"its handle points left: its opening is turned {turn:+.0f} deg from facing the arm"
        )
    return h


# ------------------------------------------------------------------ the grasp


def lines(model, pm, q_pre, p_pre, p_in, lift_m):
    """(the line into the window, the lift): dense IK joint waypoints (microwave_grab's
    plan_line), each from the last one's end."""
    up = np.array([0.0, 0.0, 1.0])
    line_in = pm.plan_line(
        model, q_pre, np.asarray(p_in) - np.asarray(p_pre), "the way into the handle"
    )
    line_up = pm.plan_line(model, line_in[-1], float(lift_m) * up, "the lift")
    return line_in, line_up


RANDOM_SEEDS = 24
MAX_SHAPES = 12  # arm shapes at pre tried (lines, true-size checks, cuRobo, the body check)


def pre_candidates(model, p_pre, quat, q_now, seeds=(), n_random=RANDOM_SEEDS):
    """IK solutions for the tool at pre, distinct, nearest the arm's joints first: from the arm's
    joints, `seeds`, and n_random fixed random draws (the feasibility sweep's: drinking's own three
    seeds alone found no shape clear of both the door and the user for most cups)."""
    rng = np.random.default_rng(7)
    draws = rng.uniform(-np.pi, np.pi, (int(n_random), 7))
    q_now = np.asarray(q_now, dtype=float)
    out = []
    for s in [q_now, *[np.asarray(v, dtype=float) for v in seeds], *draws]:
        q = model.ik(p_pre, quat, s, restarts=0)
        if q is None:
            continue
        if all(np.max(np.abs((q - o + np.pi) % (2 * np.pi) - np.pi)) > 0.05 for o in out):
            out.append(q)
    return sorted(
        out, key=lambda q: float(np.max(np.abs((q - q_now + np.pi) % (2 * np.pi) - np.pi)))
    )


# drinking's IK seeds for in front of the handle (drinking.grasp.ik_seeds_deg), after the arm's own
SEEDS_DEG = (
    (0.0, 40.0, 0.0, 110.0, 0.0, -60.0, 90.0),
    (0.0, 20.0, 180.0, -120.0, 0.0, 80.0, -90.0),
    (0.0, 30.0, 0.0, 100.0, 0.0, 50.0, 90.0),
)


def grab_cup(item, front, cfg, arm, ctx, log, execute, above, look, world=None, libs=None) -> dict:
    """The cup grabbed by its handle (module doc). `look(prompts, threshold) -> (WristLook, '') or
    (None, why)`: one segmentation of the wrist camera where the arm is now. `libs`: a namespace
    of handle, checks, D (drinking()'s) and pm, cw, take_out (microwave_grab's place_motion,
    collision_world, take_out) to use instead of the real ones."""
    from scipy.spatial.transform import Rotation

    from .obstacles import fridge_boxes
    from .shelf_grab import GrabFailed, GrabRefused, curobo_boxes, shelf_boxes

    if libs is None:
        from microwave_grab import collision_world, place_motion, take_out

        lib = drinking()
    else:
        lib, place_motion, collision_world, take_out = libs, libs.pm, libs.cw, libs.take_out
    D = lib.D()
    if look is None:
        raise GrabRefused("no wrist camera look for the cup's handle")
    seg, why = look([str(p) for p in D.handle.prompts], float(D.handle.score_threshold))
    if seg is None:
        raise GrabRefused(f"the last look for the cup's handle: {why}")
    ctx.checkpoint()
    h = find_handle(item, front, cfg, seg, log, lib)
    poses = lib.handle.grasp_poses(h)
    p_pre, R = (np.asarray(v, dtype=float) for v in poses["pre"])
    p_in = np.asarray(poses["inside_top"][0], dtype=float)
    lift = float(cfg["grab_cup_lift_m"])
    quat = Rotation.from_matrix(R).as_quat()
    # the cup's axis from the handle seen; its bottom the scan's; its body to the scan's top (at
    # least to the handle's top bar), its straw on to grab_cup_height_m
    axis = np.asarray(h.p) + np.asarray(h.R) @ np.array([0.0, -HANDLE_TO_AXIS_M, 0.0])
    axis[2] = float(cup_axis(item, front)[2])
    over = float(h.p[2] - axis[2])
    log(
        f"grab: the window's centre {over:.3f} m over the scan's bottom (the cup model: "
        f"{handle_height(cfg):.3f}, grab_cup_handle_above_bottom_m)"
    )
    lid = max(float(item.size[2]), over + 0.07)  # the handle's top bar 0.067 over its centre
    cup = cup_boxes(axis, np.asarray(h.R), top=lid, straw=cup_height(cfg))
    model = place_motion.Model()
    q_now = np.asarray(arm.raw_joints(), dtype=float)
    closed = float(D.grasp.gripper_closed) * place_motion.GRIPPER_FULL_RAD
    seated = 0.5 * (float(D.grasp.seat.stop_min) + float(D.grasp.seat.stop_max))
    seated *= place_motion.GRIPPER_FULL_RAD
    boxes = fridge_boxes(front, cfg) + shelf_boxes(item, front, cfg, above)
    log(
        f"grab: {item.item_id} by drinking's handle grasp: pre {np.round(p_pre, 3).tolist()}, in "
        f"{np.round(p_in, 3).tolist()}, lift {lift * 100:.1f} cm"
        + ("" if execute else " -- planned only")
    )
    if world is not None and not world.push(curobo_boxes(item, front, cfg, above) + cup, "grab"):
        raise GrabRefused("cuRobo did not take the fridge's, the shelves' and the cup's boxes")
    ctx.progress("plan", 0.0, "planning the way into the cup's handle")
    checker = place_motion.Checker(model, boxes)
    cup_check = place_motion.Checker(model, cup)
    body = getattr(arm, "check_path", None)  # move_guard.GuardedArm's (the approach)
    goal = goal_check(item, front, cfg, above, arm, log)
    why, chosen = [], None
    try:
        cands = pre_candidates(model, p_pre, quat, q_now, [np.radians(s) for s in SEEDS_DEG])
        if not cands:
            raise GrabRefused("the arm can't reach in front of the cup's handle (no IK)")
        for k, q_pre in enumerate(cands[:MAX_SHAPES]):
            ctx.checkpoint()
            try:
                line_in, line_up = lines(model, place_motion, q_pre, p_pre, p_in, lift)
                way_in = [q_pre, *line_in[1:]]
                path_check(collision_world, place_motion, checker, way_in, PATH_CLEAR_M,
                           (closed,), ctx, "the way in")  # fmt: skip
                path_check(collision_world, place_motion, cup_check, way_in,
                           CUP_CLEAR_M, (closed,), ctx, "the way in (the cup)")  # fmt: skip
                path_check(collision_world, place_motion, checker, line_up, PATH_CLEAR_M,
                           (seated, closed), ctx, "the lift")  # fmt: skip
            except (place_motion.Refused, collision_world.InvalidGeometry) as e:
                why.append(f"arm shape {k + 1}: {e}")
                continue
            g_why = goal(q_pre)
            if g_why:
                why.append(f"arm shape {k + 1}: {g_why}")
                continue
            plan = arm.plan_to_joints(q_pre, q_now) if hasattr(arm, "plan_to_joints") else None
            if plan is not None and not plan.success:
                why.append(f"arm shape {k + 1}: cuRobo: {plan.message}")
                continue
            if body is not None:
                from .move_guard import MoveRefused

                try:
                    if plan is not None:
                        body(
                            plan.q,
                            "grab: to in front of the cup's handle (cuRobo's plan)",
                            "preview",
                        )
                    body(
                        np.asarray([*line_in, *line_up[1:]]),
                        "grab: into the handle and up",
                        "preview",
                    )
                except MoveRefused as e:
                    why.append(f"arm shape {k + 1}: the body check: {e}")
                    continue
            chosen = (q_pre, plan, line_in, line_up)
            break
    finally:
        checker.close()
        cup_check.close()
    if chosen is None:
        raise GrabRefused("no way into the cup's handle: " + "; ".join(why[:4]))
    q_pre, plan, line_in, line_up = chosen
    out = {
        "executed": bool(execute),
        "handle": h.to_json(),
        "handle_turn_deg": round(handle_turn_deg(h.R, front), 1),
        "pre": p_pre.round(4).tolist(),
        "inside": p_in.round(4).tolist(),
        "lift_m": lift,
        "route": "drinking_handle",
    }
    if not execute:
        return out
    import rammp_arm

    G = D.grasp
    ctx.progress("approach", 0.1, "closing the fingers to go into the handle")
    arm.gripper(float(G.gripper_closed), force=GRIP_FORCE, speed=GRIP_SPEED)
    ctx.checkpoint()
    moved = False
    try:
        ctx.progress("approach", 0.2, "moving in front of the cup's handle")
        if plan is not None:
            res = arm.execute_joint_trajectory(
                rammp_arm.JOINTS,
                zip(plan.t, plan.q, plan.qd, strict=True),
                speed_scale=rammp_arm.GO_TO_SPEED_SCALE,
            )
            moved = True
            if getattr(res, "error_code", 0) != place_motion.SUCCESSFUL:
                raise GrabFailed(
                    f"the move in front of the handle: {getattr(res, 'error_string', res)}"
                )
        ctx.checkpoint()
        ctx.progress("approach", 0.5, "into the cup's handle")
        speed = float(cfg["grab_cup_in_mps"])
        take_out.run_insertion_plan(arm, model, take_out.straight_plan(model, line_in), speed,
                                    LINE_SPEED_MAX, "into the handle")  # fmt: skip
        moved = True
        ctx.checkpoint()
        ctx.progress("grasp", 0.6, "opening the fingers in the handle")
        arm.gripper(float(G.gripper_open), force=float(G.open_force), speed=float(G.open_speed))
        at = float(arm.gripper_state().position)
        ok, kind, words = lib.checks.seat_verdict(at, None, lib.checks.setting(G, "seat"))
        out["seat"] = {"at": round(at, 3), "kind": kind}
        log(f"grab: {words}")
        if not ok:
            arm.gripper(float(G.gripper_closed), force=GRIP_FORCE, speed=GRIP_SPEED)
            back = list(reversed(line_in))
            take_out.run_insertion_plan(arm, model, take_out.straight_plan(model, back), speed,
                                        LINE_SPEED_MAX, "out of the handle")  # fmt: skip
            raise GrabFailed(f"the fingers did not lock in the cup's handle ({words}); closed and "
                             f"backed out in front of it")  # fmt: skip
        ctx.checkpoint()
        ctx.progress("raise", 0.8, "lifting the cup")
        take_out.run_insertion_plan(arm, model, take_out.straight_plan(model, line_up),
                                    LIFT_SPEED_MPS, LINE_SPEED_MAX, "the lift")  # fmt: skip
        now = float(arm.gripper_state().position)
        out["gripper"] = round(now, 3)
        if abs(now - at) > HELD_TOL or now < float(G.gripper_open) + float(G.lock_margin):
            raise GrabFailed(f"the cup is not held after the lift: the fingers at {now:.2f}, "
                             f"{at:.2f} as they locked (held_check tol {HELD_TOL:g})")  # fmt: skip
    except place_motion.Refused as e:
        if moved:
            raise GrabFailed(str(e)) from e
        raise GrabRefused(str(e)) from e
    out["lifted"] = True
    log(f"grab: holding the cup by its handle, lifted {lift * 100:.1f} cm in the fridge")
    return out


def goal_check(item, front, cfg, above, arm, log):
    """goal(q) -> '' or why cuRobo would refuse to plan to q in front of the handle: its spheres
    (shelf_grab.start_check, the planner's own test: CUROBO_PADDING_M off the grab's boxes) into
    the fridge, its door or a shelf. Twin 12-08 (f316e0a): three shapes clear at true size were
    cuRobo's GRAPH_FAIL, the goal on the door. No URDF (`arm` without robot_description, or it
    fails): no test (cuRobo still refuses)."""
    from .shelf_grab import start_check

    urdf = arm if isinstance(arm, str) else None
    if urdf is None and hasattr(arm, "robot_description"):
        try:
            urdf = arm.robot_description()
        except Exception as exc:  # noqa: BLE001 -- cuRobo itself still refuses such a goal
            log(f"grab: no robot model for cuRobo's goal test ({exc!r})")
    if not urdf:
        return lambda q: ""
    try:
        check = start_check(item, front, cfg, above, urdf, np.zeros(3))
    except Exception as exc:  # noqa: BLE001
        log(f"grab: cuRobo's goal test unavailable ({exc!r})")
        return lambda q: ""

    def goal(q):
        g, where = check(q, 0.0)
        return "" if g >= 0.0 else f"cuRobo would refuse it in front of the handle: {where}"

    return goal


class _NoCtx:
    def checkpoint(self):
        pass


def feasible(item, front, cfg, above, urdf=None, libs=None, log=lambda s: None) -> tuple:
    """(True, '') when some arm shape takes the cup by its handle where the scan's cup puts it
    (nominal_handle: pointing left, square to the arm), checked as the grab checks it without the
    camera and cuRobo's plan: drinking's grasp poses, the lines in and up at true size against
    the fridge, its door, the shelves and the cup, cuRobo's goal test at pre (goal_check, with
    `urdf`) and the user and the seat (body_layers: they move with the arm, so the chair's place
    does not matter). Else (False, the first shapes' reasons). `libs` as grab_cup's."""
    from scipy.spatial.transform import Rotation

    from .obstacles import fridge_boxes
    from .shelf_grab import shelf_boxes

    if libs is None:
        from microwave_grab import collision_world, place_motion

        lib = drinking()
    else:
        lib, place_motion, collision_world = libs, libs.pm, libs.cw
    D = lib.D()
    cfg = {**_params(), **cfg}
    p, R = nominal_handle(item, front, cfg=cfg)
    poses = lib.handle.grasp_poses(SimpleNamespace(p=p, R=R))
    p_pre, Rt = (np.asarray(v, dtype=float) for v in poses["pre"])
    p_in = np.asarray(poses["inside_top"][0], dtype=float)
    lift = float(cfg["grab_cup_lift_m"])
    axis = cup_axis(item, front)
    cup = cup_boxes(axis, R, top=max(float(item.size[2]), handle_height(cfg) + 0.07),
                    straw=cup_height(cfg))  # fmt: skip
    closed = float(D.grasp.gripper_closed) * place_motion.GRIPPER_FULL_RAD
    seated = 0.5 * (float(D.grasp.seat.stop_min) + float(D.grasp.seat.stop_max))
    seated *= place_motion.GRIPPER_FULL_RAD
    model = place_motion.Model()
    goal = goal_check(item, front, cfg, above, urdf, log)
    body = _body_check(log)
    checker = place_motion.Checker(
        model, fridge_boxes(front, cfg) + shelf_boxes(item, front, cfg, above)
    )
    cup_check = place_motion.Checker(model, cup)
    ctx, why = _NoCtx(), []
    try:
        quat = Rotation.from_matrix(Rt).as_quat()
        seeds = [np.radians(s) for s in SEEDS_DEG]
        cands = pre_candidates(model, p_pre, quat, seeds[0], seeds[1:])
        if not cands:
            return False, "the arm can't reach in front of the cup's handle (no IK)"
        for k, q_pre in enumerate(cands[:MAX_SHAPES]):
            try:
                line_in, line_up = lines(model, place_motion, q_pre, p_pre, p_in, lift)
                way_in = [q_pre, *line_in[1:]]
                path_check(collision_world, place_motion, checker, way_in, PATH_CLEAR_M,
                           (closed,), ctx, "the way in")  # fmt: skip
                path_check(collision_world, place_motion, cup_check, way_in,
                           CUP_CLEAR_M, (closed,), ctx, "the way in (the cup)")  # fmt: skip
                path_check(collision_world, place_motion, checker, line_up, PATH_CLEAR_M,
                           (seated, closed), ctx, "the lift")  # fmt: skip
            except (place_motion.Refused, collision_world.InvalidGeometry) as e:
                why.append(f"arm shape {k + 1}: {e}")
                continue
            g_why = goal(q_pre) or body(np.asarray([q_pre, *line_in[1:], *line_up[1:]]))
            if g_why:
                why.append(f"arm shape {k + 1}: {g_why}")
                continue
            return True, ""
    finally:
        checker.close()
        cup_check.close()
    return False, "no way into the cup's handle: " + "; ".join(why[:3])


def _params():
    from .shelf_grab import PARAMS

    return PARAMS


def _body_check(log):
    """path -> '' or why the user or the seat is too near (body_layers.check_path on the process's
    sim); no check when its layers can't be read (the grab's own body check still runs)."""
    try:
        from capability_engine import sim

        from . import body_layers

        body_layers.seat_and_person()
    except Exception as exc:  # noqa: BLE001
        log(f"grab: no body layers for the cup's feasibility ({exc!r})")
        return lambda path: ""

    def body(path):
        pc = body_layers.check_path(path, sim.make_sim())
        return "" if pc.ok else f"the body check: {pc.why}"

    return body


CHAIR_STEP_M = 0.05  # chair_stop's steps back from the window's deepest
SHIFT_STEPS_M = (0.02, 0.04, 0.06, 0.08, 0.10)  # chair_stop's staging hint: the cup moved right


def chair_stop(
    item, front, cfg, above, forward, b_need, b_max, urdf=None, libs=None, log=print,
    checkpoint=lambda: None,
):  # fmt: skip
    """The approach's window for a cup (approach.chair_window on can_reach's geometry) narrowed to
    where the grab itself finds a way in (feasible): (b, '') the deepest b from b_max back to
    b_need, in CHAIR_STEP_M steps, with the item and the front moved -b along `forward` as the arm
    will see them; else (None, why), why ending in a staging hint when the cup moved a few cm to
    the right (SHIFT_STEPS_M) has a way in at b_max or b_need: "move the cup N cm to the right".
    Twin 12-08 (f316e0a): the chair drove to 31 cm and every shape there was in the door."""
    from dataclasses import replace

    from .approach import shifted_front

    fwd = np.asarray(forward, dtype=float)

    def at(b, right=0.0):
        checkpoint()  # snorlax 12-09: a Stop waited 34 s for this search to end
        d = -b * fwd
        f = shifted_front(front, d)
        _, a, _ = front_axes(front)
        c = np.asarray(item.center, dtype=float) + d - right * a
        return feasible(replace(item, center=tuple(c)), f, cfg, above, urdf, libs, log)

    bs, b = [], float(b_max)
    while b > float(b_need) + 1e-6:
        bs.append(b)
        b -= CHAIR_STEP_M
    bs.append(float(b_need))
    first = ""
    for b in bs:
        ok, why = at(b)
        if ok:
            if b < b_max - 1e-6:
                log(f"grab: the cup's way in from {b * 100:.0f} cm in, not {b_max * 100:.0f}")
            return b, ""
        first = first or why
    for right in SHIFT_STEPS_M:
        for b in dict.fromkeys((float(b_max), float(b_need))):
            if at(b, right)[0]:
                return None, (
                    f"{first} (the chair {b_need * 100:.0f}-{b_max * 100:.0f} cm in): move the cup "
                    f"{right * 100:.0f} cm to the right"
                )
    return None, f"{first} (the chair {b_need * 100:.0f}-{b_max * 100:.0f} cm in)"


def path_check(collision_world, place_motion, checker, qs, clear_m, fingers, ctx, phase):
    """collision_world.check_local_path on `qs` with the fingers at `fingers` (knuckle rad)."""
    collision_world.check_local_path(
        checker, qs, place_motion.dense, place_motion.LINE_STEP_DEG, float(clear_m),
        ctx.checkpoint, phase, fingers=tuple(fingers),
    )  # fmt: skip
