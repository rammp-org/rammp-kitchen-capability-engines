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
    grasp    drinking's pick from "above" on (rammp_drinking/actions.py pick_up at 40697ba), its own
             functions run on this arm (_DrinkArm, _Force, _grip): drinking's grasp poses
             (handle.grasp_poses: its offsets in the handle's frame, the tool levelled, roll 90;
             Snorlax's 12-07 site values, SITE); the fingers closed to gripper_closed 0.9 (from
             the look on, on a thread: _Closing; opened again on a refusal); to pre (14.5 cm in
             front of the window, 3.4 cm over its centre) by a checked joint line from the
             pre-look (leg; cuRobo's plan when it is further), not to rise_m
             above it and straight down (the shelf over the cup is in the way: rise_m 0); into the
             window by actions._insert (approach_fast_mps 0.04 unguarded until the closed
             fingertips are slow_within_m 3 cm off the handle's face, then approach_mps 0.010 under
             rammp_feeding's ForceGuard, insert_guard_n 2.5 N back along the way in or across it:
             a hit backs out to pre); up to inside_top (no move: inside_bottom = inside_top on
             Snorlax); the hold, pick_up's own loop: actions._open_in_handle (open 0.0 at
             open_speed / open_force 0.2, the fingers' rest by hold_settle, open_hold's force
             when they open fully), actions._seat (seat_verdict: 0.49-0.545 seated), the seat's
             retry (closed and opened in place up to 3 times, then actions._reseat 4 mm deeper or
             shallower under the insert's guard, at most 3 depths, 8 mm), actions._seat_fail
             (closed, backed out to pre); the lift straight up grab_cup_lift_m (a cm or two, not
             drinking's lifted_m 0.30 m: the cup's bottom clears the shelf's lip; the chair backs
             it out, wheels first, as a can) at lift_mps, after actions._lift_still where the
             fingers opened fully (open_hold) or lift_check is on; actions.check_held at its end.
             Every line at drinking's speed, cruising (cruise_plan, as rammp_feeding's own arm),
             not a minimum-jerk profile peaking at it.
    search   the arm shape at pre: IK from the arm's joints and the shapes prepare() found on
             the nominal handle while the arm moved (CupStrategy.warm), judged first; the full
             search (drinking's seeds and 24 random draws) only when none of them passes.
    checks   every line is planned by dense IK (microwave_grab's plan_line) and checked at true size
             (place_motion.Checker: the arm's and the 2F-85's meshes) against the fridge, the door
             and the shelves (PATH_CLEAR_M), the lines with the empty fingers also against the
             cup itself (an octagon round it: no contact): before anything moves (pre, the way in
             and the deepest re-seat, the lift; the arm shape at pre the nearest whose whole way
             keeps drinking's arm_shape.min_margin_deg 28 from every joint limit, else the
             roomiest at least min_limit_margin_deg 8), and again for each line as it is sent. The
             plan to pre is cuRobo's, its world the fridge's boxes, the shelves and the cup. With a
             body check on the arm (move_guard.GuardedArm) the plan and the lines are checked
             against the user and the seat before anything moves, and every move as it is sent.

Refusals (GrabRefused: nothing moved) say what to do; a failure after the arm moved (GrabFailed)
leaves the fingers closed and backed out of the handle where drinking's own failure does (a miss,
a seat outside the band, a force stop on the way in), the arm holding; drinking's message kept.
"""

from __future__ import annotations

import math
import os
import threading
import time
from contextlib import contextmanager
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
# its 2026-12-07 picks ran with), over drinking's config/drinking.yaml. rammp-feeding's
# config/machines/snorlax.yaml has other grasp offsets (inside_top_m [0.032, 0, 0.048], ...): they
# are for the CAD cup (the black tumbler); the site file's local.yaml overrode them for this cup.
SITE = {
    "drinking.handle.window_m": [0.107, 0.064],
    "drinking.handle.inlier_m": 0.12,
    "drinking.grasp.pre_m": [0.0343, 0.0067, 0.145],
    "drinking.grasp.inside_bottom_m": [0.0343, 0.0067, 0.012],
    "drinking.grasp.inside_top_m": [0.0343, 0.0067, 0.012],
    "drinking.grasp.lifted_m": [0.3373, 0.0067, 0.012],  # (not run: the lift is grab_cup_lift_m)
    "drinking.grasp.gripper_closed": 0.9,
    "drinking.grasp.open_speed": 0.2,
    "drinking.grasp.open_force": 0.2,
    "drinking.grasp.gripper_force": 0.2,
    "drinking.grasp.gripper_speed": 0.2,
    "drinking.grasp.approach_mps": 0.010,
    "drinking.grasp.seat.max_up_n": 10.0,
    "drinking.lift_check.use": False,
    "drinking.touch_bar.use": False,
    # NOT Snorlax's (0.20): drinking's planned path ends rise_m above pre and goes straight down,
    # and its way out of the handle goes back up rise_m. In the fridge the shelf over the cup is
    # in the way: the plan ends at pre, and the way out ends there
    "drinking.grasp.rise_m": 0.0,
}
# rammp_feeding's state folder for the library (it reads its site file there): an empty one, so
# nothing of Snorlax's feeding site leaks in. RAMMP_* set only where the process has none.
STATE_DIR = "/tmp/fpm_drinking_state"
PATH_CLEAR_M = 0.01  # the true-size boxes (shelf_grab.PATH_CLEAR_M)
CUP_CLEAR_M = 0.0  # the closed fingers pass the cup's wall (by design: the window's post is 8.5 mm
#                   off it); the octagon is up to 8 % past the cylinder
LINE_SPEED_MAX = 1.0
# drinking's lines cruise at their mps (rammp_feeding's own Arm.straight: dps_for's cruise, its
# joints' speed changing at most motion.joint_accel_dps2 45 deg/s^2), not a minimum-jerk profile
# peaking at it (1.875 x as long): the tool's speed changes at most LINE_ACCEL_MPS2 (or the
# minimum-jerk's own peak, where that is higher: never slower than it was), every joint's at most
# JOINT_ACCEL_RAD_S2
LINE_ACCEL_MPS2 = 0.10
JOINT_ACCEL_RAD_S2 = math.radians(45.0)  # rammp_feeding's motion.joint_accel_dps2 (8b2d7f0)
ARRIVED_M = 0.002  # rammp_feeding's motion.arrived_m: a straight line this short is no move


class _Libs(SimpleNamespace):
    """rammp_drinking's handle, pick_checks, actions and config, its D()."""


_LIBS = None
_LIBS_LOCK = threading.Lock()


def drinking():
    """rammp_drinking (and rammp_feeding under it), loaded once for this process with SITE set on
    its config and the wrist camera's mount the identity: our adapter's tool pose IS the colour
    camera's optical frame (WristLook). ImportError when the libraries are not installed."""
    global _LIBS
    if _LIBS is not None:
        return _LIBS
    with _LIBS_LOCK:
        if _LIBS is not None:
            return _LIBS
        for k, v in (
            ("RAMMP_STATE_DIR", STATE_DIR),
            ("RAMMP_NO_LOCAL", "1"),
            ("RAMMP_NO_DEV", "1"),
        ):
            os.environ.setdefault(k, v)
        from rammp_drinking import actions, config, handle, pick_checks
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
        _LIBS = _Libs(handle=handle, checks=pick_checks, actions=actions, config=config, D=config.D)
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


def scene_offset(h, cfg):
    """None, or the move (arm frame, m) of what the camera saw for the cup's grab: cfg
    grab_cup_scene_offset_m in the handle's frame (drinking's Handle.R: x up, y to the robot's
    left, z out of the window toward the arm), from a float demonstration (tools/float_offset.py).
    As the can's (shelf_grab.scene_offset, snorlax 12-09 run 22) it moves the handle, the cup and
    the fridge's model together, not the grasp alone."""
    off = cfg.get("grab_cup_scene_offset_m")
    if not off or not any(float(v) for v in off):
        return None
    return np.asarray(h.R, dtype=float) @ np.asarray(off, dtype=float)


def moved_scene(h, item, front, d):
    """(the handle, the item, the front) moved `d` (arm frame, m)."""
    from copy import copy
    from dataclasses import replace

    d = np.asarray(d, dtype=float)
    moved = copy(h)
    moved.p = np.asarray(h.p, dtype=float) + d
    item = replace(item, center=tuple(np.asarray(item.center, dtype=float) + d))
    return moved, item, {**front, "origin": np.asarray(front["origin"], dtype=float) + d}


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
    if cfg.get("_confirm_walls"):
        return ""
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


def lines(model, pm, q_pre, P, lift_m, into=None, deeper_m=0.0):
    """(the way in, the deepest re-seat, the lift): dense IK joint waypoints (microwave_grab's
    plan_line) from q_pre at drinking's pre (P: handle.grasp_poses) to inside_bottom, up to
    inside_top (none on Snorlax: the two are equal), then from there `deeper_m` further along
    `into` (drinking's seat retry, max_shift_m: checked, not run; [] without) and straight up
    lift_m. Each from the last one's end; a line under ARRIVED_M is none."""
    up = np.array([0.0, 0.0, 1.0])
    way = [np.asarray(q_pre, dtype=float)]
    legs = (
        (P["pre"][0], P["inside_bottom"][0], "the way into the handle"),
        (P["inside_bottom"][0], P["inside_top"][0], "up against the handle"),
    )
    for a, b, name in legs:
        d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
        if np.linalg.norm(d) >= ARRIVED_M:
            way += list(pm.plan_line(model, way[-1], d, name))[1:]
    deep = []
    if into is not None and deeper_m >= ARRIVED_M:
        d = float(deeper_m) * np.asarray(into, dtype=float)
        deep = pm.plan_line(model, way[-1], d, "the deepest re-seat")
    line_up = pm.plan_line(model, way[-1], float(lift_m) * up, "the lift")
    return way, deep, line_up


def chain_margin_deg(model, qs) -> float:
    """The least distance (deg) of any limited joint from its limit along the joint path qs
    (rammp_feeding's Arm.margin along drinking's pick_checks.chain_margin); inf without limits."""
    limits = getattr(model, "limits", None) or ()
    m = math.inf
    for q in qs:
        for v, (lo, hi) in zip(np.asarray(q, dtype=float), limits, strict=False):
            if lo < hi:
                m = min(m, math.degrees(min(float(v) - lo, hi - float(v))))
    return m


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


def margins(lib, G) -> tuple:
    """(drinking.grasp.arm_shape.min_margin_deg, drinking.grasp.min_limit_margin_deg): an arm shape
    whose whole way keeps the first is taken nearest first; else the roomiest of those keeping the
    second (actions._arm_shape's rule; 0.0 on rammp_drinking >= 0.2.29 where it was dropped)."""
    A = lib.checks.setting(G, "arm_shape")
    return float(A["min_margin_deg"]), float(getattr(G, "min_limit_margin_deg", 0.0))


def shapes(cands, judge, roomy_deg, floor_deg, why):
    """drinking's arm_shape order over `cands` (nearest first): judge(k, q) -> (margin, paths) or
    None (refused; why appended by it). Those keeping roomy_deg all the way in the order given,
    then the rest at least floor_deg, the roomiest first. Yields (k, q, paths)."""
    tight = []
    for k, q in enumerate(cands):
        got = judge(k, q)
        if got is None:
            continue
        m, paths = got
        if m < floor_deg:
            why.append(
                f"arm shape {k + 1}: a joint {m:.1f} deg from its limit on the way (drinking's "
                f"min_limit_margin_deg {floor_deg:.0f})"
            )
            continue
        if m >= roomy_deg:
            yield k, q, paths
        else:
            tight.append((m, k, q, paths))
    for _m, k, q, paths in sorted(tight, key=lambda t: -t[0]):
        yield k, q, paths


def grab_cup(item, front, cfg, arm, ctx, log, execute, above, look, world=None, libs=None,
             prep=None, urdf=None) -> dict:  # fmt: skip
    """The cup grabbed by its handle (module doc). `look(prompts, threshold) -> (WristLook, '') or
    (None, why)`: one segmentation of the wrist camera where the arm is now. `libs`: a namespace
    of handle, checks, actions, config, D (drinking()'s) and pm, cw, take_out (microwave_grab's
    place_motion, collision_world, take_out) to use instead of the real ones. `prep`: prepare()'s
    for this item (its model, and the arm shapes found on the nominal handle as IK seeds)."""
    if libs is None:
        from microwave_grab import collision_world, place_motion, take_out

        lib = drinking()
    else:
        lib, place_motion, collision_world, take_out = libs, libs.pm, libs.cw, libs.take_out
    with drinking_log(log):
        return _grab_cup(item, front, cfg, arm, ctx, log, execute, above, look, world, lib,
                         place_motion, collision_world, take_out, prep, urdf=urdf)  # fmt: skip


def _handle_mask_clipped(item, front, seg, thr: float) -> list[str]:
    """Check if the cup's handle mask is missing or touches the image border."""
    from .strategies._backoff import mask_clipped

    labels = np.asarray(seg.labels)
    keep = on_ring(item, front, seg, lambda _s: None)
    best_mask, best_score = None, -1.0
    for mid, label, score, _bbox in seg.dets or ():
        sc = float(score)
        if sc < thr:
            continue
        m = labels == int(mid)
        if keep(m, label, sc) and sc > best_score:
            best_mask, best_score = m, sc
    if best_mask is None:
        return ["not_seen"]
    return mask_clipped(best_mask)


def _grab_cup(item, front, cfg, arm, ctx, log, execute, above, look, world, lib, place_motion,
              collision_world, take_out, prep=None, urdf=None) -> dict:  # fmt: skip
    from .shelf_grab import GrabRefused
    from .strategies._backoff import BACKOFF_MAX_STEPS, BACKOFF_STEP_M, step_back_ee

    D = lib.D()
    G = D.grasp
    if look is None:
        raise GrabRefused("no wrist camera look for the cup's handle")
    prompts = [str(p) for p in D.handle.prompts]
    thr = float(D.handle.score_threshold)
    seg, why = look(prompts, thr)
    if seg is None:
        raise GrabRefused(f"the last look for the cup's handle: {why}")
    # If the handle mask is cut off at the image border (or not seen yet), back EE 8 cm straight
    # out of the fridge and re-segment until the full handle is cleanly inside the frame.
    if execute:
        for step in range(BACKOFF_MAX_STEPS):
            ctx.checkpoint()
            edges = _handle_mask_clipped(item, front, seg, thr)
            if not edges:
                break
            log(
                f"grab: cup handle mask clipped ({', '.join(edges)}) -- backing EE "
                f"{BACKOFF_STEP_M * 100:.0f} cm ({step + 1}/{BACKOFF_MAX_STEPS})"
            )
            if not step_back_ee(arm, front, BACKOFF_STEP_M, ctx=ctx, log=log, urdf=urdf):
                break
            seg2, why2 = look(prompts, thr)
            if seg2 is None:
                log(f"grab: cup handle re-look after backoff failed ({why2}); stopping backoff")
                break
            seg = seg2
    ctx.checkpoint()
    # drinking's first pick step from here, the finder, the arm shape and its plan meanwhile; a
    # refusal (nothing moved) opens them again to where they were
    closing, before = None, None
    if execute:
        before = _fingers_at(arm)
        target_closed = float(G.gripper_closed)
        if before is None or abs(before - target_closed) > 0.03:
            closing = _Closing(_grip(arm, lib, ctx), target_closed)
    try:
        return _grab_from_look(item, front, cfg, arm, ctx, log, execute, above, world, lib,
                               place_motion, collision_world, take_out, seg, closing,
                               prep)  # fmt: skip
    except GrabRefused:
        if closing is not None:
            closing.join(raise_error=False)
            _reopen(arm, lib, ctx, before, log)
        raise
    finally:
        if closing is not None:
            closing.join(raise_error=False)  # never left closing after the grab


def _grab_from_look(item, front, cfg, arm, ctx, log, execute, above, world, lib, place_motion,
                    collision_world, take_out, seg, closing, prep=None) -> dict:  # fmt: skip
    from scipy.spatial.transform import Rotation

    from .shelf_grab import GrabRefused, curobo_boxes, path_boxes

    D = lib.D()
    G = D.grasp
    h = find_handle(item, front, cfg, seg, log, lib)
    d = scene_offset(h, cfg)
    if d is not None:
        h, item, front = moved_scene(h, item, front, d)
        log(f"grab: the scene moved {np.round(d * 100, 1).tolist()} cm (grab_cup_scene_offset_m "
            f"{list(cfg['grab_cup_scene_offset_m'])}: up, left, out of the handle's window; the "
            f"handle, the cup and the fridge together)")  # fmt: skip
    P = lib.handle.grasp_poses(h)
    p_pre, R = (np.asarray(v, dtype=float) for v in P["pre"])
    p_in = np.asarray(P["inside_top"][0], dtype=float)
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
    if callable(prep):  # CupStrategy's: waits for the warm's search (it ran while the arm moved)
        prep = prep()
    model = prep.model if prep is not None and prep.model is not None else place_motion.Model()
    q_now = np.asarray(arm.raw_joints(), dtype=float)
    closed = float(G.gripper_closed) * place_motion.GRIPPER_FULL_RAD
    seat = lib.checks.setting(G, "seat")
    seated = 0.5 * (float(seat["stop_min"]) + float(seat["stop_max"]))
    seated *= place_motion.GRIPPER_FULL_RAD
    deeper = float(seat["retry"]["max_shift_m"]) if seat["retry"]["use"] else 0.0
    into = -np.asarray(h.R, dtype=float)[:, 2]
    boxes = path_boxes(item, front, cfg, above)
    log(
        f"grab: {item.item_id} by drinking's handle grasp: pre {np.round(p_pre, 3).tolist()}, in "
        f"{np.round(p_in, 3).tolist()}, lift {lift * 100:.1f} cm"
        + ("" if execute else " -- planned only")
    )
    from .obstacles import curobo_guard_boxes

    if world is not None and not world.push(
        curobo_boxes(item, front, cfg, above) + curobo_guard_boxes(front, cfg) + cup, "grab"
    ):
        raise GrabRefused("cuRobo did not take the fridge's, the shelves' and the cup's boxes")
    ctx.progress("plan", 0.0, "planning the way into the cup's handle")
    checker = place_motion.Checker(model, boxes)
    cup_check = place_motion.Checker(model, cup)
    try:
        chosen = _choose(item, front, cfg, above, arm, ctx, log, lib, place_motion,
                         collision_world, model, checker, cup_check, P, quat, q_now, lift, into,
                         deeper, closed, seated, prep)  # fmt: skip
        q_pre, plan, way_in, line_up = chosen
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
        dar = _DrinkArm(arm, model, place_motion, collision_world, take_out, ctx, checker,
                        cup_check, closed)  # fmt: skip
        out.update(_pick(lib, arm, dar, ctx, log, h, plan, lift, place_motion, closing))
    finally:
        checker.close()
        cup_check.close()
    log(f"grab: holding the cup by its handle, lifted {lift * 100:.1f} cm in the fridge")
    return out


def way_checks(model, pm, cw, checker, cup_check, q_pre, P, lift, into, deeper, closed, seated,
               ctx, why, k):  # fmt: skip
    """(the least joint-limit margin all the way, (the way in, the lift)) for the arm shape q_pre
    at pre, or None (why appended): the way in and the deepest re-seat (lines) at true size
    against the fridge, its door and the shelves (PATH_CLEAR_M) and the cup (CUP_CLEAR_M) with the
    fingers closed, the lift against the first with them as they lock and closed."""
    try:
        way_in, deep, line_up = lines(model, pm, q_pre, P, lift, into, deeper)
        for qs, name in ((way_in, "the way in"), (deep, "the deepest re-seat")):
            if name != "the way in" and len(qs) < 2:
                continue
            path_check(cw, pm, checker, qs, PATH_CLEAR_M, (closed,), ctx, name)
            path_check(cw, pm, cup_check, qs, CUP_CLEAR_M, (closed,), ctx, f"{name} (the cup)")
        path_check(cw, pm, checker, line_up, PATH_CLEAR_M, (seated, closed), ctx, "the lift")
    except (pm.Refused, cw.InvalidGeometry) as e:
        why.append(f"arm shape {k + 1}: {e}")
        return None
    return chain_margin_deg(model, [*way_in, *deep, *line_up]), (way_in, line_up)


def _choose(item, front, cfg, above, arm, ctx, log, lib, place_motion, collision_world, model,
            checker, cup_check, P, quat, q_now, lift, into, deeper, closed, seated,
            prep=None) -> tuple:  # fmt: skip
    """(q_pre, the plan to it or None, the way in, the lift): the first arm shape at pre, in
    drinking's arm_shape order (shapes), whose way in, deepest re-seat and lift pass the true-size
    checks, cuRobo's goal test, the plan to it and the body check. The shapes: first those IK
    finds from the arm's joints and `prep`'s (the shapes found on the nominal handle while the arm
    moved: a few IK solves, not the full search's 28); none passing, the full search, as without
    it. The plan: a joint line from where the arm is (leg: a few cm, a few degrees: no cuRobo),
    else cuRobo's. GrabRefused when no shape passes."""
    from .shelf_grab import GrabRefused

    body = getattr(arm, "check_path", None)  # move_guard.GuardedArm's (the approach)
    goal = goal_check(item, front, cfg, above, arm, log)
    roomy, floor = margins(lib, lib.D().grasp)
    why = []
    show = _shower(ctx, arm, P, lift)  # each shape on the feed (reviewer-10 §2; read-only)
    cur = {"n": 0}

    def judge(k, q_pre):
        ctx.checkpoint()
        show("trying", k, cur["n"])
        got = way_checks(model, place_motion, collision_world, checker, cup_check, q_pre, P,
                         lift, into, deeper, closed, seated, ctx, why, k)  # fmt: skip
        if got is None:
            show("rejected", k, cur["n"], why[-1] if why else "")
        return got

    def searches():
        if prep is not None and prep.seeds:
            yield (
                "the arm's and the nominal handle's shapes",
                pre_candidates(model, P["pre"][0], quat, q_now, prep.seeds, n_random=0),
            )
        yield (
            "the full search",
            pre_candidates(model, P["pre"][0], quat, q_now, [np.radians(s) for s in SEEDS_DEG]),
        )

    tried = []
    for name, found in searches():
        cands = [q for q in found if not any(np.allclose(q, t, atol=1e-3) for t in tried)]
        tried += cands
        if not cands:
            continue
        cur["n"] = len(cands[:MAX_SHAPES])
        for k, q_pre, (way_in, line_up) in shapes(cands[:MAX_SHAPES], judge, roomy, floor, why):
            ctx.checkpoint()
            g_why = goal(q_pre)
            if g_why:
                why.append(f"arm shape {k + 1}: {g_why}")
                show("rejected", k, cur["n"], g_why)
                continue
            plan = leg(model, place_motion, collision_world, checker, cup_check, q_now, q_pre,
                       closed, ctx, log)  # fmt: skip
            if plan is None and hasattr(arm, "plan_to_joints"):
                plan = arm.plan_to_joints(q_pre, q_now)
                if not plan.success:
                    why.append(f"arm shape {k + 1}: cuRobo: {plan.message}")
                    show("rejected", k, cur["n"], f"cuRobo: {plan.message}")
                    continue
            if body is not None:
                from .move_guard import MoveRefused

                try:
                    if plan is not None:
                        how = getattr(plan, "how", "cuRobo's plan")
                        body(plan.q, f"grab: to in front of the cup's handle ({how})", "preview")
                    body(np.asarray([*way_in, *line_up[1:]]), "grab: into the handle and up",
                         "preview")  # fmt: skip
                except MoveRefused as e:
                    why.append(f"arm shape {k + 1}: the body check: {e}")
                    show("rejected", k, cur["n"], str(e))
                    continue
            show("accepted", k, cur["n"])
            m = chain_margin_deg(model, [*way_in, *line_up])
            if math.isfinite(m):
                log(f"grab: arm shape {k + 1} ({name}): {m:.1f} deg from every joint limit all "
                    f"the way in and up (drinking's arm_shape {roomy:.0f}, at least "
                    f"{floor:.0f})")  # fmt: skip
            return q_pre, plan, way_in, line_up
        log(f"grab: no arm shape from {name}: " + "; ".join(why[-3:]))
    if not tried:
        raise GrabRefused("the arm can't reach in front of the cup's handle (no IK)")
    raise GrabRefused("no way into the cup's handle: " + "; ".join(why[:4]))


def _shower(ctx, arm, P, lift):
    """show(state, k, n, reason) for _choose's arm shapes on the feed: the gripper's way in (from
    where it is to drinking's pre, into the window, up by the lift; arm.frame), the same for every
    shape (they differ in the arm's joints, not the tool's way), through ctx.preview when the ctx
    has it (the pipeline's _GrabCtx). Never raises: a picture."""
    fn = getattr(ctx, "preview", None)
    if not callable(fn):
        return lambda *a, **k: None
    pts = []
    try:
        from .routes import tool_pose

        pts.append(np.asarray(tool_pose(arm)[:3, 3], dtype=float))
    except Exception:  # noqa: BLE001, S110 -- from drinking's pre then
        pass
    try:
        p_in = np.asarray(P["inside_top"][0], dtype=float)
        pts += [np.asarray(P["pre"][0], dtype=float), p_in, p_in + np.array([0.0, 0.0, lift])]
        way = np.asarray(pts, dtype=float)
    except Exception:  # noqa: BLE001 -- chips alone
        way = None

    def show(state, k, n, reason=""):
        try:
            fn(way, state, "arm shape", k, n, reason)
        except Exception:  # noqa: BLE001, S110 -- a picture must not stop the grab
            pass

    return show


LEG_MAX_RAD = 0.35  # leg(): no joint turning more than this ...
LEG_MAX_M = 0.15  # ... the tool moving at most this (routes.LEG_MAX_M) ...
LEG_STEP_RAD = math.radians(1.0)  # ... checked every this on the joints
LEG_JOINT_RAD_S = 0.8  # routes.JOINT_SPEED_RAD_S: its largest joint at most this


def leg(model, pm, cw, checker, cup_check, q_now, q_pre, closed, ctx, log):
    """The move from where the arm is (the pre-look, a few cm out of the handle's window) to the
    arm shape at pre, by a straight joint line instead of cuRobo's plan (robot log 12-09: 0.4-0.6
    s a plan, and a goal it refused): when no joint turns more than LEG_MAX_RAD and the tool moves
    at most LEG_MAX_M; its points every LEG_STEP_RAD checked at true size against the fridge, the
    shelves (PATH_CLEAR_M) and the cup (CUP_CLEAR_M) with the fingers closed; timed by cruise_plan
    at routes.NEAR_ITEM_MPS (the route's own speed this near the item), no joint past
    LEG_JOINT_RAD_S. None (cuRobo then) when it is longer or a check refuses it."""
    from . import routes

    q_now = np.asarray(q_now, dtype=float)
    d = (np.asarray(q_pre, dtype=float) - q_now + math.pi) % (2.0 * math.pi) - math.pi
    turn = float(np.max(np.abs(d)))
    if turn > LEG_MAX_RAD:
        return None
    if turn < 1e-6:
        return None  # already there: nothing to plan (no move)
    n = max(2, int(math.ceil(turn / LEG_STEP_RAD)) + 1)
    qs = [q_now + f * d for f in np.linspace(0.0, 1.0, n)]
    p0, p1 = model.fk(qs[0])[:3, 3], model.fk(qs[-1])[:3, 3]
    if float(np.linalg.norm(np.asarray(p1) - np.asarray(p0))) > LEG_MAX_M:
        return None
    label = "to in front of the handle (a joint line)"
    try:
        path_check(cw, pm, checker, qs, PATH_CLEAR_M, (closed,), ctx, label)
        path_check(cw, pm, cup_check, qs, CUP_CLEAR_M, (closed,), ctx, f"{label} (the cup)")
        mps = routes.NEAR_ITEM_MPS
        dq = np.max(np.abs(np.diff(np.asarray(qs), axis=0)), axis=1)
        ds = np.maximum(np.asarray(pm.pose_lengths(model, qs), dtype=float), 1e-9)
        mps = min(mps, LEG_JOINT_RAD_S / float(np.max(dq / ds)))
        plan = cruise_plan(pm, model, qs, mps)
        plan.speed_scale = _speed_scale(pm, model, plan, mps, label)
    except (pm.Refused, cw.InvalidGeometry) as e:
        log(f"grab: {label} refused ({e}): cuRobo's plan instead")
        return None
    plan.how = "a joint line, no cuRobo"
    log(f"grab: {label}: {turn * 180 / math.pi:.1f} deg on its largest joint, "
        f"{float(np.linalg.norm(np.asarray(p1) - np.asarray(p0))) * 100:.1f} cm of the tool, "
        f"{plan.t[-1] / plan.speed_scale:.2f} s")  # fmt: skip
    return plan


def _pick(lib, arm, dar, ctx, log, h, plan, lift, place_motion, closing=None) -> dict:
    """drinking's pick from in front of the handle to lifted (module doc), its own functions on
    this arm; the fingers closed first (`closing`: since the look, joined here). -> the out
    dict's seat, gripper and lifted. GrabFailed (the arm moved) or
    GrabRefused (it did not) with drinking's message."""
    import rammp_arm

    from .shelf_grab import GrabFailed, GrabRefused, _moved

    A, D = lib.actions, lib.D()
    G = D.grasp
    MoveError = _move_error()
    robot = _Force(arm)
    grip = _grip(arm, lib, ctx)
    q_start = np.asarray(arm.raw_joints(), dtype=float)
    out = {}
    try:
        ctx.progress("approach", 0.1, "closing the fingers to go into the handle")
        if closing is None:
            grip(float(G.gripper_closed))
        else:
            closing.join()
        ctx.checkpoint()
        if plan is not None:
            ctx.progress("approach", 0.2, "moving in front of the cup's handle")
            speed = getattr(plan, "speed_scale", None)  # leg()'s: timed already
            kind = "line" if speed is not None else "plan"
            with _labelled(arm, kind, "grab: to in front of the cup's handle"):
                res = arm.execute_joint_trajectory(
                    rammp_arm.JOINTS,
                    zip(plan.t, plan.q, plan.qd, strict=True),
                    speed_scale=speed
                    or getattr(arm, "_speed", None)
                    or rammp_arm.GO_TO_SPEED_SCALE,
                )
            if getattr(res, "error_code", 0) != place_motion.SUCCESSFUL:
                raise MoveError(
                    f"the move in front of the handle: {getattr(res, 'error_string', res)}"
                )
            ctx.checkpoint()
        P = lib.handle.grasp_poses(h)
        ctx.progress("approach", 0.5, "into the cup's handle")
        A._insert(robot, dar, h, P)  # (the fast part, then the slow one under the force guard)
        # touch_bar off (SITE): drinking's "top" step, the straight to inside_top
        dar.straight(*P["inside_top"], float(G.approach_mps), "up against the handle",
                     inside=("cup",), torque_stop=False)  # fmt: skip
        ctx.progress("grasp", 0.6, "opening the fingers in the handle")
        h, s, seat = hold(lib, robot, dar, h, grip, ctx)
        out["seat"] = seat
        ctx.progress("raise", 0.8, "lifting the cup")
        _lift(lib, robot, dar, h, grip, s, lift)
        A.check_held(grip.position, "at the end of the lift", s)
        out["gripper"] = round(float(grip.position() or 0.0), 3)
    except (MoveError, place_motion.Refused) as e:
        if _moved(arm, q_start):
            raise GrabFailed(str(e)) from e
        raise GrabRefused(str(e)) from e
    out["lifted"] = True
    return out


def _fingers_at(arm):
    """Where the fingers are (0 open .. 1 closed), None when not served."""
    try:
        return float(arm.gripper_state().position)
    except Exception:  # noqa: BLE001
        return None


def _reopen(arm, lib, ctx, before, log) -> None:
    """The fingers back to `before` after a refusal (_Closing closed them): the grab moved nothing.
    Not served or refused: logged."""
    if before is None:
        log("grab: the fingers were closed for the handle and where they were is not known: left")
        return
    try:
        _grip(arm, lib, ctx)(before)
        log(f"grab: refused, so the fingers are back to {before:.2f}")
    except _move_error() as e:
        log(f"grab: the fingers did not go back to {before:.2f}: {e}")


class _Closing:
    """drinking's first pick step, the fingers closed to gripper_closed (pick_up closes them before
    the arm moves), on a thread from the moment the look's frames are in: the handle's finder
    reads the look alone (WristLook), so the fingers close through it, the arm shape's choice and
    cuRobo's plan (robot log 12-09: 2.4 s after them). join() before the arm moves; its error,
    drinking's MoveError or a cancel, raised there."""

    def __init__(self, grip, position: float):
        self.error = None
        self._t = threading.Thread(target=self._run, args=(grip, position), daemon=True,
                                   name="cup-fingers")  # fmt: skip
        self._t.start()

    def _run(self, grip, position):
        try:
            grip(position)
        except BaseException as e:  # noqa: BLE001 -- raised by join()
            self.error = e

    def join(self, raise_error: bool = True) -> None:
        self._t.join()
        if raise_error and self.error is not None:
            raise self.error


def hold(lib, robot, dar, h, grip, ctx) -> tuple:
    """drinking's "hold" step, pick_up's own loop (rammp_drinking/actions.py 386-427 at 40697ba;
    the session file's writes left out): the fingers opened in the handle (actions._open_in_handle),
    their stop judged (actions._seat); not seated by depth, closed and opened again in place up to
    seat.retry.jiggle_tries times, then re-seated deeper or shallower (actions._reseat_step,
    actions._reseat) at most max_tries depths; no retry left, actions._seat_fail (closed, backed
    out, MoveError). -> (the handle as re-seated, drinking's session values the lift's checks read,
    {at, kind, openings, shift_m})."""
    A, checks, G = lib.actions, lib.checks, lib.D().grasp
    # rammp_drinking >= 0.2.29 simplified hold to a single _open_in_handle(robot, arm, h, grip)
    if not hasattr(A, "_on"):
        at = A._open_in_handle(robot, dar, h, grip)
        s = {"holding": True, "held_at": at, "held_open": False}
        seat = {
            "at": None if at is None else round(float(at), 3),
            "kind": "seated",
            "openings": 1,
            "shift_m": 0.0,
        }
        return h, s, seat
    felt = A._on("touch_bar") or A._on("lift_check") or A._grasp_on("seat")
    tries, depths, jiggles, last, shift = 0, 1, 0, None, 0.0
    while True:
        at, push, before, opened = A._open_in_handle(robot, dar, h, grip, felt)
        if opened or not A._grasp_on("seat"):
            break
        tries += 1
        kind = A._seat(dar, h, grip, at, push, tries)
        if kind is None:
            break
        RT = checks.setting(G, "seat")["retry"]
        if RT["use"] and kind in checks.DEPTH_KINDS and jiggles < int(RT["jiggle_tries"]):
            jiggles += 1  # (on the frame: closed and opened again in place -- the flanks draw the
            ctx.progress("grasp", 0.66, "adjusting the grip on the handle")  # cup onto them)
            grip(float(G.gripper_closed))
            continue
        d = A._reseat_step(kind, last, depths, shift)
        if d is None:
            A._seat_fail(dar, h, grip, kind, at, push, tries)
        ctx.progress("grasp", 0.66, "adjusting the grip on the handle")
        grip(float(G.gripper_closed))
        h = A._reseat(robot, dar, h, d)
        shift, last, depths, jiggles = shift + d, kind, depths + 1, 0
    s = {"holding": True, "held_at": at, "held_open": bool(opened)}
    if push is not None:
        s["push_n"] = push
    if before is not None:
        s["closed_f"] = [float(v) for v in before[:3]]
    if opened:
        kind = "open_hold"
    else:
        kind = checks.seat_verdict(at, push, checks.setting(G, "seat"))[1]
    seat = {"at": None if at is None else round(float(at), 3), "kind": kind,
            "openings": max(tries, 1), "shift_m": round(shift, 4)}  # fmt: skip
    return h, s, seat


def _lift(lib, robot, dar, h, grip, s, lift):
    """drinking's "lift" step to grab_cup_lift_m straight up (not lifted_m: the shelf): a hold
    with the fingers fully open (open_hold) first lifts lift_check.still_m and reads the cup's
    weight (actions._lift_still; not felt, let go there and backed out, a miss), as does
    lift_check (off on Snorlax); the lift refused before it moved, the cup let go where it
    stands and the fingers backed out (actions.let_go_in_place's steps)."""
    from .shelf_grab import GrabFailed

    A, D = lib.actions, lib.D()
    G = D.grasp
    MoveError = _move_error()
    up = np.array([0.0, 0.0, 1.0])
    T0, R0 = dar.tool()
    if s.get("held_open") and hasattr(A, "_lift_still"):
        try:
            A._lift_still(robot, dar, up, s)
        except MoveError as e:
            if "did not rise" not in str(e):
                raise
            grip(float(G.gripper_closed))
            A.out_of_handle(dar, h)
            raise GrabFailed(
                f"missed the handle: the fingers opened fully and {str(e).split(' -- ')[0]} -- "
                f"closed again and backed out"
            ) from e
    elif (
        hasattr(A, "_on")
        and hasattr(A, "_lift_still")
        and A._on("lift_check")
        and not A._on("touch_bar")
        and bool(getattr(D, "lift_check", {}).get("still", True))
    ):
        A._lift_still(robot, dar, up, s)
    try:
        dar.straight(T0 + lift * up, R0, float(G.lift_mps), "the lift", inside=("table",),
                     carrying=True, torque_stop=False)  # fmt: skip
    except MoveError as e:
        if "not moving" not in str(e):
            raise
        grip(float(G.gripper_closed))
        A.out_of_handle(dar, h)
        raise GrabFailed(f"{e}: let go of the cup where it stands and backed out") from e


# ------------------------------------------------------------------ drinking's arm, on this one


def _move_error():
    from rammp_feeding.arm import MoveError

    return MoveError


@contextmanager
def _labelled(arm, kind, label):
    """move_guard.GuardedArm's labelled() where the arm has it (its move log), else nothing."""
    if hasattr(arm, "labelled"):
        with arm.labelled(kind, label):
            yield
    else:
        yield


@contextmanager
def drinking_log(log):
    """rammp_drinking's and rammp_feeding's log lines (the "rammp" logger: the handle's front face,
    the fingers' stop, the seat, a force stop) to `log` while the grab runs."""
    import logging

    class _To(logging.Handler):
        def emit(self, record):
            try:
                log("grab: drinking: " + record.getMessage().strip())
            except Exception:  # noqa: BLE001 -- a log line never stops the grab
                pass

    lg = logging.getLogger("rammp")
    to, level = _To(logging.INFO), lg.level
    lg.addHandler(to)
    if lg.getEffectiveLevel() > logging.INFO:
        lg.setLevel(logging.INFO)
    try:
        yield
    finally:
        lg.removeHandler(to)
        lg.setLevel(level)


class _Force:
    """rammp_feeding's robot as its force module reads it (force.zero, force.ForceGuard):
    ee_wrench(max_age_s, wait_s) -> (arrival, [fx fy fz tx ty tz]) from the arm driver's /ee_state
    (the same estimate: the wrench the world applies to the tool, arm_mount's axes). The arrival
    is when the message came (now less its age); the same message read again keeps its arrival,
    so one reading counts once. RobotError when none is fresh or it is NaN."""

    def __init__(self, arm):
        self._arm, self._last = arm, None

    def ee_wrench(self, max_age_s, wait_s=0.0):
        from rammp_feeding.ros import RobotError

        t_end = time.time() + max(0.0, float(wait_s))
        while True:
            try:
                ee = self._arm.ee_state()
            except Exception as e:
                if not _no_reading(e):
                    raise
                raise RobotError(f"no force estimate on /ee_state ({e})") from e
            age = float(getattr(ee, "age_s", 0.0) or 0.0)
            if age <= float(max_age_s):
                break
            if time.time() > t_end:
                raise RobotError(
                    f"no fresh force estimate on /ee_state (none in the last {max_age_s:.2f} s)"
                )
            time.sleep(0.003)
        w = np.r_[np.asarray(ee.force, dtype=float)[:3], np.asarray(ee.torque, dtype=float)[:3]]
        if not np.all(np.isfinite(w)):
            raise RobotError("the arm's force estimate (/ee_state) is NaN: the arm reports a fault")
        t = time.time() - age
        if self._last is not None and abs(t - self._last) < 1e-3:
            t = self._last
        self._last = t
        return t, w


def _no_reading(e) -> bool:
    """The arm's state read failed for want of a reading (no /ee_state, or a stale one), not a
    cancel, the action's end or an e-stop."""
    try:
        from capability_engine.driver_state import ArmError, StateTimeout
    except ImportError:
        return type(e).__name__ in ("StateTimeout", "ArmError")
    return isinstance(e, StateTimeout) or type(e) is ArmError


def _grip(arm, lib, ctx):
    """drinking's grip(position, speed, force) -> where the fingers stopped (its engine's _grip:
    drinking.grasp.gripper_speed / gripper_force where none is given, gripper_timeout_s), with
    grip.position, the re-reader its hold_settle and held_check read."""
    A, G = lib.actions, lib.D().grasp

    def grip(position, speed=None, force=None):
        ctx.checkpoint()
        speed, force = lib.config.grip_args(speed, force)
        if not arm.gripper(float(position), float(G.gripper_timeout_s), force=force, speed=speed):
            raise _move_error()(f"the gripper: {getattr(arm, 'last_error', '') or 'refused'}")
        return A.fingers(arm)

    grip.position = lambda: A.fingers(arm)
    return grip


class _DrinkArm:
    """rammp_feeding's Arm as drinking's pick steps drive it: tool() and straight(). A straight
    line is planned by dense IK from where the arm is (microwave_grab's plan_line, the tool's
    orientation kept: every line of the pick is at the one level grasp orientation), checked at
    true size against the fridge, its door and the shelves (PATH_CLEAR_M) and, unless it carries
    the cup, against the cup (CUP_CLEAR_M), with the fingers as they are, then sent as one joint
    trajectory timed so the tool cruises at `mps` (cruise_plan, as rammp_feeding's own line; the
    minimum-jerk profile peaking at it, take_out.straight_plan's, took 1.875 x as long), through
    the arm's own execute_joint_trajectory (the body
    check of move_guard.GuardedArm). `check` (a force guard) is polled as its motion monitor:
    a reason stops the arm there. MoveError as rammp_feeding's: "REFUSED ... -- not moving",
    "STOPPED: why", or the driver's end. Under ARRIVED_M: no move."""

    def __init__(self, arm, model, pm, cw, take_out, ctx, checker, cup_check, closed):
        self.arm, self.model, self.pm, self.cw, self.take_out = arm, model, pm, cw, take_out
        self.ctx, self.checker, self.cup_check, self.closed = ctx, checker, cup_check, closed
        self.sent = []  # (label, mps, points): the lines sent

    def q(self):
        return np.asarray(self.arm.raw_joints(), dtype=float)

    def tool(self, q=None):
        T = self.model.fk(self.q() if q is None else np.asarray(q, dtype=float))
        return np.asarray(T[:3, 3], dtype=float).copy(), np.asarray(T[:3, :3], dtype=float).copy()

    def _fingers(self):
        try:
            at = float(self.arm.gripper_state().position)
        except Exception:  # noqa: BLE001 -- not served: checked closed
            return self.closed
        return min(max(at, 0.0), 1.0) * self.pm.GRIPPER_FULL_RAD

    def straight(self, Tg, Rg, mps, label, inside=(), carrying=False, torque_stop=True,
                 check=None, **kw):  # fmt: skip
        MoveError = _move_error()
        pm = self.pm
        self.ctx.checkpoint()
        q0 = self.q()
        delta = np.asarray(Tg, dtype=float) - self.tool(q0)[0]
        if float(np.linalg.norm(delta)) < ARRIVED_M:
            return [q0]
        fingers = (self._fingers(),) if not carrying else (self._fingers(), self.closed)
        try:
            qs = list(pm.plan_line(self.model, q0, delta, label))
            path_check(self.cw, pm, self.checker, qs, PATH_CLEAR_M, fingers, self.ctx, label)
            if not carrying:
                path_check(self.cw, pm, self.cup_check, qs, CUP_CLEAR_M, fingers, self.ctx,
                           f"{label} (the cup)")  # fmt: skip
            plan = cruise_plan(pm, self.model, qs, mps)
            scale = _speed_scale(pm, self.model, plan, mps, label)
        except (pm.Refused, self.cw.InvalidGeometry) as e:
            raise MoveError(f"{label} REFUSED: {e} -- not moving") from e
        import rammp_arm

        stopped = []

        def monitor():
            why = check(None, None, None)
            if why:
                stopped.append(why)
                return True
            return False

        self.sent.append((label, float(mps), len(qs)))
        with _labelled(self.arm, "line", f"grab: {label}"):
            res = self.arm.execute_joint_trajectory(
                rammp_arm.JOINTS,
                zip(plan.t, plan.q, plan.qd, strict=True),
                speed_scale=scale,
                **({} if check is None else {"monitor": monitor}),
            )
        if stopped:
            raise MoveError(f"{label} STOPPED: {stopped[0]}")
        code = getattr(res, "error_code", pm.SUCCESSFUL)
        if code != pm.SUCCESSFUL:
            raise MoveError(f"{label}: the arm driver ended it ({code} "
                            f"{getattr(res, 'error_string', '')})")  # fmt: skip
        time.sleep(float(getattr(pm, "SETTLE_AFTER_S", 0.0)))
        return qs


def cruise_plan(pm, model, qs, mps: float):
    """(t, q, qd) for the joint waypoints qs (kept exactly: the ones checked), the tool along them
    from rest at a constant acceleration to `mps`, cruising, and to rest: a trapezoid on the tool's
    distance (pm.pose_lengths). The acceleration: LINE_ACCEL_MPS2, or the minimum-jerk profile's
    own peak at mps where that is higher (1.642 mps^2 / L: never slower than take_out's
    straight_plan), lowered so no joint's speed changes faster than JOINT_ACCEL_RAD_S2 (never below
    the minimum-jerk's). A line too short to reach mps: a triangle."""
    from .body_layers import unwrap

    qs = unwrap(qs)
    seg = np.asarray(pm.pose_lengths(model, qs), dtype=float)
    L = float(np.sum(seg))
    if L < 1e-6:
        raise pm.Refused("straight path has zero length")
    v = float(mps)
    a_mj = 1.642 * v * v / L  # 5.7735 L / T^2 at T = 1.875 L / v
    dqds = float(np.max(np.max(np.abs(np.diff(qs, axis=0)), axis=1) / np.maximum(seg, 1e-9)))
    a = max(a_mj, min(LINE_ACCEL_MPS2, JOINT_ACCEL_RAD_S2 / max(dqds, 1e-9)))
    if v * v / a > L:  # a triangle
        v = math.sqrt(a * L)
    t_a, s_a = v / a, 0.5 * v * v / a
    T = 2.0 * t_a + (L - 2.0 * s_a) / v
    s = np.r_[0.0, np.cumsum(seg)]
    down = T - np.sqrt(np.maximum(2.0 * (L - s) / a, 0.0))
    t = np.where(s < s_a, np.sqrt(2.0 * s / a), np.where(s <= L - s_a, t_a + (s - s_a) / v, down))
    t[0], t[-1] = 0.0, T
    if np.any(np.diff(t) <= 0):
        raise pm.Refused("straight path has repeated time samples")
    qd = np.gradient(qs, t, axis=0)
    qd[0] = qd[-1] = 0.0
    return SimpleNamespace(success=True, q=qs, t=t, qd=qd)


def _speed_scale(pm, model, plan, mps, label) -> float:
    """take_out.run_insertion_plan's timing: the speed scale that makes the tool's fastest segment
    `mps`; the arm must be at the plan's start."""
    times = np.asarray(plan.t, dtype=float)
    travel = np.asarray(pm.pose_lengths(model, plan.q), dtype=float)
    peak = float(np.max(travel / np.maximum(np.diff(times), 1e-6)))
    scale = min(LINE_SPEED_MAX, float(mps) / max(peak, 1e-6))
    if scale < 0.01:
        raise pm.Refused(f"{label}: required speed scale is below the driver minimum")
    return scale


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


def feasible(item, front, cfg, above, urdf=None, libs=None, log=lambda s: None) -> tuple:
    """(True, '') when some arm shape takes the cup by its handle where the scan's cup puts it
    (nominal_handle: pointing left, square to the arm), checked as the grab checks it without the
    camera and cuRobo's plan: drinking's grasp poses, the way in, the deepest re-seat and the
    lift at true size against the fridge, its door, the shelves and the cup (way_checks), in
    drinking's arm_shape order (shapes: none nearer a joint limit than min_limit_margin_deg),
    cuRobo's goal test at pre (goal_check, with
    `urdf`) and the user and the seat (body_layers: they move with the arm, so the chair's place
    does not matter). Else (False, the first shapes' reasons). `libs` as grab_cup's."""
    got = _nominal_shapes(item, front, cfg, above, urdf, libs, log, _body_check(log), want=1)
    if got.error:
        return False, got.error
    if got.seeds:
        return True, ""
    return False, "no way into the cup's handle: " + "; ".join(got.why[:3])


PREP_SHAPES = 2  # prepare(): the nominal handle's arm shapes kept as the grab's IK seeds


@dataclass
class Prep:
    """prepare()'s: what the grab reuses after its look."""

    model: object  # place_motion.Model, loaded
    seeds: list  # arm shapes at the nominal pre that passed every check, in arm_shape order
    why: list  # the shapes refused, why
    seconds: float
    error: str = ""  # '' or why there are no seeds at all (no IK, ...)


def prepare(item, front, cfg, above, q_seed=None, urdf=None, libs=None, measure=None) -> Prep:
    """The grab's search for an arm shape at pre done on the nominal handle while the arm moves to
    the pre-look (CupStrategy.warm; robot log 12-09: 8.6 s after the handle was found, IK from 28
    seeds and the true-size checks of each shape): the handle where pre_look puts it
    (nominal_handle,
    grab_cup_scene_offset_m moving it, the cup and the fridge as the grab does), the first
    PREP_SHAPES shapes that pass feasible's checks, the user and the seat by `measure` (the move
    guard's), nearest `q_seed` (the move out's end) first. The grab seeds its IK at the measured
    pre with them and its own joints (a few solves) and judges those first; place_motion's Model
    loaded once for both."""
    body = None
    if measure is not None:

        def body(path):
            pc = measure(np.asarray(path, dtype=float))
            return "" if pc.ok else f"the body check: {pc.why}"

    return _nominal_shapes(item, front, cfg, above, urdf, libs, lambda s: None,
                           body or (lambda path: ""), want=PREP_SHAPES, q_seed=q_seed,
                           moved=True)  # fmt: skip


def _nominal_shapes(item, front, cfg, above, urdf, libs, log, body, want=1, q_seed=None,
                    moved=False) -> Prep:  # fmt: skip
    """feasible's and prepare's search on the nominal handle (their docs): up to `want` shapes.
    `moved`: the scene moved by grab_cup_scene_offset_m, as the grab moves it."""
    from scipy.spatial.transform import Rotation

    from .shelf_grab import path_boxes

    t0 = time.monotonic()
    if libs is None:
        from microwave_grab import collision_world, place_motion

        lib = drinking()
    else:
        lib, place_motion, collision_world = libs, libs.pm, libs.cw
    D = lib.D()
    G = D.grasp
    cfg = {**_params(), **cfg}
    p, R = nominal_handle(item, front, cfg=cfg)
    h = SimpleNamespace(p=p, R=R)
    d = scene_offset(h, cfg) if moved else None
    if d is not None:
        h, item, front = moved_scene(h, item, front, d)
    P = lib.handle.grasp_poses(h)
    p_pre, Rt = (np.asarray(v, dtype=float) for v in P["pre"])
    lift = float(cfg["grab_cup_lift_m"])
    axis = cup_axis(item, front)
    cup = cup_boxes(axis, R, top=max(float(item.size[2]), handle_height(cfg) + 0.07),
                    straw=cup_height(cfg))  # fmt: skip
    closed = float(G.gripper_closed) * place_motion.GRIPPER_FULL_RAD
    seat = lib.checks.setting(G, "seat")
    seated = 0.5 * (float(seat["stop_min"]) + float(seat["stop_max"]))
    seated *= place_motion.GRIPPER_FULL_RAD
    deeper = float(seat["retry"]["max_shift_m"]) if seat["retry"]["use"] else 0.0
    roomy, floor = margins(lib, G)
    model = place_motion.Model()
    goal = goal_check(item, front, cfg, above, urdf, log)
    checker = place_motion.Checker(
        model, path_boxes(item, front, cfg, above)
    )
    cup_check = place_motion.Checker(model, cup)
    ctx, why, good = _NoCtx(), [], []

    def judge(k, q_pre):
        return way_checks(model, place_motion, collision_world, checker, cup_check, q_pre, P,
                          lift, -R[:, 2], deeper, closed, seated, ctx, why, k)  # fmt: skip

    def done(error=""):
        return Prep(model, good, why, time.monotonic() - t0, error)

    try:
        quat = Rotation.from_matrix(Rt).as_quat()
        seeds = [np.radians(s) for s in SEEDS_DEG]
        if q_seed is None:
            q_seed, seeds = seeds[0], seeds[1:]
        cands = pre_candidates(model, p_pre, quat, q_seed, seeds)
        if not cands:
            return done("the arm can't reach in front of the cup's handle (no IK)")
        for k, q_pre, (way_in, line_up) in shapes(cands[:MAX_SHAPES], judge, roomy, floor, why):
            g_why = goal(q_pre) or body(np.asarray([*way_in, *line_up[1:]]))
            if g_why:
                why.append(f"arm shape {k + 1}: {g_why}")
                continue
            good.append(np.asarray(q_pre, dtype=float))
            if len(good) >= want:
                break
    finally:
        checker.close()
        cup_check.close()
    return done()


class _NoCtx:
    def checkpoint(self):
        pass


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
