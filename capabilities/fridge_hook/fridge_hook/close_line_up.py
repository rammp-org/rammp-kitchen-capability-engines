"""Parking the chair for the close, on the scene camera, before the UI's Close Fridge Door moves anything (node param
`ui_close_line_up`, off by default): the microwave's floor box (rammp-kitchen-capability-engines #173,
microwave/floor_box.py) for close_base.

Where the chair stands decides whether close_base plans. Its own checks refuse a chair too close to the open door
("the chair is inside the planned door clearance": 12-10 05:25 and 05:25:51, the hinge 0.68-0.69 m ahead) or too far
("move the chair closer"), and the region where it plans is different with the container in the hand (the push is
raised over the handle and the hand stays level: the 12-10 bench sweep, 605 chair positions). So there are two
targets, TARGETS[False] (empty) and TARGETS[True] (holding), each the fridge as arm_mount should see it: the hinge
(x, y) and the heading of the cabinet front (into the fridge), at the middle of the region close_base planned in that
sweep.

- Measuring: close_base's own scene look (base_close.cloud, fit_planes, find_door) on the scene RGB-D camera: the
  hinge and the cabinet front's outward normal, in arm_mount. Pinned in odom by line_up.Tracker: fixed once by two
  looks that agree, then moved by wheel odometry alone, as the microwave's floor box (RELOOK: no second look once the
  chair stands still, unlike the open's guide). In the twin a look from near the holding target could take the
  fridge's inside wall for the door (two near-parallel planes facing the chair) and put the hinge 7.6 cm or 5 deg
  off, where the first look from the open's park had it within 3 cm and 1 deg of the twin's truth; a second look then
  moved the box by up to 17 cm, in the twin on 12-10.
- The goal: base_link where arm_mount sees the fridge as the target has it. The box on the floor is the chair's
  footprint there, grown by the tolerance; "parked" is ParkModel's (the chair inside the tolerance, settled).
- On screen (ramms_ui_tools' floor box): the scene camera with the box on the floor, yellow (green once parked), a map
  of it in a corner, and the next move in words. The person presses Close the door (or Close anyway at any time).

Nothing here moves the arm or the chair: close_base looks again and plans from wherever the chair is when pressed.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, replace

import cv2
import numpy as np
from ramms_ui_tools.canvas import Canvas
from ramms_ui_tools.lineup import box_sentence, box_zone, floorbox_overlay
from ramms_ui_tools.parking import (
    NO_POSE,
    PARKED,
    Face,
    FloorZone,
    ParkBox,
    Parking,
    ParkModel,
    Pose2D,
    Tolerance,
    _ipts,
    _roi_draw,
)
from ramms_ui_tools.placement import GEN15_FOOTPRINT, Slack, grown_box
from ramms_ui_tools.style import DARK_TEXT, SUCCESS, TEXT_LABEL_SELECTED

from . import base_close
from .line_up import _T, T_BASE_ARM_GEN15, Tracker, spot_for

BUTTON_CLOSE, BUTTON_ANYWAY = "Close the door", "Close anyway"
# gen_1_5's chair, centred on its drive axle (base_link), as the microwave's guide draws it. line_up.FOOTPRINT (the
# toolkit's default) reaches 1.1 m ahead of base_link and 0.1 m behind: its box would be drawn 0.49 m toward the fridge
FOOTPRINT = GEN15_FOOTPRINT
# After this many looks that found no door, and none found yet, the panel says why it is waiting (as the open's, #220)
UNSEEN_LOOKS = 3
UNSEEN = (
    "The camera can't see the open fridge door yet. Turn the chair toward the fridge with the door open, then hold "
    "still."
)


@dataclass(frozen=True)
class FridgeAt:
    """The fridge as arm_mount sees it: the hinge (x, y, m) and the heading of the cabinet front into the fridge
    (deg, CCW from arm_mount's x), as close_base's look reports them (hinge; front_n turned round)."""

    x: float
    y: float
    yaw_deg: float


# Where close_base plans, as its look sees the fridge (gen_1_5, the 12-09 door, the 12-10 bench sweep): the
# middle of the region it planned on the bench, empty and holding the container
TARGETS = {
    False: FridgeAt(0.96, 0.05, 0.0),
    True: FridgeAt(1.06, -0.07, 4.0),
}
# Look again once the chair stands still (line_up.Tracker.watch, the open's guide). Off: one fix, then odometry alone
# (odometry drifts 2-4 cm over a 0.5 m drive, the microwave's guide 12-09; the look's plane choice is worse, above)
RELOOK = False
FACE_DEPTH_M = 0.6  # the fridge drawn this deep behind its front on the map
FEED_HZ = 10.0
LOOP_S = 0.05
PANEL_MIN_S = 1.5
BEAT_S = 20.0  # ctx.progress while the person drives: the orchestrator cancels a run silent for 120 s


# ---------------------------------------------------------------------------- geometry


def _pose(T) -> Pose2D:
    return Pose2D(float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0]))


def front_of(door) -> Face:
    """The closed door's front as a Face, in the look's frame (arm_mount): centred DOOR_WIDTH_M / 2 from the hinge
    along the cabinet front, its yaw the front's outward normal (toward the chair). `door`: base_close.find_door's."""
    fn = np.asarray(door["front_n"], float)[:2]
    yaw = math.atan2(fn[1], fn[0])
    left = np.array([-math.sin(yaw), math.cos(yaw)])  # the face's y: along the front, from the hinge over the door
    c = np.asarray(door["hinge"], float)[:2] + left * base_close.DOOR_WIDTH_M / 2.0
    return Face(float(c[0]), float(c[1]), yaw, base_close.DOOR_WIDTH_M, FACE_DEPTH_M, "fridge")


def fridge_frame(face: Face) -> Pose2D:
    """The hinge, x into the fridge, in the face's frame W (front_of's inverse for the hinge)."""
    h = face.frame.points([[0.0, -face.width / 2.0]])[0]
    return Pose2D(float(h[0]), float(h[1]), math.remainder(face.yaw + math.pi, 2 * math.pi))


def goal_for(face: Face, target: FridgeAt, T_base_arm) -> Pose2D:
    """base_link's pose in the face's frame W where arm_mount sees the fridge as `target` has it."""
    fridge_in_arm = Pose2D(target.x, target.y, math.radians(target.yaw_deg))
    return fridge_frame(face) * fridge_in_arm.inverse() * _pose(T_base_arm).inverse()


def fridge_seen(face: Face, pose: Pose2D, T_base_arm) -> FridgeAt:
    """How arm_mount sees the fridge (face in W) with base_link at `pose` in W: goal_for's inverse."""
    f = (pose * _pose(T_base_arm)).inverse() * fridge_frame(face)
    return FridgeAt(f.x, f.y, math.degrees(f.yaw))


def tolerance_from(cfg) -> Tolerance:
    """The node's close_line_up_along_m / _across_m / _yaw_deg as the guide's Tolerance."""
    return Tolerance(
        float(cfg["close_line_up_along_m"]), float(cfg["close_line_up_across_m"]), float(cfg["close_line_up_yaw_deg"])
    )


def floor_box(goal: Pose2D, tolerance: Tolerance) -> ParkBox:
    """The box to park inside: the chair's footprint at `goal`, grown by the tolerance on every side."""
    a, s, w = tolerance.along, tolerance.across, tolerance.yaw_deg
    return ParkBox(goal, grown_box(FOOTPRINT, Slack(ahead=(-a, a), left=(-s, s), yaw=(-w, w))))


def look(frame):
    """close_base's look on one scene-camera frame: find_door's dict (arm_mount) or None."""
    T = frame.get("base_T_cam")
    if T is None:
        return None
    points, _ = base_close.cloud(frame)
    return base_close.find_door(base_close.fit_planes(points, T[:3, 3]))


# ---------------------------------------------------------------------------- the drawing


class ParkedZone(FloorZone):
    """FloorZone drawn green (the style's SUCCESS) instead of yellow: the chair is parked in the box. The microwave's
    (floor_box.ParkedZone: FloorZone.draw of ramms_ui_tools 1f9e6b3 with the colour swapped)."""

    def draw(self, canvas, layout) -> None:
        if not self.outline:
            return
        F = np.array([layout.to_frame(p) for p in self.outline])
        t = canvas.px(4)
        sx0, sy0, sx1, sy1 = layout.shown

        def paint(roi, ox, oy):
            poly = _ipts(F, ox, oy)
            mask = np.zeros(roi.shape[:2], np.uint8)
            cv2.fillPoly(mask, [poly], 255, cv2.LINE_AA, shift=4)
            Canvas(roi, canvas.bgr).tint(mask, 0, 0, SUCCESS, 0.28)
            dark, green = canvas.c(DARK_TEXT), canvas.c(SUCCESS)
            cv2.polylines(roi, [poly], True, dark, t + canvas.px(4), cv2.LINE_AA, shift=4)
            cv2.polylines(roi, [poly], True, green, t, cv2.LINE_AA, shift=4)
            if self.front:
                fr = _ipts([layout.to_frame(p) for p in self.front], ox, oy)
                cv2.polylines(roi, [fr], False, dark, 2 * t + canvas.px(4), cv2.LINE_AA, shift=4)
                cv2.polylines(roi, [fr], False, green, 2 * t, cv2.LINE_AA, shift=4)

        pad = 2 * t + canvas.px(8)
        lo, hi = F.min(axis=0) - pad, F.max(axis=0) + pad
        _roi_draw(canvas, (max(lo[0], sx0), max(lo[1], sy0), min(hi[0], sx1), min(hi[1], sy1)), paint)
        inside = F[(F[:, 0] >= sx0) & (F[:, 0] < sx1) & (F[:, 1] >= sy0) & (F[:, 1] < sy1)]
        if not self.label or len(inside) == 0:
            return
        cx, cy = F.mean(axis=0)
        px = canvas.px(TEXT_LABEL_SELECTED)
        tw, th = canvas.text_size(self.label, px)
        pw, ph = tw + 2 * canvas.px(14), th + 2 * canvas.px(5)
        x = min(max(cx - pw / 2, sx0 + canvas.px(8)), sx1 - pw - canvas.px(8))
        y = min(max(cy - ph / 2, sy0 + canvas.px(8)), sy1 - ph - canvas.px(8))
        canvas.pill(self.label, x, y, px, SUCCESS, DARK_TEXT)


def zone_for(zone: FloorZone | None, parking: Parking | None) -> FloorZone | None:
    """The box on the camera image: green once the chair is parked in it, else as drawn (yellow)."""
    if zone is None or parking is None or parking.state != PARKED:
        return zone
    return ParkedZone(zone.outline, zone.front, "parked", zone.z)


# ---------------------------------------------------------------------------- the target


class Target:
    """The fridge's face and the chair's goal in odom, fixed by one fix; then the words from the chair's odometry."""

    def __init__(self, face: Face, target: FridgeAt, T_base_arm, tolerance: Tolerance, clock=time.monotonic):
        self.face, self.clock = face, clock
        self.goal = goal_for(face, target, T_base_arm)
        self.box = floor_box(self.goal, tolerance)
        self.model = ParkModel(
            spot_for(face, self.goal, tolerance, FOOTPRINT), face, FOOTPRINT, task="close the door", settle_s=0.6
        )

    def update(self, pose: Pose2D | None) -> Parking:
        """The words for the chair at `pose` (odom) now."""
        if pose is None:
            return Parking(NO_POSE, footprint=FOOTPRINT, label="fridge")
        p = self.model.update(pose, self.clock())
        return replace(p, box=self.box.moved(pose.inverse()))  # the map draws the box, not the chair-sized goal


class Guide:
    """The looks, the fix in odom and the target, without ROS: `odom()` gives base_link in odom now (or None)."""

    def __init__(self, target: FridgeAt, T_base_arm, tolerance: Tolerance, odom, clock=time.monotonic):
        self.fridge, self.T_base_arm, self.tolerance, self.clock = target, T_base_arm, tolerance, clock
        self.tracker = Tracker(odom, clock)
        self.target = None  # Target, once the tracker has fixed the face in odom

    def measured(self, door, P: Pose2D | None) -> None:
        """A look (find_door's dict or None) and the chair's odom pose when its frame was taken."""
        if door is None or P is None:
            return
        self.tracker.add(front_of(door).moved(_pose(self.T_base_arm)), P)
        face = self.tracker.face_W
        if face is not None and (self.target is None or face is not self.target.face):
            self.target = Target(face, self.fridge, self.T_base_arm, self.tolerance, self.clock)

    def wants_looks(self) -> bool:
        return self.tracker.wants_looks

    def update(self, pose: Pose2D | None) -> Parking:
        if RELOOK:
            self.tracker.watch(pose, self.clock())
        if self.target is None:
            return Parking(NO_POSE, footprint=FOOTPRINT, label="fridge")
        return self.target.update(pose)


# ---------------------------------------------------------------------------- on the robot


def tf_fns(tf_buffer):
    """tf(target, source, stamp=None) -> 4x4 or None, and odom(stamp=None) -> base_link's Pose2D in odom or None."""
    from rclpy.time import Time
    from scipy.spatial.transform import Rotation

    def tf(target, source, stamp=None):
        try:
            t = tf_buffer.lookup_transform(target, source, Time() if stamp is None else Time.from_msg(stamp))
            t = t.transform
        except Exception:  # noqa: BLE001 -- tf2's exceptions: none (or not yet at that stamp: the newest)
            if stamp is None:
                return None
            return tf(target, source)
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]).as_matrix()
        T[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
        return T

    def odom(stamp=None):
        T = tf("odom", "base_link", stamp)
        return None if T is None else _pose(T)

    return tf, odom


def words(parking: Parking, n_looks: int, n_found: int) -> tuple[str, tuple]:
    """The panel's words and their key: box_sentence's, or why it is still waiting once UNSEEN_LOOKS looks have found
    no door and none has been found yet."""
    if parking.state == NO_POSE and n_found == 0 and n_looks >= UNSEEN_LOOKS:
        return UNSEEN, ("unseen",)
    return box_sentence(parking, "fridge", BUTTON_CLOSE, BUTTON_ANYWAY)


def run(
    engine,
    ctx,
    ui,
    camera,
    holding: bool,
    tolerance: Tolerance,
    timeout_s: float,
    log,
    target: FridgeAt | None = None,
):
    """The floor box on the UI until the person presses Close the door (or Close anyway); returns whether the chair
    was parked then. `camera`: the scene RGB-D camera (the node's _scene_camera: grab(), tf_buffer, base_frame,
    topics). Raises Cancelled on Stop (ui), TimeoutError past `timeout_s`, RuntimeError without odometry."""
    from ramms_ui_tools import ros as uiros

    from fridge_hook._door import common as dc

    target = target or TARGETS[bool(holding)]
    tf, odom = tf_fns(camera.tf_buffer)
    if odom() is None:
        raise RuntimeError("close line-up: no odometry (odom -> base_link)")
    T_base_arm = tf("base_link", camera.base_frame)
    if T_base_arm is None:
        log(f"close line-up: no TF base_link <- {camera.base_frame}: gen_1_5's {T_BASE_ARM_GEN15}")
        T_base_arm = _T(*T_BASE_ARM_GEN15)
    g = Guide(target, T_base_arm, tolerance, odom)
    lock = threading.Lock()
    state = {"parking": None, "K": None}
    feed = uiros.overlay_feed(ctx, hz=FEED_HZ, logger=engine.get_logger())
    uiros.subscribe_camera(engine, feed, camera.topics[0])

    def frame(_now):
        src = feed.source  # the scene image on screen: the box projected with the camera where it was then
        with lock:
            p, t, K = state["parking"], g.target, state["K"]
        zone = None
        if src is not None and t is not None and K is not None:
            T_W_cam = tf("odom", src.header.frame_id, src.header.stamp)
            if T_W_cam is not None:
                zone = box_zone(t.box, np.linalg.inv(T_W_cam), K)
        return floorbox_overlay(p, zone_for(zone, p), appliance="fridge", button=BUTTON_CLOSE)

    feed.set_overlay(frame)
    feed.start()
    ui.show_overlay()
    t0 = beat = time.monotonic()
    said, said_at, fixed, n_looks, n_found = None, 0.0, None, 0, 0
    log(f"close line-up: {'holding' if holding else 'empty'}, the fridge wanted at {target}")
    try:
        while True:
            now = time.monotonic()
            if now - t0 > timeout_s:
                raise TimeoutError(f"close line-up: not parked in {timeout_s:.0f} s")
            if now - beat >= BEAT_S:
                ctx.progress("close_base", 0.0, "parking at the fridge")
                beat = now
            if g.wants_looks():  # else odometry alone moves the box
                door, f = None, None
                try:
                    f = camera.grab()
                    with dc.quiet():
                        door = look(f)
                except Exception as error:  # noqa: BLE001 -- one bad frame is a look that found nothing
                    log(f"close line-up: look failed: {error!r}")
                n_looks += 1
                n_found += door is not None
                with lock:
                    if f is not None:
                        state["K"] = f["K"]
                    g.measured(door, odom((f or {}).get("stamp")))
            with lock:
                p = g.update(odom())
                state["parking"] = p
                t = g.target
            if t is not None and t is not fixed:
                fixed = t
                seen = fridge_seen(t.face, odom() or t.goal, T_base_arm)
                log(
                    f"close line-up: fixed in odom: chair goal ({t.goal.x:.3f}, {t.goal.y:.3f}, "
                    f"{math.degrees(t.goal.yaw):.1f} deg); the fridge seen now at ({seen.x:.3f}, {seen.y:.3f}, "
                    f"{seen.yaw_deg:.1f} deg) ({n_found}/{n_looks} looks found it)"
                )
            text, key = words(p, n_looks, n_found)
            if key != said and now - said_at >= PANEL_MIN_S:
                button = BUTTON_CLOSE if p.state == PARKED else BUTTON_ANYWAY
                ui.send(text, [{"button_id": "close", "label": button}, {"button_id": "stop", "label": "Stop"}])
                said, said_at = key, now
                off = p.offset
                log(
                    f"close line-up: {p.state}"
                    + (
                        ""
                        if off is None
                        else f", {p.distance * 100:.0f} cm to go ({off.ahead * 100:+.0f} cm ahead, "
                        f"{off.left * 100:+.0f} cm left, {math.degrees(off.yaw):+.0f} deg)"
                    )
                )
            if ui._wait({"close"}, LOOP_S) == "close":  # Stop raises (ui's own cancel)
                parked = p.state == PARKED
                off = p.offset
                log(
                    f"close line-up: Close pressed, {'parked' if parked else 'NOT parked (close anyway)'}"
                    + (
                        ""
                        if off is None
                        else f", {off.ahead * 100:+.1f} cm ahead, {off.left * 100:+.1f} cm left, "
                        f"{math.degrees(off.yaw):+.1f} deg"
                    )
                )
                return parked
    finally:
        feed.stop()
