"""The chair driven to the microwave on the scene camera (node param `ui_line_up_mode` floor_box_scene or
floor_box_wrist, a PoC after ramms_ui_tools' example 13, "the floor box").

The microwave is measured once, and that gives where the chair should stand (config/start_placement.json), fixed in
odom. The UI's camera overlay shows the scene camera with a yellow box on the floor there (the chair's footprint grown
by the line-up's tolerance), a map of the same box in a corner, and the next moves in words. While the person drives,
only the chair's wheel odometry moves the box on screen: nothing is measured again, so nothing jumps. The person
presses Open the door (or Open anyway) when parked.

The close (`close_target`, node param `ui_close_line_up`) shows the same box at the goal for this hand
(close_line_up.goal: empty, or holding the container; config/close_placement.json), placed from the door file (in
arm_mount as the open saw it) and the chair's pose in odom when the open took the handle (CHAIR_KEY in the door file).
Nothing is measured for it; the person presses Close the door (or Close anyway), and the node then moves the door file
by the chair's drive since the grasp (node._move_door_file, close_line_up.after_drive), so the close plans on the door
where it is from where the chair stopped.

Where the measurement comes from (try both):
- scene (`scene_target`), before the arm moves: odom3d's tracked 3D box (/perception/object_detections), which can't
  see the handle: the handle is placed on the box's front by a calibration (HANDLE_ON_BOX; 12-09, 4 opens: ~8 cm,
  8.5 deg).
- wrist (`wrist_target`), at the view pose: the open's own handle detector on the wrist camera, LOCK_N looks.
Nothing here moves the arm or the chair."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import replace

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
    _ipts,
    _roi_draw,
    face_from_box,
)
from ramms_ui_tools.placement import Slack, grown_box
from ramms_ui_tools.style import DARK_TEXT, SUCCESS, TEXT_LABEL_SELECTED

from .line_up import (
    _T,
    BUTTON_ANYWAY,
    BUTTON_OPEN,
    FOOTPRINT,
    LOCK_N,
    Front,
    _median_face,
    spot_for,
    start_front,
    start_placement,
    tf_fns,
)

# The handle on odom3d's microwave box (12-09, 4 opens: sd 3.8 / 5.8 cm, 7.7 deg): this far along the box's face toward
# the chair (+: right of someone facing the microwave) and out of it (-: behind it), and the door's outward normal
# turned this far (CCW) from the face's
HANDLE_ON_BOX = (0.101, -0.066)
DOOR_YAW_ON_BOX_DEG = -11.4
DOOR_WIDTH_M, DOOR_DEPTH_M = 0.303, 0.30
BOX_MEDIAN_N = 15  # the microwave's face in odom: the median of this many boxes, taken once
WRIST_TRIES = 12  # frames for the wrist's LOCK_N looks
FEED_HZ = 10.0
LOOP_S = 0.05
PANEL_MIN_S = 1.5
BEAT_S = 20.0  # ctx.progress while the person drives: the orchestrator cancels a run silent for 120 s
BUTTON_CLOSE, BUTTON_CLOSE_ANYWAY = "Close the door", "Close anyway"
CHAIR_KEY = "chair_in_odom"  # the door file's [x, y, yaw]: base_link in odom when the open took the handle


def _pose(T) -> Pose2D:
    return Pose2D(float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0]))


def door_from_box(face: Face) -> Face:
    """The door's front (centred on the handle, its outward normal's heading) from odom3d's box face, in the same
    frame, by HANDLE_ON_BOX."""
    out = np.array([math.cos(face.yaw), math.sin(face.yaw)])
    right = np.array([-out[1], out[0]])  # z x out: right of someone facing the microwave
    h = np.array([face.x, face.y]) + HANDLE_ON_BOX[0] * right + HANDLE_ON_BOX[1] * out
    return Face(
        float(h[0]), float(h[1]), face.yaw + math.radians(DOOR_YAW_ON_BOX_DEG), DOOR_WIDTH_M, DOOR_DEPTH_M, "microwave"
    )


def goal_for(door: Face, T_base_arm, chair=None) -> Pose2D:
    """base_link's pose (door's frame) where the arm base stands as in start_placement.json: `out_m` out from the door
    at the handle, `right_m` to its right (seen facing the microwave), turned `yaw_deg` (+: to that right) from facing
    it. The microwave's frame (placement.py): x the door's outward normal, y = z x x."""
    c = chair or start_placement()["chair_in_microwave"]
    M = _T(door.x, door.y, 0.0, door.yaw)
    arm_in_M = _T(c["out_m"], c["right_m"], 0.0, math.pi - math.radians(c["yaw_deg"]))
    Tb = np.asarray(T_base_arm, float)
    T_arm_base = np.linalg.inv(_T(Tb[0, 3], Tb[1, 3], 0.0, math.atan2(Tb[1, 0], Tb[0, 0])))
    return _pose(M @ arm_in_M @ T_arm_base)


def floor_box(goal: Pose2D, tolerance) -> ParkBox:
    """The box to park inside: the chair's footprint at `goal`, grown by the tolerance on every side (placement's
    grown_box: the larger of the move and the corners' sweep through the turn)."""
    a, s, w = tolerance.along, tolerance.across, tolerance.yaw_deg
    return ParkBox(goal, grown_box(FOOTPRINT, Slack(ahead=(-a, a), left=(-s, s), yaw=(-w, w))))


class ParkedZone(FloorZone):
    """FloorZone drawn green (the style's SUCCESS) instead of yellow: the chair is parked in the box. FloorZone.draw
    (ramms_ui_tools 1f9e6b3) with the colour swapped; ramms_ui_tools has no colour for it yet."""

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


class Target:
    """The door and the chair's goal in odom, fixed once; then the words for the chair from its odometry alone."""

    def __init__(self, door: Face, goal: Pose2D, tolerance, clock=time.monotonic, task="open the door"):
        self.door, self.goal, self.clock = door, goal, clock
        self.box = floor_box(goal, tolerance)
        self.model = ParkModel(spot_for(door, goal, tolerance), door, FOOTPRINT, task=task, settle_s=0.6)

    def update(self, pose: Pose2D | None) -> Parking:
        """The words for the chair at `pose` (odom) now."""
        if pose is None:
            return Parking(NO_POSE, footprint=FOOTPRINT, label="microwave")
        p = self.model.update(pose, self.clock())
        return replace(p, box=self.box.moved(pose.inverse()))  # the map draws the box, not the chair-sized goal


def scene_target(box_faces, T_base_arm, tolerance) -> Target:
    """From odom3d's box faces (odom): their median, the handle on it by the calibration, the goal by goal_for."""
    door = door_from_box(_median_face(box_faces))
    return Target(door, goal_for(door, T_base_arm), tolerance)


def wrist_target(face_W: Face, T_base_arm, width, tolerance) -> Target:
    """From the wrist camera's door face in odom (Front.face, `width` wide): the goal is base_link where
    start_placement.json's own look saw that face, i.e. that chair moved onto this face (line_up's goal)."""
    ref = start_front().face(T_base_arm, width)
    return Target(face_W, face_W.frame * ref.frame.inverse(), tolerance)


def close_target(door: dict, T_base_arm, width, tolerance, goal: Pose2D | None = None) -> Target | None:
    """For the close, from the door file (`door`): the goal is the chair's pose in odom when the open took the handle
    (CHAIR_KEY), or `goal` (odom; close_line_up.goal, this hand's), the door's closed front (arm_mount) moved there for
    the map. None without that pose or that front (an open from before CHAIR_KEY, or one with no odom)."""
    chair = door.get(CHAIR_KEY)
    front = Front.from_det(
        dict(
            handle=door.get("closed_handle"),
            normal=door.get("closed_normal"),
            hinge=door.get("hinge"),
            door_z=door.get("door_z"),
        )
    )
    if chair is None or front is None:
        return None
    grasp = Pose2D(*map(float, chair))
    return Target(front.face(T_base_arm, width).moved(grasp), goal or grasp, tolerance, task="close the door")


def wrist_face(cam, detector, odom, T_base_arm, width, log) -> Face | None:
    """The door's face in odom from LOCK_N wrist-camera looks (their median), the arm at the view pose and the chair
    still; None when fewer than LOCK_N of WRIST_TRIES frames find the handle."""
    from door_common import common as dc

    faces = []
    for _ in range(WRIST_TRIES):
        f = cam.grab()
        P = odom(f.get("stamp"))
        det = None
        if f["base_T_cam"] is not None and P is not None:
            try:
                with dc.quiet():
                    mask = detector.model_handle_mask(f)
                    if mask is not None:
                        det = detector.detect(
                            f["rgb"], f["K"], f["depth_mm"], f["base_T_cam"], box=None, handle_mask=mask
                        )
            except Exception as error:  # noqa: BLE001 -- one bad frame is a look that found nothing
                log(f"floor box: wrist look failed on a frame: {error!r}")
        front = Front.from_det(det)
        if front is not None:
            faces.append(front.face(T_base_arm, width).moved(P))
            if len(faces) >= LOCK_N:
                return _median_face(faces)
    return None


def run(
    engine,
    ctx,
    ui,
    tf_buffer,
    cfg,
    tolerance,
    timeout_s: float,
    log,
    target: Target | None = None,
    button: str = BUTTON_OPEN,
    anyway: str = BUTTON_ANYWAY,
    action: str = "open",
    scope=None,
) -> bool:
    """The floor box on the UI until the person presses `button` (or `anyway`); returns whether the chair was parked
    then. `target`: fixed already (the wrist's, the close's); None: from odom3d's boxes, once BOX_MEDIAN_N have come.
    `action`: the run's action_id (progress, the button's id). `scope`: a capability_engine ActionScope for this
    run's subscriptions (the scene camera, its camera_info, odom3d's boxes), which the caller closes as soon as this
    returns, so none of them runs while the open or close plans after it; None: the action's own (they last until
    the action ends). Raises Cancelled on Stop (ui), TimeoutError past `timeout_s`."""
    from rammp_perception_interfaces.msg import ObjectDetections
    from ramms_ui_tools import ros as uiros
    from rclpy.qos import qos_profile_sensor_data
    from scipy.spatial.transform import Rotation
    from sensor_msgs.msg import CameraInfo, Image

    subscribe = engine.create_action_subscription if scope is None else scope.create_subscription

    tf, odom = tf_fns(tf_buffer)
    T_base_arm = tf("base_link", "arm_mount")
    if T_base_arm is None:
        from .line_up import T_BASE_ARM_GEN15

        T_base_arm = _T(*T_BASE_ARM_GEN15)
    lock = threading.Lock()
    state = {"parking": None, "K": None, "target": target, "faces": []}

    def on_boxes(msg):
        if state["target"] is not None:
            return  # measured once: odometry alone from here
        objs = [o for o in msg.objects if o.perception_class == "microwave" and o.has_pose]
        if not objs:
            return
        o = max(objs, key=lambda o: o.score)
        T_W_cam, P = tf("odom", msg.header.frame_id, msg.header.stamp), odom(msg.header.stamp)
        if T_W_cam is None or P is None:
            return
        q = o.pose.orientation
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        T[:3, 3] = [o.pose.position.x, o.pose.position.y, o.pose.position.z]
        T = T_W_cam @ T
        try:
            face = face_from_box(T[:3, 3], (o.size.x, o.size.y, o.size.z), T[:3, :3], (P.x, P.y), label="microwave")
        except ValueError:  # no vertical side
            return
        with lock:
            state["faces"].append(face)
            if len(state["faces"]) >= BOX_MEDIAN_N:
                state["target"] = scene_target(state["faces"], T_base_arm, tolerance)

    def on_info(msg):
        state["K"] = np.asarray(msg.k, float).reshape(3, 3)

    if target is None:
        subscribe(ObjectDetections, cfg["scene_detections_topic"], on_boxes, 10)
    subscribe(CameraInfo, cfg["scene_camera_info_topic"], on_info, qos_profile_sensor_data)
    feed = uiros.overlay_feed(ctx, hz=FEED_HZ, logger=engine.get_logger())
    subscribe(Image, cfg["scene_color_topic"], feed.set_source, qos_profile_sensor_data)  # as uiros.subscribe_camera

    def frame(_now):
        src = feed.source  # the scene image on screen: the box projected with the camera where it was then
        with lock:
            p, t = state["parking"], state["target"]
        zone = None
        if src is not None and t is not None and state["K"] is not None:
            T_W_cam = tf("odom", src.header.frame_id, src.header.stamp)
            if T_W_cam is not None:
                zone = box_zone(t.box, np.linalg.inv(T_W_cam), state["K"])
        return floorbox_overlay(p, zone_for(zone, p), appliance="microwave", button=button)

    feed.set_overlay(frame)
    feed.start()
    ui.show_overlay()
    t0 = beat = time.monotonic()
    said, said_at, fixed = None, 0.0, False
    try:
        while True:
            now = time.monotonic()
            if now - t0 > timeout_s:
                raise TimeoutError(f"floor box: not parked in {timeout_s:.0f} s")
            if now - beat >= BEAT_S:
                ctx.progress(action, 0.0, "driving to the microwave")
                beat = now
            with lock:
                t = state["target"]
            if t is not None and not fixed:
                fixed = True
                log(
                    f"floor box: target fixed in odom: chair at ({t.goal.x:.3f}, {t.goal.y:.3f}, "
                    f"{math.degrees(t.goal.yaw):.1f} deg), door at ({t.door.x:.3f}, {t.door.y:.3f})"
                )
            p = t.update(odom()) if t is not None else Parking(NO_POSE, footprint=FOOTPRINT, label="microwave")
            with lock:
                state["parking"] = p
            text, key = box_sentence(p, "microwave", button, anyway)
            if key != said and now - said_at >= PANEL_MIN_S:
                label = button if p.state == PARKED else anyway
                ui.send(text, [{"button_id": action, "label": label}, {"button_id": "stop", "label": "Stop"}])
                said, said_at = key, now
                off = p.offset
                log(
                    f"floor box: {p.state}"
                    + (
                        ""
                        if off is None
                        else f", {p.distance * 100:.0f} cm to go ({off.ahead * 100:+.0f} cm ahead, "
                        f"{off.left * 100:+.0f} cm left, {math.degrees(off.yaw):+.0f} deg)"
                    )
                )
            if ui._wait({action}, LOOP_S) == action:  # Stop raises (ui's own cancel)
                parked = p.state == PARKED
                off = p.offset
                log(
                    f"floor box: {button} pressed, {'parked' if parked else f'NOT parked ({anyway.lower()})'}"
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
