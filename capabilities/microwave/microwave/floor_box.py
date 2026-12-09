"""Before the arm moves: the chair driven close to the microwave on the scene camera (node param
`ui_line_up_floor_box`, a PoC after ramms_ui_tools' example 13, "the floor box").

The UI's camera overlay shows the scene camera with a yellow box on the floor where the chair should park for the open
(the target: config/start_placement.json, the box grown by the line-up's tolerance), a map of the same box in a corner,
and the next moves in words. The microwave comes from odom3d's tracked 3D box (/perception/object_detections), which
can't see the handle: the handle is placed on the box's front by a calibration (HANDLE_ON_BOX).

The 12-09 calibration (~/atdev/align-guide-2026-12-09/odom3d-box-calibration, 4 opens) puts the handle within ~8 cm
from the box, but the door's heading 8-12 deg off: at the target's 0.69 m out that is ~12 cm sideways. So the box only
brings the chair close: within HANDOFF_M of the target the words say "Stop here", and once the chair is still (or the
person presses Look from the arm) this returns and the open goes on to its view pose, where the wrist camera's ghost
(line_up.py) finishes the last centimetres. Nothing here moves the arm or the chair."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import replace

import numpy as np
from ramms_ui_tools.lineup import HANDOFF_M, box_sentence, box_zone, floorbox_overlay, hand_off_now
from ramms_ui_tools.parking import NO_POSE, PARKED, SETTLING, Face, ParkBox, Parking, ParkModel, Pose2D, face_from_box
from ramms_ui_tools.placement import Slack, grown_box

from .line_up import FOOTPRINT, _median_face, _T, spot_for, start_placement, tf_fns

# The handle on odom3d's microwave box (12-09, 4 opens: sd 3.8 / 5.8 cm, 7.7 deg): this far along the box's face toward
# the chair (+: right of someone facing the microwave) and out of it (-: behind it), and the door's outward normal
# turned this far (CCW) from the face's
HANDLE_ON_BOX = (0.101, -0.066)
DOOR_YAW_ON_BOX_DEG = -11.4
DOOR_WIDTH_M, DOOR_DEPTH_M = 0.303, 0.30
BOX_MEDIAN_N = 15  # the microwave's face in odom: the median of this many last boxes
REMODEL_M, REMODEL_DEG = 0.03, 3.0  # a new target when that median moves this far
LOST_S = 3.0  # no microwave box this long: "Looking for the microwave"
HANDOFF_HYST_M = 0.10  # "Stop here" holds until the chair is this much further than HANDOFF_M again
FEED_HZ = 10.0
LOOP_S = 0.05
PANEL_MIN_S = 1.5
BEAT_S = 20.0  # ctx.progress while the person drives: the orchestrator cancels a run silent for 120 s
LOOK = {"button_id": "look", "label": "Look from the arm"}
STOP_HERE = "Stop here. The arm will look at the microwave to line up the last few centimetres."


def _pose(T) -> Pose2D:
    return Pose2D(float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0]))


def door_from_box(face: Face) -> Face:
    """The door's front (centred on the handle, its outward normal's heading) from odom3d's box face, in the same
    frame, by HANDLE_ON_BOX."""
    out = np.array([math.cos(face.yaw), math.sin(face.yaw)])
    right = np.array([-out[1], out[0]])  # z x out: right of someone facing the microwave
    h = np.array([face.x, face.y]) + HANDLE_ON_BOX[0] * right + HANDLE_ON_BOX[1] * out
    return Face(float(h[0]), float(h[1]), face.yaw + math.radians(DOOR_YAW_ON_BOX_DEG), DOOR_WIDTH_M, DOOR_DEPTH_M,
                "microwave")


def goal_for(door: Face, T_base_arm, chair=None) -> Pose2D:
    """base_link's pose (door's frame) where the arm base stands as in start_placement.json: `out_m` out from the door at
    the handle, `right_m` to its right (seen facing the microwave), turned `yaw_deg` (+: to that right) from facing it.
    The microwave's frame (placement.py): x the door's outward normal, y = z x x."""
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


class Target:
    """odom3d's microwave boxes -> the door in odom (a median), the goal, the box, and a ParkModel; rebuilt only when
    the median moves past REMODEL_*."""

    def __init__(self, T_base_arm, tolerance, clock=time.monotonic):
        self.T_base_arm, self.tolerance, self.clock = T_base_arm, tolerance, clock
        self.faces = []  # (box face in odom, monotonic time)
        self.door = self.goal = self.box = self.model = None

    def add(self, face: Face) -> None:
        self.faces = (self.faces + [(face, self.clock())])[-BOX_MEDIAN_N:]

    def fresh(self) -> bool:
        return bool(self.faces) and self.clock() - self.faces[-1][1] <= LOST_S

    def update(self, pose: Pose2D | None) -> Parking:
        """The words for the chair at `pose` (odom) now."""
        if not self.fresh() or pose is None:
            return Parking(NO_POSE, footprint=FOOTPRINT, label="microwave")
        door = door_from_box(_median_face([f for f, _ in self.faces]))
        if self.door is None or (
            math.hypot(door.x - self.door.x, door.y - self.door.y) > REMODEL_M
            or abs(math.degrees(math.atan2(math.sin(door.yaw - self.door.yaw), math.cos(door.yaw - self.door.yaw))))
            > REMODEL_DEG
        ):
            self.door = door
            self.goal = goal_for(door, self.T_base_arm)
            self.box = floor_box(self.goal, self.tolerance)
            self.model = ParkModel(
                spot_for(door, self.goal, self.tolerance), door, FOOTPRINT, task="open the door", settle_s=0.6
            )
        p = self.model.update(pose, self.clock())
        return replace(p, box=self.box.moved(pose.inverse()))  # the map draws the box, not the chair-sized goal


def shown(parking: Parking | None, stop_here: bool) -> Parking | None:
    """The Parking the frame draws: never "Parked, press Open the door" -- here a parked chair hands off to the arm."""
    if parking is not None and stop_here and parking.state == PARKED:
        return replace(parking, state=SETTLING)
    return parking


def run(engine, ctx, ui, tf_buffer, cfg, tolerance, timeout_s: float, log) -> str:
    """The floor box on the UI until the chair stands still within HANDOFF_M of the target ("near") or the person
    presses Look from the arm ("look"). Raises Cancelled on Stop (ui), TimeoutError past `timeout_s`."""
    from ramms_ui_tools import ros as uiros
    from rammp_perception_interfaces.msg import ObjectDetections
    from rclpy.qos import qos_profile_sensor_data
    from scipy.spatial.transform import Rotation
    from sensor_msgs.msg import CameraInfo

    tf, odom = tf_fns(tf_buffer)
    T_base_arm = tf("base_link", "arm_mount")
    if T_base_arm is None:
        from .line_up import T_BASE_ARM_GEN15

        T_base_arm = _T(*T_BASE_ARM_GEN15)
    target = Target(T_base_arm, tolerance)
    lock = threading.Lock()
    state = {"parking": None, "stop": False, "K": None}

    def on_boxes(msg):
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
            target.add(face)

    def on_info(msg):
        state["K"] = np.asarray(msg.k, float).reshape(3, 3)

    engine.create_action_subscription(ObjectDetections, cfg["scene_detections_topic"], on_boxes, 10)
    engine.create_action_subscription(CameraInfo, cfg["scene_camera_info_topic"], on_info, qos_profile_sensor_data)
    feed = uiros.overlay_feed(ctx, hz=FEED_HZ, logger=engine.get_logger())
    uiros.subscribe_camera(engine, feed, cfg["scene_color_topic"])

    def frame(_now):
        src = feed.source  # the scene image on screen: the box projected with the camera where it was then
        with lock:
            p, stop, box = state["parking"], state["stop"], target.box
        zone = None
        if src is not None and box is not None and state["K"] is not None:
            T_W_cam = tf("odom", src.header.frame_id, src.header.stamp)
            if T_W_cam is not None:
                zone = box_zone(box, np.linalg.inv(T_W_cam), state["K"])
        return floorbox_overlay(
            shown(p, stop), zone, appliance="microwave", button=LOOK["label"], stop="Stop here" if stop else ""
        )

    feed.set_overlay(frame)
    feed.start()
    ui.show_overlay()
    t0 = beat = time.monotonic()
    said, said_at, stop_here = None, 0.0, False
    try:
        while True:
            now = time.monotonic()
            if now - t0 > timeout_s:
                raise TimeoutError(f"floor box: not near the microwave in {timeout_s:.0f} s")
            if now - beat >= BEAT_S:
                ctx.progress("open", 0.0, "driving to the microwave")
                beat = now
            with lock:
                p = target.update(odom())
            near = p.state in (SETTLING, PARKED) or hand_off_now(p)
            stop_here = near or (stop_here and p.state != NO_POSE and p.distance <= HANDOFF_M + HANDOFF_HYST_M)
            with lock:
                state["parking"], state["stop"] = p, stop_here
            if stop_here and p.stopped:
                log(f"floor box: still {p.distance * 100:.0f} cm from the target: on to the arm's look")
                return "near"
            text, key = (STOP_HERE, ("stop",)) if stop_here else box_sentence(p, "microwave", LOOK["label"], LOOK["label"])
            if key != said and now - said_at >= PANEL_MIN_S:
                ui.send(text, [LOOK, {"button_id": "stop", "label": "Stop"}])
                said, said_at = key, now
                off = p.offset
                log(
                    f"floor box: {p.state}"
                    + ("" if off is None else f", {p.distance * 100:.0f} cm to go ({off.ahead * 100:+.0f} cm ahead, "
                       f"{off.left * 100:+.0f} cm left, {math.degrees(off.yaw):+.0f} deg)")
                )
            if ui._wait({"look"}, LOOP_S) == "look":  # Stop raises (ui's own cancel)
                log("floor box: Look from the arm pressed")
                return "look"
    finally:
        feed.stop()
