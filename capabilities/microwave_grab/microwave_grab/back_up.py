"""Manual Pick From Microwave, before the arm reaches out: back the chair up until the reach is clear of the microwave.

The pick's reach (manual_pick_joints) puts the open hand out in front of the chair; with the chair too close, the hand
would come down on the microwave. So, once, the scene camera locates the opening (microwave_detection.locate, as the
take-out does) and the opening is fixed in odom. From then on only the chair's odometry moves it, nothing jumps:

  clear   how far the opening's centre is in front of the pick pose's tool, along the microwave's heading, with
          the chair where it is now. It must be at least `manual_pick_clear_m` (the fingers past the tool, the
          opening's recess behind the front, and a margin).

If it is already, nothing is shown. Otherwise the UI shows ramms_ui_tools' floor box (as the microwave open's): the
scene camera with a yellow box on the floor where the chair stands clear, a top-down map of it in a corner, and the
moves in words, until the chair is in it and the person taps Reach out (or Reach out anyway). Nothing here moves the
arm or the chair.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import replace

import numpy as np
from ramms_ui_tools.lineup import box_sentence, box_zone, floorbox_overlay
from ramms_ui_tools.parking import NO_POSE, PARKED, Face, ParkBox, Parking, ParkModel, Pose2D, Spot, Tolerance
from ramms_ui_tools.placement import GEN15_FOOTPRINT, Slack, grown_box

from . import dock_zone

FOOTPRINT = GEN15_FOOTPRINT  # gen_1_5's chair outline in base_link (as the microwave's line-up)
APPLIANCE = "microwave"
BUTTON, ANYWAY = "Reach out", "Reach out anyway"
BUTTON_ID = "reach_out"
SLACK_M = 0.10  # the box: from just clear to this much further back
ACROSS_M, YAW_DEG = 0.30, 15.0  # ... and wide: only backing up matters here, the driver lines up after the reach
FACE_WIDTH_M, FACE_DEPTH_M = 0.46, 0.35  # the microwave drawn on the map
FEED_HZ = 10.0
LOOP_S = 0.05
PANEL_MIN_S = 1.5
BEAT_S = 20.0  # ctx.progress while the person drives: the orchestrator cancels a run silent for 120 s


def _T(x=0.0, y=0.0, yaw=0.0) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = (x, y)
    return T


def _pose(T) -> Pose2D:
    return Pose2D(float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0]))


def spot_for(face: Face, goal: Pose2D, tolerance: Tolerance) -> Spot:
    """The Spot whose goal by `face` is `goal` (as microwave.line_up.spot_for)."""
    rel = face.frame.inverse() * goal
    c, s = math.cos(rel.yaw), math.sin(rel.yaw)
    fx, fy = FOOTPRINT.front, FOOTPRINT.centre[1]
    return Spot(
        standoff=rel.x + (c * fx - s * fy),
        left=-(rel.y + (s * fx + c * fy)),
        heading_deg=math.degrees(rel.yaw - math.pi),
        tolerance=tolerance,
    )


class Clearance:
    """The opening in odom (fixed once, from one fit) and the chair's way back from it."""

    def __init__(self, fit, T_odom_arm, T_base_arm, tool_xy, clear_m, clock=time.monotonic):
        """`fit`: the locate's fit (arm_mount, the chair where T_odom_arm was); `tool_xy`: the pick pose's tool in
        arm_mount; `clear_m`: manual_pick_clear_m."""
        x, y, heading_deg = dock_zone.pose_from_fit(fit)  # the opening's centre, its inward heading (arm_mount)
        T_arm_opening = _T(x, y, math.radians(heading_deg))
        self.opening = _pose(np.asarray(T_odom_arm) @ T_arm_opening)  # x inward, into the microwave
        self.T_base_arm = np.asarray(T_base_arm, float)
        self.tool_xy, self.clear_m, self.clock = np.asarray(tool_xy, float)[:2], float(clear_m), clock
        out = self.opening.yaw + math.pi  # the face's outward normal, toward the chair
        self.face = Face(self.opening.x, self.opening.y, out, FACE_WIDTH_M, FACE_DEPTH_M, APPLIANCE)
        self.chair_at_fit = _pose(np.asarray(T_odom_arm) @ np.linalg.inv(self.T_base_arm))
        self.goal = self._goal()
        tol = Tolerance(along=SLACK_M / 2, across=ACROSS_M, yaw_deg=YAW_DEG)
        self.box = ParkBox(
            self.goal,
            grown_box(
                FOOTPRINT,
                Slack(ahead=(-tol.along, tol.along), left=(-ACROSS_M, ACROSS_M), yaw=(-YAW_DEG, YAW_DEG)),
            ),
        )
        self.model = ParkModel(
            spot_for(self.face, self.goal, tol), self.face, FOOTPRINT, task="reach out", settle_s=0.6
        )

    def clear(self, chair: Pose2D) -> float:
        """How far the opening's centre is in front of the pick pose's tool (m, along the microwave's heading), the
        chair (base_link) at `chair` in odom."""
        T_odom_arm = np.asarray(_T(chair.x, chair.y, chair.yaw)) @ self.T_base_arm
        tool = T_odom_arm[:2, :2] @ self.tool_xy + T_odom_arm[:2, 3]
        inward = np.array([math.cos(self.opening.yaw), math.sin(self.opening.yaw)])
        return float((np.array([self.opening.x, self.opening.y]) - tool) @ inward)

    def short(self, chair: Pose2D) -> float:
        """How much further back the chair must go (m; <= 0: clear)."""
        return self.clear_m - self.clear(chair)

    def _goal(self) -> Pose2D:
        """The chair at the fit, moved straight back (along the microwave's outward normal) until clear by half the
        box's slack: its lateral place and heading kept."""
        back = max(0.0, self.short(self.chair_at_fit)) + SLACK_M / 2
        out = self.opening.yaw + math.pi
        c = self.chair_at_fit
        return Pose2D(c.x + back * math.cos(out), c.y + back * math.sin(out), c.yaw)

    def update(self, chair: Pose2D | None) -> Parking:
        if chair is None:
            return Parking(NO_POSE, footprint=FOOTPRINT, label=APPLIANCE)
        p = self.model.update(chair, self.clock())
        return replace(p, box=self.box.moved(chair.inverse()))


class NoUI(RuntimeError):
    """No touchscreen session to show the floor box on."""


def tf_fns(buffer):
    """(tf, odom) on a tf2 buffer: tf(target, source, stamp=None) -> 4x4 or None (at `stamp`, else the newest),
    odom() -> base_link in odom as a Pose2D or None (as microwave.line_up.tf_fns)."""
    from rclpy.time import Time
    from scipy.spatial.transform import Rotation

    def tf(target, source, stamp=None):
        try:
            t = buffer.lookup_transform(target, source, Time() if stamp is None else Time.from_msg(stamp)).transform
        except Exception:  # noqa: BLE001 -- tf2's exceptions: none (or not yet at that stamp: the newest)
            return None if stamp is None else tf(target, source)
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]).as_matrix()
        T[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
        return T

    def odom():
        T = tf("odom", "base_link")
        return None if T is None else _pose(T)

    return tf, odom


def run(engine, ctx, ui, tf, odom, clearance: Clearance, cfg, color_topic, timeout_s: float, log) -> bool:
    """The floor box on the UI until the person taps Reach out (or Reach out anyway); returns whether the chair was
    clear then. `tf(target, source, stamp=None)` -> 4x4 or None, `odom()` -> base_link's Pose2D in odom or None.
    Raises Cancelled on Stop (ui), TimeoutError past `timeout_s`, NoUI without a UI session."""
    from ramms_ui_tools import ros as uiros
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo

    lock = threading.Lock()
    state = {"parking": None, "K": None}

    def on_info(msg):
        state["K"] = np.asarray(msg.k, float).reshape(3, 3)

    engine.create_action_subscription(CameraInfo, cfg["camera_info_topic"], on_info, qos_profile_sensor_data)
    feed = uiros.overlay_feed(ctx, hz=FEED_HZ, logger=engine.get_logger())
    uiros.subscribe_camera(engine, feed, color_topic)

    def frame(_now):
        src = feed.source  # the scene image on screen: the box projected with the camera where it was then
        with lock:
            p = state["parking"]
        zone = None
        if src is not None and state["K"] is not None:
            T_W_cam = tf("odom", src.header.frame_id, src.header.stamp)
            if T_W_cam is not None:
                zone = box_zone(clearance.box, np.linalg.inv(T_W_cam), state["K"])
        return floorbox_overlay(p, zone, appliance=APPLIANCE, button=BUTTON)

    feed.set_overlay(frame)
    feed.start()
    ui.show_overlay()
    t0 = beat = time.monotonic()
    said, said_at = None, 0.0
    try:
        while True:
            now = time.monotonic()
            if now - t0 > timeout_s:
                raise TimeoutError(f"not backed up clear of the microwave in {timeout_s:.0f} s")
            if now - beat >= BEAT_S:
                ctx.progress("back_up", 0.0, "backing up from the microwave", pausable=False)
                beat = now
            chair = odom()
            p = clearance.update(chair)
            with lock:
                state["parking"] = p
            text, key = box_sentence(p, APPLIANCE, BUTTON, ANYWAY)
            if key != said and now - said_at >= PANEL_MIN_S:
                label = BUTTON if p.state == PARKED else ANYWAY
                shown = ui.send(
                    text, [{"button_id": BUTTON_ID, "label": label}, {"button_id": "stop", "label": "Stop"}]
                )
                if not shown and said is None:  # no UI session: nobody to tap Reach out, refuse now (as _ask does)
                    raise NoUI("Manual Pick From Microwave needs the touchscreen to back the chair up")
                said, said_at = key, now
                short = None if chair is None else clearance.short(chair)
                log(f"back up: {p.state}" + ("" if short is None else f", {short * 100:+.0f} cm short of clear"))
            if ui._wait({BUTTON_ID}, LOOP_S) == BUTTON_ID:  # Stop raises (ui's own cancel)
                short = None if chair is None else clearance.short(chair)
                log(
                    f"back up: {BUTTON} tapped, {p.state}"
                    + ("" if short is None else f", {short * 100:+.1f} cm short of clear")
                )
                return p.state == PARKED
    finally:
        feed.stop()
        ui.hide_overlay()
