"""Pick From Microwave's line-up: a floor box on the scene camera showing where to park, while the person drives.

When the first scene fit (microwave_detection.locate) puts the opening outside the dock zone (dock_depth_m,
dock_lateral_m, dock_yaw_deg: the opening's centre and inward heading in arm_mount), the take-out doesn't refuse with
words. It fixes the opening in odom from that fit and shows ramms_ui_tools' floor box (as the microwave opener's and the
manual pick's back-up, back_up.py): the scene camera with a yellow box on the floor where the chair should stand, a
top-down map of it, and the moves in words. From then on only the chair's odometry moves the chair against the box,
so nothing jumps while the person drives.

The box is the chair's goal: the chair placed so the opening sits at `target` (by default the zone's centre), drawn as
large as the zone allows around it (the closest bound per axis, shrunk by MARGIN), so a chair inside the box is inside
the zone. When it is, the panel offers Take out. A press takes a fresh scene fit; the take-out goes on only if that fit
is inside the zone too. Otherwise the opening is fixed again from the fresh fit (odometry drifts) and the guide goes on.

Nothing here moves the arm. The joystick drives: the node asks the base for its manual mode before the box shows.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import replace

import numpy as np
from ramms_ui_tools.lineup import box_sentence, box_zone, floorbox_overlay
from ramms_ui_tools.parking import NO_POSE, PARKED, Face, ParkBox, Parking, ParkModel, Pose2D, Tolerance
from ramms_ui_tools.placement import Slack, grown_box

from . import dock_zone
from .back_up import _T, FACE_DEPTH_M, FACE_WIDTH_M, FOOTPRINT, _pose, spot_for

APPLIANCE = "microwave"
BUTTON = "Take out"
BUTTON_ID = "dock_take_out"  # not dock_guide.CONFIRM: _PhaseCtx swallows that one for the text guide
MARGIN = 0.8  # the box's half-widths: this share of the target's distance to the zone's closest bound per axis
FEED_HZ = 10.0
LOOP_S = 0.05
PANEL_MIN_S = 1.5
BEAT_S = 20.0  # ctx.progress while the person drives: the orchestrator cancels a run silent for 120 s
CHECKING = "Checking where the chair is. Keep it still."


def target_pose(bounds, target=None, warn=None):
    """The opening pose (depth_m, lateral_m, yaw_deg) the guide steers to: `target`, or the zone's centre. A target
    outside the zone (a deployment's zone that doesn't match its dock_target) falls back to the centre, `warn`ed."""
    centre = tuple((lo + hi) / 2 for lo, hi in bounds)
    if target is None:
        return centre
    if len(target) != 3 or not all(math.isfinite(float(v)) for v in target):
        raise ValueError("dock_target must be three finite numbers: depth_m, lateral_m, yaw_deg")
    pose = tuple(float(v) for v in target)
    if not dock_zone.assess(pose, bounds)["inside"]:
        if warn is not None:
            warn(f"dock_target {list(pose)} is outside the dock zone {bounds}: steering to its centre {list(centre)}")
        return centre
    return pose


def tolerance_for(bounds, target) -> Tolerance:
    """The box's half-widths around `target`: along the microwave's heading (depth), across it (lateral), yaw."""
    half = [MARGIN * min(v - lo, hi - v) for v, (lo, hi) in zip(target, bounds, strict=True)]
    return Tolerance(along=half[0], across=half[1], yaw_deg=half[2])


class DockSpot:
    """The opening fixed in odom (from one fit) and the chair's goal for the dock zone."""

    def __init__(self, fit, T_odom_arm, T_base_arm, bounds, target=None, clock=time.monotonic, warn=None):
        """`fit`: the locate's fit (arm_mount, the chair where T_odom_arm was); `bounds`: the dock zone, as
        dock_zone.assess takes it; `target`: the opening's (depth_m, lateral_m, yaw_deg) to steer to."""
        self.bounds = [tuple(b) for b in bounds]
        self.target = target_pose(self.bounds, target, warn)
        self.T_base_arm = np.asarray(T_base_arm, float)
        self.clock = clock
        self.tolerance = tolerance_for(self.bounds, self.target)
        self.refix(fit, T_odom_arm)

    def refix(self, fit, T_odom_arm):
        """Fix the opening in odom from `fit` (taken with arm_mount at T_odom_arm), and the goal with it."""
        x, y, heading_deg = dock_zone.pose_from_fit(fit)
        T_arm_opening = _T(x, y, math.radians(heading_deg))
        self.T_odom_opening = np.asarray(T_odom_arm, float) @ T_arm_opening
        self.opening = _pose(self.T_odom_opening)  # x inward, into the microwave
        out = self.opening.yaw + math.pi  # the face's outward normal, toward the chair
        face = Face(self.opening.x, self.opening.y, out, FACE_WIDTH_M, FACE_DEPTH_M, APPLIANCE)
        d, lat, yaw_deg = self.target
        T_arm_goal_opening = _T(d, lat, math.radians(yaw_deg))
        T_odom_goal_arm = self.T_odom_opening @ np.linalg.inv(T_arm_goal_opening)
        self.goal = _pose(T_odom_goal_arm @ np.linalg.inv(self.T_base_arm))  # base_link
        tol = self.tolerance
        self.box = ParkBox(
            self.goal,
            grown_box(
                FOOTPRINT,
                Slack(
                    ahead=(-tol.along, tol.along),
                    left=(-tol.across, tol.across),
                    yaw=(-tol.yaw_deg, tol.yaw_deg),
                ),
            ),
        )
        self.model = ParkModel(spot_for(face, self.goal, tol), face, FOOTPRINT, task="take out", settle_s=0.6)

    def opening_pose(self, chair: Pose2D):
        """The opening's (depth_m, lateral_m, yaw_deg) in arm_mount with the chair (base_link) at `chair` in odom."""
        T_odom_arm = _T(chair.x, chair.y, chair.yaw) @ self.T_base_arm
        T = np.linalg.inv(T_odom_arm) @ self.T_odom_opening
        return float(T[0, 3]), float(T[1, 3]), math.degrees(math.atan2(T[1, 0], T[0, 0]))

    def assess(self, chair: Pose2D):
        return dock_zone.assess(self.opening_pose(chair), self.bounds)

    def update(self, chair: Pose2D | None) -> Parking:
        if chair is None:
            return Parking(NO_POSE, footprint=FOOTPRINT, label=APPLIANCE)
        p = self.model.update(chair, self.clock())
        return replace(p, box=self.box.moved(chair.inverse()))


class NoUI(RuntimeError):
    """No touchscreen session to show the floor box on."""


def tf_fns(buffer):
    """(tf, odom) on a tf2 buffer: tf(target, source, stamp_s=None) -> 4x4 or None (at `stamp_s`, seconds, else the
    newest), odom() -> base_link in odom as a Pose2D or None."""
    from rclpy.time import Time
    from scipy.spatial.transform import Rotation

    def tf(target, source, stamp_s=None):
        at = Time() if stamp_s is None else Time(nanoseconds=int(round(float(stamp_s) * 1e9)))
        try:
            t = buffer.lookup_transform(target, source, at).transform
        except Exception:  # noqa: BLE001 -- tf2's exceptions: none (or not at that stamp: the newest)
            return None if stamp_s is None else tf(target, source)
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]).as_matrix()
        T[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
        return T

    def odom():
        T = tf("odom", "base_link")
        return None if T is None else _pose(T)

    return tf, odom


def run(engine, ctx, ui, tf, odom, spot: DockSpot, cfg, color_topic, timeout_s: float, confirm, log):
    """The floor box on the UI until a press of Take out is confirmed; returns confirm()'s answer.

    `confirm()`: a fresh scene fit, called on a press with the chair parked: returns (done, fit, T_odom_arm) --
    done: the take-out goes on with what it returns; otherwise the opening is fixed again from `fit` (None: kept).
    Raises Cancelled on Stop (ui), TimeoutError past `timeout_s`, NoUI without a UI session."""
    from ramms_ui_tools import ros as uiros
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo

    lock = threading.Lock()
    state = {"parking": None, "K": None, "message": ""}

    def on_info(msg):
        state["K"] = np.asarray(msg.k, float).reshape(3, 3)

    engine.create_action_subscription(CameraInfo, cfg["camera_info_topic"], on_info, qos_profile_sensor_data)
    feed = uiros.overlay_feed(ctx, hz=FEED_HZ, logger=engine.get_logger())
    uiros.subscribe_camera(engine, feed, color_topic)

    def frame(_now):
        src = feed.source  # the scene image on screen: the box projected with the camera where it was then
        with lock:
            p, message, box = state["parking"], state["message"], spot.box
        zone = None
        if src is not None and state["K"] is not None:
            stamp = src.header.stamp.sec + 1e-9 * src.header.stamp.nanosec
            T_W_cam = tf("odom", src.header.frame_id, stamp)
            if T_W_cam is not None:
                zone = box_zone(box, np.linalg.inv(T_W_cam), state["K"])
        return floorbox_overlay(p, zone, appliance=APPLIANCE, button=BUTTON, message=message)

    def panel(text, parked):
        buttons = [{"button_id": BUTTON_ID, "label": BUTTON}] if parked else []
        return ui.send(text, [*buttons, {"button_id": "stop", "label": "Stop"}])

    feed.set_overlay(frame)
    feed.start()
    ui.show_overlay()
    t0 = beat = time.monotonic()
    said, said_at = None, 0.0
    try:
        while True:
            now = time.monotonic()
            if now - t0 > timeout_s:
                raise TimeoutError(f"the chair was not parked at the microwave within {timeout_s:.0f} s")
            if now - beat >= BEAT_S:
                ctx.progress("dock", 0.0, "lining the chair up with the microwave", pausable=False)
                beat = now
            chair = odom()
            p = spot.update(chair)
            with lock:
                state["parking"] = p
            text, key = box_sentence(p, APPLIANCE, BUTTON)
            if key != said and now - said_at >= PANEL_MIN_S:
                shown = panel(text, p.state == PARKED)
                if not shown and said is None:  # no UI session: nobody to drive by the box, refuse now
                    raise NoUI("Pick From Microwave needs the touchscreen to line the chair up")
                said, said_at = key, now
                pose = None if chair is None else np.round(spot.opening_pose(chair), 3).tolist()
                log(f"dock line-up: {p.state}, the opening at {pose} (target {list(spot.target)})")
            if ui._wait({BUTTON_ID}, LOOP_S) != BUTTON_ID:  # Stop raises (ui's own cancel)
                continue
            if p.state != PARKED:  # a stale button: the chair has left the box since
                said = None
                continue
            log(f"dock line-up: {BUTTON} pressed, the opening predicted at {list(spot.opening_pose(chair))}")
            with lock:
                state["message"] = CHECKING
            ui.send(CHECKING, [{"button_id": "stop", "label": "Stop"}])
            try:
                done, fit, T_odom_arm = confirm()
            finally:
                with lock:
                    state["message"] = ""
            if done:
                return done
            if fit is not None and T_odom_arm is not None:
                with lock:
                    spot.refix(fit, T_odom_arm)
                log("dock line-up: the fresh fit is outside the zone: the box moved to it")
            said = None
    finally:
        feed.stop()
        ui.hide_overlay()
