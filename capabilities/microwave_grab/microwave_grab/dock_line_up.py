"""Pick From Microwave's line-up: a floor box on the scene camera showing where to park, while the person drives.

When the first scene fit (microwave_detection.locate) puts the opening outside the dock zone (dock_zone.ZONE:
the opening's centre and inward heading in arm_mount), the take-out doesn't refuse with
words. It fixes the opening in odom from that fit and shows ramms_ui_tools' floor box (as the microwave opener's and the
manual pick's back-up, back_up.py): the scene camera with a yellow box on the floor where the chair should stand, a
top-down map of it, and the moves in words. From then on only the chair's odometry moves the chair against the box,
so nothing jumps while the person drives.

The words steer to `target` (dock_zone.TARGET), but lined up means anywhere in the zone the take-out planned from in
the twin (dock_zone.ZONE, ZoneRegion: ParkModel's region, as the fridge open's), not a box round one spot. The box
drawn covers that zone. Parked, the panel offers Take out: a press takes a fresh scene fit, and the take-out goes on
if that fit is inside the zone too; otherwise the opening is fixed again from it (odometry drifts) and the guide goes
on. Not parked, it offers Take out anyway, as the other guides do: the take-out goes on from a fresh fit wherever the
chair is, and its own planning and clearance checks refuse before moving if it can't be done from there.

Nothing here moves the arm. The joystick drives: the node asks the base for its manual mode before the box shows.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, replace

import numpy as np
from ramms_ui_tools.lineup import box_zone, floorbox_overlay
from ramms_ui_tools.parking import FAR, NO_POSE, PARKED, SETTLING, Face, ParkBox, Parking, ParkModel, Pose2D, Tolerance
from ramms_ui_tools.placement import Slack, grown_box

from . import dock_zone
from .back_up import _T, FACE_DEPTH_M, FACE_WIDTH_M, FOOTPRINT, _pose

APPLIANCE = "microwave"
BUTTON = "Grab"
ANYWAY = "Grab anyway"  # the same button while not parked
BUTTON_ID = "dock_take_out"  # not dock_guide.CONFIRM: _PhaseCtx swallows that one for the text guide
WORDS = Tolerance(along=0.05, across=0.06, yaw_deg=6.0)  # calm directional words round target (not the zone)
EXIT = (0.025, 0.025, 2.5)  # once inside, hysteresis so Hall-sensor odom creep doesn't bounce out of PARKED
FEED_HZ = 10.0
LOOP_S = 0.05
PANEL_MIN_S = 1.5
BEAT_S = 20.0  # ctx.progress while the person drives: the orchestrator cancels a run silent for 120 s
CHECKING = "Checking…"
FRESH_M = 0.015  # a prefetched fit stands for the chair's spot while it has moved less than this since the fit...
FRESH_DEG = 2.0  # ...and turned less than this (odometry's heading wanders about 2 deg with the chair still)
PREFETCH_IDLE_S = 0.3  # between the prefetch's looks at odometry


def short_sentence(parking: Parking | None) -> tuple[str, tuple]:
    """Concise 1-3 word touchscreen panel prompt for the floor-box line-up."""
    if parking is None or parking.state == NO_POSE:
        return "Finding microwave…", (NO_POSE,)
    if parking.state == PARKED:
        return "Ready", (PARKED,)
    if parking.state == SETTLING:
        return "Hold still", (SETTLING,)
    if parking.state == FAR:
        return "Drive into box", (FAR,)
    return "Pull into box", (parking.state,)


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


def zone_slack(bounds, target) -> Slack:
    """The chair's moves from its goal that keep the opening in the zone (arm_mount is turned like base_link): ahead
    brings the opening nearer, left moves it right, turning left turns it right."""
    (d0, d1), (l0, l1), (y0, y1) = bounds
    d, lat, yaw = target
    return Slack(ahead=(d - d1, d - d0), left=(lat - l1, lat - l0), yaw=(yaw - y1, yaw - y0))


@dataclass(frozen=True)
class ZoneFix:
    """ZoneRegion's answer for one chair pose: what ParkModel(region=...) reads."""

    inside: bool
    goal: Pose2D  # base_link's goal in odom: the opening at the target
    tolerance: Tolerance  # the words'
    box: ParkBox  # in odom


class ZoneRegion:
    """The dock zone as ParkModel's region (ramms_ui_tools.placement.RegionSpot's interface): inside when the opening,
    seen from the chair, is in the zone, with EXIT's hysteresis. Reads the spot live, so a re-fix moves it."""

    def __init__(self, spot: DockSpot):
        self.spot = spot
        self.inside = False

    def default_goal(self, face: Face) -> Pose2D:
        return self.spot.goal

    def box(self, face: Face) -> ParkBox:
        return self.spot.box

    def fix(self, pose: Pose2D, face: Face) -> ZoneFix:
        grow = EXIT if self.inside else (0.0, 0.0, 0.0)
        bounds = [(lo - g, hi + g) for (lo, hi), g in zip(self.spot.bounds, grow, strict=True)]
        self.inside = bool(dock_zone.assess(self.spot.opening_pose(pose), bounds)["inside"])
        return ZoneFix(self.inside, self.spot.goal, WORDS, self.spot.box)


class DockSpot:
    """The opening fixed in odom (from one fit) and the chair's goal for the dock zone."""

    def __init__(self, fit, T_odom_arm, T_base_arm, bounds, target=None, clock=time.monotonic, warn=None):
        """`fit`: the locate's fit (arm_mount, the chair where T_odom_arm was); `bounds`: the dock zone, as
        dock_zone.assess takes it; `target`: the opening's (depth_m, lateral_m, yaw_deg) to steer to."""
        self.bounds = [tuple(b) for b in bounds]
        self.target = target_pose(self.bounds, target, warn)
        self.T_base_arm = np.asarray(T_base_arm, float)
        self.clock = clock
        self.tolerance = WORDS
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
        self.box = ParkBox(self.goal, grown_box(FOOTPRINT, zone_slack(self.bounds, self.target)))
        self.region = ZoneRegion(self)
        self.model = ParkModel(None, face, FOOTPRINT, region=self.region, task="take out", settle_s=0.35)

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


def moved(a: Pose2D, b: Pose2D, m=FRESH_M, deg=FRESH_DEG):
    """The chair moved more than `m` or turned more than `deg` from `a` to `b`."""
    turn = abs((math.degrees(a.yaw - b.yaw) + 180.0) % 360.0 - 180.0)
    return math.hypot(a.x - b.x, a.y - b.y) > m or turn > deg


class Prefetch:
    """Scene fits taken in the background while the floor box is up, so a press of Take out needs no wait: each time
    the chair stops somewhere new (moved FRESH_M / FRESH_DEG from the newest fit), one fit (`fit_fn()`, a one-frame
    locate: about 3 s) with the chair's odometry pose, kept only if the chair did not move during it. `fresh(chair)`:
    the newest fit taken where the chair is now, or None. `pause()` waits out a fit in flight and holds the next, so
    the press's own fit never runs beside one; `resume()` lets them go on."""

    def __init__(self, fit_fn, odom, log, idle_s=PREFETCH_IDLE_S):
        self._fit_fn, self._odom, self._log, self._idle_s = fit_fn, odom, log, idle_s
        self._lock = threading.Condition()
        self._newest = None  # (fit, chair pose)
        self._busy = False
        self._held = False
        self._quit = threading.Event()
        self._thread = None
        self.fits = 0

    def start(self):
        self._thread = threading.Thread(target=self._loop, name="dock-prefetch", daemon=True)
        self._thread.start()

    def stop(self):
        self._quit.set()
        with self._lock:
            self._lock.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=10.0)

    def pause(self, timeout_s=10.0):
        with self._lock:
            self._held = True
            self._lock.wait_for(lambda: not self._busy, timeout=timeout_s)

    def resume(self):
        with self._lock:
            self._held = False
            self._lock.notify_all()

    def fresh(self, chair):
        with self._lock:
            newest = self._newest
        if newest is None or chair is None or moved(newest[1], chair):
            return None
        return newest[0]

    def _loop(self):
        while not self._quit.is_set():
            chair = self._odom()
            with self._lock:
                newest = self._newest
                go = not self._held and chair is not None and (newest is None or moved(newest[1], chair))
                if go:
                    self._busy = True
            if not go:
                self._quit.wait(self._idle_s)
                continue
            try:
                fit = self._fit_fn()
            except Exception as error:  # noqa: BLE001 -- a Stop (Cancelled), no fit: the press fits for itself
                fit = None
                if type(error).__name__ == "Cancelled":
                    self._quit.set()
            after = self._odom()
            with self._lock:
                if fit is not None and after is not None and not moved(chair, after):
                    self._newest = (fit, after)
                    self.fits += 1
                self._busy = False
                self._lock.notify_all()
            if fit is None:
                self._quit.wait(1.0)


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
    """The floor box on the UI until a press of Take out (or Take out anyway) is confirmed; returns confirm()'s answer.

    `confirm(anyway)`: a fresh scene fit, called on a press (anyway: the chair not parked): returns
    (done, fit, T_odom_arm) -- done: the take-out goes on with what it returns; otherwise the opening is fixed again
    from `fit` (None: kept).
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
        ov = floorbox_overlay(p, zone, appliance=APPLIANCE, button=BUTTON, message=message)
        if not message and p is not None and p.state == PARKED:
            ov = replace(ov, hints=())
        return ov

    def panel(text, parked):
        go = {"button_id": BUTTON_ID, "label": BUTTON if parked else ANYWAY}
        return ui.send(text, [go, {"button_id": "stop", "label": "Stop"}])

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
            text, key = short_sentence(p)
            if key != said and now - said_at >= PANEL_MIN_S:
                shown = panel(text, p.state == PARKED)
                if not shown and said is None:  # no UI session: nobody to drive by the box, refuse now
                    raise NoUI("Pick From Microwave needs the touchscreen to line the chair up")
                said, said_at = key, now
                pose = None if chair is None else np.round(spot.opening_pose(chair), 3).tolist()
                log(f"dock line-up: {p.state}, the opening at {pose} (target {list(spot.target)})")
            if ui._wait({BUTTON_ID}, LOOP_S) != BUTTON_ID:  # Stop raises (ui's own cancel)
                continue
            anyway = p.state != PARKED
            where = None if chair is None else np.round(spot.opening_pose(chair), 3).tolist()
            log(f"dock line-up: {ANYWAY if anyway else BUTTON} pressed, the opening predicted at {where}")
            with lock:
                state["message"] = CHECKING
            # the Stop watcher (moving) runs through the check: a Stop then cancels it (a plain panel's Stop would
            # only be read after it, and is lost when the next panel replaces this one)
            ui.moving(CHECKING)
            try:
                done, fit, T_odom_arm = confirm(anyway)
            finally:
                ui.quiet()
                with lock:
                    state["message"] = ""
            if done:
                return done
            if fit is not None and T_odom_arm is not None:
                with lock:
                    spot.refix(fit, T_odom_arm)
                log("dock line-up: the box moved to the fresh fit")
            said = None
    finally:
        feed.stop()
        ui.hide_overlay()
