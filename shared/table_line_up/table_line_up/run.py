"""The table line-up on the robot: guide.Guide fed from odom3d's objects, the scene camera's depth and TF while the
person drives, its frames on the UI's camera overlay (ramms_ui_tools' Feed, in a worker process), until they press
the task's button (or its "anyway"). Nothing here moves the arm or the chair (the microwave guide's run, for a table).
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np
from ramms_ui_tools.parking import PARKED, Pose2D

from . import floor_box as FB
from . import guide as G

STYLES = (
    "floor_box",
    "ghost_top",
)  # the engines' ui_line_up_style: the floor box (as the microwave's and the fridge's),
# or #175's ghost of the table's edge and the item with a card from above

FEED_HZ = 15.0
LOOP_S = 0.05  # the UI poll between looks
PANEL_MIN_S = 1.5  # the panel's text re-sent at most this often
BEAT_S = 20.0  # ctx.progress while the person drives: the line-up can outlast the orchestrator's 120 s silence
OBJECTS_TOPIC = "/perception/object_detections"  # odom3d's tracked objects, 3D boxes in the camera's optical frame


def _depth_m(msg):
    if msg.encoding in ("16UC1", "mono16"):
        return np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.width).astype(float) * 1e-3
    return np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width).astype(float)


def _stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def run(
    engine,
    ctx,
    ui,
    task: G.Task,
    topics,
    log,
    *,
    spot_arm=None,
    timeout_s=300.0,
    tolerance=G.TOLERANCE,
    zone=None,
    style="floor_box",
    scope=None,
):
    """Until the person presses task.button (or task.anyway). `topics`: (colour, depth, camera_info) of the scene
    camera. `spot_arm`: the place's spot (x, y, z in arm_mount, now), None for the grab (the container is measured).
    `style`: STYLES, the picture only (the measurement, the goal and the words' moves are the same; the engines check
    it at start-up). `scope`: a capability_engine ActionScope for this run's subscriptions and tf buffer, which the
    caller closes as soon as this returns (none of them runs while the grab or place plans); None: the action's own.
    `ctx`: the action's plain context (its progress beat must not put up a panel of its own).
    Returns (lined up when pressed, the spot in arm_mount now or None). Raises Cancelled on Stop, TimeoutError,
    EngineError (recoverable, nothing moved) without the TF or odometry it needs.
    `zone`: None, or a callable (the table's top z in arm_mount) -> (x0, x1, y0, y1) in arm_mount or None: a
    rectangle drawn in place of the target (style ghost_top), the chair lined up once the item is inside it (box
    opening: where the arm can open the box from; the person chooses where in it).
    The camera's pose is read again every loop: a camera on the arm (the wrist's) may still be moving."""
    from capability_engine import EngineError

    if style not in STYLES:
        raise EngineError("line_up_style", f"line-up: style {style!r}, not one of {STYLES}", recoverable=False)
    from rammp_perception_interfaces.msg import ObjectDetections
    from ramms_ui_tools import ros as uiros
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from scipy.spatial.transform import Rotation
    from sensor_msgs.msg import CameraInfo, Image

    subscribe = engine.create_action_subscription if scope is None else scope.create_subscription
    tfbuf = engine.create_action_tf_buffer() if scope is None else scope.create_tf_buffer()

    def tf(target, source, t=None):
        try:
            tr = tfbuf.lookup_transform(target, source, Time() if t is None else Time(seconds=t)).transform
        except Exception:  # noqa: BLE001 -- tf2's exceptions: none
            if t is None:
                return None
            return tf(target, source)  # not buffered at that stamp: the latest
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w]).as_matrix()
        T[:3, 3] = [tr.translation.x, tr.translation.y, tr.translation.z]
        return T

    def odom(t=None):
        T = tf("odom", "base_link", t)
        return None if T is None else Pose2D(float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0]))

    latest = {}
    subscribe(ObjectDetections, OBJECTS_TOPIC, lambda m: latest.__setitem__("obj", m), 10)
    subscribe(Image, topics[1], lambda m: latest.__setitem__("depth", m), qos_profile_sensor_data)
    subscribe(CameraInfo, topics[2], lambda m: latest.__setitem__("info", m), qos_profile_sensor_data)
    t0 = time.monotonic()
    while "info" not in latest or "depth" not in latest:
        ctx.checkpoint()
        if time.monotonic() - t0 > 10.0:
            raise TimeoutError("line-up: no scene camera depth / camera_info in 10 s")
        time.sleep(0.05)
    info = latest["info"]
    K = np.asarray(info.k, float).reshape(3, 3)
    cam_frame = latest["depth"].header.frame_id
    T_base_arm, T_base_cam = tf("base_link", "arm_mount"), tf("base_link", cam_frame)
    if T_base_arm is None or T_base_cam is None:
        raise EngineError(
            "line_up_no_tf", f"line-up: no TF base_link <- arm_mount / {cam_frame} -- nothing moved", recoverable=True
        )
    g = G.Guide(task, T_base_arm, T_base_cam, K, (info.width, info.height), odom, tolerance)
    spot_odom = None
    if spot_arm is not None:
        P = odom()
        if P is None:
            raise EngineError(
                "line_up_no_tf",
                "line-up: the place's spot needs odom (odom <- base_link) to follow the chair -- nothing moved",
                recoverable=True,
            )
        sb = G.apply(T_base_arm, spot_arm)[0]
        spot_odom = (*P.points([sb[:2]])[0], float(sb[2]))
    feed = uiros.overlay_feed(ctx, hz=FEED_HZ, logger=engine.get_logger())
    subscribe(Image, topics[0], feed.set_source, qos_profile_sensor_data)  # as uiros.subscribe_camera
    lock = threading.Lock()  # the guide is read on the feed's thread every frame and fed looks on this one

    boxes = FB.Boxes(tolerance, G.FOOTPRINT)

    def frame(_now):
        src = feed.source  # the Image on screen: the outline drawn for the chair where it was then
        at = odom(_stamp(src)) if g.use_odom and src is not None else None
        with lock:
            view = g.view(at=at) if at is not None else g.view()
            goal = getattr(g, "goal_W", None)
        if style == "ghost_top":
            return G.overlay(view, task)
        T_W_cam = None if src is None else tf("odom", src.header.frame_id, _stamp(src))
        return FB.overlay(
            view.parking,
            boxes.box(goal) if g.use_odom else None,  # without odom there is no fixed box to drive into
            at,
            None if T_W_cam is None else np.linalg.inv(T_W_cam),
            K,
            task.button,
        )

    feed.set_overlay(frame)
    feed.start()
    ui.show_overlay()
    said, said_at, beat, last_obj, looks, found = None, 0.0, t0, None, 0, 0
    rect = [None, None]  # the table's top z (arm_mount) the zone was asked at, and its rectangle

    def lined_up(view):
        if zone is None:
            return view.parking.state == PARKED
        if g.top_z is None:
            return False
        T_arm_base = np.linalg.inv(T_base_arm)
        zt = float(G.apply(T_arm_base, [0.0, 0.0, float(g.top_z)])[0][2])
        if rect[0] is None or abs(zt - rect[0]) > 0.01:
            rect[0], rect[1] = zt, zone(zt)
            if rect[1] is not None:
                x0, x1, y0, y1 = rect[1]
                corners = G.apply(T_base_arm, [[x0, y0, zt], [x1, y0, zt], [x1, y1, zt], [x0, y1, zt]])
                with lock:
                    g.zone_base = corners
        fixed, P, r = g.fixed, odom(), rect[1]
        ok = False
        if r is not None and fixed is not None and fixed[1] is not None and P is not None:
            ib = P.inverse().points([fixed[1]])[0]
            item = G.apply(T_arm_base, [float(ib[0]), float(ib[1]), float(g.top_z)])[0]
            ok = bool(r[0] <= item[0] <= r[1] and r[2] <= item[1] <= r[3])
        with lock:
            g.reach_ok = ok
        return ok

    try:
        while True:
            now = time.monotonic()
            if now - t0 > timeout_s:
                raise TimeoutError(f"line-up: not lined up in {timeout_s:.0f} s")
            T_cam = tf("base_link", cam_frame)
            if T_cam is not None:
                with lock:
                    g.T_base_cam = T_cam
            if now - beat >= BEAT_S:
                # not pausable: this loop never takes a pause; on the plain context, so no panel of its own
                ctx.progress("line_up", 0.0, "lining up the chair", pausable=False)
                beat = now
            g.watch(odom(), time.monotonic())  # still long enough: look again (odometry drifts over a drive)
            m = latest.get("obj")
            if m is not None and m is not last_obj and (g.use_odom is None or g.wants_looks):
                last_obj, st = m, _stamp(m)
                objs = [
                    dict(
                        cls=o.perception_class,
                        p=[o.pose.position.x, o.pose.position.y, o.pose.position.z],
                        q=[
                            o.pose.orientation.x,
                            o.pose.orientation.y,
                            o.pose.orientation.z,
                            o.pose.orientation.w,
                        ],
                        size=[o.size.x, o.size.y, o.size.z],
                    )
                    for o in m.objects
                    if o.has_pose
                ]
                d = latest["depth"]
                T_bf, T_bd, P = (
                    tf("base_link", m.header.frame_id, st),
                    tf("base_link", d.header.frame_id, _stamp(d)),
                    odom(st),
                )
                item = None
                if spot_odom is not None and P is not None:
                    ib = P.inverse().points([spot_odom[:2]])[0]
                    item = (float(ib[0]), float(ib[1]), spot_odom[2])
                look = None
                if T_bf is not None:
                    look = G.look_from(
                        objs,
                        T_bf,
                        task,
                        item=item,
                        depth=None if T_bd is None else (_depth_m(d), K, T_bd),
                    )
                looks += 1
                found += look is not None
                with lock:
                    g.measured(look, P)
            with lock:
                view = g.view()
            text, key = (
                FB.sentence(view.parking, task.button, task.anyway)
                if style == "floor_box"
                else G.sentence(view.parking, task)
            )
            lined = lined_up(view)
            if zone is not None and g.fixed is not None:
                key = (key, lined)
                if lined:
                    text = f"{task.item.capitalize()} is inside the green area. Press {task.button} to open it here."
                else:
                    text = f"Drive until {task.item} is inside the green area: anywhere in it, the arm can open it."
            if key != said and time.monotonic() - said_at >= PANEL_MIN_S:
                # a task with no "anyway" (box opening) offers its button only once the chair is lined up
                label = task.button if lined else task.anyway
                go = [{"button_id": "go", "label": label}] if label else []
                ui.send(text, [*go, {"button_id": "stop", "label": "Stop"}])
                said, said_at = key, time.monotonic()
                off = view.parking.offset
                where = (
                    ""
                    if off is None
                    else (
                        f"off {off.ahead * 100:+.1f} cm ahead, {off.left * 100:+.1f} cm left, "
                        f"{math.degrees(off.yaw):+.1f} deg "
                    )
                )
                log(f"line-up ({task.name}): {view.parking.state} {where}({found}/{looks} looks found the table)")
            if ui._wait({"go"}, LOOP_S) == "go":  # Stop raises (the UI's own cancel)
                lined = lined_up(view)
                if not lined and not task.anyway:
                    # a task with no "anyway" (box opening) offers its button only once lined up: a press now is
                    # one sent before the chair moved out (the panel re-sends it), never a go
                    log(f"line-up ({task.name}): {task.button} pressed, not lined up: ignored, the guide goes on")
                    continue
                log(f"line-up ({task.name}): {label} pressed, {'lined up' if lined else 'NOT lined up'}")
                spot_now = None
                if spot_odom is not None:
                    P = odom()
                    if P is None:  # the spot has moved with the chair, and where to is unknown now
                        raise EngineError(
                            "line_up_no_tf",
                            "line-up: no odometry as Place was pressed, so the spot can't be followed -- nothing moved",
                            recoverable=True,
                        )
                    sb = P.inverse().points([spot_odom[:2]])[0]
                    spot_now = tuple(G.apply(np.linalg.inv(T_base_arm), [sb[0], sb[1], spot_odom[2]])[0])
                return lined, spot_now
    finally:
        feed.stop()
