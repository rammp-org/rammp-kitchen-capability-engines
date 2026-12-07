"""The `take_out` action: pick the object `label` names out of the fridge, bring it back to where
the arm started.

Start it where the wrist camera sees the object (after `peer`, the arm holding in front of it).
Every pose is the tool frame in arm.frame; the grasp is placed for ee_link (E), as homing is.

  0. guards     a start with J4 / J6 within take_guard_margin_deg of move_cartesian's guards
                (sim.J4_GUARD_DEG / J6_GUARD_DEG: it refuses every step past them) is first turned
                back inside them (streaming.smooth_joint_move; <= unwind_max_rad). Before detecting:
                it moves the camera
  1. detect     SAM 3 (sam3_service) segments `label` on the wrist camera's next colour frame; the
                mask's pixels (eroded take_mask_erode_px), at the wrist depth frame of its stamp
                (aligned to colour), within take_depth_range_m, deprojected and put in arm.frame.
                Points more than max(5 cm, 3 MAD) off the median along the line of sight are
                dropped (background through the mask's edges). Repeated until take_frames
                consecutive frames' centres lie within take_agree_m of their median
                (take_timeout_s)
  2. grasp      heading h: the level line of sight from the tool to the object's centre. The grasp
                puts E grasp_depth_m past the object's front surface (its 10th percentile along h)
                and grasp_up_m above its centre, facing along h with the camera upright -- the
                peering facing (R_FE) about a level h. Refused if the object is wider (across h)
                than grip_max_width_m or the grasp is further than take_max_reach_m
  3. path       inside the fridge every motion is level (parallel to the shelves); height and
                facing change only in the corridor in front of them. The corridor's inner edge is a
                vertical plane corridor_clearance_m in front of the fridge's front plane
                (odom3d's, fridge_front.FrontTracker, at most front_max_age_s old); without
                one, fridge_depth_m + corridor_clearance_m in front of the back wall: from a live
                fridge_frame (take_fridge_tf_wait_s), else the last `peer` homing's wall
                (take_fridge_plane_max_age_s), else -- warned -- corridor_back_m behind the
                start, square to h. approach = start -> back out level along -h to the corridor
                -> across it to the pre-grasp's height and line, turning to the grasp facing ->
                level in to the pre-grasp (pregrasp_m back along h) -> the grasp; out = up lift_m
                -> level back to the pre-grasp -> the corridor -> across it to the start's height
                -> level in to the start pose. A point already outside the corridor plane is not
                moved (no back-off)
  4. plan       every leg on the arm model (rammp_arm.cartesian_knots, move_cartesian's own IK
                and guards), before anything moves. A dry run stops here and returns the plan
  5. execute    gripper to grip_open; the approach (take_speed peak, position control); close at
                grip_force; above grip_empty_above it closed on nothing: open, the approach back
                out to the start, refused ("missed"). Else the out leg, holding it.

Nothing is collision-checked (as in microwave_place's take-out): the shelves are avoided only by
keeping every motion inside the fridge level, and the level line in runs along the camera's own
line of sight to the object, which it can see.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque

import numpy as np
import rammp_arm
from capability_engine import EngineError
from geometry_msgs.msg import PoseStamped
from tf2_ros import TransformException

from . import geometry as geo
from . import plane_follow as pf
from .scene_homing import deproject, depth_metres, image_array, stamp_ns
from .streaming import LATCHED, describe_joint_move, facing, smooth_joint_move

SAM3_WAIT_S = 2.0  # for the service to be there
SAM3_TIMEOUT_S = 10.0  # one detect (~0.4-0.9 s on the Orin, plus the next frame)
SYNC_S = 0.1  # a depth frame within this of the mask's stamp is its depth
MAX_POINTS = 4000  # mask points used per frame (subsampled)
FRONT_PCT = 10.0  # the front surface: this percentile of the points along the line of sight
TAKE_TOL = 0.03  # m: the arm this far off its start at the end = "did not get back"


def refused(why: str) -> EngineError:
    return EngineError("refused", why, recoverable=True)


# ------------------------------------------------------------------ pure geometry


def erode(mask: np.ndarray, r: int) -> np.ndarray:
    """Binary erosion by a (2r+1) square: drops the mask's edge pixels (mixed depth)."""
    if r <= 0:
        return mask
    h, w = mask.shape
    pad = np.zeros((h + 2 * r, w + 2 * r), dtype=bool)
    pad[r:-r, r:-r] = mask
    out = np.ones_like(mask, dtype=bool)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out &= pad[r + dy : r + dy + h, r + dx : r + dx + w]
    return out


def mask_points(depth_m, mask, K, z_range, max_points=MAX_POINTS) -> np.ndarray:
    """The mask's valid-depth pixels as camera-frame points (N x 3), subsampled to max_points."""
    rows, cols = np.nonzero(mask)
    z = depth_m[rows, cols]
    ok = np.isfinite(z) & (z >= z_range[0]) & (z <= z_range[1])
    rows, cols, z = rows[ok], cols[ok], z[ok]
    if rows.size > max_points:
        keep = np.linspace(0, rows.size - 1, max_points).astype(int)
        rows, cols, z = rows[keep], cols[keep], z[keep]
    if not z.size:
        return np.zeros((0, 3))
    return deproject(K, cols.astype(float), rows.astype(float), z).T


def object_estimate(pts_S: np.ndarray, tool_p: np.ndarray, up: np.ndarray):
    """(dict(center, heading, front, width, height, n), '') or (None, why): the object from its
    points in S, seen from the tool at tool_p."""
    if len(pts_S) < 20:
        return None, f"only {len(pts_S)} depth points on the object"
    c = np.median(pts_S, axis=0)
    h = c - tool_p
    h = h - float(h @ up) * up
    if float(np.linalg.norm(h)) < 1e-3:
        return None, "the object is straight above or below the tool"
    h = h / np.linalg.norm(h)
    along = (pts_S - c) @ h
    med = float(np.median(along))
    mad = 1.4826 * float(np.median(np.abs(along - med)))
    keep = np.abs(along - med) <= max(0.05, 3.0 * mad)
    pts = pts_S[keep]
    if len(pts) < 20:
        return None, "too few depth points on the object after dropping outliers"
    c = np.median(pts, axis=0)
    along = (pts - c) @ h
    left = np.cross(up, h)
    across, vert = (pts - c) @ left, (pts - c) @ up
    return dict(
        center=c,
        heading=h,
        front=c + float(np.percentile(along, FRONT_PCT)) * h,
        width=float(np.percentile(across, 95) - np.percentile(across, 5)),
        height=float(np.percentile(vert, 95) - np.percentile(vert, 5)),
        n=int(len(pts)),
    ), ""


def back_off(x, h, m, q, min_cos=0.3):
    """x moved back along -h (level, unit) onto the corridor plane through q with normal m (level,
    unit, INTO the fridge), if it is inside it (m . (x - q) > 0): (point, distance moved).
    ValueError when h is too oblique to the plane (m . h < min_cos) to back out along."""
    x = np.asarray(x, dtype=float)
    inside = float(m @ (x - q))
    if inside <= 0.0:
        return x.copy(), 0.0
    mh = float(m @ h)
    if mh < min_cos:
        raise ValueError(
            f"the line of sight is {math.degrees(math.acos(max(-1.0, min(1.0, mh)))):.0f} deg "
            f"off the fridge's axis: too oblique to back out of the shelves along it"
        )
    t = inside / mh
    return x - t * h, t


def level_unit(v, up):
    v = np.asarray(v, dtype=float)
    v = v - float(v @ up) * up
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        raise ValueError("the wall normal is vertical")
    return v / n


def corridor_legs(start_pose, pre, grasp, h, m, q, lift):
    """(approach, out, back, (corridor point out of the start, of the pre-grasp)). Poses are
    (tool position, tool quat). Points already outside the plane are not moved; legs of zero
    length are dropped."""
    (s, qs), (p, qg) = start_pose, pre
    c_out, _ = back_off(s, h, m, q)
    c_in, _ = back_off(p, h, m, q)
    up = np.array([0.0, 0.0, lift])

    def path(*poses):
        out = []
        for pos, quat in poses:
            if out and np.linalg.norm(pos - out[-1][0]) < 1e-4:
                out[-1] = (pos, quat)  # same point: keep the later orientation
            else:
                out.append((pos, quat))
        return out

    approach = path((c_out, qs), (c_in, qg), pre, grasp)
    out = path((grasp[0] + up, qg), (p + up, qg), (c_in + up, qg), (c_out, qs), start_pose)
    back = path(pre, (c_in, qg), (c_out, qs), start_pose)  # with nothing in the gripper
    if approach and np.linalg.norm(approach[0][0] - s) < 1e-4:
        approach = approach[1:] if len(approach) > 1 else approach
    return approach, out, back, (c_out, c_in)


def grasp_frames(est, up, R_FE, grasp_depth, grasp_up, pregrasp):
    """(R_SE, p_SE at the grasp, p_SE at the pre-grasp): E facing along the level heading with the
    peering facing, grasp_depth past the front surface, grasp_up above the centre."""
    h = est["heading"]
    R_SE = pf.detector_rotation(h, up) @ R_FE
    p = est["front"] + grasp_depth * h
    p = p + (float((est["center"] - p) @ up) + grasp_up) * up  # the centre's height, + grasp_up
    return R_SE, p, p - pregrasp * h


# ------------------------------------------------------------------ the wrist camera + SAM 3


class WristObject:
    """SAM 3's mask of a label on the wrist camera, with the aligned depth at its stamp. Make it
    inside execute(): its subscriptions are the action's."""

    def __init__(self, engine, cfg, sam3_client):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image

        self._sam3 = sam3_client
        self._color_topic = cfg["wrist_color_topic"]
        self._threshold = float(cfg["take_sam3_threshold"])
        self._z_range = [float(v) for v in cfg["take_depth_range_m"]]
        self._erode = int(cfg["take_mask_erode_px"])
        self.topics = (cfg["wrist_depth_topic"], cfg["wrist_camera_info_topic"])
        self._lock = threading.Lock()
        self._depths = deque(maxlen=45)  # ~1.5 s at 30 Hz: SAM 3 answers within that
        self._info = None
        sub, qos = engine.create_action_subscription, qos_profile_sensor_data
        sub(Image, self.topics[0], self._on_depth, qos)
        sub(CameraInfo, self.topics[1], self._on_info, qos)

    def _on_depth(self, msg) -> None:
        with self._lock:
            self._depths.append(msg)

    def _on_info(self, msg) -> None:
        with self._lock:
            self._info = msg

    def _detect(self, label: str):
        """(ObjectDetections, '') from one SAM 3 call, or (None, why)."""
        if not self._sam3.wait_for_service(timeout_sec=SAM3_WAIT_S):
            return None, f"no SAM 3 service {self._sam3.srv_name} (is the sam3 node up?)"
        req = self._sam3.srv_type.Request(
            prompts=[label], image_topic=self._color_topic, score_threshold=self._threshold
        )
        done, fut = threading.Event(), self._sam3.call_async(req)
        fut.add_done_callback(lambda _: done.set())
        if not done.wait(SAM3_TIMEOUT_S):
            return None, f"SAM 3 did not answer in {SAM3_TIMEOUT_S:g} s"
        resp = fut.result()
        if not resp.success:
            return None, f"SAM 3: {resp.message}"
        return resp.detections, ""

    def points(self, label: str):
        """((points N x 3 in the camera's optical frame, its frame_id, score), '') for one SAM 3
        detection of `label`, or (None, why)."""
        dets, why = self._detect(label)
        if dets is None:
            return None, why
        objs = [o for o in dets.objects if o.mask_id > 0]
        if not objs:
            return None, f"SAM 3 found no '{label}'"
        best = max(objs, key=lambda o: o.score)
        li = dets.label_image
        if not (li.width and li.height):
            return None, "SAM 3 sent no mask"
        t = stamp_ns(dets.header.stamp)
        with self._lock:
            info = self._info
            depth_msg = min(self._depths, key=lambda m: abs(stamp_ns(m.header.stamp) - t),
                            default=None)
        if info is None or depth_msg is None:
            return None, f"no wrist depth / camera_info on {', '.join(self.topics)}"
        dt = abs(stamp_ns(depth_msg.header.stamp) - t) * 1e-9
        if dt > SYNC_S:
            return None, f"no wrist depth frame within {SYNC_S}s of SAM 3's image ({dt:.2f}s)"
        depth = depth_metres(depth_msg)
        mask = image_array(li) == best.mask_id
        if mask.shape != depth.shape:  # nearest-neighbour onto the depth's pixels
            rr = (np.arange(depth.shape[0]) * mask.shape[0] / depth.shape[0]).astype(int)
            cc = (np.arange(depth.shape[1]) * mask.shape[1] / depth.shape[1]).astype(int)
            mask = mask[rr][:, cc]
        K = np.asarray(info.k, dtype=float).reshape(3, 3).copy()
        K[0, :] *= depth.shape[1] / float(info.width)
        K[1, :] *= depth.shape[0] / float(info.height)
        pts = mask_points(depth, erode(mask, self._erode), K, self._z_range)
        return (pts, dets.header.frame_id, float(best.score)), ""


# ------------------------------------------------------------------ the action


class TakeOutSession:
    """One `take_out` action. Make it inside execute()."""

    def __init__(self, engine, ctx, cfg, *, execute: bool, speed: float):
        self._node, self._arm, self._ctx, self._log = engine, engine.arm, ctx, engine.get_logger()
        self.execute, self.speed, c = execute, speed, cfg
        self.driver_ee_frame, self.ee_link = c["driver_ee_frame"], c["ee_link"]
        self.up_frame, self._up_U = c["up_frame"], geo.axis_vector(c["up_axis"])
        self._R_FE = facing(cfg)
        self.frames = int(c["take_frames"])
        self.timeout_s = float(c["take_timeout_s"])
        self.agree_m = float(c["take_agree_m"])
        self.grasp_depth = float(c["grasp_depth_m"])
        self.grasp_up = float(c["grasp_up_m"])
        self.pregrasp = float(c["pregrasp_m"])
        self.lift = float(c["lift_m"])
        self.take_speed = float(c["take_speed"])
        self.grip_open = float(c["grip_open"])
        self.grip_force = float(c["grip_force"])
        self.grip_empty_above = float(c["grip_empty_above"])
        self.grip_max_width = float(c["grip_max_width_m"])
        self.max_reach = float(c["take_max_reach_m"])
        self.guard_margin_deg = float(c["take_guard_margin_deg"])
        self.unwind_max_rad = float(c["unwind_max_rad"])
        self.static_tf_timeout_s = float(c["static_tf_timeout_s"])
        self.base_frame, self.fridge_frame = c["base_frame"], c["fridge_frame"]
        self.corridor_clearance = float(c["corridor_clearance_m"])
        self.corridor_D = float(c["fridge_depth_m"]) + self.corridor_clearance
        self.corridor_back = float(c["corridor_back_m"])
        self.fridge_tf_wait_s = float(c["take_fridge_tf_wait_s"])
        self.plane_max_age_s = float(c["take_fridge_plane_max_age_s"])
        self._tf = engine.create_action_tf_buffer()
        self._wrist = WristObject(engine, cfg, engine.fpm_sam3)
        pub = engine.create_action_publisher
        self._grasp_pub = pub(PoseStamped, "~/take_out_grasp", LATCHED)
        self._object_pub = pub(PoseStamped, "~/take_out_object", LATCHED)

    @property
    def _frame(self) -> str:
        return rammp_arm.FRAME

    def _lookup(self, target: str, source: str) -> np.ndarray:
        if target == source:
            return np.eye(4)
        from rclpy.time import Time

        t = self._tf.lookup_transform(target, source, Time()).transform
        return geo.transform_from_pq(
            (t.translation.x, t.translation.y, t.translation.z),
            (t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w),
        )

    def _wait_lookup(self, target: str, source: str) -> np.ndarray:
        deadline = time.monotonic() + self.static_tf_timeout_s
        while True:
            try:
                return self._lookup(target, source)
            except TransformException as exc:
                if time.monotonic() > deadline:
                    raise refused(f"no TF {target} -> {source} ({exc})") from exc
                self._ctx.checkpoint()
                time.sleep(0.1)

    def _pose_msg(self, p, R) -> PoseStamped:
        msg = PoseStamped()
        msg.header.frame_id = self._frame
        msg.header.stamp = self._node.get_clock().now().to_msg()
        q = geo.matrix_to_quat(R)
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(x) for x in p)
        o = msg.pose.orientation
        o.x, o.y, o.z, o.w = (float(x) for x in q)
        return msg

    # ---------------------------------------------------------------- steps

    def run(self, label: str) -> dict:
        T_WE = self._wait_lookup(self.driver_ee_frame, self.ee_link)
        self._arm.get_state()  # loads TOOL_Z from the driver's model (see streaming._wait_arm_tf)
        T_WG = geo.make_transform(np.eye(3), (0.0, 0.0, rammp_arm.TOOL_Z))
        self._T_EG = geo.invert_transform(T_WE) @ T_WG
        up = self._wait_lookup(self._frame, self.up_frame)[:3, :3] @ self._up_U

        q_start = self._clear_guards()
        start = np.asarray(self._arm.get_state()["ee_pos"], dtype=float)  # tool frame + quat
        est, frame_note = self._locate(label, start[:3], up)
        R_SE, p_grasp_E, p_pre_E = grasp_frames(
            est, up, self._R_FE, self.grasp_depth, self.grasp_up, self.pregrasp
        )
        grasp, pre = self._tool(R_SE, p_grasp_E), self._tool(R_SE, p_pre_E)
        start_pose = (start[:3], start[3:7])
        h = est["heading"]
        m, q, corridor_src = self._corridor_plane(start[:3], h, up)
        try:
            approach, out, back, (c_out, c_in) = corridor_legs(
                start_pose, pre, grasp, h, m, q, self.lift
            )
        except ValueError as exc:
            raise refused(f"{exc} ({corridor_src})") from exc

        reach = float(np.linalg.norm(grasp[0] - start[:3]))
        summary = dict(
            label=label,
            object_center=np.round(est["center"], 3).tolist(),
            object_front=np.round(est["front"], 3).tolist(),
            object_width_cm=round(100 * est["width"], 1),
            object_height_cm=round(100 * est["height"], 1),
            heading=np.round(est["heading"], 3).tolist(),
            grasp_tool=np.round(grasp[0], 3).tolist(),
            pregrasp_tool=np.round(pre[0], 3).tolist(),
            start_tool=np.round(start[:3], 3).tolist(),
            reach_m=round(reach, 3),
            corridor=corridor_src,
            corridor_out_of_start=np.round(c_out, 3).tolist(),
            corridor_to_pregrasp=np.round(c_in, 3).tolist(),
            approach=[np.round(pos, 3).tolist() for pos, _ in approach],
            detection=frame_note,
        )
        self._grasp_pub.publish(self._pose_msg(grasp[0], geo.quat_to_matrix(grasp[1])))
        self._object_pub.publish(self._pose_msg(est["center"], R_SE))
        self._log.info(f"take_out plan: {summary}")
        if est["width"] > self.grip_max_width:
            raise refused(
                f"'{label}' is {100 * est['width']:.1f} cm wide across the approach, more than "
                f"grip_max_width_m {self.grip_max_width}"
            )
        if reach > self.max_reach:
            raise refused(f"the grasp is {reach:.2f} m from the tool, > take_max_reach_m")

        # 3. plan every leg on the arm model before anything moves
        self._ctx.progress("plan", 0.0, "planning the straight lines on the arm model")
        q_grasp = self._check_lines("approach", start, q_start, approach)
        self._check_lines("out", np.r_[grasp[0], grasp[1]], q_grasp, out)
        if not self.execute:
            self._log.info("take_out: DRY RUN -- planned and checked, nothing commanded")
            return {"plan": summary}

        # 4. execute
        arm, scale = self._arm, self.take_speed / rammp_arm.CART_SPEED * self.speed
        self._base_ok()
        self._ctx.progress("grasp", 0.0, "opening the gripper")
        self._gripper(self.grip_open, None, "open")
        self._ctx.progress("grasp", 20.0, f"reaching in for '{label}'")
        if not arm.move_cartesian(approach, speed_scale=scale):
            raise refused(f"the approach did not complete ({arm.last_error}) -- the arm holds")
        self._base_ok()
        self._ctx.progress("grasp", 60.0, "closing the gripper")
        pos = self._gripper(1.0, self.grip_force, "closed")
        if pos > self.grip_empty_above:
            self._log.warning(f"the gripper closed to {pos:.3f}: nothing in it; backing out")
            self._gripper(self.grip_open, None, "open")
            if not arm.move_cartesian(back, speed_scale=scale):
                raise refused(f"missed '{label}', and the back-out failed ({arm.last_error})")
            raise refused(f"missed '{label}': the gripper closed on nothing (back at the start)")
        self._base_ok()
        self._ctx.progress("grasp", 80.0, "lifting and backing out")
        if not arm.move_cartesian(out, speed_scale=scale):
            raise refused(f"the back-out did not complete ({arm.last_error}) -- holding '{label}'")
        end = np.asarray(arm.get_state()["ee_pos"][:3], dtype=float)
        off = float(np.linalg.norm(end - start[:3]))
        if off > TAKE_TOL:
            self._log.warning(f"back {100 * off:.1f} cm from the start pose")
        self._ctx.progress("grasp", 100.0, f"holding '{label}' at the start pose")
        return {"plan": summary, "gripper": round(pos, 3), "end_off_cm": round(100 * off, 1)}

    def _corridor_plane(self, start_p, h, up):
        """(normal m INTO the fridge, level; a point q on the corridor plane; its source)."""
        tracker = getattr(self._node, "fpm_front", None)
        got = tracker.latest() if tracker is not None else None
        if got is not None:
            front, age, iid = got
            m = level_unit(front["normal"], up)
            if float(m @ (front["origin"] - start_p)) > -self.corridor_clearance:
                q = front["origin"] - self.corridor_clearance * m
                return m, q, (
                    f"{self.corridor_clearance:.2f} m in front of the fridge front "
                    f"({tracker.frame}, {iid}, {age:.1f} s old)"
                )
            self._log.warning("take_out: ignoring the fridge front: it is behind the tool")
        wall, src = self._live_wall(), f"{self.fridge_frame} now"
        if wall is None:
            last = getattr(self._node, "fpm_last_fridge_plane", None)
            if last is not None and time.monotonic() - last[2] <= self.plane_max_age_s:
                wall, age = last[:2], time.monotonic() - last[2]
                src = f"the last peer's {self.fridge_frame} ({age:.0f} s ago)"
        if wall is not None:
            n, a = wall
            try:
                m = level_unit(n, up)
            except ValueError:
                m = None
            if m is not None and float(m @ (a - start_p)) > 0.0:  # the wall is ahead
                q = a - self.corridor_D * m
                return m, q, f"{self.corridor_D:.2f} m in front of the back wall ({src})"
            self._log.warning(f"take_out: ignoring {src}: its wall is not ahead of the tool")
        self._log.warning(
            f"take_out: no {self.fridge_frame}: the corridor is corridor_back_m "
            f"{self.corridor_back:.2f} m behind the start (peer first, or watch the back-off)"
        )
        return h.copy(), start_p - self.corridor_back * h, (
            f"corridor_back_m {self.corridor_back:.2f} m behind the start (no {self.fridge_frame})"
        )

    def _live_wall(self):
        """(normal, a point) of the back wall from a fridge_frame seen within
        take_fridge_tf_wait_s, in arm.frame; None if none (convention +z INTO the wall)."""
        from rclpy.time import Time

        deadline = time.monotonic() + self.fridge_tf_wait_s
        while True:
            try:
                tf = self._tf.lookup_transform(self.base_frame, self.fridge_frame, Time())
                t = tf.transform
                T_BF = geo.transform_from_pq(
                    (t.translation.x, t.translation.y, t.translation.z),
                    (t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w),
                )
                T_SF = self._lookup(self._frame, self.base_frame) @ T_BF
                return T_SF[:3, 2].copy(), T_SF[:3, 3].copy()
            except TransformException:
                if time.monotonic() > deadline:
                    return None
                self._ctx.checkpoint()
                time.sleep(0.1)

    def _base_ok(self) -> None:
        """Raise unless the wheelchair base is still SHARED and ours (when the node holds it)."""
        check = getattr(self._node, "fpm_base_lost", None)
        why = check() if callable(check) else ""
        if why:
            raise refused(f"{why} -- the arm holds where it is")

    def _tool(self, R_SE, p_SE):
        """(tool position, tool quat xyzw) in S for E at (p_SE, R_SE)."""
        T = geo.make_transform(R_SE, p_SE) @ self._T_EG
        return T[:3, 3].copy(), geo.matrix_to_quat(T[:3, :3])

    def _clear_guards(self) -> np.ndarray:
        """The start joints, with J4 / J6 first turned back inside move_cartesian's guards if they
        are within take_guard_margin_deg of them (dry run: as if). Before detecting."""
        from capability_engine import sim

        q0 = np.asarray(self._arm.raw_joints(), dtype=float)
        q1 = q0.copy()
        for j, guard in ((3, sim.J4_GUARD_DEG), (5, sim.J6_GUARD_DEG)):
            lim = math.radians(guard - self.guard_margin_deg)
            q1[j] = min(max(q0[j], -lim), lim)
        delta = q1 - q0
        if float(np.max(np.abs(delta))) < 1e-6:
            return q0
        moves = describe_joint_move(delta)
        if float(np.max(np.abs(delta))) > self.unwind_max_rad:
            raise refused(f"the start needs {moves} to clear the J4/J6 guards (> unwind_max_rad)")
        if not self.execute:
            self._log.warning(f"dry run: would first turn {moves} (move_cartesian's J4/J6 guards)")
            return q1
        self._log.warning(f"turning {moves} first: inside move_cartesian's J4/J6 guards")
        ok, why = smooth_joint_move(self._arm, q0, q1)
        if not ok:
            raise refused(why)
        return np.asarray(self._arm.raw_joints(), dtype=float)

    def _locate(self, label: str, tool_p, up):
        """(the object estimate, a summary) from take_frames agreeing detections."""
        self._ctx.progress("detect", 0.0, f"looking for '{label}' (SAM 3, wrist camera)")
        deadline = time.monotonic() + self.timeout_s
        ests, why, scores = [], "", []
        while time.monotonic() < deadline:
            self._ctx.checkpoint()
            got, why = self._wrist.points(label)
            if got is None:
                ests.clear()
                self._log.warning(f"take_out: {why}", throttle_duration_sec=2.0)
                time.sleep(0.2)
                continue
            pts_C, frame_id, score = got
            try:
                T_SC = self._lookup(self._frame, frame_id)
            except TransformException as exc:
                why = f"no TF {self._frame} -> {frame_id} ({exc})"
                continue
            pts_S = pts_C @ T_SC[:3, :3].T + T_SC[:3, 3]
            est, why = object_estimate(pts_S, tool_p, up)
            if est is None:
                ests.clear()
                continue
            ests.append(est)
            scores.append(score)
            ests, scores = ests[-self.frames :], scores[-self.frames :]
            if len(ests) == self.frames:
                cs = np.array([e["center"] for e in ests])
                spread = float(np.max(np.linalg.norm(cs - np.median(cs, axis=0), axis=1)))
                if spread <= self.agree_m:
                    best = ests[-1]
                    note = (
                        f"{self.frames} frames within {100 * spread:.1f} cm, score "
                        f"{min(scores):.2f}, {best['n']} points"
                    )
                    return best, note
                why = f"frames disagree by {100 * spread:.1f} cm (> take_agree_m)"
        raise refused(f"could not locate '{label}' in {self.timeout_s:g} s: {why}")

    def _check_lines(self, name: str, ee_start, q_start, traj) -> np.ndarray:
        """move_cartesian's own planning, on the arm model: the last knot's joints. Refused with
        its reason."""
        from capability_engine import sim

        refusals = []
        knots, _ = rammp_arm.cartesian_knots(
            sim.make_sim(), ee_start, q_start, traj, log=refusals.append
        )
        if knots is None:
            raise refused(f"the {name} can't be followed in straight lines: {refusals[-1]}")
        return np.asarray(knots[-1], dtype=float)

    def _gripper(self, position: float, force, what: str) -> float:
        if not self._arm.gripper(position, force=force):
            raise refused(f"the gripper ({what}) failed: {self._arm.last_error}")
        pos = float(self._arm.gripper_state().position)
        self._log.info(f"gripper {what}: {pos:.3f} (asked {position:.2f})")
        return pos
