"""Shelf view's views by arm moves, option (a) of docs/shelf_view.md, and the SAM 3 scanner.

ArmViews is shelf_view's Views. Every move is cuRobo's (plan_to_pose / plan_to_joints, with the
fridge's carcass and open door in its world: obstacles.py on the held front), executed by the
driver as planned (execute_joint_trajectory at arm.go_to_speed_scale). The camera's optical frame
(camera_frame) is what is placed, level and upright (poses.py); the tool frame's goal is that pose
times the rigid camera -> tool transform (TF driver_ee_frame -> camera_frame, plus arm.tool_z).

    scan      for each scan height: the first (height offset, standoff) candidate that plans
              (poses.scan_candidates), executed; scan_settle_s, then one SAM 3 detect. A start
              inside cuRobo's joint-limit margin is first turned out of it (unwind_limits: a slow
              direct joint move, not collision-checked, at most unwind_max_rad). An item cut by
              the image's edge in one view that lies in an item seen whole in another is that
              item, not a second one (items.part_of).
    prepare   every row's view planned now, so a flick only executes (R1): the first row from
              where the scan ended, then outward row by row from its neighbour, and back
              (plan_to_joints to the neighbour's planned joints). A row whose plan fails is
              reported (shelf_view drops it).
    show_row  executes the planned move from the row shown; if the arm is not where that plan
              starts, or there is none (rows changed), it plans one now.
    grab      the camera level and centred on the item, grab_standoff_m from its face.
    home      go_to_preset(home_preset).
    redetect  a SAM 3 detect from the row's view, in a thread; the session drops what it misses.

Scanner: one SAM 3 Detect (item_prompts) on the wrist colour image; each mask on the wrist depth
frame of its stamp (aligned to colour), put in S by TF at that stamp; items.py places, filters
(inside the fridge body) and merges them.

Every failure raises EngineError (the arm holds where it is).
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import deque

import numpy as np
import rammp_arm

from capability_engine import EngineError

from . import geometry as geo
from . import items as itm
from . import poses
from .obstacles import fridge_boxes

SAM3_WAIT_S = 2.0  # for the service to be there
SAM3_TIMEOUT_S = 10.0  # one detect (~0.4-0.9 s on the Orin, plus the next frame)
SYNC_S = 0.1  # a depth frame within this of the mask's stamp is its depth
START_TOL_RAD = 0.03  # a planned move whose start is further than this from the joints: replanned
# cuRobo's refusal to plan from a start inside its joint-limit margin, one match per joint
LIMIT_MARGIN = re.compile(
    r"arm_joint_(\d+) is [-\d.]+ rad from its position limit \[\s*([-\d.]+),\s*([-\d.]+)\]"
    r",? inside joint_limit_margin_rad ([\d.]+)"
)
UNWIND_SPEED = 0.1  # rad/s, average joint speed of an unwind (min-jerk: peak ~1.9x)
UNWIND_POINTS = 25
CAPTURE_FRAMES = 30  # depth frames kept from the start of a SAM 3 call (~1 s at 30 Hz)


def refused(why: str) -> EngineError:
    return EngineError("refused", f"{why} -- the arm holds where it is", recoverable=True)


def tf_matrix(tf) -> np.ndarray:
    t, r = tf.transform.translation, tf.transform.rotation
    return geo.transform_from_pq((t.x, t.y, t.z), (r.x, r.y, r.z, r.w))


# ------------------------------------------------------------------ away from a joint limit


def unwound_joints(q0, why: str, extra: float, max_rad: float):
    """(joints turned extra rad out of the limit margins cuRobo named in `why`, what moves, '')
    or (None, what moves, why not)."""
    q0 = np.asarray(q0, dtype=float)
    hits = LIMIT_MARGIN.findall(why)
    if not hits:
        return None, "", "could not read the joint and its limits from the planner's reply"
    q1 = q0.copy()
    for idx, lo, hi, margin in hits:
        j, m = int(idx) - 1, float(margin) + extra
        q1[j] = min(max(q0[j], float(lo) + m), float(hi) - m)
    delta = q1 - q0
    moves = describe_joint_move(delta)
    if float(np.max(np.abs(delta))) > max_rad:
        return None, moves, f"it needs {moves}, more than unwind_max_rad {max_rad}"
    if float(np.max(np.abs(delta))) < 1e-6:
        return None, "", "the joints are already outside the margin"
    return q1, moves, ""


def describe_joint_move(delta) -> str:
    return ", ".join(
        f"{rammp_arm.JOINTS[j]} {math.degrees(delta[j]):+.1f} deg"
        for j in range(len(delta))
        if abs(delta[j]) > 1e-6
    )


def smooth_joint_move(arm, q0, q1):
    """One slow min-jerk joint trajectory q0 -> q1, executed directly by the driver (no cuRobo, not
    collision-checked): for small moves away from a joint limit. (True, '') or (False, why)."""
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    delta = q1 - q0
    T = max(1.0, float(np.max(np.abs(delta))) / UNWIND_SPEED)
    points = []
    for k in range(UNWIND_POINTS + 1):
        tau = k / UNWIND_POINTS
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        ds = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / T
        points.append((tau * T, q0 + s * delta, ds * delta))
    res = arm.execute_joint_trajectory(list(rammp_arm.JOINTS), points)
    if res.error_code != 0:
        return False, f"the joint move ended {res.error_code} {res.error_string}"
    time.sleep(0.3)  # let /joint_states catch up before the next plan reads them
    return True, ""


# ------------------------------------------------------------------ SAM 3 on the wrist camera


class Scanner:
    """SAM 3's items on the wrist camera. Make it inside execute(): its subscriptions are the
    action's."""

    def __init__(self, engine, cfg, sam3_client, tf, front, log, cancelled=lambda: False):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image

        self._sam3, self._tf, self._front, self._log = sam3_client, tf, front, log
        self.prompts = [str(p) for p in cfg["item_prompts"]]
        self.color_topic = cfg["wrist_color_topic"]
        self.threshold = float(cfg["item_sam3_threshold"])
        self.z_range = [float(v) for v in cfg["item_depth_range_m"]]
        self.erode = int(cfg["item_mask_erode_px"])
        self.min_depth = float(cfg["item_min_depth_m"])
        self.margin = float(cfg["item_outside_margin_m"])
        self.merge_m = float(cfg["item_merge_m"])
        self.topics = (cfg["wrist_depth_topic"], cfg["wrist_camera_info_topic"])
        self._lock = threading.Lock()
        self._depths = deque(maxlen=45)  # ~1.5 s at 30 Hz
        # SAM 3 segments the NEXT colour frame after the call, but may answer seconds later
        # (its first call after start-up): the depth frames that follow a call are kept here
        self._capture = deque(maxlen=CAPTURE_FRAMES)
        self._cancelled = cancelled
        self._info = None
        sub, qos = engine.create_action_subscription, qos_profile_sensor_data
        sub(Image, self.topics[0], self._on_depth, qos)
        sub(CameraInfo, self.topics[1], self._on_info, qos)

    def _on_depth(self, msg) -> None:  # on the executor: must never block
        with self._lock:
            self._depths.append(msg)
            self._capture.append(msg)

    def _on_info(self, msg) -> None:
        with self._lock:
            self._info = msg

    def camera(self):
        """(K, width, height) of the wrist colour camera (camera_info), or None."""
        with self._lock:
            info = self._info
        if info is None:
            return None
        return np.asarray(info.k, dtype=float).reshape(3, 3), int(info.width), int(info.height)

    def _call(self):
        """(ObjectDetections, '') from one SAM 3 Detect, or (None, why)."""
        if not self._sam3.wait_for_service(timeout_sec=SAM3_WAIT_S):
            return None, f"no SAM 3 service {self._sam3.srv_name} (is the sam3 node up?)"
        req = self._sam3.srv_type.Request(
            prompts=list(self.prompts),
            image_topic=self.color_topic,
            score_threshold=self.threshold,
        )
        with self._lock:
            self._capture.clear()
        done, fut = threading.Event(), self._sam3.call_async(req)
        fut.add_done_callback(lambda _: done.set())
        deadline = time.monotonic() + SAM3_TIMEOUT_S
        while not done.wait(0.1):  # a Stop must not wait for SAM 3
            if self._cancelled():
                return None, "cancelled while SAM 3 detected"
            if time.monotonic() > deadline:
                return None, f"SAM 3 did not answer in {SAM3_TIMEOUT_S:g} s"
        resp = fut.result()
        if not resp.success:
            return None, f"SAM 3: {resp.message}"
        return resp.detections, ""

    def _pose_at(self, frame_id, stamp):
        """T_S_cam at `stamp` (the latest when TF has none for it). Raises TransformException."""
        from rclpy.time import Time
        from tf2_ros import TransformException

        S = rammp_arm.FRAME
        try:
            return tf_matrix(self._tf.lookup_transform(S, frame_id, Time.from_msg(stamp)))
        except TransformException:
            return tf_matrix(self._tf.lookup_transform(S, frame_id, Time()))

    def detect(self):
        """(items in S inside the fridge, merged, no ids yet; '') from one detect, or (None,
        why)."""
        whole, cut, why = self.detect_parts()
        if whole is None:
            return None, why
        return itm.merge(whole + cut, self.merge_m), ""

    def detect_parts(self):
        """detect()'s items split: (seen whole, cut by the image's edge, '') or (None, None,
        why)."""
        from tf2_ros import TransformException

        dets, why = self._call()
        if dets is None:
            return None, None, why
        li = dets.label_image
        objs = [o for o in dets.objects if o.mask_id > 0]
        if not objs:
            return [], [], ""
        if not (li.width and li.height):
            return None, None, "SAM 3 sent no mask"
        t = itm_stamp_ns(dets.header.stamp)
        with self._lock:
            info = self._info
            depth_msg = min(
                [*self._depths, *self._capture],
                key=lambda m: abs(itm_stamp_ns(m.header.stamp) - t),
                default=None,
            )
        if info is None or depth_msg is None:
            return None, None, f"no wrist depth / camera_info on {', '.join(self.topics)}"
        dt = abs(itm_stamp_ns(depth_msg.header.stamp) - t) * 1e-9
        if dt > SYNC_S:
            why = f"no wrist depth frame within {SYNC_S}s of SAM 3's image ({dt:.2f}s)"
            return None, None, why
        depth = itm.depth_metres(depth_msg)
        K = np.asarray(info.k, dtype=float).reshape(3, 3).copy()
        K[0, :] *= depth.shape[1] / float(info.width)
        K[1, :] *= depth.shape[0] / float(info.height)
        try:
            T_S_cam = self._pose_at(dets.header.frame_id, dets.header.stamp)
        except TransformException as exc:
            return None, None, f"no TF {rammp_arm.FRAME} -> {dets.header.frame_id} ({exc})"
        labels = itm.image_array(li)
        out = []
        for cut in (False, True):  # boxes are on the source (colour) image
            group = [
                (o.mask_id, o.perception_class, float(o.score), tuple(float(v) for v in o.box))
                for o in objs
                if itm.cut_by_edge(o.box, int(info.width), int(info.height)) == cut
            ]
            found, notes = itm.items_from_masks(
                labels,
                group,
                depth,
                K,
                T_S_cam,
                self._front,
                erode_px=self.erode,
                z_range=self.z_range,
                stamp_ns=t,
            )
            for note in notes:
                self._log.info(f"scan: {note}")
            kept = []
            for item in found:
                why_not = itm.in_fridge(item, self._front, self.min_depth, self.margin)
                if why_not:
                    self._log.info(f"scan: not an item: {why_not}")
                else:
                    kept.append(item)
            out.append(itm.merge(kept, self.merge_m))
        return out[0], out[1], ""


def itm_stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _place(i) -> str:
    return f"{i.cls} {i.score:.2f} ({i.depth:+.2f}, {i.lateral:+.2f}, {i.height:+.2f})"


# ------------------------------------------------------------------ the views


class ArmViews:
    """shelf_view's Views by arm moves. Make it inside execute()."""

    def __init__(self, engine, ctx, cfg, front, scanner, world, tf, base_ok):
        self._arm, self._ctx, self._log = engine.arm, ctx, engine.get_logger()
        self._front, self._scanner, self._world, self._tf = front, scanner, world, tf
        self._base_ok = base_ok  # raises when the base is no longer ours
        c = cfg
        self._cfg = c
        self.driver_ee_frame, self.camera_frame = c["driver_ee_frame"], c["camera_frame"]
        self.static_tf_timeout_s = float(c["static_tf_timeout_s"])
        self.scan_heights = [float(v) for v in c["scan_heights"]]
        self.scan_across = float(c["scan_across"])
        self.scan_standoffs = [float(v) for v in c["scan_standoffs_m"]]
        self.scan_offsets = [float(v) for v in c["scan_height_offsets_m"]]
        self.settle_s = float(c["scan_settle_s"])
        self.view_standoffs = [float(v) for v in c["view_standoffs_m"]]
        self.view_margin = float(c["view_margin_m"])
        self.grab_standoff = float(c["grab_standoff_m"])
        self.home_preset = c["home_preset"]
        self.unwind = bool(c["unwind_limits"])
        self.unwind_extra = float(c["unwind_extra_rad"])
        self.unwind_max = float(c["unwind_max_rad"])
        self._T_cam_G = None
        self._targets = {}  # row_id -> front coordinates of its view
        self._joints = {}  # row_id -> its view's planned joints
        self._plans = {}  # (from row_id or None, to row_id) -> Plan
        self._at = None  # the row shown (None: the scan's end)
        self._redetect = None
        self._redetect_gen = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ frames

    def _lookup(self, target: str, source: str) -> np.ndarray:
        from rclpy.time import Time

        return tf_matrix(self._tf.lookup_transform(target, source, Time()))

    def setup(self) -> None:
        """The camera -> tool frame transform (rigid): TF driver_ee_frame -> camera_frame, and the
        tool frame arm.tool_z along the flange's z."""
        from tf2_ros import TransformException

        deadline = time.monotonic() + self.static_tf_timeout_s
        while True:
            try:
                T_W_cam = self._lookup(self.driver_ee_frame, self.camera_frame)
                break
            except TransformException as exc:
                if time.monotonic() > deadline:
                    raise EngineError(
                        "no_tf",
                        f"no TF {self.driver_ee_frame} -> {self.camera_frame} ({exc}): is "
                        f"robot_state_publisher up, and is camera_frame the wrist camera's?",
                        recoverable=True,
                    ) from exc
                self._ctx.checkpoint()
                time.sleep(0.1)
        # self.arm reads TOOL_Z from the driver's model on its first state read
        self._arm.get_state()
        T_W_G = geo.make_transform(np.eye(3), (0.0, 0.0, rammp_arm.TOOL_Z))
        self._T_cam_G = geo.invert_transform(T_W_cam) @ T_W_G
        self._log.info(
            f"shelf view: the tool frame is {np.linalg.norm(self._T_cam_G[:3, 3]):.3f} m from "
            f"{self.camera_frame}"
        )

    def tool_goal(self, q_front):
        """(position, quat) of the tool frame that puts the camera level at front coordinates
        q_front."""
        p, R = poses.camera_pose(self._front, q_front)
        T = geo.make_transform(R, p) @ self._T_cam_G
        return T[:3, 3], geo.matrix_to_quat(T[:3, :3])

    def _push_world(self, label: str) -> None:
        """The fridge's boxes in cuRobo's world before a plan; refused, nothing is planned (the
        views run inside the fridge's opening)."""
        if self._world is not None and not self._world.push(
            fridge_boxes(self._front, self._cfg), label
        ):
            raise refused(f"{label}: cuRobo did not take the fridge's collision boxes")

    def _plan_pose(self, q_front, start):
        pos, quat = self.tool_goal(q_front)
        return self._arm.plan_to_pose(pos, quat, start)

    def _execute(self, plan, label: str):
        """Run a cuRobo plan on the driver. Seconds from the call to the first feedback of the
        moving arm (None if none came). Raises EngineError on a failure."""
        self._base_ok()
        self._ctx.checkpoint()
        first = []

        def feedback(_):
            if not first:
                first.append(time.monotonic())

        t0 = time.monotonic()
        res = self._arm.execute_joint_trajectory(
            list(rammp_arm.JOINTS),
            [(float(t), q, qd) for t, q, qd in zip(plan.t, plan.q, plan.qd, strict=True)],
            speed_scale=max(0.01, rammp_arm.GO_TO_SPEED_SCALE),
            feedback=feedback,
        )
        if res.error_code != 0:
            raise refused(f"{label}: {res.error_string or f'driver error {res.error_code}'}")
        return (first[0] - t0) if first else None

    def _unwind_if(self, why: str) -> bool:
        """Turn the joints cuRobo said are inside their limit margin out of it. True if it did."""
        if not (self.unwind and "START_IN_LIMIT_MARGIN" in why):
            return False
        q0 = np.asarray(self._arm.raw_joints(), dtype=float)
        q1, moves, why_not = unwound_joints(q0, why, self.unwind_extra, self.unwind_max)
        if q1 is None:
            self._log.warning(f"start inside cuRobo's joint-limit margin, not unwound: {why_not}")
            return False
        self._log.warning(f"start inside cuRobo's joint-limit margin: turning {moves} first")
        self._base_ok()
        ok, why_m = smooth_joint_move(self._arm, q0, q1)
        if not ok:
            raise refused(f"unwinding {moves}: {why_m}")
        return True

    # ------------------------------------------------------------------ Views

    def scan(self) -> list:
        self.setup()
        self._push_world("scan")
        found, cut, ctx, looked, why_not = [], [], self._ctx, 0, ""
        for k, down in enumerate(self.scan_heights):
            ctx.checkpoint()
            cands = poses.scan_candidates(
                self._front, down, self.scan_across, self.scan_standoffs, self.scan_offsets
            )
            ctx.progress(
                "scanning",
                10.0 + 40.0 * k / len(self.scan_heights),
                f"planning scan view {k + 1} of {len(self.scan_heights)}",
            )
            plan, why = self._first_plan(cands)
            if plan is None:
                why_not = why_not or f"no plan to scan view {k + 1}: {why}"
                self._log.warning(
                    f"scan view {k + 1} skipped: no plan to any of {len(cands)} "
                    f"candidates; first: {why}"
                )
                continue
            self._execute(plan, f"scan view {k + 1}")
            time.sleep(self.settle_s)
            ctx.progress(
                "scanning",
                10.0 + 40.0 * (k + 0.5) / len(self.scan_heights),
                f"detecting in scan view {k + 1}",
            )
            got, parts, why = self._scanner.detect_parts()
            if got is None:
                why_not = why_not or f"scan view {k + 1}: {why}"
                self._log.warning(f"scan view {k + 1}: {why}")
                continue
            looked += 1
            self._log.info(
                f"scan view {k + 1}: {len(got)} item(s): "
                + ", ".join(_place(i) for i in got)
                + (
                    f"; cut by the image's edge: {', '.join(_place(i) for i in parts)}"
                    if parts
                    else ""
                )
            )
            found = itm.merge(found + got, self._scanner.merge_m)
            cut += parts
        if not looked:  # not an empty fridge: the scan saw nothing at all
            raise refused(f"the scan failed: {why_not}")
        # an item cut by the image's edge in one view and seen whole in another is that one
        kept = []
        for part in cut:
            whole = next((i for i in found if itm.part_of(part, i)), None)
            if whole is None:
                kept.append(part)
            else:
                self._log.info(
                    f"scan: {_place(part)}, cut by the image's edge, is the {_place(whole)}"
                )
        return itm.assign_ids(itm.merge(found + kept, self._scanner.merge_m))

    def _first_plan(self, cands):
        """(the plan to the first of `cands` (front coordinates) cuRobo can plan to from the
        joints, '') or (None, why the first failed). Unwinds once from a start in a limit
        margin."""
        start = self._arm.raw_joints()
        first_why, unwound = "", False
        for q in cands:
            self._ctx.checkpoint()
            plan = self._plan_pose(q, start)
            if not plan.success and not unwound and self._unwind_if(str(plan.message)):
                unwound, start = True, self._arm.raw_joints()
                plan = self._plan_pose(q, start)
            if plan.success:
                return plan, ""
            first_why = first_why or str(plan.message).strip() or "no plan"
        return None, first_why

    def prepare(self, rows, order) -> dict:
        cam = self._scanner.camera()
        if cam is None:
            raise refused(f"no wrist camera_info on {self._scanner.topics[1]}")
        hfov, vfov = poses.fov(*cam)
        self._push_world("row views")
        for r in rows:
            q, fits = poses.row_view(r.items, hfov, vfov, self.view_margin, self.view_standoffs)
            if not fits:
                self._log.warning(
                    f"row {r.row_id}: its items don't all fit in view from "
                    f"{self.view_standoffs[1]} m"
                )
            self._targets[r.row_id] = q
        why = {r.row_id: "" for r in rows}
        start, first = self._arm.raw_joints(), None
        for rid in order:  # the first row: the first that plans from where the scan ended
            self._ctx.checkpoint()
            self._ctx.progress("scanning", 60.0, "planning the first view")
            plan = self._plan_pose(self._targets[rid], start)
            if plan.success:
                first = rid
                self._plans[(None, rid)], self._joints[rid] = plan, plan.q[-1]
                break
            why[rid] = str(plan.message).strip() or "no plan"
        if first is None:
            return why
        ids = [r.row_id for r in rows]
        k0 = ids.index(first)
        for step in (1, -1):  # outward from the first row, each from its neighbour
            prev = first
            for k in range(k0 + step, len(ids) if step > 0 else -1, step):
                rid = ids[k]
                self._ctx.checkpoint()
                self._ctx.progress("scanning", 75.0, "planning the other views")
                plan = self._plan_pose(self._targets[rid], self._joints[prev])
                if not plan.success:
                    why[rid] = str(plan.message).strip() or "no plan"
                    continue
                why[rid] = ""
                self._plans[(prev, rid)], self._joints[rid] = plan, plan.q[-1]
                back = self._arm.plan_to_joints(self._joints[prev], plan.q[-1])
                if back.success:
                    self._plans[(rid, prev)] = back
                prev = rid
        return why

    def show_row(self, row_id):
        plan = self._plans.get((self._at, row_id))
        q_now = np.asarray(self._arm.raw_joints(), dtype=float)
        if plan is None or float(np.max(np.abs(np.asarray(plan.q[0]) - q_now))) > START_TOL_RAD:
            self._push_world("row view")
            if row_id in self._joints:
                plan = self._arm.plan_to_joints(self._joints[row_id], q_now)
            else:
                plan = self._plan_pose(self._targets[row_id], q_now)
            if not plan.success:
                raise refused(f"no plan to row {row_id}'s view: {plan.message}")
            self._log.info(f"row {row_id}: planned now (no planned move from where the arm is)")
        started = self._execute(plan, f"to row {row_id}")
        self._at = row_id
        return started

    def crop(self):
        return None

    def start_redetect(self, row) -> None:
        with self._lock:
            self._redetect_gen += 1
            gen, self._redetect = self._redetect_gen, None

        def work():
            time.sleep(self.settle_s)
            got, why = self._scanner.detect()
            if got is None:
                self._log.warning(f"re-detect of row {row.row_id}: {why}")
                return
            with self._lock:
                if gen == self._redetect_gen:
                    self._redetect = (row.row_id, got)

        threading.Thread(target=work, name="shelf_redetect", daemon=True).start()

    def take_redetect(self):
        with self._lock:
            got, self._redetect = self._redetect, None
        return got

    def grab(self, item) -> dict:
        q = poses.grab_view(item, self.grab_standoff)
        self._push_world("grab")
        plan = self._plan_pose(q, self._arm.raw_joints())
        if not plan.success:
            raise refused(f"no plan to the {item.cls}: {plan.message}")
        self._execute(plan, f"to the {item.cls}")
        p, R = poses.camera_pose(self._front, q)
        pos, quat = self.tool_goal(q)
        out = {
            "camera_frame": self.camera_frame,
            "camera_position": [round(float(v), 4) for v in p],
            "camera_quat": [round(float(v), 5) for v in geo.matrix_to_quat(R)],
            "tool_position": [round(float(v), 4) for v in pos],
            "tool_quat": [round(float(v), 5) for v in quat],
            "wrist_box": None,
        }
        cam = self._scanner.camera()
        if cam is not None:
            box = itm.project_box(
                item, self._front, geo.invert_transform(geo.make_transform(R, p)), cam[0]
            )
            out["wrist_box"] = None if box is None else [round(v, 1) for v in box]
        return out

    def home(self) -> None:
        self._push_world("home")
        for attempt in (1, 2):
            self._base_ok()
            if self._arm.go_to_preset(self.home_preset):
                self._at = None
                return
            why = str(self._arm.last_error)
            if attempt == 2 or not self._unwind_if(why):
                raise refused(f"going home ({self.home_preset}): {why}")
