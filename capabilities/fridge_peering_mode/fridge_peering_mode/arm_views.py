"""Shelf view's views (shelf_view.Views) and the SAM 3 scanner.

    PanViews  option (b) of docs/shelf_view.md, the default (row_views "pan"): the arm stays where
              the scan ended; a row's view is a crop of the scan image that shows it best, centred
              on the selected item (pan.py). A flick only changes the crop (R1).
    ArmViews  option (a) (row_views "move"): the arm moves the camera to each row.

Both scan, grab and go home by the same arm moves. Every move is cuRobo's (plan_to_pose /
plan_to_joints, with the fridge's carcass and open door in its world: obstacles.py on the held
front), executed by the driver as planned (execute_joint_trajectory at arm.go_to_speed_scale).
The camera's optical frame (camera_frame) is what is placed, level and upright (poses.py); the
tool frame's goal is that pose times the rigid camera -> tool transform (TF driver_ee_frame ->
camera_frame, plus arm.tool_z).

    scan      first the overview: one view that sees the shelves (scan_overview_span_m of the
              front's height, all its width) from the first of scan_overview_standoffs_m that is
              far enough (pan.overview_standoffs) and plans; when none does, one view per
              scan_heights. A view: the first (height offset, standoff) candidate that plans
              (poses.scan_candidates), executed; scan_settle_s, then one SAM 3 detect. A start
              inside cuRobo's joint-limit margin is first turned out of it (unwind_limits: a slow
              direct joint move, not collision-checked, at most unwind_max_rad). An item cut by
              the image's edge in one view that lies in an item seen whole in another is that
              item, not a second one (items.part_of). Each detect's colour image is kept, with
              the camera's pose, as a pan.Still.
    prepare   (b) each row's still (pan.best). (a) every row's view planned now, so a flick only
              executes (R1): the first row from where the scan ended, then outward row by row
              from its neighbour, and back (plan_to_joints to the neighbour's planned joints). A
              row whose plan fails is reported (shelf_view drops it).
    show_row  (b) nothing moves. (a) executes the planned move from the row shown; if the arm is
              not where that plan starts, or there is none (rows changed), it plans one now.
    view      (b) the row's still and the crop on the selected item. (a) none: the live feed.
    grab      the camera level and centred on the item, grab_standoff_m from its face (None
              when cuRobo can't plan it: nothing moved).
    home      go_to_preset(home_preset).
    redetect  (a) a SAM 3 detect from the row's view, in a thread; the session drops what it
              misses. (b) none: the arm has not moved since the scan's detect.

Scanner: one SAM 3 Detect (item_prompts, each prompt's item class in item_prompt_classes) on the
wrist colour image; each mask on the median of the scan_depth_frames wrist depth frames nearest
its stamp (aligned to colour), put in S by TF at that stamp; items.py places, filters (inside the
fridge body) and merges them.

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
from . import handle_label, pan, poses, shelf_grab
from . import items as itm
from . import level as lvl
from . import lookat_cache as lc
from . import lookat_early as le
from . import twitch as tw
from .body_layers import densify
from .move_guard import START_TOL_RAD as GUARD_START_TOL_RAD
from .obstacles import curobo_guard_boxes, fridge_boxes
from .safe_cb import safe_callback

SAM3_WAIT_S = 2.0  # for the service to be there
SAM3_TIMEOUT_S = 10.0  # one detect (~0.4-0.9 s on the Orin, plus the next frame)
SYNC_S = 0.1  # a depth frame within this of the mask's stamp is its depth
# the scan image: SAM 3's own frame (its masks' stamp: it copies the frame's header), else the
# nearest colour frame within this (logged; 10 Hz frames come with 0.4-0.5 s gaps in the twin)
COLOR_SYNC_S = 0.25
START_TOL_RAD = 0.03  # a planned move whose start is further than this from the joints: replanned
# cuRobo's refusal to plan from a start inside its joint-limit margin, one match per joint
LIMIT_MARGIN = re.compile(
    r"arm_joint_(\d+) is [-\d.]+ rad from its position limit \[\s*([-\d.]+),\s*([-\d.]+)\]"
    r",? inside joint_limit_margin_rad ([\d.]+)"
)
UNWIND_SPEED = 0.1  # rad/s, average joint speed of an unwind (min-jerk: peak ~1.9x)
UNWIND_POINTS = 25
MAX_PATH_TURN_RAD = math.pi  # no move sent turns a joint further than this (a wrapped reading)
CAPTURE_FRAMES = 30  # depth frames kept from the start of a SAM 3 call (~1 s at 30 Hz)
COLOR_FRAMES = 15  # colour frames kept, the same way (~1.5 s at 10 Hz)
CAMERA_INFO_WAIT_S = 2.0
# the look-at scan's phases, logged in one line: its own laps, then detect's parts
LAPS = ("setup", "world", "plan", "move", "settle", "detect")
DETECT_TIMES = ("sam3_wait", "capture", "depth", "items")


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
    if float(np.max(np.abs(delta))) > MAX_PATH_TURN_RAD:
        return False, f"a joint would turn {math.degrees(float(np.max(np.abs(delta)))):.0f} deg"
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


def _on_image(box, still) -> bool:
    return box[2] > 0 and box[3] > 0 and box[0] < still.width and box[1] < still.height


def save_refine(dirpath, item, found, got, why, still, expected, log) -> None:
    """The last look on disk when `dirpath` is set (grab_refine_debug_dir): <stamp>_<item>.png, the
    colour frame with every detection's box (green: the one taken, white: the others) and where
    the item was expected (yellow), and .json with the same numbers. Never raises."""
    if not dirpath:
        return
    try:
        import json
        import os

        import cv2

        from .shelf_io import image_array

        os.makedirs(dirpath, exist_ok=True)
        stem = os.path.join(dirpath, f"{time.strftime('%Y%m%d-%H%M%S')}_{item.item_id}")
        dets = [
            {
                "cls": f.cls,
                "score": round(float(f.score), 3),
                "center": [round(float(v), 4) for v in f.center],
                "box": [round(float(v), 1) for v in f.box],
            }
            for f in (found or [])
        ]
        record = {
            "item": item.to_dict(),
            "taken": None if got is None else got.to_dict(),
            "why": why,
            "expected_box_px": None if expected is None else [round(v, 1) for v in expected],
            "detections": dets,
        }
        with open(stem + ".json", "w") as fh:
            json.dump(record, fh, indent=1)
        if still is not None:
            img, bgr = image_array(still.image)
            if img is not None:
                # a writable copy: image_array's is a read-only view of the message (twin 12-08:
                # OpenCV refused to draw on it)
                img = np.array(img if img.ndim == 3 else np.dstack([img] * 3), copy=True)
                if not bgr:
                    img = np.ascontiguousarray(img[:, :, ::-1])

                def rect(b, colour, t=2):
                    p0 = (int(round(b[0])), int(round(b[1])))
                    p1 = (int(round(b[2])), int(round(b[3])))
                    cv2.rectangle(img, p0, p1, colour, t)

                for f in found or []:
                    taken = got is not None and np.allclose(f.center, got.center)
                    rect(f.box, (0, 200, 0) if taken else (255, 255, 255), 3 if taken else 1)
                    cv2.putText(
                        img,
                        f"{f.cls} {f.score:.2f}",
                        (int(f.box[0]), int(f.box[1]) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                    )
                if expected is not None:
                    rect(expected, (0, 220, 255), 2)
                cv2.imwrite(stem + ".png", img)
        log.info(f"grab: the last look saved to {stem}.json / .png")
    except Exception as exc:  # noqa: BLE001 -- debugging aid only
        log.warning(f"grab: the last look not saved ({exc!r})")


BACK_WALL_TRUST_M = 0.02  # the measured back wall further than this from the model's: used
BACK_WALL_CAP_M = 0.08  # at most this far from the model's


def apply_back_wall(cfg, measured, log) -> dict:
    """cfg with the back wall the look-at measured (items.back_wall_depth's (wall, points, why)):
    logged beside the model's; further than BACK_WALL_TRUST_M from it, obstacle_body_depth_m moved
    to it (at most BACK_WALL_CAP_M) for every box from now on (the aim, the line, the grab, the
    way back). Measured, it is marked (back_wall_measured_m): shelf_grab.back_wall_fit then moves
    nothing. A new dict: the node's cfg is not touched."""
    if "obstacle_body_depth_m" not in cfg:  # no fridge model to correct
        return cfg
    depth, wall = float(cfg["obstacle_body_depth_m"]), float(cfg["obstacle_wall_m"])
    inner = depth - wall
    face, points, why = measured if measured is not None else (None, 0, "no detect with depth")
    if face is None:
        log.warning(f"back wall: not measured ({why}): the model's face {inner:.3f} m in")
        return cfg
    diff = face - inner
    use = (
        inner
        if abs(diff) <= BACK_WALL_TRUST_M
        else inner + max(-BACK_WALL_CAP_M, min(BACK_WALL_CAP_M, diff))
    )
    log.info(
        f"back wall: measured face {face:.3f} m in ({points} points), the model's {inner:.3f} "
        f"({diff * 100:+.1f} cm): "
        + (
            "the model kept (within 2 cm)"
            if use == inner
            else f"using {use:.3f}" + (" (capped at 8 cm)" if abs(diff) > BACK_WALL_CAP_M else "")
        )
    )
    return {
        **cfg,
        "obstacle_body_depth_m": use + wall,
        "back_wall_measured_m": face,
        "back_wall_model_depth_m": depth,
    }


# the front's slide when an item lies outside it (ArmViews._slide_front), m
SLIDE_GAP_M, SLIDE_MIN_GAP_M, SLIDE_MAX_M = 0.06, 0.02, 0.20


class Scanner:
    """SAM 3's items on the wrist camera. Make it inside execute(): its subscriptions are the
    action's."""

    def __init__(self, engine, cfg, sam3_client, tf, front, log, cancelled=lambda: False):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image

        self._sam3, self._tf, self._front, self._log = sam3_client, tf, front, log
        self.prompts = [str(p) for p in cfg["item_prompts"]]
        self.classes = dict(
            zip(self.prompts, (str(c) for c in cfg["item_prompt_classes"]), strict=True)
        )
        self.depth_frames = int(cfg["scan_depth_frames"])
        self.color_topic = cfg["wrist_color_topic"]
        self.threshold = float(cfg["item_sam3_threshold"])
        self.z_range = [float(v) for v in cfg["item_depth_range_m"]]
        self.erode = int(cfg["item_mask_erode_px"])
        self.min_depth = float(cfg["item_min_depth_m"])
        self.margin = float(cfg["item_outside_margin_m"])
        self.merge_m = float(cfg["item_merge_m"])
        # a can's true size (items.item_from_points): its axis half that behind its face
        self.nominal = {
            "can": (float(cfg["item_can_diameter_m"]), float(cfg["item_can_min_height_m"]))
        }
        self.topics = (cfg["wrist_depth_topic"], cfg["wrist_camera_info_topic"])
        self._lock = threading.Lock()
        self._depths = deque(maxlen=120)  # ~4 s at 30 Hz (covers gen_1_5's 0.6-0.9 s TF lag)
        self._colors = deque(maxlen=90)  # ~3-9 s at 10-30 Hz
        # SAM 3 segments the NEXT colour frame after the call, but may answer seconds later
        # (its first call after start-up): the first frames that follow a call are kept here
        self._capture, self._capture_colors = [], []
        self._cancelled = cancelled
        self._info = None
        self.times = {}  # the last detect's phases (s): sam3_wait, capture, depth, items
        self.back_wall = None  # the last detect's items.back_wall_depth (wall, points, why)
        sub, qos = engine.create_action_subscription, qos_profile_sensor_data
        sub(Image, self.topics[0], safe_callback(self._on_depth, log, "scanner.depth"), qos)
        sub(CameraInfo, self.topics[1], safe_callback(self._on_info, log, "scanner.info"), qos)
        sub(Image, self.color_topic, safe_callback(self._on_color, log, "scanner.color"), qos)

    def _on_depth(self, msg) -> None:  # on the executor: must never block
        with self._lock:
            self._depths.append(msg)
            if len(self._capture) < CAPTURE_FRAMES:
                self._capture.append(msg)

    def _on_color(self, msg) -> None:
        with self._lock:
            self._colors.append(msg)
            if len(self._capture_colors) < COLOR_FRAMES:
                self._capture_colors.append(msg)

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

    def _call(self, prompts=None, threshold=None):
        """(ObjectDetections, '') from one SAM 3 Detect (the scan's prompts and threshold unless
        given), or (None, why)."""
        if not self._sam3.wait_for_service(timeout_sec=SAM3_WAIT_S):
            return None, f"no SAM 3 service {self._sam3.srv_name} (is the sam3 node up?)"
        req = self._sam3.srv_type.Request(
            prompts=list(self.prompts if prompts is None else prompts),
            image_topic=self.color_topic,
            score_threshold=self.threshold if threshold is None else float(threshold),
        )
        with self._lock:
            self._capture, self._capture_colors = [], []
        done, fut = threading.Event(), self._sam3.call_async(req)
        fut.add_done_callback(safe_callback(lambda _: done.set(), self._log, "scanner.sam3_done"))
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

    def segment(self, prompts, threshold):
        """(cup_grab.WristLook, '') from one SAM 3 Detect on `prompts` where the arm is (the cup's
        handle at the last look: drinking's prompts), or (None, why): its masks, the median of
        the depth frames paired with its image, both cameras' intrinsics, the camera's pose."""
        from tf2_ros import TransformException

        from .cup_grab import WristLook

        dets, why = self._call([str(p) for p in prompts], float(threshold))
        if dets is None:
            return None, why
        t = itm_stamp_ns(dets.header.stamp)
        with self._lock:
            info = self._info
            depths = self._nearest(
                {id(m): m for m in [*self._depths, *self._capture]}.values(), t, self.depth_frames
            )
        if info is None:
            return None, f"no wrist camera_info on {self.topics[1]}"
        if not depths:
            return (
                None,
                f"no wrist depth frame within {SYNC_S}s of SAM 3's image on {self.topics[0]}",
            )
        try:
            T_S_cam = self._pose_at(dets.header.frame_id, dets.header.stamp)
        except TransformException as exc:
            return None, f"no TF {rammp_arm.FRAME} -> {dets.header.frame_id} ({exc})"
        depth = itm.median_depth([itm.depth_metres(m) for m in depths])
        li = dets.label_image
        objs = [o for o in dets.objects if o.mask_id > 0]
        if objs and (li.width and li.height):
            labels = itm.image_array(li)
        else:
            labels = np.zeros((int(info.height), int(info.width)), dtype=np.uint16)
            objs = []
        K0 = np.asarray(info.k, dtype=float).reshape(3, 3)

        def scaled(shape):
            K = K0.copy()
            K[0, :] *= shape[1] / float(info.width)
            K[1, :] *= shape[0] / float(info.height)
            return K

        found = [(int(o.mask_id), str(o.perception_class), float(o.score),
                  tuple(float(v) for v in o.box)) for o in objs]  # fmt: skip
        self._log.info(
            f"grab: SAM 3 on {', '.join(prompts)}: "
            + (", ".join(f"{c} {s:.2f}" for _, c, s, _ in found) or "nothing")
        )
        return WristLook(
            labels, found, depth, scaled(labels.shape), scaled(depth.shape), T_S_cam
        ), ""

    def detect(self):
        """(items in S inside the fridge, merged, no ids yet; '') from one detect, or (None,
        why)."""
        whole, cut, why, _ = self.detect_parts()
        if whole is None:
            return None, why
        return itm.merge(whole + cut, self.merge_m), ""

    def _nearest(self, frames, t, n, tol=SYNC_S):
        """The n frames of `frames` nearest stamp t (ns) within `tol` s, nearest first."""
        near = sorted(frames, key=lambda m: abs(itm_stamp_ns(m.header.stamp) - t))[:n]
        return [m for m in near if abs(itm_stamp_ns(m.header.stamp) - t) * 1e-9 <= tol]

    def detect_parts(self):
        """detect()'s items split, and the image they were seen on: (seen whole, cut by the
        image's edge, '', pan.Still or None) or (None, None, why, None)."""
        from tf2_ros import TransformException

        self.times = {}
        t0 = time.monotonic()
        dets, why = self._call()
        self.times["sam3_wait"] = time.monotonic() - t0
        if dets is None:
            return None, None, why, None
        t0 = time.monotonic()
        t = itm_stamp_ns(dets.header.stamp)
        with self._lock:
            info = self._info
            depths = self._nearest(
                {id(m): m for m in [*self._depths, *self._capture]}.values(), t, self.depth_frames
            )
            all_colors = {id(m): m for m in [*self._colors, *self._capture_colors]}.values()
            colors = self._nearest(all_colors, t, 1, COLOR_SYNC_S)
            n_colors = len(all_colors)
        if info is None:
            return None, None, f"no wrist camera_info on {self.topics[1]}", None
        try:
            T_S_cam = self._pose_at(dets.header.frame_id, dets.header.stamp)
        except TransformException as exc:
            why = f"no TF {rammp_arm.FRAME} -> {dets.header.frame_id} ({exc})"
            return None, None, why, None
        still = None
        if colors:
            c = colors[0]
            tc = itm_stamp_ns(c.header.stamp)
            T_S_c = T_S_cam
            if tc != t:  # not SAM 3's own frame: the nearest, at its own pose
                self._log.warning(
                    f"scan: SAM 3's frame not among the {n_colors} colour frames kept: the scan "
                    f"image is the nearest, {(tc - t) * 1e-6:+.0f} ms from it"
                )
                try:
                    T_S_c = self._pose_at(c.header.frame_id, c.header.stamp)
                except TransformException:
                    pass  # SAM 3's (the arm is still at a scan view)
            Kc = np.asarray(info.k, dtype=float).reshape(3, 3).copy()
            Kc[0, :] *= c.width / float(info.width or c.width)
            Kc[1, :] *= c.height / float(info.height or c.height)
            still = pan.Still(c, geo.invert_transform(T_S_c), Kc, int(c.width), int(c.height), tc)
        else:
            self._log.warning(
                f"scan: no colour frame within {COLOR_SYNC_S:g} s of SAM 3's frame among the "
                f"{n_colors} kept on {self.color_topic}: no scan image"
            )
        li = dets.label_image
        objs = [o for o in dets.objects if o.mask_id > 0]
        if not objs:
            return [], [], "", still
        if not (li.width and li.height):
            return None, None, "SAM 3 sent no mask", None
        if not depths:
            why = f"no wrist depth frame within {SYNC_S}s of SAM 3's image on {self.topics[0]}"
            return None, None, why, None
        gaps = [(itm_stamp_ns(m.header.stamp) - t) * 1e-6 for m in depths]
        self._log.info(
            f"scan: {len(depths)} depth frame(s) paired with SAM 3's, {min(gaps):+.0f} to "
            f"{max(gaps):+.0f} ms from it (within {SYNC_S * 1000:.0f} ms)"
        )
        self.times["capture"] = time.monotonic() - t0
        t0 = time.monotonic()
        depth = itm.median_depth([itm.depth_metres(m) for m in depths])
        self.times["depth"] = time.monotonic() - t0
        t0 = time.monotonic()
        K = np.asarray(info.k, dtype=float).reshape(3, 3).copy()
        K[0, :] *= depth.shape[1] / float(info.width)
        K[1, :] *= depth.shape[0] / float(info.height)
        labels = itm.image_array(li)
        try:
            self.back_wall = itm.back_wall_depth(depth, labels, K, T_S_cam, self._front)
        except Exception as exc:  # noqa: BLE001 -- the model's wall stands
            self.back_wall = (None, 0, f"failed: {exc!r}")
        self.times["wall"] = time.monotonic() - t0
        t0 = time.monotonic()
        dets_all = [
            (
                o.mask_id,
                self.classes.get(o.perception_class, o.perception_class),
                float(o.score),
                tuple(float(v) for v in o.box),
            )
            for o in objs
        ]
        # one object seen under two prompts (a cup and a mug): the higher score's only
        dets_all, covered = itm.drop_covered(dets_all, labels)
        if covered:
            self._log.debug(
                "scan: covered by a higher-scored detection: "
                + ", ".join(f"{c[1]} {c[2]:.2f} (mask {c[0]})" for c in covered)
            )
        self.last_capture = (depth, K, T_S_cam, labels, dets_all, t, still)
        out = []
        for cut in (False, True):  # boxes are on the source (colour) image
            group = [
                d
                for d in dets_all
                if itm.cut_by_edge(d[3], int(info.width), int(info.height)) == cut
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
                nominal=self.nominal,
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
        self.times["items"] = time.monotonic() - t0
        return out[0], out[1], "", still

    def add_object_from_box(self, x0: float, y0: float, x1: float, y1: float) -> tuple[list, str]:
        """Identify and 3D-locate a missed object inside user-tapped box [x0, y0, x1, y1] (source
        colour px) by checking existing SAM 3 masks, re-running SAM 3 at low threshold (0.15), and
        falling back to foreground depth clustering inside the box."""
        cap = getattr(self, "last_capture", None)
        if cap is None:
            return [], "no scan frame available"
        depth, K, T_S_cam, labels, dets_all, stamp_ns, still = cap
        src_w = float(getattr(still, "width", 0) or labels.shape[1])
        src_h = float(getattr(still, "height", 0) or labels.shape[0])

        def _box_for(shape):
            th, tw = int(shape[0]), int(shape[1])
            sx, sy = tw / max(src_w, 1.0), th / max(src_h, 1.0)
            ux0 = max(0, min(tw - 2, int(round(min(x0, x1) * sx))))
            ux1 = max(ux0 + 2, min(tw, int(round(max(x0, x1) * sx))))
            uy0 = max(0, min(th - 2, int(round(min(y0, y1) * sy))))
            uy1 = max(uy0 + 2, min(th, int(round(max(y0, y1) * sy))))
            return ux0, uy0, ux1, uy1

        def best_overlap(lbl_img, dets):
            if lbl_img is None or getattr(lbl_img, "ndim", 0) < 2:
                return None
            lx0, ly0, lx1, ly1 = _box_for(lbl_img.shape)
            l_area = float((lx1 - lx0) * (ly1 - ly0))
            l_mask = np.zeros(lbl_img.shape[:2], dtype=bool)
            l_mask[ly0:ly1, lx0:lx1] = True
            best, best_score = None, 0.0
            for d in dets or ():
                mid = int(d[0])
                m = lbl_img == mid
                m_area = float(np.sum(m))
                if m_area < 25:
                    continue
                inter = float(np.sum(m & l_mask))
                if inter <= 0:
                    continue
                overlap = inter / min(m_area, l_area)
                if overlap > best_score and overlap >= 0.20:
                    best_score, best = overlap, (lbl_img, d, m)
            return best

        hit = best_overlap(labels, dets_all)
        src_note = "cached SAM 3 mask"
        if hit is None:
            try:
                seg, _why = self.segment(list(self.prompts), 0.15)
            except Exception:  # noqa: BLE001
                seg = None
            if seg is not None:
                seg_dets = [
                    (
                        d[0],
                        self.classes.get(d[1], d[1]),
                        float(d[2]),
                        tuple(float(v) for v in d[3]),
                    )
                    for d in (seg.dets or ())
                ]
                hit = best_overlap(np.asarray(seg.labels), seg_dets)
                if hit is not None:
                    depth = np.asarray(seg.depth_m, dtype=float)
                    K = np.asarray(seg.K_depth, dtype=float)
                    T_S_cam = np.asarray(seg.T_S_cam, dtype=float)
                    src_note = "low-threshold SAM 3"

        z_wide = (min(0.1, float(self.z_range[0])), max(2.2, float(self.z_range[1])))
        if hit is not None:
            use_lbl, det, _m = hit
            found, notes = itm.items_from_masks(
                use_lbl,
                [det],
                depth,
                K,
                T_S_cam,
                self._front,
                erode_px=1,
                z_range=z_wide,
                stamp_ns=stamp_ns,
                nominal=self.nominal,
            )
            if found:
                return found, f"identified {found[0].cls} via {src_note}"
            self._log.info(f"add_object: {src_note} mask had no 3D fit ({notes}); trying depth box")

        # Fallback: foreground depth cluster inside the user's box (scaled to depth image shape)
        h, w = depth.shape[:2]
        bx0, by0, bx1, by1 = _box_for(depth.shape)
        roi_d = depth[by0:by1, bx0:bx1]
        valid = np.isfinite(roi_d) & (roi_d >= z_wide[0]) & (roi_d <= z_wide[1])
        if int(np.sum(valid)) < 15:
            return [], "no valid depth points inside the selected box"
        z_fg = float(np.percentile(roi_d[valid], 35))
        fg_mask = np.zeros((h, w), dtype=np.uint8)
        roi_fg = valid & (np.abs(roi_d - z_fg) <= 0.08)
        fg_mask[by0:by1, bx0:bx1] = roi_fg.astype(np.uint8)
        # Estimate 3D width to classify container vs can/cup
        w_m = (bx1 - bx0) * z_fg / max(float(K[0, 0]), 1.0)
        h_m = (by1 - by0) * z_fg / max(float(K[1, 1]), 1.0)
        guess_cls = "food container" if w_m >= 0.105 else ("can" if h_m <= 0.145 else "cup")
        det = (
            1,
            guess_cls,
            0.99,
            (
                float(min(x0, x1)),
                float(min(y0, y1)),
                float(max(x0, x1)),
                float(max(y0, y1)),
            ),
        )
        found, notes = itm.items_from_masks(
            fg_mask,
            [det],
            depth,
            K,
            T_S_cam,
            self._front,
            erode_px=0,
            z_range=z_wide,
            stamp_ns=stamp_ns,
            nominal=self.nominal,
        )
        if not found:
            return [], f"could not locate 3D object in box ({'; '.join(notes)})"
        return found, f"added {found[0].cls} from box depth ({w_m * 100:.0f}x{h_m * 100:.0f} cm)"


MODEL_DIR = "/tmp/fpm_model"  # the scan's model, for debugging (_dump_model)


def itm_stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _place(i) -> str:
    return f"{i.cls} {i.score:.2f} ({i.depth:+.2f}, {i.lateral:+.2f}, {i.height:+.2f})"


# ------------------------------------------------------------------ the views


class _ArmMoves:
    """What both Views do by arm moves: the scan, the grab and home. Make it inside execute()."""

    moves_arm = True

    def __init__(self, engine, ctx, cfg, front, scanner, world, tf, base_ok, lookat_target=None):
        self._arm, self._ctx, self._log = engine.arm, ctx, engine.get_logger()
        self._engine = engine  # the grab strategies' calls to other engines (strategies.make deps)
        self._front, self._scanner, self._world, self._tf = front, scanner, world, tf
        self._base_ok = base_ok  # raises when the base is no longer ours
        c = cfg
        self._cfg = c
        # scan_mode "lookat": (target in S, where it came from) the wrist camera turns to first
        self.scan_mode = c.get("scan_mode", "views")
        self.lookat_target = lookat_target
        self.lookat_max_shift = float(c.get("lookat_max_shift_m", 0.10))
        self.lookat_speed = float(c.get("lookat_speed", 0.5))
        self.lookat_joint_speed = float(c.get("lookat_joint_speed_rad_s", 0.0))
        self.curobo_speed = float(c.get("curobo_speed_scale", rammp_arm.GO_TO_SPEED_SCALE))
        self.lookat_max_joint = math.radians(float(c.get("lookat_max_joint_deg", 90.0)))
        self.grab_execute = bool(c.get("grab_execute", True))
        self.lookat_home_tol = math.radians(float(c.get("lookat_home_tol_deg", 3.0)))
        self.lookat_backoff = float(c.get("lookat_backoff_m", 0.10))
        home = [float(v) for v in c.get("home_joints_rad", [])]
        self.home_joints = np.asarray(home) if len(home) == len(rammp_arm.JOINTS) else None
        self.lookat_ranked = []  # the guarded look-at's goals, ranked (_lookat_attempts)
        self.lookat_chosen = None  # ... and the one it went to (level.Goal)
        seed = [float(v) for v in c.get("lookat_seed_joints_rad", [])]
        self.lookat_seed = np.asarray(seed) if len(seed) == len(rammp_arm.JOINTS) else None
        self.home_tol = math.radians(float(c.get("home_tol_deg", 2.0)))
        self._lookat_start = None  # the joints before the look-at
        self._lookat_plan = None  # the look-at trajectory executed (home runs it in reverse)
        self.lookat_level = bool(c.get("lookat_level", False))  # level.py: no camera roll
        # lookat_cache.py: the guarded look-at's trajectory kept on the node for the next run
        self.lookat_cache_on = bool(c.get("lookat_cache", True))
        self.lookat_cache_tol_m = float(c.get("lookat_cache_tol_m", lc.TOL_M))
        self.lookat_cache_tol = math.radians(float(c.get("lookat_cache_tol_deg", lc.TOL_DEG)))
        held = getattr(engine, "fpm_lookat_cache", None)
        self._lookat_cache = held if isinstance(held, lc.Cache) else None
        early = getattr(engine, "fpm_lookat_early", None)  # sent at the front's capture
        self._early = early if isinstance(early, le.Early) else None
        self._lookat_k = None  # the candidate the look-at went to (lookat_candidates' index)
        self.pan_twitch = bool(c.get("pan_twitch", False))  # twitch.py
        self._level = self._twitch = None
        self.driver_ee_frame, self.camera_frame = c["driver_ee_frame"], c["camera_frame"]
        self.static_tf_timeout_s = float(c["static_tf_timeout_s"])
        self.overview_standoffs = [float(v) for v in c["scan_overview_standoffs_m"]]
        self.overview_span = float(c["scan_overview_span_m"])
        self.overview_inset = float(c["scan_overview_inset_m"])
        self.overview_down = float(c["scan_overview_down"])
        self.scan_heights = [float(v) for v in c["scan_heights"]]
        self.scan_across = float(c["scan_across"])
        self.scan_standoffs = [float(v) for v in c["scan_standoffs_m"]]
        self.scan_offsets = [float(v) for v in c["scan_height_offsets_m"]]
        self.settle_s = float(c["scan_settle_s"])
        self.grab_standoff = float(c["grab_standoff_m"])
        self.home_preset = c["home_preset"]
        self.unwind = bool(c["unwind_limits"])
        self.unwind_extra = float(c["unwind_extra_rad"])
        self.unwind_max = float(c["unwind_max_rad"])
        self._T_cam_G = None
        self._at = None  # the row shown (None: the scan's end)
        self._looked = 0  # scan views detected in
        self._rows = []  # the rows prepared (grab_mode "grasp": the shelf over the item)
        self.grab_why = ""  # why the last grab() or refine_item() returned None
        self.stills = []  # pan.Still of every scan view detected in, in order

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
        if self.scan_mode == "lookat" and (self.lookat_level or self.pan_twitch):
            self._level = self._level or lvl.make(self._arm, self._T_cam_G, T_W_G[2, 3], self._log)
        self._log.info(
            f"shelf view: the tool frame is {np.linalg.norm(self._T_cam_G[:3, 3]):.3f} m from "
            f"{self.camera_frame}"
        )

    def _fov(self):
        """(hfov, vfov) of the wrist colour camera (camera_info); refused without one."""
        deadline = time.monotonic() + CAMERA_INFO_WAIT_S
        while (cam := self._scanner.camera()) is None:
            if time.monotonic() > deadline:
                raise refused(f"no wrist camera_info on {self._scanner.topics[1]}")
            self._ctx.checkpoint()
            time.sleep(0.05)
        return poses.fov(*cam)

    def tool_goal(self, q_front):
        """(position, quat) of the tool frame that puts the camera level at front coordinates
        q_front."""
        p, R = poses.camera_pose(self._front, q_front)
        T = geo.make_transform(R, p) @ self._T_cam_G
        return T[:3, 3], geo.matrix_to_quat(T[:3, :3])

    def _push_world(self, label: str) -> None:
        """The fridge's boxes + cuRobo guard boxes in cuRobo's world before a plan; refused,
        nothing is planned (the views run inside the fridge's opening)."""
        if self._world is not None and not self._world.push(
            fridge_boxes(self._front, self._cfg) + curobo_guard_boxes(self._front, self._cfg),
            label,
        ):
            raise refused(f"{label}: cuRobo did not take the fridge's collision boxes")

    def _plan_pose(self, q_front, start):
        pos, quat = self.tool_goal(q_front)
        return self._arm.plan_to_pose(pos, quat, start)

    def _execute(self, plan, label: str, speed_scale=None, monitor=None, gripper=None):
        """Run a cuRobo plan on the driver (at speed_scale, default arm.go_to_speed_scale). Seconds
        from the call to the first feedback of the moving arm (None if none came). Raises
        EngineError on a failure. `monitor`: polled while it runs (arm.execute_joint_trajectory's);
        true stops the arm where it is, and that is no failure."""
        turn = path_turn(plan.q)
        if turn > MAX_PATH_TURN_RAD:
            raise refused(
                f"{label}: a joint would turn {math.degrees(turn):.0f} deg in one move "
                f"(more than {math.degrees(MAX_PATH_TURN_RAD):.0f})"
            )
        self._base_ok()
        self._ctx.checkpoint()
        first = []

        def feedback(_):
            if not first:
                first.append(time.monotonic())

        stopped = []
        extra = {}
        if monitor is not None:

            def watch():
                if monitor():
                    stopped.append(time.monotonic())
                    return True
                return False

            extra["monitor"] = watch
        if gripper is not None:
            extra["gripper"] = gripper
        t0 = time.monotonic()
        with self._label("plan", label):
            res = self._arm.execute_joint_trajectory(
                list(rammp_arm.JOINTS),
                [(float(t), q, qd) for t, q, qd in zip(plan.t, plan.q, plan.qd, strict=True)],
                speed_scale=max(0.01, self.curobo_speed if speed_scale is None else speed_scale),
                feedback=feedback,
                **extra,
            )
        if res.error_code != 0 and not stopped:
            raise refused(f"{label}: {res.error_string or f'driver error {res.error_code}'}")
        return (first[0] - t0) if first else None

    @property
    def guarded(self) -> bool:
        """The arm is a move_guard.GuardedArm (the approach): every move body-checked, no cuRobo
        free IK, no driver-planned preset."""
        return hasattr(self._arm, "check_path")

    def _label(self, kind, label):
        """The guard's log label for the moves sent inside (an outer one, base_follow's, kept)."""
        from contextlib import nullcontext

        lab = getattr(self._arm, "labelled", None)
        return nullcontext() if lab is None else lab(kind, label, keep=True)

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

    # ------------------------------------------------------------------ the scan

    def _dump_model(self, found, stem=None) -> None:
        """Alex 12-09 ("visualize the can and fridge model ... I suspect its very different from
        the real one"): the front, the fridge's boxes, the items, each can's grasp point and the
        scan's colour still with its camera pose, to MODEL_DIR/<stamp>.json / .png (`stem`: to
        <stem>.json / .png instead: a failure's bundle, pipeline.py)."""
        import json
        import os

        import cv2

        from . import shelf_grab
        from .obstacles import fridge_boxes
        from .shelf_io import image_array

        self._last_found = list(found)  # a failure's bundle records them again
        if stem is None:
            os.makedirs(MODEL_DIR, exist_ok=True)
            stem = os.path.join(MODEL_DIR, time.strftime("%Y%m%d-%H%M%S"))
        cfg = self._cfg
        out = {
            "front": self._front,
            "cfg": {k: cfg[k] for k in cfg if k.startswith(("obstacle_", "door_", "grab_can_"))},
            "boxes": fridge_boxes(self._front, cfg),
            "items": [i.to_dict() for i in found],
            "cans": {
                i.item_id: {
                    "centre": shelf_grab.can_centre(i, self._front, cfg),
                    "point": shelf_grab.can_point(i, self._front, cfg),
                }
                for i in found
                if shelf_grab.route_of(i) == shelf_grab.CAN
            },
        }
        still = self.stills[-1] if self.stills else None
        if still is not None:
            img, bgr = image_array(still.image)
            if img is not None:
                cv2.imwrite(stem + ".png", img if bgr else img[:, :, ::-1])
            out["still"] = {"T_cam_S": still.T_cam_S, "K": still.K, "width": still.width,
                            "height": still.height}  # fmt: skip

        def plain(o):
            try:
                return np.asarray(o, dtype=float).tolist()
            except (TypeError, ValueError):
                return str(o)

        with open(stem + ".json", "w") as fh:
            json.dump(out, fh, default=plain, indent=1)
        self._log.info(f"scan: the model recorded to {stem}.json")

    def scan(self) -> list:
        self._twitch_centre()
        return self._label_handles(self._scan())

    def add_object_from_box(self, x0: float, y0: float, x1: float, y1: float) -> tuple[list, str]:
        """Identify and 3D-locate a user-boxed object from the last scan frame."""
        found, note = self._scanner.add_object_from_box(x0, y0, x1, y1)
        if found:
            found = self._label_handles(found)
        return found, note

    def _label_handles(self, found: list) -> list:
        """The cups with a blue handle beside them in the scan image: the drinking cup
        (handle_label.py; its label on the feed says so). A failure leaves every cup unmarked."""
        try:
            from ramms_ui_tools.ros import image_array

            return handle_label.mark(found, self.stills, self._front, image_array, self._log.info)
        except Exception as exc:  # noqa: BLE001 -- a label only
            self._log.warning(f"scan: the blue handle check failed: {exc!r}")
            return found

    def _scan(self) -> list:
        if self.scan_mode == "lookat":
            found = self._slide_front(self._scan_lookat())
            try:
                self._dump_model(found)
            except Exception as exc:  # noqa: BLE001 -- a debug record only
                self._log.warning(f"scan: the model's record failed: {exc!r}")
            return found
        self.setup()
        self._push_world("scan")
        hfov, vfov = self._fov()
        front = self._front
        shelves = dict(front, height=min(float(front["height"]), self.overview_span))
        standoffs = pan.overview_standoffs(
            shelves, hfov, vfov, self.overview_inset, self.overview_standoffs
        )
        found, cut, why_not, seen = [], [], [], False
        if standoffs:
            cands = poses.scan_candidates(
                front, self.overview_down, self.scan_across, standoffs, self.scan_offsets
            )
            seen = self._scan_view("the overview", cands, 10.0, found, cut, why_not)
        else:
            self._log.info(
                f"scan: no overview: none of scan_overview_standoffs_m "
                f"{self.overview_standoffs} sees {shelves['width']:.2f} x "
                f"{shelves['height']:.2f} m of shelves"
            )
        if not seen:  # no overview: one view per scan height
            n = len(self.scan_heights)
            for k, down in enumerate(self.scan_heights):
                cands = poses.scan_candidates(
                    front, down, self.scan_across, self.scan_standoffs, self.scan_offsets
                )
                label = f"scan view {k + 1} of {n}"
                self._scan_view(label, cands, 10.0 + 40.0 * k / n, found, cut, why_not)
        if not self._looked:  # not an empty fridge: the scan saw nothing at all
            raise refused(f"the scan failed: {why_not[0] if why_not else 'no view'}")
        # an item cut by the image's edge in one view and seen whole in another is that one
        return self._merge_cut(found, cut)

    def _merge_cut(self, found, cut) -> list:
        """found + the cut items not part of one seen whole, merged, with ids."""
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

    # ------------------------------------------------------------------ scan_mode "lookat"

    def _lookat_plan_to(self, cands, target, start):
        """(plan, camera position, '') to the first candidate camera position that cuRobo plans to
        with no joint turning more than lookat_max_joint_deg, or (None, None, why the first
        failed). Guarded (the approach): every candidate's goals ranked together first
        (_lookat_attempts), and tried best first."""
        up = itm.front_basis(self._front)[1][:, 2]
        first_why = ""
        q0 = np.asarray(start, dtype=float)
        lv = self._level if self.lookat_level else None
        poses_k = []
        for k, p in enumerate(cands):
            try:
                R = poses.look_at(p, target, up)
            except ValueError as exc:
                first_why = first_why or str(exc)
                continue
            poses_k.append((k, p, geo.make_transform(R, p)))
        if self.guarded and lv is not None:
            attempts = self._lookat_attempts(lv, poses_k, start)
        else:
            attempts = [(k, p, T, None, True) for k, p, T in poses_k]
        for k, p, T_cam, goals, curobo_ik in attempts:
            self._ctx.checkpoint()
            t0 = time.monotonic()
            plan = lvl.plan_lookat(
                self._arm,
                lv,
                T_cam,
                T_cam @ self._T_cam_G,
                start,
                fridge_boxes(self._front, self._cfg) if lv is not None else (),
                self._lookat_speed_scale(),
                self._log,
                free_ik=not self.guarded,
                seeds=(("home", self.home_joints), ("the known look-at", self.lookat_seed)),
                goals=goals,
                curobo_ik=curobo_ik,
            )
            dt = time.monotonic() - t0
            shift = float(np.linalg.norm(np.asarray(p) - np.asarray(cands[0])))
            if not plan.success:
                why = str(plan.message).strip() or "no plan"
                self._log.info(f"look-at candidate {k} (shift {shift:.2f} m): no plan: {why}")
                first_why = first_why or why
                continue
            q = np.asarray(plan.q, dtype=float)
            turn = float(np.max(np.abs(q - q0))) if q.size else 0.0
            if turn > self.lookat_max_joint:
                why = (
                    f"a joint turns {math.degrees(turn):.0f} deg, more than lookat_max_joint_deg "
                    f"{math.degrees(self.lookat_max_joint):.0f}"
                )
                self._log.info(f"look-at candidate {k} (shift {shift:.2f} m): rejected: {why}")
                first_why = first_why or why
                continue
            self._log.info(
                f"look-at: candidate {k} (camera shift {shift:.2f} m) planned in {dt:.2f} s, "
                f"largest joint turn {math.degrees(turn):.0f} deg"
            )
            self.lookat_chosen = (
                goals[0] if goals else lvl.Goal("cuRobo's IK", q[-1], math.inf, turn, shift)
            )
            self._lookat_k = k
            return plan, p, ""
        return None, None, first_why or "no candidate"

    def _lookat_attempts(self, lv, poses_k, start):
        """The guarded look-at's tries, in order: search shift tiers (0 cm -> 5 cm -> 10 cm)
        incrementally, prioritizing +left and +up within each shifted tier (the directions that
        immediately clear the armrest/forearm on gen_1_5) and yielding on the FIRST roomy local IK
        goal without spending ~7 s ranking all 12 remaining candidates in PyBullet. Non-roomy
        local goals and cuRobo free IK (`curobo_ik=True`) run only if no roomy local goal succeeds."""
        seeds = (("home", self.home_joints), ("the known look-at", self.lookat_seed))
        p0 = np.asarray(poses_k[0][1], dtype=float) if poses_k else None

        def shift_of(p):
            return float(np.linalg.norm(np.asarray(p, dtype=float) - p0))

        # Group candidates by shift tier (0.00 m, 0.05 m, 0.10 m, ...).
        tiers: dict[float, list] = {}
        for c in poses_k:
            sr = lvl.shift_rank(shift_of(c[1]))
            tiers.setdefault(sr, []).append(c)

        # Within a 6-direction shifted tier (poses.lookat_candidates order: -d, +up, -up, +left,
        # -left, +d), try +left (idx 3) and +up (idx 1) first — on gen_1_5 they clear the forearm
        # on the very first check (~0.4 s) instead of scanning all 12 candidates (~7 s).
        def order_tier(part):
            if len(part) == 6:
                return [part[i] for i in (3, 1, 0, 5, 4, 2)]
            return part

        ranked = []
        tried = set()
        for sr in sorted(tiers):
            part = order_tier(tiers[sr]) if sr > 0.0 else tiers[sr]
            for k, p, T in part:
                self._ctx.checkpoint()
                goals, whys = lvl.rank_goals(self._arm, lv, T, start, seeds, shift_of(p))
                for why in whys:
                    self._log.info(f"look-at candidate {k}: {why}: dropped")
                entries = [(g, k, p, T) for g in goals]
                ranked.extend(entries)
                self.lookat_ranked = sorted(ranked, key=lambda r: r[0].key())
                roomy = [r for r in entries if r[0].roomy]
                if roomy:
                    self._log.info(
                        f"look-at: candidate {k} (shift {shift_of(p):.2f} m) has {len(roomy)} "
                        f"roomy goal(s): trying immediately ({lvl.goal_text(roomy[0][0])})"
                    )
                    for g, kk, pp, TT in roomy:
                        tried.add(id(g))
                        yield kk, pp, TT, [g], False

        # Fallback 1: any non-roomy local IK goals that still cleared the guard, best first.
        ranked = sorted(ranked, key=lambda r: r[0].key())
        self.lookat_ranked = ranked
        for g, k, _, _ in ranked[:5]:
            self._log.info(f"look-at: ranked: candidate {k}, {lvl.goal_text(g)}")
        for g, k, p, T in ranked:
            if id(g) not in tried:
                tried.add(id(g))
                yield k, p, T, [g], False

        # Fallback 2: cuRobo free IK (plan_to_pose), smallest shift first.
        for sr in sorted(tiers):
            for k, p, T in tiers[sr]:
                yield k, p, T, [], True

    def _scan_lookat(self) -> list:
        """The look-at scan: turn the wrist camera where it is (at most lookat_max_shift_m from
        it) to look at the fridge, then ONE SAM 3 detect. No other scan move. The trajectory: the
        one kept from the run before when it is still this look-at and passes this run's checks
        (lookat_cache.py, _lookat_cached), else planned (_lookat_plan_to) and kept. Logs the time
        of each phase in one line."""
        times, t = {}, time.monotonic()

        def lap(name):
            nonlocal t
            now = time.monotonic()
            times[name] = times.get(name, 0.0) + now - t
            t = now

        self.setup()
        lap("setup")
        self._push_world("look at the fridge")
        lap("world")
        if self.lookat_target is None:
            raise refused("look at the fridge: no target")
        target, source = self.lookat_target
        target = np.asarray(target, dtype=float)
        cacheable = self._lookat_cacheable()
        boxes = fridge_boxes(self._front, self._cfg) if cacheable else ()
        early, self._early = self._early, None  # the session's first look-at only
        plan = None
        if early is not None and early.decided() not in ("ready", "not sent"):
            plan = self._lookat_early(early, target, cacheable, boxes)
            lap("move")
        p0 = self._lookup(rammp_arm.FRAME, self.camera_frame)[:3, 3]
        if plan is not None:  # the move is done: the camera it started from
            p0 = early.p0
        self._log.info(
            f"look-at: target ({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f}) from {source}; "
            f"camera at ({p0[0]:.3f}, {p0[1]:.3f}, {p0[2]:.3f}), "
            f"{np.linalg.norm(target - p0):.2f} m from it"
        )
        self._ctx.progress("scanning", 10.0, "planning the look at the fridge")
        cands = poses.lookat_candidates(
            p0, target, up=itm.front_basis(self._front)[1][:, 2], max_shift=self.lookat_max_shift
        )
        start = self._arm.raw_joints()
        sent = plan is not None
        if not sent and cacheable:
            plan, _ = self._lookat_cached(cands, target, p0, start, boxes)
        kept = plan is not None
        if kept:
            start = plan.q[0]
        else:
            plan, _, why = self._lookat_plan_to(cands, target, start)
            if plan is None and self._unwind_if(why):
                start = self._arm.raw_joints()
                plan, _, why = self._lookat_plan_to(cands, target, start)
            if plan is None:
                raise refused(f"no plan to look at the fridge ({len(cands)} candidates): {why}")
        lap("plan")
        first_lookat = self._lookat_start is None
        if first_lookat:
            self._lookat_start = np.asarray(start, dtype=float).copy()
        try:
            if not sent:
                self._execute(plan, "look at the fridge", self._lookat_run_scale(plan))
        except EngineError:
            if kept:  # the driver refused it: planned afresh next time
                self._lookat_cache.clear()
            raise
        if first_lookat:
            self._lookat_plan = plan
        if cacheable and not kept:
            self._lookat_keep(plan, target, p0, boxes, times["plan"])
        lap("move")
        set_scan = getattr(self, "_set_scanning", None)
        if callable(set_scan):
            set_scan(True)
        try:
            time.sleep(self.settle_s)
            lap("settle")
            self._ctx.progress("scanning", 30.0, "detecting in the look at the fridge")
            self._scanner.back_wall = None
            got, parts, why, still = self._scanner.detect_parts()
        finally:
            if callable(set_scan):
                set_scan(False)
        lap("detect")
        self._cfg = apply_back_wall(self._cfg, getattr(self._scanner, "back_wall", None), self._log)
        times.update(getattr(self._scanner, "times", {}) or {})
        total = sum(v for k, v in times.items() if k in LAPS)
        self._log.info(
            f"scan times (s): total {total:.2f}: "
            + ", ".join(f"{k} {times[k]:.2f}" for k in (*LAPS, *DETECT_TIMES) if k in times)
        )
        if got is None:
            raise refused(f"the scan failed: {why}")
        self._looked += 1
        if still is not None:
            self.stills.append(still)
        self._log.info(
            f"look-at view: {len(got)} item(s): "
            + ", ".join(_place(i) for i in got)
            + (f"; cut by the image's edge: {', '.join(_place(i) for i in parts)}" if parts else "")
        )
        return self._merge_cut(itm.merge(got, self._scanner.merge_m), parts)

    def _slide_front(self, found: list) -> list:
        """Snorlax 12-09: with the door open the front's lateral came out ~10 cm left, a cup 4.9 cm
        past the right wall and every grab refused. An item outside the interior (the walls
        obstacle_wall_m in from the front's width) proves the lateral wrong: the front slides
        sideways ... run 3: sliding it all took the open door along, onto the arm. Now only the
        wall the item is past moves out (the front widens, at most SLIDE_MAX_M), until that item
        is SLIDE_GAP_M off it; the other side (the door's hinge) stays where it was measured. The
        held front (shared by every user of it) is changed in place, the items' laterals redone."""
        import dataclasses

        f = self._front
        if not found or f is None:
            return found
        inside = float(f["width"]) / 2.0 - float(self._cfg.get("obstacle_wall_m", 0.04))
        lefts = [float(i.lateral) + float(i.size[1]) / 2.0 for i in found]
        rights = [float(i.lateral) - float(i.size[1]) / 2.0 for i in found]
        hi, lo = max(lefts), min(rights)
        if lo >= -inside and hi <= inside:
            return found
        # s: how far the violated wall moves out (+ left, - right); the origin moves half of it
        right = min(0.0, max(lo + inside - SLIDE_GAP_M, -SLIDE_MAX_M))
        left = max(0.0, min(hi - inside + SLIDE_GAP_M, SLIDE_MAX_M))
        s = right + left
        a = itm.front_basis(f)[1][:, 1]
        f["origin"] = np.asarray(f["origin"], dtype=float) + (s / 2.0) * a
        f["width"] = float(f["width"]) + abs(right) + left
        self._log.warning(
            f"front: items reach {lo * 100:+.1f} to {hi * 100:+.1f} cm across, the interior "
            f"+-{inside * 100:.1f}: the right wall out {-right * 100:.1f} cm, the left "
            f"{left * 100:.1f} cm (the front now {f['width']:.2f} m wide; the door's side kept)"
        )
        return [dataclasses.replace(i, lateral=float(i.lateral) - s / 2.0) for i in found]

    def _lookat_early(self, early, target, cacheable, boxes):
        """The look-at sent at the front's capture (lookat_early.py), checked on the measured
        front before the scan uses it: lookat_cache.why_not from where it started. Agrees: waited
        out, its plan returned (nothing planned or sent). Disagrees (or held by the node's quick
        check): held, back to its start by a guarded cuRobo plan, None (the full look-at
        follows). A driver failure: refused, as the look-at's own."""
        why = early.why if early.state == "held" else ""
        plan = None
        if not why and not (cacheable and self._lookat_cache.entry is early.entry):
            why = "the look-at is not the kept one's (not cacheable, or the kept plan changed)"
        if not why:
            cands = poses.lookat_candidates(
                early.p0, target, up=itm.front_basis(self._front)[1][:, 2],
                max_shift=self.lookat_max_shift,
            )  # fmt: skip
            plan, why = self._lookat_cached(
                cands, target, early.p0, early.start_q, boxes, checked=True
            )
        if plan is not None:
            t0 = time.monotonic()
            state = early.wait()
            if state == "done":
                self._log.info(
                    f"look-at early: the measured front agrees; the move sent at the front's "
                    f"capture waited out {time.monotonic() - t0:.2f} s (it took "
                    f"{early.ended_at - early.sent_at:.2f} s)"
                )
                return plan
            if state == "failed":
                self._lookat_cache.clear()
                raise refused(f"look at the fridge: {early.why}")
            why = early.why or state
        early.hold(f"the measured front disagrees: {why}")
        early.wait()
        self._ctx.checkpoint()  # a cancel held it: a cancel
        if early.state == "failed":
            self._lookat_cache.clear()
            raise refused(f"look at the fridge: {early.why}")
        self._log.warning(
            f"look-at early: held ({early.why}): back to where it started, then the full look-at"
        )
        if early.sent and not self._arm.go_to_joint_config(
            early.start_q, label="look-at: back to its start (held)"
        ):
            raise refused(
                f"look at the fridge: held ({early.why}), and no way back to its start: "
                f"{getattr(self._arm, 'last_error', '')}"
            )
        return None

    def _lookat_cached(self, cands, target, p0, start, boxes, checked=False):
        """(the kept look-at's plan, '') (lookat_cache.py; lookat_cache) when it is still this
        look-at (lookat_cache.why_not) and the move guard passes its whole path (measured and
        remembered: the check at send is this one; `checked`: lookat_early's guard checked it
        before it was sent), else (None, why), why logged: the full look-at follows. Nothing
        planned, nothing ranked."""
        e = self._lookat_cache.entry
        if e is None:
            return None, "nothing kept"
        self._ctx.checkpoint()
        t0 = time.monotonic()
        v = lc.why_not(
            e, self._level, start, target, p0, cands, boxes, self._lookat_speed_scale(),
            self.lookat_max_joint, min(self.lookat_home_tol, GUARD_START_TOL_RAD),
            self.lookat_cache_tol_m, self.lookat_cache_tol,
        )  # fmt: skip
        if not v.why and checked:
            v.notes += "; the body check before it was sent"
        elif not v.why:
            self._ctx.checkpoint()
            got = self._arm.guard.measure(np.asarray(e.plan.q, dtype=float), remember=True)
            if not got.ok:
                v = lc.Verdict(f"the move guard refuses its path: {got.why}")
            else:
                v.notes += f"; the body check at {got.points} points"
        dt = time.monotonic() - t0
        if v.why:
            self._log.info(f"look-at: the kept plan not used ({v.why}): the full look-at")
            return None, v.why
        e.uses += 1
        self.lookat_chosen, self.lookat_ranked, self._lookat_k = e.chosen, list(e.ranked), e.k
        self._log.info(
            f"look-at: the kept plan (candidate {e.k}, sent again {e.uses} time(s)) verified in "
            f"{dt:.2f} s: {v.notes}; no goal ranking, no cuRobo (the full plan took "
            f"{e.plan_s:.2f} s)"
        )
        return e.plan, ""

    def _lookat_cacheable(self) -> bool:
        """lookat_cache on, the node's Cache held, and the look-at guarded (a GuardedArm with its
        MoveGuard) and levelled (a Level: the end camera and the tool's clearance)."""
        return bool(
            self.lookat_cache_on
            and self._lookat_cache is not None
            and self.guarded
            and getattr(self._arm, "guard", None) is not None
            and self.lookat_level
            and self._level is not None
        )

    def _lookat_keep(self, plan, target, p0, boxes, plan_s) -> None:
        """Keep the guarded, levelled look-at just sent for the next run (lookat_cache.Entry)."""
        if self._lookat_k is None:
            return
        lv, q = self._level, np.asarray(plan.q, dtype=float)
        self._lookat_cache.entry = lc.Entry(
            plan=type(plan)(
                success=True, message=plan.message, t=np.asarray(plan.t, dtype=float).copy(),
                q=q.copy(), qd=np.asarray(plan.qd, dtype=float).copy(),
            ),
            target=np.asarray(target, dtype=float).copy(),
            p_start=np.asarray(p0, dtype=float).copy(),
            k=int(self._lookat_k),
            boxes=list(boxes),
            clearance_m=float(lv.clearance(densify(q), boxes)[0]),
            speed_scale=self._lookat_speed_scale(),
            chosen=self.lookat_chosen,
            ranked=list(self.lookat_ranked),
            plan_s=float(plan_s),
        )  # fmt: skip

    def _lookat_speed_scale(self) -> float:
        return max(0.01, rammp_arm.GO_TO_SPEED_SCALE * self.lookat_speed)

    def _lookat_run_scale(self, plan) -> float:
        """The speed scale the look-at's move runs at: its largest joint peaking at
        lookat_joint_speed_rad_s (at most the driver's 1.0: the plan's own limits), else (0)
        _lookat_speed_scale's. Logged."""
        base = self._lookat_speed_scale()
        scale, peak = lc.run_scale(plan, self.lookat_joint_speed, base)
        if peak <= 0.0:
            return base
        t = np.asarray(plan.t, dtype=float)
        self._log.info(
            f"look-at: run at speed scale {scale:.3f} ({float(t[-1]) / scale:.1f} s): its largest "
            f"joint peaks at {peak * scale:.2f} rad/s (lookat_joint_speed_rad_s "
            f"{self.lookat_joint_speed:g}; {base:.3f}, {peak * base:.2f} rad/s, at lookat_speed)"
        )
        return scale

    def _scan_view(self, label, cands, pct, found, cut, why_not) -> bool:
        """One scan view: plan, move, settle, detect; its items into found / cut (in place), its
        image into self.stills. False (and why into why_not) when it can't."""
        self._ctx.checkpoint()
        self._ctx.progress("scanning", pct, f"planning {label}")
        plan, why = self._first_plan(cands)
        if plan is None:
            why_not.append(f"no plan to {label}: {why}")
            self._log.warning(
                f"{label} skipped: no plan to any of {len(cands)} candidates; first: {why}"
            )
            return False
        self._execute(plan, label)
        time.sleep(self.settle_s)
        self._ctx.progress("scanning", pct + 5.0, f"detecting in {label}")
        got, parts, why, still = self._scanner.detect_parts()
        if got is None:
            why_not.append(f"{label}: {why}")
            self._log.warning(f"{label}: {why}")
            return False
        self._looked += 1
        if still is not None:
            self.stills.append(still)
        self._log.info(
            f"{label}: {len(got)} item(s): "
            + ", ".join(_place(i) for i in got)
            + (f"; cut by the image's edge: {', '.join(_place(i) for i in parts)}" if parts else "")
        )
        found[:] = itm.merge(found + got, self._scanner.merge_m)
        cut += parts
        return True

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

    # ------------------------------------------------------------------ grab, home

    def start_redetect(self, row) -> None:
        pass

    def take_redetect(self):
        return None

    def grab(self, item) -> dict:
        self._twitch_centre()
        self.grab_why = ""
        if self._cfg.get("grab_mode", "view") == "grasp":
            return self._grasp(item)
        q = poses.grab_view(item, self.grab_standoff)
        self._push_world("grab")
        t0 = time.monotonic()
        plan = self._plan_pose(q, self._arm.raw_joints())
        dt = time.monotonic() - t0
        if not plan.success:  # nothing moved: the user may choose another item
            self.grab_why = f"no plan to the grab view ({plan.message})"
            self._log.warning(
                f"no plan to the {item.cls} ({item.item_id}) in {dt:.2f} s: {plan.message}"
            )
            return None
        n = len(plan.t)
        dur = float(plan.t[-1]) if n else 0.0
        self._log.info(
            f"grab: planned to the {item.cls} ({item.item_id}) in {dt:.2f} s: {n} points, "
            f"{dur:.2f} s at speed 1"
            + ("" if self.grab_execute else " -- NOT executed (grab_execute false)")
        )
        if self.grab_execute:
            self._execute(plan, f"to the {item.cls}")
        p, R = poses.camera_pose(self._front, q)
        pos, quat = self.tool_goal(q)
        out = {
            "executed": self.grab_execute,
            "planning_s": round(dt, 3),
            "trajectory_s": round(dur, 3),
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

    def _grasp(self, item):
        """grab_mode "grasp": the item grabbed by #142's / #146's code (shelf_grab.py). None when
        nothing moved (the user may choose again); a failure after the arm moved refuses the run,
        the arm holding."""
        above = None if not self._cfg.get("model_shelves", True) else shelf_grab.shelf_above(
            item, self._rows, float(self._cfg["row_gap_m"]),
            float(self._cfg["grab_shelf_thickness_m"]),
        )  # fmt: skip
        self._log.info(f"grab: {shelf_grab.above_note(item, self._front, self._cfg, above)}")
        try:
            return shelf_grab.grab_selected(
                item,
                front=self._front,
                cfg=self._cfg,
                arm=self._arm,
                ctx=self._ctx,
                log=self._log.info,
                world=self._world,
                execute=self.grab_execute,
                above=above,
                base_ok=self._base_ok,
                look=getattr(self._scanner, "segment", None),  # the cup's handle
                presolve=getattr(self, "presolve_once", None),
            )
        except shelf_grab.GrabRefused as exc:
            self.grab_why = str(exc)
            self._log.warning(f"grab: {item.item_id} refused, nothing moved: {exc}")
            return None
        except shelf_grab.GrabFailed as exc:
            raise EngineError(
                "grab_failed",
                f"grabbing the {item.cls}: {exc} -- the arm holds where it is",
                recoverable=True,
            ) from exc

    def refine_item(self, item):
        """The last look before the grab, the arm still at the approach's intermediate pose and
        the chair still: one wrist SAM 3 Detect with its depth (the scan's Scanner.detect), in the
        held front as it is now (`self._front`, moved with the chair, as `item` is). The `item`
        re-measured (same item_id): the nearest detection of its class within grab_refine_tol_m
        of its centre (shelf_grab.match_refined). None, the reason logged and in grab_why, when
        there is none: nothing moved."""
        self.grab_why = ""
        self._base_ok()
        self._ctx.checkpoint()
        held = self._scanner._front
        self._scanner._front = self._front  # the scan's front; the approach moved ours
        try:
            whole, cut, why, still = self._scanner.detect_parts()
        finally:
            self._scanner._front = held
        found = None if whole is None else itm.merge(whole + cut, self._scanner.merge_m)
        got = None
        if found is not None:
            got, why = shelf_grab.match_refined(item, found, float(self._cfg["grab_refine_tol_m"]))
        expected = None
        if still is not None:
            expected = itm.project_box(item, self._front, still.T_cam_S, still.K)
        save_refine(
            self._cfg.get("grab_refine_debug_dir", ""),
            item,
            found,
            got,
            why,
            still,
            expected,
            self._log,
        )
        if got is None:
            where = (
                "no colour frame to project it on"
                if still is None
                else (
                    "behind the camera"
                    if expected is None
                    else f"expected at px ({expected[0]:.0f}, {expected[1]:.0f})-"
                    f"({expected[2]:.0f}, {expected[3]:.0f}) on the {still.width}x{still.height} "
                    f"image" + ("" if _on_image(expected, still) else ": OUT OF THE FRAME")
                )
            )
            self.grab_why = f"the last look: {why}"
            self._log.warning(
                f"grab: {item.item_id} refused, nothing moved: {self.grab_why}; the {item.cls} "
                f"{where}"
            )
            return None
        shift = np.asarray(got.center) - np.asarray(item.center)
        self._log.info(
            f"grab: {item.item_id} re-measured {np.round(got.center, 3).tolist()}, "
            f"{np.linalg.norm(shift) * 100:.1f} cm from the estimate "
            f"(d {shift[0] * 100:+.1f}, {shift[1] * 100:+.1f}, {shift[2] * 100:+.1f} cm), "
            f"{_place(got)}"
        )
        return got

    def home(self, monitor=None) -> None:
        self._twitch_centre()
        self._push_world("home")
        if self._lookat_start is not None:
            self._home_lookat(monitor=monitor)
            return
        for attempt in (1, 2):
            self._base_ok()
            if self._go_home(monitor=monitor):
                self._at = None
                return
            why = str(self._arm.last_error)
            if attempt == 2 or not self._unwind_if(why):
                raise refused(f"going home ({self.home_preset}): {why}")

    def _twitch_prepare(self, items) -> None:
        """pan_twitch: each item's twitch (twitch.py), after the look-at scan, checked in the
        twitch's thread."""
        old, self._twitch = self._twitch, None
        if old is not None:
            old.stop()
        if not (self.pan_twitch and self._lookat_start is not None and self._level is not None):
            return
        self._push_world("pan twitch")
        self._twitch = tw.Twitcher(
            self._arm,
            self._level,
            self._cfg,
            self._arm.raw_joints(),
            self._log,
            itm.front_basis(self._front)[1][:, 2],
        )
        self._twitch.prepare(items, background=True)  # the first row shows at once

    def _twitch_centre(self) -> None:
        """Twitching stopped and the arm back at the look-at's end (before any other move)."""
        t, self._twitch = self._twitch, None
        if t is not None:
            try:
                t.centre()
            except Exception as exc:  # noqa: BLE001 -- home's own route takes it from here
                self._log.warning(f"pan twitch: no return to the look-at's end ({exc!r})")

    def close(self) -> None:
        """The run's end (any): no twitch after it. Moves nothing."""
        t, self._twitch = self._twitch, None
        if t is not None:
            t.stop()

    def _home_lookat(self, monitor=None) -> None:
        """scan_mode "lookat": home_route() decides. "reverse": a tiny move to the look-at's exact
        end joints (planned; a slow direct joint move if that fails, it is within
        lookat_home_tol_deg), then the look-at trajectory in reverse. Otherwise, or when that
        fails: the home preset; then a planned back-off (the camera lookat_backoff_m back out of
        the fridge) and the preset again. The reverse returns the arm to where shelf view started,
        which need not be home: more than home_tol_deg from home_joints_rad on any joint (or no
        home_joints_rad), it goes on to the preset. Each attempt and the final distance from home
        logged; refused when all fail."""
        self._base_ok()
        q_now = np.asarray(self._arm.raw_joints(), dtype=float)
        rev = same_turn(reverse_plan(self._lookat_plan), q_now)
        speed = self._lookat_run_scale(rev)  # the look-at's own pace, back
        route, off = home_route(q_now, rev, self.lookat_home_tol)
        self._log.info(
            f"home: {route} (largest joint {math.degrees(off):.2f} deg from the look-at's end, "
            f"tolerance {math.degrees(self.lookat_home_tol):.1f} deg)"
        )
        if route == "reverse":
            try:
                if off > 1e-3:
                    self._to_joints(rev.q[0], q_now, speed, monitor=monitor)
                self._execute(rev, "home (the look-at in reverse)", speed, monitor=monitor)
                self._at = None
                off_home = self._home_off()
                if off_home is not None and off_home <= self.home_tol:
                    self._home_done("the look-at in reverse (it started at home)")
                    return
                self._log.info(
                    "home: the look-at in reverse ended where shelf view started, "
                    + (
                        f"{math.degrees(off_home):.1f} deg from {self.home_preset}"
                        if off_home is not None
                        else "home_joints_rad unset"
                    )
                    + f": on to the {self.home_preset} preset"
                )
            except EngineError as exc:
                self._log.warning(f"home: the look-at in reverse failed: {exc}")
        if self._try_preset("home: attempt 1, the home preset", monitor=monitor):
            self._home_done("the home preset")
            return
        try:
            self._backoff(speed, monitor=monitor)
        except EngineError as exc:
            self._log.warning(f"home: the back-off failed: {exc}")
        if self._try_preset("home: attempt 2, the home preset after the back-off", monitor=monitor):
            self._home_done("the home preset after the back-off")
            return
        raise refused(f"going home: every attempt failed ({self._arm.last_error})")

    def _home_off(self):
        """The largest joint distance (rad, wrapped) from home_joints_rad, or None without it."""
        if self.home_joints is None:
            return None
        return joint_distance(self._arm.raw_joints(), self.home_joints)

    def _home_done(self, how: str) -> None:
        off = self._home_off()
        self._log.info(
            f"home: done by {how}; "
            + (
                f"largest joint {math.degrees(off):.2f} deg from {self.home_preset}"
                if off is not None
                else "distance from home unknown (home_joints_rad unset)"
            )
        )

    def _to_joints(self, q_goal, q_now, speed, monitor=None) -> None:
        """The tiny correction onto q_goal: planned, else a slow direct joint move."""
        plan = self._arm.plan_to_joints(q_goal, q_now)
        if plan.success:
            self._log.info("home: a planned move onto the look-at's end joints")
            self._execute(plan, "home (onto the look-at's end)", speed, monitor=monitor)
            return
        self._log.warning(
            f"home: no plan onto the look-at's end ({plan.message}): a slow direct joint move"
        )
        self._base_ok()
        ok, why = smooth_joint_move(self._arm, q_now, q_goal)
        if not ok:
            raise refused(f"home: onto the look-at's end: {why}")

    def _go_home(self, monitor=None) -> bool:
        """The home preset; guarded (the approach), cuRobo's plan_to_joints to home_joints_rad
        instead, body-checked by the guard when it runs (go_to_preset is planned by the driver,
        unseen). False (last_error why) when it fails or is refused."""
        if not self.guarded:
            return bool(self._arm.go_to_preset(self.home_preset))
        if self.home_joints is None:
            self._log.warning("home: home_joints_rad unset: no checked move home")
            return False
        q_now = np.asarray(self._arm.raw_joints(), dtype=float)
        goal = q_now + wrapped(self.home_joints - q_now)  # the short way round
        plan = self._arm.plan_to_joints(goal, q_now)
        if not plan.success:
            self._log.warning(f"home: no cuRobo plan to home_joints_rad: {plan.message}")
            return False
        try:
            self._execute(plan, f"home ({self.home_preset}'s joints, planned)", monitor=monitor)
        except EngineError as exc:
            self._log.warning(f"home: {exc}")
            return False
        return True

    def _try_preset(self, label, monitor=None) -> bool:
        self._base_ok()
        self._log.info(f"{label} ({self.home_preset})")
        if self._go_home(monitor=monitor):
            self._at = None
            self._log.info(f"{label}: done")
            return True
        self._log.warning(f"{label}: failed: {self._arm.last_error}")
        return False

    def _backoff(self, speed, monitor=None) -> None:
        """The camera lookat_backoff_m straight back out of the fridge (along -normal), its
        orientation kept: planned and executed."""
        T = self._lookup(rammp_arm.FRAME, self.camera_frame)
        n = np.asarray(self._front["normal"], dtype=float)
        T[:3, 3] = T[:3, 3] - self.lookat_backoff * n
        G = T @ self._T_cam_G
        self._log.info(f"home: backing the camera off {self.lookat_backoff:.2f} m")
        if self.guarded:  # a local IK goal on the arm's branch: never cuRobo's free IK
            if self._level is None:
                raise refused("no local IK for the back-off (no arm chain)")
            q_now = np.asarray(self._arm.raw_joints(), dtype=float)
            q_goal, why = self._level.goal(T, q_now)
            if q_goal is None:
                raise refused(f"no local IK for the back-off: {why}")
            plan = self._arm.plan_to_joints(q_goal, q_now)
        else:
            plan = self._arm.plan_to_pose(
                G[:3, 3], geo.matrix_to_quat(G[:3, :3]), self._arm.raw_joints()
            )
        if not plan.success:
            raise refused(f"no plan for the back-off: {plan.message}")
        self._execute(plan, "home (the back-off)", speed, monitor=monitor)


def wrapped(dq):
    """A joint step with the continuous joints' wrapped to (-pi, pi]."""
    dq = np.array(dq, dtype=float)
    c = rammp_arm.CONTINUOUS
    dq[c] = (dq[c] + np.pi) % (2 * np.pi) - np.pi
    return dq


def joint_distance(q_a, q_b) -> float:
    """The largest joint difference (rad); the continuous joints' wrapped to [-pi, pi] (the
    driver reports them wrapped, a plan or a preset need not be), the others as they are."""
    d = np.asarray(q_a, dtype=float) - np.asarray(q_b, dtype=float)
    c = rammp_arm.CONTINUOUS
    d[c] = (d[c] + math.pi) % (2.0 * math.pi) - math.pi
    return float(np.max(np.abs(d)))


def path_turn(q) -> float:
    """The largest distance (rad) any joint goes from where the path starts."""
    q = np.asarray(q, dtype=float)
    return float(np.max(np.abs(q - q[0]))) if q.size else 0.0


def home_route(q_now, rev, tol_rad: float):
    """("reverse", largest joint offset) when the arm is within tol_rad on every joint of where
    the reversed look-at `rev` starts, else ("preset", offset); ("preset", inf) without one."""
    if rev is None or len(rev.q) == 0:
        return "preset", math.inf
    off = float(np.max(np.abs(np.asarray(rev.q[0], dtype=float) - np.asarray(q_now, float))))
    return ("reverse" if off <= tol_rad else "preset"), off


def same_turn(plan, q_now):
    """`plan` with each continuous joint's path shifted by whole turns so that it starts within
    half a turn of q_now, or None for None. The driver reports continuous joints wrapped to
    (-pi, pi] (the real transport does), while a cuRobo path runs on from where it started: a
    look-at that turns J3 from 3.12 past pi ends at 3.52 in the plan and at -2.77 on
    /joint_states. Compared unshifted, that is 360 deg off and the exit never reverses."""
    if plan is None:
        return None
    q = np.asarray(plan.q, dtype=float).copy()
    c = rammp_arm.CONTINUOUS
    q[:, c] -= 2 * np.pi * np.round((q[0, c] - np.asarray(q_now, dtype=float)[c]) / (2 * np.pi))
    return type(plan)(success=plan.success, message=plan.message, t=plan.t, q=q, qd=plan.qd)


def reverse_plan(plan):
    """The same joint path run backwards (times from 0, velocities negated), or None for none or
    an empty one."""
    if plan is None or not getattr(plan, "success", False) or len(plan.t) == 0:
        return None
    t = np.asarray(plan.t, dtype=float)
    return type(plan)(
        success=True,
        message="reversed",
        t=t[-1] - t[::-1],
        q=np.asarray(plan.q, dtype=float)[::-1].copy(),
        qd=-np.asarray(plan.qd, dtype=float)[::-1],
    )


class PanViews(_ArmMoves):
    """Option (b), digital pan: after the scan the arm stays still; each row is shown in the scan
    image that shows it best, cropped round the row and centred on the selected item."""

    moves_arm = False

    def __init__(self, engine, ctx, cfg, front, scanner, world, tf, base_ok, **kw):
        super().__init__(engine, ctx, cfg, front, scanner, world, tf, base_ok, **kw)
        self.max_zoom = float(cfg["pan_max_zoom"])
        self.margin = float(cfg["pan_margin"])
        self._still_of = {}  # row_id -> index into self.stills

    def prepare(self, rows, order) -> dict:
        self._rows = list(rows)
        why = {}
        for r in rows:
            k = pan.best(self.stills, r.items, self._front)
            if k is None:
                why[r.row_id] = "no scan image of it"
                continue
            self._still_of[r.row_id], why[r.row_id] = k, ""
            st = self.stills[k]
            out = [
                i
                for i, b in pan.boxes_on(st, r.items, self._front).items()
                if b is None or b[0] < 0 or b[1] < 0 or b[2] > st.width or b[3] > st.height
            ]
            if out:
                self._log.warning(
                    f"row {r.row_id}: {', '.join(out)} not wholly in its scan image {k + 1}"
                )
        self._twitch_prepare([i for r in rows for i in r.items])
        return why

    def show_row(self, row_id):
        self._at = row_id
        return 0.0

    def view(self, row, selected):
        k = self._still_of.get(row.row_id)
        if k is None:
            return None, None
        st = self.stills[k]
        if self._twitch is not None and selected is not None:
            self._twitch.aim(selected.item_id)
        boxes = pan.boxes_on(st, row.items, self._front)
        box = boxes.get(selected.item_id) if selected is not None else None
        return st, pan.crop(
            list(boxes.values()), box, st.width, st.height, self.max_zoom, self.margin
        )


class ArmViews(_ArmMoves):
    """Option (a): the arm moves the camera level in front of each row; the feed is live."""

    def __init__(self, engine, ctx, cfg, front, scanner, world, tf, base_ok, **kw):
        super().__init__(engine, ctx, cfg, front, scanner, world, tf, base_ok, **kw)
        self.view_standoffs = [float(v) for v in cfg["view_standoffs_m"]]
        self.view_margin = float(cfg["view_margin_m"])
        self._targets = {}  # row_id -> front coordinates of its view
        self._joints = {}  # row_id -> its view's planned joints
        self._plans = {}  # (from row_id or None, to row_id) -> Plan
        self._redetect = None
        self._redetect_gen = 0
        self._lock = threading.Lock()

    def prepare(self, rows, order) -> dict:
        self._rows = list(rows)
        hfov, vfov = self._fov()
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

    def view(self, row, selected):
        return None, None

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


VIEWS = {"pan": PanViews, "move": ArmViews}  # row_views -> the Views
