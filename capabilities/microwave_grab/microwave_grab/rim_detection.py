"""Take-out grasp point from the wrist camera's container or brim mask.

Require mask-IoU agreement and average 50 nearest locally consistent depths
per frame, then average the points across frames.
Read-only: this module never commands the arm. The filename is historical.
"""

import threading
import time
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

SAM3_SERVICE = "/perception/sam3/detect"
OVERLAY_TOPIC = "/microwave_grab/sam3_overlay"  # RGB debug image for Foxglove
DEPTH_RANGE = (0.2, 2.0)  # m, the wrist depth used (grab_container DEPTH_MIN / DEPTH_MAX)
NEAREST_POINTS = 50  # the grasp point: the mean of this many nearest container depths
DEPTH_WINDOW = 5  # local masked neighborhood, pixels per side
DEPTH_MIN_NEIGHBORS = 5
DEPTH_OUTLIER_FLOOR_M = 0.01  # minimum allowed deviation from the local median
DEPTH_OUTLIER_MAD_SCALE = 3.0 * 1.4826  # three robust standard deviations
PAIR_MAX_NS = 100_000_000  # SAM3's frame and the buffered colour and depth: within 100 ms
KEEP = 180  # colour and depth frames buffered (12 s at 15 Hz)
SAM3_WAIT_S = 2.0
TF_WAIT_S = 2.0  # for the wrist TF at a frame's stamp: it arrived 0.6-0.9 s after the image on the robot
# (2026-12-07), so a 0.5 s wait refused every frame
BRIM_CONF = 0.5
BRIM_CLASS = "grabber"
# The brim's height (brim_yolo only: SAM3's mask is the whole container): the median arm_mount height of every brim
# pixel kept by select_depth_pixels' local check, as grab_container's ring_in_frame takes it (the brim is flat). On
# the 12-06 wrist frames (gen_1_5, 7 take-outs, 0.73 m away) the brim mask had depth on ~85% of its ~1,450 px, and a
# frame's median varied by < 1 mm across a still streak.
BRIM_HEIGHT_MIN_PX = 200  # kept brim pixels with depth a frame needs for a height
# ... and a brim seen whole, from the usual distance: from 0.32 m (two 12-06 take-outs started nearer) stereo had depth
# on ~50% of the brim and read it ~1.5 cm under the 0.73 m reading of the same container (86-94% with depth there)
BRIM_DEPTH_FRACTION_MIN = 0.7  # kept brim pixels / brim mask pixels
BRIM_DEPTH_MIN_M = 0.45  # the brim's median depth from the camera
GLASS_BELOW_BRIM_M = 0.03  # the glass: depth round the brim at least this far under it...
GLASS_BIN_M = 0.005  # ...its lowest 5 mm layer holding a quarter of the densest one's points...
GLASS_MIN_PX = 200  # ...from at least this many pixels a frame
BRIM_Z_AGREE_M = 0.01  # a streak's frame heights all within this of their median
# brim_yolo: prefer the central 50% horizontal band of the upright brim mask for the 50 nearest depths and pin the
# horizontal pixel to the brim's centerline so specular reflections on the left/right edges cannot pull the aim
# sideways; also require the 3D front-edge points to agree across frames (rejects single-frame stereo dropouts).
BRIM_CENTER_BAND = 0.50
BRIM_POINT_AGREE_M = 0.035
# brim_yolo: this many wrist frames in a row run through the model without a brim mask end the detection (as its
# timeout does) instead of waiting out rim_timeout_s: a few seconds on the GPU. Frames the model did not see (no TF,
# the model still loading) do not count, and one frame with a brim starts the count again.
RIM_NO_BRIM_FRAMES = 25
NO_BRIM = "YOLO found no brim"  # the start of _brim_shot's reason for a frame without a brim mask
# the wrist image as brim_mask predicts on it, upright or on its side (the 12-06 take-outs' wrist frames: 400x640, as
# grab_container warms): torch's first prediction on each input shape is slow, on the GPU too
WARM_SHAPES = ((400, 640, 3), (640, 400, 3))
OUTLINE_POINTS = 400  # brim points kept (arm_mount) for the UI's outline of the container


class NotDetected(Exception):
    pass


def _stamp(msg):
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def _matrix(t):
    """4x4 of a geometry_msgs/Transform."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]).as_matrix()
    T[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
    return T


def mask_iou(a, b):
    if a.shape != b.shape:
        return 0.0
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 0.0


def best_mask(response, prompt, labels):
    """The best-scoring visible object for `prompt`: (its mask, score), or None."""
    objs = [o for o in response.detections.objects if o.perception_class == prompt and o.state == 0 and o.mask_id]
    if not objs:
        return None
    best = max(objs, key=lambda o: o.score)
    mask = labels == best.mask_id
    return (mask, float(best.score)) if mask.any() else None


def upright_turns(arm_T_camera):
    """Quarter-turns counterclockwise so image up (-y) points nearest to arm_mount up (+z)."""
    camera_z = np.asarray(arm_T_camera, dtype=float)[2, :2]
    return int(np.argmax([-camera_z[1], camera_z[0], camera_z[1], -camera_z[0]]))


def _select_in_mask(depth_m, mask, keep):
    valid = mask & np.isfinite(depth_m) & (depth_m > DEPTH_RANGE[0]) & (depth_m < DEPTH_RANGE[1])
    ys, xs = np.nonzero(valid)
    if not len(xs):
        return ys, xs, dict(valid_depth_px=0, depth_outliers_px=0)
    image = np.where(valid, depth_m, np.nan)
    pad = DEPTH_WINDOW // 2
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(image, pad, constant_values=np.nan), (DEPTH_WINDOW, DEPTH_WINDOW)
    )[ys, xs].reshape(len(xs), -1)
    median = np.nanmedian(windows, axis=1)
    mad = np.nanmedian(np.abs(windows - median[:, None]), axis=1)
    tolerance = np.maximum(DEPTH_OUTLIER_FLOOR_M, DEPTH_OUTLIER_MAD_SCALE * mad)
    ok = (np.isfinite(windows).sum(axis=1) >= DEPTH_MIN_NEIGHBORS) & (np.abs(depth_m[ys, xs] - median) <= tolerance)
    stats = dict(valid_depth_px=int(len(xs)), depth_outliers_px=int((~ok).sum()))
    ys, xs = ys[ok], xs[ok]
    if keep is None:
        return ys, xs, stats
    pick = np.argsort(depth_m[ys, xs], kind="stable")[:keep]
    return ys[pick], xs[pick], stats


def select_depth_pixels(depth_m, container, keep=NEAREST_POINTS, *, center_band=None, turns=0):
    """Nearest samples after a masked 5x5 median/MAD depth consistency check (`keep` of them; None: all, unranked).

    Reject sparse neighborhoods and isolated depth spikes before ranking by depth.
    Real depth variation across the object is retained by using local statistics.
    When `center_band` is in (0, 1) (e.g. BRIM_CENTER_BAND for brim_yolo), prefer the central fraction of the mask
    along the upright horizontal axis (`turns` quarter-turns CCW from raw to upright) so specular reflections on the
    brim's side edges cannot pull the aim sideways; fall back to the full mask if fewer than `keep` pixels survive.
    """
    if center_band is not None and 0.0 < float(center_band) < 1.0:
        horiz_axis = 0 if (int(turns) % 2) else 1
        coords = np.nonzero(container)[horiz_axis]
        if len(coords):
            center = 0.5 * float(coords.min() + coords.max())
            span = float(coords.max() - coords.min())
            if span >= 8.0:
                half_w = 0.5 * float(center_band) * span
                grid = np.arange(container.shape[horiz_axis], dtype=float)
                in_band = np.abs(grid - center) <= half_w
                band_mask = container & (in_band[:, None] if horiz_axis == 0 else in_band[None, :])
                ys_b, xs_b, stats_b = _select_in_mask(depth_m, band_mask, keep)
                if keep is None or len(xs_b) >= keep:
                    stats_b.update(center_band=True, center_px=center, horiz_axis=horiz_axis)
                    return ys_b, xs_b, stats_b
            ys, xs, stats = _select_in_mask(depth_m, container, keep)
            stats.update(center_band=False, center_px=center, horiz_axis=horiz_axis)
            return ys, xs, stats
    return _select_in_mask(depth_m, container, keep)


def container_point(depth_m, container, K, T, *, center_band=None):
    """Mean of 50 nearest locally consistent container depths, in arm_mount.

    When `center_band` is set (brim_yolo), restrict depth selection to the central horizontal band of the upright brim
    mask and pin the horizontal pixel to the brim mask's centerline so specular edge reflections do not pull the
    lateral aim off-center.
    """
    turns = upright_turns(T) if center_band is not None else 0
    ys, xs, stats = select_depth_pixels(depth_m, container, center_band=center_band, turns=turns)
    if len(xs) < NEAREST_POINTS:
        return None, f"{len(xs)} filtered container pixels with depth (need {NEAREST_POINTS})"
    zs = depth_m[ys, xs].astype(float)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xs_use, ys_use = xs.astype(float), ys.astype(float)
    if center_band is not None and "center_px" in stats:
        if stats["horiz_axis"] == 0:
            ys_use = np.full(len(ys), float(stats["center_px"]), dtype=float)
        else:
            xs_use = np.full(len(xs), float(stats["center_px"]), dtype=float)
    cam = np.column_stack(((xs_use - cx) * zs / fx, (ys_use - cy) * zs / fy, zs))
    pts = cam @ T[:3, :3].T + T[:3, 3]
    point = pts.mean(axis=0)
    return point, dict(
        depths_m=np.round(zs, 4).tolist(),
        pixels_uv=np.column_stack((xs, ys)).tolist(),
        spread_m=float(np.max(np.linalg.norm(pts - point, axis=1))),
        container_depth_px=stats["valid_depth_px"],
        depth_outliers_px=stats["depth_outliers_px"],
        container_px=int(container.sum()),
        center_band=bool(stats.get("center_band", False)),
    )


def brim_height(depth_m, brim, K, T):
    """The brim's height in arm_mount from one frame's brim mask: (median z, info with up to OUTLINE_POINTS of its
    points), or (None, why). Every pixel select_depth_pixels keeps, not only its 50 nearest: the nearest are the brim's
    front edge, and the median over the whole ring is its top face."""
    ys, xs, stats = select_depth_pixels(depth_m, brim, keep=None)
    if len(xs) < BRIM_HEIGHT_MIN_PX:
        return None, f"{len(xs)} brim pixels with depth (need {BRIM_HEIGHT_MIN_PX})"
    fraction = len(xs) / max(1, int(brim.sum()))
    if fraction < BRIM_DEPTH_FRACTION_MIN:
        return None, f"depth on {fraction:.0%} of the brim (need {BRIM_DEPTH_FRACTION_MIN:.0%})"
    zs = depth_m[ys, xs].astype(float)
    if float(np.median(zs)) < BRIM_DEPTH_MIN_M:
        return None, f"the brim {np.median(zs):.2f} m from the camera (need {BRIM_DEPTH_MIN_M:.2f})"
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pts = np.column_stack(((xs - cx) * zs / fx, (ys - cy) * zs / fy, zs)) @ T[:3, :3].T + T[:3, 3]
    z = float(np.median(pts[:, 2]))
    keep = np.unique(np.linspace(0, len(pts) - 1, min(len(pts), OUTLINE_POINTS)).astype(int))
    return z, dict(
        px=int(len(xs)),
        brim_px=int(brim.sum()),
        z_iqr_m=[round(float(q), 4) for q in np.percentile(pts[:, 2], [25, 75])],
        points=pts[keep],
    )


def glass_height(depth_m, brim, K, T, brim_z):
    """The turntable's height in arm_mount from one frame round the brim mask: (z, info) or (None, why). The pixels
    within one brim width of the mask, at least GLASS_BELOW_BRIM_M under the brim: the container's sides and the glass
    it stands on; the glass is their lowest dense layer (GLASS_BIN_M bins, the lowest with a quarter of the densest
    one's points), its median the height. On the 12-11 robot frames: 0.232-0.235 m, the brim 8.5 cm over it."""
    import cv2

    mask = np.asarray(brim, dtype=np.uint8)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None, "no brim mask"
    k = int(xs.max() - xs.min()) | 1
    ring = cv2.dilate(mask, np.ones((k, k), np.uint8)).astype(bool) & ~mask.astype(bool)
    depth = np.asarray(depth_m, dtype=float)
    ring &= np.isfinite(depth) & (depth > 0.1)
    vs, us = np.nonzero(ring)
    zs = depth[vs, us]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    z = (np.column_stack(((us - cx) * zs / fx, (vs - cy) * zs / fy, zs)) @ T[:3, :3].T + T[:3, 3])[:, 2]
    z = z[z < brim_z - GLASS_BELOW_BRIM_M]
    if len(z) < GLASS_MIN_PX:
        return None, f"{len(z)} pixels under the brim round it (need {GLASS_MIN_PX})"
    counts, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 2 * GLASS_BIN_M, GLASS_BIN_M))
    low = edges[int(np.nonzero(counts >= 0.25 * counts.max())[0][0])]
    layer = z[(z >= low - GLASS_BIN_M) & (z <= low + 2 * GLASS_BIN_M)]
    if len(layer) < GLASS_MIN_PX // 2:
        return None, f"{len(layer)} pixels in the glass layer (need {GLASS_MIN_PX // 2})"
    return float(np.median(layer)), dict(px=int(len(layer)), under_px=int(len(z)))


def glass_measurement(frames, brim_z, K, log):
    """The glass under the container from a streak's frames (rim's `frames`: mask, depth_m, pose): dict(glass_z (None
    when not measured), glass_z_info). The frames must agree within BRIM_Z_AGREE_M."""
    heights, why = [], None
    for f in frames:
        z, info = glass_height(f["depth_m"], f["mask"], K, np.asarray(f["pose"]), brim_z)
        if z is None:
            why = info
            break
        heights.append((z, info))
    if why is None and heights:
        zs = np.array([h for h, _ in heights])
        if not _heights_agree(zs):
            why = f"the frames' glass heights disagree ({np.round(zs, 4).tolist()} m)"
    if why is not None or not heights:
        log(f"glass height: not measured ({why or 'no frames'})")
        return dict(glass_z=None, glass_z_info=dict(why=why or "no frames"))
    z = float(np.median(zs))
    info = dict(frames_m=np.round(zs, 4).tolist(), px=[i["px"] for _, i in heights])
    log(
        f"glass height: {z:.4f} m in arm_mount (frames {info['frames_m']}), the brim "
        f"{(brim_z - z) * 100:.1f} cm over it"
    )
    return dict(glass_z=z, glass_z_info=info)


def overlay_image(rgb, container, pixels, status):
    """RGB debug copy: cyan container mask and yellow nearest-depth samples."""
    import cv2

    out = rgb.copy()
    if container is not None:
        out[container] = (0.5 * out[container] + 0.5 * np.array([0, 200, 255])).astype(np.uint8)
    for u, v in pixels:
        cv2.circle(out, (int(u), int(v)), 2, (255, 255, 0), -1)
    out[:44] = (out[:44].astype(float) * 0.25).astype(np.uint8)
    cv2.putText(
        out,
        "cyan: container  yellow: nearest depth",
        (3, 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(out, status, (3, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _predict(model, image):
    """The model's prediction on `image`: on cuda:0 (the weights in FP16) when torch has CUDA, brim_engine.runs_on."""
    from microwave_grab import brim_engine

    return model.predict(image, conf=BRIM_CONF, retina_masks=True, verbose=False, **brim_engine.predict_args(model))


def brim_mask(model, bgr, arm_T_camera):
    """Predict on the nearest upright quarter-turn and return a mask in the raw image."""
    # As in grab_container: choose where image up (-y) points nearest to arm_mount up.
    turns = upright_turns(arm_T_camera)
    upright = np.ascontiguousarray(np.rot90(bgr, turns))
    result = _predict(model, upright)[0]
    if result.masks is None:
        return None
    candidates = [
        i for i, class_id in enumerate(result.boxes.cls.tolist()) if result.names[int(class_id)] == BRIM_CLASS
    ]
    if not candidates:
        return None
    best = max(candidates, key=lambda i: float(result.boxes.conf[i]))
    mask = result.masks.data[best].cpu().numpy() > 0.5
    return np.rot90(mask, -turns), float(result.boxes.conf[best])


def load_brim_model(model_path, engine_dir, log, warn=None):
    """The brim model from model_path's weights ("": those installed with the package), see brim_engine.load."""
    from pathlib import Path

    from microwave_grab import brim_engine

    path = Path(model_path) if model_path else brim_engine.packaged_weights()
    if not path.is_file():
        raise FileNotFoundError(path)
    return brim_engine.load(path, engine_dir, log, warn or log)


def warm_brim_model(model_path, engine_dir, log, warn=None):
    """Load the brim model and run an image of each shape the wrist frame takes through it (upright and on its
    side: a new input shape costs the first prediction again), then time one more of each; log where it runs, the
    warm-up and the time per image. The node does this when it starts: the first take-out after a start otherwise
    waits at the view for the imports, the engine and the first prediction (about 40 s on an AGX Orin). A take-out
    that starts meanwhile waits for this one (brim_engine.LOCK). `warn` (default `log`): the CPU warning."""
    from microwave_grab import brim_engine

    t0 = time.monotonic()
    with brim_engine.LOCK:
        model = load_brim_model(model_path, engine_dir, log, warn)
        for shape in WARM_SHAPES:
            _predict(model, np.zeros(shape, np.uint8))
        warm_s = time.monotonic() - t0
        t1 = time.monotonic()
        for shape in WARM_SHAPES:
            _predict(model, np.zeros(shape, np.uint8))
        per_image_ms = (time.monotonic() - t1) / len(WARM_SHAPES) * 1000
    how = brim_engine.described(model) or dict(kind="model", device="unknown device")
    log(
        f"brim YOLO ready: {how['kind']} on {how['device']}; warm-up (load and one image of each shape) "
        f"{warm_s:.1f} s; {per_image_ms:.0f} ms per image after"
    )
    return dict(how, warm_s=warm_s, per_image_ms=per_image_ms)


def start_brim_model(model_path, engine_dir, log):
    """The node's start: warm the brim model, and when this robot has no engine for it yet, build one into
    engine_dir (about 6 minutes on an AGX Orin) and switch to it. Take-outs meanwhile, and after a failed build,
    run the weights on torch."""
    from pathlib import Path

    from microwave_grab import brim_engine

    warm_brim_model(model_path, engine_dir, log)
    weights = Path(model_path) if model_path else brim_engine.packaged_weights()
    if not engine_dir:
        return
    try:
        engine = brim_engine.engine_path(engine_dir, weights)
    except ImportError:  # no TensorRT in this image: the load said so
        return
    if engine.is_file():
        return
    try:
        brim_engine.build(weights, engine_dir, log)
        warm_brim_model(model_path, engine_dir, log)  # the load takes the engine now it is there
    except Exception as e:  # noqa: BLE001 -- no GPU, a full disk, ...: the weights on torch keep working
        log(f"brim YOLO: building the engine failed, staying on torch: {e}")
        engine.unlink(missing_ok=True)  # one that was built and does not run must not be the next take-out's
        return
    brim_engine.forget(weights)  # the weights on torch are not needed again
    log(f"brim YOLO: switched to {engine.name}")


class WristCamera:
    """The wrist camera inside a running action of `engine`: buffered colour and depth, camera_info, TF, and the
    selected detector. Subscriptions and the SAM3 client end with the action."""

    def __init__(
        self,
        engine,
        frame,
        topics,
        detector="sam3",
        brim_model_path="",
        checkpoint=lambda: None,
        brim_engine_dir="",
    ):
        from cv_bridge import CvBridge
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image

        if detector not in ("sam3", "brim_yolo"):
            raise NotDetected(f"unknown container_detector {detector!r}; use sam3 or brim_yolo")
        self.detector = detector
        self._checkpoint = checkpoint
        self.frame, self.color_topic = frame, topics[0]
        self._bridge, self._lock = CvBridge(), threading.Lock()
        self._after_color = self._after_depth = -1
        self._colors, self._depths, self._info = deque(maxlen=KEEP), deque(maxlen=KEEP), None

        def keep(buf):
            def cb(m):
                with self._lock:
                    buf.append(m)

            return cb

        def keep_info(m):
            self._info = m

        engine.create_action_subscription(Image, topics[0], keep(self._colors), qos_profile_sensor_data)
        engine.create_action_subscription(Image, topics[1], keep(self._depths), qos_profile_sensor_data)
        engine.create_action_subscription(CameraInfo, topics[2], keep_info, qos_profile_sensor_data)
        self._overlay = engine.sam3_overlay
        self._log = engine.get_logger()
        self._tf = engine.create_action_tf_buffer()
        if detector == "sam3":
            from rammp_perception_interfaces.srv import Detect

            self._Detect = Detect
            self._sam3 = engine._action_scope().create_client(Detect, SAM3_SERVICE)
            if not self._sam3.wait_for_service(timeout_sec=SAM3_WAIT_S):
                raise NotDetected(f"SAM3 service {SAM3_SERVICE} not available within {SAM3_WAIT_S:.0f} s")
        else:
            self._brim_model_path, self._brim_engine_dir = brim_model_path, brim_engine_dir
            self._brim_model = None

    def _load_brim_model(self):
        return load_brim_model(self._brim_model_path, self._brim_engine_dir, self._log.info, self._log.warning)

    def _wait_brim_model(self, deadline):
        """Imports and engine loading may take 40 s; Stop must not wait for them."""
        pending = getattr(self, "_brim_loading", None)
        if pending is None:
            from concurrent.futures import Future

            pending = self._brim_loading = Future()
            load = self._load_brim_model

            def worker():
                try:
                    pending.set_result(load())
                except Exception as error:  # propagate model errors on the action thread
                    pending.set_exception(error)

            threading.Thread(target=worker, daemon=True).start()
        while not pending.done():
            self._checkpoint()
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)
        self._checkpoint()
        if time.monotonic() >= deadline:
            return False
        try:
            self._brim_model = pending.result()
        except Exception as error:
            raise NotDetected(f"brim YOLO failed to load: {error}") from error
        return True

    def _brim_shot(self, deadline):
        # Count only new RGB-D pairs toward the mask agreement streak.
        while time.monotonic() < deadline:
            self._checkpoint()
            with self._lock:
                color = self._colors[-1] if self._colors else None
            if color is not None and _stamp(color) > self._after_color:
                pair = self._pair(_stamp(color))
                if pair is not None and _stamp(pair[1]) > self._after_depth:
                    color, depth = pair
                    break
            time.sleep(0.01)
        else:
            return None, None

        self._after_color, self._after_depth = _stamp(color), _stamp(depth)
        try:
            pose = self._pose(depth)
        except Exception as error:  # noqa: BLE001 -- tf2 lookup errors can recover on the next frame
            return None, f"no wrist TF for brim YOLO ({type(error).__name__})"
        if self._brim_model is None and not self._wait_brim_model(deadline):
            return None, None
        try:
            best = brim_mask(self._brim_model, self._bridge.imgmsg_to_cv2(color, "bgr8"), pose)
        except Exception as error:  # noqa: BLE001 -- surface model, image and runtime errors as an action refusal
            raise NotDetected(f"brim YOLO failed: {error}") from error
        self._checkpoint()
        if time.monotonic() >= deadline:
            return None, None
        if best is None:
            self._publish_overlay(color, status="YOLO found no brim mask")
            return None, f"{NO_BRIM} at score >= {BRIM_CONF}"
        shot, why = self._depth_shot(color, depth, best)
        if shot is not None:
            # kept with the frame: tf2 holds 10 s, less than a slow streak of frames can take
            shot["pose"] = pose
        return shot, why

    def _call(self, prompt, image_topic, threshold, deadline):
        fut = self._sam3.call_async(
            self._Detect.Request(prompts=[prompt], image_topic=image_topic, score_threshold=threshold)
        )
        while not fut.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not fut.done():
            self._sam3.remove_pending_request(fut)
            return None
        return fut.result()

    def _pair(self, stamp):
        with self._lock:
            colors, depths = list(self._colors), list(self._depths)
        if not colors or not depths:
            return None
        color = min(colors, key=lambda m: abs(_stamp(m) - stamp))
        depth = min(depths, key=lambda m: abs(_stamp(m) - stamp))
        if max(abs(_stamp(color) - stamp), abs(_stamp(depth) - stamp)) > PAIR_MAX_NS:
            return None
        return color, depth

    def _pose(self, msg):
        from rclpy.duration import Duration
        from rclpy.time import Time

        t = self._tf.lookup_transform(
            self.frame, msg.header.frame_id, Time.from_msg(msg.header.stamp), timeout=Duration(seconds=TF_WAIT_S)
        ).transform
        return _matrix(t)

    def pose_nowait(self, msg):
        """The camera's pose at msg's stamp if TF has it now, else the latest; None without any. For the UI's
        drawing only (grasp_view): it never waits."""
        from rclpy.time import Time

        for stamp in (Time.from_msg(msg.header.stamp), Time()):
            try:
                return _matrix(self._tf.lookup_transform(self.frame, msg.header.frame_id, stamp).transform)
            except Exception:  # noqa: BLE001 -- tf2's lookup errors: try the latest, then draw nothing
                continue
        return None

    def _publish_overlay(self, color, container=None, pixels=(), status=""):
        """Diagnostics must not change detection or make a valid action fail."""
        try:
            rgb = self._bridge.imgmsg_to_cv2(color, "rgb8")
            image = overlay_image(rgb, container, pixels, status)
            message = self._bridge.cv2_to_imgmsg(image, encoding="rgb8")
            message.header = color.header
            self._overlay.publish(message)
        except Exception as e:  # noqa: BLE001 -- optional visualization cannot interrupt detection
            self._log.warning(f"Container overlay unavailable: {e}")

    def shot(self, whole_prompt, threshold, deadline):
        """One frame: (dict(container, depth_m, depth_msg, score), None), or (None, why), or
        (None, None) when `deadline` passed first."""
        if self.detector == "brim_yolo":
            return self._brim_shot(deadline)
        r1 = self._call(whole_prompt, self.color_topic, threshold, deadline)
        if r1 is None:
            return None, None
        if not r1.success:
            return None, f"SAM3: {r1.message}"
        stamp = _stamp(r1.detections)
        pair = self._pair(stamp)
        if pair is None:
            return None, "no buffered wrist colour and depth at SAM3's frame"
        color, depth = pair
        labels = self._bridge.imgmsg_to_cv2(r1.detections.label_image, "passthrough")
        best = best_mask(r1, whole_prompt, labels)
        if best is None:
            self._publish_overlay(color, status="No container mask")
            return None, f"SAM3 found no {whole_prompt!r}"
        return self._depth_shot(color, depth, best)

    def _depth_shot(self, color, depth, best):
        container, score = best
        depth_m = self._bridge.imgmsg_to_cv2(depth, "passthrough").astype(np.float32)
        if depth.encoding in ("16UC1", "mono16"):
            depth_m /= 1000.0
        if depth_m.shape != container.shape:
            raise NotDetected(f"wrist depth {depth_m.shape[::-1]} px, {self.detector} mask {container.shape[::-1]}")
        ys, xs, stats = select_depth_pixels(depth_m, container)
        pixels = np.column_stack((xs, ys)).tolist()
        self._publish_overlay(
            color,
            container,
            pixels,
            f"{self.detector} {score:.2f}; samples {len(pixels)}/{NEAREST_POINTS}; "
            f"rejected {stats['depth_outliers_px']}",
        )
        return dict(container=container, depth_m=depth_m, depth_msg=depth, score=score), None

    def K(self):
        if self._info is None:
            raise NotDetected("no wrist camera_info")
        return np.array(self._info.k, float).reshape(3, 3)


def detect_container(camera, whole_prompt, threshold, frames, mask_iou_min, timeout_s, log, checkpoint):
    """Require pairwise container-mask agreement across consecutive frames.

    Average 50 nearest locally consistent points per frame, transformed at each frame's
    timestamp, then average those frame points. No new point-distance gate.
    brim_yolo: brim heights that disagree drop the streak's oldest frames until the rest agree (the newest stays), and
    RIM_NO_BRIM_FRAMES frames in a row without a brim end it early (NotDetected, as the timeout).
    """
    start = time.monotonic()
    deadline = start + timeout_s
    streak, rejected, attempts, no_brim = [], {}, 0, 0
    brim_yolo = getattr(camera, "detector", "sam3") == "brim_yolo"
    while time.monotonic() < deadline:
        checkpoint()
        attempts += 1
        shot, why = camera.shot(whole_prompt, threshold, deadline)
        if shot is None:
            if why is None:
                break
            rejected[why] = rejected.get(why, 0) + 1
            streak = []
            # only frames the model saw and found no brim in count; a frame it did not see (no TF) leaves the count
            if brim_yolo and why.startswith(NO_BRIM):
                no_brim += 1
                if no_brim >= RIM_NO_BRIM_FRAMES:
                    raise NotDetected(
                        f"the container not seen: {NO_BRIM} in the last {no_brim} frames "
                        f"({attempts} tries in {time.monotonic() - start:.0f} s; rejected: {_rejections(rejected)})"
                    )
            continue
        no_brim = 0
        ious = [mask_iou(shot["container"], s["container"]) for s in streak]
        if any(iou < mask_iou_min for iou in ious):
            rejected["masks disagree with the streak"] = rejected.get("masks disagree with the streak", 0) + 1
            streak = []
        streak.append(shot)
        if len(streak) < frames:
            continue
        # the container point on every frame of the streak (each with TF at its own stamp), averaged: the nearest depths
        # come in 2-3 cm steps at ~0.5 m, so one frame's is that coarse
        points, infos, why = [], [], None
        heights, height_why, kept = [], None, []
        for s_ in streak:
            try:
                T = s_["pose"] if "pose" in s_ else camera._pose(s_["depth_msg"])
            except Exception as e:  # noqa: BLE001 -- tf2's lookup errors: the streak is not used
                why = f"no TF at a frame ({type(e).__name__})"
                break
            p_, info_ = container_point(
                s_["depth_m"],
                s_["container"],
                camera.K(),
                T,
                center_band=BRIM_CENTER_BAND if brim_yolo else None,
            )
            if p_ is None:
                why = info_
                break
            points.append(p_)
            infos.append(info_)
            msg = s_.get("depth_msg")
            kept.append(
                dict(mask=s_["container"], depth_m=s_["depth_m"], pose=T, stamp_ns=None if msg is None else _stamp(msg))
            )
            if brim_yolo and height_why is None:
                h_, hinfo_ = brim_height(s_["depth_m"], s_["container"], camera.K(), T)
                if h_ is None:
                    height_why = hinfo_
                else:
                    heights.append((h_, hinfo_))
        if why is None and len(heights) == len(streak):
            zs_ = np.array([h for h, _ in heights])
            if not _heights_agree(zs_):
                rejected_why = f"brim heights disagree ({np.round(zs_, 3).tolist()} m)"
                rejected[rejected_why] = rejected.get(rejected_why, 0) + 1
                # a sliding window: drop the oldest frames until the rest (the newest among them) agree, so the
                # agreeing frames can come from a longer run instead of three fresh ones after every outlier
                drop = 1
                while not _heights_agree(zs_[drop:]):
                    drop += 1
                streak = streak[drop:]
                continue
        if why is None and brim_yolo and len(points) == len(streak):
            K_mat = camera.K()
            depths_mean = np.array([float(np.mean(i["depths_m"])) for i in infos], dtype=float)
            pts_ = np.asarray(points, dtype=float)
            check_3d = min(float(K_mat[0, 0]), float(K_mat[1, 1])) > 10.0
            if not _front_points_agree(pts_, depths_mean, check_3d=check_3d):
                spread_cm = (
                    float(np.max(np.linalg.norm(pts_ - np.median(pts_, axis=0), axis=1))) * 100.0
                    if check_3d
                    else float(np.max(np.abs(depths_mean - np.median(depths_mean)))) * 100.0
                )
                rejected_why = f"brim front points disagree (spread {spread_cm:.1f} cm)"
                rejected[rejected_why] = rejected.get(rejected_why, 0) + 1
                drop = 1
                while not _front_points_agree(pts_[drop:], depths_mean[drop:], check_3d=check_3d):
                    drop += 1
                streak = streak[drop:]
                continue
        if why is not None:
            rejected[why] = rejected.get(why, 0) + 1
            streak = []
            continue
        point = np.mean(points, axis=0)
        spread = float(np.max(np.linalg.norm(np.asarray(points) - point, axis=1)))
        info = dict(
            infos[-1],
            depths_m=[i["depths_m"] for i in infos],
            frame_points=np.round(points, 4).tolist(),
            frames_spread_m=spread,
        )
        iou_min = min(mask_iou(a["container"], b["container"]) for i, a in enumerate(streak) for b in streak[i + 1 :])
        log(
            f"container: {frames} frames agree (mask IoU >= {iou_min:.3f}) in {attempts} tries; "
            f"the {NEAREST_POINTS} nearest container "
            f"depths {info['depths_m']} m; per frame {info['frame_points']} -> mean {np.round(point, 3).tolist()} "
            f"(frames within {spread * 100:.1f} cm of it)"
        )
        # frames: each agreeing frame's mask, depth (m) and camera pose (arm_mount), for the run's record (the
        # container file's .npz): the height and the point can be recomputed from them offline
        result = dict(point=point, info=info, iou_min=iou_min, attempts=attempts, rejected=rejected, frames=kept)
        result.update(brim_measurement(heights, height_why, getattr(camera, "detector", "sam3"), log))
        if result["brim_z"] is not None:
            result.update(glass_measurement(kept, result["brim_z"], camera.K(), log))
        return result
    raise NotDetected(
        f"the container not seen in {frames} agreeing frames within {timeout_s:.0f} s ({attempts} tries; rejected: "
        f"{_rejections(rejected)})"
    )


def _heights_agree(zs):
    """A streak's brim heights all within BRIM_Z_AGREE_M of their median (one frame always agrees)."""
    return float(np.max(np.abs(zs - np.median(zs)))) <= BRIM_Z_AGREE_M


def _front_points_agree(points, depths_mean, *, check_3d=True):
    """A streak's brim front-edge detections all agree within BRIM_POINT_AGREE_M (depth, and 3D when K is metric)."""
    if len(depths_mean) <= 1:
        return True
    if float(np.max(np.abs(depths_mean - np.median(depths_mean)))) > BRIM_POINT_AGREE_M:
        return False
    if not check_3d:
        return True
    pts = np.asarray(points, dtype=float)
    med = np.median(pts, axis=0)
    return float(np.max(np.linalg.norm(pts - med, axis=1))) <= BRIM_POINT_AGREE_M


def _rejections(rejected):
    return "; ".join(f"{k} x{n}" for k, n in rejected.items()) or "none"


def brim_measurement(heights, why, detector, log):
    """detect_container's brim height from a streak's per-frame (height, info): dict(brim_z (None when not measured),
    brim_z_info, outline (the last frame's brim points in arm_mount, or None))."""
    if detector != "brim_yolo":
        why = f"{detector} masks the whole container, not the brim"
        return dict(brim_z=None, brim_z_info=dict(why=why), outline=None)
    if why is not None or not heights:
        log(f"brim height: not measured ({why})")
        return dict(brim_z=None, brim_z_info=dict(why=why), outline=None)
    zs = np.array([h for h, _ in heights])
    z = float(np.median(zs))
    info = dict(
        frames_m=np.round(zs, 4).tolist(),
        spread_m=round(float(np.max(np.abs(zs - z))), 4),
        px=[i["px"] for _, i in heights],
        brim_px=[i["brim_px"] for _, i in heights],
        z_iqr_m=heights[-1][1]["z_iqr_m"],
    )
    log(f"brim height: {z:.4f} m in arm_mount (frames {info['frames_m']}, {info['px']} px with depth)")
    return dict(brim_z=z, brim_z_info=info, outline=heights[-1][1]["points"])
