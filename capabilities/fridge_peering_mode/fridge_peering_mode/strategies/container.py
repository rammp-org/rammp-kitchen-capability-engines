"""The food container's grasp strategy (docs/grab-pipeline-spec.md, workstream D): grab_container's
fine-tuned YOLO brim detector finds the brim from the wrist camera, the brim point nearest the
gripper plus a float-demo offset is the grasp point, and grab_container's own hybrid grasp takes it
from there.

Frames: arm.frame (arm_mount, z up) for every point; the fridge front's axes (n into the fridge, a
to the robot's left, up: obstacles.front_axes) for the offsets and the look's geometry.

    pre_look  the tool pose the pipeline's move ends on: the wrist camera grab_container_look_back_m
              (m, level) out of the fridge from the brim's centre as the scan placed it, and
              grab_container_look_up_m (m) over it, less under a low shelf (look_up: the sight line
              to the brim's far edge passes under the shelf over it), looking at the brim.
              grab_container's own view pose (scene.view_pose) with those two numbers: the camera
              upright, the tool rolled toward the grasp's roll so the wrist doesn't turn between the
              look and the pre-grasp.
    grasp     1. detect: grab_container's node finds the brim (its `detect_brim` action, proposed:
                 GrabContainerBrim) from where the arm is: its ring fit's centre, radius and height,
                 the camera image turned upright for the detector. Nothing moves.
              2. the brim point nearest the gripper: the ring's centre less its radius along the
                 level line from the tool to the centre (within SKEW_MAX_DEG of the fridge's
                 normal), plus grab_container_brim_offset_m (in, left, up of the front; the float
                 demo's correction).
              3. grab_container's grasp from that point (grasp.grab, route "hybrid", the detection
                 handed to it in place of its own camera read): its offsets, 80 deg tilt and finger
                 roll make the pose; cuRobo to the pre-grasp as a joint goal (8, 6 or 4 cm back),
                 a streamed straight push (its 12 N stop), the close at its part-open 0.35, a
                 streamed raise of grab_container_lift_m or less under the shelf over it. The
                 pre-grasp is solved and its push and raise body-checked as the can's are
                 (shelf_grab's presolve, pick_pre, wrist_policy, body_check_streams).
              4. a close to grab_container_empty_grip or more is a miss (the take-out's check,
                 kept): the gripper reopens before the raise and the grab fails, the arm holding
                 there.

GrabRefused when nothing moved (the reason says what to do); GrabFailed once the arm moved (it holds
where it is, the gripper as it was or reopened after a miss); a cancel propagates.

Fallback: grab_container without the detect_brim action (its goal rejected, its node not up, no
engine to call it from: NoDetector) -> the container is grabbed by the route it had before the
pipeline, microwave_grab's take-out (shelf_grab.grab_selected, TAKE_OUT: its own body-aware
cavity plan from where the arm is), and every later grasp goes there at once. The log and the
result's "container_path" say which ran (Alex 12-09: a container must not be a sure refusal).
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import shelf_grab as sg
from ..items import from_front
from ..obstacles import front_axes
from . import NoWrist
from ._backoff import BACKOFF_MAX_STEPS, BACKOFF_STEP_M, mask_clipped, step_back_ee

# grab_container's node and the action this strategy needs on it (not there yet: proposed to its
# owner, docs/grab-pipeline-spec.md "D: container")
ACTION_SERVER = "/grab_container/execute_action"
DETECT_ACTION = "detect_brim"
SERVER_WAIT_S = 2.0
# its 5 frames within 3 s (grasp.DETECT_TIMEOUT_S) plus the action's own subscriptions and tf
DETECT_TIMEOUT_S = 15.0
POLL_S = 0.02

BRIM_RADIUS_M = 0.0843  # grab_container grasp.RING_RADIUS_M: the brim's outer radius
# microwave_grab/rim_detection.py nearest-50 stationary multi-frame brim localization:
# at the fridge's shallow viewing angle + partial depth dropouts, ring_in_frame fails or drifts,
# while 5x5 local median/MAD + 50 nearest depth pixels lands directly on the front brim lip.
NEAREST_DEPTH_RANGE = (0.2, 2.0)  # m, valid wrist depth range
NEAREST_POINTS = 50  # nearest locally consistent brim pixels averaged per frame
DEPTH_WINDOW = 5  # local 5x5 masked neighborhood for median/MAD outlier filter
DEPTH_MIN_NEIGHBORS = 5
DEPTH_OUTLIER_FLOOR_M = 0.01
DEPTH_OUTLIER_MAD_SCALE = 3.0 * 1.4826
BRIM_CONF = 0.5
BRIM_CLASS = "grabber"
LOCAL_BRIM_N_FRAMES = 3
LOCAL_BRIM_MASK_IOU = 0.80
LOCAL_BRIM_POINT_AGREE_M = (
    0.035  # reject single-frame depth dropouts (e.g. +12 cm back-wall flicker)
)
LOCAL_BRIM_Z_AGREE_M = 0.020  # Z must agree within 2 cm across the 3 frames
LOCAL_BRIM_TIMEOUT_S = 10.0
LOCAL_BRIM_RADIUS_TOL_M = 0.12
LOCAL_BRIM_FIT_RMS_M = 0.08
LOCAL_BRIM_AGREE_M = 1.0
# Relaxed match tolerance so a noisy initial scan depth never rejects the real brim in front of EE.
BRIM_MATCH_M = 0.45
# Continuous YOLO watch constants (retained for backwards-compatible tests/imports).
APPROACH_WATCH_DIST_M = 0.80
APPROACH_BBOX_FRAC = 0.020
APPROACH_FAST_BBOX_FRAC = 0.020
APPROACH_FAST_CONF = 0.35
BRIM_CREEP_IN_M = 0.05
# the approach turned at most this far off the fridge's normal toward the gripper (a pinch from
# further round scrapes the opening's side)
SKEW_MAX_DEG = 20.0
LOOK_UP_MIN_M = 0.04  # the camera at least this over the brim (lower: the ring fit's rays graze it)
LOOK_MARGIN_M = 0.02  # the sight line this far under the shelf over the container

# ROS parameter -> default (node.py's PARAMS repeats them literally)
PARAMS = {
    "grab_container_brim_offset_m": [0.015, 0.0, 0.0],
    "grab_container_look_back_m": 0.35,
    "grab_container_look_up_m": 0.10,
    "grab_container_direct_stream": True,
}


def problems(cfg) -> list:
    out = []
    off = cfg["grab_container_brim_offset_m"]
    if len(off) != 3 or any(abs(float(v)) > 0.10 for v in off):
        out.append("grab_container_brim_offset_m must be [in, left, up], each within 0.10 m")
    if not 0.15 <= float(cfg["grab_container_look_back_m"]) <= 0.75:
        out.append("grab_container_look_back_m must be in [0.15, 0.75]")
    if not LOOK_UP_MIN_M <= float(cfg["grab_container_look_up_m"]) <= 0.40:
        out.append(f"grab_container_look_up_m must be in [{LOOK_UP_MIN_M}, 0.40]")
    return out


# ------------------------------------------------------------------ the detection


class BrimNotFound(Exception):
    """The detector found no brim it trusts: str() says why."""


class NoDetector(BrimNotFound):
    """grab_container can't be asked for the brim at all (its detect_brim action isn't there yet, or
    no engine to call it from): str() says why. Refused as is, not as a brim out of view."""


NO_DETECT_BRIM = (
    "grab_container has no detect_brim action yet (its goal was refused; or grab_container is "
    "busy with another action): the container can't be grabbed from the shelf view until it has"
)


@dataclass(frozen=True)
class Brim:
    """grab_container's ring fit, in arm.frame: `edge` the outer edge facing the yaw it was asked
    for; `centre` (with the brim's height as z) and `radius` when its node reports them."""

    edge: np.ndarray
    radius: float = BRIM_RADIUS_M
    centre: np.ndarray | None = None
    evidence: dict = field(default_factory=dict)

    def point_facing(self, yaw_deg: float) -> np.ndarray:
        """The outer edge an approach along `yaw_deg` (level) meets first."""
        if self.centre is None or self.evidence.get("method") == "nearest_50":
            return np.asarray(self.edge, dtype=float)
        y = math.radians(yaw_deg)
        return np.asarray(self.centre, dtype=float) - self.radius * np.array(
            [math.cos(y), math.sin(y), 0.0]
        )


def detect_params(yaw_deg: float) -> dict:
    """The proposed detect_brim goal's params: the approach's yaw (deg, arm.frame), as
    grasp.detect_ring takes it."""
    return {"yaw_deg": round(float(yaw_deg), 3)}


def brim_from_payload(payload: dict, frame: str | None = None) -> Brim:
    """A Brim from detect_brim's result payload: `edge` [x, y, z] (grasp.detect_ring's), and its
    evidence (radius, spread_m, fit_rms_m, conf, rejected); `centre` [x, y, z] when the node adds
    it. BrimNotFound when it is in another frame than `frame` or has no edge."""
    if frame and payload.get("frame") not in (None, frame):
        raise BrimNotFound(f"the brim came in {payload['frame']!r}, not {frame!r}")
    if "edge" not in payload:
        raise BrimNotFound(f"grab_container answered with no edge ({sorted(payload)})")
    edge = np.asarray(payload["edge"], dtype=float)
    centre = payload.get("centre")
    if centre is not None:
        centre = np.asarray(centre, dtype=float)
        if centre.shape == (2,):
            centre = np.array([centre[0], centre[1], edge[2]])
    keep = ("radius", "spread_m", "fit_rms_m", "conf", "rejected", "frames")
    return Brim(
        edge=edge,
        radius=float(payload.get("radius", BRIM_RADIUS_M)),
        centre=centre,
        evidence={k: payload[k] for k in keep if k in payload},
    )


def _wait(future, checkpoint, deadline: float, what: str, timeout_s: float):
    """Poll a ROS future, the action's checkpoint between polls (a Stop is not held up)."""
    while not future.done():
        checkpoint()
        if time.monotonic() > deadline:
            raise BrimNotFound(f"grab_container took over {timeout_s:g} s to {what}")
        time.sleep(POLL_S)
    return future.result()


class GrabContainerBrim:
    """The brim from grab_container's running node: its YOLO (loaded on the Jetson's GPU since its
    start) and ring fit through the proposed `detect_brim` action on /grab_container/execute_action
    (rammp_orchestrator_interfaces/ExecuteAction, no token: it moves nothing). `engine`: the
    CapabilityEngine whose action this runs in (the client lives in the action's scope).
    `action_type` / `client`: stand-ins for tests."""

    def __init__(self, engine=None, server=ACTION_SERVER, frame=None, action_type=None,
                 client=None, timeout_s=DETECT_TIMEOUT_S):  # fmt: skip
        self._engine, self._server, self._frame = engine, server, frame
        self._type, self._client, self._timeout = action_type, client, float(timeout_s)
        self.down = ""  # why the detector can't be asked, found by warm(): detect raises it at once
        self._up = False  # warm() saw the server up

    def warm(self) -> None:
        """grab_container keeps its detector warm from its own start; here, in the strategy's warm
        thread while the arm moves out, the action server is waited for (SERVER_WAIT_S) so the
        grasp does not (reviewer 12-09: 2.0 s after the arm arrived). Not up, or no engine:
        `down` says why, and detect raises NoDetector at once."""
        try:
            _, client = self._action()
        except NoDetector as e:
            self.down = str(e)
            return
        if client.wait_for_server(timeout_sec=SERVER_WAIT_S):
            self._up = True
        else:
            self.down = f"grab_container's node is not up ({self._server})"

    def _action(self):
        if self._client is None and self._engine is None:
            raise NoDetector("no engine to reach grab_container's detect_brim from")
        if self._type is None:
            from rammp_orchestrator_interfaces.action import ExecuteAction

            self._type = ExecuteAction
        if self._client is None:
            self._client = self._engine._action_scope().create_action_client(
                self._type, self._server
            )
        return self._type, self._client

    def detect(self, yaw_deg: float, checkpoint, log) -> Brim:
        if self.down:
            raise NoDetector(self.down)
        kind, client = self._action()
        if not self._up and not client.wait_for_server(timeout_sec=SERVER_WAIT_S):
            raise NoDetector(f"grab_container's node is not up ({self._server})")
        goal = kind.Goal(action_id=DETECT_ACTION, params_json=json.dumps(detect_params(yaw_deg)))
        deadline = time.monotonic() + self._timeout
        t0 = time.monotonic()
        handle = _wait(
            client.send_goal_async(goal), checkpoint, deadline, "take the goal", self._timeout
        )
        if not handle.accepted:  # its engine rejects an action_id it doesn't have, and when busy
            raise NoDetector(NO_DETECT_BRIM)
        try:
            got = _wait(
                handle.get_result_async(), checkpoint, deadline, "find the brim", self._timeout
            )
        except BaseException:  # a cancel (or the deadline): its detection stops too
            handle.cancel_goal_async()
            raise
        r = got.result.result if hasattr(got.result, "result") else got.result
        payload = json.loads(r.payload_json or "{}")
        if r.status != type(r).STATUS_SUCCESS:
            why = payload.get("why") or r.error_code or f"status {r.status}"
            raise BrimNotFound(why)
        brim = brim_from_payload(payload, self._frame)
        log(f"grab: grab_container's brim in {time.monotonic() - t0:.1f} s: {brim.evidence}")
        return brim


# ------------------------------------------------------------------ local GPU YOLO brim detector

# One quarter turn counterclockwise (np.rot90): matches grab_container/camera.py so the brim
# YOLO model always receives upright BGR images even when the wrist camera rolls with the gripper.
_QUARTER = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
LOCAL_WARM_WAIT_S = 15.0  # warm() wait for startup model preload before continuing
LOCAL_LOAD_WAIT_S = 30.0  # detect() wait if the model is still loading on GPU
BRIM_WEIGHTS = "food_container_brim_seg.pt"


def resolve_brim_weights(weights=None) -> Path:
    """Path to the fine-tuned food_container_brim_seg.pt weights (installed share or repo tree)."""
    if weights:
        return Path(weights)
    try:
        from microwave_grab import brim_engine

        p = Path(brim_engine.packaged_weights())
        if p.is_file():
            return p
    except Exception:  # noqa: BLE001 -- fall back to source tree lookup
        pass
    caps = Path(__file__).resolve().parents[3]
    for pkg in ("microwave_grab", "grab_container"):
        p = caps / pkg / "models" / BRIM_WEIGHTS
        if p.is_file():
            return p
    raise FileNotFoundError(f"could not locate {BRIM_WEIGHTS} in microwave_grab or grab_container")


def load_brim_model(weights=None, engine_dir: str | None = None, log=lambda s: None):
    """Load the YOLO brim segmentation model on GPU (TensorRT FP16 engine if built, else PyTorch)
    and run a 1-frame dummy warmup so the first container grab has no CUDA JIT stall."""
    wpath = resolve_brim_weights(weights)
    if not wpath.is_file():
        raise FileNotFoundError(f"brim weights not found: {wpath}")
    t0 = time.monotonic()
    lock = None
    try:
        from microwave_grab import brim_engine

        edir = brim_engine.ENGINE_DIR if engine_dir is None else engine_dir
        model = brim_engine.load(wpath, edir, log=log)
        lock = brim_engine.LOCK
    except ImportError:
        from ultralytics import YOLO

        model = YOLO(str(wpath), task="segment")
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    if lock is not None:
        with lock:
            model.predict(dummy, conf=0.5, retina_masks=True, verbose=False)
    else:
        model.predict(dummy, conf=0.5, retina_masks=True, verbose=False)
    log(f"brim YOLO: loaded and warmed {wpath.name} in {time.monotonic() - t0:.2f} s")
    return model


class BrimModelLoader:
    """Loads and GPU-warms the local YOLO brim model once in a background daemon thread at node
    startup. Never raises on startup; any error is surfaced cleanly as NoDetector on demand."""

    def __init__(self, load_fn=None, log=lambda s: None):
        self._load_fn = load_brim_model if load_fn is None else load_fn
        self._log = log
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._started = False
        self._model = None
        self._error = ""

    def start(self) -> BrimModelLoader:
        with self._lock:
            if self._started:
                return self
            self._started = True
        threading.Thread(target=self._run, name="brim_yolo_warm", daemon=True).start()
        return self

    def _run(self) -> None:
        try:
            self._model = self._load_fn(log=self._log)
        except Exception as exc:  # noqa: BLE001 -- image without CUDA/ultralytics falls back cleanly
            self._error = f"local brim YOLO unavailable: {exc}"
            self._log(self._error)
        finally:
            self._ready.set()

    def get(self, checkpoint=lambda: None, timeout_s: float = LOCAL_LOAD_WAIT_S):
        """Return the loaded model, polling `checkpoint()` while waiting; raises NoDetector on
        failure or timeout."""
        self.start()
        deadline = time.monotonic() + float(timeout_s)
        while not self._ready.wait(POLL_S):
            checkpoint()
            if time.monotonic() > deadline:
                raise NoDetector(f"local brim YOLO did not finish loading within {timeout_s:g} s")
        if self._model is None:
            raise NoDetector(self._error or "local brim YOLO failed to load")
        return self._model


def start_brim_preload(log=lambda s: None) -> BrimModelLoader:
    """Start preloading the local YOLO brim model in the background (Capability.__init__)."""
    return BrimModelLoader(log=log).start()


class WristCameraAdapter:
    """Adapts strategies.Wrist (ScannerWrist) to the camera interface grab_container.grasp's
    detect_ring expects: upright BGR colour + aligned float32 depth (metres), intrinsics and
    pose_in_base."""

    def __init__(self, wrist, *, exact_tf: bool = False, fresh: bool = False):
        self._wrist = wrist
        self._exact_tf = bool(exact_tf)
        self._min_stamp: int | None = None
        if fresh and hasattr(wrist, "latest_stamp_ns"):
            self._min_stamp = wrist.latest_stamp_ns()
        self._turns: int | None = None
        self._frame = None
        self.stamp: int | None = None

    def frame(self, timeout: float, after=None):
        floor = self._min_stamp
        if after is not None:
            floor = after if floor is None else max(after, floor)
        deadline = time.monotonic() + max(float(timeout), 0.0)
        while True:
            if self._exact_tf:
                try:
                    f = self._wrist.latest(exact_tf=True)
                except TypeError:
                    f = self._wrist.latest()
            else:
                f = self._wrist.latest()
            if (
                f is not None
                and f.color is not None
                and f.depth is not None
                and (floor is None or f.stamp_ns > floor)
            ):
                break
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.005)
        # Recompute upright quarter-turn per frame so continuous approach watching tracks wrist roll
        R = np.asarray(f.T_S_cam, dtype=float)[:3, :3]
        self._turns = max(range(4), key=lambda k: -(R @ np.linalg.matrix_power(_QUARTER, k))[2, 1])
        self._frame = f
        self.stamp = f.stamp_ns
        rgb = np.asarray(f.color)
        bgr = rgb[:, :, ::-1]  # WristFrame.color is RGB; YOLO / grab_container expects BGR
        dm = np.asarray(f.depth, dtype=np.float32)
        if dm.shape[:2] != bgr.shape[:2]:
            import cv2

            dm = cv2.resize(dm, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        k = self._turns
        return (
            np.ascontiguousarray(np.rot90(bgr, k)),
            np.ascontiguousarray(np.rot90(dm, k)),
        )

    @property
    def turns(self) -> int:
        return int(self._turns or 0)

    def unrotate_mask(self, mask_bool):
        """Rotate a mask from the upright detector image back to the raw wrist camera frame."""
        if mask_bool is None:
            return None
        k = self.turns
        return np.rot90(np.asarray(mask_bool), -k) if k else np.asarray(mask_bool)

    def intrinsics(self):
        if self._frame is None:
            raise BrimNotFound("no wrist camera frame")
        K = np.asarray(self._frame.K, dtype=float)
        h, w = self._frame.color.shape[:2]
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        for _ in range(self._turns or 0):
            fx, fy, cx, cy, w, h = fy, fx, cy, w - 1 - cx, h, w
        return fx, fy, cx, cy

    def pose_in_base(self, stamp=None):
        if self._frame is None:
            raise BrimNotFound("no wrist camera pose")
        T = np.asarray(self._frame.T_S_cam, dtype=float)
        R = T[:3, :3] @ np.linalg.matrix_power(_QUARTER, self._turns or 0)
        return R, T[:3, 3].copy()


class _LockedModel:
    """Serialize Ultralytics .predict() across approach watch and stationary detect_ring calls."""

    def __init__(self, model, lock: threading.Lock, extra_lock=None):
        self._model = model
        self._lock = lock
        self._extra = extra_lock

    def predict(self, *args, **kwargs):
        with self._lock:
            if self._extra is not None:
                with self._extra:
                    return self._model.predict(*args, **kwargs)
            return self._model.predict(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._model, name)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Pairwise mask IoU (matches microwave_grab.rim_detection.mask_iou)."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        return 0.0
    union = int(np.count_nonzero(a | b))
    return float(np.count_nonzero(a & b) / union) if union else 0.0


def select_depth_pixels(depth_m: np.ndarray, mask: np.ndarray, *, center_band: float = 0.50):
    """50 nearest locally consistent depth pixels inside `mask` (microwave_grab.rim_detection),
    preferring the central horizontal band (`center_band` of the upright brim mask's width)
    so specular reflections on the left/right edges of the brim cannot drag the aim sideways.

    Filters out sparse neighborhoods (< 5 valid pixels in a 5x5 masked window) and isolated
    depth spikes (|d - local_median| > max(1 cm, 3 * 1.4826 * local_MAD)) before ranking by
    depth. Returns (ys, xs, stats).
    """
    dm = np.asarray(depth_m, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    xm_all = np.nonzero(m)[1]
    x_center = float(0.5 * (xm_all.min() + xm_all.max())) if len(xm_all) else 0.0
    x_span = float(xm_all.max() - xm_all.min()) if len(xm_all) else 0.0

    def _run(sub_mask: np.ndarray):
        valid = (
            sub_mask
            & np.isfinite(dm)
            & (dm > NEAREST_DEPTH_RANGE[0])
            & (dm < NEAREST_DEPTH_RANGE[1])
        )
        ys, xs = np.nonzero(valid)
        if not len(xs):
            return ys, xs, {"valid_depth_px": 0, "depth_outliers_px": 0}
        image = np.where(valid, dm, np.nan)
        pad = DEPTH_WINDOW // 2
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(image, pad, constant_values=np.nan), (DEPTH_WINDOW, DEPTH_WINDOW)
        )[ys, xs].reshape(len(xs), -1)
        median = np.nanmedian(windows, axis=1)
        mad = np.nanmedian(np.abs(windows - median[:, None]), axis=1)
        tolerance = np.maximum(DEPTH_OUTLIER_FLOOR_M, DEPTH_OUTLIER_MAD_SCALE * mad)
        keep = (np.isfinite(windows).sum(axis=1) >= DEPTH_MIN_NEIGHBORS) & (
            np.abs(dm[ys, xs] - median) <= tolerance
        )
        stats = {"valid_depth_px": int(len(xs)), "depth_outliers_px": int((~keep).sum())}
        ys, xs = ys[keep], xs[keep]
        pick = np.argsort(dm[ys, xs], kind="stable")[:NEAREST_POINTS]
        return ys[pick], xs[pick], stats

    if 0.0 < center_band < 1.0 and x_span >= 8.0:
        half_w = 0.5 * center_band * x_span
        cols = np.arange(m.shape[1], dtype=float)[None, :]
        band_mask = m & (np.abs(cols - x_center) <= half_w)
        ys_b, xs_b, stats_b = _run(band_mask)
        if len(xs_b) >= NEAREST_POINTS:
            stats_b["x_center_px"] = x_center
            stats_b["center_band"] = True
            return ys_b, xs_b, stats_b

    ys, xs, stats = _run(m)
    stats["x_center_px"] = x_center
    stats["center_band"] = False
    return ys, xs, stats


def nearest_brim_point(
    depth_m: np.ndarray,
    mask: np.ndarray,
    intr: tuple[float, float, float, float],
    R_cam: np.ndarray,
    t_cam: np.ndarray,
):
    """Mean of 50 nearest locally consistent brim depth pixels in arm_mount, with horizontal
    pixel pinned to the brim mask's centerline (`x_center_px`) so side reflections never pull
    the grasp off the container's centerline.

    Returns (point_3d, info_dict) or (None, reason_str).
    """
    ys, xs, stats = select_depth_pixels(depth_m, mask)
    if len(xs) < NEAREST_POINTS:
        return None, (
            f"{len(xs)} filtered brim pixels with depth (need {NEAREST_POINTS}; "
            f"valid {stats['valid_depth_px']}, outliers {stats['depth_outliers_px']})"
        )
    zs = np.asarray(depth_m[ys, xs], dtype=float)
    fx, fy, cx, cy = intr
    # Pin horizontal pixel to the upright brim mask's centerline so side reflections cannot bias Y
    xs_use = np.full_like(xs, float(stats.get("x_center_px", float(np.mean(xs)))), dtype=float)
    cam = np.column_stack(((xs_use - cx) * zs / fx, (ys - cy) * zs / fy, zs))
    pts = cam @ np.asarray(R_cam, dtype=float).T + np.asarray(t_cam, dtype=float)
    point = pts.mean(axis=0)
    return point, {
        "mean_depth_m": round(float(zs.mean()), 4),
        "depth_min_m": round(float(zs.min()), 4),
        "depth_max_m": round(float(zs.max()), 4),
        "spread_m": round(float(np.max(np.linalg.norm(pts - point, axis=1))), 4),
        "valid_depth_px": stats["valid_depth_px"],
        "depth_outliers_px": stats["depth_outliers_px"],
        "center_band": bool(stats.get("center_band", False)),
        "mask_px": int(np.count_nonzero(mask)),
    }


class LocalBrim:
    """In-process GPU YOLO brim detector using microwave_grab's stationary multi-frame
    mask-IoU + 50-nearest locally consistent depth pixels method directly on this capability's
    wrist camera frames."""

    def __init__(self, loader: BrimModelLoader | None = None, detect_fn=None, log=lambda s: None):
        self._loader = loader if loader is not None else BrimModelLoader(log=log)
        self._detect_fn = detect_fn
        self._wrist = None
        self.down = ""
        self._watch_lock = threading.Lock()
        self._predict_lock = threading.Lock()
        self._watch_stop: threading.Event | None = None
        self._watch_thread: threading.Thread | None = None
        self._approach_brim: Brim | None = None

    def set_wrist(self, wrist) -> None:
        self._wrist = wrist

    def has_approach_brim(self) -> bool:
        with self._watch_lock:
            return self._approach_brim is not None

    def stop_approach_watch(self) -> None:
        with self._watch_lock:
            ev, th = self._watch_stop, self._watch_thread
            self._watch_stop, self._watch_thread = None, None
        if ev is not None:
            ev.set()
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(0.5)

    def peek_approach_brim(self) -> Brim | None:
        with self._watch_lock:
            return self._approach_brim

    def watch_alive(self) -> bool:
        with self._watch_lock:
            return self._watch_thread is not None and self._watch_thread.is_alive()

    def take_approach_brim(self) -> Brim | None:
        """Stop the continuous approach watcher and return its latched Brim (or None)."""
        self.stop_approach_watch()
        with self._watch_lock:
            got, self._approach_brim = self._approach_brim, None
        return got

    def start_approach_watch(self, c_scan, yaw_deg: float, log=lambda s: None) -> None:
        """Continuously run local YOLO on incoming wrist frames during the final approach and
        latch the first unclipped brim taking >= APPROACH_BBOX_FRAC of the frame."""
        self.stop_approach_watch()
        with self._watch_lock:
            self._approach_brim = None
        if self.down or self._detect_fn is not None:
            return
        if self._wrist is None or isinstance(self._wrist, NoWrist):
            return
        stop_ev = threading.Event()
        c_scan_arr = np.asarray(c_scan, dtype=float)
        th = threading.Thread(
            target=self._watch_loop,
            args=(c_scan_arr, float(yaw_deg), stop_ev, log),
            name="brim_approach_watch",
            daemon=True,
        )
        with self._watch_lock:
            self._watch_stop = stop_ev
            self._watch_thread = th
        th.start()

    def _watch_loop(
        self, c_scan: np.ndarray, yaw_deg: float, stop_ev: threading.Event, log
    ) -> None:
        try:
            model = self._loader.get(checkpoint=lambda: None, timeout_s=2.0)
            from grab_container import grasp
        except Exception:  # noqa: BLE001 -- stationary detect handles errors cleanly
            return
        try:
            from microwave_grab import brim_engine

            extra_lock = brim_engine.LOCK
        except ImportError:
            extra_lock = None
        locked_model = _LockedModel(model, self._predict_lock, extra_lock)

        a = grasp.grasp_orientation(yaw_deg)[:2, 2]
        a = a / max(float(np.linalg.norm(a)), 1e-6)
        cam = WristCameraAdapter(self._wrist, exact_tf=True)
        last_stamp = None
        hits: list[tuple] = []  # (ring, conf, bbox_frac)
        t0 = time.monotonic()

        while not stop_ev.is_set():
            got = cam.frame(timeout=0.06, after=last_stamp)
            if got is None:
                continue
            bgr, dm = got
            last_stamp = cam.stamp
            try:
                R_cam, t_cam = cam.pose_in_base(last_stamp)
                intr = cam.intrinsics()
            except Exception:  # noqa: BLE001
                continue
            # Only predict during the final approach (within APPROACH_WATCH_DIST_M of scan brim)
            if float(np.linalg.norm(t_cam - c_scan)) > APPROACH_WATCH_DIST_M:
                continue
            try:
                res = locked_model.predict(bgr, conf=grasp.CONF, retina_masks=True, verbose=False)[
                    0
                ]
            except Exception:  # noqa: BLE001
                continue
            if res.masks is None or res.boxes is None or len(res.boxes) == 0:
                continue
            classes = res.boxes.cls.tolist()
            idx = [i for i, c in enumerate(classes) if res.names[int(c)] == grasp.GRAB_CLASS]
            if not idx:
                continue
            best = max(idx, key=lambda i: float(res.boxes.conf[i]))
            conf = float(res.boxes.conf[best])
            m = res.masks.data[best].cpu().numpy() > 0.5
            edges_m = mask_clipped(m)
            if hasattr(self._wrist, "show_mask"):
                self._wrist.show_mask(
                    cam.unrotate_mask(m),
                    label=f"YOLO brim {conf:.2f}",
                    clipped=bool(edges_m),
                    hold_s=4.0,
                )
            if edges_m:
                continue
            h_img, w_img = m.shape[:2]
            xyxy = res.boxes.xyxy[best].cpu().numpy()
            bbox_frac = float(max(0.0, xyxy[2] - xyxy[0]) * max(0.0, xyxy[3] - xyxy[1])) / max(
                float(h_img * w_img), 1.0
            )
            if bbox_frac < APPROACH_BBOX_FRAC:
                continue
            ov = {
                k: v
                for k, v in (
                    ("RADIUS_TOL_M", LOCAL_BRIM_RADIUS_TOL_M),
                    ("FIT_RMS_M", LOCAL_BRIM_FIT_RMS_M),
                )
                if hasattr(grasp, k)
            }
            with sg.constants(grasp, **ov):
                ring = grasp.ring_in_frame(m, dm, intr, R_cam, t_cam)
            if isinstance(ring, str):
                continue
            c_xy, r_fit, h_fit, rms = ring
            if float(np.linalg.norm(np.asarray(c_xy, float) - c_scan[:2])) > BRIM_MATCH_M:
                continue
            hits.append((ring, conf, bbox_frac))
            use = hits[-1:]
            edges = np.array([[*(c - r * a), h] for (c, r, h, _), _, _ in use])
            edge = np.median(edges, axis=0)
            spread = 0.0
            r_med = float(np.median([r for (_, r, _, _), _, _ in use]))
            y = math.radians(yaw_deg)
            centre = np.array(
                [edge[0] + r_med * math.cos(y), edge[1] + r_med * math.sin(y), edge[2]]
            )
            if stop_ev.is_set():
                return
            brim = Brim(
                edge=edge,
                radius=r_med,
                centre=centre,
                evidence={
                    "radius": r_med,
                    "spread_m": spread,
                    "fit_rms_m": max(rms for (*_, rms), _, _ in use),
                    "conf": min(c for _, c, _ in use),
                    "bbox_frac": round(max(bf for _, _, bf in use), 3),
                    "frames": len(use),
                    "source": "approach_watch",
                },
            )
            with self._watch_lock:
                self._approach_brim = brim
            log(
                f"grab: brim YOLO latched on approach in {time.monotonic() - t0:.2f} s "
                f"(bbox {brim.evidence['bbox_frac'] * 100:.0f}%, conf {brim.evidence['conf']:.2f}, "
                f"frames {len(use)})"
            )
            return

    def warm(self) -> None:
        try:
            self._loader.get(timeout_s=LOCAL_WARM_WAIT_S)
        except NoDetector as e:
            self.down = str(e)

    def check_clipped(
        self, checkpoint, log, after: int | None = None
    ) -> tuple[bool, list[str], int | None]:
        """Quick 1-frame YOLO check on the latest upright wrist frame: returns
        (clipped, edges, stamp_ns)."""
        if self.down or self._detect_fn is not None:
            return False, [], after
        if self._wrist is None or isinstance(self._wrist, NoWrist):
            return False, [], after
        try:
            model = self._loader.get(checkpoint=checkpoint)
        except NoDetector:
            return False, [], after
        cam = WristCameraAdapter(self._wrist, fresh=(after is None))
        got = cam.frame(timeout=1.5, after=after)
        if got is None:
            return False, [], after
        bgr, _dm = got
        try:
            from microwave_grab import brim_engine

            extra_lock = brim_engine.LOCK
        except ImportError:
            extra_lock = None
        res = _LockedModel(model, self._predict_lock, extra_lock).predict(
            bgr, conf=0.35, retina_masks=True, verbose=False
        )
        if not res or res[0].masks is None or len(res[0].masks.data) == 0:
            return True, ["not_seen"], cam.stamp
        boxes = res[0].boxes
        best_i = 0
        if boxes is not None and len(boxes):
            try:
                from grab_container import grasp

                grab_cls = getattr(grasp, "GRAB_CLASS", None)
            except ImportError:
                grab_cls = None
            idx = list(range(len(boxes)))
            if grab_cls is not None and getattr(res[0], "names", None):
                idx = [i for i in idx if res[0].names[int(boxes.cls[i])] == grab_cls]
            if not idx:
                return True, ["not_seen"], cam.stamp
            best_i = max(idx, key=lambda i: float(boxes.conf[i]))
        conf = float(boxes.conf[best_i].item()) if boxes is not None and len(boxes) else 0.0
        mask = res[0].masks.data[best_i].cpu().numpy() > 0.5
        edges = mask_clipped(mask)
        if hasattr(self._wrist, "show_mask"):
            self._wrist.show_mask(
                cam.unrotate_mask(mask),
                label=f"YOLO brim {conf:.2f}",
                clipped=bool(edges),
                hold_s=6.0,
            )
        return bool(edges), edges, cam.stamp

    def detect(self, yaw_deg: float, checkpoint, log) -> Brim:
        if self.down:
            raise NoDetector(self.down)
        if self._wrist is None or isinstance(self._wrist, NoWrist):
            raise NoDetector("no wrist camera for local brim YOLO")
        model = self._loader.get(checkpoint=checkpoint)
        t0 = time.monotonic()
        if self._detect_fn is not None:
            cam = WristCameraAdapter(self._wrist, fresh=True)
            try:
                edge, ev = self._detect_fn(cam, model, yaw_deg, checkpoint)
            except Exception as e:
                if type(e).__name__ == "Abort":
                    raise BrimNotFound(str(e)) from e
                raise
            edge = np.asarray(edge, dtype=float)
            r = float(ev.get("radius", BRIM_RADIUS_M))
            y = math.radians(yaw_deg)
            centre = np.array([edge[0] + r * math.cos(y), edge[1] + r * math.sin(y), edge[2]])
            log(f"grab: local YOLO brim in {time.monotonic() - t0:.2f} s: {ev}")
            return Brim(edge=edge, radius=r, centre=centre, evidence=dict(ev))

        try:
            from microwave_grab import brim_engine

            extra_lock = brim_engine.LOCK
        except ImportError:
            extra_lock = None
        locked_model = _LockedModel(model, self._predict_lock, extra_lock)

        # Stationary multi-frame detection with exact-timestamp TF (microwave_grab method +
        # 3D point agreement gate to reject single-frame back-wall depth dropouts):
        # keep a small rolling window and finish as soon as LOCAL_BRIM_N_FRAMES frames agree
        # in mask IoU (>= LOCAL_BRIM_MASK_IOU), 3D position (<= LOCAL_BRIM_POINT_AGREE_M),
        # and Z (<= LOCAL_BRIM_Z_AGREE_M).
        cam = WristCameraAdapter(self._wrist, exact_tf=True, fresh=True)
        deadline = t0 + LOCAL_BRIM_TIMEOUT_S
        last_stamp = None
        recent: list[dict] = []
        rejected: dict[str, int] = {}
        attempts = 0
        while time.monotonic() < deadline:
            checkpoint()
            got = cam.frame(timeout=0.25, after=last_stamp)
            if got is None:
                continue
            bgr, dm = got
            last_stamp = cam.stamp
            attempts += 1
            try:
                R_cam, t_cam = cam.pose_in_base(last_stamp)
                intr = cam.intrinsics()
            except Exception as exc:  # noqa: BLE001
                why = f"no TF/intrinsics ({type(exc).__name__})"
                rejected[why] = rejected.get(why, 0) + 1
                continue
            res = locked_model.predict(bgr, conf=BRIM_CONF, retina_masks=True, verbose=False)[0]
            if res.masks is None or res.boxes is None or len(res.boxes) == 0:
                rejected["no brim mask"] = rejected.get("no brim mask", 0) + 1
                continue
            classes = res.boxes.cls.tolist()
            names = getattr(res, "names", None) or {}
            idx = [i for i, c in enumerate(classes) if names.get(int(c)) == BRIM_CLASS]
            if not idx:
                rejected[f"no {BRIM_CLASS!r} class"] = (
                    rejected.get(f"no {BRIM_CLASS!r} class", 0) + 1
                )
                continue
            best = max(idx, key=lambda i: float(res.boxes.conf[i]))
            conf = float(res.boxes.conf[best])
            mask = res.masks.data[best].cpu().numpy() > 0.5
            if mask.shape != dm.shape:
                import cv2

                mask = (
                    cv2.resize(
                        mask.astype(np.uint8),
                        (dm.shape[1], dm.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    > 0
                )
            pt, info = nearest_brim_point(dm, mask, intr, R_cam, t_cam)
            if pt is None:
                if hasattr(self._wrist, "show_mask"):
                    self._wrist.show_mask(
                        cam.unrotate_mask(mask),
                        label=f"brim {conf:.2f} (low depth)",
                        clipped=True,
                        hold_s=4.0,
                    )
                rejected[str(info)] = rejected.get(str(info), 0) + 1
                continue
            if hasattr(self._wrist, "show_mask"):
                self._wrist.show_mask(
                    cam.unrotate_mask(mask),
                    label=f"brim {conf:.2f} d={info['mean_depth_m']:.2f}m",
                    clipped=False,
                    hold_s=6.0,
                )
            shot = {"mask": mask, "point": pt, "conf": conf, "info": info}
            # Find the largest clique in `recent` that agrees with this shot on IoU + 3D + Z
            mates = [
                s
                for s in recent
                if mask_iou(mask, s["mask"]) >= LOCAL_BRIM_MASK_IOU
                and float(np.linalg.norm(pt - s["point"])) <= LOCAL_BRIM_POINT_AGREE_M
                and abs(float(pt[2] - s["point"][2])) <= LOCAL_BRIM_Z_AGREE_M
            ]
            # Keep only pairwise-consistent mates + current shot
            clique = [shot]
            for s in reversed(mates):
                if all(
                    mask_iou(s["mask"], c["mask"]) >= LOCAL_BRIM_MASK_IOU
                    and float(np.linalg.norm(s["point"] - c["point"])) <= LOCAL_BRIM_POINT_AGREE_M
                    and abs(float(s["point"][2] - c["point"][2])) <= LOCAL_BRIM_Z_AGREE_M
                    for c in clique
                ):
                    clique.append(s)
                    if len(clique) >= LOCAL_BRIM_N_FRAMES:
                        break
            if recent and len(mates) == 0:
                rejected["frame disagreed (IoU or 3D > 3.5 cm)"] = (
                    rejected.get("frame disagreed (IoU or 3D > 3.5 cm)", 0) + 1
                )
            recent.append(shot)
            if len(recent) > 8:
                recent.pop(0)
            if len(clique) < LOCAL_BRIM_N_FRAMES:
                continue
            streak = list(reversed(clique))
            pts = np.asarray([s["point"] for s in streak], dtype=float)
            edge = pts.mean(axis=0)
            frames_spread = float(np.max(np.linalg.norm(pts - edge, axis=1)))
            iou_min = (
                min(
                    mask_iou(a["mask"], b["mask"])
                    for i, a in enumerate(streak)
                    for b in streak[i + 1 :]
                )
                if len(streak) > 1
                else 1.0
            )
            y = math.radians(yaw_deg)
            centre = np.array(
                [
                    edge[0] + BRIM_RADIUS_M * math.cos(y),
                    edge[1] + BRIM_RADIUS_M * math.sin(y),
                    edge[2],
                ]
            )
            ev = {
                "method": "nearest_50",
                "frames": len(streak),
                "attempts": attempts,
                "iou_min": round(iou_min, 3),
                "conf": round(min(s["conf"] for s in streak), 3),
                "mean_depth_m": round(
                    float(np.mean([s["info"]["mean_depth_m"] for s in streak])), 4
                ),
                "frames_spread_m": round(frames_spread, 4),
                "spread_m": round(max(s["info"]["spread_m"] for s in streak), 4),
                "valid_depth_px": streak[-1]["info"]["valid_depth_px"],
                "depth_outliers_px": streak[-1]["info"]["depth_outliers_px"],
                "frame_points": np.round(pts, 4).tolist(),
                "radius": BRIM_RADIUS_M,
            }
            log(
                f"grab: local YOLO brim (nearest-50) in {time.monotonic() - t0:.2f} s: "
                f"{len(streak)} frames agree (IoU >= {iou_min:.3f}) in {attempts} tries, "
                f"d={ev['mean_depth_m']:.3f} m, per-frame {ev['frame_points']} -> "
                f"edge {np.round(edge, 4).tolist()} (spread {frames_spread * 100:.1f} cm)"
            )
            return Brim(edge=edge, radius=BRIM_RADIUS_M, centre=centre, evidence=ev)

        why_summary = "; ".join(f"{k} x{n}" for k, n in rejected.items()) or "no exact-TF frames"
        raise BrimNotFound(
            f"brim not seen in {LOCAL_BRIM_N_FRAMES} agreeing frames within "
            f"{LOCAL_BRIM_TIMEOUT_S:.0f} s ({attempts} tries; rejected: {why_summary})"
        )


# ------------------------------------------------------------------ geometry (pure)


def brim_centre_scan(item, front, cfg) -> np.ndarray:
    """Where the scan puts the brim's centre (arm.frame): the item's box centre, laterally and in
    depth, grab_brim_height_m over its shelf."""
    return from_front(
        front,
        (
            float(item.depth) + float(item.size[0]) / 2.0,
            float(item.lateral),
            float(item.bottom) + float(cfg["grab_brim_height_m"]),
        ),
    )


def approach_yaw(centre, tool, front, max_skew_deg: float = SKEW_MAX_DEG) -> tuple:
    """(yaw deg, skew deg): the level line from the tool to the brim's centre, turned back to within
    `max_skew_deg` of the fridge's normal; skew is that line's angle off the normal, unclamped."""
    n = front_axes(front)[0]
    yaw_n = math.degrees(math.atan2(float(n[1]), float(n[0])))
    d = (np.asarray(centre, dtype=float) - np.asarray(tool, dtype=float))[:2]
    if float(np.linalg.norm(d)) < 1e-6:
        return yaw_n, 0.0
    skew = (math.degrees(math.atan2(float(d[1]), float(d[0]))) - yaw_n + 180.0) % 360.0 - 180.0
    return yaw_n + max(-max_skew_deg, min(max_skew_deg, skew)), skew


def brim_offset(front, cfg) -> np.ndarray:
    """grab_container_brim_offset_m (in, left, up of the fridge's front) in arm.frame."""
    n, a, up = front_axes(front)
    off = [float(v) for v in cfg["grab_container_brim_offset_m"]]
    return off[0] * n + off[1] * a + off[2] * up


def container_raise(item, front, cfg, above=None) -> float:
    """The raise: grab_container_lift_m, or less under the shelf over the container (its room less
    grab_headroom_margin_m), at least shelf_grab's CAN_RAISE_FLOOR_M (Grab ready refuses less room
    than the lift and its margin)."""
    if cfg.get("_confirm_ceiling"):
        return min(float(cfg["grab_container_lift_m"]), float(cfg["grab_min_raise_m"]))
    room = sg.headroom(item, front, cfg, above) - float(cfg["grab_headroom_margin_m"])
    return max(sg.CAN_RAISE_FLOOR_M, min(float(cfg["grab_container_lift_m"]), room))


def look_up(item, front, cfg, above=None) -> tuple:
    """(m, note): the camera's height over the brim at the look: grab_container_look_up_m, or less
    so the sight line from it to the brim's far edge passes LOOK_MARGIN_M under the shelf over the
    container where it enters the fridge (at the front, or at the camera if that is inside); at
    least LOOK_UP_MIN_M (the note says when that floor holds, the line then cut by the shelf)."""
    back = float(cfg["grab_container_look_back_m"])
    want = float(cfg["grab_container_look_up_m"])
    zc = float(item.depth) + float(item.size[0]) / 2.0
    hb = float(item.bottom) + float(cfg["grab_brim_height_m"])
    top = float(item.bottom) + float(item.size[2])
    limit = top + sg.headroom(item, front, cfg, above) - LOOK_MARGIN_M
    zf, zcam = zc + BRIM_RADIUS_M, zc - back
    z0 = max(0.0, zcam)
    most = (limit - hb) * (zf - zcam) / (zf - z0)
    if most >= want:
        return want, ""
    if most >= LOOK_UP_MIN_M:
        return (
            most,
            f"the look {most * 100:.1f} cm over the brim (not {want * 100:.0f}): the shelf over it",
        )
    return LOOK_UP_MIN_M, (
        f"the look {LOOK_UP_MIN_M * 100:.0f} cm over the brim: the shelf over it leaves "
        f"{max(most, 0.0) * 100:.1f} cm, so it may hide the brim's far side"
    )


def tool_T_cam(T_cam_G) -> tuple:
    """(R, t): the camera in the tool frame (scene.view_pose's tool_T_cam) from arm_views' T_cam_G
    (the tool frame in the camera's)."""
    T = np.asarray(T_cam_G, dtype=float)
    R = T[:3, :3].T
    return R, -R @ T[:3, 3]


# ------------------------------------------------------------------ the strategy


class ContainerStrategy:
    """docs/grab-pipeline-spec.md's GraspStrategy for the food container. `detector`: a
    GrabContainerBrim (or a stand-in with detect(yaw_deg, checkpoint, log) -> Brim). `libs`:
    (grasp, scene, stream) stand-ins for grab_container's modules; `presolve`: shelf_grab's
    presolve_pres by default with the real modules, none with stand-ins. `execute` is the grab's
    (strategy_for's deps); the camera -> tool transform and the row above come with each call's
    GrabEnv."""

    route = sg.TAKE_OUT
    # pre-open the fingers to grab_container's GRIP_OPEN (0.35) in parallel with the move-out
    move_out_gripper = 0.35

    def __init__(self, detector, libs=None, presolve="default", execute=True, world=None,
                 base_ok=None, take_out=None, robot_description=None, **_):  # fmt: skip
        self.detector, self._libs_in = detector, libs
        self.execute = bool(execute)
        self.world, self.base_ok = world, base_ok or (lambda: None)
        self.robot_description = robot_description
        # shelf_grab.grab_selected's stand-in (tests); the take-out when there is no detect_brim
        self._take_out = take_out or sg.grab_selected
        self.no_detector = ""  # why the brim detector can't be asked: the take-out from then on
        self.last = {}  # the last grasp's brim and path (a failure's bundle)
        self.presolve = (
            (sg.presolve_pres if libs is None else None) if presolve == "default" else presolve
        )
        self._warmed = set()
        self._ahead = None  # (the item's key, shelf_grab.TakeOutPlan or None, why): warm's plan

    def libs(self):
        if self._libs_in is None:
            from grab_container import grasp, scene, stream

            self._libs_in = (grasp, scene, stream)
        return self._libs_in

    @property
    def settle(self) -> bool:
        """Skip stationary settle when continuous approach YOLO latched an unclipped brim."""
        return not (isinstance(self.detector, LocalBrim) and self.detector.has_approach_brim())

    def stop_watch(self) -> None:
        if isinstance(self.detector, LocalBrim):
            self.detector.stop_approach_watch()

    def warm(self, item, front, cfg, env=None) -> None:
        """Import grab_container's modules (their first import takes seconds) and ask the detector
        to warm; once per item. With LocalBrim, also starts continuous YOLO watching during the
        final approach so an unclipped brim >= 18-25% frame area is latched with 0 s wait. With no
        detect_brim (the take-out, the module's Fallback) and the move out ending on the pre-look
        (env.q_pre): the take-out planned from there while the arm moves."""
        if item.item_id not in self._warmed:
            self.libs()
            self.detector.warm()
            down = getattr(self.detector, "down", "")
            if down and not self.no_detector:  # the take-out from the grasp's start, no wait there
                self.no_detector = down
            self._warmed.add(item.item_id)
        if (
            not self.no_detector
            and isinstance(self.detector, LocalBrim)
            and env is not None
            and not isinstance(env.wrist, NoWrist)
        ):
            self.detector.set_wrist(env.wrist)
        self._plan_ahead(item, front, cfg, env)

    def _plan_ahead(self, item, front, cfg, env) -> None:
        self._drop_ahead()
        q_pre = None if env is None else getattr(env, "q_pre", None)
        arm = None if env is None else getattr(env, "planner", None)
        if not self.no_detector or q_pre is None or arm is None:
            return  # detect_brim's path, no end joints or no arm: planned at the grasp
        try:
            plan = sg.take_out_ahead(item, front, {**PARAMS, **cfg}, arm, q_pre, above=env.above,
                                     world=self.world)  # fmt: skip
            self._ahead = (item.item_id, plan, "")
        except Exception as exc:  # noqa: BLE001 -- the grasp plans it again and says why
            self._ahead = (item.item_id, None, repr(exc))

    def _drop_ahead(self) -> None:
        got, self._ahead = self._ahead, None
        if got is not None and got[1] is not None:
            got[1].close()

    def _planned(self, item, log):
        """warm's take-out plan for `item` (None: none, logged why)."""
        got, self._ahead = self._ahead, None
        if got is None:
            return None
        iid, plan, why = got
        if iid != item.item_id or plan is None:
            if plan is not None:
                plan.close()
            if why:
                log(f"grab: the take-out not planned ahead ({why}): planned here")
            return None
        return plan

    def pre_look(self, item, front, cfg, env=None) -> np.ndarray:
        """The tool pose (4x4, arm.frame) of the look at the brim (the module's docstring)."""
        if env is None:
            raise ValueError("pre_look needs the camera -> tool transform (GrabEnv.T_cam_tool)")
        above = env.above
        cfg = {**PARAMS, **cfg}
        grasp, scene, _ = self.libs()
        n = front_axes(front)[0]
        yaw = math.degrees(math.atan2(float(n[1]), float(n[0])))
        up, _ = look_up(item, front, cfg, above)
        with sg.constants(
            scene, VIEW_BACK_M=float(cfg["grab_container_look_back_m"]), VIEW_UP_M=up
        ):
            _pos, quat = scene.view_pose(
                brim_centre_scan(item, front, cfg),
                grasp.grasp_orientation(yaw),
                tool_T_cam(env.T_cam_tool),
            )
        from scipy.spatial.transform import Rotation

        R_view = Rotation.from_quat(quat).as_matrix()
        # scene.view_pose rolls the tool 90 deg toward R_grasp and only cancels the horizontal
        # component of the camera lever swing, dropping the camera ~6.2 cm below p_cam. Recompute
        # p_tool from R_view so the rolled camera lands at the requested back/up view point.
        _, t_tc = tool_T_cam(env.T_cam_tool)
        n_h = np.array([n[0], n[1], 0.0], dtype=float)
        n_h /= max(float(np.linalg.norm(n_h)), 1e-6)
        p_cam_want = (
            brim_centre_scan(item, front, cfg)
            - float(cfg["grab_container_look_back_m"]) * n_h
            + np.array([0.0, 0.0, up], dtype=float)
        )
        T = np.eye(4)
        T[:3, :3] = R_view
        T[:3, 3] = p_cam_want - R_view @ t_tc
        return T

    def grasp(self, item, front, cfg, arm, ctx, log, env=None) -> dict:
        cfg = {**PARAMS, **cfg}
        execute = self.execute
        above = None if env is None else env.above
        grasp, _, stream = self.libs()
        cls = str(item.cls)
        tool = np.asarray(arm.get_state()["ee_pos"][:3], dtype=float)
        c_scan = brim_centre_scan(item, front, cfg)
        yaw0, _ = approach_yaw(c_scan, tool, front)
        self.last = {"scan_centre": c_scan.tolist(), "yaw0_deg": yaw0}
        if self.no_detector:
            return self._fallback(item, front, cfg, arm, ctx, log, above, self.no_detector)
        ctx.progress("detect", 0.0, f"{cls.capitalize()}: finding its brim")
        if hasattr(self.detector, "set_wrist") and env is not None:
            self.detector.set_wrist(env.wrist)
        urdf = self.robot_description() if self.robot_description is not None else None
        brim = None
        backed = 0
        while brim is None:
            try:
                brim = self.detector.detect(yaw0, ctx.checkpoint, log)
                break
            except NoDetector as e:
                self.no_detector = str(e)
                return self._fallback(item, front, cfg, arm, ctx, log, above, self.no_detector)
            except BrimNotFound as e:
                if execute and isinstance(self.detector, LocalBrim) and backed < BACKOFF_MAX_STEPS:
                    log(
                        f"grab: {cls} brim not detected ({e}) -- backing EE "
                        f"{BACKOFF_STEP_M * 100:.0f} cm ({backed + 1}/{BACKOFF_MAX_STEPS})"
                    )
                    if step_back_ee(arm, front, BACKOFF_STEP_M, ctx=ctx, log=log, urdf=urdf):
                        backed += 1
                        tool = np.asarray(arm.get_state()["ee_pos"][:3], dtype=float)
                        yaw0, _ = approach_yaw(c_scan, tool, front)
                        continue
                raise sg.GrabRefused(
                    f"the {cls}'s brim isn't seen from here ({e}): "
                    "check it is in view, then Grab again"
                ) from e
        centre = brim.centre if brim.centre is not None else c_scan
        off_scan = scan_miss(brim, c_scan, yaw0)
        self.last.update(
            path="detect_brim",
            brim_edge=np.asarray(brim.edge).tolist(),
            brim_centre=None if brim.centre is None else np.asarray(brim.centre).tolist(),
            brim_radius=brim.radius,
            brim_evidence=brim.evidence,
            scan_miss_m=off_scan,
        )
        if off_scan > BRIM_MATCH_M:
            raise sg.GrabRefused(
                f"the brim found is {off_scan * 100:.0f} cm from the {cls} chosen: another "
                "container? "
                "Choose it again"
            )
        ctx.progress("plan", 0.0, f"{cls.capitalize()}: planning the grasp on its brim")
        use_direct = (
            bool(cfg.get("grab_container_direct_stream", True))
            and hasattr(stream, "stream_move")
            and hasattr(stream, "tool_state")
            and hasattr(stream, "FilletPath")
        )
        if use_direct:
            # Push straight in along the fridge normal (no 20 deg diagonal skew across the shelf)
            n = front_axes(front)[0]
            yaw = math.degrees(math.atan2(float(n[1]), float(n[0])))
            skew = 0.0
        else:
            yaw, skew = approach_yaw(centre, tool, front)
        edge = brim.point_facing(yaw)
        d = brim_offset(front, cfg)
        point = edge + d
        lift = container_raise(item, front, cfg, above)
        log(
            f"grab: {item.item_id} by grab_container's hybrid grasp: brim edge "
            f"{np.round(edge, 3).tolist()} (the point nearest the gripper, yaw {yaw:.0f} deg, "
            f"{skew:.0f} off the fridge's normal), + {np.round(d * 100, 1).tolist()} cm "
            f"(grab_container_brim_offset_m), raise {lift * 100:.1f} cm"
            + ("" if execute else " -- planned only")
        )

        src = "local_brim_yolo" if isinstance(self.detector, LocalBrim) else "grab_container_node"

        def located(*_a, **_k):  # grasp.grab's own camera read, answered by this detection
            return point, src, None, brim.evidence

        empty = float(cfg["grab_container_empty_grip"])

        def held():  # right after the close, before the raise: the take-out's miss check
            pos = float(arm.gripper_state().position)
            if pos >= empty:
                arm.gripper(grasp.GRIP_OPEN, timeout_s=grasp.GRIP_SETTLE_S, force=grasp.GRIP_FORCE,
                            speed=grasp.GRIP_SPEED)  # fmt: skip
                raise grasp.Abort(
                    f"{sg.MISSED}: the gripper closed to {pos:.3f} (grab_container_empty_grip "
                    f"{empty:g}), reopened; nothing lifted"
                )
            log(f"grab: the gripper closed on the brim at {pos:.3f}")
            on_closed = getattr(ctx, "gripper_closed", None)
            if on_closed is not None:
                on_closed()

        self.base_ok()
        ctx.checkpoint()
        if not use_direct:
            from ..obstacles import curobo_guard_boxes

            if self.world is not None and not self.world.push(
                sg.curobo_boxes(item, front, cfg, above) + curobo_guard_boxes(front, cfg), "grab"
            ):
                raise sg.GrabRefused("cuRobo did not take the fridge's and the shelves' boxes")
        q_start = np.asarray(arm.raw_joints(), dtype=float)
        stream_abort = getattr(stream, "Abort", grasp.Abort)
        try:
            if use_direct:
                out = self._direct_stream(
                    grasp,
                    stream,
                    item,
                    front,
                    cfg,
                    arm,
                    ctx,
                    log,
                    execute,
                    edge,
                    yaw,
                    lift,
                    held,
                    brim_radius=brim.radius,
                )
            else:
                out = self._hybrid(
                    grasp, stream, item, front, cfg, arm, ctx, log, execute, above,
                    point, yaw, centre, lift, located, held,
                )  # fmt: skip
        except (grasp.Abort, stream_abort) as e:
            if sg._moved(arm, q_start):
                raise sg.GrabFailed(str(e)) from e
            raise sg.GrabRefused(str(e)) from e
        log(f"grab: {item.item_id}: the container's path: detect_brim + grab_container's grasp")
        return {
            **out,
            "motion_route": out.get("route"),
            "route": self.route,
            "item_id": item.item_id,
            "container_path": "detect_brim",
            "brim": {
                "edge": np.asarray(edge).tolist(),
                "centre": None if brim.centre is None else np.asarray(brim.centre).tolist(),
                "radius": brim.radius,
                **brim.evidence,
            },
            "brim_offset": d.tolist(),
            "approach_yaw_deg": yaw,
            "raise_m": lift,
        }

    def _fallback(self, item, front, cfg, arm, ctx, log, above, why) -> dict:
        """microwave_grab's take-out (shelf_grab.grab_selected's TAKE_OUT) from where the arm is:
        the module's Fallback."""
        log(
            f"grab: {item.item_id}: the container's path: microwave_grab's take-out (fallback: "
            f"{why})"
        )
        self.last["path"] = "take_out"
        self.last["fallback_why"] = why
        ctx.progress("plan", 0.0, f"{str(item.cls).capitalize()}: the take-out")
        planned = self._planned(item, log)
        more = {} if planned is None else {"planned": planned}
        try:
            out = self._take_out(
                item, front=front, cfg=cfg, arm=arm, ctx=ctx, log=log, world=self.world,
                execute=self.execute, above=above, base_ok=self.base_ok, **more,
            )  # fmt: skip
        finally:
            if planned is not None:  # refused before the take-out took it: its checker closed
                planned.close()
        return {**out, "container_path": "take_out", "container_fallback": why}

    def _predict_stream_segment(self, urdf_xml, q_start, p0, R0, p1, R1, n_steps: int = 12):
        """Predict joint path along linear tool motion (p0, R0) -> (p1, R1) in arm_mount via
        local damped-least-squares IK so MoveGuard checks body clearance before streaming."""
        from scipy.spatial.transform import Rotation

        from .. import pre_grasp as pg
        from ._backoff import _wrapped

        chain, T_tip = pg._cached_tool_chain(urdf_xml)
        rot_vec = (Rotation.from_matrix(R1) * Rotation.from_matrix(R0).inv()).as_rotvec()
        q = np.asarray(q_start, dtype=float).copy()
        qs = [q.copy()]
        for i in range(1, n_steps + 1):
            u = i / float(n_steps)
            T_k = np.eye(4)
            T_k[:3, :3] = (Rotation.from_rotvec(u * rot_vec) * Rotation.from_matrix(R0)).as_matrix()
            T_k[:3, 3] = (1.0 - u) * p0 + u * p1
            got, why = chain.ik(T_k, q, T_tip, q_rest=q_start, rest_gain=0.05)
            if got is None:
                raise sg.GrabRefused(f"brim stream IK failed at {u:.0%}: {why}")
            got = q + _wrapped(np.asarray(got, dtype=float) - q)
            if math.degrees(float(np.max(np.abs(got - q)))) > 25.0:
                raise sg.GrabRefused("brim stream IK jumped >25 deg in one step")
            qs.append(got)
            q = got
        return np.asarray(qs, dtype=float)

    def _direct_stream(
        self,
        grasp,
        stream,
        item,
        front,
        cfg,
        arm,
        ctx,
        log,
        execute,
        edge,
        yaw,
        lift,
        held,
        brim_radius: float = BRIM_RADIUS_M,
    ) -> dict:
        """Simple, flip-free brim grasp from the pre-look photo pose (Alex 12-10):
        1. Search approach angles (0, ±10, ±20, ±30 deg around the fridge normal) around the
           circular brim for IK feasibility, wrist singularity avoidance (|J6| >= 10 deg),
           fridge side-wall clearance, and MoveGuard body/forearm clearance.
        2. Drive gripper to 40% closed (~5.1 cm jaw gap).
        3. Stream straight down/laterally from the photo pose to p_level (exact brim height).
        4. Stream a straight horizontal line velocity IN to p_grasp.
        5. Close gripper, verify hold (held()), lift straight up `lift` m, then retreat."""
        from scipy.spatial.transform import Rotation

        from ..move_guard import MoveRefused

        p_now, R_now_rot, _ = stream.tool_state(arm)
        p_now = np.asarray(p_now, dtype=float)
        R_now = R_now_rot.as_matrix()
        max_seg = float(getattr(stream, "MAX_PATH_M", 0.35)) - 0.01
        min_wrist_deg = float(cfg.get("grab_min_wrist_deg", 10.0))

        edge_arr = np.asarray(edge, dtype=float)
        y0 = math.radians(float(yaw))
        centre_brim = edge_arr + float(brim_radius) * np.array(
            [math.cos(y0), math.sin(y0), 0.0], dtype=float
        )
        off = [float(v) for v in cfg["grab_container_brim_offset_m"]]

        # Aim directly at the detected brim lip (no -2.1 cm GRASP_OFFSET_BASE drop that put the
        # top finger into the brim on snorlax); GRASP_DEPTH_M (-5 mm) + brim_offset[0] sets depth.
        ov = {}
        if hasattr(grasp, "APPROACH_TILT_DEG"):
            ov["APPROACH_TILT_DEG"] = 88.0
        if hasattr(grasp, "GRASP_OFFSET_BASE"):
            ov["GRASP_OFFSET_BASE"] = np.zeros(3)

        body = getattr(arm, "check_path", None) if execute else None
        urdf_xml = (
            (
                self.robot_description()
                if self.robot_description is not None
                else arm.robot_description()
            )
            if body is not None
            else None
        )
        q_start = np.asarray(arm.raw_joints(), dtype=float) if body is not None else None

        cands = []
        rejects = []
        for dyaw in sg.DIRECT_YAW_OFFSETS_DEG:
            cand_yaw = float(yaw) + float(dyaw)
            cy = math.radians(cand_yaw)
            u_dir = np.array([math.cos(cy), math.sin(cy), 0.0], dtype=float)
            l_dir = np.array([-math.sin(cy), math.cos(cy), 0.0], dtype=float)
            cand_edge = centre_brim - float(brim_radius) * u_dir
            cand_point = cand_edge + off[0] * u_dir + off[1] * l_dir + np.array([0.0, 0.0, off[2]])
            with sg.constants(grasp, **ov):
                _, p_grasp, _, R_grasp = grasp.grasp_targets(cand_point, cand_yaw)
            p_grasp = np.asarray(p_grasp, dtype=float)
            R_grasp = np.asarray(R_grasp, dtype=float)
            u_in = np.array([R_grasp[0, 2], R_grasp[1, 2], 0.0], dtype=float)
            u_in /= max(float(np.linalg.norm(u_in)), 1e-6)
            d_in = float((p_grasp - p_now) @ u_in)
            standoff = max(0.06, min(d_in, 0.28))
            p_level = p_grasp - standoff * u_in
            p_raise = p_grasp + np.array([0.0, 0.0, float(lift)], dtype=float)

            len_level = float(np.linalg.norm(p_level - p_now))
            len_push = float(np.linalg.norm(p_grasp - p_level))
            if len_level > max_seg:
                rejects.append(
                    f"{dyaw:+.0f}°: level {len_level * 100:.0f} cm > {max_seg * 100:.0f} cm"
                )
                continue
            if len_push > max_seg:
                rejects.append(
                    f"{dyaw:+.0f}°: push {len_push * 100:.0f} cm > {max_seg * 100:.0f} cm"
                )
                continue
            wall_m = sg._fridge_wall_clearance(front, cfg, p_level, p_grasp, half_w=0.040)
            if wall_m < -0.12:
                rejects.append(f"{dyaw:+.0f}°: fridge wall ({wall_m * 100:+.1f} cm)")
                continue

            do_level = len_level >= 0.005
            q_lvl = q_push = q_lift = None
            j6_deg = 90.0
            body_m = math.inf
            if body is not None:
                q_cur = q_start
                try:
                    if do_level:
                        q_lvl = self._predict_stream_segment(
                            urdf_xml, q_cur, p_now, R_now, p_level, R_grasp
                        )
                        q_cur = q_lvl[-1]
                    q_push = self._predict_stream_segment(
                        urdf_xml,
                        q_cur,
                        p_level if do_level else p_now,
                        R_grasp if do_level else R_now,
                        p_grasp,
                        R_grasp,
                    )
                    q_lift = self._predict_stream_segment(
                        urdf_xml, q_push[-1], p_grasp, R_grasp, p_raise, R_grasp, n_steps=6
                    )
                except sg.GrabRefused as e:
                    rejects.append(f"{dyaw:+.0f}°: {e}")
                    continue
                j6_deg = sg._min_j6_deg(q_lvl, q_push, q_lift)
                ok_g, body_m, why_g = sg._measure_segments(arm, (q_lvl, q_push, q_lift))
                if not ok_g:
                    rejects.append(f"{dyaw:+.0f}°: {why_g}")
                    continue

            clear_m = min(wall_m, body_m)
            cands.append(
                {
                    "dyaw": float(dyaw),
                    "yaw": cand_yaw,
                    "p_grasp": p_grasp,
                    "p_level": p_level,
                    "p_raise": p_raise,
                    "R_grasp": R_grasp,
                    "len_level": len_level,
                    "len_push": len_push,
                    "do_level": do_level,
                    "q_lvl": q_lvl,
                    "q_push": q_push,
                    "q_lift": q_lift,
                    "j6_deg": j6_deg,
                    "wall_m": wall_m,
                    "clear_m": clear_m,
                }
            )
            # Early exit: stop as soon as a clean, non-singular, wall-clear, MoveGuard-approved
            # angle is found (avoids spending ~7 s running PyBullet on all 7 angles).
            if (body is None and dyaw == 0.0) or (
                body is not None and j6_deg >= min_wrist_deg and wall_m >= 0.0
            ):
                break

        if not cands:
            raise sg.GrabRefused(
                f"no clear brim approach in 0/±10/±20/±30° ({'; '.join(rejects[:4])}): "
                "Adjust closer"
            )

        def _rank(c):
            return (
                c["j6_deg"] >= min_wrist_deg,
                c["wall_m"] >= 0.0,
                round(min(c["clear_m"], 0.25), 2),
                round(min(c["j6_deg"], 25.0), 0),
                -abs(c["dyaw"]),
            )

        best = max(cands, key=_rank)
        dyaw = best["dyaw"]
        p_grasp, p_level, R_grasp = best["p_grasp"], best["p_level"], best["R_grasp"]
        len_level, len_push, do_level = best["len_level"], best["len_push"], best["do_level"]
        quat_grasp = Rotation.from_matrix(R_grasp).as_quat()

        rej_note = f"; rejected: {', '.join(rejects[:4])}" if rejects else ""
        log(
            f"grab: {item.item_id} direct brim stream (yaw {dyaw:+.0f}°, |J6| >= "
            f"{best['j6_deg']:.1f}°, clear {min(best['clear_m'], 0.99) * 100:.1f} cm{rej_note}): "
            f"down {len_level * 100:.1f} cm to brim level {np.round(p_level, 3).tolist()}, "
            f"straight in {len_push * 100:.1f} cm to {np.round(p_grasp, 3).tolist()}, "
            f"raise {lift * 100:.1f} cm" + ("" if execute else " -- planned only")
        )
        show_target = getattr(ctx, "target", None)
        if show_target is not None:
            show_target(p_grasp, p_level, f"GRASP {item.cls} {dyaw:+.0f}deg")
        out = {
            "executed": bool(execute),
            "route": "direct_stream",
            "approach_dyaw_deg": dyaw,
            "min_j6_deg": round(best["j6_deg"], 1),
            "grasp_point": p_grasp.tolist(),
            "level_point": p_level.tolist(),
            "approach": R_grasp[:, 2].tolist(),
            "grasp_source": (
                "local_brim_yolo" if isinstance(self.detector, LocalBrim) else "grab_container_node"
            ),
        }
        if not execute:
            return out

        # Grant MoveGuard stream permits on the winning candidate (cache hit from measure)
        if body is not None:
            try:
                if do_level:
                    body(best["q_lvl"], "grab: brim level (predicted joints)", "stream")
                body(best["q_push"], "grab: brim push in (predicted joints)", "stream")
                body(best["q_lift"], "grab: brim raise (predicted joints)", "stream")
            except MoveRefused as e:
                raise sg.GrabRefused(str(e)) from e

        cls = str(item.cls).capitalize()
        ctx.checkpoint()
        # Drive gripper to 40% closed (~5.1 cm jaw gap) before approaching the brim
        arm.gripper(
            0.40,
            timeout_s=grasp.GRIP_SETTLE_S,
            force=grasp.GRIP_FORCE,
            speed=grasp.GRIP_SPEED,
        )
        if do_level:
            ctx.checkpoint()
            ctx.progress("approach", 30.0, f"{cls}: moving down to brim level")
            with sg.constants(stream, **sg.level_track_overrides(stream)):
                out["level"] = stream.stream_move(
                    arm,
                    stream.FilletPath(p_now, None, p_level),
                    quat_grasp,
                    sg.LEVEL_STREAM_SPEED_MPS,
                    "brim: level",
                    log,
                    rot_speed=sg.LEVEL_STREAM_ROT_SPEED_RADPS,
                )
        ctx.checkpoint()
        p_cur, _, _ = stream.tool_state(arm)
        p_cur = np.asarray(p_cur, dtype=float)
        ctx.progress("approach", 55.0, f"{cls}: streaming straight onto brim")
        out["push"] = stream.stream_move(
            arm,
            stream.FilletPath(p_cur, None, p_grasp),
            quat_grasp,
            0.045,
            "brim: push in",
            log,
            rot_speed=0.30,
        )
        ctx.checkpoint()
        ctx.progress("grasp", 75.0, f"{cls}: closing on brim")
        arm.gripper(
            grasp.GRIP_CLOSE,
            timeout_s=grasp.GRIP_SETTLE_S,
            force=grasp.GRIP_FORCE,
            speed=grasp.GRIP_SPEED,
        )
        held()
        ctx.checkpoint()
        p_cur, _, _ = stream.tool_state(arm)
        p_cur = np.asarray(p_cur, dtype=float)
        ctx.progress("raise", 90.0, f"{cls}: lifting")
        raise_force = float(getattr(grasp, "HYBRID_RAISE_STOP_FORCE_N", 20.0))
        with sg.constants(stream, STOP_FORCE_N=raise_force):
            out["raise"] = stream.stream_move(
                arm,
                stream.FilletPath(p_cur, None, p_cur + np.array([0.0, 0.0, float(lift)])),
                quat_grasp,
                0.06,
                "brim: raise",
                log,
                rot_speed=0.30,
            )
        return out

    def _hybrid(self, grasp, stream, item, front, cfg, arm, ctx, log, execute, above, point, yaw,
                centre, lift, located, held) -> dict:  # fmt: skip
        """grasp.grab's hybrid route from `point` (the detection, through `located`), the pre-grasp
        solved and the push and raise body-checked first as the can's are."""
        # 1.66x keeps HYBRID_RAISE_SPEED_MPS (0.03) <= STREAM_MAX_MPS (0.05 m/s) on gen_1_5.
        extra = {"STREAM_SPEED_SCALE": 1.66} if hasattr(grasp, "STREAM_SPEED_SCALE") else {}
        with sg.constants(
            grasp,
            locate_edge=located,
            HYBRID_RAISE_M=float(lift),
            PRE_J2_MAX_DEG=float(cfg["grab_pre_j2_max_deg"]),
            **extra,
        ):
            swap, checked = {}, None
            if execute and self.presolve is not None:
                _, p_grasp, _, R = grasp.grasp_targets(point, yaw)
                q_now = np.asarray(arm.raw_joints(), dtype=float)
                targets = sg.pre_targets(grasp, p_grasp, R)
                urdf_xml = (
                    self.robot_description()
                    if self.robot_description is not None
                    else arm.robot_description()
                )
                found, dt = self.presolve(
                    urdf_xml,
                    targets,
                    q_now,
                    {k: getattr(grasp, k) for k in sg.PRE_CONSTANTS if hasattr(grasp, k)},
                    ctx.checkpoint,
                    float(cfg["grab_ik_timeout_s"]),
                    p_grasp,
                    float(lift),
                    float(cfg["grab_min_elbow_deg"]),
                    sg.pre_scene(item, front, cfg, above),
                )
                log(
                    f"grab: the brim's pre-grasp IK from the arm's joints in {dt:.1f} s "
                    "(its own process)"
                )
                solved = sg.pick_pre(arm, found, targets, q_now, log)
                swap["nearest_pre"] = sg.solved_pre(grasp, targets, q_now, solved)
                checked, raise_ok = sg.wrist_policy(solved, cfg, log)
                sg.body_check_streams(arm, solved)
                if raise_ok is not None and raise_ok < lift - 1e-6:
                    if raise_ok < float(cfg["grab_min_raise_m"]):
                        raise sg.GrabRefused(
                            f"the {item.cls} can be raised only {raise_ok * 100:.0f} cm before the "
                            "arm stretches straight"
                        )
                    log(f"grab: the raise cut to {raise_ok * 100:.0f} cm (the elbow bent)")
                    grasp.HYBRID_RAISE_M = float(raise_ok)  # put back with the block's constants
            stream_swap = {"stream_move": sg.joint_push(stream, checked)} if checked else {}
            with sg.constants(grasp, **swap), sg.constants(stream, **stream_swap):
                return grasp.grab(
                    arm,
                    None,
                    None,
                    bool(execute),
                    log,
                    sg.can_progress(ctx.progress, item.cls),
                    np.asarray(arm.get_state()["ee_pos"][:3], dtype=float),
                    route="hybrid",
                    yaw_deg=yaw,
                    container=np.asarray(centre, dtype=float),
                    checkpoint=ctx.checkpoint,
                    held=held,
                )


def scan_miss(brim: Brim, c_scan, yaw_deg: float) -> float:
    """How far (m, level) the brim found is from where the scan put it: its centre from the scan's,
    or (no centre reported) its edge facing `yaw_deg` from the scan's edge there."""
    if brim.centre is not None:
        d = np.asarray(brim.centre, dtype=float) - np.asarray(c_scan, dtype=float)
    else:
        y = math.radians(yaw_deg)
        expect = np.asarray(c_scan, dtype=float) - brim.radius * np.array(
            [math.cos(y), math.sin(y), 0.0]
        )
        d = np.asarray(brim.edge, dtype=float) - expect
    return float(np.hypot(d[0], d[1]))


def make(
    *,
    engine=None,
    execute=True,
    world=None,
    base_ok=None,
    robot_description=None,
    log=lambda s: None,
    **_,
) -> ContainerStrategy:
    """The registry's (strategies.strategy_for): local GPU YOLO brim detector (preloaded on
    `engine.fpm_brim_loader` at startup); falls back to microwave_grab's take-out if unavailable."""
    loader = getattr(engine, "fpm_brim_loader", None)
    return ContainerStrategy(
        LocalBrim(loader=loader, log=log),
        execute=execute,
        world=world,
        base_ok=base_ok,
        robot_description=robot_description,
    )
