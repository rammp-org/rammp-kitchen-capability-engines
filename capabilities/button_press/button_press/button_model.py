"""The five button domes in a wrist frame, from a learned model.

The model is a YOLO pose model (yolo11n-pose): one object, the button block, with five keypoints, the dome centres
in dome_pattern.NAMES order. It is trained on rendered frames only (training/). Its keypoints are the candidates of
dome_pattern's layout fit (3-over-2 layout, pitch, one depth): the fit refuses a wrong answer and gives the DomeFit
the plane fit and the press are built from. The model replaces the ring search, which on gen_1_5 (2026-12-08) found
the buttons in 2 of 46 still looks and fitted the door handle in 16.

It runs as a TensorRT FP16 engine when one was built on this robot into engine_dir, else the weights on torch (the
GPU when the container has it). An engine is specific to the machine's GPU and the TensorRT version, so it is not in
the image: it is built once per robot into a mounted directory (about 6 minutes on an AGX Orin) and reused after.
Its file name carries the weights' hash, the input size and the TensorRT and Ultralytics versions: new weights or a
new image never load a stale engine. As microwave_grab's brim engine (brim_engine.py). The node builds it itself
when it starts without one (start()); by hand, in the container:
    ros2 run button_press build_button_engine
"""

import hashlib
import os
import shutil
import tempfile
import threading
from pathlib import Path

import numpy as np

from button_press import dome_pattern as dp

IMGSZ = (416, 640)  # (h, w): the 640x400 wrist image padded to the model's stride
ENGINE_DIR = "/config/button_press/engines"
WEIGHTS = "button_block_pose.pt"  # in the package share directory, models/
CONF = 0.5
DOME_R_M = 0.006  # the size every keypoint gets in the layout fit: the model gives centres, not sizes
DEPTH_HALF_PX = 12  # depth around a keypoint: the panel beside the chrome dome
MAX_NAME_MISS = 0.3  # of the dome spacing: the layout fit and the model must name the same domes
# The scene camera's look (scene_button): the buttons are ~10 px apart there, so the model runs on a crop
# round the scene finder's estimate, enlarged this many times.
SCENE_ZOOM = 2
DOME_PITCH_M = 0.0193  # the top row's dome spacing on the panel (dome_pattern)
SCENE_MAX_MOVE_M = 0.15  # the model's button further than this from the finder's: not the buttons
SCENE_SPACING_BAND = (0.6, 1.6)  # the top row's spacing over what the finder's range gives: else not them

_MODELS = {}  # loaded models by engine_dir, kept for the node's life
LOCK = threading.Lock()  # held while a model loads: the node's load at start, or the first look


def packaged_weights():
    from ament_index_python.packages import get_package_share_directory

    return Path(get_package_share_directory("button_press")) / "models" / WEIGHTS


def engine_path(engine_dir, weights):
    """Where the engine built from `weights` by this image's TensorRT lives. ImportError without TensorRT."""
    import tensorrt
    import ultralytics

    size = f"{IMGSZ[1]}x{IMGSZ[0]}"
    sha = hashlib.sha256(Path(weights).read_bytes()).hexdigest()
    key = f"{sha} {size} {tensorrt.__version__} {ultralytics.__version__}"
    digest = hashlib.sha1(key.encode()).hexdigest()[:10]
    return Path(engine_dir) / f"{Path(weights).stem}-gpu-{size}-fp16-{digest}.engine"


def build(weights, engine_dir, log=print):
    """Export `weights` to a TensorRT FP16 engine for this machine's GPU. Returns the engine's path."""
    from ultralytics import YOLO

    out = engine_path(engine_dir, weights)
    os.makedirs(engine_dir, exist_ok=True)
    # Ultralytics writes its exports next to the weights: work on a link to them in a scratch directory
    work = Path(tempfile.mkdtemp(prefix="build-", dir=engine_dir))
    try:
        link = work / Path(weights).name
        link.symlink_to(Path(weights).resolve())
        log(f"building {out.name}: takes a few minutes")
        exported = YOLO(str(link), task="pose").export(format="engine", imgsz=list(IMGSZ), half=True, device=0)
        os.replace(exported, out)  # in one step: a node never loads a half-written engine
    finally:
        shutil.rmtree(work, ignore_errors=True)
    log(f"built {out}")
    return out


def load(engine_dir, log=print):
    """The model, loaded once: its engine from engine_dir when one was built for these weights and this image, else
    the weights on torch. engine_dir "": torch."""
    with LOCK:
        if engine_dir not in _MODELS:
            from ultralytics import YOLO

            path = packaged_weights()
            if engine_dir:
                try:
                    engine = engine_path(engine_dir, path)
                except ImportError:
                    log("button model: no TensorRT in this image, running the weights on torch")
                else:
                    if engine.is_file():
                        path = engine
                    else:
                        log(f"button model: no engine {engine}, running the weights on torch")
            model = YOLO(str(path), task="pose")  # an engine file does not say what its task is
            model.predict(np.zeros((400, 640, 3), np.uint8), imgsz=list(IMGSZ), verbose=False)  # the slow first call
            log(f"button model: {path.name} ready")
            _MODELS[engine_dir] = model
        return _MODELS[engine_dir]


def start(engine_dir, log=print):
    """The node's start: load the model, and when this robot has no engine for it yet, build one into engine_dir and
    switch to it. Looks run the weights on torch until the engine is ready (about 6 minutes on an AGX Orin)."""
    load(engine_dir, log)
    if not engine_dir:
        return
    weights = packaged_weights()
    try:
        engine = engine_path(engine_dir, weights)
    except ImportError:  # no TensorRT in this image: load() said so
        return
    if engine.is_file():
        return
    try:
        build(weights, engine_dir, log)
        from ultralytics import YOLO

        model = YOLO(str(engine), task="pose")
        model.predict(np.zeros((400, 640, 3), np.uint8), imgsz=list(IMGSZ), verbose=False)
    except Exception as e:  # no GPU, a full disk, ...: the weights on torch keep working
        log(f"button model: building the engine failed, staying on torch: {e}")
        return
    with LOCK:
        _MODELS[engine_dir] = model  # loaded outside the lock: a look meanwhile is not held up
    log(f"button model: switched to {engine.name}")


def keypoints(bgr, engine_dir):
    """(the five dome pixels in dome_pattern.NAMES order, score) of the model's best button block, or None."""
    res = load(engine_dir).predict(bgr, imgsz=list(IMGSZ), conf=CONF, verbose=False)[0]
    if res.keypoints is None or len(res.boxes) == 0:
        return None
    best = int(res.boxes.conf.argmax())
    return res.keypoints.xy[best].cpu().numpy().astype(float), float(res.boxes.conf[best])


def detect(bgr, depth_m, fx, engine_dir=ENGINE_DIR):
    """(DomeFit, "") for this frame, or (None, why)."""
    found = keypoints(bgr, engine_dir)
    if found is None:
        return None, "button model: no button block in the image"
    kp, score = found
    h_img, w_img = depth_m.shape[:2]
    cx, cy = (w_img - 1) / 2.0, (h_img - 1) / 2.0  # as dome_pattern.candidates
    cands = []
    for u, v in kp:
        if not (0 <= u < w_img and 0 <= v < h_img):
            return None, "button model: a button is outside the image"
        h = DEPTH_HALF_PX
        patch = depth_m[max(0, int(v) - h) : int(v) + h + 1, max(0, int(u) - h) : int(u) + h + 1]
        patch = patch[(patch > dp.MIN_CAND_RANGE_M) & (patch < 2.0)]
        if patch.size < 5:
            return None, "button model: no depth at a button"
        z = float(np.median(patch))
        plane = dp._local_plane(depth_m, int(u), int(v), z, fx, cx, cy)
        cands.append((float(u), float(v), z, fx * DOME_R_M / z, score, *plane, cx, cy))
    fit = dp.fit_layout(cands, fx)
    if fit is None:
        return None, "button model: its five keypoints are not the button layout"
    miss = max(float(np.hypot(*np.subtract(fit.px[name], kp[i]))) for i, name in enumerate(dp.NAMES))
    if miss > MAX_NAME_MISS * fit.s_px:
        return None, "button model: the layout fit and the model name the domes differently"
    if not dp.MIN_RANGE_M <= fit.z <= dp.MAX_RANGE_M:
        return None, f"{'TOO CLOSE' if fit.z < dp.MIN_RANGE_M else 'TOO FAR'}: domes at {fit.z * 100:.1f} cm"
    return fit, ""


def scene_button(bgr, K, T_base_cam, guess, n, target, engine_dir=ENGINE_DIR):
    """`target`'s dome in a scene camera frame, in the base frame, or None.

    `guess` is the scene finder's button and `n` its front normal (base frame). The model runs on a crop round the
    guess; the target's pixel goes onto the finder's front plane (the plane through `guess` with normal `n`): the
    scene camera's depth on the chrome domes is not used. None when the model finds no button block, or one of the
    wrong size or too far from the guess.
    """
    import cv2

    fx, fy, cx, cy = K
    T = np.asarray(T_base_cam, dtype=float)
    Rc, t = T[:3, :3], T[:3, 3]
    g = Rc.T @ (np.asarray(guess, dtype=float) - t)  # the guess in the camera frame
    if g[2] <= 0.1:
        return None
    w, h = IMGSZ[1] // SCENE_ZOOM, IMGSZ[0] // SCENE_ZOOM
    x0 = int(np.clip(fx * g[0] / g[2] + cx - w / 2, 0, bgr.shape[1] - w))
    y0 = int(np.clip(fy * g[1] / g[2] + cy - h / 2, 0, bgr.shape[0] - h))
    crop = cv2.resize(bgr[y0 : y0 + h, x0 : x0 + w], None, fx=SCENE_ZOOM, fy=SCENE_ZOOM, interpolation=cv2.INTER_CUBIC)
    found = keypoints(crop, engine_dir)
    if found is None:
        return None
    kp = found[0] / SCENE_ZOOM + [x0, y0]
    # the top row's ends are two spacings apart
    spacing = float(np.hypot(*(kp[2] - kp[0]))) / 2.0 / (fx * DOME_PITCH_M / g[2])
    if not SCENE_SPACING_BAND[0] <= spacing <= SCENE_SPACING_BAND[1]:
        return None
    u, v = kp[dp.NAMES.index(target)]
    ray = Rc @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    along = float(ray @ n)
    if abs(along) < 1e-6:
        return None
    p = t + ray * (float((np.asarray(guess) - t) @ n) / along)
    return p if np.linalg.norm(p - guess) <= SCENE_MAX_MOVE_M else None


def main():
    """Build the engine the node would use, unless it is there already."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--engine-dir", default=ENGINE_DIR)
    a = ap.parse_args()
    path = engine_path(a.engine_dir, packaged_weights())
    if path.is_file():
        print(f"already built: {path}")  # noqa: T201 (a command-line tool)
        return
    build(packaged_weights(), a.engine_dir)
