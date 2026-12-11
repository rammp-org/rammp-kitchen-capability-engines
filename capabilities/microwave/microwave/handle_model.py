"""The learned handle detector (handle_source "model"): a YOLO11n segmentation model with two classes, the door's
handle bar and the microwave's front, trained on this microwave's wrist images and RAMMS renders (training/, 12-08).
Its answer on one wrist image is the handle's mask and the microwave's: of its handle candidates the best-scoring one
lying on its own mask of the microwave -- the same rule as SAM 3's (perception.pick_handle_mask), in one pass of one
small model instead of two calls to SAM 3 (~0.75 s each).

It runs a TensorRT engine when one was built on this robot, else the weights on torch. An engine is specific to the
machine's GPU and the TensorRT version, so it is not in the image: it is built once per robot into engine_dir (a
mounted directory) and reused after, as microwave_grab's brim model and the perception nodes do. The file name
carries the weights' hash, the input size and the TensorRT and Ultralytics versions: new weights or a new image never
load a stale engine, they run on torch until the engine is rebuilt.

The node builds it itself the first time it starts on a robot (start); to build it ahead, in the capability's
container:
    ros2 run microwave build_handle_engine
"""

import hashlib
import os
import shutil
import tempfile
import threading
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

IMGSZ = (416, 640)  # the model's input, (h, w): the 640x400 wrist image letterboxed, as it was trained and exported
ENGINE_DIR = "/microwave_data/engines"
WEIGHTS = "microwave_handle_seg.pt"  # in the package share directory, models/
HANDLE, MICROWAVE = 0, 1  # its classes
CONF = 0.35  # its candidates from this score: frozen on 188 rendered validation frames (the lowest true handle on
#   125 held-out real frames scored 0.84, the highest false one 0.41)
HANDLE_ON_MICROWAVE = 0.65  # this much of a handle candidate's pixels on its mask of the microwave, grown NEAR_PX
NEAR_PX = 6
MIN_PIXELS = 50  # a smaller handle mask is no bar (door_common.perception.HANDLE_MASK_MIN_PIXELS)

WEIGHTS_PATH = ""  # the node's handle_model_path ("": the weights installed with the package) and handle_engine_dir
ENGINE_AT = ENGINE_DIR
_MODELS = {}  # loaded models by file, kept for the node's life: loaded once
LOCK = threading.RLock()  # held while a model loads (the node's warm-up at start, a look that comes meanwhile)


def engine_path(engine_dir, weights):
    """Where the engine built from `weights` by this image's TensorRT lives. ImportError without TensorRT."""
    import tensorrt
    import ultralytics

    weights = Path(weights)
    size = "x".join(str(v) for v in IMGSZ)
    key = f"{hashlib.sha256(weights.read_bytes()).hexdigest()} {size} {tensorrt.__version__} {ultralytics.__version__}"
    digest = hashlib.sha1(key.encode()).hexdigest()[:10]
    return Path(engine_dir) / f"{weights.stem}-gpu-{size}-fp16-{digest}.engine"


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
        exported = YOLO(str(link), task="segment").export(format="engine", imgsz=list(IMGSZ), half=True, device=0)
        # run once before it is published: a look finds the engine by its name, so the file there must run
        YOLO(exported, task="segment").predict(
            np.zeros((400, 640, 3), np.uint8),
            imgsz=list(IMGSZ),
            conf=CONF,
            retina_masks=True,
            rect=False,
            verbose=False,
        )
        os.replace(exported, out)  # in one step: a node never loads a half-written engine
    finally:
        shutil.rmtree(work, ignore_errors=True)
    log(f"built {out}")
    return out


def packaged_weights():
    from ament_index_python.packages import get_package_share_directory

    return Path(get_package_share_directory("microwave")) / "models" / WEIGHTS


def load(log=print):
    """The model: its TensorRT engine from ENGINE_AT when one was built for these weights and this image, else the
    weights on torch (the GPU when the container has it). ENGINE_AT "": torch. Raises ImportError without
    Ultralytics, OSError without the weights."""
    with LOCK:
        from ultralytics import YOLO

        weights = Path(WEIGHTS_PATH) if WEIGHTS_PATH else packaged_weights()
        path = weights
        if ENGINE_AT:
            try:
                engine = engine_path(ENGINE_AT, weights)
            except ImportError:
                log("handle model: no TensorRT in this image, running the weights on torch")
            else:
                if engine.is_file():
                    path = engine
                else:
                    log(f"handle model: no engine {engine} yet, running the weights on torch")
        if path not in _MODELS:
            _MODELS[path] = YOLO(str(path), task="segment")  # an engine file does not say what its task is
            log(f"handle model: {path}")
        return _MODELS[path]


def select(handles, microwaves):
    """Of the model's candidates [(score, mask)] per class: (handle score, handle mask, microwave score, microwave
    mask), the best-scoring microwave and the best-scoring handle of MIN_PIXELS with HANDLE_ON_MICROWAVE of it on that
    mask grown NEAR_PX; a mask is None without one."""
    if not microwaves:
        return None, None, None, None
    body_score, body = max(microwaves, key=lambda c: c[0])
    near = binary_dilation(body, structure=np.ones((2 * NEAR_PX + 1, 2 * NEAR_PX + 1), bool))
    on_it = [
        (score, mask)
        for score, mask in handles
        if (px := int(np.count_nonzero(mask))) >= MIN_PIXELS
        and np.count_nonzero(mask & near) >= HANDLE_ON_MICROWAVE * px
    ]
    if not on_it:
        return None, None, body_score, body
    score, mask = max(on_it, key=lambda c: c[0])
    return score, mask, body_score, body


def masks(bgr, log=print):
    """The model on wrist image `bgr`: (handle mask, microwave mask, what it found in words); the handle mask None
    without a handle on the microwave, both None without a microwave."""
    model = load(log)
    result = model.predict(bgr, imgsz=list(IMGSZ), conf=CONF, retina_masks=True, rect=False, verbose=False)[0]
    found = {HANDLE: [], MICROWAVE: []}
    if result.masks is not None:
        for cls, score, mask in zip(
            result.boxes.cls.int().tolist(), result.boxes.conf.tolist(), result.masks.data.cpu().numpy(), strict=True
        ):
            if cls in found:
                found[cls].append((float(score), mask.astype(bool)))
    score, handle, body_score, body = select(found[HANDLE], found[MICROWAVE])
    ms = sum(result.speed.values())
    if body is None:
        return None, None, f"no microwave ({len(found[HANDLE])} handle candidate(s), {ms:.0f} ms)"
    if handle is None:
        said = f"none of {len(found[HANDLE])} handle candidate(s) on the microwave ({body_score:.2f}, {ms:.0f} ms)"
        return None, body, said
    said = (
        f"handle {score:.2f}, {int(np.count_nonzero(handle))} px, on the microwave ({body_score:.2f}); "
        f"{len(found[HANDLE])} handle candidate(s), {ms:.0f} ms"
    )
    return handle, body, said


def warm(log=print):
    """Load the model and run it once: the first inference is far slower than the rest (CUDA and TensorRT start up)."""
    with LOCK:
        masks(np.zeros((400, 640, 3), np.uint8), log)


def start(log=print):
    """The node's start: warm the model, and when this robot has no engine for it yet, build one into ENGINE_AT
    (about 6 minutes on an AGX Orin) and switch to it. Looks meanwhile, and after a failed build, run the weights
    on torch."""
    warm(log)
    if not ENGINE_AT:
        return
    weights = Path(WEIGHTS_PATH) if WEIGHTS_PATH else packaged_weights()
    try:
        engine = engine_path(ENGINE_AT, weights)
    except ImportError:  # no TensorRT in this image: load() said so
        return
    if engine.is_file():
        return
    try:
        build(weights, ENGINE_AT, log)
        warm(log)  # load() takes the engine now it is there
    except Exception as e:  # noqa: BLE001 -- no GPU, a full disk, ...: the weights on torch keep working
        log(f"handle model: building the engine failed, staying on torch: {e}")
        engine.unlink(missing_ok=True)  # one that was built and does not run must not be the next look's
        return
    with LOCK:
        _MODELS.pop(weights, None)  # the weights on torch are not needed again
    log(f"handle model: switched to {engine.name}")


def main():
    """Build the engine the node would use, unless it is there already."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--weights", default="", help="default: the weights installed with the package")
    ap.add_argument("--engine-dir", default=ENGINE_DIR)
    a = ap.parse_args()
    weights = Path(a.weights) if a.weights else packaged_weights()
    path = engine_path(a.engine_dir, weights)
    if path.is_file():
        print(f"already built: {path}")  # noqa: T201 (a command-line tool)
        return
    build(weights, a.engine_dir)
