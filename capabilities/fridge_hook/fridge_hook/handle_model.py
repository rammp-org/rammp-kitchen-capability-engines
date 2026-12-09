"""The learned fridge handle detector: a YOLO11n segmentation model with three classes, the door pull's bar, its
mounting plate and the fridge door, trained on gen_1_5 wrist images and RAMMS renders of this fridge (models/README.md).
Its answer on one wrist image is the bar's mask and the door's: of its bar candidates the best-scoring one that touches
the plate or the door, in one pass of one small model instead of SAM 3's three prompts.

Not wired into the node yet (handle_source is still sam3 or depth): this module, the weights and the TensorRT engine
build are in place so the node can switch to it.

It runs a TensorRT engine when one was built on this robot, else the weights on torch. An engine is specific to the
machine's GPU and the TensorRT version, so it is not in the image: it is built once per robot into ENGINE_DIR (on the
mounted data directory) and reused after, as the microwave's handle model does. The file name carries the weights'
hash, the input size and the TensorRT and Ultralytics versions: new weights or a new image never load a stale engine,
they run on torch until the engine is rebuilt.

Build it ahead of a run, in the capability's container:
    ros2 run fridge_hook build_handle_engine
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
ENGINE_DIR = "/fridge_data/engines"
WEIGHTS = "fridge_handle_seg.pt"  # in the package share directory, models/
BAR, PLATE, DOOR = 0, 1, 2  # its classes
CONF = 0.40  # its candidates from this score: chosen on 9 real development frames (models/README.md)
# A bar is on the door when BAR_ON_DOOR of its pixels are on the plate and door masks grown NEAR_PX: little, as seen
# edge-on the bar stands off the door and only its end touches it.
NEAR_PX = 12
BAR_ON_DOOR = 0.04

WEIGHTS_PATH = ""  # the weights to run ("": those installed with the package) and where engines are kept
ENGINE_AT = ENGINE_DIR
_MODELS = {}  # loaded models by file, kept for the process's life: loaded once
LOCK = threading.RLock()  # held while a model loads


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
        os.replace(exported, out)  # in one step: a node never loads a half-written engine
    finally:
        shutil.rmtree(work, ignore_errors=True)
    log(f"built {out}")
    return out


def packaged_weights():
    from ament_index_python.packages import get_package_share_directory

    return Path(get_package_share_directory("fridge_hook")) / "models" / WEIGHTS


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
                    log(f"handle model: no engine {engine}, running the weights on torch (build_handle_engine)")
        if path not in _MODELS:
            _MODELS[path] = YOLO(str(path), task="segment")  # an engine file does not say what its task is
            log(f"handle model: {path}")
        return _MODELS[path]


def select(bars, plates, doors):
    """Of the model's candidates [(score, mask)] per class: (bar score, bar mask, door mask), the best-scoring bar with
    BAR_ON_DOOR of it on the plate and door masks grown NEAR_PX, and those masks' union; None for what it lacks."""
    context = [mask for _, mask in plates + doors]
    if not context:
        return None, None, None
    door = np.logical_or.reduce(context)
    near = binary_dilation(door, structure=np.ones((2 * NEAR_PX + 1, 2 * NEAR_PX + 1), bool))
    on_it = [(s, m) for s, m in bars if np.count_nonzero(m & near) >= BAR_ON_DOOR * np.count_nonzero(m)]
    if not on_it:
        return None, None, door
    score, mask = max(on_it, key=lambda c: c[0])
    return score, mask, door


def masks(bgr, log=print):
    """The model on wrist image `bgr`: (bar mask, door mask, what it found in words); the bar mask None without a bar
    on the door, both None without a plate or door."""
    model = load(log)
    result = model.predict(bgr, imgsz=list(IMGSZ), conf=CONF, retina_masks=True, rect=False, verbose=False)[0]
    found = {BAR: [], PLATE: [], DOOR: []}
    if result.masks is not None:
        for cls, score, mask in zip(
            result.boxes.cls.int().tolist(), result.boxes.conf.tolist(), result.masks.data.cpu().numpy(), strict=True
        ):
            found[cls].append((float(score), mask.astype(bool)))
    score, bar, door = select(found[BAR], found[PLATE], found[DOOR])
    ms = sum(result.speed.values())
    if door is None:
        return None, None, f"no door ({len(found[BAR])} bar candidate(s), {ms:.0f} ms)"
    if bar is None:
        return None, door, f"none of {len(found[BAR])} bar candidate(s) on the door ({ms:.0f} ms)"
    said = f"bar {score:.2f}, {int(np.count_nonzero(bar))} px, on the door; {len(found[BAR])} candidate(s), {ms:.0f} ms"
    return bar, door, said


def warm(log=print):
    """Load the model and run it once: the first inference is far slower than the rest (CUDA and TensorRT start up)."""
    with LOCK:
        masks(np.zeros((400, 640, 3), np.uint8), log)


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
