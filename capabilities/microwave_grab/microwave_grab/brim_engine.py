"""The brim detector's TensorRT engine: where it is kept, how it is built, and loading the model.

A TensorRT engine is specific to the machine's GPU and the TensorRT version, so it is not in the image: it is
built once per robot into engine_dir (a mounted directory; about 6 minutes on an AGX Orin) and reused after, as
the perception nodes do (rammp-perception, rammp_yoloe/engine.py). The file name carries the weights' hash, the
input size and the TensorRT and Ultralytics versions: new weights or a new image never load a stale engine, they
run on torch until the engine is rebuilt.

The node builds it itself the first time it starts on a robot with brim_yolo (rim_detection.start_brim_model);
to build it ahead, in the capability's container:
    ros2 run microwave_grab build_brim_engine
"""

import hashlib
import os
import shutil
import tempfile
import threading
from pathlib import Path

import numpy as np

IMGSZ = 640  # the engine's input (square: Ultralytics letterboxes the wrist image, upright or on its side, into it)
ENGINE_DIR = "/config/microwave_grab/engines"
WEIGHTS = "food_container_brim_seg.pt"  # in the package share directory, models/

_MODELS = {}  # loaded models by file, kept for the node's life: loaded once
# held while a model loads, and by the node's warm-up at start (rim_detection.warm_brim_model): a take-out that
# starts meanwhile waits for that model instead of loading a second one
LOCK = threading.RLock()


def engine_path(engine_dir, weights):
    """Where the engine built from `weights` by this image's TensorRT lives. ImportError without TensorRT."""
    import tensorrt
    import ultralytics

    weights = Path(weights)
    key = f"{hashlib.sha256(weights.read_bytes()).hexdigest()} {IMGSZ} {tensorrt.__version__} {ultralytics.__version__}"
    digest = hashlib.sha1(key.encode()).hexdigest()[:10]
    return Path(engine_dir) / f"{weights.stem}-gpu-{IMGSZ}-fp16-{digest}.engine"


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
        exported = YOLO(str(link), task="segment").export(format="engine", imgsz=IMGSZ, half=True, device=0)
        # run once before it is published: a take-out finds the engine by its name, so the file there must run
        YOLO(exported, task="segment").predict(np.zeros((480, 640, 3), np.uint8), retina_masks=True, verbose=False)
        os.replace(exported, out)  # in one step: a node never loads a half-written engine
    finally:
        shutil.rmtree(work, ignore_errors=True)
    log(f"built {out}")
    return out


def load(weights, engine_dir, log=print):
    """The brim model for `weights`: its TensorRT engine from engine_dir when one was built for these weights and
    this image, else the weights on torch (the GPU when the container has it). engine_dir "": torch."""
    with LOCK:
        from ultralytics import YOLO

        path = Path(weights)
        if engine_dir:
            try:
                engine = engine_path(engine_dir, weights)
            except ImportError:
                log("brim YOLO: no TensorRT in this image, running the weights on torch")
            else:
                if engine.is_file():
                    path = engine
                else:
                    log(f"brim YOLO: no engine {engine} yet, running the weights on torch")
        if path not in _MODELS:
            _MODELS[path] = YOLO(str(path), task="segment")  # an engine file does not say what its task is
        return _MODELS[path]


def forget(path):
    """Drop the loaded model of file `path` (the weights, once the engine built from them is the one that runs)."""
    with LOCK:
        _MODELS.pop(Path(path), None)


def packaged_weights():
    from ament_index_python.packages import get_package_share_directory

    return Path(get_package_share_directory("microwave_grab")) / "models" / WEIGHTS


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
