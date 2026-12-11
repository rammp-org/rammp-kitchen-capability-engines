"""The ring detector's TensorRT engine: where it is kept, how it is built, and loading the model.

A TensorRT engine is specific to the machine's GPU and the TensorRT version, so it is not in the image: it is
built once per robot into engine_dir (a mounted directory; about 6 minutes on an AGX Orin) and reused after. The
file name carries the weights' hash, the input size and the TensorRT and Ultralytics versions: new weights or a
new image never load a stale engine, they run on torch until the engine is rebuilt. As microwave_grab's
brim_engine.py, name for name: the same weights in both images give the same engine file, so one robot's engine
for either serves the other when copied into its directory.

The node builds it itself the first time it starts on a robot (node.py); to build it ahead, in the capability's
container:
    ros2 run grab_container build_brim_engine --engine-dir /config/grab_container/engines
"""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

IMGSZ = 640  # the engine's input (square: Ultralytics letterboxes the wrist image, upright or on its side, into it)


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
        os.replace(exported, out)  # in one step: a node never loads a half-written engine
    finally:
        shutil.rmtree(work, ignore_errors=True)
    log(f"built {out}")
    return out


def missing(weights, engine_dir):
    """The engine a build would write, when engine_dir is set, this image has TensorRT and it is not there yet;
    else None."""
    if not engine_dir:
        return None
    try:
        engine = engine_path(engine_dir, weights)
    except ImportError:
        return None
    return None if engine.is_file() else engine


def load(weights, engine_dir, log=print):
    """The model for `weights`: its TensorRT engine from engine_dir when one was built for these weights and this
    image, else the weights on torch (the GPU when the container has it). engine_dir "": torch."""
    from ultralytics import YOLO

    path = Path(weights)
    if engine_dir:
        try:
            engine = engine_path(engine_dir, weights)
        except ImportError:
            log("ring detector: no TensorRT in this image, running the weights on torch")
        else:
            if engine.is_file():
                path = engine
            else:
                log(f"ring detector: no engine {engine} yet, running the weights on torch")
    log(f"ring detector: {path.name}")
    return YOLO(str(path), task="segment")  # an engine file does not say what its task is


def main():
    """Build the engine the node would use, unless it is there already."""
    import argparse

    from ament_index_python.packages import get_package_share_directory

    packaged = Path(get_package_share_directory("grab_container")) / "models" / "food_container_brim_seg.pt"
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--weights", default=str(packaged), help="default: the weights installed with the package")
    ap.add_argument("--engine-dir", required=True, help="the node's model_engine_dir")
    a = ap.parse_args()
    path = engine_path(a.engine_dir, a.weights)
    if path.is_file():
        print(f"already built: {path}")  # noqa: T201 (a command-line tool)
        return
    build(a.weights, a.engine_dir)
