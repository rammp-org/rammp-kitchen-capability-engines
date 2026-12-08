"""Fine-tune a YOLO pose model on the rendered button-block dataset.

    uv run python train.py DATA_YAML --runs RUNS_DIR --name NAME [--weights yolo11s-pose.pt]
        [--device cpu --threads 24]
    uv run python train.py DATA_YAML --runs RUNS_DIR --name NAME --weights models/button-pose-p34.yaml
        [--pretrained yolo11n-pose.pt]

--weights may be a model definition (models/ holds the ones smaller than nano); it then starts
from scratch, or with --pretrained from that file's layers of the same name and shape.

No flips (the five buttons are named by where they are) and no mosaic (the block is found by
its surroundings: the labels, the knob, the panel's edge). Rotation, scale and shift stay on;
the renders already hold the camera rolled every way.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO
from ultralytics.utils import torch_utils


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("--runs", type=Path, required=True)
    cli.add_argument("--name", required=True)
    cli.add_argument("--weights", default="yolo11s-pose.pt")
    cli.add_argument("--pretrained", help="with a model definition: weights to take the matching layers from")
    cli.add_argument("--device", default="0")
    cli.add_argument("--epochs", type=int, default=30)
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--imgsz", type=int, default=640, help="long side the 640x400 frames are trained at")
    cli.add_argument("--threads", type=int, help="CPU training: ultralytics stops at 8 threads otherwise")
    args = cli.parse_args()
    if args.threads:
        torch_utils.NUM_THREADS = args.threads
    YOLO(args.weights).train(
        data=str(args.data.resolve()),
        project=str(args.runs.resolve()),
        name=args.name,
        device=args.device,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        seed=81250,
        workers=8,
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        patience=0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        fliplr=0.0,
        flipud=0.0,
        degrees=20.0,
        translate=0.1,
        scale=0.35,
        hsv_h=0.02,
        hsv_s=0.5,
        hsv_v=0.4,
        pose=20.0,
        pretrained=args.pretrained or True,
        amp=True,
        plots=False,
    )


if __name__ == "__main__":
    main()
