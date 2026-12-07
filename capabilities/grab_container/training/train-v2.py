"""Fine-tune a checkpoint using an explicitly chosen data mixture."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("weights", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--runs", type=Path, required=True)
    cli.add_argument("--name", required=True)
    cli.add_argument("--device", default="0")
    cli.add_argument("--epochs", type=int, default=20)
    cli.add_argument("--batch", type=int, default=16)
    args = cli.parse_args()
    YOLO(args.weights).train(
        data=str(args.data.resolve()),
        project=str(args.runs.resolve()),
        name=args.name,
        device=args.device,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=640,
        seed=35198,
        workers=4,
        optimizer="AdamW",
        lr0=0.00035,
        warmup_bias_lr=0.00035,
        cos_lr=True,
        patience=0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        overlap_mask=False,
        mask_ratio=2,
        pretrained=True,
        amp=True,
        plots=False,
    )


if __name__ == "__main__":
    main()
