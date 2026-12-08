#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
checkpoint="${1:?Provide the checkpoint}"
mode="${2:?Provide the variant}"
export OMP_NUM_THREADS=4
table="$HOME/ws13-sim-data/recordings/grab_container_20261206/wrist_views"
microwave="$HOME/ws13-sim-data/recordings/microwave_grab_20261206"
uv run --no-sync python evaluate.py "$checkpoint" "$table" > "work/$mode-v2.csv"
uv run --no-sync python radius.py "$checkpoint" work/parked_rgbd > "work/parked-$mode-v2.json"
uv run --no-sync python evaluate-cavity-real.py "$microwave" work/cavity-rgbd "$checkpoint" > "work/microwave-$mode-v2.csv"
uv run --no-sync yolo segment val model="$checkpoint" data="$PWD/work/brim-v2/regression.yaml" \
    imgsz=640 batch=4 workers=0 device=cpu project="$PWD/work/metrics" name="$mode-v2-regression" \
    plots=False > "work/$mode-v2-october.log" 2>&1
