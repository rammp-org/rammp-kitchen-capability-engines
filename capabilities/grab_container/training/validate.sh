#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
checkpoint="${1:?Provide the checkpoint}"
name="${2:?Provide the run name}"
export OMP_NUM_THREADS=4
views="$HOME/ws13-sim-data/recordings/grab_container_20261206/wrist_views"
uv run --no-sync python evaluate.py "$checkpoint" "$views" > "work/$name.csv"
uv run --no-sync python radius.py "$checkpoint" work/parked_rgbd > "work/parked-$name.json"
uv run --no-sync python bins.py "$checkpoint" work/brim-v1 > "work/$name-bins.csv"
uv run --no-sync yolo segment val model="$checkpoint" data="$PWD/work/brim-v1/regression.yaml" \
    imgsz=640 batch=4 workers=0 device=cpu project="$PWD/work/metrics" name="$name-regression" \
    plots=False > "work/$name-val.log" 2>&1
uv run --no-sync yolo segment val model="$checkpoint" data="$PWD/work/brim-v1/synthetic.yaml" \
    imgsz=640 batch=4 workers=0 device=cpu project="$PWD/work/metrics" name="$name-synth" \
    plots=False > "work/$name-synth-val.log" 2>&1
