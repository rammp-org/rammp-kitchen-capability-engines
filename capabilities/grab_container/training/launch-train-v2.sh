#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mode="${1:?Use synthetic or mixed}"
case "$mode" in
    synthetic|mixed) ;;
    *) printf 'Unknown training mode %s\n' "$mode" >&2; exit 2 ;;
esac
nvidia-smi
occupied=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
if [[ -n "$occupied" ]]; then
    printf 'GPU compute clients are active\n%s\n' "$occupied" >&2
    exit 3
fi
export YOLO_CONFIG_DIR="$PWD/ultralytics-config"
exec "$HOME/.local/bin/uv" run --no-project --python .venv/bin/python python train-v2.py \
    "runs/$mode-v1/weights/best.pt" "brim-v2/$mode.yaml" --runs runs --name "$mode-v2" \
    --device 0 --epochs 20 --batch 16
