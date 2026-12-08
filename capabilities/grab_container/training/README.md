# Brim detector: data generation and training

How `../models/food_container_brim_seg.pt` was made: the container modelled in
RAMMS, wrist-camera renders with labels from the renderer, a fine-tune of the
previous YOLO segmentation model, and the evaluation on real frames.

None of this runs on the robot or ships in the image (`.dockerignore`). The
scripts are kept as they ran on 2026-12-06, so some paths name the machines
they ran on.

## Results

- [`reports/table.md`](reports/table.md): the container on a table (dataset
  `brim-v1`), with the reproduction commands.
- [`reports/appliances.md`](reports/appliances.md): the microwave and fridge
  scenes added (dataset `brim-v2`, the shipped model).
- [`../models/README.md`](../models/README.md): the shipped file's provenance
  and headline numbers.

## Files

| Step                | Files                                                                                                                  |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Object              | `mesh.py` writes `Brim.obj`, `Jar.obj`, `Lid.obj`, `Sleeve.obj`; `wood.py` and `cavity-textures.py` write the textures |
| Render, table       | `render.py`, `editor-jobs.py`, `launch-render.sh`                                                                      |
| Render, appliances  | `render-cavity.py`, `cavity-jobs.py`, `cavity-layout.json`, `inspect-appliances.py`, `launch-cavity.sh`                |
| Dataset             | `prepare.py`, `prepare-v2.py` (masks to YOLO polygons, splits), `audit.py`, `bins.py`, `sheet.py`, `cavity-sheet.py`   |
| Train               | `train.py`, `train-v2.py`, `launch-train.sh`, `launch-train-v2.sh`                                                     |
| Evaluate            | `evaluate.py`, `scene-metrics.py`, `radius.py` (the node's circle fit), `validate.sh`, `validate-v2.sh`                |
| Real frames with tf | `extract_parked.py`, `extract-cavity-bags.py`, `evaluate-cavity-real.py`                                               |
| Environment         | `pyproject.toml`, `uv.lock` (run with `uv`)                                                                            |

## What it needs

- **RAMMS with the container asset.** The renders use a built RAMMS editor
  project (Unreal 5.8.4, offscreen Vulkan, editor Python). The container is
  `/RammsAssets/FoodContainer/BP_FoodContainer`, on the branch
  `work/brim-detector-synth` of `ramms-sim` and `RammsAssets`. The microwave and
  fridge are the Dojo assets.
- **The previous weights** to fine-tune from (`oxo_lid_and_sleeve`, SHA-256
  beginning `6fd1f5f0`) and their 178 training images.
- **A GPU** for rendering and training. Evaluation runs on CPU.

## What is not in git

The datasets (`brim-v1`, `brim-v2`, about 3.4 GB with the renders), the four
checkpoints of both rounds, and the real test frames and recordings. On
2026-12-06 they were in `~/ws14-brim-synth/work` and `~/ws13-sim-data` on the
development machine, and in `/mnt/data/ws14-brim-synth` on the render machine.
The renders are reproducible from the seeds in the reports.
