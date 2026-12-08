# Button detector: data generation and training

A YOLO pose model that finds the Comfee microwave's five buttons in the wrist
picture: one object, `button_block`, with five keypoints in
`dome_pattern.NAMES` order (`power_level`, `wgt_time_defrost`, `timer_clock`,
`stop_eco`, `start_30s`). It replaces the ring search of
`../button_press/dome_pattern.py`; the layout fit and the depth plane fit stay
on top of it (`../button_press/button_model.py`). It is trained on renders only
and tested on real wrist frames. The weights the node uses are in
[`../models/`](../models/README.md).

None of this runs on the robot or ships in the image (`.dockerignore`). The scripts are kept as they ran on
2026-12-08, so some paths name the machines they ran on. The numbers are in
`REPORT.md` beside the data (see "What is not in git").

## Files

| Step        | Files                                                                                                                                                                                                                                                                                             |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Real frames | `extract-bags.py` (wrist RGB-D and camera pose from the run bags), `label-real.py` with `real-seeds.json` (the hand-checked labels)                                                                                                                                                               |
| Object      | `mesh.py` (domes, knob, display bezel, handle), `textures.py` (the printed face, reflected rooms, tiles, wood), both into `assets/`                                                                                                                                                               |
| Render      | `render.py` (staged as `job.py`), `editor-jobs.py` (staged as `render.py`), `launch-render.sh`, `sheet.py`                                                                                                                                                                                        |
| Dataset     | `prepare.py` (labels, visibility, the camera's look), `dataset-sheet.py`                                                                                                                                                                                                                          |
| Train       | `train.py`, `models/` (pose models smaller than nano: half the width, no stride-32 branch, both)                                                                                                                                                                                                  |
| Evaluate    | `evaluate.py` (the model, `dome_pattern.detect`, and the model with the rim shift, on the real frames), `evaluate-synth.py` (the model on the rendered validation frames, by camera elevation), `size-sweep.py` (one row per weights and input size: found, error, false positives, GFLOPs, time) |
| Environment | `pyproject.toml`, `uv.lock` (run with `uv`)                                                                                                                                                                                                                                                       |

## How the pieces fit

- **The object.** The Dojo microwave in RAMMS is not the Comfee, so the front
  is built in the editor: a carcass with the face printed on it (door, window,
  display, labels, measured from the real frames), and lathed parts for the
  knob, the display bezel, the handle and each button (a chrome dome in a dark
  gap with a pale halo). The chrome is an unlit mirror of a room picture with
  a dark blob where it reflects the gripper. Nothing is saved to the project.
- **The render.** A `SceneCapture2D` with the wrist camera's intrinsics
  (640x400), a colour pass and a class pass with one flat colour per button.
  Each frame draws the panel (print, dome radius, height, profile, gap, halo,
  reflectance), the room, the lights, the exposure, the fingertips, and the
  camera (20-60 cm mostly, to 120 cm, any roll, up to 50 deg off the panel's
  normal). `BTN_STEEP=1` keeps to the pitched-down press look (15-55 deg above
  the normal, 20-38 cm). Negatives: the handle or door alone, a panel with
  outline buttons or none, the Dojo appliances, an empty counter.
- **The labels.** The keypoints are the button centres projected by the
  capture's own pinhole; a button is visible when enough of its dome shows in
  the class pass. `prepare.py` prints the audit: the class pass's dome centroid
  against the projected centre.
- **The real test set.** Every wrist frame of six robot runs, labelled from
  still-arm clusters (circle fits of the dark gap on the temporal mean) and a
  metric template for the other frames. It is never trained on.

## What it needs

- **RAMMS**: a built editor project (Unreal 5.8.4, offscreen Vulkan, editor
  Python) with the Dojo appliances, as for the brim detector
  (`../../grab_container/training/README.md`).
- **A GPU** to render and to train (`train.py`, about a minute an epoch for
  the nano model on the render machine's card; `--device cpu --threads N`
  works and is some twenty times slower).
- **The run bags** for the real test set (`press_20261207_222636`, `_222711`,
  `press_20261208_063239`, `_063913`, `_072748`, `_073107`).

## What is not in git

`assets/` (written by `mesh.py` and `textures.py`), the renders, the dataset,
the weights and the real frames. On 2026-12-08 they were in
`~/atdev/button-detector-data` on the development machine (`PLAN.md`,
`REPORT.md`, `real/`, `synth/`, `runs/`, `eval/`) and in
`/mnt/data/ws15-button-synth` on the render machine. The renders are
reproducible from the seed in `render.py` and the frame ranges in the report.
