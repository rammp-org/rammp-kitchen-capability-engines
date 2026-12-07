# Brim detector weights

`food_container_brim_seg.pt` is the YOLO segmentation model that finds the food
container's brim for `grab_container` (`model_path`). Classes: `grabber` (the
brim ring the gripper pinches) and `lid`.

It is installed in the image at
`/module_ws/install/grab_container/share/grab_container/models/food_container_brim_seg.pt`,
which is the default `model_path`. The model it replaces was never in git: it
was mounted from `/home/snorlax/oxo/best.pt` on the robot computer.

The scripts that rendered the training data, trained the model and produced the
numbers below are in [`../training/`](../training/README.md).

## Provenance

- Fine-tuned 2026-12-06 from the students' `oxo_lid_and_sleeve` model (Roboflow,
  178 training images, black brim on a lab bench), which missed today's blue
  brim in every wrist view on gen_1_5.
- Training data: those 178 images plus 1,792 rendered images of the container
  from RAMMS (dataset `brim-v2`: 896 on a table, 448 in the microwave, 448 in
  the fridge; wrist-camera intrinsics, clutter and look-alike rings, varied
  lighting; labels from the renderer's own class pass).
- Ultralytics 8.4.228, two rounds of 20 epochs at 640 px (table renders, then
  all three scenes), AdamW, seed 35198. Loads under the capability's pinned
  Ultralytics 8.4.174.
- SHA-256
  `3a6726e48516e789fd0e3cea244d034c95b08806e1ec955202c3dffc07cb71e0`.

## Results (offline)

Brim confidence on real gen_1_5 wrist frames from 2026-12-06, held out of
training. The node's cutoff is 0.5.

| Frame                                         | Before | This model |
| --------------------------------------------- | ------ | ---------- |
| Table, side approach, near, cut off, lid on   | 0.05   | 0.93       |
| Table, side approach, far, lid on             | 0.02   | 0.94       |
| Table, side approach, far, lid off            | 0.06   | 0.94       |
| Table, front approach, near, cut off, lid off | 0.10   | 0.95       |
| In the microwave, farther view, lid on        | 0.02   | 0.87       |
| In the microwave, close view, lid on          | none   | 0.91       |

- Circle fit on one real depth frame (table, arm parked): radius error +23.2 mm
  before, +1.6 mm with this model. The node accepts 3 mm.
- A real recording facing the microwave from about 85 cm: brim found in 9 of 9
  frames, circle fit inside 3 mm in 6 of 8.
- The original black-brim validation split: mask mAP50-95 0.87 before, 0.86 with
  this model.

## On the robot

2026-12-06 on gen_1_5, with this file mounted as `/models/best.pt`: about 40 ms
a frame on the Jetson's GPU, and the brim found at 0.95 or higher in every
logged run at the table. One run completed a grab.

## Not yet tested

- With the open microwave door across the container the brim is missed (0 of 5
  frames).
- Nothing real inside the fridge: only rendered images.
- Views from farther than 60 cm, which the renders do not cover.
