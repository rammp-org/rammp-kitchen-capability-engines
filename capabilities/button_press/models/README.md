# Button model weights

`button_block_pose.pt` is the YOLO pose model that finds the Comfee microwave's
five buttons in the wrist picture for `button_press` (`button_model.py`): one
object, `button_block`, with five keypoints, the dome centres in
`dome_pattern.NAMES` order (`power_level`, `wgt_time_defrost`, `timer_clock`,
`stop_eco`, `start_30s`).

It is installed in the image at
`/module_ws/install/button_press/share/button_press/models/button_block_pose.pt`.
On the robot it runs as a TensorRT engine built from these weights
(`ros2 run button_press build_button_engine`, once per robot), else on torch.

The scripts that rendered the training data, trained the model and produced the
numbers below are in [`../training/`](../training/README.md).

## Provenance

- `yolo11n-pose` (2.66 M parameters), from the COCO-pose weights, trained
  2026-12-08 on rendered frames only: 26,000 frames of the Comfee front built
  in RAMMS (19,507 with the buttons, 6,493 backgrounds; wrist-camera
  intrinsics, 640x400; the panel, lighting, exposure and camera pose varied).
  No real frame is in the training set.
- Ultralytics 8.4.230, 15 epochs at 640 px, batch 48, AdamW, seed 81250, no
  mosaic and no left-right flip (the layout is not mirror-symmetric). Loads
  under the capability's pinned Ultralytics 8.4.174.
- SHA-256
  `94717e59b7e059a97e27308b3f2359ca74a1ec0d53df5f59853838d7fa1f2fac`.

## Results (offline)

On 194 hand-checked wrist frames from six runs on gen_1_5 (2026-12-07 and
2026-12-08), none of them in training. Right = `start_30s` within 5 mm on the
panel.

| Frames                                   | Model | `dome_pattern.detect` (ring search) |
| ---------------------------------------- | ----- | ----------------------------------- |
| Still looks, camera 24-35 cm from panel  | 46/46 | 2/46, 16 on the door handle         |
| Approach frames (arm moving, 15-34 cm)   | 38/38 | -                                   |
| Empty frames (no buttons): answers given | 0/36  | -                                   |

Median `start_30s` error on the still looks 0.25 mm, 95th percentile 0.52 mm.

Through `button_model.detect` (the model's keypoints, then `dome_pattern`'s
layout fit on the depth image), same frames: every still look from 27 to 92 cm
gives a fit; 4 of 6 at 24 cm (no depth at a dome); nothing under 22 cm, where
the depth camera does not read; no fit on the 36 empty frames.

Timed on snorlax (AGX Orin, the live stack running, load average ~19): the
TensorRT FP16 engine takes 10 ms a frame (2 ms of it the network), 5 ms on a
quieter machine; the weights on torch on the same GPU 23-25 ms. The FP16
engine's `start_30s` pixel is within 0.03 px (median) of the weights'.

Not measured: real frames at a pitched-down look (renders only), and the
92 cm home view's accuracy (its labels sit about 2.5 px low).
