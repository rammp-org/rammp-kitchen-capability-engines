# Fridge handle model weights

`fridge_handle_seg.pt` is the YOLO segmentation model that finds the fridge's
door pull in the wrist picture for `fridge_hook` (`handle_model.py`). Three
classes: `bar` (the 330 mm straight grip the hook goes behind), `plate` (its
mounting plates) and `door`. The handle is the best-scoring bar of 0.40 or more
with 4 % of its pixels within 12 px of the plate or door masks.

The node does not use it yet: `handle_source` is still `sam3` or `depth`. The
model, its TensorRT build and the image's GPU stack are in place for that
switch.

It is installed in the image at
`/module_ws/install/fridge_hook/share/fridge_hook/models/fridge_handle_seg.pt`.
On the robot it runs as a TensorRT FP16 engine built from these weights, once
per robot, into `/fridge_data/engines` (the mounted data directory):

```bash
ros2 run fridge_hook build_handle_engine
```

Without an engine it runs on torch.

## Provenance

- `yolo11n-seg` from the COCO weights, trained 2026-12-08 at 640 px for 20
  epochs, batch 16, AdamW, seed 135, no mosaic and no left-right flip.
  Ultralytics 8.4.230; loads under the capability's pinned 8.4.174.
- Training data, 4,763 rows per epoch:
  - 4,280 RAMMS renders of this fridge with the door pull rebuilt to its
    measured shape (330.2 mm straight grip, 406.4 mm overall, 25.4 × 18.68 mm
    flat section). Varied: lighting, colours and finishes, the pull's height
    and position on the door, door opening, camera range (0.4–1.4 m) and
    angle, occluders and the room behind. Labels come from the renderer's
    class pass. The wrist camera's look (gain, blur, noise, JPEG) is applied
    after rendering.
  - 57 real wrist frames (gen_1_5 runs of 2026-12-01 and 12-08, and older lab
    frames without the handle), labelled by hand, repeated and with
    scaled-down copies.
- The 0.40 cutoff and the checkpoint were chosen on 9 real development frames.
- SHA-256
  `7ea1f3eb6f36169122b36593be4b29db478699c794ce7203aefc6a58ea394a35`.

## Results (offline)

On 156 real wrist frames held out of training. A find is the selected bar's
mask at IoU 0.5 or more with the hand label.

| Frames                                     | Found |
| ------------------------------------------ | ----- |
| Far frontal look (placement C, 2026-12-08) | 29/29 |
| Side views during the close (placement B)  | 46/50 |
| Clipped close-ups (2026-12-07)             | 4/15  |
| Frames without the handle: a bar reported  | 0/62  |

Through `fridge_hook`'s unchanged geometry (bar mask, depth, door-plane yaw
fit), compared with SAM 3 at the node's prompts:

| Frames                                | This model | SAM 3 |
| ------------------------------------- | ---------- | ----- |
| 2026-12-08 evening open, handle seen  | 22/34      | 22/34 |
| Earlier held-out frames, handle seen  | 10/77      | 2/77  |
| Frames without the handle: 3D handles | 0/85       | 0/85  |

Most misses in both come from the node's door-surface fit ("insufficient door
surface depth to resolve handle yaw"). The mask itself is rarely the problem.

## Not yet tested

- Timing on the Orin. On four CPU cores of a desktop: 27 ms a frame on torch,
  16 ms through ONNX Runtime.
- Any run on the robot.
