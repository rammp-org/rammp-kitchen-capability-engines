# RAMMS brim detector v2 for appliance cavities

Added 512 microwave and 512 fridge scenes to the 1,024 v1 tabletop images. Both v2 checkpoints improved the detector on the synthetic cavity holdouts and retained all four real tabletop detections and the parked radius gate. Both detect the brim and lid in the two real microwave JPEGs. On the frontal microwave bag, mixed v2 passes 6/8 depth fits and synthetic-only v2 passes 4/8. The door-occluded bag remains below the confidence cutoff.

[Original tabletop study](table.md) · [Microwave and fridge preview](appliance-samples.jpg) · Microwave bag frame review

## Scene generation

The generator loads RAMMS Dojo's `microwave_5__root` and hinged door, and `fridge__root` and its authored door meshes from `/RammsAssets/Furniture/DojoParts/Meshes`. Hinge locations came from the corresponding `BP_microwave_5` and `BP_fridge` components. Captures run in the isolated `/Engine/Maps/Entry` editor level with the Dojo appliances assembled at their authored scale and rotated to face the camera approach axis. The layout does not load the furnished `Map_Dojo` level. The support surfaces were located using the exported mesh geometry. Inspected asset bounds and hinge transforms · [Layout parameters](../cavity-layout.json)

The microwave places the jar on the asset's glass turntable, typically 10–21 cm inside the opening with lateral offsets up to 6.4 cm. The native turntable has a visible ring and shares the cavity with hard-negative plates, lids and bowls. Its asset roof is approximately 19.3 cm above the turntable. Today's real cavity-pose fit uses a 30.48 × 19.05 cm aperture as its size prior. The simulated appliance differs in its width, finish and control panel. The appearance-matched variant uses off-white enamel, a generated warning strip and perforated-panel textures, a tile backsplash and a dark interior lit from outside. Other views use the authored metal finish and variation in the interior lamp, room color temperature and exposure.

The fridge uses four support heights, 72.24, 97.82, 117.33 and 156.84 cm above the appliance origin. The jar moves from the shelf front to 43 cm behind the opening, amid round lids, bowls, bottles and other clutter. Upper shelves, the frame and open or partly open doors occlude the jar directly. The camera sometimes peers up through a glass shelf. Translucent glass remains translucent in the class pass so it can transmit a visible target rather than acting as an opaque mask blocker. The clear jar body still masks the hidden rear brim, preserving the v1 convention.

Both scenes use the calibrated 640 × 400 wrist projection and the camera's nearest world-upright quarter turn. Typical nominal elevation is 5–45 degrees, with a smaller steep tail and fridge samples below horizontal. Camera position stays 20–60 cm from the target with yaw within 35 degrees of straight in and out of the aperture. Pose feasibility caps elevation when a deeper target would otherwise put the camera inside the appliance. The view jitter crops targets and allows realistic occlusion by roof, shelf and door. Render settings vary door angle, jar contents, lid seating, blue and black brim materials, camera roll, physical light spill and warm or cool cavity lights. The v1 post-processing adds noise, blur, channel gain and JPEG compression to RGB. The renderer generates the mask from the scene with class materials, which the same v1 converter traces into YOLO polygons.

## Dataset and training

`brim-v2` retains every v1 tabletop image and label and adds 512 microwave and 512 fridge images. It reserves one in eight adjacent microwave/fridge scene pairs for a balanced validation split. The October images participate only in the mixed training variant and the unchanged October regression split. Both v2 models warm-start from their corresponding v1 checkpoints and select using the complete v2 synthetic validation split. December real images are held out of optimization and checkpoint selection.

The editor uses UE 5.8.4 with the staged RAMMS build on the render machine. Start the editor with `launch-cavity.sh`, stage the v1 `render.py` as `job.py`, `render-cavity.py` as `cavity-job.py`, and the cavity job wrapper, JSON layout, textures and source meshes alongside them, and send `{"output":"cavity-v2","count":1024,"start":1024}` to `editor-job.json` atomically. The renderer seeds sample index i with `128431+i`. Procedural textures come from `cavity-textures.py`. The entry point `inspect-appliances.py` exports the mesh bounds and launches the editor job listener. Stop the owned editor through `{"quit":true}` after capture.

From the staged workspace `/mnt/data/ws14-brim-synth`:

```bash
uv run --no-project --python .venv/bin/python python prepare-v2.py \
    brim-v1 cavity-v2 --output brim-v2
uv run --no-project --python .venv/bin/python python audit.py brim-v2 cavity-v2
uv run --no-project --python .venv/bin/python python train-v2.py \
    runs/synthetic-v1/weights/best.pt brim-v2/synthetic.yaml \
    --runs runs --name synthetic-v2 --device 0 --epochs 20 --batch 16
uv run --no-project --python .venv/bin/python python train-v2.py \
    runs/mixed-v1/weights/best.pt brim-v2/mixed.yaml \
    --runs runs --name mixed-v2 --device 0 --epochs 20 --batch 16
```

Both runs use Ultralytics 8.4.228 on CUDA with PyTorch 2.11.0+cu130, AdamW at an initial learning rate of 0.00035, seed 35198, 640-pixel training resolution, and 2× mask downsampling.

## Real recordings

The base tabletop replay uses the four December 6 upright JPEGs at the node orientation and the same supplemental parked RGB-D pair as v1. The four JPEGs provide no fit geometry. The microwave replay uses the untouched closer and farther upright JPEGs and both occupied bag runs. The bags `5d624906` and `f85ef3c9` show the target partly behind the door and across the front of the opening, respectively. The `60c7a42a` bag shows the target on the table and is excluded from the in-cavity results. The first frames of the two occupied bags precede usable TF. The remaining 12 frames have aligned wrist depth, camera intrinsics and TF and permit the fit when a brim is detected. These frames are highly correlated within a run. There are no real in-fridge views of this container.

## Dataset audit and distribution

| Scene     | Train | Validation | Labeled masks | Median elevation |  Median range | Interior lamp on |
| --------- | ----: | ---------: | ------------: | ---------------: | ------------: | ---------------: |
| Table     |   896 |        128 |          1478 |    See v1 report | See v1 report |                — |
| Microwave |   448 |         64 |           706 |            21.9° |       44.5 cm |        211 / 512 |
| Fridge    |   448 |         64 |           707 |            21.2° |       48.1 cm |        385 / 512 |

The microwave spans 6.0–52.3° and 20.5–60.0 cm. The fridge spans −12.0–53.5° and 20.1–60.0 cm. The four fridge levels appear in 123, 130, 132 and 127 draws. Door angles span approximately 50–117° for both. There are 313 appearance-matched microwave frames, 46 cavity negatives with the target absent, and 49 scenes with the target jar and the brim removed. The mixed split uses 1,970 training images, including 178 original October frames.

The same v1 polygon audit finds 866 retained cavity brim masks and 547 cavity lid masks. At the median the serialized polygon matches the renderer mask at IoU 0.9892 and 0.9935 respectively. At the fifth percentile the IoUs are 0.9754 and 0.9802. Four very small lid regions fall below the area threshold. The lowest-IoU brim is a very small, heavily occluded fragment. Mask audit · Dataset manifest and checksums

The v2 checksum file's SHA-256 is `0fe680a56d0c66defac360f2f67e3ca75b8f90a57e74ee13a8bec6348330425a`. Every retained v1 image and label was compared byte for byte. Cavity RGB and class passes

Using the cavity-pose estimate plus the measured 5.5 cm brim elevation, frame 02 puts the occupied bag runs at about 84 cm and 86 cm from the target, at depression angles of approximately 18° and 16°. These are approximate because the fitted insertion point stands in for the actual jar center. Both runs are farther away than the synthetic 60 cm limit. The more occluded run also has the open door directly across part of the jar.

## v1 versus v2 results

### Synthetic validation

Every checkpoint was evaluated on the same 256 v2 validation images. The table reports mask mAP50–95 across both classes. Confidence is not thresholded at 0.50 for mAP. Very steep cavity bins have few frames and few labeled targets. The per-class CSVs provide label counts and both mAP50 and mAP50–95. v1 checkpoints · Synthetic v2 · Mixed v2

| Scene     | Elevation | Frames | Synthetic v1 → v2 | Mixed v1 → v2 |
| --------- | --------- | -----: | ----------------: | ------------: |
| All       | all       |    256 |     0.776 → 0.857 | 0.780 → 0.856 |
| Table     | all       |    128 |     0.880 → 0.887 | 0.877 → 0.884 |
| Table     | 15-30°    |     11 |     0.821 → 0.874 | 0.837 → 0.865 |
| Table     | 30-45°    |     11 |     0.871 → 0.865 | 0.866 → 0.874 |
| Table     | 45+°      |    106 |     0.888 → 0.891 | 0.881 → 0.886 |
| Microwave | all       |     64 |     0.652 → 0.854 | 0.688 → 0.861 |
| Microwave | \<15°     |     17 |     0.513 → 0.799 | 0.550 → 0.810 |
| Microwave | 15-30°    |     30 |     0.744 → 0.896 | 0.762 → 0.890 |
| Microwave | 30-45°    |     13 |     0.699 → 0.882 | 0.840 → 0.902 |
| Microwave | 45+°      |      4 |     0.900 → 1.000 | 0.900 → 1.000 |
| Fridge    | all       |     64 |     0.682 → 0.814 | 0.671 → 0.808 |
| Fridge    | \<15°     |     21 |     0.395 → 0.664 | 0.339 → 0.648 |
| Fridge    | 15-30°    |     26 |     0.739 → 0.834 | 0.786 → 0.836 |
| Fridge    | 30-45°    |     16 |     0.877 → 0.935 | 0.883 → 0.923 |
| Fridge    | 45+°      |      1 |     0.900 → 0.950 | 0.950 → 0.950 |

### Tabletop holdout and October regression

Confidence pairs are brim / lid at a 0.01 diagnostic cutoff. A dash marks no prediction above that diagnostic cutoff. Both v2 variants retain all four tabletop brim detections and both true lid detections at the 0.50 cutoff. The negative tabletop view 5 remains clear at 0.50. The parked confidence fell for each variant, but both v2 geometry fits remain inside the 3 mm radius and 4 mm contour RMS gates. The mixed radius error rose by 0.62 mm.

| Real tabletop frame | Synthetic v1  | Synthetic v2  | Mixed v1      | Mixed v2      |
| ------------------- | ------------- | ------------- | ------------- | ------------- |
| view1               | 0.943 / 0.972 | 0.963 / 0.969 | 0.943 / 0.962 | 0.928 / 0.966 |
| view2               | 0.945 / 0.972 | 0.949 / 0.959 | 0.951 / 0.959 | 0.944 / 0.955 |
| view3               | 0.950 / —     | 0.948 / —     | 0.948 / —     | 0.941 / —     |
| view4               | 0.960 / —     | 0.957 / 0.010 | 0.952 / 0.059 | 0.947 / 0.031 |

| Parked aligned RGB-D | Brim / lid at 0.50 | Radius error vs. 84.3 mm | Contour RMS | Geometry |
| -------------------- | ------------------ | -----------------------: | ----------: | -------- |
| Synthetic v1         | 0.942 / 0.928      |                 +1.53 mm |     1.92 mm | Pass     |
| Synthetic v2         | 0.885 / 0.829      |                 +0.84 mm |     1.59 mm | Pass     |
| Mixed v1             | 0.910 / 0.772      |                 +1.00 mm |     1.44 mm | Pass     |
| Mixed v2             | 0.896 / 0.842      |                 +1.62 mm |     1.60 mm | Pass     |

| October regression checkpoint | Mask mAP50 | Mask mAP50–95 |
| ----------------------------- | ---------: | ------------: |
| Original                      |      0.943 |         0.868 |
| Synthetic v1                  |       0.82 |         0.659 |
| Synthetic v2                  |      0.808 |         0.663 |
| Mixed v1                      |      0.955 |         0.859 |
| Mixed v2                      |       0.94 |          0.86 |

### Real microwave holdouts

| Wrist JPEG | Synthetic v1  | Synthetic v2  | Mixed v1      | Mixed v2      |
| ---------- | ------------- | ------------- | ------------- | ------------- |
| Closer     | 0.889 / 0.584 | 0.937 / 0.878 | 0.867 / 0.221 | 0.911 / 0.886 |
| Farther    | 0.704 / 0.041 | 0.874 / 0.623 | 0.627 / 0.267 | 0.874 / 0.734 |

Both v2 variants find the brim and lid in both JPEGs at 0.50. The bag counts below include the whole occupied runs for detection and use only frames with usable aligned depth and pose for geometry. Operational passes require a brim at 0.50, radius within 3 mm and contour RMS within 4 mm. Median absolute radius error uses detections at 0.50 with a computed radius, including geometric rejects.

| Bag view       | Checkpoint   | Brim detections at 0.50 | Lid detections at 0.50 | Geometry passes / RGB-D | Median absolute radius error |
| -------------- | ------------ | ----------------------: | ---------------------: | ----------------------: | ---------------------------: |
| Door occlusion | Synthetic v1 |                     0/5 |                    0/5 |                     0/4 |                            — |
| Door occlusion | Synthetic v2 |                     0/5 |                    0/5 |                     0/4 |                            — |
| Door occlusion | Mixed v1     |                     0/5 |                    0/5 |                     0/4 |                            — |
| Door occlusion | Mixed v2     |                     0/5 |                    0/5 |                     0/4 |                            — |
| Frontal        | Synthetic v1 |                     0/9 |                    0/9 |                     0/8 |                            — |
| Frontal        | Synthetic v2 |                     9/9 |                    8/9 |                     4/8 |                      3.04 mm |
| Frontal        | Mixed v1     |                     0/9 |                    7/9 |                     0/8 |                            — |
| Frontal        | Mixed v2     |                     9/9 |                    9/9 |                     6/8 |                      2.52 mm |

Both v2 checkpoints still miss the door-occluded bag at 0.50. The mixed v2 model passes more individual frontal circle fits, and neither reaches five consecutive passing frames in that clip. These are offline fits, so no hardware motion or real fridge performance was evaluated. Per-frame microwave v1 CSV · Synthetic v2 CSV · Mixed v2 CSV

### Checkpoints

- Synthetic-only v2 has SHA-256 `ed495747759e364e2f8269ca29c106299241760d836e3e01130112ee9ebad48d`. Training curve
- October + synthetic v2 has SHA-256 `3a6726e48516e789fd0e3cea244d034c95b08806e1ec955202c3dffc07cb71e0`. Training curve

Both models load with the detector's pinned Ultralytics 8.4.174 and CPU builds of PyTorch 2.10.0 and torchvision 0.25.0. Their replayed tabletop confidences match the evaluation environment. The v1 files retain their original checksums. Nothing was deployed. No task processes or compute clients remained on the render machine after the run.
