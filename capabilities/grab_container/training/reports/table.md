# RAMMS food-container brim detector

The synthetic-only checkpoint detected the brim in all four reserved December 6 wrist views at the 0.50 cutoff. It passed the single-frame parked RGB-D geometry check with a +1.53 mm radius error. October mask mAP50–95 was 0.868 before fine-tuning, 0.659 after synthetic-only fine-tuning, and 0.859 with October training images mixed in. Primary weights [Contact sheet](table-samples.jpg)

## Real holdout and baseline

The evaluation uses the four 2026-12-06 wrist JPEGs in the capability's saved upright orientation. The predictions below are the maximum confidence by class at a diagnostic cutoff of 0.01, with full-resolution masks enabled. At the capability's 0.50 cutoff the existing checkpoint returns a lid in views 1 and 2 and no detections in views 3 and 4. The four JPEGs have no aligned depth.

| View | Pose and target state         | Baseline brim | Baseline lid |
| ---- | ----------------------------- | ------------: | -----------: |
| 1    | Side, near, cropped, lid on   |         0.052 |        0.909 |
| 2    | Side, far, whole, lid on      |         0.018 |        0.864 |
| 3    | Side, far, whole, lid off     |         0.062 |        0.224 |
| 4    | Front, near, cropped, lid off |         0.095 |        0.362 |

The additional aligned-depth capture under `view5_front_near_lid_off_full` points at a cabinet and counter. Neither image shows the blue food-container brim. The black oval on the counter is distinct from the target container. The wrist image serves as a negative check and provides no target radius. In the upright orientation derived from its metadata, the baseline produced no detection at 0.5 and a lid candidate at 0.063 at the diagnostic cutoff.

Baseline October validation scored 0.943 mask mAP50 and 0.868 mask mAP50–95 over 48 images and 77 instances. The brim class scored 0.989 and 0.919, respectively. Ultralytics 8.4.228, image size 640, CPU. See baseline log and real-frame CSV.

The October training/validation labels include 206 brim instances. Across their polygons, the median per-instance BGR values ranged from \[20,22,18\] to \[82,84,65\] per channel. Zero instances had a median blue channel above 80 and at least 25 greater than red. The sampled annotations follow visible brim edges and exclude the region behind the container. Color is a plausible contributor alongside viewpoint, cropping, illumination and background. These frames cannot isolate their effects.

## Reference geometry

Today's blue-brim jar, pale-pink lid, and light butcher-block table are the appearance references. The model uses an 8.43 cm maximum brim radius and a 5.50 cm highest point on the brim, measured previously. The radial mesh profiles are in `../mesh.py`, with all positions in centimeters from the table at z=0.

| Feature                | Assumed geometry                                                                                                                        |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| Brim                   | 5.33 cm inner radius, 4 mm thickness, 0.6 mm outer bevel                                                                                |
| Jar                    | 4.70 cm flat bottom radius, 5.00 cm body radius 3 mm up, 5.35 cm radius at the brim, 5.50 cm maximum lip radius, 8.65 cm overall height |
| Jar wall and base      | 2.5–3 mm wall, 3.6 mm bottom thickness                                                                                                  |
| Lid                    | 5.70 cm largest radius, sits at z=8.53 cm, 1.58 cm total rise, approx. 2.7 cm raised-center radius                                      |
| Contents               | Empty or 1.5–5 cm apparent fill                                                                                                         |
| Table and surroundings | 108 × 80 cm crop of the tabletop, 3.2 cm slab, floor 75 cm below                                                                        |

Measure the jar's bottom and lip diameters, height, wall thickness, brim inner diameter and thickness, lid diameter and seated height, and raised-center diameter and height to replace these assumptions. The clear jar material and surface roughness are visual approximations.

## Headless environment

Rendering and training ran on a separate GPU machine. The RTX 3090 had 270 MiB in use by desktop graphics and 0% GPU utilization at initial inspection. UE 5.8.4 is at `/mnt/data/ue58`. The UE tree at `~/ue5` is 5.7.1. RAMMS runs offscreen with Vulkan and editor Python via `-ExecutePythonScript`. The local MCP endpoint refused connections and the development machine's NVIDIA driver could not communicate with the GPU. A first editor launch failed to resolve EnhancedInput from the staged project. The launcher now adds the engine and project plugin library directories.

## Asset and visible-mask capture

The RAMMS branch `work/brim-detector-synth` points to `d0c33c1`. It references RammsAssets commit `11471c9` on the same-named local branch. Drag `/RammsAssets/FoodContainer/BP_FoodContainer` into a level with its origin on the table. The four mesh components are independently editable. Use `M_Black` for both the brim and lower sleeve to switch color, and clear the lid component's visibility to open the container. Collision is disabled for this visual asset.

The sleeve below the flat brim is blue and fluted in the parked-room recording. Its assumed geometry spans 0.15 to 5.12 cm above the table, with a maximum radius of 6.66 cm. It follows the brim's material and has its own mesh outside the `grabber` label.

The detector-view camera uses an explicit reverse-Z projection from (fx, fy, cx, cy) = (398.4, 398.3, 338.0, 203.2) at 640 × 400. The synthetic camera is positioned in table coordinates and the finger occluders are approximated in camera coordinates. The supplied tool-to-camera transform remains the robot calibration. The preprocessor rotates both RGB and class passes by the nearest world-upright quarter turn, using the same axis-selection rule as the node. Gaussian blur, color gain, pixel noise and JPEG compression affect RGB only.

Each frame uses a second Unreal base-color render with identical transforms and depth-tested black, red or green materials. Black marks occluding surfaces, red marks the flat brim, and green marks the fitted lid. The opaque proxy for the clear jar excludes the occluded rear brim even if some blue shows through the real glass. The converter traces the visible outer boundary and holes, joining holes and disconnected fragments with a doubled seam for YOLO polygons. It drops islands below 12 square pixels. In the 206 original October brim annotations, the median labeled pixel area was 0.534 of the convex-hull pixel area, consistent with tracing the visible band. The off-container lids and rings act as negatives, even when they resemble the target.

The generator alternates between a core and wide view. The core samples from 15/25 to 24/40 cm horizontal offset/height above the brim, at arbitrary azimuth. Wide views sample 15–90 degrees elevation and 20–80 cm distance. Jitter in the look-at position creates off-center targets and crops. About half the core draws use a light-wood-table setup modeled on the room recording, with upward-biased exposure under high-bay lighting, a laptop, and a bottle. Other views sample table materials, floor and cabinet/chair proxies, sparse to heavy table clutter, similar rings, cups and bowls, a reaching hand/sleeve proxy, no-rim containers, and empty scenes. Lighting modes include overhead, one-sided daylight, warm indoor light, a hard source, and mixed temperatures. Some clutter and background people remain simple proxies. Highlights can clip and shadows can make the brim hard to distinguish. The sheet shows the remaining appearance gap alongside the geometry. [30-frame contact sheet](table-samples.jpg)

## Supplemental parked-arm depth

The first four color images in today's parked-arm bag have a stationary target on the table. The extractor chose the earliest closest valid RGB/depth pair with camera-frame agreement and an available TF pose. Its messages are 100 ms apart because the bag was thinned. This is a wide desk view rather than an executed capability view. At the operational cutoff the baseline scored 0.511 for the brim, but the circle radius was 107.47 mm, 23.17 mm too large, with 12.25 mm contour RMS. Both geometry gates failed. A diagnostic color threshold within the known target region gave 81.61 mm and 1.04 mm RMS as an independent depth sanity check. The radius check uses one still per run and cannot verify the node's five-frame agreement. Baseline parked-arm fit

## Reproduction

The supplied source weights have SHA-256 `6fd1f5f0defd54f856d96f24b594bf64506a1e6d849fb981fac486d67c501bc1`. The dataset version is `brim-v1`. Its RGB and visible-label manifests come from render indices 0–29 and 30–1023, with seeds 35198 and 35228, respectively. Both the synthetic-only and optional October mix use the same synthetic validation images for checkpoint selection. The October regression evaluation uses the original 48 valid images. Today's real robot images are held out from training and checkpoint selection.

Run from the isolated render-machine workspace `/mnt/data/ws14-brim-synth` after staging the files and creating the CUDA environment through `uv`. The render job wrapper loads the generation script and can accept a subsequent JSON job without restarting the editor. The launcher uses the prior RAMMS build's DDC and editor Python, and sets local workspace-specific bridge ports.

```bash
uv venv --python /usr/bin/python3 .venv
uv pip install --python .venv/bin/python --torch-backend=cu130 \
    ultralytics==8.4.228 torch==2.11.0 torchvision==0.26.0
uv run --no-project --python .venv/bin/python python prepare.py \
    samples-final scale-v1 --original legacy --output brim-v1
uv run --no-project --python .venv/bin/python python train.py \
    best.pt brim-v1/synthetic.yaml --runs runs --name synthetic-v1 \
    --device 0 --epochs 20 --batch 16
uv run --no-project --python .venv/bin/python python train.py \
    best.pt brim-v1/mixed.yaml --runs runs --name mixed-v1 \
    --device 0 --epochs 20 --batch 16
```

Both runs use 640-pixel training resolution, AdamW at an initial learning rate of 0.001, seed 35198, and a two-pixel mask downsample factor. The same epoch count gives the larger mixed set more optimizer steps. The legacy-only validation images do not participate in optimization or checkpoint selection.

There are 896 synthetic training images and 128 synthetic validation images. The latter contain 181 labeled objects. All 1,024 images contain 913 brim and 565 lid labels. There are 917 full-object layouts, 56 layouts without the brim, and 51 empty-target layouts. Of the 1,024 draws, 283 match the light-wood room setup. The mixed ablation adds 178 October training images. The SHA-256 of the dataset file manifest is `157fc70dac147ca91b05b0908fba08693b558b837bca8e509f65b8df2bb04293`. Dataset checksums

| Synthetic axis          | Bins in order                                   | Train counts         | Validation counts |
| ----------------------- | ----------------------------------------------- | -------------------- | ----------------- |
| View family             | Core, wide                                      | 448, 448             | 64, 64            |
| Elevation               | Below 35°, 35–65°, 65° and above                | 109, 630, 157        | 15, 90, 23        |
| Distance                | Below 33 cm, 33–50 cm, 50 cm and above          | 195, 479, 222        | 40, 60, 28        |
| Placed tabletop clutter | 0–4, 5–14, 15+                                  | 354, 197, 345        | 54, 32, 42        |
| Exposure draw           | Dim, normal, bright                             | 135, 645, 116        | 22, 80, 26        |
| Median 8-bit luma       | Below 60, 60–174, 175+                          | 190, 324, 382        | 28, 55, 45        |
| Main light temperature  | Below 3700 K, 3700–5399 K, 5400 K and above     | 192, 612, 92         | 26, 82, 20        |
| Source layout           | Daylight, mixed, overhead, hard spot, warm lamp | 92, 114, 543, 80, 67 | 20, 10, 74, 8, 16 |

The median polygon-to-render mask IoU was 0.989 for brim and 0.996 for lid across all retained labels. Two tiny brim regions were omitted by the area threshold. The fifth-percentile IoUs were 0.968 and 0.985. The preview caught an OBJ up-axis mismatch and Unreal's asynchronous default-material substitution. The final pass verifies upright mesh bounds and completes asset compilation before capture. The editor smoke check spawned the Blueprint, confirmed the four meshes and 8.53 cm lid height, applied the black material to both sleeve parts, and hid the lid. Polygon audit Blueprint check

The renderer staging uses the built RAMMS editor project at `/mnt/data/ws13-sim/sim4-render/project` as its input and an isolated user directory. On the render machine, stage `editor-jobs.py` as `render.py`, the local `render.py` as `job.py`, and the four OBJ files and wood PNG alongside them. `bash launch-render.sh 30 0 samples-final` renders the preview. The active editor accepts an atomic `editor-job.json` with `{"output":"scale-v1","count":994,"start":30}` and closes on a job with `{"quit":true}`. The full RGB and class pass batches are available in preview renders and scale renders.

The raw-camera fingers are simplified blocks. After the upright transform, the sampled core views put them predominantly on the right, whereas the four reserved wrist views show them on the left. Horizontal flip augmentation was enabled in training. The synthetic set provides limited fidelity for hand shape, fine material reflections and room background.

## Evaluation

The synthetic-only checkpoint is the primary deliverable. The October-mix checkpoint is included as the ablation. Confidence pairs below are brim / lid at a 0.01 diagnostic cutoff. At the 0.50 operational cutoff both models found all four reserved brims and the two lids that were present. Neither returned a detection on view 5 at 0.50. The four positive view frames lack aligned depth. Real samples share the same room, so they cannot independently separate illumination, background and viewpoint effects.

| Real frame | Distance bin | View and clutter                  | Median luma | Baseline      | Synthetic-only | October + synthetic |
| ---------- | ------------ | --------------------------------- | ----------: | ------------- | -------------- | ------------------- |
| view1      | \<33 cm      | Side, near, cropped, 35–65°, low  |         146 | 0.052 / 0.909 | 0.943 / 0.972  | 0.943 / 0.962       |
| view2      | 33–50 cm     | Side, far, whole, 35–65°, low     |          80 | 0.018 / 0.864 | 0.945 / 0.972  | 0.951 / 0.959       |
| view3      | 33–50 cm     | Side, far, whole, 35–65°, low     |          90 | 0.062 / 0.224 | 0.950 / —      | 0.948 / —           |
| view4      | \<33 cm      | Front, near, cropped, 35–65°, low |          95 | 0.095 / 0.362 | 0.960 / —      | 0.952 / 0.059       |
| view5      | —            | Negative cabinet-and-counter view |           — | — / 0.063     | 0.014 / 0.103  | 0.049 / 0.040       |

The four target views are in the middle luma bin. Their elevation and range are nominal values from the capture setup, and clutter is a visual estimate. There is no measured scene color temperature or camera white-balance setting in the JPEG evidence.

| Parked RGB-D pair at 0.50 | Brim / lid confidence |    Radius | Error vs. 84.3 mm | Contour RMS | Single-frame geometry |
| ------------------------- | --------------------- | --------: | ----------------: | ----------: | --------------------- |
| Original                  | 0.511 / —             | 107.47 mm |         +23.17 mm |    12.25 mm | Fail                  |
| Synthetic-only            | 0.942 / 0.928         |  85.83 mm |          +1.53 mm |     1.92 mm | Pass                  |
| October + synthetic       | 0.910 / 0.772         |  85.30 mm |          +1.00 mm |     1.44 mm | Pass                  |

| Checkpoint          | October mask mAP50 | October mask mAP50–95 | Synthetic mask mAP50 | Synthetic mask mAP50–95 |
| ------------------- | -----------------: | --------------------: | -------------------: | ----------------------: |
| Original            |              0.943 |                 0.868 |                0.410 |                   0.266 |
| Synthetic-only      |              0.820 |                 0.659 |                0.997 |                   0.881 |
| October + synthetic |              0.955 |                 0.859 |                0.991 |                   0.877 |

The two fine-tuned checkpoints produce similar detection scores in the four wrist frames and both pass the parked frame's geometry. Mixing October training images recovers 0.200 mask mAP50–95 on October validation compared with synthetic-only and stays within 0.009 of the original checkpoint there. Synthetic-validation scores are close. The two results show that synthetic data transferred to these real scenes, and that a mix better preserved behavior on the original appearance. They do not isolate color as the cause and provide no multi-frame reliability estimate.

### Synthetic validation by scene factors

Cells count masks at confidence ≥0.50 that match the expected mask at IoU ≥0.50. Each cell reports *brim TP/expected · lid TP/expected*. Full counts, false positives, and mean IoU over positives are in the CSVs. Baseline bins Synthetic-only bins Mixed bins

| Factor      | Bin         | Baseline       | Synthetic-only  | October + synthetic |
| ----------- | ----------- | -------------- | --------------- | ------------------- |
| All         | All         | 20/111 · 32/70 | 107/111 · 69/70 | 109/111 · 67/70     |
| View        | Core        | 11/58 · 21/32  | 57/58 · 32/32   | 57/58 · 31/32       |
| View        | Wide        | 9/53 · 11/38   | 50/53 · 37/38   | 52/53 · 36/38       |
| Elevation   | \<35°       | 3/12 · 0/9     | 12/12 · 9/9     | 12/12 · 8/9         |
| Elevation   | 35–65°      | 17/79 · 26/46  | 76/79 · 45/46   | 77/79 · 44/46       |
| Elevation   | ≥65°        | 0/20 · 6/15    | 19/20 · 15/15   | 20/20 · 15/15       |
| Distance    | \<33 cm     | 5/35 · 11/21   | 34/35 · 20/21   | 35/35 · 18/21       |
| Distance    | 33–50 cm    | 13/53 · 16/30  | 51/53 · 30/30   | 51/53 · 30/30       |
| Distance    | ≥50 cm      | 2/23 · 5/19    | 22/23 · 19/19   | 23/23 · 19/19       |
| Clutter     | 0–4         | 13/48 · 19/34  | 46/48 · 34/34   | 48/48 · 33/34       |
| Clutter     | 5–14        | 4/26 · 5/15    | 26/26 · 15/15   | 26/26 · 15/15       |
| Clutter     | 15+         | 3/37 · 8/21    | 35/37 · 20/21   | 35/37 · 19/21       |
| Exposure    | Dim         | 7/18 · 4/11    | 17/18 · 11/11   | 18/18 · 9/11        |
| Exposure    | Normal      | 10/70 · 23/42  | 67/70 · 41/42   | 68/70 · 41/42       |
| Exposure    | Bright      | 3/23 · 5/17    | 23/23 · 17/17   | 23/23 · 17/17       |
| Luma        | \<60        | 6/22 · 2/15    | 21/22 · 15/15   | 21/22 · 14/15       |
| Luma        | 60–174      | 9/49 · 13/29   | 46/49 · 29/29   | 48/49 · 28/29       |
| Luma        | ≥175        | 5/40 · 17/26   | 40/40 · 25/26   | 40/40 · 25/26       |
| Temperature | \<3700 K    | 3/20 · 2/16    | 20/20 · 16/16   | 20/20 · 15/16       |
| Temperature | 3700–5399 K | 14/74 · 24/41  | 73/74 · 40/41   | 73/74 · 40/41       |
| Temperature | ≥5400 K     | 3/17 · 6/13    | 14/17 · 13/13   | 16/17 · 12/13       |
| Lighting    | Daylight    | 3/17 · 6/13    | 14/17 · 13/13   | 16/17 · 12/13       |
| Lighting    | Mixed       | 1/7 · 0/4      | 7/7 · 4/4       | 7/7 · 3/4           |
| Lighting    | Overhead    | 10/66 · 24/38  | 65/66 · 38/38   | 65/66 · 38/38       |
| Lighting    | Hard spot   | 4/8 · 0/3      | 8/8 · 2/3       | 8/8 · 2/3           |
| Lighting    | Warm lamp   | 2/13 · 2/12    | 13/13 · 12/12   | 13/13 · 12/12       |

### Weights and verification

- Primary best.pt has SHA-256 `94f3efe6f414f8eae0bffe06d84316cdddd5392ab47467ea47ba7b366e0fbd0d` and can be copied to `/models/best.pt`. It loaded and reproduced the wrist confidences and parked fit using the capability's pinned Ultralytics 8.4.174 with CPU builds of PyTorch 2.10.0 and torchvision 0.25.0. Compatibility replay
- October-mix ablation has SHA-256 `262f2202a267b0c5a2b3cde27f78e18aa081b69518b3d1144369c565deff2e06`. Synthetic training curve Mixed training curve
- The Jetson runtime, action execution, and the capability's five-frame agreement remain unverified. This was an offline simulation and replay study. Deployment was left untouched and the render machine returned to 0% GPU utilization with only its desktop graphics clients.
