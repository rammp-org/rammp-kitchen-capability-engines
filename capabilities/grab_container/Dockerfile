# syntax=docker/dockerfile:1

# Built from the repo root (`make build CAP=grab_container`). The image colcon-builds
# the same packages you build natively in ~/ros2_ws — capability_engine and
# this capability — and runs the same launch file.
#
# Pin an explicit base tag (a release or a dated nightly), never :humble or
# :latest — the tag records which rammp-interfaces-ros2 version this image
# speaks. Use rammp-cuda only if the node needs the GPU, and then drop
# torch/torchvision from your requirements (the base ships the Jetson wheels).
# arm64 only.
#
# 2.4.0-jp6 carries rammp-interfaces-ros2 v2.3.0, all seven packages (arm, base,
# common, orchestrator, perception, peripheral, ui_bridge), with the ExecuteAction
# token and SetEngineOverlayVisible capability_engine uses. Its arm messages are the
# arm driver's (since 73e7ed1716bf, the nightly driver's, only SetContactThresholds
# and CONTACT_STOP were added), so self.arm speaks them exactly.
# rammp_curobo_interfaces it does not carry.

# GPD (Grasp Pose Detection, atenpas/gpd), the brim's grasp point with grasp_source "gpd" (grab_container/gpd.py),
# built in its own stage: only /opt/gpd and the runtime libraries it links reach the image (not the source
# tarball, the build tree or libpcl-dev). A pinned commit with gpd/gpd.patch: portable compiler flags (upstream's
# are x86-only: -mtune=intel -mavx2 -mfma), one printed line per grasp, and sample points from a file. Kept: the
# binary and its libgpd.so (its RUNPATH is the build directory), cfg/, and the LeNet 15-channel weights gpd.py
# runs; runtime-packages.txt lists the Ubuntu packages of every library they link (the main stage installs those).
FROM ghcr.io/rammp-org/rammp-cuda:2.4.0-jp6 AS gpd
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG GPD_COMMIT=6327f20eabfcba41a05fdd2e2ba408153dc2e958
ADD https://github.com/atenpas/gpd/archive/${GPD_COMMIT}.tar.gz /tmp/gpd.tar.gz
COPY capabilities/grab_container/gpd/gpd.patch /tmp/gpd.patch
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends libpcl-dev libopencv-dev \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/gpd \
    && tar -xzf /tmp/gpd.tar.gz -C /opt/gpd --strip-components=1 \
    && patch -d /opt/gpd -p1 < /tmp/gpd.patch \
    && cmake -S /opt/gpd -B /opt/gpd/build -DCMAKE_BUILD_TYPE=Release -Wno-dev \
    && make -C /opt/gpd/build -j"$(nproc)" gpd_detect_grasps \
    && find /opt/gpd/build -mindepth 1 -maxdepth 1 ! -name detect_grasps ! -name "libgpd.so*" -exec rm -rf {} + \
    && find /opt/gpd/models -mindepth 1 -maxdepth 2 ! -path "/opt/gpd/models/lenet" \
        ! -path "/opt/gpd/models/lenet/15channels*" -exec rm -rf {} + \
    && rm -rf /opt/gpd/src /opt/gpd/include /opt/gpd/tutorials /opt/gpd/pytorch /opt/gpd/contrib /opt/gpd/readme \
    && ldd /opt/gpd/build/detect_grasps /opt/gpd/build/libgpd.so | awk '/=> \//{print $3}' | sort -u \
        | while read -r f; do dpkg -S "$(readlink -f "$f")" 2>/dev/null || dpkg -S "$f" 2>/dev/null || true; done \
        | cut -d: -f1 | sort -u | grep -v -- "-dev$" > /opt/gpd/runtime-packages.txt \
    && grep -q "^libpcl-common" /opt/gpd/runtime-packages.txt

# rammp-cuda, not rammp-base: the ring detector's YOLO runs on the Jetson's GPU (the image
# ships CUDA 12.6 and the Jetson builds of torch 2.10.0 / torchvision 0.25.0).
FROM ghcr.io/rammp-org/rammp-cuda:2.4.0-jp6

WORKDIR /module_ws

# self.arm plans and checks poses on a PyBullet model of the arm. PyPI ships no
# arm64 wheel, so this compiles from source (the base has gcc, g++ and Python.h).
# 3.2.7 is the version the SheppyArm goldens were recorded with. numpy is in the
# base; scipy comes from rosdep (capability_engine's package.xml). Its own layer,
# before the COPYs, so editing code never recompiles it.
RUN pip install --no-cache-dir pybullet==3.2.7

# The ring detector (grasp.detect_ring): ultralytics for the YOLO segmentation model, at
# the version the microwave's detector runs with on the Jetson (2026-10-28). The base's torch,
# torchvision and numpy are held where they are (a constraints file of their installed
# versions), so ultralytics can't swap the Jetson CUDA torch for a PyPI one. (These layers are
# microwave_grab's, line for line: a machine that built one reuses them for the other.)
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN pip freeze | grep -iE '^(torch|torchvision|numpy)==' > /tmp/keep.txt \
    && pip install --no-cache-dir -c /tmp/keep.txt ultralytics==8.4.174 onnx==1.23.2 onnxslim==0.1.98 \
    && rm /tmp/keep.txt

# The ring detector runs a TensorRT engine when one was built on the robot (brim_engine.py: engines are specific
# to the machine and the TensorRT version, so none is in the image). TensorRT 10.3 runtime, builder and Python
# bindings, as JetPack 6.2.1 ships them (L4T r36.4), as in microwave_grab's image; onnx and onnxslim above are
# what the build exports through.
ARG TRT_VERSION=10.3.0.30-1+cuda12.5
RUN curl -fsSL https://repo.download.nvidia.com/jetson/jetson-ota-public.asc \
        -o /etc/apt/trusted.gpg.d/jetson-ota-public.asc \
    && echo "deb https://repo.download.nvidia.com/jetson/common r36.4 main" \
        > /etc/apt/sources.list.d/nvidia-l4t-common.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        "libnvinfer10=${TRT_VERSION}" "libnvinfer-plugin10=${TRT_VERSION}" "libnvinfer-vc-plugin10=${TRT_VERSION}" \
        "libnvonnxparsers10=${TRT_VERSION}" "python3-libnvinfer=${TRT_VERSION}" \
    && rm -rf /var/lib/apt/lists/*
# Never pip-install or download at run time: what the image has is what runs.
ENV YOLO_AUTOINSTALL=false YOLO_OFFLINE=true YOLO_CONFIG_DIR=/tmp/ultralytics

# GPD from its build stage (above), and the runtime libraries it links: PCL's, VTK's and Qt's (PCL's visualisation
# is linked though never opened), and OpenCV's (the same 4.5.4 rosdep installs for cv_bridge below).
COPY --from=gpd /opt/gpd /opt/gpd
# hadolint ignore=DL3008
RUN apt-get update \
    && xargs -a /opt/gpd/runtime-packages.txt apt-get install -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* \
    && { /opt/gpd/build/detect_grasps || true; } 2>&1 | grep -q "Usage: detect_grasps"

# ramms_ui_tools (rammp-org/ramms-demo-ui-tools, pinned, as the microwave's line-up guide): the RammpUI-styled frames
# of the table line-up guide (ui_line_up, shared/table_line_up). Its dependencies come from elsewhere: numpy (the
# base), OpenCV and Pillow (already here for the detector), so none are installed with it (pip's
# opencv-python-headless would shadow the system cv2)
RUN pip install --no-cache-dir --no-deps \
    https://github.com/rammp-org/ramms-demo-ui-tools/archive/1f9e6b3b3e69b0be7b936cece005276cb75cd675.tar.gz
# glibc's malloc keeps a frame's memory instead of faulting it in again every frame (ramms_ui_tools docs/performance.md)
ENV MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=268435456 MALLOC_TOP_PAD_=67108864

# rammp_curobo_interfaces (the cuRobo planner's messages) is not in the base:
# build it from the RAMMP-CuRobo v2.1.0 release (self.arm.set_obstacles needs its
# UpdateScene) alongside the packages below.
ADD https://github.com/rammp-org/RAMMP-CuRobo/archive/refs/tags/v2.1.0.tar.gz /tmp/curobo.tar.gz
RUN mkdir -p src && tar -xzf /tmp/curobo.tar.gz -C src --strip-components=1 --wildcards '*/rammp_curobo_interfaces' && rm /tmp/curobo.tar.gz

COPY capability_engine/ src/capability_engine/
# capability_ui: the UI action's panels (RunUI: Stop on every panel, bounded waits), shared with the other capabilities
COPY shared/capability_ui/package.xml src/capability_ui/package.xml
COPY shared/capability_ui/ src/capability_ui/
# table_line_up: the chair's line-up with the table before the grab (ui_line_up), shared with place_container.
COPY shared/table_line_up/ src/table_line_up/
COPY capabilities/grab_container/ src/grab_container/

# /module_ws is an overlay on the base's /ros2_ws (the RAMMP interfaces); the
# base's entrypoint sources its install/ automatically. The base ships rosdep's
# sources but not its cache, hence the update (as button_press does).
RUN . /opt/ros/humble/setup.sh \
    && . /ros2_ws/install/setup.sh \
    && rosdep update --rosdistro humble \
    && apt-get update \
    && rosdep install --from-paths src --ignore-src -y \
    && rm -rf /var/lib/apt/lists/* \
    && colcon build \
    && rm -rf build log

# `ros2 launch` on Humble has no SIGTERM handler. As PID 1 it ignores the
# SIGTERM `docker stop` (and `sheppy woof`) sends and is SIGKILLed after the
# grace period, leaving the node no chance to stop cleanly. On SIGINT it shuts
# its nodes down properly, so make that the stop signal.
STOPSIGNAL SIGINT
CMD ["ros2", "launch", "grab_container", "grab_container.launch.py"]
