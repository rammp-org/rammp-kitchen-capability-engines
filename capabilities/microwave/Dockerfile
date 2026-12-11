# syntax=docker/dockerfile:1

# Built from the repo root (`make build CAP=microwave`). The image colcon-builds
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
# rammp-cuda (CUDA 12.6, the Jetson builds of torch 2.10.0 / torchvision 0.25.0): chosen for the YOLO handle
# detector, which is gone (11-09); nothing here needs the GPU now, so rammp-base would do.
FROM ghcr.io/rammp-org/rammp-cuda:2.4.0-jp6

WORKDIR /module_ws

# self.arm plans and checks poses on a PyBullet model of the arm. PyPI ships no
# arm64 wheel, so this compiles from source (the base has gcc, g++ and Python.h).
# 3.2.7 is the version the SheppyArm goldens were recorded with. numpy is in the
# base; scipy comes from rosdep (capability_engine's package.xml). Its own layer,
# before the COPYs, so editing code never recompiles it.
RUN pip install --no-cache-dir pybullet==3.2.7

# The handle detector (perception.HandleDetector): open3d for the door-plane fit and DBSCAN, the
# version it runs with on the Jetson (2026-10-28). The base's numpy is held where it is (a
# constraints file of its installed version), so open3d can't swap it.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN pip freeze | grep -iE '^numpy==' > /tmp/keep.txt \
    && pip install --no-cache-dir -c /tmp/keep.txt open3d==0.20.0 \
    && rm /tmp/keep.txt

# The learned handle detector (handle_model.py) on the Jetson CUDA torch of the base. Keep the base's torch,
# torchvision and numpy at their installed versions, as in microwave_grab and grab_container.
RUN pip freeze | grep -iE '^(torch|torchvision|numpy)==' > /tmp/keep.txt \
    && pip install --no-cache-dir -c /tmp/keep.txt ultralytics==8.4.174 onnx==1.23.2 onnxslim==0.1.98 \
    && rm /tmp/keep.txt

# It runs a TensorRT engine when one was built on the robot (handle_model.py: engines are specific to the machine
# and the TensorRT version, so none is in the image). TensorRT 10.3 runtime, builder and Python bindings, as
# JetPack 6.2.1 ships them (L4T r36.4), as in microwave_grab's image and rammp-perception's yoloe image; onnx and
# onnxslim above are what the build exports through.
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

# ramms_ui_tools (rammp-org/ramms-demo-ui-tools, pinned): the RammpUI-styled frames of the line-up guide (ui_line_up,
# line_up.py, floor_box.py) and the open's planning view (ui_planning_view, door_common.ui_view). Its own dependencies
# are already here: numpy (the base), OpenCV (python3-opencv) and Pillow (Ultralytics'), so none are installed with it
# (pip's opencv-python-headless would shadow the system cv2)
RUN pip install --no-cache-dir --no-deps \
    https://github.com/rammp-org/ramms-demo-ui-tools/archive/1f9e6b3b3e69b0be7b936cece005276cb75cd675.tar.gz
# glibc's malloc keeps a frame's memory instead of faulting it in again every frame (ramms_ui_tools docs/performance.md)
ENV MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=268435456 MALLOC_TOP_PAD_=67108864

# rammp_curobo_interfaces (the cuRobo planner's messages) is not in the base:
# build it from the RAMMP-CuRobo v2.2.0 release (self.arm.set_obstacles needs its
# UpdateScene) alongside the packages below.
ADD https://github.com/rammp-org/RAMMP-CuRobo/archive/refs/tags/v2.2.0.tar.gz /tmp/curobo.tar.gz
RUN mkdir -p src && tar -xzf /tmp/curobo.tar.gz -C src --strip-components=1 --wildcards '*/rammp_curobo_interfaces' && rm /tmp/curobo.tar.gz

# Dependencies first, from the package.xml files only, so a code-only change reuses this layer and
# rebuilds in seconds (no apt). /module_ws is an overlay on the base's /ros2_ws (the RAMMP
# interfaces); the base's entrypoint sources its install/ automatically. The base ships rosdep's
# sources but not its cache, hence the update (as button_press does).
COPY capability_engine/package.xml src/capability_engine/package.xml
COPY shared/door_common/package.xml src/door_common/package.xml
COPY shared/capability_ui/package.xml src/capability_ui/package.xml
COPY capabilities/microwave/package.xml src/microwave/package.xml
RUN . /opt/ros/humble/setup.sh \
    && . /ros2_ws/install/setup.sh \
    && rosdep update --rosdistro humble \
    && apt-get update \
    && rosdep install --from-paths src --ignore-src -y \
    && rm -rf /var/lib/apt/lists/*

COPY capability_engine/ src/capability_engine/
COPY shared/door_common/ src/door_common/
COPY shared/capability_ui/ src/capability_ui/
COPY capabilities/microwave/ src/microwave/
RUN . /opt/ros/humble/setup.sh \
    && . /ros2_ws/install/setup.sh \
    && colcon build \
    && rm -rf build log

# The planning's local IK (measured on the close's search) solves many tiny (6x6) systems: multi-threaded
# OpenBLAS made each inverse ~3 ms on a busy Jetson, doubling the close's search (microwave/__init__.py
# sets the same). One thread. OMP_NUM_THREADS is left alone: open3d's detection work uses it.
ENV OPENBLAS_NUM_THREADS=1

# `ros2 launch` on Humble has no SIGTERM handler. As PID 1 it ignores the
# SIGTERM `docker stop` (and `sheppy woof`) sends and is SIGKILLed after the
# grace period, leaving the node no chance to stop cleanly. On SIGINT it shuts
# its nodes down properly, so make that the stop signal.
STOPSIGNAL SIGINT
CMD ["ros2", "launch", "microwave", "microwave.launch.py"]
