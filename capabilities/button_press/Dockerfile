# syntax=docker/dockerfile:1

# Built from the repo root (`make build CAP=button_press`). The image colcon-builds
# capability_engine and this capability, and runs the same launch file.
#
# 2.4.0-jp6 carries rammp-interfaces-ros2 v2.3.0, all seven packages (arm, base,
# common, orchestrator, perception, peripheral, ui_bridge), with the ExecuteAction
# token and SetEngineOverlayVisible capability_engine uses. Its arm messages are the
# arm driver's (since 73e7ed1716bf, the nightly driver's, only SetContactThresholds
# and CONTACT_STOP were added), so self.arm speaks them exactly.
# rammp_curobo_interfaces it does not carry.
# rammp-cuda, not rammp-base: the button model (button_model.py) runs on the GPU.
# arm64 only.
FROM ghcr.io/rammp-org/rammp-cuda:2.4.0-jp6

WORKDIR /module_ws

# The press gates every leg in PyBullet (kinematics.py), and so does self.arm's
# sim. PyPI ships no arm64 wheel, so this compiles from source (the base has gcc,
# g++ and Python.h). Its own layer, before the COPYs, so editing code never
# recompiles it.
RUN pip install --no-cache-dir pybullet==3.2.7

# The button model uses the Jetson CUDA torch. Keep the base's torch, torchvision
# and numpy at their installed versions, as in grab_container and microwave_grab
# (these layers are microwave_grab's, line for line: a machine that built one
# reuses them for the other).
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN pip freeze | grep -iE '^(torch|torchvision|numpy)==' > /tmp/keep.txt \
    && pip install --no-cache-dir -c /tmp/keep.txt ultralytics==8.4.174 onnx==1.23.2 onnxslim==0.1.98 \
    && rm /tmp/keep.txt

# The button model runs a TensorRT engine when one was built on the robot
# (button_model.py: engines are specific to the machine and the TensorRT version,
# so none is in the image). TensorRT 10.3 runtime, builder and Python bindings, as
# JetPack 6.2.1 ships them (L4T r36.4); onnx and onnxslim above are what the build
# exports through.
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
# One OpenBLAS thread: the scene look's many small solves ran twice as slow threaded (button_press/__init__.py).
ENV OPENBLAS_NUM_THREADS=1

# ramms_ui_tools (rammp-org/ramms-demo-ui-tools, pinned; the same pin and line as microwave's line-up guide, #173):
# the RammpUI-styled frames of the button choice on the screen (dome_screen.py). Its own dependencies are already
# here: numpy (the base), OpenCV and Pillow (Ultralytics'), so none are installed with it.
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
# The UI panels (Stop, questions, notices) the UI actions show: shared with the other capabilities.
COPY shared/capability_ui/ src/capability_ui/
COPY capabilities/button_press/ src/button_press/

# /module_ws is an overlay on the base's /ros2_ws (the RAMMP interfaces); the
# base's entrypoint sources its install/ automatically. The base ships
# rosdep's sources but no cache, so rosdep update first.
RUN . /opt/ros/humble/setup.sh \
    && . /ros2_ws/install/setup.sh \
    && apt-get update \
    && rosdep update --rosdistro humble \
    && rosdep install --from-paths src --ignore-src -y \
    && rm -rf /var/lib/apt/lists/* \
    && colcon build \
    && rm -rf build log

# `ros2 launch` on Humble has no SIGTERM handler. As PID 1 it ignores the
# SIGTERM `docker stop` (and `sheppy woof`) sends and is SIGKILLed after the
# grace period, leaving the node no chance to stop cleanly. On SIGINT it shuts
# its nodes down properly, so make that the stop signal.
STOPSIGNAL SIGINT
CMD ["ros2", "launch", "button_press", "button_press.launch.py"]
