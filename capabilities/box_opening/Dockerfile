# syntax=docker/dockerfile:1

# Built from the repo root (`make build CAP=box_opening`). The image colcon-builds
# the same packages you build natively in ~/ros2_ws, capability_engine and this
# capability, and runs the same node.
#
# 2.4.0-jp6 carries rammp-interfaces-ros2 v2.3.0, all seven packages (arm, base,
# common, orchestrator, perception, peripheral, ui_bridge), with the ExecuteAction
# token and SetEngineOverlayVisible capability_engine uses. Its arm messages are the
# arm driver's (since 73e7ed1716bf, the nightly driver's, only SetContactThresholds
# and CONTACT_STOP were added), so self.arm speaks them exactly.
# rammp_curobo_interfaces it does not carry.
# The GPU runs one model, the look's lid net (perception/lid_net); the box itself comes
# from the scene segmenter. arm64 only.
FROM ghcr.io/rammp-org/rammp-cuda:2.4.0-jp6

WORKDIR /module_ws

# capability_engine's sim (self.arm) imports PyBullet. PyPI ships no arm64 wheel, so
# this compiles from source; the version and the layer are grab_container's, so a
# machine that built either image builds this one without compiling it again.
RUN pip install --no-cache-dir pybullet==3.2.7

# rammp_curobo_interfaces (the cuRobo planner's messages) is not in the base:
# build it from the RAMMP-CuRobo v2.2.0 release (the table box and
# self.arm.set_obstacles need its UpdateScene) alongside the packages below.
ADD https://github.com/rammp-org/RAMMP-CuRobo/archive/refs/tags/v2.2.0.tar.gz /tmp/curobo.tar.gz
RUN mkdir -p src && tar -xzf /tmp/curobo.tar.gz -C src --strip-components=1 --wildcards '*/rammp_curobo_interfaces' && rm /tmp/curobo.tar.gz

# The look's lid (perception/lid_net): grab_container's segmentation net and the ultralytics it runs with, pinned
# as there; the base's torch, torchvision and numpy held where they are (a constraints file of their installed
# versions), so ultralytics can't swap the Jetson CUDA torch for a PyPI one. The net needs the GPU (the node's
# runtime: nvidia); without it the run uses the geometry finder. The PyPI OpenCV ultralytics brings (4.11) is taken
# out again: the button's circle finder (perception/button_aim) is tuned on the system's 4.5.4 (rosdep's, below),
# which the net runs on.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN pip freeze | grep -iE '^(torch|torchvision|numpy)==' > /tmp/keep.txt \
    && pip install --no-cache-dir -c /tmp/keep.txt ultralytics==8.4.174 onnx==1.23.2 onnxslim==0.1.98 \
    && pip uninstall -y opencv-python \
    && rm /tmp/keep.txt

# The lid net runs a TensorRT engine when one was built on the robot (perception/lid_net: engines are specific to
# the machine and the TensorRT version, so none is in the image). TensorRT 10.3 runtime, builder and Python
# bindings, as JetPack 6.2.1 ships them (L4T r36.4), as in grab_container's image; onnx and onnxslim above are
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
COPY capabilities/grab_container/models/food_container_brim_seg.pt /module_ws/models/food_container_brim_seg.pt

COPY capability_engine/ src/capability_engine/
# capability_ui: the run's final notices (RunUI: Done, failed, Stopped; bounded waits) and the UI's line wrap,
# shared with the other capabilities
COPY shared/capability_ui/ src/capability_ui/
# table_line_up: the chair's line-up with the table on the UI (ui_line_up_table), the shared guide, and
# ramms_ui_tools for its frames, pinned as grab_container's (the floor box's lineup module); its dependencies are
# here already (numpy, OpenCV, Pillow from ultralytics), so none are installed with it (pip's OpenCV would shadow
# the system cv2)
COPY shared/table_line_up/ src/table_line_up/
RUN pip install --no-cache-dir --no-deps \
    https://github.com/rammp-org/ramms-demo-ui-tools/archive/1f9e6b3b3e69b0be7b936cece005276cb75cd675.tar.gz
# glibc's malloc keeps a frame's memory instead of faulting it in again every frame (ramms_ui_tools docs/performance.md)
ENV MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=268435456 MALLOC_TOP_PAD_=67108864
COPY capabilities/box_opening/ src/box_opening/

# /module_ws is an overlay on the base's /ros2_ws (the RAMMP interfaces); the
# base's entrypoint sources its install/ automatically. The base ships rosdep's
# sources but not its cache, hence the update.
RUN . /opt/ros/humble/setup.sh \
    && . /ros2_ws/install/setup.sh \
    && rosdep update --rosdistro humble \
    && apt-get update \
    && rosdep install --from-paths src --ignore-src -y \
    && rm -rf /var/lib/apt/lists/* \
    && colcon build \
    && rm -rf build log

# The goal the base class reads is the goal this image holds: a build whose execute_action goal
# has no token field is one whose every goal fails, and no test of the package shows it (they run
# on docker/test.Dockerfile's image).
RUN . /opt/ros/humble/setup.sh && . /ros2_ws/install/setup.sh && . /module_ws/install/setup.sh \
    && python3 -c "from rammp_orchestrator_interfaces.action import ExecuteAction; g = ExecuteAction.Goal(); assert hasattr(g, 'token') and len(g.token) == 16, g.get_fields_and_field_types()"

# The system's OpenCV, not ultralytics' (above)
RUN python3 -c "import cv2; assert cv2.__version__ == '4.5.4', cv2.__version__"

# The run's point-cloud work is numpy on one core at a time; one BLAS thread
# keeps it from spreading over the Jetson's cores, the arm driver's included.
ENV OPENBLAS_NUM_THREADS=1

# `ros2 launch` on Humble has no SIGTERM handler. As PID 1 it ignores the
# SIGTERM `docker stop` (and `sheppy woof`) sends and is SIGKILLed after the
# grace period, leaving the node no chance to stop cleanly. On SIGINT it shuts
# its nodes down properly, so make that the stop signal. The node alone (the real
# fragment's command) stops on either.
STOPSIGNAL SIGINT
CMD ["ros2", "launch", "box_opening", "box_opening.launch.py"]
