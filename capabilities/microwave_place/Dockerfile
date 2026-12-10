# syntax=docker/dockerfile:1

# Built from the repo root (`make build CAP=microwave_place`). The image colcon-builds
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
FROM ghcr.io/rammp-org/rammp-base:2.4.0-jp6

WORKDIR /module_ws

# self.arm plans and checks poses on a PyBullet model of the arm. PyPI ships no
# arm64 wheel, so this compiles from source (the base has gcc, g++ and Python.h).
# 3.2.7 is the version the SheppyArm goldens were recorded with. numpy is in the
# base; scipy and the camera packages come from rosdep (package.xml). Its own
# layer, before the COPYs, so editing code never recompiles it.
# ramms_ui_tools (rammp-org/ramms-demo-ui-tools, pinned, as the microwave's line-up guide), in the same layer: the
# RammpUI-styled frames of the line-up guide (ui_line_up, line_up.py). Its dependencies: numpy (the base), OpenCV and
# Pillow (this image's), so none are installed with it (pip's opencv-python-headless would shadow the system cv2)
RUN pip install --no-cache-dir pybullet==3.2.7 \
    && pip install --no-cache-dir --no-deps \
    https://github.com/rammp-org/ramms-demo-ui-tools/archive/cb1b46f27f037bdc747d345b491b6af2045950fc.tar.gz
# glibc's malloc keeps a frame's memory instead of faulting it in again every frame (ramms_ui_tools docs/performance.md)
ENV MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=268435456 MALLOC_TOP_PAD_=67108864

# rammp_curobo_interfaces (the cuRobo planner's messages) is not in the base:
# build it from the RAMMP-CuRobo v2.1.0 release (self.arm.set_obstacles needs its
# UpdateScene) alongside the packages below.
ADD https://github.com/rammp-org/RAMMP-CuRobo/archive/refs/tags/v2.1.0.tar.gz /tmp/curobo.tar.gz
RUN mkdir -p src && tar -xzf /tmp/curobo.tar.gz -C src --strip-components=1 --wildcards '*/rammp_curobo_interfaces' && rm /tmp/curobo.tar.gz

COPY capability_engine/ src/capability_engine/
COPY shared/microwave_common/ src/microwave_common/
# capability_ui: the UI actions' panels (RunUI: Stop on every panel, bounded waits), shared with the other capabilities
COPY shared/capability_ui/package.xml src/capability_ui/package.xml
COPY shared/capability_ui/ src/capability_ui/
COPY shared/door_common/ src/door_common/
COPY capabilities/microwave/ src/microwave/
COPY capabilities/microwave_place/ src/microwave_place/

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
CMD ["ros2", "launch", "microwave_place", "microwave_place.launch.py"]
