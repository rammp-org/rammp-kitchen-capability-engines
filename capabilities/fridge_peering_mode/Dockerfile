# syntax=docker/dockerfile:1

# Built from the repo root (`make build CAP=fridge_peering_mode`). The image colcon-builds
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
# token and SetEngineOverlayVisible capability_engine uses (the UI panels and the
# wrist overlay need ui_bridge). Its arm messages are the arm driver's, so self.arm
# speaks them exactly. rammp_curobo_interfaces it does not carry. Same base as
# microwave_place, whose take-out this image runs.
# rammp-cuda, not rammp-base: local YOLO brim segmentation (strategies/container.py, LocalBrim)
# runs on the Jetson's GPU (the image ships CUDA 12.6 and the Jetson builds of torch 2.10.0 /
# torchvision 0.25.0).
FROM ghcr.io/rammp-org/rammp-cuda:2.4.0-jp6

WORKDIR /module_ws

# self.arm plans and checks poses on a PyBullet model of the arm. PyPI ships no
# arm64 wheel, so this compiles from source (the base has gcc, g++ and Python.h).
# 3.2.7 is the version the SheppyArm goldens were recorded with. numpy is in the
# base; scipy comes from rosdep (capability_engine's package.xml). Its own layer,
# before the COPYs, so editing code never recompiles it.
RUN pip install --no-cache-dir pybullet==3.2.7

# Local YOLO brim segmentation (strategies/container.py, LocalBrim): ultralytics pinned to the
# same version as grab_container/microwave_grab; hold the base's Jetson CUDA torch/torchvision/numpy.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN pip freeze | grep -iE '^(torch|torchvision|numpy)==' > /tmp/keep.txt \
    && pip install --no-cache-dir -c /tmp/keep.txt ultralytics==8.4.174 \
    && rm /tmp/keep.txt
ENV YOLO_AUTOINSTALL=false YOLO_OFFLINE=true YOLO_CONFIG_DIR=/tmp/ultralytics

# rammp_curobo_interfaces (the cuRobo planner's messages) is not in the base:
# build it from the RAMMP-CuRobo v2.2.0 release (self.arm.set_obstacles needs its
# UpdateScene) alongside the packages below.
ADD https://github.com/rammp-org/RAMMP-CuRobo/archive/refs/tags/v2.2.0.tar.gz /tmp/curobo.tar.gz
RUN mkdir -p src && tar -xzf /tmp/curobo.tar.gz -C src --strip-components=1 --wildcards '*/rammp_curobo_interfaces' && rm /tmp/curobo.tar.gz

COPY capability_engine/ src/capability_engine/
COPY shared/capability_ui/ src/capability_ui/
# The feed's drawing (annotate.py, shelf_io.py): the demo's UI toolkit, vendored (shared/ramms_ui_tools/SOURCE)
COPY shared/ramms_ui_tools/ src/ramms_ui_tools/
# Grab runs grab_container's grab_can/detect_ring and microwave_grab's take-out/brim_engine as
# libraries (shelf_grab.py, strategies/container.py): their packages (including the trained
# food_container_brim_seg.pt YOLO weights) are built here too.
# grab_container's own dependency since #237: table_line_up, the table line-up guide (rosdep can't resolve it,
# it is a package of this repo).
COPY shared/table_line_up/ src/table_line_up/
COPY capabilities/grab_container/ src/grab_container/
COPY capabilities/microwave_grab/ src/microwave_grab/
# The cup's grab runs the RAMMP drinking task's handle finder and grasp poses as a library (cup_grab.py):
# rammp_drinking at a pinned commit, and the rammp_feeding source it is built on at the commit its own
# Dockerfile pins (FEEDING_REF), as rammp-drinking's image vendors it. CPU only; no mediapipe (the face
# code is never imported).
ARG DRINKING_REF=3622376ad33c7acbdcc771398ad2e4e15c6f594d
ARG FEEDING_REF=697fd13c690ff01b0e2a12975ab03e41790e963d
ADD https://github.com/rammp-org/rammp-drinking/archive/${DRINKING_REF}.tar.gz /tmp/drinking.tar.gz
ADD https://github.com/rammp-org/rammp-feeding/archive/${FEEDING_REF}.tar.gz /tmp/feeding.tar.gz
RUN mkdir -p src/rammp_drinking src/rammp_feeding \
    && tar -xzf /tmp/drinking.tar.gz -C src/rammp_drinking --strip-components=1 \
    && tar -xzf /tmp/feeding.tar.gz -C src/rammp_feeding --strip-components=1 \
    && rm /tmp/drinking.tar.gz /tmp/feeding.tar.gz
COPY capabilities/fridge_peering_mode/ src/fridge_peering_mode/

# Pre-bundle YOLOE-26m-seg weights + precomputed text embeddings so close-up can refinement works
# offline with zero CLIP/MobileCLIP download on the robot.
ADD https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26m-seg.pt /module_ws/share/fridge_peering_mode/models/yoloe-26m-seg.pt
COPY capabilities/fridge_peering_mode/models/yoloe_can_pe.pt /module_ws/share/fridge_peering_mode/models/yoloe_can_pe.pt

# /module_ws is an overlay on the base's /ros2_ws (the RAMMP interfaces); the
# base's entrypoint sources its install/ automatically. The nightly base ships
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
# glibc keeps a frame's memory instead of page-faulting it in again every frame: the feed's render
# worker draws ~35% faster on abra (ramms_ui_tools docs/performance.md, "Allocation"). The worker sets
# it too (malloc.tune_malloc); here it covers the whole process from its start.
# One OpenBLAS thread (microwave PR #164): ~2x faster 6x6/7x7 local-IK solves on the loaded Orin.
ENV OPENBLAS_NUM_THREADS=1
ENV MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=268435456 MALLOC_TOP_PAD_=67108864

STOPSIGNAL SIGINT
CMD ["ros2", "launch", "fridge_peering_mode", "fridge_peering_mode.launch.py"]
