# syntax=docker/dockerfile:1

# Built from the repo root (`make build CAP=fridge_hook`). The image colcon-builds
# the same packages you build natively in ~/ros2_ws — capability_engine,
# door_common and this capability — and runs the same launch file.
#
# 2.4.0-jp6 carries rammp-interfaces-ros2 v2.3.0, all seven packages (arm, base,
# common, orchestrator, perception, peripheral, ui_bridge), with the ExecuteAction
# token and SetEngineOverlayVisible capability_engine uses. Its arm messages are the
# arm driver's (since 73e7ed1716bf, the nightly driver's, only SetContactThresholds
# and CONTACT_STOP were added), so self.arm speaks them exactly.
# rammp_curobo_interfaces it does not carry.
# rammp-base, not rammp-cuda: nothing here uses the GPU (the depth detector runs on
# the CPU, SAM 3 and cuRobo in their own images). arm64 only.
FROM ghcr.io/rammp-org/rammp-base:2.4.0-jp6

WORKDIR /module_ws

# self.arm plans and checks poses on a PyBullet model of the arm. PyPI ships no
# arm64 wheel, so this compiles from source (the base has gcc, g++ and Python.h).
# 3.2.7 is the version the SheppyArm goldens were recorded with. numpy is in the
# base; scipy comes from rosdep (capability_engine's package.xml). Its own layer,
# before the COPYs, so editing code never recompiles it.
RUN pip install --no-cache-dir pybullet==3.2.7

# The handle detector (shared_perception.HandleDetector): open3d for the door-plane fit and
# DBSCAN, the version the microwave's runs with. The base's numpy is held where it is.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN pip freeze | grep -iE '^numpy==' > /tmp/keep.txt \
    && pip install --no-cache-dir -c /tmp/keep.txt open3d==0.20.0 \
    && rm /tmp/keep.txt

# ramms_ui_tools (rammp-org/ramms-demo-ui-tools, pinned, as the microwave's line-up guide): the RammpUI-styled frames
# of the line-up guides (ui_line_up, line_up.py; ui_close_line_up, close_line_up.py's floor box, new in 1f9e6b3). Its
# dependencies are already here: numpy (the base), OpenCV and Pillow (this image's own), so none are installed with it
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
COPY capabilities/fridge_hook/package.xml src/fridge_hook/package.xml
RUN . /opt/ros/humble/setup.sh \
    && . /ros2_ws/install/setup.sh \
    && rosdep update --rosdistro humble \
    && apt-get update \
    && rosdep install --from-paths src --ignore-src -y \
    && rm -rf /var/lib/apt/lists/*

COPY capability_engine/ src/capability_engine/
COPY shared/door_common/ src/door_common/
COPY shared/capability_ui/ src/capability_ui/
COPY capabilities/fridge_hook/ src/fridge_hook/
RUN . /opt/ros/humble/setup.sh \
    && . /ros2_ws/install/setup.sh \
    && colcon build \
    && rm -rf build log

# The planning's local IK solves thousands of tiny (6x6) systems: multi-threaded OpenBLAS made each
# one ~1000x slower on a busy Jetson (fridge/__init__.py sets the same). One thread each.
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# `ros2 launch` on Humble has no SIGTERM handler. As PID 1 it ignores the
# SIGTERM `docker stop` (and `sheppy woof`) sends and is SIGKILLed after the
# grace period, leaving the node no chance to stop cleanly. On SIGINT it shuts
# its nodes down properly, so make that the stop signal.
STOPSIGNAL SIGINT
COPY --chmod=0755 capabilities/fridge_hook/entrypoint.sh /fridge_hook_entrypoint.sh
ENTRYPOINT ["/fridge_hook_entrypoint.sh"]
CMD ["ros2", "launch", "fridge_hook", "fridge_hook.launch.py"]
