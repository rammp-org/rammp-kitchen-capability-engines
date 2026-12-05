# syntax=docker/dockerfile:1

# Built from the repo root (`make build CAP=example`). The image colcon-builds
# the same packages you build natively in ~/ros2_ws — capability_engine and
# this capability — and runs the same launch file.
#
# Pin an explicit base tag (a release or a dated nightly), never :humble or
# :latest — the tag records which rammp-interfaces-ros2 version this image
# speaks. Use rammp-cuda only if the node needs the GPU, and then drop
# torch/torchvision from your requirements (the base ships the Jetson wheels).
# arm64 only.
#
# 2.2.0-jp6 carries rammp-interfaces-ros2 v2.1.0, all seven packages (arm, base,
# common, orchestrator, perception, peripheral, ui_bridge), with the ExecuteAction
# token and SetEngineOverlayVisible capability_engine uses (the UI panels and the
# wrist overlay need ui_bridge). Its arm messages are the arm driver's, so self.arm
# speaks them exactly. rammp_curobo_interfaces it does not carry. Same base as
# microwave_place, whose take-out this image runs.
FROM ghcr.io/rammp-org/rammp-base:2.2.0-jp6

WORKDIR /module_ws

# self.arm plans and checks poses on a PyBullet model of the arm. PyPI ships no
# arm64 wheel, so this compiles from source (the base has gcc, g++ and Python.h).
# 3.2.7 is the version the SheppyArm goldens were recorded with. numpy is in the
# base; scipy comes from rosdep (capability_engine's package.xml). Its own layer,
# before the COPYs, so editing code never recompiles it.
RUN pip install --no-cache-dir pybullet==3.2.7

# rammp_curobo_interfaces (the cuRobo planner's messages) is not in the base:
# build it from a pinned RAMMP-CuRobo commit (v2.0.1, as microwave_place: self.arm.blend
# needs its Blend action) alongside the packages below.
ADD https://github.com/rammp-org/RAMMP-CuRobo/archive/10ad896883158247039a8bd850bcabcab016a50d.tar.gz /tmp/curobo.tar.gz
RUN mkdir -p src && tar -xzf /tmp/curobo.tar.gz -C src --strip-components=1 --wildcards '*/rammp_curobo_interfaces' && rm /tmp/curobo.tar.gz

COPY capability_engine/ src/capability_engine/
# capability_ui: the UI action's panels (RunUI: Stop on every panel, bounded waits), shared with the
# other capabilities; microwave_place depends on it too
COPY shared/capability_ui/ src/capability_ui/
COPY shared/door_common/ src/door_common/
# tap-to-pick imports microwave_place's take-out (an exec_depend): built here too, its deps by rosdep.
# microwave_place itself exec_depends on microwave (and both exec_depend on door_common), so rosdep
# can resolve them locally instead of looking for system packages named "microwave"/"door_common".
COPY capabilities/microwave/ src/microwave/
COPY capabilities/microwave_place/ src/microwave_place/
COPY capabilities/fridge_peering_mode/ src/fridge_peering_mode/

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
CMD ["ros2", "launch", "fridge_peering_mode", "fridge_peering_mode.launch.py"]
