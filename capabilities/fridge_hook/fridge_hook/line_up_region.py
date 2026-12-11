"""Where the line-up counts the chair as lined up (line_up.py, node param `line_up_region`): wherever the hook open
plans, around the reference placement, not only within a fixed tolerance of it.

The guide still steers to the reference (line_up.REF: where the 2026-12-09 20:08 open stood), with the same words and
pictures. Lined up is ramms_ui_tools' placement region instead of a box round that spot (ParkModel(region=...), as its
example 13): the chair is lined up once the fridge's handle, seen from where it stands, is a placement the open's hook
plan library hooked (offline cuRobo, gen_1_5's config: the packaged hook_library.jsonl, read whatever the open's own
settings), MARGIN inside the edge of those placements, within WINDOW. The open's own planning still decides; this is
a guide.

A fixed box (`line_up_along_m` 5 cm, `line_up_across_m` 8 cm, `line_up_yaw_deg` 6 deg) round the reference asked for
more than the open needs in some directions and less in others. On the library (bar 0.328 m above arm_mount), around
the reference: the chair can stand 8 cm further back but only 3.5 cm closer, 6.7 cm to its right and 11 cm to its
left; the box turned down a chair 6 cm back and accepted one 5 cm closer, where the hook pull doesn't plan (7% of the
box). This region accepts 1.8 times the box's poses, all where the library hooked.

Placements are the library's: the detected handle (x, y m) in arm_mount and the door's inward heading (deg,
plan_library.door_yaw_deg, the same as ramms_ui_tools.placement.placement_from_front)."""

from __future__ import annotations

import collections
import math

import numpy as np
from ramms_ui_tools.parking import Pose2D
from ramms_ui_tools.placement import (
    ROBOT,
    SIM,
    Axis,
    ChairMount,
    Margin,
    PlacementData,
    PlacementRegion,
    TaskInfo,
    placement_from_front,
)

TASK = "fridge_open"
# The hook opens that opened the door on gen_1_5 (12-09 and 12-10 UTC, data/ run folders, the open's "placement:"
# line): the detected handle (x, y m) in arm_mount, the door's inward heading (deg), the bar's middle above arm_mount
# (m). They count for the library slice within ROBOT_Z_M of their bar: a cell one of them stood in is lined up
ROBOT_OPENS = (
    (0.817, -0.168, -1.7, 0.336),  # 20261209_200800 (line_up.REF)
    (0.821, -0.149, 1.2, 0.329),  # 20261210_004913
    (0.845, -0.183, -1.8, 0.33),  # 20261210_014923 (bar height not logged: 0.33)
    (0.846, -0.165, 1.0, 0.351),  # 20261210_044213
    (0.855, -0.200, -1.6, 0.35),  # 20261210_050637
    (0.816, -0.149, -0.1, 0.33),  # 20261210_101434
    (0.798, -0.170, -4.6, 0.297),  # 20261210_125040
)
ROBOT_Z_M = 0.02
# Library cells kept (their middles: x, y m, yaw deg): around the robot's opens (x 0.80-0.88, y -0.20 to -0.15, the
# door -4.6 to +1.2 deg), short of the library's far edge (the handle 0.93-1.00 m out) and of its +-12 deg doors,
# where no open on the robot has stood (in the twin, a chair driven in from 1.3 m was lined up with the door at 11.6
# deg with them). Outside it a library cell counts as not hooked
WINDOW = ((0.74, 0.92), (-0.30, -0.04), (-8.0, 8.0))
# lined up this far inside the region: a look's noise and what is left of odometry's drift (two looks agree within
# ~1 cm; the look once still re-takes the face). ramms_ui_tools' default, as the microwave's
MARGIN = Margin(0.015, 0.015, 1.5)


class AimedRegion(PlacementRegion):
    """A PlacementRegion whose goal while outside (`robust`: RegionSpot steers there with aim "box", and draws its box
    there) is always `aim`: one spot to drive to, the one the ghost draws, wherever the region's middle is."""

    aim = None

    @property
    def robust(self):
        return super().robust if self.aim is None else tuple(float(v) for v in self.aim)


def slices(entries) -> dict:
    """The library's handles by bar height (m above arm_mount, rounded to mm)."""
    by_z = collections.defaultdict(list)
    for e in entries:
        by_z[round(float(e["h"][2]), 3)].append(e)
    return dict(by_z)


def data_for(by_z: dict, bar_z: float) -> tuple[PlacementData, float]:
    """The slice at the bar height nearest `bar_z` as placement data (each handle its grid cell: hooked or not; outside
    WINDOW not), with ROBOT_OPENS within ROBOT_Z_M of it; and the slice's height."""
    if not by_z:
        raise ValueError("the hook plan library has no handles")
    z = min(by_z, key=lambda v: abs(v - bar_z))
    rows = np.array([[e["h"][0], e["h"][1], e["yaw"], 1, int(bool(e.get("ok")))] for e in by_z[z]], float)
    axes = [Axis.fit(rows[:, k]) for k in range(3)]
    inside = np.all([(rows[:, k] >= lo) & (rows[:, k] <= hi) for k, (lo, hi) in enumerate(WINDOW)], axis=0)
    rows[~inside, 4] = 0
    samples = {(TASK, SIM): rows}
    robot = [r for r in ROBOT_OPENS if abs(r[3] - z) <= ROBOT_Z_M]
    if robot:
        samples[(TASK, ROBOT)] = np.array([[x, y, yaw, 1, 1] for x, y, yaw, _ in robot], float)
    info = {TASK: TaskInfo(label="open the door", note=f"the hook plan library, bar {z:.3f} m above arm_mount")}
    return PlacementData("fridge", 0.0, *axes, info, samples, {"bar_z_m": z}), z


def region_for(by_z: dict, bar_z: float, T_base_arm, footprint, aim=None) -> tuple[AimedRegion, float]:
    """Where the open hooks for a bar `bar_z` above arm_mount, arm_mount at `T_base_arm` (4x4: base_link <- arm_mount)
    on a chair with `footprint`, steering to placement `aim` (x, y, yaw deg; None: the most robust cell); and the
    library slice's height."""
    data, z = data_for(by_z, bar_z)
    T = np.asarray(T_base_arm, float)
    mount = Pose2D(float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0]))
    region = AimedRegion(data, (TASK,), margin=MARGIN, chair=ChairMount(mount, footprint))
    if region.empty:
        raise ValueError(f"the hook plan library hooked no handle at bar {z:.3f} m")
    region.aim = None if aim is None else tuple(float(v) for v in aim)
    return region, z


def anchor_of(front, T_base_arm, width) -> Pose2D:
    """The region's reference (the handle, x the door's inward heading) in the frame of the front's Face
    (line_up.Front.face): the same for every look at one fridge."""
    face = front.face(np.asarray(T_base_arm), width)
    fb = front.moved(np.asarray(T_base_arm))
    x, y, yaw = placement_from_front(fb.handle, fb.normal)
    return face.frame.inverse() * Pose2D(x, y, math.radians(yaw))


def placement_of(front) -> tuple[float, float, float]:
    """A look's placement (x, y, yaw deg) in the library's frame (arm_mount)."""
    return placement_from_front(front.handle, front.normal)
