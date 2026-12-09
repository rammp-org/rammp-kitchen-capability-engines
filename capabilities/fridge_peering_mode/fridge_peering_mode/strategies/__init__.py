"""The grab pipeline's item strategies (docs/grab-pipeline-spec.md): every item is grabbed in the
same four steps (base_follow.ApproachViews, the pipeline); a strategy is what differs per item.

    1 instant move out   the arm goes at once from the fridge look to the item's pre-look pose
                         (pre_look) on a route cached and body-checked at scan time (routes.py)
    2 warm               while it moves, the strategy prepares in a thread (warm): models loaded,
                         wrist frames looked at as the camera approaches, the pre-grasp solved
    3 grasp              from the pre-look pose the strategy picks the item up (grasp)
    4 back off           the moment the gripper closes the stick is the user's; home by itself
                         once the chair is out (the pipeline's, not the strategy's)

A strategy module is `strategies/<name>.py` (MODULES) with `make(**deps) -> GraspStrategy`. The
deps are keyword-only and a strategy takes what it needs and ignores the rest (**_):

    world     obstacles.PlannerWorld or None: cuRobo's world for the grab's own planned moves
    base_ok   () -> None, raises when the chair is no longer ours (call it before moving)
    execute   bool (grab_execute): False plans only, nothing moves
    log       (str) -> None
    robot_description  () -> str: the arm's URDF (the driver's), for models built in warm
    engine    the running CapabilityEngine or None: action clients to other engines (the container's
              detect_brim on grab_container), made in its action's scope

Every method takes the same last argument, `env` (GrabEnv): what the pipeline knows beyond the
item, the front and cfg (the row over the item, the camera-to-tool transform, the scene's float
offset, the wrist camera, how far the chair drove in). The item and the front are as the arm sees
them now (moved by the chair's drive-in when there was one).

Contract for `grasp` (as shelf_grab.grab_selected's): it starts with the arm at the pre-look pose
(or as near it as the route got: the arm's own joints say where), raises shelf_grab.GrabRefused
when nothing moved (the pipeline backs out along the route and the user chooses again),
shelf_grab.GrabFailed when it failed after moving (the arm holds; the pipeline backs out the way
the grab went), and calls ctx.checkpoint() in every loop and search so a Stop is immediate. When
the gripper closes on the item it calls `ctx.gripper_closed()` if ctx has it (the pipeline shows
the back-off guide at once); ctx.progress(phase, pct, message) as #142's grab does ("grasp" with
"clos" in the message) is read the same way. It returns a dict with at least "executed" (bool).

`warm` runs in a thread while the arm moves (a few seconds); it must be idempotent, never move the
arm, and leave what it found on the strategy for `grasp`. It may do only part of the work (the
container's grasp point comes from a detection at the pre-look pose): grasp then does the rest,
2-10 s at most, with ctx.checkpoint() throughout. grasp must work when warm did not run or failed;
an exception in warm is logged and grasp runs anyway.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from ..shelf_grab import CAN, CUP, TAKE_OUT, GrabFailed, GrabRefused, route_of

__all__ = [
    "MODULES",
    "GrabEnv",
    "GrabFailed",
    "GrabRefused",
    "GraspStrategy",
    "NoWrist",
    "Wrist",
    "WristFrame",
    "pose",
    "strategy_for",
]

# shelf_grab's route -> the strategy module (strategies/<name>.py) that grabs it
MODULES = {CAN: "can", CUP: "cup", TAKE_OUT: "container"}


@dataclass
class WristFrame:
    """The newest wrist camera frame: colour (H x W x 3 RGB uint8) and depth (h x w, metres; 0 or
    nan where unknown), each with its intrinsics at its own size, and the colour camera's optical
    frame in the arm's frame (arm_mount, S) at the colour frame's stamp."""

    color: np.ndarray | None
    depth: np.ndarray | None
    K: np.ndarray
    K_depth: np.ndarray | None
    T_S_cam: np.ndarray
    stamp_ns: int = 0


class Wrist(Protocol):
    """The wrist camera as a strategy sees it (GrabEnv.wrist)."""

    def latest(self) -> WristFrame | None:
        """The newest frame and its pose; None when there is none yet (or its pose is unknown)."""
        ...

    def segment(self, prompts, threshold):
        """One SAM 3 Detect on `prompts` where the arm is now: (cup_grab.WristLook, '') or (None,
        why) (arm_views.Scanner.segment)."""
        ...


class NoWrist:
    """A Wrist with no camera (offline, or no scanner): no frames, no detections."""

    def latest(self):
        return None

    def segment(self, prompts, threshold):
        return None, "no wrist camera"


@dataclass
class GrabEnv:
    """What a strategy gets besides the item, the front and cfg (every method's last argument)."""

    # the next row's bottom over the item (front height, m; shelf_grab.shelf_above), None for the
    # fridge's ceiling or with model_shelves off
    above: float | None = None
    # the tool frame in the wrist camera's optical frame (arm_views' _T_cam_G): a pose seen by the
    # camera at T_S_cam has the tool at T_S_cam @ T_cam_tool
    T_cam_tool: np.ndarray = field(default_factory=lambda: np.eye(4))
    # shelf_grab.scene_offset's move of the camera's scene for this item (arm_mount, m) or None
    scene_offset: np.ndarray | None = None
    wrist: Wrist = field(default_factory=NoWrist)
    chair_b: float = 0.0  # the chair this far in since the scan (the item and front already moved)
    # the joints the move out ends on (its last point) when it ends on the pre-look pose, else None:
    # the can's warm solves the grasp's push and raise from them (shelf_grab.presolve_ahead)
    q_pre: np.ndarray | None = None
    # the move guard's measure (move_guard.MoveGuard.measure; call it with remember=True): a warm
    # body-checks what its grasp will send so the grasp's own check of it is free, or None
    measure: Callable | None = None
    # the arm (the session's guarded arm) for a warm that plans ahead: its plan_* and its guard's
    # measure only, never a move (the container's take-out: shelf_grab.take_out_ahead), or None
    planner: object | None = None


@runtime_checkable
class GraspStrategy(Protocol):
    route: str  # shelf_grab.CAN / CUP / TAKE_OUT

    def warm(self, item, front, cfg, env: GrabEnv) -> None:
        """Step 2, in a thread while the arm moves to the pre-look pose; idempotent, may be
        partial (the module's contract)."""
        ...

    def pre_look(self, item, front, cfg, env: GrabEnv) -> np.ndarray:
        """The tool pose (4 x 4, the arm's frame arm_mount, the tool frame TOOL_Z along the
        flange) the move out ends on. From the scan alone (it is cached at scan time)."""
        ...

    def grasp(self, item, front, cfg, arm, ctx, log, env: GrabEnv) -> dict:
        """Step 3 from the pre-look pose; GrabRefused if nothing moved (the module's contract)."""
        ...


def pose(p, R) -> np.ndarray:
    """The 4 x 4 pose at position p with rotation R."""
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, dtype=float)
    T[:3, 3] = np.asarray(p, dtype=float)
    return T


def strategy_for(item, **deps):
    """The strategy for `item`'s route (shelf_grab.route_of), made with `deps`; None when its route
    has no strategy module yet (the pipeline then leaves the item to the corridor approach)."""
    name = MODULES.get(route_of(item))
    if name is None:
        return None
    full = f"{__name__}.{name}"
    try:
        mod = importlib.import_module(full)
    except ModuleNotFoundError as exc:
        if exc.name == full:  # not written yet (another workstream's)
            return None
        raise
    return mod.make(**deps)
