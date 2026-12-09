"""The drinking cup's grasp strategy for the grab pipeline (docs/grab-pipeline-spec.md, step 3).

The cup is taken by its blue handle with the drinking task's own code (cup_grab.py: rammp_drinking
run as a library). The pipeline's move ends on pre_look; grasp() runs from there.

    pre_look  the tool pose the pipeline's move ends on, in arm.frame: drinking's pre (its
              grasp.pre_m in the handle's frame: 14.5 cm out of the window, 3.4 cm over its centre)
              on the handle where the scan's cup puts it (cup_grab.nominal_handle: pointing left,
              its window square to the arm), grab_cup_look_back_m further out of the window, in
              drinking's level grasp orientation (tool z into the window). From there the wrist
              camera looks straight at the window from about 0.33 m, and the move to the measured
              pre is a few cm.
    warm      loads rammp_drinking (its config set to Snorlax's site values, cup_grab.drinking())
              and microwave_grab's motion helpers while the arm moves; idempotent, never raises
              (a failure is raised by grasp). No wrist look while the arm moves: drinking's finder
              wants the arm still (its depth is a median over frames, its camera pose one TF).
    grasp     one SAM 3 look with drinking's handle prompts at the pre-look (the arm still), then
              cup_grab.grab_cup: the masks off the ring round the cup dropped, drinking's
              handle.find, the turn check, grab_cup_scene_offset_m (the float-demo correction in
              the handle's frame: the handle, the cup and the fridge's model moved together), a
              cuRobo plan to the measured pre, drinking's insert under its force guard, the
              open-to-lock hold with its seat retry, the lift and drinking's held check.

GrabRefused when nothing moved (with what to do), GrabFailed after the arm moved (it holds there;
drinking's own failures back out of the handle first).
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np

from .. import cup_grab
from ..shelf_grab import CUP, PARAMS, GrabFailed, GrabRefused

WARM_POLL_S = 0.05  # grasp() waits for warm() in steps this long, a checkpoint each


def look_from(wrist):
    """look(prompts, threshold) -> (cup_grab.WristLook, '') or (None, why) from the pipeline's
    wrist source: its segment() (arm_views.Scanner's) or the source itself when callable; None
    when there is none."""
    if wrist is None:
        return None
    seg = getattr(wrist, "segment", None)
    if callable(seg):
        return seg
    if callable(wrist):
        return wrist
    raise TypeError(f"the wrist source {type(wrist).__name__} has no segment(prompts, threshold)")


class CupStrategy:
    """GraspStrategy for the drinking cup (module doc). `libs`: cup_grab's stand-ins (a namespace of
    drinking's handle, checks, actions, config, D and microwave_grab's pm, cw, take_out), None for
    the real ones. `world` (obstacles.PlannerWorld) and `execute` are the grab's (strategy_for's
    deps); the row above and the wrist camera come with each call's GrabEnv."""

    route = CUP

    def __init__(self, libs=None, world=None, execute=True, robot_description=None, **_):
        self.libs, self.world, self.execute = libs, world, bool(execute)
        self.robot_description = robot_description
        self.wrist = None  # the newest GrabEnv's wrist (warm's or grasp's)
        self._lock = threading.Lock()
        self._started = False
        self._done = threading.Event()
        self.warm_error = None
        self.warm_s = None

    # ---------------------------------------------------------------- step 1: where the move ends

    def pre_look(self, item, front, cfg, env=None) -> np.ndarray:
        """The tool pose (4x4, arm.frame) the pipeline's move ends on (module doc)."""
        cfg = {**PARAMS, **cfg}
        p, R = cup_grab.nominal_handle(item, front, cfg=cfg)
        h = SimpleNamespace(p=p, R=R)
        d = cup_grab.scene_offset(h, cfg)
        if d is not None:
            h.p = p + d
        pre = self._lib().handle.grasp_poses(h)["pre"]
        p_pre, R_tool = (np.asarray(v, dtype=float) for v in pre)
        T = np.eye(4)
        T[:3, :3] = R_tool
        T[:3, 3] = p_pre + float(cfg["grab_cup_look_back_m"]) * R[:, 2]
        return T

    # ---------------------------------------------------------------- step 2: while the arm moves

    def warm(self, item=None, front=None, cfg=None, env=None) -> None:
        """Load drinking and the motion helpers (module doc). Idempotent; safe from any thread."""
        with self._lock:
            if env is not None:
                self.wrist = env.wrist
            if self._started:
                return
            self._started = True
        t0 = time.monotonic()
        try:
            if self.libs is None:
                cup_grab.drinking()
                from microwave_grab import collision_world, place_motion, take_out  # noqa: F401
        except Exception as e:  # noqa: BLE001 -- raised by grasp(), where the user hears it
            self.warm_error = e
        finally:
            self.warm_s = time.monotonic() - t0
            self._done.set()

    def _wait_warm(self, ctx):
        if not self._started:
            self.warm()
        while not self._done.wait(WARM_POLL_S):
            ctx.checkpoint()
        if self.warm_error is not None:
            raise GrabRefused(
                f"the drinking task's code did not load for the cup ({self.warm_error!r})"
            ) from self.warm_error

    def _lib(self):
        return self.libs if self.libs is not None else cup_grab.drinking()

    # ---------------------------------------------------------------- step 3: from the pre-look

    def grasp(self, item, front, cfg, arm, ctx, log, env=None, *, look=None) -> dict:
        """The cup by its handle from the pre-look pose (module doc). The out dict of
        cup_grab.grab_cup with the pipeline's route, motion_route and item_id."""
        cfg = {**PARAMS, **cfg}
        if env is not None:
            self.wrist = env.wrist
        above = None if env is None else env.above
        self._wait_warm(ctx)
        ctx.checkpoint()
        if self.libs is None:
            from microwave_grab import collision_world, place_motion
        else:
            place_motion, collision_world = self.libs.pm, self.libs.cw
        look = look if look is not None else look_from(self.wrist)
        q_start = np.asarray(arm.raw_joints(), dtype=float)
        try:
            out = cup_grab.grab_cup(
                item, front, cfg, arm, ctx, log, self.execute, above, look,
                world=self.world, libs=self.libs,
            )  # fmt: skip
        except (place_motion.Refused, collision_world.InvalidGeometry) as e:
            from ..shelf_grab import _moved

            if _moved(arm, q_start):
                raise GrabFailed(str(e)) from e
            raise GrabRefused(str(e)) from e
        return {**out, "motion_route": out.get("route"), "route": self.route,
                "item_id": item.item_id}  # fmt: skip

    # ---------------------------------------------------------------- recovery's reach model

    def feasible_at(self, item, front, cfg, env=None) -> tuple:
        """(ok, why): some arm shape takes the cup by its handle where `item` is, as the arm would
        see it with the chair driven (the item and the front moved): cup_grab.feasible, the grab's
        own checks without the camera and cuRobo's plan. recovery.py's drive search asks it."""
        cfg = {**PARAMS, **cfg}
        urdf = self.robot_description() if self.robot_description is not None else None
        above = None if env is None else env.above
        return cup_grab.feasible(item, front, cfg, above, urdf=urdf, libs=self.libs)


def make(**deps) -> CupStrategy:
    return CupStrategy(**deps)
