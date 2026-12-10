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
              and microwave_grab's motion helpers while the arm moves (once), then the grab's
              search for an arm shape at pre on the nominal handle (cup_grab.prepare, the item's,
              from the move out's end): the grab seeds its IK at the measured pre with them; never
              raises (a failure is raised by grasp, a failed search only costs the full one).
              No wrist look while the arm moves: drinking's finder
              wants the arm still (its depth is a median over frames, its camera pose one TF).
    grasp     one SAM 3 look with drinking's handle prompts at the pre-look (the arm still), then
              cup_grab.grab_cup: the masks off the ring round the cup dropped, drinking's
              handle.find, the turn check, grab_cup_scene_offset_m (the float-demo correction in
              the handle's frame: the handle, the cup and the fridge's model moved together), the
              move to the measured pre (a checked joint line; cuRobo's plan when further), the
              fingers closed since the look, drinking's insert under its force guard, the
              open-to-lock hold with its seat retry, the lift and drinking's held check.

GrabRefused when nothing moved (with what to do), GrabFailed after the arm moved (it holds there;
drinking's own failures back out of the handle first).
"""

from __future__ import annotations

import math
import threading
import time
from types import SimpleNamespace

import numpy as np

from .. import cup_grab
from ..shelf_grab import CUP, PARAMS, GrabFailed, GrabRefused

WARM_POLL_S = 0.05  # grasp() waits for warm() in steps this long, a checkpoint each
# Wrist cam sits +6.33 cm along tool +Y (world +Z) and tilted +3 deg up, while drinking's pre sits
# +3.4 cm above the handle window: drop tool 5 cm and pitch 12 deg nose-down (net cam -9 deg) so
# the handle sits centered (~55% frame height) with zero bottom clipping (gengar demo-twin 12-10).
CUP_LOOK_DOWN_M = 0.05
CUP_LOOK_PITCH_DOWN_DEG = 12.0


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
    # the pipeline's settle before grasp: the first still reading (the tool under 5 mm/s), not
    # STILL_S of them: the look's SAM 3 takes the frame after its request, its depth the frames
    # paired with it (the can's "capture on the first still frame", 12-09)
    settle_s = 0.0
    # pre-close the fingers in parallel with the move-out trajectory (drinking's gripper_closed)
    move_out_gripper = 0.9

    def __init__(self, libs=None, world=None, execute=True, robot_description=None, **_):
        self.libs, self.world, self.execute = libs, world, bool(execute)
        self.robot_description = robot_description
        self.wrist = None  # the newest GrabEnv's wrist (warm's or grasp's)
        self._lock = threading.Lock()
        self._started = False
        self._done = threading.Event()
        self.warm_error = None
        self.warm_s = None
        self._prep = None  # (item_id, cup_grab.Prep or None, its Event): the newest warm's

    # ---------------------------------------------------------------- step 1: where the move ends

    def pre_look(self, item, front, cfg, env=None) -> np.ndarray:
        """The tool pose (4x4, arm.frame) the pipeline's move ends on (module doc)."""
        cfg = {**PARAMS, **cfg}
        p, R = cup_grab.nominal_handle(item, front, cfg=cfg)
        h = SimpleNamespace(p=p, R=R)
        d = cup_grab.scene_offset(h, cfg)
        if d is not None:
            h.p = p + d
        from scipy.spatial.transform import Rotation

        pre = self._lib().handle.grasp_poses(h)["pre"]
        p_pre, R_tool = (np.asarray(v, dtype=float) for v in pre)
        R_pitch = Rotation.from_rotvec(
            math.radians(CUP_LOOK_PITCH_DOWN_DEG) * R[:, 1]
        ).as_matrix()
        T = np.eye(4)
        T[:3, :3] = R_pitch @ R_tool
        T[:3, 3] = (
            p_pre
            + float(cfg["grab_cup_look_back_m"]) * R[:, 2]
            - CUP_LOOK_DOWN_M * R[:, 0]
        )
        return T

    # ---------------------------------------------------------------- step 2: while the arm moves

    def warm(self, item=None, front=None, cfg=None, env=None) -> None:
        """Load drinking and the motion helpers (module doc). Idempotent; safe from any thread."""
        with self._lock:
            if env is not None:
                self.wrist = env.wrist
            first = not self._started
            self._started = True
            if item is not None and front is not None:
                ready = threading.Event()
                self._prep = (item.item_id, None, ready)
        if first:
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
        if item is None or front is None:
            return
        self._done.wait()
        # on its own thread: the pipeline's wait for warm ends with the libraries, so the look
        # and drinking's finder run while it searches; the grab waits for it after them
        threading.Thread(target=self._prepare, args=(item, front, cfg, env, ready), daemon=True,
                         name="cup prep").start()  # fmt: skip

    def _prepare(self, item, front, cfg, env, ready) -> None:
        """warm's search (cup_grab.prepare) for `item`, kept for its grasp; never raises."""
        prep = None
        try:
            if self.warm_error is None:
                urdf = self.robot_description() if self.robot_description is not None else None
                prep = cup_grab.prepare(
                    item, front, {**PARAMS, **(cfg or {})}, getattr(env, "above", None),
                    q_seed=getattr(env, "q_pre", None), urdf=urdf, libs=self.libs,
                    measure=getattr(env, "measure", None),
                )  # fmt: skip
        except Exception as e:  # noqa: BLE001 -- the grab's own full search then
            prep = cup_grab.Prep(None, [], [], 0.0, f"the search while the arm moved: {e!r}")
        finally:
            with self._lock:
                if self._prep is not None and self._prep[2] is ready:
                    self._prep = (item.item_id, prep, ready)
            ready.set()

    def _prepared(self, item, ctx, log):
        """prepare()'s Prep for `item` (waited for: it ran while the arm moved), else None."""
        got = self._prep
        if got is None or got[0] != item.item_id:
            return None
        while not got[2].wait(WARM_POLL_S):
            ctx.checkpoint()
        prep = self._prep[1] if self._prep is not None and self._prep[2] is got[2] else None
        if prep is None:
            return None
        log(
            f"grab: the search on the nominal handle while the arm moved: {len(prep.seeds)} arm "
            f"shape(s) in {prep.seconds:.1f} s" + (f" ({prep.error})" if prep.error else "")
        )
        return prep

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
        urdf = self.robot_description() if self.robot_description is not None else None
        q_start = np.asarray(arm.raw_joints(), dtype=float)
        try:
            out = cup_grab.grab_cup(
                item, front, cfg, arm, ctx, log, self.execute, above, look,
                world=self.world, libs=self.libs, prep=lambda: self._prepared(item, ctx, log),
                urdf=urdf,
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
