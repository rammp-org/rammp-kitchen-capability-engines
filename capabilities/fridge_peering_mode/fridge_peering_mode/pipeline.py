"""The grab pipeline (docs/grab-pipeline-spec.md): one four-step grab for every item that has a
strategy (strategies/), run by base_follow.ApproachViews.grab with approach_direct.

    prepare   after the scan, while the user chooses: every item's move out (routes.RouteCache),
              from where the arm will be when Grab is pressed on it (its pan twitch goal, else the
              look-at's end) to its strategy's pre-look pose, planned and body-checked by the move
              guard (remembered, so the press sends it without a second check).
    1 out     On Grab the twitch stops where it is and the cached route is sent at once (its
              press-to-send time is logged and in the result, press_to_motion_s). A pre-look pose
              past the guided route's reach: the drive prompt first (the session's drive-in,
              ApproachViews._direct_drive: the arm held, the stick drives, the fences stop it;
              io.show_drive(target_m, now_m) when the UI has it), then the route from there,
              planned at that moment. No route: refused, nothing moved, the reason on the panel.
    2 warm    the strategy's warm(item, front, cfg, env) in a thread from the moment the route is
              sent; joined (with ctx.checkpoint()) when the arm arrives. Exit or the stick held
              sideways stops the move and it backs out along the route.
    3 grasp   the strategy's grasp from the pre-look pose, its joints recorded (JointRecorder: its
              way back if it stops after moving). GrabRefused: back along the route at the joint
              pace of every way back (LINE_JOINT_RAD_S, not the exit's slow-down: nothing is held
              and the route was just run; snorlax 12-09 took 26 s), the user chooses again.
              GrabFailed: the grab's own path reversed, then the route
              (ApproachViews._grab_stopped).
    4 back    the moment the gripper closes the back-off guide shows (io.show_backoff(remaining_m,
              fridge_m) when the UI has it, drive_guide.py), and once the grasp returns the
              stick drives the chair as in normal operation (ApproachViews._wheels_back) until
              the held item and the fingertips
              are approach_retreat_clear_m out of the fridge; meanwhile the carry's level way home
              is found in a thread (ApproachViews._carry_plan) and run as soon as the chair is out,
              the stick still driving (ApproachViews._carry). Without the chair: the arm straight
              out along its x first, then the carry.

A Stop (cancel) is immediate in every step: every loop checkpoints; the threads (the route cache,
warm, the carry's search) move nothing and are told to stop.
"""

from __future__ import annotations

import math
import threading
import time
import types
from dataclasses import replace

import numpy as np

from capability_engine import EngineError

from . import approach as ap
from . import routes
from . import shelf_grab as sg
from . import strategies as st

WARM_WAIT_S = 0.05  # the warm thread joined this often, a checkpoint between


class _GrabCtx:
    """The views' ctx for a strategy's grasp: progress also drives the panel's phase text and
    spots the close (#142's "grasp" phase with "clos" in it); gripper_closed() for strategies that
    say so themselves."""

    def __init__(self, ctx, on_phase, on_closed):
        self._ctx, self._on_phase, self._on_closed = ctx, on_phase, on_closed

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def gripper_closed(self):
        self._on_closed()

    def progress(self, phase, pct, message="", *args, **kw):
        try:
            self._on_phase(phase, message)
            if phase == "grasp" and "clos" in str(message):
                self._on_closed()
        except Exception:  # noqa: BLE001, S110 -- the panel's text must not stop the grab
            pass
        return self._ctx.progress(phase, pct, message, *args, **kw)


class ScannerWrist:
    """strategies.Wrist on arm_views.Scanner: its newest colour and depth frames and the camera's
    pose at the colour frame's stamp; its SAM 3 segment."""

    def __init__(self, scanner):
        self._s = scanner

    def segment(self, prompts, threshold):
        return self._s.segment(prompts, threshold)

    def latest(self):
        s = self._s
        try:
            from .arm_views import itm_stamp_ns
            from .items import depth_metres
            from .shelf_io import image_array

            with s._lock:
                color = s._colors[-1] if s._colors else None
                depth = s._depths[-1] if s._depths else None
                info = s._info
            if color is None or info is None:
                return None
            K = np.asarray(info.k, dtype=float).reshape(3, 3)
            rgb = image_array(color)
            K_c = K.copy()
            K_c[0, :] *= rgb.shape[1] / float(info.width)
            K_c[1, :] *= rgb.shape[0] / float(info.height)
            d, K_d = None, None
            if depth is not None:
                d = depth_metres(depth)
                K_d = K.copy()
                K_d[0, :] *= d.shape[1] / float(info.width)
                K_d[1, :] *= d.shape[0] / float(info.height)
            T = s._pose_at(color.header.frame_id, color.header.stamp)
            return st.WristFrame(rgb, d, K_c, K_d, T, itm_stamp_ns(color.header.stamp))
        except Exception:  # noqa: BLE001 -- no frame is an answer (the strategy waits or says so)
            return None


class Pipeline:
    """See the module's docstring. `a`: the ApproachViews it runs in (its views, io, guard, chair
    link and the moves they share: the drive-in, the way back, the carry)."""

    def __init__(self, a):
        self.a = a
        self.cache = routes.RouteCache(self._compute, a._log.info)
        self._strategies = {}
        self._frames = None  # (T_B_S, fwd_S) at prepare
        self.last = {}  # the last run's numbers (the result's "pipeline")

    # ------------------------------------------------------------------ set-up

    def strategy(self, item):
        """The item's strategy (strategies.strategy_for), one per route; None without one."""
        route = sg.route_of(item)
        if route not in self._strategies:
            v = self.a._v
            arm = v._arm
            self._strategies[route] = st.strategy_for(
                item,
                world=getattr(v, "_world", None),
                base_ok=getattr(v, "_base_ok", None),
                execute=bool(getattr(v, "grab_execute", True)),
                log=self.a._log.info,
                robot_description=getattr(arm, "robot_description", None),
                engine=getattr(v, "_engine", None),
            )
        return self._strategies[route]

    def wrist(self):
        scanner = getattr(self.a._v, "_scanner", None)
        return st.NoWrist() if scanner is None else ScannerWrist(scanner)

    def env(self, item, front, chair_b=0.0) -> st.GrabEnv:
        a, v = self.a, self.a._v
        cfg = a._cfg
        above = None
        if cfg.get("model_shelves", True) and "row_gap_m" in cfg:
            above = sg.shelf_above(item, getattr(v, "_rows", []), float(cfg["row_gap_m"]),
                                   float(cfg["grab_shelf_thickness_m"]))  # fmt: skip
        T = getattr(v, "_T_cam_G", None)
        return st.GrabEnv(
            above=above,
            T_cam_tool=np.eye(4) if T is None else np.asarray(T, dtype=float),
            scene_offset=sg.scene_offset(item, front, cfg),
            wrist=self.wrist(),
            chair_b=float(chair_b),
        )

    def frames(self):
        """(T_B_S, fwd_S): arm_mount in the arm chain's base frame (from /ee_state and the chain's
        FK where the arm is), the chair's forward axis in arm_mount (TF)."""
        import rammp_arm
        from scipy.spatial.transform import Rotation

        from . import geometry as geo

        a, v = self.a, self.a._v
        arm, lv = v._arm, v._level
        q = np.asarray(arm.raw_joints(), dtype=float)
        T0 = lv.cameras(q[None])[0] @ np.asarray(v._T_cam_G, dtype=float)
        ee = arm.ee_state()
        R_S = Rotation.from_quat(ee.orientation).as_matrix()
        p_S = np.asarray(ee.position) + R_S @ np.array([0.0, 0.0, rammp_arm.TOOL_Z])
        T_B_S = T0 @ geo.invert_transform(geo.make_transform(R_S, p_S))
        T_base_S = v._lookup(a.base_frame, rammp_arm.FRAME)
        return T_B_S, ap.forward_in(T_base_S[:3, :3].T)

    def prepare(self, items) -> None:
        """Start planning every item's move out (nearest the arm first), in a thread."""
        v = self.a._v
        if getattr(v, "_level", None) is None or getattr(v, "_T_cam_G", None) is None:
            self.a._log.warning("pipeline: no arm chain: every move out is planned at the press")
            return
        try:
            self._frames = self.frames()
        except Exception as exc:  # noqa: BLE001 -- planned at the press instead (and refused there)
            self.a._log.warning(f"pipeline: no frames for the route cache ({exc!r})")
            return
        mine = [i for i in items if self.strategy(i) is not None]
        mine.sort(key=lambda i: float(np.linalg.norm(np.asarray(i.center, dtype=float))))
        self.cache.start(mine)

    def start_joints(self, item) -> np.ndarray:
        """Where the arm will be when Grab is pressed on `item`: its twitch goal, else here."""
        tw = getattr(self.a._v, "_twitch", None)
        goal = None if tw is None else getattr(tw, "goals", {}).get(item.item_id)
        if goal is not None:
            return np.asarray(goal[0], dtype=float)
        if tw is not None:
            return np.asarray(tw.q_centre, dtype=float)
        return np.asarray(self.a._v._arm.raw_joints(), dtype=float)

    def _compute(self, item, front=None, q0=None, chair_b=0.0):
        """The item's Route, planned and body-checked (remembered by the guard)."""
        a, v = self.a, self.a._v
        strat = self.strategy(item)
        if strat is None:
            return None
        front = v._front if front is None else front
        in_cache = threading.current_thread().name == "route_cache"

        def checkpoint():
            if in_cache:
                if self.cache.stopped():
                    raise RuntimeError("the route cache was stopped")
            else:
                v._ctx.checkpoint()

        if self._frames is None:
            self._frames = self.frames()
        T_B_S, fwd = self._frames
        T_pre = strat.pre_look(item, front, a._cfg, self.env(item, front, chair_b))
        q0 = self.start_joints(item) if q0 is None else np.asarray(q0, dtype=float)
        log = a._log.info
        route = routes.plan(v._level, v._T_cam_G, q0, T_B_S, T_pre, fwd, checkpoint, log)
        if route.path is not None:
            t0 = time.monotonic()
            route.checked = a.guard.measure(route.path.q, remember=True)
            route.seconds += time.monotonic() - t0
            if not route.checked.ok:
                route.why = f"the move out: {route.checked.why}"
        log(
            f"route: {item.item_id}: "
            + (route.why or f"{route.length_m * 100:.0f} cm over {route.path.t[-1]:.1f} s")
            + f" (planned and checked in {route.seconds:.2f} s)"
        )
        return route

    # ------------------------------------------------------------------ the run

    def run(self, item, strat):
        """One grab (the module's docstring). None when refused, nothing moved (grab_why /
        grab_note say why); {"ended": "back"} after backing out (choose again); {"ended": "exit"}
        to shelf view's exit; else the grab's result with home_after."""
        t_press = time.monotonic()
        a, v, io, log = self.a, self.a._v, self.a._io, self.a._log
        cfg = a._cfg
        tw = getattr(v, "_twitch", None)
        if tw is not None:  # no twitch from here on; the arm stays where the twitch held it
            v._twitch = None
            tw.stop()
        q_now = np.asarray(v._arm.raw_joints(), dtype=float)
        route, how = self.cache.get(item)
        if route is not None and route.path is not None:
            off = float(np.max(np.abs(routes._wrapped(q_now - route.q0))))
            if off > routes.START_TOL_RAD:
                log.info(
                    f"pipeline: the arm is {math.degrees(off):.1f} deg from where {item.item_id}'s "
                    f"route starts: planned again from here"
                )
                route, how = self._compute(item, q0=q_now), "planned again at the press"
        if route is None:
            a._refused(f"no move out to the {item.cls} (see the log)")
            return None
        _, fwd = self._frames or self.frames()
        front, it, b, f2 = v._front, item, 0.0, None
        if route.path is None and route.excess_m > routes.DIRECT_DRIVE_MIN_M:
            if a._base is None or not a.p.base_enabled:
                why = route.why + " (no chair: approach_chair off or the base not ours)"
                a._refused(why, f"Drive {max(1, round(route.excess_m * 100))} cm closer")
                return None
            f2, out = a._direct_drive(item, fwd, q_now, route.excess_m)
            if f2 is None:
                a._refused(out)
                return None
            b = f2.chair_progress()
            if out != "grab":  # base_follow.GRAB: Exit, held sideways, or pulled back out
                return self._chair_out(f2, item, out)
            d = -b * np.asarray(fwd, dtype=float)
            front = ap.shifted_front(v._front, d)
            it = replace(item, center=tuple(np.asarray(item.center, dtype=float) + d))
            log.info(f"pipeline: the chair drove {b * 100:.1f} cm in: the move out from here")
            route = self._compute(it, front, q0=np.asarray(v._arm.raw_joints(), float), chair_b=b)
            how = "planned after the drive-in"
        if route.path is None:
            log.warning(f"pipeline: {item.item_id} refused, nothing moved: {route.why}")
            a._refused(route.why)
            self._chair_back(f2, item)
            return None
        env = self.env(it, front, b)
        # 1 + 2: the move out, the strategy warming in a thread meanwhile
        warm = {}

        def warming():
            t0 = time.monotonic()
            try:
                strat.warm(it, front, cfg, env)
                warm["s"] = time.monotonic() - t0
            except Exception as exc:  # noqa: BLE001 -- grasp warms itself
                warm["error"] = repr(exc)

        th = threading.Thread(target=warming, name="warm", daemon=True)
        th.start()
        a.guard.last_refused = ""
        t_send = time.monotonic()
        self.last = {
            "route": how,
            "press_to_motion_s": round(t_send - t_press, 3),
            "route_s": round(float(route.path.t[-1]), 2),
            "at_pre_look": route.at_pre_look,
            "chair_in_m": round(b, 3),
        }
        log.info(
            f"pipeline: Grab {item.item_id}: the move out ({how}) sent "
            f"{(t_send - t_press) * 1000:.0f} ms after the press, {route.path.t[-1]:.1f} s long"
        )
        try:
            out = a._run_in(route.path, item, "grab: the move out", "line")
        except EngineError:
            if not a.guard.last_refused:
                raise
            log.warning(f"pipeline: refused, nothing moved: {a.guard.last_refused}")
            a._refused(a.guard.last_refused)
            self._chair_back(f2, item)
            return None
        if out == "exit":
            self._back(route.path, "grab: back along the move out (Exit)")
            self._chair_back(f2, item)
            return {"ended": "exit", "why": "approach_exit"}
        a._settle()
        while th.is_alive():
            v._ctx.checkpoint()
            th.join(WARM_WAIT_S)
        if "error" in warm:
            log.warning(f"pipeline: {strat.route}'s warm failed ({warm['error']}): grasp warms")
        else:
            self.last["warm_s"] = round(warm.get("s", 0.0), 2)
        # 3: the strategy's grasp
        held_front = v._front
        v._front = front  # as the arm sees it now (the grab's boxes, the way back)
        closed = {}
        clear = float(cfg.get("approach_retreat_clear_m", 0.10))
        p_tool0 = routes.tool_pose(v._arm)[:3, 3]

        def on_closed():
            if "t" in closed:
                return
            closed["t"] = time.monotonic()
            a._ui("show_backoff", max(0.0, ap.held_depth(front, p_tool0, it) + clear),
                  a._front_m(front), panel=False)  # fmt: skip

        def on_phase(phase, message):
            a._grab_phase(it, phase, message)

        ctx = v._ctx
        gctx = _GrabCtx(ctx, on_phase, on_closed)
        grec = a.recorder()
        try:
            with grec:
                got = strat.grasp(it, front, cfg, v._arm, gctx, log.info, env)
        except st.GrabRefused as exc:
            log.warning(f"pipeline: the grab of {item.item_id} was refused: {exc}: back out")
            a._refused(str(exc))
            self._back(route.path, "grab: back along the move out (refused)")
            v._front = held_front
            self._chair_back(f2, item)
            return {"ended": "back"}
        except (st.GrabFailed, EngineError) as exc:
            if isinstance(exc, EngineError) and getattr(exc, "error_code", "") != "grab_failed":
                raise
            if not a.moved(grec):
                raise
            a._grab_stopped(it, grec, exc)
            self._back(route.path, "grab: back along the move out (the grab stopped)")
            v._front = held_front
            self._chair_back(f2, item)
            io.warn(f"pipeline: the grab of {item.item_id} stopped: backed out to the look")
            return {"ended": "exit", "why": "grab_failed"}
        got = dict(got or {})
        if got.get("executed") is False:  # grab_execute false: planned only, the arm stays
            return got
        on_closed()  # the grab ended holding it: the guide now if it was not shown at the close
        # 4: the stick to the user; home by itself once the chair is out
        carried = self._back_off(it, front, fwd, f2, b, got)
        got.update(home_after=True, carried=carried, route_in="pipeline", pipeline=self.last)
        a._held = None if carried else item
        return got

    def _back_off(self, item, front, fwd, f2, b, got) -> bool:
        a, v, log = self.a, self.a._v, self.a._log
        found, stop = {}, threading.Event()

        def search():
            found["plan"] = a._carry_plan(item, stop=stop.is_set)

        th = threading.Thread(target=search, name="carry_search", daemon=True)
        th.start()

        def planned():
            th.join()
            return found.get("plan") or (None, "", 0.0, "no carry search")

        try:
            if a._base is not None and a.p.base_enabled:
                p_tool = routes.tool_pose(v._arm)[:3, 3]
                clear = float(a._cfg["approach_retreat_clear_m"])
                anchor = f2
                if anchor is None:
                    (x, y, h), _ = a._odom_now()
                    anchor = types.SimpleNamespace(odom0=(x, y, h), b0=0.0,
                                                   chair_progress=lambda: 0.0)  # fmt: skip

                def remaining(_b, d):
                    return ap.held_depth(ap.shifted_front(front, d * fwd), p_tool, item) + clear

                t0 = time.monotonic()
                log.info(
                    f"pipeline: the stick is the user's: back up "
                    f"{max(0.0, remaining(0.0, 0.0)) * 100:.0f} cm and the arm goes home"
                )
                b_out = a._wheels_back(
                    anchor, item, lambda bb, d: remaining(bb, d) <= 0.0, front=front,
                    remaining=remaining,
                )  # fmt: skip
                backed = b - b_out  # b: the drive-in's (0 without one), b_out: where it ended
                v._front = ap.shifted_front(front, backed * fwd)
                self.last["backoff_s"] = round(time.monotonic() - t0, 1)
                got["retreat"] = {"wheels_m": round(backed, 3), "clear_m": clear}
                return a._carry(item, planned=planned)
            # no chair: the arm straight out along its x first (12-09's), then the carry from there
            stop.set()
            th.join()
            a._straight_out(item)
            return a._carry_move(item)[0]
        finally:
            stop.set()

    def _back(self, path, label) -> None:
        """Back along `path` (the move out) to its start, at the joint pace of every way back."""
        a, v = self.a, self.a._v
        from . import arm_views as av
        from .base_follow import LINE_JOINT_RAD_S, back_along

        q_now = np.asarray(v._arm.raw_joints(), dtype=float)
        back = back_along(path, q_now, 0.0, LINE_JOINT_RAD_S)
        if back is not None:
            a._run(av.same_turn(back, q_now), label, "back-out")

    def _chair_back(self, f2, item) -> None:
        a = self.a
        if f2 is not None and abs(f2.chair_progress()) > a.p.base_home_tol:
            a._io.info("pipeline: the chair backs out on the stick, the arm still")
            a._wheels_back(f2, item, lambda bb, _: bb <= a.p.base_home_tol, home=True)

    def _chair_out(self, f2, item, out):
        self._chair_back(f2, item)
        return {"ended": "exit", "why": "approach_exit"} if out == "exit" else {"ended": "back"}
