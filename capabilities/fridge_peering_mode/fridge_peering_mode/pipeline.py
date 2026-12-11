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
              way back if it stops after moving). GrabRefused, or GrabFailed after the grab's own
              path reversed to the pre-look (ApproachViews._grab_stopped): the arm HOLDS at the
              pre-look and the feed says why in one line with the fix (failures.explain); the
              user chooses (Alex 12-09: "having to go all the way back to the beginning"):
                Retry     the grasp again from here (a new look; no scan, no move out)
                Adjust    the stick drives the chair (the drive-in's fences, the drive guide),
                          then Retry
                Back out  back along the route at the joint pace of every way back
                          (LINE_JOINT_RAD_S; snorlax 12-09's 26 s was the exit's pace), then
                          shelf view (refused) or home (failed)
              by the panel's buttons, the ~/ui_button topic, a tap on the item (Retry), the
              stick forward (Adjust) or held sideways (Back out). Holding an item after a
              failure: backed out as before. Every refusal and failure, here and before any
              motion, writes a bundle (failures.write, /tmp/fpm_fail).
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
from . import failures, routes
from . import recovery as rc
from . import shelf_grab as sg
from . import strategies as st
from .grab_recovery import PLOTTING, RAIL, Recovering
from .shelf_view import ADJUST, BACK_OUT, CARRY, CONTINUE, EXIT, GRAB, PICK, RETRY, Screen

WARM_WAIT_S = 0.05  # the warm thread joined this often, a checkpoint between
BUNDLE_WAIT_S = 5.0  # a failure's bundle (its own thread) waited for this long at the grab's end
HOLD_DT_S = 0.05  # the hold's loop (buttons, stick, taps)
HOLD_SHOW_EVERY = 4  # the hold's screen sent every this many ticks
ADJUST_M = 0.05  # Adjust's drive when the reason suggests none
HELD = "held"  # the hold's screen phase


def _stitch_unfold_route(unfold_path, trim_path):
    """Combine a completed velocity-coupled `unfold_path` (from stowed look-at) with a subsequent
    post-overshoot / post-drive-in `trim_path` so return and reverse-carry always reach stowed
    look-at instead of halting mid-air at the unfolded pose. When `trim_path` backed up along
    `unfold_path`, truncates the out-and-back loop to a clean monotonic corridor."""
    from .base_follow import JointPath, nearest_point

    if unfold_path is None:
        return trim_path
    if trim_path is None:
        return unfold_path
    q_u = np.asarray(unfold_path.q, dtype=float)
    q_t = np.asarray(trim_path.q, dtype=float)
    if q_u.ndim != 2 or len(q_u) < 2:
        return trim_path
    if q_t.ndim != 2 or len(q_t) < 2:
        return unfold_path
    shift = routes._wrapped(q_t[0] - q_u[-1]) - (q_t[0] - q_u[-1])
    q_t = q_t + shift
    idx = nearest_point(q_u, q_t[-1])
    d_idx = float(np.linalg.norm(q_u[idx] - q_t[-1]))
    d_end = float(np.linalg.norm(q_u[-1] - q_t[-1]))
    if 1 <= idx < len(q_u) - 1 and d_idx < d_end * 0.9:
        prefix = q_u[: idx + 1]
        if d_idx > 1e-4:
            u = np.linspace(0.0, 1.0, 7)[1:]
            bridge = prefix[-1][None] + np.outer(u, q_t[-1] - prefix[-1])
            q_comb = np.vstack([prefix, bridge])
        else:
            q_comb = prefix.copy()
    else:
        q_comb = np.vstack([q_u, q_t[1:]])
    dt = 0.02
    t_comb = np.arange(len(q_comb), dtype=float) * dt
    qd_comb = np.gradient(q_comb, t_comb, axis=0)
    qd_comb[0] = qd_comb[-1] = 0.0
    return JointPath(True, "", t_comb, q_comb, qd_comb)


class _GrabCtx:
    """The views' ctx for a strategy's grasp: progress also drives the panel's phase text and
    spots the close (#142's "grasp" phase with "clos" in it); gripper_closed() for strategies that
    say so themselves; preview(pts_S, state, what, k, n, reason) shows a candidate it tries on the
    feed (grab_recovery's _preview: read-only)."""

    def __init__(self, ctx, on_phase, on_closed, on_preview=None, on_target=None):
        self._ctx, self._on_phase, self._on_closed = ctx, on_phase, on_closed
        self._on_preview = on_preview
        self._on_target = on_target

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def gripper_closed(self):
        self._on_closed(True)

    def preview(self, *args, **kw):
        if self._on_preview is not None:
            self._on_preview(*args, **kw)

    def target(self, p_grasp_S, p_level_S=None, label: str = "GRASP"):
        if self._on_target is not None:
            self._on_target(p_grasp_S, p_level_S, label)

    def progress(self, phase, pct, message="", *args, **kw):
        try:
            self._on_phase(phase, message)
            if phase == "grasp" and "clos" in str(message):
                self._on_closed(False)
        except Exception:  # noqa: BLE001, S110 -- the panel's text must not stop the grab
            pass
        return self._ctx.progress(phase, pct, message, *args, **kw)


class ScannerWrist:
    """strategies.Wrist on arm_views.Scanner: its newest colour and depth frames and the camera's
    pose at the colour frame's stamp; its SAM 3 segment."""

    def __init__(self, scanner, on_look=None, on_mask=None, log=None):
        self._s, self._on_look, self._on_mask, self._log = scanner, on_look, on_mask, log
        self._err_logged = False

    def show_mask(
        self, mask_bool, label: str = "", clipped: bool = False, hold_s: float = 6.0
    ) -> None:
        if self._on_mask is not None:
            try:
                self._on_mask(mask_bool, label, clipped, hold_s)
            except Exception:  # noqa: BLE001 -- UI mask must never stop a grab
                pass

    def segment(self, prompts, threshold):
        if self._on_look is not None:
            self._on_look(True)  # the feed: what it looks for, the scan line (reviewer-10 §1.3)
        try:
            return self._s.segment(prompts, threshold)
        finally:
            if self._on_look is not None:
                self._on_look(False)

    def latest_stamp_ns(self) -> int | None:
        """Header stamp (ns) of the newest wrist colour frame currently buffered, or None."""
        try:
            from .arm_views import itm_stamp_ns

            with self._s._lock:
                color = self._s._colors[-1] if self._s._colors else None
            return None if color is None else itm_stamp_ns(color.header.stamp)
        except Exception:  # noqa: BLE001
            return None

    def latest(self, *, exact_tf: bool = False):
        s = self._s
        try:
            from .arm_views import SYNC_S, itm_stamp_ns
            from .items import depth_metres
            from .shelf_io import image_array

            with s._lock:
                colors = list(s._colors)
                depths = list(s._depths)
                info = s._info
            if not colors or info is None:
                return None

            def pair_depth(c_ns: int):
                if not depths:
                    return None
                cand = min(depths, key=lambda m: abs(itm_stamp_ns(m.header.stamp) - c_ns))
                if abs(itm_stamp_ns(cand.header.stamp) - c_ns) <= SYNC_S * 1e9:
                    return cand
                return None

            color = depth = T = None
            c_ns = 0
            if exact_tf and hasattr(s, "_tf") and s._tf is not None:
                import rammp_arm
                from rclpy.time import Time
                from tf2_ros import TransformException

                from .front_measure import _matrix

                # Walk newest -> oldest so a 10-30 ms TF lag behind OAK-D picks the newest
                # frame TF has reached instead of dropping 100% of frames.
                for cand_c in reversed(colors):
                    cand_ns = itm_stamp_ns(cand_c.header.stamp)
                    cand_d = pair_depth(cand_ns)
                    if cand_d is None:
                        continue
                    try:
                        tr = s._tf.lookup_transform(
                            rammp_arm.FRAME,
                            cand_c.header.frame_id,
                            Time.from_msg(cand_c.header.stamp),
                        )
                    except TransformException:
                        continue
                    color, depth, T, c_ns = cand_c, cand_d, _matrix(tr), cand_ns
                    break
                if color is None:
                    return None
            else:
                color = colors[-1]
                c_ns = itm_stamp_ns(color.header.stamp)
                depth = pair_depth(c_ns)
                T = s._pose_at(color.header.frame_id, color.header.stamp)

            K = np.asarray(info.k, dtype=float).reshape(3, 3)
            arr, is_bgr = image_array(color)
            if arr is None:
                return None
            rgb = np.ascontiguousarray(arr[:, :, ::-1]) if is_bgr else arr
            K_c = K.copy()
            K_c[0, :] *= rgb.shape[1] / float(info.width)
            K_c[1, :] *= rgb.shape[0] / float(info.height)
            d, K_d = None, None
            if depth is not None:
                d = depth_metres(depth)
                K_d = K.copy()
                K_d[0, :] *= d.shape[1] / float(info.width)
                K_d[1, :] *= d.shape[0] / float(info.height)
            return st.WristFrame(rgb, d, K_c, K_d, T, c_ns)
        except Exception as exc:  # noqa: BLE001 -- no frame is an answer
            if not self._err_logged and self._log is not None:
                self._err_logged = True
                self._log(f"wrist.latest() error: {exc!r}")
            return None


class Pipeline(Recovering):
    """See the module's docstring (Recovering: grab_recovery.py's automatic recovery). `a`: the
    ApproachViews it runs in (its views, io, guard, chair link and the moves they share: the
    drive-in, the way back, the carry)."""

    def __init__(self, a):
        self.a = a
        self.cache = routes.RouteCache(self._compute, a._log.info)
        self._strategies = {}
        self._frames = None  # (T_B_S, fwd_S) at prepare
        self.last = {}  # the last run's numbers (the result's "pipeline")
        self._carry_search = None  # (thread, found, stop): the carry searched from the close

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
        if scanner is None:
            return st.NoWrist()

        def on_mask(mask, label="", clipped=False, hold_s=6.0):
            return self.a._ui("grab_mask", mask, label, clipped, hold_s)

        return ScannerWrist(scanner, self._looking, on_mask=on_mask, log=self.a._log.warning)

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
            planner=v._arm,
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
        self.a._ui("route_badge", None)  # the last scan's badges gone; this one's as found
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
                if self.cache.preempted() or self.cache.paused():
                    raise routes.Preempted("the highlighted item first")
            else:
                v._ctx.checkpoint()

        checkpoint()
        if self._frames is None:
            self._frames = self.frames()
        T_B_S, fwd = self._frames
        T_pre = strat.pre_look(item, front, a._cfg, self.env(item, front, chair_b))
        q0 = self.start_joints(item) if q0 is None else np.asarray(q0, dtype=float)
        log = a._log.info
        route, tried = self._plan_checked(
            item, q0, T_B_S, T_pre, fwd, checkpoint, front=front, use_curobo=not in_cache
        )
        log(
            f"route: {item.item_id}: "
            + (route.why or f"{route.length_m * 100:.0f} cm over {route.path.t[-1]:.1f} s")
            + (f" ({route.variant}, after {len(tried)} refused)" if tried and not route.why else "")
            + f" (planned and checked in {route.seconds:.2f} s)"
        )
        if in_cache:
            self._badge(item, route)
        return route

    # ------------------------------------------------------------------ the run

    def run(self, item, strat):
        """One grab (the module's docstring). None when refused, nothing moved (grab_why /
        grab_note say why); {"ended": "back"} after backing out (choose again); {"ended": "exit"}
        to shelf view's exit; else the grab's result with home_after. The route cache paused from
        the press (once it has this item's route) until the grab ends; a failure's bundle, written
        in its own thread, waited for at the end (BUNDLE_WAIT_S at most)."""
        try:
            return self._run_grab(item, strat)
        finally:
            self.cache.resume()
            th = getattr(self, "_bundle_thread", None)
            if th is not None:
                th.join(BUNDLE_WAIT_S)

    def _run_grab(self, item, strat):
        t_press = time.monotonic()
        a, v, io, log = self.a, self.a._v, self.a._io, self.a._log
        v._ctx.checkpoint()
        self._drop_carry()  # a search left from an earlier grab
        cfg = a._cfg
        tw = getattr(v, "_twitch", None)
        if tw is not None:  # no twitch from here on; the arm stays where the twitch held it
            v._twitch = None
            tw.stop()
        v._ctx.checkpoint()
        q_now = np.asarray(v._arm.raw_joints(), dtype=float)
        self._look_route = strat.route
        if self.cache.peek(item) is None:
            a._ui("grab_doing", PLOTTING)  # reviewer-10 §1.4: the press's compute, said
        else:
            self.cache.pause()  # already cached: stop any other item immediately
        route, how = self.cache.get(item)
        self.cache.pause()  # no other item's route while this one grabs (resumed by run)
        v._ctx.checkpoint()
        # RouteCache pre-computes procedural routes without cuRobo so browsing stays cheap; on
        # Grab press, upgrade to single-shot demo-seeded cuRobo (~210 ms) when enabled, keeping
        # the cached procedural route as an instant fallback.
        if (
            cfg.get("use_curobo_move_out", True)
            and route is not None
            and route.path is not None
            and route.variant != "cuRobo"
        ):
            try:
                if self._frames is None:
                    self._frames = self.frames()
                T_B_S, fwd_c = self._frames
                T_pre_c = strat.pre_look(item, v._front, cfg, self.env(item, v._front, 0.0))
                cu_route = self._plan_curobo_route(
                    item,
                    q_now,
                    T_B_S,
                    T_pre_c,
                    fwd_c,
                    routes.Pace.of(cfg, a.guard),
                    v._ctx.checkpoint,
                    front=v._front,
                )
                if cu_route is not None and cu_route.path is not None:
                    route, how = cu_route, "cuRobo at the press"
            except Exception as exc:  # noqa: BLE001 -- never crash the UI when cached route exists
                v._ctx.checkpoint()
                try:
                    from capability_engine.driver_state import ControlTaken, EStopped

                    if isinstance(exc, ControlTaken | EStopped):
                        raise
                except ImportError:
                    pass
                log.warning(
                    f"pipeline: cuRobo move-out upgrade failed ({exc!r}); using cached route"
                )
        if route is not None and route.path is not None:
            off = float(np.max(np.abs(routes._wrapped(q_now - route.q0))))
            path = routes.blended(route.path, q_now) if off > routes.START_TOL_RAD else None
            if path is not None:  # the twitch's offset faded out along the route's start
                route = replace(route, path=path)
                how += f", blended in from {math.degrees(off):.1f} deg off its start"
                off = 0.0
            if off > routes.START_TOL_RAD and tw is not None and tw.go_to(route.q0):
                q_now = np.asarray(v._arm.raw_joints(), dtype=float)  # the twitch's short move
                off = float(np.max(np.abs(routes._wrapped(q_now - route.q0))))
            if off > routes.START_TOL_RAD:
                log.info(
                    f"pipeline: the arm is {math.degrees(off):.1f} deg from where {item.item_id}'s "
                    f"route starts: planned again from here"
                )
                a._ui("grab_doing", PLOTTING)
                route, how = self._compute(item, q0=q_now), "planned again at the press"
        if route is None:
            self._refuse(item, f"no move out to the {item.cls} (see the log)", "1 out")
            return None
        _, fwd = self._frames or self.frames()
        front, it, b, f2 = v._front, item, 0.0, None
        already_unfolded = False
        unfold_done_path = None
        if route.path is None and route.excess_m > routes.DIRECT_DRIVE_MIN_M:
            if a._base is None or not a.p.base_enabled:
                why = route.why + " (no chair: approach_chair off or the base not ours)"
                self._refuse(item, why, "1 out", route=route)
                return None
            # Pre-plan the open-space unfold trajectory for the target drive-in distance so the
            # arm smoothly unfolds out of stowed tied to chair velocity over the first 75% of the
            # drive-in, arriving jaw-aligned for an immediate straight-line final solve.
            b_goal = float(route.excess_m) + routes.DIRECT_DRIVE_EXTRA_M
            d_goal = -b_goal * np.asarray(fwd, dtype=float)
            front_goal = ap.shifted_front(v._front, d_goal)
            item_goal = replace(item, center=tuple(np.asarray(item.center, dtype=float) + d_goal))
            unfold_route = None
            try:
                a._ui("grab_doing", PLOTTING)
                unfold_route = self._compute(item_goal, front_goal, q0=q_now, chair_b=b_goal)
                if (
                    cfg.get("use_curobo_move_out", True)
                    and unfold_route is not None
                    and unfold_route.path is not None
                    and unfold_route.variant != "cuRobo"
                ):
                    T_B_S, fwd_u = self._frames or self.frames()
                    T_pre_u = strat.pre_look(
                        item_goal, front_goal, cfg, self.env(item_goal, front_goal, b_goal)
                    )
                    cu_unfold = self._plan_curobo_route(
                        item_goal,
                        q_now,
                        T_B_S,
                        T_pre_u,
                        fwd_u,
                        routes.Pace.of(cfg, a.guard),
                        v._ctx.checkpoint,
                        front=front_goal,
                    )
                    if cu_unfold is not None and cu_unfold.path is not None:
                        unfold_route = cu_unfold
            except Exception as exc:  # noqa: BLE001 -- fall back to stowed drive-in
                v._ctx.checkpoint()
                log.warning(
                    f"pipeline: unfold pre-plan failed ({exc!r}); holding look-at during drive-in"
                )
                unfold_route = None
            unfold_path = (
                unfold_route.path
                if unfold_route is not None and unfold_route.path is not None
                else None
            )
            f2, out = a._direct_drive(item, fwd, q_now, route.excess_m, unfold_path=unfold_path)
            v._ctx.checkpoint()
            if f2 is None:
                self._refuse(item, out, "1 out: the drive-in", route=route)
                return None
            b = f2.chair_progress()
            if out not in ("grab", "overshot"):  # base_follow.GRAB: Exit, held sideways, or out
                return self._chair_out(f2, item, out)
            d = -b * np.asarray(fwd, dtype=float)
            front = ap.shifted_front(v._front, d)
            it = replace(item, center=tuple(np.asarray(item.center, dtype=float) + d))
            if (
                bool(getattr(a, "_unfold_done", False))
                and unfold_route is not None
                and unfold_route.path is not None
                and abs(b - b_goal) <= 0.15
            ):
                already_unfolded = True
                route = unfold_route
                how = (
                    "unfolded during drive-in (overshot)"
                    if out == "overshot"
                    else "unfolded during drive-in"
                )
                log.info(
                    f"pipeline: the chair drove {b * 100:.1f} cm in and the arm is already "
                    "unfolded at pre-look: starting final solve immediately"
                )
            else:
                if bool(getattr(a, "_unfold_done", False)) and unfold_path is not None:
                    unfold_done_path = unfold_path
                if out == "overshot":
                    lo, hi = f2.grab_window()
                    log.warning(
                        f"pipeline: the chair overshot the grab's window "
                        f"({lo * 100:.1f}-{hi * 100:.1f} cm) to {b * 100:.1f} cm in: "
                        f"re-checking the move out from here"
                    )
                else:
                    log.info(
                        f"pipeline: the chair drove {b * 100:.1f} cm in: the move out from here"
                    )
                a._ui("grab_doing", PLOTTING)
                route = self._compute(
                    it, front, q0=np.asarray(v._arm.raw_joints(), float), chair_b=b
                )
                v._ctx.checkpoint()
                how = (
                    "planned after overshoot" if out == "overshot" else "planned after the drive-in"
                )
        if route.path is None:
            log.warning(f"pipeline: {item.item_id} refused, nothing moved: {route.why}")
            self._refuse(item, route.why, "1 out", route=route)
            if unfold_done_path is not None and hasattr(a, "_rewind_unfold"):
                a._rewind_unfold(unfold_done_path, "drive-in: rewind unfold (overshoot refused)")
            self._chair_back(f2, item)
            return None
        return_path = (
            _stitch_unfold_route(unfold_done_path, route.path)
            if unfold_done_path is not None
            else route.path
        )
        env = self.env(it, front, b)
        env.q_pre = np.asarray(route.path.q[-1], dtype=float) if route.at_pre_look else None
        env.measure = a.guard.measure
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
        self._start_views(it, front, env, route.path.q[-1])  # recovery's views, checked meanwhile
        a.guard.last_refused = ""
        t_send = time.monotonic()
        self.last = {
            "route": how,
            "press_to_motion_s": round(t_send - t_press, 3),
            "route_s": 0.0 if already_unfolded else round(float(route.path.t[-1]), 2),
            "at_pre_look": route.at_pre_look,
            "chair_in_m": round(b, 3),
        }
        if how.startswith("cached"):  # planned before the press: its rail on the feed at once
            self._preview(it, self._tool_points(route.path.q), RAIL)
        log.info(
            f"pipeline: Grab {item.item_id}: the move out ({how}) "
            + (
                "already complete at pre-look"
                if already_unfolded
                else f"sent {(t_send - t_press) * 1000:.0f} ms after the press, "
                f"{route.path.t[-1]:.1f} s long"
            )
        )
        move_grip = getattr(strat, "move_out_gripper", None)
        try:
            if not already_unfolded:
                try:
                    out = a._run_in(route.path, it, "grab: the move out", "line", gripper=move_grip)
                except EngineError:
                    if not a.guard.last_refused:
                        raise
                    log.warning(f"pipeline: refused, nothing moved: {a.guard.last_refused}")
                    self._refuse(item, a.guard.last_refused, "1 out: the body check", route=route)
                    if unfold_done_path is not None and hasattr(a, "_rewind_unfold"):
                        a._rewind_unfold(unfold_done_path, "drive-in: rewind unfold (refused)")
                    self._chair_back(f2, item)
                    return None
                if out == "exit":
                    self._back(return_path, "grab: back along the move out (Exit)")
                    self._chair_back(f2, item)
                    return {"ended": "exit", "why": "approach_exit"}
                if getattr(strat, "settle", True):
                    a._settle(getattr(strat, "settle_s", None))
            while th.is_alive():
                v._ctx.checkpoint()
                th.join(WARM_WAIT_S)
        except BaseException:
            if hasattr(strat, "stop_watch"):
                strat.stop_watch()
            raise
        if "error" in warm:
            log.warning(f"pipeline: {strat.route}'s warm failed ({warm['error']}): grasp warms")
        else:
            self.last["warm_s"] = round(warm.get("s", 0.0), 2)
        # 3: the strategy's grasp
        self._last_route_path = return_path
        held_front = v._front
        v._front = front  # as the arm sees it now (the grab's boxes, the way back)
        closed = {}
        clear = float(cfg.get("approach_retreat_clear_m", 0.10))
        p_tool0 = routes.tool_pose(v._arm)[:3, 3]
        early_drive = {}  # {"stop": Event, "thread": Thread, "odom0": (x,y,h), "p_tool": ndarray}

        def stop_early_drive(halt_base: bool = True) -> None:
            ev = early_drive.pop("stop", None)
            th_e = early_drive.pop("thread", None)
            if ev is not None:
                ev.set()
            if th_e is not None:
                th_e.join(0.3)
            if halt_base and ev is not None and a._base is not None:
                a._base.stop()

        def start_early_drive() -> None:
            if "thread" in early_drive or a._base is None or not a.p.base_enabled:
                return
            try:
                (x0, y0, h0), _ = a._odom_now()
                early_drive["odom0"] = (x0, y0, h0)
            except Exception:  # noqa: BLE001 -- _back_off falls back to its own odom anchor
                pass
            try:
                early_drive["p_tool"] = routes.tool_pose(v._arm)[:3, 3]
            except Exception:  # noqa: BLE001
                early_drive["p_tool"] = p_tool0
            stop_ev = threading.Event()
            early_drive["stop"] = stop_ev

            def forward_back():
                from .base_follow import BACK_RATE_HZ

                dt = 1.0 / BACK_RATE_HZ
                while not stop_ev.is_set():
                    if a._lost() or getattr(v._ctx, "cancelled", lambda: False)():
                        a._base.stop()
                        return
                    sample = io.stick()
                    sy = 0.0 if sample is None else float(sample[1])
                    if sy < -a.p.deadzone:
                        if not a.p.drive_limits:
                            v_cmd, _ = ap.stick_twist(0.0, sy, a._base.profile())
                            v_cmd = min(0.0, float(v_cmd))
                        else:
                            v_cmd = sy * a.p.base_speed
                        a._base.drive(v_cmd, 0.0)
                    else:
                        a._base.drive(0.0, 0.0)
                    stop_ev.wait(dt)

            th_e = threading.Thread(target=forward_back, name="early_backup", daemon=True)
            early_drive["thread"] = th_e
            th_e.start()
            log.info("pipeline: gripper closed -- reverse joystick live now")

        def on_closed(confirmed: bool = True):
            if "t" not in closed:
                closed["t"] = time.monotonic()
                # Do NOT launch _search_carry here: PyBullet/NumPy in a Python thread starves the
                # GIL past the 100 ms stream timeout on the raise stream right after close
                # (snorlax 12-09: 2/2 runs hit StreamClosed during raise). _back_off starts it
                # immediately once raise returns, still hidden behind the user's chair back-out.
                a._ui("show_backoff", max(0.0, ap.held_depth(front, p_tool0, it) + clear),
                      a._front_m(front), panel=False)  # fmt: skip
            if confirmed and not closed.get("confirmed"):
                closed["confirmed"] = True
                start_early_drive()

        def on_phase(phase, message):
            a._grab_phase(it, phase, message)
            self._phase_doing(phase, message)

        ctx = v._ctx
        gctx = _GrabCtx(
            ctx,
            on_phase,
            on_closed,
            lambda *p, **k: self._preview(it, *p, **k),
            lambda p_g, p_l=None, lbl="GRASP": a._ui("grab_target", p_g, p_l, lbl),
        )
        anchor = f2  # the chair's first drive (the drive-in's, else Adjust's): backs out to it
        tries = 0
        tally = self.tally()  # recovery.py: each automatic recovery at most once in this grab
        self._scan_front, self._viewed = held_front, None
        auto = bool(cfg.get("grab_recover_auto", True))
        try:
            from capability_engine.driver_state import ArmError, ControlTaken, EStopped
        except Exception:  # noqa: BLE001 -- unit tests stub capability_engine
            ArmError = type("_NoArmError", (Exception,), {})
            ControlTaken = EStopped = ()

        confirm_ceiling = False
        confirm_walls = False
        while True:
            tries += 1
            stop_early_drive(halt_base=True)
            early_drive.clear()
            closed.clear()  # a miss's close showed the back-off guide: the next close shows it
            grec = a.recorder()
            lines = []
            cfg_try = dict(cfg)
            if confirm_ceiling:
                cfg_try["_confirm_ceiling"] = True
            if confirm_walls:
                cfg_try["_confirm_walls"] = True

            def tee(msg, lines=lines):
                lines.append(msg)
                log.info(msg)

            try:
                with grec:
                    got = strat.grasp(it, front, cfg_try, v._arm, gctx, tee, env)
                stop_early_drive(halt_base=False)  # hand seamlessly into _back_off with no brake
                break
            except st.GrabRefused as exc:
                stop_early_drive(halt_base=True)
                failed, err = False, exc
                if a.moved(grec):
                    # Creep-in or backoff moved the arm before q_start: reverse back to pre-look
                    # so Retry never stacks another creep-in deeper into the fridge.
                    a._grab_stopped(it, grec, exc)
                log.warning(f"pipeline: the grab of {item.item_id} was refused: {exc}: the arm "
                            "holds at the pre-look")  # fmt: skip
            except (st.GrabFailed, EngineError, ArmError) as exc:
                stop_early_drive(halt_base=True)
                if isinstance(exc, ControlTaken | EStopped):
                    raise
                is_held = self._holding(exc, closed=closed, item=it)
                if isinstance(exc, EngineError) and getattr(exc, "error_code", "") != "grab_failed":
                    if not is_held:
                        raise
                if isinstance(exc, ArmError) and not is_held:
                    raise
                if not a.moved(grec) and not is_held:
                    raise
                failed, err = True, exc
                if not is_held:
                    a._grab_stopped(it, grec, exc)  # its own path reversed: back at the pre-look
                else:
                    log.warning(
                        f"pipeline: {item.item_id} already held when grasp stopped ({exc}): "
                        "holding safely to ask user before carrying home"
                    )
            except BaseException:
                stop_early_drive(halt_base=True)
                raise
            finally:
                if hasattr(strat, "stop_watch"):
                    strat.stop_watch()
            self._drop_carry()  # searched from a close that did not hold: not this carry
            reason = self._refuse(it, str(err), f"3 grasp (try {tries})", route=route, grec=grec,
                                  strat=strat, env=env, front=front, held=True, moved=failed,
                                  lines=lines)  # fmt: skip
            if failed and self._holding(err, closed=closed, item=it):  # item in fingers: ask carry
                ask_reason = replace(
                    reason,
                    line=f"holding {item.cls} ({reason.line}) — safe to continue and carry home?",
                )
                if self._hold(it, front, ask_reason, False, carry=True) == CARRY:
                    log.info(
                        f"pipeline: {item.item_id}: user confirmed Carry home after: {reason.line}"
                    )
                    got = {"executed": True, "carry_after_failure": str(err)}
                    break
                self._unview()
                self._back(return_path, "grab: back along the move out (the grab stopped)")
                v._front = held_front
                self._chair_back(anchor, item)
                io.warn(f"pipeline: the grab of {item.item_id} stopped: backed out to the look")
                return {"ended": "exit", "why": "grab_failed"}
            low_err = str(err).lower()
            ceiling_uncertain = any(
                k in low_err
                for k in ("ceiling", "room over", "headroom", "fridge_peering_top", "shelf_above")
            )
            body_hit = any(
                k in low_err
                for k in (
                    "person/",
                    "seat/",
                    "forearm/",
                    "forearm_0",
                    "lap_guard",
                    "arm_left_wall",
                    "body check",
                )
            )
            wall_uncertain = not body_hit and any(
                k in low_err
                for k in (
                    "left_wall",
                    "right_wall",
                    "left wall",
                    "right wall",
                    "back wall",
                    "fridge_peering_back",
                    "fridge_peering_door",
                    "cabinet_left",
                    "cabinet_right",
                    "wall",
                )
            )
            risk_shown = False
            if ceiling_uncertain and not confirm_ceiling:
                reason = replace(
                    reason,
                    line="Ceiling risk",
                )
            elif wall_uncertain and not confirm_walls:
                T_risk, risk_boxes, risk_label = self._wall_risk_overlay(
                    it, front, cfg_try, low_err, strat=strat
                )
                if T_risk is not None:
                    a._ui("grab_risk", T_risk, risk_boxes, risk_label)
                    risk_shown = True
                reason = replace(
                    reason,
                    line="Wall risk (red)",
                )
            cands = ()
            step = (
                self._recover(tally, it, front, b, reason, failed, strat, fwd)
                if (auto and not ceiling_uncertain and not wall_uncertain)
                else None
            )
            self.last["recovery"] = tally.to_dict()
            if step is not None:
                found_from = it
                it, front, b = step.it, step.front, step.b
                anchor = anchor or step.anchor
                v._front = front
                env = self.env(it, front, b)
                if step.retry:
                    self.last["retries"] = tries
                    if step.onto:
                        self._onto_found(found_from, it, front, strat, env)
                    continue
                reason, cands = step.reason or reason, step.candidates
            confirm_risk = (ceiling_uncertain and not confirm_ceiling) or (
                wall_uncertain and not confirm_walls
            )
            try:
                while True:
                    choice = self._hold(
                        it,
                        front,
                        reason,
                        anchor is not None or self._can_drive(),
                        pick=bool(cands),
                        confirm_risk=confirm_risk,
                    )
                    log.info(f"pipeline: {item.item_id}: {choice} (the grab held: {reason.line})")
                    if choice in (RETRY, CONTINUE) and ceiling_uncertain and not confirm_ceiling:
                        confirm_ceiling = True
                        choice = RETRY
                        log.info(
                            f"pipeline: {item.item_id}: user confirmed continuing past ceiling"
                        )
                        break
                    if choice in (RETRY, CONTINUE) and wall_uncertain and not confirm_walls:
                        confirm_walls = True
                        choice = RETRY
                        log.info(
                            f"pipeline: {item.item_id}: user confirmed continuing past wall risk"
                        )
                        break
                    if choice == CONTINUE:
                        choice = RETRY
                        break
                    if choice == PICK:
                        got_it = self._pick(it, front, cands, reason.line)
                        if got_it is None:
                            continue
                        found_from, it, choice = it, got_it, RETRY
                        env = self.env(it, front, b)
                        self._onto_found(found_from, it, front, strat, env)
                        break
                    if choice != ADJUST:
                        break
                    if risk_shown:
                        a._ui("grab_risk", None)
                        risk_shown = False
                    f3, out, db = self._adjust(it, fwd, reason)
                    if f3 is None:
                        reason = failures.explain(out, it.cls, "adjust", held=True)
                        continue
                    anchor = anchor or f3
                    if abs(db) > 1e-3:
                        d = -db * np.asarray(fwd, dtype=float)
                        front = ap.shifted_front(front, d)
                        it = replace(it, center=tuple(np.asarray(it.center, dtype=float) + d))
                        b += db
                        v._front = front
                        env = self.env(it, front, b)
                        log.info(f"pipeline: Adjust: the chair drove {db * 100:.1f} cm in "
                                 f"({b * 100:.1f} cm since the scan)")  # fmt: skip
                        self._onto_pre_look(it, front, strat, env, "Adjust")
                    if out == GRAB:
                        choice = RETRY
                        break
                    reason = replace(
                        reason,
                        line=f"Drove {db * 100:.0f} cm",
                    )
            finally:
                if risk_shown:
                    a._ui("grab_risk", None)
            if choice == RETRY:
                self.last["retries"] = tries
                continue
            # Back out: shelf view's note says why (the line without its choices)
            note = reason.line.split(":")[0]
            a._refused(reason.why, note[0].upper() + note[1:])
            self._unview()
            self._back(return_path, "grab: back along the move out (Back out)")
            v._front = held_front
            self._chair_back(anchor, item)
            if failed and self._holding(err):  # (the gripper closed since): home, as before
                io.warn(f"pipeline: the grab of {item.item_id} stopped: backed out to the look")
                return {"ended": "exit", "why": "grab_failed"}
            # the gripper empty and the arm back at the look: choose again (reviewer 12-09: going
            # home and starting over cost ~20 s)
            return {"ended": "back"}
        f2 = anchor
        got = dict(got or {})
        if got.get("executed") is False:  # grab_execute false: planned only, the arm stays
            return got
        on_closed(
            False
        )  # the grab ended holding it: the guide now if it was not shown at the close
        # 4: the stick to the user; home by itself once the chair is out
        self._early_backup = dict(early_drive)
        try:
            carried = self._back_off(it, front, fwd, f2, b, got)
        finally:
            self._early_backup = {}
        got.update(home_after=True, carried=carried, route_in="pipeline", pipeline=self.last)
        a._held = None if carried else item
        return got

    # ------------------------------------------------------------------ refusals and the hold

    def _refuse(self, item, why, step, route=None, grec=None, strat=None, env=None, front=None,
                held=False, moved=False, lines=()) -> failures.Reason:  # fmt: skip
        """A refusal or failure: its plain line (failures.explain) as the panel's note, at once;
        its bundle's state taken now and the files written in a thread (failures.write; reviewer-9:
        0.56 s before every recovery look; a failure there is logged, never raised). The bundle's
        directory is made first, so a recovery's notes (recovery.json) go beside it."""
        a = self.a
        reason = failures.explain(why, item.cls, step, held=held, moved=moved)
        if not held:
            a._refused(why, reason.line[0].upper() + reason.line[1:])
        self._bundle_dir = None
        try:
            d = failures.new_dir(item.item_id)
            write = self._bundle(item, reason, route, grec, strat, env, front, list(lines), d)
            self._bundle_dir = d
            a._log.warning(f"pipeline: {item.item_id}: {reason.line} [{reason.step}, "
                           f"{reason.check}] -- bundle {d}")  # fmt: skip
        except Exception as exc:  # noqa: BLE001 -- a debug record must not stop the grab
            a._log.warning(f"pipeline: {item.item_id}: {reason.line} (no bundle: {exc!r})")
            return reason
        log = a._log

        def writing():
            try:
                write()
            except Exception as exc:  # noqa: BLE001 -- a debug record must not stop the grab
                log.warning(f"pipeline: {item.item_id}: the bundle {d} not written ({exc!r})")

        prev = getattr(self, "_bundle_thread", None)
        if prev is not None:  # one writer at a time (the bundles' prune)
            prev.join(BUNDLE_WAIT_S)
        self._bundle_thread = threading.Thread(target=writing, name="bundle", daemon=True)
        self._bundle_thread.start()
        return reason

    def _bundle(self, item, reason, route, grec, strat, env, front, lines, d):
        """The bundle's state taken now; -> the call that writes it into `d` (failures.write)."""
        a, v = self.a, self.a._v
        arm = v._arm
        state = {"item": item.to_dict() if hasattr(item, "to_dict") else str(item)}
        try:
            state["joints"] = np.asarray(arm.raw_joints(), dtype=float)
            state["gripper"] = float(arm.gripper_state().position)
        except Exception as exc:  # noqa: BLE001
            state["joints_error"] = repr(exc)
        if a._base is not None:
            try:
                got = a._base.odometry()
                state["odometry"] = None if got is None else {"pose": got[0], "age_s": got[1]}
            except Exception as exc:  # noqa: BLE001
                state["odometry_error"] = repr(exc)
        state["pipeline"] = dict(self.last)
        paths = {}
        if route is not None and getattr(route, "path", None) is not None:
            paths["planned"] = {"t": route.path.t, "q": route.path.q, "how": "the move out"}
        if route is not None:
            paths["route_why"] = getattr(route, "why", "")
        if grec is not None:
            paths["attempted"] = [{"t": r[0], "q": r[1]} for r in grec.rec]
        sdata = None
        if strat is not None:
            sdata = strategy_data(strat, item, front if front is not None else v._front,
                                  a._cfg, env)  # fmt: skip
        wrist = None
        if env is not None:
            wrist = env.wrist.latest()
        dump = getattr(v, "_dump_model", None)
        scan = None
        if callable(dump):

            def scan(stem):
                dump(getattr(v, "_last_found", None) or [item], stem=stem)

        def write():
            return failures.write(item.item_id, reason, wrist=wrist, scan=scan, state=state,
                                  paths=paths, strategy=sdata, log_lines=lines, d=d)  # fmt: skip

        return write

    def _holding(self, exc, closed=None, item=None) -> bool:
        from .base_follow import GRIP_HOLDING

        # Can & food container strategies signal `closed` via ctx.gripper_closed() only after
        # actually closing on the item (a food container pre-opens to GRIP_OPEN=0.35 > GRIP_HOLDING
        # before view->pre-grasp, so position alone false-positives before any grasp happened).
        if closed is not None and not closed and item is not None and sg.route_of(item) != sg.CUP:
            return False
        try:
            pos = float(self.a._v._arm.gripper_state().position)
        except Exception:  # noqa: BLE001 -- unknown: as open (_grab_stopped's)
            return False
        return pos >= GRIP_HOLDING and sg.MISSED not in str(exc)

    def _can_drive(self) -> bool:
        a = self.a
        return a._base is not None and bool(a.p.base_enabled)

    def _wall_risk_overlay(self, item, front, cfg, low_err: str, strat=None):
        """Return (T_tool_S, risk_boxes, label) for the 3D red gripper collision composite."""
        from .obstacles import fridge_boxes, front_axes

        try:
            all_boxes = fridge_boxes(front, cfg)
            want = set()
            tag = "wall"
            if "left_wall" in low_err or "left wall" in low_err or "cabinet_left" in low_err:
                want.update(("fridge_peering_left_wall", "fridge_peering_cabinet_left"))
                tag = "left wall"
            if "right_wall" in low_err or "right wall" in low_err or "cabinet_right" in low_err:
                want.update(("fridge_peering_right_wall", "fridge_peering_cabinet_right"))
                tag = "right wall"
            if "back" in low_err:
                want.add("fridge_peering_back")
                tag = "back wall"
            if "door" in low_err:
                want.add("fridge_peering_door")
                tag = "door"
            if not want:
                want.update(sg.WALL_BOX_NAMES)
            risk_boxes = [b for b in all_boxes if b.get("name") in want]

            n, a, up = front_axes(front)
            route = sg.route_of(item)
            p_g = sg.grasp_point(item, front, cfg)
            if p_g is None:
                p_g = np.asarray(item.center, dtype=float)
            T = np.eye(4)
            if route == sg.CAN:
                tilt = math.radians(sg.CAN_TILT_DEG)
                z_ax = math.sin(tilt) * n - math.cos(tilt) * up
                z_ax /= max(float(np.linalg.norm(z_ax)), 1e-6)
                x_ax = a / max(float(np.linalg.norm(a)), 1e-6)
                y_ax = np.cross(z_ax, x_ax)
                y_ax /= max(float(np.linalg.norm(y_ax)), 1e-6)
                T[:3, :3] = np.column_stack([x_ax, y_ax, z_ax])
            elif route == sg.TAKE_OUT:
                # Prefer detected brim edge + brim_offset & tilted orientation when available
                last = getattr(strat, "last", None) if strat is not None else None
                if isinstance(last, dict) and last.get("brim_edge") is not None:
                    from .strategies import container as _cstrat

                    p_g = np.asarray(last["brim_edge"], dtype=float) + _cstrat.brim_offset(
                        front, cfg
                    )
                # Brim grasp: jaws open vertically (tool +X up, tool +Z into fridge, tilted down)
                tilt = math.radians(80.0)
                z_ax = math.cos(tilt) * n - math.sin(tilt) * up
                z_ax /= max(float(np.linalg.norm(z_ax)), 1e-6)
                x_ax = n - float(n @ z_ax) * z_ax
                if float(np.linalg.norm(x_ax)) < 1e-4:
                    x_ax = up
                x_ax /= max(float(np.linalg.norm(x_ax)), 1e-6)
                y_ax = np.cross(z_ax, x_ax)
                y_ax /= max(float(np.linalg.norm(y_ax)), 1e-6)
                T[:3, :3] = np.column_stack([x_ax, y_ax, z_ax])
            else:
                z_ax = n / max(float(np.linalg.norm(n)), 1e-6)
                x_ax = a / max(float(np.linalg.norm(a)), 1e-6)
                y_ax = np.cross(z_ax, x_ax)
                T[:3, :3] = np.column_stack([x_ax, y_ax, z_ax])
            T[:3, 3] = np.asarray(p_g, dtype=float)
            return T, risk_boxes, f"WALL RISK: {tag}"
        except Exception:  # noqa: BLE001 -- overlay must never interrupt hold
            return None, (), ""

    def _hold(self, item, front, reason, drive, pick=False, carry=False, confirm_risk=False) -> str:
        """The arm holds at the pre-look; the feed says why (reason.line) and the user chooses:
        RETRY (Retry, Grab, a tap on the item), CONTINUE (Continue anyway when confirm_risk),
        ADJUST (Adjust, the stick forward; `drive`: the chair is ours), BACK_OUT (Back out, Exit,
        the stick held sideways) or, with `pick` (a look found several), PICK (Pick on screen)."""
        from .base_follow import stopped

        a, v, io = self.a, self.a._v, self.a._io
        hold = ap.SideHold(a.p)
        name = item.cls.capitalize()
        primary = CONTINUE if confirm_risk else RETRY
        buttons = (primary, ADJUST, BACK_OUT) if drive else (primary, BACK_OUT)
        if pick:
            buttons = (PICK, *buttons)
        if carry:
            buttons = (CARRY, BACK_OUT)
        hints = ()
        panel_text = f"{reason.line[0].upper()}{reason.line[1:]}" if reason.line else "Stopped"
        if reason.drive_m and drive:
            d_front = a._front_m(front)
            if d_front is not None:
                a._ui("show_drive", d_front - reason.drive_m, d_front, panel=False)
        if hasattr(io, "tapped"):
            io.tapped()  # a tap before the hold is not a choice
        k = 0
        try:
            while True:
                v._ctx.checkpoint()
                why = a._lost()
                if why:
                    raise stopped(why)
                now = io.now()
                if k % HOLD_SHOW_EVERY == 0:
                    io.show(
                        Screen(
                            HELD,
                            title=name,
                            hints=hints,
                            message=panel_text,
                            countdown=hold.countdown(now),
                            buttons=buttons,
                            panel=panel_text,
                        )
                    )
                b = io.button()
                if b in (RETRY, CONTINUE, GRAB, CARRY):
                    if carry:
                        return CARRY
                    return CONTINUE if b == CONTINUE else RETRY
                if b == ADJUST and drive:
                    return ADJUST
                if b in (BACK_OUT, EXIT):
                    return BACK_OUT
                if b == PICK and pick:
                    return PICK
                tapped = io.tapped() if hasattr(io, "tapped") else None
                if tapped is not None and tapped == item.item_id:
                    return CARRY if carry else RETRY
                sample = io.stick()
                if hold.update(sample, now):
                    return BACK_OUT
                if drive and sample is not None and float(sample[1]) > a.p.deadzone:
                    return ADJUST
                if k % 100 == 0:
                    io.progress(HELD, 0.0, f"{item.item_id}: the grab held: {reason.line}")
                k += 1
                io.sleep(HOLD_DT_S)
        finally:
            a._ui("clear_guide")

    def _adjust(self, item, fwd, reason, goal=None):
        """Adjust: the stick drives the chair, the arm held at the pre-look and riding with it
        (the drive-in's ChairDrive and fences, up to `goal`, else the reason's drive or ADJUST_M,
        the drive guide shown). (drive, how it ended, b driven) or (None, why, 0) when it can't
        drive."""
        a = self.a
        if not self._can_drive():
            return None, "Adjust needs the chair (approach_chair off or the base not ours)", 0.0
        q = np.asarray(a._v._arm.raw_joints(), dtype=float)
        if goal is None:
            goal = max(float(reason.drive_m or 0.0), ADJUST_M) + routes.DIRECT_DRIVE_EXTRA_M
        f3, out = a._direct_drive(item, fwd, q, 0.0, goal=goal)
        if f3 is None:
            return None, out, 0.0
        return f3, out, float(f3.chair_progress())

    def _onto_found(self, before, it, front, strat, env) -> bool:
        """A recovery's retarget or pick took an item a look found: when it is more than
        recovery.MOVED_MIN_M from `before` (where the arm's pre-look was aimed), the arm onto its
        own pre-look (_onto_pre_look), so the grasp starts at its pre-grasp (the can:
        presolve_here, not #142's 9.8 s search). Found from a recovery's view: the grasp from
        there, as before (its checked way back kept for a Back out)."""
        if getattr(self, "_viewed", None) is not None:
            return False
        d = float(np.linalg.norm(np.asarray(it.center, dtype=float)
                                 - np.asarray(before.center, dtype=float)))  # fmt: skip
        if d <= rc.MOVED_MIN_M:
            return False
        return self._onto_pre_look(it, front, strat, env, f"found {d * 100:.1f} cm off")

    def _onto_pre_look(self, it, front, strat, env, why_here="Adjust") -> bool:
        """After the chair moved (Adjust) or a look found the item elsewhere (_onto_found:
        `why_here`), the arm onto the item's pre-look pose from where it is: a straight leg by the
        chain's local IK (routes.leg), checked and run as the move out's leg; the strategy warmed
        for its end meanwhile (the can's push and raise from there). False, logged, nothing
        moved, when there is no leg: the grasp then starts from here (the can: #142's own
        search)."""
        a, v, log = self.a, self.a._v, self.a._log
        T_B_S, _ = self._frames or self.frames()
        T_pre = strat.pre_look(it, front, a._cfg, env)
        q0 = np.asarray(v._arm.raw_joints(), dtype=float)
        path, why = routes.leg(v._level, v._T_cam_G, q0, T_B_S, T_pre, v._ctx.checkpoint)
        if path is None:
            log.info(f"pipeline: {why_here}: no leg onto the {it.cls}'s pre-look ({why})")
            return False
        env.q_pre = np.asarray(path.q[-1], dtype=float)
        self._preview(it, self._tool_points(path.q, T_B_S), RAIL)
        warm = threading.Thread(target=lambda: strat.warm(it, front, a._cfg, env), name="warm",
                                daemon=True)  # fmt: skip
        warm.start()
        log.info(f"pipeline: {why_here}: onto the {it.cls}'s pre-look, {path.t[-1]:.1f} s")
        try:
            a._run(path, f"grab: onto the pre-look ({why_here})", "line")
            while warm.is_alive():
                v._ctx.checkpoint()
                warm.join(WARM_WAIT_S)
        except BaseException:
            if hasattr(strat, "stop_watch"):
                strat.stop_watch()
            raise
        return True

    def _search_carry(self, item):
        """The carry home searched in a thread from where the arm is (the close): started once per
        close (_drop_carry forgets one); the carry blends its path in from where the raise left
        the arm (ApproachViews._carry_run)."""
        if getattr(self, "_carry_search", None) is not None:
            return
        found, stop = {}, threading.Event()

        route_path = getattr(self, "_last_route_path", None)

        def search():
            try:
                found["plan"] = self.a._carry_plan(item, stop=stop.is_set, route_path=route_path)
            except TypeError:  # unit tests with stand-in _carry_plan(item, stop=...)
                found["plan"] = self.a._carry_plan(item, stop=stop.is_set)

        th = threading.Thread(target=search, name="carry_search", daemon=True)
        th.start()
        self._carry_search = (th, found, stop)

    def _drop_carry(self):
        got, self._carry_search = getattr(self, "_carry_search", None), None
        if got is not None:
            got[2].set()

    def _back_off(self, item, front, fwd, f2, b, got) -> bool:
        a, v, log = self.a, self.a._v, self.a._log
        early = getattr(self, "_early_backup", None) or {}
        early_odom = early.get("odom0")
        early_p_tool = early.get("p_tool")
        self._search_carry(item)  # the close's, or now
        th, found, stop = self._carry_search
        self._carry_search = None

        def planned():
            th.join()
            return found.get("plan") or (None, "", 0.0, "no carry search")

        try:
            if a._base is not None and a.p.base_enabled:
                p_tool = (
                    np.asarray(early_p_tool, dtype=float)
                    if early_p_tool is not None
                    else routes.tool_pose(v._arm)[:3, 3]
                )
                clear = float(a._cfg["approach_retreat_clear_m"])
                anchor = f2
                b_start_override = None
                if anchor is None:
                    (x, y, h) = early_odom if early_odom is not None else a._odom_now()[0]
                    anchor = types.SimpleNamespace(odom0=(x, y, h), b0=0.0,
                                                   chair_progress=lambda: 0.0)  # fmt: skip
                    b_start_override = 0.0
                elif early_odom is not None:
                    x0, y0, h0 = anchor.odom0
                    fwd0 = np.array([math.cos(h0), math.sin(h0)])
                    b_start_override = anchor.b0 + float(
                        np.array([early_odom[0] - x0, early_odom[1] - y0]) @ fwd0
                    )

                def remaining(_b, d):
                    # Alex 12-09: once the user backs 20 cm from the grasp location, start the
                    # level-ish carry home immediately (never force backing past 20 cm).
                    return min(
                        0.20 - float(d),
                        ap.held_depth(ap.shifted_front(front, d * fwd), p_tool, item) + clear,
                    )

                t0 = time.monotonic()
                log.info(
                    f"pipeline: the stick is the user's: back up "
                    f"{max(0.0, remaining(0.0, 0.0)) * 100:.0f} cm and the arm goes home"
                )
                wb_kw = {}
                if getattr(a._wheels_back, "__func__", None) is type(a)._wheels_back:
                    wb_kw = {"b_start": b_start_override, "stop_on_done": False}
                b_out = a._wheels_back(
                    anchor,
                    item,
                    lambda bb, d: remaining(bb, d) <= 0.0,
                    front=front,
                    remaining=remaining,
                    **wb_kw,
                )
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
            if a._base is not None:
                a._base.stop()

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


def strategy_data(strat, item, front, cfg, env) -> dict:
    """What the strategy aimed at, for a failure's bundle: its pre-look pose, the can's centre and
    grasp point, the cup's handle as the scan placed it, the container's brim (its last
    detection) and whatever the strategy kept of its last grasp (`last`)."""
    out = {"route": strat.route, "item": item.to_dict() if hasattr(item, "to_dict") else None}

    def part(name, fn):
        try:
            out[name] = fn()
        except Exception as exc:  # noqa: BLE001 -- a debug record
            out[name + "_error"] = repr(exc)

    part("pre_look", lambda: strat.pre_look(item, front, cfg, env))
    if strat.route == sg.CAN:
        part("can_centre", lambda: sg.can_centre(item, front, cfg))
        part("can_point", lambda: sg.can_point(item, front, cfg))
    elif strat.route == sg.CUP:
        from . import cup_grab

        part("handle_scan", lambda: cup_grab.nominal_handle(item, front, cfg={**sg.PARAMS, **cfg}))
    last = getattr(strat, "last", None)
    if last:
        out["last"] = last
    if env is not None:
        out["scene_offset"] = env.scene_offset
        out["chair_b"] = env.chair_b
    return out
