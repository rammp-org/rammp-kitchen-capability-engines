"""The grab pipeline's automatic recovery at the pre-look (recovery.py has the decisions; this is
what the arm, the chair and the feed do for them). Pipeline inherits it (pipeline.py); a method
here reads the pipeline's `a` (ApproachViews), `_frames`, `env` and `_hold`/`_adjust`.

    _recover          after a refusal or a failure at the pre-look (the bundle already written):
                      recovery.kind_of's branch, each at most once in the grab (recovery.Tally)
    _recover_look     one wrist look (look_items: the scan's detect) and recovery.decide:
                      retarget (no press), Pick on screen, or a better view
    _recover_view     the view checked while the arm moved out (_start_views / _plan_views): one
                      move there, one look; the grasp from there, or back to the pre-look and hold
    _recover_drive    the chair's drive that makes the pre-grasp reachable: the drive-in (its
                      fences; the grasp starts by itself in its window) or back on the stick
    REGRASP           a miss (the gripper reopened, its path reversed): one look, one grasp more
    _pick             the candidates numbered on the live feed: a tap, or < > and ^, or Grab

Every decision is logged, written beside the failure's bundle (recovery.json) and shown in one
line (what happened, what the robot does about it). Stop is immediate: every loop checkpoints.
"""

from __future__ import annotations

import math
import threading
import time
import types
from dataclasses import replace

import numpy as np

from . import approach as ap
from . import failures, routes
from . import grab_progress as gp
from . import recovery as rc
from . import shelf_grab as sg
from .shelf_view import BACK_OUT, EXIT, GRAB, Screen

TRYING, REJECTED, ACCEPTED, RAIL = gp.TRYING, gp.REJECTED, gp.ACCEPTED, gp.RAIL
PLOTTING = gp.PLOTTING
RECOVERING = "recovering"  # recovery's screens (what happened, what the robot does about it)
PICKING = "picking"  # the pick on screen
VIEW_MAX_JOINT_DEG = 25.0  # a view move turns no joint further than this
VIEW_JOINT_SPEED_RAD_S = 0.8  # ... its fastest joint at most this on average
VIEW_MIN_S = 0.8
VIEW_WAIT_S = 3.0  # the views' check waited for at most this when a look needs one
DT_S = 0.05  # the pick's loop (buttons, stick, taps)
SHOW_EVERY = 4  # the pick's screen sent every this many ticks
POLL_S = 0.05  # the views' thread polled this often, a checkpoint between


# Sim-verified elbow-left / high-elbow IK seeds (2026-12-11) for right-side items where the
# straight-down demo corridor collides with person/lap. Used ONLY when the demo seed fails
# body check (zero behavior change on already-clear scenes).
ELBOW_LEFT_SEEDS = (
    np.array([0.45, -0.25, -2.15, -1.75, 1.05, 1.05, 0.55], dtype=float),
    np.array([0.70, -0.35, -1.75, -1.65, 1.35, 1.20, 0.30], dtype=float),
    np.array([0.95, -0.20, -1.40, -1.55, 1.55, 1.15, 0.10], dtype=float),
    np.array([0.55, 0.20, -2.20, -1.45, 1.00, 0.90, 0.70], dtype=float),
)
Q_ELBOW_LEFT_REST = np.array([0.85, -0.20, -1.75, -1.60, 1.20, 1.00, 0.40], dtype=float)


class Recovering:
    """The pipeline's recovery (the module's docstring)."""

    @staticmethod
    def tally() -> rc.Tally:
        return rc.Tally()

    def _plan_curobo_route(self, item, q0, T_B_S, T_pre, fwd, pace, checkpoint, front=None):
        """Fast single-shot cuRobo plan for Look-at -> Pre-look using the fridge obstacle model
        already loaded in cuRobo (~0.55 s vs ~1.5 s procedural Bezier). Returns a body-checked
        routes.Route on success, or None to fall back to routes.VARIANTS."""
        from . import body_layers, obstacles
        from . import geometry as geo
        from .base_follow import paced_path

        a, v = self.a, self.a._v
        log = a._log.info
        arm, lv = getattr(v, "_arm", None), getattr(v, "_level", None)
        T_cam_G = getattr(v, "_T_cam_G", None)
        plan_to_joints = getattr(arm, "plan_to_joints", None)
        plan_to_pose = getattr(arm, "plan_to_pose", None)
        if (
            lv is None
            or T_cam_G is None
            or (not callable(plan_to_joints) and not callable(plan_to_pose))
        ):
            return None

        q0 = np.asarray(q0, dtype=float)
        T_B_S = np.asarray(T_B_S, dtype=float)
        T_pre = np.asarray(T_pre, dtype=float)
        T_cam_G = np.asarray(T_cam_G, dtype=float)
        T_pre_B = T_B_S @ T_pre
        fwd_B = T_B_S[:3, :3] @ np.asarray(fwd, dtype=float)
        excess = (float(T_pre_B[0, 3]) - routes.COMFORT_REACH_X_M) / max(float(fwd_B[0]), 0.5)
        if excess > routes.DIRECT_DRIVE_MIN_M:
            return None  # out of comfort reach: let routes.plan trigger the chair drive-in

        t0 = time.monotonic()
        world = getattr(v, "_world", None)
        if world is not None and front is not None and hasattr(world, "push"):
            try:
                boxes = obstacles.fridge_boxes(front, a._cfg) + obstacles.curobo_guard_boxes(
                    front, a._cfg
                )
                ok_push = world.push(boxes, f"move out to {item.item_id}")
            except Exception as exc:  # noqa: BLE001 -- refuse cuRobo if world push failed
                log(f"route: cuRobo world push failed ({exc!r}); falling back to procedural route")
                return None
            if not ok_push:
                log("route: cuRobo did not take the fridge boxes; falling back to procedural route")
                return None

        # Build a height-matched demonstrated corridor seed (~3-5 ms pure NumPy) so cuRobo
        # warm-starts every trajopt slot on Alex's elbow-up trajectory class and enforces
        # conservative homotopy conservation (HOMOTOPY_VIOLATED on obstacle crossings).
        T_G_cam = geo.invert_transform(T_cam_G)
        q_comfort = q0 + routes._wrapped(routes.PROC_COMFORT_Q - q0)
        q_goal = None
        seed_q = None
        seed_label = ""
        try:
            demo_out = routes.Route(q0=q0, excess_m=excess)
            demo_out, demo_knots, _ = routes._plan_demo_ik(
                lv, T_cam_G, T_G_cam, q0, T_pre_B, demo_out, checkpoint
            )
            if len(demo_knots) >= 2:
                seed_q = np.asarray([q for _, q in demo_knots], dtype=float)
                if not demo_out.why:
                    q_goal = seed_q[-1].copy()
                    seed_label = "demo-seeded"
                else:
                    seed_label = "demo-corridor-seeded"
        except Exception:  # noqa: BLE001 -- fall back to local IK / unseeded cuRobo
            seed_q = None

        if (
            q_goal is None
            and hasattr(lv, "chain")
            and hasattr(lv, "T_ee_cam")
            and "goal" not in getattr(lv, "__dict__", {})
        ):
            ik_seeds = (seed_q[-1], q_comfort, q0) if seed_q is not None else (q_comfort, q0)
            for seed in ik_seeds:
                q_try, _ = lv.chain.ik(
                    T_pre_B @ T_G_cam,
                    seed,
                    lv.T_ee_cam,
                    q_rest=q_comfort,
                    rest_gain=routes.PROC_REST_GAIN,
                )
                if q_try is not None:
                    q_goal = q0 + routes._wrapped(np.asarray(q_try, dtype=float) - q0)
                    if seed_q is not None:
                        # Only append q_goal if it stays on the seed's IK branch; a branch jump
                        # would create a discontinuous seed_traj and trip HOMOTOPY_VIOLATED.
                        if float(np.max(np.abs(q_goal - seed_q[-1]))) < 0.8:
                            seed_q = np.vstack([seed_q, q_goal[None]])
                        else:
                            seed_q = None
                            seed_label = ""
                    break

        # If the demo/comfort goal is missing or hits person/lap/seat (common for right-side items
        # where the straight-down elbow swings over the lap), search our sim-verified elbow-left
        # seeds (~5 ms pure NumPy) so cuRobo receives a body-clear q_goal / preferred_joints.
        if (
            hasattr(lv, "chain")
            and hasattr(lv, "T_ee_cam")
            and "goal" not in getattr(lv, "__dict__", {})
        ):
            need_alt_seed = q_goal is None
            if not need_alt_seed and hasattr(a, "guard") and hasattr(a.guard, "measure"):
                try:
                    g_chk = a.guard.measure(np.asarray(q_goal, dtype=float)[None])
                    need_alt_seed = not bool(getattr(g_chk, "ok", True))
                except Exception:  # noqa: BLE001 -- keep demo goal if guard stub fails
                    need_alt_seed = False
            if need_alt_seed:
                best_alt = None
                q_rest = q0 + routes._wrapped(Q_ELBOW_LEFT_REST - q0)
                for q_sd_raw in ELBOW_LEFT_SEEDS:
                    q_sd = q0 + routes._wrapped(q_sd_raw - q0)
                    q_try, _ = lv.chain.ik(
                        T_pre_B @ T_G_cam,
                        q_sd,
                        lv.T_ee_cam,
                        q_rest=q_rest,
                        rest_gain=0.35,
                    )
                    if q_try is None:
                        continue
                    q_cand = q0 + routes._wrapped(np.asarray(q_try, dtype=float) - q0)
                    try:
                        chk = a.guard.measure(q_cand[None])
                    except Exception:  # noqa: BLE001
                        continue
                    score = (
                        1 if bool(getattr(chk, "ok", False)) else 0,
                        float(getattr(chk, "person_m", -1.0)),
                    )
                    if best_alt is None or score > best_alt[0]:
                        best_alt = (score, q_cand, chk)
                if best_alt is not None and best_alt[0][0] == 1:
                    q_goal = best_alt[1]
                    seed_q = None  # avoid HOMOTOPY_VIOLATED against old elbow-down demo corridor
                    seed_label = "elbow-left-seeded"
                    log(
                        f"route: switched cuRobo goal to elbow-left seed "
                        f"(person {best_alt[2].person_m * 100:.1f} cm)"
                    )

        # Never pass a truncated mid-corridor seed_traj that never reached T_pre to plan_to_pose:
        # its endpoint does not match T_pre and will distort IK / trip HOMOTOPY_VIOLATED.
        if q_goal is None:
            seed_q = None
            seed_label = ""

        def _call_retry(fn, *args, **kwargs):
            def _invoke():
                if not kwargs:
                    return fn(*args)
                try:
                    return fn(*args, **kwargs)
                except TypeError as exc:
                    if "unexpected keyword" not in str(exc):
                        raise
                    log(f"route: cuRobo stub lacks {list(kwargs)}; retrying unseeded")
                    return fn(*args)

            res = _invoke()
            waits = 0
            while (
                not getattr(res, "success", False)
                and "busy" in str(getattr(res, "message", "")).lower()
                and waits < 4
            ):
                checkpoint()
                waits += 1
                time.sleep(0.30)
                res = _invoke()
            return res

        plan = None
        how = ""
        seed_kw = {"seed_traj": seed_q} if seed_q is not None else {}
        if q_goal is not None and callable(plan_to_joints):
            checkpoint()
            plan = _call_retry(plan_to_joints, q_goal, q0, **seed_kw)
            how = f"plan_to_joints ({seed_label})" if seed_label else "plan_to_joints"
        if (plan is None or not getattr(plan, "success", False)) and callable(plan_to_pose):
            checkpoint()
            pose_kw = dict(seed_kw)
            pose_kw["preferred_joints"] = (
                seed_q[-1] if seed_q is not None else (q_goal if q_goal is not None else q_comfort)
            )
            plan = _call_retry(
                plan_to_pose, T_pre[:3, 3], geo.matrix_to_quat(T_pre[:3, :3]), q0, **pose_kw
            )
            how = f"plan_to_pose ({seed_label})" if seed_label else "plan_to_pose"
        if plan is None or not getattr(plan, "success", False):
            why = getattr(plan, "message", "no plan") if plan is not None else "no planner"
            log(f"route: cuRobo {how or 'plan'} declined ({why}); falling back to procedural route")
            return None

        q_raw = body_layers.unwrap(np.asarray(plan.q, dtype=float))
        if q_raw.ndim != 2 or len(q_raw) < 2:
            return None
        # Anchor start exactly on q0's continuous branch
        q_raw = q_raw + (q0 - q_raw[0] - routes._wrapped(q0 - q_raw[0]))
        pts_B = (lv.cameras(q_raw) @ T_cam_G)[:, :3, 3]
        seg_s = np.linalg.norm(np.diff(pts_B, axis=0), axis=1)
        seg_q = np.max(np.abs(np.diff(q_raw, axis=0)), axis=1)
        keep = np.r_[True, (seg_s > 1e-5) | (seg_q > 1e-5)]
        q_k = q_raw[keep]
        pts_k = pts_B[keep]
        if len(q_k) < 2:
            return None
        a_k = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts_k, axis=0), axis=1))]
        v_k, w_k = pace.limits(q_k, a_k, checkpoint=checkpoint)
        dt_k = np.maximum(
            np.diff(a_k) / v_k,
            np.max(np.abs(np.diff(q_k, axis=0)), axis=1) / w_k,
        )
        if float(np.sum(dt_k)) <= 1e-4:
            return None
        path = paced_path(q_k, np.r_[0.0, np.cumsum(dt_k)])
        checked = a.guard.measure(path.q, remember=True, checkpoint=checkpoint)
        dt = time.monotonic() - t0
        if not checked.ok:
            log(
                f"route: cuRobo {how} rejected by MoveGuard ({checked.why}) "
                f"in {dt:.2f} s; falling back"
            )
            return None
        log(
            f"route: cuRobo {how}: {float(a_k[-1]) * 100:.0f} cm ({len(q_k)} knots), "
            f"paced to {path.t[-1]:.1f} s (planned + checked in {dt:.2f} s)"
        )
        return routes.Route(
            q0=q0,
            path=path,
            excess_m=excess,
            at_pre_look=True,
            T_end=lv.cameras(q_k[-1:])[0] @ T_cam_G,
            knots=list(zip(a_k.tolist(), [q.copy() for q in q_k], strict=True)),
            length_m=float(a_k[-1]),
            checked=checked,
            seconds=dt,
            variant=f"curobo:{how}",
        )

    def _plan_checked(self, item, q0, T_B_S, T_pre, fwd, checkpoint, front=None, use_curobo=False):
        """(the move out to T_pre planned and body-checked (remembered by the guard), the variants
        refused before it [(name, why)]): when `use_curobo` is True, tries single-shot cuRobo with
        the fridge model first (~0.55 s), falling back to routes.VARIANTS if refused."""
        a, v = self.a, self.a._v
        log = a._log.info
        tried, first, spent = [], None, 0.0
        pace = routes.Pace.of(a._cfg, a.guard)
        n = len(routes.VARIANTS)
        guided = self._guided_points(q0, T_B_S, T_pre)  # what each variant follows (the feed)
        if use_curobo:
            checkpoint()
            self._preview(item, guided, TRYING, "path", 0, n + 1)
            curobo_route = self._plan_curobo_route(
                item, q0, T_B_S, T_pre, fwd, pace, checkpoint, front=front
            )
            if curobo_route is not None:
                self._preview(
                    item, self._tool_points(curobo_route.path.q, T_B_S), ACCEPTED, "path", 0, n + 1
                )
                return curobo_route, []
        for k, var in enumerate(routes.VARIANTS):
            checkpoint()
            self._preview(item, guided, TRYING, "path", k, n)
            # Never os.fork() in a multi-threaded CUDA/PyTorch/rclpy process (deadlock & CUDA
            # context corruption risk); run in-process with OPENBLAS_NUM_THREADS=1 instead.
            use_fork = False
            route = routes.plan(
                v._level,
                v._T_cam_G,
                q0,
                T_B_S,
                T_pre,
                fwd,
                checkpoint,
                log,
                pace,
                variant=var,
                fork=use_fork,
            )
            if route.path is not None:
                checkpoint()
                t0 = time.monotonic()
                route.checked = a.guard.measure(route.path.q, remember=True, checkpoint=checkpoint)
                route.seconds += time.monotonic() - t0
                if not route.checked.ok:
                    route.why = f"the move out: {route.checked.why}"
            spent += route.seconds
            route.tried, route.seconds = list(tried), spent
            first = first or route
            past = route.path is None and route.excess_m > routes.DIRECT_DRIVE_MIN_M
            if route.why:
                pts = guided if route.path is None else self._tool_points(route.path.q, T_B_S)
                self._preview(item, pts, REJECTED, "path", k, 1 if past else n, route.why)
            else:
                self._preview(item, self._tool_points(route.path.q, T_B_S), ACCEPTED, "path", k,
                              n)  # fmt: skip
            if not route.why or past:
                break
            tried.append((var.name, route.why))
            if k + 1 < len(routes.VARIANTS):
                log(f"route: {item.item_id}: {var.name}: {route.why}: trying "
                    f"{routes.VARIANTS[k + 1].name}")  # fmt: skip
        if route.why and route is not first:  # none passed: the first's reason, all tried
            route = replace(first, tried=tried, seconds=spent,
                            why=f"{first.why} (and {len(tried) - 1} other route(s))")  # fmt: skip
        return route, tried

    # ---- the candidates on the feed (reviewer-10 §2): read-only, a lock swap each

    def _preview(self, item, pts_S, state, what="path", k=0, n=0, reason="") -> None:
        """A candidate `item`'s grab is trying, on the feed (io.grab_preview, when the io has it;
        grab_progress.GrabTracker.preview): never raises, never changes what is planned."""
        fn = getattr(self.a._io, "grab_preview", None)
        if not callable(fn):
            return
        try:
            fn(pts_S, state, what, k, n, reason, getattr(item, "item_id", None))
        except Exception as exc:  # noqa: BLE001 -- a picture must not stop the grab
            self.a._log.warning(f"pipeline: the path preview failed ({exc!r})")

    def _tool_points(self, qs, T_B_S=None):
        """The tool's points (arm_mount) at up to gp.PREVIEW_PTS of the joint path `qs` (the
        chain's FK), or None (no chain, no frames)."""
        v = self.a._v
        lv, T_cam_G = getattr(v, "_level", None), getattr(v, "_T_cam_G", None)
        try:
            if T_B_S is None:
                T_B_S = (getattr(self, "_frames", None) or self.frames())[0]
            q = np.asarray(qs, dtype=float)
            if lv is None or T_cam_G is None or q.ndim != 2 or len(q) < 2:
                return None
            idx = np.unique(np.round(np.linspace(0, len(q) - 1, gp.PREVIEW_PTS)).astype(int))
            T = lv.cameras(q[idx]) @ np.asarray(T_cam_G, dtype=float)
            p = T[:, :3, 3] - np.asarray(T_B_S, dtype=float)[:3, 3]
            return p @ np.asarray(T_B_S, dtype=float)[:3, :3]  # B -> S: R^T (p - t)
        except Exception:  # noqa: BLE001 -- no picture
            return None

    def _phase_doing(self, phase, message) -> None:
        """A strategy's progress phase as the pill's label (grab_progress.phase_label: "Planning
        handle grasp…" while the arm is still, nothing once it moves)."""
        got = gp.phase_label(phase, message)
        if got is not None:
            self.a._ui("grab_doing", *got)

    def _looking(self, on: bool) -> None:
        """The strategy's own wrist look (ScannerWrist.segment) on the feed: what it looks for
        (gp.LOOK_LABELS by the grab's route) and the scan line while SAM 3 runs."""
        if on:
            label = gp.LOOK_LABELS.get(getattr(self, "_look_route", None), "Looking…")
            self.a._ui("grab_doing", label, True)
        else:
            self.a._ui("grab_doing", "")

    def _badge(self, item, route) -> None:
        """P5(b): the route cache found `item` past the guided route's reach: "drive +N cm" on its
        label before Grab is pressed (grab_progress.drive_badge); else no badge."""
        past = route is not None and route.path is None and (
            route.excess_m > routes.DIRECT_DRIVE_MIN_M)  # fmt: skip
        self.a._ui("route_badge", item.item_id, gp.drive_badge(route.excess_m) if past else "")

    def _guided_points(self, q0, T_B_S, T_pre):
        """The tool's way along the guided route (routes.DIRECT_PATH_Q, which every variant
        follows) from q0 to the pre-look pose T_pre (arm_mount), for the feed while a variant is
        being planned; None without the chain."""
        try:
            guided = np.asarray(routes.DIRECT_PATH_Q, dtype=float)
            pts = self._tool_points(np.vstack([np.asarray(q0, dtype=float)[None], guided]), T_B_S)
            if pts is None:
                return None
            end = np.asarray(T_pre, dtype=float)[:3, 3]
            pts = pts[: max(2, int(np.argmin(np.linalg.norm(pts - end, axis=1))) + 1)]
            return np.vstack([pts, end])
        except Exception:  # noqa: BLE001 -- no picture
            return None

    def _recover(self, tally, it, front, b, reason, failed, strat, fwd):
        """The automatic recovery for a refusal or failure at the pre-look (recovery.py's
        branches; each at most once in this grab: `tally`), before the hold. None: hold at once;
        else a _Step: retry (the grasp again on step.it, with step.front and step.b, no press) or
        hold with step.reason (and step.candidates for Pick on screen)."""
        self._tally = tally  # _unview counts its move in it
        kind = rc.kind_of(reason, failed)
        if kind is None:
            return None
        g = _Step(it=it, front=front, b=b)
        if kind == rc.REGRASP:
            if not tally.take(rc.REGRASP):
                return None
            self._decided(tally, it, rc.REGRASP, "grasp once more", rc.line(rc.REGRASP, it.cls))
            if tally.take(rc.LOOK):  # its path was reversed: look from where the grasp started
                dec = self._look(tally, it, front, strat)
                if dec.kind == rc.RETARGET:
                    g.it = dec.item
            g.retry = True
            return g
        if kind == rc.DRIVE:
            return self._recover_drive(tally, g, reason, strat, fwd)
        return self._recover_look(tally, g, reason, strat)

    def _decided(self, tally, it, branch, what, line, show=True) -> None:
        """A recovery's decision: logged, in the tally, beside the failure's bundle
        (recovery.json) and, `show`, on the feed and the panel at once (the arm goes on)."""
        a = self.a
        tally.note(branch, what, line)
        a._log.info(f"pipeline: {it.item_id}: recovery {branch}: {what} ({line})")
        d = getattr(self, "_bundle_dir", None)
        if d:
            try:
                failures.note(d, "recovery.json", {"item": it.item_id, **tally.to_dict()})
            except Exception as exc:  # noqa: BLE001 -- a debug record must not stop the grab
                a._log.warning(f"pipeline: recovery not written to the bundle ({exc!r})")
        if show:
            text = line[0].upper() + line[1:]
            a._io.show(Screen(RECOVERING, title=it.cls.capitalize(), message="", panel=text))

    def _recover_look(self, tally, g, reason, strat):
        """LOOK: one wrist look where the item should be; RETARGET the one candidate (moved more
        than MOVED_MIN_M, in reach): the grasp again on it; several: Pick on screen; none, or
        there but the strategy's own look failed: a better view (_recover_view)."""
        it = g.it
        if not tally.take(rc.LOOK):
            return self._recover_view(tally, g, reason, strat)
        dec = self._look(tally, it, g.front, strat)
        if dec.kind == rc.RETARGET and dec.moved_m > rc.MOVED_MIN_M:
            return self._retarget(tally, g, dec)
        if dec.kind == rc.PICK:
            return self._offer_pick(tally, g, dec)
        return self._recover_view(tally, g, reason, strat)

    def _recover_view(self, tally, g, reason, strat):
        """VIEW: the wrist camera to the view checked while the arm moved out, one look from
        there; RETARGET: the grasp from there; several: Pick on screen from there; none: back to
        the pre-look and hold."""
        it = g.it
        if not tally.take(rc.VIEW):
            return None
        plan = self._view_plan(it)
        if plan is None:
            self._decided(tally, it, rc.VIEW, "no view", f"no better view checked "
                          f"({getattr(self, '_views_why', '') or 'none'})", show=False)  # fmt: skip
            return None
        self._decided(tally, it, rc.VIEW, f"to the {plan.view.name} view",
                      rc.line(rc.VIEW, it.cls, name=f"the {plan.view.name}"))  # fmt: skip
        self._goto_view(plan)
        tally.moves += 1
        dec = self._look(tally, it, g.front, strat)
        if dec.kind == rc.RETARGET:
            return self._retarget(tally, g, dec)
        if dec.kind == rc.PICK:
            return self._offer_pick(tally, g, dec)
        self._unview()
        why = f"the {it.cls} isn't seen from the pre-look or the {plan.view.name} view"
        g.reason = failures.explain(why + " (the last look)", it.cls, "recovery: view", held=True)
        return g

    def _retarget(self, tally, g, dec):
        """The one candidate as the item: the grasp again on it when it is in reach (sg.can_reach,
        the geometry the Grab button checks); else hold with Retry on it."""
        a = self.a
        ok, why = sg.can_reach(dec.item, g.front, a._cfg, self.env(dec.item, g.front, g.b).above)
        g.it = dec.item
        if not ok:
            self._decided(tally, dec.item, rc.LOOK, "found, out of reach", why, show=False)
            g.reason = failures.explain(why, dec.item.cls, "recovery: retarget", held=True)
            return g
        self._decided(tally, dec.item, rc.LOOK, f"retarget {dec.moved_m * 100:.1f} cm",
                      rc.line(rc.RETARGET, dec.item.cls, cm=dec.moved_m * 100),
                      show=dec.moved_m > rc.MOVED_MIN_M)  # fmt: skip
        g.retry = g.onto = True
        return g

    def _offer_pick(self, tally, g, dec):
        """Several candidates: numbered on the live feed at once (_pick); the one picked is grabbed
        (no press); none picked: hold with Pick on screen among the choices."""
        it = g.it
        if not tally.take(rc.PICK):
            return None
        cands = tuple(
            replace(rc.as_item(it, c), item_id=f"{it.item_id}#{k + 1}")
            for k, c in enumerate(rc.left_to_right(g.front, dec.candidates))
        )
        line = rc.line(rc.PICK, it.cls, n=len(cands))
        self._decided(tally, it, rc.PICK, f"{len(cands)} candidates", line, show=False)
        got = self._pick(it, g.front, cands, line)
        if got is not None:
            g.it, g.retry, g.onto = got, True, True
            return g
        self._unview()
        g.candidates = cands
        g.reason = failures.explain(f"{dec.why} (the last look)", it.cls, "recovery: pick",
                                    held=True)  # fmt: skip
        g.reason = replace(g.reason, line=f"{line}, or Retry, Adjust or Back out")
        return g

    def _recover_drive(self, tally, g, reason, strat, fwd):
        """DRIVE: the chair's drive that makes the pre-grasp reachable (the reason's, else the
        strategy's feasibility searched nearest 0: _drive_need); forward by the drive-in (its
        fences; the grasp starts by itself in its window), back by the stick (_wheels_back) to the
        distance; then the grasp again with no press. No chair, no drive found: hold."""
        it = g.it
        if not self._can_drive() or not tally.take(rc.DRIVE):
            return None
        # the reason's own distance only when it measured one (the route's excess); else the
        # strategy's reach model searched (never a guessed drive with no press)
        need = reason.drive_m if "past the guided" in reason.why else None
        if need is None:
            need, why = self._drive_need(it, g.front, g.b, strat, fwd)
            if need is None or abs(need) < 0.01:
                self._decided(tally, it, rc.DRIVE, "no drive helps", why or "reachable from "
                              "here by the model", show=False)  # fmt: skip
                return None
        self._decided(tally, it, rc.DRIVE, f"drive {need * 100:+.0f} cm",
                      rc.line(rc.DRIVE, it.cls, b=need))  # fmt: skip
        tally.drives += 1
        if need > 0:
            f3, out, db = self._adjust(it, fwd, reason, goal=need + routes.DIRECT_DRIVE_EXTRA_M)
            if f3 is None:
                g.reason = failures.explain(out, it.cls, "recovery: drive", held=True)
                return g
            g.anchor = f3
        else:
            db, out = self._drive_back(it, g.front, -need), GRAB
        self._driven(g, db, fwd)
        if out == GRAB:
            g.retry = True
            return g
        g.reason = replace(reason, line=f"the chair drove {db * 100:.0f} cm: Retry, Adjust or "
                           "Back out")  # fmt: skip
        return g

    def _driven(self, g, db, fwd) -> None:
        """The item and the front as the arm sees them after the chair drove db (m, + in)."""
        if abs(db) <= 1e-3:
            return
        d = -db * np.asarray(fwd, dtype=float)
        g.front = ap.shifted_front(g.front, d)
        g.it = replace(g.it, center=tuple(np.asarray(g.it.center, dtype=float) + d))
        g.b += db
        self.a._log.info(f"pipeline: recovery: the chair drove {db * 100:.1f} cm "
                         f"({g.b * 100:.1f} cm since the scan)")  # fmt: skip

    def _drive_need(self, item, front, b, strat, fwd):
        """(the drive b nearest 0 at which the strategy's feasible_at says its pre-grasp is
        reachable, recovery.drive_search within approach.chair_room's room, why) or (None, why);
        a strategy without feasible_at: (None, why)."""
        a = self.a
        feas = getattr(strat, "feasible_at", None)
        if feas is None:
            return None, f"the {strat.route} grab has no reach model to search a drive with"
        room, _ = ap.chair_room(front, a._cfg, fwd, a.p)

        def feasible(bb):
            d = -bb * np.asarray(fwd, dtype=float)
            f = ap.shifted_front(front, d)
            i = replace(item, center=tuple(np.asarray(item.center, dtype=float) + d))
            return feas(i, f, a._cfg, self.env(i, f, b + bb))

        got, why, tried = rc.drive_search(feasible, room, checkpoint=a._v._ctx.checkpoint)
        a._log.info(f"pipeline: recovery: the drive searched {tried}: "
                    + ("none" if got is None else f"{got * 100:+.0f} cm"))  # fmt: skip
        return got, why

    def _drive_back(self, item, front, dist) -> float:
        """The chair backed `dist` (m) on the stick (ApproachViews._wheels_back, the back-off
        guide showing what is left); the arm held. -> the chair's drive (negative)."""
        a = self.a
        (x, y, h), _ = a._odom_now()
        f = types.SimpleNamespace(odom0=(x, y, h), b0=0.0, chair_progress=lambda: 0.0)
        return float(a._wheels_back(f, item, lambda bb, d: d >= dist - 0.005, front=front,
                                    remaining=lambda bb, d: max(0.0, dist - d)))  # fmt: skip

    # ---- the look and the pick

    def look_items(self, front):
        """(the items one wrist detect finds where the arm is, '') or (None, why): the scan's
        Scanner.detect_parts in `front` (as the arm sees it now), merged as the scan merges, the
        cups marked with their blue handle (handle_label.mark). `looker(front)` instead when set
        (tests)."""
        looker = getattr(self, "looker", None)
        if looker is not None:
            return looker(front)
        from . import handle_label
        from . import items as itm

        sc = getattr(self.a._v, "_scanner", None)
        if sc is None:
            return None, "no wrist camera"
        held = sc._front
        sc._front = front
        try:
            whole, cut, why, still = sc.detect_parts()
        finally:
            sc._front = held
        if whole is None:
            return None, why or "no detection"
        found = itm.merge(whole + cut, sc.merge_m)
        if still is not None:
            from .shelf_io import image_array

            found = handle_label.mark(found, [still], front, image_array, self.a._log.info)
        return found, ""

    def _others(self, item, front):
        """The scan's other items as the arm sees them now (moved with the chair)."""
        v = self.a._v
        scan = getattr(self, "_scan_front", None) or front
        d = np.asarray(front["origin"], dtype=float) - np.asarray(scan["origin"], dtype=float)
        out = []
        for o in getattr(v, "_last_found", None) or ():
            if o.item_id != item.item_id:
                out.append(replace(o, center=tuple(np.asarray(o.center, dtype=float) + d)))
        return out

    def _look(self, tally, item, front, strat) -> rc.Decision:
        """One look (look_items) and its decision (recovery.decide), logged and counted."""
        a = self.a
        a._v._ctx.checkpoint()
        t0 = time.monotonic()
        a._ui("grab_doing", gp.RECHECKING, True)  # the pill and the scan line while it looks
        try:
            found, why = self.look_items(front)
        finally:
            a._ui("grab_doing", "")
        tally.looks += 1
        if found is None:
            dec = rc.Decision(rc.NONE, why=f"no look: {why}")
        else:
            dec = rc.decide(item, found, self._others(item, front),
                            float(a._cfg.get("grab_refine_tol_m", 0.05)),
                            handle_first=strat.route == sg.CUP)  # fmt: skip
        a._log.info(f"pipeline: {item.item_id}: recovery's look ({time.monotonic() - t0:.1f} s): "
                    f"{dec.kind}: {dec.why}")  # fmt: skip
        return dec

    def _pick(self, item, front, cands, line):
        """Pick on screen: the candidates (their own ids) numbered left to right on the live feed;
        a tap on one, or the stick (< > to choose, ^ to grab it) or Grab picks it -> the candidate
        as the item (`item`'s id).
        None: Back out, Exit, the stick held at an end or pulled back (to the hold's choices).
        Stop cancels; losing SHARED stops."""
        from .base_follow import stopped
        from .gestures import DOWN, LEFT, RIGHT, UP, StickInput

        a, v, io = self.a, self.a._v, self.a._io
        if not cands:
            return None
        ids = [c.item_id for c in cands]
        labels = tuple((c.item_id, str(k + 1)) for k, c in enumerate(cands))
        sel, k = 0, 0
        stick = StickInput()
        stick.disarm()  # a stick held from the hold does not pick
        if hasattr(io, "tapped"):
            io.tapped()  # a tap before the pick is not a choice
        name = item.cls.capitalize()
        while True:
            v._ctx.checkpoint()
            why = a._lost()
            if why:
                raise stopped(why)
            now = io.now()
            if k % SHOW_EVERY == 0:
                io.show(
                    Screen(
                        PICKING,
                        items=tuple(cands),
                        selected=ids[sel],
                        labels=labels,
                        title=name,
                        message="",
                        hints=(),
                        buttons=(GRAB, BACK_OUT),
                        panel="Tap one",
                    )
                )
            b = io.button()
            if b == GRAB:
                return rc.as_item(item, cands[sel])
            if b in (BACK_OUT, EXIT):
                return None
            tapped = io.tapped() if hasattr(io, "tapped") else None
            if tapped in ids:
                return rc.as_item(item, cands[ids.index(tapped)])
            n, at = len(ids), sel
            ev = stick.update(io.stick(), now, lambda d, at=at, n=n: d in (UP, DOWN)
                              or (d == LEFT and at > 0) or (d == RIGHT and at < n - 1))  # fmt: skip
            if ev is not None:
                if ev.kind == "exit" or ev.direction == DOWN:
                    return None
                if ev.direction == UP:
                    return rc.as_item(item, cands[sel])
                sel += 1 if ev.direction == RIGHT else -1
                k = -1
            k += 1
            io.sleep(DT_S)

    # ---- the views (checked while the arm moves out)

    def _start_views(self, item, front, env, q_pre) -> None:
        """The recovery's views for `item` from the pre-look joints q_pre (recovery.rank_views),
        the best path-checked, in a thread (nothing moves): _view_plan takes the answer."""
        self._views, self._views_why = None, ""
        if not bool(self.a._cfg.get("grab_recover_auto", True)):
            self._views_thread = None
            return
        done = threading.Event()

        def run():
            try:
                self._views, self._views_why = self._plan_views(item, front, env, q_pre)
            except Exception as exc:  # noqa: BLE001 -- no view: the look holds instead
                self._views, self._views_why = None, repr(exc)
            finally:
                done.set()

        self._views_done = done
        self._views_thread = threading.Thread(target=run, name="views", daemon=True)
        self._views_thread.start()

    def _view_plan(self, item):
        """The checked view for `item` (waited for, VIEW_WAIT_S at most, with checkpoints)."""
        th = getattr(self, "_views_thread", None)
        if th is None:
            return None
        t_end = time.monotonic() + VIEW_WAIT_S
        while not self._views_done.wait(POLL_S):
            self.a._v._ctx.checkpoint()
            if time.monotonic() > t_end:
                self._views_why = "its check took too long"
                return None
        plan = self._views
        return plan if plan is not None and plan.item_id == item.item_id else None

    def _plan_views(self, item, front, env, q_pre):
        """(the first of the best recovery.VIEW_KEEP views whose move from q_pre (the arm chain's
        local IK, J1 held first, no joint past VIEW_MAX_JOINT_DEG, min-jerk) keeps the tool's
        cylinder level.CLEAR_M from the fridge, the shelves and the items (no nearer than the
        pre-look already is) and passes the body check both ways (remembered), as a _ViewPlan;
        '') or (None, why)."""
        from . import geometry as geo
        from . import level as lvl
        from . import twitch as tw
        from .base_follow import JointPath
        from .obstacles import fridge_boxes

        a, v = self.a, self.a._v
        lv, cfg = getattr(v, "_level", None), a._cfg
        if lv is None or self._frames is None:
            return None, "no arm chain"
        T_B_S = np.asarray(self._frames[0], dtype=float)
        q_pre = np.asarray(q_pre, dtype=float)
        T_S_cam0 = geo.invert_transform(T_B_S) @ lv.cameras(q_pre[None])[0]
        frame = env.wrist.latest() if env is not None else None
        K = None if frame is None else frame.K
        wh = None if frame is None or frame.color is None else frame.color.shape[1::-1]
        others = self._others(item, front)
        views, here = rc.rank_views(item, front, T_S_cam0, K, wh, env.above,
                                    float(cfg.get("grab_shelf_thickness_m", 0.02)),
                                    float(cfg.get("obstacle_wall_m", 0.0)), others)  # fmt: skip
        a._log.info(f"pipeline: recovery's views for {item.item_id}: the pre-look sees "
                    f"{here.score:.2f}{' (' + here.why + ')' if here.why else ''}; "
                    + (", ".join(f"{w.name} {w.score:.2f}" for w in views) or "none better"),
                    )  # fmt: skip
        boxes = fridge_boxes(front, cfg) + sg.shelf_boxes(item, front, cfg, env.above)
        boxes += [_item_box(o, front) for o in [item, *others]]
        boxes = boxes_in(T_B_S, boxes)
        c0, _ = lv.clearance(q_pre, boxes)
        need = min(lvl.CLEAR_M, c0)
        whys = []
        for view in views[: rc.VIEW_KEEP]:
            T_B_cam = T_B_S @ view.T_S_cam
            for name, q_goal in lv.goals(T_B_cam, q_pre):
                change = float(np.degrees(np.max(np.abs(q_goal - q_pre))))
                if change > VIEW_MAX_JOINT_DEG:
                    whys.append(f"{view.name}: {name} turns a joint {change:.0f} deg")
                    continue
                dur = max(VIEW_MIN_S, math.radians(change) / VIEW_JOINT_SPEED_RAD_S)
                paths = []
                for q0, q1 in ((q_pre, q_goal), (q_goal, q_pre)):
                    pts = tw.min_jerk(q0, q1, dur)
                    cols = (np.array([p[j] for p in pts]) for j in range(3))
                    paths.append(JointPath(True, "", *cols))
                c, where = lv.clearance(paths[0].q, boxes)
                if c < need - 1e-4:
                    whys.append(f"{view.name}: the tool {c * 100:.1f} cm from {where}")
                    continue
                body = [a.guard.measure(p.q, remember=True) for p in paths]
                if not all(x.ok for x in body):
                    whys.append(f"{view.name}: " + next(x.why for x in body if not x.ok))
                    continue
                return _ViewPlan(item.item_id, view, paths[0], paths[1], q_goal), ""
        return None, "; ".join(whys[:3]) or "no view expected to see it better"

    def _goto_view(self, plan) -> None:
        from . import arm_views as av

        a = self.a
        q_now = np.asarray(a._v._arm.raw_joints(), dtype=float)
        a._run(av.same_turn(plan.there, q_now), f"recovery: to the {plan.view.name} view", "view")
        a._settle()
        self._viewed = plan

    def _unview(self) -> bool:
        """Back from a recovery's view to the pre-look (its checked way back), when the arm is
        at the view; True when it moved."""
        from . import arm_views as av

        plan, self._viewed = getattr(self, "_viewed", None), None
        if plan is None:
            return False
        a = self.a
        q_now = np.asarray(a._v._arm.raw_joints(), dtype=float)
        if float(np.max(np.abs(routes._wrapped(q_now - plan.q_view)))) > routes.START_TOL_RAD:
            a._log.info("pipeline: recovery: the arm is not at the view: no way back from it")
            return False
        a._run(av.same_turn(plan.back, q_now), f"recovery: back from the {plan.view.name} view",
               "view")  # fmt: skip
        tally = getattr(self, "_tally", None)
        if tally is not None:
            tally.moves += 1
            self.last["recovery"] = tally.to_dict()
        return True


class _Step:
    """A recovery's answer (Pipeline._recover): `retry` the grasp again with no press, else hold
    with `reason` (None: the failure's) and `candidates` for Pick on screen; the item, the front
    and the chair's drive as the arm sees them after it. `onto`: the item is one a look found (a
    retarget, a pick): the arm onto its pre-look before the grasp (Pipeline._onto_found)."""

    def __init__(self, it, front, b):
        self.it, self.front, self.b = it, front, float(b)
        self.retry, self.reason, self.candidates, self.anchor = False, None, (), None
        self.onto = False


class _ViewPlan:
    """A checked view: the item's id, the recovery.View, the move there and back (JointPaths)
    and the joints at the view."""

    def __init__(self, item_id, view, there, back, q_view):
        self.item_id, self.view, self.there, self.back = item_id, view, there, back
        self.q_view = np.asarray(q_view, dtype=float)


def _item_box(item, front) -> dict:
    """An item's 3D box as an obstacle box (obstacles' format), in the front's axes."""
    from .obstacles import _box, front_axes

    return _box(f"item_{item.item_id}", item.center, np.column_stack(front_axes(front)),
                item.size)  # fmt: skip


def boxes_in(T_B_S, boxes) -> list:
    """Obstacle boxes (arm_mount, S) in the arm chain's base frame B (level.Level's)."""
    from . import kin
    from .obstacles import rpy_deg

    T = np.asarray(T_B_S, dtype=float)
    out = []
    for bx in boxes:
        R = T[:3, :3] @ kin.rot_xyz(np.radians(bx["rpy_deg"]))
        p = T[:3, :3] @ np.asarray(bx["position"], dtype=float) + T[:3, 3]
        out.append({**bx, "position": p.tolist(), "rpy_deg": list(rpy_deg(R))})
    return out
