"""Every arm move of shelf view's session with the approach: checked against the chair and its
user before it runs, and logged so a run can be replayed (chair 12-08, run a5edf33: an aim move
planned by cuRobo's own IK from a folded arm came "really close to Chris's space").

    MoveGuard   check(q_path, label, kind): body_layers.check_path on the whole joint path (its
                free-spinning joints the short way from point to point, as the driver turns
                them), at least PERSON_CLEAR_M from the person's boxes, SEAT_CLEAR_M from the
                padded seat and body_layers.forearm_need from the user's forearm
                (approach_forearm_box_m: approach_forearm_goal_min_m, or a start nearer than
                that less 5 mm); refused (MoveRefused, nothing sent; last_refused why)
                otherwise. Every move is logged once: its kind (line, aim, plan, back-out, stream,
                ...), label, start and end joints (rad), its points and its least distances to the
                person and the user's forearm. A stream's joints are not known before it runs
                (#142's push and raise): it opens only on a permit, given by a check of its
                predicted joints (kind "stream"); its start and end joints are logged when it
                closes.
    GuardedArm  the RammpArm as shelf view's session uses it with approach_enabled (base_follow's
                ApproachViews swaps it into the views it wraps: the look-at, the pan twitches, the
                approach, the grab and home): execute_joint_trajectory checked first;
                go_to_joint_config runs the plan cuRobo made for that goal (shelf_grab.pick_pre's,
                else a new plan_to_joints), checked, by execute_joint_trajectory; go_to_ee_pose(s),
                go_to_joint_configs, go_to_preset and move_joints refused (the driver plans those
                unseen, and a pose goal is cuRobo's free IK); a plan_to_pose plan (its goal from
                cuRobo's IK) is checked like any other trajectory, whole, as it is sent, and
                logged "(cuRobo IK goal, checked)": nothing moves unchecked (twin 64df8af: every
                local-IK look-at goal swung J1 toward the armrest; c904d3b's, from cuRobo's IK,
                cleared it by 80 mm); stream() only with a permit. Everything else is the arm's.

`measure(q_path) -> body_layers.PathCheck` is the check (body_layers.check_path on the process's
sim by default; a stand-in in tests). `measure(q_path, remember=True)`: a path that passes is
remembered, and the same path (the same joints, bit for bit) sent later is logged with that check
instead of being checked again (the grab pipeline's routes, checked at scan time: routes.py).
"""

from __future__ import annotations

import hashlib
import math
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np

from . import body_layers

REFUSED_CODE = -100  # execute_joint_trajectory's error_code for a move the guard refused
START_TOL_RAD = 0.03  # a cached plan is used only from within this of its start
KNOWN_PATHS_KEEP = 16  # the remembered paths whose joints are kept (_tail_known)
# go_to_joint_config to a goal every joint of which is this near where the arm stands: nothing to
# plan or send (#142's pre-grasp when the move out ended on it: reviewer 12-09, a 0.58 s cuRobo plan
# and a 0.5 s move to where the arm already was)
AT_GOAL_RAD = 0.002
CUROBO_IK = "(cuRobo IK goal, checked)"  # the log's mark on a plan_to_pose plan sent


def session_guard(cfg, log) -> MoveGuard:
    """The approach session's guard (base_follow.ApproachViews; lookat_early's, before the session):
    the chair, its user and the forearm box approach_forearm_box_m."""
    return MoveGuard(
        log,
        forearm=body_layers.forearm_boxes(cfg["approach_forearm_box_m"]),
        forearm_goal_m=float(cfg["approach_forearm_goal_min_m"]),
    )


class MoveRefused(Exception):
    """A move the guard did not send: why in the message."""


def joints_text(q) -> str:
    return "[" + ", ".join(f"{float(v):.4f}" for v in np.asarray(q, dtype=float)) + "]"


class MoveGuard:
    def __init__(
        self, log, measure=None, person_m=None, seat_m=None, forearm=(), forearm_goal_m=None
    ):
        self._log = log
        self.forearm = tuple(forearm)  # body_layers.forearm_boxes
        self.forearm_goal_m = (  # approach_forearm_goal_min_m: no goal nearer the forearm
            body_layers.FOREARM_GOAL_MIN_M if forearm_goal_m is None else float(forearm_goal_m)
        )
        self.person_m = body_layers.PERSON_CLEAR_M if person_m is None else float(person_m)
        self.seat_m = body_layers.SEAT_CLEAR_M if seat_m is None else float(seat_m)
        self._measure = measure
        self._sim = None
        self._urdf_fn = None
        self._sphere_checker = None
        self._lock = threading.Lock()
        self.permits = 0  # streams allowed to open (one per checked prediction)
        self.moves = []  # (kind, label, start, end, points, person_m): every move, in order
        self.last_refused = ""  # why the last refused move was refused
        self._known = {}  # path key -> PathCheck: checked ahead (measure(remember=True)), passed
        self._known_q = {}  # path key -> the path's joints (a later path ending the same way)
        # (seconds, label, kind) of every trajectory passed, as it is sent (the feed's grab ETA)
        self.on_move = None

    def _spheres(self):
        if self._sphere_checker is not None:
            return self._sphere_checker
        fn = self._urdf_fn
        if fn is None:
            return None
        try:
            urdf = fn()
            if urdf:
                self._sphere_checker = body_layers.SphereBodyChecker(urdf)
        except Exception:  # noqa: BLE001 -- falls back to PyBullet
            return None
        return self._sphere_checker

    def _check(self, q, checkpoint=None):
        if checkpoint is not None:
            checkpoint()
        if self._measure is not None:
            return self._measure(q)
        # Fast conservative sphere pass (~1-2 ms): if cuRobo's +5 mm inflated spheres pass,
        # exact meshes are guaranteed clear (zero PyBullet calls!). Only borderline paths
        # fall back to PyBullet for exact mesh clearance.
        sph = self._spheres()
        if sph is not None:
            got_sph = sph.check_path(
                q,
                self.person_m,
                self.seat_m,
                forearm=self.forearm,
                forearm_goal_m=self.forearm_goal_m,
            )
            # Only accept the sphere fast-path when forearm_need was NOT relaxed by sphere
            # inflation (a start pose with true mesh d0 >= 4.5 cm can have sphere d0 < 4.5 cm).
            if got_sph.ok and (not self.forearm or got_sph.forearm_m >= self.forearm_goal_m):
                return got_sph
            # If spheres clearly collide by > 3 cm (well beyond sphere inflation), fail fast
            if (
                got_sph.person_m < self.person_m - 0.03
                or got_sph.seat_m < self.seat_m - 0.03
                or (self.forearm and got_sph.forearm_m < got_sph.forearm_need - 0.03)
            ):
                return got_sph
        if self._sim is None:
            from capability_engine import sim

            self._sim = sim.make_sim()
        return body_layers.check_path(
            q,
            self._sim,
            self.person_m,
            self.seat_m,
            forearm=self.forearm,
            forearm_goal_m=self.forearm_goal_m,
            checkpoint=checkpoint,
        )

    @staticmethod
    def _path_key(q) -> str:
        q = np.ascontiguousarray(np.atleast_2d(np.asarray(q, dtype=np.float64)))
        return hashlib.sha1(q.tobytes()).hexdigest() + f"/{q.shape[0]}"

    def measure(self, q_path, remember: bool = False, checkpoint=None):
        """The check's numbers for `q_path` (body_layers.PathCheck), not logged, nothing refused:
        to choose among goals before any is planned. `remember`: when it passes, check() takes
        this result for the same path instead of checking it again."""
        if checkpoint is not None:
            checkpoint()
        q = np.atleast_2d(np.asarray(q_path, dtype=float))
        with self._lock:
            got = self._check(q, checkpoint=checkpoint)
            if remember and got.ok:
                key = self._path_key(q)
                self._known[key] = got
                self._known_q[key] = q.copy()
                while len(self._known_q) > KNOWN_PATHS_KEEP:  # the joints of the newest only
                    old_k = next(iter(self._known_q))
                    self._known_q.pop(old_k, None)
                    self._known.pop(old_k, None)
        return got

    def knot_clearances(self, q_knots):
        """Fast vectorized per-knot (person_m, forearm_m) via SphereBodyChecker (None if unavailable)."""
        sc = self._spheres()
        if sc is None:
            return None
        return sc.knot_clearances(q_knots, forearm=self.forearm)

    def approve_confirmed(self, q_path, got, note: str = "user confirmed") -> None:
        """Remember `q_path` as approved after an explicit confirmation or carry-margin override.
        Never approves a path with non-positive clearance (actual collision) or a >170 deg
        continuous-joint wrap discontinuity."""
        q = np.atleast_2d(np.asarray(q_path, dtype=float))
        p_m = float(getattr(got, "person_m", math.inf))
        f_m = float(getattr(got, "forearm_m", math.inf))
        s_m = float(getattr(got, "seat_m", math.inf))
        if p_m <= 0.0 or f_m <= 0.0 or s_m <= 0.0:
            raise MoveRefused(
                f"cannot approve colliding path ({note}): "
                f"person {p_m * 100:.1f} cm, forearm {f_m * 100:.1f} cm, seat {s_m * 100:.1f} cm"
            )
        step = body_layers.largest_continuous_step(q)
        if step > body_layers.MAX_CONTINUOUS_STEP_RAD:
            raise MoveRefused(
                f"cannot approve continuous-joint jump ({math.degrees(step):.0f} deg > "
                f"{math.degrees(body_layers.MAX_CONTINUOUS_STEP_RAD):.0f} deg)"
            )
        approved = got._replace(ok=True, why="") if hasattr(got, "_replace") else got
        with self._lock:
            key = self._path_key(q)
            self._known[key] = approved
            self._known_q[key] = q.copy()
            while len(self._known_q) > KNOWN_PATHS_KEEP:
                old_k = next(iter(self._known_q))
                self._known_q.pop(old_k, None)
                self._known.pop(old_k, None)
        self._log.warning(
            f"move guard: path approved ({note}): {len(q)} points, "
            f"person {p_m * 100:.1f} cm, forearm {f_m * 100:.1f} cm, seat {s_m * 100:.1f} cm"
        )

    def _tail_known(self, q):
        """(PathCheck of q, the first index of its remembered tail) when q is a remembered path
        with only its first points changed (routes.blended: the route sent from where the arm
        is): those points, up to and including the tail's first, checked now, the tail's check
        taken as remembered, the two combined (the least distances of either). None otherwise.
        Called with the lock held."""
        for key, p in reversed(self._known_q.items()):
            if p.shape != q.shape:
                continue
            same = np.all(p == q, axis=1)
            if not same[-1]:
                continue
            k = len(same) - int(np.argmin(same[::-1])) if not same.all() else 0
            if k == 0 or k >= len(q):
                continue
            head, tail = self._check(q[: k + 1]), self._known[key]
            if not head.ok:
                return head, k
            fa = min(getattr(head, "forearm_m", math.inf), getattr(tail, "forearm_m", math.inf))
            return head._replace(
                person_m=min(head.person_m, tail.person_m),
                person_at=head.person_at if head.person_m <= tail.person_m else tail.person_at,
                seat_m=min(head.seat_m, tail.seat_m),
                seat_at=head.seat_at if head.seat_m <= tail.seat_m else tail.seat_at,
                points=head.points + tail.points,
                forearm_m=fa,
                forearm_at=(
                    head if getattr(head, "forearm_m", math.inf) <= fa else tail
                ).forearm_at,
                forearm_end_m=getattr(tail, "forearm_end_m", math.inf),
            ), k
        return None

    def goal(self, q_goal) -> tuple:
        """(the goal's PathCheck, '' or why it may not be chosen): the arm there clear of the user,
        and forearm_goal_m off the forearm (body_layers.forearm_goal_ok). Not logged."""
        got = self.measure([q_goal])
        if not got.ok:
            return got, got.why
        d_goal = getattr(got, "forearm_m", math.inf)
        if not body_layers.forearm_goal_ok(d_goal, self.forearm_goal_m):
            return got, (
                f"{d_goal * 100:.1f} cm from the user's forearm (a goal needs "
                f"{self.forearm_goal_m * 100:.1f})"
            )
        return got, ""

    def check(self, q_path, label: str, kind: str, seconds: float | None = None):
        """Check the whole path; MoveRefused when it comes too close. Logged either way. A "stream"
        check that passes gives one stream permit."""
        q = np.atleast_2d(np.asarray(q_path, dtype=float))
        with self._lock:
            got = self._known.get(self._path_key(q))
            ahead = got is not None
            tail = None if ahead else self._tail_known(q)
            if tail is not None:
                got, k_tail = tail
            elif not ahead:
                got = self._check(q)
        dur = "" if seconds is None else f" over {seconds:.1f} s"
        person = "none near" if not math.isfinite(got.person_m) else f"{got.person_m * 100:.1f} cm"
        fa = getattr(got, "forearm_m", math.inf)
        forearm = (
            ""
            if not math.isfinite(fa)
            else f"; forearm {fa * 100:.1f} cm ({got.forearm_at}, needs "
            f"{got.forearm_need * 100:.1f}; the end "
            f"{getattr(got, 'forearm_end_m', math.inf) * 100:.1f})"
        )
        line = (
            f"move [{kind}] {label}: {len(q)} points{dur}, start {joints_text(q[0])}, end "
            f"{joints_text(q[-1])} rad; person {person} ({got.person_at}){forearm}, checked at "
            f"{got.points} points"
            + (" (checked ahead, this path)" if ahead else "")
            + (f" (its first {k_tail + 1} checked now, the rest ahead)" if tail else "")
        )
        self.moves.append((kind, label, q[0].copy(), q[-1].copy(), len(q), got.person_m, fa))
        if not got.ok:
            self._log.warning(f"{line} -- REFUSED, nothing sent: {got.why}")
            self.last_refused = f"{label}: {got.why}"
            raise MoveRefused(self.last_refused)
        self._log.info(line)
        if kind == "stream":
            self.permits += 1
        elif seconds is not None and self.on_move is not None:
            try:
                self.on_move(float(seconds), label, kind)
            except Exception as exc:  # noqa: BLE001 -- a picture only: never the move's problem
                self._log.warning(f"move guard: on_move failed ({exc!r})")
        return got

    def take_permit(self, label: str) -> None:
        if self.permits <= 0:
            self._log.warning(f"move [stream] {label}: no checked prediction -- REFUSED")
            raise MoveRefused(f"{label}: a stream with no checked prediction of its joints")
        self.permits -= 1


class GuardedArm:
    """See the module's docstring. `arm` the RammpArm; `guard` a MoveGuard."""

    _REFUSED = ("go_to_ee_pose", "go_to_ee_poses", "go_to_joint_configs", "go_to_preset",
                "move_joints", "move_cartesian")  # fmt: skip

    def __init__(self, arm, guard: MoveGuard, joints=None, speed_scale=None, urdf_fn=None):
        self._arm, self.guard = arm, guard
        self._joints = joints
        self._speed = speed_scale
        self._urdf_fn = urdf_fn
        self._urdf = None
        self._urdf_lock = threading.Lock()
        if guard is not None and getattr(guard, "_urdf_fn", None) is None:
            guard._urdf_fn = self.robot_description
        self._plans = {}  # goal key -> (start, plan): plan_to_joints' plans, for go_to_joint_config
        self._label = ("trajectory", "")
        self._error = ""
        self._free_ik = []  # plan_to_pose's plans' end joints: labelled when sent

    def robot_description(self) -> str:
        """Cached URDF string: avoids RammpArm.robot_description()'s one-shot
        destroy_subscription() racing MultiThreadedExecutor.spin_once() mid-action."""
        if self._urdf is not None:
            return self._urdf
        with self._urdf_lock:
            if self._urdf is None:
                self._urdf = (
                    self._urdf_fn() if self._urdf_fn is not None else self._arm.robot_description()
                )
            return self._urdf

    def __getattr__(self, name):
        if name in GuardedArm._REFUSED:
            return self._refuse(name)
        return getattr(self._arm, name)

    @property
    def last_error(self):
        return self._error or getattr(self._arm, "last_error", "")

    def _refuse(self, name):
        def refused(*_a, **_k):
            self._error = (
                f"{name}: refused in the approach and the grab (the driver would plan it unseen: "
                f"no body check{', and a pose goal is cuRobo free IK' if 'ee' in name else ''})"
            )
            self.guard._log.warning(f"move [{name}] -- REFUSED: {self._error}")
            return False

        return refused

    @contextmanager
    def labelled(self, kind: str, label: str, keep: bool = False):
        """The next trajectories sent are logged as `kind` / `label`; `keep`: unless an outer
        labelled() already names them."""
        old = self._label
        if not (keep and old[1]):
            self._label = (kind, label)
        try:
            yield
        finally:
            self._label = old

    def check_path(self, q_path, label: str, kind: str = "stream"):
        return self.guard.check(q_path, label, kind)

    def goal_check(self, q_goal):
        return self.guard.goal(q_goal)

    @staticmethod
    def _key(q):
        return tuple(round(float(v), 4) for v in q)

    def plan_to_joints(self, q_goal, start_joints, *a, **kw):
        plan = self._arm.plan_to_joints(q_goal, start_joints, *a, **kw)
        if getattr(plan, "success", False):
            self._plans[self._key(q_goal)] = (np.asarray(start_joints, dtype=float), plan)
        return plan

    def plan_to_pose(self, *a, **kw):
        plan = self._arm.plan_to_pose(*a, **kw)
        if getattr(plan, "success", False) and len(getattr(plan, "q", ())):
            self._free_ik.append(np.asarray(plan.q[-1], dtype=float))
        return plan

    def execute_joint_trajectory(self, names, points, **kw):
        self._error = ""
        kind, label = self._label
        # a one-pass iterable (microwave_grab's take-out sends zip(...)): read once, here, and
        # the same list checked and sent (twin run 28 on 031bc20: TypeError at the take-out)
        points = list(points)
        q = [p[1] for p in points]
        scale = float(kw.get("speed_scale", 1.0) or 1.0)
        end = np.asarray(q[-1], dtype=float)
        label = label or "a joint trajectory"
        if any(np.allclose(end, f, atol=1e-6) for f in self._free_ik):
            label += f" {CUROBO_IK}"
        try:
            self.guard.check(q, label, kind, float(points[-1][0]) / max(scale, 1e-3))
        except MoveRefused as e:
            self._error = str(e)
            return SimpleNamespace(error_code=REFUSED_CODE, error_string=f"refused: {e}")
        return self._arm.execute_joint_trajectory(names, points, **kw)

    def go_to_joint_config(self, q, label="go_to_joint_config", speed_scale=None, **kw):
        """cuRobo's plan to `q`, checked, run as a joint trajectory (never re-planned unseen); True
        at once, nothing sent, when the arm already stands at `q` (AT_GOAL_RAD)."""
        self._error = ""
        q_now = np.asarray(self._arm.raw_joints(), dtype=float)
        start, plan = self._plans.pop(self._key(q), (None, None))
        c = list(body_layers.CONTINUOUS)
        dq = np.asarray(q, dtype=float) - q_now
        dq[c] = (dq[c] + math.pi) % (2.0 * math.pi) - math.pi
        if float(np.max(np.abs(dq))) <= AT_GOAL_RAD:
            self.guard._log.info(
                f"move [plan] {label}: the arm stands at the goal (every joint within "
                f"{math.degrees(float(np.max(np.abs(dq)))):.2f} deg): nothing planned or sent"
            )
            return True
        if plan is not None:
            ds = np.asarray(start, dtype=float) - q_now
            ds[c] = (ds[c] + math.pi) % (2.0 * math.pi) - math.pi
            if float(np.max(np.abs(ds))) > START_TOL_RAD:
                plan = None
        if plan is None:
            plan = self._arm.plan_to_joints(q, q_now)
        if not getattr(plan, "success", False):
            self._error = f"{label}: no cuRobo plan ({getattr(plan, 'message', '')})"
            return False
        names = self._joints
        if names is None:
            import rammp_arm

            names = list(rammp_arm.JOINTS)
        if speed_scale is None:
            import rammp_arm

            speed_scale = self._speed or rammp_arm.GO_TO_SPEED_SCALE
        extra = {k: kw[k] for k in ("gains", "control_mode", "feedback", "gripper") if k in kw}
        with self.labelled("plan", label):
            res = self.execute_joint_trajectory(
                names,
                [(float(t), qq, qd) for t, qq, qd in zip(plan.t, plan.q, plan.qd, strict=True)],
                speed_scale=float(speed_scale),
                **extra,
            )
        if res.error_code != 0:
            self._error = self._error or f"{label}: {res.error_string}"
            return False
        return True

    @contextmanager
    def stream(self, controller, *a, **kw):
        label = self._label[1] or controller
        self.guard.take_permit(label)
        q0 = np.asarray(self._arm.raw_joints(), dtype=float)
        log = self.guard._log
        log.info(f"move [stream] {label}: opens on {controller} at {joints_text(q0)} rad")
        try:
            with self._arm.stream(controller, *a, **kw) as s:
                yield s
        finally:
            try:
                q1 = np.asarray(self._arm.raw_joints(), dtype=float)
                log.info(f"move [stream] {label}: closed at {joints_text(q1)} rad")
            except Exception:  # noqa: BLE001, S110 -- the log must not hide the stream's error
                pass
