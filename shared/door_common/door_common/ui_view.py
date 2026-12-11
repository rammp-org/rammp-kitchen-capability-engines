"""What the chair's screen shows while a door task's open (the fridge's, the microwave's) looks and plans, so the
person in the wheelchair can see what the arm is doing while it holds still. One UiView per open, fed by the task's
own hooks; what is the task's own (its steps and their words, the lines that end an option, its door) is a Script.

- The moving panel's text follows the open's steps (Script.steps), with which option the search is on, and its bar
  creeps on with every leg the planner answers (a search's length is not known ahead).
- From the first look until the hand takes the handle (Script.hide_at), the UI's camera overlay is the live wrist
  camera (ramms_ui_tools' overlay feed, FEED_HZ, drawn in its worker process) with, projected on every frame from the
  camera's pose at that frame's stamp: a yellow ring on the handle; the option being checked as blue dashes marching
  along its tool path; the best option so far (the one that planned furthest before a leg was refused) solid white
  under it; a refused option fading out in grey while its reason shows in the pill; the chosen one solid blue. A
  "From above" card (bottom right) has the same paths, the arm's base and the door, for what the camera can't see; the
  steps (Look, Plan, Open) are top left; the pill at the foot says what it is doing and for how long. The layers are
  Alex's grab progress view's (ui_layers), so the grab and the doors read the same. An open that fails before the
  hand takes the handle leaves its last frame up (what was tried, in grey, and why) beside the failure notice.

It only listens: the lines the open says (tee), each look (on_look), the planner's answers (watch_legs: a planner's
leg(); watch_arm: self.arm's plan_to_pose / plan_to_joints). Every answer goes back untouched, and nothing here
changes what the open does. The panel text is sent on the action's own thread (non-blocking, only when it changes),
so it can never land on top of a question the run asks. Every entry point swallows its own errors.
"""

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

FEED_HZ = 10.0  # the live feed's frames a second (as the microwave's floor box)
END_WAIT_S = 0.5
# The bar while the hand is off the handle (0..1): the looks take it to LOOKED, the search's legs on towards 1 (each
# leg a step, LEGS_SCALE legs about two thirds of the way), and a chosen route to 1. Shown between BAR_PCT's two.
LOOKED, LEGS_SCALE, BAR_PCT = 0.25, 12.0, (5.0, 40.0)
PANEL_MIN_S = 1.0  # the bar alone (same text) is re-sent at most this often
FK_SAMPLES = 24  # tool points drawn of each plan cuRobo returns (watch_arm)
PATH_PTS = 64  # a path's points sent to the feed's worker (downsampled)
REJECT_LABEL_S = 1.2  # a refused option's reason stays in the pill at least this long
STEPS = ("Look", "Plan", "Open")
PATH_CLEAR = "Path clear"
FAILED = "Handle not found", "No safe way found", "Stopped"  # short: the failure notice beside it says more


@dataclass
class Script:
    """One task's words and cues.

    stages: ((index, regex), ...) on the lines the open says; the first match wins and a stage never goes back.
    steps: stage index -> (panel text, progress phase, progress %); the text may name the option ({n}). A stage with
      no step leaves the panel as it is.
    planning: the stages that search (before them: looking). In one, a chosen route swaps the text for `planned`.
    hide_at: from this stage the hand takes the handle: the picture comes down, answers are no longer drawn.
    refused / chosen: a line that ends the option being checked.
    zoom: the feed's crop as a share of the frame's shorter side, round the handle (1: the whole frame).
    door_line(det): the closed door from above as (hinge, free edge) arm-frame points, or None.
    prefix: a line after which the last leg that planned is where every option starts (the way to the door), and
      the options start again from 1; join(prefix's end, an option's first point, det): the points between them."""

    stages: tuple
    steps: dict
    planning: tuple
    planned: tuple
    hide_at: int
    refused: re.Pattern
    chosen: re.Pattern
    zoom: float = 1.0
    door_line: Callable | None = None
    prefix: re.Pattern | None = None
    join: Callable | None = None

    def stage_of(self, line):
        for index, pattern in self.stages:
            if re.search(pattern, line):
                return index
        return None


class Routes:
    """The options the search has tried, each the tool path of its legs in order. No threads, no ROS."""

    def __init__(self):
        self.closed, self.current, self.legs, self.prefix, self._last_ok = [], None, 0, [], []

    @property
    def last_point(self):
        return self.current["points"][-1] if self.current and self.current["points"] else None

    @property
    def chosen(self):
        return any(r["state"] == "chosen" for r in self.closed)

    def start(self, lead):
        """The option being checked starts with the points `lead` (the way every option shares)."""
        lead = [np.asarray(p, float)[:3] for p in lead]
        self.current = {"points": list(lead), "bad": [], "good": list(lead), "good_legs": 0, "refused": False}
        self.current["state"] = "trying"

    def leg(self, points, ok):
        if self.current is None:
            self.start([])
        self.legs += 1
        route, pts = self.current, [np.asarray(p, float)[:3] for p in points]
        route["points"] += pts
        if not ok and pts:
            route["bad"].append(pts[-1])
        if ok and not route["refused"]:  # the part that planned, up to its first refused leg
            route["good"] += pts
            route["good_legs"] += 1
        route["refused"] |= not ok
        if ok and pts:
            self._last_ok = pts

    def fix_prefix(self):
        """The last leg that planned is where every option starts from now on; the options start again."""
        self.prefix, self.closed, self.current = list(self._last_ok), [], None

    @property
    def best(self):
        """The route to show in green: the chosen one, else the closed option that planned the most legs before one
        was refused (the first of equals, so it stays put until an option gets further), else None."""
        best = None
        for r in self.closed:
            if r["state"] == "chosen":
                return r
            if r["good_legs"] and (best is None or r["good_legs"] > best["good_legs"]):
                best = r
        return best

    def close(self, chosen):
        """The current option is refused or chosen (an option closed before any leg still counts as one: the way in,
        if any, is all of it)."""
        if self.current is None:
            self.start(self.prefix)
        self.current["state"] = "chosen" if chosen else "refused"
        self.closed.append(self.current)
        self.current = None

    @property
    def option(self):
        """The option being checked now, from 1."""
        return len(self.closed) + 1

    def all(self):
        return self.closed + ([self.current] if self.current else [])


def project(points, K, base_T_cam):
    """Arm-frame points -> pixels (N, 2) and camera depth (N,)."""
    P = np.atleast_2d(np.asarray(points, float))
    T = np.asarray(base_T_cam, float)
    C = (P - T[:3, 3]) @ T[:3, :3]
    z = np.where(np.abs(C[:, 2]) < 1e-6, 1e-6, C[:, 2])
    return np.stack([K[0, 0] * C[:, 0] / z + K[0, 2], K[1, 1] * C[:, 1] / z + K[1, 2]], axis=1), C[:, 2]


def leg_points(goal, prev=None, step_deg=5.0):
    """The tool positions a planner leg goes through: its waypoints (a "through" leg), points along its arc about the
    hinge from `prev` (an "arc" leg: the swing, the pushes), or its goal."""
    through = getattr(goal, "through", None)
    if through:
        return [p for p, _ in through]
    pos = getattr(goal, "pos", None)
    if pos is None:
        return []
    pos = np.asarray(pos, float)[:3]
    hinge = getattr(goal, "hinge", None)
    if getattr(goal, "path", "") != "arc" or hinge is None or prev is None:
        return [pos]
    h, p0 = np.asarray(hinge, float)[:2], np.asarray(prev, float)[:3]
    a0, a1 = np.arctan2(*(p0[:2] - h)[::-1]), np.arctan2(*(pos[:2] - h)[::-1])
    da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
    r0, r1 = np.linalg.norm(p0[:2] - h), np.linalg.norm(pos[:2] - h)
    out = []
    for f in np.linspace(0, 1, max(2, int(abs(np.degrees(da)) / step_deg) + 1))[1:]:
        a, r = a0 + f * da, r0 + f * (r1 - r0)
        out.append(np.array([h[0] + r * np.cos(a), h[1] + r * np.sin(a), p0[2] + f * (pos[2] - p0[2])]))
    return out


def arc(start, end, hinge):
    """Points from `start` round the vertical axis through `hinge` to `end` (`start` left out)."""
    return leg_points(SimpleNamespace(pos=end, path="arc", hinge=hinge), start)


def _thin(points, n=PATH_PTS):
    P = np.asarray(points, float).reshape(-1, 3)
    if len(P) > n:
        P = P[np.unique(np.round(np.linspace(0, len(P) - 1, n)).astype(int))]
    return P


def _matrix(transform):
    from scipy.spatial.transform import Rotation

    T = np.eye(4)
    q, t = transform.rotation, transform.translation
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = [t.x, t.y, t.z]
    return T


class UiView:
    """One open's view on the UI. `ui`: the run's capability_ui.RunUI (moving, show_overlay, hide_overlay,
    publish_overlay_image); `script`: the task's Script. Make one per open; `begin` / `end` bracket it. `clock`:
    monotonic seconds (a test's own)."""

    def __init__(self, ui, script, log=None, clock=time.monotonic):
        self.ui, self.script, self._log, self._clock = ui, script, log, clock
        self.routes = Routes()
        self.stage = 0
        self.failed = False
        self._looks = 0
        self._look = None
        self._lock = threading.Lock()
        self._owner = None
        self._shown_text, self._shown_pct, self._shown_at = None, None, 0.0
        self._overlay = False
        self._failed = set()
        self._unwatch = []
        self._engine, self._get_camera, self._feed, self._camera, self._K = None, None, None, None, None
        self._stage_at = clock()
        self._tried_at = self._chosen_at = None
        self._ghost = None  # (points, when, reason) of the option refused last

    def _oops(self, where, error):
        if where not in self._failed:
            self._failed.add(where)
            if self._log is not None:
                self._log(f"UI planning view: {where} failed, the open is unaffected: {error!r}")

    @property
    def searching(self):
        return self.stage >= min(self.script.planning)

    @property
    def before_handle(self):
        return self.stage < self.script.hide_at

    # -- the hooks ----------------------------------------------------------------------------------------------------

    def begin(self, engine=None, camera=None):
        """Call on the action's thread: only that thread updates the panel. `engine`: the capability engine (its
        action subscriptions and logger) and `camera`: () -> the run's camera (the node's common.camera; made inside
        the action, so asked for at the first look) for the live feed, started at the first look; None: no feed."""
        self._owner, self._engine, self._get_camera = threading.get_ident(), engine, camera

    def end(self, failed=False):
        """The open ended. `failed`: it failed (not a Stop or a cancel). Before the hand took the handle, a failure
        leaves the overlay up with its last frame saying so (what was tried, in grey) beside the failure notice; the
        orchestrator takes the overlay down when the action ends. Anything else takes it down now. Undoes watch_arm."""
        try:
            for ai, name, before in self._unwatch:
                if before is None:
                    delattr(ai, name)
                else:
                    setattr(ai, name, before)
            self._unwatch = []
            if failed and self._overlay and self._look is not None and self.before_handle:
                with self._lock:
                    self.failed = True
                    if self.routes.current is not None:
                        self._close(chosen=False, line="")
                if self._feed is not None:
                    time.sleep(2.5 / FEED_HZ)  # the feed draws the failure before it stops
                self._stop_feed()
            else:
                self._stop_feed()
                self._show_overlay(False)
        except Exception as e:  # noqa: BLE001 -- the view never stops an open
            self._oops("end", e)

    def tee(self, output):
        """`output` wrapped: every line goes there first, then to say()."""

        def both(line):
            output(line)
            self.say(line)

        return both

    def _close(self, chosen, line):
        """The option being checked ends (under the lock)."""
        current = self.routes.current
        self.routes.close(chosen=chosen)
        now = self._clock()
        if chosen:
            self._chosen_at = now
        elif current is not None and current["points"]:
            from .ui_layers import short_reason

            self._ghost = (list(current["points"]), now, short_reason(line))
        self._tried_at = None

    def say(self, line):
        try:
            line = str(line)
            with self._lock:
                hit = self.script.stage_of(line)
                if hit is not None and hit > self.stage:
                    self.stage, self._stage_at = hit, self._clock()
                if self.searching and self.before_handle:
                    if self.script.prefix is not None and self.script.prefix.search(line):
                        self.routes.fix_prefix()
                        self._ghost = self._chosen_at = None
                    elif self.script.refused.search(line):
                        self._close(chosen=False, line=line)
                    elif self.script.chosen.search(line):
                        self._close(chosen=True, line=line)
            if threading.get_ident() == self._owner and not self.before_handle:
                self._stop_feed()
                self._show_overlay(False)
            self._update_panel()
        except Exception as e:  # noqa: BLE001 -- the view never stops an open
            self._oops("say", e)

    def progress(self):
        """How far the look and the search are, 0..1 (LOOKED, LEGS_SCALE)."""
        if self.searching:
            if self.routes.chosen:
                return 1.0
            return LOOKED + (1 - LOOKED) * 0.95 * (1 - np.exp(-self.routes.legs / LEGS_SCALE))
        return LOOKED * min(self._looks, 2) / 2 if self.stage >= 1 else 0.0

    def _update_panel(self):
        """The moving panel, from the action's own thread only: sent when its text changes, and as the bar moves at
        most every PANEL_MIN_S."""
        if threading.get_ident() != self._owner:
            return
        with self._lock:
            stage, option, chosen = self.stage, self.routes.option, self.routes.chosen
            done, before = self.progress(), self.before_handle
        step = self.script.planned if chosen and stage in self.script.planning else self.script.steps.get(stage)
        if step is None:
            return
        text, phase, pct = step
        text = text.format(n=option)
        if before:
            pct = round(BAR_PCT[0] + (BAR_PCT[1] - BAR_PCT[0]) * done)
        now = time.monotonic()
        moved = self._shown_pct is None or (pct > self._shown_pct and now - self._shown_at >= PANEL_MIN_S)
        if text != self._shown_text or moved:
            self._shown_text, self._shown_pct, self._shown_at = text, pct, now
            self.ui.moving(text, pct, phase)

    def on_look(self, frame, tag, attempt, det, detector):
        try:
            look = {"det": None}
            if det is not None:
                look["det"] = {
                    k: np.array(det[k], float) for k in ("handle", "normal", "hinge") if det.get(k) is not None
                }
            with self._lock:
                self._looks += 1
                if det is not None or self._look is None or self._look["det"] is None:
                    self._look = look  # a failed look never replaces one that found the handle
            if threading.get_ident() == self._owner and self.before_handle:
                self._start_feed()
                self._show_overlay(True)
        except Exception as e:  # noqa: BLE001 -- the view never stops an open
            self._oops("on_look", e)

    def leg(self, points, ok):
        """One planner answer: the tool `points` it goes through (a refused one: to its goal), `ok` it planned. Drawn
        only while searching, before the hand takes the handle."""
        with self._lock:
            if not (self.searching and self.before_handle):
                return
            r = self.routes
            if r.current is None:
                self._tried_at = self._clock()
                if r.prefix and points and self.script.join is not None:
                    det = self._look["det"] if self._look is not None else None
                    r.start(r.prefix + list(self.script.join(r.prefix[-1], points[0], det)))
            r.leg(points, ok)
        self._update_panel()

    def watch_legs(self, planner):
        """Note every leg `planner` (a fridge Planner: leg(goal, ...) -> (plan or None, why)) solves. Its `leg` is
        wrapped on the instance and passed through untouched: same arguments, same answer, same exception."""
        try:
            leg = planner.leg
        except AttributeError as e:
            self._oops("watch_legs", e)
            return

        def watched_leg(goal, *args, **kwargs):
            out = leg(goal, *args, **kwargs)
            try:
                self.leg(leg_points(goal, self.routes.last_point), out[0] is not None)
            except Exception as e:  # noqa: BLE001 -- preserve the planner's answer
                self._oops("the leg", e)
            return out

        planner.leg = watched_leg

    def watch_arm(self, ai, fk=None):
        """Note every plan `ai` (self.arm) answers: plan_to_pose(pos, quat, start_joints, ...) and
        plan_to_joints(q_goal, start_joints, ...), wrapped on the instance until end() and passed through untouched.
        `fk`: joints (N, 7) -> tool positions (N, 3), to draw a plan's path (without it: its goal)."""
        for name in ("plan_to_pose", "plan_to_joints"):
            plan = getattr(ai, name, None)
            if plan is None:
                continue
            self._unwatch.append((ai, name, vars(ai).get(name)))
            setattr(ai, name, self._watched(plan, name == "plan_to_pose", fk))

    def _watched(self, plan, to_pose, fk):
        def watched(*args, **kwargs):
            out = plan(*args, **kwargs)
            try:
                ok = bool(getattr(out, "success", False))
                q = getattr(out, "q", None)
                if ok and fk is not None and q is not None and len(q):
                    q = np.asarray(q, float)
                    pts = list(fk(q[np.unique(np.linspace(0, len(q) - 1, FK_SAMPLES).round().astype(int))]))
                else:
                    goal = args[0] if args else kwargs.get("pos" if to_pose else "q_goal")
                    start = args[1 + to_pose] if len(args) > 1 + to_pose else kwargs.get("start_joints")
                    pts = [] if start is None or fk is None else [fk(np.atleast_2d(start))[0]]
                    if to_pose:
                        pts.append(np.asarray(goal, float)[:3])
                    elif fk is not None:
                        pts.append(fk(np.atleast_2d(goal))[0])
                self.leg(pts, ok)
            except Exception as e:  # noqa: BLE001 -- preserve the planner's answer
                self._oops("the plan", e)
            return out

        return watched

    # -- the live feed ------------------------------------------------------------------------------------------------

    def _show_overlay(self, shown):
        if shown != self._overlay:
            self._overlay = shown
            self.ui.show_overlay() if shown else self.ui.hide_overlay()

    def _start_feed(self):
        """The live feed on the run's camera, from the action's thread. Its subscriptions are the action's: removed
        when it ends."""
        if self._feed is not None or self._engine is None or self._get_camera is None:
            return
        from ramms_ui_tools import ros as uiros
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo

        cam = self._get_camera()
        self._camera = (cam.tf_buffer, cam.base_frame)
        self._engine.create_action_subscription(CameraInfo, cam.topics[1], self._on_info, qos_profile_sensor_data)
        feed = uiros.overlay_feed(self.ui, hz=FEED_HZ, logger=self._engine.get_logger())
        uiros.subscribe_camera(self._engine, feed, cam.topics[0])
        feed.set_overlay(self._frame)
        feed.start()
        self._feed = feed

    def _stop_feed(self):
        feed, self._feed = self._feed, None
        if feed is not None:
            feed.stop()

    def _on_info(self, msg):
        self._K = np.array(msg.k, float).reshape(3, 3)

    def _base_T_cam(self, frame_id, stamp):
        """The camera's pose in the arm's base frame at `stamp` (else the newest), or None."""
        from rclpy.time import Time

        buffer, base = self._camera
        for at in (Time.from_msg(stamp), Time()):
            try:
                return _matrix(buffer.lookup_transform(base, frame_id, at).transform)
            except Exception:  # noqa: BLE001, S112 -- tf2's exceptions: not at that stamp, try the newest
                continue
        return None

    def _frame(self, _now):
        """The feed's overlay for its newest frame (on the feed's thread)."""
        try:
            src, K, T = self._feed.source if self._feed is not None else None, self._K, None
            size = None
            if src is not None and K is not None:
                base_T_cam = self._base_T_cam(src.header.frame_id, src.header.stamp)
                T = None if base_T_cam is None else np.linalg.inv(base_T_cam)
                size = (src.width, src.height)
            return self.overlay(T, K, size)
        except Exception as e:  # noqa: BLE001 -- a frame without its layers, never no feed
            self._oops("the frame", e)
            from ramms_ui_tools.render import Overlay

            return Overlay(title_band=0.0, info_band=0.0)

    def overlay(self, T_cam_S=None, K=None, size=None, now=None):
        """The overlay for a frame whose camera is at T_cam_S (the arm's base frame to the optical frame) with
        intrinsics K and size (w, h): the module docstring's layers (without T_cam_S or K: the card and the words)."""
        from ramms_ui_tools.parking import StatusPill
        from ramms_ui_tools.progress import Checklist, WaitPill
        from ramms_ui_tools.render import Overlay

        from . import ui_layers as ul

        now = self._clock() if now is None else now
        with self._lock:
            det = self._look["det"] if self._look is not None else None
            r, failed, searching = self.routes, self.failed, self.searching
            best, current, chosen = r.best, r.current, r.chosen
            ghost, option, stage_s = self._ghost, r.option, now - self._stage_at
            tried_s = 0.0 if self._tried_at is None else now - self._tried_at
            chosen_s = 0.0 if self._chosen_at is None else now - self._chosen_at
            paths = []  # (points, state, age), bottom first
            if failed:
                tried = best or (r.closed[-1] if r.closed else None)
                if tried is not None and (tried["good"] if tried is best else tried["points"]):
                    paths.append((tried["good"] if tried is best else tried["points"], ul.REJECTED, 0.0))
            elif chosen:
                paths.append((best["points"], ul.ACCEPTED, chosen_s))
            else:
                if best is not None:
                    paths.append((best["good"], ul.BEST, 0.0))
                if ghost is not None and now - ghost[1] < ul.REJECT_S:
                    paths.append((ghost[0], ul.REJECTED, now - ghost[1]))
                if current is not None and current["points"]:
                    paths.append((current["points"], ul.TRYING, tried_s))
            paths = [(_thin(p), state, age) for p, state, age in paths if len(p)]
        handle = None if det is None else det["handle"]
        door = None
        if det is not None and self.script.door_line is not None:
            door = self.script.door_line(det)
        layers = []
        crop = None
        if T_cam_S is not None and K is not None:
            for pts, state, age in paths:
                runs = ul.project_path(pts, T_cam_S, K)
                if runs:
                    layers.append(ul.PathPreview(runs, state, age))
            ring = None if handle is None else ul.reticle(handle, T_cam_S, K)
            if ring is not None:
                layers.append(ring)
            if size is not None:  # a square (the UI's panel is) of zoom x the shorter side, round the handle
                side = self.script.zoom * min(size)
                centre = ring.center if ring is not None else (size[0] / 2, size[1] / 2)
                u = float(np.clip(centre[0] - side / 2, 0, size[0] - side))
                v = float(np.clip(centre[1] - side / 2, 0, size[1] - side))
                crop = (int(u), int(v), int(u + side), int(v + side))
        layers.append(
            ul.FromAbove(
                paths=tuple((tuple(tuple(p[:2]) for p in pts), state) for pts, state, _ in paths),
                handle=None if handle is None else tuple(handle[:2]),
                door=None if door is None else tuple(tuple(np.asarray(p, float)[:2]) for p in door),
            )
        )
        layers.append(Checklist(STEPS, 2 if chosen else int(searching), stage_s, failed=failed))
        message = ""
        if failed:
            message = FAILED[0] if det is None or not searching else FAILED[2] if chosen else FAILED[1]
        elif chosen:
            layers.append(StatusPill(PATH_CLEAR))
        elif not searching:
            layers.append(WaitPill("Looking for the handle", stage_s))
        elif ghost is not None and now - ghost[1] < REJECT_LABEL_S:
            layers.append(WaitPill(f"{ghost[2]} · trying option {option}", stage_s, show_after_s=float("inf")))
        else:
            layers.append(WaitPill(f"Checking option {option}", stage_s))
        return Overlay(message=message, crop=crop, layers=tuple(layers), title_band=0.0, info_band=0.0)
