"""Opt-in live view of the open's stages (the node's `stage_viz_enabled`, default false): nothing here plans or moves.

Topics (Foxglove, frame arm_mount):
- /fridge/stage/markers          visualization_msgs/MarkerArray: handle point and bar, door plane patch and normal,
                                 hinge axis, planned handle arc, the collision boxes last sent to the planner, the
                                 chosen grasp pose and the planned tool path
- /fridge/stage/image/compressed sensor_msgs/CompressedImage: each look's frame with SAM 3's mask and the fit drawn
                                 on it
- /fridge/stage/status           std_msgs/String, JSON: stage, seconds in it, each stage's start and duration, the
                                 numbers read so far, the last line the node said
- /fridge/stage/numbers          std_msgs/Float32MultiArray for plots: NUMBERS, in that order
- /fridge/stage/search           std_msgs/String, JSON, latched: every planner request of this goal in order (SearchLog)
- /fridge/stage/search_call      std_msgs/String: one short line per planner request as it returns (a timeline)
- /fridge/stage/step             std_msgs/String, SUBSCRIBED: "continue <stage> <goal>" or "stop <stage> <goal>",
                                 the answer to a stop the goal asked for with stop_after (the node's confirm_phase,
                                 asked here instead of on the touchscreen). <goal> is the status' `goal`

How it is fed, none of it on the motion path (WS11-FIX1). The action's thread only copies and queues:
- every line the open says (door_common.common.say) also goes to `on_say`;
- door_common.open_door.LOOK_HOOK gives each look's frame, mask and detection (`on_look`, which copies them);
- world.PlannerWorld.on_push gives each collision world the planner accepted (`on_world`);
- `watch_planner` wraps this goal's Planner.leg and Planner._ask on the instance: each call goes through unchanged
  (same answer, same exception) and is timed and listed.
Each puts one item on a bounded queue (QUEUE_MAX; full: the oldest is dropped and counted in view_dropped). ONE
view thread (`_run`, for the life of the node) takes them and is the only thing that publishes, encodes the JPEG,
builds markers or writes a file; it also reads the arm's state and open_door.LAST_PLAN at 5 Hz (PULL_HZ from the jaw
close to the release) and saves the planned joint trajectories to the run folder as stage_plan.npz and the planner
requests as stage_search.json. A publisher that blocks or raises costs the view its picture, never the open its
time: `begin` and `end` only hand over (end waits at most END_WAIT_S for the tail to be drawn).
Every entry point swallows its own errors: a failed drawing never stops an open.

The pure parts (stage_of, numbers_of, door_geometry, the *_markers functions, overlay) need numpy only and are what
the unit tests cover; StageViz turns them into messages.
"""

import collections
import json
import os
import re
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

FRAME = "arm_mount"
TOPIC_MARKERS = "/fridge/stage/markers"
TOPIC_IMAGE = "/fridge/stage/image/compressed"
TOPIC_STATUS = "/fridge/stage/status"
TOPIC_NUMBERS = "/fridge/stage/numbers"
TOPIC_SEARCH = "/fridge/stage/search"
TOPIC_SEARCH_CALL = "/fridge/stage/search_call"
TOPIC_STEP = "/fridge/stage/step"
NUMBERS = (
    "stage_index",
    "seconds_in_stage",
    "jaw",
    "door_deg_from_hand",
    "path_deviation_deg",
    "tool_to_grasp_cm",
    # from here on: WS11-VIZ1 (appended, so the first six keep their places in a layout)
    "hand_force_opening_n",  # the hand's force on the door along the arc, opening it (+); rest value taken off
    "hand_force_to_hinge_n",  # ... along the door, toward the hinge (+)
    "hand_force_n",  # ... its size, all three axes
    "grip_latch",  # the jaw reading the grip check latched at the grasp
    "grip_lost_above",  # the jaw reading past which the grip check calls the bar lost
    "seal_broken",  # 0 until the opening force has peaked and collapsed, then 1
    "planner_calls",  # planner requests so far in this goal
    "planner_failed",  # ... that returned no plan
    "waiting",  # 1 while the goal waits at a stop_after stop
    "chair_moved_m",  # odometry: how far the chair is from where the goal started (drive_base goals only)
    "arm_to_fridge_plane_m",  # arm_mount's origin to the closed door's front plane, less the chair's travel toward it
)
POLL_HZ = 5.0
PULL_HZ = 25.0  # from the jaw close to the release: the seal lets go in about 0.1 s (WS11-REAL1)
GRIP_LOST_MARGIN = 0.05  # pull_checks.GRIP_LOST_MARGIN (a test pins the two together)
SEAL_MIN_PEAK_N = 8.0  # an opening force below this is not called a seal
SEAL_DROP = 0.4  # broken once the opening force is under this share of its peak
QUEUE_MAX = 1000  # items waiting for the view thread; beyond it the oldest is dropped and counted
DRAIN_MAX = 200  # items the view thread takes between two reads of the arm
END_WAIT_S = 0.5  # the longest end() waits for the view thread to draw a goal's tail
SEAL_MAX_DEG = 8.0  # the seal is looked for only this far into the pull
# stop_after names -> the node's confirm phase that waits (Planner.confirm_phase; "plan" is confirm_plan, after the
# look). For each: is the hand on the handle while it waits, and the way out if the goal is stopped there.
STOPS = {
    "look": ("plan", False, "arm at the look pose, jaws open, nothing has moved: stop, or cancel the goal"),
    "search": ("approach", False, "arm at the look pose, jaws open, nothing has moved: stop, or cancel the goal"),
    "approach": (
        "close",
        False,
        "jaws open round the bar: stop, then a goal with release_only true (a checked straight back-off against the "
        "door as saved; it refuses and leaves the arm untouched if that does not plan). NOT go_to_start from here: "
        "it plans in an empty world",
    ),
    "close": ("pull", True, "JAWS ON THE BAR, door closed: the only way out is a goal with release_only true"),
    "pull": ("release", True, "JAWS ON THE BAR, door part open and held by the arm: release_only true"),
    "release": (
        "withdraw",
        False,
        "jaws open, hand still at the bar, the door free at the pull angle: release_only true backs the hand off",
    ),
}
STOP_BEFORE = {phase: name for name, (phase, _, _) in STOPS.items()}

# (stage index, name, the line that starts it). The first match wins; a stage never goes backwards within one look
STAGES = (
    (1, "look", r"===== OPEN: detect"),
    (2, "handle and door", r"detections agree to"),
    (3, "hinge and door model", r"hinge: (?:handle|grasp) \+ measured offset"),
    (5, "grasp search", r"tried first \(worked before\)|candidate rejected|^\s*plan: |open preflight:|hook preflight:"),
    (6, "approach", r"^approach: \d+ leg"),
    (7, "jaw close", r"gripper after close:|^\s*the grasp is on the plan"),  # the second: the Hook, before its pinch
    (8, "pull", r"^swing: \d+ leg"),
    (9, "release", r"^SWING (?:DONE|SHORT)|hook angle from the tool"),
    (10, "round the door and push", r"===== off the handle, round the door|===== back off after hook pull"),
    (11, "withdrawn", r"PUSH-OPEN DONE|BACK OFF AFTER HOOK PULL DONE"),
    (0, "done", r"^OPEN (?:OK|STOPPED)"),
)
STAGE_NAMES = {i: name for i, name, _ in STAGES} | {4: "collision world"}
_F = r"([-+]?\d+(?:\.\d+)?)"
_NUMBERS = (
    ("sam3_ms", rf"SAM 3: \d+ instance\(s\) \(\d+ instances? in {_F} ms"),
    ("looks_agree_cm", rf"detections agree to {_F} cm"),
    ("yaw_deg", rf"placement: handle x [-\d.]+ y [-\d.]+, yaw {_F} deg"),
    ("grasp_range_m", rf"grasp \[[^\]]+\]\s+range {_F}"),
    ("preflight_s", rf"open preflight: {_F} s of the"),
    ("hook_preflight_s", rf"hook preflight: {_F} s of the"),
    ("preflight_allowed_s", rf"open preflight: [\d.]+ s of the {_F} s allowed"),
    ("plans", rf"open preflight: [\d.]+ s of the \d+ s allowed, {_F} plans"),
    ("s_per_plan", rf"plans, {_F} s a plan"),
    ("look_age_s", rf"planned on is {_F} s old"),
    ("approach_planned_s", rf"^approach: \d+ leg\(s\), {_F} s"),
    ("grasp_tracking_cm", rf"grasp: tracking {_F} cm"),
    ("jaw_after_close", rf"gripper after close: {_F}"),
    ("grasp_gap_mm", rf"estimated gap {_F} mm"),
    ("jaw_current", rf"motor current {_F}"),
    ("grasp_joints_off_deg", rf"the grasp (?:is on the plan \(|joints are ){_F} deg off"),
    ("swing_planned_s", rf"^swing: \d+ leg\(s\), {_F} s"),
    ("arc_radius_m", rf"hinge from the swing's arc: \[[^\]]+\], radius {_F} m"),
    ("arc_rms_mm", rf"radius [\d.]+ m, {_F} mm RMS"),
    ("hinge_shift_cm", rf"{_F} cm from the estimate"),
    ("door_deg_after_pull", rf"^SWING [A-Z ]+: door ~{_F} deg"),
    ("jaw_after_release", rf"released: gripper {_F}"),
    ("push_planned_s", rf"push-open: \d+ leg\(s\), {_F} s"),
    ("chair_advised_back_cm", rf"-> move the wheelchair ~{_F} cm back"),
    ("chair_advised_closer_cm", rf"-> move the wheelchair ~{_F} cm (?:closer|forward)"),
    ("chair_advised_left_cm", rf"-> move the wheelchair ~{_F} cm to its left"),
    ("chair_advised_right_cm", rf"-> move the wheelchair ~{_F} cm to its right"),
    ("chair_commanded_back_cm", rf"driving the wheelchair ~?{_F} cm back"),
    ("chair_commanded_forward_cm", rf"driving the wheelchair ~?{_F} cm forward"),
    ("chair_drove_cm", rf"drive_base: stopped, moved {_F} cm"),
    ("hand_force_peak_n", rf"hand force \(driver estimate\): [\d.]+ N at rest, peak {_F} N"),
)
_VECTORS = (
    ("handle", r"handle \(mean\) \[([^\]]+)\]"),
    ("hinge", r"hinge: (?:handle|grasp) \+ measured offset \[[^\]]+\] \(door frame\) = \[([^\]]+)\]"),
)


def stage_of(line):
    """(index, name) of the stage `line` starts, or None."""
    for index, name, pattern in STAGES:
        if re.search(pattern, line):
            return index, name
    return None


def numbers_of(line):
    """The numbers one console line carries: {name: float or [floats]}."""
    out = {}
    for name, pattern in _NUMBERS:
        m = re.search(pattern, line)
        if m:
            out[name] = float(m.group(1))
    if "yaw_deg" in out:
        out["yaw_deg"] = -out["yaw_deg"]  # the placement line counts the other way; this is door_normal.yaw_deg's sign
    for name, pattern in _VECTORS:
        m = re.search(pattern, line)
        if m:
            out[name] = [float(x) for x in m.group(1).split()]
    if "candidate rejected" in line:
        out["rejected"] = 1.0
    if re.search(r"^\s*plan: ", line):
        out["plan"] = line.split("plan: ", 1)[1][:160]
    if "STOPPED" in line or "refus" in line.lower():
        out["stop"] = line.strip()[:240]
    return out


def door_geometry(handle, normal, measured, hinge_direction=1):
    """The door as the open builds it from the handle and the node's measured parameters (open_door.configure,
    door_common.open_door.hinge_measured): {hinge (3,), face (3,) the face point behind the handle, along (3,) unit
    toward the hinge, n (3,) unit outward, centre (3,) of the door face, width, height, yaw_deg}."""
    n = np.r_[np.asarray(normal, float)[:2], 0.0]
    n /= np.linalg.norm(n)
    along = hinge_direction * np.cross(n, [0.0, 0.0, 1.0])
    h = np.asarray(handle, float)
    face = h - n * measured["handle_centre_to_face_m"]
    hinge = h - n * (measured["handle_centre_to_face_m"] + measured["pin_behind_face_m"])
    hinge = hinge + along * measured["hinge_along_door_m"]
    width = measured["door_width_m"]
    height = measured["door_above_handle_m"] + measured["door_below_handle_m"]
    centre = face + along * (measured["hinge_along_door_m"] - width / 2)
    centre[2] = h[2] + (measured["door_above_handle_m"] - measured["door_below_handle_m"]) / 2
    return dict(
        hinge=hinge,
        face=face,
        along=along,
        n=n,
        centre=centre,
        width=width,
        height=height,
        yaw_deg=float(np.degrees(np.arctan2(n[1], -n[0]))),
    )


def _marker(ns, mid, kind, color, *, pos=(0, 0, 0), quat=(0, 0, 0, 1), scale=(0.01, 0.01, 0.01), points=(), text=""):
    return dict(
        text=text,
        ns=ns,
        id=mid,
        type=kind,
        color=tuple(float(c) for c in color),
        pos=tuple(float(x) for x in pos),
        quat=tuple(float(x) for x in quat),
        scale=tuple(float(x) for x in scale),
        points=[tuple(float(x) for x in p) for p in points],
    )


def look_markers(handle, normal, measured, hinge_direction=1):
    """Marker specs of one detection: handle point, bar, door plane patch, door normal, hinge axis."""
    g = door_geometry(handle, normal, measured, hinge_direction)
    h = np.asarray(handle, float)
    half = measured["handle_length_m"] / 2
    yaw = R.from_euler("z", np.arctan2(g["n"][1], g["n"][0])).as_quat()  # the patch's thin axis (x) along the normal
    lo, hi = h[2] - measured["door_below_handle_m"], h[2] + measured["door_above_handle_m"]
    return [
        _marker("handle", 0, "sphere", (1, 0, 0, 1), pos=h, scale=(0.025, 0.025, 0.025)),
        _marker("bar", 0, "line_strip", (0, 1, 0, 1), scale=(0.012, 0, 0), points=[h - [0, 0, half], h + [0, 0, half]]),
        _marker(
            "door_plane",
            0,
            "cube",
            (1, 0.6, 0, 0.35),
            pos=g["centre"],
            quat=yaw,
            scale=(0.004, g["width"], g["height"]),
        ),
        _marker("door_normal", 0, "arrow", (1, 0, 0, 1), scale=(0.008, 0.016, 0.03), points=[h, h + 0.15 * g["n"]]),
        _marker(
            "hinge",
            0,
            "line_strip",
            (1, 0, 1, 1),
            scale=(0.012, 0, 0),
            points=[[*g["hinge"][:2], lo], [*g["hinge"][:2], hi]],
        ),
    ]


def world_markers(obstacles):
    """Marker specs of a collision world (PlannerWorld's obstacle dicts: name, position, rpy_deg, dims)."""
    out = []
    for i, box in enumerate(obstacles):
        quat = R.from_euler("xyz", box["rpy_deg"], degrees=True).as_quat()
        out.append(_marker("world", i, "cube", (0.2, 0.5, 1, 0.25), pos=box["position"], quat=quat, scale=box["dims"]))
    return out


def arc_points(door, to_deg, step_deg=2.0):
    """Where the point the hand holds on the bar goes as the door opens to `to_deg` about the plan's hinge."""
    hinge = np.asarray(door["hinge"], float)
    hold = np.asarray(door.get("closed_hold_pos") or door["closed_grasp_pos"], float)
    sign = float(door.get("open_sign", 1.0))
    degs = np.arange(0.0, to_deg + 1e-6, step_deg)
    return [hinge + R.from_euler("z", sign * d, degrees=True).apply(hold - hinge) for d in degs]


def plan_markers(plan, push_to_deg=90.0):
    """Marker specs of the chosen plan: the grasp pose as three axes, the handle's arc to the pull angle and on to the
    push target, the hinge the plan uses, and the tool's path through the approach and the swing goals."""
    cand, door = plan["cand"], plan["door"]
    pos, rot = np.asarray(cand["pos"], float), R.from_quat(cand["quat"]).as_matrix()
    out = [
        _marker("grasp", k, "arrow", color, scale=(0.006, 0.012, 0.02), points=[pos, pos + 0.08 * rot[:, k]])
        for k, color in enumerate(((1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1)))
    ]
    swing = float(plan["swing_deg"])
    out.append(_marker("arc", 0, "line_strip", (0, 1, 1, 1), scale=(0.008, 0, 0), points=arc_points(door, swing)))
    rest = arc_points(door, push_to_deg)[len(arc_points(door, swing)) - 1 :]
    if len(rest) > 1:
        out.append(_marker("arc", 1, "line_strip", (0, 1, 1, 0.4), scale=(0.004, 0, 0), points=rest))
    hinge = np.asarray(door["hinge"], float)
    z = door.get("door_z") or [hinge[2] - 0.4, hinge[2] + 0.4]
    out.append(
        _marker(
            "plan_hinge",
            0,
            "line_strip",
            (1, 1, 1, 1),
            scale=(0.006, 0, 0),
            points=[[*hinge[:2], z[0]], [*hinge[:2], z[1]]],
        )
    )
    for k, key in enumerate(("approach", "swing")):
        pts = []
        for goal in plan[key].goals:
            pts += [p for p, _ in goal.through] if goal.through else [goal.pos]
        if len(pts) > 1:
            out.append(_marker("tool_path", k, "line_strip", (1, 1, 0, 0.9), scale=(0.005, 0, 0), points=pts))
    return out


def planned_joints(plan):
    """{name_t, name_q: arrays} of every joined trajectory the plan holds now: approach, swing, and what follows the
    release (its `after`), for stage_plan.npz and the live path deviation."""
    out = {}
    motions = {"approach": plan.get("approach"), "swing": plan.get("swing"), "light_swing": plan.get("light_swing")}
    after = plan.get("after")
    for name in ("motion", "push"):
        motions[f"after_{name}"] = getattr(after, name, None)
    for name, motion in motions.items():
        joined = getattr(motion, "joined", None)
        if joined is not None and len(joined.t):
            out[f"{name}_t"] = np.asarray(joined.t, np.float32)
            out[f"{name}_q"] = np.asarray(joined.q, np.float32)
    return out


def path_deviation_deg(q, planned):
    """The largest joint's distance (deg) from measured joints `q` to the nearest sample of any planned trajectory."""
    paths = [v for k, v in planned.items() if k.endswith("_q")]
    if not paths:
        return float("nan")
    d = np.vstack(paths) - np.asarray(q, float)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return float(np.degrees(np.min(np.max(np.abs(d), axis=1))))


def hand_angle_deg(door, ee):
    """open_door.hand_angle without its imports: the door's opening from the hand's pose, unsigned."""
    ref = np.asarray(door.get("closed_hold_pos") or door["closed_grasp_pos"], float)[:2]
    p = np.asarray(ee[:3], float)
    if door.get("hold_in_tool") is not None and len(ee) >= 7:
        p = p + R.from_quat(np.asarray(ee[3:7], float)).apply(np.asarray(door["hold_in_tool"], float))
    d, g = p[:2] - np.asarray(door["hinge"], float)[:2], ref - np.asarray(door["hinge"], float)[:2]
    return abs(float(np.degrees(np.arctan2(g[0] * d[1] - g[1] * d[0], g @ d))))


def hand_force(door, ee, force, rest):
    """The hand's force on the door at the bar, from the driver's wrench estimate `force` (what the world applies to
    the arm, arm_mount; `rest`: its value with the jaws open, taken off): (opening, to_hinge, size) in N. opening is
    along the arc in the direction the door opens, to_hinge along the door toward the pin. WS11-REAL1's convention;
    the estimate is good to a few N."""
    f = -(np.asarray(force, float)[:3] - np.asarray(rest, float)[:3])
    hinge = np.asarray(door["hinge"], float)[:2]
    r = np.asarray(ee[:2], float) - hinge
    r = r / max(float(np.linalg.norm(r)), 1e-9)
    sign = float(door.get("open_sign", 1.0))
    tangent = sign * np.array([-r[1], r[0]])
    return float(f[:2] @ tangent), float(-(f[:2] @ r)), float(np.linalg.norm(f))


class SealWatch:
    """The seal in the pull's opening force: its peak in the first SEAL_MAX_DEG, and where the force then collapsed."""

    def __init__(self):
        self.peak_n, self.peak_deg, self.broke_deg, self.broke_pos = 0.0, None, None, None

    def sample(self, door_deg, opening_n, pos):
        """One reading while the hand holds the bar. Returns True on the reading that marks the break."""
        if self.broke_deg is not None or not np.isfinite(door_deg) or not np.isfinite(opening_n):
            return False
        if door_deg <= SEAL_MAX_DEG and opening_n > self.peak_n:
            self.peak_n, self.peak_deg = float(opening_n), float(door_deg)
        if self.peak_n >= SEAL_MIN_PEAK_N and opening_n < SEAL_DROP * self.peak_n:
            self.broke_deg, self.broke_pos = float(door_deg), [float(x) for x in pos[:3]]
            return True
        return False

    def numbers(self):
        out = {}
        if self.peak_deg is not None:
            out.update(seal_peak_n=round(self.peak_n, 1), seal_peak_deg=round(self.peak_deg, 1))
        if self.broke_deg is not None:
            out["seal_broke_deg"] = round(self.broke_deg, 1)
        return out


def failure_kind(message):
    """A planner answer's class: ok, ik_fail (no collision-free solution AT the goal), validation (the blend's
    post-validation), start (the start state refused), timeout, busy, end_error, joint_limit (a leg solved here ran
    into a joint's margin), or other."""
    if not message:
        return "ok"
    text = str(message)
    for kind, needle in (
        ("ik_fail", "IK_FAIL"),
        ("validation", "VALIDATION"),
        ("start", "START_STATE"),
        ("timeout", "TIMEOUT"),
        ("timeout", "timed out"),
        ("busy", "busy"),
        ("end_error", "cm from its goal"),
        ("joint_limit", "of its limit"),
    ):
        if needle in text:
            return kind
    return "other"


class SearchLog:
    """Every planner request of one goal, in order. No ROS: `now` is passed in.

    A row: n, t_s (since the goal started), seconds, kind (plan: cuRobo to a pose or joints; blend: cuRobo joining a
    motion; check: another cuRobo request, e.g. the start; local: a leg along the door solved here, its cuRobo
    segment checks counted in `checks` and inside its seconds; reused: an answer this goal already had), label, ok,
    why (failure_kind), message, pos (the tool goal, plan and local rows), stage (the open's stage index then),
    candidate and verdict (filled when the search says what became of the grasp candidate the row belongs to)."""

    MAX_ROWS = 400

    def __init__(self):
        self.rows, self.reused, self.candidates, self._open = [], 0, [], 0

    def add(self, kind, label, ok, message, seconds, now, *, pos=None, stage=0, checks=0):
        if kind == "reused":
            self.reused += 1
            return None
        if len(self.rows) >= self.MAX_ROWS:
            return None
        row = dict(
            n=len(self.rows) + 1,
            t_s=round(float(now), 2),
            seconds=round(float(seconds), 3),
            kind=kind,
            label=str(label)[:80],
            ok=bool(ok),
            why="ok" if ok else failure_kind(message) if message else "other",
            message="" if ok else " ".join(str(message).split())[:200],
            pos=None if pos is None else [round(float(x), 4) for x in np.asarray(pos, float)[:3]],
            stage=int(stage),
            checks=int(checks),
            candidate="",
            verdict="",
        )
        self.rows.append(row)
        return row

    def line(self, text):
        """The search's own lines close a candidate: rows since the last one are that candidate's."""
        name = verdict = None
        if "candidate rejected " in text:
            try:
                item = json.loads(text.split("candidate rejected ", 1)[1])
            except ValueError:
                item = {}
            name = str(item.get("candidate", "?"))
            verdict = "rejected: " + str(item.get("reason", ""))[:160]
        elif re.search(r"^\s*plan: ", text):
            name, verdict = text.split("plan: ", 1)[1].split(";")[0][:80], "used"
        elif "preflight selected the stationary hook pull" in text:
            name, verdict = "hook pull " + text.split("(", 1)[-1].rstrip(")")[:60], "used"
        if name is None:
            return False
        rows = self.rows[self._open :]
        for row in rows:
            row["candidate"], row["verdict"] = name, verdict
        self._open = len(self.rows)
        self.candidates.append(
            dict(
                candidate=name,
                verdict=verdict,
                requests=len(rows),
                failed=sum(not r["ok"] for r in rows),
                seconds=round(sum(r["seconds"] for r in rows), 2),
            )
        )
        return True

    def summary(self):
        rows = self.rows
        by = {}
        for r in rows:
            if not r["ok"]:
                by[r["why"]] = by.get(r["why"], 0) + 1
        return dict(
            requests=len(rows),
            failed=sum(not r["ok"] for r in rows),
            failed_by_kind=by,
            failed_seconds=round(sum(r["seconds"] for r in rows if not r["ok"]), 2),
            seconds=round(sum(r["seconds"] for r in rows), 2),
            reused=self.reused,
        )

    def table(self):
        return dict(summary=self.summary(), candidates=self.candidates, rows=self.rows)


def search_text(table):
    """The search table as text for a terminal."""
    s = table["summary"]
    out = [
        f"{s['requests']} planner requests, {s['seconds']:.1f} s; {s['failed']} failed ({s['failed_seconds']:.1f} s): "
        + (", ".join(f"{k} {v}" for k, v in sorted(s["failed_by_kind"].items())) or "none")
        + f"; {s['reused']} answers reused",
        f"{'n':>3} {'t s':>7} {'took':>6} {'stage':>5} {'kind':<6} {'result':<11} {'leg':<34} candidate -> verdict",
    ]
    for r in table["rows"]:
        verdict = f"{r['candidate'][:30]} -> {r['verdict'][:60]}" if r["candidate"] else ""
        out.append(
            f"{r['n']:>3} {r['t_s']:>7.1f} {r['seconds']:>6.2f} {r['stage']:>5} {r['kind']:<6} {r['why']:<11} "
            f"{r['label'][:34]:<34} {verdict}"
        )
    for c in table["candidates"]:
        out.append(
            f"  candidate {c['candidate'][:40]}: {c['requests']} requests ({c['failed']} failed), {c['seconds']:.1f} s "
            f"-> {c['verdict'][:110]}"
        )
    return "\n".join(out)


SEARCH_COLOURS = {
    "ok": (0.1, 0.9, 0.1, 0.9),
    "ik_fail": (1.0, 0.1, 0.1, 0.9),
    "validation": (1.0, 0.6, 0.0, 0.9),
}


def search_markers(rows, limit=150):
    """Marker specs of the planner requests that had a tool goal: a small ball at each, green when it planned, red for
    no solution at the goal, orange for a failed validation, grey otherwise; failures carry their row number."""
    out, seen = [], {}
    for row in rows:
        if row["pos"] is None:
            continue
        key = tuple(np.round(row["pos"], 3))
        seen[key] = row  # the same goal asked again: its last answer
    for i, row in enumerate(list(seen.values())[-limit:]):
        colour = SEARCH_COLOURS.get(row["why"], (0.6, 0.6, 0.6, 0.9))
        size = 0.016 if row["ok"] else 0.024
        out.append(_marker("search", i, "sphere", colour, pos=row["pos"], scale=(size, size, size)))
        if not row["ok"]:
            p = np.asarray(row["pos"], float) + [0, 0, 0.025]
            out.append(_marker("search_n", i, "text", (1, 1, 1, 1), pos=p, scale=(0, 0, 0.02), text=str(row["n"])))
    return out


LEG_COLOURS = (
    (1, 0.4, 0.8, 1),
    (0.4, 0.8, 1, 1),
    (1, 0.8, 0.2, 1),
    (0.5, 1, 0.5, 1),
    (1, 0.5, 0.2, 1),
    (0.8, 0.8, 1, 1),
)


def after_legs(plan):
    """What follows the release, leg by leg: [{label, seconds (the leg's own plan, before blending), points}]."""
    after = plan.get("after")
    out = []
    for name in ("motion", "push"):
        motion = getattr(after, name, None)
        if motion is None:
            continue
        for goal, leg in zip(motion.goals, motion.legs, strict=False):
            pts = [p for p, _ in goal.through] if goal.through else [goal.pos]
            t = getattr(leg, "t", ())
            out.append(dict(label=str(goal.label)[:60], seconds=round(float(t[-1]), 2) if len(t) else 0.0, points=pts))
    return out


def after_markers(legs, start):
    """Marker specs of the legs after the release: each leg's tool path in its own colour, from `start` (where the
    hand lets go), with its number at its end."""
    out, last = [], np.asarray(start, float)[:3]
    for i, leg in enumerate(legs):
        pts = [last, *leg["points"]]
        colour = LEG_COLOURS[i % len(LEG_COLOURS)]
        out.append(_marker("after_path", i, "line_strip", colour, scale=(0.006, 0, 0), points=pts))
        last = np.asarray(pts[-1], float)
        out.append(
            _marker("after_n", i, "text", (1, 1, 1, 1), pos=last + [0, 0, 0.03], scale=(0, 0, 0.025), text=f"{i + 1}")
        )
    return out


def base_markers(handle, normal, measured, hinge_direction=1, numbers=None, path=()):
    """The top-down picture, in the arm frame the goal started in (z 0): the fridge's front plane that the chair
    must not cross (a red line 1.2 m each way and a low wall), the chair's start (white cross), the node's advised
    move (yellow arrow), the commanded drive (cyan arrow) and the odometry path so far (green)."""
    g = door_geometry(handle, normal, measured, hinge_direction)
    face, along = g["face"], g["along"]
    a, b = face + 1.2 * along, face - 1.2 * along
    yaw = R.from_euler("z", np.arctan2(g["n"][1], g["n"][0])).as_quat()
    out = [
        _marker("base_plane", 0, "line_strip", (1, 0, 0, 1), scale=(0.02, 0, 0), points=[[*a[:2], 0], [*b[:2], 0]]),
        _marker("base_plane", 1, "cube", (1, 0, 0, 0.12), pos=[*face[:2], 0.1], quat=yaw, scale=(0.004, 2.4, 0.2)),
        _marker("base_chair", 0, "line_strip", (1, 1, 1, 1), scale=(0.01, 0, 0), points=[[-0.1, 0, 0], [0.1, 0, 0]]),
        _marker("base_chair", 1, "line_strip", (1, 1, 1, 1), scale=(0.01, 0, 0), points=[[0, -0.1, 0], [0, 0.1, 0]]),
    ]
    n = numbers or {}
    advised = (
        np.array(
            [
                n.get("chair_advised_closer_cm", 0.0) - n.get("chair_advised_back_cm", 0.0),
                n.get("chair_advised_left_cm", 0.0) - n.get("chair_advised_right_cm", 0.0),
                0.0,
            ]
        )
        / 100.0
    )
    if np.linalg.norm(advised) > 1e-3:
        out.append(
            _marker("base_advised", 0, "arrow", (1, 1, 0, 1), scale=(0.015, 0.035, 0.05), points=[[0, 0, 0], advised])
        )
    commanded = (n.get("chair_commanded_forward_cm", 0.0) - n.get("chair_commanded_back_cm", 0.0)) / 100.0
    if abs(commanded) > 1e-3:
        out.append(
            _marker(
                "base_commanded",
                0,
                "arrow",
                (0, 1, 1, 1),
                scale=(0.015, 0.035, 0.05),
                points=[[0, 0, 0.02], [commanded, 0, 0.02]],
            )
        )
    if len(path) > 1:
        pts = [[float(x), float(y), 0.01] for x, y in path]
        out.append(_marker("base_path", 0, "line_strip", (0, 1, 0, 1), scale=(0.012, 0, 0), points=pts))
    return out


def plane_distance(handle, normal, measured, hinge_direction=1, moved=(0.0, 0.0)):
    """arm_mount's origin to the closed door's front plane (m), with the chair `moved` (x, y) from where it looked."""
    g = door_geometry(handle, normal, measured, hinge_direction)
    return float((np.r_[np.asarray(moved, float)[:2], 0.0] - g["face"]) @ g["n"])


def chair_travel(odom0, odom):
    """(x, y) of the chair now in the frame it had at `odom0`; both (x, y, yaw) in the odometry frame."""
    dx, dy = odom[0] - odom0[0], odom[1] - odom0[1]
    c, s = np.cos(odom0[2]), np.sin(odom0[2])
    return float(c * dx + s * dy), float(-s * dx + c * dy)


def project(points, K, base_T_cam):
    """Arm-frame points -> pixels (N, 2) and camera depth (N,)."""
    P = np.atleast_2d(np.asarray(points, float))
    T = np.asarray(base_T_cam, float)
    C = (P - T[:3, 3]) @ T[:3, :3]
    z = np.where(np.abs(C[:, 2]) < 1e-6, 1e-6, C[:, 2])
    return np.stack([K[0, 0] * C[:, 0] / z + K[0, 2], K[1, 1] * C[:, 1] / z + K[1, 2]], axis=1), C[:, 2]


def overlay(frame, det, measured, hinge_direction=1, text=()):
    """The look's colour image (as the camera gave it) with the picked mask tinted, and -- when the look was accepted
    -- the handle point, the bar, the door normal, the door model's outline and the hinge axis projected onto it.
    `text`: lines written in the corner. Returns a uint8 image the size of the frame."""
    import cv2  # here: the tests of the pure parts run without it

    img = np.ascontiguousarray(frame["rgb"]).copy()
    mask = frame.get("handle_mask")
    if mask is not None:
        m = np.asarray(mask, bool)
        img[m] = (0.5 * img[m] + 0.5 * np.array([0, 255, 255])).astype(np.uint8)
    K, T = frame.get("K"), frame.get("base_T_cam")
    if det is not None and K is not None and T is not None:
        h, n = np.asarray(det["handle"], float), np.asarray(det["normal"], float)
        g = door_geometry(h, n, measured, hinge_direction)
        half = measured["handle_length_m"] / 2
        lo, hi = h[2] - measured["door_below_handle_m"], h[2] + measured["door_above_handle_m"]
        a = g["face"] + g["along"] * measured["hinge_along_door_m"]
        b = a - g["along"] * g["width"]
        lines = (
            (
                [a + [0, 0, lo - a[2]], b + [0, 0, lo - b[2]], b + [0, 0, hi - b[2]], a + [0, 0, hi - a[2]]],
                (0, 165, 255),
                True,
            ),
            ([[*g["hinge"][:2], lo], [*g["hinge"][:2], hi]], (255, 0, 255), False),
            ([h - [0, 0, half], h + [0, 0, half]], (0, 255, 0), False),
            ([h, h + 0.10 * g["n"]], (0, 0, 255), False),
        )
        for pts, colour, closed in lines:
            uv, z = project(pts, K, T)
            if (z > 0.05).all():
                cv2.polylines(img, [np.round(uv).astype(np.int32)], closed, colour, 2)
        uv, z = project(h, K, T)
        if z[0] > 0.05:
            cv2.circle(img, tuple(int(round(x)) for x in uv[0]), 5, (0, 0, 255), -1)
    for i, line in enumerate(text):
        cv2.putText(img, line[:90], (6, 16 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
        cv2.putText(img, line[:90], (6, 16 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return img


def look_text(tag, attempt, det, detector):
    """The lines drawn on a look's image: what was accepted with its fit numbers, or why it was refused."""
    head = f"look {tag} try {attempt}"
    if det is None:
        why = getattr(detector, "last_miss", "") or "no handle proposal"
        return [f"{head}: REFUSED", *[why[i : i + 88] for i in range(0, min(len(why), 264), 88)]]
    h, n = det["handle"], det["normal"]
    out = [f"{head}: handle [{h[0]:.3f} {h[1]:.3f} {h[2]:.3f}]  yaw {np.degrees(np.arctan2(n[1], -n[0])):+.1f} deg"]
    fit = getattr(detector, "last_door_normal", None)
    if fit is not None:
        out.append(
            f"model: {fit.inlier_fraction:.0%} inliers, {fit.footprint_fraction:.0%} footprint of {fit.points} pts, "
            f"{fit.rms_m * 1000:.1f} mm RMS"
        )
        plane = fit.debug.get("door_surface")
        if plane is not None:
            out.append(
                f"door strip: {plane.inliers}/{plane.points} pts, {plane.span_m * 100:.0f} cm, "
                f"{plane.rms_m * 1000:.1f} mm RMS"
            )
    return out


class Tracker:
    """The open's stage and numbers, read off the lines it says. No ROS: `now` is passed in."""

    def __init__(self):
        self.reset(0.0)

    def reset(self, now):
        self.t0 = now
        self.index, self.name, self.since = 0, "idle", now
        self.stages, self.numbers, self.last, self.run_dir = {}, {}, "", ""
        self.waiting, self._released = None, None

    def enter(self, index, name, now):
        if index == self.index:
            return False
        if self.name in self.stages:
            self.stages[self.name]["dur_s"] = round(now - self.since, 2)
        self.index, self.name, self.since = index, name, now
        self.stages[name] = {"index": index, "start_s": round(now - self.t0, 2), "dur_s": None}
        return True

    def line(self, text, now):
        """Take one console line. Returns True when the stage changed."""
        self.last = text.strip()[:240]
        m = re.search(r"run log: (\S+)$", text)
        if m and not self.run_dir:
            self.run_dir = m.group(1)
        for key, value in numbers_of(text).items():
            if key == "rejected":
                self.numbers[key] = self.numbers.get(key, 0.0) + 1.0
            else:
                self.numbers[key] = value
        if "released: gripper" in text:
            self._released = now
        elif self._released is not None and re.search(r"^off the handle.*\d+ leg\(s\)", text.strip()):
            # the standstill between the jaws opening and the next motion: the re-plan after the release
            self.numbers["after_release_pause_s"] = round(now - self._released, 2)
            self._released = None
        hit = stage_of(text)
        return hit is not None and self.enter(*hit, now)

    def status(self, now):
        return {
            "stage": self.name,
            "stage_index": self.index,
            "seconds_in_stage": round(now - self.since, 2),
            "seconds_in_open": round(now - self.t0, 2),
            "stages": self.stages,
            "numbers": self.numbers,
            "last": self.last,
            "run_dir": self.run_dir,
            "waiting": self.waiting,
        }


class StageViz:
    """The node's publishers and hooks. Make one at startup (stage_viz_enabled); `begin` / `end` bracket an open."""

    def __init__(self, node, measured, hinge_direction=1):
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import Float32MultiArray, String
        from visualization_msgs.msg import MarkerArray

        latched = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
        )
        self.node, self.measured, self.hinge_direction = node, dict(measured), hinge_direction
        self._markers = node.create_publisher(MarkerArray, TOPIC_MARKERS, latched)
        self._image = node.create_publisher(CompressedImage, TOPIC_IMAGE, latched)
        self._status = node.create_publisher(String, TOPIC_STATUS, latched)
        self._numbers = node.create_publisher(Float32MultiArray, TOPIC_NUMBERS, 10)
        self._search = node.create_publisher(String, TOPIC_SEARCH, latched)
        self._search_call = node.create_publisher(String, TOPIC_SEARCH_CALL, 50)
        from rclpy.callback_groups import ReentrantCallbackGroup

        # the answer to a stop_after stop: an idle topic, heard while the action runs (its own callback group)
        self._answers, self._answered, self._waiting = collections.deque(maxlen=32), threading.Event(), None
        self._step = node.create_subscription(
            String, TOPIC_STEP, self._on_step, 10, callback_group=ReentrantCallbackGroup()
        )
        self.tracker = Tracker()
        self._lock = threading.Lock()
        self._thread = None
        self._queue, self._wake, self._done = collections.deque(), threading.Event(), threading.Event()
        self._ctx = (0, None, None, None, None, 0.0, "")  # begin's hand-over: goal number, arm, plans, base, ...
        self._seen = self._ended = self._flushed = self._dropped = 0
        self.goal = "0-0000"
        self._arm = self._plans = None
        self._plan_id, self._planned, self._saved, self._ticks = None, {}, (), 0
        self._shown, self._draw, self._failed, self._stale = {}, threading.Lock(), set(), None
        self.search = SearchLog()
        self._spent = 0.0  # seconds the view has used on the action's own thread in this goal
        self._goal = self._base = self._odom0 = self._look = None
        self._rest, self._latch, self._seal, self._path, self._after_id = None, None, SealWatch(), [], None
        self._search_saved, self._search_dirty = 0, False
        self._start()

    def _oops(self, where, error):
        """The first failure of each entry point goes to the node's log, once; the open carries on."""
        try:
            if where not in self._failed:
                self._failed.add(where)
                self.node.get_logger().warning(f"stage view: {where} failed, the open is unaffected: {error!r}")
        except Exception:  # noqa: BLE001, S110
            pass

    # -- the hooks: the action's thread. They copy and queue; nothing here publishes, encodes, locks or writes ---------

    def _put(self, kind, *payload):
        """Hand one item to the view thread. Never blocks and never raises; when the queue is full the oldest item
        is dropped and counted (view_dropped in the status)."""
        try:
            if len(self._queue) >= QUEUE_MAX:
                self._dropped += 1
                self._queue.popleft()
            self._queue.append((self._ctx[0], kind, payload))
            self._wake.set()
        except Exception as e:  # noqa: BLE001 -- the view never stops an open
            self._oops("the view's queue", e)

    def tee(self, output):
        """`output` (the node's logger) wrapped: every line goes there first, then to on_say."""

        def both(line):
            output(line)
            t0 = time.perf_counter()
            self.on_say(line)
            self._spent += time.perf_counter() - t0

        return both

    def on_say(self, line):
        self._put("say", line, time.monotonic())

    def on_look(self, frame, tag, attempt, det, detector):
        t0 = time.perf_counter()
        try:
            kept = {k: frame.get(k) for k in ("K", "base_T_cam")}
            kept["rgb"] = np.array(frame["rgb"])
            if frame.get("handle_mask") is not None:
                kept["handle_mask"] = np.array(frame["handle_mask"])
            self._put("look", kept, None if det is None else dict(det), look_text(tag, attempt, det, detector))
        except Exception as e:  # noqa: BLE001 -- the view never stops an open
            self._oops("on_look", e)
        self._spent += time.perf_counter() - t0

    def on_world(self, obstacles, label):
        t0 = time.perf_counter()
        try:
            self._put("world", list(obstacles), label)
        except Exception as e:  # noqa: BLE001 -- the view never stops an open
            self._oops("on_world", e)
        self._spent += time.perf_counter() - t0

    def begin(self, arm, plans, base=None):
        """An open starts. `arm`: get_state() is read at POLL_HZ; `plans`: the module whose LAST_PLAN is the plan (and
        LAST_CHECKS its checks). `base`: the node's base, read only once the goal has said it is driving it.
        Only hands the new goal to the view thread: whatever that thread still holds of the last goal is dropped."""
        try:
            gen = self._ctx[0] + 1
            self.goal = f"{gen}-{os.urandom(16).hex()}"  # what a stop's answer must name (wait_step)
            self._spent, self._dropped, self._goal = 0.0, 0, None
            stale = getattr(plans, "LAST_PLAN", None)  # the previous goal's plan, until this open clears it
            self._ctx = (gen, arm, plans, base, stale, time.monotonic(), self.goal)
            self._start()
            self._wake.set()
        except Exception as e:  # noqa: BLE001 -- the view never stops an open
            self._oops("begin", e)

    def end(self):
        """The open ended. The view thread draws and saves the goal's tail; this waits for that at most END_WAIT_S
        (a view that is stuck loses its tail, the action does not wait for it)."""
        try:
            self._done.clear()
            self._ended = self._ctx[0]
            self._wake.set()
            self._done.wait(END_WAIT_S)
        except Exception as e:  # noqa: BLE001 -- the view never stops an open
            self._oops("end", e)

    # -- the view thread: the only place that publishes, encodes, builds markers or writes a file ---------------------

    def _start(self):
        """The one view thread, for the life of the node: never a second while one is alive, however stuck."""
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, daemon=True, name="fridge-stage-view")
            self._thread.start()

    def _run(self):
        k, next_tick = 0, 0.0
        while True:
            try:
                live = self._ended != self._seen
                self._wake.wait(max(0.0, next_tick - time.monotonic()) if live else None)
                self._wake.clear()
                self._drain()
                if self._ended != self._seen:
                    if time.monotonic() >= next_tick:
                        fast = self.tracker.index in (7, 8)
                        next_tick = time.monotonic() + 1.0 / (PULL_HZ if fast else POLL_HZ)
                        k += 1
                        self._fenced("the 5 Hz read", self._tick, slow=not fast or k % int(PULL_HZ / POLL_HZ) == 0)
                elif self._flushed != self._seen:  # the goal ended: a dry goal ends within one period of its plan
                    self._flushed = self._seen
                    self._fenced("the last read", self._tick)
                    self._fenced("the last status", self.publish_status)
                    self._fenced("the last search table", self.publish_search)
                    if self._ended == self._ctx[0]:
                        self._done.set()
            except Exception as e:  # noqa: BLE001 -- the thread outlives any one failure
                self._oops("the view thread", e)
                time.sleep(0.05)

    def _fenced(self, where, work, *args, **kwargs):
        try:
            work(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            self._oops(where, e)

    def _drain(self):
        for _ in range(DRAIN_MAX):  # then a read, so a flood of lines cannot starve the numbers
            ctx = self._ctx
            if ctx[0] != self._seen:
                self._fenced("begin", self._reset, ctx)
            if not self._queue:
                return
            gen, kind, payload = self._queue.popleft()
            if gen == self._seen:  # else: the tail of a goal that is over
                self._fenced(kind, getattr(self, f"_do_{kind}"), *payload)
        self._wake.set()

    def _reset(self, ctx):
        self._seen, self._arm, self._plans, self._base, self._stale, t0, _ = ctx
        self._plan_id, self._planned, self._saved = None, {}, ()
        self.search = SearchLog()
        self._odom0, self._look = None, None
        self._rest, self._latch, self._seal, self._path, self._after_id = None, None, SealWatch(), [], None
        self._search_saved, self._search_dirty = 0, False
        with self._lock:
            self.tracker.reset(t0)
        self.publish_markers([], clear=("*",))

    def _do_say(self, line, now):
        with self._lock:
            changed = self.tracker.line(line, now)
            closed = self.search.line(line)
        if changed:
            self.publish_status()
        if closed:
            self._search_dirty = True  # published with the next read
        if "-> move the wheelchair" in line or "drive_base:" in line:
            self._draw_base()

    def _do_look(self, frame, det, text):
        import cv2
        from sensor_msgs.msg import CompressedImage

        img = overlay(frame, det, self.measured, self.hinge_direction, text)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            msg = CompressedImage()
            msg.header.stamp = self.node.get_clock().now().to_msg()
            msg.format = "jpeg"
            msg.data = jpg.tobytes()
            self._image.publish(msg)
        if det is not None:
            self.publish_markers(look_markers(det["handle"], det["normal"], self.measured, self.hinge_direction))
            self._look = (np.asarray(det["handle"], float), np.asarray(det["normal"], float))
            self._draw_base()

    def _do_world(self, obstacles, label):
        with self._lock:
            self.tracker.numbers["world_boxes"] = float(len(obstacles))
            self.tracker.numbers["world_label"] = label
            changed = self.tracker.index == 3 and self.tracker.enter(4, STAGE_NAMES[4], time.monotonic())
        if changed:
            self.publish_status()
        self.publish_markers(world_markers(obstacles), clear=("world",))

    def _do_note(self, args, kwargs, now):
        from std_msgs.msg import String

        with self._lock:
            row = self.search.add(*args, now - self.tracker.t0, stage=self.tracker.index, **kwargs)
        if row is not None:
            self._search_call.publish(
                String(data=f"{row['n']} {row['why']} {row['kind']} {row['label'][:40]} {row['seconds']:.2f}s")
            )

    def _do_settled(self, event):
        event.set()

    def settle(self, timeout_s=2.0):
        """Wait until the view thread has taken everything queued so far (tests and tools; never the action)."""
        event = threading.Event()
        self._put("settled", event)
        return event.wait(timeout_s)

    def _do_stop(self):
        """A stop began or ended (wait_step): the table and the status, each on its own."""
        self._fenced("the search table at a stop", self.publish_search)
        self.publish_status()

    # -- the planner's requests --------------------------------------------------------------------------------------

    def watch_planner(self, planner):
        """List every request `planner` (this goal's Planner) makes. Its `leg` and `_ask` are wrapped on the instance:
        each call is passed through untouched -- same arguments, same answer, same exception -- and noted after.
        Everything the wrappers do besides the call itself is fenced: the planner's answer always gets back."""
        try:
            leg, ask = planner.leg, planner._ask  # noqa: SLF001
        except AttributeError as e:
            self._oops("watch_planner", e)
            return

        def note(*args, **kwargs):
            t0 = time.perf_counter()
            self._put("note", args, kwargs, time.monotonic())
            self._spent += time.perf_counter() - t0

        inside = []  # the cuRobo requests made inside the leg being solved here (a leg along the door)

        def watched_leg(goal, q_start, *args, **kwargs):
            local, before, t0 = False, None, time.monotonic()
            try:
                self._goal = goal
                inside.clear()
                local = getattr(goal, "path", "free") != "free"
                before = getattr(planner, "cached", 0)
                if local:
                    inside.append(0)
            except Exception as e:  # noqa: BLE001 -- the request is made all the same
                self._oops("the leg display", e)
            try:
                out = leg(goal, q_start, *args, **kwargs)
            finally:
                checks = inside[0] if inside else 0
                inside.clear()
            try:
                if getattr(planner, "cached", 0) != before:
                    note("reused", goal.label, out[0] is not None, out[1], 0.0)
                elif local:
                    took = time.monotonic() - t0
                    note("local", goal.label, out[0] is not None, out[1], took, pos=goal.pos, checks=checks)
            except Exception as e:  # noqa: BLE001 -- preserve the planner's answer
                self._oops("the leg display", e)
            return out

        def watched_ask(request, label):
            t0 = time.monotonic()
            res = ask(request, label)
            try:
                if inside:  # counted in its leg's row
                    inside[0] += 1
                    return res
                goal = self._goal
                pos = goal.pos if goal is not None and getattr(goal, "label", None) == label else None
                kind = "plan" if pos is not None else "blend" if "blend" in str(label) else "check"
                note(kind, label, res.success, res.message, time.monotonic() - t0, pos=pos)
            except Exception as e:  # noqa: BLE001 -- preserve the planner's answer
                self._oops("the request display", e)
            return res

        planner.leg, planner._ask = watched_leg, watched_ask  # noqa: SLF001

    def publish_search(self):
        from std_msgs.msg import String

        with self._lock:
            table = self.search.table()
            text = json.dumps(table)
            run_dir = self.tracker.run_dir
        self._search.publish(String(data=text))
        saved, self._search_saved = self._search_saved, len(table["rows"])
        if run_dir and len(table["rows"]) != saved:
            with open(f"{run_dir}/stage_search.json", "w") as f:
                f.write(text)
        self.publish_markers(search_markers(table["rows"]), clear=("search", "search_n"))

    # -- stopping after a stage --------------------------------------------------------------------------------------

    def _on_step(self, msg):
        self._answers.append(str(msg.data).strip())  # every answer is kept (the last 32), none overwrites another
        self._answered.set()

    def _log(self, level, text):
        try:
            logger = self.node.get_logger()
            if level == "warning":
                logger.warning(text)
            else:
                logger.info(text)
        except Exception:  # noqa: BLE001, S110 -- a wait does not end on a log line
            pass

    def wait_step(self, name, timeout_s, checkpoint):
        """Wait at the stop after stage `name` for "continue <name> <goal>" or "stop <name> <goal>" on TOPIC_STEP,
        <goal> being a unique wait token (`waiting.goal`; `waiting.answer` lists both answers). Anything
        else is ignored: another stage's or another goal's answer, a bare "stop", and whatever was sent before
        this wait began. Returns "continue", "stop" or "timeout". `checkpoint` is the action's: it raises on a
        cancel. The arm holds; nothing here moves, and nothing the view does can end the wait."""
        _, holding, way_out = STOPS[name]
        goal = f"{self.goal}-{os.urandom(8).hex()}"
        answers = {f"continue {name} {goal}": "continue", f"stop {name} {goal}": "stop"}
        deadline = time.monotonic() + timeout_s
        self._answers.clear()
        self._waiting = dict(
            after=name,
            goal=goal,
            action_goal=self.goal,
            holding_handle=holding,
            way_out=way_out,
            timeout_s=timeout_s,
            answer=list(answers),
        )
        self._put("stop")
        try:
            self._log(
                "info",
                f"stage view: STOPPED after {name!r} ({way_out}). Waiting {timeout_s:.0f} s for "
                f"'continue {name} {goal}' or 'stop {name} {goal}' on {TOPIC_STEP}",
            )
            while time.monotonic() < deadline:
                checkpoint()
                self._answered.wait(0.1)
                self._answered.clear()
                for _ in range(len(self._answers)):
                    if time.monotonic() >= deadline:
                        return "timeout"
                    text = self._answers.popleft()
                    if text in answers:
                        return answers[text]
                    self._log("warning", f"stage view: ignored {text!r}: waiting for one of {list(answers)}")
            return "timeout"
        finally:
            self._waiting = None
            self._put("stop")

    def _draw_base(self):
        try:
            if self._look is not None:
                with self._lock:
                    numbers = dict(self.tracker.numbers)
                specs = base_markers(*self._look, self.measured, self.hinge_direction, numbers, self._path)
                self.publish_markers(
                    specs, clear=("base_plane", "base_chair", "base_advised", "base_commanded", "base_path")
                )
        except Exception as e:  # noqa: BLE001
            self._oops("the top-down picture", e)

    def _read_base(self):
        """(chair travel m, x, y) from odometry, only in a goal that said it drives the base (it then has the
        subscription already); else zeros."""
        if self._base is None or not any(k.startswith("chair_commanded") for k in self.tracker.numbers):
            return 0.0, 0.0, 0.0
        o = self._base.odometry().pose.pose
        yaw = float(
            R.from_quat([o.orientation.x, o.orientation.y, o.orientation.z, o.orientation.w]).as_euler("zyx")[0]
        )
        pose = (float(o.position.x), float(o.position.y), yaw)
        if self._odom0 is None:
            self._odom0 = pose
        x, y = chair_travel(self._odom0, pose)
        if not self._path or np.hypot(x - self._path[-1][0], y - self._path[-1][1]) > 0.005:
            self._path.append((x, y))
            self._draw_base()
        return float(np.hypot(x, y)), x, y

    def _tick(self, slow=True):
        from std_msgs.msg import Float32MultiArray

        plan = getattr(self._plans, "LAST_PLAN", None)
        if plan is self._stale:
            plan = None
        if plan is not None and id(plan) != self._plan_id:
            self._plan_id = id(plan)
            self.publish_markers(plan_markers(plan), clear=("grasp", "arc", "plan_hinge", "tool_path"))
        if plan is not None and slow:
            legs = after_legs(plan)
            after_id = tuple((leg["label"], leg["seconds"]) for leg in legs)
            if legs and after_id != self._after_id:  # what follows the release, planned (or planned again)
                self._after_id = after_id
                start = plan["swing"].goals[-1].pos
                self.publish_markers(after_markers(legs, start), clear=("after_path", "after_n"))
                with self._lock:
                    self.tracker.numbers["after_legs"] = [dict(label=g["label"], seconds=g["seconds"]) for g in legs]
        if plan is not None and slow:
            planned = planned_joints(plan)
            signature = tuple((k, len(v), float(v[-1].sum())) for k, v in sorted(planned.items()))
            if signature != self._saved:  # a trajectory was joined or planned again: keep it with the run
                self._planned, self._saved = planned, signature
                if self.tracker.run_dir:
                    np.savez_compressed(f"{self.tracker.run_dir}/stage_plan.npz", **planned)
        st = self._arm.get_state()
        jaw = float(st["gripper_pos"])
        door = dev = grasp = float("nan")
        if plan is not None:
            if jaw > 0.5:
                door = hand_angle_deg(plan["door"], st["ee_pos"])
            dev = path_deviation_deg(st["position"], self._planned)
            grasp = 100.0 * float(np.linalg.norm(np.asarray(st["ee_pos"][:3]) - np.asarray(plan["cand"]["pos"])))
        now = time.monotonic()
        stage = self.tracker.index
        nan = float("nan")
        opening = to_hinge = size = nan
        force = None
        if hasattr(self._arm, "ee_state"):
            try:
                force = np.asarray(self._arm.ee_state().force, float)
            except Exception:  # noqa: BLE001 -- no wrench this tick
                force = None
        if force is not None and jaw <= 0.2 and stage <= 7:
            self._rest = force  # the wrench with the jaws open, before the grasp: taken off the pull's readings
        if force is not None and self._rest is not None and plan is not None:
            opening, to_hinge, size = hand_force(plan["door"], st["ee_pos"], force, self._rest)
        if stage == 7 and jaw > 0.2:
            self._latch = jaw  # the last reading before the pull starts: what the grip check latches
        if stage == 8 and np.isfinite(door) and self._seal.sample(door, opening, st["ee_pos"]):
            p = self._seal.broke_pos
            self.publish_markers(
                [
                    _marker("seal", 0, "sphere", (1, 1, 1, 1), pos=p, scale=(0.03, 0.03, 0.03)),
                    _marker(
                        "seal",
                        1,
                        "text",
                        (1, 1, 1, 1),
                        pos=[p[0], p[1], p[2] + 0.05],
                        scale=(0, 0, 0.025),
                        text=f"seal {self._seal.peak_n:.0f} N, gone by {self._seal.broke_deg:.1f} deg",
                    ),
                ]
            )
        moved, mx, my = self._read_base() if slow else (nan, 0.0, 0.0)
        plane = nan
        if slow and self._look is not None:
            plane = plane_distance(*self._look, self.measured, self.hinge_direction, (mx, my))
        with self._lock:
            self.tracker.waiting = self._waiting
            latch = nan if self._latch is None else self._latch
            summary = self.search.summary()
            values = [float(stage), now - self.tracker.since, jaw, door, dev, grasp]
            values += [
                opening,
                to_hinge,
                size,
                latch,
                latch + GRIP_LOST_MARGIN,
                float(self._seal.broke_deg is not None),
            ]
            values += [float(summary["requests"]), float(summary["failed"]), float(self.tracker.waiting is not None)]
            values += [moved, plane]
            self.tracker.numbers.update(self._seal.numbers())
            checks = getattr(self._plans, "LAST_CHECKS", None)
            if checks:
                self.tracker.numbers["checks"] = json.loads(json.dumps(checks, default=str))
            self.tracker.numbers["search"] = summary
            self.tracker.numbers["view_on_action_thread_ms"] = round(1000.0 * self._spent, 1)
            self.tracker.numbers["view_dropped"] = self._dropped
        self._numbers.publish(Float32MultiArray(data=values))
        if not slow:
            return
        self._ticks += 1
        if self._ticks % int(POLL_HZ) == 0:  # the status once a second between stage changes
            self.publish_status()
        # the whole table is tens of kB: when a candidate closes, and else at most every 5 s while it grows
        if self._search_dirty or (self._ticks % int(5 * POLL_HZ) == 0 and summary["requests"] != self._search_saved):
            self._search_dirty = False
            self.publish_search()

    def publish_status(self):
        from std_msgs.msg import String

        with self._lock:
            self.tracker.waiting = self._waiting
            text = json.dumps(dict(self.tracker.status(time.monotonic()), goal=self.goal))
        self._status.publish(String(data=text))

    def publish_markers(self, specs, clear=()):
        """Replace the namespaces in `clear` and those of `specs`, then publish EVERYTHING drawn so far in one
        message: the topic is latched with depth 1, so a client that connects late must get the whole picture."""
        with self._draw:
            if "*" in clear:
                self._shown.clear()
            fresh = {}
            for spec in specs:
                fresh.setdefault(spec["ns"], []).append(spec)
            for ns in clear:
                self._shown.pop(ns, None)
            self._shown.update(fresh)
            everything = [spec for group in self._shown.values() for spec in group]
            self._markers.publish(to_marker_array(everything, self.node.get_clock().now().to_msg(), ("*",)))


def to_marker_array(specs, stamp, clear=()):
    """MarkerArray of marker specs (_marker dicts). `clear`: namespaces emptied first; "*" empties everything."""
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker, MarkerArray

    kinds = {
        "sphere": Marker.SPHERE,
        "cube": Marker.CUBE,
        "arrow": Marker.ARROW,
        "line_strip": Marker.LINE_STRIP,
        "text": Marker.TEXT_VIEW_FACING,
    }
    out = MarkerArray()
    for ns in clear:
        m = Marker()
        m.header.frame_id, m.header.stamp = FRAME, stamp
        m.ns, m.action = ("", Marker.DELETEALL) if ns == "*" else (ns, Marker.DELETEALL)
        out.markers.append(m)
    for spec in specs:
        m = Marker()
        m.header.frame_id, m.header.stamp = FRAME, stamp
        m.ns, m.id, m.type, m.action = spec["ns"], spec["id"], kinds[spec["type"]], Marker.ADD
        p, q, s, c = spec["pos"], spec["quat"], spec["scale"], spec["color"]
        m.pose.position.x, m.pose.position.y, m.pose.position.z = p
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = q
        m.scale.x, m.scale.y, m.scale.z = s
        m.color.r, m.color.g, m.color.b, m.color.a = c
        m.points = [Point(x=x, y=y, z=z) for x, y, z in spec["points"]]
        m.text = spec.get("text", "")
        out.markers.append(m)
    return out
