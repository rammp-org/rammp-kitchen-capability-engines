"""The grab_container capability: grab the food container (tupperware) by its brim.

Action `grab`:
  The container's coarse position is the orchestrator's own detection of the tapped container, in the
  world state it activates the engine with (scene.selected_container), and the run starts at the view.
  With none fresh (a direct goal with no selection, the container hidden), and on a UI retry, it
  starts as it used to:
  0. home: the driver's `home` preset (self.arm.go_to_preset, the robot's arm_presets.yaml).
  1. locate (scene.locate_container): the scene segmenter's food-container mask and the scene
     camera's depth give a coarse position.
  2. view (scene.view_pose): the wrist camera moves above the container, on the approach side.
  3. grasp (grasp.grab): the students' YOLO brim detector and a circle fit find the brim's edge (with
     grasp_source "gpd": GPD on the wrist camera's depth, in the gripper's plane, first; gpd.py),
     then open part way, go into the grasp by the goal's `route`, close and raise a little, holding it:
     planned: cuRobo, view -> pre-grasp -> grasp in one motion (self.arm.go_to_ee_poses), the last leg
              HOLD_FIXED, and a planned raise with the gripper turned level. Needs a world without the
              counter.
     streamed (default): one streamed move (grasp.stream) from the view into the grasp, through the
              pre-grasp corner rounded to `approach_radius_m`, and a streamed raise straight up.
     hybrid: cuRobo to the pre-grasp as a joint goal (the IK solution nearest the view's), a streamed
              straight push into the grasp and a streamed raise straight up (docs/interface.md).
     The route is the goal's `route`, or the node's `default_route` (the UI's tap sends none).
  4. return: once raised, back to the driver's `home` preset holding the container's tilt
     (self.arm.go_to_preset, orientation_hold=HOLD_LEVEL). Refused by the planner: a streamed back-off
     and cuRobo to a carry pose (_carry). Not raised, or failed while moving: it holds where it is.
The detector loads in the background from the node's start. Every other move is a cuRobo move
(self.arm.go_to_*); the goal's `impedance` runs those on the driver's joint impedance controller
(`impedance_gains`) instead of stiff position control. Action `park`: the scan
pose by a direct joint move, for when cuRobo refuses the start state. A failed check stops the run
with the arm holding where it is (EngineError "refused").

SAFETY: the arm moves only if the node runs with `allow_execute:=true` AND the goal sets
`execute`. Otherwise the goal is a dry run (grab: locate and plan the view move; park: report the
move). Someone stands at the e-stop whenever allow_execute is on.

UI action `grab_from_table` (a tupperware tap, one press): `grab` executing, under capability_ui.RunUI: a
progress panel with Stop that names each step, then Done, failed or Stopped (what the hand holds).
`grab` and `park` stay direct goals (their params need setting) and are not offered to the UI.

    ros2 launch grab_container grab_container.launch.py use_orchestrator:=false
    make action CAP=grab_container ACTION=grab PARAMS='{"execute": false}'
"""

import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import rammp_arm
from capability_engine import Action, CapabilityEngine, EngineError, run
from capability_engine.arm import HOLD_LEVEL, IMPEDANCE, Refused
from capability_ui import RunUI, cancel_own_run
from rammp_orchestrator_interfaces.msg import ActionAvailability
from scipy.spatial.transform import Rotation

from . import floor, free_space, grasp, route_check, scene, ui_text

# ROS parameter -> default. Topics, frames and paths are per robot (the fragment's params:).
# after going home, a table_clear received this much later counts: its frame was taken with the arm out of view
# (the segmenter and odom3d take ~0.2-0.3 s from frame to table_clear)
FREE_SPACE_SETTLE_S = 0.6
# the return's fallback when cuRobo refuses home: a streamed back-off along the push line, then a carry pose
BACK_OFF_M = 0.08  # back the way the push came in (the 8 cm push), at the raised height
BACK_OFF_SPEED_MPS = 0.02
# Tool positions (arm_mount, m) the held container is carried to, first planned wins: off the counter's edge beside the
# user's knee, ~13 cm above the lap: level at the container's heading, joints in limits, > 40 mm from the seat and
# person boxes (searched in demo-twin, 2026-12-07; the first reached on gen_1_5 the same day).
CARRY_POSES = ((0.45, 0.05, 0.45), (0.40, 0.0, 0.45), (0.45, 0.0, 0.45), (0.40, 0.05, 0.50), (0.45, 0.05, 0.50))
# free_space.py's constants the node's parameters set: parameter -> (constant, lowest, highest)
FREE_SPACE_PARAMS = {
    "free_space_corridor_length_m": ("CORRIDOR_LENGTH_M", 0.05, 0.6),
    "free_space_corridor_width_m": ("CORRIDOR_WIDTH_M", 0.04, 0.3),
    "free_space_free_fraction": ("FREE_FRACTION", 0.5, 1.0),
    "free_space_blind_spot_m": ("BLIND_SPOT_M", grasp.RING_RADIUS_M, 0.4),
    "free_space_own_red_m": ("OWN_RED_M", grasp.RING_RADIUS_M, 0.3),
    "free_space_edge_band_m": ("EDGE_BAND_M", 0.0, 0.2),
    "free_space_edge_end_m": ("EDGE_END_M", 0.0, 0.5),
}

LINE_UP_STYLES = ("floor_box", "ghost_top")  # table_line_up.run.STYLES (checked at start-up: no ramms_ui_tools needed)
PARAMS = {
    "allow_execute": False,
    # The UI's run first shows a line-up guide on the camera overlay (shared/table_line_up): the person drives the chair
    # until the container sits where the grab has worked, guided by the scene camera, then presses Grab (or Grab
    # anyway).
    # Off by default; needs ramms_ui_tools in the image. Targets: provisional, from one success; tolerances loose, as
    # the microwave's guide found on the chair (12-09)
    # (gen_1_5, 2026-12-08 dry run); the chair's outline is ramms_ui_tools' Gen1.5 stand-in
    "ui_line_up": False,
    # its picture (table_line_up.run.STYLES): floor_box, a box on the floor where the chair has to be with a map from
    # above (as the microwave's and the fridge's line-ups), or ghost_top, the table's edge and the item where they
    # have to be with a card from above
    "ui_line_up_style": "floor_box",
    "line_up_along_m": 0.06,
    "line_up_across_m": 0.08,
    "line_up_yaw_deg": 8.0,
    "line_up_timeout_s": 300.0,
    "model_path": "/module_ws/install/grab_container/share/grab_container/models/food_container_brim_seg.pt",
    # the ring detector runs the TensorRT engine built from model_path into this directory (brim_engine.py: by
    # the node the first time it starts on a robot, torch meanwhile), else the weights on torch; "" = torch
    "model_engine_dir": "",
    "color_topic": "/wrist_camera/color/image_raw",
    "camera_info_topic": "/wrist_camera/color/camera_info",
    "depth_topic": "/wrist_camera/depth/image_rect_raw",
    "camera_frame": "",
    "detections_topic": "/perception/object_detections_raw",
    "scene_color_topic": "/scene_camera/color/image_raw",
    "scene_camera_info_topic": "/scene_camera/color/camera_info",
    "scene_depth_topic": "/scene_camera/depth/image_rect_raw",
    # the tool point along the approach from the brim's outer edge (m; negative: short of it)
    "grasp_depth_m": grasp.GRASP_DEPTH_M,
    # the grasp target's nudge off the detected brim edge (m, arm frame x, y, z): the wrist camera's
    # calibration error at the view (gen_1_5 2026-12-02: the edge read ~2 cm high, ~1 cm far)
    "grasp_offset_m": [-0.008, 0.0, -0.021],
    # where round the brim to grasp (deg from the point nearest the arm's base, counter-clockwise from
    # above): off the nearest point the elbow keeps clear of joint 4's limit (grasp.GRASP_AROUND_DEG)
    "grasp_around_deg": grasp.GRASP_AROUND_DEG,
    "check_streamed_route": True,  # false opts out of preflight for executing streamed grabs
    # the approach's angle round the brim from the table's free space (free_space.py, odom3d's table_clear): the
    # angles in approach_sweep_deg whose corridor is on clear table, the farthest from 0 first, are the route
    # check's candidates. false: the route check's own order from grasp_around_deg (and, unchecked, that angle)
    # off by default: it needs odom3d's table_clear, which the daily profile does not run
    "approach_free_space": False,
    "approach_sweep_deg": [0.0, 90.0],  # counter-clockwise from the point nearest the arm's base, seen from above
    #   (negative: clockwise, toward the arm's side of the chair)
    "approach_step_deg": 15.0,
    # the route of a goal without a "route" param (grasp.ROUTES; the UI's tap sends none): streamed, planned or hybrid
    "default_route": grasp.ROUTES[0],
    "table_clear_topic": free_space.TABLE_CLEAR_TOPIC,
    # an executing grab goes home before it reads the free space, and uses a table_clear from after it got there:
    # an arm parked low over the table is in the scene camera's view, hides the table and marks it not clear
    "free_space_from_home": True,
    # free_space.py's corridor and what counts as free in it (FREE_SPACE_PARAMS above; docs/interface.md)
    **{name: getattr(free_space, const) for name, (const, _lo, _hi) in FREE_SPACE_PARAMS.items()},
    # the streamed approach's and raise's speeds (and the approach's turning rate) x this (grasp.STREAM_SPEED_SCALE)
    "stream_speed_scale": 1.0,
    # new frames whose brim edges must agree to AGREE_M (grasp.N_FRAMES)
    "detect_frames": grasp.N_FRAMES,
    # where the brim's edge comes from (grasp.GRASP_SOURCES): "ring" (the YOLO ring detector, the default) or "gpd"
    # (GPD in the gripper's plane, the ring detector when it finds no grasp; opt-in until attended runs confirm it
    # on the black-brim tupperware); a goal's grasp_source overrides it
    "grasp_source": grasp.GRASP_SOURCES[0],
    # GPD's CPU threads, for the few seconds it runs at the view (gpd.THREADS)
    "gpd_threads": 4,
    # the driver's impedance profile for `impedance` goals: default, soft, medium or stiff
    "impedance_gains": "default",
    # the mock only (mock: true): every failure grab can really report, cycled through once each (in the
    # order the real grab would meet them), this many attempts apiece, before the mock always succeeds --
    # so the UI's every wait/fail/retry state can be rehearsed with no arm, no params to set. 1 (the
    # default). 0 turns the cycle off: the mock always succeeds, as it did before this parameter existed
    "mock_fail_repeat": 1,
    # the mock only (mock: true): how long each of its steps lasts, in seconds. 0.0 (the default): the whole
    # run is over at once. A second or two and the UI's progress panel can actually be seen (and Stop tried
    # on it) between steps, with no arm -- see box_opening's own mock_phase_s for the same idea
    "mock_phase_s": 1.0,
}
EXECUTE = {"type": "object", "properties": {"execute": {"type": "boolean", "default": False}}}
GRAB = {
    "type": "object",
    "properties": {
        **EXECUTE["properties"],
        "impedance": {"type": "boolean", "default": False},
        "route": {"type": "string", "enum": list(grasp.ROUTES), "default": grasp.ROUTES[0]},
        "approach_radius_m": {"type": "number", "minimum": 0.0, "default": grasp.APPROACH_RADIUS_M},
        "grasp_source": {"type": "string", "enum": list(grasp.GRASP_SOURCES)},
    },
}

# The tupperware's perception classes: "food container" is the scene segmenter's class (scene.CONTAINER_CLASS);
# "food_container" the same without its space, for a selection typed by hand (as microwave_place's)
CONTAINER_CLASSES = ["food_container", "food container"]
# The UI's one press: grab, executing, its other params at their defaults (stiff position control)
UI_GRAB = "grab_from_table"  # the touchscreen shows the id (underscores as spaces)
UI_GRAB_PARAMS = {"execute": True}
# Steps (ui_text.step) whose failure comes before the hand reaches for the brim: the UI offers the grab again
UI_RETRY_STEPS = ("", "home", "locate", "view", "detect")
# How long the retry question waits for Grab (s): under the orchestrator's 120 s execute timeout (REVIEW_RULES O3),
# which feat/orchestrator resets on each progress report. No answer ends the action with its refusal.
UI_PROMPT_TIMEOUT_S = 90.0


class MockOutcome:
    """One MOCK_OUTCOME_CYCLE entry: `step` names where real grab() meets it -- "execution_disabled" is
    _ui_run's own allow_execute gate, checked before anything moves (never reached in mock mode today,
    hence mocked here instead); "home"/"locate"/"view"/"detect"/"approach" are the checks grasp.Abort is
    really raised from. `message` is worded as the real failure would be (ui_text.reason()'s regexes key
    off it), so a rehearsed failure's panel reads exactly as the real one's would."""

    def __init__(self, code, step, message):
        self.code = code
        self.step = step
        self.message = message


# every failure grab can really report, cycled through once each (mock_fail_repeat attempts apiece) in the
# order the real grab would meet them, before the mock always succeeds. "execution_disabled" is raised
# directly (EngineError, as _ui_run's own gate does); the rest are raised as grasp.Abort at the named step,
# exactly where the real check lives, so _direct()'s `except grasp.Abort` and _ui_run's UI_RETRY_STEPS/Done
# handling apply unchanged -- a mock failure is indistinguishable, downstream, from a real one.
MOCK_OUTCOME_CYCLE = (
    MockOutcome(
        "execution_disabled",
        "execution_disabled",
        f"{ui_text.TITLE} is disabled: launch with allow_execute:=true for an attended run.",
    ),
    MockOutcome("home_failed", "home", "home: PLANNING_FAILED -- HOLDING HERE"),
    MockOutcome("locate_failed", "locate", "no 'food container' >= 0.5 in the scene camera (sees ['table'])"),
    MockOutcome("view_failed", "view", "view: PLANNING_FAILED -- HOLDING HERE"),
    MockOutcome("detect_failed", "detect", "ring not seen stably (2/5 good frames; rejected: no ring detected x3)"),
    MockOutcome("approach_failed", "approach", "approach: driver refused the move -- HOLDING HERE"),
)

# mock (mock: true) only: a stand-in for scene.locate_container/tool_T_cam's real scene camera + perception
# (neither is mock-aware of its own). view_pose/grasp_targets/level's geometry then runs completely
# unchanged on these, same as it would on a real detection -- nothing here is read off a real sensor.
MOCK_CONTAINER_POINT_M = np.array([0.5, 0.0, 0.1])
MOCK_CONTAINER_OBJ = SimpleNamespace(instance_id="food_container_mock", score=0.99)
MOCK_TOOL_T_CAM = (np.eye(3), np.array([0.03, 0.0, 0.05]))


class _PhaseCtx:
    """The action's ctx, remembering the run's last step (ui_text.step) and showing each on the UI's panel."""

    def __init__(self, ctx, ui):
        self._ctx = ctx
        self._ui = ui
        self.step = ""

    def progress(self, phase, pct, message="", pausable=True):
        self.step = ui_text.step(phase, pct)
        self._ctx.progress(phase, pct, message, pausable)
        text, bar = ui_text.progress(phase, pct, message)
        self._ui.moving(text, bar, phase)

    def __getattr__(self, name):
        return getattr(self._ctx, name)


class Capability(CapabilityEngine):
    display_name = "Grab container"
    # a tupperware tap activates the engine and offers the UI's grab (availability)
    perception_classes = list(CONTAINER_CLASSES)
    required_resources = ["arm", "gripper"]
    actions = [
        Action("grab", "Grab the container", params_schema=GRAB),
        Action("park", "Park at the scan pose", params_schema=EXECUTE),
        Action(UI_GRAB, ui_text.LABEL, perception_classes=list(CONTAINER_CLASSES)),
    ]

    def __init__(self, **node_kwargs):
        super().__init__("grab_container", **node_kwargs)
        self.cfg = {name: self.declare_parameter(name, default).value for name, default in PARAMS.items()}
        if self.cfg["ui_line_up_style"] not in LINE_UP_STYLES:
            raise ValueError(f"ui_line_up_style {self.cfg['ui_line_up_style']!r}: one of {LINE_UP_STYLES}")
        # the detector's loading (a Future): from startup, so the first grab finds it warm; a grab
        # starts it again after a failed load
        self._engine_building = False  # one engine build for the node's life (_build_engine)
        self.model = None if self.mock else ThreadPoolExecutor(1).submit(self._load_model)
        # mock_fail_repeat's per-action_id attempt count (mock only); see _mock_outcome
        self._mock_attempts = {}
        grasp.GRASP_DEPTH_M = self.cfg["grasp_depth_m"]
        grasp.N_FRAMES = self.cfg["detect_frames"]
        grasp.GRASP_OFFSET_BASE = np.asarray(self.cfg["grasp_offset_m"], dtype=float)
        grasp.GRASP_AROUND_DEG = float(self.cfg["grasp_around_deg"])
        grasp.STREAM_SPEED_SCALE = float(self.cfg["stream_speed_scale"])
        for name, (const, lo, hi) in FREE_SPACE_PARAMS.items():
            value = float(self.cfg[name])
            if not lo <= value <= hi:
                raise ValueError(f"{name} {value}: must be in [{lo:.4g}, {hi:.4g}]")
            setattr(free_space, const, value)
        grasp.check_stream_speed_scale(grasp.STREAM_SPEED_SCALE)
        if self.cfg["grasp_source"] not in grasp.GRASP_SOURCES:
            raise ValueError(f"grasp_source {self.cfg['grasp_source']!r}: one of {grasp.GRASP_SOURCES}")
        sweep = list(self.cfg["approach_sweep_deg"])
        if len(sweep) != 2 or not -180.0 <= sweep[0] < sweep[1] <= 180.0 or not self.cfg["approach_step_deg"] > 0:
            raise ValueError(
                f"approach_sweep_deg {sweep} / approach_step_deg {self.cfg['approach_step_deg']}: "
                "[lo, hi] with -180 <= lo < hi <= 180, and a step > 0"
            )
        if self.cfg["default_route"] not in grasp.ROUTES:
            raise ValueError(f"default_route {self.cfg['default_route']!r}: one of {grasp.ROUTES}")
        if not 1 <= int(self.cfg["gpd_threads"]) <= (os.cpu_count() or 1):
            raise ValueError(f"gpd_threads {self.cfg['gpd_threads']}: must be in [1, {os.cpu_count()}]")
        self.get_logger().info(
            f"allow_execute={self.cfg['allow_execute']}: "
            + ("the arm WILL move on execute goals" if self.cfg["allow_execute"] else "every goal is a dry run")
        )

    def availability(self, instance_id, world_state):
        """The UI is offered only the one-press grab (on a tupperware tap); `grab` and `park` stay direct goals.
        Refused (not merely omitted, since it still applies to this object) while the gripper already holds
        something: `world_state["gripper"]["holding"]`, box_opening's own gate -- a successful grab writes
        this as the gripper closes (`_grab`'s `held` callback), so a second tupperware stays refused until
        the first is let go elsewhere (place_container, microwave_place)."""
        offered = [a for a in super().availability(instance_id, world_state) if a.action_id == UI_GRAB]
        holding = (world_state.get("gripper") or {}).get("holding")
        if holding:
            why = f"the gripper holds {holding}: empty it, attended, before the next grab"
            return [ActionAvailability(action_id=a.action_id, available=False, reason=why) for a in offered]
        return offered

    def execute(self, action_id, params, ctx):
        if action_id == UI_GRAB:
            return self._ui_run(ctx)
        return self._direct(action_id, params, ctx)

    def _direct(self, action_id, params, ctx, sensors=None, use_selection=True):
        """`grab` or `park`. `sensors()`: the (wrist, scene camera, detections) to use; None makes them for this run
        (_sensors). `use_selection` false: the grab finds the container itself, from home (_grab).

        mock (self.mock: true): `park`/`_grab`/`grasp.grab` run exactly as a real call would -- the same checks,
        in the same order, reporting the same ctx.progress steps -- there is no separate mock copy of this logic
        to fall out of step with them. self.arm's own calls are made completely unconditionally (ArmInterface is
        itself mock-aware: every motion it's asked for succeeds, with no real driver, when it was built with
        mock: true); only the perception this engine reads with no mock-awareness of its own
        (scene.locate_container/tool_T_cam, grasp.detect_ring -- all three need a real camera) is swapped for a
        canned-but-plausible stand-in, at the exact point the real one would be read. mock_fail_repeat's cycle is
        resolved once here (_mock_outcome) into one scripted MOCK_OUTCOME_CYCLE entry (or None) and threaded
        through as `mock_outcome`; each step's check for it sits immediately beside that step's real check, so a
        scripted mock failure is raised in exactly the place, and exactly the shape (grasp.Abort), a real one
        would be. execute is forced true: a mock run always "executes" (nothing really moves, so there is no
        dry-run/execute distinction for it, as there was none for the old, separate mock)."""
        execute = True if self.mock else bool(params.get("execute", False)) and self.cfg["allow_execute"]
        note = (
            "allow_execute is false: ran as a DRY RUN"
            if not self.mock and params.get("execute") and not execute
            else ""
        )
        mock_outcome = self._mock_outcome(action_id) if self.mock else None
        if mock_outcome is not None and mock_outcome.step == "execution_disabled":
            # not a real grab's outcome (never raised by _grab/grasp.grab): _ui_run's own allow_execute gate,
            # which mock mode never reaches on its own, is rehearsed directly here instead.
            raise EngineError("execution_disabled", mock_outcome.message, recoverable=True)
        try:
            log = self.get_logger().info
            if action_id == "park":
                extra = {"mock": True} if self.mock else {}
                return {**grasp.park(self.arm, execute, log), **extra, "note": note}
            if action_id == "grab" and self.model is None and not self.mock:  # a failed load: again, while moving
                self.model = ThreadPoolExecutor(1).submit(self._load_model)
            gains = self.cfg["impedance_gains"]
            motion = {"control_mode": IMPEDANCE, "gains": gains} if params.get("impedance") else {}
            route = params.get("route", self.cfg.get("default_route", grasp.ROUTES[0]))
            radius = params.get("approach_radius_m", grasp.APPROACH_RADIUS_M)
            if route not in grasp.ROUTES or not isinstance(radius, int | float) or radius < 0:  # dry runs too
                raise EngineError(
                    "bad_params", f"route {route!r} / approach_radius_m {radius!r}: route is one of {grasp.ROUTES}"
                )
            source = params.get("grasp_source", self.cfg.get("grasp_source", grasp.GRASP_SOURCES[0]))
            if source not in grasp.GRASP_SOURCES:
                raise EngineError("bad_params", f"grasp_source {source!r}: one of {grasp.GRASP_SOURCES}")
            if self.mock:  # no real camera/tf/detections subscriptions to make
                made = (None, None, None)
            else:
                made = sensors() if sensors is not None else self._sensors()
            wrist, scene_cam, detections = made[:3]
            table_clear = made[3] if len(made) > 3 else None
            result = self._grab(
                wrist,
                scene_cam,
                detections,
                execute,
                log,
                ctx,
                motion,
                route,
                radius,
                mock_outcome,
                use_selection,
                grasp_source=source,
                table_clear=table_clear,
            )
            extra = {"mock": True} if self.mock else {}
            return {**result, **extra, "note": note}
        except grasp.Abort as e:
            raise EngineError("refused", f"{e} -- the arm holds where it is", recoverable=True) from e

    def _mock_outcome(self, action_id):
        """The outcome (if any) this mock attempt at `action_id` simulates: None (it succeeds), or one of
        MOCK_OUTCOME_CYCLE's entries. mock_fail_repeat attempts show each entry before the next one takes
        its turn, in order; every entry having had its turn, every further attempt succeeds. The count is
        kept per action_id ("grab"): grab's own internal Retry re-calls _direct("grab", ...) within the
        SAME _ui_run while loop (no new goal, unlike box_opening's retry), which is exactly what makes a
        retried attempt meet the next scripted failure rather than repeating the first one forever. 0 (or
        less) turns the whole cycle off."""
        repeat = int(self.cfg.get("mock_fail_repeat", 1))
        if repeat <= 0:
            return None
        attempts = getattr(self, "_mock_attempts", None)
        if attempts is None:
            attempts = self._mock_attempts = {}
        attempt = attempts.get(action_id, 0)
        attempts[action_id] = attempt + 1
        index = attempt // repeat
        return MOCK_OUTCOME_CYCLE[index] if index < len(MOCK_OUTCOME_CYCLE) else None

    def _mock_pace(self, ctx):
        """mock_phase_s (mock only): paces one step with a short wait, checkpoint()d throughout (ctx.checkpoint
        is the Stop/cancel point: Stop/cancel still interrupts promptly mid-wait, exactly as a real motion's own
        wait would be) -- 0.0 (the default): no wait, as before mock_phase_s existed."""
        phase_s = max(0.0, float(self.cfg.get("mock_phase_s", 0.0)))
        until = time.monotonic() + phase_s
        while True:
            ctx.checkpoint()
            remaining = until - time.monotonic()
            if remaining <= 0.0:
                return
            time.sleep(min(0.05, remaining))

    def _sensors(self):
        """(wrist camera, scene camera, scene detections, table_clear) on one tf buffer. Their subscriptions are per
        action (create_action_subscription, create_action_tf_buffer): the engine drops them when the action ends.
        table_clear (odom3d's /perception/table_clear, the same message type as the detections) only with
        approach_free_space."""
        cfg = self.cfg
        tfbuf = self.create_action_tf_buffer()
        wrist = self._camera(
            tfbuf, cfg["color_topic"], cfg["camera_info_topic"], cfg["depth_topic"], cfg["camera_frame"]
        )
        scene_cam = self._camera(
            tfbuf, cfg["scene_color_topic"], cfg["scene_camera_info_topic"], cfg["scene_depth_topic"]
        )
        table_clear = (
            scene.SceneDetections(self, cfg["table_clear_topic"]) if cfg.get("approach_free_space", False) else None
        )
        return wrist, scene_cam, scene.SceneDetections(self, cfg["detections_topic"]), table_clear

    def _ui_run(self, ctx):
        """The UI's one press: `grab` executing, under capability_ui.RunUI. A progress panel with Stop names each
        step (Stop cancels this run: the motion in flight stops), then Done, failed or Stopped (saying what the
        hand holds). A refusal before the hand reached for the brim (UI_RETRY_STEPS) shows its reason and offers
        the grab again, waiting for an explicit tap; anything later is shown with Done only, never retried. Every
        final notice is shown and waited on (bounded) before this returns or raises.

        The cameras', detections' and tf subscriptions are made once, by the first try, and kept for every retry
        (the engine drops them when this action ends). Before each wait for a tap, a ctx.progress tells the
        orchestrator the action is alive (feat/orchestrator resets its 120 s execute timeout on each), and no wait
        is longer than that: a notice NOTICE_TIMEOUT_S (60 s), the retry question UI_PROMPT_TIMEOUT_S."""
        ui = RunUI(ctx, ui_text.TITLE, cancel=lambda: cancel_own_run(self), logger=self.get_logger())

        def waiting(what):  # the orchestrator's progress before a wait (never shown on the UI)
            ctx.progress("ui", 100.0, f"waiting for {what} on the UI", pausable=False)

        if not self.mock and not self.cfg["allow_execute"]:
            waiting("Done")
            ui.refuse(ui_text.disabled())
            raise EngineError(
                "execution_disabled",
                f"{ui_text.TITLE} is disabled: launch with allow_execute:=true for an attended run.",
                recoverable=True,
            )
        # the line-up, until it has run once: a retry after the grab's own refusal doesn't line up again, one after the
        # line-up's refusal does
        line_up = self.cfg.get("ui_line_up", False) and not self.mock
        kept = []

        def sensors():
            if not kept:
                kept.extend(self._sensors())
            kept[0].reset()  # the wrist camera's image turn is per run (set_upright), as a new Camera's
            return kept

        def stopped_note(run_ctx):
            waiting("Done")  # called just before the Stopped notice
            return ui_text.hand(run_ctx.step)

        tries = 0
        while True:
            ctx.checkpoint()
            run_ctx = _PhaseCtx(ctx, ui)
            tries += 1  # a retry finds the container again, from home: the selection's point is the failed try's
            try:
                if line_up:  # inside the try: a timeout or missing TF is shown and offered again, as any refusal
                    self._table_line_up(ctx, ui)
                    line_up = False
                result = ui.motion(
                    ui_text.MOVING,
                    lambda run_ctx=run_ctx, first=tries == 1: self._direct(
                        "grab", dict(UI_GRAB_PARAMS), run_ctx, sensors, first
                    ),
                    stopped_note=lambda run_ctx=run_ctx: stopped_note(run_ctx),
                )
            except EngineError as error:
                self.get_logger().error(f"{UI_GRAB}: {error}")
                if ui.user_stopped or ctx.cancelled():
                    raise  # Stop showed its own notice; an orchestrator cancel has taken the UI back
                if error.recoverable and error.error_code == "refused" and run_ctx.step in UI_RETRY_STEPS:
                    waiting(ui_text.RETRY_LABEL)
                    message = f"{ui_text.retry(str(error))} Press {ui_text.RETRY_LABEL} to try again."
                    retry = [{"button_id": "retry", "label": ui_text.RETRY_LABEL}]
                    title = ui_text.FAILED_TITLE
                    # RunUI.retry's question, with a wait under the orchestrator's 120 s
                    if ui.ask(message, retry, UI_PROMPT_TIMEOUT_S, title=title, style="warning") == "retry":
                        continue
                    raise  # no UI session, no answer in time
                waiting("Done")
                ui.error(ui_text.failure(str(error), ui_text.hand(run_ctx.step)), title=ui_text.FAILED_TITLE)
                raise
            except Exception as error:  # Cancelled, an arm error (e-stop, control taken), the detector, a bug
                self.get_logger().error(f"{UI_GRAB}: {error!r}")
                if not (ui.user_stopped or ctx.cancelled()):
                    waiting("Done")
                    ui.error(ui_text.unexpected(error, ui_text.hand(run_ctx.step)), title=ui_text.FAILED_TITLE)
                raise
            waiting("Done")
            if not result.get("raised", True):
                ui.done(ui_text.DONE_NOT_RAISED)
            elif not result.get("returned", True):
                ui.done(ui_text.DONE_NOT_RETURNED)
            else:
                ui.done(ui_text.DONE, mock=bool(result.get("mock")))
            return result

    def _line_up_scope(self):
        """An ActionScope of the line-up's own: the engine's class and callback group, so its subscriptions and tf
        buffer are made and destroyed as safely as the action's, but closed as soon as the line-up ends (the
        caller's finally) instead of with the action: none of them runs while the arm plans and moves, and a retry
        opens no second set (as microwave's _floor_box_scope)."""
        from capability_engine.action_scope import ActionScope

        return ActionScope(self, self._group, default_callbacks=self._action_subscription_default_callbacks)

    def _table_line_up(self, ctx, ui, spot_arm=None):
        """The line-up guide before the grab (ui_line_up): until the person presses Grab or Grab anyway. Returns the
        spot in arm_mount now (the place's, moved by the chair's drive) or None. Refused, nothing moved, if no one
        lines up within line_up_timeout_s."""
        from table_line_up import guide as line_up_guide
        from table_line_up import run as line_up_run

        c = self.cfg
        tolerance = line_up_guide.Tolerance(c["line_up_along_m"], c["line_up_across_m"], c["line_up_yaw_deg"])
        scope = self._line_up_scope()
        try:
            _, spot = line_up_run.run(
                self,
                ctx,
                ui,
                line_up_guide.GRAB,
                (c["scene_color_topic"], c["scene_depth_topic"], c["scene_camera_info_topic"]),
                self.get_logger().info,
                spot_arm=spot_arm,
                timeout_s=c["line_up_timeout_s"],
                tolerance=tolerance,
                style=c["ui_line_up_style"],
                scope=scope,
            )
        except TimeoutError as error:
            raise EngineError("refused", f"{error} -- nothing moved", recoverable=True) from None
        finally:
            ui.hide_overlay()
            scope.close()  # the scene camera, odom3d's objects and TF off before the arm plans
        return spot

    def _grab(
        self,
        wrist,
        scene_cam,
        detections,
        execute,
        log,
        ctx,
        motion,
        route,
        radius,
        mock_outcome=None,
        use_selection=True,
        grasp_source=grasp.GRASP_SOURCES[0],
        table_clear=None,
    ):
        """The container's coarse position: the orchestrator's detection of the selected container
        (scene.selected_container, the activate's world state) when `use_selection` and it has one fresh, and
        the run goes straight to the view; otherwise home first, and the scene camera finds it.

        mock (self.mock: true, mock_outcome: one MOCK_OUTCOME_CYCLE entry or None): each step below checks
        mock_outcome immediately beside its real check, raising grasp.Abort just as the real one would -- a
        change to this order, or to what a step checks, is automatically the mock's too. self.arm's calls are
        unconditional either way (ArmInterface is itself mock-aware). pace(): mock_phase_s's wait, a no-op
        unless self.mock. held(): writes world_state's gripper.holding as the gripper actually closes on the
        brim (grasp.grab's "closing" step, in both mock and real runs) -- before pace()'s own checkpoint, so
        a cancel right after the grip still leaves the world state said, same as box_opening's own gate
        (availability() above refuses a further grab while it reads holding)."""

        def pace():
            if self.mock:
                self._mock_pace(ctx)

        def held():
            if self.instance_id:
                ctx.write_world_state(gripper={"holding": self.instance_id})

        why = self.arm.not_ready()
        if why is not None:
            raise grasp.Abort(why)
        homed = False  # the arm went to the home preset in this try (out of the scene camera's view)
        c = None
        if use_selection and not self.mock:
            record = (self.world_state_snapshot.get("objects") or {}).get(self.instance_id) or {}
            c = scene.selected_container(record, scene_cam)
        if c is not None:
            name, by = self.instance_id, "the orchestrator's detection"
            t_T_c = scene.tool_T_cam(self.arm, wrist)
        else:
            if execute:
                ctx.progress("home", 0.0)
                if mock_outcome is not None and mock_outcome.step == "home":
                    raise grasp.Abort(mock_outcome.message)
                if not self.arm.go_to_preset("home", **motion):
                    raise grasp.Abort(f"home: {self.arm.last_error} -- HOLDING HERE")
                homed = True
                pace()
            else:  # the preset's joints are the driver's, unknown here: the dry run plans from where the arm is
                log("home             the driver's `home` preset: not previewed; the view is planned from here")
            ctx.progress("locate", 2.0)
            if mock_outcome is not None and mock_outcome.step == "locate":
                raise grasp.Abort(mock_outcome.message)
            if self.mock:  # no real scene camera/perception: a canned stand-in (see MOCK_CONTAINER_POINT_M's comment)
                c, obj, t_T_c = MOCK_CONTAINER_POINT_M, MOCK_CONTAINER_OBJ, MOCK_TOOL_T_CAM
            else:
                c, obj = scene.locate_container(detections, scene_cam)
                t_T_c = scene.tool_T_cam(self.arm, wrist)
            name, by = obj.instance_id, f"the scene camera, {obj.score:.2f}"
        selected = None
        check_route = None
        # the approach's angle round the brim: the free ones on the table (largest first), when there is a scene
        # camera to read them from; the fixed grasp_around_deg otherwise (mock, or approach_free_space false)
        free, ranked = None, None
        if not self.mock and self.cfg.get("approach_free_space", False):
            if table_clear is None:
                raise grasp.Abort("approach_free_space: no /perception/table_clear subscription")
            lo, hi = (float(v) for v in self.cfg.get("approach_sweep_deg", free_space.SWEEP_DEG))
            angles = free_space.sweep(lo, hi, float(self.cfg.get("approach_step_deg", free_space.STEP_DEG)))
            after = None
            if execute and self.cfg.get("free_space_from_home", True) and c is not None and not homed:
                # the selection's path goes straight to the view: home first, so the arm is out of the scene
                # camera's view when odom3d marks the table (a hand parked over it hides it and reads as an obstacle)
                ctx.progress("home", 0.0)
                if not self.arm.go_to_preset("home", **motion):
                    raise grasp.Abort(f"home: {self.arm.last_error} -- HOLDING HERE")
                homed = True
            if homed:
                after = time.monotonic() + FREE_SPACE_SETTLE_S
            free, ranked = free_space.free_angles(table_clear, scene_cam, c, angles, log, after=after)

        def execute_checked(plan, pos):
            """The checked home -> view joint trajectory on the driver. Abort ("view: ...") when the driver refuses
            it (Refused, which sets no last_error), ends it with an error, or the tool ends off the checked pose."""
            self._check_floor(plan, c[2], c, "the way to the view", "view")
            try:
                result = self.arm.execute_joint_trajectory(
                    rammp_arm.JOINTS,
                    zip(plan.t, plan.q, plan.qd, strict=True),
                    speed_scale=float(self.get_parameter("arm.go_to_speed_scale").value),
                    **motion,
                )
            except Refused as e:
                raise grasp.Abort(f"view: {e} -- HOLDING HERE") from e
            if result.error_code != 0:
                why = result.error_string or f"driver error {result.error_code}"
                raise grasp.Abort(f"view: {why} -- HOLDING HERE")
            off = float(np.linalg.norm(self.arm.get_state()["ee_pos"][:3] - pos))
            if off > 0.01:
                raise grasp.Abort(f"view: the tool stopped {off * 1000:.0f} mm from the checked view -- HOLDING HERE")
            return True

        if execute and not self.mock and route == "streamed" and self.cfg["check_streamed_route"]:
            home = self.arm.raw_joints()
            route_model = route_check.ToolModel(self.arm.robot_description())
            home_position = route_model.fk(home)[0]
            if np.linalg.norm(home_position - self.arm.get_state()["ee_pos"][:3]) > 0.005:
                raise grasp.Abort("route check: driver tool pose disagrees with the robot description")
            selected, planning_s = route_check.select(
                self.arm,
                route_model,
                c,
                t_T_c,
                home,
                self.cfg["grasp_around_deg"],
                radius,
                ctx.checkpoint,
                log,
                candidates=free,
                progress=lambda message: ctx.progress("route", 3.0, message),
            )
            yaw, pos = selected.yaw, selected.position

            def check_route(pre, target, lifted, rotation):
                started = time.monotonic()
                try:
                    checked = route_check.check_stream(
                        self.arm,
                        route_model,
                        self.arm.raw_joints(),
                        home_position,
                        pos,
                        pre,
                        target,
                        lifted,
                        Rotation.from_matrix(rotation),
                        radius,
                        ctx.checkpoint,
                    )
                except route_check.Rejected as rejection:
                    raise grasp.Abort(f"detected brim route refused at the view: {rejection}") from rejection
                log(
                    f"detected brim recheck passed in {time.monotonic() - started:.3f} s; "
                    f"min abs J6 {checked.wrist_deg:.2f}°"
                )
                return checked
        else:
            yaw = grasp.approach_yaw(c, free[0] if free else None)  # the largest free angle
            pos, quat = scene.view_pose(c, grasp.grasp_orientation(yaw), t_T_c)
        log(f"{name} ({by}) at {np.round(c, 3)}; yaw {yaw:.0f} deg; view {np.round(pos, 3)}")
        located = {"container": name, "container_point": c.tolist(), "view_pose": pos.tolist()}
        if ranked is not None:
            located["free_space"] = ranked
        pace()
        if not execute:
            start = self.arm.raw_joints()
            plan = self.arm.plan_to_pose(pos, quat, start)
            if not plan.success:
                raise grasp.Abort(f"view: cuRobo found no path ({plan.message}) -- arm not commanded")
            q = np.round(np.degrees(plan.q[-1])).astype(int).tolist()
            log(f"view             cuRobo {len(plan.t):3d} pts  {plan.t[-1]:.1f} s  joints by pose (deg): {q}")
            grasp.view_joints(self.arm, pos, quat, c, yaw, start, log)
            log("DRY: located and planned the view only (the grasp is detected from the view)")
            return {"executed": False, **located}
        ctx.progress("view", 5.0)
        if mock_outcome is not None and mock_outcome.step == "view":
            raise grasp.Abort(mock_outcome.message)
        if selected is not None:
            log("view: executing the checked joint trajectory")
            ok = execute_checked(selected.view, pos)
            if ok:
                log("view: tool reached the checked pose")
            located.update(
                grasp_around_deg=selected.around,
                route_planning_s=planning_s,
                preview_stream_min_abs_j6_deg=selected.wrist_deg,
            )
        else:
            q_view = grasp.view_joints(self.arm, pos, quat, c, yaw, self.arm.raw_joints(), log)
            if (
                route == "hybrid"
                and not self.mock
                and (q_view is None or np.degrees(q_view[1]) > grasp.VIEW_J2_MAX_DEG)
            ):
                # the view in the grabbing shape (shoulder back), nearest where the arm is: from a view with the
                # shoulder forward the pre-grasp is far away or dives (gen_1_5 2026-12-07: view J2 -6, into the table)
                found = grasp.ik_near(
                    route_check.ToolModel(self.arm.robot_description()),
                    pos,
                    quat,
                    self.arm.raw_joints(),
                    seeds=grasp.PRE_SEEDS,
                    j2_max_deg=grasp.VIEW_J2_MAX_DEG,
                    spread=1.0,
                )
                was = "none" if q_view is None else f"J2 {np.degrees(q_view[1]):.0f}"
                if found is None:
                    raise grasp.Abort(f"view: no view in the grabbing shape (cuRobo's: {was}) -- move the container")
                if found[1] > np.radians(grasp.PRE_MAX_CHANGE_DEG):  # it swung through the table (2026-12-09)
                    log(f"view re-solved in the grabbing shape turns {np.degrees(found[1]):.0f} deg: refused")
                    raise grasp.Abort("view: the container is too far for the arm to look at safely: move closer to it")
                q_view = found[0]
                joints = np.round(np.degrees(q_view)).astype(int).tolist()
                log(f"view re-solved in the grabbing shape (cuRobo's: {was}): {joints}")
            if self.mock:
                ok = (
                    self.arm.go_to_joint_config(q_view, "view", **motion)
                    if q_view is not None
                    else self.arm.go_to_ee_pose(pos, quat, "view", **motion)
                )
            else:
                ok = self._view(q_view, pos, quat, c, log, motion)
        if not ok:
            raise grasp.Abort(f"view: {self.arm.last_error} -- HOLDING HERE")
        if self.mock:
            log("wrist image turned 0 deg for the detector (mock: no real camera)")
        else:
            log(f"wrist image turned {90 * wrist.set_upright()} deg for the detector (world up = image up)")
        pace()
        grabbed = grasp.grab(
            self.arm,
            wrist,
            None,
            True,
            log,
            ctx.progress,
            pos,
            route,
            radius,
            yaw,
            mock=self.mock,
            mock_outcome=mock_outcome,
            pace=pace,
            held=held,
            container=c,
            grasp_source=grasp_source,
            # the YOLO detector, loading in the background since startup (kept loaded: it is GPD's fallback); waited
            # on only when the ring detector runs
            get_model=None if self.mock else self._model,
            gpd_threads=int(self.cfg.get("gpd_threads", 4)),
            free_yaws=None if free is None else [grasp.approach_yaw(c, a) for a in free],
            checkpoint=ctx.checkpoint,  # polled while GPD runs at the view: a cancel stops it
            check_route=check_route,
            **motion,
        )
        if grabbed.get("raised"):  # home with the container: the tool keeps the tilt it lifted it at
            pace()
            ctx.progress("return", 95.0)
            stopped = ""
            if "floor" in grabbed and not self.mock:  # the driver plans this one unseen: watched instead
                held_container = floor.held_points(grabbed["grasp_rotation"])
                shut = float(self.arm.gripper_state().position)
                with floor.Floor(**grabbed["floor"]) as lowest:
                    with floor.Watch(self.arm, lowest, shut, held_container) as watch:
                        grabbed["returned"] = self.arm.go_to_preset("home", orientation_hold=HOLD_LEVEL, **motion)
                stopped = watch.why
            else:
                grabbed["returned"] = self.arm.go_to_preset("home", orientation_hold=HOLD_LEVEL, **motion)
            if stopped:
                grabbed["returned"] = False
                log(f"return stopped: {stopped} -- holding in place")
            elif grabbed["returned"]:
                log("home, holding")
            elif not self.mock and "PLANNING_FAILED" in (self.arm.last_error or ""):
                # home refused at planning (PRESET_SHAPE: carried level, the arm cannot take home's shape):
                # a streamed back-off along the push line, then cuRobo to the first carry pose it plans, held level
                grabbed.update(self._carry(grabbed, log, motion))
            else:
                log(f"return skipped ({self.arm.last_error}) -- holding in place")
        return {**located, **grabbed}

    def _check_floor(self, plan, z, container, what, step_):
        """The planned joint path stays over the floor at height `z` (floor.py), or grasp.Abort: nothing moved."""
        shut = float(self.arm.gripper_state().position)
        try:
            with floor.Floor(z, container) as lowest:
                return lowest.check(plan.q, shut, what)
        except floor.TooLow as e:
            self.get_logger().info(f"floor: {e}")
            raise grasp.Abort(
                f"{step_}: the hand would go too low, into the table: move closer to the container"
            ) from e

    def _view(self, q_view, pos, quat, c, log, motion):
        """To the view: cuRobo's plan (to the joints `q_view`, or the pose), its path over the floor (the container's
        middle `c`, which stands on the table), then exactly that path. True, or grasp.Abort."""
        q_now = np.asarray(self.arm.raw_joints(), dtype=float)
        if q_view is not None:
            q_view = np.asarray(q_view, dtype=float)
            if np.degrees(np.max(np.abs(grasp._wrap(q_view - q_now)))) < 0.5:
                return True  # already there
            plan = self.arm.plan_to_joints(q_view, q_now)
        else:
            plan = self.arm.plan_to_pose(pos, quat, q_now)
        if not plan.success or len(plan.q) < 2:
            raise grasp.Abort(f"view: PLANNING_FAILED {plan.message} -- HOLDING HERE")
        lowest = self._check_floor(plan, c[2], c, "the way to the view", "view")
        log(
            f"view: cuRobo's path checked, {plan.t[-1]:.1f} s at full speed, its lowest point {lowest * 100:.0f} cm "
            f"(the floor {c[2] * 100:.0f} cm)"
        )
        why = self._run_plan(plan, motion)
        if why:
            raise grasp.Abort(f"view: {why} -- HOLDING HERE")
        off = np.degrees(np.max(np.abs(grasp._wrap(np.asarray(plan.q[-1]) - np.asarray(self.arm.raw_joints())))))
        if off > rammp_arm.GO_TO_TRACK_DEG:
            raise grasp.Abort(f"view: the arm stopped {off:.1f} deg from the checked path's end -- HOLDING HERE")
        return True

    def _run_plan(self, plan, motion):
        """Exactly the planned samples on the driver, at the go_to speed: why it failed, or ""."""
        try:
            result = self.arm.execute_joint_trajectory(
                rammp_arm.JOINTS,
                zip(plan.t, plan.q, plan.qd, strict=True),
                speed_scale=float(self.get_parameter("arm.go_to_speed_scale").value),
                **motion,
            )
        except Refused as e:
            return str(e)
        if result.error_code != 0:
            return result.error_string or f"driver error {result.error_code}"
        time.sleep(0.3)  # /joint_states and /ee_state catch up with the move's end
        return ""

    def _carry(self, grabbed, log, motion):
        """After a refused return home: BACK_OFF_M straight back along the approach on the ee_twist stream (the
        line the push came in on, lifted; the force stop on), then go_to_ee_pose to the first of CARRY_POSES that
        cuRobo plans, the tool's orientation as held (level) and held level on the way. A stop, or a move that fails
        once it has started, holds where the arm is."""
        why = self.arm.last_error
        ee = np.asarray(self.arm.get_state()["ee_pos"], dtype=float)
        p, quat = ee[:3], ee[3:7]
        h = np.array([*np.asarray(grabbed.get("approach", [0, 0, 1]), dtype=float)[:2], 0.0])
        out = {"backed_off": False, "carried_to": None}
        if np.linalg.norm(h) < 1e-6:
            log(f"return skipped ({why}) -- holding in place (no horizontal approach to back off along)")
            return out
        p_back = p - BACK_OFF_M * h / np.linalg.norm(h)
        log(f"return home refused ({why}) -- streaming {BACK_OFF_M * 100:.0f} cm back to {np.round(p_back, 3)}")
        try:
            out["back_off_stream"] = grasp.stream.stream_move(
                self.arm, grasp.stream.FilletPath(p, None, p_back), quat, BACK_OFF_SPEED_MPS, "back off", log
            )
            out["backed_off"] = True
        except grasp.stream.Abort as e:
            log(f"back off stopped ({e}) -- holding in place")
            return out
        for target in CARRY_POSES:
            plan = self.arm.plan_to_pose(np.asarray(target), quat, self.arm.raw_joints(), HOLD_LEVEL)
            if not plan.success or len(plan.q) < 2:
                log(f"carry to {list(target)} refused at planning ({plan.message}) -- the next")
                continue
            if "floor" in grabbed:
                try:
                    with floor.Floor(**grabbed["floor"]) as lowest:
                        lowest.check(plan.q, 1.0, "the carry", floor.held_points(grabbed["grasp_rotation"]))
                except floor.TooLow as e:
                    log(f"carry to {list(target)} refused: {e} -- the next")
                    continue
            why = self._run_plan(plan, motion)
            if why:  # it moved and then failed: stay put
                log(f"carry to {list(target)} failed ({why}) -- holding in place")
                return out
            out["carried_to"] = list(target)
            log(f"carried to {list(target)}, holding level")
            return out
        log("no carry pose planned -- holding where the back-off ended")
        return out

    def _camera(self, tfbuf, color_topic, info_topic, depth_topic, frame=""):
        from .camera import Camera

        return Camera(self, tfbuf, rammp_arm.FRAME, color_topic, info_topic, depth_topic, frame)

    def _model(self):
        try:
            return self.model.result()
        except Exception:
            self.model = None  # the next grab tries again
            raise

    def _load_model(self):
        """The detector (its TensorRT engine from model_engine_dir when this robot has one, else the weights on
        torch), run once on each image shape it will see (turned or not): the first inference initialises CUDA
        and takes seconds. A robot with no engine yet gets one built behind it (_build_engine)."""
        from . import brim_engine

        weights, engine_dir, log = self.cfg["model_path"], self.cfg["model_engine_dir"], self.get_logger().info
        try:
            model = self._warmed(brim_engine.load(weights, engine_dir, log))
        except Exception as e:  # noqa: BLE001 -- an engine that does not load here must not cost the grab
            if not engine_dir:
                raise
            log(f"ring detector: the engine did not load ({e}), running the weights on torch")
            return self._warmed(brim_engine.load(weights, "", log))
        if brim_engine.missing(weights, engine_dir) and not self._engine_building:
            self._engine_building = True
            threading.Thread(target=self._build_engine, name="ring-engine", daemon=True).start()
        return model

    def _warmed(self, model):
        for shape in ((400, 640, 3), (640, 400, 3)):
            model.predict(np.zeros(shape, np.uint8), conf=grasp.CONF, retina_masks=True, verbose=False)
        return model

    def _build_engine(self):
        """Build this robot's engine (once: about 6 minutes on an AGX Orin) and switch the detector to it. Grabs
        meanwhile, and after a failed build, run the weights on torch."""
        from . import brim_engine

        log = self.get_logger().info
        try:
            brim_engine.build(self.cfg["model_path"], self.cfg["model_engine_dir"], log)
            switched = Future()
            switched.set_result(
                self._warmed(brim_engine.load(self.cfg["model_path"], self.cfg["model_engine_dir"], log))
            )
        except Exception as e:  # noqa: BLE001 -- no GPU, a full disk, ...: the weights on torch keep working
            log(f"ring detector: building the engine failed, staying on torch: {e}")
            # one that was built and does not run must not be the next start's
            brim_engine.engine_path(self.cfg["model_engine_dir"], self.cfg["model_path"]).unlink(missing_ok=True)
            return
        self.model = switched
        log("ring detector: switched to the engine")


def main():
    run(Capability)


if __name__ == "__main__":
    main()
