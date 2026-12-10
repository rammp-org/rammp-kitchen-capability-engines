"""The microwave_place capability: put the held container into the open microwave. Taking it out again (Grab
Tupperware) is microwave_grab's.

  microwave_detection.py   where the microwave is, from the scene camera (SAM3 masks + depth)
  place_motion.py          planning, checking and running the arm (Walter Hsieh's place_container motion,
                           with the transit, the straight lines and the release the microwave needs)
  microwave_place_node.py  this action server: parameters, the actions, the plan and state files

Everything is in arm_mount (x forward, y left, z up).

Action:
  place    the tupperware, gripped by its side (after grab_container), into the open microwave:
             1. locate (microwave_detection.locate): the opening's known size fitted to SAM3's cavity mask,
                frame after frame until `frames` consecutive detected frames agree (agree_m / agree_deg);
             2. obstacles: the microwave box from SAM3's "microwave" mask and the shared open-door/body model
                from the microwave's door.json; only the side shift and transit are collision-checked;
             3. plan (place_motion.search_place): for each of side_shifts_cm (the hand moved level to its
                left first) and each of heading_offsets_deg: the side shift, the target and pre-insert pose
                reachable, the straight line in, cuRobo's level transit to the pre-insert pose (refused if it
                swings any joint more than TRANSIT_TRAVEL_MAX_DEG), then on the arm model: the side shift and
                the transit clear_min from the microwave box, the tilt within tilt_max_deg everywhere, the line
                in ending on the target, the line down, the release tilt and the back-out planned (none of
                them collision-checked). The first that passes wins. A dry run stops here and returns the plan
                (also written to state_dir/plans with debug_files on);
             4. with execute (place_motion.run_place): the side shift, cuRobo's transit and the line in as ONE
                motion (insert_speed peak), the impedance lowering until the glass stops it, the gripper opened
                to RELEASE_OPEN in place (still in impedance), the hand pitched RELEASE_TILT_DEG nose-down
                (impedance) so the container slides off, a stop, then position control and the level line back
                out, the hand kept tilted, to above the pre-insert pose.

SAFETY: the arm moves only if the node runs with `allow_execute:=true` AND the goal sets `execute`.
Otherwise every goal is a dry run that locates, plans and checks, and returns the plan. Someone stands at
the e-stop whenever allow_execute is on. Only the first motion (side shift, transit) is checked against the
microwave; from the line in on nothing is collision-checked. Any check that fails refuses with the reason.

UI actions (one press each, fixed settings, panels with Stop on the UI bridge: capability_ui.RunUI):
  place_in_microwave    (microwave tap)                  place, executing
A recoverable refusal before the arm started (no "STOPPED" in front of it) offers the same action again; anything
after the arm started is shown with Done only. Stop cancels the run (the motion in flight stops) and says what the
hand was left holding.

    ros2 launch microwave_place microwave_place.launch.py use_orchestrator:=false allow_execute:=true
    make action CAP=microwave_place ACTION=place PARAMS='{"execute": false}'
"""

import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import rammp_arm
from capability_engine import Action, CapabilityEngine, EngineError, run
from capability_ui import RunUI, cancel_own_run
from door_common import common as door_common
from microwave import constants as microwave_constants

from . import microwave_detection, place_motion, ui_text

# ROS parameter -> default.
PARAMS = {
    "allow_execute": False,
    # Routes the touchscreen's place action to a test-only result without planning or commanding hardware.
    "ui_test_mode": False,
    # in mock mode: the mock cycles through MOCK_FAILURE_CYCLE[action_id] (place), holding each entry for
    # this many attempts before moving on; once every entry has had its turn (or this is 0), the mock always
    # succeeds. A per-goal override is not offered (there's no goal-level equivalent in the other engines either).
    "mock_fail_repeat": 1,
    "record_bag": False,
    # debug files: each place's plan (plans/plan_*.json, last_plan.json) and the descent recording (descents/);
    # false = none. Nothing reads them back
    "debug_files": False,
    "bag_frame_hz": 1.0,
    "bag_state_hz": 25.0,
    # flange face to the closed fingertips (m)
    "tip_past_tool": place_motion.TIP_PAST_TOOL,
    # contact: vz (m/s, + up) back up to this after moving down; 0.0 came 4.5 s late on the flatbot
    "vz_stop": -0.01,
    # the hold after contact, this far (m) below the contact point, while the gripper opens
    "hold_press": 0.003,
    # held in impedance at the start of the lowering this long (s); must end still
    "settle_s": 0.2,
    # contact more than this (m) above where the box's bottom meets the glass = not the glass
    "early_stop": 0.03,
    # joint impedance for the settle, lowering, hold, gripper opening and release tilt (one set: the stiffness never
    # changes mid-place). Default: the driver's documented starting point (rammp_arm.IMPEDANCE)
    "impedance_kq": list(rammp_arm.IMPEDANCE["kq"]),
    "impedance_zeta": rammp_arm.IMPEDANCE["zeta"],
    "impedance_torque_limit": list(rammp_arm.IMPEDANCE["torque_limit"]),
    # the hand's speed where the glass should be (m/s): what the contact test was tuned at
    "lower_speed": 0.12,
    # the plans (plans/, last_plan.json) and the descent recordings (descents/), with debug_files on
    "state_dir": "/config/microwave_place",
    # microwave/open_door's shared door.json; must use the same persistent directory.
    "door_data_dir": "/microwave_data",
    # false: plan the side shift and transit against the scene's microwave box only, without door.json's door model
    "use_door_model": True,
    # locate: the scene camera's depth and intrinsics (the 3D detections are not used)
    "depth_topic": "/scene_camera/depth/image_rect_raw",
    "camera_info_topic": "/scene_camera/color/camera_info",
    "detections_topic": "/perception/object_detections_3d",
    # detect continuously until `frames` consecutive detected frames lie within agree_m / agree_deg of their
    # median (at most timeout_s)
    "frames": 3,
    "timeout_s": 20.0,
    "agree_m": 0.01,
    "agree_deg": 2.0,
    # SAM3's prompt for the whole oven (its outside, for the obstacles)
    "microwave_prompt": "microwave",
    # the tool this far (m) over the turntable glass at the end of the line in (the box's bottom
    # place_motion.BOX_ABOVE lower), then lowered from there; 0.075 keeps the box 2.5 cm over the
    # glass on the way in
    "above": 0.075,
    # the line down is aimed this far (m) below the target; the contact stop ends it (0: down to line_floor, ~5 cm)
    "descent_m": 0.20,
    # the container's spot this far (m) back from the turntable's middle toward the opening, along the oven's axis
    "closer": 0.02,
    # the hand's heading off the oven's axis (deg, + = left), tried in this order; the first that passes wins
    "heading_offsets_deg": [0.0],
    # before the transit, the hand moved this far (cm) level to its left (- = right), tried in this order
    # (each with every heading); the first that passes wins
    "side_shifts_cm": [3.0, -3.0, 6.0, -6.0, 9.0, -9.0],
    # the side shift and the transit: every arm and gripper link at least this far (m) from the microwave box
    "clear_min": 0.01,
    # the hand's tilt vs the start, anywhere on the transit and the lines (deg)
    "tilt_max_deg": 2.0,
    # the hand's peak speed (m/s; position control, min-jerk: about half of it on average) on the approach
    # (side shift + transit + line in, one motion) and the back-out
    "insert_speed": 0.16,
}
EXECUTE = {"type": "object", "properties": {"execute": {"type": "boolean", "default": False}}}
PLACE = EXECUTE

# The UI's button (the orchestrator labels it with the id): what it runs, with fixed params, and on which tapped
# class it is offered. Grab Tupperware is microwave_grab's.
UI_ACTIONS = {
    "place_in_microwave": ("place", "Place Tupperware in Microwave", {"execute": True}, ["microwave"]),
}
UI_TITLE = {
    "place_in_microwave": "Place in microwave",
}
UI_MOVING = {
    "place_in_microwave": "Placing the tupperware in the microwave: the arm is moving.",
}
UI_TEST_MOVING = "Touchscreen route test running. No robot motion will be commanded."
UI_DONE = {
    "place_in_microwave": "Tupperware placed in the microwave.",
}
UI_TEST_DONE = "Touchscreen test passed: request reached microwave_place. No placement was performed."
UI_RETRY = {"place_in_microwave": "Place"}
# error codes a UI action offers again (when not "STOPPED ..."): checks that refused before the arm started
UI_RETRYABLE = ("refused", "recording")

# mock_fail_repeat cycles through these, per action_id, in the order a real run would meet them: (error_code,
# message), copied verbatim/near-verbatim from place_motion.py/microwave_detection.py's own Refused/NotLocated
# text. Unlike fridge/microwave, every real failure here is error_code "refused" -- whether it's retryable is decided
# purely by the message starting with "STOPPED" (added by _started()/the real code once the arm has actually been
# commanded), so that's reproduced here directly in the message text rather than as a separate flag.
#
# Why "place" stays a fully-separated canned branch here, unlike grab_container/microwave's woven mock (real
# pipeline run with only perception/camera swapped): it plans transit moves with cuRobo (arm.plan_to_pose /
# plan_to_joints, via search_place()), and
# capability_engine.arm's mock stub for those planner actions (_plan_goal) always returns a "successful" Plan with
# NO trajectory samples ("mock: not sent"). Every real caller here checks len(plan.q) >= 2 right after planning, so
# running the real planning code under mock would deterministically hit "cuRobo returned no executable trajectory"
# every time, not a usable weave. "place" also has a second, independent blocker: run_place's descent
# (place_motion.lower()) stops on a live contact-detection monitor (a velocity reversal on /ee_state) -- the mock
# arm backend has no simulated force/contact physics at all, so that check could never pass either. Fixing this for
# real would mean teaching capability_engine/arm.py's shared mock stub to synthesize trajectory samples (and, for
# "place", simulated contact) -- a cross-engine change with a much bigger blast radius than this one capability,
# deliberately left out of scope here.
MOCK_FAILURE_CYCLE = {
    "place": (
        ("refused", "no SAM3 'microwave' mask on the scene frame"),
        ("refused", "12 depth points on SAM3's 'microwave' mask (need 40)"),
        ("refused", "cuRobo refused microwave obstacles: scene rejected"),
        ("refused", "nothing passed: shift +3 heading +0 cuRobo: no plan; shift -3 heading +0 cuRobo: no plan"),
        ("refused", "the arm is 3.4 deg from where the plan starts (max 2): re-plan"),
        ("refused", "STOPPED, nothing moved: the arm is e-stopped (fault)"),
        ("refused", "STOPPED: the approach did not complete (driver fault)"),
        (
            "refused",
            "STOPPED in the oven, holding the container: the hand is 2.1 cm / 3.0 deg from the target -- "
            "not lowering",
        ),
        (
            "refused",
            "STOPPED in the oven, holding the container, not lowering: went down 8 cm without stopping on " "anything",
        ),
        (
            "refused",
            "STOPPED: the hand stopped at tool z=0.210, 4 cm above where the bottom meets the table -- it "
            "hit something else; NOT letting go (holding in impedance)",
        ),
        ("refused", "STOPPED, hand NOT backed out: the gripper only opened to 0.03 (asked 0.08)"),
        ("refused", "STOPPED, gripper open, in the oven (position control): the tilt failed (driver fault)"),
        (
            "refused",
            "STOPPED, gripper open, hand NOT backed out (position control): the arm can't go straight 6 cm " "of 8 cm",
        ),
        ("refused", "STOPPED, gripper open: the back-out ended 3.2 cm from its planned end (max 2 cm)"),
    ),
}


def _shared_door_model(door_file, common):
    """The recorded microwave door's shared collision boxes at its recorded open angle."""
    try:
        door = json.loads(door_file.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise place_motion.Refused(f"can't read microwave door record {door_file}: {error}") from error
    if not isinstance(door, dict) or "door_open_deg" not in door:
        raise place_motion.Refused(f"microwave door record {door_file} has no door_open_deg")
    try:
        frame = common.DoorFrame(door, float(door.get("open_sign", 1.0)))
        open_grasp_pos = frame.bodies_point(float(door["door_open_deg"]))
        boxes, info = common.door_model_boxes(door, open_grasp_pos)
    except (KeyError, TypeError, ValueError) as error:
        raise place_motion.Refused(f"microwave door record {door_file} is invalid: {error}") from error
    return door, open_grasp_pos, boxes, info


def _shared_curobo_boxes(scene_boxes, door_boxes):
    """Convert the existing scene boxes to door_common's box format and append its door model."""
    return [
        (
            box["name"],
            box["position"],
            [float(dimension) / 2 for dimension in box["dims"]],
            np.radians(float(box["rpy_deg"][2])),
        )
        for box in scene_boxes
    ] + list(door_boxes)


def _hand_note(phase):
    """What the hand holds after a stop or failure in `phase` (the last ctx.progress phase of the place)."""
    notes = {
        "approach": "The hand is holding the container, at or in the microwave's opening.",
        "lower": "The hand is holding the container in the microwave.",
        "open": "The container is on the turntable; the gripper may be open, still in the microwave.",
        "tilt": "The gripper is open in the microwave; the container is on the turntable.",
        "back-out": "The container is in the microwave; the open hand is part way out.",
    }
    return notes.get(phase, "The hand is still holding the container.")


@contextmanager
def _started(what):
    """Around the part of an action that runs the arm: any refusal from it reads "STOPPED ..." (the arm may have
    moved, so a UI action never offers it again), whatever its own wording (e.g. a check after the approach)."""
    try:
        yield
    except place_motion.Refused as e:
        if str(e).startswith("STOPPED"):
            raise
        raise place_motion.Refused(f"STOPPED during the {what}: {e}") from e


def _goal_camera(node, key, make):
    """The camera `make()` builds, built once per UI goal. A UI goal (_ui_goal) retries a refused attempt
    inside one action, and a camera's subscriptions, TF buffer and SAM3 client live until that action ends:
    a camera made per attempt left every earlier attempt's still receiving raw images. Under a UI goal each
    attempt gets the goal's one camera for `key` (its class and arguments); a direct action, with no retries,
    builds its own as before. A camera that could not be built is not kept."""
    cameras = getattr(node, "_goal_cameras", None)
    if cameras is None:
        return make()
    if key not in cameras:
        cameras[key] = make()
    return cameras[key]


class _PhaseCtx:
    """The action's ctx, remembering the last progress phase (to say what the hand holds after a stop)."""

    def __init__(self, ctx):
        self._ctx = ctx
        self.phase = ""

    def progress(self, phase, *args, **kwargs):
        self.phase = phase
        return self._ctx.progress(phase, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._ctx, name)


def _json_default(o):
    if isinstance(o, np.ndarray | np.generic):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


class Capability(CapabilityEngine):
    display_name = "Place in microwave"
    # a microwave tap offers place_in_microwave
    perception_classes = ["microwave"]
    required_resources = ["arm", "gripper"]
    actions = [
        Action("place", "Place the held container in the open microwave", params_schema=PLACE),
        *(
            Action(ui_id, label, perception_classes=list(classes))
            for ui_id, (_, label, _, classes) in UI_ACTIONS.items()
        ),
    ]

    def __init__(self, **node_kwargs):
        super().__init__("microwave_place", **node_kwargs)
        self.cfg = {name: self.declare_parameter(name, default).value for name, default in PARAMS.items()}
        microwave_constants.configure(self.cfg["door_data_dir"])
        self._mock_attempts = {}  # mock_fail_repeat's count, per action_id, across separate goals (_mock_outcome)
        self.cfg["gains"] = {
            "kq": [float(v) for v in self.cfg["impedance_kq"]],
            "zeta": float(self.cfg["impedance_zeta"]),
            "torque_limit": [float(v) for v in self.cfg["impedance_torque_limit"]],
        }
        self.state_dir = Path(self.cfg["state_dir"])
        self.get_logger().info(
            f"allow_execute={self.cfg['allow_execute']}: "
            + ("the arm WILL move on execute goals" if self.cfg["allow_execute"] else "every goal is a dry run")
        )

    def execute(self, action_id, params, ctx):
        if self.cfg.get("ui_test_mode", False):
            if action_id in UI_ACTIONS:
                return self._ui_goal(action_id, ctx)
            if action_id != "place":
                raise EngineError(
                    "ui_test_only",
                    f"{action_id} is disabled in ui_test_mode; only the no-motion place UI test is available.",
                    recoverable=True,
                )
            message = "UI test only: place handler reached; no robot motion commanded and no placement performed."
            ctx.progress("ui_test", 100.0, message, pausable=False)
            return {"executed": False, "placed": False, "ui_test_only": True, "message": message}
        if action_id in UI_ACTIONS:
            return self._ui_goal(action_id, ctx)
        if not self.cfg["record_bag"]:
            return self._execute_behavior(action_id, params, ctx)
        # Lazy imports keep the pure planning helpers usable without ROS bag tools.
        try:
            from .bag import RecordingError, RunBag
        except ImportError as exc:
            raise EngineError("recording", f"rosbag dependencies unavailable: {exc}", recoverable=True) from exc
        c = self.cfg
        camera = (microwave_detection.SAM3_IMAGE_TOPIC, c["camera_info_topic"], c["depth_topic"])
        try:
            recorder = RunBag(
                self,
                self.state_dir,
                action_id,
                params,
                json.loads(json.dumps(c, default=_json_default)),
                camera,
                frame_hz=c["bag_frame_hz"],
                state_hz=c["bag_state_hz"],
            )
        except RecordingError as exc:
            raise EngineError("recording", str(exc), recoverable=True) from exc
        with recorder:
            self.get_logger().info(f"run bag: {recorder.path}")
            result = self._execute_behavior(action_id, params, ctx)
            recorder.result = json.loads(json.dumps(result, default=_json_default))
        return {**result, "bag_path": str(recorder.path), "recording_errors": list(recorder.errors)}

    def _ui_goal(self, ui_id, ctx):
        """_ui_run with one set of cameras for all its attempts (_goal_camera), dropped as the goal ends."""
        self._goal_cameras = {}
        try:
            return self._ui_run(ui_id, ctx)
        finally:
            self._goal_cameras = None

    def _ui_run(self, ui_id, ctx):
        """One UI press runs the whole action (UI_ACTIONS) with its fixed params, under capability_ui.RunUI: a progress
        panel with Stop while it runs (Stop cancels this run: the motion in flight stops), then Done, failed or
        Stopped (saying what the hand holds). A recoverable refusal before the arm started (UI_RETRYABLE, not
        "STOPPED ...") shows its reason and offers the action again, waiting for an explicit tap; anything after the
        arm started is shown with Done only, never retried. Every final notice is shown and waited on (bounded) before
        this returns or raises."""
        action_id, _, params, _ = UI_ACTIONS[ui_id]
        title = UI_TITLE[ui_id]
        ui = RunUI(ctx, title, cancel=lambda: cancel_own_run(self), logger=self.get_logger())
        test_place_route = self.cfg.get("ui_test_mode", False) and ui_id == "place_in_microwave"
        if self.cfg.get("ui_test_mode", False) and not test_place_route:
            message = "UI test mode only supports the Place Tupperware in Microwave no-motion test."
            ui.refuse(message)
            raise EngineError("ui_test_only", message, recoverable=True)
        if not self.mock and not self.cfg["allow_execute"] and not test_place_route:
            message = f"{title} is disabled: launch with allow_execute:=true for an attended run."
            ui.refuse(ui_text.disabled(title))
            raise EngineError("execution_disabled", message, recoverable=True)
        while True:
            ctx.checkpoint()
            run_ctx = _PhaseCtx(ctx)
            try:
                result = ui.motion(
                    UI_TEST_MOVING
                    if self.cfg.get("ui_test_mode", False) and ui_id == "place_in_microwave"
                    else UI_MOVING[ui_id],
                    lambda run_ctx=run_ctx: self.execute(action_id, dict(params), run_ctx),
                    stopped_note=lambda run_ctx=run_ctx: _hand_note(run_ctx.phase),
                )
            except EngineError as error:
                self.get_logger().error(f"{ui_id}: {error}")
                if ui.user_stopped or ctx.cancelled():
                    raise  # Stop showed its own notice; an orchestrator cancel has taken the UI back
                message = str(error)
                hand = _hand_note(run_ctx.phase)
                if error.recoverable and error.error_code in UI_RETRYABLE and not message.startswith("STOPPED"):
                    if ui.retry(ui_text.retry(message, "microwave"), UI_RETRY[ui_id], title=f"{title}: not done"):
                        continue
                    raise  # no UI session, no answer in time
                ui.error(ui_text.failure(message, "microwave", hand))
                raise
            except Exception as error:  # Cancelled, an arm error (e-stop, control taken), a bug
                self.get_logger().error(f"{ui_id}: {error!r}")
                if not (ui.user_stopped or ctx.cancelled()):
                    ui.error(ui_text.unexpected(error, _hand_note(run_ctx.phase)))
                raise
            done_message = UI_TEST_DONE if result.get("ui_test_only") else UI_DONE[ui_id]
            ui.done(done_message, mock=bool(result.get("mock")))
            return result

    def availability(self, instance_id, world_state):
        """The UI is offered only the one-press action (UI_ACTIONS) on a microwave tap: place_in_microwave. `place`
        stays callable directly (its params need setting: from the UI it would only dry-run)."""
        return [a for a in super().availability(instance_id, world_state) if a.action_id in UI_ACTIONS]

    def _mock_outcome(self, action_id):
        """mock_fail_repeat's own cycle (microwave's/fridge's convention): this action_id's next MOCK_FAILURE_CYCLE
        entry, each one taken `mock_fail_repeat` attempts in a row before the next takes its turn; once every entry
        has had its turn, None forever after (the mock succeeds unconditionally, as it did before this parameter
        existed). 0 (or an empty cycle) means always None."""
        repeat = int(self.cfg["mock_fail_repeat"])
        cycle = MOCK_FAILURE_CYCLE.get(action_id, ())
        if repeat <= 0 or not cycle:
            return None
        attempt = self._mock_attempts.get(action_id, 0)
        self._mock_attempts[action_id] = attempt + 1
        index = attempt // repeat
        return cycle[index] if index < len(cycle) else None

    def _execute_behavior(self, action_id, params, ctx):
        execute = bool(params.get("execute", False)) and self.cfg["allow_execute"]
        note = "allow_execute is false: ran as a DRY RUN" if params.get("execute") and not execute else ""
        if self.mock:
            outcome = self._mock_outcome(action_id)
            if outcome is not None:
                error_code, message = outcome
                raise EngineError(error_code, message, recoverable=True)
            ctx.progress(action_id, 100.0, "mock: nothing planned or moved")
            return {"executed": False, "mock": True}
        log = self.get_logger().info
        try:
            model = place_motion.Model(self.cfg["tip_past_tool"])
            return {**self._place(model, execute, ctx, log), "note": note}
        except (place_motion.Refused, microwave_detection.NotLocated) as e:
            raise EngineError("refused", str(e), recoverable=True) from e

    def _place(self, model, execute, ctx, log):
        c = self.cfg
        q0 = np.asarray(self.arm.raw_joints(), dtype=float)
        oven, loc, boxes, curobo_boxes, world_info, stamp = self._oven_obstacles(ctx, log)
        outgoing = [{**box, "name": f"microwave_place_{box['name']}"} for box in curobo_boxes]
        with door_common.planner_obstacles(self.arm, outgoing, "microwave place") as (ok, message):
            if not ok:
                raise place_motion.Refused(f"cuRobo refused microwave obstacles: {message}")
            checker = place_motion.Checker(model, boxes)
            try:
                if c["use_door_model"]:
                    door, open_grasp_pos, door_boxes, door_info = _shared_door_model(door_common.DOOR_FILE, door_common)
                    world_info["door_open_deg"] = door_info["open_deg"]
                    world_info["door_boxes"] = [box[0] for box in door_boxes]
                    bodies, _ = door_common.add_door_model(model.scene, model.rb, door, open_grasp_pos)
                    checker.bodies.extend(bodies)
                    # 4-5. the first heading that passes every stage
                    ctx.progress("plan", 0.0)
                    with door_common.door_in_curobo(
                        self.arm, _shared_curobo_boxes(boxes, door_boxes), "microwave place transit"
                    ) as door_loaded:
                        if not door_loaded:
                            raise place_motion.Refused("cuRobo refused microwave door obstacles")
                        cand, plan, res, attempts = place_motion.search_place(
                            self.arm, model, checker, q0, oven, c, log
                        )
                else:
                    world_info["door_model"] = "off"
                    log("door model OFF (use_door_model false): side shift and transit checked against the scene box")
                    ctx.progress("plan", 0.0)
                    cand, plan, res, attempts = place_motion.search_place(self.arm, model, checker, q0, oven, c, log)
                summary, record = place_motion.summarize(
                    model, q0, loc, oven, world_info, boxes, cand, plan, res, attempts, c
                )
                path = self._save_plan(record, stamp)
                summary["plan_file"] = "" if path is None else str(path)
                log(
                    f"plan: side shift {cand['shift_cm']:+.0f} cm, heading {cand['offset_deg']:+.0f} deg, clearance "
                    + ", ".join(f"{k} {v[0]:.1f} cm" for k, v in summary["clearance_cm"].items())
                    + f", tilt {summary['max_tilt_deg']:.1f} deg, approach (shift + transit + line in "
                    f"{cand['insert_m'] * 100:.0f} cm) in {summary['duration_s']['approach']:.1f} s"
                    + ("" if path is None else f" -> {path}")
                )
                if not execute:
                    log("DRY RUN -- all checks passed, nothing commanded")
                    return {"executed": False, "plan": summary}
                # 6. execute
                with _started("place"):
                    result = place_motion.run_place(
                        self.arm,
                        model,
                        q0,
                        oven,
                        cand,
                        plan,
                        c,
                        ctx,
                        log,
                        self.state_dir / "descents" if self.cfg["debug_files"] else None,
                        res,
                    )
                return {**result, "plan": summary}
            finally:
                checker.close()

    def _oven_obstacles(self, ctx, log):
        """Locate the oven and build its local and planner obstacle boxes."""
        c = self.cfg

        # 2. locate
        ctx.progress("locate", 0.0)
        topics = (c["depth_topic"], c["camera_info_topic"], c["detections_topic"])
        camera = _goal_camera(
            self, ("scene", *topics), lambda: microwave_detection.SceneCamera(self, rammp_arm.FRAME, topics)
        )
        loc = microwave_detection.locate(
            self,
            rammp_arm.FRAME,
            topics,
            int(c["frames"]),
            c["timeout_s"],
            c["agree_m"],
            c["agree_deg"],
            log,
            camera=camera,
            extra_prompt=c["microwave_prompt"],
        )
        oven = place_motion.Oven(loc["fit"])
        log(
            f"microwave: point {np.round(oven.point, 3).tolist()}, axis {np.round(oven.n[:2], 3).tolist()}, glass z "
            f"{oven.floor_z:.3f} (the frame nearest the median of {loc['frames']} of {loc['detected']}, "
            f"within {loc['spread_m'] * 100:.1f} cm, {loc['spread_deg']:.1f} deg)"
        )

        # 3. obstacles
        ctx.progress("obstacles", 0.0)
        shot = loc["body"]  # the locate's frame of SAM3's "microwave" (the oven's body)
        boxes, curobo_boxes, world_info = place_motion.microwave_obstacles(
            oven, shot["depth_m"], shot["K"], shot["world_T_cam"], shot["mask"]
        )
        stamp = time.strftime("%Y%m%d_%H%M%S")
        log(
            f"world: the microwave as one box from {world_info['points']} depth points, in oven coordinates (cm) "
            f"along {world_info['along_cm']}, across {world_info['across_cm']}, up {world_info['up_cm']}"
        )
        return oven, loc, boxes, curobo_boxes, world_info, stamp

    # -- debug files -----------------------------------------------------------------------------

    def _save_plan(self, record, stamp):
        path = self._save(f"plans/plan_{stamp}.json", record)
        self._save("last_plan.json", record)
        return path

    def _save(self, name, record):
        """Write a debug file (nothing reads it back): only with debug_files on. Returns its path, or None when
        off or the write failed; a failed write is logged and the action goes on."""
        if not self.cfg["debug_files"]:
            return None
        path = self.state_dir / name
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record, indent=1, default=_json_default))
        except OSError as e:
            self.get_logger().warning(f"can't save {name} in {self.state_dir} ({e}); going on without it")
            return None
        return path


def main():
    run(Capability)


if __name__ == "__main__":
    main()
