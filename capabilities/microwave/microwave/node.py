"""The microwave capability: open and close the microwave door with the arm.

Action `open` (open_door.run): detect the handle from the wrist camera, grasp it, swing the door
open, let go and push it further open (the user's 10-07 push-open demo, replayed relative to the
door). Action `close` (close_door.run): push the door shut with the side of the hand -- no grasp,
the gripper untouched (it may hold a container) -- against the door the open saved. Every leg is
planned and sim-gated before it moves; any failed check stops the run with the arm holding where
it is (EngineError "refused").

SAFETY: the arm moves only if the node runs with `allow_execute:=true` AND the goal sets
`execute`. Otherwise the goal is a dry run (detect, plan and gate every leg; nothing moves) and the
result says so. Someone stands at the e-stop whenever allow_execute is on.

    ros2 launch microwave microwave.launch.py use_orchestrator:=false
    make action CAP=microwave ACTION=open PARAMS='{"execute": false}'
    make action CAP=microwave ACTION=close PARAMS='{"execute": false, "route_over": true}'
"""

import rammp_arm
from capability_engine import Action, Cancelled, CapabilityEngine, EngineError, run
from capability_ui import RunUI, cancel_own_run
from door_common import close_door
from door_common import common as dc
from door_common import open_door as shared_open

from . import chair_model, open_door, recording, ui_text, world
from .perception import WristCamera
from .tee_logger import TeeLogger

COMMON = {
    "execute": {"type": "boolean", "default": False},
    "speed": {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": 1.0},
}


def _schema(default):
    """JSON Schema type of a close setting from its default (None: a number or unset)."""
    if isinstance(default, bool):
        return {"type": "boolean", "default": default}
    if default is None:
        return {"type": ["number", "null"], "default": None}
    return {"type": "number", "default": default}


# ROS parameter -> default. Topics and paths are per robot (the fragment's params:).
PARAMS = {
    "allow_execute": False,
    "data_dir": "/microwave_data",
    "chair_planner_config": "/config/robot/curobo/planner.yaml",
    "color_topic": "/wrist_camera/color/image_raw",
    "camera_info_topic": "/wrist_camera/color/camera_info",
    # every wrist camera's depth, aligned to colour on the D405 and the OAK; the D435i needs aligned_depth_to_color
    "depth_topic": "/wrist_camera/depth/image_rect_raw",
    "camera_frame": "",
    # the scene camera (depth aligned to colour): without boxer, its view of the door places the view pose
    "scene_color_topic": "/scene_camera/color/image_raw",
    "scene_camera_info_topic": "/scene_camera/color/camera_info",
    "scene_depth_topic": "/scene_camera/depth/image_rect_raw",
    # the scene segmenter's 2D boxes on the scene camera (RF-DETR): its box_class box is where the door is looked for
    "scene_detections_topic": "/perception/object_detections",
    # boxer's 3D boxes (scene camera), e.g. /perception/object_detections_3d: the open goes to a view pose in front
    # of the microwave's box and the handle detector crops the wrist camera's points to it. "" (default, 10-30: boxer's
    # box wasn't accurate enough on snorlax) = the scene camera places the view pose.
    "box_topic": "",
    "box_class": "microwave",
    # the CLOSE's view pose (deg, J1..J7): the close goes there first and re-detects the open door with the wrist camera
    # from it. Per placement: teleop the arm to where the wrist camera sees the open door from its hinge outward and the
    # panel beside the opening, and put its joints here. Default: the open's view pose (open_door.VIEW_JOINTS_DEG). A
    # list of numbers as the default, not []: rclpy types an empty list as a byte array and then refuses the numbers
    "close_view_joints_deg": [float(v) for v in open_door.VIEW_JOINTS_DEG],
    # the view pose in front of the box (open_door.VIEW_*): camera distances out from its front face, offsets along it
    # away from the user (+y) and heights above its middle (m), every combination tried, sides first. Per setup.
    "view_dists": list(open_door.VIEW_DISTS),
    "view_heights": list(open_door.VIEW_HEIGHTS),
    "view_sides": list(open_door.VIEW_SIDES),
    # how far out (m, arm base to the tool point, 12 cm past the flange) any goal and the swing may reach. The Gen3
    # is rated to 902 mm; past ~0.90 the arm nears full stretch (a singularity) -- raise it a little at a time
    "max_reach_m": dc.MAX_REACH_M,
    # ... and the grasp itself (m, arm base to the grasp point): the farthest point of the open, since the handle
    # swings toward the arm as the door opens. Raise it with max_reach_m (the swing's first waypoint is the grasp)
    "grasp_max_reach_m": shared_open.MAX_REACH,
    # keep what each run leaves behind, under data_dir: its run folder (runs/<time>_open: run.json, the arm's joints in
    # arm.npz, what the node logs in console.log, a dry run's plan.json) and every detection frame (detections/).
    # Nothing prunes them: on for attended testing only. Off, only the door file and the grasp record are written
    "debug": False,
    # with debug, each run also records a rosbag into its run folder (bag.RunBag): the wrist and scene cameras'
    # colour, depth and intrinsics bag_frame_hz times a second, and TF. A 640x400 frame (colour + depth) is ~1.3 MB, so
    # at 0.5 Hz the two cameras are ~75 MB a minute; past bag_max_mb no more frames (TF still)
    "record_bag": False,
    "bag_frame_hz": 0.5,
    "bag_max_mb": 300.0,
    # ... and the wrist camera's rectified stereo pair, for a learned stereo matcher later (+~15 MB a minute at 0.5):
    # off ("") by default. The camera_infos say which is left (the OAK names its left mono infra2), e.g.
    # /wrist_camera/infra1/image_rect_raw, /wrist_camera/infra1/camera_info and the same for infra2
    "wrist_infra1_topic": "",
    "wrist_infra1_info_topic": "",
    "wrist_infra2_topic": "",
    "wrist_infra2_info_topic": "",
}


# The UI actions (one press each, no settings): what they run. The close's settings are the ones that closed the
# door on 11-12 (hand pointing forward, over the door's top, swing high and spiralling in clear of the handle).
UI_ACTIONS = {
    # the push-open on explicitly: off by default on this branch (d7b1b43), and without it the open ends holding the
    # handle, so the close couldn't follow
    "open_door_ui": ("open", "Open Microwave Door", {"execute": True, "push_open": True}),
    "close_door_ui": (
        "close",
        "Close Microwave Door",
        {
            "execute": True,
            "face_door": True,
            "route_over": True,
            "over_above": 0.10,
            "side_past_hinge": 0.12,
            "push_radius": 0.31,
            "push_radius_end": 0.25,
            "push_z": 0.46,
        },
    ),
}
UI_TITLE = {"open": "Open microwave", "close": "Close microwave"}
UI_DONE = {"open": "Microwave door opened.", "close": "Microwave door closed."}


class _PanelCtx:
    """A UI run's ctx for execute(): everything passes through to the run's own ctx; a ctx.progress() message the UI
    has words for (ui_text.moving: the open's grasp and release) also updates the Stop panel's text, unless the run
    has been stopped or cancelled. The update runs inside the open (on_hold, between the grasp and the swing), so it
    never raises: a panel that fails to update is logged, and the open goes on."""

    def __init__(self, ctx, ui, label, logger):
        self._ctx, self._ui, self._label, self._log = ctx, ui, label, logger

    def progress(self, phase, pct, message="", pausable=True):
        self._ctx.progress(phase, pct, message, pausable)
        text = ui_text.moving(self._label, message)
        if text and not (self._ui.user_stopped or self._ctx.cancelled()):
            try:
                self._ui.moving(text)
            except Exception as error:  # the panel's text must never stop the arm with the hand on the handle
                self._log.warning(f"UI: panel update failed: {error!r}")

    def __getattr__(self, name):
        return getattr(self._ctx, name)


class Capability(CapabilityEngine):
    display_name = "Microwave"
    perception_classes = ["microwave"]
    required_resources = ["arm", "gripper"]
    # the door's state and the gripper's: the preconditions read them (world.py)
    state_reads = ["objects", "doors", "gripper"]
    actions = [
        Action(
            "open",
            "Open the door",
            params_schema={
                "type": "object",
                "properties": {
                    **COMMON,
                    "swing_deg": {"type": "integer", "minimum": 45, "maximum": 75},
                    # on (2026-11-16, the user): the push-open ran on the arm 11-12. The scene camera is still
                    # in no check (11-10 the push-open's 'up and back' hit it)
                    "push_open": {"type": "boolean", "default": True},
                    # stop at the view pose (the open always goes there first, to detect the handle from it)
                    "view_only": {"type": "boolean", "default": False},
                    # proof of concept, side-by-side planner tests: where the plan's IK comes from
                    "planner": {"type": "string", "enum": ["serial", "pool", "curobo"], "default": "serial"},
                    "plan_workers": {"type": "integer", "minimum": 2, "maximum": 15, "default": 8},
                    "compare_planners": {"type": "boolean", "default": False},
                    # this goal's view pose (deg, J1..J7); [] places it from the scene camera's door instead
                    # (view_dists / view_heights / view_sides, each pose asked of cuRobo). Default: VIEW_JOINTS_DEG
                    "view_joints_deg": {"type": "array", "items": {"type": "number"}},
                },
            },
        ),
        Action(
            "close",
            "Close the door",
            params_schema={
                "type": "object",
                "properties": {
                    **COMMON,
                    # first to where the push-open ends -- in front of the middle of the microwave, placed from the
                    # open's door model (open_door.close_view_step; the fixed close view pose if none passes) -- so
                    # the close always plans from the same place relative to the microwave
                    "from_view_pose": {"type": "boolean", "default": True},
                    # then find the open door again (wrist camera) and plan from that (open_door.close_redetect).
                    # Off (11-30): the close plans from the door model the open saved
                    "redetect": {"type": "boolean", "default": False},
                    **{k: _schema(v) for k, v in close_door.CLOSE_DEFAULTS.items()},
                },
            },
        ),
        # the UI's buttons: one press runs the whole open / close (UI_ACTIONS), panels on the UI bridge
        *(Action(ui_id, label) for ui_id, (_, label, _) in UI_ACTIONS.items()),
    ]

    def get_logger(self):
        logger = super().get_logger()
        # the console.log tee only with debug (getattr: the engine logs before __init__ has read the parameters)
        return TeeLogger(logger) if getattr(self, "_debug", False) else logger

    def __init__(self):
        super().__init__("microwave")
        self.cfg = {name: self.declare_parameter(name, default).value for name, default in PARAMS.items()}
        # an empty string can arrive as "null" (sheppy's params file, 10-29: camera_frame) -- it means empty
        self.cfg = {
            k: "" if isinstance(v, str) and v.strip().lower() in ("null", "none") else v for k, v in self.cfg.items()
        }
        self._debug = bool(self.cfg["debug"])
        open_door.configure(self.cfg["data_dir"], debug=self._debug)
        if self.mock:
            dc.enable_chair_collision()
        else:
            boxes, layers = chair_model.load_planner_chair(self.cfg["chair_planner_config"])
            dc.enable_chair_collision(boxes)
            self.get_logger().info(
                f"local chair model: {len(boxes)} boxes from {self.cfg['chair_planner_config']}; "
                f"layers: {', '.join(layers)}; mesh margin: {dc.CHAIR_SIM_MARGIN_M:g} m"
            )
        if self.cfg["close_view_joints_deg"]:
            if len(self.cfg["close_view_joints_deg"]) != 7:
                raise ValueError(f"close_view_joints_deg needs 7 joints (deg), got {self.cfg['close_view_joints_deg']}")
            open_door.CLOSE_VIEW_JOINTS_DEG = tuple(float(v) for v in self.cfg["close_view_joints_deg"])
        open_door.VIEW_DISTS = tuple(float(v) for v in self.cfg["view_dists"])
        open_door.VIEW_HEIGHTS = tuple(float(v) for v in self.cfg["view_heights"])
        open_door.VIEW_SIDES = tuple(float(v) for v in self.cfg["view_sides"])
        dc.MAX_REACH_M = float(self.cfg["max_reach_m"])  # check_curobo_goal reads it at call time
        shared_open.configure(SWING_MAX_REACH=dc.MAX_REACH_M, MAX_REACH=float(self.cfg["grasp_max_reach_m"]))
        if self.cfg["record_bag"] and not self.mock:
            if self._debug:
                self._set_up_bag()
            else:
                self.get_logger().warning("record_bag needs debug (the bag goes in the run folder): no rosbags")
        if self._debug:
            self.get_logger().info(f"debug: every run's logs and frames are kept under {self.cfg['data_dir']}")
        self.get_logger().info(
            f"allow_execute={self.cfg['allow_execute']}: "
            + ("the arm WILL move on execute goals" if self.cfg["allow_execute"] else "every goal is a dry run")
        )

    def _set_up_bag(self):
        from .bag import RunBag  # here, not at import: rosbag2, which the planning tests don't have

        cams = [(self.cfg["color_topic"], self.cfg["camera_info_topic"], self.cfg["depth_topic"])]
        scene = (self.cfg["scene_color_topic"], self.cfg["scene_camera_info_topic"], self.cfg["scene_depth_topic"])
        if all(scene):
            cams.append(scene)
        from rammp_perception_interfaces.msg import ObjectDetections

        # the scene segmenter's 2D boxes (where the view pose comes from without boxer) and boxer's 3D ones, if set
        extra = [
            (topic, "rammp_perception_interfaces/msg/ObjectDetections", ObjectDetections)
            for topic in (self.cfg["scene_detections_topic"], self.cfg["box_topic"])
            if topic
        ]
        stereo = tuple(
            self.cfg[f"wrist_{k}"] for k in ("infra1_topic", "infra1_info_topic", "infra2_topic", "infra2_info_topic")
        )
        stereo = [stereo] if all(stereo) else []
        recording.BAG = lambda run_dir: RunBag(
            self, run_dir, cams, self.cfg["bag_frame_hz"], extra, stereo, self.cfg["bag_max_mb"]
        )

    def _ui_run(self, ui_id, ctx):
        """One UI press runs the whole open or close (UI_ACTIONS) with no intermediate prompts, under a panel with Stop
        (capability_ui.RunUI: Stop cancels this run as the orchestrator's cancel does; the motion stops and a "Stopped"
        notice says whether the hand may be on the handle). A recoverable failure before the hand is on the handle (a
        check refused, nothing past it moved) shows its reason and offers the same button again, with Stop, waiting
        for an explicit tap; one with the hand still on the handle, or any other, is shown with Done only and not
        retried. Every wait is bounded: Done at most NOTICE_TIMEOUT_S, a retry at most PROMPT_TIMEOUT_S (then the
        refusal is returned as it is). The Stop panel's text follows the open's grasp and release (_PanelCtx); an
        orchestrator cancel shows nothing more."""
        action_id, label, params = UI_ACTIONS[ui_id]
        title = UI_TITLE[action_id]
        ui = RunUI(ctx, title, cancel=lambda: cancel_own_run(self), logger=self.get_logger())
        if not self.mock and not self.cfg["allow_execute"]:
            message = f"{title} is disabled: launch with allow_execute:=true for an attended run."
            ui.refuse(ui_text.disabled(title))
            raise EngineError("execution_disabled", message, recoverable=True)
        while True:
            ctx.checkpoint()
            self._holding_handle = None  # unknown until execute() says (on_hold)
            self._said = []  # this run's logged lines (execute's say output): what a "stopped short" panel names
            arm_error_before = getattr(getattr(self, "arm", None), "last_error", "")
            try:
                result = ui.motion(
                    f"{label}: the arm is moving.",
                    lambda: self.execute(action_id, dict(params), _PanelCtx(ctx, ui, label, self.get_logger())),
                    stopped_note=lambda: self._ui_stopped_note(action_id),
                )
            except EngineError as error:
                # stopped on the UI: the "Stopped" notice has said so; an orchestrator cancel has taken the UI back
                if ui.user_stopped or ctx.cancelled():
                    raise
                holding = "holding the handle" in str(error) or error.error_code == "holding_handle"
                self.get_logger().error(f"{ui_id}: {error}")
                # the panel's words (ui_text): the arm's error only if this run set it (it outlives a run)
                arm_error = getattr(getattr(self, "arm", None), "last_error", "")
                arm_error = arm_error if arm_error and arm_error != arm_error_before else ""
                said = list(getattr(self, "_said", None) or [])
                if holding or not error.recoverable:
                    ui.error(ui_text.failure(action_id, str(error), holding, said, arm_error))
                    raise
                # no UI session (standalone), no answer in time: the recoverable failure as it is
                if not ui.retry(
                    ui_text.retry(action_id, str(error), said, arm_error), label, title=f"Unable to {title.lower()}"
                ):
                    raise
                continue
            except Cancelled:
                raise  # Stop showed its own notice; an orchestrator cancel has taken the UI back
            except Exception as error:  # an arm error (e-stop, control taken) or a bug: shown, then raised as it is
                self.get_logger().error(f"{ui_id}: {error!r}")
                if not (ui.user_stopped or ctx.cancelled()):
                    ui.error(ui_text.unexpected(action_id, error, bool(getattr(self, "_holding_handle", False))))
                raise
            ui.done(UI_DONE[action_id], mock=bool(result.get("mock")))
            return result

    def _say(self, text):
        """The run's say() output: logged, and kept for the UI's failure panel (what a run that ended False said)."""
        said = getattr(self, "_said", None)
        if said is not None:
            said.append(str(text))
            del said[:-200]
        self.get_logger().info(text)

    def _ui_stopped_note(self, action_id):
        """What the "Stopped" notice adds: whether the hand may be on the handle (only the open grasps it; the close
        pushes with the side of the hand)."""
        if action_id != "open":
            return ""
        holding = getattr(self, "_holding_handle", None)
        if holding is None:
            return "If the hand is on the handle, let go of it before anything else."
        return "The hand is still on the handle: let go of it before anything else." if holding else ""

    def availability(self, instance_id, world_state):
        """The UI is offered only the one-press actions (UI_ACTIONS); `open` / `close` stay callable directly (their
        params need setting: from the UI they would only dry-run). Each is available only where it can run
        (REVIEW_RULES O1): its world-state preconditions (world.why_not: open needs the door not known open and an
        empty gripper, close the door not known closed), and allow_execute (the mock
        moves nothing: always)."""
        offered = [a for a in super().availability(instance_id, world_state) if a.action_id in UI_ACTIONS]
        for a in offered:
            action_id = UI_ACTIONS[a.action_id][0]
            why = world.why_not(action_id, instance_id, world_state)
            if not why and not self.mock and not self.cfg["allow_execute"]:
                why = f"{UI_TITLE[action_id]} is disabled: launch with allow_execute:=true for an attended run"
            a.available, a.reason = not why, why
        return offered

    def execute(self, action_id, params, ctx):
        if action_id in UI_ACTIONS:
            return self._ui_run(action_id, ctx)
        speed = float(params.get("speed", 1.0))
        if not 0.0 < speed <= 1.0:
            raise EngineError("bad_params", "'speed' must be in (0, 1]", recoverable=True)
        planner = params.get("planner", "serial")  # proof of concept: side-by-side planner tests
        if planner not in ("serial", "pool", "curobo"):
            raise EngineError("bad_params", "'planner' must be serial, pool or curobo", recoverable=True)
        view = params.get("view_joints_deg")
        if view is not None and (not isinstance(view, list) or len(view) not in (0, 7)):
            raise EngineError("bad_params", "'view_joints_deg' must be 7 joint angles (deg), or [] to place it", True)
        execute = bool(params.get("execute", False)) and self.cfg["allow_execute"]
        note = "allow_execute is false: ran as a DRY RUN" if params.get("execute") and not execute else ""
        if self.mock:
            ctx.progress(action_id, 100.0, "mock: nothing detected or moved")
            return {"executed": False, "mock": True}

        ctx.checkpoint()
        # the camera's subscriptions and tf buffer are this action's: the engine destroys them when it ends
        camera = WristCamera(
            self,
            self.cfg["color_topic"],
            self.cfg["camera_info_topic"],
            self.cfg["depth_topic"],
            rammp_arm.FRAME,
            self.cfg["camera_frame"],
            self.cfg["box_topic"],
            self.cfg["box_class"],
        )
        dc.set_camera(camera)
        # the scene camera: the open's view pose without boxer (the close re-detects with the wrist camera only)
        if action_id == "open" and not self.cfg["box_topic"]:
            open_door.set_scene_camera(
                WristCamera(
                    self,
                    self.cfg["scene_color_topic"],
                    self.cfg["scene_camera_info_topic"],
                    self.cfg["scene_depth_topic"],
                    rammp_arm.FRAME,
                    box_class=self.cfg["box_class"],
                    box2d_topic=self.cfg["scene_detections_topic"],
                )
            )
        dc.set_output(self._say)
        ctx.progress(action_id, 0.0, note or ("executing" if execute else "dry run"))
        log_args = {**params, "execute": execute}
        holding = self._holding_handle = False

        def on_hold(now):
            """From the grasp until the push-open lets go the hand is on the handle: a pause or cancel there would
            leave it holding the door, so the step is not pausable and the result says so (and a UI Stop's notice)."""
            nonlocal holding
            holding = self._holding_handle = now
            ctx.progress(action_id, 50.0, "holding the handle" if now else "let go of the handle", pausable=not now)

        held = " -- still holding the handle" if action_id == "open" else ""
        try:
            if action_id == "open":
                saved_view = open_door.VIEW_JOINTS_DEG
                if view is not None:  # this goal's view pose only
                    open_door.VIEW_JOINTS_DEG = tuple(float(v) for v in view) if view else None
                try:
                    ok = open_door.run(
                        self.arm,
                        execute,
                        swing_deg=params.get("swing_deg"),
                        push=bool(params.get("push_open", True)),
                        speed=speed,
                        log_args=log_args,
                        view_only=bool(params.get("view_only", False)),
                        on_hold=on_hold,
                        planner=planner,
                        plan_workers=int(params.get("plan_workers", 8)),
                        compare_planners=bool(params.get("compare_planners", False)),
                    )
                finally:
                    open_door.VIEW_JOINTS_DEG = saved_view
            else:
                settings = {k: v for k, v in params.items() if k in close_door.CLOSE_DEFAULTS}
                stop = open_door.close_view_step(self.arm, execute) if bool(params.get("from_view_pose", True)) else ""
                if stop:  # a dry run away from the view pose: nothing planned or commanded
                    ok, note = True, stop
                else:
                    door_file = None
                    if bool(params.get("redetect", False)):
                        door_file, settings["door_deg"] = open_door.close_redetect(self.arm)
                    ok = close_door.run(
                        self.arm, execute, speed=speed, log_args=log_args, door_file=door_file, **settings
                    )
        except dc.Refused as e:
            raise EngineError(
                "refused", f"{e} -- the arm holds where it is{held if holding else ''}", recoverable=True
            ) from e
        except Cancelled:
            if holding:  # a cancelled action can't move the arm: someone has to let go of the handle
                self.get_logger().error(f"{action_id} cancelled{held}; release it with open_door --release")
            raise
        finally:
            dc.set_output(None)
            dc.set_camera(None)
            open_door.set_scene_camera(None)
        if not execute:
            ctx.checkpoint()  # a dry run makes no arm call after detecting and planning: a cancel there ends it here
        if not ok:
            raise EngineError(
                "stopped",
                f"the {action_id} stopped short -- the arm holds where it is{held if holding else ''}",
                recoverable=True,
            )
        if execute and not (action_id == "open" and params.get("view_only")):  # a view-pose-only open moved no door
            ctx.update_object(self.instance_id, opened=action_id == "open")
        return {"executed": execute, "note": note, "runs_dir": str(dc.RUNS_DIR), "holding_handle": holding}


def main():
    run(Capability)


if __name__ == "__main__":
    main()
