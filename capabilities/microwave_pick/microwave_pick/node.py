"""The microwave_pick capability: Pick up from microwave, the pick the driver lines up.

  manual_pick.py   pick_ready / pick_close: the arm's two moves (no camera, no model of the microwave)
  back_up.py       before the reach: the chair backed up until the reach clears the microwave (the scene camera once,
                   then odometry; ramms_ui_tools' floor box on the UI)
  pick_view.py     while the driver lines the fingers up: the wrist camera on the UI
  node.py          this action server

Its own engine, beside microwave_grab: it offers only Pick up from microwave, and microwave_grab keeps Grab
Tupperware (its take-out). It uses microwave_grab's modules for what the two share: the microwave's locate
(microwave_detection), the arm model and checks (place_motion), and the gripper's close on the brim and the timed lift
(take_out).

Everything is in arm_mount (x forward, y left, z up).

Actions:
  pick_ready   the gripper opens (grip_open), then cuRobo takes the arm to manual_pick_joints: the open hand out in
               front of the chair, at the brim's height
  pick_close   at that pose only: the gripper closes on the brim, then the hand rises straight up manual_pick_lift_m

UI action (one press, panels with Stop on the UI bridge: capability_ui.RunUI):
  manual_pick_from_microwave  (microwave tap) the floor box until the chair is back far enough (or "Is the path
               clear?"), pick_ready, "line up, then tap Grab" with the wrist camera's feed, pick_close, Done. A
               refused reach (nothing moved) is offered again; a refused close is shown, not offered again.

SAFETY: the arm moves only if the node runs with `allow_execute:=true` AND the goal sets `execute`. Otherwise every
goal is a dry run. Someone stands at the e-stop whenever allow_execute is on.

    ros2 launch microwave_pick microwave_pick.launch.py use_orchestrator:=false allow_execute:=true
    make action CAP=microwave_pick ACTION=pick_ready PARAMS='{"execute": false}'
"""

import contextlib
import time

import rammp_arm
from capability_engine import Action, Cancelled, CapabilityEngine, EngineError, run
from capability_ui import PROMPT_TIMEOUT_S, STOP, STOPPED_MESSAGE, RunUI, cancel_own_run
from microwave_grab import microwave_detection, place_motion, ui_text

from . import manual_pick

PARAMS = {
    # The arm moves only with this true AND `execute` in the goal; otherwise every goal is a dry run
    "allow_execute": False,
    "flange_to_tip": 0.17955,  # flange face to the closed fingertips (m)
    "grip_open": 0.0,  # the gripper's opening for the reach (0 = fully open .. 1 closed)
    # the ready pose (rad): the open hand out in front of the chair at the brim's height, as set on gen_1_5 on
    # 2026-12-10 (tool at 0.83, -0.19, 0.33 m in arm_mount)
    "manual_pick_joints": [0.1624, 0.2947, -2.7847, -1.4292, -2.5210, -0.6276, 2.4066],
    "manual_pick_speed_scale": 0.3,  # cuRobo's move there (position control)
    "manual_pick_lift_m": 0.02,  # straight up after the close: the container off the turntable
    # before the reach (back_up.py): the scene camera locates the opening once, then odometry alone; with the chair
    # too close, a top-down floor box on the UI until it has backed up. The opening's centre must be this far in front
    # of the pick pose's tool (m): the fingers past the tool, the opening's recess behind the front, and a margin
    "manual_pick_back_up": True,
    "manual_pick_clear_m": 0.12,
    "manual_pick_back_up_timeout_s": 300.0,
    # the locate: the scene camera's depth and intrinsics, as microwave_grab's
    "depth_topic": "/scene_camera/depth/image_rect_raw",
    "camera_info_topic": "/scene_camera/color/camera_info",
    "detections_topic": "/perception/object_detections_3d",
    "frames": 3,
    "timeout_s": 45.0,
    "agree_m": 0.01,
    "agree_deg": 2.0,
    # the feed on the UI while the driver lines the fingers up
    "wrist_color_topic": "/wrist_camera/color/image_raw",
}

EXECUTE = {"type": "object", "properties": {"execute": {"type": "boolean", "default": False}}}
MICROWAVE_CLASSES = ["microwave"]  # the scene segmenter's class: the oven is in the scene camera's view
PICK = "manual_pick_from_microwave"
TITLE = "Pick up from microwave"
UI_MOVING = {
    "pick_ready": "The arm is reaching out in front of the chair, the gripper open.",
    "pick_close": "Closing on the tupperware and lifting it.",
}
UI_DONE = "Holding the tupperware. Drive straight back, slowly."
UI_RETRY = "Try Again"
# the two questions: the path out in front, then the line-up
CLEAR = {"button_id": "clear", "label": "Path is clear"}
UI_ASK_CLEAR = "The arm will reach out in front of the chair with the gripper open. Is the path clear?"
GRAB_NOW = {"button_id": "grab", "label": "Grab"}
UI_ASK_LINE_UP = (
    "Drive the chair until the tupperware's rim is between the open fingers, and stop. Then tap Grab: the gripper "
    "closes and lifts it 2 cm."
)
UI_OPEN_FRONT = "The arm is out in front of the chair, the gripper open."
UI_LOOKING = "Looking at the microwave. Keep the chair still."
UI_UNSEEN = "The arm couldn't see the microwave: make sure the chair is far enough back for the arm to reach out."
BEAT_S = 20.0  # ctx.progress while waiting on the user: the orchestrator cancels a run silent for 120 s
UI_RETRYABLE = ("refused",)  # error codes the reach offers again (when not "STOPPED ..."): nothing moved


def _hand_note(phase):
    """What the hand holds after a stop or failure in `phase` (the last ctx.progress phase of the step)."""
    notes = {
        "reach": "The open hand is on its way out in front of the chair; nothing is held.",
        "close": "The gripper was closing on the tupperware: it may be holding it.",
        "lift": "The hand is holding the tupperware in the microwave.",
    }
    return notes.get(phase, "Nothing has been grasped.")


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


class Capability(CapabilityEngine):
    display_name = TITLE
    perception_classes = list(MICROWAVE_CLASSES)
    required_resources = ["arm", "gripper"]
    actions = [
        Action("pick_ready", "Open the gripper and reach out to the manual pick pose", params_schema=EXECUTE),
        Action("pick_close", "At the manual pick pose: close on the brim and lift it", params_schema=EXECUTE),
        Action(PICK, TITLE, perception_classes=list(MICROWAVE_CLASSES)),
    ]

    def __init__(self, **node_kwargs):
        super().__init__("microwave_pick", **node_kwargs)
        self.cfg = {name: self.declare_parameter(name, default).value for name, default in PARAMS.items()}
        self.get_logger().info(
            f"allow_execute={self.cfg['allow_execute']}: "
            + ("the arm WILL move on execute goals" if self.cfg["allow_execute"] else "every goal is a dry run")
        )

    def availability(self, instance_id, world_state):
        """Offer the UI action on a microwave tap; pick_ready / pick_close stay direct actions."""
        return [a for a in super().availability(instance_id, world_state) if a.action_id == PICK]

    def execute(self, action_id, params, ctx):
        if action_id == PICK:
            return self._ui_run(ctx)
        # only a JSON true executes: a hand-written "false" (a string) must stay a dry run
        execute = params.get("execute", False) is True and self.cfg["allow_execute"]
        note = "allow_execute is false: ran as a DRY RUN" if params.get("execute") and not execute else ""
        if self.mock:
            ctx.progress(action_id, 1.0, "mock: nothing planned or moved")
            return {"executed": False, "mock": True}
        log = self.get_logger().info
        try:
            if action_id == "pick_ready":
                return {**manual_pick.pick_ready(self.arm, self.cfg, execute, ctx, log), "note": note}
            model = place_motion.Model(self.cfg["flange_to_tip"])
            return {**manual_pick.pick_close(self.arm, model, self.cfg, execute, ctx, log), "note": note}
        except place_motion.Refused as e:
            raise EngineError("refused", str(e), recoverable=True) from e

    def _ui_run(self, ctx):
        """Pick up from microwave: the floor box or "Path is clear?", pick_ready, "line up, then tap Grab", pick_close,
        Done, under RunUI (Stop on every panel cancels the run, the motion in flight stops)."""
        ui = RunUI(_PhaseCtx(ctx), TITLE, cancel=lambda: cancel_own_run(self), logger=self.get_logger())
        if not self.mock and not self.cfg["allow_execute"]:
            ui.refuse(ui_text.disabled(TITLE))
            raise EngineError(
                "execution_disabled",
                f"{TITLE} is disabled: launch with allow_execute:=true for an attended run.",
                recoverable=True,
            )
        checked = self._back_up(ui, ctx)  # None: not checked; True: the person tapped Reach out on the floor box
        if checked is not True:
            ask = UI_ASK_CLEAR if checked is False else f"{UI_UNSEEN} {UI_ASK_CLEAR}"
            self._ask(ui, ctx, ask, CLEAR, "Nothing moved.")
        self._ui_step(ui, ctx, "pick_ready")
        try:
            with self._wrist_feed(ui, ctx):  # the driver lines the fingers up on the wrist camera
                self._ask(ui, ctx, UI_ASK_LINE_UP, GRAB_NOW, UI_OPEN_FRONT)
        except Cancelled:
            if ui.user_stopped:  # RunUI's Stop shows nothing here: say where the arm is
                ui.notice(f"{STOPPED_MESSAGE} {UI_OPEN_FRONT}", title=f"{TITLE}: stopped", style="warning")
            raise
        result = self._ui_step(ui, ctx, "pick_close")
        ui.done(UI_DONE, mock=bool(result.get("mock")))
        return result

    def _wrist_feed(self, ui, ctx):
        """pick_view.wrist_feed on the wrist camera; nothing without ramms_ui_tools (or in the mock)."""
        log = self.get_logger().info
        if self.mock:
            return contextlib.nullcontext()
        try:
            from . import pick_view  # ramms_ui_tools: only for this
        except ImportError as error:
            log(f"wrist feed: not shown ({error!r})")
            return contextlib.nullcontext()
        return pick_view.wrist_feed(self, ctx, ui, self.cfg["wrist_color_topic"], log)

    def _back_up(self, ui, ctx):
        """Before the reach (back_up.py): None when the microwave wasn't seen, False when the chair is already clear
        (or the check is off), True once the person tapped Reach out on the floor box. Nothing moves; a timeout is a
        recoverable refusal, Stop a cancel."""
        c, log = self.cfg, self.get_logger().info
        if self.mock or not c["manual_pick_back_up"]:
            return False
        try:
            from . import back_up  # ramms_ui_tools: only for this
        except ImportError as error:
            log(f"back up: no floor box ({error!r})")
            return None
        topics = (c["depth_topic"], c["camera_info_topic"], c["detections_topic"])

        def look():
            camera = microwave_detection.SceneCamera(self, rammp_arm.FRAME, topics)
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
                checkpoint=ctx.checkpoint,
            )
            return camera, loc

        try:
            camera, loc = ui.motion(UI_LOOKING, look)
        except microwave_detection.NotLocated as error:
            log(f"back up: the microwave not located ({error}) -- the driver checks the distance")
            return None
        tf, odom = back_up.tf_fns(camera._tf)
        T_odom_arm, T_base_arm = tf("odom", rammp_arm.FRAME), tf("base_link", rammp_arm.FRAME)
        if T_odom_arm is None or T_base_arm is None:
            log("back up: no odom or base_link TF -- the driver checks the distance")
            return None
        try:
            tool = place_motion.Model(c["flange_to_tip"]).fk(manual_pick.ready_joints(c))[:3, 3]
        except place_motion.Refused as error:  # pick_ready refuses it with its reason
            log(f"back up: {error}")
            return None
        clearance = back_up.Clearance(loc["fit"], T_odom_arm, T_base_arm, tool, c["manual_pick_clear_m"])
        chair = odom() or clearance.chair_at_fit
        short = clearance.short(chair)
        log(
            f"back up: the opening {clearance.clear(chair) * 100:.0f} cm in front of the pick pose's tool (needs "
            f"{c['manual_pick_clear_m'] * 100:.0f}): {'clear' if short <= 0 else f'{short * 100:.0f} cm to back up'}"
        )
        if short <= 0:
            return False
        try:
            back_up.run(
                self,
                ctx,
                ui,
                tf,
                odom,
                clearance,
                c,
                microwave_detection.SAM3_IMAGE_TOPIC,
                c["manual_pick_back_up_timeout_s"],
                log,
            )
        except TimeoutError as error:
            ui.error(f"{error}. Nothing moved.")
            raise EngineError("refused", f"{error} -- nothing moved", recoverable=True) from None
        except Cancelled:
            if ui.user_stopped:
                ui.notice("Stopped. The arm did not move.", title=f"{TITLE}: stopped", style="warning")
            raise
        return True

    def _ui_step(self, ui, ctx, action_id):
        """`action_id` (execute) under ui's Stop panel; pick_ready offered again after a refusal before the arm
        started (pick_close's refusals, off the pose or its settings, would refuse the same again)."""

        def step(run_ctx):
            result = self.execute(action_id, {"execute": True}, run_ctx)
            run_ctx.checkpoint()  # a Stop as the step ended (self.arm checks only until then) is a cancel
            return result

        while True:
            ctx.checkpoint()
            run_ctx = _PhaseCtx(ctx)
            try:
                return ui.motion(
                    UI_MOVING[action_id],
                    lambda run_ctx=run_ctx: step(run_ctx),
                    stopped_note=lambda run_ctx=run_ctx: _hand_note(run_ctx.phase),
                )
            except EngineError as error:
                self.get_logger().error(f"{action_id}: {error}")
                if ui.user_stopped or ctx.cancelled():
                    raise  # Stop showed its own notice; an orchestrator cancel has taken the UI back
                retryable = error.recoverable and error.error_code in UI_RETRYABLE and action_id == "pick_ready"
                if retryable and not str(error).startswith("STOPPED"):
                    if ui.retry(ui_text.retry(str(error), "microwave"), UI_RETRY, title=f"{TITLE}: not done"):
                        continue
                    raise  # no UI session, no answer in time
                ui.error(ui_text.failure(str(error), "microwave", _hand_note(run_ctx.phase)))
                raise
            except Exception as error:  # Cancelled, an arm error, a bug
                self.get_logger().error(f"{action_id}: {error!r}")
                if not (ui.user_stopped or ctx.cancelled()):
                    ui.error(ui_text.unexpected(error, _hand_note(run_ctx.phase)))
                raise

    def _ask(self, ui, ctx, message, button, left):
        """`message` with `button` and Stop, until `button` is tapped. Stop cancels the action (RunUI raises); no UI,
        or no tap in PROMPT_TIMEOUT_S, fails it, saying what the arm was `left` like."""
        if not ui.send(message, [button, STOP]):
            raise EngineError("no_ui", f"{TITLE} needs the touchscreen. {left}", recoverable=True)
        start = time.monotonic()
        while time.monotonic() - start < PROMPT_TIMEOUT_S:
            ctx.progress("wait", 0.0, f"waiting for {button['label']} on the UI", pausable=False)
            if ui._wait({button["button_id"]}, BEAT_S) == button["button_id"]:
                return
        ui.error(f"No {button['label']} tap in {PROMPT_TIMEOUT_S / 60:.0f} minutes. {left}")
        raise EngineError(
            "no_answer", f"no {button['label']} within {PROMPT_TIMEOUT_S:.0f} s. {left}", recoverable=True
        )


def main():
    run(Capability)


if __name__ == "__main__":
    main()
