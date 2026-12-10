"""Base class every kitchen capability builds on.

A capability subclasses `CapabilityEngine`, declares its actions, and writes
`execute()`. This class implements the rest of the RAMMP orchestrator's engine
contract (rammp_orchestrator_interfaces) once, for every capability:

- serves /<id>/activate, /<id>/execute_action, /<id>/control, /<id>/hibernate
- registers with /rammp_orchestrator/register_engine, retrying until the
  orchestrator appears, and never exiting because it is absent
- publishes /<id>/status (JSON in std_msgs/String) at 1 Hz and on every change
- accepts cancel from Control.CANCEL and from an action cancel alike, and keeps a
  Control.CANCEL that overtakes its goal for that goal alone (CANCEL_AHEAD_S)
- holds the per-execution control token the orchestrator embeds directly in
  each execute_action goal's own token field, and passes it on to self.arm so
  its commands carry the same token as the arm driver's own grant for that
  execution
- gives each action ROS entities that live only while it runs (self.arm's, self.base's, and
  the capability's own through create_action_subscription() and friends)
- on SIGTERM or SIGINT, cancels the running action, lets it end, then exits
- lets execute() talk to the UI bridge directly (rammp_ui_bridge_interfaces),
  bypassing the orchestrator, via ctx.update_user_panel()/ctx.poll_ui_event()
  (a live, engine-owned panel -- progress bar, buttons, tappable objects --
  independent of ctx.progress()'s orchestrator-only feedback),
  ctx.publish_overlay_image() (this capability's own camera view), and
  ctx.set_overlay_visible() (show/hide that camera view in UE), all using
  the same per-execution token as self.arm, never acquiring one of its own

The same node runs standalone with `-p use_orchestrator:=false`: it skips
registration, and the orchestrator calls on `ctx` become logged no-ops. Drive
it with `ros2 action send_goal /<id>/execute_action ...` (see `make action`).
"""

import json
import os
import signal
import threading
import time
from dataclasses import dataclass, field

import rammp_arm
import rclpy
from rammp_orchestrator_interfaces.action import ExecuteAction
from rammp_orchestrator_interfaces.msg import (
    ActionAvailability,
    ActionSpec,
    CapabilityManifest,
    Progress,
    Result,
)
from rammp_orchestrator_interfaces.srv import (
    Activate,
    Control,
    Hibernate,
    RegisterEngine,
    RequestIntent,
    UpdateObjectState,
    WriteWorldState,
)
from rammp_ui_bridge_interfaces.action import RequestUserInput
from rammp_ui_bridge_interfaces.msg import EngineOverlayImage
from rammp_ui_bridge_interfaces.srv import SetEngineOverlayVisible, UpdateUserInputPanel
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor

try:
    from rclpy._rclpy_pybind11 import InvalidHandle
except ImportError:  # unit tests without rclpy C extension
    InvalidHandle = ()  # type: ignore[assignment]
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from capability_engine import sim
from capability_engine.action_scope import ENDED_MESSAGE, ActionScope, ScopeClosed
from capability_engine.arm import ArmInterface, wait_until
from capability_engine.arm_params import PARAMS
from capability_engine.base import BaseInterface

ORCHESTRATOR = "/rammp_orchestrator"
ARM_PARAMS_FIXED_MESSAGE = "arm.* parameters are read at startup; restart to change"
REGISTER_RETRY_S = 5.0
# Re-send register_engine on this cadence even while self._registered is True. service_is_ready()
# alone cannot tell a fast-restarted orchestrator apart from the one last registered with: on a
# quick restart, CycloneDDS's matched-endpoint count for the client can go 1 -> 2 (old + new) -> 1
# (new) without ever touching 0, so service_is_ready() stays True the whole time and the early-out
# in _try_register() would otherwise no-op forever. The orchestrator's _on_registered already
# treats a duplicate registration as an accepted no-op, so this heartbeat is safe to repeat.
REGISTER_HEARTBEAT_S = 30.0
# ui_bridge_node accepts a RequestUserInput goal before its execute callback registers it as
# active, and refuses an update in that gap ("no active RequestUserInput goal"): the update
# flushed right after the accept lands there. A refusal while the goal's result hasn't come is
# retried this often, this many times, before the goal is taken as gone.
UI_UPDATE_RETRY_S = 0.1
UI_UPDATE_RETRIES = 10
CALL_TIMEOUT_S = 10.0
INTENT_TIMEOUT_S = 120.0
STOP_MARGIN_S = 1.0  # on a stop, past self.arm's and self.base's worst settle: the action's code
START_WAIT_S = 1.0  # an accepted goal not handed to execute within this was lost by rclpy
SPIN_STEP_S = 0.1  # run() spins in steps this long, to notice a stop between them
# A Control.CANCEL can overtake its goal: the orchestrator forwards a cancel to the engine from
# the moment it starts an execution (select_action), then pushes that execution's token to the
# UI bridge and the drivers (up to 0.5 s for each one not there), activates the engine again,
# and only then sends the goal. A CANCEL that comes with no goal running, while one is due
# (activated, and no goal ended nor hibernate since: _on_control), is kept for the next goal if
# that goal comes within this long; it ends cancelled and execute() is never called. 3 s: what
# box opening kept such a cancel for from 2026-11-12 (its rig: the action ran to its end after
# the user's cancel), moved here in the review of PR #87 (2026-12-03, REVIEW_RULES C4) and kept
# from cancelling a later goal: a CANCEL that comes after a goal has ended and before the next
# activate is that goal's, late, and is not kept; a hibernate drops one kept; and only the next
# goal takes it.
CANCEL_AHEAD_S = 3.0


def _later(delay_s: float, fn) -> None:
    timer = threading.Timer(delay_s, fn)
    timer.daemon = True
    timer.start()


@dataclass
class Action:
    """One action this capability offers. `params_schema` is JSON Schema."""

    action_id: str
    label: str
    params_schema: dict = field(default_factory=dict)
    sticky_followup: bool = False
    perception_classes: list[str] = field(default_factory=list)


def stop_wait_s() -> float:
    """On SIGTERM/SIGINT, how long the cancelled action may take to end: self.arm's and
    self.base's worst settle (ArmInterface.worst_settle_s(), 7.8 s by default, and
    BaseInterface.worst_settle_s(), 0.1 s) plus STOP_MARGIN_S. docker stop's grace (10 s) must
    cover it."""
    return ArmInterface.worst_settle_s() + BaseInterface.worst_settle_s() + STOP_MARGIN_S


class Cancelled(Exception):
    """Raised by `ctx.checkpoint()` once the action has been cancelled."""


class EngineError(Exception):
    """Raise from `execute()` to fail the action with an error code."""

    def __init__(
        self, error_code: str, message: str = "", recoverable: bool = False, *, payload=None
    ):
        super().__init__(message or error_code)
        self.error_code = error_code
        self.recoverable = recoverable
        self.payload = payload


class _Run:
    """One accepted goal, from its acceptance until its result is reported: its cancel and pause,
    and (once it executes) the scope its per-action ROS entities live in."""

    def __init__(self, action_id: str, request):
        self.action_id = action_id
        self.request = request  # the goal request, the same object rclpy gives its goal handle
        self.accepted_at = time.monotonic()
        self.goal = None  # its goal handle, once rclpy has sent the acceptance (_on_accepted)
        self.cancelled = threading.Event()
        self.paused = threading.Event()
        self.scope = None
        # UI-bridge panel state for this run only (see Context.update_user_panel/
        # poll_ui_event below): the currently-open RequestUserInput goal handle (or
        # None if none is open, e.g. before the first update_user_panel() call, or
        # after the last one ended on a button press), and the most recent
        # not-yet-read button-press/object-tap event. Entirely independent of
        # ctx.progress()'s ExecuteAction feedback.
        self.ui_lock = threading.Lock()
        self.ui_goal_handle = None
        self.ui_pending_event: dict | None = None
        # The run's full desired panel state so far, merged across every
        # update_user_panel() call (only the keys actually supplied at least
        # once are present). Used -- not just the latest call's own partial
        # payload -- whenever a *new* RequestUserInput goal is opened (first
        # open, or a reopen after a refusal/forced-abort), so a replacement
        # goal always carries forward previously-set panel/objects/selection
        # content instead of silently dropping it.
        self.ui_desired_state: dict = {}
        # True from the moment a RequestUserInput goal's send is dispatched
        # until its acceptance/rejection is known (_ui_on_goal_response). A
        # second update_user_panel() call arriving in that window must not
        # send a second goal (the bridge only allows one open goal per token
        # and would reject it, silently losing that call's content) -- it
        # merges into ui_desired_state above instead, and is pushed once the
        # in-flight goal is accepted.
        self.ui_opening = False
        # Set by _ui_close() once execute() has ended. A RequestUserInput goal
        # accepted after that point (e.g. its send was in flight when the run
        # ended) must be cancelled immediately on arrival instead of being
        # left dangling against a token this engine no longer holds.
        self.ui_closed = False


class Context:
    """What `execute()` uses to report progress, honour pause/cancel, and talk
    to the orchestrator."""

    def __init__(self, engine: "CapabilityEngine", goal_handle, run: _Run):
        self._engine = engine
        self._goal = goal_handle
        self._run = run

    def progress(self, phase: str, pct: float, message: str = "", pausable: bool = True):
        feedback = ExecuteAction.Feedback()
        feedback.progress = Progress(
            phase=phase, pct=float(pct), message=message, pausable=pausable
        )
        self._goal.publish_feedback(feedback)

    def update_user_panel(
        self,
        panel_json: dict | None = None,
        objects: list[dict] | None = None,
        selected_instance_id: str | None = None,
    ) -> bool:
        """Push panel content directly to the UI bridge (rammp_ui_bridge_interfaces'
        RequestUserInput/UpdateUserInputPanel), fully independent of `progress()`
        above (which only reports to the orchestrator and is never shown to the
        user) -- call either, both, or neither, as this capability needs. Each
        argument left as None is omitted from the update, i.e. "leave unchanged";
        pass one to replace just that aspect (`panel_json` entirely, `objects`
        entirely, or just the highlight). At least one of `panel_json`/`objects`
        must be given the first time this is called in a run, to have something
        for the bridge to open a goal with.

        Non-blocking: opens a RequestUserInput goal (lazily, on first call, or
        again if the previous one just ended -- any button press ends it, see
        poll_ui_event() below) or refreshes the open one via
        UpdateUserInputPanel, then returns immediately without waiting for the
        user to do anything, or for the bridge's service/action server to be
        ready or respond -- readiness is checked immediately (never waited
        for) and the request/response itself is tracked through callbacks, not
        a blocking wait in this thread. Use poll_ui_event() to read back
        button presses and object taps as they happen.

        Returns False (no-op, logged) if this run holds no session token (e.g.
        standalone with no orchestrator) or the bridge's client/server isn't
        immediately ready. A True return means the request was dispatched, not
        that the bridge has necessarily accepted it yet -- a refusal is
        resolved transparently in the background (see _ui_update_panel)."""
        return self._engine._ui_update_panel(
            self, panel_json=panel_json, objects=objects, selected_instance_id=selected_instance_id
        )

    def poll_ui_event(self) -> dict | None:
        """Non-blocking: returns (and consumes) the most recent event the bridge
        has reported since the last call -- {"type": "button", "button_id": ...}
        or {"type": "object_tapped", "instance_id": ...}, or, for a tap on a
        camera image away from every object, {"type": "image_tapped",
        "stream_id": ..., "tap_point": [x, y], "image_size": [w, h]} (pixels
        of that stream's frame) -- or None if nothing
        new. A button event means the panel's goal has ended; the next
        update_user_panel() call transparently opens a fresh one."""
        return self._engine._ui_poll_event(self)

    def publish_overlay_image(self, image) -> bool:
        """Publish one frame of this capability's own camera (e.g. a wrist cam)
        to the UI bridge's shared overlay topic, stamped with this run's session
        token -- `image` is a sensor_msgs/Image. Returns False (no-op, logged)
        if this run holds no session token."""
        return self._engine._ui_publish_overlay(image)

    def set_overlay_visible(self, visible: bool) -> bool:
        """Show/hide this capability's overlay camera feed in UE, via
        SetEngineOverlayVisible -- a UE-side Remote Control toggle (`Open
        Camera Feed`/`Close Camera Feed`), not a gate on
        publish_overlay_image() above: keep publishing frames regardless, so
        the feed is already live the moment you show it again.

        Non-blocking: dispatches the call and returns immediately, not
        waiting for the bridge to respond; a refusal (e.g. a stale token) is
        only logged, not retried, since there's no run state to reconcile
        here. Returns False (no-op, logged) if this run holds no session
        token, or the bridge's service isn't immediately ready."""
        return self._engine._ui_set_overlay_visible(visible)

    def checkpoint(self):
        """Call between steps: blocks while paused, raises Cancelled if cancelled."""
        while self._run.paused.is_set() and not self.cancelled():
            self._run.cancelled.wait(0.1)
        if self.cancelled():
            raise Cancelled()

    def cancelled(self) -> bool:
        """Whether the action has been cancelled. Never blocks, even while paused: self.arm
        polls it while a motion runs."""
        return self._run.cancelled.is_set() or self._goal.is_cancel_requested

    def paused(self) -> bool:
        """Whether the action is currently paused. Never blocks, unlike checkpoint():
        a capability that must keep doing something while paused (e.g. still polling
        poll_ui_event() for a Stop tap) should check this instead of calling
        checkpoint(), which blocks for the whole pause."""
        return self._run.paused.is_set()

    def request_intent(self, intent_type: str, params: dict | None = None) -> Result:
        """Ask the orchestrator to delegate an intent (e.g. MOVE_BASE) and wait (Cancelled
        once the action is cancelled)."""
        request = RequestIntent.Request(
            requesting_engine_id=self._engine.get_name(),
            intent_type=intent_type,
            params_json=json.dumps(params or {}),
        )
        response = self._engine._call("request_intent", request, self, INTENT_TIMEOUT_S)
        if response is None:
            return Result(status=Result.STATUS_FAILED, error_code="orchestrator_unavailable")
        return response.result

    def write_world_state(self, **updates) -> bool:
        """Merge into the orchestrator's world state. Its schema is fixed
        (gripper, doors, objects, arm, base_pose); unknown keys are rejected."""
        request = WriteWorldState.Request(updates_json=json.dumps(updates))
        return self._engine._write("write_world_state", request, self)

    def update_object(self, instance_id: str, **fields) -> bool:
        request = UpdateObjectState.Request(instance_id=instance_id, fields_json=json.dumps(fields))
        return self._engine._write("update_object_state", request, self)


class CapabilityEngine(Node):
    """Subclass, set the class attributes, and implement `execute()`."""

    display_name: str = ""
    perception_classes: list[str] = []
    required_resources: list[str] = []
    state_reads: list[str] = []
    state_writes: list[str] = []
    intents_handled: list[str] = []
    actions: list[Action] = []
    _action_subscription_default_callbacks = True

    def __init__(self, engine_id: str, **node_kwargs):
        # The orchestrator addresses an engine as /<engine_id>/..., so the
        # node name is the engine id. `node_kwargs` go to rclpy's Node.
        super().__init__(engine_id, **node_kwargs)
        self.declare_parameter("use_orchestrator", True)
        self.declare_parameter("mock", False)
        self.orchestrated = self.get_parameter("use_orchestrator").value
        self.mock = self.get_parameter("mock").value

        self._group = ReentrantCallbackGroup()
        self._declare_arm_params(engine_id)
        self.add_on_set_parameters_callback(self._on_set_parameters)
        self.arm = ArmInterface(self, self._group, mock=self.mock)
        self.base = BaseInterface(
            self, self._group, declared="base" in self.required_resources, mock=self.mock
        )
        # make_sim() loads the driver's model (in mock mode, arm.mock_urdf's)
        sim.set_model_provider(self.arm.robot_description)
        # The lifecycle: idle (no _current), running one goal from its acceptance until its
        # result is reported (_current), and stopping (_stopping set: no goal is accepted again).
        self._lifecycle = threading.Condition()
        self._current = None
        self._stopping = None  # time.monotonic() stop() was first called
        # A goal may be on its way: activated, and no goal has ended nor hibernate come since. The
        # orchestrator activates an engine right before every goal it sends (select_action, and an
        # intent's delegation), and hibernates it after every non-sticky action and every failure.
        self._goal_due = False
        self._cancel_ahead = None  # time.monotonic() of a CANCEL kept for it (CANCEL_AHEAD_S)
        self._registered = False
        self._registering = False
        self._register_sent = 0.0  # time.monotonic() the pending RegisterEngine call was sent
        self._register_confirmed = 0.0  # time.monotonic() of the last accepted registration
        self.instance_id = ""
        # The orchestrator's world state as it was at the last activate (Activate's snapshot):
        # `["objects"][self.instance_id]` is its record of the selected object, perception's
        # `last_pose` in `pose_frame_id` and `last_seen` among it. {} with no selection.
        self.world_state_snapshot = {}
        # Per-execution control token: the orchestrator embeds one shared
        # session token directly in this engine's execute_action goal (and
        # separately pushes the same token to the arm driver's own
        # ~/acquire_control), rather than this engine having to pull one
        # reactively -- read off the goal in _on_execute below.
        # bytes(16) (all-zero) means "nobody holds it".
        self._assigned_token: bytes = bytes(16)

        self.create_service(Activate, "~/activate", self._on_activate, callback_group=self._group)
        self.create_service(Control, "~/control", self._on_control, callback_group=self._group)
        self.create_service(
            Hibernate, "~/hibernate", self._on_hibernate, callback_group=self._group
        )
        ActionServer(
            self,
            ExecuteAction,
            "~/execute_action",
            execute_callback=self._on_execute,
            goal_callback=self._on_goal,
            handle_accepted_callback=self._on_accepted,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=self._group,
        )
        self._orchestrator_clients = {
            name: self.create_client(srv, f"{ORCHESTRATOR}/{name}", callback_group=self._group)
            for name, srv in (
                ("register_engine", RegisterEngine),
                ("request_intent", RequestIntent),
                ("write_world_state", WriteWorldState),
                ("update_object_state", UpdateObjectState),
            )
        }

        # Direct engine<->UI-bridge wiring (rammp-UI-bridge's
        # docs/ENGINE_UI_INTEGRATION_GUIDE.md section 2): bypasses the
        # orchestrator entirely, and reuses the per-execution token pushed to
        # self._assigned_token above instead of this engine acquiring its own
        # ui_control grant -- see Context.update_user_panel/poll_ui_event/
        # publish_overlay_image and the _ui_* helpers below.
        self.declare_parameter("ui_bridge_node_name", "ui_bridge_node")
        ui_ns = f"/{self.get_parameter('ui_bridge_node_name').value}"
        self._ui_request_client = ActionClient(
            self, RequestUserInput, f"{ui_ns}/request_user_input", callback_group=self._group
        )
        self._ui_update_client = self.create_client(
            UpdateUserInputPanel, f"{ui_ns}/request_user_input/update", callback_group=self._group
        )
        self._ui_set_overlay_visible_client = self.create_client(
            SetEngineOverlayVisible,
            f"{ui_ns}/engine_overlay/set_visible",
            callback_group=self._group,
        )
        # One shared topic, not per-engine -- see EngineOverlayImage.msg's own
        # doc comment; the bridge tells engines apart by the token on each frame.
        self._ui_overlay_pub = self.create_publisher(
            EngineOverlayImage, "/engine_overlay/image_raw", 10
        )

        self._status = self.create_publisher(String, "~/status", 10)
        self.create_timer(1.0, self._publish_status, callback_group=self._group)
        if self.orchestrated:
            self.create_timer(REGISTER_RETRY_S, self._try_register, callback_group=self._group)
            self._try_register()

        mode = "orchestrated" if self.orchestrated else "standalone"
        self.get_logger().info(f"{engine_id} up ({mode}{', mock' if self.mock else ''})")

    # -- what a capability implements ---------------------------------------

    def availability(self, instance_id: str, world_state: dict) -> list[ActionAvailability]:
        """Which actions can run on this object now. Default: every action
        whose own `perception_classes` applies to this instance's class (or
        declares none, i.e. applies to every class), all reported
        available. Mirrors `MockEngine.activate()`'s reference semantics
        (`rammp-orchestrator`'s `mocks/mock_engine.py`): an action whose
        `perception_classes` doesn't include this instance's class is
        omitted entirely (not just marked unavailable), since it doesn't
        apply to this object at all, not merely blocked right now -- e.g. a
        fridge-only action on a selected microwave instance. The instance's
        class is looked up from `world_state["objects"][instance_id]
        ["perception_class"]`; unknown (not yet reported by Perception, or
        no such key) falls back to offering every action, same as
        `MockEngine`. Object-state-dependent gating (e.g. "open" unavailable
        once already open) is not implemented here -- override this method
        to add it, using `world_state` the same way."""
        instance = world_state.get("objects", {}).get(instance_id, {})
        instance_class = instance.get("perception_class")
        availability = []
        for a in self.actions:
            if (
                a.perception_classes
                and instance_class is not None
                and (instance_class not in a.perception_classes)
            ):
                continue
            availability.append(ActionAvailability(action_id=a.action_id, available=True))
        return availability

    def execute(self, action_id: str, params: dict, ctx: Context) -> dict:
        """Run one action. Return the result payload; raise EngineError to fail.
        Call ctx.checkpoint() between steps so pause and cancel work."""
        raise NotImplementedError

    def hibernate(self):
        """Drop any per-selection state. Default: nothing to drop."""

    # -- ROS entities for the running action only ---------------------------

    def create_action_subscription(self, msg_type, topic, callback, qos_profile):
        """Node.create_subscription, for the running action only: destroyed, safely, when it
        ends (an idle subscription still costs CPU for every message). Call it inside execute()."""
        return self._action_scope().create_subscription(msg_type, topic, callback, qos_profile)

    def create_action_publisher(self, msg_type, topic, qos_profile):
        """Node.create_publisher, for the running action only, as create_action_subscription()."""
        return self._action_scope().create_publisher(msg_type, topic, qos_profile)

    def create_action_tf_buffer(self):
        """A tf2_ros.Buffer kept current for the running action only. Use it instead of a
        TransformListener, whose unregister() is not safe while the executor spins."""
        return self._action_scope().create_tf_buffer()

    def _action_scope(self) -> ActionScope:
        with self._lifecycle:
            run = self._current
        if run is None or run.scope is None:
            raise ScopeClosed(ENDED_MESSAGE)
        return run.scope

    # -- orchestrator plumbing ----------------------------------------------

    def _declare_arm_params(self, engine_id):
        """Declare every arm.<name> parameter and write its value to the constant it sets. Those
        are module constants, so the values are process-wide: the last engine made sets them."""
        for prm in PARAMS:
            # The design: under the engine, the sender id on goals is the capability's.
            default = engine_id if prm.target == (rammp_arm, "SENDER_ID") else prm.default
            value = self.declare_parameter(
                f"arm.{prm.name}", default, ParameterDescriptor(description=prm.description)
            ).value
            setattr(*prm.target, list(value) if isinstance(prm.default, list) else value)

    def _on_set_parameters(self, params):
        """Refuse arm.* changes after startup: their values were written once, in __init__."""
        if any(prm.name.startswith("arm.") for prm in params):
            return SetParametersResult(successful=False, reason=ARM_PARAMS_FIXED_MESSAGE)
        return SetParametersResult(successful=True)

    def _manifest(self) -> CapabilityManifest:
        return CapabilityManifest(
            engine_id=self.get_name(),
            display_name=self.display_name or self.get_name(),
            perception_classes=list(self.perception_classes),
            actions=[
                ActionSpec(
                    action_id=a.action_id,
                    label=a.label,
                    params_schema_json=json.dumps(a.params_schema),
                    sticky_followup=a.sticky_followup,
                    perception_classes=list(a.perception_classes),
                )
                for a in self.actions
            ],
            required_resources=list(self.required_resources),
            state_reads=list(self.state_reads),
            state_writes=list(self.state_writes),
            intents_handled=list(self.intents_handled),
        )

    def _try_register(self):
        client = self._orchestrator_clients["register_engine"]
        if not client.service_is_ready():
            # Gone: a restarted orchestrator has forgotten every registration, and a call it
            # never answered never will be. Register afresh once it is back.
            if self._registered or self._registering:
                self._registered = self._registering = False
                self._publish_status()
            self.get_logger().info(
                "waiting for the orchestrator to register "
                "(run with -p use_orchestrator:=false to run standalone)",
                throttle_duration_sec=10.0,
            )
            return
        if self._registering and time.monotonic() - self._register_sent > CALL_TIMEOUT_S:
            self._registering = False  # never answered: ask again
        if self._registering:
            return
        if self._registered:
            # A fast orchestrator restart can leave service_is_ready() True the whole time (the
            # old and new endpoints overlap in DDS discovery before the old one's liveliness
            # lease expires), so _registered can be stale with no observable transition to catch
            # it on. Re-send anyway, on a slower cadence than the normal retry: the orchestrator
            # treats a duplicate registration as an accepted no-op, so this self-heals instead of
            # silently no-op'ing forever.
            if time.monotonic() - self._register_confirmed < REGISTER_HEARTBEAT_S:
                return
        self._registering = True
        self._register_sent = time.monotonic()
        future = client.call_async(RegisterEngine.Request(manifest=self._manifest()))
        future.add_done_callback(self._on_registered)

    def _on_registered(self, future):
        self._registering = False
        response = future.result()
        # The orchestrator keeps registrations for its lifetime and rejects a
        # duplicate id, so after this node restarts it is still registered.
        if response.accepted or "already registered" in response.message:
            self._registered = True
            self._register_confirmed = time.monotonic()
            self.get_logger().info(f"registered with the orchestrator: {response.message}")
            self._publish_status()
        else:
            self.get_logger().warning(f"registration rejected, will retry: {response.message}")

    def _call(self, name: str, request, ctx: Context, timeout: float = CALL_TIMEOUT_S):
        """Blocking call to an orchestrator service, from inside execute(): None when it is
        unavailable or does not answer, Cancelled once the action is cancelled."""
        if not self.orchestrated:
            self.get_logger().warning(f"standalone: skipping orchestrator call '{name}'")
            return None
        client = self._orchestrator_clients[name]
        if not wait_until(client.service_is_ready, timeout, ctx):
            self.get_logger().error(f"orchestrator service '{name}' unavailable")
            return None
        future = client.call_async(request)
        if not wait_until(future.done, timeout, ctx):
            self.get_logger().error(f"orchestrator service '{name}' timed out")
            return None
        return future.result()

    def _write(self, name: str, request, ctx: Context) -> bool:
        response = self._call(name, request, ctx)
        if response is not None and not response.success:
            self.get_logger().warning(f"orchestrator rejected {name}: {response.message}")
        return bool(response and response.success)

    # -- UI-bridge plumbing (Context.update_user_panel/poll_ui_event/publish_overlay_image) --
    #
    # Everything here is genuinely non-blocking, matching ctx.update_user_panel()'s
    # docstring: readiness is checked immediately (never waited for), and every
    # send's outcome (accept/refusal, result) is handled by a done-callback
    # rather than a blocking wait in the caller's (execute()'s) thread.

    def _ui_update_panel(
        self,
        ctx: Context,
        *,
        panel_json: dict | None,
        objects: list[dict] | None,
        selected_instance_id: str | None,
    ) -> bool:
        run = ctx._run
        token = self._assigned_token
        if token == bytes(16):
            self.get_logger().warning("standalone/no session token: skipping update_user_panel")
            return False
        request_payload: dict = {}
        if panel_json is not None:
            request_payload["panel_json"] = json.dumps(panel_json)
        if objects is not None:
            request_payload["objects"] = objects
        if selected_instance_id is not None:
            request_payload["selected_instance_id"] = selected_instance_id

        with run.ui_lock:
            if run.ui_closed:
                return False
            # Merge into the run's full desired state regardless of which
            # branch below actually fires -- a later reopen (after a refusal,
            # or because a goal-open was already in flight) must still carry
            # forward this call's content even though it isn't sent right now.
            if panel_json is not None:
                run.ui_desired_state["panel_json"] = request_payload["panel_json"]
            if objects is not None:
                run.ui_desired_state["objects"] = objects
            if selected_instance_id is not None:
                run.ui_desired_state["selected_instance_id"] = selected_instance_id
            has_content = "panel_json" in run.ui_desired_state or "objects" in run.ui_desired_state
            goal_handle = run.ui_goal_handle
            opening = run.ui_opening
            # Claim the open ourselves, still under the lock, if we're about
            # to start one -- so a second call racing in right behind this
            # one (before _ui_open_goal() itself runs) sees ui_opening
            # already set and coalesces instead of also opening a goal.
            will_open = goal_handle is None and not opening and has_content
            if will_open:
                run.ui_opening = True

        if goal_handle is not None:
            if not self._ui_update_client.service_is_ready():
                self.get_logger().warning(
                    "ui_bridge_node's ~/request_user_input/update unavailable"
                )
                return False
            future = self._ui_update_client.call_async(
                UpdateUserInputPanel.Request(
                    token=list(token), request_json=json.dumps(request_payload)
                )
            )
            future.add_done_callback(
                lambda f: self._ui_on_update_response(run, token, goal_handle, f)
            )
            return True

        if opening:
            # A goal-open is already in flight for this run (sent by an
            # earlier call, not yet accepted/rejected): don't send a second
            # one -- the bridge only allows one open goal per token and would
            # reject it, silently losing this call's content. It's already
            # merged into ui_desired_state above and will reach the bridge
            # once the in-flight open is accepted (see _ui_on_goal_response).
            return has_content

        if not has_content:
            self.get_logger().warning(
                "update_user_panel: need panel_json or objects to open a new goal"
            )
            return False
        return self._ui_open_goal(run, token)

    def _ui_on_update_response(
        self, run: "_Run", token: bytes, goal_handle, future, tries: int = 0
    ) -> None:
        """Done-callback for the UpdateUserInputPanel call `_ui_update_panel`
        fires without waiting for (and for its resends, `tries` so far). A
        refusal goes to _ui_after_refusal."""
        try:
            response = future.result()
        except Exception as error:
            self.get_logger().warning(
                f"ui_bridge_node's ~/request_user_input/update failed: {error!r}"
            )
            return
        if response.accepted:
            return
        self._ui_after_refusal(run, token, goal_handle, tries, response.message)

    def _ui_after_refusal(
        self, run: "_Run", token: bytes, goal_handle, tries: int, message: str
    ) -> None:
        """An update against `goal_handle` was refused. While that goal's result hasn't come (it is
        still run.ui_goal_handle) the goal is live and the bridge hasn't registered it yet
        (UI_UPDATE_RETRY_S): resend the run's merged state later, keeping the goal -- a new goal
        would be rejected while it is active. Its result came (the handle cleared, nothing opening):
        the goal ended, so open a new one. After UI_UPDATE_RETRIES refusals the goal is taken as
        gone and a new one opened."""
        with run.ui_lock:
            if run.ui_closed:
                return
            if run.ui_goal_handle is goal_handle:
                if tries < UI_UPDATE_RETRIES:
                    _later(
                        UI_UPDATE_RETRY_S,
                        lambda: self._ui_resend(run, token, goal_handle, tries + 1),
                    )
                    return
                run.ui_goal_handle = None
            elif run.ui_goal_handle is not None or run.ui_opening:
                # A newer goal replaced this one, or one is opening: it carries the merged state.
                return
        self.get_logger().info(f"update_user_panel update refused, reopening: {message}")
        self._ui_open_goal(run, token)

    def _ui_resend(self, run: "_Run", token: bytes, goal_handle, tries: int) -> None:
        """The run's merged panel state, sent again as an update against `goal_handle` -- unless
        that goal's result came meanwhile (_ui_after_refusal then opens a new goal)."""
        with run.ui_lock:
            if run.ui_closed:
                return
            live = run.ui_goal_handle is goal_handle
            payload = dict(run.ui_desired_state)
        if not live:
            self._ui_after_refusal(run, token, goal_handle, tries, "the goal ended")
            return
        if not self._ui_update_client.service_is_ready():
            return
        future = self._ui_update_client.call_async(
            UpdateUserInputPanel.Request(token=list(token), request_json=json.dumps(payload))
        )
        future.add_done_callback(
            lambda f: self._ui_on_update_response(run, token, goal_handle, f, tries)
        )

    def _ui_open_goal(self, run: "_Run", token: bytes) -> bool:
        if not self._ui_request_client.server_is_ready():
            with run.ui_lock:
                run.ui_opening = False
            self.get_logger().warning("ui_bridge_node's ~/request_user_input server unavailable")
            return False
        with run.ui_lock:
            if run.ui_closed:
                run.ui_opening = False
                return False
            # The run's full merged desired state, not just whichever call
            # triggered this (re)open -- so a replacement goal always carries
            # forward previously-set panel/objects/selection content.
            request_payload = dict(run.ui_desired_state)
            run.ui_opening = True
        goal = RequestUserInput.Goal(
            engine_id=self.get_name(), token=list(token), request_json=json.dumps(request_payload)
        )
        send_future = self._ui_request_client.send_goal_async(
            goal, feedback_callback=lambda feedback_msg: self._ui_on_feedback(run, feedback_msg)
        )
        # Always tracked via this callback, not a blocking wait on
        # send_future -- so a goal accepted after a slow send is never
        # abandoned/untracked, however long it actually takes.
        send_future.add_done_callback(lambda f: self._ui_on_goal_response(run, f))
        return True

    def _ui_on_goal_response(self, run: "_Run", send_future) -> None:
        try:
            goal_handle = send_future.result()
        except Exception as error:
            with run.ui_lock:
                run.ui_opening = False
            self.get_logger().warning(f"RequestUserInput goal send failed: {error!r}")
            return
        if goal_handle is None or not goal_handle.accepted:
            with run.ui_lock:
                run.ui_opening = False
            self.get_logger().warning("RequestUserInput goal rejected")
            return
        with run.ui_lock:
            run.ui_opening = False
            if run.ui_closed:
                # The run ended (_ui_close() already ran) while this goal's
                # acceptance was still in flight -- don't leave it dangling
                # against a token this engine no longer holds.
                already_closed = True
            else:
                run.ui_goal_handle = goal_handle
                already_closed = False
        if already_closed:
            goal_handle.cancel_goal_async()
            return
        goal_handle.get_result_async().add_done_callback(
            lambda result_future: self._ui_on_result(run, goal_handle, result_future)
        )
        # Updates can arrive while acceptance is in flight. Flush the merged state.
        with run.ui_lock:
            payload = dict(run.ui_desired_state)
        if self._ui_update_client.service_is_ready():
            future = self._ui_update_client.call_async(
                UpdateUserInputPanel.Request(
                    token=list(self._assigned_token), request_json=json.dumps(payload)
                )
            )
            future.add_done_callback(
                lambda f: self._ui_on_update_response(run, self._assigned_token, goal_handle, f)
            )

    def _ui_on_feedback(self, run: "_Run", feedback_msg) -> None:
        try:
            payload = json.loads(feedback_msg.feedback.feedback_json)
        except (json.JSONDecodeError, AttributeError):
            return
        if payload.get("event_type") == "object_tapped":
            with run.ui_lock:
                run.ui_pending_event = {
                    "type": "object_tapped",
                    "instance_id": payload.get("instance_id", ""),
                }
        elif payload.get("event_type") == "image_tapped":
            with run.ui_lock:
                run.ui_pending_event = {
                    "type": "image_tapped",
                    "stream_id": payload.get("stream_id", ""),
                    "tap_point": payload.get("tap_point"),
                    "image_size": payload.get("image_size"),
                }

    def _ui_on_result(self, run: "_Run", goal_handle, result_future) -> None:
        """A RequestUserInput goal always ends on a button press, an engine
        cancel, or a bridge-forced abort (see the .action file's own doc
        comment) -- there's no "button that keeps the goal open" concept.
        Record the outcome, and clear ui_goal_handle only if it is still this
        goal's handle: update_user_panel() may already have opened a newer
        goal (e.g. after this one was refused) by the time this result
        arrives, and must not have that replacement's handle wiped out from
        under it."""
        try:
            payload = json.loads(result_future.result().result.result_json)
        except Exception as error:
            payload = {"status": "aborted", "reason": repr(error)}
        with run.ui_lock:
            if run.ui_goal_handle is goal_handle:
                run.ui_goal_handle = None
            if payload.get("status") == "button":
                run.ui_pending_event = {"type": "button", "button_id": payload.get("button_id", "")}
            elif payload.get("status") == "aborted":
                self.get_logger().warning(
                    f"RequestUserInput goal aborted: {payload.get('reason', '')}"
                )

    def _ui_poll_event(self, ctx: Context) -> dict | None:
        run = ctx._run
        with run.ui_lock:
            event = run.ui_pending_event
            run.ui_pending_event = None
            return event

    def _ui_publish_overlay(self, image) -> bool:
        token = self._assigned_token
        if token == bytes(16):
            self.get_logger().warning("standalone/no session token: skipping publish_overlay_image")
            return False
        self._ui_overlay_pub.publish(EngineOverlayImage(image=image, token=list(token)))
        return True

    def _ui_set_overlay_visible(self, visible: bool) -> bool:
        token = self._assigned_token
        if token == bytes(16):
            self.get_logger().warning("standalone/no session token: skipping set_overlay_visible")
            return False
        if not self._ui_set_overlay_visible_client.service_is_ready():
            self.get_logger().warning("ui_bridge_node's ~/engine_overlay/set_visible unavailable")
            return False
        self.get_logger().info(
            f"set_overlay_visible({visible}): dispatching to ui_bridge_node "
            f"(token {token.hex()[:8]}...)"
        )
        future = self._ui_set_overlay_visible_client.call_async(
            SetEngineOverlayVisible.Request(token=list(token), visible=visible)
        )
        future.add_done_callback(lambda f: self._ui_on_set_overlay_visible_response(f, visible))
        return True

    def _ui_on_set_overlay_visible_response(self, future, visible: bool) -> None:
        """Done-callback for the fire-and-forget call `_ui_set_overlay_visible`
        dispatches -- logs the outcome either way (accepted or refused),
        nothing to retry or reconcile (unlike _ui_on_update_response,
        there's no run state tied to this one-shot call)."""
        try:
            response = future.result()
        except Exception as error:
            self.get_logger().warning(f"set_overlay_visible({visible}) call failed: {error!r}")
            return
        if response.accepted:
            self.get_logger().info(f"set_overlay_visible({visible}) accepted by ui_bridge_node")
        else:
            self.get_logger().warning(f"set_overlay_visible({visible}) refused: {response.message}")

    def _ui_close(self, run: "_Run") -> None:
        """Called once execute() ends: cancels any still-open panel goal rather
        than leaving it dangling against a token this engine no longer holds.
        Also marks the run closed, so a goal whose acceptance is still in
        flight (see _ui_on_goal_response) is cancelled immediately on arrival
        instead of being left dangling too."""
        with run.ui_lock:
            goal_handle = run.ui_goal_handle
            run.ui_goal_handle = None
            run.ui_pending_event = None
            run.ui_closed = True
        if goal_handle is not None:
            goal_handle.cancel_goal_async()

    # -- servers ---------------------------------------------------------------

    def _on_activate(self, request, response):
        self.instance_id = request.instance_id
        self.world_state_snapshot = {}
        with self._lifecycle:
            self._goal_due = True
        try:
            world = json.loads(request.world_state_snapshot_json or "{}")
            self.world_state_snapshot = world
            response.availability = self.availability(request.instance_id, world)
        except Exception as error:  # bad input or a bug in availability() must not kill the node
            self.get_logger().error(f"activate {request.instance_id!r} raised: {error!r}")
        return response

    def _on_hibernate(self, request, response):
        self.instance_id = ""
        self.world_state_snapshot = {}
        with self._lifecycle:  # no goal of the selection is coming: drop a cancel kept for one
            self._goal_due = False
            self._cancel_ahead = None
        try:
            self.hibernate()
            response.success = True
        except Exception as error:  # a bug in hibernate() must not kill the node
            self.get_logger().error(f"hibernate raised: {error!r}")
        return response

    def _on_control(self, request, response):
        if request.command not in (
            Control.Request.PAUSE,
            Control.Request.RESUME,
            Control.Request.CANCEL,
        ):
            response.message = f"unknown command {request.command}"
            return response
        with self._lifecycle:
            run = self._current  # pause and cancel belong to the goal running, if any
            # ... and, none running, a CANCEL to the goal due, if one is (CANCEL_AHEAD_S): decided
            # under the lock _on_goal makes a run under, so never kept past the goal it was for
            ahead = run is None and request.command == Control.Request.CANCEL and self._goal_due
            if ahead:
                self._cancel_ahead = time.monotonic()
        if run is not None:
            if request.command == Control.Request.PAUSE:
                run.paused.set()
            elif request.command == Control.Request.RESUME:
                run.paused.clear()
            else:
                run.cancelled.set()
        response.accepted = True
        if ahead:
            response.message = "ok (no action running: the one about to start is cancelled)"
            self.get_logger().warning(
                "cancelled with no action running: the goal about to start (within "
                f"{CANCEL_AHEAD_S:g} s) ends cancelled without running"
            )
        else:
            response.message = "ok" if run is not None else "ok (no action running)"
        self._publish_status()
        return response

    def _on_goal(self, goal):
        if goal.action_id not in {a.action_id for a in self.actions}:
            return GoalResponse.REJECT
        # Accepted only when idle, and its run is made here: a Control.CANCEL from now on, even
        # before it executes, applies to this goal.
        with self._lifecycle:
            run = self._current
            if (
                run is not None
                and run.goal is None
                and time.monotonic() - run.accepted_at > START_WAIT_S
            ):
                # rclpy accepted it but failed before handing it on (e.g. its client went away
                # before the acceptance was sent): it will never execute or end.
                self.get_logger().warning(f"{run.action_id}: accepted but never started; dropped")
                run = self._current = None
            if run is not None or self._stopping is not None:
                return GoalResponse.REJECT
            self._current = run = _Run(goal.action_id, goal)
            # a CANCEL that came for this goal before it (_on_control): this goal's, no later one's
            ahead, self._cancel_ahead = self._cancel_ahead, None
            ahead = ahead is not None and time.monotonic() - ahead <= CANCEL_AHEAD_S
            if ahead:
                run.cancelled.set()
        if ahead:
            self.get_logger().warning(
                f"{goal.action_id}: its cancel came before it: it ends cancelled without running"
            )
        return GoalResponse.ACCEPT

    def _on_accepted(self, goal_handle):
        """rclpy has sent the acceptance: bind the run _on_goal made for this goal (by its
        request, never a newer goal's run), then execute."""
        with self._lifecycle:
            run = self._current
            if run is not None and run.goal is None and run.request is goal_handle.request:
                run.goal = goal_handle
        goal_handle.execute()

    def _on_execute(self, goal_handle):
        goal = goal_handle.request
        with self._lifecycle:
            run = self._current
        if run is None or run.goal is not goal_handle:  # its run was dropped as never started
            goal_handle.abort()
            return ExecuteAction.Result(
                result=Result(status=Result.STATUS_FAILED, error_code="not_started")
            )
        result = Result()
        try:
            run.scope = ActionScope(
                self, self._group, default_callbacks=self._action_subscription_default_callbacks
            )
            self._publish_status()
            ctx = Context(self, goal_handle, run)
            try:
                # Use the token the orchestrator embedded directly in this
                # goal (bytes(16)/all-zero means "nobody holds it", e.g.
                # running standalone with no orchestrator).
                if bytes(goal.token) != bytes(16):
                    self._assigned_token = bytes(goal.token)
                token = self._assigned_token if self._assigned_token != bytes(16) else None
                self.arm.begin_action(ctx, token=token)
                self.base.begin_action(ctx)
                if ctx.cancelled():  # its CANCEL came before it (_on_goal): nothing runs
                    raise Cancelled()
                params = json.loads(goal.params_json or "{}")
                payload = self.execute(goal.action_id, params, ctx)
                result.status = Result.STATUS_SUCCESS
                result.payload_json = json.dumps(payload or {})
            except Cancelled:
                result.status = Result.STATUS_CANCELLED
            except EngineError as error:
                result.status = Result.STATUS_FAILED
                result.error_code = error.error_code
                result.recoverable = error.recoverable
                if error.payload is not None:
                    try:
                        result.payload_json = json.dumps(error.payload)
                    except (TypeError, ValueError):  # unserializable: keep the handler alive
                        result.payload_json = "{}"
                self.get_logger().error(f"{goal.action_id} failed: {error}")
            except Exception as error:  # a bug in execute() must not kill the node
                result.status = Result.STATUS_FAILED
                result.error_code = "exception"
                self.get_logger().error(f"{goal.action_id} raised: {error!r}")
            finally:
                try:
                    try:
                        # The base first: the arm's settle can take seconds, the base's does not.
                        self.base.end_action()  # stops the base if this action drove it
                    finally:
                        try:
                            self.arm.end_action()  # settles its goals and stream, closes its scope
                        finally:
                            run.scope.close()  # destroys the capability's entities of this action
                except Exception as error:  # the run must still end and report its result
                    result.status = Result.STATUS_FAILED
                    result.error_code = "exception"
                    self.get_logger().error(f"{goal.action_id}: ending it raised: {error!r}")
                # Cancel any still-open UI-bridge panel goal (Context.update_user_panel)
                # rather than leaving it dangling against a token about to be released.
                self._ui_close(run)
                # Clear the pushed session token now that this execution is over: the
                # orchestrator reclaims/replaces its copy on the arm driver independently,
                # but this engine's own copy (self._assigned_token) has no other owner to
                # reset it, so do it here rather than leaving a stale-but-still-valid token
                # sitting around until the next execution's push overwrites it.
                self._assigned_token = bytes(16)

            # canceled() is only a legal transition after an action-level cancel
            # request; a Control.CANCEL is reported through result.status instead.
            if result.status == Result.STATUS_SUCCESS:
                goal_handle.succeed()
            elif result.status == Result.STATUS_CANCELLED and goal_handle.is_cancel_requested:
                goal_handle.canceled()
            else:
                goal_handle.abort()
            self._publish_status()
        finally:
            with self._lifecycle:  # idle again only once the result is reported: stop() waits
                self._current = None
                # a CANCEL from here to the next activate is this goal's, come late (the
                # orchestrator forwards one until it has this result): kept for no other goal
                self._goal_due = False
                self._lifecycle.notify_all()
            self._publish_status()
        return ExecuteAction.Result(result=result)

    def stop(self):
        """Begin stopping: no goal is accepted from now on, and the running one is cancelled."""
        with self._lifecycle:
            if self._stopping is None:
                self._stopping = time.monotonic()
            if self._current is not None:
                self._current.cancelled.set()

    def _stopped(self) -> bool:
        """Whether stop() was called and the running action has since ended (or stop_wait_s()
        has passed)."""
        with self._lifecycle:
            if self._stopping is None:
                return False
            return self._current is None or time.monotonic() - self._stopping > stop_wait_s()

    def _publish_status(self):
        with self._lifecycle:
            run = self._current
        if run is None:
            state = "idle"
        else:
            state = "paused" if run.paused.is_set() else "executing"
        status = {
            "state": state,
            "action": "" if run is None else run.action_id,
            "instance_id": self.instance_id,
            "mode": "orchestrated" if self.orchestrated else "standalone",
            "registered": self._registered,
            "mock": self.mock,
        }
        self._status.publish(String(data=json.dumps(status)))


def run(engine_class: type[CapabilityEngine], args=None):
    """Entry point for a capability: spin until SIGTERM or Ctrl-C."""
    # rclpy's own handlers would shut ROS down at once, under a running action.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = engine_class()
    executor = MultiThreadedExecutor()
    executor.add_node(node)

    # A container's PID 1 receives no default action for SIGTERM, so without
    # this handler `docker stop` — and every `sheppy woof` — would wait out the
    # full grace period and then SIGKILL. SIGINT is the image's STOPSIGNAL and
    # Ctrl-C. Either cancels the running action and stops accepting goals; the
    # executor spins on until the action has ended and reported its result (at
    # most stop_wait_s()), so self.arm sees the driver settle. ROS is shut down
    # here, in the spinning thread: rclpy.try_shutdown() from another thread
    # can land mid-spin and raise RCLError out of it.
    signal.signal(signal.SIGTERM, lambda *_: node.stop())
    signal.signal(signal.SIGINT, lambda *_: node.stop())

    try:
        while rclpy.ok() and not node._stopped():
            try:
                executor.spin_once(timeout_sec=SPIN_STEP_S)
            except InvalidHandle as exc:
                # ROS 2 Humble rclpy race (qos_event.add_to_wait_set): an action thread
                # closing a transient subscription/ActionScope while MultiThreadedExecutor
                # builds its wait set raises InvalidHandle. Keep spinning rather than
                # killing the capability node mid-action.
                node.get_logger().warning(
                    f"executor.spin_once hit transient InvalidHandle ({exc}); continuing"
                )
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop()  # cancels a running execute(), which shutdown() waits for
        if node._current is not None:
            # It ignored the cancel for stop_wait_s(): shutdown() would wait for it forever.
            node.get_logger().error(
                f"{node._current.action_id} did not end within {stop_wait_s():g} s of the stop; "
                "exiting without it"
            )
            os._exit(1)
        executor.shutdown()
        rclpy.try_shutdown()
