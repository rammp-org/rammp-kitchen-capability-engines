"""Offline tests of microwave_grab's one-press UI action (pick_from_microwave) on capability_ui.RunUI:
the node's own methods, loaded with `ast` (no ROS, no hardware), against a fake ctx that behaves as the engine's (one
held UI event, cancel sets a flag checkpoint() raises on, update_user_panel False without a UI)."""

import ast
import importlib.util
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "capabilities/microwave_grab/microwave_grab/microwave_grab_node.py"
sys.path.insert(0, str(ROOT / "shared/capability_ui"))

from capability_ui import panels  # noqa: E402
from capability_ui.panels import RunUI  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "microwave_grab_ui_text", ROOT / "capabilities/microwave_grab/microwave_grab/ui_text.py"
)
UI_TEXT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(UI_TEXT)


def unwrap(message):
    """A panel's message as one line (capability_ui.wrap breaks it into rich-text runs)."""
    return message.replace(f"</>\n<{panels.UI_TEXT_STYLE}>", " ")


GLOBALS = {
    "EXECUTE",
    "PLACE",
    "TAKE_OUT",
    "FRIDGE_TAKE",
    "SITES",
    "FRIDGE_DOOR_GAP",
    "MICROWAVE_CLASSES",
    "UI_ACTIONS",
    "UI_TITLE",
    "UI_MOVING",
    "UI_DONE",
    "UI_RETRY",
    "UI_RETRYABLE",
    "CLEAR",
    "UI_ASK_CLEAR",
    "GRAB_NOW",
    "UI_ASK_LINE_UP",
    "UI_OPEN_FRONT",
    "UI_LOOKING",
    "UI_UNSEEN",
    "STOW",
    "UI_ASK_STOW",
    "UI_STILL_IN",
    "UI_HOLDING_OUT",
    "UI_NOT_STOWED",
    "BEAT_S",
}
FUNCTIONS = {"_site_words", "_hand_note", "_started", "_PhaseCtx"}
METHODS = {
    "_clear_stopped_grasp",
    "_ui_run",
    "_live_dock",
    "availability",
    "_take_out",
    "_take_out_run",
    "_grasp_view",
    "_manual_pick_ui",
    "_ui_step",
    "_ask",
    "_stow_short",
    "_ui_goal",
}


class Cancelled(Exception):
    pass


def engine_class(name, methods=None, **scope):
    tree = ast.parse((ROOT / "capability_engine/capability_engine/engine.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    if methods is not None:
        cls.bases = []
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "engine.py", "exec"), scope)
    return scope[name]


EngineError = engine_class("EngineError")
Action = engine_class("Action", dataclass=dataclass, field=field)
# the engine's own availability(): an action whose perception_classes don't include the tapped class is left out
Base = engine_class(
    "CapabilityEngine",
    {"availability"},
    ActionAvailability=lambda action_id, available: SimpleNamespace(action_id=action_id, available=available),
)


class Refused(Exception):
    pass


def load(**extra):
    """The node's UI globals, helpers and Capability (its class attributes and METHODS) on the engine's
    availability()."""
    tree = ast.parse(NODE.read_text())
    body = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") in GLOBALS for t in n.targets):
            body.append(n)
        elif isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name in FUNCTIONS:
            body.append(n)
        elif isinstance(n, ast.ClassDef) and n.name == "Capability":
            n.bases = [ast.Name(id="Base", ctx=ast.Load())]
            n.body = [
                m
                for m in n.body
                if (isinstance(m, ast.FunctionDef) and m.name in METHODS)
                or (isinstance(m, ast.Assign) and getattr(m.targets[0], "id", "") in ("actions", "perception_classes"))
            ]
            body.append(n)
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    scope = {
        "Base": Base,
        "contextmanager": contextmanager,
        "Action": Action,
        "EngineError": EngineError,
        "RunUI": RunUI,
        "dock_guide": SimpleNamespace(CONFIRM="take_out", LOOKING="Looking for the open microwave"),
        "time": time,
        "cancel_own_run": lambda engine: engine.fake_ctx.cancel(),  # the engine's cancel: sets the run's flag
        "place_motion": SimpleNamespace(Refused=Refused),
        "ArmRefused": type("ArmRefused", (Exception,), {}),
        "ui_text": UI_TEXT,
        "Cancelled": Cancelled,
        "STOP": panels.STOP,
        "STOPPED_MESSAGE": panels.STOPPED_MESSAGE,
        "PROMPT_TIMEOUT_S": panels.PROMPT_TIMEOUT_S,
        **extra,
    }
    exec(compile(module, str(NODE), "exec"), scope)
    return scope


class FakeCtx:
    """The engine's ctx as RunUI sees it. A panel with Done is tapped Done at once; one with a retry button gets the
    next of `answers` ("retry" or "stop")."""

    def __init__(self, session=True, answers=(), taps=()):
        self.session = session
        self.answers = list(answers)
        self.taps = list(taps)  # a question's button tapped at once, in order (the manual pick's "clear", "grab")
        self.sent = []
        self.phases = []
        self.pcts = []
        self._event = None
        self._lock = threading.Lock()
        self._cancelled = threading.Event()

    def update_user_panel(self, panel_json=None, objects=None, selected_instance_id=None):
        self.sent.append(panel_json)
        ids = [b["button_id"] for b in panel_json.get("buttons", [])]
        if "done" in ids:
            self.tap("done")
        elif self.taps and self.taps[0] in ids and len(ids) > 1:  # a question, not the moving panel's Stop alone
            self.tap(self.taps.pop(0))
        elif "retry" in ids and self.answers:
            self.tap(self.answers.pop(0))
        return self.session

    def poll_ui_event(self):
        with self._lock:
            event, self._event = self._event, None
            return event

    def tap(self, button_id):
        with self._lock:
            self._event = {"type": "button", "button_id": button_id}

    def cancel(self):
        self._cancelled.set()

    def cancelled(self):
        return self._cancelled.is_set()

    def checkpoint(self):
        if self.cancelled():
            raise Cancelled()

    def progress(self, phase, pct, message="", pausable=True):
        self.phases.append(phase)
        self.pcts.append((phase, pct))


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(panels, "POLL_S", 0.002)


@pytest.fixture
def scope():
    return load()


def make(scope, ctx, **cfg):
    node = scope["Capability"]()
    node.mock = False
    node.cfg = {"allow_execute": True, "fridge_accept_unmodeled_door": False, **cfg}
    node.get_logger = Mock(return_value=Mock())
    node.execute = Mock(return_value={"executed": True})
    node.fake_ctx = ctx
    return node


def stop_during(phase):
    """An execute() that is moving in `phase` when the user presses Stop: the cancel stops the motion and the
    arm call raises Cancelled, as self.arm does."""

    def run(action_id, params, ctx):
        ctx.progress(phase, 0.0)
        ctx.tap("stop")
        assert ctx._cancelled.wait(2.0), "Stop did not cancel the run"
        raise Cancelled()

    return run


def titles(ctx):
    return [p["title"] for p in ctx.sent]


# -- every UI action ----------------------------------------------------------------------------------------------

RUNS = {
    "pick_from_microwave": ("take_out", {"execute": True}, "Holding the tupperware."),
}


@pytest.mark.parametrize("ui_id", list(RUNS))
def test_one_press_runs_the_action_executing_then_done(scope, ui_id):
    ctx = FakeCtx()
    node = make(scope, ctx, fridge_accept_unmodeled_door=True)
    assert node._ui_run(ui_id, ctx) == {"executed": True}
    action_id, params, done = RUNS[ui_id]
    (called_action, called_params, run_ctx), _ = node.execute.call_args
    assert (called_action, called_params) == (action_id, params)
    assert node.execute.call_count == 1
    moving, final = ctx.sent  # the progress panel once (never re-sent while open: no flashing), then Done
    assert moving["buttons"] == [{"button_id": "stop", "label": "Stop"}]
    assert moving["message"] == scope["UI_MOVING"][ui_id]
    assert final["message"] == done
    assert final["buttons"] == [{"button_id": "done", "label": "Done"}]


@pytest.mark.parametrize(
    "ui_id, phase, holds",
    [
        ("pick_from_microwave", "lift", "holding the tupperware where it stood"),
        ("pick_from_microwave", "reach", "nothing is held"),
        ("pick_from_microwave", "retract", "part way back from where it stood"),
    ],
)
def test_stop_during_motion_cancels_and_says_what_the_hand_holds(scope, ui_id, phase, holds):
    ctx = FakeCtx()
    node = make(scope, ctx, fridge_accept_unmodeled_door=True)
    node.execute.side_effect = stop_during(phase)
    with pytest.raises(Cancelled):
        node._ui_run(ui_id, ctx)
    assert ctx.cancelled()
    assert node.execute.call_count == 1  # never restarted
    last = ctx.sent[-1]
    assert last["title"].endswith(": stopped")
    assert last["message"].startswith(panels.STOPPED_MESSAGE)
    assert holds in last["message"]
    assert last["buttons"] == [{"button_id": "done", "label": "Done"}]
    assert not any("failed" in t for t in titles(ctx))


@pytest.mark.parametrize(
    "ui_id, error",
    [
        ("pick_from_microwave", EngineError("home_failed", "take-out home failed: PLANNING_FAILED", True)),
        ("pick_from_microwave", EngineError("refused", "no container found in 60 s", True)),
        ("pick_from_microwave", EngineError("refused", "Move the chair back, about 10 cm", True)),
        ("pick_from_microwave", EngineError("refused", "take-out approach: cuRobo refused: no plan", True)),
    ],
)
def test_refusal_before_motion_offers_the_action_again(scope, ui_id, error):
    ctx = FakeCtx(answers=["retry"])
    node = make(scope, ctx, fridge_accept_unmodeled_door=True)
    node.execute.side_effect = [error, {"executed": True}]
    assert node._ui_run(ui_id, ctx)["executed"]
    assert node.execute.call_count == 2
    retry = next(p for p in ctx.sent if any(b["button_id"] == "retry" for b in p["buttons"]))
    shown = unwrap(retry["message"])
    assert shown.startswith(UI_TEXT.reason(str(error), "any" if ui_id == "pick_from_microwave" else "microwave")[0])
    assert "The arm is holding still." in shown and shown.endswith(f"Press {scope['UI_RETRY'][ui_id]} to try again.")
    assert "curobo" not in shown.lower() and "planning_failed" not in shown.lower()
    assert retry["buttons"] == [
        {"button_id": "retry", "label": scope["UI_RETRY"][ui_id]},
        {"button_id": "stop", "label": "Stop"},
    ]
    assert ctx.sent[-1]["message"] == RUNS[ui_id][2]


def test_stop_on_the_retry_question_ends_without_moving_again(scope):
    ctx = FakeCtx(answers=["stop"])
    node = make(scope, ctx)
    node.execute.side_effect = EngineError("refused", "no plan", True)
    with pytest.raises(Cancelled):
        node._ui_run("pick_from_microwave", ctx)
    assert node.execute.call_count == 1


@pytest.mark.parametrize(
    "ui_id, message, says",
    [
        (
            "pick_from_microwave",
            "STOPPED, nothing moved: the arm is e-stopped (x)",
            "The emergency stop is pressed, so the arm can't move.",
        ),
        (
            "pick_from_microwave",
            "STOPPED in the oven: the gripper only closed to 0.400 -- not lifting",
            "The gripper closed less than expected (0.400): it may not have the container, so it didn't lift.",
        ),
        (
            "pick_from_microwave",
            "STOPPED during the take-out: pre-grasp is 2.0 cm / 1.0 deg off target -- not inserting",
            "The arm couldn't line up in front of the container (2.0 cm / 1.0 degrees off).",
        ),
    ],
)
def test_stopped_failure_is_reported_never_retried(scope, ui_id, message, says):
    ctx = FakeCtx(answers=["retry"])
    node = make(scope, ctx)
    node.execute.side_effect = EngineError("refused", message, True)
    with pytest.raises(EngineError, match="STOPPED"):
        node._ui_run(ui_id, ctx)
    assert node.execute.call_count == 1
    assert not any(any(b["button_id"] == "retry" for b in p["buttons"]) for p in ctx.sent)
    last = ctx.sent[-1]
    assert last["title"].endswith(": failed")
    assert unwrap(last["message"]).startswith(says)
    assert "STOPPED" not in last["message"]
    assert last["buttons"] == [{"button_id": "done", "label": "Done"}]


def test_unrecoverable_or_unexpected_errors_are_reported_without_retry(scope):
    ctx = FakeCtx(answers=["retry"])
    node = make(scope, ctx)
    node.execute.side_effect = RuntimeError("the arm is e-stopped")
    with pytest.raises(RuntimeError):
        node._ui_run("pick_from_microwave", ctx)
    assert node.execute.call_count == 1
    assert "emergency stop is pressed" in unwrap(ctx.sent[-1]["message"])
    assert "Release the emergency stop" in unwrap(ctx.sent[-1]["message"])
    assert ctx.sent[-1]["title"].endswith(": failed")


def test_fridge_take_out_messages_name_the_fridge(scope):
    message = scope["_site_words"]("STOPPED in the oven, gripper open: 4.0 cm off the grasp", "fridge")
    assert message == "STOPPED in the fridge, gripper open: 4.0 cm off the grasp"
    assert scope["_site_words"]("STOPPED in the oven", "microwave") == "STOPPED in the oven"


def test_the_grab_names_no_place(scope):
    """The UI's one grab (site "any") runs wherever the tupperware is: its failure names neither oven nor fridge."""
    ctx = FakeCtx()
    node = make(scope, ctx)
    node.execute.side_effect = EngineError("refused", "STOPPED in the oven, gripper open: 4.0 cm off the grasp", True)
    with pytest.raises(EngineError):
        node._ui_run("pick_from_microwave", ctx)
    shown = unwrap(ctx.sent[-1]["message"])
    assert shown.startswith("The hand ended 4.0 cm from the grasp point, so the gripper didn't close.")
    for place in ("oven", "microwave", "fridge", " any"):
        assert place not in shown


def test_orchestrator_cancel_takes_the_ui_back_without_notices(scope):
    ctx = FakeCtx(answers=["retry"])
    node = make(scope, ctx)

    def cancelled_mid_motion(action_id, params, run_ctx):
        ctx.cancel()  # the orchestrator's cancel, not our Stop
        raise EngineError("refused", "STOPPED: the approach did not complete (cancelled)", True)

    node.execute.side_effect = cancelled_mid_motion
    with pytest.raises(EngineError):
        node._ui_run("pick_from_microwave", ctx)
    assert len(ctx.sent) == 1  # the progress panel only


@pytest.mark.parametrize("ui_id", list(RUNS))
def test_execution_disabled_is_refused_before_anything(scope, ui_id):
    ctx = FakeCtx()
    node = make(scope, ctx, allow_execute=False)
    with pytest.raises(EngineError) as error:
        node._ui_run(ui_id, ctx)
    assert error.value.error_code == "execution_disabled"
    node.execute.assert_not_called()
    (notice,) = ctx.sent
    assert notice["title"].endswith(": not started")
    assert "arm motion off" in unwrap(notice["message"]) and "allow_execute" not in notice["message"]


def test_grab_runs_the_normal_take_out_without_the_fridge_gate(scope):
    ctx = FakeCtx()
    node = make(scope, ctx)  # fridge_accept_unmodeled_door false: not the grab's concern (no site)
    node._ui_run("pick_from_microwave", ctx)
    (called_action, called_params, _), _ = node.execute.call_args
    assert (called_action, called_params) == ("take_out", {"execute": True})
    assert titles(ctx) == ["Pick From Microwave", "Pick From Microwave"]
    assert ctx.sent[0]["message"] == "Grabbing the tupperware: the arm is moving."


def test_no_ui_session_returns_the_recoverable_error_without_waiting(scope):
    ctx = FakeCtx(session=False)
    ctx.poll_ui_event = Mock(return_value=None)
    node = make(scope, ctx)
    node.execute.side_effect = EngineError("home_failed", "no plan", True)
    with pytest.raises(EngineError) as error:
        node._ui_run("pick_from_microwave", ctx)
    assert error.value.recoverable
    assert node.execute.call_count == 1


def test_mock_says_nothing_moved(scope):
    ctx = FakeCtx()
    node = make(scope, ctx)
    node.mock = True
    node.cfg["allow_execute"] = False  # a mock never moves: not refused
    node.execute.return_value = {"executed": False, "mock": True}
    node._ui_run("pick_from_microwave", ctx)
    assert "No arm motion" in ctx.sent[-1]["message"]


# -- what the UI is offered ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tapped, offered",
    [
        ("microwave", {"pick_from_microwave", "manual_pick_from_microwave"}),
        ("food_container", set()),  # the grab is offered on the microwave, not on the tupperware
        ("food container", set()),
        ("fridge", set()),  # no fridge grab on the UI
        ("table", set()),
        (None, {"pick_from_microwave", "manual_pick_from_microwave"}),  # class unknown: every UI action
    ],
)
def test_availability_offers_only_the_ui_actions_on_their_class(scope, tapped, offered):
    node = scope["Capability"]()
    objects = {} if tapped is None else {"obj": {"perception_class": tapped}}
    got = {a.action_id for a in node.availability("obj", {"objects": objects})}
    assert got == offered


def test_direct_actions_stay_declared_and_the_microwave_activates_the_engine(scope):
    cap = scope["Capability"]
    ids = {a.action_id for a in cap.actions}
    assert ids == {
        "place",
        "compare_alignment",
        "diagnose_grasp",
        "finish_grasp",
        "move_to_grasp",
        "release_and_back_out",
        "take_out",
        "pick_ready",
        "pick_close",
        "pick_stow",
        "pick_from_microwave",
        "manual_pick_from_microwave",
    }
    assert set(scope["UI_ACTIONS"]) == {"pick_from_microwave", "manual_pick_from_microwave"}
    assert set(cap.perception_classes) == {"microwave"}
    labels = {a.action_id: a.label for a in cap.actions}
    assert labels["pick_from_microwave"] == "Pick From Microwave"
    assert labels["manual_pick_from_microwave"] == "Manual Pick From Microwave"
    assert "Place Tupperware in Microwave" not in labels.values()
    assert scope["UI_RETRY"]["pick_from_microwave"] == "Try Again"


# -- the node's motion boundary and the fridge settings ------------------------------------------------------------


def test_a_refusal_from_the_running_arm_reads_stopped(scope):
    with pytest.raises(Refused, match="^STOPPED during the take-out: pre-grasp is off"):
        with scope["_started"]("take-out"):
            raise Refused("pre-grasp is off")
    with pytest.raises(Refused, match="^STOPPED in the oven$"):
        with scope["_started"]("place"):
            raise Refused("STOPPED in the oven")


@pytest.fixture
def take(monkeypatch):
    stub = SimpleNamespace(prepare_home=Mock())
    camera = Mock()
    scope = load(take_out=stub, rim_detection=camera)
    node = scope["Capability"]()
    node.cfg = {
        "take_home_joints": [0.0] * 7,
        "take_approach_speed_scale": 0.3,
        "grasp_up": 0.035,
        "reach_in": 0.30,
        "fridge_take_home_joints": [1.0] * 7,
        "fridge_grasp_up": 0.05,
        "fridge_reach_in": 0.25,
        "fridge_accept_unmodeled_door": False,
    }
    node.arm = Mock()
    return node, stub, camera, scope


def test_fridge_take_out_refuses_to_move_before_anything_while_the_door_is_not_modelled(take):
    node, stub, camera, _ = take
    with pytest.raises(Refused, match="before anything moved"):
        node._take_out(Mock(), True, Mock(), Mock(), "fridge")
    node.arm.set_obstacles.assert_not_called()
    stub.prepare_home.assert_not_called()
    camera.WristCamera.assert_not_called()


def test_fridge_take_out_uses_the_fridge_settings(take):
    node, stub, _, scope = take
    node.cfg["fridge_accept_unmodeled_door"] = True
    stub.prepare_home.side_effect = Refused("take-out home failed: the microwave pose")
    with pytest.raises(EngineError) as error:
        node._take_out(Mock(), True, Mock(), Mock(), "fridge")
    assert error.value.error_code == "home_failed"
    assert "fridge pose" in str(error.value)
    node.arm.set_obstacles.assert_not_called()
    assert stub.prepare_home.call_args.args[1] == [1.0] * 7


def test_fridge_dry_run_is_not_gated(take):
    node, stub, _, _ = take
    stub.prepare_home.side_effect = Refused("dry run: off home")
    with pytest.raises(EngineError):
        node._take_out(Mock(), False, Mock(), Mock(), "fridge")
    assert stub.prepare_home.call_args.args[1] == [1.0] * 7
    assert stub.prepare_home.call_args.args[2] is False
    node.arm.set_obstacles.assert_not_called()


def test_microwave_take_out_keeps_its_own_settings(take):
    node, stub, _, _ = take
    stub.prepare_home.side_effect = Refused("off home")
    with pytest.raises(EngineError):
        node._take_out(Mock(), True, Mock(), Mock())
    node.arm.set_obstacles.assert_not_called()
    assert stub.prepare_home.call_args.args[1] == [0.0] * 7


def test_phase_ctx_remembers_the_phase_and_passes_everything_on(scope):
    ctx = FakeCtx()
    run_ctx = scope["_PhaseCtx"](ctx)
    run_ctx.progress("close", 0.0)
    assert run_ctx.phase == "close" and ctx.phases == ["close"]
    assert run_ctx.cancelled() is False


@pytest.fixture(autouse=True)
def _no_ui_wrap(monkeypatch):
    """Messages are compared whole here; capability_ui's own tests cover the UI's line wrapping."""
    from capability_ui import panels as ui_panels

    monkeypatch.setattr(ui_panels, "WRAP_CHARS", 10**6)


def test_the_ui_grab_names_no_place(scope):
    """Pick From Microwave is one action wherever the tupperware is: a stop or failure note says where the hand is
    relative to the tupperware, never "in the microwave"."""
    for phase in ("reach", "close", "lift", "retract"):
        note = scope["_hand_note"]("take_out", phase, "any")
        assert "microwave" not in note and "oven" not in note and "tupperware" in note
    assert scope["_site_words"]("STOPPED in the oven: the gripper only closed to 0.400", "any") == (
        "STOPPED at the tupperware: the gripper only closed to 0.400"
    )
    assert "fridge" in scope["_hand_note"]("take_out", "lift", "fridge")  # direct goals keep their place


def test_dock_confirmation_reaches_the_line_up_and_stop_reaches_run_ui(scope):
    ctx = FakeCtx()
    wrapped = scope["_PhaseCtx"](ctx)
    ctx.tap("take_out")
    assert wrapped.poll_ui_event() is None
    assert wrapped.dock_press is not None
    ctx.tap("stop")
    assert wrapped.poll_ui_event()["button_id"] == "stop"


# -- Manual Pick From Microwave: the driver lines the open hand up ----------------------------------------------------

PICK = "manual_pick_from_microwave"


def make_pick(scope, ctx, checked=False):
    """The node for the manual pick, its back-up check (_pick_back_up: the scene camera, odom) answering `checked`."""
    node = make(scope, ctx)
    node._pick_back_up = Mock(return_value=checked)
    node._wrist_feed = Mock(return_value=nullcontext())  # the wrist camera on the overlay (ramms_ui_tools)
    return node


def test_the_manual_pick_asks_reaches_waits_for_grab_then_closes(scope):
    ctx = FakeCtx(taps=["clear", "grab", "stow"])
    node = make_pick(scope, ctx)
    assert node._ui_run(PICK, ctx)["executed"]
    assert [c.args[:2] for c in node.execute.call_args_list] == [
        ("pick_ready", {"execute": True}),
        ("pick_close", {"execute": True}),
        ("pick_stow", {"execute": True}),
    ]
    messages = [unwrap(p["message"]) for p in ctx.sent]
    assert messages[0] == scope["UI_ASK_CLEAR"]
    assert scope["UI_MOVING"]["pick_ready"] in messages
    asked = messages.index(scope["UI_ASK_LINE_UP"])
    assert ctx.sent[asked]["buttons"] == [scope["GRAB_NOW"], panels.STOP]
    assert scope["UI_ASK_STOW"] in messages
    assert messages[-1] == scope["UI_DONE"][PICK]


def test_stop_at_path_is_clear_moves_nothing(scope):
    ctx = FakeCtx(taps=["stop"])
    node = make_pick(scope, ctx)
    with pytest.raises(Cancelled):
        node._ui_run(PICK, ctx)
    node.execute.assert_not_called()


def test_stop_while_lining_up_says_the_hand_is_out_open(scope):
    ctx = FakeCtx(taps=["clear", "stop"])
    node = make_pick(scope, ctx)
    with pytest.raises(Cancelled):
        node._ui_run(PICK, ctx)
    assert [c.args[0] for c in node.execute.call_args_list] == ["pick_ready"]  # never closed
    last = ctx.sent[-1]
    assert last["title"].endswith(": stopped")
    assert scope["UI_OPEN_FRONT"] in unwrap(last["message"])


def test_a_refused_close_is_shown_not_offered_again(scope):
    ctx = FakeCtx(taps=["clear", "grab"], answers=["retry"])
    node = make_pick(scope, ctx)
    node.execute.side_effect = [
        {"executed": True},
        EngineError("refused", "the arm is 9 deg from the microwave pick pose (at most 4)", True),
    ]
    with pytest.raises(EngineError):
        node._ui_run(PICK, ctx)
    assert node.execute.call_count == 2
    assert not any(b["button_id"] == "retry" for p in ctx.sent for b in p.get("buttons", []))


def test_a_refused_reach_is_offered_again(scope):
    ctx = FakeCtx(taps=["clear", "grab", "stow"], answers=["retry"])
    node = make_pick(scope, ctx)
    node.execute.side_effect = [
        EngineError("refused", "cuRobo refused: no plan", True),
        {"executed": True},
        {"executed": True},
        {"executed": True, "stowed": True},
    ]
    assert node._ui_run(PICK, ctx)["executed"]
    assert [c.args[0] for c in node.execute.call_args_list] == ["pick_ready", "pick_ready", "pick_close", "pick_stow"]


def test_after_backing_up_reach_out_is_the_go_ahead(scope):
    ctx = FakeCtx(taps=["grab", "stow"])
    node = make_pick(scope, ctx, checked=True)
    assert node._ui_run(PICK, ctx)["executed"]
    assert not any(unwrap(p["message"]).endswith(scope["UI_ASK_CLEAR"]) for p in ctx.sent)  # not asked again
    assert [c.args[0] for c in node.execute.call_args_list] == ["pick_ready", "pick_close", "pick_stow"]


def test_unseen_the_driver_is_told_to_check_the_distance(scope):
    ctx = FakeCtx(taps=["clear", "grab", "stow"])
    node = make_pick(scope, ctx, checked=None)
    node._ui_run(PICK, ctx)
    assert unwrap(ctx.sent[0]["message"]) == f"{scope['UI_UNSEEN']} {scope['UI_ASK_CLEAR']}"


def test_the_wrist_feed_is_up_while_lining_up(scope):
    ctx = FakeCtx(taps=["clear", "grab", "stow"])
    node = make_pick(scope, ctx)
    node._ui_run(PICK, ctx)
    node._wrist_feed.assert_called_once()


def test_stow_waits_until_the_hand_is_out_of_the_microwave(scope):
    ctx = FakeCtx(taps=["clear", "grab", "stow", "stow"])
    node = make_pick(scope, ctx)
    node._stow_short = Mock(side_effect=[0.05, -0.01])  # 5 cm still to back out, then clear (odom)
    node._ui_run(PICK, ctx)
    messages = [unwrap(p["message"]) for p in ctx.sent]
    assert scope["UI_STILL_IN"].format(cm=5) in messages
    assert [c.args[0] for c in node.execute.call_args_list] == ["pick_ready", "pick_close", "pick_stow"]


def test_a_stow_with_no_way_found_says_where_it_holds(scope):
    ctx = FakeCtx(taps=["clear", "grab", "stow"])
    node = make_pick(scope, ctx)
    node.execute.side_effect = [{"executed": True}, {"executed": True}, {"executed": True, "stowed": False}]
    assert node._ui_run(PICK, ctx)["stowed"] is False
    assert unwrap(ctx.sent[-1]["message"]) == scope["UI_NOT_STOWED"]


def test_stop_before_stow_says_the_hand_holds_it_out_front(scope):
    ctx = FakeCtx(taps=["clear", "grab", "stop"])
    node = make_pick(scope, ctx)
    with pytest.raises(Cancelled):
        node._ui_run(PICK, ctx)
    assert [c.args[0] for c in node.execute.call_args_list] == ["pick_ready", "pick_close"]
    assert scope["UI_HOLDING_OUT"] in unwrap(ctx.sent[-1]["message"])


def test_a_stopped_stow_says_the_hand_holds_it(scope):
    note = scope["_hand_note"]
    assert note("pick_stow", "") == "The hand is holding the tupperware."  # stopped before its "return" phase
    assert note("pick_stow", "return") == "The hand is holding the tupperware, on its way to stow it."
    assert note("pick_close", "") == "Nothing has been grasped."


def test_the_stow_wait_does_not_go_backwards(scope):
    ctx = FakeCtx(taps=["clear", "grab", "stow"])
    node = make_pick(scope, ctx)
    node._ui_run(PICK, ctx)
    assert ("wait", 0.8) in ctx.pcts


def test_the_stow_needs_the_held_tupperware_clear(scope):
    node = make_pick(scope, FakeCtx())
    node.cfg["manual_pick_stow_clear_m"] = 0.30
    node._pick_clear = (SimpleNamespace(clear=lambda chair: 0.20), lambda: "pose")
    assert node._stow_short() == pytest.approx(0.10)  # 10 cm more: the empty hand's 12 cm would have passed
    node._pick_clear = (SimpleNamespace(clear=lambda chair: 0.20), lambda: None)
    assert node._stow_short() is None  # no odom: the driver judges


def test_the_goal_drops_the_pick_clearance(scope):
    node = make_pick(scope, FakeCtx())
    node._ui_run = Mock(side_effect=lambda ui_id, ctx: setattr(node, "_pick_clear", ("clearance", "odom")) or {})
    node._ui_goal(PICK, FakeCtx())
    assert node._pick_clear is None
