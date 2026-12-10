"""Offline tests of microwave_place's one-press UI action (place_in_microwave) on capability_ui.RunUI:
the node's own methods, loaded with `ast` (no ROS, no hardware), against a fake ctx that behaves as the engine's (one
held UI event, cancel sets a flag checkpoint() raises on, update_user_panel False without a UI)."""

import ast
import importlib.util
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "capabilities/microwave_place/microwave_place/microwave_place_node.py"
sys.path.insert(0, str(ROOT / "shared/capability_ui"))

from capability_ui import panels  # noqa: E402
from capability_ui.panels import RunUI  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "microwave_place_ui_text", ROOT / "capabilities/microwave_place/microwave_place/ui_text.py"
)
UI_TEXT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(UI_TEXT)


def unwrap(message):
    """A panel's message as one line (capability_ui.wrap breaks it into rich-text runs)."""
    return message.replace(f"</>\n<{panels.UI_TEXT_STYLE}>", " ")


GLOBALS = {
    "EXECUTE",
    "PLACE",
    "UI_ACTIONS",
    "UI_TITLE",
    "UI_MOVING",
    "UI_TEST_MOVING",
    "UI_DONE",
    "UI_TEST_DONE",
    "UI_RETRY",
    "UI_RETRYABLE",
}
FUNCTIONS = {"_hand_note", "_started", "_PhaseCtx"}
METHODS = {"_ui_goal", "_ui_run", "availability", "execute"}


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
        "cancel_own_run": lambda engine: engine.fake_ctx.cancel(),  # the engine's cancel: sets the run's flag
        "place_motion": SimpleNamespace(Refused=Refused),
        "ui_text": UI_TEXT,
        **extra,
    }
    exec(compile(module, str(NODE), "exec"), scope)
    return scope


class FakeCtx:
    """The engine's ctx as RunUI sees it. A panel with Done is tapped Done at once; one with a retry button gets the
    next of `answers` ("retry" or "stop")."""

    def __init__(self, session=True, answers=()):
        self.session = session
        self.answers = list(answers)
        self.sent = []
        self.phases = []
        self.feedback = []
        self._event = None
        self._lock = threading.Lock()
        self._cancelled = threading.Event()

    def update_user_panel(self, panel_json=None, objects=None, selected_instance_id=None):
        self.sent.append(panel_json)
        ids = [b["button_id"] for b in panel_json.get("buttons", [])]
        if "done" in ids:
            self.tap("done")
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
        self.feedback.append((phase, pct, message, pausable))


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(panels, "POLL_S", 0.002)


@pytest.fixture
def scope():
    return load()


def make(scope, ctx, **cfg):
    node = scope["Capability"]()
    node.mock = False
    node.cfg = {"allow_execute": True, **cfg}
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
    "place_in_microwave": ("place", {"execute": True}, "Tupperware placed in the microwave."),
}


@pytest.mark.parametrize("ui_id", list(RUNS))
def test_one_press_runs_the_action_executing_then_done(scope, ui_id):
    ctx = FakeCtx()
    node = make(scope, ctx)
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


def test_place_in_microwave_ui_test_routes_to_handler_without_motion(scope):
    ctx = FakeCtx()
    node = scope["Capability"]()
    node.mock = False
    node.cfg = {
        "allow_execute": False,
        "ui_test_mode": True,
    }
    node.get_logger = Mock(return_value=Mock())
    node.arm = Mock()
    node.base = Mock()
    node._execute_behavior = Mock()
    node.fake_ctx = ctx

    result = node.execute("place_in_microwave", {}, ctx)

    assert result == {
        "executed": False,
        "placed": False,
        "ui_test_only": True,
        "message": "UI test only: place handler reached; no robot motion commanded and no placement performed.",
    }
    assert ctx.feedback == [
        (
            "ui_test",
            100.0,
            "UI test only: place handler reached; no robot motion commanded and no placement performed.",
            False,
        )
    ]
    assert ctx.sent[0]["message"] == scope["UI_TEST_MOVING"]
    assert ctx.sent[-1]["message"] == scope["UI_TEST_DONE"]
    assert "Tupperware placed" not in ctx.sent[-1]["message"]
    node.arm.assert_not_called()
    node.base.assert_not_called()
    node._execute_behavior.assert_not_called()


@pytest.mark.parametrize(
    "ui_id, phase, holds",
    [
        ("place_in_microwave", "approach", "holding the container"),
        ("place_in_microwave", "tilt", "gripper is open"),
    ],
)
def test_stop_during_motion_cancels_and_says_what_the_hand_holds(scope, ui_id, phase, holds):
    ctx = FakeCtx()
    node = make(scope, ctx)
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
        ("place_in_microwave", EngineError("refused", "no side shift and heading passes the checks", True)),
    ],
)
def test_refusal_before_motion_offers_the_action_again(scope, ui_id, error):
    ctx = FakeCtx(answers=["retry"])
    node = make(scope, ctx)
    node.execute.side_effect = [error, {"executed": True}]
    assert node._ui_run(ui_id, ctx)["executed"]
    assert node.execute.call_count == 2
    retry = next(p for p in ctx.sent if any(b["button_id"] == "retry" for b in p["buttons"]))
    shown = unwrap(retry["message"])
    assert shown.startswith(UI_TEXT.reason(str(error), "microwave")[0])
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
        node._ui_run("place_in_microwave", ctx)
    assert node.execute.call_count == 1


@pytest.mark.parametrize(
    "ui_id, message, says",
    [
        (
            "place_in_microwave",
            "STOPPED in the oven, holding the container: the hand is 3.0 cm / 2.0 deg from the target -- not lowering",
            "The hand ended 3.0 cm / 2.0 degrees off its target, so it didn't lower the container.",
        ),
        (
            "place_in_microwave",
            "STOPPED, nothing moved: the arm is e-stopped (x)",
            "The emergency stop is pressed, so the arm can't move.",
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
        node._ui_run("place_in_microwave", ctx)
    assert node.execute.call_count == 1
    assert "emergency stop is pressed" in unwrap(ctx.sent[-1]["message"])
    assert "Release the emergency stop" in unwrap(ctx.sent[-1]["message"])
    assert ctx.sent[-1]["title"].endswith(": failed")


def test_orchestrator_cancel_takes_the_ui_back_without_notices(scope):
    ctx = FakeCtx(answers=["retry"])
    node = make(scope, ctx)

    def cancelled_mid_motion(action_id, params, run_ctx):
        ctx.cancel()  # the orchestrator's cancel, not our Stop
        raise EngineError("refused", "STOPPED: the approach did not complete (cancelled)", True)

    node.execute.side_effect = cancelled_mid_motion
    with pytest.raises(EngineError):
        node._ui_run("place_in_microwave", ctx)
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


def test_no_ui_session_returns_the_recoverable_error_without_waiting(scope):
    ctx = FakeCtx(session=False)
    ctx.poll_ui_event = Mock(return_value=None)
    node = make(scope, ctx)
    node.execute.side_effect = EngineError("refused", "no plan", True)
    with pytest.raises(EngineError) as error:
        node._ui_run("place_in_microwave", ctx)
    assert error.value.recoverable
    assert node.execute.call_count == 1


def test_mock_says_nothing_moved(scope):
    ctx = FakeCtx()
    node = make(scope, ctx)
    node.mock = True
    node.cfg["allow_execute"] = False  # a mock never moves: not refused
    node.execute.return_value = {"executed": False, "mock": True}
    node._ui_run("place_in_microwave", ctx)
    assert "No arm motion" in ctx.sent[-1]["message"]


# -- what the UI is offered ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tapped, offered",
    [
        ("food_container", set()),  # Grab Tupperware is microwave_grab's
        ("food container", set()),
        ("microwave", {"place_in_microwave"}),
        ("fridge", set()),
        ("table", set()),
        (None, {"place_in_microwave"}),  # class unknown: every UI action
    ],
)
def test_availability_offers_only_the_ui_actions_on_their_class(scope, tapped, offered):
    node = scope["Capability"]()
    objects = {} if tapped is None else {"obj": {"perception_class": tapped}}
    got = {a.action_id for a in node.availability("obj", {"objects": objects})}
    assert got == offered


def test_only_the_place_is_declared_and_only_the_microwave_activates_the_engine(scope):
    cap = scope["Capability"]
    ids = {a.action_id for a in cap.actions}
    assert ids == {"place", "place_in_microwave"}  # no take_out / retrieve: Grab Tupperware is microwave_grab's
    assert set(cap.perception_classes) == {"microwave"}
    labels = {a.action_id: a.label for a in cap.actions}
    assert labels["place_in_microwave"] == "Place Tupperware in Microwave"


# -- the node's motion boundary --------------------------------------------------------------------------------------


def test_a_refusal_from_the_running_arm_reads_stopped(scope):
    with pytest.raises(Refused, match="^STOPPED during the place: the line in is off"):
        with scope["_started"]("place"):
            raise Refused("the line in is off")
    with pytest.raises(Refused, match="^STOPPED in the oven$"):
        with scope["_started"]("place"):
            raise Refused("STOPPED in the oven")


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
