"""Offline tests of microwave_place's one-press UI actions (retrieve, manual_place_in_microwave) on capability_ui.RunUI:
the node's own methods, loaded with `ast` (no ROS, no hardware), against a fake ctx that behaves as the engine's (one
held UI event, cancel sets a flag checkpoint() raises on, update_user_panel False without a UI)."""

import ast
import importlib.util
import sys
import threading
import time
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
    "TAKE_OUT",
    "FRIDGE_TAKE",
    "SITES",
    "FRIDGE_DOOR_GAP",
    "CONTAINER_CLASSES",
    "UI_ACTIONS",
    "UI_TITLE",
    "UI_MOVING",
    "UI_TEST_MOVING",
    "UI_DONE",
    "UI_DONE_RETRACTED",
    "UI_TEST_DONE",
    "UI_RETRY",
    "UI_RETRYABLE",
    "RETRY_WAIT_S",
    "CLEAR",
    "UI_ASK_CLEAR",
    "PLACE_NOW",
    "UI_ASK_DRIVE_IN",
    "UI_OUT_FRONT",
    "BEAT_S",
    "UI_FAILED_TITLE",
}
FUNCTIONS = {"_site_words", "_hand_note", "_started", "_PhaseCtx"}
METHODS = {"_ui_goal", "_ui_run", "_ui_step", "_ask", "availability", "_take_out", "execute"}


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
        "ArmRefused": type("ArmRefused", (Exception,), {}),
        "ArmError": type("ArmError", (Exception,), {}),
        "ui_text": UI_TEXT,
        "Cancelled": Cancelled,
        "PROMPT_TIMEOUT_S": panels.PROMPT_TIMEOUT_S,
        "STOP": panels.STOP,
        "STOPPED_MESSAGE": panels.STOPPED_MESSAGE,
        "time": time,
        **extra,
    }
    exec(compile(module, str(NODE), "exec"), scope)
    return scope


class FakeCtx:
    """The engine's ctx as RunUI sees it. A panel with Done is tapped Done at once; one with a retry button gets the
    next of `answers` ("retry" or "stop"); the manual place's questions (Path is clear, Place) the next of `asks`,
    tapped at once while there are none left ("stop", or None to leave it unanswered)."""

    def __init__(self, session=True, answers=(), asks=()):
        self.session = session
        self.answers = list(answers)
        self.asks = list(asks)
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
        elif "clear" in ids or "place" in ids:
            answer = self.asks.pop(0) if self.asks else ids[0]
            if answer is not None:
                self.tap(answer)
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
    node.cfg = {"allow_execute": True, "fridge_accept_unmodeled_door": False, **cfg}
    node.get_logger = Mock(return_value=Mock())
    node.execute = Mock(return_value={"executed": True})
    node.fake_ctx = ctx
    return node


def stop_during(phase, action=None):
    """An execute() that is moving in `phase` when the user presses Stop (in `action`, the others succeed): the
    cancel stops the motion and the arm call raises Cancelled, as self.arm does."""

    def run(action_id, params, ctx):
        if action is not None and action_id != action:
            return {"executed": True}
        ctx.progress(phase, 0.0)
        ctx.tap("stop")
        assert ctx._cancelled.wait(2.0), "Stop did not cancel the run"
        raise Cancelled()

    return run


def titles(ctx):
    return [p["title"] for p in ctx.sent]


# -- every UI action ----------------------------------------------------------------------------------------------

RUNS = {
    "retrieve": ("take_out", {"execute": True}, "Done. Check that the gripper is holding the container."),
    "manual_place_in_microwave": (
        "set_down",
        {"execute": True},
        "The container is down. The arm may still be inside the microwave, so drive straight back, slowly.",
    ),
}
# what an execute() call sequence looks like for each: the manual place readies the arm first
CALLS = {"retrieve": ["take_out"], "manual_place_in_microwave": ["get_ready", "set_down"]}
OK = {"executed": True}


def called(node):
    return [c.args[0] for c in node.execute.call_args_list]


def test_the_grab_runs_its_action_executing_then_done(scope):
    ctx = FakeCtx()
    node = make(scope, ctx, fridge_accept_unmodeled_door=True)
    assert node._ui_run("retrieve", ctx) == {"executed": True}
    (called_action, called_params, run_ctx), _ = node.execute.call_args
    assert (called_action, called_params) == ("take_out", {"execute": True})
    assert node.execute.call_count == 1
    moving, final = ctx.sent  # the progress panel once (never re-sent while open: no flashing), then Done
    assert moving["buttons"] == [{"button_id": "stop", "label": "Stop"}]
    assert moving["message"] == scope["UI_MOVING"]["retrieve"]
    assert final["message"] == "Done. Check that the gripper is holding the container."
    assert final["buttons"] == [{"button_id": "done", "label": "Done"}]


def test_the_manual_place_asks_readies_waits_for_place_then_sets_down(scope):
    ctx = FakeCtx()
    node = make(scope, ctx)
    assert node._ui_run("manual_place_in_microwave", ctx) == {"executed": True}
    assert [(c.args[0], c.args[1]) for c in node.execute.call_args_list] == [
        ("get_ready", {"execute": True}),
        ("set_down", {"execute": True}),
    ]
    clear, ready, drive_in, lower, final = ctx.sent
    assert unwrap(clear["message"]) == scope["UI_ASK_CLEAR"]
    assert clear["buttons"] == [{"button_id": "clear", "label": "Path is clear"}, panels.STOP]
    assert ready["message"] == scope["UI_MOVING"]["get_ready"] and ready["buttons"] == [panels.STOP]
    assert unwrap(drive_in["message"]) == scope["UI_ASK_DRIVE_IN"]
    assert drive_in["buttons"] == [{"button_id": "place", "label": "Place"}, panels.STOP]
    assert lower["message"] == scope["UI_MOVING"]["manual_place_in_microwave"] and lower["buttons"] == [panels.STOP]
    assert unwrap(final["message"]) == RUNS["manual_place_in_microwave"][2]
    assert final["buttons"] == [{"button_id": "done", "label": "Done"}]
    assert {t for t in titles(ctx)} == {"Place in microwave"}
    assert ctx.phases == ["wait", "wait"]  # each question reports before it waits


def test_stop_on_the_path_question_moves_nothing(scope):
    ctx = FakeCtx(asks=["stop"])
    node = make(scope, ctx)
    with pytest.raises(Cancelled):
        node._ui_run("manual_place_in_microwave", ctx)
    node.execute.assert_not_called()
    assert ctx.cancelled() and len(ctx.sent) == 1


def test_stop_while_driving_in_never_lowers_and_says_the_arm_is_out(scope):
    ctx = FakeCtx(asks=["clear", "stop"])
    node = make(scope, ctx)
    with pytest.raises(Cancelled):
        node._ui_run("manual_place_in_microwave", ctx)
    assert called(node) == ["get_ready"]
    last = ctx.sent[-1]
    assert last["title"] == "Place in microwave: stopped"
    assert unwrap(last["message"]) == f"{panels.STOPPED_MESSAGE} {scope['UI_OUT_FRONT']}"
    assert last["buttons"] == [{"button_id": "done", "label": "Done"}]


def test_an_unanswered_question_reports_progress_then_fails_saying_where_the_arm_is(scope):
    """The orchestrator cancels a run silent for 120 s: the wait for Place reports every BEAT_S, and ends."""
    assert scope["BEAT_S"] < 120.0
    scope["BEAT_S"], scope["PROMPT_TIMEOUT_S"] = 0.02, 0.07
    ctx = FakeCtx(asks=["clear", None])
    node = make(scope, ctx)
    with pytest.raises(EngineError) as error:
        node._ui_run("manual_place_in_microwave", ctx)
    assert error.value.error_code == "no_answer" and scope["UI_OUT_FRONT"] in str(error.value)
    assert called(node) == ["get_ready"]
    assert ctx.phases.count("wait") >= 3  # the path question once, then a beat each BEAT_S
    assert ctx.sent[-1]["title"] == "Place in microwave: failed"
    assert scope["UI_OUT_FRONT"] in unwrap(ctx.sent[-1]["message"])


def test_the_manual_place_without_a_touchscreen_moves_nothing(scope):
    ctx = FakeCtx(session=False)
    node = make(scope, ctx)
    with pytest.raises(EngineError) as error:
        node._ui_run("manual_place_in_microwave", ctx)
    assert error.value.error_code == "no_ui"
    node.execute.assert_not_called()


def test_manual_place_ui_test_routes_to_handler_without_motion(scope):
    ctx = FakeCtx()
    node = scope["Capability"]()
    node.mock = False
    node.cfg = {
        "allow_execute": False,
        "ui_test_mode": True,
        "fridge_accept_unmodeled_door": False,
    }
    node.get_logger = Mock(return_value=Mock())
    node.arm = Mock()
    node.base = Mock()
    node._execute_behavior = Mock()
    node.fake_ctx = ctx

    result = node.execute("manual_place_in_microwave", {}, ctx)

    assert result == {
        "executed": False,
        "placed": False,
        "ui_test_only": True,
        "message": "UI test only: place handler reached; no robot motion commanded and no placement performed.",
    }
    stub = (
        "ui_test",
        1.0,
        "UI test only: place handler reached; no robot motion commanded and no placement performed.",
    )
    assert [f[:3] for f in ctx.feedback if f[0] == "ui_test"] == [stub, stub]  # get_ready, then set_down
    assert [p["message"] for p in ctx.sent if p["buttons"] == [panels.STOP]] == [scope["UI_TEST_MOVING"]] * 2
    assert ctx.sent[-1]["message"] == scope["UI_TEST_DONE"]
    assert "container is down" not in ctx.sent[-1]["message"]
    node.arm.assert_not_called()
    node.base.assert_not_called()
    node._execute_behavior.assert_not_called()


def test_ui_test_mode_does_not_enable_tupperware_retrieval(scope):
    ctx = FakeCtx()
    node = make(scope, ctx, allow_execute=False, ui_test_mode=True)

    with pytest.raises(EngineError) as error:
        node._ui_run("retrieve", ctx)

    assert error.value.error_code == "ui_test_only"
    node.execute.assert_not_called()
    assert len(ctx.sent) == 1
    assert "test mode" in unwrap(ctx.sent[0]["message"])


@pytest.mark.parametrize(
    "ui_id, action, phase, holds",
    [
        ("retrieve", "take_out", "lift", "The gripper is holding the container."),
        ("retrieve", "take_out", "reach", "It isn't holding anything"),
        ("retrieve", "take_out", "retract", "part way back"),
        ("manual_place_in_microwave", "get_ready", "ready", "still holding the container"),
        ("manual_place_in_microwave", "set_down", "lower", "still holding the container"),
        ("manual_place_in_microwave", "set_down", "open", "gripper was opening in the microwave"),
        ("manual_place_in_microwave", "set_down", "back_out", "Drive straight back"),
        ("manual_place_in_microwave", "set_down", "retract", "empty arm stopped on its way home"),
    ],
)
def test_stop_during_motion_cancels_and_says_what_the_hand_holds(scope, ui_id, action, phase, holds):
    ctx = FakeCtx()
    node = make(scope, ctx, fridge_accept_unmodeled_door=True)
    node.execute.side_effect = stop_during(phase, action)
    with pytest.raises(Cancelled):
        node._ui_run(ui_id, ctx)
    assert ctx.cancelled()
    assert called(node)[-1] == action and len(called(node)) == CALLS[ui_id].index(action) + 1  # never restarted
    last = ctx.sent[-1]
    assert last["title"].endswith(": stopped")
    assert last["message"].startswith(panels.STOPPED_MESSAGE)
    assert holds in last["message"]
    assert last["buttons"] == [{"button_id": "done", "label": "Done"}]
    assert not any("failed" in t for t in titles(ctx))


@pytest.mark.parametrize(
    "ui_id, error",
    [
        ("retrieve", EngineError("home_failed", "take-out home failed: PLANNING_FAILED", True)),
        ("retrieve", EngineError("refused", "no container found in 60 s", True)),
        ("manual_place_in_microwave", EngineError("refused", "drive_in_joints must be seven joint angles", True)),
        ("retrieve", EngineError("refused", "take-out approach: cuRobo refused: no plan", True)),
    ],
)
def test_refusal_before_motion_offers_the_action_again(scope, ui_id, error):
    ctx = FakeCtx(answers=["retry"])
    node = make(scope, ctx, fridge_accept_unmodeled_door=True)
    node.execute.side_effect = [error, OK, OK]  # the manual place: get_ready refused, then both went fine
    assert node._ui_run(ui_id, ctx)["executed"]
    assert called(node) == [CALLS[ui_id][0], *CALLS[ui_id]]
    retry = next(p for p in ctx.sent if any(b["button_id"] == "retry" for b in p["buttons"]))
    shown = unwrap(retry["message"])
    assert shown.startswith(UI_TEXT.reason(str(error), "any" if ui_id == "retrieve" else "microwave")[0])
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
        node._ui_run("manual_place_in_microwave", ctx)
    assert node.execute.call_count == 1


@pytest.mark.parametrize(
    "ui_id, message, says",
    [
        (
            "manual_place_in_microwave",
            "STOPPED in the oven, holding the container: the hand is 3.0 cm / 2.0 deg from the target -- not lowering",
            "The hand ended 3.0 cm / 2.0 degrees off its target, so it didn't lower the container.",
        ),
        (
            "manual_place_in_microwave",
            "STOPPED, nothing moved: the arm is e-stopped (x)",
            "The emergency stop is pressed, so the arm can't move.",
        ),
        (
            "retrieve",
            "STOPPED in the oven: the gripper only closed to 0.400 -- not lifting",
            "The gripper closed less than expected (0.400): it may not have the container, so it didn't lift.",
        ),
        (
            "retrieve",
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
    assert last["title"] == scope["UI_FAILED_TITLE"][ui_id]
    assert unwrap(last["message"]).startswith(says)
    assert "STOPPED" not in last["message"]
    assert last["buttons"] == [panels.OK]


def test_unrecoverable_or_unexpected_errors_are_reported_without_retry(scope):
    ctx = FakeCtx(answers=["retry"])
    node = make(scope, ctx)
    node.execute.side_effect = RuntimeError("the arm is e-stopped")
    with pytest.raises(RuntimeError):
        node._ui_run("retrieve", ctx)
    assert node.execute.call_count == 1
    assert "emergency stop is pressed" in unwrap(ctx.sent[-1]["message"])
    assert "Release the emergency stop" in unwrap(ctx.sent[-1]["message"])
    assert ctx.sent[-1]["title"] == scope["UI_FAILED_TITLE"]["retrieve"]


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
        node._ui_run("retrieve", ctx)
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
        node._ui_run("manual_place_in_microwave", ctx)
    assert len(ctx.sent) == 2  # the path question, then the progress panel only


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
    assert "turned off on this robot" in unwrap(notice["message"]) and "allow_execute" not in notice["message"]


def test_grab_runs_the_normal_take_out_without_the_fridge_gate(scope):
    ctx = FakeCtx()
    node = make(scope, ctx)  # fridge_accept_unmodeled_door false: not the grab's concern (no site)
    node._ui_run("retrieve", ctx)
    (called_action, called_params, _), _ = node.execute.call_args
    assert (called_action, called_params) == ("take_out", {"execute": True})
    assert titles(ctx) == ["Grab container from microwave"] * 2
    assert ctx.sent[0]["message"] == "Grabbing the container. The arm is moving."


def test_no_ui_session_returns_the_recoverable_error_without_waiting(scope):
    ctx = FakeCtx(session=False)
    ctx.poll_ui_event = Mock(return_value=None)
    node = make(scope, ctx)
    node.execute.side_effect = EngineError("home_failed", "no plan", True)
    with pytest.raises(EngineError) as error:
        node._ui_run("retrieve", ctx)
    assert error.value.recoverable
    assert node.execute.call_count == 1


def test_mock_says_nothing_moved(scope):
    ctx = FakeCtx()
    node = make(scope, ctx)
    node.mock = True
    node.cfg["allow_execute"] = False  # a mock never moves: not refused
    node.execute.return_value = {"executed": False, "mock": True}
    node._ui_run("retrieve", ctx)
    assert "No arm motion" in ctx.sent[-1]["message"]


# -- what the UI is offered ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tapped, offered",
    [
        ("food_container", {"retrieve"}),
        ("food container", {"retrieve"}),  # the scene segmenter's class, with its space
        ("microwave", {"manual_place_in_microwave"}),
        ("fridge", set()),  # no fridge grab on the UI
        ("table", set()),
        (None, {"retrieve", "manual_place_in_microwave"}),  # class unknown: every UI action
    ],
)
def test_availability_offers_only_the_ui_actions_on_their_class(scope, tapped, offered):
    node = make(scope, None)
    objects = {} if tapped is None else {"obj": {"perception_class": tapped}}
    got = node.availability("obj", {"objects": objects})
    assert {a.action_id for a in got} == offered and all(a.available for a in got)


@pytest.mark.parametrize(
    "cfg, mock, runnable",
    [
        (dict(allow_execute=False), False, set()),
        (dict(allow_execute=False), True, {"manual_place_in_microwave"}),  # a mock never moves
        (dict(allow_execute=False, ui_test_mode=True), False, {"manual_place_in_microwave"}),
        (dict(allow_execute=True, ui_test_mode=True), False, {"manual_place_in_microwave"}),
    ],
)
def test_an_action_that_would_be_refused_is_not_offered_as_available(scope, cfg, mock, runnable):
    node = make(scope, None, **cfg)
    node.mock = mock
    got = node.availability("obj", {"objects": {"obj": {"perception_class": "microwave"}}})
    assert {a.action_id for a in got} == {"manual_place_in_microwave"}
    assert {a.action_id for a in got if a.available} == runnable
    assert all(a.reason for a in got if not a.available)


@pytest.mark.parametrize("params", [{"execute": "false"}, {"execute": 1}, {"execute": None}, ["execute"]])
def test_params_that_are_not_the_schemas_never_reach_the_arm(scope, params):
    node = make(scope, None)
    node._execute_behavior = Mock()
    with pytest.raises(EngineError) as error:
        scope["Capability"].execute(node, "set_down", params, FakeCtx())
    assert error.value.error_code == "bad_params" and not error.value.recoverable
    node._execute_behavior.assert_not_called()


def test_an_unanswered_retry_ends_before_the_orchestrators_silence_limit(scope):
    """The orchestrator cancels an action that reports no progress for 120 s: the wait starts with a report, and is
    shorter."""
    assert scope["RETRY_WAIT_S"] < 120.0 - panels.GOAL_OPEN_WAIT_S
    scope["RETRY_WAIT_S"] = 0.05
    ctx = FakeCtx()
    node = make(scope, ctx)
    node.execute.side_effect = EngineError("refused", "no plan", True)
    with pytest.raises(EngineError, match="no plan"):
        node._ui_run("manual_place_in_microwave", ctx)
    assert node.execute.call_count == 1 and ctx.phases == ["wait", "waiting"]


def test_an_e_stop_is_reported_as_one_without_retry(scope):
    ctx = FakeCtx()
    node = make(scope, ctx)

    def stopped(action_id, params, run_ctx):
        raise EngineError("arm_error", "e-stopped", False) from scope["ArmError"]("e-stopped")

    node.execute.side_effect = stopped
    with pytest.raises(EngineError):
        node._ui_run("manual_place_in_microwave", ctx)
    assert node.execute.call_count == 1
    assert ctx.sent[-1]["title"] == scope["UI_FAILED_TITLE"]["manual_place_in_microwave"]


@pytest.mark.parametrize(
    "action, code, message, says",
    [
        (
            "set_down",
            "refused",
            "the arm is 32 deg from the microwave ready pose: run Manual Place in Microwave again -- nothing moved",
            "The arm isn't in position for the microwave, so it didn't move.",
        ),
        (
            "set_down",
            "stopped",
            "STOPPED holding the container, not let go: lowered 8 cm without it standing on anything: is it in the "
            "microwave?",
            "The arm didn't feel anything under the container, so it didn't let go.",
        ),
        (
            "get_ready",
            "stopped",
            "STOPPED on the way to the microwave ready pose, holding the container: MotionGenStatus.IK_FAIL",
            "The arm couldn't get into position for the microwave.",
        ),
    ],
)
def test_the_drive_in_places_failures_in_words(scope, action, code, message, says):
    ctx = FakeCtx(answers=["stop"])
    node = make(scope, ctx)
    error = EngineError(code, message, code == "refused")
    node.execute.side_effect = [error] if action == "get_ready" else [OK, error]
    with pytest.raises((EngineError, Cancelled)):
        node._ui_run("manual_place_in_microwave", ctx)
    assert called(node)[-1] == action
    shown = unwrap(ctx.sent[-1]["message"])
    assert shown.startswith(says) and "deg" not in shown and "IK_FAIL" not in shown
    assert not any(b["button_id"] == "retry" for p in ctx.sent for b in p["buttons"])  # not even set_down's refusal
    assert ctx.sent[-1]["buttons"] == [panels.OK]


@pytest.mark.parametrize("action", ["get_ready", "set_down"])
def test_a_stop_as_a_step_ends_is_a_stop_not_success(scope, action):
    """Stop pressed after self.arm's last check, the step returning normally: Stopped, never Done or the next step."""
    ctx = FakeCtx()
    node = make(scope, ctx)

    def stop_at_the_end(action_id, params, run_ctx):
        if action_id == action:
            run_ctx.tap("stop")
            assert run_ctx._cancelled.wait(2.0), "Stop did not cancel the run"
        return OK

    node.execute.side_effect = stop_at_the_end
    with pytest.raises(Cancelled):
        node._ui_run("manual_place_in_microwave", ctx)
    assert called(node)[-1] == action
    last = ctx.sent[-1]
    assert last["title"] == "Place in microwave: stopped" and last["message"].startswith(panels.STOPPED_MESSAGE)
    assert not any(unwrap(p["message"]) == scope["UI_ASK_DRIVE_IN"] for p in ctx.sent) or action == "set_down"
    assert all(p["message"] != RUNS["manual_place_in_microwave"][2] for p in ctx.sent)


def test_direct_actions_stay_declared_and_the_tupperware_activates_the_engine(scope):
    cap = scope["Capability"]
    ids = {a.action_id for a in cap.actions}
    ui = {"retrieve", "manual_place_in_microwave"}
    assert ids == {"place", "get_ready", "set_down", "take_out", *ui}
    assert set(cap.perception_classes) == {"microwave", "food_container", "food container"}
    labels = {a.action_id: a.label for a in cap.actions}
    assert labels["retrieve"] == "Grab Container from Microwave"
    assert labels["manual_place_in_microwave"] == "Place in Microwave"
    assert scope["UI_RETRY"]["retrieve"] == "Grab Container"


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
    ui = Mock()
    run_ctx = scope["_PhaseCtx"](ctx, ui=ui)
    run_ctx.progress("close", 0.0)
    assert run_ctx.phase == "close" and ctx.phases == ["close"]
    assert run_ctx.ui is ui
    assert run_ctx.cancelled() is False


def test_manual_place_done_message_reflects_auto_retract_outcome(scope):
    ctx = FakeCtx()
    node = make(scope, ctx)
    node.execute.side_effect = [OK, {"executed": True, "retracted": True, "backed_m": 0.26}]
    node._ui_run("manual_place_in_microwave", ctx)
    assert ctx.sent[-1]["message"] == scope["UI_DONE_RETRACTED"]


def test_manual_place_that_cannot_go_home_fails_and_says_the_tupperware_is_placed(scope):
    ctx = FakeCtx()
    node = make(scope, ctx)
    error = EngineError("stopped", "STOPPED on the way home, the container placed: PLANNING_FAILED", recoverable=False)
    node.execute.side_effect = [OK, error]
    with pytest.raises(EngineError):
        node._ui_run("manual_place_in_microwave", ctx)
    assert "The container is down, but the arm couldn't get home." in ctx.sent[-1]["message"]
    assert "PLANNING_FAILED" not in ctx.sent[-1]["message"]


@pytest.fixture(autouse=True)
def _no_ui_wrap(monkeypatch):
    """Messages are compared whole here; capability_ui's own tests cover the UI's line wrapping."""
    from capability_ui import panels as ui_panels

    monkeypatch.setattr(ui_panels, "WRAP_CHARS", 10**6)


def test_the_ui_grab_names_no_place(scope):
    """Grab Tupperware is one action wherever the tupperware is: a stop or failure note says where the hand is
    relative to the tupperware, never "in the microwave"."""
    for phase in ("reach", "close", "lift", "retract"):
        note = scope["_hand_note"]("take_out", phase, "any")
        assert "microwave" not in note and "the oven" not in note and "container" in note
    assert scope["_site_words"]("STOPPED in the oven: the gripper only closed to 0.400", "any") == (
        "STOPPED at the tupperware: the gripper only closed to 0.400"
    )
    assert "fridge" in scope["_hand_note"]("take_out", "lift", "fridge")  # direct goals keep their place
