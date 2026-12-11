"""Offline UI flow tests for the fridge's buttons (UI_ACTIONS); the node's own methods run without ROS or hardware.

As the microwave's: the methods are loaded through `ast` (no ROS imports) with the shared capability_ui.RunUI and a
fake ctx that behaves as the engine's (one held UI event, a cancel flag checkpoint() raises on, update_user_panel()
False with no UI session); cancel_own_run is stubbed to set that flag, as the engine's own cancel does. `_execute` (the
direct action) is scripted. The waits run on a fake clock (the node's `time`). Nothing reaches the arm or the base."""

import ast
import contextlib
import importlib.util
import json
import sys
import threading
import time
import types
from pathlib import Path
from unittest.mock import ANY, Mock, call

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "capabilities/fridge_hook/fridge_hook/node.py"
CONSTANTS = ROOT / "capabilities/fridge_hook/fridge_hook/constants.py"
sys.path.insert(0, str(ROOT / "shared/capability_ui"))

from capability_ui import panels  # noqa: E402
from capability_ui.panels import DONE, STOP, STOPPED_MESSAGE, RunUI  # noqa: E402


def _ui_text():
    """fridge/ui_text.py on its own (it needs only capability_ui), as the node's `ui_text`."""
    spec = importlib.util.spec_from_file_location(
        "fridge_ui_text", ROOT / "capabilities/fridge_hook/fridge_hook/ui_text.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ui_text = _ui_text()

UI_NAMES = {
    "UI_START_SPEED",
    "CLOSE_BASE_SEATED",
    "UI_ARM_STOPPED",
    "UI_ACTIONS",
    "UI_TITLE",
    "UI_MOVING",
    "UI_MOVING_HOLDING",
    "UI_DONE",
    "UI_NOT_MOVED",
    "UI_WHAT",
}
UI_METHODS = {
    "_ui_run",
    "_ui_close_base",
    "_ui_can_retry",
    "_ui_maybe_holding",
    "_ui_stopped_note",
    "_ui_failed",
    "_ui_answer",
    "_ui_ask_move",
    "_ui_ask_retry",
    "_ui_driving",
    "_ui_holding",
}
EMPTY, HOLDING = 0.004, 0.965  # the gripper's reading with an open empty hand and holding the container (11-11)


def load(path, names, methods=None, **scope):
    """The module-level assignments `names` and (methods) the Capability class with only those methods, no bases."""
    tree = ast.parse(path.read_text())
    body = [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets)]
    if methods is not None:
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
        cls.bases = []
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
        body.append(cls)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)
    return scope


def engine_classes():
    tree = ast.parse((ROOT / "capability_engine/capability_engine/engine.py").read_text())
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ("EngineError", "Cancelled")]
    scope = {}
    exec(compile(ast.Module(body=classes, type_ignores=[]), "engine.py", "exec"), scope)
    return scope["EngineError"], scope["Cancelled"]


EngineError, Cancelled = engine_classes()
TIMEOUTS = load(CONSTANTS, {"UI_NOTICE_TIMEOUT_S", "UI_PROMPT_TIMEOUT_S"})
NOTICE_S, PROMPT_S = TIMEOUTS["UI_NOTICE_TIMEOUT_S"], TIMEOUTS["UI_PROMPT_TIMEOUT_S"]


class FakeCtx:
    """The engine's ctx as the UI sees it. `answers`: each panel with a button other than Stop takes the next one (a
    button_id tapped at once; None: never tapped)."""

    def __init__(self, answers=(), session=True):
        self.answers, self.session = list(answers), session
        self.sent = []
        self._event = None
        self._lock = threading.Lock()
        self._cancelled = threading.Event()

    def update_user_panel(self, panel_json=None, objects=None, selected_instance_id=None):
        self.sent.append(panel_json)
        if self.session and any(b["button_id"] != "stop" for b in panel_json["buttons"]):
            answer = self.answers.pop(0) if self.answers else None
            if answer:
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

    def messages(self):
        return [p["message"] for p in self.sent]


class Clock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


@pytest.fixture(autouse=True)
def fast_watch(monkeypatch):
    monkeypatch.setattr(panels, "POLL_S", 0.005)


def wait_until(cond, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


OK = {"executed": True, "note": ""}
START_CALL = ("go_to_start", {"execute": True, "speed": 1.0})
OPEN_CALL = ("open", {"execute": True, "speed": 0.7})


class Flow:
    """The node's UI methods on a bare Capability, `_execute` taking each of `outcomes` in turn: a result dict, an
    exception, or a callable(action_id, params) giving either. Calls are recorded in `.calls`."""

    def __init__(self, *outcomes, answers=("done",), mock=False, allow_execute=True, session=True):
        self.clock = Clock()
        self.push_open = types.SimpleNamespace(NEXT_MOVE=0.0)
        self.gripper = EMPTY  # what the gripper reads at a close's press (None: it can't be read)
        self.close_door = types.SimpleNamespace(
            LAST_CHAIR_BACK=None, gripper_holds=lambda st: float(st["gripper_pos"]) > 0.2
        )
        scope = load(
            NODE,
            UI_NAMES,
            UI_METHODS,
            EngineError=EngineError,
            Cancelled=Cancelled,
            RunUI=RunUI,
            contextlib=contextlib,
            cancel_own_run=lambda engine: engine.ctx.cancel(),
            time=types.SimpleNamespace(monotonic=self.clock.monotonic, sleep=self.clock.sleep),
            constants=types.SimpleNamespace(UI_NOTICE_TIMEOUT_S=NOTICE_S, UI_PROMPT_TIMEOUT_S=PROMPT_S),
            push_open=self.push_open,
            close_door=self.close_door,
            ui_text=ui_text,
            # the press's scene subscriptions: one object per press, handed to the line-up and close_base
            scene_taps=types.SimpleNamespace(SceneTaps=types.SimpleNamespace(for_engine=lambda engine, cam: Mock())),
        )
        self.scope = scope
        self.node = node = scope["Capability"]()
        # the close's floor box (on by default) only where a test turns it on
        node.mock, node.cfg = mock, {"allow_execute": allow_execute, "ui_close_line_up": False}
        node.log = Mock()
        node.get_logger = lambda: node.log
        node.arm, node.world_state_snapshot = self.fake_arm(), {}
        node._scene_camera = Mock(side_effect=lambda ctx: object())  # a press opens one, shared by its steps
        self.ctx = node.ctx = FakeCtx(answers, session)
        self.calls = []
        _with_outcomes(self, *outcomes)

    def fake_arm(self):
        def gripper_state():
            if self.gripper is None:
                raise TimeoutError("/gripper_state is stale")
            return types.SimpleNamespace(position=self.gripper)

        return types.SimpleNamespace(gripper_state=gripper_state)

    def press(self, ui_id):
        return self.node._ui_run(ui_id, self.ctx)


def pulled_asking(flow, move):
    """An _execute outcome: the open's pull is done and the push asks for the wheelchair moved `move` (m)."""

    def out(action_id, params):
        flow.push_open.NEXT_MOVE = move
        return {"executed": True, "note": "Pull done ..."}

    return out


def until_stopped(flow, drove=False):
    """An _execute outcome: moves until cancelled, as self.arm and self.base do (Stop is tapped once it runs)."""

    def out(action_id, params):
        flow.node._drove = drove
        flow.ctx.tap("stop")
        assert wait_until(flow.ctx.cancelled)
        return Cancelled()

    return out


# -- success -------------------------------------------------------------------------------------------------------


def test_open_runs_both_legs_under_one_moving_panel():
    f = Flow()

    def moving(action_id, params):
        assert f.ctx.sent == [
            {"title": "Open fridge", "message": "Opening the fridge door. The arm is moving.", "buttons": [STOP]}
        ]
        return OK

    _with_outcomes(f, moving, moving)
    assert f.press("open_door") == OK
    assert f.calls == [START_CALL, OPEN_CALL]
    moving_panel, done = f.ctx.sent
    assert moving_panel["buttons"] == [STOP]
    assert done["message"] == "Fridge door opened." and done["buttons"] == [DONE]


def test_open_goes_on_when_the_arm_is_already_at_the_start_pose():
    f = Flow({"executed": False, "note": "already at the fridge start pose: nothing moved"}, OK)
    assert f.press("open_door") == OK
    assert f.calls == [START_CALL, ("open", {"execute": True, "speed": 0.7})]
    assert f.ctx.messages()[-1] == "Fridge door opened."
    assert f.clock.t < 1.0


def test_a_done_notice_waits_at_most_its_timeout():
    f = Flow(OK, OK, answers=[None])
    assert f.press("open_door") == OK
    assert NOTICE_S <= f.clock.t < NOTICE_S + 1.0


def test_mock_says_no_arm_motion():
    f = Flow(OK, {"executed": False, "mock": True}, mock=True)
    f.press("open_door")
    assert f.ctx.messages()[-1] == "Mock: fridge door opened. No arm motion."


# -- Stop while moving -----------------------------------------------------------------------------------------------


def test_stop_during_the_open_requires_supported_recovery():
    f = Flow()
    f = _with_outcomes(f, OK, until_stopped(f))
    with pytest.raises(Cancelled):
        f.press("open_door")
    assert f.ctx.cancelled()
    stopped = f.ctx.sent[-1]
    assert stopped["title"] == "Open fridge: stopped"
    assert stopped["message"].startswith(STOPPED_MESSAGE)
    assert "Have the site operator secure the door" in stopped["message"]
    assert stopped["buttons"] == [DONE]
    assert f.calls == [START_CALL, OPEN_CALL]


def test_stop_during_go_to_start_has_no_handle_note():
    f = Flow()
    f = _with_outcomes(f, until_stopped(f))
    with pytest.raises(Cancelled):
        f.press("open_door")
    assert f.calls == [START_CALL]
    assert f.ctx.sent[-1]["message"] == STOPPED_MESSAGE


def test_a_stop_that_ends_as_an_engine_error_is_not_retried_or_reported_twice():
    f = Flow()

    def out(action_id, params):  # a motion that returns False on a cancel: _execute raises "stopped"
        f.ctx.tap("stop")
        assert wait_until(f.ctx.cancelled)
        return EngineError("stopped", "the move to the fridge stopped short -- the arm holds where it is", True)

    f = _with_outcomes(f, out)
    with pytest.raises(EngineError, match="stopped short"):
        f.press("open_door")
    assert f.calls == [START_CALL]
    assert f.ctx.sent[-1]["message"] == STOPPED_MESSAGE
    assert [p["title"] for p in f.ctx.sent] == ["Open fridge", "Open fridge: stopped"]


def test_an_orchestrator_cancel_shows_no_panel_after_the_motion():
    f = Flow()

    def out(action_id, params):
        f.ctx.cancel()
        return Cancelled()

    f = _with_outcomes(f, out)
    with pytest.raises(Cancelled):
        f.press("open_door")
    assert [p["buttons"] for p in f.ctx.sent] == [[STOP]]


# -- the wheelchair driving itself (drive_base: a direct goal; no button drives it) ------------------------------------


class DriveFlow(Flow):
    """Flow with the node's own execute() and _execute(), so its drive_chair (drive_base) is the one under test. The
    open and close are scripted to drive the wheelchair `move` m through drive_chair;
    base_drive.move_chair is a fake base that records the panel up while it drives, and runs `during(flow)` there."""

    def __init__(self, move, during=None, **kw):
        super().__init__(**kw)
        self.drives, self.panels_while_driving = [], []

        def move_chair(base, arm, ctx, move, *, speed, cfg, execute, mode_entered=False, keep_heading=False):
            self.drives.append({"move": move, "speed": speed, "execute": execute})
            self.panels_while_driving.append(ctx.sent[-1] if ctx.sent else None)
            if during is not None:
                during(self)
            return move

        def close_run(arm, planner, execute, *, chair_back_dir, speed, log_args, drive_chair=None, **settings):
            self.close_door.LAST_CHAIR_BACK = move
            if drive_chair is not None:
                drive_chair(move)
            return True

        def open_run(arm, planner, execute, *, drive_chair=None, **settings):
            if drive_chair is not None:
                drive_chair(move)
            return True

        self.close_door.run, self.close_door.GOAL_SETTINGS = close_run, ()
        self.push_open.NEXT_STEP, self.push_open.FINAL_ANGLE_DEG = "", None
        scope = load(
            NODE,
            UI_NAMES,
            UI_METHODS | {"execute", "_execute", "_execute_action", "_let_go_error", "_scene_camera"},
            **{k: v for k, v in self.scope.items() if k != "__builtins__"},
        )
        from fridge_hook._door import timing

        scope["timing"] = timing
        scope["constants"].CLOSE_SPEED, scope["constants"].PLAN_BUDGET_S = 0.7, 1.0
        scope.update(
            base_drive=types.SimpleNamespace(
                SPEED_DEFAULT=0.05, PARAMS=(), check=lambda base, arm: None, move_chair=move_chair
            ),
            BaseError=type("BaseError", (Exception,), {}),
            SweepBlocked=type("SweepBlocked", (Exception,), {}),
            open_door=types.SimpleNamespace(
                run=open_run,
                Infeasible=type("Infeasible", (Exception,), {}),
                StagingRequired=type("StagingRequired", (Exception,), {}),
            ),
            Planner=lambda *a, **k: None,
            WristCamera=lambda *a, **k: None,
            dc=types.SimpleNamespace(
                set_camera=lambda c: None,
                set_output=lambda o: None,
                Refused=type("Refused", (Exception,), {}),
                RUNS_DIR="runs",
            ),
            rammp_arm=types.SimpleNamespace(FRAME="base_link"),
            relocalize=types.SimpleNamespace(capture_reference=lambda arm: None),
            shared_open=types.SimpleNamespace(configure=lambda **k: None),
            np=types.SimpleNamespace(radians=lambda degrees: degrees),
            partial=__import__("functools").partial,
        )
        node = self.node = scope["Capability"]()
        node.mock, node.cfg = (
            False,
            {
                "allow_execute": True,
                "base_max_speed": 0.15,
                "chair_back_dir": (0, 0, 1),
            },
        )
        node.log = Mock()
        node.get_logger = lambda: node.log
        node.ctx = self.ctx
        node.base = node.sam3 = None
        node.arm, node.world_state_snapshot = self.fake_arm(), {}
        node._fk, node.detect_topics, node.instance_id = object(), (), "fridge_1"
        node.cfg.update(
            start_joints_deg=[0.0] * 7,
            door_normal="handle_model",
            detect_camera="wrist",
            camera_frame="",
            sam3_prompts=(),
            sam3_threshold=0.5,
            scene_color_topic="/scene_camera/color/image_raw",
            scene_camera_info_topic="/scene_camera/color/camera_info",
            scene_depth_topic="/scene_camera/depth/image_rect_raw",
        )
        node._go_to_start = lambda ctx, execute, speed, note, step: OK
        node._planner_world = lambda: types.SimpleNamespace(clear=lambda: None)
        node._door_checks = lambda: None
        node._contact_expected = lambda execute, action_id: contextlib.nullcontext()
        node._contact = Mock()  # the driver's contact thresholds: test_fridge_hook_contact_thresholds.py
        node._open_contact = lambda on: None
        self.ctx.progress = lambda *a, **k: None
        self.ctx.update_object = lambda *a, **k: None

    def press(self, ui_id):
        return self.node.execute(ui_id, {}, self.ctx)


def test_a_direct_goal_after_a_press_drives_with_no_panel():
    f = DriveFlow(0.12)
    f.press("open_door")
    assert f.drives == []  # the open button never drives the wheelchair
    sent = len(f.ctx.sent)
    f.node.execute("close", {"execute": True, "drive_base": True}, f.ctx)
    assert len(f.drives) == 1 and len(f.ctx.sent) == sent  # execute() let go of the press's panel


# -- the wheelchair question ----------------------------------------------------------------------------------------


def test_open_asks_for_the_wheelchair_move_then_pushes_on_continue():
    f = Flow()
    f = _with_outcomes(f, OK, pulled_asking(f, 0.05), OK)
    f.ctx.answers = ["continue", "done"]
    assert f.press("open_door") == OK
    assert f.calls == [
        START_CALL,
        OPEN_CALL,
        ("open", {"execute": True, "speed": 0.7, "chair_moved": True}),
    ]
    ask = f.ctx.sent[1]
    assert "straight back, away from the fridge, about 5 cm" in ask["message"]
    assert "Continue to push the door open" in ask["message"]
    assert ask["buttons"] == [{"button_id": "continue", "label": "Continue"}, STOP]
    assert f.ctx.messages()[-1] == "Fridge door opened."


def test_stop_at_the_wheelchair_question_cancels_the_run():
    f = Flow()
    f = _with_outcomes(f, OK, pulled_asking(f, 0.05))
    f.ctx.answers = ["stop"]
    with pytest.raises(Cancelled):
        f.press("open_door")
    assert f.ctx.cancelled() and f.calls == [START_CALL, OPEN_CALL]


def test_no_answer_to_the_wheelchair_question_fails_no_answer():
    f = Flow()
    f = _with_outcomes(f, OK, pulled_asking(f, 0.1))
    f.ctx.answers = [None]
    with pytest.raises(EngineError) as raised:
        f.press("open_door")
    assert raised.value.error_code == "no_answer"
    assert PROMPT_S <= f.clock.t < PROMPT_S + 1.0


# -- refusals and failures ------------------------------------------------------------------------------------------


def test_a_refusal_offers_the_same_button_again():
    f = Flow(OK, EngineError("refused", "NO DETECTION", True), OK, OK, answers=["retry", "done"])
    assert f.press("open_door") == OK
    retry = f.ctx.sent[1]
    assert retry["title"] == "Couldn't open the fridge"
    assert retry["message"].startswith("The wrist camera couldn't find the fridge handle.")
    assert retry["message"].endswith("then press Open Fridge to try again.")
    assert retry["buttons"] == [{"button_id": "retry", "label": "Open Fridge"}, STOP]
    assert "NO DETECTION" not in retry["message"]  # the log's words, said plainly
    assert f.calls == [START_CALL, OPEN_CALL, START_CALL, OPEN_CALL]


def test_stop_instead_of_retry_cancels_the_run():
    f = Flow(EngineError("refused", "x", True), answers=["stop"])
    with pytest.raises(Cancelled):
        f.press("open_door")
    assert f.calls == [START_CALL]


def test_start_refusal_retries_the_open_from_the_start_pose():
    error = EngineError("refused", "the start pose is blocked", recoverable=True)
    f = Flow(error, OK, OK, answers=["retry", "done"])
    assert f.press("open_door") == OK
    assert f.calls == [START_CALL, START_CALL, OPEN_CALL]
    retry = f.ctx.sent[1]
    assert retry["title"] == "Couldn't move to the fridge"
    assert retry["buttons"] == [{"button_id": "retry", "label": "Open Fridge"}, STOP]


def test_start_stopped_shows_the_start_failure_without_a_handle_warning():
    error = EngineError("stopped", "the move to the fridge stopped short", recoverable=True)
    f = Flow(error)
    with pytest.raises(EngineError) as raised:
        f.press("open_door")
    assert raised.value is error and f.calls == [START_CALL]
    moving, failed = f.ctx.sent
    assert moving["buttons"] == [STOP]
    assert failed["title"] == "Couldn't move to the fridge"
    assert failed["buttons"] == [DONE]
    assert "holding the handle" not in failed["message"]


@pytest.mark.parametrize("why", ["contact at 14 N", "line end"])
def test_the_close_reports_done_when_the_door_seats(why):
    f = Flow()
    result = {"executed": True, "why": why}
    f.node._close_base = Mock(return_value=result)
    assert f.press("close_door") == result
    f.node._close_base.assert_called_once_with({"execute": True}, f.ctx, scene=ANY, taps=ANY)
    assert f.calls == []
    moving, done = f.ctx.sent
    assert moving["message"] == "Closing the fridge door. The arm and the wheelchair are moving."
    assert moving["buttons"] == [STOP]
    assert done["message"] == "Fridge door closed." and done["buttons"] == [DONE]


def test_a_close_that_shut_the_door_on_a_force_stop_or_a_stall_is_done():
    """12-10 robot: the door shut and the UI said it hadn't. close_base's "seated" (base_close.seated: a force stop or
    a stall at the seat) decides, not the why's first word."""
    f = Flow()
    result = {"executed": True, "why": "no progress at 52.0 cm", "seated": True, "seat_gap_m": 0.004}
    f.node._close_base = Mock(return_value=result)
    assert f.press("close_door") == result
    assert f.ctx.sent[-1]["message"] == "Fridge door closed." and f.ctx.sent[-1]["buttons"] == [DONE]


def test_a_shut_door_with_the_arm_short_of_home_fails_the_goal_and_says_the_door_shut():
    """The goal fails (arm_not_home, not recoverable: nothing goes on as if the arm were home), never retried; the
    notice says the door shut and the arm needs checking, not "Couldn't close the fridge"."""
    f = Flow(answers=["retry", "done"])
    error = EngineError("arm_not_home", "the door is shut, but the arm stopped on the way home", recoverable=False)
    f.node._close_base = Mock(side_effect=error)
    with pytest.raises(EngineError) as raised:
        f.press("close_door")
    assert raised.value is error and f.node._close_base.call_count == 1
    failed = f.ctx.sent[-1]
    assert failed["title"] == "Fridge door closed." and failed["message"] == ui_text.ARM_NOT_HOME
    assert failed["buttons"] == [DONE]


def test_a_close_that_ended_on_contact_but_not_seated_fails():
    f = Flow()
    f.node._close_base = Mock(return_value={"executed": True, "why": "force 31.0 N", "seated": False})
    with pytest.raises(EngineError):
        f.press("close_door")
    assert f.ctx.sent[-1]["title"] == "Couldn't close the fridge"


def test_the_nodes_seated_whys_are_close_bases():
    from fridge_hook import base_close

    assert load(NODE, {"CLOSE_BASE_SEATED"})["CLOSE_BASE_SEATED"] == base_close.SEATED_ENDS


def test_the_close_fails_without_retry_if_the_door_does_not_seat():
    f = Flow()
    result = {"executed": True, "why": "tracking error 5.0 cm"}
    f.node._close_base = Mock(return_value=result)
    with pytest.raises(EngineError) as raised:
        f.press("close_door")
    assert raised.value.error_code == "stopped" and raised.value.payload == result
    assert "tracking error 5.0 cm" in str(raised.value)
    f.node._close_base.assert_called_once_with({"execute": True}, f.ctx, scene=ANY, taps=ANY)
    moving, failed = f.ctx.sent
    assert moving["buttons"] == [STOP]
    assert failed["title"] == "Couldn't close the fridge" and failed["buttons"] == [DONE]
    assert failed["style"] == "error"


@pytest.mark.parametrize("drove", [False, True])
def test_the_close_retries_a_refusal_only_before_the_chair_moves(drove):
    f = Flow(answers=["done"] if drove else ["retry", "done"])
    refusal = EngineError("refused", "could not find the fridge door and cabinet front", recoverable=True)
    result = {"executed": True, "why": "line end"}

    def refuse(params, ctx, scene=None, taps=None):
        f.node._drove = drove
        raise refusal

    f.node._close_base = Mock(side_effect=[refusal, result])

    if drove:
        f.node._close_base.side_effect = refuse
        with pytest.raises(EngineError) as raised:
            f.press("close_door")
        assert raised.value is refusal
        f.node._close_base.assert_called_once_with({"execute": True}, f.ctx, scene=ANY, taps=ANY)
        moving, failed = f.ctx.sent
        assert moving["buttons"] == [STOP]
        assert failed["buttons"] == [DONE]
        assert "wheelchair has already moved" in failed["message"]
    else:
        assert f.press("close_door") == result
        assert f.node._close_base.call_args_list == [call({"execute": True}, f.ctx, scene=ANY, taps=ANY)] * 2
        retry = f.ctx.sent[1]
        assert retry["title"] == "Couldn't close the fridge"
        assert retry["message"].startswith("The scene camera couldn't find the open fridge door.")
        assert retry["buttons"] == [{"button_id": "retry", "label": "Close Fridge Door"}, STOP]


def test_a_failure_that_may_hold_the_handle_is_not_retried():
    error = EngineError("stopped", "the open stopped short", True)
    f = Flow(OK, error)
    with pytest.raises(EngineError) as raised:
        f.press("open_door")
    assert raised.value is error and f.calls == [START_CALL, OPEN_CALL]
    failed = f.ctx.sent[-1]
    assert failed["title"] == "Couldn't open the fridge" and failed["buttons"] == [DONE]
    assert failed["message"].startswith("The arm stopped.")
    assert "still be holding the handle" in failed["message"] and "secure the door" in failed["message"]


def test_a_bug_shows_the_generic_failure_and_is_reraised():
    bug = KeyError("door_deg")
    f = Flow()
    f.node._close_base = Mock(side_effect=bug)
    with pytest.raises(KeyError) as raised:
        f.press("close_door")
    assert raised.value is bug
    assert f.ctx.messages()[-1].startswith("Something unexpected went wrong in the fridge program")


def test_execution_off_says_so_and_runs_nothing():
    f = Flow()
    f.node.cfg["allow_execute"] = False
    with pytest.raises(EngineError) as raised:
        f.press("open_door")
    assert raised.value.error_code == "execution_disabled" and raised.value.recoverable and f.calls == []
    assert len(f.ctx.sent) == 1
    assert "Arm motion is turned off" in f.ctx.sent[-1]["message"] and f.ctx.sent[-1]["buttons"] == [DONE]
    assert "holding the handle" not in f.ctx.sent[-1]["message"]  # nothing moved


def test_no_ui_session():
    """Standalone: nothing waited for; the flow ends as the direct action would."""
    f = Flow(session=False)
    f = _with_outcomes(f, OK, pulled_asking(f, 0.05))
    assert f.press("open_door")["executed"] and f.calls == [START_CALL, OPEN_CALL]  # its note says the move
    f = Flow(session=False)
    f.node._close_base = Mock(side_effect=EngineError("refused", "x", True))
    with pytest.raises(EngineError) as raised:
        f.press("close_door")
    assert raised.value.error_code == "refused" and f.node._close_base.call_count == 1
    f = Flow(EngineError("refused", "x", True), session=False)
    with pytest.raises(EngineError):
        f.press("open_door")
    assert f.clock.t == 0.0 and f.calls == [START_CALL]


# -- the closes and the container in the hand (UI_ACTIONS' note) ---------------------------------------------------
HOLDING_MOVING = "Closing the fridge door with the container in the hand. The arm and the wheelchair are moving."


def test_an_empty_hand_closes_with_close_base():
    f = Flow()
    result = {"executed": True, "why": "contact"}
    f.node._close_base = Mock(return_value=result)
    assert f.press("close_door") == result
    assert f.calls == []
    f.node._close_base.assert_called_once_with({"execute": True}, f.ctx, scene=ANY, taps=ANY)
    assert f.ctx.messages()[0] == "Closing the fridge door. The arm and the wheelchair are moving."


def test_holding_the_container_the_button_runs_close_bases_level_close():
    f = Flow()
    f.gripper = HOLDING
    f.node.world_state_snapshot = {"gripper": {"holding": "tupperware_1"}}  # the world state decides
    result = {"executed": True, "why": "contact"}
    f.node._close_base = Mock(return_value=result)  # it reads the gripper itself: holding, its level close
    assert f.press("close_door") == result
    assert f.calls == []  # never the flick (`close`): that is a direct goal only
    f.node._close_base.assert_called_once_with({"execute": True}, f.ctx, scene=ANY, taps=ANY)
    assert f.ctx.messages() == [HOLDING_MOVING, "Fridge door closed."]


def test_the_close_is_told_what_the_world_state_says_the_gripper_holds():
    f = DriveFlow(0.0)
    runs, run = [], f.close_door.run
    f.close_door.run = lambda *a, **k: runs.append(k) or run(*a, **k)
    f.node.world_state_snapshot = {"gripper": {"holding": "tupperware_1"}}
    f.gripper = HOLDING
    f.node.execute("close", {"execute": True, "drive_base": True}, f.ctx)
    f.node.world_state_snapshot = {}
    f.node.execute("close", {"execute": True, "drive_base": True}, f.ctx)
    assert [r["world_holding"] for r in runs] == ["tupperware_1", None]


@pytest.mark.parametrize("relocalize", [True, False])
def test_the_close_measures_the_chairs_move_with_the_scene_camera(relocalize):
    # holding, the wrist sees the container: the close gets the scene camera (close_base's), on the scene topics
    f = DriveFlow(0.0)
    scope = f.node._execute_action.__globals__
    made, runs, run = [], [], f.close_door.run

    def camera(node, *topics, **k):  # the wrist camera (its run log's frames) is made too, on detect_topics (none here)
        if topics[0].startswith("/scene"):
            made.append(topics)
            return ("scene camera", topics)
        return None

    scope["WristCamera"] = camera
    f.close_door.run = lambda *a, **k: runs.append(k) or run(*a, **k)
    f.close_door.GOAL_SETTINGS = ("relocalize",)
    f.gripper = HOLDING
    f.node.execute("close", {"execute": True, "drive_base": True, "relocalize": relocalize}, f.ctx)
    if relocalize:
        assert made == [
            (
                "/scene_camera/color/image_raw",
                "/scene_camera/color/camera_info",
                "/scene_camera/depth/image_rect_raw",
                "base_link",
                "",
            )
        ]
        assert runs[0]["scene"] == ("scene camera", made[0])
    else:
        assert made == [] and runs[0]["scene"] is None


def test_an_executed_open_keeps_its_reference_from_the_scene_camera():
    f = OpenFlow()
    scope = f.node._execute_action.__globals__
    kept = []
    scope["WristCamera"] = (
        lambda node, *topics, **k: ("scene camera", topics[0]) if topics[0].startswith("/scene") else None
    )
    scope["relocalize"] = types.SimpleNamespace(capture_reference=kept.append)
    assert f.node.execute("open", {"execute": True}, f.ctx)["executed"] is True
    assert kept == [("scene camera", "/scene_camera/color/image_raw")]


def test_the_world_state_decides_when_the_gripper_disagrees():
    # 12-10 10 pm: an open left the fingers shut on nothing (0.983) and the close took it for the container
    f = Flow()
    f.node._close_base = Mock(return_value={"executed": True, "why": "contact"})
    f.gripper = HOLDING
    f.node.world_state_snapshot = {"gripper": {"holding": None}}
    f.press("close_door")
    assert "the world state decides" in f.node.log.warning.call_args.args[0]
    assert f.ctx.messages()[0] == "Closing the fridge door. The arm and the wheelchair are moving."
    f = Flow()
    f.node._close_base = Mock(return_value={"executed": True, "why": "contact"})
    f.node.world_state_snapshot = {"gripper": {"holding": "tupperware_1"}}  # the fingers read open
    f.press("close_door")
    assert "the world state decides" in f.node.log.warning.call_args.args[0]
    assert f.ctx.messages()[0] == HOLDING_MOVING


def test_mock_takes_the_container_from_the_world_state():
    f = Flow(mock=True)
    f.gripper = None  # the mock never reads the gripper
    f.node.world_state_snapshot = {"gripper": {"holding": "tupperware_1"}}
    f.node._close_base = Mock(return_value={"executed": False, "mock": True})
    f.press("close_door")
    assert f.node._close_base.called and f.calls == []
    assert f.ctx.messages() == [HOLDING_MOVING, "Mock: fridge door closed. No arm or wheelchair motion."]


def test_a_gripper_that_cant_be_read_leaves_it_to_the_world_state():
    f = Flow()
    f.gripper = None
    f.node._close_base = Mock(return_value={"executed": True, "why": "contact"})
    f.press("close_door")
    assert f.node._close_base.called and f.calls == []
    assert "can't be read" in f.node.log.warning.call_args.args[0]
    assert f.ctx.messages()[0] == "Closing the fridge door. The arm and the wheelchair are moving."


def test_a_cancel_while_the_gripper_is_read_ends_the_close_cancelled():
    f = Flow()
    f.node._close_base = Mock()

    def cancelled_while_waiting():  # self.arm's state read raises the engine's Cancelled once the goal is cancelled
        raise Cancelled()

    f.node.arm = types.SimpleNamespace(gripper_state=cancelled_while_waiting)
    with pytest.raises(Cancelled):
        f.press("close_door")
    assert f.calls == [] and not f.node._close_base.called


def test_an_open_never_reads_the_gripper():
    f = Flow(OK, OK)
    f.gripper = None
    assert f.press("open_door") == OK


def _with_outcomes(flow, *outcomes):
    """`flow` with its _execute taking `outcomes` (built from the flow, so they can reach its stubs)."""
    queue = list(outcomes)
    node = flow.node
    flow.calls.clear()

    def _execute(action_id, params, ctx):
        flow.calls.append((action_id, params))
        node._drove = False  # as the real _execute: per attempt
        out = queue.pop(0)
        if callable(out) and not isinstance(out, BaseException):
            out = out(action_id, params)
        if isinstance(out, BaseException):
            raise out
        return out

    node._execute = _execute
    return flow


@pytest.fixture(autouse=True)
def _no_ui_wrap(monkeypatch):
    """Messages are compared whole here; capability_ui's own tests cover the UI's line wrapping."""
    from capability_ui import panels as ui_panels

    monkeypatch.setattr(ui_panels, "WRAP_CHARS", 10**6)


# -- the door's pre-condition (availability) --------------------------------------------------------------------------

DOOR = load(NODE, {"UI_ACTIONS", "UI_DOOR_NEEDS"}, {"_ui_unavailable"})


def _world(opened=None):
    record = {"perception_class": "fridge"} if opened is None else {"perception_class": "fridge", "opened": opened}
    return {"objects": {"fridge_1": record}}


@pytest.mark.parametrize(
    "opened, offered",
    [
        (False, {"open_door"}),  # closed: open, not close
        (True, {"close_door"}),  # open: close, not open again
        (None, {"open_door", "close_door"}),  # no record yet: everything
    ],
)
def test_each_button_needs_the_door_its_action_starts_from(opened, offered):
    node = DOOR["Capability"]()
    why = {a: node._ui_unavailable(a, "fridge_1", _world(opened)) for a in DOOR["UI_ACTIONS"]}
    assert {a for a, w in why.items() if not w} == offered
    for _a, w in why.items():
        if w:
            assert w == ("The fridge door is already open." if opened else "The fridge door is already closed.")


def test_no_object_record_or_a_non_bool_opened_is_no_objection():
    node = DOOR["Capability"]()
    for world in ({}, {"objects": {}}, {"objects": {"fridge_1": None}}, _world("yes")):
        assert all(not node._ui_unavailable(a, "fridge_1", world) for a in DOOR["UI_ACTIONS"])


def test_surveyed_mark_requires_confirmation_before_motion():
    button = "open_door"
    f = Flow(OK, OK, answers=("continue", "done"))
    parking = "Drive to the E mark."
    f.node.cfg.update(guided_docking_enabled=True, guided_parking_instruction=parking)
    assert f.press(button) == OK
    assert f.ctx.messages()[0] == f"{parking} Stop the wheelchair, then press Continue."
    assert f.calls == [START_CALL, OPEN_CALL]

    disconnected = Flow(OK, session=False)
    disconnected.node.cfg.update(guided_docking_enabled=True, guided_parking_instruction=parking)
    with pytest.raises(EngineError) as refusal:
        disconnected.press(button)
    assert refusal.value.error_code == "parking_required"
    assert disconnected.calls == []


# -- commissioning (open_step_through) and the door's recorded state ------------------------------------------------


def test_commissioning_refuses_the_close_button():
    f = Flow(OK)
    f.node.cfg["open_step_through"] = True
    with pytest.raises(EngineError) as raised:
        f.press("close_door")
    assert raised.value.error_code == "commissioning_open_only" and raised.value.recoverable
    assert f.calls == []  # nothing planned or moved
    assert "commissioning mode" in f.ctx.sent[-1]["message"] and f.ctx.sent[-1]["buttons"] == [DONE]


def test_commissioning_still_runs_the_stepped_open_button():
    f = Flow(OK)
    f.node.cfg["open_step_through"] = True
    f.press("open_door")
    assert f.calls == [("open", {"execute": True, "profile": "standard", "speed": 0.2, "base_moves": False})]


class OpenFlow(DriveFlow):
    """DriveFlow with a scripted open_door.run, to run the real _execute_action on a direct open goal."""

    def __init__(self):
        super().__init__(0.0)
        self.opens, self.writes = [], []
        scope = self.node._execute_action.__globals__

        def open_run(arm, planner, execute, **settings):
            self.opens.append({"execute": execute, "release_only": settings["release_only"]})
            return True

        scope["open_door"].run = open_run
        scope["push_open"].NEXT_STEP, scope["push_open"].FINAL_ANGLE_DEG = "", None
        scope["np"] = types.SimpleNamespace(radians=lambda degrees: degrees)
        scope["relocalize"] = types.SimpleNamespace(capture_reference=lambda arm: None)
        self.node.cfg.update(start_joints_deg=[0.0] * 7, door_normal="handle_model")
        self.ctx.update_object = lambda instance_id, **fields: self.writes.append((instance_id, fields))


def test_commissioning_allows_release_only_as_a_direct_goal_and_never_steps_it():
    f = OpenFlow()
    f.node.cfg["open_step_through"] = True
    # Planner is None here: a stepped run would fail setting its confirmations on it
    result = f.node.execute("open", {"execute": True, "release_only": True, "speed": 0.2}, f.ctx)
    assert result["executed"] is True
    assert f.opens == [{"execute": True, "release_only": True}] and f.ctx.sent == []


def test_commissioning_still_refuses_a_direct_powered_open():
    f = OpenFlow()
    f.node.cfg["open_step_through"] = True
    with pytest.raises(EngineError) as raised:
        f.node.execute("open", {"execute": True, "base_moves": False, "speed": 0.2}, f.ctx)
    assert raised.value.error_code == "step_through_parked_only" and f.opens == []


@pytest.mark.parametrize("backed_off", [True, False])
def test_a_short_hook_open_that_let_go_is_not_a_stop_at_the_handle(backed_off):
    f = OpenFlow()
    scope = f.node._execute_action.__globals__
    scope["open_door"].HOOK_ANGLE_DEG = 94.0
    f.node._contact_latch = lambda: ""
    f.node._latch_words = lambda latch: ""

    def open_run(arm, planner, execute, **settings):
        scope["open_door"].LAST_CHECKS = {"hook_short": dict(door_deg=82.4, grip_lost=True, backed_off=backed_off)}
        return False

    scope["open_door"].run = open_run
    with pytest.raises(EngineError) as raised:
        f.node.execute("open", {"execute": True}, f.ctx)
    if backed_off:  # 12-09 170459 with open_hook_let_go: the arm let go, backed off and went home
        assert raised.value.error_code == "door_short"
        assert "~82 deg open" in str(raised.value) and "the grip on the bar was lost" in str(raised.value)
        assert not f.node._ui_maybe_holding("open", raised.value)
    else:  # the back-off stopped short: the arm may be at the handle
        assert raised.value.error_code == "stopped"
    assert f.writes == []  # not recorded open


def test_a_finished_close_clears_the_door_record_and_never_records_it_closed():
    f = OpenFlow()
    f.gripper = HOLDING  # the flick: `close`, a direct goal only (the button runs close_base, which clears it itself:
    assert f.node.execute("close", {"execute": True}, f.ctx)["executed"] is True  # the driving close's test below)
    # the trajectory ending is not a measured seal: not closed, and no longer known open
    assert f.writes == [("fridge_1", {"opened": None})]


def test_a_dry_run_close_leaves_the_door_record():
    f = OpenFlow()
    assert f.node.execute("close", {"execute": False}, f.ctx)["executed"] is False
    assert f.writes == []


@pytest.mark.parametrize("allow_execute, writes", [(True, [("fridge_1", {"opened": None})]), (False, [])])
def test_a_finished_driving_close_clears_the_door_record(allow_execute, writes):
    settings = dict(
        base_speed=0.1, base_max_m=0.3, force_stop_n=12.0, hold_force_n=8.0, arm_speed=0.7, home=True,
        look_back_max_m=0.3,
    )  # fmt: skip
    ran = []
    scope = load(
        NODE,
        set(),
        {"_close_base", "_scene_camera"},
        EngineError=EngineError,
        BaseError=RuntimeError,
        math=__import__("math"),
        rammp_arm=types.SimpleNamespace(FRAME="base_link"),
        WristCamera=lambda *a, **k: None,
        dc=types.SimpleNamespace(set_output=lambda out: None, Refused=RuntimeError),
        base_close=types.SimpleNamespace(
            SETTINGS=settings,
            run=lambda node, ctx, fk, camera, execute, **s: ran.append(execute) or {"executed": execute},
        ),
    )
    node = scope["Capability"]()
    node.mock, node.instance_id, node._fk, node._contact = False, "fridge_1", object(), Mock()
    node.cfg = dict.fromkeys(("scene_color_topic", "scene_camera_info_topic", "scene_depth_topic"), "")
    node.cfg.update(base_max_speed=0.2, allow_execute=allow_execute)
    node.get_logger = lambda: Mock()
    node._ui_holding = lambda action_id: False  # the gripper reads an empty hand
    written = []
    ctx = Mock()
    ctx.update_object = lambda instance_id, **fields: written.append((instance_id, fields))
    assert node._close_base({"execute": True}, ctx)["executed"] is allow_execute
    assert ran == [allow_execute] and written == writes  # a dry run leaves the record


def test_a_shut_door_with_the_arm_short_of_home_fails_the_goal_after_clearing_the_door_record():
    """close_base's report says arm_not_home (the back-off or the move home stopped after the door seated): the goal
    fails, not recoverable, with the report as its payload; the door is shut, so its record is cleared first."""
    settings = dict(
        base_speed=0.1, base_max_m=0.3, force_stop_n=12.0, hold_force_n=8.0, arm_speed=0.7, home=True,
        look_back_max_m=0.3,
    )  # fmt: skip
    report = {"executed": True, "seated": True, "arm_not_home": "the arm stopped on the way home: ABORTED"}
    scope = load(
        NODE,
        set(),
        {"_close_base", "_scene_camera"},
        EngineError=EngineError,
        BaseError=RuntimeError,
        math=__import__("math"),
        rammp_arm=types.SimpleNamespace(FRAME="base_link"),
        WristCamera=lambda *a, **k: None,
        dc=types.SimpleNamespace(set_output=lambda out: None, Refused=RuntimeError),
        base_close=types.SimpleNamespace(SETTINGS=settings, run=lambda *a, **k: dict(report)),
    )
    node = scope["Capability"]()
    node.mock, node.instance_id, node._fk, node._contact = False, "fridge_1", object(), Mock()
    node.cfg = dict.fromkeys(("scene_color_topic", "scene_camera_info_topic", "scene_depth_topic"), "")
    node.cfg.update(base_max_speed=0.2, allow_execute=True)
    node.get_logger = lambda: Mock()
    node._ui_holding = lambda action_id: False
    written = []
    ctx = Mock()
    ctx.update_object = lambda instance_id, **fields: written.append((instance_id, fields))
    with pytest.raises(EngineError) as raised:
        node._close_base({"execute": True}, ctx)
    assert raised.value.error_code == "arm_not_home" and not raised.value.recoverable
    assert raised.value.payload["arm_not_home"] == report["arm_not_home"] and "door is shut" in str(raised.value)
    assert written == [("fridge_1", {"opened": None})]


def test_open_close_open_is_offered_again():
    f = OpenFlow()
    record = {"perception_class": "fridge"}
    f.ctx.update_object = lambda instance_id, **fields: record.update(fields)
    world = {"objects": {"fridge_1": record}}
    door = DOOR["Capability"]()
    f.node.execute("open", {"execute": True}, f.ctx)
    assert door._ui_unavailable("open_door", "fridge_1", world) == "The fridge door is already open."
    f.node.execute("close", {"execute": True}, f.ctx)
    assert all(not door._ui_unavailable(a, "fridge_1", world) for a in DOOR["UI_ACTIONS"])


def test_a_finished_open_records_the_door_open():
    f = OpenFlow()
    assert f.node.execute("open", {"execute": True}, f.ctx)["executed"] is True
    assert f.writes == [("fridge_1", {"opened": True})]


def _record_views(scope, monkeypatch):
    """door_common.ui_view's hooks in the node's scope, recorded: the planning view is on by default."""
    views = []

    class View:
        def __init__(self, *a, **k):
            views.append(self)
            self.calls = []

        def tee(self, output):
            return output

        def on_look(self, *a):
            pass

        def begin(self, *a):
            self.calls.append("begin")

        def watch_legs(self, planner):
            self.calls.append("watch_legs")

        def end(self, failed=False):
            self.calls.append(("end", failed))

    monkeypatch.setitem(scope, "ui_view", types.SimpleNamespace(view=View))
    monkeypatch.setattr(scope["constants"], "MEASURED", {}, raising=False)  # the view's door sizes: none here
    for module, name, value in (
        ("dc", "camera", lambda: None),
        ("dc", "set_output", lambda fn: None),
        ("shared_open", "configure", lambda **k: None),
    ):  # the rest the view's wiring touches, where the stand-ins lack it
        if not hasattr(scope[module], name):
            monkeypatch.setattr(scope[module], name, value, raising=False)
    if "sys" not in scope:
        monkeypatch.setitem(scope, "sys", sys)
    return views


def _record_line_ups(node, monkeypatch):
    """The line-up guide (on by default), recorded: it waits for a press, so it is line_up.py's own tests' job."""
    line_ups = []
    monkeypatch.setattr(node, "_line_up", lambda ctx, ui, camera: line_ups.append(ui), raising=False)
    return line_ups


@pytest.mark.parametrize("allow_execute", [False, True])
@pytest.mark.parametrize("ui", [False, True])
def test_deployment_default_open_uses_the_stationary_hook(allow_execute, ui, monkeypatch):
    flow = OpenFlow()
    fragment = NODE.parents[1] / "rammp-alternative.yaml"
    defaults = yaml.safe_load(fragment.read_text())["params"]
    assert defaults["allow_execute"] is False
    flow.node.cfg.update(defaults, allow_execute=allow_execute)
    args = []

    def open_run(_arm, _planner, execute, **settings):
        args.append((execute, settings))
        return True

    scope = flow.node._execute_action.__func__.__globals__
    scope["open_door"].run = open_run
    views = _record_views(scope, monkeypatch)
    line_ups = _record_line_ups(flow.node, monkeypatch)
    if ui and not allow_execute:
        with pytest.raises(EngineError) as failed:
            flow.press("open_door")
        assert failed.value.error_code == "execution_disabled"
        assert not args
        return
    if ui:
        flow.press("open_door")
    else:
        flow.node.execute("open", {}, flow.ctx)
    ((execute, settings),) = args
    assert execute is allow_execute
    assert settings["hook"] and settings["speed"] == 0.5
    assert not settings["hook_fallback"] and not settings["base_moves"]
    assert settings["grasp_offset"] == 0.10
    assert settings["drive_chair"] is None
    assert [v.calls for v in views] == (
        [["begin", "watch_legs", ("end", False)]] if ui else []
    )  # a UI open shows plans
    assert len(line_ups) == (1 if ui else 0)  # a UI open lines the chair up first; a goal without the UI does not


@pytest.mark.parametrize(
    "outcome, failed",
    [
        ("done", False),  # opened: the view was already down from the first arm move; the feed stops
        ("refused", True),  # a failure keeps its last picture up beside the notice until the action ends
        ("cancelled", False),  # a Stop or cancel takes it down at once
    ],
)
def test_the_planning_view_ends_whatever_way_the_open_ends(outcome, failed, monkeypatch):
    flow = OpenFlow()
    flow.node.cfg.update(yaml.safe_load((NODE.parents[1] / "rammp-alternative.yaml").read_text())["params"])
    flow.node.cfg["allow_execute"] = True

    def open_run(*a, **k):
        if outcome == "refused":
            raise EngineError("no_plan", "no hook path to the handle")
        if outcome == "cancelled":
            raise Cancelled()
        return True

    scope = flow.node._execute_action.__func__.__globals__
    scope["open_door"].run = open_run
    views = _record_views(scope, monkeypatch)
    _record_line_ups(flow.node, monkeypatch)
    with contextlib.suppress(EngineError, Cancelled):
        flow.press("open_door")
    assert [v.calls for v in views] == [["begin", "watch_legs", ("end", failed)]]


def test_a_close_goal_with_no_speed_runs_at_the_deployments_close_speed():
    f = DriveFlow(0.0)
    f.gripper = HOLDING  # the flick, sent directly (the button runs close_base, at its own settings)
    speeds, run = [], f.close_door.run
    f.close_door.run = lambda *a, speed, **k: speeds.append(speed) or run(*a, speed=speed, **k)
    f.node.execute("close", {"execute": True, "drive_base": True}, f.ctx)
    f.node.cfg["close_speed"] = 1.0
    f.node.execute("close", {"execute": True, "drive_base": True}, f.ctx)
    assert speeds == [0.7, 1.0]


@pytest.mark.parametrize(
    "button, session, on, armed",
    [
        ("open_door", True, True, True),  # the line-up waits at the start pose for this press
        ("open_door", False, True, False),  # no UI session: no one could press Open the door
        ("open_door", True, False, False),  # ui_line_up off
    ],
)
def test_the_line_up_is_armed_only_for_a_ui_open_someone_can_answer(button, session, on, armed):
    f = Flow(session=session)
    f.node.cfg["ui_line_up"] = on
    seen = []

    def opening(action_id, params):
        seen.append(getattr(f.node, "_line_up_ui", None) is not None)
        return OK

    _with_outcomes(f, OK, opening)
    f.press(button)
    assert seen == [armed]


@pytest.mark.parametrize(
    "session, on, gripper, parks",
    [
        (True, True, EMPTY, [False]),  # the floor box first, at the empty close's target
        (True, True, HOLDING, [True]),  # ... at the holding close's
        (False, True, EMPTY, []),  # no UI session: no one could press Close the door
        (True, False, EMPTY, []),  # ui_close_line_up off (on by default)
    ],
)
def test_the_close_line_up_runs_before_close_base_with_the_hands_target(session, on, gripper, parks):
    f = Flow(session=session)
    f.gripper = gripper
    f.node.world_state_snapshot = {"gripper": {"holding": "tupperware_1" if gripper == HOLDING else None}}
    f.node.cfg["ui_close_line_up"] = on
    order = []
    f.node._close_line_up = Mock(
        side_effect=lambda ctx, ui, holding, camera, taps=None: order.append(("line_up", holding))
    )
    f.node._close_base = Mock(
        side_effect=lambda params, ctx, scene=None, taps=None: order.append(("close_base",))
        or {"executed": True, "why": "line end"}
    )
    f.press("close_door")
    assert order == [*(("line_up", h) for h in parks), ("close_base",)]


@pytest.mark.parametrize("gripper, moving", [(EMPTY, "Closing the fridge door."), (HOLDING, HOLDING_MOVING)])
def test_a_lined_up_close_that_seats_the_door_ends_the_press_done(gripper, moving):
    """The whole press with the line-up on: the floor box, close_base seating the door, then "Fridge door closed."
    with Done, and the press returns close_base's result (the goal succeeds with it as its JSON payload)."""
    f = Flow()
    f.gripper = gripper
    f.node.world_state_snapshot = {"gripper": {"holding": "tupperware_1" if gripper == HOLDING else None}}
    f.node.cfg["ui_close_line_up"] = True
    f.node._close_line_up = Mock()
    result = {"executed": True, "why": "contact 31.0 N", "base_travel_m": 0.26, "note": ""}
    f.node._close_base = Mock(return_value=result)
    assert f.press("close_door") == result
    assert json.loads(json.dumps(result)) == result
    f.node._close_line_up.assert_called_once()
    messages = f.ctx.messages()
    assert messages[0].startswith(moving) and messages[-1] == "Fridge door closed."
    assert f.ctx.sent[-1]["buttons"] == [DONE]


def test_a_refused_close_line_up_offers_the_close_again_and_parks_again():
    f = Flow(answers=("retry", "done"))
    f.node.cfg["ui_close_line_up"] = True
    f.node._close_line_up = Mock(
        side_effect=[
            EngineError("refused", "close line-up: not parked in 300 s -- nothing moved.", recoverable=True),
            None,
        ]
    )
    f.node._close_base = Mock(return_value={"executed": True, "why": "line end"})
    f.press("close_door")
    assert f.node._close_line_up.call_count == 2
    f.node._close_base.assert_called_once_with({"execute": True}, f.ctx, scene=ANY, taps=ANY)


def test_one_scene_camera_serves_the_line_up_and_close_base_and_every_retry_of_a_press():
    """A press opens the scene camera once (its subscriptions last the action): the refused line-up, the line-up
    again and close_base all get that one."""
    f = Flow(answers=("retry", "done"))
    f.node.cfg["ui_close_line_up"] = True
    seen = []

    def line_up(ctx, ui, holding, camera, taps=None):
        seen.append(camera)
        if len(seen) == 1:
            raise EngineError("refused", "close line-up: not parked in 300 s -- nothing moved.", recoverable=True)

    def close_base(params, ctx, scene=None, taps=None):
        seen.append(scene())
        return {"executed": True, "why": "line end"}

    f.node._close_line_up = Mock(side_effect=line_up)
    f.node._close_base = Mock(side_effect=close_base)
    f.press("close_door")
    assert len(seen) == 3 and seen[0] is seen[1] is seen[2]
    f.node._scene_camera.assert_called_once()


def test_without_the_line_up_close_base_opens_the_scene_camera_itself_once():
    f = Flow()
    f.node._close_base = Mock(
        side_effect=lambda params, ctx, scene=None, taps=None: scene() and {"executed": True, "why": "line end"}
    )
    f.press("close_door")
    f.node._scene_camera.assert_called_once()
