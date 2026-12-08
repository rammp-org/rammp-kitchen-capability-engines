"""Offline tests of grab_container's one-press UI action (grab_by_brim) on capability_ui.RunUI: the node's own
methods, loaded with `ast` (no ROS, no hardware), against a fake ctx that behaves as the engine's (one held UI event,
cancel sets a flag checkpoint() raises on, update_user_panel False without a UI). As microwave_place's
test_microwave_place_ui_flow.py.

    uv run --no-project --with pytest python3 -m pytest -q \
        capabilities/grab_container/test/test_grab_container_ui_flow.py
"""

import ast
import importlib.util
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "capabilities/grab_container/grab_container/node.py"
sys.path.insert(0, str(ROOT / "shared/capability_ui"))

from capability_ui import panels  # noqa: E402
from capability_ui.panels import RunUI  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "grab_container_ui_text", ROOT / "capabilities/grab_container/grab_container/ui_text.py"
)
UI_TEXT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(UI_TEXT)

GLOBALS = {
    "EXECUTE",
    "GRAB",
    "CONTAINER_CLASSES",
    "UI_GRAB",
    "UI_CAN",
    "CAN_CLASSES",
    "UI_GRAB_PARAMS",
    "UI_RETRY_STEPS",
    "UI_PROMPT_TIMEOUT_S",
    "MOCK_OUTCOME_CYCLE",
    "MOCK_CONTAINER_POINT_M",
    "MOCK_CONTAINER_OBJ",
    "MOCK_TOOL_T_CAM",
    "FREE_SPACE_SETTLE_S",
}
FUNCTIONS = {"_PhaseCtx", "MockOutcome"}
METHODS = {"_ui_run", "availability", "execute", "_direct", "_grab", "_mock_outcome", "_mock_pace"}
STOP = [{"button_id": "stop", "label": "Stop"}]
DONE = [{"button_id": "done", "label": "Done"}]


class Cancelled(Exception):
    pass


class Abort(Exception):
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
    ActionAvailability=lambda action_id, available, reason="": SimpleNamespace(
        action_id=action_id, available=available, reason=reason
    ),
)


def _locate_container_unused(detections, camera):
    raise NotImplementedError("mock mode never calls this; make()'s non-mock tests fake _grab directly")


def _tool_T_cam_unused(arm, camera):
    raise NotImplementedError("mock mode never calls this; make()'s non-mock tests fake _grab directly")


def _fake_grasp_grab(
    arm,
    camera,
    model,
    execute,
    log,
    progress,
    view,
    route="streamed",
    radius=0.1,
    yaw_deg=0.0,
    mock=False,
    mock_outcome=None,
    pace=lambda: None,
    held=lambda: None,
    **motion,
):
    """A stand-in for grasp.grab's own mock branch (detect, open, approach, close, raise): this offline
    harness can't import the real grasp.py (it needs capability_engine.arm, which needs ROS message
    packages not installed here -- see the session notes), so this mirrors grasp.grab's mock checks by
    hand, kept in lock-step with it. Only exercises the _grab()/mock_outcome plumbing under test here;
    grasp.grab's real (non-mock) detection math is NOT covered by this offline suite."""
    progress("detect", 0.0)
    if mock_outcome is not None and mock_outcome.step == "detect":
        raise Abort(mock_outcome.message)
    pace()
    progress("grasp", 10.0, "opening")
    pace()
    progress("approach", 30.0, "view -> pre-grasp -> grasp, one motion")
    if mock_outcome is not None and mock_outcome.step == "approach":
        raise Abort(mock_outcome.message)
    pace()
    progress("grasp", 70.0, "closing")
    held()
    pace()
    progress("raise", 85.0)
    return {"executed": True, "raised": True, "grasp_point": [0.0, 0.0, 0.0], "approach": [0.0, 0.0, 1.0], "ring": {}}


def load():
    """The node's UI globals, _PhaseCtx and Capability (its class attributes and METHODS) on the engine's
    availability()."""
    tree = ast.parse(NODE.read_text())
    body = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") in GLOBALS for t in n.targets):
            body.append(n)
        elif isinstance(n, ast.ClassDef) and n.name in FUNCTIONS:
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
        "Action": Action,
        "EngineError": EngineError,
        "RunUI": RunUI,
        "ActionAvailability": lambda action_id, available, reason="": SimpleNamespace(
            action_id=action_id, available=available, reason=reason
        ),
        "cancel_own_run": lambda engine: engine.fake_ctx.cancel(),  # the engine's cancel: sets the run's flag
        "ui_text": UI_TEXT,
        "grasp": SimpleNamespace(
            Abort=Abort,
            ROUTES=("streamed", "planned", "hybrid"),
            TARGETS=("brim", "can"),
            GRASP_SOURCES=("ring", "gpd"),
            APPROACH_RADIUS_M=0.1,
            approach_yaw=lambda c, around_deg=None: 30.0 if around_deg is None else around_deg,
            grasp_orientation=lambda yaw_deg=0.0: np.eye(3),
            view_joints=lambda *a: None,  # no seed: the view by pose, on the mock arm
            grab=_fake_grasp_grab,
        ),
        "scene": SimpleNamespace(
            locate_container=_locate_container_unused,
            tool_T_cam=_tool_T_cam_unused,
            view_pose=lambda c, R_grasp, tool_T_cam: (np.asarray(c, dtype=float), np.array([0.0, 0.0, 0.0, 1.0])),
        ),
        "np": np,
        "SimpleNamespace": SimpleNamespace,
        "IMPEDANCE": "impedance",
        "HOLD_LEVEL": 1,  # GoToPreset.Goal.HOLD_LEVEL
        "time": time,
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
        self.world_writes = []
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

    def write_world_state(self, **updates):
        self.world_writes.append(updates)


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(panels, "POLL_S", 0.002)
    monkeypatch.setattr(panels, "WRAP_CHARS", 10**6)  # messages compared whole; capability_ui tests the wrapping


@pytest.fixture
def scope():
    return load()


def make(scope, ctx, steps=(), result=None, error=None, **cfg):
    """The node with `_grab` and `_sensors` replaced (the real execute -> _direct around them): `_grab` reports
    `steps` ((phase, pct) as grab's ctx.progress), then raises `error` or returns `result`. `node.calls`: each
    _direct (action_id, params); `node.made`: each set of sensors subscribed; `node.grabs`: the sensors each grab
    got; `node.selections`: each grab's use_selection."""
    node = scope["Capability"]()
    node.mock = False
    node.model = object()  # loaded
    node.instance_id = "food_container_1"
    node.cfg = {"allow_execute": True, "impedance_gains": "default", **cfg}
    node.get_logger = Mock(return_value=Mock())
    node.fake_ctx = ctx
    node.calls, node.made, node.grabs, node.selections, node.sources = [], [], [], [], []
    outcomes = list(error) if isinstance(error, list) else [error]

    def sensors():
        made = (Mock(name="wrist"), Mock(name="scene_cam"), Mock(name="detections"))
        node.made.append(made)
        return made

    def grab(
        wrist, scene_cam, detections, execute, log, run_ctx, motion, route, radius, mock_outcome, use_selection, **kw
    ):
        node.grabs.append((wrist, scene_cam, detections))
        node.sources.append(kw.get("grasp_source"))
        node.selections.append(use_selection)
        for phase, pct in steps:
            run_ctx.progress(phase, pct)
        outcome = outcomes.pop(0) if len(outcomes) > 1 else outcomes[0]
        if callable(outcome):
            outcome(run_ctx)
        elif outcome is not None:
            raise outcome
        return result or {"executed": True, "raised": True}

    real_direct = node._direct

    def direct(action_id, params, run_ctx, sensors=None, use_selection=True):
        node.calls.append((action_id, params))
        return real_direct(action_id, params, run_ctx, sensors, use_selection)

    node._direct, node._grab, node._sensors = direct, grab, sensors
    return node


class _MockArm:
    """A node.arm stand-in for mock tests: always succeeds, as ArmInterface itself does when it was built
    with mock: true (see arm.py's own `if self._mock:` branches) -- the real thing this fakes, not a
    separate scripted twin of it."""

    last_error = "mock: no driver"

    def __init__(self):
        self.presets = []  # each go_to_preset's (args, kwargs)

    def not_ready(self):
        return None

    def go_to_joint_config(self, *a, **kw):
        return True

    def go_to_preset(self, *a, **kw):
        self.presets.append((a, kw))
        return True

    def go_to_ee_pose(self, *a, **kw):
        return True

    def raw_joints(self):  # arm.py's MOCK_JOINTS
        return [0.0, 0.26, 3.14, -2.27, 0.0, 0.96, 1.57]


def make_mock(scope, ctx, **cfg):
    """The node for mock_fail_repeat/mock_phase_s tests: unlike make(), `_grab` is left as the REAL method
    loaded from node.py (METHODS) -- these tests are exactly the ones that must exercise _grab's own inline
    mock branching (the thing make()'s fake _grab would otherwise silently bypass), with only self.arm (an
    _MockArm) and the scene/grasp perception calls node.py can't make without hardware (the `scene`/`grasp`
    fakes already in `scope`, see load()) standing in for what self.mock itself already substitutes."""
    node = scope["Capability"]()
    node.mock = True
    node.model = None
    node.arm = _MockArm()
    node.instance_id = "food_container_1"
    node.cfg = {
        "allow_execute": True,
        "impedance_gains": "default",
        "mock_fail_repeat": 1,
        "mock_phase_s": 0.0,
        **cfg,
    }
    node.get_logger = Mock(return_value=Mock())
    node.fake_ctx = ctx
    return node


def run(scope, node, ctx):
    return node.execute(scope["UI_GRAB"], {}, ctx)


GRAB_STEPS = [("home", 0.0), ("locate", 2.0), ("view", 5.0), ("detect", 0.0), ("grasp", 10.0), ("approach", 30.0)]
GRAB_STEPS += [("grasp", 70.0), ("raise", 85.0)]


def test_one_press_runs_grab_executing_with_each_step_on_the_stop_panel_then_done(scope):
    ctx = FakeCtx()
    node = make(scope, ctx, steps=GRAB_STEPS)
    assert run(scope, node, ctx) == {"executed": True, "raised": True, "note": ""}
    assert node.calls == [("grab", {"execute": True})]
    assert ctx.phases == [p for p, _ in GRAB_STEPS] + ["ui"]  # "ui": before the Done notice's wait
    *moving, final = ctx.sent
    assert all(p["buttons"] == STOP for p in moving)
    assert [p["message"] for p in moving] == [UI_TEXT.MOVING] + [UI_TEXT.progress(p, pct)[0] for p, pct in GRAB_STEPS]
    assert moving[-1]["progress"] == {"phase": "raise", "pct": 85.0, "pausable": False}
    assert "Opening the gripper." in moving[5]["message"] and "Closing" in moving[7]["message"]
    assert final == {"title": UI_TEXT.TITLE, "message": UI_TEXT.DONE, "buttons": DONE}


def test_a_skipped_lift_is_said_on_done(scope):
    ctx = FakeCtx()
    node = make(scope, ctx, steps=GRAB_STEPS, result={"executed": True, "raised": False})
    run(scope, node, ctx)
    assert ctx.sent[-1]["message"] == UI_TEXT.DONE_NOT_RAISED


def test_a_failed_return_home_is_said_on_done(scope):
    ctx = FakeCtx()
    node = make(scope, ctx, steps=GRAB_STEPS, result={"executed": True, "raised": True, "returned": False})
    run(scope, node, ctx)
    assert ctx.sent[-1]["message"] == UI_TEXT.DONE_NOT_RETURNED


def stop_now(run_ctx):
    """The user presses Stop while the arm moves: the cancel stops the motion and the arm call raises Cancelled,
    as self.arm does."""
    run_ctx.tap("stop")
    assert run_ctx._cancelled.wait(2.0), "Stop did not cancel the run"
    raise Cancelled()


@pytest.mark.parametrize(
    "steps, holds",
    [
        ([("home", 0.0)], "Nothing has been grasped."),
        ([("view", 5.0), ("grasp", 10.0)], "nothing is held"),
        ([("approach", 30.0)], "at or near the tupperware's brim; nothing is held"),
        ([("approach", 30.0), ("grasp", 70.0)], "it may be holding the tupperware"),
        ([("raise", 85.0)], "closed on the brim: check by eye"),
        ([("raise", 85.0), ("return", 95.0)], "on the way back: check by eye"),
    ],
)
def test_stop_cancels_and_says_what_the_hand_holds(scope, steps, holds):
    ctx = FakeCtx()
    node = make(scope, ctx, steps=steps, error=stop_now)
    with pytest.raises(Cancelled):
        run(scope, node, ctx)
    assert ctx.cancelled()
    assert len(node.calls) == 1  # never restarted
    last = ctx.sent[-1]
    assert last["title"] == f"{UI_TEXT.TITLE}: stopped"
    assert last["message"].startswith(panels.STOPPED_MESSAGE) and holds in last["message"]
    assert last["buttons"] == DONE
    assert not any("failed" in p["title"] for p in ctx.sent)


@pytest.mark.parametrize(
    "steps, raw, says",
    [
        ([("home", 0.0)], "home: PLANNING_FAILED -- HOLDING HERE", "The arm couldn't get to its start position"),
        (
            [("locate", 2.0)],
            "no 'food container' >= 0.5 in the scene camera (sees ['table'])",
            "The scene camera can't see the tupperware.",
        ),
        ([("view", 5.0)], "view: IK_FAIL -- HOLDING HERE", "The arm couldn't move the wrist camera above"),
        (
            [("detect", 0.0)],
            "ring not seen stably (2/5 good frames; rejected: no ring detected x3)",
            "The wrist camera couldn't find the tupperware's brim steadily (2 of 5 frames).",
        ),
        (
            [("detect", 0.0)],
            "frames disagree by 9 mm (> 5) -- not grasping",
            "The wrist camera's views of the brim disagreed by 9 mm, so the hand didn't reach in.",
        ),
    ],
)
def test_refusal_before_the_reach_offers_the_grab_again(scope, steps, raw, says):
    ctx = FakeCtx(answers=["retry"])
    error = EngineError("refused", f"{raw} -- the arm holds where it is", True)
    node = make(scope, ctx, steps=steps, error=[error, None])
    assert run(scope, node, ctx)["executed"]
    assert len(node.calls) == 2
    retry = next(p for p in ctx.sent if any(b["button_id"] == "retry" for b in p["buttons"]))
    assert retry["title"] == f"{UI_TEXT.TITLE}: not done"
    assert retry["message"].startswith(says)
    assert "The arm is holding still." in retry["message"]
    assert retry["message"].endswith(f"Press {UI_TEXT.RETRY_LABEL} to try again.")
    for code in ("HOLDING HERE", "IK_FAIL", "PLANNING_FAILED", "food container'", "-- "):
        assert code not in retry["message"]
    assert retry["buttons"] == [{"button_id": "retry", "label": UI_TEXT.RETRY_LABEL}, *STOP]
    assert ctx.sent[-1]["message"] == UI_TEXT.DONE


def test_retries_reuse_the_first_tries_subscriptions(scope):
    """REVIEW_RULES R1: one set of camera, detection and tf subscriptions per action, however many retries; the
    wrist camera's per-run state reset before each try."""
    ctx = FakeCtx(answers=["retry", "retry"])
    error = EngineError("refused", "no scene camera colour + depth -- the arm holds where it is", True)
    node = make(scope, ctx, steps=[("locate", 2.0)], error=[error, error, None])
    run(scope, node, ctx)
    assert len(node.grabs) == 3 and len(node.made) == 1
    assert all(g == node.made[0] for g in node.grabs)
    assert node.made[0][0].reset.call_count == 3


def test_a_hand_sent_grab_subscribes_for_its_own_run(scope):
    ctx = FakeCtx()
    node = make(scope, ctx)
    for _ in range(2):
        assert node.execute("grab", {"execute": True}, ctx)["executed"]
    assert len(node.made) == 2 and node.grabs == node.made
    assert not node.made[0][0].reset.called and ctx.sent == []


@pytest.fixture
def waits(monkeypatch):
    """Each RunUI wait for a tap: (its timeout, the last progress reported to the orchestrator before it)."""
    seen = []
    real = RunUI._wait

    def wait(self, wanted, timeout_s, *args, **kwargs):
        seen.append((timeout_s, self.ctx.phases[-1] if self.ctx.phases else None))
        return real(self, wanted, timeout_s, *args, **kwargs)

    monkeypatch.setattr(RunUI, "_wait", wait)
    return seen


@pytest.mark.parametrize(
    "steps, error, answers",
    [
        (GRAB_STEPS, None, []),  # Done
        ([("locate", 2.0)], [EngineError("refused", "no scene camera colour + depth", True), None], ["retry"]),
        ([("locate", 2.0)], EngineError("refused", "no scene camera colour + depth", True), []),  # no answer
        ([("approach", 30.0)], EngineError("refused", "approach: the arm is e-stopped", True), []),  # failed
        ([("detect", 0.0)], RuntimeError("the arm is e-stopped"), []),  # unexpected
        ([("approach", 30.0)], stop_now, []),  # Stopped
    ],
)
def test_every_wait_is_under_the_orchestrators_120_s_and_follows_a_progress(
    scope, waits, monkeypatch, steps, error, answers
):
    """REVIEW_RULES O3: feat/orchestrator cancels an action silent for 120 s (it resets on each progress)."""
    assert scope["UI_PROMPT_TIMEOUT_S"] < 120.0 and panels.NOTICE_TIMEOUT_S < 120.0
    monkeypatch.setitem(scope, "UI_PROMPT_TIMEOUT_S", 0.05)  # the node's global: no answer, quickly
    ctx = FakeCtx(answers=answers)
    node = make(scope, ctx, steps=steps, error=error)
    try:
        run(scope, node, ctx)
    except (EngineError, RuntimeError, Cancelled):
        pass
    assert waits and all(phase == "ui" for _, phase in waits)
    assert all(timeout in (0.05, panels.NOTICE_TIMEOUT_S) for timeout, _ in waits)


def test_disabled_notice_follows_a_progress(scope, waits):
    ctx = FakeCtx()
    node = make(scope, ctx, allow_execute=False)
    with pytest.raises(EngineError):
        run(scope, node, ctx)
    assert waits == [(panels.NOTICE_TIMEOUT_S, "ui")]


def test_stop_on_the_retry_question_ends_without_moving_again(scope):
    ctx = FakeCtx(answers=["stop"])
    node = make(
        scope, ctx, steps=[("locate", 2.0)], error=EngineError("refused", "no scene camera colour + depth", True)
    )
    with pytest.raises(Cancelled):
        run(scope, node, ctx)
    assert len(node.calls) == 1


def test_failure_after_the_reach_is_reported_never_retried(scope):
    ctx = FakeCtx(answers=["retry"])
    raw = "approach: the arm is e-stopped -- HOLDING HERE -- the arm holds where it is"
    error = EngineError("refused", raw, True)
    node = make(scope, ctx, steps=[("grasp", 10.0), ("approach", 30.0)], error=error)
    with pytest.raises(EngineError):
        run(scope, node, ctx)
    assert len(node.calls) == 1
    assert not any(any(b["button_id"] == "retry" for b in p["buttons"]) for p in ctx.sent)
    last = ctx.sent[-1]
    assert last["title"] == f"{UI_TEXT.TITLE}: failed" and last["buttons"] == DONE
    assert last["message"].startswith("The arm stopped on its way in to the brim: the emergency stop is pressed")
    assert "nothing is held" in last["message"] and "Release the emergency stop" in last["message"]


def test_unexpected_errors_are_reported_without_retry(scope):
    ctx = FakeCtx(answers=["retry"])
    node = make(scope, ctx, steps=[("detect", 0.0)], error=RuntimeError("the arm is e-stopped"))
    with pytest.raises(RuntimeError):
        run(scope, node, ctx)
    assert len(node.calls) == 1
    assert "emergency stop is pressed" in ctx.sent[-1]["message"]
    assert ctx.sent[-1]["title"] == f"{UI_TEXT.TITLE}: failed"


def test_orchestrator_cancel_takes_the_ui_back_without_notices(scope):
    ctx = FakeCtx(answers=["retry"])

    def cancelled(run_ctx):
        ctx.cancel()  # the orchestrator's cancel, not our Stop
        raise EngineError("refused", "view: cancelled -- HOLDING HERE", True)

    node = make(scope, ctx, steps=[("view", 5.0)], error=cancelled)
    with pytest.raises(EngineError):
        run(scope, node, ctx)
    assert [p["message"] for p in ctx.sent] == [UI_TEXT.MOVING, UI_TEXT.PHASES["view"][0]]


def test_execution_disabled_is_refused_before_anything(scope):
    ctx = FakeCtx()
    node = make(scope, ctx, allow_execute=False)
    with pytest.raises(EngineError) as error:
        run(scope, node, ctx)
    assert error.value.error_code == "execution_disabled"
    assert node.calls == []
    (notice,) = ctx.sent
    assert notice["title"] == f"{UI_TEXT.TITLE}: not started"
    assert "arm motion off" in notice["message"] and "allow_execute" not in notice["message"]


def test_no_ui_session_returns_the_recoverable_error_without_waiting(scope):
    ctx = FakeCtx(session=False)
    ctx.poll_ui_event = Mock(return_value=None)
    node = make(scope, ctx, steps=[("home", 0.0)], error=EngineError("refused", "home: no plan", True))
    with pytest.raises(EngineError) as error:
        run(scope, node, ctx)
    assert error.value.recoverable
    assert len(node.calls) == 1
    ctx.poll_ui_event.assert_not_called()


def test_mock_says_nothing_moved(scope):
    ctx = FakeCtx()
    node = make(scope, ctx, mock_fail_repeat=0)  # 0: the cycle off, so this always succeeds (legacy behaviour)
    node.mock = True
    node.cfg["allow_execute"] = False  # a mock never moves: not refused
    run(scope, node, ctx)
    assert ctx.sent[-1]["message"] == f"Mock: {UI_TEXT.DONE} No arm motion."


# -- mock_fail_repeat: the mock's own cycled failures, at the same steps/order the real grab would meet them ------


def test_mock_fail_repeat_cycles_every_mock_failure_then_always_succeeds(scope):
    """mock_fail_repeat (default 1): each of MOCK_OUTCOME_CYCLE's entries is raised once, in order, through
    _direct()'s OWN conversion of a (mock-raised, same as real) grasp.Abort into EngineError("refused", ...)
    -- or, for execution_disabled, the EngineError _direct raises directly, as _ui_run's own gate would --
    then, every entry having had its turn, the mock always succeeds. Uses make_mock (the real _grab, not
    make()'s fake double): this is exactly the inline mock branching _grab/grasp.grab now carry themselves."""
    ctx = FakeCtx()
    node = make_mock(scope, ctx)
    for outcome in scope["MOCK_OUTCOME_CYCLE"]:
        with pytest.raises(EngineError) as e:
            node.execute("grab", {"execute": True}, ctx)
        if outcome.step == "execution_disabled":
            assert e.value.error_code == "execution_disabled"
            assert e.value.recoverable
        else:
            assert e.value.error_code == "refused"
            assert outcome.message in str(e.value)
    out = node.execute("grab", {"execute": True}, ctx)
    assert out["mock"] and out["executed"]
    out2 = node.execute("grab", {"execute": True}, ctx)
    assert out2["mock"] and out2["executed"]


def test_mock_fail_repeat_fires_each_failure_that_many_attempts_before_the_next(scope):
    ctx = FakeCtx()
    node = make_mock(scope, ctx, mock_fail_repeat=2)
    first = scope["MOCK_OUTCOME_CYCLE"][0]
    second = scope["MOCK_OUTCOME_CYCLE"][1]
    messages = []
    for _ in range(3):
        with pytest.raises(EngineError) as e:
            node.execute("grab", {"execute": True}, ctx)
        messages.append(str(e.value))
    assert first.message in messages[0] and first.message in messages[1] and second.message in messages[2]


def test_mock_fail_repeat_is_counted_per_action_id(scope):
    """A different action_id starts its own count: one goal's attempts don't use up another's."""
    ctx = FakeCtx()
    node = make_mock(scope, ctx)
    first = scope["MOCK_OUTCOME_CYCLE"][0]
    with pytest.raises(EngineError) as e1:
        node.execute("goal-a", {"execute": True}, ctx)
    with pytest.raises(EngineError) as e2:
        node.execute("goal-b", {"execute": True}, ctx)
    assert first.message in str(e1.value) and first.message in str(e2.value)


def test_mock_fail_repeat_off_is_the_old_always_succeeds_mock(scope):
    ctx = FakeCtx()
    node = make_mock(scope, ctx, mock_fail_repeat=0)
    for _ in range(len(scope["MOCK_OUTCOME_CYCLE"]) + 1):
        out = node.execute("grab", {"execute": True}, ctx)
        assert out["mock"] and out["executed"]


# -- mock_phase_s: paces the mock's steps so the UI's progress panel is actually visible between them ---------------


def test_mock_phase_s_default_reports_every_step_at_once(scope):
    """0.0 (the default): no pacing -- every step is reported back to back, as before mock_phase_s existed."""
    ctx = FakeCtx()
    node = make_mock(scope, ctx, mock_fail_repeat=0)
    t0 = time.monotonic()
    out = node.execute("grab", {"execute": True}, ctx)
    assert out["mock"] and out["executed"]
    assert time.monotonic() - t0 < 0.2  # no sleeping


def test_mock_phase_s_paces_each_step_that_does_not_fail(scope):
    ctx = FakeCtx()
    node = make_mock(scope, ctx, mock_fail_repeat=0, mock_phase_s=0.05)
    t0 = time.monotonic()
    out = node.execute("grab", {"execute": True}, ctx)
    assert out["mock"] and out["executed"]
    # 9 reported steps, 8 of mock_phase_s's waits between them (none after the last)
    assert time.monotonic() - t0 >= 8 * 0.05


def test_mock_phase_s_pacing_is_cancellable_mid_wait(scope):
    """A cancel read during a mock_phase_s wait (ctx.checkpoint) ends the run there, as a real motion's own wait
    would -- the mock does not have to finish its pacing before honouring Stop/an orchestrator cancel."""
    ctx = FakeCtx()
    node = make_mock(scope, ctx, mock_fail_repeat=0, mock_phase_s=5.0)
    threading.Timer(0.05, ctx.cancel).start()
    t0 = time.monotonic()
    with pytest.raises(Cancelled):
        node.execute("grab", {"execute": True}, ctx)
    assert time.monotonic() - t0 < 1.0  # did not wait out the full 5 s phase


# -- what the UI is offered ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tapped, offered",
    [
        ("food_container", {"grab_by_brim"}),
        ("food container", {"grab_by_brim"}),  # the scene segmenter's class, with its space
        ("drink cup", {"grab_can"}),  # a soda can: the same grab, the fingers rolled 90 deg
        ("microwave", set()),
        ("table", set()),
        (None, {"grab_by_brim", "grab_can"}),  # class unknown: every UI action
    ],
)
def test_availability_offers_the_ui_grab_by_class(scope, tapped, offered):
    node = scope["Capability"]()
    objects = {} if tapped is None else {"obj": {"perception_class": tapped}}
    assert {a.action_id for a in node.availability("obj", {"objects": objects})} == offered


def test_availability_refuses_grab_while_the_gripper_already_holds_something(scope):
    """Not merely omitted (it still applies to this object) -- refused with a reason, box_opening's own gate,
    so a second tupperware stays blocked until the first is let go elsewhere."""
    node = scope["Capability"]()
    world_state = {"objects": {"obj": {"perception_class": "food_container"}}, "gripper": {"holding": "fd1"}}
    offered = node.availability("obj", world_state)
    assert [a.action_id for a in offered] == ["grab_by_brim"]
    assert offered[0].available is False
    assert "fd1" in offered[0].reason


def test_availability_allows_grab_when_the_gripper_holds_nothing(scope):
    node = scope["Capability"]()
    world_state = {"objects": {"obj": {"perception_class": "food_container"}}, "gripper": {"holding": None}}
    offered = node.availability("obj", world_state)
    assert offered[0].available is True


def test_grab_writes_gripper_holding_as_the_gripper_closes(scope):
    """make_mock's real _grab(), through the fake grasp.grab, calls held() right after the "closing" step and
    before "raise" -- the same point a real run's grip physically takes hold, so a cancel right after still
    leaves it written."""
    ctx = FakeCtx()
    node = make_mock(scope, ctx, mock_fail_repeat=0)
    node.execute("grab", {"execute": True}, ctx)
    assert ctx.world_writes == [{"gripper": {"holding": "food_container_1"}}]


def test_grab_returns_home_holding_level_after_the_lift(scope):
    """The real _grab: the start's home is HOLD_NONE (nothing held), the return after the lift is HOLD_LEVEL."""
    ctx = FakeCtx()
    node = make_mock(scope, ctx, mock_fail_repeat=0)
    out = node.execute("grab", {"execute": True}, ctx)
    assert node.arm.presets == [(("home",), {}), (("home",), {"orientation_hold": scope["HOLD_LEVEL"]})]
    assert ctx.phases[-2:] == ["raise", "return"]
    assert out["returned"] is True


def test_grab_does_not_return_home_without_the_lift(scope):
    ctx = FakeCtx()
    node = make_mock(scope, ctx, mock_fail_repeat=0)
    scope["grasp"].grab = lambda *a, **kw: {"executed": True, "raised": False}
    out = node.execute("grab", {"execute": True}, ctx)
    assert node.arm.presets == [(("home",), {})]  # the start's only
    assert "returned" not in out


def test_grab_does_not_write_world_state_without_a_selected_instance(scope):
    """A standalone/direct goal (never activated: instance_id stays "") leaves world state untouched, same as
    box_opening's own guard."""
    ctx = FakeCtx()
    node = make_mock(scope, ctx, mock_fail_repeat=0)
    node.instance_id = ""
    node.execute("grab", {"execute": True}, ctx)
    assert ctx.world_writes == []


def make_real(scope, ctx, selected):
    """The node with the REAL _grab on a real (not mock) run: a mock arm, fake sensors and detector, and
    scene.selected_container giving `selected` (the orchestrator's detection in the arm's frame, or None)."""
    node = make_mock(scope, ctx)
    node.mock, node.model = False, object()  # the detector: loaded
    # neither the table's free space nor the route check: no camera, table_clear or robot description here (the
    # free-space tests below turn it on with a stand-in free_space)
    node.cfg.update(approach_free_space=False, check_streamed_route=False)
    node.world_state_snapshot = {"objects": {"food_container_1": {"last_pose": {"x": 1.0}}}}
    wrist = Mock(name="wrist", set_upright=lambda: 1)
    node._sensors = lambda: (wrist, Mock(name="scene_cam"), Mock(name="detections"))
    node._model = lambda: node.model
    node.records = []
    scope["scene"].selected_container = lambda record, camera: node.records.append(record) or selected
    scope["scene"].tool_T_cam = lambda arm, camera: (np.eye(3), np.zeros(3))
    scope["scene"].locate_container = lambda detections, camera: (
        np.array([0.6, 0.1, 0.2]),
        SimpleNamespace(instance_id="food_container_7", score=0.9),
    )
    return node


def test_grab_goes_straight_to_the_view_on_the_orchestrators_detection(scope):
    """The selected container's record (the activate's world state) gives the point: no home, no locate."""
    ctx = FakeCtx()
    node = make_real(scope, ctx, selected=np.array([0.5, -0.1, 0.3]))
    out = node.execute("grab", {"execute": True}, ctx)
    assert node.records == [{"last_pose": {"x": 1.0}}]
    assert ctx.phases[0] == "view" and "home" not in ctx.phases and "locate" not in ctx.phases
    assert node.arm.presets == [(("home",), {"orientation_hold": scope["HOLD_LEVEL"]})]  # the return's only
    assert out["container"] == "food_container_1" and out["container_point"] == [0.5, -0.1, 0.3]


def test_grab_goes_home_and_finds_the_container_itself_without_a_fresh_detection(scope):
    ctx = FakeCtx()
    node = make_real(scope, ctx, selected=None)
    out = node.execute("grab", {"execute": True}, ctx)
    assert ctx.phases[:3] == ["home", "locate", "view"]
    assert node.arm.presets[0] == (("home",), {})
    assert out["container"] == "food_container_7" and out["container_point"] == [0.6, 0.1, 0.2]


def with_free_space(scope, node, free_angles):
    """approach_free_space on: the sensors carry a table_clear subscription, free_space is a stand-in whose
    free_angles is `free_angles`, and approach_yaw records the angle it is given."""
    node.cfg.update(approach_free_space=True, approach_sweep_deg=[0.0, 90.0], approach_step_deg=15.0)
    wrist, scene_cam, detections = node._sensors()
    node._sensors = lambda: (wrist, scene_cam, detections, Mock(name="table_clear"))
    scope["free_space"] = SimpleNamespace(
        SWEEP_DEG=(0.0, 90.0),
        STEP_DEG=15.0,
        sweep=lambda lo, hi, step: [hi - k * step for k in range(int((hi - lo) / step) + 1)],
        free_angles=free_angles,
    )
    node.arounds = []
    scope["grasp"].approach_yaw = lambda c, around_deg=None: node.arounds.append(around_deg) or 30.0


def test_grab_approaches_at_the_largest_free_angle_on_the_table(scope):
    """With the table's free space, the approach takes the largest angle whose corridor is on clear table (the
    sweep handed over largest first), and the result carries every angle's ranking."""
    ctx = FakeCtx()
    node = make_real(scope, ctx, selected=np.array([0.5, -0.1, 0.3]))
    ranked = [{"around": a, "free_fraction": f, "free": f >= 1.0} for a, f in ((90.0, 0.97), (75.0, 1.0), (60.0, 1.0))]
    asked = []

    def free_angles(table_clear, camera, c, angles, log, after=None):
        asked.append(angles)
        homes.append(len(node.arm.presets))
        afters.append(after)
        return [r["around"] for r in ranked if r["free"]], ranked

    homes, afters = [], []
    with_free_space(scope, node, free_angles)
    out = node.execute("grab", {"execute": True}, ctx)
    assert asked == [[90.0, 75.0, 60.0, 45.0, 30.0, 15.0, 0.0]]
    assert node.arounds[0] == 75.0  # the largest free one
    assert out["free_space"] == ranked and out.get("raised")
    # the selection's path went home before reading it, and asked for a table_clear from after it got there
    assert node.arm.presets[0] == (("home",), {}) and homes == [1]
    assert afters[0] is not None and afters[0] > 0


def test_free_space_from_home_false_reads_it_where_the_arm_is(scope):
    """free_space_from_home: false keeps the selection's path straight to the view: no home before the free space."""
    ctx = FakeCtx()
    node = make_real(scope, ctx, selected=np.array([0.5, -0.1, 0.3]))
    afters = []

    def free_angles(table_clear, camera, c, angles, log, after=None):
        afters.append(after)
        return [0.0], [{"around": 0.0, "free_fraction": 1.0, "free": True}]

    with_free_space(scope, node, free_angles)
    node.cfg.update(free_space_from_home=False)
    node.execute("grab", {"execute": True}, ctx)
    assert afters == [None]
    assert ctx.phases[0] == "view" and node.arm.presets == [(("home",), {"orientation_hold": scope["HOLD_LEVEL"]})]


def test_a_dry_run_reads_the_free_space_without_moving_home(scope):
    ctx = FakeCtx()
    node = make_real(scope, ctx, selected=np.array([0.5, -0.1, 0.3]))
    afters = []

    def free_angles(table_clear, camera, c, angles, log, after=None):
        afters.append(after)
        return [0.0], [{"around": 0.0, "free_fraction": 1.0, "free": True}]

    with_free_space(scope, node, free_angles)
    # the dry run plans the view after the free space: refused there, which ends it
    node.arm.plan_to_pose = Mock(return_value=SimpleNamespace(success=False, error="IK_FAIL", message="IK_FAIL"))
    with pytest.raises(EngineError):
        node.execute("grab", {"execute": False}, ctx)
    assert afters == [None] and node.arm.presets == []


def test_no_free_angle_on_the_table_refuses_before_the_view(scope):
    """No angle's corridor on clear table (an obstacle beside the container, the table's edge, a wall): refused at
    locate, the arm never goes to the view."""
    ctx = FakeCtx()
    node = make_real(scope, ctx, selected=np.array([0.5, -0.1, 0.3]))

    def blocked(*a, **kw):
        raise scope["grasp"].Abort("no clear approach on the table between +0° and +90° round the container")

    with_free_space(scope, node, blocked)
    with pytest.raises(EngineError, match="no clear approach on the table"):
        node.execute("grab", {"execute": True}, ctx)
    # home (to read the free space with the arm out of the scene camera's view), then refused: never the view
    assert "view" not in ctx.phases and node.arm.presets == [(("home",), {})]


def test_free_space_without_its_subscription_refuses(scope):
    """approach_free_space on but no table_clear subscription (the sensors made without it): refused, never assumed
    free."""
    ctx = FakeCtx()
    node = make_real(scope, ctx, selected=np.array([0.5, -0.1, 0.3]))
    node.cfg.update(approach_free_space=True)
    with pytest.raises(EngineError, match="no /perception/table_clear subscription"):
        node.execute("grab", {"execute": True}, ctx)
    assert "view" not in ctx.phases


def test_a_ui_retry_finds_the_container_itself(scope):
    """The first try may start from the orchestrator's detection; a retry (that point's try failed) never does."""
    ctx = FakeCtx(answers=["retry", "retry"])
    error = EngineError("refused", "ring not seen stably (2/5 good frames)", True)
    node = make(scope, ctx, steps=[("view", 5.0), ("detect", 0.0)], error=[error, error, None])
    run(scope, node, ctx)
    assert node.selections == [True, False, False]


def test_direct_actions_stay_declared_and_the_tupperware_or_a_can_activates_the_engine(scope):
    cap = scope["Capability"]
    assert {a.action_id for a in cap.actions} == {"grab", "park", "grab_by_brim", "grab_can"}
    assert set(cap.perception_classes) == {"food_container", "food container", "drink cup", "drink_cup"}
    labels = {a.action_id: a.label for a in cap.actions}
    assert (labels["grab_by_brim"], labels["grab_can"]) == ("Grab Tupperware by Brim", "Grab can")


# -- the words -----------------------------------------------------------------------------------------------------


def test_every_reported_step_has_words():
    for phase, pct in [*GRAB_STEPS, ("return", 95.0)]:
        text, bar = UI_TEXT.progress(phase, pct)
        assert text.endswith(".") and bar is not None
    assert UI_TEXT.progress("grab", 100.0, "mock: nothing detected or moved")[1] is None


def test_an_unknown_failure_keeps_its_own_words():
    what, todo = UI_TEXT.reason("something new broke -- the arm holds where it is")
    assert what == "Something new broke." and todo is None


def test_grab_can_runs_the_grab_on_the_can_with_its_own_words(scope):
    """The drink cup's button: the same one-press grab, with target "can" (always the hybrid route) and the can's
    panel words."""
    ctx = FakeCtx()
    node = make(scope, ctx, steps=[("approach", 30.0), ("grasp", 70.0)])
    routes = []
    real_grab = node._grab
    node._grab = lambda *a, **kw: routes.append((a[7], kw.get("target"))) or real_grab(*a, **kw)
    node.execute("grab_can", {}, ctx)
    assert node.calls == [("grab", {"execute": True, "target": "can"})]
    assert routes == [("hybrid", "can")]
    assert ctx.sent[0]["title"] == UI_TEXT.CAN["TITLE"]
    assert any(p["message"] == UI_TEXT.CAN_PHASES["approach"][0] for p in ctx.sent)
    assert ctx.sent[-1]["message"] == UI_TEXT.CAN["DONE"]


def test_a_goal_with_an_unknown_target_is_refused(scope):
    ctx = FakeCtx()
    node = make(scope, ctx)
    with pytest.raises(EngineError, match="target 'bottle'"):
        node.execute("grab", {"execute": True, "target": "bottle"}, ctx)
