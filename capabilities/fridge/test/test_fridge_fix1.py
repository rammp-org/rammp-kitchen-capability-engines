"""WS11-FIX1: the stage view cannot reach the action (REV9 finding 3), and a stop's answer is for one stage of one
goal (REV9 finding 2). Faults are injected at the publishers, the queue and the display metadata."""

import json
import math
import sys
import threading
import time
import types
from unittest.mock import Mock

import numpy as np
import pytest

from fridge import stage_viz as sv

pytest.importorskip("visualization_msgs")
MEASURED = {"hinge_along_door_m": 0.374, "pin_behind_face_m": -0.021, "door_width_m": 0.44958}
BOX = {"name": "door", "position": [0.7, 0, 0.4], "rpy_deg": [0, 0, 0], "dims": [0.1, 0.45, 0.8]}
STATE = {"position": [0.5] * 7, "ee_pos": [0.7, -0.17, 0.395, 0, 0, 0, 1], "gripper_pos": 0.0}


class Node:
    """Publishers that record (topic, thread) and can be made to block or raise."""

    def __init__(self):
        self.sent, self.block, self.fail, self.entered = [], threading.Event(), False, threading.Event()
        self.block.set()
        self.warned = []

    def create_publisher(self, _type, topic, _qos):
        def publish(msg):
            self.entered.set()
            self.block.wait(20.0)
            if self.fail:
                raise RuntimeError("injected publisher failure")
            self.sent.append((topic, threading.current_thread(), msg))

        return types.SimpleNamespace(publish=publish)

    def create_subscription(self, _type, _topic, callback, _qos, **_):
        self.heard = lambda text: callback(types.SimpleNamespace(data=text))

    def get_logger(self):
        return types.SimpleNamespace(info=lambda *_: None, warning=self.warned.append)

    def get_clock(self):
        from builtin_interfaces.msg import Time

        return types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=Time))

    def last(self, topic):
        return [m for t, _, m in self.sent if t == topic][-1]


def _planner():
    answer = types.SimpleNamespace(success=True, message="ok")
    return types.SimpleNamespace(cached=0, leg=lambda goal, q: (object(), "ok"), _ask=lambda request, label: answer)


def _an_open(viz, tmp_path=None, lines=40):
    """What the node's hooks do in one goal, on this (the action's) thread. Returns the planner's answers."""
    planner = _planner()
    say = viz.tee(lambda line: None)
    viz.begin(types.SimpleNamespace(get_state=lambda: dict(STATE)), types.SimpleNamespace(LAST_PLAN=None))
    viz.watch_planner(planner)
    if tmp_path is not None:
        say(f"run log: {tmp_path}")
    frame = dict(rgb=np.zeros((40, 64, 3), np.uint8), handle_mask=None, K=None, base_T_cam=None)
    viz.on_look(frame, "1", 1, None, types.SimpleNamespace(last_miss="nothing"))
    out = []
    for i in range(lines):
        say(f"    candidate rejected line {i}")
        viz.on_world([BOX], "closed")
        goal = types.SimpleNamespace(label=f"leg {i}", pos=[0.5, 0.0, 0.3], path="free")
        out.append(planner.leg(goal, None))
        out.append(planner._ask(lambda: None, f"leg {i}"))  # noqa: SLF001
    viz.end()
    return out


def test_the_action_thread_never_publishes_or_takes_the_views_locks(tmp_path):
    node = Node()
    viz = sv.StageViz(node, MEASURED)
    here = threading.current_thread()

    class Guard:  # the view's own locks: only its thread may take them
        def __init__(self):
            self.lock = threading.Lock()

        def __enter__(self):
            assert threading.current_thread() is not here
            return self.lock.__enter__()

        def __exit__(self, *args):
            return self.lock.__exit__(*args)

    viz._lock, viz._draw = Guard(), Guard()
    _an_open(viz, tmp_path)
    viz.wait_step("look", 0.2, lambda: None)  # the wait itself is on the action's thread
    assert viz.settle()
    topics = {topic for topic, _, _ in node.sent}
    assert {sv.TOPIC_MARKERS, sv.TOPIC_STATUS, sv.TOPIC_SEARCH, sv.TOPIC_SEARCH_CALL, sv.TOPIC_NUMBERS} <= topics
    assert {thread for _, thread, _ in node.sent} == {viz._thread}
    assert (tmp_path / "stage_search.json").exists()
    assert all("cv2" in line for line in node.warned)  # the test image has no OpenCV: the look's picture only


@pytest.mark.parametrize("stuck_in", ["search", "end"])
def test_a_publisher_blocked_for_5_s_costs_the_open_nothing(stuck_in):
    node = Node()
    viz = sv.StageViz(node, MEASURED)
    quiet = _an_open(sv.StageViz(Node(), MEASURED))
    if stuck_in == "search":
        node.block.clear()
    t0 = time.monotonic()
    planner = _planner()
    say = viz.tee(lambda line: None)
    viz.begin(types.SimpleNamespace(get_state=lambda: dict(STATE)), types.SimpleNamespace(LAST_PLAN=None))
    viz.watch_planner(planner)
    out = []
    for i in range(40):
        say(f"    candidate rejected line {i}")
        viz.on_world([BOX], "closed")
        goal = types.SimpleNamespace(label=f"leg {i}", pos=[0.5, 0.0, 0.3], path="free")
        out.append(planner.leg(goal, None))
        out.append(planner._ask(lambda: None, f"leg {i}"))  # noqa: SLF001
    hooks_s = time.monotonic() - t0
    node.block.clear()  # at the latest from here: the publisher is stuck while the goal ends
    t1 = time.monotonic()
    viz.end()
    end_s = time.monotonic() - t1
    assert node.entered.is_set()  # the view thread really is inside a publish
    assert [repr(type(a)) for a in out] == [repr(type(a)) for a in quiet] and len(out) == 80
    assert hooks_s < 0.25, f"160 hook calls took {hooks_s:.3f} s with the publisher blocked"
    assert end_s < sv.END_WAIT_S + 0.25, f"end() took {end_s:.3f} s"
    time.sleep(max(0.0, 5.0 - (time.monotonic() - t0)))  # 5 s of a blocked publisher, as asked
    assert viz._thread.is_alive()
    node.block.set()
    assert viz.settle(5.0)


def test_two_goals_back_to_back_with_a_stuck_view_thread_share_the_one_thread(tmp_path):
    node = Node()
    viz = sv.StageViz(node, MEASURED)
    thread = viz._thread
    node.block.clear()
    t0 = time.monotonic()
    _an_open(viz)
    first = viz.goal
    _an_open(viz, tmp_path)  # begin() while the old goal's publish is still stuck
    assert time.monotonic() - t0 < 2 * sv.END_WAIT_S + 0.5
    assert viz._thread is thread and thread.is_alive()
    assert sum(t.name == "fridge-stage-view" and t is thread for t in threading.enumerate()) == 1
    assert viz.goal != first
    node.block.set()
    assert viz.settle(5.0)
    status = json.loads(node.last(sv.TOPIC_STATUS).data)
    assert status["goal"] == viz.goal and status["run_dir"] == str(tmp_path)  # the second goal's, not a mix
    assert viz.search.summary()["requests"] == 40  # the first goal's rows were dropped with it, not carried over


def test_an_exception_in_every_hook_stays_in_the_view(tmp_path):
    node = Node()
    node.fail = True  # every publish raises
    viz = sv.StageViz(node, MEASURED)
    logged = []
    say = viz.tee(logged.append)

    class Broken:  # display metadata that raises whatever is asked of it
        def __getattr__(self, name):
            raise ValueError(f"display metadata failed: {name}")

    answer = types.SimpleNamespace(success=True, message="ok")
    planner = types.SimpleNamespace(cached=0, leg=lambda goal, q: (answer, "ok"), _ask=lambda request, label: answer)
    viz.begin(Broken(), Broken(), Broken())
    viz.watch_planner(planner)
    say(f"run log: {tmp_path}/missing/dir")
    say(None)
    viz.on_look(None, "1", 1, None, None)
    viz.on_look({"rgb": Broken()}, "1", 1, Broken(), Broken())
    viz.on_world(None, "closed")
    viz.on_world([{"name": "bad"}], Broken())
    assert planner.leg(Broken(), None) == (answer, "ok")
    assert planner._ask(lambda: answer, "x") is answer  # noqa: SLF001
    assert viz.wait_step("look", 0.3, lambda: None) == "timeout"
    viz.end()
    assert viz.settle()
    # the queue itself failing (it cannot, short of a bug): still nothing reaches the caller
    viz._queue = Broken()
    say("a line")
    viz.on_world([BOX], "closed")
    assert planner._ask(lambda: answer, "x") is answer  # noqa: SLF001
    viz.begin(Broken(), Broken())
    viz.end()
    assert logged == [f"run log: {tmp_path}/missing/dir", None, "a line"]
    assert node.warned and all("unaffected" in line for line in node.warned)


def test_a_planner_exception_still_reaches_the_caller_unchanged():
    viz = sv.StageViz(Node(), MEASURED)

    def refuse(*_):
        raise KeyError("the planner's own")

    planner = types.SimpleNamespace(cached=0, leg=refuse, _ask=refuse)
    viz.watch_planner(planner)
    with pytest.raises(KeyError, match="the planner's own"):
        planner.leg(types.SimpleNamespace(label="a", pos=None, path="door"), None)
    with pytest.raises(KeyError, match="the planner's own"):
        planner._ask(lambda: None, "a")  # noqa: SLF001


def test_a_full_queue_drops_the_oldest_and_counts_it():
    node = Node()
    viz = sv.StageViz(node, MEASURED)
    viz.begin(types.SimpleNamespace(get_state=lambda: dict(STATE)), types.SimpleNamespace(LAST_PLAN=None))
    assert viz.settle()
    node.entered.clear()
    node.block.clear()
    viz.on_world([BOX], "closed")  # the view thread sticks in a publish (this one's, or a 5 Hz read's)
    assert node.entered.wait(2.0)
    t0 = time.monotonic()
    for i in range(sv.QUEUE_MAX + 50):
        viz.on_say(f"line {i}")
    assert time.monotonic() - t0 < 0.5
    assert len(viz._queue) <= sv.QUEUE_MAX and viz._dropped >= 50
    node.block.set()
    assert viz.settle(5.0)
    dropped = viz._dropped
    viz.end()
    status = json.loads(node.last(sv.TOPIC_STATUS).data)
    assert status["numbers"]["view_dropped"] == dropped
    assert status["last"] == f"line {sv.QUEUE_MAX + 49}"  # the newest lines are the ones kept


def _waiter(viz, name, timeout_s=5.0):
    out = []
    t = threading.Thread(target=lambda: out.append(viz.wait_step(name, timeout_s, lambda: None)))
    t.start()
    time.sleep(0.25)
    return t, out


def test_stale_early_and_wrong_goal_answers_are_ignored():
    node = Node()
    viz = sv.StageViz(node, MEASURED)
    arm, plans = types.SimpleNamespace(get_state=lambda: dict(STATE)), types.SimpleNamespace(LAST_PLAN=None)
    viz.begin(arm, plans)
    old = viz.goal
    node.heard(f"continue look {old}")  # early: before the goal waits anywhere
    t, out = _waiter(viz, "look")
    assert t.is_alive() and not out
    node.heard(viz._waiting["answer"][0])
    t.join(2.0)
    assert out == ["continue"]
    viz.end()
    viz.begin(arm, plans)  # the next goal
    assert viz.goal != old
    node.heard(f"continue look {old}")  # sent late for the goal before, heard before this one waits
    t, out = _waiter(viz, "look")
    for stale in (f"continue look {old}", f"stop look {old}", "stop", "continue look", f"continue search {viz.goal}"):
        node.heard(stale)
    time.sleep(0.4)
    assert t.is_alive() and not out
    assert viz.settle()
    waiting = json.loads(node.last(sv.TOPIC_STATUS).data)["waiting"]
    assert waiting["action_goal"] == viz.goal and waiting["after"] == "look"
    assert waiting["answer"] == [f"continue look {waiting['goal']}", f"stop look {waiting['goal']}"]
    node.heard("noise")  # several answers at once: none overwrites another
    node.heard(waiting["answer"][1])
    node.heard("more noise")
    t.join(2.0)
    assert out == ["stop"]
    assert viz.settle() and json.loads(node.last(sv.TOPIC_STATUS).data)["waiting"] is None


def test_a_wait_does_not_end_on_a_view_error_or_a_blocked_publisher():
    for fault in ("raise", "block"):
        node = Node()
        viz = sv.StageViz(node, MEASURED)
        node.fail = fault == "raise"
        if fault == "block":
            node.block.clear()
        node.get_logger = lambda: 1 / 0  # and the node's logger is gone too
        t, out = _waiter(viz, "approach")
        time.sleep(0.5)
        assert t.is_alive() and not out, fault
        node.heard(viz._waiting["answer"][0])
        t.join(2.0)
        assert out == ["continue"], fault
        assert viz.wait_step("approach", 0.3, lambda: None) == "timeout"
        node.block.set()

    def cancelled():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):  # the action's checkpoint: a cancel ends the wait
        viz.wait_step("search", 5.0, cancelled)


# -- the node's gate ------------------------------------------------------------------------------------------------


def _node():
    sys.modules.setdefault("open3d", types.ModuleType("open3d"))  # the test image has no point-cloud library
    from fridge import node

    return node


def _engine(**cfg):
    node = _node()
    tuning = (node.shared_open.GRASP_X_ADJUST, node.constants.PULL_GAINS, node.constants.PULL_PATH_TOL_RAD)
    return types.SimpleNamespace(
        _open_tuning=dict.fromkeys(("hook", "push"), tuning),
        cfg={"allow_execute": True, **cfg},
        mock=False,
        _fk=object(),
        _stage=Mock(),
        _step_open_phase=Mock(),
        _planner_world=lambda: types.SimpleNamespace(),
        arm=Mock(),
    )


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 0.0, -5.0])
def test_step_timeout_must_be_finite_and_positive(bad):
    node = _node()
    engine = _engine()
    params = {"execute": True, "base_moves": False, "stop_after": ["look"], "step_timeout_s": bad}
    with pytest.raises(node.EngineError, match="step_timeout_s"):
        node.Capability._execute_action(engine, "open", params, types.SimpleNamespace(checkpoint=lambda: None))
    assert not engine.arm.mock_calls and not engine._stage.mock_calls


class _Reached(Exception):
    pass


def _to_first_progress(monkeypatch, params):
    """Run the node's goal set-up as far as its first progress message. Returns (that message, the planner)."""
    node = _node()
    made = []

    def planner(*args, **kwargs):
        made.append(types.SimpleNamespace())
        return made[-1]

    monkeypatch.setattr(node, "Planner", planner)
    monkeypatch.setattr(node, "WristCamera", Mock())
    monkeypatch.setattr(node.shared_open, "configure", Mock())
    engine = _engine(camera_frame="", detect_camera="scene", sam3_prompts=[], sam3_threshold=0.5)
    engine.detect_topics, engine.sam3, engine.base = (), None, None
    engine.get_logger = lambda: types.SimpleNamespace(info=lambda *_: None)
    said = []

    def progress(_action, _pct, message):
        said.append(message)
        raise _Reached

    ctx = types.SimpleNamespace(checkpoint=lambda: None, progress=progress)
    try:
        with pytest.raises(_Reached):
            node.Capability._execute_action(engine, "open", params, ctx)
    finally:
        node.dc.set_output(None)
        node.dc.set_camera(None)
    return said[0], made[0]


def test_a_dry_goal_says_which_stops_it_cannot_make(monkeypatch):
    message, _ = _to_first_progress(monkeypatch, {"execute": False, "stop_after": ["look", "search", "approach"]})
    assert "no stop after ['approach', 'search']" in message and "only stop after look" in message
    message, _ = _to_first_progress(monkeypatch, {"execute": False, "stop_after": ["look"]})
    assert message == "dry run"


def test_the_stops_that_do_not_hold_keep_the_empty_close_release(monkeypatch):
    params = {"execute": True, "base_moves": False, "stop_after": ["look", "search", "approach"]}
    _, planner = _to_first_progress(monkeypatch, params)
    assert planner.hold_on_failure is False and planner.confirm_phase is not None
    _, planner = _to_first_progress(monkeypatch, {"execute": False, "stop_after": ["all"]})
    assert planner.hold_on_failure is True
    from pathlib import Path

    source = (Path(__file__).parents[1] / "fridge/open_door.py").read_text()
    assert 'confirm_grasp(ai, hold_on_failure=getattr(planner, "hold_on_failure", True))' in source


def test_the_approach_stops_way_out_is_the_checked_back_off_not_go_to_start():
    _, holding, way_out = sv.STOPS["approach"]
    assert not holding and "release_only true" in way_out and "NOT go_to_start" in way_out
