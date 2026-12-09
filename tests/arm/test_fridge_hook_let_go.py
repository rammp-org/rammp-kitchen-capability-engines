"""open_hook_let_go: a hook open that fails after its jaws closed on the bar lets go of the
handle and backs off (release_only's release and back-off) before the failure is reported. Not
before the grasp, not after a stop or cancel, not after an arm fault, not in step-through."""

import types

import pytest
from fridge_hook import open_door
from fridge_hook._door.common import Refused

from capability_engine import Cancelled
from capability_engine.driver_state import EStopped

GRIP_LOST_FIRM = (
    "GRIP LOST with the door about 8 deg open: the jaws closed from 0.714 to 0.771 (the bar left "
    "them) in the firm pull through the seal. The arm stopped; the jaws are closed on nothing and "
    "the door is free. Check the door, then send the open with release_only true to open the jaws "
    "and back off."
)


@pytest.fixture
def let_go(monkeypatch):
    """execute_or_let_go with execute_open scripted (`run.outcome`: an exception, or what it
    returns; `run.grasps`: whether the jaws closed on the bar first) and release_back_off recorded
    (`run.back_off`: True, False, or a Refused it raises)."""
    run = types.SimpleNamespace(outcome=None, grasps=True, back_off=True, backed=[])

    def execute_open(ai, planner, plan, **kw):
        if run.grasps:
            plan["grasped"] = True
        if isinstance(run.outcome, BaseException):
            raise run.outcome
        return run.outcome

    def release_back_off(ai, planner, execute):
        run.backed.append(execute)
        if isinstance(run.back_off, BaseException):
            raise run.back_off
        return run.back_off

    monkeypatch.setattr(open_door, "execute_open", execute_open)
    monkeypatch.setattr(open_door, "release_back_off", release_back_off)
    monkeypatch.setattr(open_door, "load_door", lambda: {"door_open_deg": 8.1})
    monkeypatch.setattr(open_door, "HOOK_LET_GO", True)
    monkeypatch.setattr(open_door, "LAST_CHECKS", {})
    monkeypatch.setattr(open_door, "say", lambda *a, **k: None)
    plan = {"cand": {"hook": True}}
    run.go = lambda planner=None: open_door.execute_or_let_go(
        object(), planner or types.SimpleNamespace(), plan, fast=True
    )
    run.plan = plan
    return run


def test_a_refusal_after_the_grasp_lets_go_and_backs_off(let_go):
    let_go.outcome = open_door.GripLost(GRIP_LOST_FIRM)
    with pytest.raises(open_door.LetGo) as raised:
        let_go.go()
    assert let_go.backed == [True]
    words = str(raised.value)
    assert words.startswith("GRIP LOST with the door about 8 deg open")
    assert "release_only" not in words  # done already
    assert words.endswith("Then: the hand let go of the handle and the arm backed off it.")
    record = open_door.LAST_CHECKS["let_go"]
    assert record["backed_off"] and record["released"] and record["door_deg"] == 8.1


def test_a_stop_after_the_grasp_lets_go_and_backs_off(let_go):
    let_go.outcome = False  # e.g. the door still held by its seal at the firm pull's stop
    assert let_go.go() is False
    assert let_go.backed == [True]
    assert open_door.LAST_CHECKS["let_go"]["backed_off"]


def test_a_finished_pull_is_left_to_the_back_off_after_it(let_go):
    let_go.outcome = True
    assert let_go.go() is True
    assert let_go.backed == [] and "let_go" not in open_door.LAST_CHECKS


@pytest.mark.parametrize(
    "case",
    ["before the grasp", "off", "standard profile", "step-through", "cancel", "e-stop"],
)
def test_no_let_go(let_go, monkeypatch, case):
    let_go.outcome = Refused("Did not reach the grasp -- ABORT before closing the gripper.")
    planner = None
    if case == "before the grasp":
        let_go.grasps = False
    elif case == "off":
        monkeypatch.setattr(open_door, "HOOK_LET_GO", False)
    elif case == "standard profile":
        let_go.plan["cand"]["hook"] = False
    elif case == "step-through":
        planner = types.SimpleNamespace(confirm_phase=lambda phase: None)
    elif case == "cancel":
        let_go.outcome = Cancelled()
    else:
        let_go.outcome = EStopped("e-stop")
    with pytest.raises(type(let_go.outcome)) as raised:
        let_go.go(planner)
    assert raised.value is let_go.outcome
    assert let_go.backed == [] and "let_go" not in open_door.LAST_CHECKS


@pytest.mark.parametrize(
    "refusal, released",
    [
        ("back-off: no path -- NOT releasing, arm untouched.", False),
        (
            "back-off after the release: no path -- the jaws are open, the arm holds where it is.",
            True,
        ),
        ("the gripper did not open -- the hand is still on the handle.", False),
    ],
)
def test_a_back_off_that_cannot_run_says_what_it_left(let_go, refusal, released):
    let_go.outcome = open_door.GripLost(GRIP_LOST_FIRM)
    let_go.back_off = Refused(refusal)
    with pytest.raises(open_door.LetGo) as raised:
        let_go.go()
    record = open_door.LAST_CHECKS["let_go"]
    assert not record["backed_off"] and record["released"] is released
    assert refusal in str(raised.value)


def test_a_cancel_during_the_let_go_is_not_swallowed(let_go):
    let_go.outcome = open_door.GripLost(GRIP_LOST_FIRM)
    let_go.back_off = Cancelled()
    with pytest.raises(Cancelled):
        let_go.go()


@pytest.fixture
def node(monkeypatch):
    import importlib.util
    import sys
    from unittest.mock import MagicMock

    for name in ("open3d", "message_filters"):
        if importlib.util.find_spec(name) is None:
            monkeypatch.setitem(sys.modules, name, MagicMock())
    from fridge_hook import node

    return node


@pytest.mark.parametrize(
    "backed_off, released, code",
    [(True, True, "let_go"), (False, True, "stopped"), (False, False, "stopped")],
)
def test_the_nodes_error_says_what_the_let_go_did(monkeypatch, node, backed_off, released, code):
    record = dict(
        why="the hook pull stopped with the hand on the handle",
        backed_off=backed_off,
        released=released,
        words="the hand let go of the handle and the arm backed off it.",
    )
    monkeypatch.setattr(node.open_door, "LAST_CHECKS", {"let_go": record})
    cap = types.SimpleNamespace(_latch_words=node.Capability._latch_words)
    error = node.Capability._let_go_error(cap, "open", "the open stopped", "", {})
    assert error.error_code == code and error.recoverable
    assert "Then: the hand let go" in str(error)
    if code == "stopped":
        assert error.payload["possibly_holding"] is not released
    assert node.Capability._let_go_error(cap, "close", "the close stopped", "", {}) is None
    monkeypatch.setattr(node.open_door, "LAST_CHECKS", {})
    assert node.Capability._let_go_error(cap, "open", "the open stopped", "", {}) is None
