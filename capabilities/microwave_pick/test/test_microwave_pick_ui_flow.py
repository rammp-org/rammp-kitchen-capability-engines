"""Pick up from microwave's one-press UI flow off the robot: the node's own methods (built without rclpy's Node
__init__), on capability_ui.RunUI, against a fake ctx that behaves as the engine's (one held UI event, cancel sets a
flag checkpoint() raises on). The engine offers only Pick up from microwave: Grab Tupperware is microwave_grab's."""

import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from capability_engine import Cancelled, EngineError
from capability_ui import panels

from microwave_pick import node as N


def unwrap(message):
    """A panel's message as one line (capability_ui.wrap breaks it into rich-text runs)."""
    return message.replace(f"</>\n<{panels.UI_TEXT_STYLE}>", " ")


class FakeCtx:
    """The engine's ctx as RunUI sees it. A panel with Done is tapped Done at once; a question gets the next of
    `taps`; a retry panel the next of `answers`."""

    def __init__(self, answers=(), taps=()):
        self.answers, self.taps, self.sent = list(answers), list(taps), []
        self._event, self._lock, self._cancelled = None, threading.Lock(), threading.Event()

    def update_user_panel(self, panel_json=None, objects=None, selected_instance_id=None):
        self.sent.append(panel_json)
        ids = [b["button_id"] for b in panel_json.get("buttons", [])]
        if "done" in ids:
            self.tap("done")
        elif self.taps and self.taps[0] in ids and len(ids) > 1:  # a question, not the moving panel's Stop alone
            self.tap(self.taps.pop(0))
        elif "retry" in ids and self.answers:
            self.tap(self.answers.pop(0))
        return True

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
        pass


@pytest.fixture(autouse=True)
def own_cancel(monkeypatch):
    monkeypatch.setattr(N, "cancel_own_run", lambda engine: engine.fake_ctx.cancel())


def make(ctx, checked=False):
    """The node, its steps (execute) succeeding and its back-up check (_back_up: the scene camera, odom) answering
    `checked`."""
    node = N.Capability.__new__(N.Capability)
    node.mock, node.fake_ctx = False, ctx
    node.cfg = {"allow_execute": True}
    node.get_logger = lambda: SimpleNamespace(info=print, error=print, warning=print)
    node.execute = Mock(side_effect=lambda action_id, params, ctx: {"executed": True})
    node._back_up = Mock(return_value=checked)
    node._wrist_feed = Mock(return_value=nullcontext())
    return node


def steps(node):
    return [c.args[0] for c in node.execute.call_args_list]


def test_only_pick_up_from_microwave_is_offered():
    actions = {a.action_id: a for a in N.Capability.actions}
    assert set(actions) == {"pick_ready", "pick_close", N.PICK}
    assert "retrieve" not in actions and "take_out" not in actions  # microwave_grab's
    assert actions[N.PICK].perception_classes == ["microwave"]


def test_asks_reaches_waits_for_grab_then_closes():
    ctx = FakeCtx(taps=["clear", "grab"])
    node = make(ctx)
    assert node._ui_run(ctx) == {"executed": True}
    assert [c.args[:2] for c in node.execute.call_args_list] == [
        ("pick_ready", {"execute": True}),
        ("pick_close", {"execute": True}),
    ]
    messages = [unwrap(p["message"]) for p in ctx.sent]
    assert messages[0] == N.UI_ASK_CLEAR
    assert N.UI_MOVING["pick_ready"] in messages
    asked = messages.index(N.UI_ASK_LINE_UP)
    assert ctx.sent[asked]["buttons"] == [N.GRAB_NOW, panels.STOP]
    assert messages[-1] == N.UI_DONE
    node._wrist_feed.assert_called_once()


def test_without_allow_execute_nothing_runs():
    ctx = FakeCtx(taps=["clear", "grab"])
    node = make(ctx)
    node.cfg["allow_execute"] = False
    with pytest.raises(EngineError):
        node._ui_run(ctx)
    node.execute.assert_not_called()
    node._back_up.assert_not_called()


def test_stop_at_path_is_clear_moves_nothing():
    ctx = FakeCtx(taps=["stop"])
    node = make(ctx)
    with pytest.raises(Cancelled):
        node._ui_run(ctx)
    node.execute.assert_not_called()


def test_stop_while_lining_up_says_the_hand_is_out_open():
    ctx = FakeCtx(taps=["clear", "stop"])
    node = make(ctx)
    with pytest.raises(Cancelled):
        node._ui_run(ctx)
    assert steps(node) == ["pick_ready"]  # never closed
    last = ctx.sent[-1]
    assert last["title"].endswith(": stopped")
    assert N.UI_OPEN_FRONT in unwrap(last["message"])


def test_a_refused_close_is_shown_not_offered_again():
    ctx = FakeCtx(taps=["clear", "grab"], answers=["retry"])
    node = make(ctx)
    node.execute.side_effect = [
        {"executed": True},
        EngineError("refused", "the arm is 9 deg from the microwave pick pose (at most 4)", True),
    ]
    with pytest.raises(EngineError):
        node._ui_run(ctx)
    assert steps(node) == ["pick_ready", "pick_close"]
    assert not any(b["button_id"] == "retry" for p in ctx.sent for b in p.get("buttons", []))


def test_a_refused_reach_is_offered_again():
    ctx = FakeCtx(taps=["clear", "grab"], answers=["retry"])
    node = make(ctx)
    node.execute.side_effect = [
        EngineError("refused", "cuRobo refused: no plan", True),
        {"executed": True},
        {"executed": True},
    ]
    assert node._ui_run(ctx) == {"executed": True}
    assert steps(node) == ["pick_ready", "pick_ready", "pick_close"]


def test_after_backing_up_reach_out_is_the_go_ahead():
    ctx = FakeCtx(taps=["grab"])
    node = make(ctx, checked=True)
    assert node._ui_run(ctx) == {"executed": True}
    assert not any(unwrap(p["message"]).endswith(N.UI_ASK_CLEAR) for p in ctx.sent)  # not asked again
    assert steps(node) == ["pick_ready", "pick_close"]


def test_unseen_the_driver_is_told_to_check_the_distance():
    ctx = FakeCtx(taps=["clear", "grab"])
    node = make(ctx, checked=None)
    node._ui_run(ctx)
    assert unwrap(ctx.sent[0]["message"]) == f"{N.UI_UNSEEN} {N.UI_ASK_CLEAR}"
