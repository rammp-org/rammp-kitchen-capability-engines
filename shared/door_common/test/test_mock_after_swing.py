"""door_common.open_door's mock after-swing override (`MOCK_AFTER_SWING`): a mock run can force the plan/gate
stage's result (the reconfiguration check and whatever the capability chains after it, e.g. push-open plannability)
to pass or fail, without the real geometry needing to agree with every one of those checks -- the UI shows the same
panel either way, so one pass/fail knob is enough to exercise it both ways.

    uv run --no-project --with pytest --with numpy --with scipy python3 -m pytest -q shared/door_common/test
"""

from door_common import open_door


class _FakeAfterSwing:
    """Counts calls, so a test can tell whether the real check ran or was skipped."""

    def __init__(self, result=(True, "real check ran")):
        self.calls = 0
        self.result = result

    def check(self, scene, rb, geom, cand, explain):
        self.calls += 1
        return self.result


def test_no_override_runs_the_real_check(monkeypatch):
    monkeypatch.setattr(open_door, "MOCK_AFTER_SWING", None)
    inner = _FakeAfterSwing((True, "real check ran"))
    ok, msg = open_door._after_swing_result(inner, None, None, None, {}, True, force=True)
    assert inner.calls == 1
    assert (ok, msg) == (True, "real check ran")


def test_force_true_skips_the_real_check_and_reports_pass(monkeypatch):
    monkeypatch.setattr(open_door, "MOCK_AFTER_SWING", True)
    inner = _FakeAfterSwing()
    ok, msg = open_door._after_swing_result(inner, None, None, None, {}, True, force=True)
    assert inner.calls == 0  # never touched scene/rb/the real planner
    assert ok is True
    assert "forced to pass" in msg


def test_force_false_skips_the_real_check_and_reports_fail(monkeypatch):
    monkeypatch.setattr(open_door, "MOCK_AFTER_SWING", False)
    inner = _FakeAfterSwing()
    ok, msg = open_door._after_swing_result(inner, None, None, None, {}, True, force=True)
    assert inner.calls == 0
    assert ok is False
    assert "forced to fail" in msg


def test_override_set_but_not_forced_still_runs_the_real_check(monkeypatch):
    """quick re-plans (_placement_advice) pass force=False even when MOCK_AFTER_SWING is set: the advice stays real."""
    monkeypatch.setattr(open_door, "MOCK_AFTER_SWING", True)
    inner = _FakeAfterSwing((False, "a real refusal"))
    ok, msg = open_door._after_swing_result(inner, None, None, None, {}, True, force=False)
    assert inner.calls == 1
    assert (ok, msg) == (False, "a real refusal")
