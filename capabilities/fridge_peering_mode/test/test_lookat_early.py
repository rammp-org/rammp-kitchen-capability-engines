"""The kept look-at sent at the front's capture (lookat_early.py): sent from the kept start only,
body-checked first; the scan waits it out when the measured front agrees, holds it, takes the arm
back to its start and runs the full look-at when it disagrees; a hold stops the driver's
trajectory where it is. test_lookat_cache's fakes."""

import threading
import time

import numpy as np
import test_lookat as tl
import test_lookat_cache as tc
from fridge_peering_mode import lookat_early as le
from fridge_peering_mode import move_guard as mg
from test_lookat_cache import world  # noqa: F401 -- the fixture
from test_shelf_view import FRONT

CFG = {
    **tl.CFG,
    **tc.BOX_CFG,
    "lookat_early": True,
    "lookat_cache": True,
    "approach_enabled": True,
    "lookat_home_tol_deg": 3.0,
    "lookat_joint_speed_rad_s": 0.0,
}


class HeldArm(tl.FakeArm):
    """A move sent with a monitor runs until the monitor stops it, then stands half way."""

    def execute_joint_trajectory(self, names, points, speed_scale=1.0, feedback=None,
                                 monitor=None, **kw):  # fmt: skip
        if monitor is None:
            return super().execute_joint_trajectory(names, points, speed_scale, feedback, **kw)
        points = list(points)
        deadline = time.monotonic() + 5.0
        while not monitor():
            assert time.monotonic() < deadline, "never held"
            time.sleep(0.001)
        q0, q1 = np.asarray(points[0][1], float), np.asarray(points[-1][1], float)
        self.events.append(("execute", speed_scale, q0, (q0 + q1) / 2))
        self.q = (q0 + q1) / 2
        return tl.types.SimpleNamespace(error_code=0, error_string="")


def early_for(w, cfg=CFG, cancelled=lambda: False):
    log = tl.Log()
    arm = mg.GuardedArm(w.raw, mg.MoveGuard(log, w.body))
    e, why = le.make(cfg, w.cache, arm, list("1234567"), lambda: w.raw.T[:3, 3], log, cancelled)
    return e, why, log


def session(w, early, **kw):
    v, log = tc.session(w, **kw)
    v._early = early
    return v, log


def test_sent_at_the_capture_and_waited_out_when_the_front_agrees(world):  # noqa: F811
    w = world
    tc.first_lookat(w)
    n_plans, n_exec = len(tc.plans(w)), len(w.raw.executes())
    e, why, elog = early_for(w)
    assert why == "" and e is not None
    e.fire(123)
    assert e.decided() == "running" or e.state == "done"
    v, log = session(w, e)
    v._scan_lookat()
    assert e.state == "done"
    assert w.ranks == [] and len(tc.plans(w)) == n_plans  # nothing ranked, nothing planned
    assert len(w.raw.executes()) == n_exec + 1  # the early's, and nothing sent by the scan
    assert np.allclose(w.raw.q, tl.Q0 + tc.J2_TURN)
    assert w.body.calls == [len(w.cache.entry.plan.q)]  # once, before it was sent
    assert any("sent at the front's capture" in m for m in elog.lines)
    assert any("the measured front agrees" in m for m in log.lines)
    assert v._lookat_plan is w.cache.entry.plan and w.cache.entry.uses == 1


def test_a_disagreeing_front_holds_it_then_back_to_its_start_and_the_full_look_at(world):  # noqa: F811
    w = world
    w.raw = HeldArm()
    tc.first_lookat(w)
    n_exec = len(w.raw.executes())
    e, _, _ = early_for(w)
    e.fire()
    assert e.decided() == "running"
    front = {**FRONT, "origin": np.asarray(FRONT["origin"], dtype=float) + [0.03, 0.0, 0.0]}
    v, log = session(w, e, front=front)
    v._scan_lookat()
    assert e.state == "held" and "the fridge's boxes changed" in e.why
    sent = w.raw.executes()[n_exec:]
    assert len(sent) == 3  # held half way, back to its start, the full look-at
    assert np.allclose(sent[0][3], tl.Q0 + tc.J2_TURN / 2)
    assert np.allclose(sent[1][3], tl.Q0)
    assert np.allclose(sent[2][2], tl.Q0) and w.ranks  # planned afresh from the start
    assert any("held (the measured front disagrees" in m for m in log.lines)
    assert any("move [plan] look-at: back to its start (held)" in m for m in log.lines)


def test_a_hold_stops_the_trajectory_where_it_is(world):  # noqa: F811
    w = world
    w.raw = HeldArm()
    tc.first_lookat(w)
    e, _, _ = early_for(w)
    e.fire()
    assert e.decided() == "running" and e.sent
    e.hold("the run ended")
    assert e.wait() == "held" and np.allclose(w.raw.q, tl.Q0 + tc.J2_TURN / 2)


def test_a_cancel_stops_it(world):  # noqa: F811
    w = world
    w.raw = HeldArm()
    tc.first_lookat(w)
    flag = threading.Event()
    e, _, _ = early_for(w, cancelled=flag.is_set)
    e.fire()
    assert e.decided() == "running"
    flag.set()
    assert e.wait() == "held"


def test_a_path_the_guard_refuses_is_not_sent_and_the_scan_goes_on_as_before(world):  # noqa: F811
    w = world
    tc.first_lookat(w)
    n_exec = len(w.raw.executes())
    w.body.refuse = True
    e, _, elog = early_for(w)
    e.fire()
    assert e.decided() == "not sent" and not e.sent and len(w.raw.executes()) == n_exec
    assert any("not sent (the move guard refuses its path" in m for m in elog.lines)
    v, log = session(w, e)
    v._scan_lookat()  # the session's own check passes now: the kept plan sent by the scan
    assert len(w.raw.executes()) == n_exec + 1 and w.ranks == []
    assert any("the kept plan (candidate 0" in m for m in log.lines)


def test_nothing_early_without_a_kept_look_at_its_start_or_the_param(world):  # noqa: F811
    w = world
    assert early_for(w)[1] == "no look-at kept (the node's first look-at)"
    tc.first_lookat(w)
    assert early_for(w, {**CFG, "lookat_early": False})[1] == "lookat_early off"
    assert early_for(w, {**CFG, "scan_mode": "views"})[1] == 'scan_mode not "lookat"'
    w.raw.q = tl.Q0 + np.r_[0.0, 0.04, 0, 0, 0, 0, 0]
    assert "the arm is 2.3 deg from its start" in early_for(w)[1]


def test_the_quick_check_compares_the_boxes():
    e = le.Early.__new__(le.Early)
    box = dict(name="a", position=[0.0, 0.0, 0.0], rpy_deg=[0.0, 0.0, 0.0], dims=[0.2, 0.2, 0.2])
    e.entry = tl.types.SimpleNamespace(boxes=[box])
    assert e.quick_check([box], 0.01) == ""
    moved = {**box, "position": [0.02, 0.0, 0.0]}
    why = e.quick_check([moved], 0.01)
    assert why == "the fridge's boxes changed (a moved 2.0 cm; at most 1.0)"
