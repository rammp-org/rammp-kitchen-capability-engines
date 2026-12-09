"""The open's waits cut (rammp-deployments#261): closed jaws open while the approach runs
(open_jaws_on_approach), stopping the arm short of the bar if they are not open in time; the way
to the home preset planned while the arm backs off (open_hook_home_ahead), go_to_preset otherwise;
each look's handle fit in a forked child (detect_fork_fit), its words and the detector's state
brought back; and an action's error naming the driver's latched contact stop, which only an
operator clears."""

import importlib.util
import os
import sys
import threading
import time
import types
from unittest.mock import MagicMock

import numpy as np
import pytest
from fridge_hook import constants as F
from fridge_hook import open_door, planning
from fridge_hook._door import common as dc
from fridge_hook._door import open_door as shared
from fridge_hook_fake import Plan, fridge  # noqa: F401 -- fridge: the fixture

# -- the jaws open on the way in -------------------------------------------------------------------


def _approach(arm, planner, run_in=0.08):
    """A joined approach as the open's: a free leg to the line-up, then straight in `run_in` (m)."""
    p, quat = arm.fk.pose(arm.q)
    lineup = np.asarray(p) + [0.04, 0.0, 0.0]
    goals = [
        planning.free(lineup, quat, "line up", []),
        planning.line(lineup + [run_in, 0.0, 0.0], quat, "straight in", []),
    ]
    motion, why = planner.motion(goals, arm.q)
    assert motion is not None, why
    return planner.join(motion, [])


def _monitored(arm, polls=20, poll_s=0.01):
    """execute_joint_trajectory that polls the motion's monitor as the driver's wait does, stopping
    (PREEMPTED) when it says so."""
    run = arm.execute_joint_trajectory

    def execute(names, points, monitor=None, **kw):
        for _ in range(polls):
            if monitor is not None and monitor():
                return types.SimpleNamespace(
                    error_code=-6, error_string="", final_error=np.zeros(7)
                )
            time.sleep(poll_s)
        return run(names, points, **kw)

    return execute


def test_closed_jaws_open_while_the_approach_runs(fridge, monkeypatch):  # noqa: F811
    arm, planner, _ = fridge
    arm.gripper_pos = 0.96
    approach = _approach(arm, planner)
    on_the_way = open_door.JawsOnTheWay.of(arm, planner, approach)
    assert on_the_way is not None
    assert 0.0 < on_the_way.open_by_s < approach.duration  # inside the straight-in, not at its end
    assert on_the_way.open_by_s > planner.passes(approach, 0)  # after the line-up
    assert on_the_way.run() is True
    assert arm.grips == [(0.0, None, F.GRIP_OPEN_SPEED)]
    assert arm.gripper_pos <= 0.2


def test_jaws_not_open_in_time_stop_the_arm_short_of_the_bar(fridge, monkeypatch):  # noqa: F811
    arm, planner, _ = fridge
    arm.gripper_pos = 0.96
    approach = _approach(arm, planner)
    released = threading.Event()

    def slow_gripper(position, timeout_s=4.0, force=None, *, speed=None):
        released.wait(2.0)  # the jaws still closed while the arm comes in
        arm.gripper_pos = 0.0
        return True

    monkeypatch.setattr(arm, "gripper", slow_gripper)
    monkeypatch.setattr(arm, "execute_joint_trajectory", _monitored(arm))
    on_the_way = open_door.JawsOnTheWay(arm, planner, approach, 0.0)  # due at once
    q0 = arm.q.copy()
    threading.Timer(0.1, released.set).start()
    with pytest.raises(dc.Refused, match="not open 6 cm before the grasp .* stopped short"):
        on_the_way.run()
    assert np.allclose(arm.q, q0)  # the arm stopped: the trajectory was not run through
    assert planner.last_motion_stop["driver_code"] == -6


def test_jaws_that_do_not_open_refuse_before_the_close(fridge, monkeypatch):  # noqa: F811
    arm, planner, _ = fridge
    arm.gripper_pos = 0.96
    approach = _approach(arm, planner)
    monkeypatch.setattr(arm, "gripper", lambda *a, **k: False)
    monkeypatch.setattr(
        open_door.JawsOnTheWay, "jaws", lambda self: (0.0, True)
    )  # read open only after the run
    with pytest.raises(dc.Refused, match="did not open on the approach"):
        open_door.JawsOnTheWay(arm, planner, approach, 1e6).run()


def test_a_cancel_during_the_approach_still_ends_the_jaws_order(fridge, monkeypatch):  # noqa: F811
    arm, planner, _ = fridge
    arm.gripper_pos = 0.96
    approach = _approach(arm, planner)
    ended = []

    def gripper(position, timeout_s=4.0, force=None, *, speed=None):
        time.sleep(0.1)
        ended.append(position)
        arm.gripper_pos = 0.0
        return True

    def cancelled(*a, **k):
        raise KeyboardInterrupt  # the action's cancel, as the arm raises it

    monkeypatch.setattr(arm, "gripper", gripper)
    monkeypatch.setattr(arm, "execute_joint_trajectory", cancelled)
    with pytest.raises(KeyboardInterrupt):
        open_door.JawsOnTheWay(arm, planner, approach, 1e6).run()
    assert ended == [0.0]  # waited for: no gripper thread outlives the action


@pytest.mark.parametrize("run_in", [0.05, None])
def test_no_straight_in_long_enough_opens_them_first(fridge, run_in):  # noqa: F811
    arm, planner, _ = fridge
    if run_in is None:
        p, quat = arm.fk.pose(arm.q)
        motion, _ = planner.motion(
            [planning.free(np.asarray(p) + [0.05, 0, 0], quat, "x", [])], arm.q
        )
        approach = planner.join(motion, [])
    else:
        approach = _approach(arm, planner, run_in)
    assert open_door.JawsOnTheWay.of(arm, planner, approach) is None


# -- the way home planned during the back-off ------------------------------------------------------


class _Model:
    def cabinet(self):
        return []

    def no_handle(self, deg):
        name = f"door at {deg:g}"
        box = {"position": [1.5, 0.0, 0.0], "rpy_deg": [0.0, 0.0, 0.0], "dims": [0.1] * 3}
        return [dict(box, name=name)]


def _home(arm):
    return list(np.asarray(arm.q) + np.radians([10, -5, 0, 5, 0, 5, 0]))


def test_the_way_home_is_planned_while_the_arm_backs_off(fridge, monkeypatch):  # noqa: F811
    arm, planner, _ = fridge
    monkeypatch.setattr(open_door, "HOOK_HOME_PRESET", "home")
    monkeypatch.setattr(
        open_door, "PRESET_JOINTS", lambda name: _home(arm) if name == "home" else None
    )
    home = open_door.HomeAhead(planner, _Model(), 90.0, arm.q)
    motion = home.take(arm)
    assert motion is not None and motion.joined is not None
    assert np.allclose(motion.q_end, _home(arm))
    assert arm.worlds[-1][0]["name"] == "door at 90"  # asked in the open door's world, no handle
    assert planner.run(motion, "preset home")


def test_the_arm_off_the_back_offs_end_plans_home_again(fridge, monkeypatch):  # noqa: F811
    arm, planner, _ = fridge
    monkeypatch.setattr(open_door, "HOOK_HOME_PRESET", "home")
    monkeypatch.setattr(open_door, "PRESET_JOINTS", lambda name: _home(arm))
    home = open_door.HomeAhead(planner, _Model(), 90.0, arm.q)
    arm.q = arm.q + np.radians([0, 0, 0, 0, 2, 0, 0])
    assert home.take(arm) is None


@pytest.mark.parametrize("why", ["no joints", "no plan", "no answer"])
def test_without_a_plan_ahead_go_to_preset_does_it(fridge, monkeypatch, why):  # noqa: F811
    arm, planner, _ = fridge
    monkeypatch.setattr(open_door, "HOOK_HOME_PRESET", "home")

    def joints(name):
        if why == "no answer":
            raise RuntimeError("the arm node's parameter service failed")
        return None if why == "no joints" else _home(arm)

    monkeypatch.setattr(open_door, "PRESET_JOINTS", joints)
    monkeypatch.setattr(
        arm, "plan_to_joints", lambda *a, **k: Plan(False, "MotionGenStatus.IK_FAIL")
    )
    home = open_door.HomeAhead(planner, _Model(), 90.0, arm.q)
    assert home.take(arm) is None
    said = {"no joints": "no joints", "no plan": "IK_FAIL", "no answer": "parameter service failed"}
    assert said[why] in home.message


@pytest.mark.parametrize("ahead", [True, False])
def test_the_back_off_goes_home_by_the_plan_made_during_it(fridge, monkeypatch, ahead):  # noqa: F811
    arm, planner, _ = fridge
    presets, target = [], _home(arm)
    arm.go_to_preset = lambda name: presets.append(name) or True
    monkeypatch.setattr(open_door, "HOOK_HOME_PRESET", "home")
    monkeypatch.setattr(open_door, "PRESET_JOINTS", (lambda name: target) if ahead else None)
    monkeypatch.setattr(open_door, "load_door", lambda: {"door_open_deg": 94.0})
    monkeypatch.setattr(open_door, "FridgeModel", lambda door: _Model())
    p, quat = arm.fk.pose(arm.q)
    back_off = open_door.HookBackOff()
    back_off.motion, _ = planner.motion(
        [planning.free(np.asarray(p) - [0.05, 0, 0], quat, "back off", [])], arm.q
    )
    assert back_off.execute(arm, planner)
    if (
        ahead
    ):  # the arm ran the plan made during the back-off, to the arm node's joints for the preset
        assert presets == [] and np.allclose(arm.q, target)
    else:
        assert presets == ["home"]


@pytest.mark.parametrize("ahead", [True, False])
def test_the_way_home_runs_at_the_approachs_speed(fridge, monkeypatch, ahead):  # noqa: F811
    # 2026-12-09 on the chair: home at 0.21 took 7.0 s, the approach 4.6 s at 1.0
    arm, planner, _ = fridge
    presets, joins, target = [], [], _home(arm)
    arm.go_to_preset = lambda name, **kw: presets.append((name, kw)) or True
    join = planner.join
    monkeypatch.setattr(
        planner,
        "join",
        lambda motion, world, label="blend", speed=None: joins.append((label, speed))
        or join(motion, world, label, speed),
    )
    monkeypatch.setattr(open_door, "HOOK_HOME_PRESET", "home")
    monkeypatch.setattr(open_door, "PRESET_JOINTS", (lambda name: target) if ahead else None)
    monkeypatch.setattr(open_door, "load_door", lambda: {"door_open_deg": 94.0})
    monkeypatch.setattr(open_door, "FridgeModel", lambda door: _Model())
    p, quat = arm.fk.pose(arm.q)
    back_off = open_door.HookBackOff()
    back_off.home_speed = 1.0
    back_off.motion, _ = planner.motion(
        [planning.free(np.asarray(p) - [0.05, 0, 0], quat, "back off", [])], arm.q
    )
    assert back_off.execute(arm, planner)
    if ahead:
        assert (open_door.HomeAhead.WORLD, 1.0) in joins and presets == []
    else:
        assert presets == [("home", {"speed_scale": 1.0})]
    assert joins[0] == ("blend", None)  # the back-off off the bar keeps its own speed


# -- the handle fit in a forked child --------------------------------------------------------------


class _Detector:
    """A detector as door_normal's: detect_instances says a line and leaves its state on itself."""

    def __init__(self, fail_in_child_of=None):
        self.last_miss, self.last_door_normal, self.fail_in_child_of = "", None, fail_in_child_of

    def detect_instances(self, instances, frame):
        if self.fail_in_child_of is not None and os.getpid() != self.fail_in_child_of:
            raise RuntimeError("a lock held at the fork")
        dc.say(f"  selected SAM 3 'handle' 0.91 after fitting {len(instances)} proposal(s)")
        self.last_door_normal = ("fit", os.getpid())
        self.last_miss = ""
        return {"handle": np.array([0.77, -0.15, 0.33]), "pid": os.getpid()}, frame["depth_mm"] > 0


def _fit(monkeypatch, detector, fork):
    monkeypatch.setattr(shared, "FORK_FIT", fork)
    lines = []
    dc.set_output(lines.append)
    try:
        det, mask = shared._fit(detector, [(0.9, None, "handle")], {"depth_mm": np.arange(4.0)})
    finally:
        dc.set_output(None)
    return det, mask, lines


def test_a_forked_fit_brings_back_its_words_and_the_detectors_state(monkeypatch):
    detector = _Detector()
    det, mask, lines = _fit(monkeypatch, detector, True)
    assert det["pid"] != os.getpid()  # fitted in the child
    assert np.allclose(det["handle"], [0.77, -0.15, 0.33]) and mask.tolist() == [
        False,
        True,
        True,
        True,
    ]
    assert detector.last_door_normal == (
        "fit",
        det["pid"],
    )  # LOOK_HOOK and the refusal read it here
    assert lines == ["  selected SAM 3 'handle' 0.91 after fitting 1 proposal(s)"]


def test_a_fit_the_child_cannot_answer_runs_here(monkeypatch):
    detector = _Detector(fail_in_child_of=os.getpid())
    det, _, lines = _fit(monkeypatch, detector, True)
    assert det["pid"] == os.getpid()
    assert lines[0].startswith("  handle fit in the node (the child raised RuntimeError")


def test_a_fit_that_does_not_answer_in_time_runs_here(monkeypatch):
    monkeypatch.setattr(shared, "FIT_TIMEOUT_S", 0.2)
    parent = os.getpid()

    class Stuck(_Detector):
        def detect_instances(self, instances, frame):
            if os.getpid() != parent:
                time.sleep(30)
            return super().detect_instances(instances, frame)

    t0 = time.monotonic()
    det, _, lines = _fit(monkeypatch, Stuck(), True)
    assert det["pid"] == parent and time.monotonic() - t0 < 2.0
    assert "no answer in 0.2 s" in lines[0]


def test_without_detect_fork_fit_the_fit_runs_here(monkeypatch):
    det, _, lines = _fit(monkeypatch, _Detector(), False)
    assert det["pid"] == os.getpid() and len(lines) == 1


def test_a_cancel_while_the_child_fits_stops_the_look(monkeypatch):
    class Stop(Exception):
        pass

    def checkpoint():
        raise Stop

    parent = os.getpid()

    class Slow(_Detector):
        def detect_instances(self, instances, frame):
            if os.getpid() != parent:
                time.sleep(5)
            return super().detect_instances(instances, frame)

    monkeypatch.setattr(shared, "CHECKPOINT", checkpoint)
    t0 = time.monotonic()
    with pytest.raises(Stop):
        _fit(monkeypatch, Slow(), True)
    assert time.monotonic() - t0 < 1.0


@pytest.fixture
def node(monkeypatch):
    """fridge_hook.node, without open3d / message_filters where the image has none (its
    perception imports them; nothing here uses the camera), as test_fridge_hook_ui's fixture."""
    for name in ("open3d", "message_filters"):
        if importlib.util.find_spec(name) is None:
            monkeypatch.setitem(sys.modules, name, MagicMock())
    from fridge_hook import node

    return node


# -- the driver's latched contact stop, named in the error -----------------------------------------


def _status(name, level, message):
    return types.SimpleNamespace(name=name, level=level, message=message)


LATCHED = (
    "stopped on contact: joint 5, |r| = 6.03 N·m > θ = 6.00 N·m at the trip (profile now default); "
    "call /clear_faults"
)


@pytest.mark.parametrize(
    "statuses, said",
    [
        ([_status("kinova_gen3_node: Contact detection", 2, LATCHED)], LATCHED),
        ([_status("kinova_gen3_node: Contact detection", 0, "armed (default)")], ""),
        ([_status("kinova_gen3_node: Connection", 2, "lost")], ""),
    ],
)
def test_a_latched_contact_stop_is_named(monkeypatch, statuses, said, node):
    monkeypatch.setattr(node, "CONTACT_LATCH_WAIT_S", 0.1)
    arm = types.SimpleNamespace(diagnostics=lambda: types.SimpleNamespace(status=statuses))
    latch = node.Capability._contact_latch(types.SimpleNamespace(arm=arm))
    assert latch == said
    words = node.Capability._latch_words(latch)
    if said:
        assert "latched a contact stop" in words and "/clear_faults" in words and LATCHED in words
    else:
        assert words == ""


def test_a_latch_published_after_the_stop_is_waited_for(monkeypatch, node):
    monkeypatch.setattr(node, "CONTACT_LATCH_WAIT_S", 1.0)
    t0 = time.monotonic()

    def diagnostics():
        if time.monotonic() - t0 < 0.3:  # the driver's last status, from before the trip
            return types.SimpleNamespace(
                status=[_status("kinova_gen3_node: Contact detection", 0, "armed")]
            )
        return types.SimpleNamespace(
            status=[_status("kinova_gen3_node: Contact detection", 2, LATCHED)]
        )

    latch = node.Capability._contact_latch(
        types.SimpleNamespace(arm=types.SimpleNamespace(diagnostics=diagnostics))
    )
    assert latch == LATCHED and time.monotonic() - t0 < 0.8


def test_no_diagnostics_adds_nothing(monkeypatch, node):
    monkeypatch.setattr(node, "CONTACT_LATCH_WAIT_S", 0.05)

    def stale():
        raise RuntimeError("/diagnostics is stale")

    arm = types.SimpleNamespace(diagnostics=stale)
    assert node.Capability._contact_latch(types.SimpleNamespace(arm=arm)) == ""


# -- the preset's joints, from the arm node --------------------------------------------------------


class _Future:
    def __init__(self, values):
        self.values = values

    def done(self):
        return True

    def result(self):
        return types.SimpleNamespace(values=self.values)

    def cancel(self):
        pass


def _client(values, ready=True):
    asked = []
    client = types.SimpleNamespace(
        wait_for_service=lambda timeout_sec: ready,
        call_async=lambda request: asked.append(list(request.names)) or _Future(values),
        asked=asked,
    )
    return client


def test_the_presets_joints_come_from_the_arm_node(monkeypatch, node):
    from rcl_interfaces.msg import ParameterType

    home = [0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785]  # gen_1_5's presets.home
    value = types.SimpleNamespace(
        type=ParameterType.PARAMETER_DOUBLE_ARRAY, double_array_value=home
    )
    me = types.SimpleNamespace(_presets={}, _preset_client=_client([value]))
    assert node.Capability._preset_joints(me, "home") == home
    assert me._preset_client.asked == [["presets.home"]]
    assert (
        node.Capability._preset_joints(me, "home") == home
    )  # once: the driver reads them at its start
    assert len(me._preset_client.asked) == 1


@pytest.mark.parametrize("case", ["not set", "no service", "six joints"])
def test_no_preset_joints_from_the_arm_node_is_none(monkeypatch, case, node):
    from rcl_interfaces.msg import ParameterType

    monkeypatch.setattr(node, "PRESET_WAIT_S", 0.05)
    if case == "not set":
        values = [
            types.SimpleNamespace(type=ParameterType.PARAMETER_NOT_SET, double_array_value=[])
        ]
    else:
        values = [
            types.SimpleNamespace(
                type=ParameterType.PARAMETER_DOUBLE_ARRAY, double_array_value=[0.0] * 6
            )
        ]
    me = types.SimpleNamespace(
        _presets={}, _preset_client=_client(values, ready=case != "no service")
    )
    said = []
    monkeypatch.setattr(dc, "say", said.append)
    assert node.Capability._preset_joints(me, "home") is None
    assert me._presets == {}
