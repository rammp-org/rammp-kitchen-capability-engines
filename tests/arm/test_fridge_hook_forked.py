"""planner_fork_local_legs: the legs the node solves itself (Planner._along) in a forked child --
the same plan and the same failure details as in the planning thread, the action's cancel still
heard while the child works, and the planning thread's own solve when the child gives no answer."""

import os
import time

import numpy as np
import pytest
from fridge_hook import forked, planning
from fridge_hook_fake import fridge  # noqa: F401 -- fridge: the fixture


class Stop(Exception):
    pass


def test_the_child_answers_with_what_the_work_returned():
    parent = os.getpid()
    in_child, values = forked.run(lambda: (os.getpid() != parent, np.arange(3)))
    assert in_child and values.tolist() == [0, 1, 2]


def test_a_child_that_raises_gives_no_answer():
    def work():
        raise ValueError("boom")

    with pytest.raises(forked.NoAnswer, match="ValueError: boom"):
        forked.run(work)


def test_a_child_that_dies_gives_no_answer():
    with pytest.raises(forked.NoAnswer, match="died"):
        forked.run(lambda: os._exit(3))


def test_a_child_that_does_not_answer_in_time_gives_no_answer(monkeypatch):
    monkeypatch.setattr(forked, "TIMEOUT_S", 0.3)
    t0 = time.monotonic()
    with pytest.raises(forked.NoAnswer, match="no answer in 0.3 s"):
        forked.run(lambda: time.sleep(30))
    assert time.monotonic() - t0 < 2.0


def test_a_signal_ends_the_child_not_the_nodes_handler(tmp_path):
    import signal

    mark = tmp_path / "handler ran"

    def node_handler(signum, frame):
        mark.write_text("the node's stop began")

    previous = signal.signal(signal.SIGTERM, node_handler)
    try:
        with pytest.raises(forked.NoAnswer, match="died"):
            forked.run(lambda: os.kill(os.getpid(), signal.SIGTERM) or time.sleep(5))
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert not mark.exists()


def test_what_the_poll_raises_stops_the_child_and_is_raised_here():
    polls = []

    def poll():
        polls.append(time.monotonic())
        if len(polls) > 2:
            raise Stop

    t0 = time.monotonic()
    with pytest.raises(Stop):
        forked.run(lambda: time.sleep(30), poll)
    assert time.monotonic() - t0 < 2.0
    with pytest.raises(ChildProcessError):  # reaped: no child left behind
        os.waitpid(-1, os.WNOHANG)


def _swing(arm):
    """A through leg of six poses against two door worlds, as side_grasp.swing_worlds gives the
    hook's swing (test_fridge_hook_plan3)."""
    p, quat = arm.fk.pose(arm.q)
    box = lambda name: [  # noqa: E731
        {"name": name, "position": [5.0, 0, 0], "rpy_deg": [0, 0, 0], "dims": [0.1, 0.1, 0.1]}
    ]
    first, second = box("a"), box("b")
    poses = [(p + [0.01 * (k + 1), 0, 0], quat) for k in range(6)]
    worlds = [("first", first)] * 3 + [("second", second)] * 3
    return planning.through(poses, "swing", [], segment_worlds=worlds)


class Door:
    """door_checks stand-in: notes the process it ran in; `hit` is its answer."""

    def __init__(self, tmp_path, hit=None, sleep_s=0.0):
        self.log, self.hit, self.sleep_s = tmp_path / "pids", hit, sleep_s

    def first_hit_stretches(self, stretches):
        with open(self.log, "a") as f:
            f.write(f"{os.getpid()}\n")
        time.sleep(self.sleep_s)
        return self.hit

    def pids(self):
        return [int(line) for line in self.log.read_text().split()]


def _plan(arm, planner, monkeypatch, forked_legs, door):
    monkeypatch.setattr(planning, "SEGMENT_CHECKS", "local")
    monkeypatch.setattr(planning, "LOCAL_LEGS_FORKED", forked_legs)
    planner.door_checks = door
    return planner.motion([_swing(arm)], arm.q)


def test_a_forked_leg_is_the_leg_the_planning_thread_solves(fridge, monkeypatch, tmp_path):  # noqa: F811
    arm, planner, world = fridge
    (tmp_path / "here").mkdir()
    (tmp_path / "there").mkdir()
    here, there = Door(tmp_path / "here"), Door(tmp_path / "there")
    motion, why = _plan(arm, planner, monkeypatch, False, here)
    assert motion is not None, why
    fresh = planning.Planner(arm, world, arm.fk)
    forked_motion, why = _plan(arm, fresh, monkeypatch, True, there)
    assert forked_motion is not None, why
    assert here.pids() == [os.getpid()] and there.pids()[0] != os.getpid()
    np.testing.assert_array_equal(forked_motion.legs[0].q, motion.legs[0].q)
    np.testing.assert_array_equal(forked_motion.legs[0].t, motion.legs[0].t)
    assert fresh.local_checks == planner.local_checks == 2
    assert fresh.local == planner.local == 1


def test_a_forked_leg_that_meets_the_door_fails_as_it_would_here(fridge, monkeypatch, tmp_path):  # noqa: F811
    arm, planner, world = fridge
    hit = (1, 2, "arm_tool_frame", "b", 0.004)
    motion, why = _plan(arm, planner, monkeypatch, False, Door(tmp_path, hit))
    fresh = planning.Planner(arm, world, arm.fk)
    forked_motion, forked_why = _plan(arm, fresh, monkeypatch, True, Door(tmp_path, hit))
    assert motion is None and forked_motion is None
    assert forked_why == why and "4 mm into b" in why
    assert fresh.last_failure == planner.last_failure
    assert fresh.last_failure["local_hit"]["box"] == "b"


def test_a_cancel_while_the_child_works_stops_the_plan(fridge, monkeypatch, tmp_path):  # noqa: F811
    arm, planner, _ = fridge
    t0 = time.monotonic()

    def checkpoint():
        if time.monotonic() - t0 > 0.3:
            raise Stop

    planner.checkpoint = checkpoint
    with pytest.raises(Stop):
        _plan(arm, planner, monkeypatch, True, Door(tmp_path, sleep_s=30.0))
    assert time.monotonic() - t0 < 3.0


def test_no_fork_solves_the_leg_in_the_planning_thread(fridge, monkeypatch, tmp_path):  # noqa: F811
    arm, planner, _ = fridge

    def no_fork():
        raise OSError("out of memory")

    monkeypatch.setattr(forked.os, "fork", no_fork)
    door = Door(tmp_path)
    motion, why = _plan(arm, planner, monkeypatch, True, door)
    assert motion is not None, why
    assert door.pids() == [os.getpid()]
