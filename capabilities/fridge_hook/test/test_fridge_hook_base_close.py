"""CPU tests for the plane geometry and coordinated close controller."""

from pathlib import Path

import numpy as np
import pytest

from fridge_hook import base_close as bc
from fridge_hook.kinematics import Chain


@pytest.fixture
def door():
    rng = np.random.default_rng(10)
    n = 1200
    door_pts = np.c_[rng.uniform(0.56, 1.0, n), np.zeros(n), rng.uniform(0.0, 0.7, n)]
    cabinet_pts = np.c_[np.ones(n), rng.uniform(-0.65, -0.03, n), rng.uniform(0.0, 0.7, n)]
    points = np.vstack([door_pts, cabinet_pts]) + rng.normal(0.0, 0.001, (2 * n, 3))
    return bc.find_door(bc.fit_planes(points, np.array([0.0, -0.2, 0.5]), n_planes=2))


def test_two_planes_recover_hinge_and_edge(door):
    assert door is not None
    np.testing.assert_allclose(door["H"], [1.0, 0.0], atol=0.003)
    np.testing.assert_allclose(door["E"], [1.0 - bc.DOOR_WIDTH_M, 0.0], atol=0.003)
    assert door["open_deg"] == pytest.approx(90.0, abs=0.5)


def test_chair_clears_door_until_it_drives_into_cabinet(door):
    start = np.array([0.65, 0.15, 0.62])
    goal, _ = bc.plan_line(door, start)
    assert bc.chair_clear(door, start, goal, 0.0)
    assert not bc.chair_clear(door, start, goal, 0.8)


def test_door_thickness_extends_from_back_skin_towards_front(door):
    pts = bc.door_points(door, abs(door["open_deg"]))
    depth = (pts - door["hinge"]) @ door["n"][:2]
    assert depth.min() == pytest.approx(-0.01, abs=0.001)
    assert depth.max() == pytest.approx(0.08, abs=0.001)


@pytest.mark.parametrize("distance", [0.0, 0.025, 0.25, 0.35])
def test_trapezoid_covers_distance(distance):
    profile = bc.Trapezoid(distance, 0.06)
    times = np.arange(0.0, profile.t_end + bc.DT, bc.DT)
    speeds = np.array([profile.speed(t) for t in times])
    assert speeds.sum() * bc.DT == pytest.approx(distance, abs=5e-6)
    assert profile.travel(profile.t_end) == pytest.approx(distance)
    assert profile.travel(profile.t_end / 2) == pytest.approx(distance / 2)
    assert speeds[0] == speeds[-1] == 0.0
    assert np.max(speeds) <= 0.06


def test_close_stops_base_on_force_and_commands_forward_room_motion():
    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    start, quat = fk.pose(q)
    goal = start + [0.0, 0.30, 0.0]
    close = bc.Close(fk, start, goal, quat, (0.0, 0.0, 0.0), 0.25, 0.06, 12.0)
    x = vb = 0.0
    commands = []
    for tick in range(161):
        force = [0.0, 0.0, 0.0] if tick < 130 else [13.0, 0.0, 0.0]
        qd, cmd = close.tick(tick * bc.DT, (x, 0.0, 0.0), 0.0, q, force)
        trace = close.trace[-1]
        room_v = (np.array(trace[-3:]) + [trace[5], 0.0, 0.0]) @ close.u_o
        assert room_v >= -1e-12
        vb += (cmd - vb) * bc.DT / (bc.TAU_PLANT + bc.DT)
        x += vb * bc.DT
        q += qd * bc.DT
        commands.append(cmd)
    assert close.moving
    assert close.why == "force 13.0 N"
    assert commands[132] > 0.0  # the hold (at the force stop's level by default) stops the base on its 3rd tick
    assert commands[133:] == [0.0] * len(commands[133:])


def test_contact_holds_the_hand_in_the_room_and_stops_the_base():
    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    start, quat = fk.pose(q)
    goal = start + [0.0, 0.30, 0.0]
    close = bc.Close(fk, start, goal, quat, (0.0, 0.0, 0.0), 0.25, 0.06, 12.0, hold_force=8.0)
    x = vb = 0.0
    commands, held = [], None
    for tick in range(1200):
        force = [0.0, 0.0, 0.0] if tick < 130 else [9.0, 0.0, 0.0]  # contact, under the force stop
        qd, cmd = close.tick(tick * bc.DT, (x, 0.0, 0.0), 0.0, q, force)
        if close.hold and held is None:
            held = close.s_cmd
        vb += (cmd - vb) * bc.DT / (bc.TAU_PLANT + bc.DT)
        x += vb * bc.DT
        q += qd * bc.DT
        commands.append(cmd)
        if close.why:
            break
    assert close.hold == close.why == "contact 9.0 N"
    assert close.s_cmd == held  # the target stopped advancing at contact
    assert commands[132] > 0.0 and commands[133:] == [0.0] * len(commands[133:])  # the base stops at contact
    assert x < 0.25  # short of its planned distance


def test_base_cruises_past_its_distance_until_the_hand_shuts_the_door():
    fk = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
    q = np.radians((98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1))
    start, quat = fk.pose(q)
    goal = start + [0.0, 0.30, 0.0]
    close = bc.Close(fk, start, goal, quat, (0.0, 0.0, 0.0), 0.05, 0.06, 12.0, hold_force=8.0, base_cap=0.40)
    x = vb = 0.0
    for tick in range(3000):
        contact = close.s_cmd > 0.20
        qd, cmd = close.tick(tick * bc.DT, (x, 0.0, 0.0), 0.0, q, [9.0, 0.0, 0.0] if contact else [0.0, 0.0, 0.0])
        if not contact:
            x_before = x
        vb += (cmd - vb) * bc.DT / (bc.TAU_PLANT + bc.DT)
        x += vb * bc.DT
        q += qd * bc.DT
        if close.why:
            break
    assert close.why == "contact 9.0 N"
    assert 0.05 < x_before < 0.40  # it drove on past base_m to the contact
    assert close.base_done


def test_close_base_refuses_with_the_nodes_refused():
    # the node catches fridge_hook._door's Refused; the shared door_common's is a different class and would escape it
    src = Path(bc.__file__).read_text()
    assert "from door_common import" not in src
    assert "from fridge_hook._door import common as dc" in src
