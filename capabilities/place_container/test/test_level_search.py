"""The level place's search over the hand directions (node._place_level): the same hand and the same log whether the
directions are searched here or in forked workers, cuRobo's check in this process and in the listed order; and the
back-out's planning puts the chair's container check back as it was. node.py's methods are loaded through `ast` (it
imports ROS at module level); the model, the path search and cuRobo are fakes.

python3 -m pytest -q capabilities/place_container/test/test_level_search.py
"""

import ast
import contextlib
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from place_container import forked, plan

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "capabilities/place_container/place_container/node.py"
METHODS = {"_place_level", "_hand_headings", "_check_level_contact_zone", "_plan_back_out"}


def load(**scope):
    tree = ast.parse(NODE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
    memo = [
        n
        for n in tree.body
        if (isinstance(n, ast.ClassDef) and n.name == "_LevelMemo")
        or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "MEMO_REUSE_DEG" for t in n.targets))
    ]
    exec(compile(ast.Module(body=[*memo, cls], type_ignores=[]), str(NODE), "exec"), scope)
    return scope["Capability"]


class Chair:
    def __init__(self):
        self.up_tool = None

    def set_container(self, up_tool):
        self.up_tool = up_tool


class Model:
    def fk(self, q, link="tool"):
        T = np.eye(4)
        T[:3, :3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]  # the hand pointing forward (tool z = x)
        T[:3, 3] = [0.5, 0.0, 0.4]
        return T


LEVEL_PATH = SimpleNamespace(up_in_tool=lambda R: R.T @ np.array([0.0, 0.0, 1.0]))


def angle(heading):
    return round(float(np.degrees(np.arctan2(heading[1], heading[0]))))


def fake_plan(a):
    t, q = np.linspace(0.0, 2.0, 5), np.zeros((5, 7))
    s = dict(tilt_deg=0.0, clear_m=0.05, clear_link="arm_forearm_link", clear_box="person/lap", bottom_m=0.1)
    return SimpleNamespace(
        height=0.19,
        knots=[np.full(7, 0.1)],
        carry=(t, q, q),
        s_carry=s,
        table_tool=0.3,
        floor_z=0.2,
        line=(np.array([0.40, 0.36, 0.24]), None),
        approach=[("approach", np.zeros(7))],
        descent=(np.array([0.36, 0.24]), np.zeros((2, 7))),
        appr=(t, q, q),
        s_appr=s,
        s_line=s,
        back=(t, q, q),
        s_back=s,
        angle=a,
        pid=os.getpid(),
    )


def make(workers, sim_refuses=(), curobo_refuses=(), angles=(-30.0, -15.0, -45.0, 0.0)):
    """A node whose _place_level runs on fakes: (node, state, run). run(spot, table_z) is _place_level as a dry run
    (result, logs, the chosen plan, the angles cuRobo was asked about, in order). `state`: the arm's joints `q`,
    the refusals (changeable between runs), and the directions planned in this process (`planned`; workers 0)."""
    Capability = load(np=np, time=time, plan=plan, level_path=LEVEL_PATH, forked=forked, contextlib=contextlib)
    node = Capability.__new__(Capability)
    node.cfg = dict(
        go_to_speed_scale=0.6,
        plan_workers=workers,
        hand_angles_deg=list(angles),
        back_out_back_m=0.03,
        back_out_up_m=0.05,
    )
    state = SimpleNamespace(q=np.zeros(7), sim_refuses=set(sim_refuses), curobo_refuses=set(curobo_refuses))
    state.planned = []
    node.arm = SimpleNamespace(raw_joints=lambda: state.q)
    chair = Chair()
    node._chair = lambda model: chair

    def plan_sim(model, chair_, q0, up, spot, table_z, heading, speed):
        a = angle(heading)
        state.planned.append(a)
        assert chair_.up_tool is not None  # every direction is checked with the container
        if a in state.sim_refuses:
            raise plan.Refused(f"line down at {a}: past a joint limit")
        return fake_plan(a)

    def run(spot=(0.8, 0.0), table_z=0.2):
        chosen, asked, logs = [], [], []

        def curobo(model, descent, table_tool, log, q_approach=None, q_retreat=None):
            a = chosen[-1].angle
            asked.append(a)
            if a in state.curobo_refuses:
                raise plan.Refused(f"cuRobo check of lower: start state in collision at {a}")

        def check(model, p, log):
            chosen.append(p)
            return Capability._check_level_contact_zone(node, model, p, log)

        node._plan_level_sim = plan_sim
        node._check_contact_zone = curobo
        node.__dict__["_check_level_contact_zone"] = check
        ctx = SimpleNamespace(checkpoint=lambda: None)
        try:
            result = Capability._place_level(
                node, Model(), np.array(spot), table_z, np.zeros(7), False, ctx, logs.append
            )
        except plan.Refused as e:
            result = f"REFUSED: {e}"
        logs = [re.sub(r"Planned in \d+ s\. ", "", line) for line in logs]
        return result, logs, (chosen[-1] if chosen else None), asked

    return node, state, run


def place(workers, **kwargs):
    """_place_level once, on a fresh node, at a spot straight ahead (so no extra radial direction)."""
    return make(workers, **kwargs)[2]()


@pytest.mark.parametrize("workers", [1, 4])
def test_workers_pick_the_hand_and_log_what_one_at_a_time_does(workers):
    cases = [dict(), dict(sim_refuses={-30}), dict(sim_refuses={-30}, curobo_refuses={-15}), dict(curobo_refuses={-30})]
    for case in cases:
        here = place(0, **case)
        forked_ = place(workers, **case)
        assert forked_[0] == here[0] and forked_[1] == here[1] and forked_[3] == here[3]
        assert forked_[2].angle == here[2].angle
        assert forked_[2].pid != os.getpid() and here[2].pid == os.getpid()


def test_a_curobo_refusal_moves_on_to_the_next_direction_in_order():
    result, logs, p, asked = place(4, sim_refuses={-30}, curobo_refuses={-15})
    assert result["hand"] == "-45 deg" and p.angle == -45
    assert asked == [-15, -45]  # cuRobo is asked only about the directions that planned, in the listed order
    assert logs[0] == "hand -30 deg: refused (line down at -30: past a joint limit)"
    assert logs[1] == "hand -15 deg: refused (cuRobo check of lower: start state in collision at -15)"
    assert logs[2] == "hand -45 deg: plans (after 2 other angle(s) refused)"


@pytest.mark.parametrize("workers", [0, 4])
def test_no_direction_plans_is_refused_with_every_reason(workers):
    result, logs, _, _ = place(workers, sim_refuses={-30, -15, -45, 0})
    assert result.startswith("REFUSED: no hand angle plans -- -30 deg: line down at -30")
    assert result.count("past a joint limit") == 4


def test_the_back_out_puts_the_container_check_back():
    Capability = load(np=np, time=time, plan=plan, forked=forked, rammp_arm=SimpleNamespace(CART_SPEED=0.16))
    node = Capability.__new__(Capability)
    node.cfg = dict(back_out_back_m=0.03, back_out_up_m=0.05, retreat_speed=0.1)
    chair = Chair()
    chair.set_container(np.array([0.0, 0.0, 1.0]))
    node._chair = lambda model: chair
    seen = []

    def search_line(model, chair_, q, p_to, R, step, label, null_steps):
        seen.append(chair_.up_tool)
        raise plan.Refused(f"{label}: past a joint limit")

    level_path = SimpleNamespace(search_line=search_line, LINE_KNOT_M=0.01, LINE_NULL_STEPS=[0.0])
    Capability._plan_back_out.__globals__["level_path"] = level_path
    with pytest.raises(plan.Refused):
        Capability._plan_back_out(node, Model(), np.zeros(7), 0.2)
    assert seen == [None]  # the empty hand: no container while the back-out is searched
    assert np.array_equal(chair.up_tool, [0.0, 0.0, 1.0])  # ... and the held container's check back after


@pytest.mark.parametrize("workers", [0, 2])
def test_a_second_search_of_the_spot_from_here_takes_the_first_ones_plans(workers):
    """The reach filter's dry run plans the spot the picture offers; the place there plans nothing again."""
    node, state, run = make(workers, sim_refuses={-30})
    first = run()
    state.planned.clear()
    second = run()
    assert second[1][0] == "hand search: 2 direction(s) already planned for this spot from here"
    assert (second[0], second[1][1:], second[3]) == (first[0], first[1], first[3])
    assert state.planned == []  # in this process: nothing planned again (with workers, nothing forked either)


def test_a_direction_cuRobo_refuses_now_moves_on_to_the_next_planned_from_there():
    node, state, run = make(0)
    run()  # the reach filter: cuRobo off (here: nothing refused), -30 plans
    state.planned.clear()
    state.curobo_refuses = {-30}
    result, logs, p, asked = run()
    assert state.planned == [-15]  # only the direction after the one planned before
    assert asked == [-30, -15] and result["hand"] == "-15 deg"
    assert logs[1] == "hand -30 deg: refused (cuRobo check of lower: start state in collision at -30)"


@pytest.mark.parametrize(
    "change",
    [
        dict(spot=(0.7, 0.0)),  # another spot
        dict(table_z=0.25),  # another table height
        dict(q=np.full(7, np.radians(0.2))),  # the arm 0.2 deg from where the plans started
    ],
)
def test_another_spot_or_arm_position_is_planned_afresh(change):
    node, state, run = make(0)
    run()
    state.planned.clear()
    state.q = change.pop("q", state.q)
    result, logs, _, _ = run(**change)
    assert state.planned == [-30] and not logs[0].startswith("hand search:")
