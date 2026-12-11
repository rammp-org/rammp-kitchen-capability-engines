"""Place Container's motions run SPEED_UP times as fast (node._faster, node._as_run), Place Drink's as they were. Read
through ast: node.py and place_mug.py import ROS.

python3 -m pytest -q capabilities/place_container/test/test_speed_up.py
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "place_container"
CFG = dict(
    go_to_speed_scale=0.6, lower_speed=0.02, vz_stop=-0.01, retreat_speed=0.10, place_map_start_speed=0.3, other=7
)


def faster(cfg, by):
    tree = ast.parse((SRC / "node.py").read_text())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_faster"]
    scope = dict(rammp_arm=SimpleNamespace(CART_SPEED=0.16))
    exec(compile(ast.Module(body=body, type_ignores=[]), "node.py", "exec"), scope)
    return scope["_faster"](cfg, by)


def speed_up_of(file, name):
    tree = ast.parse((SRC / file).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    for n in cls.body:
        if isinstance(n, ast.Assign) and n.targets[0].id == "SPEED_UP":
            return ast.literal_eval(n.value)


def test_place_container_is_sped_up_and_place_drink_is_not():
    assert speed_up_of("node.py", "Capability") == 1.5
    assert speed_up_of("place_mug.py", "PlaceMug") == 1.0


def test_every_speed_of_the_place_goes_up_but_the_one_stored_plans_are_matched_on():
    got = faster(CFG, 1.5)
    assert got["lower_speed"] == pytest.approx(0.03) and got["vz_stop"] == pytest.approx(-0.015)
    assert got["retreat_speed"] == pytest.approx(0.15) and got["place_map_start_speed"] == pytest.approx(0.45)
    assert got["speed_up"] == 1.5 and got["go_to_speed_scale"] == 0.6 and got["other"] == 7
    assert faster(CFG, 1.0) == {**CFG, "speed_up": 1.0}


def test_nothing_is_asked_to_go_over_the_arms_full_speed():
    got = faster({**CFG, "go_to_speed_scale": 0.8, "retreat_speed": 0.128, "place_map_start_speed": 0.9}, 1.5)
    assert got["speed_up"] * 0.8 == pytest.approx(1.0)
    assert got["retreat_speed"] == 0.16 and got["place_map_start_speed"] == 1.0


def test_the_lowering_still_tells_the_table_from_free_air():
    from place_container import plan

    got = faster(CFG, 1.5)
    plan.check_lowering(got["lower_speed"], got["vz_stop"], 0.16)  # Refused if the contact test doesn't fit


def test_a_plan_runs_the_same_way_in_less_time_and_is_itself_left_alone():
    tree = ast.parse((SRC / "node.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    cls.bases, cls.body = [], [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_as_run"]
    scope = dict(np=np, SimpleNamespace=SimpleNamespace)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "node.py", "exec"), scope)
    node = scope["Capability"]()
    node.cfg = {"speed_up": 1.5}
    t, q, qd = np.linspace(0, 3, 4), np.arange(28.0).reshape(4, 7), np.ones((4, 7))
    p = SimpleNamespace(carry=(t, q, qd), appr=None, map_key="m:1")
    for _ in range(2):  # the plan may be run again (a retry): not faster still
        got = node._as_run(None, None, p, None, 0.2, 0.6, print)
        np.testing.assert_allclose(got.carry[0], t / 1.5)
        np.testing.assert_array_equal(got.carry[1], q)
        np.testing.assert_allclose(got.carry[2], 1.5)
        assert got.appr is None and got.map_key == "m:1"
    assert p.carry[0][-1] == 3.0
    p.appr = (t, q, qd)
    assert node._as_run(None, None, p, None, 0.2, 0.6, print).appr[0][-1] == pytest.approx(2.0)
