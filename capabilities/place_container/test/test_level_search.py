"""The level place's back-out planning (node._plan_back_out) puts the chair's container check back as it was, so a
hand direction searched after another's refused back-out is still checked with the container. node.py's methods are
loaded through `ast` (it imports ROS at module level); the model and the path search are fakes.

python3 -m pytest -q capabilities/place_container/test/test_level_search.py
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from place_container import plan

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "capabilities/place_container/place_container/node.py"
METHODS = {"_plan_back_out"}


def load(**scope):
    tree = ast.parse(NODE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(NODE), "exec"), scope)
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


def test_the_back_out_puts_the_container_check_back():
    Capability = load(np=np, plan=plan, rammp_arm=SimpleNamespace(CART_SPEED=0.16))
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
