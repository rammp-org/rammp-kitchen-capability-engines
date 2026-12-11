"""The node's Capability class defines each method once: Python keeps the last of two same-named methods, so a
second _line_up silently replaced the table line-up's (#237 review). Read through ast: no ROS."""

import ast
import collections
from pathlib import Path

NODE = Path(__file__).resolve().parents[1] / "place_container" / "node.py"


def test_no_method_is_defined_twice():
    tree = ast.parse(NODE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    names = collections.Counter(n.name for n in cls.body if isinstance(n, ast.FunctionDef))
    assert [name for name, k in names.items() if k > 1] == []


def test_the_table_line_up_is_its_own_method():
    tree = ast.parse(NODE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    line_up = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_table_line_up")
    assert [a.arg for a in line_up.args.args] == ["self", "ctx", "ui", "spot_arm"]
