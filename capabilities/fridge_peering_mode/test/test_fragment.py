"""The real fragment declares every PARAMS key with its default (node.py, read without ROS), and
docs/interface.md lists each."""

import ast
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

CAP = Path(__file__).resolve().parents[1]


def params():
    tree = ast.parse((CAP / "fridge_peering_mode" / "node.py").read_text())
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "PARAMS"
    )
    return ast.literal_eval(node.value)


def test_the_fragment_declares_every_param_with_its_default():
    frag = yaml.safe_load((CAP / "rammp-alternative.yaml").read_text())["params"]
    mine = {k: v for k, v in frag.items() if not k.startswith("arm.")}
    assert mine == params()
    for k, v in params().items():  # rclpy refuses an int for a float parameter
        assert type(frag[k]) is type(v), k


def test_the_interface_lists_every_param():
    doc = (CAP / "docs" / "interface.md").read_text()
    assert [k for k in params() if f"`{k}`" not in doc] == []


def test_mock_and_real_speak_the_same_topics():
    real = yaml.safe_load((CAP / "rammp-alternative.yaml").read_text())
    mock = yaml.safe_load((CAP / "rammp-alternative.mock.yaml").read_text())
    for key in ("publishes", "subscribes"):
        assert sorted(real[key]) == sorted(mock[key])
