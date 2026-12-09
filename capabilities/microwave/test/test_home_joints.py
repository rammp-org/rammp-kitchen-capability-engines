"""Offline test of the node's reader of the robot's arm presets (home_joints): no ROS, the function loaded with `ast`
as test_availability.py loads availability().

    uv run --no-project --with pytest --with pyyaml python3 -m pytest -q capabilities/microwave/test/test_home_joints.py
"""

import ast
import math
from pathlib import Path

import pytest
import yaml

NODE = Path(__file__).resolve().parents[1] / "microwave/node.py"
HOME = [0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785]


def _home_joints():
    fn = next(n for n in ast.parse(NODE.read_text()).body if getattr(n, "name", "") == "home_joints")
    scope = {"yaml": yaml, "math": math}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "node.py", "exec"), scope)
    return scope["home_joints"]


home_joints = _home_joints()


def _presets(tmp_path, text):
    path = tmp_path / "arm_presets.yaml"
    path.write_text(text)
    return str(path)


def test_home_is_the_drivers_preset(tmp_path):
    text = f"# gen_1_5\n/**:\n  ros__parameters:\n    presets.home: {HOME}\n    presets.rest: [0.0]\n"
    assert home_joints(_presets(tmp_path, text)) == HOME


@pytest.mark.parametrize(
    "text",
    [
        "/**:\n  ros__parameters:\n    presets.rest: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\n",  # no home
        "/**:\n  ros__parameters:\n    presets.home: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\n",  # six angles
        "/**:\n  ros__parameters:\n    presets.home: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, .nan]\n",
        "presets.home: [",  # not YAML
        "",
    ],
)
def test_no_home_from_a_file_that_doesnt_give_seven_angles(tmp_path, text):
    assert home_joints(_presets(tmp_path, text)) is None


def test_no_home_without_the_file(tmp_path):
    assert home_joints(str(tmp_path / "nowhere.yaml")) is None
