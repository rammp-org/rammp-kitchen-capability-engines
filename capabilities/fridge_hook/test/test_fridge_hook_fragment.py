"""Keep the published ROS parameters in sync with the node's declarations."""

import ast
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "capabilities/fridge_hook"


def _keys(path, name):
    module = ast.parse(path.read_text())
    mapping = next(
        item.value
        for item in module.body
        if isinstance(item, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in item.targets)
    )
    return {key.value for key in mapping.keys if key is not None}


def test_fragment_lists_every_parameter_declared_explicitly():
    node_dir = PACKAGE / "fridge_hook"
    keys = _keys(node_dir / "node.py", "PARAMS")
    keys |= _keys(node_dir / "base_drive.py", "PARAMS")
    keys |= _keys(node_dir / "constants.py", "MEASURED")

    engine = ROOT / "capability_engine/capability_engine"
    keys |= {"mock", "use_orchestrator", "ui_bridge_node_name"}
    arm_params = ast.parse((engine / "arm_params.py").read_text())
    keys |= {
        f"arm.{call.args[1].value.lower()}"
        for call in ast.walk(arm_params)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "_param"
    }

    fragment = yaml.safe_load((PACKAGE / "rammp-alternative.yaml").read_text())
    assert set(fragment["params"]) == keys
    assert fragment["ros_node_name"] == "fridge"
    assert isinstance(fragment["params"]["open_hook_relax_force_n"], float)
    assert fragment["params"]["open_hook_relax_force_n"] == 13.0
