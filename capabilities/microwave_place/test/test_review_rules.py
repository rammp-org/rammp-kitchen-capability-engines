"""What rammp-deployments' REVIEW_RULES.md asks that no other test here covers: files off by default (R6), no pause with
the arm in the microwave (C3), errors that name the failure (U4), a Stop noticed while waiting (C1)."""

import ast
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

HERE = Path(__file__).resolve().parents[1]
NODE = HERE / "microwave_place" / "microwave_place_node.py"


def methods(*names, **scope):
    """The node's methods `names`, its module not imported."""
    capability = next(n for n in ast.parse(NODE.read_text()).body if getattr(n, "name", None) == "Capability")
    body = [n for n in capability.body if getattr(n, "name", None) in names]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(NODE), "exec"), scope)
    return [scope[name] for name in names]


@pytest.mark.parametrize("fragment", ["rammp-alternative.yaml", "rammp-alternative.mock.yaml"])
def test_nothing_is_written_to_disk_by_default(fragment):
    params = yaml.safe_load((HERE / fragment).read_text())["params"]
    assert params["record_bag"] is False and params["debug_files"] is False
    body = ast.parse(NODE.read_text()).body
    params = next(n.value for n in body if isinstance(n, ast.Assign) and n.targets[0].id == "PARAMS")
    pairs = zip(params.keys, params.values, strict=True)
    defaults = {k.value: v.value for k, v in pairs if isinstance(v, ast.Constant)}
    assert defaults["record_bag"] is False and defaults["debug_files"] is False


@pytest.mark.parametrize("on", [False, True])
def test_the_plan_files_are_debug_files(tmp_path, on):
    import json

    (save, save_plan) = methods("_save", "_save_plan", json=json, _json_default=str)
    node = SimpleNamespace(cfg=dict(debug_files=on), state_dir=tmp_path, get_logger=Mock())
    node._save = lambda name, record: save(node, name, record)
    path = save_plan(node, {"a": 1}, "now")
    written = sorted(p.name for p in tmp_path.rglob("*.json"))
    assert written == (["last_plan.json", "plan_now.json"] if on else [])
    assert (path is not None) == on


def test_a_debug_file_that_cannot_be_written_stops_nothing(tmp_path):
    import json

    (save,) = methods("_save", json=json, _json_default=str)
    (tmp_path / "file").write_text("")
    node = SimpleNamespace(cfg=dict(debug_files=True), state_dir=tmp_path / "file", get_logger=Mock())
    assert save(node, "x.json", {}) is None
    node.get_logger.return_value.warning.assert_called_once()


def test_take_out_is_not_pausable_once_the_arm_moves():
    """A pause would hold the arm, in impedance or not, inside the microwave."""
    tree = ast.parse((HERE / "microwave_place" / "take_out.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "progress"]
    assert calls
    for call in calls:
        kwargs = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
        assert kwargs.get("pausable") is False, ast.unparse(call)
        assert 0.0 <= ast.literal_eval(call.args[1]) <= 1.0, ast.unparse(call)


class Refused(Exception):
    pass


class NotLocated(Exception):
    pass


class NotDetected(Exception):
    pass


class ArmError(Exception):
    pass


class EngineError(Exception):
    def __init__(self, error_code, message="", recoverable=False):
        super().__init__(message)
        self.error_code, self.recoverable = error_code, recoverable


@pytest.mark.parametrize(
    "error, code, recoverable",
    [
        (Refused("no way in found in 5 s"), "refused", True),
        (Refused("STOPPED in the oven, gripper open"), "stopped", False),
        (NotLocated("is its door open?"), "microwave_not_found", True),
        (NotDetected("no wrist camera_info"), "container_not_found", True),
        (ArmError("e-stopped"), "arm_error", False),
    ],
)
def test_the_error_code_names_the_failure(error, code, recoverable):
    (behave,) = methods(
        "_execute_behavior",
        EngineError=EngineError,
        ArmError=ArmError,
        SITES=("microwave", "fridge"),
        _site_words=lambda text, site: text,
        place_motion=SimpleNamespace(Refused=Refused, Model=Mock()),
        microwave_detection=SimpleNamespace(NotLocated=NotLocated),
        rim_detection=SimpleNamespace(NotDetected=NotDetected),
    )
    node = SimpleNamespace(
        cfg=dict(allow_execute=True, tip_past_tool=0.06),
        mock=False,
        get_logger=Mock(),
        _place=Mock(side_effect=error),
    )
    with pytest.raises(EngineError) as raised:
        behave(node, "place", {"execute": True}, Mock())
    assert (raised.value.error_code, raised.value.recoverable) == (code, recoverable)
    assert str(raised.value) == str(error) and raised.value.__cause__ is error


class Cancelled(Exception):
    pass


def cancelled():
    raise Cancelled()


def test_stop_is_noticed_while_sam3_answers():
    import importlib.util

    spec = importlib.util.spec_from_file_location("rim", HERE / "microwave_place" / "rim_detection.py")
    rim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rim)
    camera = rim.WristCamera.__new__(rim.WristCamera)
    camera.color_topic, camera._Detect, camera._sam3 = "/image", Mock(), Mock()
    camera._sam3.call_async.return_value.done.return_value = False  # it never answers
    start = time.monotonic()
    with pytest.raises(Cancelled):
        rim.detect_container(camera, "tupperware", 0.5, 3, 0.85, 5.0, Mock(), _after(0.1))
    assert time.monotonic() - start < 2.0


def _after(seconds):
    start = time.monotonic()
    return lambda: cancelled() if time.monotonic() - start > seconds else None


def test_stop_is_noticed_while_the_arm_settles():
    tree = ast.parse((HERE / "microwave_place" / "place_motion.py").read_text())
    body = [n for n in tree.body if getattr(n, "name", None) == "wait_still"]
    scope = dict(time=time, Z_STILL_SPEED=0.002)
    exec(compile(ast.Module(body=body, type_ignores=[]), "place_motion", "exec"), scope)
    arm = SimpleNamespace(ee_state=lambda: SimpleNamespace(linear=np.array([0, 0, 0.1])))  # never still
    start = time.monotonic()
    with pytest.raises(Cancelled):
        scope["wait_still"](arm, 5.0, checkpoint=_after(0.1))
    assert time.monotonic() - start < 2.0
