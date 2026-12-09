"""microwave_place's streamed straight lines (stream_lines) and the impedance gains: without ROS or the arm model."""

import ast
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PACKAGE = Path(__file__).parents[1] / "microwave_place"


def production(names, scope):
    """The named top-level definitions of place_motion.py, executed in `scope`."""
    tree = ast.parse((PACKAGE / "place_motion.py").read_text())
    body = [node for node in tree.body if getattr(node, "name", None) in names]
    assert len(body) == len(names), names
    exec(compile(ast.Module(body=body, type_ignores=[]), "place_motion", "exec"), scope)
    return scope


def test_compliant_hands_the_driver_only_its_three_gains():
    f = production(["compliant"], {})["compliant"]
    gains = {"kq": [80.0] * 7, "zeta": 0.5, "torque_limit": [39.0] * 7, "path_tol": 0.5, "other": 1}
    assert set(f(gains)) == {"kq", "zeta", "torque_limit"}


def _stream_module():
    spec = importlib.util.spec_from_file_location("mp_stream", PACKAGE / "stream.py")
    fake_arm = types.ModuleType("rammp_arm")
    fake_arm.TOOL_Z = 0.12
    sys.modules.setdefault("rammp_arm", fake_arm)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_line_into_the_oven_fits_the_stream_limit():
    stream = _stream_module()
    path = stream.FilletPath([0.5, -0.2, 0.36], None, [0.95, -0.05, 0.36])
    assert path.length == pytest.approx(0.474, abs=1e-3)
    assert path.length < stream.MAX_PATH_M


@pytest.mark.parametrize("streamed", [False, True])
def test_move_line_streams_the_checked_joints_only_when_asked(streamed):
    calls = []
    plan = SimpleNamespace(q=np.zeros((3, 7)), t=np.array([0.0, 0.5, 1.0]), qd=np.zeros((3, 7)))
    shared = SimpleNamespace(
        straight_plan=lambda motion, model, qs: plan,
        execute=lambda *a, **k: calls.append(("trajectory", k["label"])),
    )
    scope = production(
        ["move_line"],
        {"sys": SimpleNamespace(modules={"place_motion": None}), "shared_planner": shared, "__name__": "place_motion"},
    )
    scope["stream_line"] = lambda arm, model, p, what, speed, state, log: calls.append(
        ("stream", what, speed, p is plan)
    )
    scope["move_line"](None, None, [], "line in", 0.16, "holding", cfg={"stream_lines": streamed, "stream_speed": 0.03})
    assert calls == ([("stream", "line in", 0.03, True)] if streamed else [("trajectory", "line in")])


def test_the_checked_joints_are_timed_on_the_streams_min_jerk_clock():
    stream = _stream_module()
    timed = production(["minjerk_timed"], {"np": np})["minjerk_timed"]
    # a joint path whose tool moves 1 m per unit of q0
    qs = np.linspace(0.0, 1.0, 41)[:, None] * np.ones((1, 7))
    model = SimpleNamespace(
        fk=lambda q: np.block([[np.eye(3), np.array([[q[0]], [0.0], [0.0]])], [np.zeros((1, 3)), 1.0]])
    )
    checked = timed(model, qs, stream.min_jerk)
    for t, q in zip(
        checked.t, checked.q, strict=False
    ):  # where the joints are at each time = where stream_move's tool reference is
        assert q[0] == pytest.approx(stream.min_jerk(t)[0], abs=2e-3)
    assert checked.t[0] == 0.0 and checked.t[-1] == pytest.approx(1.0)
    assert np.all(np.diff(checked.t) > 0) and not checked.qd[0].any() and not checked.qd[-1].any()
