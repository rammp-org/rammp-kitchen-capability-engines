"""The carry on gen_1_5 (base_follow._carry_move, level_carry): from the twin's carry starts, the
tool to home's tool point with the item level, every path checked by the move guard on the sim.
Needs capability_engine's sim (pybullet) and FPM_GRAB_URDF naming gen_1_5's URDF (the arm test
image: make test-arm, or test_shelf_grab_libs.py's header)."""

import math
import os
import types
from contextlib import nullcontext

import numpy as np
import pytest

# the URDF first: without it this file is skipped before capability_engine is imported, which
# would otherwise bind the repo's capability_engine/ directory as a namespace package and break the
# other test modules' capability_engine stubs (conftest)
URDF = os.environ.get("FPM_GRAB_URDF", "")
if not (URDF and os.path.exists(URDF)):
    pytest.skip("needs FPM_GRAB_URDF (gen_1_5's URDF)", allow_module_level=True)
sim = pytest.importorskip("capability_engine.sim")
pytest.importorskip("pybullet")

from fridge_peering_mode import base_follow as bf  # noqa: E402
from fridge_peering_mode import body_layers as bl  # noqa: E402
from fridge_peering_mode import level as lvl  # noqa: E402
from fridge_peering_mode import move_guard as mg  # noqa: E402

HOME = [0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785]  # node.py home_joints_rad
FOREARM = [-0.327, -0.0175, 0.388, 0.37, 0.09, 0.08]  # node.py approach_forearm_box_m
# where the carry started (the retreat's end, 10 cm out of the fridge), from the twin's logs
RUN32 = [0.0335, -0.1725, 2.9564, -1.5505, -1.6459, 0.1510, 1.6289]  # pkr5fc, 7e6f540
RUN33 = [0.0567, -0.1835, 3.1034, -1.5615, -0.9596, -0.0247, 0.9362]  # s28c, 6e92832


@pytest.fixture(scope="module")
def chain():
    import rammp_arm

    tool_z = rammp_arm.TOOL_Z
    sim.reset_for_tests()
    bl._BODIES.clear()  # keyed by physics client id, which a new sim reuses
    sim.make_sim(URDF)
    text = open(URDF).read()
    T_ee_tool = np.eye(4)
    T_ee_tool[2, 3] = sim.tool_z(text)
    yield lvl.Level(text, T_ee_tool)  # the "camera" is the tool frame: T_cam_G identity
    sim.reset_for_tests()
    bl._BODIES.clear()
    rammp_arm.TOOL_Z = tool_z


def carry(chain, q0):
    log = types.SimpleNamespace(lines=[])
    log.info = log.warning = log.error = log.lines.append
    guard = mg.MoveGuard(log, forearm=bl.forearm_boxes(FOREARM), forearm_goal_m=0.045)
    sent = []
    arm = types.SimpleNamespace(raw_joints=lambda: np.array(q0, dtype=float))

    def execute(path, label, speed_scale=None):
        assert speed_scale == 1.0  # the carry's path is timed by its own limits
        got = guard.measure(bl.densify(path.q))
        if not got.ok:
            raise bf.EngineError("refused", f"{label}: refused: {got.why}")
        sent.append((label, path))

    v = types.SimpleNamespace(_level=chain, home_joints=np.array(HOME), _arm=arm,
                              _T_cam_G=np.eye(4), _execute=execute)  # fmt: skip
    a = object.__new__(bf.ApproachViews)
    a._v, a._log, a.guard = v, log, guard
    a._labelled = lambda kind, label: nullcontext()
    ok, why = a._carry_move(types.SimpleNamespace(cls="food container"))
    return ok, why, sent, log.lines, guard


def tilt_deg(chain, qs, q0):
    ups = chain.cameras(np.vstack([q0, qs]))[:, 2, :3]
    return float(np.degrees(np.max(np.arccos(np.clip(ups[1:] @ ups[0], -1.0, 1.0)))))


@pytest.mark.parametrize("q0, yaw", [(RUN33, -15), (RUN32, -75)])
def test_the_carry_turns_the_item_about_the_vertical_to_a_level_path_clear_of_the_user(
    chain, q0, yaw
):
    """Twin run 33 (forearm 1.9 cm) and the park sweep's pkr5fc (torso -3.9 cm): the goal at
    home's tool point kept the tool pointing into the fridge. Turned toward the arm's side the
    level path clears the person by 10 cm and the forearm by 4.5, the item within 1 deg of level,
    and it ends at home's tool point."""
    ok, why, sent, lines, guard = carry(chain, q0)
    assert ok, why
    ((label, path),) = sent
    assert label == f"carry: to home's tool point, level, turned {yaw:+d} deg"
    got = guard.measure(path.q)
    assert got.ok and got.person_m >= bl.PERSON_CLEAR_M
    assert tilt_deg(chain, path.q, q0) < 1.0
    p_end = chain.cameras(path.q[-1:])[0][:3, 3]
    p_home = chain.cameras(np.array([HOME]))[0][:3, 3]
    assert np.linalg.norm(p_end - p_home) < 0.002


@pytest.mark.parametrize("q0, why", [(RUN33, "forearm"), (RUN32, "person/torso")])
def test_the_carry_as_it_was_kept_the_tool_pointing_into_the_fridge_and_met_the_user(
    chain, q0, why
):
    """The old goal from the same starts (the local IK at home's tool point, the tool as it was):
    refused by the guard, as in the twin (forearm 1.9 cm; torso -3.9 cm)."""
    T = chain.cameras(np.array([q0]))[0]
    T[:3, 3] = chain.cameras(np.array([HOME]))[0][:3, 3]
    q_goal, _ = chain.goal(T, np.array(q0))
    guard = mg.MoveGuard(types.SimpleNamespace(info=print, warning=print),
                         forearm=bl.forearm_boxes(FOREARM), forearm_goal_m=0.045)  # fmt: skip
    got, refused = guard.goal(q_goal)
    assert refused and why in refused


def test_going_home_by_joints_tilts_the_held_item_86_deg(chain):
    """The fallback after a refused carry: shelf view's home (body-checked, not levelled)."""
    assert tilt_deg(chain, np.array([HOME]), np.array(RUN33)) == pytest.approx(86, abs=1)
    assert math.isfinite(tilt_deg(chain, np.array([HOME]), np.array(RUN32)))
