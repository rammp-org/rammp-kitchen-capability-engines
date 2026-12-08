"""shelf_grab.grab_selected on the REAL grab_container (PR #142) and microwave_grab (PR #146)
modules, offline: their IK, grasp poses, straight lines and checks on gen_1_5's arm model, with a
fake arm (plans by the model's IK, moves by setting its joints; the streamed moves stubbed, as
grab_container's own tests do). Skipped unless both packages (with grab_can and the take-out)
import and FPM_GRAB_URDF names gen_1_5's URDF. In the arm test image, with PYTHONPATH also holding
capabilities/grab_container and capabilities/microwave_grab of those branches,
FPM_GRAB_URDF=capabilities/grab_container/test/gen_1_5_arm.urdf and opencv-python-headless:

    make test-arm ARGS=capabilities/fridge_peering_mode/test/test_shelf_grab_libs.py
"""

import os
import types

import numpy as np
import pytest

grasp = pytest.importorskip("grab_container.grasp")
route_check = pytest.importorskip("grab_container.route_check")
take_out = pytest.importorskip("microwave_grab.take_out")
pm = pytest.importorskip("microwave_grab.place_motion")
cw = pytest.importorskip("microwave_grab.collision_world")
URDF = os.environ.get("FPM_GRAB_URDF", "")
if not (URDF and os.path.exists(URDF)) or "can" not in getattr(grasp, "TARGETS", ()):
    pytest.skip("needs #142's grab_can, #146's take-out and FPM_GRAB_URDF", allow_module_level=True)

from fridge_peering_mode import shelf_grab as sg  # noqa: E402
from test_shelf_grab import CFG, FRONT, Ctx, World, item, near  # noqa: E402

from capability_engine import sim  # noqa: E402
from capability_engine.arm import Plan  # noqa: E402

HOME = np.array([0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785])


@pytest.fixture(scope="module")
def model():
    import rammp_arm

    tool_z = rammp_arm.TOOL_Z
    sim.reset_for_tests()
    sim.make_sim(URDF)
    yield pm.Model()
    sim.reset_for_tests()  # the next tests' arm is not gen_1_5's
    rammp_arm.TOOL_Z = tool_z


class Arm:
    """gen_1_5's kinematics, no dynamics: a plan is the IK goal reached by a straight joint line;
    execute jumps to its end; the gripper does what it is told."""

    def __init__(self, model, q):
        self.model, self.q, self.g, self.moves = model, np.asarray(q, float), 0.0, []
        self.last_error = ""

    def robot_description(self):
        return open(URDF).read()

    def not_ready(self):
        return None

    def raw_joints(self):
        return self.q.copy()

    def get_state(self):
        T = self.model.fk(self.q)
        return {"ee_pos": [*T[:3, 3], 0, 0, 0, 1]}

    def ee_state(self):
        return types.SimpleNamespace(force=[0.0, 0.0, 0.0], linear=[0.0, 0.0, 0.0])

    def _plan(self, start, goal):
        if goal is None:
            return Plan(False, "no IK", np.zeros(0), np.zeros((0, 7)), np.zeros((0, 7)))
        qs = np.linspace(np.asarray(start, float), goal, 20)
        t = np.linspace(0.0, 2.0, 20)
        return Plan(True, "", t, qs, np.gradient(qs, t, axis=0))

    def plan_to_pose(self, pos, quat, start, hold=None):
        return self._plan(start, self.model.ik(pos, quat, np.asarray(start, float)))

    def go_to_joint_config(self, q, label, **kw):
        self.moves.append(label)
        self.q = np.asarray(q, float)
        return True

    def execute_joint_trajectory(self, names, points, speed_scale=1.0, **kw):
        points = list(points)
        self.moves.append(("trajectory", len(points), kw.get("control_mode")))
        self.q = np.asarray(points[-1][1], float)
        return types.SimpleNamespace(error_code=pm.SUCCESSFUL, error_string="")

    def gripper(self, position, **kw):
        self.g = float(position) if position < 0.6 else 0.7  # closes on the brim at 0.7
        return True

    def gripper_state(self):
        return types.SimpleNamespace(position=self.g)


def _seated(model, p, quat):
    """Joints with the tool at (p, quat) near HOME in the grabbing shape: where the approach left
    the arm."""
    found = grasp.ik_near(
        route_check.ToolModel(open(URDF).read()),
        p,
        quat,
        HOME,
        seeds=40,
        j2_max_deg=-40,
        spread=1.0,
    )
    assert found is not None
    return found[0]


def test_a_can_on_the_bottom_shelf_by_grab_can_from_the_approach(model, monkeypatch):
    front = near(0.10)  # the chair driven 10 cm in from the scan park
    can = item(
        "can", depth=0.05, bottom=-0.37, front=front
    )  # ~ -0.10 m in arm_mount: the bottom shelf
    pushed = []
    monkeypatch.setattr(
        grasp.stream,
        "stream_move",
        lambda arm, path, quat, speed, label, log, **k: (
            pushed.append((label, path.p0, path.p1)) or {}
        ),
    )
    q0 = _seated(
        model, sg.can_point(can, front, CFG) - np.array([0.25, 0, -0.05]), [0, 0.7071, 0, 0.7071]
    )
    arm = Arm(model, q0)
    world = World()
    out = sg.grab_selected(
        can, front=front, cfg=CFG, arm=arm, ctx=Ctx(), log=print, world=world, execute=True
    )
    assert out["route"] == sg.CAN and out["motion_route"] == "hybrid" and out["raised"]
    assert arm.moves == [
        "approach: view -> pre-grasp"
    ]  # one planned joint goal; push and raise streamed
    (_, p0, p1), (_, r0, r1) = pushed
    assert np.allclose(p1, sg.can_point(can, front, CFG), atol=1e-6)
    assert r1[2] - r0[2] == pytest.approx(sg.CAN_RAISE_MAX_M)
    assert grasp.HYBRID_RAISE_M == 0.15 and grasp.CAN_DEPTH_M == 0.061  # put back


@pytest.mark.parametrize(
    "door_deg",
    [
        pytest.param(
            95.0,
            marks=pytest.mark.xfail(
                reason="the arm passes < 5 mm from the door open 95 deg (this fake planner: a "
                "straight joint line)"
            ),
        ),
        180.0,  # the door folded flat against the cabinet's side: out of the arm's way
    ],
)
def test_a_food_container_by_the_take_out_stops_after_its_lift(model, door_deg):
    front = FRONT  # the take-out's pre-grasp (>= 15 cm back) must stay >= 0.70 m out: no closer
    cfg = {**CFG, "door_open_deg": door_deg}
    food = item(
        "food container",
        depth=0.10,
        lateral=0.0,
        bottom=-0.20,
        size=(0.17, 0.17, 0.09),
        front=front,
    )
    q0 = _seated(
        model, np.array([0.607, 0.05, 0.0]), [0, 0.7071, 0, 0.7071]
    )  # in front of the fridge
    arm = Arm(model, q0)
    try:
        out = sg.grab_selected(
            food, front=front, cfg=cfg, arm=arm, ctx=Ctx(), log=print, world=World(), execute=True
        )
    except sg.GrabRefused:
        assert np.allclose(arm.q, q0)  # refused before anything moved
        raise
    assert (
        out["route"] == sg.TAKE_OUT and out["lifted"] and out["withdrawal_planned_to"] is not None
    )
    T = model.fk(arm.q)
    assert T[2, 3] == pytest.approx(out["grasp_point"][2] + CFG["grab_container_lift_m"], abs=0.01)
    assert T[0, 3] == pytest.approx(
        out["grasp_point"][0], abs=0.01
    )  # lifted where it gripped: not withdrawn
    assert take_out.execute_withdrawal.__name__ == "execute_withdrawal"
