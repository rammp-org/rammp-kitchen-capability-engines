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


# ------------------------------------------------------------------ the chair, 12-08 night
# Refused on snorlax, the fridge front fixed at (0.765, 0.160, 0.270), the arm at the look-at
# (its largest turn from home 55 deg, the camera at (0.123, 0.054, 0.523)): the can and the low cup,
# "no pre-grasp within 100 deg of the view's joints (the nearest 122 / 126 deg away)", 44 / 47 s.

CHAIR_FRONT = {**FRONT, "origin": np.array([0.765, 0.160, 0.270])}
# the look-at's joints, rebuilt from that log: the tool where the camera was, looking at the front
LOOK = np.radians([12.0, -106.0, 196.0, -99.0, -18.0, -94.0, 77.0])
CHAIR_ITEMS = {"can": [1.07, -0.021, 0.414], "cup": [0.985, 0.047, -0.029]}


def chair_item(cls, front=CHAIR_FRONT, size=(0.066, 0.066, 0.122)):
    """The logged item: its centre in arm_mount, described in the front's axes as items.py does."""
    from fridge_peering_mode.items import Item, to_front

    c = np.asarray(CHAIR_ITEMS[cls], dtype=float)
    q = to_front(front, c)
    return Item(
        f"{cls}_1", cls, 0.9, tuple(c), size, float(q[0] - size[0] / 2), float(q[1]),
        float(q[2]), float(q[2] - size[2] / 2), (0, 0, 1, 1), 0,
    )  # fmt: skip


def _intermediate(tool_model, q0, p1, R1, n=40):
    """The joints at the end of a straight tool line from q0's pose to (p1, R1), followed by IK
    from each step's joints (the branch q0 is on), or None where it cannot follow."""
    from scipy.spatial.transform import Rotation, Slerp

    hi = np.radians(grasp.PRE_LIMIT_DEG)
    p0, R0, *_ = tool_model.fk(q0)
    turn = Slerp([0.0, 1.0], Rotation.concatenate([R0, Rotation.from_matrix(R1)]))
    q = np.asarray(q0, dtype=float)
    for s in np.linspace(0.0, 1.0, n + 1)[1:]:
        q = grasp._ik(tool_model, p0 + s * (p1 - p0), turn([s])[0], q, -hi, hi)
        if q is None:
            return None
    return q


CHECKED = []  # (label, the joint path stream_move was given or None)


def _grab_from(model, q0, it, monkeypatch, execute=True):
    CHECKED.clear()
    logs, pushed = [], []
    monkeypatch.setattr(
        grasp.stream,
        "stream_move",
        lambda arm, path, quat, speed, label, log, **k: pushed.append(label)
        or CHECKED.append((label, k.get("checked")))
        or {},
    )
    arm = Arm(model, q0)
    t0 = __import__("time").monotonic()
    try:
        out = sg.grab_selected(
            it, front=CHAIR_FRONT, cfg=CFG, arm=arm, ctx=Ctx(), log=logs.append, world=World(),
            execute=execute,
        )  # fmt: skip
    except sg.GrabRefused as e:
        out = e
    return out, arm, logs, pushed, __import__("time").monotonic() - t0


@pytest.mark.parametrize("cls", ["can", "cup"])
def test_the_chairs_look_at_is_refused_in_seconds_nothing_moved(model, monkeypatch, cls):
    out, arm, logs, pushed, dt = _grab_from(model, LOOK, chair_item(cls), monkeypatch)
    assert isinstance(out, sg.GrabRefused), out
    assert "no pre-grasp within 100 deg" in str(out) and np.allclose(arm.q, LOOK)
    assert not arm.moves and not pushed and dt < 5.0
    assert any("its own process" in m for m in logs)


def test_the_can_from_the_approachs_line_has_a_near_pre_grasp_and_plans(model, monkeypatch):
    """The approach's intermediate pose: a straight tool line out of the look-at (its branch) to
    0.30 m in front of the can's grasp point. #142's pre-grasp is within its 100 deg of it (J2 at
    most grab_pre_j2_max_deg; #142's -40 costs 115 deg here) and the grab runs: one planned joint
    goal, the streamed push and raise."""
    tool_model = route_check.ToolModel(open(URDF).read())
    can = chair_item("can")
    with sg.constants(grasp, CAN_DEPTH_M=CFG["grab_can_depth_m"], CAN_LATERAL_M=0.0):
        _, p_grasp, _, R = grasp.can_targets(np.asarray(can.center), 0.0)
    q_mid = _intermediate(tool_model, LOOK, p_grasp - 0.30 * R[:, 2], R)
    assert q_mid is not None and np.degrees(q_mid[1]) > -40.0  # the shoulder up, as it reached
    out, arm, logs, pushed, dt = _grab_from(model, q_mid, can, monkeypatch)
    assert isinstance(out, dict), out
    (pre,) = (m for m in logs if m.startswith("pre-grasp "))
    change = int(pre.split("at most ")[1].split(" deg")[0])
    assert change < 60, pre
    assert arm.moves == ["approach: view -> pre-grasp"] and pushed == ["push", "raise"]
    assert out["raised"] and dt < 5.0
    # the push crosses J6 = 0 (the wrist singularity on ee_twist; 12-08 replay: J6 +4.8..-18.1
    # deg, J5 / J7 swing a few deg): the push and the raise follow their checked joint paths
    (w,) = (m for m in logs if m.startswith("grab: push and raise J6"))
    lo, hi = (float(x) for x in w.split("J6 ")[1].split(" deg")[0].split(".."))
    assert lo < 0.0 < hi, w
    assert [label for label, c in CHECKED if c is not None] == ["push", "raise"], w
    (cut,) = (m for m in logs if m.startswith("grab: the raise cut"))  # 14.5 cm stretches J4
