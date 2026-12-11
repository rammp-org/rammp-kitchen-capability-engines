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
        self.planned = []  # plan_to_joints' goals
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

    def plan_to_joints(self, q, start):
        self.planned.append(np.asarray(q, float))
        return self._plan(start, np.asarray(q, float))

    def plan_to_pose(self, pos, quat, start, hold=None):
        return self._plan(start, self.model.ik(pos, quat, np.asarray(start, float)))

    def go_to_joint_config(self, q, label, **kw):
        self.moves.append(label)
        self.q = np.asarray(q, float)
        return True

    def execute_joint_trajectory(self, names, points, speed_scale=1.0, gripper=None, **kw):
        points = list(points)
        if gripper is not None:  # the fingers set on the way (#146 7e049d5)
            self.gripper(gripper)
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


@pytest.mark.parametrize("bottom", [-0.37, -0.34])
def test_a_can_on_the_bottom_shelf_by_grab_can_from_the_approach(model, monkeypatch, bottom):
    """A can low in the fridge (~ -0.10 m in arm_mount). 1 cm over the fridge's floor (-0.38) the
    open gripper's spheres are under cuRobo's 3 cm off the floor at every pre-grasp: refused,
    nothing moved. 4 cm over it, grabbed."""
    front = near(0.10)  # the chair driven 10 cm in from the scan park
    can = item("can", depth=0.05, bottom=bottom, front=front)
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
    # the door folded flat (180 deg): open 95 deg, every pre-grasp near this seat puts the forearm
    # 10 cm into it in cuRobo's spheres
    kw = dict(front=front, arm=arm, ctx=Ctx(), log=print, world=world, execute=True)
    cfg = {**CFG, "door_open_deg": 180.0}
    if bottom < -0.35:
        with pytest.raises(
            sg.GrabRefused, match="arm_robotiq_85_base_link vs fridge_peering_bottom"
        ):
            sg.grab_selected(can, cfg=cfg, **kw)
        assert np.allclose(arm.q, q0) and not arm.moves
        return
    out = sg.grab_selected(can, cfg=cfg, **kw)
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
# the logged front puts the can 0.4 cm off the right wall's inside (wall_room refuses it) and its
# far side 1 cm into the back wall: for the arm's reach alone, the fridge round it, the can
# mid-depth and centred
CENTRED = {**CHAIR_FRONT, "origin": np.array([0.89, -0.021, 0.270])}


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
        got, ok = grasp._ik_many(tool_model, p0 + s * (p1 - p0), turn([s])[0], q[None], -hi, hi)
        if not ok[0]:
            return None
        q = got[0]
    return q


CHECKED = []  # (label, the joint path stream_move was given or None)


def _grab_from(model, q0, it, monkeypatch, execute=True, front=None, cfg=None):
    CHECKED.clear()
    logs, pushed = [], []
    monkeypatch.setattr(
        grasp.stream,
        "stream_move",
        lambda arm, path, quat, speed, label, log, **k: (
            pushed.append(label) or CHECKED.append((label, k.get("checked"))) or {}
        ),
    )
    arm = Arm(model, q0)
    t0 = __import__("time").monotonic()
    try:
        out = sg.grab_selected(
            it, front=front or CHAIR_FRONT, cfg=cfg or CFG, arm=arm, ctx=Ctx(), log=logs.append,
            world=World(), execute=execute,
        )  # fmt: skip
    except sg.GrabRefused as e:
        out = e
    return out, arm, logs, pushed, __import__("time").monotonic() - t0


@pytest.mark.parametrize("cls", ["can"])
def test_the_chairs_look_at_is_refused_in_seconds_nothing_moved(model, monkeypatch, cls):
    it = chair_item(cls, CENTRED)
    out, arm, logs, pushed, dt = _grab_from(model, LOOK, it, monkeypatch, front=CENTRED)
    assert isinstance(out, sg.GrabRefused), out
    assert "no pre-grasp within 100 deg" in str(out) and np.allclose(arm.q, LOOK)
    assert not arm.moves and not pushed and dt < 5.0
    assert any("its own process" in m for m in logs)


def test_the_chairs_can_on_the_logged_front_is_too_near_its_wall():
    ok, why = sg.can_reach(chair_item("can"), CHAIR_FRONT, CFG)
    assert not ok and why.startswith("the can is 0.4 cm from the fridge's right wall"), why


def test_the_can_from_the_approachs_line_has_a_near_pre_grasp_and_plans(model, monkeypatch):
    """The approach's intermediate pose: a straight tool line out of the look-at (its branch) to
    0.30 m in front of the can's grasp point. #142's pre-grasp is within its 100 deg of it (J2 at
    most grab_pre_j2_max_deg; #142's -40 costs 115 deg here) and the grab runs: one planned joint
    goal, the streamed push and raise."""
    tool_model = route_check.ToolModel(open(URDF).read())
    can = chair_item("can", CENTRED)
    with sg.constants(grasp, CAN_DEPTH_M=CFG["grab_can_depth_m"], CAN_LATERAL_M=0.0):
        _, p_grasp, _, R = grasp.can_targets(sg.can_centre(can, CENTRED, CFG), 0.0)
    q_mid = _intermediate(tool_model, LOOK, p_grasp - 0.30 * R[:, 2], R)
    assert q_mid is not None and np.degrees(q_mid[1]) > -40.0  # the shoulder up, as it reached
    out, arm, logs, pushed, dt = _grab_from(model, q_mid, can, monkeypatch, front=CENTRED)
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
    # the raise is 1.5 cm (grab_raise_m): J4 stays bent, nothing cut
    assert not any(m.startswith("grab: the raise cut") for m in logs), logs
    # 60 % up, the pads 1.5 cm past the axis: the gripper at true size (its meshes' hulls) clears
    # the shelf (cuRobo's spheres had it 3-5 mm off: twin ip1 measured them 47 mm low)
    assert not any("had no clear pre-grasp" in m for m in logs), logs


# ------------------------------------------------------------------ the twin, 12-08 (gengar)
# runs/cp2-can_pick .. cp4: cuRobo refused #142's pre-grasp as a goal, "goal collides with ..."
# cp2 right_wall 65 mm, shelf_under 35 mm; cp3 right_wall 41, shelf_under 35; cp4 shelf_under 10.
# The front fixed at (0.765, 0.160, 0.2845), 0.45 x 0.84 m, the door hinged left, open 95 deg.

TWIN_FRONT = {**FRONT, "origin": np.array([0.765, 0.160, 0.2845])}
TWIN_CFG = {**CFG, "door_hinge_side": "left", "door_open_deg": 95.0}


def twin_can(centre, size=(0.066, 0.066, 0.122), bottom=None):
    from fridge_peering_mode.items import Item, to_front

    c = np.asarray(centre, dtype=float)
    q = to_front(TWIN_FRONT, c)
    b = q[2] - size[2] / 2 if bottom is None else bottom - TWIN_FRONT["origin"][2]
    return Item(
        "can_1", "can", 0.9, tuple(c), size, float(q[0] - size[0] / 2), float(q[1]),
        float(b + size[2] / 2), float(b), (0, 0, 1, 1), 0,
    )  # fmt: skip


@pytest.mark.parametrize(
    "run, centre, room_cm", [("cp2", [1.04, 0.017, 0.476], 4.2), ("cp3", [1.04, 0.041, 0.476], 6.6)]
)
def test_twin_cans_by_the_right_wall_are_refused_at_grab_ready(run, centre, room_cm):
    """The open fingers span 2 x 8.7 cm in cuRobo's spheres across the fridge (#142's can roll):
    a can whose axis is nearer a wall than that plus cuRobo's 3 cm can't be grasped. Refused by
    can_reach (geometry, no IK), before the approach moves anything."""
    t0 = __import__("time").monotonic()
    ok, why = sg.can_reach(twin_can(centre), TWIN_FRONT, TWIN_CFG)
    assert not ok and why.startswith(f"the can is {room_cm} cm from the fridge's right wall"), why
    assert __import__("time").monotonic() - t0 < 0.05


def _sphere_clearance(q, boxes):
    from fridge_peering_mode import pre_grasp as pg

    return pg.clearance(pg.Spheres(open(URDF).read()), q, boxes)


def test_twin_cp4_can_gets_a_pre_grasp_cuRobo_takes(model, monkeypatch):
    """cp4's demo can mid-shelf, (0.94, 0.12, 0.449), 12.2 cm tall on the shelf at 0.388. #142's
    blind nearest pre-grasp at mid-height (what the twin sent) is in cuRobo's spheres under its 3 cm
    off the lowered shelf_under; the search grasps 70 % up and keeps only pre-grasps whose spheres
    are 3 cm clear of cuRobo's boxes, the push and raise clear of the true ones."""
    from fridge_peering_mode import pre_grasp as pg
    from scipy.spatial.transform import Rotation

    can = twin_can([0.94, 0.12, 0.449], bottom=0.388)
    tool_model = route_check.ToolModel(open(URDF).read())
    scene = sg.pre_scene(can, TWIN_FRONT, TWIN_CFG, None)
    with sg.constants(grasp, CAN_DEPTH_M=CFG["grab_can_depth_m"], CAN_LATERAL_M=0.0):
        _, p_mid, _, R = grasp.can_targets(np.asarray(can.center), 0.0)  # mid-height, as cp4
        _, p70, _, _ = grasp.can_targets(sg.can_centre(can, TWIN_FRONT, TWIN_CFG), 0.0)
    q0 = _intermediate(tool_model, LOOK, p70 - 0.30 * R[:, 2], R)
    assert q0 is not None
    quat = Rotation.from_matrix(R).as_quat()
    with sg.constants(grasp, PRE_J2_MAX_DEG=CFG["grab_pre_j2_max_deg"]):
        blind, _ = grasp.nearest_pre(tool_model, p_mid - 0.08 * R[:, 2], quat, q0, free_j7=True)
    c_blind = _sphere_clearance(blind, scene["goal_boxes"])
    assert c_blind[0] < sg.PRE_CLEAR_M, c_blind  # cuRobo: "goal collides"
    out, arm, logs, pushed, dt = _grab_from(
        model, q0, can, monkeypatch, front=TWIN_FRONT, cfg=TWIN_CFG
    )
    assert isinstance(out, dict), out
    q_pre = np.asarray(arm.planned[0])
    c = _sphere_clearance(q_pre, scene["goal_boxes"])
    assert c[0] >= sg.PRE_CLEAR_M, c
    assert any(m.startswith("grab: pre-grasp ") and "clear" in m for m in logs), logs
    assert arm.moves == ["approach: view -> pre-grasp"] and pushed == ["push", "raise"]
    assert dt < 5.0
    assert pg.SPHERE_BUFFER_M == 0.005


RUN27_FRONT = {**FRONT, "origin": np.array([0.689, 0.0, 0.270])}
RUN27_AIM = [0.2685, -0.7892, 2.9153, -2.2646, -0.5980, 0.1819, 1.9179]


def _run27(model, monkeypatch, guarded, frac=0.6):
    can = item("can", depth=0.249, lateral=-0.061, bottom=0.095, size=(0.066, 0.066, 0.115),
               front=RUN27_FRONT)  # fmt: skip
    cfg = {**CFG, "grab_can_height_frac": frac, "back_wall_measured_m": 0.328}
    if not guarded:
        out, arm, logs, pushed, _ = _grab_from(
            model, np.array(RUN27_AIM), can, monkeypatch, front=RUN27_FRONT, cfg=cfg
        )
        return can, cfg, out, arm, logs, pushed, None
    from fridge_peering_mode import move_guard as mg

    CHECKED.clear()
    logs, pushed, glog = [], [], types.SimpleNamespace(lines=[])
    glog.info = glog.warning = glog.error = glog.lines.append
    monkeypatch.setattr(
        grasp.stream,
        "stream_move",
        lambda arm, path, quat, speed, label, log, **k: pushed.append(label) or {},
    )
    raw = Arm(model, np.array(RUN27_AIM))
    guard = mg.MoveGuard(glog)
    arm = mg.GuardedArm(raw, guard, joints=list(rammp_arm_joints()))
    try:
        out = sg.grab_selected(can, front=RUN27_FRONT, cfg=cfg, arm=arm, ctx=Ctx(), log=logs.append,
                               world=World(), execute=True)  # fmt: skip
    except sg.GrabRefused as e:
        out = e
    return can, cfg, out, raw, logs, pushed, guard


def rammp_arm_joints():
    import rammp_arm

    return getattr(rammp_arm, "JOINTS", [f"joint_{k + 1}" for k in range(7)])


def test_twin_run_27s_can_by_the_back_wall_gets_a_pre_grasp_with_margins(model, monkeypatch):
    """Twin 12-08, run 27: the chair 28.1 cm in, can_1's back 0.315 m in, the wall's face 0.328.
    185af02 moved the wall to the open gripper's reach + 1 cm and every push was then checked on
    its threshold, "10 mm (needs 10)". With the grasp 1.4 cm shallower and the wall where it is,
    60 % puts every candidate's gripper spheres 29.6 mm off the lowered shelf_under (229d2a3: "30
    mm, needs 30"): the height is now chosen with no IK, the lowest that clears both gripper
    checks, 61 % (30.8 mm), and the search runs there only."""
    can, cfg, out, arm, logs, pushed, _ = _run27(model, monkeypatch, guarded=False)
    assert isinstance(out, dict), (out, logs)
    assert any("the grasp pulled 1.4 cm back" in m for m in logs), logs
    assert not any("the back wall moved" in m for m in logs), logs
    assert any("61% up clears them (15 mm, 30.8 mm)" in m for m in logs), logs
    assert not any("60% up the can: no usable pre-grasp" in m for m in logs), logs
    assert any(m.startswith("grab: pre-grasp IK 61% up") for m in logs), logs
    fit, _ = sg.back_wall_fit(can, RUN27_FRONT, cfg, 0.0304)
    scene = sg.pre_scene(can, RUN27_FRONT, fit, None)
    c = _sphere_clearance(np.asarray(arm.planned[0]), scene["goal_boxes"])
    assert c[0] >= sg.PRE_CLEAR_M, c
    assert pushed == ["push", "raise"]


@pytest.mark.parametrize("frac", [0.6, 0.65, 0.7])
def test_twin_run_27s_pre_grasp_is_chosen_for_the_line_that_clears_the_lap(
    model, monkeypatch, frac
):
    """Twin run 27 (229d2a3): at 65 and 70 % the pre-grasp candidates nearest the arm's joints
    lean half_arm_1 over the lap, J1 -0.8 to -0.93 rad: 9.7-9.9 cm from person/lap at the goal,
    under the move guard's 10 cm, so every plan to them was refused. Further down the list (J1
    near the aim's 0.27) the arm stays 11 cm off. pick_pre now scores each candidate by the body
    clearance of the pre-grasp and the push and raise after it, drops those the guard would
    refuse and plans to the most clear; the 10 cm rule is the guard's, unchanged."""
    from fridge_peering_mode import body_layers as bl

    from capability_engine import sim

    _, _, out0, raw0, _, _, _ = _run27(model, monkeypatch, guarded=False, frac=frac)
    # without the body check: the nearest candidate, and the plan to it (here a joint line)
    # passes half_arm_1 under 10 cm from the lap, which the guard refuses; at 65 and 70 % the
    # goal itself is (the twin's 9.7-9.9 cm)
    blind = bl.check_path(np.linspace(RUN27_AIM, raw0.planned[0], 20), sim.make_sim())
    assert blind.person_m < bl.PERSON_CLEAR_M and "half_arm_1" in blind.person_at, blind
    goal = bl.check_path(np.atleast_2d(raw0.planned[0]), sim.make_sim()).person_m
    if frac >= 0.65:
        assert 0.096 < goal < bl.PERSON_CLEAR_M, goal
    can, cfg, out, arm, logs, pushed, guard = _run27(model, monkeypatch, guarded=True, frac=frac)
    assert isinstance(out, dict), (out, logs)
    q_pre = np.asarray(arm.planned[0])
    assert abs(q_pre[0] - RUN27_AIM[0]) < 0.6, q_pre  # the aim's side of J1, not over the lap
    line = [m for m in logs if m.startswith("grab: pre-grasp ") and "from the person" in m]
    assert line and "the line after it 11." in line[0], logs
    assert guard.moves and all(m[5] >= bl.PERSON_CLEAR_M for m in guard.moves), guard.moves
    assert pushed == ["push", "raise"]


def test_a_refused_curobo_plan_moves_to_the_next_candidate(model, monkeypatch):
    """pick_pre: a candidate cuRobo won't plan to is passed over for the next."""
    can = twin_can([0.94, 0.12, 0.449], bottom=0.388)
    tool_model = route_check.ToolModel(open(URDF).read())
    with sg.constants(grasp, CAN_DEPTH_M=CFG["grab_can_depth_m"], CAN_LATERAL_M=0.0):
        _, p70, _, R = grasp.can_targets(sg.can_centre(can, TWIN_FRONT, TWIN_CFG), 0.0)
    q0 = _intermediate(tool_model, LOOK, p70 - 0.30 * R[:, 2], R)
    refuse = [True]

    def first_refused(arm, q, start):
        arm.planned.append(np.asarray(q, float))
        if refuse:
            refuse.pop()
            return Plan(False, "GRAPH_FAIL (test)", np.zeros(0), np.zeros((0, 7)), np.zeros((0, 7)))
        return arm._plan(start, np.asarray(q))

    monkeypatch.setattr(Arm, "plan_to_joints", lambda self, q, s: first_refused(self, q, s))
    out, arm, logs, pushed, dt = _grab_from(
        model, q0, can, monkeypatch, front=TWIN_FRONT, cfg=TWIN_CFG
    )
    assert isinstance(out, dict), out
    assert len(arm.planned) == 2 and not np.allclose(arm.planned[0], arm.planned[1])


def test_the_true_size_gripper_matches_the_twin_at_ip1s_push_end():
    """Twin ip1 (59059b8, cp4's can at 70 %, depth -0.01): at the push's end the Robotiq base's
    mesh was 68.0 mm over the glass shelf (MuJoCo, the twin's meshes). cuRobo's spheres say 21 mm
    (the base link's ring 45 mm out across the jaw); the meshes' hulls (TRUE_SIZE) agree."""
    from fridge_peering_mode import pre_grasp as pg

    q = [0.225659, 0.006158, 2.516513, -1.354885, -1.168002, 0.404625, 2.854404]
    lo, hi = np.array([0.7937, -0.0229, 0.3816]), np.array([1.0856, 0.3427, 0.3876])
    shelf = {"name": "shelf", "position": ((lo + hi) / 2).tolist(), "rpy_deg": [0, 0, 0],
             "dims": (hi - lo).tolist()}  # fmt: skip
    urdf = open(URDF).read()
    p, R, _, _ = route_check.ToolModel(urdf).fk(np.asarray(q))
    assert p == pytest.approx([0.9236, 0.11979, 0.47695], abs=5e-4)
    true = pg.clearance(pg.Spheres(urdf, pg.TRUE_SIZE, buffer=0.0), q, [shelf])
    assert true[0] == pytest.approx(0.068, abs=0.002) and "robotiq_85_base_link" in true[1]
    assert pg.clearance(pg.Spheres(urdf, buffer=0.0), q, [shelf])[0] < 0.025
    g = pg.Gripper(urdf, route_check.ToolModel(urdf).fk)
    assert g.clearance(p, R.as_matrix(), [shelf])[0] == pytest.approx(true[0], abs=1e-4)


# ------------------------------------------------------------------ the take-out over the shelf
# Twin 12-08, 336f671, 26-container-drive: the food container's brim 0.889 m out (the chair 21.1 cm
# in), its shelf estimated at 0.361 (true 0.354), the arm at the aim's end. Refused: "insertion:
# arm_robotiq_85_right_finger_tip_link vs fridge_peering_shelf_under clearance 3.979 mm" at 30 cm,
# 4.430 at 25, 4.726 at 20 (and 4.999 / 4.83 mm at 1.075 / 1.025 m, no drive-in). Those were the
# first samples under 5 mm as the FULLY OPEN lower fingertip came over the shelf's front face
# (check_local_path's default fingers): open it ends 5.7 mm into the shelf at the grasp.
FOOD_FRONT = {**FRONT, "origin": np.array([0.759, 0.0, 0.277])}
FOOD_AIM = np.array([0.2168, -0.7984, 2.9259, -2.2569, -0.3997, 0.1153, 1.7662])


def _food():
    return item(
        "food container", depth=0.13, lateral=0.0, bottom=0.084, size=(0.17, 0.17, 0.09),
        front=FOOD_FRONT,
    )  # fmt: skip


def test_the_take_out_reaches_in_9_mm_over_the_shelf_with_its_fingers_half_closed(model):
    """With #146's finger states (the knuckle at grab_container_grip_open, closed) the twin's
    refused take-out plans whole at its 30 cm stand-off and runs to the lift; the least
    clearance of the line in is 9 mm, at grab_container_clear_min_m (5 mm) without slack."""
    food, logs = _food(), []
    arm = Arm(model, FOOD_AIM)
    cfg = {**CFG, "door_open_deg": 180.0}
    out = sg.grab_selected(
        food, front=FOOD_FRONT, cfg=cfg, arm=arm, ctx=Ctx(), log=logs.append, world=World(),
        execute=True,
    )  # fmt: skip
    assert out["lifted"] and out["pre_grasp"] == pytest.approx([0.564, 0.0, 0.421], abs=0.002)
    (note,) = (m for m in logs if "checked paths" in m)
    insertion = float(note.split("insertion ")[1].split(" mm")[0])
    assert 8.5 <= insertion <= 9.5 and "knuckle 0.40 rad" in note
    # the same grasp, the fingers fully open: inside the estimated shelf
    point = sg.container_point(food, FOOD_FRONT, cfg)
    cand = take_out.grasp_pose(
        model,
        FOOD_AIM,
        point,
        0.30,
        cfg["grab_container_depth_m"],
        0.0,
        20.0,
        sg.heading(FOOD_FRONT),
    )
    q = model.ik(cand["target"], cand["quat"], FOOD_AIM)
    checker = pm.Checker(model, sg.shelf_boxes(food, FOOD_FRONT, cfg))
    try:
        assert checker.clearance(q, closed=False)[0] == pytest.approx(-0.0057, abs=0.001)
        assert checker.clearance(q, closed=0.4)[0] == pytest.approx(0.009, abs=0.0005)
    finally:
        checker.close()


def test_a_gripper_stopped_too_open_is_checked_again_and_never_goes_in(model):
    """The gripper stops 0.14 more open than asked (set_gripper allows 0.15): at the pre-grasp
    #146 checks the line in again at the opening it reports (grip_measured), 0.36: under 5 mm,
    so it stops there, outside the fridge, holding (GrabFailed: the arm moved)."""

    class Wide(Arm):
        def gripper(self, position, **kw):
            self.g = float(position) - 0.14 if position < 0.6 else 0.7
            return True

    arm = Wide(model, FOOD_AIM)
    with pytest.raises(
        sg.GrabFailed, match="STOPPED at the pre-grasp: the gripper stopped at 0.36"
    ):
        sg.grab_selected(
            _food(), front=FOOD_FRONT, cfg={**CFG, "door_open_deg": 180.0}, arm=arm, ctx=Ctx(),
            log=print, world=World(), execute=True,
        )  # fmt: skip
    T = model.fk(arm.q)
    assert T[0, 3] == pytest.approx(0.564, abs=0.005)  # at the pre-grasp, 19.5 cm out of the front


# twin run 28 (7e6f540)'s kind of pre-grasp: cuRobo's IK put the elbow where the arm at the
# pre-grasp is 10.9 cm from the lap and the line in passes it at 9.7 (twin: 10.8 and 9.6)
LAP_ELBOW = np.array([-0.06, -0.9, 3.14, -2.32, -1.2, 0.06, 1.2])


def test_the_take_outs_pre_grasp_elbow_is_chosen_for_the_line_in_lift_and_out(model):
    """cuRobo's IK goal for the take-out's pre-grasp clears the guard (10.9 cm) but the straight
    line in from it would not (9.7 cm, half_arm_1 vs the lap): the take-out plans with
    BodyAwareApproach, which scores the whole line after the pre-grasp (#146's own line in, lift
    and withdrawal) and takes another elbow of the same pose whose line keeps 10 cm. Every move
    sent passes the guard; the 10 cm rule is the guard's own."""
    from fridge_peering_mode import body_layers as bl
    from fridge_peering_mode import move_guard as mg

    from capability_engine import sim

    class LapIK(Arm):
        def plan_to_pose(self, pos, quat, start, hold=None):
            if hold is None:  # the approach: cuRobo's IK, here the run-28 elbow
                return self._plan(start, self.model.ik(pos, quat, LAP_ELBOW, restarts=0))
            return super().plan_to_pose(pos, quat, start, hold)

    food, logs = _food(), []
    glog = types.SimpleNamespace(lines=[])
    glog.info = glog.warning = glog.error = glog.lines.append
    raw = LapIK(model, FOOD_AIM)
    guard = mg.MoveGuard(glog)
    arm = mg.GuardedArm(raw, guard, joints=list(rammp_arm_joints()))
    cfg = {**CFG, "door_open_deg": 180.0}
    # what cuRobo's own goal gives: the goal clear, the line in under 10 cm
    planner = sg.BodyAwareApproach(arm, model, take_out, sg.take_out_cfg(cfg), None, logs.append)
    point = sg.container_point(food, FOOD_FRONT, cfg)
    cand = take_out.grasp_pose(model, FOOD_AIM, point, 0.30, cfg["grab_container_depth_m"], 0.0,
                               20.0, sg.heading(FOOD_FRONT))  # fmt: skip
    pre = cand["target"] - 0.30 * cand["heading"]
    planner._cand = cand
    q_lap = model.ik(pre, cand["quat"], LAP_ELBOW, restarts=0)
    at = bl.check_path(np.atleast_2d(q_lap), sim.make_sim())
    whole, _ = planner.score(q_lap, pre)
    assert at.person_m >= bl.PERSON_CLEAR_M > whole.person_m > 0.095, (at, whole)
    assert "half_arm_1" in whole.person_at
    logs.clear()
    try:
        out = sg.grab_selected(
            food, front=FOOD_FRONT, cfg=cfg, arm=arm, ctx=Ctx(), log=logs.append, world=World(),
            execute=True,
        )  # fmt: skip
    except sg.GrabRefused as e:
        raise AssertionError((str(e), logs)) from e
    assert out["lifted"], logs
    assert any("other elbows of the same pose" in m for m in logs), logs
    chosen = [m for m in logs if m.startswith("grab: the take-out's pre-grasp with J1")]
    assert chosen and "cm from the person" in chosen[0], logs
    assert guard.moves and all(m[5] >= bl.PERSON_CLEAR_M for m in guard.moves), guard.moves
