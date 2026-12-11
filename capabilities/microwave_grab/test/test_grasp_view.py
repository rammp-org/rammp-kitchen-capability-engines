"""grasp_view.py off the robot: the projection, the upright turn, and that the frame draws (in the feed's worker
process: picklable). The drawing tests skip without ramms_ui_tools (the image has it)."""

import pickle

import numpy as np
import pytest

from microwave_grab import grasp_view as gv

try:
    from ramms_ui_tools.render import Overlay, render
except ImportError:  # no ramms_ui_tools
    render = None

K = np.array([[500.0, 0, 320], [0, 500.0, 200], [0, 0, 1]])


def _camera_looking_along_x():
    """arm_mount <- camera: optical axis +x, image right -y, image down -z (an upright camera looking forward)."""
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    return T


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_turned_pixels_land_where_np_rot90_puts_them(turns):
    img = np.zeros((40, 60), np.uint8)
    img[7, 11] = 255
    rot = np.rot90(img, turns)
    ((u, v),) = gv.turn_pixels([[11, 7]], turns, (60, 40))
    assert rot[int(v), int(u)] == 255


def test_an_upright_camera_is_not_turned_and_a_rolled_one_is():
    T = _camera_looking_along_x()
    assert gv.upright_turns(T) == 0
    rolled = T.copy()
    rolled[:3, :3] = T[:3, :3] @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)  # rolled 90 deg about the axis
    turns = gv.upright_turns(rolled)
    assert turns in (1, 3)
    # a point above the optical axis is above the centre once turned
    (uv,), _ = gv.project([[1.0, 0.0, 0.2]], rolled, K)
    ((u, v),) = gv.turn_pixels([uv], turns, (640, 400))
    assert v < 200 if turns % 2 == 0 else v < 320


def test_a_point_ahead_projects_and_one_behind_is_dropped():
    uv, front = gv.project([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], _camera_looking_along_x(), K)
    assert front.tolist() == [True, False]
    np.testing.assert_allclose(uv[0], [320, 200])


def test_the_fingertips_sit_at_the_opening():
    parts = gv.gripper_parts(0.043)
    tips = [p for p in parts if p[2] == gv.TIP[1]]
    inner = sorted(min(abs(x) for x in p[0]) for p in tips)
    assert inner == pytest.approx([0.0215, 0.0215])


def _state():
    ring = np.array([[1.0, 0.08 * np.cos(a), -0.1 + 0.02 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 40)])
    T_tool = gv.tool_pose([0.95, 0.0, -0.1], [0, 0.7071068, 0, 0.7071068])  # approach +x
    return dict(
        outline=ring, grasp=dict(T=T_tool, gap=0.043, target=np.array([0.95, 0, -0.1]), pre=np.array([0.7, 0, -0.1]))
    )


def test_the_layers_are_the_outline_the_gripper_and_the_line_in():
    layers = gv.layers(_state(), _camera_looking_along_x(), K, 0, (640, 400))
    kinds = [type(x).__name__ for x in layers]
    assert kinds.count("Polygons") == 2 and kinds.count("Target") == 1


def test_titles_follow_the_take_out():
    assert gv.title_for({}, "detect")[0] == gv.FINDING
    assert gv.title_for(_state(), "approach")[0] == gv.PLANNED
    assert gv.title_for(_state(), "close")[0] == gv.CLOSING
    assert gv.title_for(_state(), "lift")[0] == gv.HOLDING


@pytest.mark.skipif(render is None, reason="ramms_ui_tools not installed")
def test_the_grasp_frame_draws():
    layers = gv.layers(_state(), _camera_looking_along_x(), K, 0, (640, 400))
    ov = pickle.loads(pickle.dumps(Overlay(title=gv.PLANNED, hints=gv.HINTS_PLANNED, layers=layers)))
    out = render(np.full((400, 640, 3), 128, np.uint8), ov, bgr=False, aspect=1.0, height=720)
    assert out.shape[0] == 720
    assert (out != 128).any()


# -- cuRobo's plans (GraspView.watch_arm) ----------------------------------------------------------------------------


class _Plan:
    def __init__(self, success, q=None, message=""):
        self.success, self.message = success, message
        self.q = np.zeros((0, 7)) if q is None else np.asarray(q, float)


class _Arm:
    """self.arm's two planner calls, answering what `answers` says (a _Plan or an exception)."""

    def __init__(self):
        self.answers = []
        self.calls = []

    def plan_to_pose(self, pos, quat, start_joints, hold=0, *, deadline=None):
        self.calls.append(("pose", pos, quat, start_joints, hold, deadline))
        return self._answer()

    def plan_to_joints(self, q_goal, start_joints, *, deadline=None):
        self.calls.append(("joints", q_goal, start_joints, deadline))
        return self._answer()

    def _answer(self):
        out = self.answers.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def _fk(qs):
    """Joints -> tool points ahead of _camera_looking_along_x: x = 1 + q0, y = q1, z = q2."""
    qs = np.atleast_2d(qs)
    return np.column_stack((1.0 + qs[:, 0], qs[:, 1], qs[:, 2]))


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _view(clock=None):
    logged = []
    view = gv.GraspView(None, None, None, lambda: "plan", logged.append, clock=clock or _Clock())
    return view, logged


def _line(n=50):
    q = np.zeros((n, 7))
    q[:, 0] = np.linspace(0.0, 0.3, n)
    q[:, 1] = np.linspace(-0.1, 0.1, n)
    return q


def test_watching_wraps_the_planner_calls_and_stop_puts_them_back():
    arm = _Arm()
    own = lambda q_goal, start_joints, **kw: _Plan(False)  # noqa: E731 -- an attribute of the instance's own
    arm.plan_to_joints = own
    view, _ = _view()
    view.watch_arm(arm, _fk)
    assert "plan_to_pose" in vars(arm) and arm.plan_to_joints is not own
    view.stop()  # no feed started: still unwatches
    assert "plan_to_pose" not in vars(arm)  # the class's again
    assert arm.plan_to_joints is own
    assert arm.plan_to_pose.__func__ is _Arm.plan_to_pose


def test_a_plan_that_works_is_drawn_along_its_tool_path_and_its_answer_goes_back_untouched():
    arm, plan = _Arm(), _Plan(True, _line())
    arm.answers.append(plan)
    view, _ = _view()
    view.watch_arm(arm, _fk)
    out = arm.plan_to_pose([1.2, 0.0, 0.0], [0, 0, 0, 1], np.zeros(7), 2, deadline=5.0)
    assert out is plan
    assert arm.calls == [("pose", [1.2, 0.0, 0.0], [0, 0, 0, 1], arm.calls[0][3], 2, 5.0)]
    (leg,) = view._legs
    assert leg["ok"] and leg["points"].shape == (gv.FK_SAMPLES, 3)
    np.testing.assert_allclose(leg["points"][0], [1.0, -0.1, 0.0])
    np.testing.assert_allclose(leg["points"][-1], [1.3, 0.1, 0.0])
    ((points, kind, _),) = view.state()["paths"]
    assert kind == gv.CHOSEN and points is leg["points"]


def test_a_refused_plan_is_drawn_start_to_goal_and_fades_out():
    clock = _Clock()
    arm = _Arm()
    arm.answers.append(_Plan(False, message="no plan"))
    view, _ = _view(clock)
    view.watch_arm(arm, _fk)
    goal = np.r_[0.2, 0.05, 0.0, np.zeros(4)]
    assert not arm.plan_to_joints(goal, np.zeros(7)).success
    (leg,) = view._legs
    assert not leg["ok"]
    np.testing.assert_allclose(leg["points"], [[1.0, 0.0, 0.0], [1.2, 0.05, 0.0]])
    assert [k for _, k, _ in view.state()["paths"]] == [gv.REFUSED]
    clock.t += gv.REFUSED_FADE_S + 0.1
    assert "paths" not in view.state()


def test_the_plan_being_checked_marches_and_the_last_few_that_worked_stay():
    arm = _Arm()
    view, _ = _view()
    seen = []

    def answer():
        seen.append([k for _, k, _ in view.state()["paths"]])
        return _Plan(True, _line())

    arm._answer = answer
    view.watch_arm(arm, _fk)
    for _ in range(gv.PATHS_KEPT + 2):
        arm.plan_to_pose([1.2, 0.0, 0.0], [0, 0, 0, 1], np.zeros(7))
    assert seen[0] == [gv.TRYING] and seen[1] == [gv.CHOSEN, gv.TRYING]
    kinds = [k for _, k, _ in view.state()["paths"]]
    assert kinds == [gv.EARLIER] * (gv.PATHS_KEPT - 1) + [gv.CHOSEN]
    assert sum(len(p) for p, _, _ in view.state()["paths"]) <= 200  # the feed's cost stays small


def test_a_failing_fk_or_planner_never_changes_what_the_planner_says():
    def bad_fk(qs):
        raise RuntimeError("no model")

    arm, plan = _Arm(), _Plan(True, _line())
    arm.answers += [plan, plan, ValueError("cuRobo down")]
    view, logged = _view()
    view.watch_arm(arm, bad_fk)
    assert arm.plan_to_pose([1.2, 0, 0], [0, 0, 0, 1], np.zeros(7)) is plan
    assert arm.plan_to_joints(np.zeros(7), np.zeros(7)) is plan
    assert view._legs == [] and len(logged) == 2  # logged once each place, not once each plan
    with pytest.raises(ValueError, match="cuRobo down"):
        arm.plan_to_pose([1.2, 0, 0], [0, 0, 0, 1], np.zeros(7))
    assert view._trying is None


def test_without_the_arms_model_the_plans_still_go_through():
    class _NoModel(_Arm):
        def robot_description(self):
            raise TimeoutError("no /arm/robot_description")

    arm, plan = _NoModel(), _Plan(True, _line())
    arm.answers.append(plan)
    view, logged = _view()
    view.watch_arm(arm)
    assert arm.plan_to_pose([1.2, 0, 0], [0, 0, 0, 1], np.zeros(7)) is plan
    assert logged and "model" in logged[0]


def test_paths_are_drawn_under_the_grasp_and_titled_while_planning():
    view, _ = _view()
    arm = _Arm()
    arm.answers += [_Plan(True, _line()), _Plan(False)]
    view.watch_arm(arm, _fk)
    view.set_container(dict(outline=_state()["outline"]))
    arm.plan_to_pose([1.2, 0, 0], [0, 0, 0, 1], np.zeros(7))
    arm.plan_to_pose([1.4, 0.2, 0], [0, 0, 0, 1], np.zeros(7))
    state = view.state()
    assert gv.title_for(state, "plan") == (gv.PLANNING, gv.HINTS_PATHS)
    drawn = gv.layers({**_state(), **state}, _camera_looking_along_x(), K, 1, (640, 400))
    lines = [x for x in drawn if isinstance(x, gv.PathLine)]
    assert [x.kind for x in lines] == [gv.REFUSED, gv.CHOSEN]
    assert all(x.z < 24.0 for x in lines)  # under the outline and the gripper


def test_a_stand_off_our_checks_refuse_fades_grey_and_only_the_route_stays_blue():
    """12-11: five stand-offs planned in 7 s, each approach found by cuRobo and then refused by the lift's clearance
    check; all stayed blue as if they were routes. Now each fades out and only the stand-off chosen stays."""
    clock = _Clock()
    arm = _Arm()
    view, _ = _view(clock)
    view.watch_arm(arm, _fk)
    arm.answers.append(_Plan(True, _line()))
    arm.plan_to_joints(np.zeros(7), np.zeros(7))  # the move to the view pose: made before the container is found
    view.set_container(dict(outline=_state()["outline"]))
    for reach in (0.30, 0.25):
        arm.answers.append(_Plan(True, _line()))
        arm.plan_to_pose([1.2, 0, 0], [0, 0, 0, 1], np.zeros(7))
        assert [k for _, k, _ in view.state()["paths"]][-1] == gv.CHOSEN
        clock.t += 0.4
        view.refused(f"{reach * 100:g} cm stand-off: lift: clearance 4.9 mm below 5.0 mm")
        assert gv.CHOSEN not in [k for _, k, _ in view.state()["paths"]]
    arm.answers.append(_Plan(True, _line()))
    arm.plan_to_pose([1.2, 0, 0], [0, 0, 0, 1], np.zeros(7))  # the 20 cm one: its checks pass
    kinds = [k for _, k, _ in view.state()["paths"]]
    assert kinds == [gv.REFUSED, gv.REFUSED, gv.CHOSEN]
    clock.t += gv.REFUSED_FADE_S
    assert [k for _, k, _ in view.state()["paths"]] == [gv.CHOSEN]


def test_the_record_says_what_was_drawn_kept_or_refused():
    clock = _Clock()
    walls = iter(float(t) for t in range(1000, 1100))
    view = gv.GraspView(None, None, None, lambda: "plan", print, clock=clock, wall=lambda: next(walls))
    arm = _Arm()
    view.watch_arm(arm, _fk)
    view.set_container(dict(outline=_state()["outline"]))
    arm.answers += [_Plan(True, _line()), _Plan(False, message="IK_FAIL"), _Plan(True, _line())]
    arm.plan_to_pose([1.2, 0, 0], [0, 0, 0, 1], np.zeros(7))
    view.refused("30 cm stand-off: lift clearance")
    arm.plan_to_pose([1.4, 0.2, 0], [0, 0, 0, 1], np.zeros(7))
    arm.plan_to_joints(np.r_[0.2, 0.05, 0.0, np.zeros(4)], np.zeros(7))
    rec = view.record()
    assert rec["container_s"] == 1000.0 and rec["path_near_m"] == gv.PATH_NEAR_M
    first, second, third = rec["plans"]
    assert (first["call"], first["planned"], first["ok"]) == ("plan_to_pose", True, False)
    assert first["refused"] == "30 cm stand-off: lift clearance" and first["refused_s"] > first["answered_s"]
    assert first["points"].shape == (gv.FK_SAMPLES, 3) and first["asked_s"] < first["answered_s"]
    assert (second["planned"], second["refused"]) == (False, None)  # cuRobo's own refusal: drawn start -> goal
    np.testing.assert_allclose(second["points"], [[1.0, 0.0, 0.0], [1.4, 0.2, 0.0]])
    assert (third["call"], third["ok"], third["refused"]) == ("plan_to_joints", True, None)
    assert [p["n"] for p in rec["plans"]] == [0, 1, 2]


def test_a_path_from_the_hand_is_drawn_only_beyond_the_near_cut():
    """At the view pose the tool is 0.117 m in front of the lens, 0.07 m under its axis (12-11's TF), and the
    approach first leaves along the line of sight: that part is not drawn, the part beyond PATH_NEAR_M is."""
    T = _camera_looking_along_x()
    path = np.array([[0.117, 0.0, -0.07], [0.25, 0.0, -0.06], [0.40, 0.0, -0.05], [0.55, 0.05, -0.20]])
    (run,) = gv.project_path(path, T, K)
    assert run[0][1] <= 200 + 500 * 0.06 / gv.PATH_NEAR_M + 1  # starts on the cut, not under the picture
    np.testing.assert_allclose(run[-1], [320 - 500 * 0.05 / 0.55, 200 + 500 * 0.20 / 0.55])


def test_a_path_behind_the_camera_is_cut_at_the_near_plane():
    T = _camera_looking_along_x()
    (run,) = gv.project_path([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.1]], T, K)
    assert len(run) == 2  # the part ahead only, cut where it reaches PATH_NEAR_M
    np.testing.assert_allclose(run[0], [320, 200])
    assert gv.project_path([[-1.0, 0.0, 0.0], [-0.5, 0.2, 0.0]], T, K) == ()
    state = dict(paths=((np.array([[-1.0, 0.0, 0.0], [-0.5, 0.2, 0.0]]), gv.CHOSEN, 0.0),))
    assert gv.layers(state, T, K, 0, (640, 400)) == ()
    # a path that leaves the camera's front and comes back: two runs, nothing of it behind
    runs = gv.project_path([[1.0, 0.1, 0.0], [-1.0, 0.0, 0.0], [1.0, -0.1, 0.0]], T, K)
    assert len(runs) == 2


@pytest.mark.skipif(render is None, reason="ramms_ui_tools not installed")
def test_the_paths_draw():
    paths = (
        (_fk(_line())[::2], gv.EARLIER, 3.0),
        (np.array([[1.0, 0.0, 0.0], [1.3, 0.3, 0.1]]), gv.REFUSED, 0.5),
        (_fk(_line())[::2] + [0, 0, 0.1], gv.CHOSEN, 1.0),
        (np.array([[1.0, 0.0, 0.0], [1.3, -0.2, -0.1]]), gv.TRYING, 0.3),
    )
    layers = gv.layers(dict(paths=paths), _camera_looking_along_x(), K, 0, (640, 400))
    assert len(layers) == 4
    ov = pickle.loads(pickle.dumps(Overlay(title=gv.PLANNING, hints=gv.HINTS_PATHS, layers=layers)))
    out = render(np.full((400, 640, 3), 128, np.uint8), ov, bgr=False, aspect=1.0, height=720)
    assert (out != 128).any()


@pytest.mark.skipif(render is None, reason="ramms_ui_tools not installed")
def test_a_path_leaving_the_picture_is_not_drawn_on_the_bands():
    picture = np.full((400, 640, 3), 128, np.uint8)
    plain = render(picture, Overlay(title=gv.PLANNING, layers=()), bgr=False, aspect=1.0, height=720)
    path = np.array([[1.0, 0.0, 0.0], [0.5, 0.0, -0.3]])  # from the centre to 100 px under the picture
    layers = gv.layers(dict(paths=((path, gv.CHOSEN, 0.0),)), _camera_looking_along_x(), K, 0, (640, 400))
    out = render(picture, Overlay(title=gv.PLANNING, layers=layers), bgr=False, aspect=1.0, height=720)
    drawn = (out != plain).any(axis=2)
    inside = (plain == 128).all(axis=2)  # the picture's pixels
    assert drawn.any() and not (drawn & ~inside).any()


def test_the_chain_puts_the_tool_where_its_joints_say():
    from microwave_grab.kinematics import Chain

    urdf = """<robot name="r">
      <link name="arm_mount"/><link name="a"/><link name="b"/><link name="arm_tool_frame"/>
      <joint name="up" type="fixed"><parent link="arm_mount"/><child link="a"/><origin xyz="0 0 0.1"/></joint>
      <joint name="j1" type="revolute"><parent link="a"/><child link="b"/><axis xyz="0 0 1"/>
        <limit lower="-3" upper="3"/></joint>
      <joint name="out" type="fixed"><parent link="b"/><child link="arm_tool_frame"/><origin xyz="0.5 0 0"/></joint>
    </robot>"""
    chain = Chain(urdf, joints=["j1"])
    np.testing.assert_allclose(chain.positions([[0.0], [np.pi / 2]]), [[0.5, 0, 0.1], [0, 0.5, 0.1]], atol=1e-9)
    pos, quat = chain.poses([np.pi / 2])
    np.testing.assert_allclose(quat[0], [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)], atol=1e-9)
