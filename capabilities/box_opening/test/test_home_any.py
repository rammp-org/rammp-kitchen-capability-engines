"""HOME from wherever the arm stands (primitives.home_any, EscapeBodyFree; 2026-11-09, the temporary HOME with
the arm 8 in forward on flatbot's chair): a start inside the chair and user's padding steps out of it first,
never deeper and the tool held; HOME is asked for again; a waypoint along the joint line is tried; and where
nothing plans, the refusal says so."""

from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import FakeClient, flatbot_urdf

from box_opening.constants import HOME
from box_opening.primitives import core
from box_opening.runtime import approach, body
from box_opening.runtime.kinematics import mat_to_quat_xyzw
from box_opening.tasks import cli_common

PKG = Path(__file__).resolve().parents[1]
FLATBOT_WORLD = str(PKG / "config" / "world_flatbot.yaml")
CONTAINER = str(PKG / "config" / "containers" / "ankou_pink.yaml")
DOWN = mat_to_quat_xyzw(np.diag([1.0, -1.0, -1.0]))
START = [0.3, -0.9, -2.6, -1.8, -0.4, -0.7, 1.9]
ROBOT = """robot_cfg:
  kinematics:
    base_link: arm_mount
    collision_sphere_buffer: 0.005
    collision_spheres:
      arm_forearm_link:
      - {center: [0.0, 0.0, 0.0], radius: 0.06}
      arm_bracelet_link:
      - {center: [0.0, 0.0, -0.045], radius: 0.045}
      arm_robotiq_85_base_link:
      - {center: [0.0, 0.0, 0.04], radius: 0.05}
      - {center: [0.0, 0.0, 0.10], radius: 0.035}
"""


@pytest.fixture(autouse=True)
def chain_state(monkeypatch, tmp_path):
    monkeypatch.setenv("BOX_OPENING_STATE", str(tmp_path))
    saved = (approach._ROOT, approach._URDF_PATH, approach._CHAIN, approach._GRAVITY, approach._BODY)
    yield
    approach._ROOT, approach._URDF_PATH, approach._CHAIN, approach._GRAVITY, approach._BODY = saved


def _no_chain_ctx(monkeypatch):
    """A ctx with no arm chain: no body model, no joint limits to step off (the planner's word alone)."""
    monkeypatch.setattr(approach, "chain_ready", lambda: (False, "no URDF in this test"))
    client = SimpleNamespace(joints=lambda: list(START), joint_names=["joint_%d" % i for i in range(1, 8)])
    return SimpleNamespace(client=client)


class Planner:
    """plan_to's stand-in: refuses HOME `home_fails` times from the start, and from anywhere when `from_start_only`
    is False; plans every waypoint. Records (name, start joints, goal) per ask."""

    def __init__(self, home_fails=0, from_start_only=True, waypoints_fail=False):
        self.home_fails, self.from_start_only, self.waypoints_fail = home_fails, from_start_only, waypoints_fail
        self.asked = []

    def __call__(self, at, name, q):
        self.asked.append((name, list(at.joints), list(q)))
        if name == "home":
            from_start = np.allclose(at.joints, START)
            if from_start and self.home_fails > 0:
                self.home_fails -= 1
                raise RuntimeError("planning failed for home: MotionGenStatus.FINETUNE_TRAJOPT_FAIL")
            if not from_start and not self.from_start_only:
                raise RuntimeError("planning failed for home: MotionGenStatus.FINETUNE_TRAJOPT_FAIL")
        elif self.waypoints_fail:
            raise RuntimeError("planning failed for %s" % name)
        return SimpleNamespace(name=name, goal_joints=list(q))


def test_home_is_asked_for_again_before_anything_else(monkeypatch):
    ctx = _no_chain_ctx(monkeypatch)
    plan = Planner(home_fails=core.HOME_TRIES - 1)
    legs = core.home_any(ctx, core.PlanState(joints=list(START), chain=0), HOME, plan, say=lambda s: None)
    assert [leg.name for leg in legs] == ["home"]
    assert [a[0] for a in plan.asked] == ["home"] * core.HOME_TRIES


def test_where_home_never_plans_from_the_start_it_goes_through_a_waypoint_half_way_along_the_joint_line(monkeypatch):
    ctx = _no_chain_ctx(monkeypatch)
    plan = Planner(home_fails=99)
    said = []
    legs = core.home_any(ctx, core.PlanState(joints=list(START), chain=0), HOME, plan, say=said.append)
    assert [leg.name for leg in legs] == ["home-waypoint", "home"]
    waypoint = legs[0].goal_joints
    # half way, each continuous joint the short way round (joint_3: -2.6 to HOME's -2.9033, not a turn)
    assert waypoint == pytest.approx([(a + b) / 2 for a, b in zip(START, HOME, strict=True)], abs=1e-9)
    assert plan.asked[-1] == ("home", waypoint, list(HOME))  # HOME planned from the waypoint
    assert any("through a waypoint 50%" in s for s in said)


def test_where_nothing_plans_the_refusal_names_what_was_tried(monkeypatch):
    ctx = _no_chain_ctx(monkeypatch)
    plan = Planner(home_fails=99, from_start_only=False)
    with pytest.raises(
        RuntimeError,
        match=r"did not plan from here, 3 times directly nor through a waypoint "
        r"50%/25%/75% of the way .*FINETUNE_TRAJOPT_FAIL",
    ):
        core.home_any(ctx, core.PlanState(joints=list(START), chain=0), HOME, plan, say=lambda s: None)


def _traj(start, goal, swing_j1=0.0):
    """A JointTrajectory stand-in from `start` to `goal`, joint_1 taken `swing_j1` rad out past its start midway."""
    mid = [(a + b) / 2 for a, b in zip(start, goal, strict=True)]
    mid[0] = start[0] + swing_j1
    pts = [SimpleNamespace(positions=list(q)) for q in (start, mid, goal)]
    return SimpleNamespace(joint_names=["arm_joint_%d" % i for i in range(1, 8)], points=pts)


class SwingingPlanner(Planner):
    """Plans every leg, but HOME from `swing_from` swings joint_1 0.9 rad out and back (flatbot 2026-11-10)."""

    def __init__(self, swing_from):
        super().__init__()
        self.swing_from = list(swing_from)

    def __call__(self, at, name, q):
        leg = super().__call__(at, name, q)
        swing = 0.9 if name == "home" and np.allclose(at.joints, self.swing_from) else 0.0
        leg.traj = _traj(list(at.joints), list(q), swing)
        return leg


def test_a_plan_home_that_swings_wide_is_refused_at_planning_and_home_goes_through_the_waypoint(monkeypatch):
    ctx = _no_chain_ctx(monkeypatch)
    plan = SwingingPlanner(START)
    said = []
    legs = core.home_any(ctx, core.PlanState(joints=list(START), chain=0), HOME, plan, say=said.append)
    assert [leg.name for leg in legs] == ["home-waypoint", "home"]
    assert [a[0] for a in plan.asked] == ["home", "home-waypoint", "home"]  # asked directly once: it answers alike
    assert any("through a waypoint 50%" in s and "swings wide" in s for s in said)


def test_where_every_plan_swings_wide_the_refusal_says_so(monkeypatch):
    ctx = _no_chain_ctx(monkeypatch)

    class Always(Planner):
        def __call__(self, at, name, q):
            leg = super().__call__(at, name, q)
            leg.traj = _traj(list(at.joints), list(q), 0.9)
            return leg

    with pytest.raises(RuntimeError, match=r"1 times directly .*swings wide .*arm_joint_1 excursion"):
        core.home_any(ctx, core.PlanState(joints=list(START), chain=0), HOME, Always(), say=lambda s: None)


class LongLegsSwing(Planner):
    """Plans every leg, but one whose largest joint moves more than `longest` rad swings joint_1 0.9 rad out and
    back: the planner on an arm whose elbow must straighten and fold the other way (the rig, 2026-11-12: every
    direct plan and most single-waypoint legs from 12 such poses swung, the line in 4 or 6 legs planned clean)."""

    def __init__(self, longest):
        super().__init__()
        self.longest = float(longest)

    def __call__(self, at, name, q):
        leg = super().__call__(at, name, q)
        far = float(np.max(np.abs(np.asarray(q, float) - np.asarray(at.joints, float))))
        leg.traj = _traj(list(at.joints), list(q), 0.9 if far > self.longest else 0.0)
        return leg


SPAN = float(np.max(np.abs(np.asarray(HOME) - np.asarray(START))))  # the joint line's largest joint, 0.67 rad


@pytest.mark.parametrize("longest, n", [(0.30 * SPAN, 4), (0.20 * SPAN, 6)])
def test_where_no_single_waypoint_plans_home_goes_along_the_joint_line_in_short_legs(monkeypatch, longest, n):
    ctx = _no_chain_ctx(monkeypatch)
    plan = LongLegsSwing(longest)
    said = []
    legs = core.home_any(ctx, core.PlanState(joints=list(START), chain=0), HOME, plan, say=said.append)
    assert [leg.name for leg in legs] == ["home-waypoint"] * (n - 1) + ["home"]
    for k, leg in enumerate(legs[:-1], 1):  # the waypoints: k/n of the way along the joint line
        assert leg.goal_joints == pytest.approx([a + (k / n) * (b - a) for a, b in zip(START, HOME, strict=True)])
    asked = plan.asked[-n:]
    assert [a[1] for a in asked] == [list(START)] + [leg.goal_joints for leg in legs[:-1]]  # each from the last end
    assert asked[-1][2] == list(HOME)
    assert any("in %d legs along the joint line" % n in s and "swings wide" in s for s in said)


def test_where_the_joint_line_in_short_legs_does_not_plan_either_the_refusal_names_them(monkeypatch):
    ctx = _no_chain_ctx(monkeypatch)
    with pytest.raises(RuntimeError, match=r"50%/25%/75% of the way along the joint line nor along it in 4/6 legs"):
        core.home_any(
            ctx, core.PlanState(joints=list(START), chain=0), HOME, LongLegsSwing(0.05 * SPAN), say=lambda s: None
        )


def test_a_waypoints_plan_may_end_near_it_and_home_is_planned_from_where_it_ends(monkeypatch):
    # 2026-11-12, the rig: from a pose 25% into a recorded home the planner's waypoint plans ended 0.08-0.32 rad
    # from the waypoint (its FK-pose fallback, the same arm along its self-motion), the client refused each, and
    # no waypoint was left
    ctx = _no_chain_ctx(monkeypatch)
    ctx.client.PLAN_END_RAD = 0.01
    seen = []

    class Near(Planner):
        def __call__(self, at, name, q):
            seen.append((name, ctx.client.PLAN_END_RAD))
            leg = super().__call__(at, name, q)
            if name == "home-waypoint":
                leg.goal_joints = [v + 0.2 for v in q]
            return leg

    plan = Near(home_fails=99)
    legs = core.home_any(ctx, core.PlanState(joints=list(START), chain=0), HOME, plan, say=lambda s: None)
    assert [leg.name for leg in legs] == ["home-waypoint", "home"]
    assert plan.asked[-1] == ("home", legs[0].goal_joints, list(HOME))  # HOME from where the waypoint's plan ended
    assert ("home-waypoint", core.HOME_WAYPOINT_END_RAD) in seen
    assert all(tol == 0.01 for name, tol in seen if name == "home")  # the leg that ends at HOME: the client's own
    assert ctx.client.PLAN_END_RAD == 0.01


def test_the_waypoints_looser_end_is_put_back_whatever_happens():
    class Client:
        PLAN_END_RAD = 0.01

    c = Client()
    with core._EndsWithin(c, 0.35):
        assert c.PLAN_END_RAD == 0.35
    assert c.PLAN_END_RAD == 0.01 and "PLAN_END_RAD" not in vars(c)
    with pytest.raises(RuntimeError), core._EndsWithin(c, 0.35):
        raise RuntimeError("the planner refused")
    assert c.PLAN_END_RAD == 0.01 and "PLAN_END_RAD" not in vars(c)


def test_a_refusals_advice_to_jog_is_said_once():
    assert core._without_jog("the joint line drops the tool 46 mm — jog the arm clear by hand first") == (
        "the joint line drops the tool 46 mm"
    )
    assert core._without_jog(RuntimeError("no step plans (last: x) — jog the arm clear by hand")) == (
        "no step plans (last: x)"
    )
    assert core._without_jog("planning failed for home") == "planning failed for home"


def _body_ctx(monkeypatch, tmp_path, boxes, robot=ROBOT, client=None):
    """flatbot's ctx (bench world, FakeClient) with a body model of `boxes` attached to its chain, the arm's
    spheres from `robot` (a robot.yaml's text)."""
    client = FakeClient() if client is None else client
    monkeypatch.setattr(cli_common, "init_runtime", lambda execute: (object(), client))
    monkeypatch.setattr(cli_common, "_arm_urdf_path", lambda node, frame: flatbot_urdf())
    ctx, _runner = cli_common.build_ctx(Namespace(container=CONTAINER, bench_world=FLATBOT_WORLD, execute=False))
    lines = ["layer: test", "obstacles:"]
    lines += ["  - {name: %s, position: %s, dims: %s}" % (n, list(c), list(d)) for n, c, d in boxes]
    (tmp_path / "layer_test.yaml").write_text("\n".join(lines) + "\n")
    (tmp_path / "robot.yaml").write_text(robot)
    (tmp_path / "planner.yaml").write_text("robot: robot.yaml\nlayers: [layer_test.yaml]\n")
    approach.set_body(body.load(str(tmp_path / "planner.yaml")))
    approach.set_chain_root("arm_mount", flatbot_urdf())
    return ctx, approach._chain(), client


# flatbot's own spheres (its cuRobo robot.yaml, sheppy-local flatbot_fwd8 as on 2026-11-17): link, [(centre, radius)]
_G = [(0.04, 0.04), (0.055, 0.042), (0.078, 0.035)]  # the gripper base's spheres on its axis
_RING = [(0.06, 0.04, 0.032), (0.1, 0.045, 0.026), (0.13, 0.045, 0.022), (0.145, 0.045, 0.018)]  # z, off it, radius
FLATBOT_SPHERES = {
    "arm_base_link": [((0, 0, 0.065), 0.075), ((0, 0, 0.125), 0.065)],
    "arm_shoulder_link": [((0, 0, -0.04), 0.07), ((0, 0, -0.1), 0.072), ((0, 0, -0.16), 0.062)],
    "arm_half_arm_1_link": [((0, 0, 0), 0.062), ((0, -0.06, 0), 0.062), ((0, -0.12, 0), 0.062), ((0, -0.17, 0), 0.06)],
    "arm_half_arm_2_link": [((0, 0, 0), 0.058), ((0, 0, -0.07), 0.056), ((0, 0, -0.15), 0.056), ((0, 0, -0.21), 0.056)],
    "arm_forearm_link": [((0, 0, 0), 0.06), ((0, -0.06, 0), 0.058), ((0, -0.12, 0), 0.058), ((0, -0.17, 0), 0.055)],
    "arm_spherical_wrist_1_link": [((0, 0, 0), 0.06), ((0, 0, -0.085), 0.06)],
    "arm_spherical_wrist_2_link": [((0, 0, 0), 0.055), ((0, -0.085, 0), 0.055)],
    "arm_bracelet_link": [((0, 0, -0.045), 0.045), ((0, -0.05, -0.045), 0.045), ((0.045, 0, -0.05), 0.036)],
    "arm_robotiq_85_base_link": [((0, 0, z), r) for z, r in _G[:2]]
    + [((0, o, z), r) for z, o, r in _RING[:1] for o in (0.04, -0.04)]
    + [((o, 0, z), r) for z, o, r in _RING[:1] for o in (-0.04, 0.04)]
    + [((0, 0, z), r) for z, r in _G[2:]]
    + [(c, r) for z, o, r in _RING[1:] for c in ((0, o, z), (0, -o, z), (-o, 0, z), (o, 0, z))],
    "arm_robotiq_85_left_finger_link": [((-0.010026, 0, 0.019663), 0.03)],
    "arm_robotiq_85_left_finger_tip_link": [((-0.021578, 0, 0.031998), 0.02)],
    "arm_robotiq_85_right_finger_link": [((0.010026, 0, 0.019663), 0.03)],
    "arm_robotiq_85_right_finger_tip_link": [((0.021578, 0, 0.031998), 0.02)],
}
# its chair's seat and person boxes in arm_mount (the planner's padding, 20 mm, is added by body.load)
FLATBOT_SEAT = [
    ("armrest_arm", (-0.3493, -0.0127, 0.3556), (0.3939, 0.1018, 0.051)),
    ("armrest_far", (-0.3493, -0.6888, 0.3556), (0.3939, 0.1017, 0.051)),
    ("backrest", (-0.6467, -0.3508, 0.2841), (0.4238, 0.4827, 0.3794)),
    ("seat", (-0.2783, -0.3636, -0.0319), (0.5424, 0.457, 0.2528)),
    ("knees", (-0.0523, -0.3508, 0.197), (0.7652, 0.4827, 0.0806)),
    ("lap", (-0.1031, -0.3508, 0.2774), (0.6636, 0.4827, 0.0804)),
    ("legs", (-0.0015, -0.3508, -0.182), (0.8668, 0.4827, 0.6776)),
    ("torso", (-0.319, -0.3508, 0.7048), (0.2318, 0.4827, 0.7749)),
]
# where the arm stood on 2026-11-17 when home_arm refused twice: folded back, the forearm 79 mm into
# seat/armrest_arm's padding beside the user, joint_2 0.17 and joint_4 0.10 rad from their limits
ARMREST_START = [-0.004184, -2.071172, 2.978066, -2.476589, 0.097651, -1.271526, 1.397432]


def _robot_yaml(spheres):
    lines = ROBOT.split("    collision_spheres:")[0].splitlines() + ["    collision_spheres:"]
    for link, ss in spheres.items():
        lines.append("      %s:" % link)
        lines += ["      - {center: %s, radius: %s}" % ([float(v) for v in c], r) for c, r in ss]
    return "\n".join(lines) + "\n"


def test_a_start_inside_the_padding_steps_out_first_never_deeper_the_tool_held_and_home_plans_from_its_end(
    monkeypatch, tmp_path
):
    # a slab whose padding the hand stands in, 0.45 over a point 0.6 out in front of the arm
    ctx, chain, client = _body_ctx(monkeypatch, tmp_path, [("slab", (0.6, 0.0, 0.40), (0.30, 0.30, 0.06))])
    q = chain.nearest_solution([0.0, 0.3, 0.0, 1.8, 0.0, 1.0, 1.57], [0.6, 0.0, 0.45], DOWN)
    assert q is not None
    client.live = list(q)
    start_depth = float(chain.body.sphere_depths([q])[0].max())
    assert start_depth > 0.0  # inside the padding: the planner would refuse this start
    plan = Planner()
    said = []
    legs = core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, plan, say=said.append)
    assert [leg.name for leg in legs] == ["escape-body", "home"]
    pts = np.array([p.positions for p in legs[0].traj.points])
    depth = chain.body.sphere_depths(pts)[0].max(axis=1)
    assert np.all(np.diff(depth) <= 1e-6)  # never deeper on the way out
    assert depth[-1] <= -core.ESCAPE_CLEAR_M  # out by the margin
    z = np.array([chain.fk(p)[1][2] for p in pts])
    assert z.min() >= z[0] - core.ESCAPE_DROP_M - 1e-9  # the tool held
    # slowly, in the driver's lightest joint impedance, unguarded (a compliant leg's guard only watches)
    assert legs[0].compliant is True and legs[0].gains == core.GAINS_SOFT and legs[0].guard is None
    assert legs[0].speed == core.ESCAPE_SPEED
    assert plan.asked == [("home", list(pts[-1]), list(HOME))]  # HOME planned from where it ends
    assert any("inside the chair and user's padding" in s for s in said)


def test_a_start_clear_of_the_padding_takes_no_step_out(monkeypatch, tmp_path):
    ctx, chain, client = _body_ctx(monkeypatch, tmp_path, [("far", (-0.8, 0.8, 0.2), (0.1, 0.1, 0.1))])
    q = chain.nearest_solution([0.0, 0.3, 0.0, 1.8, 0.0, 1.0, 1.57], [0.6, 0.0, 0.45], DOWN)
    client.live = list(q)
    assert not core.EscapeBodyFree().needed(q)
    legs = core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, Planner(), say=lambda s: None)
    assert [leg.name for leg in legs] == ["home"]


def test_a_start_just_outside_the_padding_is_close_enough_to_step_clear_first(monkeypatch, tmp_path):
    ctx, chain, client = _body_ctx(monkeypatch, tmp_path, [("slab", (0.6, 0.0, 0.40), (0.30, 0.30, 0.06))])
    q = chain.nearest_solution([0.0, 0.3, 0.0, 1.8, 0.0, 1.0, 1.57], [0.6, 0.0, 0.45], DOWN)
    esc = core.EscapeBodyFree()
    legs, state, _info = esc.plan(ctx, core.PlanState(joints=list(q), chain=0))
    out = np.array(legs[0].goal_joints)  # 10 mm clear: now walk back toward the slab until 5 mm clear
    d_out = float(chain.body.sphere_depths([out])[0].max())
    assert d_out <= -core.ESCAPE_CLEAR_M + 1e-6
    near = None
    for u in np.linspace(0.0, 1.0, 101):
        x = out + u * (np.array(q) - out)
        d = float(chain.body.sphere_depths([x])[0].max())
        if -core.ESCAPE_NEAR_M < d < 0.0:
            near = x
            break
    assert near is not None
    assert "within" in esc.needed(near)  # outside the padding, but close: it steps clear first
    assert not esc.needed(out)


def test_a_tool_low_over_a_known_table_is_lifted_clear_of_it(monkeypatch, tmp_path):
    ctx, chain, client = _body_ctx(monkeypatch, tmp_path, [("far", (-0.8, 0.8, 0.2), (0.1, 0.1, 0.1))])
    q = chain.nearest_solution([0.0, 0.3, 0.0, 1.8, 0.0, 1.0, 1.57], [0.6, 0.0, 0.30], DOWN)
    table = 0.28  # the tool 20 mm over it
    esc = core.EscapeBodyFree()
    assert "20 mm over the table" in esc.needed(q, table)
    legs, _state, info = esc.plan(ctx, core.PlanState(joints=list(q), chain=0), table)
    end = legs[0].goal_joints
    assert chain.fk(end)[1][2] >= table + core.ESCAPE_TABLE_M - 1e-6
    assert info["tool_drop_mm"] <= 1000 * core.ESCAPE_DROP_M + 1e-6
    assert legs[0].gains == core.GAINS_SOFT


def test_off_a_limit_where_the_line_home_would_drop_the_tool_it_steps_clear_softly_then_goes_home(
    monkeypatch, tmp_path
):
    # flatbot 2026-11-10 14:57: the fingers 2 cm over the table, joint_4 0.107 rad from its limit, joint_1 folded
    # 2.6 rad from HOME's: the clear-margin line toward HOME dropped the tool 46 mm, and home_arm refused
    ctx, chain, client = _body_ctx(monkeypatch, tmp_path, [("far", (-0.8, 0.8, 0.2), (0.1, 0.1, 0.1))])
    q = [3.0500, 0.0205, 0.4103, -2.4632, 0.1825, 1.3171, 2.9466]
    client.live = list(q)
    plan = Planner()
    said = []
    legs = core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, plan, say=said.append)
    assert [leg.name for leg in legs] == ["escape-body", "home"]
    step = legs[0]
    assert step.compliant is True and step.gains == core.GAINS_SOFT
    end = np.array(step.goal_joints)
    lo, hi = chain.limits[3]
    assert min(end[3] - lo, hi - end[3]) >= core.ESCAPE_ROOM_RAD - 1e-6  # off joint_4's limit
    pts = np.array([p.positions for p in step.traj.points])
    z = np.array([chain.fk(p)[1][2] for p in pts])
    assert z.min() >= z[0] - core.ESCAPE_DROP_M - 1e-9  # the tool never lower
    assert plan.asked == [("home", list(end), list(HOME))]  # HOME planned from where it ends
    assert any("drops the tool" in s for s in said) and any("lightest joint impedance" in s for s in said)
    assert not any("jog the arm" in s for s in said)  # the limit step's advice is not carried into the soft step's


def test_a_waypoint_whose_plan_ends_inside_the_padding_is_not_a_way_home(monkeypatch, tmp_path):
    ctx, chain, client = _body_ctx(monkeypatch, tmp_path, [("far", (-0.8, 0.8, 0.2), (0.1, 0.1, 0.1))])
    q = chain.nearest_solution([0.0, 0.3, 0.0, 1.8, 0.0, 1.0, 1.57], [0.6, 0.0, 0.40], DOWN)
    client.live = list(q)
    inside = [v + 0.2 for v in q]
    monkeypatch.setattr(chain.body, "pose_clear", lambda w: not np.allclose(w, inside))

    class EndsInside(Planner):
        def __call__(self, at, name, q_goal):
            if name == "home" and np.allclose(at.joints, q):
                raise RuntimeError("planning failed for home: MotionGenStatus.FINETUNE_TRAJOPT_FAIL")
            leg = super().__call__(at, name, q_goal)
            if name == "home-waypoint":
                leg.goal_joints = list(inside)
            return leg

    with pytest.raises(RuntimeError, match=r"home-waypoint ends inside the chair and user's padding"):
        core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, EndsInside(), say=lambda s: None)


# --- a table the run knows: the planner's world holds none, so every planned leg is checked against it ---


class DippingPlanner(Planner):
    """Plans every leg, but HOME from `dip_from` goes through `low` on the way (the tool under the table)."""

    def __init__(self, dip_from, low):
        super().__init__()
        self.dip_from, self.low = list(dip_from), list(low)

    def __call__(self, at, name, q):
        leg = super().__call__(at, name, q)
        via = [self.low] if name == "home" and np.allclose(at.joints, self.dip_from) else []
        pts = [SimpleNamespace(positions=list(p)) for p in [list(at.joints), *via, list(q)]]
        leg.traj = SimpleNamespace(joint_names=["arm_joint_%d" % i for i in range(1, 8)], points=pts)
        return leg


def _over_a_table(monkeypatch, tmp_path):
    """The arm 0.6 out, the tool 0.40 up, over a table at 0.28 the scene camera saw from x 0.45 on; `low`: the
    same hand 30 mm under that table's top."""
    ctx, chain, client = _body_ctx(monkeypatch, tmp_path, [("far", (-0.8, 0.8, 0.2), (0.1, 0.1, 0.1))])
    seed = [0.0, 0.3, 0.0, 1.8, 0.0, 1.0, 1.57]
    q = chain.nearest_solution(seed, [0.6, 0.0, 0.40], DOWN)
    low = chain.nearest_solution(list(q), [0.6, 0.0, 0.25], DOWN)
    assert q is not None and low is not None
    client.live = list(q)
    ctx.worlds.table_top_z = 0.28
    ctx.worlds.table_extent = (0.45, 0.95, -0.40, 0.40)
    return ctx, chain, list(q), list(low)


def test_a_path_that_dips_under_the_table_is_named_and_one_that_stays_over_it_is_not(monkeypatch, tmp_path):
    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)
    up = chain.nearest_solution(list(q), [0.6, 0.0, 0.48], DOWN)
    assert up is not None
    why = core.under_table(chain, chain.body, [q, low, up], 0.28, ctx.worlds.table_extent)
    assert why is not None and "under the table's top" in why
    assert core.under_table(chain, chain.body, [q, up], 0.28, ctx.worlds.table_extent) is None
    # with no extent seen, a dip under both ends is still refused
    assert core.under_table(chain, chain.body, [q, low, up], 0.28, None) is not None
    # a path that starts low may leave: no lower than its start
    assert core.under_table(chain, chain.body, [low, q, up], 0.28, ctx.worlds.table_extent) is None


def test_a_whole_turn_between_two_writings_of_one_pose_is_not_a_path(monkeypatch, tmp_path):
    """The live joints and the planner's branch of them, or a leg's end and the next leg's start, write one pose
    a whole turn apart on a continuous joint: nothing flies between them, and nothing is judged there."""
    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)
    up = chain.nearest_solution(list(q), [0.6, 0.0, 0.48], DOWN)
    turned = lambda p: [v + (2 * np.pi if j == 2 else 0.0) for j, v in enumerate(p)]  # noqa: E731
    ext = ctx.worlds.table_extent
    assert core.under_table(chain, chain.body, [q, turned(q)], 0.28, None) is None
    assert core.under_table(chain, chain.body, [q, turned(q), turned(up)], 0.28, ext) is None
    # a dip is a dip on whichever branch it is written
    assert core.under_table(chain, chain.body, [q, turned(low), up], 0.28, ext) is not None
    pts = [list(q), turned(q)]
    core.under_table(chain, chain.body, pts, 0.28, None)
    assert pts[1] == turned(q)  # the caller's points are left as they were


def test_a_home_planned_under_a_known_table_is_planned_from_the_top_of_a_straight_lift(monkeypatch, tmp_path):
    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)
    plan = DippingPlanner(q, low)
    said = []
    legs = core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, plan, say=said.append)
    assert [leg.name for leg in legs] == ["home-lift", "home"]
    lift = legs[0]
    top = chain.fk(lift.goal_joints)[1]
    assert top[2] == pytest.approx(0.40 + core.HOME_LIFTS_M[0], abs=2e-3)  # the lowest lift HOME plans from
    assert lift.guard is not None and lift.guard.trip == "obstruction"
    assert plan.asked[-1] == ("home", list(lift.goal_joints), list(HOME))
    assert any("went under the table" in s for s in said)


def test_where_every_home_goes_under_the_table_the_refusal_says_so(monkeypatch, tmp_path):
    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)

    class Always(Planner):
        def __call__(self, at, name, q_goal):
            leg = super().__call__(at, name, q_goal)
            pts = [SimpleNamespace(positions=list(p)) for p in (list(at.joints), low, list(q_goal))]
            leg.traj = SimpleNamespace(joint_names=["arm_joint_%d" % i for i in range(1, 8)], points=pts)
            return leg

    with pytest.raises(RuntimeError, match=r"goes under the table"):
        core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, Always(), say=lambda s: None)


def test_with_no_table_known_a_low_plan_is_not_judged(monkeypatch, tmp_path):
    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)
    ctx.worlds.table_top_z = None
    ctx.worlds.table_extent = None
    if ctx.worlds.table_top_z is not None:
        pytest.skip("this bench world carries its own table")
    legs = core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, DippingPlanner(q, low), say=lambda s: None)
    assert [leg.name for leg in legs] == ["home"]


def test_a_waypoint_that_is_itself_under_the_table_is_not_a_way_home(monkeypatch, tmp_path):
    # 2026-11-11, the robot's planner: judged leg by leg, a waypoint under the table is an end of both its legs
    # and passed; six poses homed under the table through one
    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)

    class ThroughLow(Planner):
        """HOME planned directly dips under the table; every waypoint leg ends at `low` instead."""

        def __call__(self, at, name, q_goal):
            leg = super().__call__(at, name, q_goal)
            if name == "home-waypoint":
                seq = [list(at.joints), low]
                leg.goal_joints = list(low)
            elif np.allclose(at.joints, low):
                seq = [low, list(q_goal)]
            else:
                seq = [list(at.joints), low, list(q_goal)]
            pts = [SimpleNamespace(positions=list(p)) for p in seq]
            leg.traj = SimpleNamespace(joint_names=["arm_joint_%d" % i for i in range(1, 8)], points=pts)
            return leg

    with pytest.raises(RuntimeError, match=r"home in \d legs along the joint line goes under the table"):
        core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, ThroughLow(), say=lambda s: None)


def test_where_no_straight_lift_plans_home_a_soft_step_higher_over_the_table_is_tried(monkeypatch, tmp_path):
    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)

    def no_lift(self, ctx, state):
        raise RuntimeError("plan-free lift refused: a joint limit down the line")

    monkeypatch.setattr(core.LiftFree, "plan", no_lift)
    start = chain.nearest_solution(list(q), [0.6, 0.0, 0.36], DOWN)  # the tool 80 mm over the table
    assert start is not None
    ctx.client.live = list(start)
    plan = DippingPlanner(start, low)
    said = []
    legs = core.home_any(ctx, core.PlanState(joints=list(start), chain=0), HOME, plan, say=said.append)
    assert [leg.name for leg in legs] == ["home-rise", "home"]
    rise = legs[0]
    assert rise.compliant is True and rise.gains == core.GAINS_SOFT
    assert chain.fk(rise.goal_joints)[1][2] >= 0.28 + core.HOME_RISES_M[0] - 1e-6
    assert any("soft step up" in s for s in said)


def test_no_table_stands_where_home_itself_rests_under_its_top(monkeypatch, tmp_path):
    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)
    C, r, _ = chain.body.spheres_at(HOME)
    C, r = np.asarray(C, float), np.asarray(r, float)
    i = int(np.argmin(C[:, 2] - r))  # HOME's lowest sphere, on the upper arm beside the base
    top = float(C[i, 2] - r[i]) + 0.03  # a table whose top is 30 mm over that sphere's bottom
    raised = list(HOME)
    raised[1] += 0.5 if chain.body.spheres_at(raised[:1] + [HOME[1] + 0.5] + raised[2:])[0][i][2] > C[i, 2] else -0.5
    Cr, rr, _ = chain.body.spheres_at(raised)
    assert float(np.asarray(Cr, float)[i, 2] - rr[i]) > top  # the same sphere over the top at both ends
    path = [raised, list(HOME), raised]
    assert core.under_table(chain, chain.body, path, top, None) is not None  # judged like any dip...
    assert core.under_table(chain, chain.body, path, top, None, HOME) is None  # ...but not where HOME rests
    # a dip out over the table is still one, HOME named or not
    up = chain.nearest_solution(list(q), [0.6, 0.0, 0.48], DOWN)
    assert core.under_table(chain, chain.body, [q, low, up], 0.28, None, HOME) is not None


def test_the_ways_up_stop_being_tried_once_they_have_taken_too_long_to_plan(monkeypatch, tmp_path):
    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)
    monkeypatch.setattr(core, "HOME_RAISE_S", -1.0)

    class Always(Planner):
        def __call__(self, at, name, q_goal):
            leg = super().__call__(at, name, q_goal)
            pts = [SimpleNamespace(positions=list(p)) for p in (list(at.joints), low, list(q_goal))]
            leg.traj = SimpleNamespace(joint_names=["arm_joint_%d" % i for i in range(1, 8)], points=pts)
            return leg

    plan = Always()
    with pytest.raises(RuntimeError, match=r"lift of 80 mm and any after it were not tried"):
        core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, plan, say=lambda s: None)
    assert [a for _n, a, _g in plan.asked if not np.allclose(a, q)] == []  # nothing planned from the top of a way up


# --- the planner handed the run's measured table while HOME is planned (owner 2026-11-12, worlds.py) ---

START_IN_WORLD = "MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION: the start state collides with the world"


def _table_box_on(monkeypatch):
    """The table box switched on (the node's planner_table_box); the planner's padding is _body_ctx's config's."""
    from box_opening import worlds

    monkeypatch.setenv(worlds.PLANNER_TABLE_BOX_ENV, "1")


class Sees(Planner):
    """Plans every leg, noting the world a leg planned now would name."""

    def __init__(self, ctx):
        super().__init__()
        self.ctx, self.worlds = ctx, []

    def __call__(self, at, name, q):
        self.worlds.append(self.ctx.worlds.push_name("bench", tag="bare")[1])
        return super().__call__(at, name, q)


def test_the_planner_holds_the_measured_table_while_home_is_planned_and_its_own_world_after(monkeypatch, tmp_path):
    from box_opening.worlds import PLANNER_WORLD, table_box

    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)
    _table_box_on(monkeypatch)
    back = []
    ctx.client.planner_own_world = lambda: back.append(ctx.worlds.home_table_held)
    plan, said = Sees(ctx), []
    legs = core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, plan, say=said.append)
    assert [leg.name for leg in legs] == ["home"]
    assert plan.worlds and all(table_box(w) for w in plan.worlds)  # every leg planned inside names the table world
    assert back == [False]  # the planner's own asked back once the plans are made, the table no longer named
    assert ctx.worlds.push_name("bench", tag="bare")[1] == PLANNER_WORLD
    assert any("the planner holds the measured table" in s for s in said)


def test_the_planner_is_sent_the_table_box_before_the_plans_and_an_empty_scene_after(monkeypatch, tmp_path):
    """The client's own set_world and planner_own_world under home_any (the planner's update_scene a stand-in):
    the box is in the planner's world before the first plan is asked for, and cleared once the plans are made."""
    from box_opening.runtime.client import PlannerClient

    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)
    _table_box_on(monkeypatch)
    client, sent = ctx.client, []
    client.world_held = None
    client._send_boxes = lambda boxes, exit_s=None: (sent.append([b["name"] for b in boxes]), (True, "ok"))[1]
    client.set_world = lambda world, exit_s=None: PlannerClient.set_world(client, world, exit_s)
    client.planner_own_world = lambda: PlannerClient.planner_own_world(client)

    class AsPlanLeg(Planner):
        def __call__(self, at, name, q_goal):
            client.set_world(ctx.worlds.push_name("bench", tag="bare")[1])  # as core.plan_leg, before its plan
            assert sent[-1] == ["box_opening_table"]
            return super().__call__(at, name, q_goal)

    core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, AsPlanLeg(), say=lambda s: None)
    assert sent == [["box_opening_table"], []]


def test_a_clear_that_fails_does_not_replace_how_the_home_planning_ended(monkeypatch, tmp_path):
    """The clear after the plans (core._with_the_table's finally) raising: said, and the plans made, or the
    planning's own refusal, are what the caller gets. A second Ctrl+C in it is not caught."""
    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)
    _table_box_on(monkeypatch)

    def broken():
        raise RuntimeError("the context is gone")

    def interrupted():
        raise KeyboardInterrupt

    ctx.client.planner_own_world = broken
    legs = core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, Planner(), say=lambda s: None)
    assert [leg.name for leg in legs] == ["home"]
    plan = Planner(home_fails=99, from_start_only=False, waypoints_fail=True)
    monkeypatch.setattr(core, "START", list(q), raising=False)
    with pytest.raises(RuntimeError) as refused:
        core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, plan, say=lambda s: None)
    assert "the context is gone" not in str(refused.value)
    ctx.client.planner_own_world = interrupted
    with pytest.raises(KeyboardInterrupt):
        core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, Planner(), say=lambda s: None)


def test_the_table_box_is_cleared_where_no_home_plans(monkeypatch, tmp_path):
    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)
    _table_box_on(monkeypatch)
    back = []
    ctx.client.planner_own_world = lambda: back.append(1)
    plan = Planner(home_fails=99, from_start_only=False, waypoints_fail=True)
    monkeypatch.setattr(core, "START", list(q), raising=False)
    with pytest.raises(RuntimeError):
        core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, plan, say=lambda s: None)
    assert back == [1] and not ctx.worlds.home_table_held


def test_the_table_box_is_cleared_where_a_cancel_ends_the_planning(monkeypatch, tmp_path):
    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)
    _table_box_on(monkeypatch)
    back = []
    ctx.client.planner_own_world = lambda: back.append(1)

    def cancelled(at, name, q_goal):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, cancelled, say=lambda s: None)
    assert back == [1] and not ctx.worlds.home_table_held


def test_with_the_table_box_off_home_is_planned_in_the_planners_own_world(monkeypatch, tmp_path):
    from box_opening.worlds import PLANNER_WORLD

    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)
    plan, said = Sees(ctx), []
    core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, plan, say=said.append)
    assert plan.worlds and set(plan.worlds) == {PLANNER_WORLD}
    assert not any("the planner holds" in s for s in said)


def test_a_start_the_planner_refuses_for_its_table_is_lifted_clear_first(monkeypatch, tmp_path):
    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)

    class InTable(Planner):
        def __call__(self, at, name, q_goal):
            if np.allclose(at.joints, q):
                raise RuntimeError("planning failed for %s: %s" % (name, START_IN_WORLD))
            return super().__call__(at, name, q_goal)

    # with no table in the planner's world that refusal is the planner's own word, and nothing is lifted
    with pytest.raises(RuntimeError, match="INVALID_START_STATE"):
        core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, InTable(), say=lambda s: None)
    _table_box_on(monkeypatch)
    said = []
    legs = core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, InTable(), say=said.append)
    assert [leg.name for leg in legs] == ["home-lift", "home"]
    assert any("starts in the table as the planner holds it" in s for s in said)


def test_a_goal_that_would_itself_stand_in_the_planners_table_keeps_the_planner_its_own_world(monkeypatch, tmp_path):
    from box_opening.worlds import PLANNER_WORLD

    ctx, chain, q, low = _over_a_table(monkeypatch, tmp_path)
    _table_box_on(monkeypatch)
    assert core._rests_in(HOME, ctx.worlds.home_table_block()) is None  # HOME rests clear of the table seen
    everywhere = (-2.0, 2.0, -2.0, 2.0, 5.0)  # a block that takes in the whole arm
    assert "under its top" in core._rests_in(HOME, everywhere)
    monkeypatch.setattr(core, "_rests_in", lambda goal, block: "arm_forearm_link 12 mm under its top at x 0.20, y 0.10")
    plan, said = Sees(ctx), []
    core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, plan, say=said.append)
    assert set(plan.worlds) == {PLANNER_WORLD}
    assert any("the planner is not handed the table" in s for s in said)


def test_a_start_whose_own_walk_is_refused_beside_the_user_steps_out_another_way_and_home_plans_from_its_end(
    monkeypatch, tmp_path
):
    # 2026-11-17 on flatbot: home_arm refused twice, "every way clear goes deeper into the padding, lowers the tool
    # more than 5 mm or meets a joint limit ... jog the arm clear by hand". The walk's own step pushed joint_2 and
    # joint_4 off their limits, which drove the forearm deeper. Owner: "make it figure itself out on its own"
    ctx, chain, client = _body_ctx(monkeypatch, tmp_path, FLATBOT_SEAT, robot=_robot_yaml(FLATBOT_SPHERES))
    q = list(ARMREST_START)
    client.live = q
    b = chain.body
    assert 0.075 < float(b.sphere_depths([q])[0].max()) < 0.085  # as on the robot: 79 mm in
    legs, _state, info = core.EscapeBodyFree().plan(ctx, core.PlanState(joints=q, chain=0))
    assert info["around"] > 0  # the walk's own step was refused on the way, and another way taken
    pts = np.array([p.positions for p in legs[0].traj.points])
    depth = b.sphere_depths(pts)[0].max(axis=1)
    assert np.all(depth[1:] <= np.maximum(depth[:-1], -core.ESCAPE_CLEAR_M) + 1e-6)  # never deeper, nor back in
    assert depth[-1] <= -core.ESCAPE_OUT_M  # out of the padding
    assert b.refusal(pts) is None  # into no box, and deeper in none than the start rule lets it, box by box
    z = np.array([chain.fk(list(p))[1][2] for p in pts])
    assert z.min() >= z[0] - core.ESCAPE_DROP_M - 1e-9  # the tool held
    assert np.abs(pts - pts[0]).max() <= core.ESCAPE_MAX_RAD + 1e-9
    assert legs[0].compliant is True and legs[0].gains == core.GAINS_SOFT and legs[0].guard is None
    assert legs[0].speed == core.ESCAPE_SPEED
    again, _s, _i = core.EscapeBodyFree().plan(ctx, core.PlanState(joints=q, chain=0))
    assert np.array_equal(np.array([p.positions for p in again[0].traj.points]), pts)  # the same way every time
    # off the joint limits as far as the planner needs, not ended short of them: on the robot the walk that ended
    # with joint_2 0.172 rad from its limit was refused again by the clear-margin line toward HOME
    rooms = [min(pts[-1][j] - a, b - pts[-1][j]) for j, (a, b) in enumerate(chain.limits) if a is not None]
    assert min(rooms) >= core.ESCAPE_ROOM_RAD
    said = []
    home = core.home_any(ctx, core.PlanState(joints=q, chain=0), HOME, Planner(), say=said.append)
    assert [leg.name for leg in home] == ["escape-body", "home"]  # HOME planned straight from where it ends
    assert np.allclose(home[0].goal_joints, pts[-1])


def test_where_the_walks_own_way_gets_out_no_other_way_is_taken(monkeypatch, tmp_path):
    ctx, chain, client = _body_ctx(monkeypatch, tmp_path, [("slab", (0.6, 0.0, 0.40), (0.30, 0.30, 0.06))])
    q = chain.nearest_solution([0.0, 0.3, 0.0, 1.8, 0.0, 1.0, 1.57], [0.6, 0.0, 0.45], DOWN)
    _legs, _state, info = core.EscapeBodyFree().plan(ctx, core.PlanState(joints=list(q), chain=0))
    assert info["around"] == 0


def test_where_the_only_ways_out_go_into_the_user_it_still_refuses_and_says_to_jog(monkeypatch, tmp_path):
    # the forearm as one sphere at the elbow (ROBOT): out of the armrest's padding it goes only down, into the lap's
    ctx, chain, client = _body_ctx(monkeypatch, tmp_path, FLATBOT_SEAT)
    q = list(ARMREST_START)
    assert float(chain.body.sphere_depths([q])[0].max()) > 0.0
    with pytest.raises(RuntimeError, match="jog the arm clear by hand$"):
        core.EscapeBodyFree().plan(ctx, core.PlanState(joints=q, chain=0))


# -- the step out of the padding, flown as it is planned and judged where the arm stands -----------------------
# (RAMMP 1.5, 2026-11-19: the arm is parked inside the padding at the start of every run, the step out ended
# 13.8 mm outside it by command, and home was planned from that commanded end)
SLAB = [("slab", (0.6, 0.0, 0.40), (0.30, 0.30, 0.06))]


def _in_the_slab(monkeypatch, tmp_path, client=None):
    """(ctx, chain, client, q): the arm standing with its hand in the slab's padding."""
    ctx, chain, client = _body_ctx(monkeypatch, tmp_path, SLAB, client=client)
    q = [float(v) for v in chain.nearest_solution([0.0, 0.3, 0.0, 1.8, 0.0, 1.0, 1.57], [0.6, 0.0, 0.45], DOWN)]
    client.live = list(q)
    assert float(chain.body.sphere_depths([q])[0].max()) > 0.0
    return ctx, chain, client, q


def _outside(chain, q):
    return -float(chain.body.sphere_depths([list(q)])[0].max())


class Hangs:
    """home_any's `fly`, standing in for an arm that gets `part` of the way along each step it is flown and
    stands there: (the legs flown, where it stood after each)."""

    def __init__(self, part):
        self.part, self.flown, self.stood = part, [], []

    def __call__(self, legs):
        a = np.array(legs[0].traj.points[0].positions, float)
        b = np.array(legs[-1].traj.points[-1].positions, float)
        self.flown.append(legs)
        self.stood.append([float(v) for v in a + self.part * (b - a)])
        return list(self.stood[-1])


def test_a_step_out_that_is_flown_is_asked_past_the_margin_and_home_is_planned_from_where_the_arm_stands(
    monkeypatch, tmp_path
):
    ctx, chain, _client, q = _in_the_slab(monkeypatch, tmp_path)
    plan, hangs, said = Planner(), Hangs(0.97), []
    legs = core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, plan, say=said.append, fly=hangs)
    assert [leg.name for leg in legs] == ["home"]  # the step is flown already: what is left to fly
    assert len(hangs.flown) == 1 and [leg.name for leg in hangs.flown[0]] == ["escape-body"]
    end = hangs.flown[0][-1].traj.points[-1].positions
    # asked for the margin and its allowance, by command (40 mm, where the old step stopped at 10)
    assert _outside(chain, end) >= core.ESCAPE_STAND_M + core.ESCAPE_SAG_M - 1e-6
    assert core.ESCAPE_STAND_M == 0.030 and core.ESCAPE_SAG_M == 0.010
    stood = hangs.stood[0]
    assert not np.allclose(stood, end) and _outside(chain, stood) >= core.ESCAPE_STAND_M
    # home is planned from the MEASURED joints, never from the step's commanded end
    assert plan.asked == [("home", stood, list(HOME))]
    assert any("flown now, and HOME is planned from where the arm then stands" in s for s in said)
    assert any("the arm stands" in s and "mm outside the padding (asked" in s for s in said)


def test_an_arm_that_hangs_short_of_the_steps_end_steps_again_from_where_it_stands(monkeypatch, tmp_path):
    ctx, chain, _client, q = _in_the_slab(monkeypatch, tmp_path)
    plan, hangs, said = Planner(), Hangs(0.6), []
    legs = core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, plan, say=said.append, fly=hangs)
    assert [leg.name for leg in legs] == ["home"]
    assert 2 <= len(hangs.flown) <= core.ESCAPE_ROUNDS
    assert 0.0 < _outside(chain, hangs.stood[0]) < core.ESCAPE_STAND_M  # out of the padding, short of the margin
    # the next step starts where the arm stands (its measured joints), and is asked further than the first was
    assert list(hangs.flown[1][0].traj.points[0].positions) == pytest.approx(hangs.stood[0])
    ends = [_outside(chain, f[-1].traj.points[-1].positions) for f in hangs.flown]
    assert ends[1] > ends[0] + 0.005
    assert _outside(chain, hangs.stood[-1]) >= core.ESCAPE_STAND_M - 1e-6
    assert plan.asked == [("home", hangs.stood[-1], list(HOME))]
    assert any("short of the 30 mm it must stand clear by" in s for s in said)
    # the tool held over the first step's floor through every step
    z0 = chain.fk(q)[1][2]
    for flown in hangs.flown:
        z = [chain.fk(list(p.positions))[1][2] for p in flown[0].traj.points]
        assert min(z) >= z0 - core.ESCAPE_DROP_M - 1e-9


def test_an_arm_that_cannot_be_brought_clear_by_the_margin_stops_there_and_no_home_is_planned(monkeypatch, tmp_path):
    ctx, chain, _client, q = _in_the_slab(monkeypatch, tmp_path)
    for part, where in ((0.0, "INSIDE"), (0.1, "outside|INSIDE")):  # it does not move at all; it barely does
        plan, hangs = Planner(), Hangs(part)
        with pytest.raises(core.StepOutStopped) as stop:
            core.home_any(ctx, core.PlanState(joints=list(q), chain=0), HOME, plan, say=lambda s: None, fly=hangs)
        said = str(stop.value)
        assert len(hangs.flown) == core.ESCAPE_ROUNDS == 3
        assert plan.asked == []  # no way home was planned from an arm that is not clear
        assert "the chair and user's padding after 3 steps out of it, short of the 30 mm it must stand clear by" in said
        assert "the arm holds where it stands" in said and said.endswith("jog the arm clear by hand")
        assert _outside(chain, hangs.stood[-1]) < core.ESCAPE_STAND_M
        import re

        assert re.search(r"the arm stands \d+ mm (%s) the chair" % where, said)


def test_a_step_out_that_does_not_fly_to_its_end_stops_there(monkeypatch, tmp_path):
    from conftest import runner as make_runner

    ctx, _chain, client, q = _in_the_slab(monkeypatch, tmp_path)
    fly = core.flown_then_measured(ctx, make_runner(client, tmp_path))
    step, _end, _info = core.EscapeBodyFree().plan(ctx, core.PlanState(joints=list(q), chain=0))
    client.live = list(q)
    stills = len(client.stills)
    assert fly(step) == pytest.approx(list(step[-1].goal_joints))  # flown, still, and read from the arm
    assert len(client.executed) == 1 and len(client.stills) == stills + 1
    client.live = list(q)
    client.exec_script = [("failed", {"message": "driver fault", "progress": 0.4, "torque_peak": 0.0})]
    with pytest.raises(core.StepOutStopped, match="did not fly to its end .* the arm holds where it stopped"):
        fly(step)


class HangsClient(FakeClient):
    """An arm that gets `part` of the way along every soft step (the step out of the padding) and stands
    there; every other motion arrives."""

    part = 0.6

    def execute(self, traj_, speed, **kw):
        a = np.array(traj_.points[0].positions, float)
        b = np.array(traj_.points[-1].positions, float)
        out = super().execute(traj_, speed, **kw)
        if kw.get("gains") == core.GAINS_SOFT:
            self.live = [float(v) for v in a + self.part * (b - a)]
            self.stood = getattr(self, "stood", []) + [list(self.live)]
        return out


def test_a_runs_first_home_flies_the_step_out_reads_the_arm_and_plans_home_from_there(monkeypatch, tmp_path, capsys):
    """press_demo.home_first with the arm parked inside the padding (RAMMP 1.5: every run's first motion)."""
    from conftest import runner as make_runner

    from box_opening.tasks import press_demo

    ctx, chain, client, q = _in_the_slab(monkeypatch, tmp_path, client=HangsClient())
    assert press_demo.home_first(ctx, make_runner(client, tmp_path), True, list(HOME))
    assert len(client.stood) >= 2  # short after the first step: stepped again
    assert _outside(chain, client.stood[0]) < core.ESCAPE_STAND_M <= _outside(chain, client.stood[-1]) + 1e-3
    # home was asked of the planner once, from where the arm stood after its last step, by its own joints
    assert client.joint_starts == [pytest.approx(client.stood[-1])]
    assert client.joint_targets[-1] == pytest.approx(list(HOME))
    assert client.exec_starts[-1] == pytest.approx(client.stood[-1]) and client.live == pytest.approx(list(HOME))
    assert len(client.stills) >= len(client.stood)  # it stood still before each reading
    out = capsys.readouterr().out
    assert "flown now, and home is planned from where the arm then stands" in out
    # a preview flies nothing: the step is shown, and home planned from its commanded end as before
    client.live = list(q)
    client.joint_starts.clear()
    flown = len(client.executed)
    assert press_demo.home_first(ctx, make_runner(client, tmp_path), False, list(HOME))
    assert len(client.executed) == flown and len(client.joint_starts) == 1


def test_a_runs_first_home_stops_with_the_arm_holding_where_the_step_out_cannot_bring_it_clear(
    monkeypatch, tmp_path, capsys
):
    from conftest import runner as make_runner

    from box_opening.tasks import press_demo

    client = HangsClient()
    client.part = 0.0  # the arm does not give: it stands where it stood
    ctx, _chain, client, q = _in_the_slab(monkeypatch, tmp_path, client=client)
    with pytest.raises(core.StepOutStopped):  # said, then raised: main ends the run as an arm that holds
        press_demo.home_first(ctx, make_runner(client, tmp_path), True, list(HOME))
    assert client.joint_starts == []  # no home was planned, so none flew
    assert len(client.executed) == core.ESCAPE_ROUNDS and client.live == pytest.approx(q)
    out = capsys.readouterr().out
    last = [ln for ln in out.splitlines() if "STOP" in ln][-1]
    assert "[press_demo] STOP: the step out of the chair and user's padding did not bring the arm clear" in last
    assert "the arm holds where it stands" in last and "No way to the rest pose was planned" in last
    assert "not starting" not in last and "nothing moved" not in last.lower()
    # the run ends with exit 1 on it (test_press_demo_main), which the node reads from that line as an arm
    # that holds: never as exit 3's not_home, a start that may simply be asked for again
    from box_opening import node

    err = node.error_for("open_box", 1, out.splitlines())
    assert err.error_code == "arm_holds" and err.recoverable is False
    assert node.error_for("open_box", 3, out.splitlines()).error_code == "not_home"


class HomeRefusedClient(HangsClient):
    """HangsClient whose planner refuses every way home: from where the step out leaves the arm too."""

    def plan_to_joints(self, q7, start_joints):
        super().plan_to_joints(q7, start_joints)
        return SimpleNamespace(success=False, message="MotionGenStatus.TRAJOPT_FAIL", trajectory=None)


def test_a_runs_first_home_refused_after_the_step_out_flew_stops_with_the_arm_holding(monkeypatch, tmp_path, capsys):
    """Review of 2026-12-02: the step out of the padding flies while home is planned. Where it flew and home was
    then refused, home_first said "not starting ... the arm is probably down at the table" and returned False,
    which main ends exit 3 (not_home, recoverable) though the arm had moved. It ends as an arm that holds, as
    where the step out falls short: its STOP line, then StepOutStopped (main's exit 1)."""
    from conftest import runner as make_runner

    from box_opening import node
    from box_opening.tasks import press_demo

    ctx, _chain, client, q = _in_the_slab(monkeypatch, tmp_path, client=HomeRefusedClient())
    with pytest.raises(core.StepOutStopped):
        press_demo.home_first(ctx, make_runner(client, tmp_path), True, list(HOME))
    assert len(client.stood) >= 1 and len(client.executed) == len(client.stood)  # the steps out flew, no home
    assert client.joint_starts[0] == pytest.approx(client.stood[-1])  # home asked for from where the arm stood
    out = capsys.readouterr().out
    assert "not starting" not in out and "probably down at the table" not in out
    last = [ln for ln in out.splitlines() if "STOP" in ln][-1]
    assert "[press_demo] STOP: the step out of the chair and user's padding flew, and no way to the rest pose" in last
    assert "The arm holds where it stands" in last and "nothing moved" not in last.lower()
    err = node.error_for("open_box", 1, out.splitlines())
    assert err.error_code == "arm_holds" and err.recoverable is False
    # a preview flies no step: the same refusal is still a start refused with nothing moved (exit 3)
    client.live = list(q)
    flown = len(client.executed)
    assert not press_demo.home_first(ctx, make_runner(client, tmp_path), False, list(HOME))
    assert len(client.executed) == flown and "not starting" in capsys.readouterr().out


def test_home_arm_flies_the_step_out_as_it_plans_only_when_it_executes(monkeypatch, tmp_path):
    import sys

    from box_opening.tasks import home_arm

    client = FakeClient()
    monkeypatch.setattr(cli_common, "init_runtime", lambda execute: (object(), client))
    monkeypatch.setattr(cli_common, "_arm_urdf_path", lambda node, frame: flatbot_urdf())
    seen = []
    monkeypatch.setattr(home_arm, "home_any", lambda ctx, state, goal, plan_to, **kw: seen.append(kw.get("fly")) or [])
    argv = [
        "home_arm",
        "--container",
        CONTAINER,
        "--bench-world",
        FLATBOT_WORLD,
        "--body-layers",
        "",
        "--rest-pose",
        "",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    home_arm.main()
    monkeypatch.setattr(sys, "argv", [*argv, "--execute"])
    home_arm.main()
    assert seen[0] is None and callable(seen[1])

    def stopped(ctx, state, goal, plan_to, **kw):
        raise core.StepOutStopped(
            "the arm stands 4 mm outside the chair and user's padding — the arm holds where it stands"
        )

    monkeypatch.setattr(home_arm, "home_any", stopped)
    with pytest.raises(SystemExit) as stop:
        home_arm.main()
    assert str(stop.value).startswith("STOP: the step out of the chair and user's padding did not bring the arm clear")
    assert "plan refused" not in str(stop.value)
