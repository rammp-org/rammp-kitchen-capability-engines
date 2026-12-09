"""body_layers.py: the planner's seat and person layers, and the arm's clearance from them on
gen_1_5's arm model. The loader runs anywhere with pyyaml; the clearance needs PyBullet and the
arm's meshes, so it runs in the arm test image:

    make test-arm ARGS=capabilities/fridge_peering_mode/test/test_body_layers.py
"""

from pathlib import Path

import numpy as np
import pytest

yaml = pytest.importorskip("yaml")
from fridge_peering_mode import body_layers as bl  # noqa: E402

URDF = Path(__file__).parent / "gen_1_5_arm.urdf"
MESHES = Path("/opt/ros/humble/share/kortex_description")
# gen_1_5 arm_presets.yaml presets.home
HOME = np.array([0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785])
# the twin's seat box at the armrest (demo-twin ws11-fridge/h-gen15/layer_mebot_seat.yaml): the old
# scan's, 7 cm too far forward and 3 cm too low, dropped from the planner's seat on 12-01 (#216)
TWIN_SCAN_05 = bl.Box("seat/scan_05", (-0.25, -0.005, 0.275), (0.1801, 0.0451, 0.0451))
# the arm-side armrest pad as touched on the arm, 12-01 (rammp-deployments mebot_layers.yaml)
TRUE_PAD = ((-0.512, -0.060, 0.318), (-0.142, 0.045, 0.348))
MARGIN = 0.02


def by_name(boxes, name):
    return next(b for b in boxes if b.name == name)


def test_the_planners_layers():
    boxes = bl.load_boxes()
    names = [b.name for b in boxes]
    assert sum(n.startswith("seat/") for n in names) == 18  # "Config layer seat: 18 boxes"
    assert sum(n.startswith("person/") for n in names) == 4
    assert "gen_1_5/curobo" in bl.source() and "rammp-deployments@" in bl.source()
    # padded as cuRobo pads them (world_padding 0.02): the armrest's slab is then the measured pad,
    # in x and y exactly, over its whole 3 cm thickness
    a = by_name(boxes, "seat/armrest")
    lo, hi = np.subtract(a.centre, a.half), np.add(a.centre, a.half)
    np.testing.assert_allclose(lo[:2], TRUE_PAD[0][:2], atol=1e-4)
    np.testing.assert_allclose(hi[:2], TRUE_PAD[1][:2], atol=1e-4)
    assert lo[2] <= TRUE_PAD[0][2] and hi[2] >= TRUE_PAD[1][2]
    lap = by_name(boxes, "person/lap")
    np.testing.assert_allclose(lap.half, np.array([0.4320, 0.3557, 0.0804]) / 2 + 0.02)


def test_no_layer_is_no_check(tmp_path):
    with pytest.raises(OSError):
        bl.load_boxes(tmp_path)
    (tmp_path / "layer_mebot_seat.yaml").write_text(
        "layer: seat\nmeta: {padding_assumed_m: 0.02, frame: arm_mount}\nobstacles: []\n"
    )
    with pytest.raises(ValueError):
        bl.load_boxes(tmp_path, layers=("seat",))


@pytest.fixture(scope="module")
def arm():
    pytest.importorskip("pybullet")
    if not MESHES.exists():
        pytest.skip("needs the Kinova meshes (the arm test image)")
    from capability_engine import sim

    sim.reset_for_tests()
    pair = sim.make_sim(str(URDF))
    yield pair
    bl.forget()
    sim.reset_for_tests()


def test_home_is_clear_on_the_real_chair(arm):
    # the upper arm passes over the armrest: 3.0 cm from the (unmeasured, conservative) bracket
    # and 3.5 cm from the padded pad; 3.8 cm from the pad itself, unpadded
    ok, d, link, box = bl.clear_of_body([HOME], arm, MARGIN)
    assert ok and link == "arm_half_arm_2_link" and box == "seat/armrest_bracket"
    assert d == pytest.approx(0.030, abs=0.003)
    pad = bl.Box(
        "pad",
        tuple(np.mean(TRUE_PAD, axis=0)),
        tuple(np.subtract(TRUE_PAD[1], TRUE_PAD[0]) / 2),
    )
    assert bl.clear_of_body([HOME], arm, 0.0, boxes=[pad])[1] == pytest.approx(0.038, abs=0.003)


def test_the_twins_seat_box_holds_the_upper_arm_at_home(arm):
    # the twin's contact at home (half_arm_1_link on the seat): its old scan box, not the chair
    ok, d, link, box = bl.clear_of_body([HOME], arm, MARGIN, boxes=[TWIN_SCAN_05])
    assert not ok and d < 0.0 and link == "arm_half_arm_1_link" and box == "seat/scan_05"


@pytest.mark.parametrize(
    "joint, deg, box",
    [(1, -15.0, "seat/scan_01_0"), (0, -10.0, "seat/armrest_bracket")],
)
def test_the_upper_arm_flagged_within_the_margin(arm, joint, deg, box):
    # from home, the shoulder lowered (J2) onto the seat pan, or swung (J1) onto the armrest:
    # the path is refused at the waypoint where the upper arm comes within the margin
    path = []
    for k in range(int(abs(deg)) + 1):
        q = HOME.copy()
        q[joint] += np.radians(np.sign(deg) * k)
        path.append(q)
    assert bl.clear_of_body(path[:2], arm, MARGIN)[0]
    ok, d, link, where = bl.clear_of_body(path, arm, MARGIN)
    assert not ok and d < MARGIN
    assert link == "arm_half_arm_2_link" and where == box
    first = next(i for i, q in enumerate(path) if not bl.clear_of_body([q], arm, MARGIN)[0])
    assert 0 < first < len(path) - 1


def test_bodies_made_once(arm):
    import pybullet as pb

    c = arm[1].physics_client_id
    bl.clear_of_body([HOME], arm, MARGIN)
    n = pb.getNumBodies(physicsClientId=c)
    bl.clear_of_body([HOME, HOME], arm, MARGIN)
    assert pb.getNumBodies(physicsClientId=c) == n


def test_home_against_the_person_and_the_seat(arm):
    # the approach's rule (move_guard, chair 12-08): 10 cm from the person's boxes as written, 1 cm
    # from the padded seat. Home passes: the upper arm 10.6 cm from the lap (8.6 padded)
    got = bl.check_path([HOME], arm)
    assert got.ok and got.person_at == "arm_half_arm_1_link vs person/lap"
    assert got.person_m == pytest.approx(0.106, abs=0.003)
    assert got.seat_m == pytest.approx(0.030, abs=0.003)
    padded = bl.load_boxes(layers=("person",))
    assert bl.clear_of_body([HOME], arm, 0.0, padded)[1] == pytest.approx(0.086, abs=0.003)


def test_a_path_within_10_cm_of_the_person_is_refused(arm):
    # from home, the elbow (J4) bent 20 deg: the fingertips come down to 6.8 cm over the lap. Its
    # ends alone pass the seat; the path is refused on the person
    path = [HOME, HOME + np.radians([0, 0, 0, -20, 0, 0, 0])]
    got = bl.check_path(path, arm)
    assert not got.ok and got.person_m < bl.PERSON_CLEAR_M
    assert got.person_at == "arm_robotiq_85_right_finger_tip_link vs person/lap"
    assert "needs 10 cm" in got.why and got.points >= 11
    assert bl.check_path(path[:1] + [HOME + np.radians([0, 0, 0, -5, 0, 0, 0])], arm).ok


# the twin's chair repro (12-08): its look-at and the line's end (rammp-demo-evidence
# 2026-12-08-shelf-view-twin/18-chair-repro/personclear.json), and the forearm it measured against
TWIN_LOOKAT = np.radians([29.9, -112.1, 202.4, -125.0, -20.0, -75.5, 110.7])
TWIN_LINE_END = np.radians([8.5, -45.0, 172.8, -128.1, -26.1, 3.8, 108.2])
FOREARM = [-0.327, -0.0175, 0.388, 0.37, 0.09, 0.08]


def test_out_of_the_look_at_without_passing_over_the_forearm(arm):
    from fridge_peering_mode import base_follow as bf

    fa = bl.forearm_boxes(FOREARM)
    # the look-at is 5.2 cm from the forearm, home 7.1: the rule is "no nearer than that"
    assert bl.clear_of_body([TWIN_LOOKAT], arm, 0.0, fa)[1] == pytest.approx(0.052, abs=0.002)
    assert bl.clear_of_body([HOME], arm, 0.0, fa)[1] == pytest.approx(0.071, abs=0.002)
    paths = dict(bf.joint_paths(TWIN_LOOKAT, TWIN_LINE_END))
    line = bl.check_path(paths["a joint line"].q, arm, forearm=fa)
    assert not line.ok and "forearm" in line.why and line.forearm_m < 0.04
    up = bl.check_path(paths["J2, J6 first, then the rest"].q, arm, forearm=fa)
    assert up.ok and up.forearm_m >= 0.05 and up.person_m >= bl.PERSON_CLEAR_M
    # and its reverse, the way back
    assert bl.check_path(paths["J2, J6 first, then the rest"].q[::-1], arm, forearm=fa).ok


# the twin's run of c904d3b (12-08, 19-chair-c904d3b): the look-at, and the line's end as the
# sim's IK gave it, J3 wrapped to +3.0149 for -3.2683
C904_LOOKAT = np.array([0.5236, -1.9579, -2.7498, -2.1849, -0.3495, -1.3180, 1.9323])
C904_LINE_END = np.array([0.1060, -0.7997, 3.0149, -2.2469, -0.9127, 0.0893, 2.3498])


def test_a_wrapped_line_end_is_checked_the_short_way(arm):
    fa = bl.forearm_boxes(FOREARM)
    got = bl.check_path([C904_LOOKAT, C904_LINE_END], arm, forearm=fa)
    assert got.person_m == pytest.approx(0.105, abs=0.003) and got.person_m >= bl.PERSON_CLEAR_M
    # as a joint line it still passes 3.0 cm over the forearm (its rule: no nearer than the
    # look-at's 5.2 less 5 mm); the line itself is the corridor's joints, checked as they run
    assert not got.ok and "forearm" in got.why and "person/" not in got.why
    assert got.forearm_m == pytest.approx(0.030, abs=0.003)
    # the long way (J3 +330 deg, as c904d3b's densify swept it): through the person
    long_way = np.linspace(C904_LOOKAT, C904_LINE_END, 4)
    long_way[:, 2] = np.linspace(C904_LOOKAT[2], C904_LINE_END[2], 4)  # 110 deg steps, upward
    bad = bl.check_path(long_way, arm, forearm=fa)
    assert not bad.ok and bad.person_m < 0.0


# ------------------------------------------------------------------ the look-at on the arm's branch


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, m):
        self.lines.append(m)

    warning = error = info


class _NoCuRobo:
    """An arm cuRobo can't plan for (twin 64df8af: GRAPH_FAIL at the armrest): the look-at is then
    a joint path to a local IK goal, checked."""

    def plan_to_joints(self, *a, **k):
        from types import SimpleNamespace

        return SimpleNamespace(success=False, message="GRAPH_FAIL")

    plan_to_pose = plan_to_joints


def test_the_twins_look_at_has_a_goal_clear_of_the_armrest_bracket(arm):
    """Twin 12-08, 20-chair-64df8af: all 13 look-at candidates refused, every local IK goal with
    J1 about 10 deg (home 27), half_arm_2 39.5 mm into the armrest bracket. With J1 held (and the
    home and a5edf33 seeds), ranked (level.Goal.key), a goal clears the bracket by at least 2 cm
    and the forearm by 1 cm past approach_forearm_goal_min_m, with the least camera shift that
    does (candidate 4, 5 cm; candidate 0's best is 5.3 cm from the forearm; a11a104 took
    candidate 10, shifted 10 cm, and its line passed the door at 1 cm); one 1.9 cm from the
    forearm (candidate 5, J1 held) is never tried."""
    import types

    import test_approach as ta
    import test_level as tl
    from fridge_peering_mode import arm_views as av
    from fridge_peering_mode import level as lvl
    from fridge_peering_mode import move_guard as mg

    lv = lvl.Level(tl.URDF, tl.T_EE_CAM)
    fa = bl.forearm_boxes(FOREARM)
    (bracket,) = (b for b in bl.load_boxes(layers=("seat",), padded=False)
                  if b.name == "seat/armrest_bracket")  # fmt: skip

    def to_bracket(q):
        return bl.clear_of_body([q], arm, 0.0, [bracket])[1]

    assert to_bracket(tl.A5_LOOKAT) == pytest.approx(0.080, abs=0.005)  # the reference
    log = _Log()
    guard = mg.MoveGuard(log, lambda q: bl.check_path(q, arm, forearm=fa), forearm=fa)
    garm = mg.GuardedArm(_NoCuRobo(), guard)
    cands = tl.twin_candidates(lv)
    plain = [lv.goal(T, tl.HOME)[0] for T in cands]
    assert not any(q is not None and bl.check_path([q], arm, forearm=fa).ok for q in plain)
    # the look-at as arm_views runs it under the guard: every candidate's goals ranked together
    v = object.__new__(av._ArmMoves)
    v._arm, v._log, v._level, v.lookat_level = garm, log, lv, True
    v._ctx = types.SimpleNamespace(checkpoint=lambda: None)
    v._front, v._cfg, v._T_cam_G = ta.front(origin=tuple(tl.TWIN_TARGET)), ta.CFG, np.eye(4)
    v.home_joints, v.lookat_seed = tl.HOME, tl.A5_LOOKAT
    v.lookat_max_joint = np.radians(90.0)
    v._lookat_speed_scale = lambda: 0.5
    p0 = lv.cameras(tl.HOME)[0][:3, 3]
    ps = [T[:3, 3] for T in cands]
    assert np.allclose(ps[0], p0)
    plan, p, why = v._lookat_plan_to(ps, tl.TWIN_TARGET, tl.HOME)
    assert plan is not None, why
    chosen = np.asarray(plan.q[-1])
    assert bl.check_path(plan.q, arm, forearm=fa).ok
    assert to_bracket(chosen) >= 0.02
    d_goal = bl.check_path([chosen], arm, forearm=fa).forearm_m
    assert d_goal >= bl.FOREARM_GOAL_MIN_M + 0.01
    assert v.lookat_chosen.shift == pytest.approx(0.05, abs=1e-3)
    assert any("look-at: candidate 4 (camera shift 0.05 m)" in m for m in log.lines)
    assert any(f"chosen goal is {d_goal * 100:.1f} cm from the user's forearm" in m
               for m in log.lines)  # fmt: skip
    assert any("candidate 5: J1 held goal: 1.4 cm from the user's forearm" in m
               for m in log.lines)  # fmt: skip
    assert not any("move [preview] look-at: to the J1 held goal (forearm 1.4" in m
                   for m in log.lines)  # fmt: skip


def test_the_lines_ik_keeps_the_look_ats_branch(arm):
    """Twin c904d3b's straight line out of the look-at (38.7 cm), the tool's orientation held:
    the sim's IK ends it J5 -52, J7 135 deg; the arm chain's, the elbow pulled toward the look-at
    (SimCorridor with a Level), J5 -26, J7 108, as the chair run drove it. Both clear the user."""
    import test_approach as ta
    import test_level as tl
    from fridge_peering_mode import base_follow as bf
    from fridge_peering_mode import level as lvl

    from capability_engine import sim

    lv = lvl.Level(tl.URDF, tl.T_EE_CAM)
    fa = bl.forearm_boxes(FOREARM)
    scene, rb = arm
    p0, o0 = sim.tool_pose(scene, rb, C904_LOOKAT)
    p1 = sim.tool_pose(scene, rb, C904_LINE_END)[0]
    far = ta.front(origin=(3.0, 0.0, 0.27))  # the fridge out of the way
    ends = {}
    for name, level in (("sim", None), ("chain", lv)):
        c = bf.SimCorridor(far, ta.CFG, (1.0, 0.0, 0.0), C904_LOOKAT, forearm=fa, lv=level)
        try:
            knots = [(0.0, C904_LOOKAT.copy())]
            for k in range(1, 21):
                q = c.ik(p0 + (p1 - p0) * k / 20, o0)
                assert q is not None, (name, k)
                knots.append((np.linalg.norm(p1 - p0) * k / 20, np.array(q)))
            if level is not None:  # the chain's tool is the sim's
                assert np.allclose(sim.tool_pose(scene, rb, knots[-1][1])[0], p1, atol=2e-3)
        finally:
            c.close()
        path = bf.line_joint_path(knots, C904_LOOKAT, 0.10)
        assert bl.check_path(path.q, arm, forearm=fa).ok, name
        ends[name] = np.degrees(knots[-1][1])
    assert ends["sim"][4] == pytest.approx(-52.0, abs=4.0)
    assert ends["chain"][4] == pytest.approx(-26.0, abs=4.0)
    assert ends["chain"][6] == pytest.approx(108.0, abs=4.0)


# twin 12-08, 21-chair-a11a104: the look-at a11a104 chose (candidate 10, the camera 10 cm to the
# hinge side) and can_1 on the fixed front (0.97, 0, 0.27)
C10_LOOKAT = np.array([0.5271, -1.9968, 3.1089, -2.0458, -0.3537, -1.3406, 1.4490])
TWIN_CAN = (1.251, -0.065, 0.415)


def test_the_twins_can_has_a_line_from_the_least_shifted_look_at(arm):
    """From candidate 10 the line to the intermediate passes the door at 1.1 cm (the twin: 1.0;
    needs 2): refused. From the look-at the ranking now picks (candidate 4) the line is clear and
    its joints pass the guard."""
    import types

    import test_approach as ta
    import test_level as tl
    from fridge_peering_mode import approach as ap
    from fridge_peering_mode import arm_views as av
    from fridge_peering_mode import base_follow as bf
    from fridge_peering_mode import level as lvl
    from fridge_peering_mode import move_guard as mg
    from fridge_peering_mode import node
    from fridge_peering_mode import shelf_grab as sg
    from fridge_peering_mode.items import Item, to_front
    from scipy.spatial.transform import Rotation

    from capability_engine import sim

    scene, rb = arm
    # the twin's door of 12-08: modelled and open 95 deg (node.PARAMS since has it folded flat,
    # 4fe80c3, and left out, e04cd07; this test is about the line past it)
    cfg = dict(node.PARAMS, model_door=True, door_open_deg=95.0)
    front = ta.front(origin=(0.97, 0.0, 0.27))
    lv = lvl.Level(tl.URDF, tl.T_EE_CAM)
    fa = bl.forearm_boxes(FOREARM)
    log = _Log()
    guard = mg.MoveGuard(log, lambda q: bl.check_path(q, arm, forearm=fa), forearm=fa)
    v = object.__new__(av._ArmMoves)
    v._arm, v._log, v._level, v.lookat_level = mg.GuardedArm(_NoCuRobo(), guard), log, lv, True
    v._ctx = types.SimpleNamespace(checkpoint=lambda: None)
    v._front, v._cfg, v._T_cam_G = front, cfg, np.eye(4)
    v.home_joints, v.lookat_seed = tl.HOME, tl.A5_LOOKAT
    v.lookat_max_joint = np.radians(90.0)
    v._lookat_speed_scale = lambda: 0.5
    plan, _, why = v._lookat_plan_to([T[:3, 3] for T in tl.twin_candidates(lv)], tl.TWIN_TARGET,
                                     tl.HOME)  # fmt: skip
    assert plan is not None, why
    c = np.asarray(TWIN_CAN)
    size = (0.066, 0.066, 0.122)
    f = to_front(front, c)
    item = Item("can_1", "can", 0.9, tuple(c), size, float(f[0] - size[0] / 2), float(f[1]),
                float(f[2]), float(f[2] - size[2] / 2), (0, 0, 1, 1), 0)  # fmt: skip
    p = bf.params_from(cfg)
    clear = float(cfg["approach_corridor_clear_m"])
    out = {}
    for name, q0 in (("candidate 10", C10_LOOKAT), ("chosen", np.asarray(plan.q[-1]))):
        pos, quat = sim.tool_pose(scene, rb, q0)
        line, why = ap.intermediate_line(
            pos, Rotation.from_quat(quat).as_matrix(), sg.grasp_point(item, front, cfg), front, p
        )
        assert line is not None, why
        check = bf.SimCorridor(front, cfg, (1.0, 0.0, 0.0), q0, clear, fa, lv)
        try:
            got = ap.corridor(line, 0.0, p, check.ik, check.clearance, clear, b_max=0.0)
        finally:
            check.close()
        out[name] = (got, line, q0)
    bad, line, _ = out["candidate 10"]
    assert not bad.ok and "fridge_peering_door" in bad.why
    assert bad.min_clear == pytest.approx(0.011, abs=0.003)
    good, line, q0 = out["chosen"]
    assert good.ok and good.s_max >= line.s_end - 0.005, good.why
    path = bf.line_joint_path(good.joints, q0, p.speed)
    assert guard.check(path.q, "approach: the line to the intermediate", "line").ok
