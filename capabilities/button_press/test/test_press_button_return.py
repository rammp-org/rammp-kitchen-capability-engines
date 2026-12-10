"""Leaving the panel: back straight out before any cuRobo move, and never cuRobo right at the panel.
Going home (Run.go_home): to the start JOINTS, after the run's own failures too; a driver failure or a
cancel holds. A cuRobo move refused at a joint limit turns that joint off it and tries once more.

2026-10-14: the return to start handed the whole move to cuRobo with the fingertips 2 cm from the
button; cuRobo's world has no microwave, and its path swept the gripper into it. Runs Run's moves
against a stand-in arm that records what would be sent (no ROS, nothing moves).
"""

import argparse
from types import SimpleNamespace

import numpy as np
import pytest

pb = pytest.importorskip("button_press.press_button")  # needs rclpy + rammp interfaces
from capability_engine import StreamClosed  # noqa: E402

from button_press import Abort, MotionFailed  # noqa: E402

N_OUT = np.array([-0.993, 0.104, 0.053]) / np.linalg.norm([-0.993, 0.104, 0.053])  # out of the panel, toward the arm
SPOT = np.array([0.675, -0.317, 0.077])  # the pre-press spot
HOME = np.array([0.577, 0.001, 0.433])
BUTTON = SPOT - 0.06 * N_OUT  # the pre-press spot is 6 cm out of the panel
Q_HOME = np.array([0.0, 0.26, 3.14, -2.27, 0.0, 0.96, 1.57])  # the start joints
LIMIT_REFUSAL = (
    "back to start: go_to_joint_config failed: RammpArm: back to start ended PLANNING_FAILED START_IN_LIMIT_MARGIN: "
    "start: arm_joint_6 is 0.000 rad from its position limit [-2.090, 2.090], inside joint_limit_margin_rad 0.100"
)


class FakeArm:
    def __init__(self, p):
        self.p, self.R = np.asarray(p, float), np.eye(3)
        self.q = Q_HOME + 0.5  # away from the start
        self.refuse = []  # go_to_joints raises these first, one per call

    def ee_pose(self):
        return self.p, self.R

    def joints(self):
        return self.q


def run_at(p, execute=True, fail=()):
    """A Run whose straight moves and cuRobo moves are recorded; straight legs named in `fail` abort."""
    run = pb.Run.__new__(pb.Run)
    run.args = argparse.Namespace(execute=execute, presses=1, no_return=False, push_mm=1.0, stop_nm=4.0)
    run.arm = FakeArm(p)
    run.sent, run.speeds, run.durations = [], {}, {}

    def move(
        path,
        name,
        track_abort_m=pb.TRACK_ABORT_M,
        cart_speed=pb.CART_SPEED,
        collide=True,
        min_duration_s=1.0,
        check_points=None,
    ):
        if not execute:
            return
        run.sent.append(("straight", name, path))
        run.speeds[name] = cart_speed
        run.durations[name] = min_duration_s
        run.collide[name] = collide
        if name in fail:
            run.arm.p = np.asarray(path[0][0], float)  # stopped partway along the leg
            raise Abort(f"{name}: ended 1.2 cm from the target -- HOLDING HERE")
        run.arm.p = np.asarray(path[-1][0], float)

    def long_move(p, Rm, name, speed_scale=None):
        run.sent.append(("curobo", name, p))
        run.speeds[name] = speed_scale
        run.arm.p = np.asarray(p, float)

    def go_to_joints(q, name, log, speed_scale=None):
        if run.arm.refuse:
            raise MotionFailed(run.arm.refuse.pop(0))
        run.sent.append(("curobo joints", name, q))
        run.speeds[name] = speed_scale
        run.arm.p, run.arm.q = HOME, np.asarray(q, float)

    def go_to_preset(preset, name, log, speed_scale=None):
        if run.arm.refuse:
            raise MotionFailed(run.arm.refuse.pop(0))
        run.sent.append(("curobo preset", name, preset))
        run.speeds[name] = speed_scale
        run.arm.p = HOME

    def turn_off_limit(error, name, log):
        if "START_IN_LIMIT_MARGIN" not in error:
            return False
        run.sent.append(("turn off limit", name, None))
        return True

    run.arm.go_to_joints, run.arm.go_to_preset, run.arm.turn_off_limit = go_to_joints, go_to_preset, turn_off_limit
    run.q0, run.panel, run.world = Q_HOME, (BUTTON, N_OUT), SimpleNamespace(loaded=[{"name": "microwave"}])
    run.move, run.long_move, run.log = move, long_move, lambda rec: None
    run.collide = {}  # leg name -> whether run.move was asked to clearance-check it
    run.check_leg = lambda name, q, knots: (1.0, "")  # collision.py has its own tests
    run.reanchor_seed = lambda why: run.sent.append(("reseed", why, None))
    return run


def test_go_home_backs_straight_out_first_then_goes_to_the_start_joints():
    run = run_at(SPOT)
    run.go_home()
    kinds = [(k, n) for k, n, _ in run.sent]
    assert kinds == [("straight", "back out from the panel"), ("curobo joints", "back to start")]
    path = run.sent[0][2]
    end = path[-1][0]
    assert np.allclose(end, SPOT + pb.RETREAT_OUT_M * N_OUT)  # straight out along the normal
    assert all(np.allclose(Rm, np.eye(3)) for _, Rm in path)  # without turning the wrist
    assert all(abs(float((p - SPOT) @ N_OUT) - np.linalg.norm(p - SPOT)) < 1e-9 for p, _ in path)
    assert np.allclose(run.sent[1][2], Q_HOME)  # the start JOINTS, not just the start pose
    assert run.speeds["back to start"] == pb.CUROBO_SPEED_SCALE == 0.6  # every cuRobo move at 0.6


def test_the_retreat_clears_the_panel_like_staging():
    assert pb.RETREAT_OUT_M >= 0.10  # cuRobo starts well clear of it


def test_go_home_far_from_the_panel_goes_straight_to_curobo():
    run = run_at(BUTTON + 0.30 * N_OUT)
    run.go_home("move refused")
    assert [(k, n) for k, n, _ in run.sent] == [("curobo joints", "back to start")]


def test_go_home_at_the_start_does_nothing():
    run = run_at(HOME)
    run.arm.q = Q_HOME + np.radians(0.5)
    run.go_home()
    assert run.sent == []


def test_go_home_turns_a_joint_off_its_limit_and_tries_again():
    run = run_at(BUTTON + 0.30 * N_OUT)
    run.arm.refuse = [LIMIT_REFUSAL]
    run.go_home()
    assert [(k, n) for k, n, _ in run.sent] == [("turn off limit", "back to start"), ("curobo joints", "back to start")]


def test_go_home_holds_on_any_other_refusal():
    run = run_at(BUTTON + 0.30 * N_OUT)
    run.arm.refuse = ["back to start: go_to_joint_config failed: INVALID_GOAL supervisor rejected planned trajectory"]
    with pytest.raises(MotionFailed, match="supervisor"):
        run.go_home()
    assert run.sent == []


def _failing_run(error, monkeypatch):
    run = run_at(SPOT)

    def press(run_, a, pub):
        raise error

    monkeypatch.setattr(pb, "_press_button", press)
    return run


@pytest.mark.parametrize(
    "error",
    [
        Abort("dome detector: only 4/7 frames agree on the start_30s pixel"),
        Abort("press 1 (contact): no touch within 30 mm"),
        MotionFailed("to staging: go_to_ee_pose failed: RammpArm: to staging ended PLANNING_FAILED START_IN_COLLISION"),
    ],
)
def test_a_run_that_fails_its_own_checks_goes_home(error, monkeypatch):
    run = _failing_run(error, monkeypatch)
    with pytest.raises(type(error)):
        pb.press_button(run, run.args, None)
    assert [k for k, _, _ in run.sent] == ["straight", "curobo joints"]


@pytest.mark.parametrize(
    "error",
    [
        MotionFailed("to pre-press: trajectory ended PATH_TOLERANCE_VIOLATED -- HOLDING HERE"),
        MotionFailed("back to start: go_to_joint_config failed: E-stop engaged"),
        RuntimeError("Cancelled"),  # a Stop or cancel, ArmError: not an Abort
    ],
)
def test_a_driver_failure_or_a_cancel_holds(error, monkeypatch):
    run = _failing_run(error, monkeypatch)
    with pytest.raises(type(error)):
        pb.press_button(run, run.args, None)
    assert run.sent == []


def test_a_failed_way_home_keeps_the_runs_own_failure(monkeypatch):
    run = _failing_run(Abort("press 1 (contact): no touch within 30 mm"), monkeypatch)
    run.arm.refuse = ["back to start: go_to_joint_config failed: E-stop engaged"]
    with pytest.raises(Abort, match="no touch"):
        pb.press_button(run, run.args, None)


def test_turn_off_limit_turns_only_that_joint_clear_of_the_margin():
    from button_press import press_arm as pa

    sent = []
    q0 = np.array([1.28, 0.42, -3.01, -2.09, -1.94, -2.0997, -2.21])
    pa_arm = pa.PressArm.__new__(pa.PressArm)
    pa_arm.execute, pa_arm.sent_goals = True, 0
    pa_arm.raw_joints = lambda: q0
    pa_arm._wait_still = lambda: HOME
    pa_arm.arm = SimpleNamespace(
        execute_joint_trajectory=lambda names, points, **k: sent.append((names, points))
        or SimpleNamespace(error_code=0, error_string="")
    )
    assert pa_arm.turn_off_limit(LIMIT_REFUSAL, "back to start", lambda rec: None)
    (names, points) = sent[0]
    assert list(names) == list(pa.rammp_arm.JOINTS)
    q_end = np.asarray(points[-1][1])
    assert np.allclose(points[0][1], q0) and np.allclose(points[0][2], 0) and np.allclose(points[-1][2], 0)
    assert np.allclose(np.delete(q_end, 5), np.delete(q0, 5))  # only joint 6
    assert abs(q_end[5] - (-2.090 + 0.100 + pa.LIMIT_CLEAR_RAD)) < 1e-9
    assert not pa_arm.turn_off_limit("INVALID_GOAL supervisor rejected planned trajectory", "x", lambda rec: None)
    assert len(sent) == 1


def test_an_aborted_press_returns_to_the_spot_in_a_straight_line():
    run = run_at(SPOT)

    def press_contact(p_spot, n_out, name, log, push, stop_nm, min_touch):
        run.arm.p = SPOT - 0.008 * N_OUT  # stopped 8 mm in
        raise Abort(f"{name}: no touch within 30 mm -- session closed, HOLDING HERE")

    run.arm.press_contact = press_contact
    with pytest.raises(Abort, match="press 1"):
        run.press(SPOT, np.eye(3), N_OUT)
    assert [k for k, _, _ in run.sent if k != "reseed"] == ["straight"]  # back to the spot; never cuRobo at the panel
    assert run.sent[-2][0] == "reseed"  # the leg back is checked from the joints the press left
    assert np.allclose(run.sent[-1][2][-1][0], SPOT)


@pytest.mark.parametrize("error", [MotionFailed("the arm ended off the line"), StreamClosed("closed by the driver")])
def test_a_press_the_driver_failed_holds_where_it_is(error):
    """REVIEW_RULES C5: a motion the driver failed (an e-stop, control lost, the stream closed) ends
    the run; nothing moves the arm again."""
    run = run_at(SPOT)

    def press_contact(p_spot, n_out, name, log, push, stop_nm, min_touch):
        run.arm.p = SPOT - 0.004 * N_OUT
        raise error

    run.arm.press_contact = press_contact
    with pytest.raises(type(error)):
        run.press(SPOT, np.eye(3), N_OUT)
    assert run.sent == []


def _pressing_run(presses, no_return=False):
    """A run whose presses each stop 12 mm past where they started; records each press's start and early guard."""
    run = run_at(SPOT)
    run.args.presses, run.args.no_return = presses, no_return
    run.presses = []

    def press_contact(p_from, n_out, name, log, push, stop_nm, min_touch):
        assert np.allclose(run.arm.p, p_from)  # a press starts where the arm is
        run.presses.append((np.asarray(p_from, float), min_touch))
        run.arm.p = np.asarray(p_from, float) - 0.012 * N_OUT
        return {"stop": "stop", "touch_m": 0.011, "depth_m": 0.012, "peak_nm": 4.2, "t_s": 1.3}

    run.arm.press_contact = press_contact
    return run


def test_presses_again_from_just_off_the_button():
    run = _pressing_run(3)
    run.press(SPOT, np.eye(3), N_OUT)
    (p1, g1), (p2, g2), (p3, g3) = run.presses
    assert np.allclose(p1, SPOT) and g1 == pb.CONTACT_MIN_TOUCH_M  # the first from the spot, guarded
    in1 = 0.012 - pb.PRESS_BACKOFF_M  # backed off the button, on the press line
    assert np.allclose(p2, SPOT - in1 * N_OUT) and g2 == 0.0
    assert np.allclose(p3, SPOT - 2 * in1 * N_OUT) and g3 == 0.0
    legs = [n for k, n, _ in run.sent if k == "straight"]
    assert legs == ["off the button", "off the button"]  # never back to the spot between presses
    assert run.durations["off the button"] == pb.PRESS_BACKOFF_S
    assert run.sent[-1] == ("reseed", "after the press", None)  # the back-out is checked from the last press


def test_after_the_last_press_the_back_out_goes_straight_out_from_the_button():
    run = _pressing_run(1)
    run.press(SPOT, np.eye(3), N_OUT)
    pressed_at = run.arm.p.copy()
    run.go_home()
    kinds = [(k, n) for k, n, _ in run.sent if k != "reseed"]
    assert kinds == [("straight", "back out from the panel"), ("curobo joints", "back to start")]
    assert np.allclose(run.sent[1][2][-1][0], pressed_at + pb.RETREAT_OUT_M * N_OUT)


def test_after_the_presses_the_run_ends_at_the_home_preset_not_its_start():
    # 2026-12-10: in Operate Microwave the run starts at the microwave's view pose; it must end at home
    run = _pressing_run(1)
    run.press(SPOT, np.eye(3), N_OUT)
    run.go_home(preset=pb.HOME_PRESET)
    kinds = [(k, n, x) for k, n, x in run.sent if k not in ("reseed", "straight")]
    assert [k for k, _, _ in run.sent if k != "reseed"] == ["straight", "curobo preset"]  # backed straight out first
    assert kinds == [("curobo preset", "to 'home'", "home")]
    assert run.speeds["to 'home'"] == pb.CUROBO_SPEED_SCALE


def test_the_home_preset_is_gone_to_even_from_the_start_joints():
    run = run_at(HOME)
    run.arm.q = Q_HOME  # e.g. presses 0 from home: still sent (the driver's preset, not this run's start)
    run.go_home(preset="home")
    assert [(k, x) for k, _, x in run.sent] == [("curobo preset", "home")]


def test_the_way_to_the_home_preset_turns_a_joint_off_its_limit_and_tries_again():
    run = run_at(BUTTON + 0.30 * N_OUT)
    run.arm.refuse = [LIMIT_REFUSAL]
    run.go_home(preset="home")
    assert [(k, n) for k, n, _ in run.sent] == [("turn off limit", "to 'home'"), ("curobo preset", "to 'home'")]


def test_no_return_ends_at_the_spot():
    run = _pressing_run(2, no_return=True)
    run.press(SPOT, np.eye(3), N_OUT)
    legs = [(n, path[-1][0]) for k, n, path in run.sent if k == "straight"]
    assert [n for n, _ in legs] == ["off the button", "back to the spot"]
    assert np.allclose(legs[-1][1], SPOT)


def test_the_way_in_is_faster_than_the_way_out():
    run = run_at(HOME)
    pb.go_to_staging(run, SPOT + 0.15 * N_OUT, np.eye(3), N_OUT, 0.0)
    assert run.speeds["to staging"] == pb.CUROBO_SPEED_SCALE == 0.6
    assert pb.APPROACH_SPEED_MPS == 2 * pb.CART_SPEED


def test_a_dry_run_leaves_without_moving():
    run = run_at(SPOT, execute=False)
    run.retreat(N_OUT)
    assert run.sent == []


# ---- the way in: cuRobo only to a lead-in point, then straight in (2026-10-15: cuRobo's path to the
# staging pose hit the top of the microwave on the raised counter)


def test_staging_goes_to_the_lead_in_point_then_straight_in():
    p_st = SPOT + 0.15 * N_OUT
    run = run_at(HOME)
    pb.go_to_staging(run, p_st, np.eye(3), N_OUT, 0.20)
    assert [(k, n) for k, n, _ in run.sent] == [
        ("curobo", "to the lead-in point"),
        ("reseed", "at the lead-in point"),
        ("straight", "straight in to staging"),
    ]  # checked from cuRobo's end
    assert np.allclose(run.sent[0][2], p_st + 0.20 * N_OUT)  # 20 cm further out than staging
    path = run.sent[2][2]
    assert np.allclose(path[-1][0], p_st)
    assert all(abs(float((p - p_st) @ N_OUT) - np.linalg.norm(p - p_st)) < 1e-9 for p, _ in path)  # on the normal
    assert run.speeds["straight in to staging"] == pb.LEAD_IN_SPEED_MPS > pb.CART_SPEED  # the quick leg


def test_lead_in_zero_is_one_curobo_move():
    run = run_at(HOME)
    pb.go_to_staging(run, SPOT + 0.15 * N_OUT, np.eye(3), N_OUT, 0.0)
    assert [(k, n) for k, n, _ in run.sent] == [("curobo", "to staging")]


def test_lead_in_is_off_by_default():
    assert pb.Args().lead_in == pb.STAGE_LEAD_IN_M == 0.0


class LeadArm:
    """IK reaches a lead-in point only up to `reach` m out from staging (2026-10-15: 10 cm put the
    point beside the arm's base, 7 mm short)."""

    def __init__(self, p_st, reach):
        self.p_st, self.reach = p_st, reach
        self.kin = self

    def joints(self):
        return np.zeros(7)

    def ee_pose(self):
        return HOME, np.eye(3)

    def solve_translation(self, q, d, posture=None, rot=None):
        out = float((HOME + d - self.p_st) @ N_OUT)
        return np.zeros(7), (0.0 if out <= self.reach + 1e-9 else 0.007), None, 0.0, []

    def precheck_poses(self, *a, **k):
        return 0.0, 0.0, None, []


@pytest.mark.parametrize("reach,used", [(0.20, 0.10), (0.06, 0.05), (0.02, 0.0)])
def test_the_lead_in_shrinks_to_what_the_arm_can_reach(reach, used):
    p_st = SPOT + 0.27 * N_OUT
    run = run_at(HOME)
    run.arm, run.seed_posture = LeadArm(p_st, reach), None
    lead, p_lead, leg = pb.pick_lead_in(run, p_st, np.eye(3), N_OUT, 0.10)
    assert abs(lead - used) < 1e-9 and np.allclose(p_lead, p_st + used * N_OUT)
    assert (leg is None) == (used == 0.0)


def test_preflight_waits_for_the_wrist_colour_image():
    """Its subscriptions are the action's, made just before preflight: with camera_frame "" the tf check
    needs the image's frame_id, so a late first frame must be waited for, not fail the run."""
    waited = []

    class Per:
        def wait(self, name, timeout, max_age=None):
            waited.append(name)
            return object()

        def cam_rotation_in_base(self):
            assert "color" in waited  # the frame comes from the image
            return np.eye(3)

    class Arm:
        def state(self):
            return {"gripper_pos": 1.0, "ee_pos": np.r_[HOME, 0, 0, 0, 1], "position": np.zeros(7)}

        def status(self):
            return [], []

        def gripper_present(self):
            return True

        def joints(self):
            return np.zeros(7)

    run = pb.Run.__new__(pb.Run)
    run.args, run.arm, run.per, run.log = pb.Args(camera_frame=""), Arm(), Per(), lambda rec: None
    run.preflight()
    assert waited[:2] == ["info", "color"]


def test_preflight_does_not_close_the_gripper_when_wrist_tf_is_missing():
    closed = []

    def missing_tf():
        raise Abort("wrist camera transform unavailable")

    run = pb.Run.__new__(pb.Run)
    run.args = pb.Args(execute=True)
    run.arm = SimpleNamespace(
        state=lambda: {"gripper_pos": 0.0, "ee_pos": np.r_[HOME, 0, 0, 0, 1], "position": np.zeros(7)},
        status=lambda: ([], []),
        gripper_present=lambda: True,
        close_gripper=lambda: closed.append(True) or 1.0,
        joints=lambda: np.zeros(7),
    )
    run.per = SimpleNamespace(wait=lambda *args: object(), cam_rotation_in_base=missing_tf)
    run.log = lambda rec: None
    with pytest.raises(Abort, match="nothing commanded: wrist camera transform unavailable"):
        run.preflight()
    assert closed == []


def test_only_the_legs_toward_the_panel_are_clearance_checked():
    """Straight out along the normal and back from the button: not checked (they touch the panel or only move
    away from it); the straight lead-in to staging: checked."""
    run = run_at(SPOT)
    run.go_home()
    assert run.collide == {"back out from the panel": False}
    run = run_at(HOME)
    pb.go_to_staging(run, SPOT + 0.15 * N_OUT, np.eye(3), N_OUT, 0.20)
    assert run.collide == {"straight in to staging": True}


def test_a_long_move_is_refused_until_curobo_has_the_microwave():
    run = pb.Run.__new__(pb.Run)
    run.args = argparse.Namespace(execute=True)
    run.world = SimpleNamespace(loaded=None)
    sent = []
    run.arm = SimpleNamespace(go_to_ee_pose=lambda *a, **k: sent.append(a))
    run.log = lambda rec: None
    with pytest.raises(Abort, match="no microwave"):
        run.long_move(HOME, np.eye(3), "to staging")
    assert sent == []
    run.world.loaded = [{"name": "microwave"}]
    run.long_move(HOME, np.eye(3), "to staging")
    assert len(sent) == 1


def test_the_approach_is_clearance_checked_down_to_the_touch_depth_short_of_the_spot(monkeypatch):
    # 2026-12-09: the spot PREPRESS_IN_M closer put the fingertip on the fitted plane, and the approach's
    # clearance check refused it (-0.0 cm, need >= 0.5). The last PREPRESS_IN_M in is the measured touch depth.
    far_spot = SPOT + pb.PREPRESS_IN_M * N_OUT  # prepress_pose's spot, before moving it in
    run = run_at(far_spot + 0.14 * N_OUT)  # at staging
    run.seed_posture = None
    for name in ("check_fingertip", "check_move", "publish_pose"):
        monkeypatch.setattr(pb, name, lambda *a, **k: None)
    monkeypatch.setattr(pb, "prepress_pose", lambda origin, R, aim_mm: (far_spot, np.eye(3)))

    def precheck_poses(path, name, log, posture=None, start=None):
        knots = [np.asarray(p, float) for p, _ in path]  # a "joint solution" per point: its xyz
        return 0.0, 0.0, (knots[-1], path[-1][0], path[-1][1]), knots

    checked = {}

    def check_leg(name, q, knots):
        checked[name] = knots
        return 1.0, ""

    run.arm.precheck_poses, run.check_leg = precheck_poses, check_leg
    a = SimpleNamespace(target="start_30s", prepress_aim_mm=(0.0, 0.0), push_mm=1.0)
    R = np.column_stack([np.cross(N_OUT, [0, 0, 1.0]), [0, 0, 1.0], N_OUT])
    go, _, _, p_goal, _ = pb.plan_press(run, a, None, SPOT, BUTTON, R, presses=1, back=False)

    assert np.allclose(p_goal, SPOT)
    knots = checked["to pre-press"]
    assert np.allclose(knots[-1], far_spot)  # checked down to the old spot
    assert all(np.linalg.norm(k - SPOT) >= pb.PREPRESS_IN_M - 1e-9 for k in knots)
    assert len(knots) < len(go)  # ... and not the last PREPRESS_IN_M
    assert all(np.linalg.norm(np.cross(p - SPOT, N_OUT)) < 1e-9 for p, _ in go)  # one straight line, no corner


def test_run_move_clearance_checks_only_the_points_it_is_told_to():
    # 2026-12-09 twin: plan_press checked the approach down to PREPRESS_IN_M short, but Run.move re-checked all of it
    run = pb.Run.__new__(pb.Run)
    run.args = argparse.Namespace(execute=True)
    run.arm, run.seed_posture, run.log = FakeArm(SPOT + 0.1 * N_OUT), None, lambda rec: None
    path = [(SPOT + k * 0.01 * N_OUT, np.eye(3)) for k in range(10, 0, -1)]
    run.arm.precheck_poses = lambda path, name, log, posture=None, start=None: (0, 0, None, list(range(len(path))))
    run.arm.smooth_poses = lambda *a, **k: None
    checked = []
    run.check_leg = lambda name, q, knots: checked.append(list(knots))
    run.move(path, "to pre-press", check_points=pb.approach_checked_points(path, SPOT))
    run.move(path, "a leg")
    assert checked == [list(range(9)), list(range(10))]  # the last 1 cm (< PREPRESS_IN_M) unchecked; default all
