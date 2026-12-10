"""Offline checks for place_container's planning (no arm, no ROS), ported from RAMMP-table's
test_place_bowl.py. The sim tests load the flatbot model (30 deg mount) from the arm test image."""

from pathlib import Path

import numpy as np
import pytest
from capability_engine import sim
from scipy.spatial.transform import Rotation

from place_container import plan

FLATBOT_URDF = Path("/fixtures/urdf/flatbot.urdf")
# Kinematic inputs only: the flatbot's table `mark`ed 2026-10-26 (arm_mount) and the sticky note the
# container was placed on that day. The arm moved 0.2032 m forward on the chair on 2026-11-07, so the
# real table is no longer here; the arm's kinematics in arm_mount are unchanged.
TABLE_Z = 0.198
SPOT = [0.764, -0.248]
needs_model = pytest.mark.skipif(not FLATBOT_URDF.exists(), reason="no flatbot model (run in the arm test image)")


@pytest.fixture(scope="module")
def model():
    sim.reset_for_tests()
    sim.make_sim(str(FLATBOT_URDF))
    yield plan.Model()
    sim.reset_for_tests()


def holding_pose(model, spot):
    """A plausible start: container held near the spot, a little high and back, slightly off-square."""
    d = plan.approach_direction(spot)
    pos = plan.tool_above_spot(spot, TABLE_Z, 0.25, model.reach) - 0.05 * d
    quat = (Rotation.from_quat(plan.hand_orientation(d)) * Rotation.from_euler("xz", [3, 4], degrees=True)).as_quat()
    for seed in ([0.067, -1.8971, -3.137, -2.2691, -0.211, -0.6831, 1.725], [0.0, 0.26, 3.14, -2.27, 0.0, 0.96, 1.57]):
        q = model.ik(pos, quat, seed)
        if q is not None:
            return q
    return None


# -- pure geometry ------------------------------------------------------------------------------


def test_container_sits_in_front_of_the_tool_frame():
    assert plan.hold_reach() == pytest.approx(0.055 + 0.05955)  # radius + tool -> fingertip
    assert plan.RETREAT > plan.RETREAT_MIN > plan.LIP_WIDTH  # the fingertips clear the lip


def test_hand_points_down_at_the_pitch_with_the_camera_on_the_right():
    for yaw in np.radians([0, 37, -18, 90]):
        d = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        R = Rotation.from_quat(plan.hand_orientation(d, pitch_deg=5.0)).as_matrix()
        assert np.degrees(np.arcsin(-R[2, 2])) == pytest.approx(5.0)  # tool z 5 deg below horizontal
        assert np.allclose(R[:2, 2] / np.linalg.norm(R[:2, 2]), d[:2])  # ... along the heading
        assert R[:, 1] @ np.cross(d, [0, 0, 1]) > 0.99  # camera side (+y) on the right
        assert plan.bowl_tilt_deg(R, 5.0) < 1e-6
        assert not plan.camera_on_left(R)


def test_tool_sits_behind_the_container():
    pos = plan.tool_above_spot(SPOT, TABLE_Z, 0.15, 0.1)
    d = plan.approach_direction(SPOT)
    assert np.linalg.norm(pos[:2] - SPOT) == pytest.approx(0.1)
    assert np.allclose((np.array(SPOT) - pos[:2]) / 0.1, d[:2])
    assert pos[2] == pytest.approx(TABLE_Z + 0.15)


def test_hold_point_is_on_the_line_below_the_contact():
    line_q = [np.full(7, i * 0.01) for i in range(5)]
    line_z = [0.40, 0.39, 0.38, 0.37, 0.36]
    assert plan.hold_point(line_q, line_z, 0.41) is None  # above the start: hold where it is
    np.testing.assert_allclose(plan.hold_point(line_q, line_z, 0.385), np.full(7, 0.015))
    np.testing.assert_allclose(plan.hold_point(line_q, line_z, 0.30), line_q[-1])  # past the end


def test_vz_contact_catches_the_folding_wrist():
    """The flatbot's first lowering (descent_20261026_125221): -2 cm/s down, then ~-0.5 cm/s while
    the wrist folded about the fingertips. vz never got back to 0."""
    trace = [0.0] * 5 + [-0.02] * 50 + [-0.005, -0.004, -0.006, -0.005] * 20
    late, now = plan.VzContact(stop=0.0), plan.VzContact(stop=-0.01)
    assert not any(late.update(v) for v in trace)
    hits = [now.update(v) for v in trace]
    assert hits.index(True) == 56  # the 2nd message after the touch


def test_vz_contact_needs_the_hand_to_have_moved_down():
    c = plan.VzContact(stop=-0.01)
    assert not any(c.update(v) for v in [0.0, -0.002, 0.001, 0.0, 0.0])  # settling, never moving


def test_vz_contact_ignores_the_sag_before_it_is_armed():
    """No settle: the arm sags ~1 cm as it goes compliant (down, then still) before the descent
    gets going. Unarmed, that is forgotten; armed, the same trace is a contact."""
    sag = [-0.02] * 10 + [0.0] * 10
    c = plan.VzContact(stop=-0.01)
    assert not any(c.update(v, armed=False) for v in sag)
    assert not c.moved and c.count == 0
    armed = plan.VzContact(stop=-0.01)
    assert any(armed.update(v) for v in sag)  # what it would have read


# (t s, vz cm/s, fz N) every ~0.12 s of the gen_1_5 lowering of 2026-11-20 02:33 (descent_20261120_023330.csv): the
# sag (to ~1.1 s), the wait, the creep; the container meets the table ~3.8 s and fz climbs to +20 N, the speed test
# never firing
TRACE_0233 = [
    tuple(float(v) for v in p.split(","))
    for p in """
    0,0.02,-5.7 0.28,-2.48,-4 0.41,-3.29,-4.9 0.53,-3.14,-4.3 0.65,-3.04,-5.3 0.77,-2.59,-5.7 0.9,-1.86,-6.1
    1.02,-0.75,-5.7 1.15,-0.01,-5.1 1.27,-0.05,-4.6 1.39,-0.05,-4.5 1.52,0,-4.8 1.64,0.14,-4.6 1.76,0.42,-4.7
    1.88,0.2,-5 2,0.26,-4.8 2.12,-0.01,-4.6 2.24,-0.1,-4.8 2.37,-0.05,-4.4 2.49,-0.23,-4.2 2.61,-0.31,-4
    2.75,-0.5,-3.7 2.87,-0.55,-3.7 2.99,-0.52,-3.3 3.11,-0.96,-4 3.23,-1.04,-4.2 3.36,-0.95,-4 3.48,-0.61,-2.9
    3.6,-0.92,-3.4 3.73,-0.95,-3.7 3.87,-0.69,-2.8 3.99,-0.62,-1.9 4.13,-0.66,-1.3 4.26,-0.61,-1.5 4.38,-1,-1.8
    4.5,-0.62,-0.6 4.62,-0.53,0.3 4.76,-0.73,0.6 4.87,-0.54,1.2 4.99,-0.26,1.7 5.12,-0.64,2.2 5.24,-0.62,2.7
    5.37,-0.63,2.5 5.48,-0.75,2.7 5.61,-0.79,3.6 5.73,-0.56,5.4 5.85,-0.44,5.7 5.98,-0.8,5.6 6.1,-0.59,6.2
    """.split()
]
# the first 0.7 s of the 03:05 lowering at (0.80, 0.35) (descent_20261120_030522.csv), every message: the sag at up to
# 7 cm/s, and fz stepping from -4.7 to +2.5 N as it ends, nothing touched; the old force test (free air taken during
# the sag) called it contact here
TRACE_0305_SAG = [
    tuple(float(v) for v in p.split(","))
    for p in """
    0,0.02,-3.2 0.17,-3.22,-5.2 0.2,-3.95,-4.8 0.21,-4.2,-3.9 0.23,-4.44,-3.3 0.25,-4.58,-2.8 0.28,-4.65,-2.5
    0.29,-4.54,-2.4 0.31,-4.82,-2.4 0.34,-4.92,-2.6 0.35,-6,-3.6 0.37,-5.63,-3.5 0.4,-6.59,-4.4 0.41,-6.85,-4.5
    0.44,-6.48,-4.2 0.46,-6.65,-4.4 0.47,-6.82,-4.7 0.5,-6.88,-4.5 0.52,-7.03,-4.7 0.54,-6.28,-3.8 0.56,-5.63,-3
    0.58,-4.74,-1.7 0.6,-4.05,-0.9 0.62,-3.02,0.2 0.64,-2.29,0.9 0.66,-1.13,1.8 0.68,-0.56,2.3 0.7,-0.16,2.5
    """.split()
]


def feed(c, trace):
    """FzContact over (t, vz cm/s, fz) messages: the index of the first contact, or None."""
    for k, (t, vz, fz) in enumerate(trace):
        if c.update(fz, vz / 100, t):
            return k
    return None


def test_fz_contact_catches_the_0233_touch_the_speed_test_missed():
    c = plan.FzContact(rise=5.0, skip_n=2, baseline_n=4)  # this trace is every 6th message: fewer of them to wait
    k = feed(c, TRACE_0233)
    assert k is not None
    assert c.baseline == pytest.approx(-4.7, abs=0.4)  # taken after the sag, from ~1.2 s
    assert 4.4 <= TRACE_0233[k][0] <= 5.0  # within ~1 s of the touch (~3.8 s), at ~+5 N, not at +20


def test_fz_contact_takes_free_air_after_the_sag_not_during_it():
    c = plan.FzContact(rise=5.0)
    held = [(0.7 + 0.025 * i, -0.3, 2.5 + 0.4 * (i % 3)) for i in range(1, 60)]  # holding after the sag, untouched
    assert feed(c, TRACE_0305_SAG + held) is None
    assert c.baseline == pytest.approx(2.9, abs=0.5)  # the post-sag level, not the -4 .. -2 N of the fall


def test_fz_contact_ignores_free_air_before_the_touch():
    c = plan.FzContact(rise=5.0, skip_n=2, baseline_n=4)
    assert feed(c, TRACE_0233[:30]) is None  # 0-3.6 s, before the touch


def test_fz_contact_needs_the_rise_on_consecutive_messages():
    c = plan.FzContact(rise=5.0, hits=3, baseline_n=4, skip_n=0, max_wait_s=0.0)
    assert feed(c, [(1.0, 0.0, -5.0)] * 5) is None  # settled at once (max_wait 0), free air -5 N
    assert feed(c, [(1.0, 0.0, f) for f in (1.0, 1.0, -5.0, 1.0, 1.0, -5.0)]) is None  # never 3 in a row
    assert feed(c, [(1.0, 0.0, 1.0)] * 3) == 2


def test_fz_contact_waits_at_most_max_wait_for_the_sag():
    c = plan.FzContact(rise=5.0, baseline_n=4, skip_n=0, max_wait_s=1.5)
    still = [(0.04 * i, 0.0, -5.0) for i in range(60)]  # no sag at all (settled first)
    assert feed(c, still) is None and c.baseline == pytest.approx(-5.0)


def test_fz_contact_off():
    c = plan.FzContact(rise=0.0)
    assert feed(c, [(0.1 * i, -2.0 if i < 10 else 0.0, -5.0 if i < 30 else 30.0) for i in range(60)]) is None


def test_contact_arms_after_the_ignored_drop():
    length = 0.30
    assert not plan.contact_armed(0.0, length, 0.03)
    u = plan.minjerk_time(0.03 / length)
    assert not plan.contact_armed(u - 0.01, length, 0.03) and plan.contact_armed(u + 0.01, length, 0.03)
    assert plan.contact_armed(plan.minjerk_time(0.5) + 0.01, 0.04, 0.03)  # a short line: half of it
    # a line that starts just above the table: armed CONTACT_ARM_BEFORE above it, not after it
    assert plan.arm_distance(0.16, 0.08, meet=0.06 / 0.16) == pytest.approx(0.05)
    assert plan.arm_distance(0.30, 0.03, meet=0.79) == pytest.approx(0.03)  # the long line: unchanged
    line_z = [0.50, 0.40, 0.30]
    assert plan.commanded_z(line_z, 0.0) == pytest.approx(0.50)
    assert plan.commanded_z(line_z, 0.5) == pytest.approx(0.40)
    assert plan.commanded_z(line_z, 1.0) == pytest.approx(0.30)


def test_lowering_speed_and_contact_threshold_must_fit():
    plan.check_lowering(0.02, -0.01, 0.16)  # the tuned values
    plan.check_lowering(0.04, -0.02, 0.16)  # faster, threshold scaled
    with pytest.raises(plan.Refused, match="free motion would read as contact"):
        plan.check_lowering(0.01, -0.01, 0.16)  # slower, threshold not scaled
    with pytest.raises(plan.Refused, match="peak the line down"):
        plan.check_lowering(0.12, -0.05, 0.16)
    with pytest.raises(plan.Refused, match="above 0"):
        plan.check_lowering(0.0, -0.01, 0.16)


def test_descent_passes_the_table_at_the_tuned_speed():
    """move_joints times the line minimum-jerk; the scale puts 2 cm/s where the table should be."""
    cart_speed, lower = 0.16, 0.02
    for meet in (0.4, 0.69, 0.8):  # 0.69: 30 cm above the table to 10 cm below where the bottom meets it
        scale = plan.descent_speed_scale(meet, lower, cart_speed)
        peak = cart_speed * scale  # joint_trajectory: peak speed = CART_SPEED x speed_scale
        u = plan.minjerk_time(meet)
        assert plan.minjerk_distance(u) == pytest.approx(meet, abs=1e-6)
        assert peak * plan.minjerk_speed(u) / plan.minjerk_speed(0.5) == pytest.approx(lower, rel=1e-3)
        assert peak <= plan.MAX_PEAK * lower


def test_contact_counts_only_while_the_command_is_moving():
    length, lower = 0.32, 0.02
    scale = plan.descent_speed_scale(0.69, lower, 0.16)
    duration = 1.875 * length / (0.16 * scale)  # joint_trajectory's duration for a Cartesian line
    gate = [plan.contact_gate(u, length, duration, lower) for u in np.linspace(0, 1, 101)]
    assert not gate[0] and not gate[10] and not gate[95] and not gate[100]  # slow start and end
    assert gate[50] and plan.contact_gate(plan.minjerk_time(0.69), length, duration, lower)  # at the table
    open_ = [plan.minjerk_distance(u) for u, g in zip(np.linspace(0, 1, 101), gate, strict=True) if g]
    assert min(open_) < 0.2 and max(open_) > 0.8  # the table may be ~15 cm higher or ~3 cm lower than marked


class HeightModel:
    """A stand-in model whose tool z is joint 1 (m): enough for the blend radii."""

    def fk(self, q, link="tool"):
        T = np.eye(4)
        T[2, 3] = float(q[0])
        return T


def test_reset_cuts_the_turn_only_once_the_fingers_are_clear_of_the_container():
    m, q_now = HeightModel(), np.zeros(7)
    high = [("up", np.full(7, 0.20)), ("start", np.full(7, 0.25))]  # risen 20 cm: clear
    assert plan.reset_radii(m, q_now, high, 0.03) == [0.03, 0.0]
    low = [("up", np.full(7, 0.06)), ("start", np.full(7, 0.06))]  # 6 cm: fingers still at the lip
    assert plan.reset_radii(m, q_now, low, 0.03) == [0.0, 0.0]
    split = [("up'", np.full(7, 0.05)), ("up", np.full(7, 0.20)), ("start", np.full(7, 0.2))]
    assert plan.reset_radii(m, q_now, split, 0.03) == [0.03, 0.03, 0.0]  # on the line up: free
    assert plan.reset_radii(m, q_now, [("start", np.ones(7))], 0.03) == [0.0]


def test_blend_radii_are_small_below_the_carrying_height_and_zero_at_the_end():
    low, high = {"pos": [0.5, 0.0, TABLE_Z + 0.12]}, {"pos": [0.5, 0.0, TABLE_Z + plan.SAFE_HEIGHT]}
    assert plan.blend_radii([low, high, high], TABLE_Z, 0.03, 0.05) == [0.03, 0.05, 0.0]
    assert plan.blend_radii([high], TABLE_Z, 0.03, 0.05) == [0.0]
    assert plan.blend_radii([], TABLE_Z, 0.03, 0.05) == []


CARRY = ["adjust", "lift", "transit"]
WHERE = {"transit": [0.45, -0.20, 0.50]}


def test_a_failed_leg_is_named_and_placed():
    msg = plan.explain_failure(
        "  RammpArm: adjust -> lift -> transit ended PLANNING_FAILED leg 3/3: IK_FAIL: no solution", CARRY, WHERE
    )
    assert msg.startswith("no arm pose reaches the transit leg's target (tool to x=0.45 y=-0.20 z=0.50 m")
    assert "0.49 m from the base axis" in msg and "Nothing moved." in msg and "Next: " in msg
    assert msg.endswith("[driver: adjust -> lift -> transit ended PLANNING_FAILED leg 3/3: IK_FAIL: no solution]")


def test_collisions_with_the_chair_say_what_to_move():
    start = plan.explain_failure(
        "ended PLANNING_FAILED leg 1/3: INVALID_START_STATE_WORLD_COLLISION [start collides with person/torso]", CARRY
    )
    assert start.startswith("cuRobo won't plan from where the arm is") and "move the arm clear" in start
    goal = plan.explain_failure("ended PLANNING_FAILED leg 3/3: goal collides with person/knees", CARRY, WHERE)
    assert "transit's target is inside the chair's collision volumes" in goal and "move the spot" in goal
    back = plan.explain_failure("ended PLANNING_FAILED leg 2/2: goal collides with seat/backrest", ["up", "start"])
    assert "saved start position is inside them" in back and "reset with save" in back


def test_other_failures_point_at_the_right_fix():
    def text(e, legs=CARRY):
        return plan.explain_failure(e, legs)

    assert "adjust_mode:=joints" in text("ended PLANNING_FAILED leg 2/3: CONSTRAINT_VIOLATED tilt 4 deg")
    assert "could not be joined" in text("ended PLANNING_FAILED blend: DT_EXCEPTION")
    assert "found no smooth path for the lift leg" in text("ended PLANNING_FAILED leg 2/3: TRAJOPT_FAIL")
    assert "stopped short" in text("transit: tool 2.3 cm from the goal", ["transit"])
    assert "e-stop" in text("ended HALTED")
    assert "not running" in text("adjust: no action server (the go_to_* actions need the cuRobo planner)")
    assert "busy" in text("ended PLANNING_FAILED leg 1/3: planner busy -- one plan at a time")
    assert "arm node is up" in text("StateTimeout: no /joint_states, /ee_state or /gripper_state", ["place"])
    assert text("something new", ["lower"]).startswith("the lower leg did not complete.")
    assert "smooth" not in text("velocity threshold exceeded", ["lower"])  # 'HOLD' inside a word: not a hold


# -- on the flatbot model ---------------------------------------------------------------------


def test_the_approach_takes_the_line_down_to_lower_from():
    zs = np.round(np.arange(0.50, 0.18 - 1e-9, -plan.PATH_STEP), 6)
    qs = [np.full(7, z) for z in zs]  # stand-ins: each q tagged by its z
    table_z, lower_from = 0.20, 0.06
    approach, (zs2, qs2) = plan.split_approach((zs, qs), table_z, lower_from)
    end = table_z + plan.BOWL_DEPTH + lower_from
    assert approach[-1][0] == "approach" and all(n == "approach'" for n, _ in approach[:-1])
    # the approach ends, and the slow line starts, at `end` (to the 2 mm step, at or above it)
    assert end - 1e-9 <= approach[-1][1][0] <= end + plan.PATH_STEP + 1e-9
    assert zs2[0] == approach[-1][1][0]
    assert np.all(np.diff([q[0] for _, q in approach]) < 0)  # going down
    assert np.all(np.diff([zs[0]] + [q[0] for _, q in approach]) >= -plan.APPROACH_EVERY - 1e-9)  # every 4 cm
    off, (zs3, _) = plan.split_approach((zs, qs), table_z, 0.0)
    assert off == [] and len(zs3) == len(zs)  # off: all of it slow


@needs_model
def test_a_spot_plan_goes_straight_down_in_arm_mount(model):
    q_start = holding_pose(model, SPOT)
    assert q_start is not None
    moves, (zs, qs), info = plan.plan_place(model, q_start, SPOT, TABLE_Z)
    assert [n for n, _ in moves if not n.endswith("'")][-1] == "transit"
    top = model.fk(qs[0])
    assert top[2, 3] == pytest.approx(TABLE_Z + plan.SAFE_HEIGHT, abs=plan.IK_TOL)
    centre = top[:3, 3] + model.reach * plan.approach_direction(SPOT)
    assert np.linalg.norm(centre[:2] - SPOT) < plan.IK_TOL  # container centre over the spot
    for q in qs:  # straight down (true vertical: arm_mount), container held as it should be
        T = model.fk(q)
        assert np.linalg.norm(T[:2, 3] - top[:2, 3]) < plan.IK_TOL
        assert plan.bowl_tilt_deg(T[:3, :3], model.pitch) <= plan.MAX_LOWER_TILT_DEG
    assert zs[0] - zs[-1] <= plan.MAX_DROP + 1e-9
    # the carrying motion's targets: adjust unheld, then each held target keeps the previous quat
    # where its hold needs it (lift), and ends on the top of the line down
    wps = info["waypoints"]
    assert [w["name"] for w in wps][0] == "adjust" and wps[-1]["name"] == "transit"
    assert wps[0]["hold"] == "none" and all(w["hold"] == "level" for w in wps[1:])
    for a, b in zip(wps, wps[1:], strict=False):
        if b["name"] == "lift":
            np.testing.assert_allclose(b["quat"], a["quat"])
    np.testing.assert_allclose(wps[-1]["pos"], top[:3, 3], atol=plan.IK_TOL)


@needs_model
def test_a_big_turn_with_the_container_in_hand_is_refused(model):
    d = plan.approach_direction(SPOT)
    pos = plan.tool_above_spot(SPOT, TABLE_Z, 0.25, model.reach)
    on_top = (Rotation.from_quat(plan.hand_orientation(d)) * Rotation.from_euler("z", 90, degrees=True)).as_quat()
    q = model.ik(pos, on_top, [0.067, -1.8971, -3.137, -2.2691, -0.211, -0.6831, 1.725])
    assert q is not None
    with pytest.raises(plan.Refused, match="deg from holding"):
        plan.plan_place(model, q, SPOT, TABLE_Z)


@needs_model
def test_retreat_goes_straight_back_level(model):
    q_start = holding_pose(model, SPOT)
    line = plan.plan_retreat(model, q_start)
    a, b = model.fk(line[0]), model.fk(line[-1])
    back = b[:3, 3] - a[:3, 3]
    assert np.linalg.norm(back) == pytest.approx(plan.RETREAT, abs=plan.IK_TOL)
    assert abs(back[2]) < plan.IK_TOL  # level
    assert back[:2] @ a[:2, 2] < 0  # opposite the hand's heading


@needs_model
def test_retreat_takes_a_shorter_line_past_the_lip_and_refuses_less(model, monkeypatch):
    q_start = holding_pose(model, SPOT)
    ik = model.ik
    for allowed, ok in ((16, True), (8, False)):  # of 20 ~4 mm steps: 6.35 cm (>= RETREAT_MIN), 3.2 cm
        calls = {"n": 0}

        def limited(*args, _allowed=allowed, _calls=calls, **kwargs):
            _calls["n"] += 1
            return ik(*args, **kwargs) if _calls["n"] <= _allowed else None

        monkeypatch.setattr(model, "ik", limited)
        notes = []
        if ok:
            line = plan.plan_retreat(model, q_start, log=notes.append)
            assert len(line) == allowed + 1 and notes[0].startswith("retreat: only")
            back = np.linalg.norm(model.fk(line[-1])[:3, 3] - model.fk(line[0])[:3, 3])
            assert plan.RETREAT_MIN <= back < plan.RETREAT
        else:  # the swing gets no IK either: refused, saying both
            with pytest.raises(plan.Refused, match="can't back out.*swing left"):
                plan.plan_retreat(model, q_start)
    monkeypatch.setattr(model, "ik", ik)


@needs_model
def test_retreat_swings_out_where_the_line_back_runs_out(model, monkeypatch):
    q_start = holding_pose(model, SPOT)
    T0, tip0 = model.fk(q_start), model.fk(q_start, "tip")
    heading = np.array([T0[0, 2], T0[1, 2], 0.0]) / np.hypot(T0[0, 2], T0[1, 2])
    centre = tip0[:2, 3] + plan.BOWL_RADIUS * heading[:2]
    ik, start_rot = model.ik, Rotation.from_matrix(T0[:3, :3])

    def no_straight_line(pos, quat, *args, **kwargs):  # the straight line keeps the orientation
        if (Rotation.from_quat(quat) * start_rot.inv()).magnitude() < 1e-6:
            return None
        return ik(pos, quat, *args, **kwargs)

    monkeypatch.setattr(model, "ik", no_straight_line)
    notes = []
    line = plan.plan_retreat(model, q_start, log=notes.append)
    assert "swings out" in notes[0] and "WARNING" in notes[0]  # no straight part: still at the wall
    T1, tip1 = model.fk(line[-1]), model.fk(line[-1], "tip")
    yaw = np.degrees(np.arctan2(np.cross(T0[:2, 2], T1[:2, 2]), T0[:2, 2] @ T1[:2, 2]))
    assert abs(yaw) == pytest.approx(plan.SWING_DEG, abs=2.0)  # turned, seen from above
    assert abs(T1[2, 3] - T0[2, 3]) < plan.IK_TOL  # at the same height: still straddling the lip
    assert np.hypot(*(tip1[:2, 3] - centre)) >= plan.BOWL_RADIUS + plan.LIP_WIDTH  # past the lip
    flange0, flange1 = model.fk(q_start, "flange"), model.fk(line[-1], "flange")
    assert np.linalg.norm(flange1[:3, 3] - flange0[:3, 3]) < 0.01  # the wrist stays put


@needs_model
def test_retreat_backs_off_the_wall_before_it_swings(model, monkeypatch):
    q_start = holding_pose(model, SPOT)
    T0 = model.fk(q_start)
    ik, start_rot, back = model.ik, Rotation.from_matrix(T0[:3, :3]), -T0[:2, 2] / np.hypot(*T0[:2, 2])

    def short_straight_line(pos, quat, *args, **kwargs):  # the straight line fits only 2 cm
        straight = (Rotation.from_quat(quat) * start_rot.inv()).magnitude() < 1e-6
        if straight and (np.asarray(pos)[:2] - T0[:2, 3]) @ back > 0.02 + 1e-6:
            return None
        return ik(pos, quat, *args, **kwargs)

    monkeypatch.setattr(model, "ik", short_straight_line)
    notes = []
    line = plan.plan_retreat(model, q_start, log=notes.append)
    assert "backs 2.0 cm, then the hand swings out" in notes[0] and "WARNING" not in notes[0]
    turned = [np.degrees((Rotation.from_matrix(model.fk(q)[:3, :3]) * start_rot.inv()).magnitude()) for q in line]
    first_turn = next(k for k, d in enumerate(turned) if d > 0.5)
    tip_back = (model.fk(line[first_turn - 1], "tip")[:2, 3] - model.fk(q_start, "tip")[:2, 3]) @ back
    assert tip_back == pytest.approx(0.02, abs=plan.IK_TOL)  # straight back 2 cm, THEN the turn


@needs_model
def test_the_contact_moves_are_checked_at_their_ends(model):
    q_start = holding_pose(model, SPOT)
    _, descent, _ = plan.plan_place(model, q_start, SPOT, TABLE_Z)
    checks = plan.contact_zone_checks(model, descent, TABLE_Z)
    assert [c[0] for c in checks] == ["lower", "retreat"]
    np.testing.assert_allclose(checks[0][1], descent[1][0])
    np.testing.assert_allclose(checks[0][2], descent[1][-1])
    meet = model.fk(checks[1][1])[2, 3]
    assert meet == pytest.approx(TABLE_Z + plan.BOWL_DEPTH, abs=plan.PATH_STEP)


def test_the_carry_stops_where_the_approach_starts():
    q = [np.full(7, float(k)) for k in range(6)]
    moves = [("adjust", q[0]), ("transit", q[1]), ("approach'", q[2]), ("approach'", q[3]), ("approach", q[4])]
    carry, approach = plan.split_carry(moves)
    assert [n for n, _ in carry] == ["adjust", "transit"]
    assert [n for n, _ in approach] == ["approach'", "approach'", "approach"]
    carry, approach = plan.split_carry(moves[:2])  # lower_from 0: no approach
    assert [n for n, _ in carry] == ["adjust", "transit"] and approach == []


@needs_model
def test_the_approach_is_a_straight_line_checked_at_its_ends(model):
    q_start = holding_pose(model, SPOT)
    moves, descent, _ = plan.plan_place(model, q_start, SPOT, TABLE_Z, lower_from=0.06)
    carry, approach = plan.split_carry(moves)
    assert carry[-1][0] == "transit" and approach and approach[-1][0] == "approach"
    q_top = carry[-1][1]
    assert plan.check_approach(model, q_top, approach) == []  # joint-linear between its joints: straight, level
    lengths = plan.approach_lengths(model, q_top, approach)
    drop = model.fk(q_top)[2, 3] - model.fk(approach[-1][1])[2, 3]
    assert sum(lengths) == pytest.approx(drop, abs=plan.IK_TOL)  # straight down: travel = drop
    np.testing.assert_allclose(approach[-1][1], descent[1][0])  # the slow line starts where it ends
    checks = plan.contact_zone_checks(model, descent, TABLE_Z, q_top)
    assert [c[0] for c in checks] == ["approach", "lower", "retreat"]
    np.testing.assert_allclose(checks[0][1], descent[1][0])  # from the approach's end ...
    np.testing.assert_allclose(checks[0][2], q_top)  # ... up to above the spot, the carry's goal
    # a joint path that bends off the line is refused
    bent = [(n, q + np.radians([10.0, 0, 0, 0, 0, 0, 0])) if n == "approach'" else (n, q) for n, q in approach]
    assert plan.check_approach(model, q_top, bent)


@needs_model
def test_the_way_back_is_one_motion_from_the_drop_to_the_start(model):
    q_start = holding_pose(model, SPOT)
    _, (zs, qs), _ = plan.plan_place(model, q_start, SPOT, TABLE_Z)
    q_hold = plan.hold_point(qs, zs, TABLE_Z + plan.BOWL_DEPTH)
    moves = plan.return_moves(model, q_hold, q_start, drop=0.01)
    names = [n for n, _, _ in moves]
    assert names[0] == "drop" and names[-1] == "start" and "retreat" in names
    by = [near for _, _, near in moves]
    k = by.index(False)
    assert all(by[:k]) and not any(by[k:])  # by the container first, then the way up and over
    z_hold = model.fk(q_hold)[2, 3]
    assert model.fk(moves[0][1])[2, 3] == pytest.approx(z_hold - 0.01, abs=plan.IK_TOL)  # 1 cm down first
    tips = [model.fk(q, "tip")[:3, 3] for _, q, _ in moves[1:k]]
    gaps = [np.linalg.norm(b - a) for a, b in zip(tips, tips[1:], strict=False)]
    assert all(g <= plan.RETURN_EVERY + 0.01 for g in gaps)  # thinned, not sparse
    np.testing.assert_allclose(moves[-1][1], q_start)
    radii = plan.return_radii(model, moves, 0.03)
    assert len(radii) == len(moves) and radii[-1] == 0.0
    assert all(r == plan.RETURN_BLEND for r in radii[:k])  # tight by the container


@needs_model
def test_fk_is_the_sims_tool_pose(model):
    """Model.fk sets the arm's joints in one call: the same pose, to the bit, as sim.tool_pose's joint by joint."""
    scene, rb = sim.make_sim()
    rng = np.random.default_rng(3)
    for q in rng.uniform(-np.pi, np.pi, (50, 7)):
        pos, quat = sim.tool_pose(scene, rb, q)
        T = model.fk(q)
        assert np.array_equal(T[:3, 3], pos)
        assert np.array_equal(T[:3, :3], Rotation.from_quat(quat).as_matrix())


@needs_model
def test_the_chair_measures_each_box_as_a_body_of_its_own(model):
    """level_path.Chair's boxes are links of one body: the same nearest distance, part and box as one body per box."""
    import pybullet as p
    import yaml

    from place_container import level_path

    chair = level_path.Chair(model)
    c, robot = chair.client, model.rb.robot_id
    bodies = []
    for layer in level_path.CHAIR_LAYERS:
        data = yaml.safe_load((level_path.CHAIR_DIR / f"layer_mebot_{layer}.yaml").read_text())
        pad = float(data["meta"]["padding_assumed_m"])
        for o in data["obstacles"]:
            at = level_path.plan_pose_in_world(chair.base, o["position"])
            cs = p.createCollisionShape(
                p.GEOM_BOX, halfExtents=[float(d) / 2 + pad for d in o["dims"]], physicsClientId=c
            )
            body = p.createMultiBody(0, cs, basePosition=at[0], baseOrientation=at[1], physicsClientId=c)
            bodies.append((body, f"{layer}/{o['name']}"))
    reach = level_path.CLEAR_WANT_M + 0.05
    q_start = holding_pose(model, SPOT)
    rng = np.random.default_rng(5)
    for up in (None, level_path.up_in_tool(model.fk(q_start)[:3, :3])):
        chair.set_container(up)
        for q in q_start + rng.normal(0.0, 0.4, (40, 7)):
            got = chair.clearance(q)
            want = (np.inf, "", "")
            for body, name in bodies:
                for pt in p.getClosestPoints(robot, body, reach, physicsClientId=c):
                    if pt[3] not in chair.fixed and pt[8] < want[0]:
                        link = p.getJointInfo(robot, pt[3], physicsClientId=c)[12].decode()
                        want = (float(pt[8]), link, name)
            if up is not None:
                for body, name in bodies:
                    for pt in p.getClosestPoints(chair.container, body, reach, physicsClientId=c):
                        if pt[8] < want[0]:
                            want = (float(pt[8]), "the container", name)
            assert got == want
    for body, _ in bodies:
        p.removeBody(body, physicsClientId=c)
