"""Safety checks for the fridge's collision budget and grasp/release handoffs."""

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fridge_hook import open_door, push_open, world_budget
from fridge_hook._door.common import Refused
from fridge_hook_fake import fridge  # noqa: F401 -- parametrized arm and planner fixture
from scipy.spatial.transform import Rotation

FIXTURES = Path(os.getenv("FRIDGE_HOOK_REPLAY_ROOT", "")) / "tests/arm/fixtures"


def _replay(name):
    path = FIXTURES / name
    if not path.is_file():
        pytest.skip("requires the local WS11 placement replays")
    return json.loads(path.read_text())


def box(name, x, y=0.0):
    return dict(name=name, position=[x, y, 0], dims=[0.1, 0.1, 0.1], rpy_deg=[0, 0, 0])


def test_budget_keeps_near_and_fixed_boxes_and_logs_far_drop(capsys):
    fixed, near, far = box("handle", 0.7), box("room_near", 0.9), box("room_far", 2)
    assert world_budget.fit_boxes(
        [fixed], [near, far], budget=60, reserved=58, padding=0.02, label="insert"
    ) == [near, fixed]
    assert "dropped room_far" in capsys.readouterr().out


def test_budget_merge_contains_original_rotated_boxes():
    a, b = box("a", 0.8), box("b", 0.8)
    yaw = Rotation.from_euler("z", 31, degrees=True)
    b["position"] = (np.array(a["position"]) + yaw.apply([0.1, 0, 0])).tolist()
    a["rpy_deg"] = b["rpy_deg"] = [0, 0, 31]
    (merged,) = world_budget.fit_boxes(
        [], [a, b], budget=1, reserved=0, padding=0.02, label="route"
    )
    for original in (a, b):
        center = yaw.inv().apply(np.subtract(original["position"], merged["position"]))
        assert np.all(
            abs(center) + np.asarray(original["dims"]) / 2 <= np.asarray(merged["dims"]) / 2
        )


def test_budget_refuses_unmergeable_near_boxes():
    with pytest.raises(Refused, match=r"61 boxes still needed with collision_cache_obb=60"):
        world_budget.fit_boxes(
            [],
            [box("a", 0.7), box("b", 0.7, 0.3)],
            budget=60,
            reserved=59,
            padding=0.02,
            label="route",
        )


def test_empty_close_gets_one_new_view_then_refuses(fridge):
    arm, planner, _ = fridge
    close = arm.gripper
    looks = []
    miss = _replay("fridge_ws11_s.json")["dock-00-2027"]
    assert not miss["contact_events"] and miss["angle_deg"] == 0.0

    def empty(position, **kwargs):
        close(position, **kwargs)
        if position > 0.5:
            arm.gripper_pos = 1.0

    def retry():
        looks.append(len(arm.sent))
        return open_door.detect(arm)

    arm.gripper = empty
    with pytest.raises(open_door.GraspUnconfirmed, match="empty close"):
        open_door.run(
            arm, planner, True, push=False, around=False, swing_deg=60, detect_retry=retry
        )
    assert looks == [2]
    assert [position for position, _, _ in arm.grips] == [1, 0, 1, 0]
    assert len(arm.sent) == 3  # approach, collision-checked retreat, approach


def test_close_uses_measured_feedback_in_preference_to_legacy_state():
    arm = SimpleNamespace(
        gripper=lambda *args, **kwargs: True,
        gripper_state=lambda: SimpleNamespace(position=0.68, current=0.0, present=True),
        get_state=lambda: {"gripper_pos": 1.0},
    )
    open_door.confirm_grasp(arm)


def test_calibrated_tracking_miss_can_replan_the_push():
    data = _replay("fridge_ws11_s.json")["dock-20-1531"]
    plan = dict(swing_deg=data["target_deg"], after=push_open.PushOpen((1, 0)))
    assert open_door.can_replan_swing(plan, data["estimated_deg"], data["end_error_m"])
    assert not open_door.can_replan_swing(plan, data["estimated_deg"], 0.06)
    assert not open_door.can_replan_swing(plan, 35, data["end_error_m"])


def test_kitchen_031_fits_the_deployed_cache():
    data = _replay("fridge_ws11_s_kitchen_031.json")
    before = data["reserved"] + len(data["required"]) + len(data["surroundings"])
    assert before == 61
    fitted = world_budget.fit_boxes(**data)
    assert len(fitted) + data["reserved"] == 60
    assert fitted[-len(data["required"]) :] == data["required"]


def test_world_collision_at_release_plans_a_checked_clearance(monkeypatch):
    from fridge_hook import planning

    normal = np.array([0.0, 1.0])
    source = _replay("fridge_ws11_s.json")["dock-23-2027"]
    assert "INVALID_START_STATE_WORLD_COLLISION" in source["detail"]
    door = {"door_open_deg": 45.4}  # estimate used by the original planner
    model = SimpleNamespace(
        df=SimpleNamespace(_rot=lambda deg: np.eye(2), n=normal),
        full=lambda deg: [box("body", 1), box("handle", 0.7)],
    )
    retreat = planning.line(
        np.array([0.6, 0.2, 0.4]), np.array([0.0, 0.0, 0.0, 1.0]), "retreat", [box("body", 1)]
    )
    monkeypatch.setattr(push_open, "FridgeModel", lambda door: model)
    monkeypatch.setattr(push_open, "back_off_goals", lambda *args: [retreat])
    monkeypatch.setattr(push_open, "release_geometry", lambda *args: np.zeros((1, 3)))
    after = push_open.PushOpen((1, 0), base_moves=False)
    monkeypatch.setattr(after, "safe_routes", lambda *args, **kwargs: [(0, 90)])
    checked = []

    def motion(goals, q, **kwargs):
        checked.append(goals[0])
        return planning.Motion(goals, [SimpleNamespace(q=np.array([q]))], q), None

    def route(planner, door, q, pose, world, model, **kwargs):
        assert {b["name"] for b in world} == {"body", "handle"}
        if len(checked) == 1:
            return None, source["detail"], ""
        assert pose[0][1] == pytest.approx(retreat.pos[1] + push_open.RELEASE_CLEARANCE_M)
        return planning.Motion([], [], q), (0.35, 0, 1, False), ""

    monkeypatch.setattr(push_open, "plan_finished_push", route)
    planner = SimpleNamespace(motion=motion, world=None)
    ok, _ = after.plan(planner, door, np.zeros(7), (retreat.pos, retreat.quat), from_arm=True)
    assert ok
    assert len(checked) == 2
    assert checked[1].world == retreat.world
    assert len(after.motion.goals) == 2
    assert all(goal.blend == 0.0 for goal in after.motion.goals)


def _release_near_j6_limit(monkeypatch, minimum):
    """A measured release whose 7 cm back-off ends in J6's limit margin; the 6 cm one does not."""
    from fridge_hook import constants, planning

    model = SimpleNamespace(
        df=SimpleNamespace(_rot=lambda deg: np.eye(2), n=np.array([0.0, 1.0])), full=lambda deg: []
    )
    monkeypatch.setattr(push_open, "FridgeModel", lambda door: model)
    monkeypatch.setattr(constants, "GRASP", "side")
    monkeypatch.setattr(constants, "SIDE_BACK_OFF_MIN_M", minimum)
    asked = []

    def goals(model, deg, pose, distance=None):
        asked.append(constants.SIDE_BACK_OFF_M if distance is None else distance)
        return [
            planning.line(
                np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), f"back {asked[-1] * 100:.0f} cm", []
            )
        ]

    def motion(backs, q, **kwargs):
        if asked[-1] > 0.065:
            return (
                None,
                "back 7 cm off the handle: point 7/7: J6 at -114 deg, within 6 deg of its limit",
            )
        return planning.Motion(backs, [SimpleNamespace(q=np.array([q]))], q), None

    monkeypatch.setattr(push_open, "back_off_goals", goals)
    monkeypatch.setattr(push_open, "release_geometry", lambda *args: np.zeros((1, 3)))
    monkeypatch.setattr(
        push_open,
        "plan_finished_push",
        lambda planner, door, q, *a, **k: (planning.Motion([], [], q), (0.35, 0, 1, False), ""),
    )
    after = push_open.PushOpen((1, 0), base_moves=False)
    monkeypatch.setattr(after, "safe_routes", lambda *args, **kwargs: [(0, 90)])
    planner = SimpleNamespace(motion=motion, world=None)
    pose = (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
    return after, planner, pose, asked


def test_release_near_the_j6_limit_refuses_by_default(monkeypatch):
    after, planner, pose, asked = _release_near_j6_limit(monkeypatch, 0.0)
    ok, why = after.plan(planner, {"door_open_deg": 50.5}, np.zeros(7), pose, from_arm=True)
    assert not ok and "within 6 deg of its limit" in why
    assert asked == [0.07]


def test_release_near_the_j6_limit_backs_off_less_when_enabled(monkeypatch):
    after, planner, pose, asked = _release_near_j6_limit(monkeypatch, 0.05)
    ok, _ = after.plan(planner, {"door_open_deg": 50.5}, np.zeros(7), pose, from_arm=True)
    assert ok
    assert asked == pytest.approx([0.07, 0.06])
    # the plan made before the swing never shortens the back-off: it must still pass in full
    ok, _ = after.plan(planner, {"door_open_deg": 50.5}, np.zeros(7), pose)
    assert not ok


def test_the_shortest_release_back_off_still_frees_the_bar(monkeypatch):
    after, planner, pose, asked = _release_near_j6_limit(monkeypatch, 0.05)
    planner.motion = lambda backs, q, **kwargs: (
        None,
        "back off: J6 at -116 deg, within 6 deg of its limit",
    )
    ok, _ = after.plan(planner, {"door_open_deg": 50.5}, np.zeros(7), pose, from_arm=True)
    assert not ok
    assert asked == pytest.approx([0.07, 0.06, 0.05])
    with pytest.raises(ValueError, match="open_release_back_off_min_m"):
        open_door.configure("/tmp", release_back_off_min_m=0.03)


def test_the_open_preflight_budget_is_configurable(monkeypatch):
    monkeypatch.setattr(open_door, "OPEN_PREFLIGHT_S", 8.0)
    with pytest.raises(ValueError, match="open_preflight_s"):
        open_door.configure("/tmp", preflight_s=0.0)
    assert open_door.OPEN_PREFLIGHT_S == 8.0


def test_retry_stationary_check_requires_full_world_validation(fridge):
    from fridge_hook import planning

    arm, planner, world = fridge
    q = np.asarray(arm.get_state()["position"])
    obstacles = [box("handle", 0.8)]
    arm.plan_to_joints = lambda *args, **kwargs: SimpleNamespace(
        success=False, message="LIBRARY_VALIDATION_FAILED: arm_joint_6 velocity 1.250 > limit"
    )

    def validate(legs, radii, **kwargs):
        assert world.loaded[-1] == obstacles[0]
        np.testing.assert_allclose(legs[0].q, np.tile(q, (3, 1)))
        assert not legs[0].qd.any() and not radii
        return SimpleNamespace(success=True)

    arm.blend = validate
    assert planner.preflight_start(obstacles, q, q, grasp_retry=True) is None

    arm.blend = lambda *args, **kwargs: SimpleNamespace(success=False, message="infeasible state")
    with pytest.raises(planning.StartNotClear, match="stationary check: infeasible state"):
        planner.preflight_start(obstacles, q, q, grasp_retry=True)


def test_step_through_unconfirmed_grasp_holds_for_operator(fridge):
    arm, planner, _ = fridge
    phases = []
    planner.confirm_phase = phases.append
    close = arm.gripper

    def empty(position, **kwargs):
        close(position, **kwargs)
        arm.gripper_pos = 1.0

    arm.gripper = empty
    with pytest.raises(open_door.Refused, match="Grasp unconfirmed"):
        open_door.run(arm, planner, True, push=False, around=False, swing_deg=60)
    assert phases == ["approach", "close"]
    assert [position for position, _, _ in arm.grips] == [1]
    assert len(arm.sent) == 1


def _search_took(monkeypatch, seconds):
    """The search as if it took `seconds`: the look is that old when the first motion is due."""
    execute = open_door.execute_open

    def late(ai, planner, plan, **kwargs):
        plan["looked_at"] -= seconds
        return execute(ai, planner, plan, **kwargs)

    monkeypatch.setattr(open_door, "execute_open", late)


def test_an_old_look_still_opens_by_default(fridge, monkeypatch, capsys):
    arm, planner, _ = fridge
    _search_took(monkeypatch, 200.0)
    assert open_door.run(arm, planner, True, push=False, around=False, swing_deg=60)
    assert re.search(r"planned on is 20\d s old at the first motion", capsys.readouterr().out)


def test_an_old_look_refuses_before_any_motion_when_limited(fridge, monkeypatch):
    arm, planner, _ = fridge
    monkeypatch.setattr(open_door, "LOOK_MAX_AGE_S", 120.0)
    _search_took(monkeypatch, 200.0)
    with pytest.raises(Refused, match=r"20\d s old.*Send the open again"):
        open_door.run(arm, planner, True, push=False, around=False, swing_deg=60)
    assert not arm.sent


def test_a_fresh_look_opens_when_limited(fridge, monkeypatch):
    arm, planner, _ = fridge
    monkeypatch.setattr(open_door, "LOOK_MAX_AGE_S", 120.0)
    assert open_door.run(arm, planner, True, push=False, around=False, swing_deg=60)


def test_the_look_age_limit_is_configurable(monkeypatch):
    monkeypatch.setattr(open_door, "LOOK_MAX_AGE_S", 0.0)
    with pytest.raises(ValueError, match="open_look_max_age_s"):
        open_door.configure("/tmp", look_max_age_s=-1.0)
    assert open_door.LOOK_MAX_AGE_S == 0.0


def test_the_automatic_search_limits_follow_the_preflight_budget(monkeypatch):
    for name in ("OPEN_PREFLIGHT_S", "OPEN_POLICY_S", "FRONT_SEARCH_S", "SIDE_FIXED_SEARCH_S"):
        monkeypatch.setattr(open_door, name, getattr(open_door, name))

    def limits():
        return (open_door.OPEN_POLICY_S, open_door.FRONT_SEARCH_S, open_door.SIDE_FIXED_SEARCH_S)

    open_door.configure("/tmp")
    assert limits() == (20.0, 12.0, 7.0)
    open_door.configure("/tmp", preflight_s=8.0)
    assert limits() == (20.0, 12.0, 7.0)
    open_door.configure("/tmp", preflight_s=40.0)
    assert limits() == (100.0, 60.0, 35.0)
