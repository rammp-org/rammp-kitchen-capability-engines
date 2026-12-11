"""shelf_grab.py: Grab ready (can_reach), the item -> their target mapping, the shelves, and the
dispatch to #142's grab_can and #146's take-out (fakes of their modules here; the real ones in the
arm test image, test_shelf_grab_libs.py): a can and a cup by grasp.grab's hybrid can route, a
container by the take-out stopped after its lift, constants put back, a refusal before the arm moved
-> GrabRefused, after it -> GrabFailed; and shelf view's Grab button through the hook (arm_views
grab_mode "grasp")."""

import math
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import test_lookat as tl
from fridge_peering_mode import shelf_grab as sg
from fridge_peering_mode import shelf_view as sv
from fridge_peering_mode.items import Item, from_front, to_front
from test_shelf_view import FakeIo

_ra = sys.modules["rammp_arm"]  # test_lookat's stub, or the real module in the arm image
for _k, _v in (("GO_TO_SPEED_SCALE", 0.3), ("IMPEDANCE", {"torque_limit": [10.0] * 7})):
    if not hasattr(_ra, _k):
        setattr(_ra, _k, _v)

N, A, UP = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
# the fridge front measured on the chair (12-08): arm_mount (0.835, 0.05, 0.27), 0.45 x 0.84 m
FRONT = dict(
    origin=np.array([0.835, 0.05, 0.27]),
    R=np.column_stack([-A, -UP, N]),
    normal=N,
    width=0.45,
    height=0.84,
)
CFG = {
    "grab_can_height_frac": 0.7,
    **sg.PARAMS,
    "obstacle_wall_m": 0.04,
    "obstacle_body_depth_m": 0.3683,
    "obstacle_cabinet_gap_m": 0.0318,
    "obstacle_cabinet_wall_m": 0.0476,
    "obstacle_cabinet_top_m": 0.06,
    "obstacle_cabinet_front_m": 0.0545,
    "door_hinge_side": "left",
    "door_open_deg": 95.0,
    "door_width_m": 0.4477,
    "door_depth_m": 0.10668,
    "door_slab_m": 0.0445,
    "door_pin_behind_face_m": 0.019,
    "row_gap_m": 0.08,
}


def item(
    cls, depth=0.05, lateral=0.0, bottom=-0.05, size=(0.066, 0.066, 0.122), iid=None, front=FRONT
):
    """An item placed as items.py places it: the centre half its depth behind the face."""
    h = bottom + size[2] / 2
    c = from_front(front, (depth + size[0] / 2, lateral, h))
    return Item(
        iid or f"{cls.replace(' ', '_')}_1",
        cls,
        0.9,
        tuple(c),
        size,
        depth,
        lateral,
        h,
        bottom,
        (0, 0, 1, 1),
        0,
    )


CAN = item("can")
FOOD = item("food container", size=(0.17, 0.17, 0.09))


def near(d):
    """`d` m closer to the arm: the chair driven forward (the approach)."""
    return {**FRONT, "origin": FRONT["origin"] - d * N}


# ------------------------------------------------------------------ Grab ready


def test_routes_by_class():
    assert [sg.route_of(item(c)) for c in ("can", "cup", "food container", "mug")] == [
        sg.CAN,
        sg.CAN,  # a cup without the blue handle, the can's size: the can's grab (Alex 12-09)
        sg.TAKE_OUT,
        None,
    ]
    assert sg.route_of(replace(item("cup"), handle=True)) == sg.CUP
    assert sg.can_reach(item("mug"), FRONT, CFG) == (False, "no grab for a mug")
    wide = item("cup", size=(0.09, 0.09, 0.12))
    assert sg.route_of(wide) is None
    assert sg.can_reach(wide, FRONT, CFG) == (
        False, "no grab for a plain cup 9.0 cm wide: over the can grab's 7.6 cm "
        "(grab_cup_as_can_extra_m)"
    )  # fmt: skip


def test_can_grasp_point_is_60pc_up_the_can_plus_the_chosen_depth_along_80_deg():
    p = sg.can_point(CAN, FRONT, CFG)
    q = to_front(FRONT, p) - to_front(FRONT, CAN.center)
    tilt = math.radians(sg.CAN_TILT_DEG)
    up = (0.6 - 0.5) * CAN.size[2]  # the centre is half way up; Alex 12-08: 60 % up
    # +0.015: past the axis, the push guarded (Alex 12-08: an inch deeper; the palm on the can
    # is arrived)
    d = CFG["grab_can_depth_m"]
    assert d == pytest.approx(0.015)
    assert q == pytest.approx([d * math.sin(tilt), 0.0, -d * math.cos(tilt) + up])
    # the twin's cp4 can: 12.2 cm tall on the shelf at 0.388: grasped at 0.388 + 0.0732
    c = sg.can_centre(CAN, FRONT, CFG)
    assert c[2] - (CAN.center[2] - CAN.size[2] / 2) == pytest.approx(0.6 * CAN.size[2])


def test_container_point_is_its_face_at_brim_height_over_its_shelf():
    p = sg.container_point(FOOD, FRONT, CFG)
    assert to_front(FRONT, p) == pytest.approx([FOOD.depth, FOOD.lateral, FOOD.bottom + 0.060])


def test_from_the_scan_park_a_deep_item_is_past_the_reach_and_says_how_much_closer():
    deep = item("can", depth=0.30)
    ok, why = sg.can_reach(deep, FRONT, CFG)
    d = sg.reach_distance(deep, FRONT, CFG)
    # the face, the radius, the tool +0.015 along 80 deg (past the axis)
    assert not ok and d == pytest.approx(0.835 + 0.30 + 0.033 + 0.0148, abs=0.01)
    assert f"({d - 1.15:.2f} m closer)" in why
    closer = near(d - 1.1)
    assert sg.can_reach(item("can", depth=0.30, front=closer), closer, CFG) == (True, "")


def test_too_close_is_refused_too():
    ok, why = sg.can_reach(item("can", front=near(0.4)), near(0.4), CFG)
    assert not ok and "further" in why


def test_a_can_under_a_low_shelf_is_still_grabbed_its_raise_at_the_floor():
    """d676464 (snorlax 12-09 run 2: -0.6 cm measured over a can with room over it): a can is
    never refused for the room over it; its raise is at least CAN_RAISE_FLOOR_M. A container
    still is."""
    above = (
        CAN.bottom + CAN.size[2] + 0.02 + 0.015
    )  # the shelf over it: 1.5 cm over its top, 2 cm thick: 0.5 cm to raise it (1 cm margin)
    assert sg.can_reach(CAN, FRONT, CFG, above=above) == (True, "")
    assert sg.can_raise(CAN, FRONT, CFG, above - 0.03) == pytest.approx(sg.CAN_RAISE_FLOOR_M)
    # 2 cm over it (chair 12-08, can_1): 1 cm, enough to slide it over the shelf's lip
    assert sg.can_reach(CAN, FRONT, CFG, above=above + 0.005)[0]
    box = item("food container", size=(0.15, 0.15, 0.08))
    ok, why = sg.can_reach(box, FRONT, CFG, above=box.bottom + 0.08 + 0.02 + 0.01)
    assert not ok and "to lift it" in why
    # 1.5 cm whatever the room (Alex 12-08: a cm or so leaves the fridge)
    assert sg.can_raise(CAN, FRONT, CFG, above + 0.1) == pytest.approx(0.015)
    assert sg.can_raise(CAN, FRONT, CFG) == pytest.approx(0.015)


def test_a_short_item_has_no_brim_to_pinch():
    ok, why = sg.can_reach(item("food container", size=(0.15, 0.15, 0.01)), FRONT, CFG)
    assert not ok and "no brim" in why


def test_shelf_boxes_under_and_over_the_item():
    under, over = sg.shelf_boxes(CAN, FRONT, CFG, above=0.3, clear=0.02)
    assert (
        under["name"] == "fridge_peering_shelf_under"
        and over["name"] == "fridge_peering_shelf_over"
    )
    top_under = under["position"][2] + under["dims"][2] / 2
    bottom_over = over["position"][2] - over["dims"][2] / 2
    assert top_under == pytest.approx(0.27 + CAN.bottom - 0.02)
    assert bottom_over == pytest.approx(0.27 + 0.3 - 0.02 + 0.02)
    assert under["dims"] == pytest.approx([0.3683 - 0.04, 0.45 - 0.08, 0.02])
    assert sg.shelf_boxes(CAN, FRONT, CFG) == [sg.shelf_boxes(CAN, FRONT, CFG, above=0.3)[0]]


def test_shelf_above_is_the_next_row_up():
    rows = [types.SimpleNamespace(bottom=b) for b in (-0.05, 0.25, 0.5)]
    assert sg.shelf_above(CAN, rows, 0.08) == 0.25
    assert sg.shelf_above(item("can", bottom=0.5), rows, 0.08) is None


def test_problems():
    assert sg.problems(CFG) == []
    assert sg.problems({**CFG, "grab_mode": "x", "grab_reach_min_m": 2.0})


# ------------------------------------------------------------------ the dispatch (fakes of their
# modules)


class Arm:
    def __init__(self):
        self.q = np.zeros(7)
        self.events = []

    def raw_joints(self):
        return self.q.copy()

    def get_state(self):
        return {"ee_pos": [0.3, 0.0, 0.4, 0, 0, 0, 1]}

    grip, closes_to = 0.0, 0.7  # the take-out's close ends at closes_to

    def gripper_state(self):
        return types.SimpleNamespace(position=self.grip)


class Ctx:
    def __init__(self):
        self.progressed = []

    def checkpoint(self):
        pass

    def progress(self, phase, pct, message="", pausable=True):
        self.progressed.append(phase)


class World:
    def __init__(self, ok=True):
        self.ok, self.pushed = ok, []

    def push(self, boxes, label):
        self.pushed.append((label, [b["name"] for b in boxes]))
        return self.ok


def fake_libs(arm, fail=None):
    """grasp, take_out, place_motion, collision_world stand-ins. fail: (step, moved) -- raise their
    refusal at `step`, after moving the arm when `moved`."""
    grasp = types.ModuleType("grasp")
    grasp.Abort = type("Abort", (Exception,), {})
    grasp.CAN_DEPTH_M, grasp.CAN_LATERAL_M, grasp.HYBRID_RAISE_M = 0.061, -0.021, 0.15
    grasp.PRE_J2_MAX_DEG = -40.0
    pm = types.ModuleType("place_motion")
    pm.Refused = type("Refused", (Exception,), {})
    pm.CHECK_WITHIN, pm.LINE_STEP_DEG, pm.GRIPPER_FULL_RAD = 0.05, 1.0, 0.8
    pm.dense = lambda qs, step: qs
    pm.checkers = []

    class Checker:
        def __init__(self, model, boxes, within=None):
            self.boxes, self.closed = [b["name"] for b in boxes], False
            pm.checkers.append(self)

        def close(self):
            self.closed = True

    pm.Checker, pm.Model = Checker, lambda: "model"
    cw = types.ModuleType("collision_world")
    cw.InvalidGeometry = type("InvalidGeometry", (ValueError,), {})

    def check_local_path(*a, **k):
        arm.events.append(("check", a[6]))
        arm.clear_mins.append(a[4])
        arm.fingers.append(k.get("fingers"))
        a[7](  # its report: the worst sample
            dict(phase=a[6], distance_mm=9.0, required_mm=a[4] * 1000, pair="tip vs shelf_under",
                 gripper_closed=k.get("fingers", (False,))[0])
        )  # fmt: skip

    arm.clear_mins, arm.fingers = [], []
    cw.check_local_path = check_local_path
    to = types.ModuleType("take_out")

    def step(name, exc):
        arm.events.append((name,))
        if fail and fail[0] == name:
            if fail[1]:
                arm.q[1] += 0.3
            raise exc(f"{name} refused")

    def grab(arm_, camera, model, execute, log, progress, view, **kw):
        arm.events.append(
            (
                "grab",
                execute,
                kw,
                (
                    grasp.CAN_DEPTH_M,
                    grasp.CAN_LATERAL_M,
                    grasp.HYBRID_RAISE_M,
                    grasp.PRE_J2_MAX_DEG,
                ),
            )
        )
        step("approach", grasp.Abort)
        if execute:
            arm.q[0] += 0.5
        return {"executed": execute, "raised": execute, "grasp_point": [1, 2, 3]}

    def grasp_pose(model, q0, point, reach_in, grasp_depth, grasp_up, pitch_deg=0.0, heading=None):
        arm.events.append(
            ("grasp_pose", np.asarray(point), reach_in, grasp_depth, grasp_up, pitch_deg, heading)
        )
        t = np.asarray(point) + grasp_depth * heading
        return dict(heading=heading, quat=[0, 0, 0, 1], target=t, pre=t - reach_in * heading)

    def plan_cavity_take_out(arm_, model, q0, cand, cfg, minimum_withdrawal_m, checkpoint, log):
        arm.events.append(("standoffs", minimum_withdrawal_m))
        cfg["collision_check"]("line in", [q0])
        step("plan", pm.Refused)
        return {**cand, "minimum_withdrawal_m": minimum_withdrawal_m}, {"approach_t": [0.0, 2.0]}

    def run_take_out(arm_, model, q0, cand, legs, cfg, ctx, log):
        arm.q[0] += 0.5
        cfg["grip_measured"](0.45)  # #146: the opening the gripper reports at the pre-grasp ...
        cfg["collision_check"]("line, gripper at 0.45", [q0])  # ... the line in checked again
        to.close_on_brim(arm_, log)  # as #146's run_take_out calls it: the module's name
        step("lift", pm.Refused)
        to.execute_withdrawal(
            arm_, model, cand["pre"], cfg, ctx, log, {"out_target": np.array([0.7, 0, 0.3])}
        )
        return {"executed": True}

    def execute_withdrawal(*a, **k):
        arm.events.append(("withdrew",))

    def close_on_brim(arm_, log):
        arm.events.append(("close",))
        arm.grip = arm.closes_to
        return arm.grip

    def set_gripper(arm_, position, log, what):
        arm.events.append(("open", position))
        arm.grip = position
        return position

    to.close_on_brim, to.set_gripper = close_on_brim, set_gripper

    grasp.grab = grab
    to.grasp_pose, to.plan_cavity_take_out, to.run_take_out, to.execute_withdrawal = (
        grasp_pose,
        plan_cavity_take_out,
        run_take_out,
        execute_withdrawal,
    )
    return grasp, to, pm, cw


def at(it):
    """Where the chair is for a grab of `it`: 10 cm in from the scan park for a can (its grasp point
    >= 0.70 m out), the park for a container (its pre-grasp, >= 15 cm back, >= 0.70 m out)."""
    return FRONT if sg.route_of(it) == sg.TAKE_OUT else near(0.1)


def grab(it, execute=True, fail=None, front=None, world=None, **kw):
    arm = Arm()
    libs = fake_libs(arm, fail)
    out = sg.grab_selected(
        it,
        front=front or at(it),
        cfg=CFG,
        arm=arm,
        ctx=Ctx(),
        log=lambda s: None,
        world=world,
        execute=execute,
        libs=libs,
        **kw,
    )
    return out, arm, libs


@pytest.mark.parametrize("cls", ["can"])
def test_a_can_runs_grab_can_hybrid_with_our_target_and_constants_put_back(cls):
    world = World()
    out, arm, (grasp, *_) = grab(item(cls), world=world, above=0.2)
    (_, execute, kw, consts) = arm.events[0]
    assert out["route"] == sg.CAN and execute is True and out["raised"]
    assert kw["route"] == "hybrid" and kw["target"] == "can" and kw["yaw_deg"] == pytest.approx(0.0)
    assert np.allclose(kw["container"], sg.can_centre(item(cls), FRONT, CFG))
    room = 0.2 - 0.02 - (CAN.bottom + CAN.size[2])
    assert room > 0.025 and consts == pytest.approx((0.015, 0.0, 0.015, 20.0))
    assert (grasp.CAN_DEPTH_M, grasp.CAN_LATERAL_M, grasp.HYBRID_RAISE_M) == (0.061, -0.021, 0.15)
    assert grasp.PRE_J2_MAX_DEG == -40.0
    ((label, names),) = world.pushed
    assert label == "grab" and names[-2:] == [
        "fridge_peering_shelf_under",
        "fridge_peering_shelf_over",
    ]
    assert "fridge_peering_door" in names


def test_a_dry_run_plans_only():
    out, arm, _ = grab(CAN, execute=False)
    assert out["executed"] is False and np.allclose(arm.q, 0)


def test_a_container_runs_the_take_out_stopped_after_its_lift():
    out, arm, (_, to, pm, _) = grab(FOOD)
    names = [e[0] for e in arm.events]
    # no withdrawal, no carry; the line in checked again at the gripper's measured opening
    assert names == ["grasp_pose", "standoffs", "check", "plan", "check", "close", "lift"]
    assert arm.events[1] == ("standoffs", 0.0)  # the joystick backs it out
    _, point, reach_in, depth, up, pitch, heading = arm.events[0]
    assert to_front(FRONT, point) == pytest.approx([FOOD.depth, FOOD.lateral, FOOD.bottom + 0.060])
    assert (reach_in, depth, up, pitch) == (0.30, -0.025, 0.0, 20.0) and np.allclose(heading, N)
    assert out["lifted"] and out["withdrawal_planned_to"] == [0.7, 0, 0.3] and out["gripper"] == 0.7
    assert to.execute_withdrawal.__name__ == "execute_withdrawal"  # put back
    (checker,) = pm.checkers
    assert checker.closed and "fridge_peering_shelf_under" in checker.boxes


@pytest.mark.parametrize("closed", [0.983, 0.97, 1.0])
def test_a_take_out_closed_on_nothing_is_a_miss_reopened_before_the_lift(closed):
    """Twin park sweep 7e6f540: the pads closed in front of the lid, the gripper read 0.983 and the
    grab logged "holding". At grab_container_empty_grip (0.97) or more it is a miss: the gripper
    goes back to the opening it reached in with, nothing is lifted, and it is GrabFailed (the arm
    moved), which shelf view backs out of and reports as grab_failed."""
    arm = Arm()
    arm.closes_to = closed
    libs = fake_libs(arm)
    lines = []
    with pytest.raises(sg.GrabFailed, match=sg.MISSED) as got:
        sg.grab_selected(FOOD, front=at(FOOD), cfg=CFG, arm=arm, ctx=Ctx(), log=lines.append,
                         world=None, execute=True, libs=libs)  # fmt: skip
    names = [e[0] for e in arm.events]
    assert names[-2:] == ["close", "open"] and "lift" not in names
    assert arm.events[-1] == ("open", CFG["grab_container_grip_open"]) and arm.grip == 0.5
    assert f"closed to {closed:.3f}" in str(got.value) and "reopened to 0.50" in str(got.value)
    assert not any("holding" in m for m in lines)
    assert libs[1].close_on_brim.__name__ == "close_on_brim"  # put back


def test_a_take_out_closed_on_the_brim_is_held_and_logged_with_its_reading():
    """#146's hardware close on its 3.8 mm brim read 0.935: a grip, under 0.97."""
    arm = Arm()
    arm.closes_to = 0.935
    lines = []
    out = sg.grab_selected(FOOD, front=at(FOOD), cfg=CFG, arm=arm, ctx=Ctx(), log=lines.append,
                           world=None, execute=True, libs=fake_libs(arm))  # fmt: skip
    assert out["lifted"] and out["gripper"] == 0.935
    assert any("holding the food container (gripper 0.935, under" in m for m in lines)


def test_the_take_out_checks_its_minimum_with_the_fingers_it_reaches_in_with():
    """#146's cavity take-out's finger states (microwave_grab_node._cavity_grasp): the knuckle at
    grab_container_grip_open (x 0.8 rad, the 2F-85's travel) and closed, then at the opening the
    gripper reports (grip_measured). Not check_local_path's default fully open: twin 12-08's
    4.999 / 4.83 / 3.98 mm refusals were the open lower fingertip crossing the shelf's front face.
    At grab_container_clear_min_m itself: no slack."""
    _, arm, _ = grab(FOOD)
    assert arm.clear_mins == [CFG["grab_container_clear_min_m"]] * 2
    assert arm.fingers == [(pytest.approx(0.4), True), (pytest.approx(0.36), True)]
    assert not hasattr(sg, "TAKE_OUT_CLEAR_SLACK_M")


def test_the_take_out_logs_its_least_clearance_per_path():
    worst = {
        "insertion": dict(distance_mm=8.94, required_mm=5.0, pair="finger vs shelf_under",
                          gripper_closed=0.4),
        "withdrawal": dict(distance_mm=28.6, required_mm=5.0, pair="finger vs shelf_under",
                           gripper_closed=True),
        "approach": dict(distance_mm=9000.0, required_mm=5.0, pair="", gripper_closed=0.4),
    }  # fmt: skip
    assert sg.clear_note(worst) == (
        "insertion 8.9 mm (finger vs shelf_under, fingers knuckle 0.40 rad); withdrawal 28.6 mm "
        "(finger vs shelf_under, fingers closed); approach nothing near"
    )


def test_take_out_cfg_is_the_cavity_take_out_on_the_driver_api():
    c = sg.take_out_cfg(CFG)
    assert c["straight_insertion"] and c["motion_speed_scale"] == 1.0 and c["grip_open"] == 0.5
    assert (
        c["take_lift"] == 0.02
        and c["impedance_in"] == 0.0  # #146 552bebc: the line in all in position control
        and c["take_gains"]["kq"] == [400.0] * 7
    )


@pytest.mark.parametrize("it, step", [(CAN, "approach"), (FOOD, "plan")])
def test_refused_before_the_arm_moved_is_grab_refused(it, step):
    with pytest.raises(sg.GrabRefused, match=f"{step} refused"):
        grab(it, fail=(step, False))


@pytest.mark.parametrize("it, step", [(CAN, "approach"), (FOOD, "lift")])
def test_refused_after_the_arm_moved_is_grab_failed_and_constants_put_back(it, step):
    arm = Arm()
    libs = fake_libs(arm, (step, True))
    with pytest.raises(sg.GrabFailed):
        sg.grab_selected(
            it,
            front=at(it),
            cfg=CFG,
            arm=arm,
            ctx=Ctx(),
            log=lambda s: None,
            execute=True,
            libs=libs,
        )
    grasp, to, pm, _ = libs
    assert grasp.HYBRID_RAISE_M == 0.15 and to.execute_withdrawal.__name__ == "execute_withdrawal"
    assert all(c.closed for c in pm.checkers)


def test_not_ready_and_a_refused_world_move_nothing():
    with pytest.raises(sg.GrabRefused, match="closer"):
        grab(item("can", depth=0.30), front=FRONT)
    with pytest.raises(sg.GrabRefused, match="cuRobo"):
        grab(CAN, world=World(ok=False))


def test_a_cancel_propagates_and_puts_the_constants_back():
    arm = Arm()
    grasp, to, pm, cw = fake_libs(arm)

    class Cancelled(Exception):
        pass

    def cancelled(*a, **k):
        raise Cancelled

    grasp.grab = cancelled
    with pytest.raises(Cancelled):
        sg.grab_selected(
            CAN,
            front=near(0.1),
            cfg=CFG,
            arm=arm,
            ctx=Ctx(),
            log=lambda s: None,
            libs=(grasp, to, pm, cw),
        )
    assert grasp.CAN_DEPTH_M == 0.061


# ------------------------------------------------------------------ shelf view's Grab button
# through the hook


def test_shelf_view_grab_button_runs_the_grab_and_a_refusal_lets_the_user_choose_again(monkeypatch):
    arm = tl.FakeArm()
    libs = fake_libs(types.SimpleNamespace(q=np.zeros(7), events=[]))
    calls = []

    def grab_selected(it, **kw):
        calls.append((it.item_id, kw["execute"], kw["above"]))
        if len(calls) == 1:
            raise sg.GrabRefused("the can is 1.20 m from the arm")
        return {"route": sg.route_of(it), "executed": kw["execute"]}

    monkeypatch.setattr(sg, "grab_selected", grab_selected)
    v = tl.views(arm, grab_mode="grasp", row_gap_m=0.08, grab_shelf_thickness_m=0.02)
    io = FakeIo(buttons=[(1.0, sv.GRAB), (2.0, sv.GRAB)])
    out = sv.ShelfView(v, io, sv.Settings(redetect=False)).run()
    assert len(calls) == 2 and out["ended"] == "grab" and out["grab"]["executed"] is False
    assert any("refused, nothing moved" in m for m in v._log.lines)
    # the shelf view says why, not "no plan to the grab view"
    assert any("not grabbed, nothing moved: the can is 1.20 m" in str(m) for m in io.logs)
    assert not any("no plan to the grab view" in str(m) for m in io.logs)
    assert libs  # the real modules are never imported here


# ------------------------------------------------------------------ the pre-grasp IK presolved


def test_the_cans_pre_grasp_is_presolved_with_our_j2_cap_and_answered_from_it():
    arm = Arm()
    grasp, to, pm, cw = fake_libs(arm)
    grasp.HYBRID_STANDOFFS_M = (0.08, 0.06, 0.04)
    grasp.PRE_SEEDS, grasp.PRE_MAX_CHANGE_DEG = 24, 100.0
    grasp.PRE_LIMIT_DEG = np.array([np.inf, 122.4, np.inf, 141.4, np.inf, 113.8, np.inf])
    R = np.eye(3)
    grasp.can_targets = lambda c, yaw: (None, np.asarray(c) + [0.04, 0, 0], None, R)
    real = []
    grasp.nearest_pre = lambda *a, **k: real.append(a) or ([9.0] * 7, 0.0)
    asked, answered = [], []

    def presolve(urdf, targets, q_now, consts, checkpoint, timeout_s, *rest):
        asked.append((urdf, targets, q_now, consts, timeout_s))
        return [("no pre-grasp within 100 deg"), ([0.1] * 7, 0.5), ([0.2] * 7, 0.4)], 0.7

    arm.robot_description = lambda: "<robot/>"
    inner = grasp.grab

    def grab_(*a, **kw):  # as _grab_hybrid: the longest stand-off that answers
        for (p, quat), s_ in zip(asked[0][1], grasp.HYBRID_STANDOFFS_M, strict=True):
            try:
                answered.append((s_, grasp.nearest_pre("model", p, quat, arm.raw_joints())))
                break
            except grasp.Abort as e:
                answered.append((s_, str(e)))
        return inner(*a, **kw)

    grasp.grab = grab_
    sg.grab_selected(
        CAN,
        front=near(0.1),
        cfg=CFG,
        arm=arm,
        ctx=Ctx(),
        log=lambda s: None,
        execute=True,
        libs=(grasp, to, pm, cw),
        presolve=presolve,
    )
    ((urdf, targets, q_now, consts, timeout_s),) = asked
    p_grasp = sg.can_centre(CAN, near(0.1), CFG) + [0.04, 0, 0]
    for (p, _), s_ in zip(targets, (0.08, 0.06, 0.04), strict=True):  # back along R's z
        assert p == pytest.approx(p_grasp - [0, 0, s_])
    assert consts["PRE_J2_MAX_DEG"] == 20.0 and consts["PRE_MAX_CHANGE_DEG"] == 100.0
    assert timeout_s == CFG["grab_ik_timeout_s"] == 30.0  # 12-09 run 23: a restart's first solve
    assert urdf == "<robot/>" and np.allclose(q_now, 0)
    assert answered == [(0.08, "no pre-grasp within 100 deg"), (0.06, ([0.1] * 7, 0.5))]
    assert not real  # nothing solved again in the node's process
    assert grasp.nearest_pre.__name__ == "<lambda>"  # put back


def test_a_presolved_answer_is_used_only_for_its_target_from_the_same_joints():
    grasp = types.SimpleNamespace(Abort=type("Abort", (Exception,), {}))
    grasp.nearest_pre = lambda *a, **k: "real"
    targets = [(np.array([1.0, 0, 0]), [0, 0, 0, 1])]
    pre = sg.solved_pre(grasp, targets, np.zeros(7), [([0.3] * 7, 0.2)])
    assert pre("m", np.array([1.0, 0, 0]), None, np.zeros(7) + 0.001) == ([0.3] * 7, 0.2)
    assert pre("m", np.array([1.1, 0, 0]), None, np.zeros(7)) == "real"
    assert pre("m", np.array([1.0, 0, 0]), None, np.zeros(7) + 0.1) == "real"
    refused = sg.solved_pre(grasp, targets, np.zeros(7), ["too far"])
    with pytest.raises(grasp.Abort, match="too far"):
        refused("m", np.array([1.0, 0, 0]), None, np.zeros(7))


def _wrist(lo, hi, swing=(2.0, 3.0), error=None):
    if error:
        return {"error": error}
    plan = [[0.0, 1.0], [[0.0] * 7, [0.1] * 7], [[0.0] * 7, [0.0] * 7]]
    return {
        "j6": [lo, hi],
        "min_abs_j6": 0.0 if lo <= 0.0 <= hi else min(abs(lo), abs(hi)),
        "swing_j5_j7": list(swing),
        "manip_min": 0.013,
        "min_abs_j4": 22.0,
        "raise_m": 0.06,
        "push": plan,
        "raise": plan,
    }


def test_the_wrist_singularity_on_the_push_is_streamed_in_joints_or_refused():
    lines = []
    cfg = dict(CFG, grab_min_wrist_deg=10.0, grab_wrist_swing_max_deg=30.0, grab_min_elbow_deg=20.0)
    # clear of J6 = 0: #142's ee_twist push as it is (the first stand-off that solved is used)
    got = sg.wrist_policy(["none", ([0.1] * 7, 0.5, _wrist(12.0, 40.0))], cfg, lines.append)
    assert got == (None, 0.06)
    # the replayed can (12-08 chair, offline on gen_1_5): J6 +4.8..-18.1 over push and raise,
    # J5 / J7 swing 2 / 3 deg: the push and the raise follow their joint paths
    got, raise_ok = sg.wrist_policy([([0.1] * 7, 0.5, _wrist(-18.1, 4.8))], cfg, lines.append)
    assert set(got) == {"push", "raise"} and got["push"].q.shape == (2, 7) and raise_ok == 0.06
    assert any("joint_velocity" in m for m in lines)
    with pytest.raises(sg.GrabRefused, match="wrist singularity"):
        sg.wrist_policy([([0.1] * 7, 0.5, _wrist(-18.0, 5.0, (45.0, 3.0)))], cfg, lines.append)
    with pytest.raises(sg.GrabRefused, match="can't be followed"):
        sg.wrist_policy([([0.1] * 7, 0.5, _wrist(0, 0, error="lost the branch"))], cfg, print)
    assert sg.wrist_policy(["none solved"], cfg, print) == (None, None)  # #142 refuses itself


def test_joint_push_passes_the_checked_paths_to_142s_stream_move():
    seen = []
    stream = types.SimpleNamespace(stream_move=lambda *a, **kw: seen.append((a[4], kw)))
    move = sg.joint_push(stream, {"push": "P", "raise": "R"})
    move("arm", "path", "q", 0.02, "push", print)
    move("arm", "path", "q", 0.02, "raise", print)
    move("arm", "path", "q", 0.02, "other", print)
    assert seen == [("push", {"checked": "P"}), ("raise", {"checked": "R"}), ("other", {})]


def test_presolve_refuses_after_its_timeout_and_stops_on_a_cancel(monkeypatch):
    monkeypatch.setattr(sg, "_CHILD", "import time; time.sleep(30)")
    with pytest.raises(sg.GrabRefused, match="took over 0.3 s"):
        sg.presolve_pres("", [], np.zeros(7), {}, lambda: None, 0.3)

    class Cancelled(Exception):
        pass

    def cancel():
        raise Cancelled

    with pytest.raises(Cancelled):
        sg.presolve_pres("", [], np.zeros(7), {}, cancel, 5.0)
    monkeypatch.setattr(sg, "_CHILD", "import sys; sys.exit('no grab_container')")
    with pytest.raises(sg.GrabRefused, match="IK failed: no grab_container"):
        sg.presolve_pres("", [], np.zeros(7), {}, lambda: None, 5.0)


# ------------------------------------------------------------------ the last look (refine_item)


def test_match_refined_takes_the_nearest_of_its_class_within_the_tolerance():
    can = CAN
    moved = item("can", lateral=0.02, iid="can_9")
    far = item("can", lateral=0.12, iid="can_8")
    cup = item("cup", lateral=0.0, iid="cup_3")
    got, why = sg.match_refined(can, [cup, far, moved], 0.05)
    assert why == "" and got.item_id == can.item_id and got.center == moved.center
    got, why = sg.match_refined(can, [cup, far], 0.05)
    assert got is None and "12.0 cm from where it was expected" in why
    got, why = sg.match_refined(can, [cup], 0.05)
    assert got is None and why == "no can seen (saw cup)"
    assert sg.match_refined(can, [], 0.05)[1] == "no can seen (saw nothing)"


class LastLook:
    def __init__(self, found, front):
        self._front, self.found, self.fronts = front, found, []

    merge_m = 0.0

    def detect(self):
        self.fronts.append(self._front)
        return (self.found, "") if self.found is not None else (None, "SAM 3 did not answer")

    def detect_parts(self):
        found, why = self.detect()
        return (found, [], why, None) if found is not None else (None, None, why, None)


def test_refine_item_detects_in_the_moved_front_and_keeps_the_item_id():
    v = tl.views(tl.FakeArm(), grab_mode="grasp", grab_refine_tol_m=0.05)
    moved_front = near(0.1)
    v._front = moved_front  # the approach's chair move
    held = {"origin": np.zeros(3)}
    seen = item("can", lateral=0.02, iid="can_7", front=moved_front)
    v._scanner = LastLook([item("cup", iid="cup_1", front=moved_front), seen], held)
    expected = item("can", front=moved_front)
    got = v.refine_item(expected)
    assert got.item_id == expected.item_id and got.center == seen.center
    assert v._scanner.fronts == [moved_front] and v._scanner._front is held  # put back
    assert any("re-measured" in m for m in v._log.lines)


def test_refine_item_refuses_with_its_reason():
    v = tl.views(tl.FakeArm(), grab_mode="grasp", grab_refine_tol_m=0.05)
    v._scanner = LastLook([item("can", lateral=0.2, front=v._front)], v._front)
    assert v.refine_item(item("can", front=v._front)) is None
    assert "the last look: the nearest can is 20.0 cm" in v.grab_why
    v._scanner = LastLook(None, v._front)
    assert v.refine_item(item("can", front=v._front)) is None
    assert v.grab_why == "the last look: SAM 3 did not answer"


def test_node_params_repeat_shelf_grabs():
    from test_fragment import params

    node = params()
    assert {k: node[k] for k in sg.PARAMS} == sg.PARAMS


# ------------------------------------------------------------------ the pre-grasp cuRobo takes


def test_a_can_too_near_a_side_wall_for_the_open_fingers_is_refused_at_grab_ready():
    inside = FRONT["width"] / 2 - CFG["obstacle_wall_m"]  # 0.185
    need = sg.CAN_OPEN_REACH_M + sg.PRE_CLEAR_M  # 0.117
    ok, why = sg.can_reach(item("can", lateral=-(inside - need) - 0.01), near(0.1), CFG, 0.2)
    assert not ok and why == (
        "the can is 10.7 cm from the fridge's right wall; the open fingers need 11.7 cm"
    )
    ok, why = sg.can_reach(item("can", lateral=inside - need + 0.02), near(0.1), CFG, 0.2)
    assert not ok and why.startswith("the can is 9.7 cm from the fridge's left wall")
    assert sg.can_reach(item("can", lateral=inside - need - 0.001), near(0.1), CFG, 0.2)[0]
    assert sg.wall_room(CAN, FRONT, CFG) == ""


# ------------------------------------------------------------------ the 12-09 hot patches


def test_the_cans_float_correction_moves_the_can_and_the_fridge_together(monkeypatch):
    """d9c1496 (snorlax 12-09 run 22): grab_can_scene_offset_m (in, left, up of the front) moves
    the can and the fridge's model together, so the wall checks see the can where the gripper
    goes; only for a can, and nothing when it is zero or unset."""
    off = [0.01, -0.023, -0.021]
    cfg = {**CFG, "grab_can_scene_offset_m": off}
    d = sg.scene_offset(CAN, FRONT, cfg)
    assert d == pytest.approx(off[0] * N + off[1] * A + off[2] * UP)
    assert sg.scene_offset(FOOD, FRONT, cfg) is None
    assert sg.scene_offset(CAN, FRONT, {**CFG, "grab_can_scene_offset_m": [0.0, 0.0, 0.0]}) is None
    assert sg.scene_offset(CAN, FRONT, {k: v for k, v in CFG.items()
                                        if k != "grab_can_scene_offset_m"}) is None  # fmt: skip
    seen = []

    def can_reach(item, front, cfg_, above=None):
        seen.append((np.asarray(item.center), np.asarray(front["origin"])))
        return False, "stop here"

    monkeypatch.setattr(sg, "can_reach", can_reach)
    with pytest.raises(sg.GrabRefused):
        sg.grab_selected(CAN, front=FRONT, cfg=cfg, arm=None, ctx=Ctx(), log=lambda s: None,
                         execute=False)  # fmt: skip
    ((c, o),) = seen
    assert c == pytest.approx(np.asarray(CAN.center) + d)
    assert o == pytest.approx(FRONT["origin"] + d)  # the fridge with it: the can-to-wall unchanged


def test_the_cans_side_wall_check_is_on_the_can_as_measured():
    """0e368b2 (snorlax 12-09 run 20): grab_can_lateral_m corrects the camera's error, which the
    wall measured by the same camera shares; the 2.3 cm offset alone took a can 12.5 cm from the
    right wall to 10.2, refused. The wall check ignores it."""
    inside = FRONT["width"] / 2 - CFG["obstacle_wall_m"]
    need = sg.CAN_OPEN_REACH_M + sg.PRE_CLEAR_M
    can = item("can", lateral=-(inside - need) + 0.005)  # 5 mm inside the limit
    right = {**CFG, "grab_can_lateral_m": -0.023}  # the grasp 2.3 cm right of the can's centre
    assert sg.wall_room(can, FRONT, right) == ""
    moved = item("can", lateral=-(inside - need) + 0.005 - 0.023)  # the can itself there: refused
    assert "right wall" in sg.wall_room(moved, FRONT, right)


def test_model_shelves_false_leaves_the_shelves_out_and_the_grab_gets_no_row_above(monkeypatch):
    """ddefda7 (Alex, snorlax 12-09): no shelves in the collision model; the measured rows refused
    grasps in free space."""
    from fridge_peering_mode import obstacles

    on = sg.shelf_boxes(CAN, FRONT, {**CFG, "model_shelves": True}, above=0.2)
    assert [b["name"].removeprefix(obstacles.PREFIX) for b in on] == ["shelf_under", "shelf_over"]
    assert sg.shelf_boxes(CAN, FRONT, {**CFG, "model_shelves": False}, above=0.2) == []
    aboves = []

    def grab_selected(it, **kw):
        aboves.append(kw["above"])
        return {"route": sg.route_of(it), "executed": False}

    monkeypatch.setattr(sg, "grab_selected", grab_selected)
    monkeypatch.setattr(sg, "shelf_above", lambda *a: CAN.bottom + 0.3)  # a row 30 cm up
    fake_libs(types.SimpleNamespace(q=np.zeros(7), events=[]))
    for model in (True, False):
        v = tl.views(tl.FakeArm(), **{**CFG, "row_gap_m": 0.08, "model_shelves": model})
        v._grasp(CAN)
    assert aboves == [pytest.approx(CAN.bottom + 0.3), None]


def test_model_door_false_leaves_the_door_out_of_the_fridges_model():
    """e04cd07 (Alex 12-09): the door ignored until collisions with it are seen to matter."""
    from fridge_peering_mode import obstacles

    def names(cfg):
        return [b["name"] for b in obstacles.fridge_boxes(FRONT, {**CFG, **cfg})]

    with_door = names({"model_door": True})
    assert any(n.endswith("door") for n in with_door)
    assert names({"model_door": False}) == [n for n in with_door if not n.endswith("door")]


def test_pre_scene_gives_curobo_its_lowered_shelf_and_the_push_the_true_one():
    scene = sg.pre_scene(CAN, FRONT, CFG, 0.2)
    goal = {b["name"]: b for b in scene["goal_boxes"]}
    path = {b["name"]: b for b in scene["path_boxes"]}
    lowered = goal["fridge_peering_shelf_under"]["position"][2]
    assert path["fridge_peering_shelf_under"]["position"][2] - lowered == pytest.approx(0.02)
    assert "fridge_peering_door" in goal and "fridge_peering_shelf_over" in path
    assert scene["clear_m"] == sg.PRE_CLEAR_M and scene["keep"] == sg.PRE_KEEP


class PlanArm:
    def __init__(self, ok):
        self.ok, self.goals = list(ok), []

    def plan_to_joints(self, q, start):
        self.goals.append(q)
        return types.SimpleNamespace(success=self.ok.pop(0), message="GRAPH_FAIL")


def _cand(v, change=0.5):
    return ([v] * 7, change, {"j6": [20, 30]}, (0.04, "x vs y"))


def test_pick_pre_takes_the_first_candidate_curobo_plans_to():
    targets = [(np.zeros(3), None)] * 3
    arm, lines = PlanArm([False, True]), []
    found = ["no pre-grasp of 4 clear", [_cand(0.1), _cand(0.2)], [_cand(0.3)]]
    got = sg.pick_pre(arm, found, targets, np.zeros(7), lines.append)
    assert got[0] == "no pre-grasp of 4 clear" and got[1][0] == [0.2] * 7 and got[2] == "not needed"
    assert arm.goals == [[0.1] * 7, [0.2] * 7] and "cuRobo plans to it" in lines[0]


def test_pick_pre_refuses_when_curobo_takes_none_within_its_plans():
    targets = [(np.zeros(3), None)] * 2
    arm = PlanArm([False] * 5)
    found = [[_cand(0.1), _cand(0.2)], [_cand(0.3), _cand(0.4)]]
    with pytest.raises(sg.GrabRefused, match="no usable pre-grasp: cuRobo: GRAPH_FAIL"):
        sg.pick_pre(arm, found, targets, np.zeros(7), print)
    assert len(arm.goals) == sg.PRE_PLANS


def test_spheres_and_box_distance_on_a_two_link_arm():
    from fridge_peering_mode import pre_grasp as pg

    urdf = """<robot name="t">
      <link name="arm_mount"/><link name="a"/><link name="arm_tool_frame"/>
      <joint name="arm_joint_1" type="continuous"><parent link="arm_mount"/><child link="a"/>
        <origin xyz="0 0 0.1"/><axis xyz="0 0 1"/></joint>
      <joint name="tool" type="fixed"><parent link="a"/><child link="arm_tool_frame"/>
        <origin xyz="0.5 0 0"/></joint></robot>"""
    sp = pg.Spheres(urdf, {"arm_tool_frame": ((0.0, 0.0, 0.0, 0.05),)}, buffer=0.0)
    q = np.zeros(7)
    q[0] = np.pi / 2
    assert sp.centres(q)[0] == pytest.approx([0.0, 0.5, 0.1])
    box = {"name": "wall", "position": [0.0, 0.7, 0.1], "rpy_deg": [0, 0, 0], "dims": [1, 0.2, 1]}
    assert pg.clearance(sp, q, [box]) == (pytest.approx(0.05), "arm_tool_frame vs wall")
    assert pg.box_distance(box, [[0.0, 0.7, 0.1]])[0] == pytest.approx(-0.1)  # inside: negative


def test_the_last_look_takes_a_synonym_of_the_class():
    """Chair 12-08: the last look of cup_2 "saw can, food container", no cup. A mug or a coffee
    cup is the cup; a can is not."""
    cup = item("cup")
    mug = replace(item("cup"), cls="mug", item_id="x")
    got, why = sg.match_refined(cup, [mug], 0.05)
    assert got is not None and got.cls == "cup" and got.item_id == cup.item_id, why
    got, why = sg.match_refined(cup, [replace(item("can"), item_id="y")], 0.05)
    assert got is None and "no cup seen" in why
    assert sg.same_class("soda can", "can") and not sg.same_class("can", "cup")


def test_every_last_look_is_saved_with_its_detections_and_the_expected_box(tmp_path):
    import json

    from fridge_peering_mode import arm_views, pan

    img = types.SimpleNamespace(
        encoding="rgb8", height=48, width=64, step=64 * 3, data=bytes(48 * 64 * 3)
    )
    still = pan.Still(img, np.eye(4), np.eye(3), 64, 48)
    seen = [replace(item("can"), item_id="x", box=(2.0, 3.0, 20.0, 30.0))]
    log = tl.Log() if hasattr(tl, "Log") else types.SimpleNamespace(info=print, warning=print)
    arm_views.save_refine(
        str(tmp_path), item("cup"), seen, None, "no cup seen", still, (70.0, 5.0, 90.0, 20.0), log
    )
    saved = sorted(p.suffix for p in tmp_path.iterdir())
    assert saved == [".json", ".png"]
    rec = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert rec["why"] == "no cup seen" and rec["detections"][0]["cls"] == "can"
    assert rec["expected_box_px"] == [70.0, 5.0, 90.0, 20.0]
    assert not arm_views._on_image((70.0, 5.0, 90.0, 20.0), still)  # off the 64-px-wide frame


def test_the_back_wall_moves_behind_the_can_up_to_8_cm_and_never_for_the_gripper():
    """The wall in use (the model's or the measured one) can't be in front of the can: it moves
    back behind the can's back + 1 cm; more than 8 cm behind the model's, refused. It never moves
    for the gripper: a can whose push would bring the open gripper nearer the wall than
    PATH_CLEAR_M + CAN_WALL_SLACK_M has its grasp pulled back instead."""
    inner = CFG["obstacle_body_depth_m"] - CFG["obstacle_wall_m"]
    clear = item("can", depth=inner - 0.066 - 0.07)  # 7 cm off the wall: as it is
    assert sg.back_wall_fit(clear, FRONT, CFG) == (CFG, "")
    sin = math.sin(math.radians(sg.CAN_TILT_DEG))
    end = 0.033 + 0.015 * sin  # the push's end past the face (the tool 1.5 cm past the axis)
    near_wall = item("can", depth=inner - 0.066 - 0.02)
    cfg, note = sg.back_wall_fit(near_wall, FRONT, CFG, ahead=0.030)
    assert cfg["obstacle_body_depth_m"] == CFG["obstacle_body_depth_m"]  # the wall stays
    reach = inner - 0.086 + end + 0.030
    keep = sg.PATH_CLEAR_M + sg.CAN_WALL_SLACK_M
    pulled = (reach - (inner - keep)) / sin
    assert cfg["grab_can_depth_m"] == pytest.approx(0.015 - pulled)
    assert "the grasp pulled" in note and "15 mm off it" in note
    from fridge_peering_mode.items import to_front

    tip = float(to_front(FRONT, sg.can_point(near_wall, FRONT, cfg))[0]) + 0.030
    assert inner - tip == pytest.approx(keep)
    # more than CAN_DEPTH_MIN_M would take: refused, nothing moved
    with pytest.raises(sg.GrabRefused, match="too near the back wall for the open gripper"):
        sg.back_wall_fit(item("can", depth=inner - 0.066 - 0.005), FRONT, CFG, ahead=0.051)
    with pytest.raises(sg.GrabRefused, match="into the back wall"):
        sg.back_wall_fit(item("can", depth=inner + 0.02), FRONT, CFG)
    # a measured wall moves too, its cap from the model's
    measured = {**CFG, "back_wall_measured_m": inner + 0.05, "back_wall_model_depth_m": 0.3683,
                "obstacle_body_depth_m": 0.3683 + 0.05}  # fmt: skip
    deep = item("can", depth=inner)  # its back 1.6 cm past the measured face
    cfg, note = sg.back_wall_fit(deep, FRONT, measured, ahead=0.030)
    assert "measured face" in note and cfg["obstacle_body_depth_m"] - 0.3683 <= 0.08
    with pytest.raises(sg.GrabRefused):
        sg.back_wall_fit(item("can", depth=inner + 0.05), FRONT, measured, ahead=0.051)
    # a container: the wall only
    box = item("food container", depth=inner - 0.07, size=(0.1, 0.15, 0.08))
    cfg, note = sg.back_wall_fit(box, FRONT, CFG, ahead=0.051)
    assert "grab_can_depth_m" not in note and cfg["grab_can_depth_m"] == 0.015


def test_the_twins_can_by_the_back_wall_is_grasped_shallower_not_the_wall_moved():
    """Twin 12-08, 185af02 (run 27): can_1's back 0.315 m in, the wall's face 0.328 (measured, as
    the model's), the open gripper 30.4 mm past the tool at the push's end: 0.327 m in, 1.2 mm off
    the real wall. 185af02 moved the wall to 0.337 (reach + PATH_CLEAR_M), and every push then
    checked at exactly 10 mm, "needs 10". Now the wall stays and the grasp is 1.4 cm shallower:
    15 mm off it."""
    front = {**FRONT, "origin": np.array([0.689, 0.0, 0.270])}
    can = item("can", depth=0.249, lateral=-0.061, bottom=0.095, size=(0.066, 0.066, 0.115),
               front=front)  # fmt: skip
    cfg0 = {**CFG, "grab_can_height_frac": 0.6, "back_wall_measured_m": 0.328}
    cfg, note = sg.back_wall_fit(can, front, cfg0, ahead=0.0304)
    assert cfg["obstacle_body_depth_m"] == cfg0["obstacle_body_depth_m"]
    assert cfg["grab_can_depth_m"] == pytest.approx(0.001, abs=0.001)
    assert "1.4 cm back" in note and "the measured wall's face 0.328 m" in note, note


def test_the_chairs_can_3_3_cm_past_the_models_wall_moves_it_back():
    """Chair 12-08, can_1's last look: its face 0.2949 m in, its back (66 mm) 0.361 m; the model's
    wall face 0.328 m: 3.3 cm in front of the can. The wall goes behind the can's back + 1 cm,
    the grasp pulled back to keep the open gripper 15 mm off it, and the note says both."""
    front = {**FRONT, "origin": np.array([0.630, 0.19, 0.27])}
    can = item("can", depth=0.2949, front=front, iid="can_1")
    cfg0 = {**CFG, "obstacle_wall_m": 0.0403}  # the model's face at 0.328
    inner = cfg0["obstacle_body_depth_m"] - cfg0["obstacle_wall_m"]
    back = 0.2949 + 0.066
    assert back - inner == pytest.approx(0.033, abs=0.001)
    cfg, note = sg.back_wall_fit(can, front, cfg0, ahead=sg.GRIPPER_AHEAD_M)
    new = cfg["obstacle_body_depth_m"] - cfg0["obstacle_wall_m"]
    assert new == pytest.approx(back + 0.01)
    assert "model's face 0.328 m in was in front of the can's back 0.361 m" in note, note
    assert "can_1" in note and "the grasp pulled" in note
    assert sg.CAN_DEPTH_MIN_M <= cfg["grab_can_depth_m"] < 0.015


class _Stream:
    """#142's stream module as far as grab_stream uses it: stream_move reads tool_state once
    before its loop (f0) and every tick, stops over STOP_FORCE_N (Abort)."""

    STOP_FORCE_N = 12.0

    class Abort(Exception):
        pass

    class FilletPath:
        def __init__(self, p0, _r, p1):
            self.p0, self.p1 = np.asarray(p0, float), np.asarray(p1, float)
            self.length = float(np.linalg.norm(self.p1 - self.p0))

    def __init__(self, forces):
        self.forces, self.calls, self.at = forces, [], 0

    def tool_state(self, arm):
        s = min(self.at, len(self.forces) - 1)
        return (
            self.p0 + (self.p1 - self.p0) * s / (len(self.forces) - 1),
            None,
            np.array([self.forces[s], 0.0, 0.0]),
        )

    def stream_move(self, arm, path, quat, speed, label, log, *a, checked=None):
        self.calls.append((label, path.p0.copy(), path.p1.copy(), checked))
        self.p0, self.p1, self.at = path.p0, path.p1, 0
        _, _, f0 = self.tool_state(arm)
        peak = 0.0
        for i in range(len(self.forces)):
            self.at = i
            _, _, f = self.tool_state(arm)
            peak = max(peak, float(np.linalg.norm(f - f0)))
            if peak > self.STOP_FORCE_N:
                raise self.Abort(f"{label}: force {peak:.1f} N")
        return {"peak_force_n": peak}


def _push(forces, checked=None):
    st, state, logs = _Stream(forces), {}, []
    arm = types.SimpleNamespace(raw_joints=lambda: np.zeros(7))
    move = sg.grab_stream(st, checked or {}, 5.0, logs.append, state)  # wraps st.stream_move
    path = _Stream.FilletPath([0, 0, 0], None, [0.08, 0, 0])
    return st, state, logs, move, arm, path


def test_the_guarded_push_takes_the_palm_on_the_can_in_its_last_3cm_as_arrived():
    """Alex 12-08: the pads 2.5 cm deeper, the palm may meet the can: over grab_palm_contact_n
    in the push's last 3 cm is arrived (the stream stops, the grab closes), and the raise
    starts where the push stopped."""
    # 9 ticks over 8 cm: 1 cm each; 6 N at 6 cm (2 cm to go)
    st, state, logs, move, arm, path = _push([0, 0, 0, 0, 0, 0, 6, 6, 6])
    got = move(arm, path, None, 0.03, "push", print)
    assert got["arrived_early"] and state["arrived_early"]
    assert state["left_m"] == pytest.approx(0.02) and state["force_n"] == pytest.approx(6.0)
    assert any("palm on the can" in m for m in logs)
    move(arm, _Stream.FilletPath([0.08, 0, 0], None, [0.08, 0, 0.015]), None, 0.02, "raise", print)
    label, p0, p1, _ = st.calls[-1]
    assert label == "raise" and p0 == pytest.approx([0.06, 0, 0])
    assert p1 == pytest.approx([0.06, 0, 0.015])


def test_the_guarded_push_fails_on_12N_before_its_last_3cm_and_runs_through_without_contact():
    st, state, logs, move, arm, path = _push([0, 0, 13, 13, 13, 13, 13, 13, 13])
    with pytest.raises(_Stream.Abort):
        move(arm, path, None, 0.03, "push", print)
    # 6 N at 3 cm in (5 to go): not arrived, the push goes on to its end
    st, state, logs, move, arm, path = _push([0, 0, 0, 6, 0, 0, 0, 0, 0])
    got = move(arm, path, None, 0.03, "push", print)
    assert "arrived_early" not in got and state["arrived_early"] is False
    assert any("reached its end" in m for m in logs)


# ------------------------------------------------------------------ the drive-in's stop, the grab
# Twin 12-08, 336f671, 25-chair-drive: the can (bottom estimated 0.364, true 0.354), the front
# 0.969 m out before the drive-in, the arm holding the line's end joints while the chair drove 39.1
# cm in. The ride check (true size, the fridge's boxes, no shelves) said "clear to 43 cm"; the twin
# measured the gripper's hull 48.6 mm from the real shelf; cuRobo refused the grab's start: "start
# collides with fridge_peering_shelf_under (15 mm)" (its spheres into the padded box).
URDF_TEXT = (Path(__file__).parent / "gen_1_5_arm.urdf").read_text()
RIDE_FRONT = {**FRONT, "origin": np.array([0.969, 0.0, 0.277])}
RIDE_CAN = item(
    "can", depth=0.25, lateral=-0.06, bottom=0.364 - 0.277, size=(0.066, 0.066, 0.115),
    front=RIDE_FRONT,
)  # fmt: skip
RIDE_HOLD = np.array([0.1644, -0.8040, 3.0090, -2.2344, -0.5465, 0.0297, 1.9710])


def test_the_grabs_start_check_is_curobos_refusal_of_the_twins_drive_in_stop():
    start = sg.start_check(RIDE_CAN, RIDE_FRONT, CFG, None, URDF_TEXT, N)
    g, why = start(RIDE_HOLD, 0.391)
    # the spheres 14 mm into the shelf padded by world_padding: cuRobo said 15. The test is
    # cuRobo's own (world_padding, no slack): what it refuses, and no more
    assert sg.CUROBO_PADDING_M == 0.02
    assert g == pytest.approx(-0.0144, abs=0.002)
    assert "arm_robotiq_85_base_link vs fridge_peering_shelf_under" in why
    assert "the grab's start needs 20: world_padding)" in why
    # 30 cm in the base link's ring is still outside the shelf's front: cuRobo starts from there
    assert start(RIDE_HOLD, 0.30)[0] > 0.02
    # the true size at 39.1 cm: 39 mm over the estimated shelf (the twin: 48.6 over the real one,
    # 1 cm lower): the two disagree by the spheres' 53 mm reach past the hull across the jaw
    from fridge_peering_mode import pre_grasp as pg

    true = pg.Spheres(URDF_TEXT, pg.TRUE_SIZE, buffer=0.0)
    moved = {**RIDE_FRONT, "origin": RIDE_FRONT["origin"] - 0.391 * N}
    shelf = sg.shelf_boxes(replace(RIDE_CAN), moved, CFG)
    assert pg.clearance(true, RIDE_HOLD, shelf)[0] == pytest.approx(0.0395, abs=0.002)


def _ride_views(cfg=None, arm=None):
    from fridge_peering_mode import base_follow as bf

    a = object.__new__(bf.ApproachViews)
    a._own_cfg = {**CFG, **(cfg or {})}
    a._v = types.SimpleNamespace(
        _front=RIDE_FRONT,
        _cfg={},
        _arm=arm or types.SimpleNamespace(robot_description=lambda: URDF_TEXT),
    )
    a.min_clear, a._log, a.warned = 0.02, types.SimpleNamespace(), []
    a._log.warning = a.warned.append
    return a


def test_the_drive_in_stops_where_the_grabs_planner_starts():
    """The ride check with the grab's start in it: the chair stops at 32 cm, not 40 (at 33 the
    spheres are 20 mm off the shelf, on cuRobo's own threshold), and with chair_fence's 3 cm
    margin short of that, cuRobo's spheres 2.3 cm clear of the padded shelf."""
    from fridge_peering_mode import approach as ap
    from fridge_peering_mode import chair_fence as cf

    a = _ride_views()
    true_size = lambda q, b: (0.04, "the fridge, true size")  # noqa: E731 -- clear all the way
    ride = ap.ride_check(RIDE_HOLD, 0.43, a._with_grab_start(RIDE_CAN, N, None)(true_size), 0.02)
    assert ride.why.startswith("arm_robotiq_85_base_link vs fridge_peering_shelf_under")
    assert "cuRobo's spheres" in ride.why and ride.b_max == pytest.approx(0.32)
    b_stop = ride.b_max - cf.MARGIN_COLLISION_M  # base_follow._session's b_goal
    start = sg.start_check(RIDE_CAN, RIDE_FRONT, CFG, None, URDF_TEXT, N)
    assert start(RIDE_HOLD, b_stop)[0] == pytest.approx(0.023, abs=0.002)
    # where the grab's start passes, the true-size figure stands
    assert a._with_grab_start(RIDE_CAN, N, None)(true_size)(RIDE_HOLD, 0.0) == (
        0.04,
        true_size(0, 0)[1],
    )


def test_the_ride_check_is_true_size_alone_without_a_grab_or_a_robot_model():
    true_size = lambda q, b: (0.04, "the fridge")  # noqa: E731
    view = _ride_views({"grab_mode": "view"})._with_grab_start(RIDE_CAN, N, None)
    assert view(true_size) is true_size
    mug = _ride_views()._with_grab_start(item("mug"), N, None)
    assert mug(true_size) is true_size

    def no_model():
        raise RuntimeError("no robot_description")

    a = _ride_views(arm=types.SimpleNamespace(robot_description=no_model))
    assert a._with_grab_start(RIDE_CAN, N, None)(true_size) is true_size
    assert a.warned and "true size only" in a.warned[0]


def test_the_grab_pushes_the_boxes_its_start_check_models():
    world = World()
    grab(CAN, world=world)
    ((_, names),) = world.pushed
    assert names == [b["name"] for b in sg.curobo_boxes(CAN, at(CAN), CFG)]
