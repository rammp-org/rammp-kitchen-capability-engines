"""shelf_grab.py: Grab ready (can_reach), the item -> their target mapping, the shelves, and the
dispatch to #142's grab_can and #146's take-out (fakes of their modules here; the real ones in the
arm test image, test_shelf_grab_libs.py): a can and a cup by grasp.grab's hybrid can route, a
container by the take-out stopped after its lift, constants put back, a refusal before the arm moved
-> GrabRefused, after it -> GrabFailed; and shelf view's Grab button through the hook (arm_views
grab_mode "grasp")."""

import math
import sys
import types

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
        sg.CAN,
        sg.TAKE_OUT,
        None,
    ]
    assert sg.can_reach(item("mug"), FRONT, CFG) == (False, "no grab for a mug")


def test_can_grasp_point_is_our_centre_plus_the_chosen_depth_along_80_deg():
    p = sg.can_point(CAN, FRONT, CFG)
    q = to_front(FRONT, p) - to_front(FRONT, CAN.center)
    tilt = math.radians(sg.CAN_TILT_DEG)
    assert q == pytest.approx([0.04 * math.sin(tilt), 0.0, -0.04 * math.cos(tilt)])


def test_container_point_is_its_face_at_brim_height_over_its_shelf():
    p = sg.container_point(FOOD, FRONT, CFG)
    assert to_front(FRONT, p) == pytest.approx([FOOD.depth, FOOD.lateral, FOOD.bottom + 0.059])


def test_from_the_scan_park_a_deep_item_is_past_the_reach_and_says_how_much_closer():
    deep = item("can", depth=0.28)
    ok, why = sg.can_reach(deep, FRONT, CFG)
    d = sg.reach_distance(deep, FRONT, CFG)
    assert not ok and d == pytest.approx(0.835 + 0.28 + 0.033 + 0.039, abs=0.01)
    assert f"({d - 1.15:.2f} m closer)" in why
    closer = near(d - 1.1)
    assert sg.can_reach(item("can", depth=0.28, front=closer), closer, CFG) == (True, "")


def test_too_close_is_refused_too():
    ok, why = sg.can_reach(item("can", front=near(0.4)), near(0.4), CFG)
    assert not ok and "further" in why


def test_a_can_under_a_low_shelf_has_no_room_to_lift():
    above = (
        CAN.bottom + CAN.size[2] + 0.02 + 0.05
    )  # the shelf over it: 5 cm over its top, 2 cm thick
    ok, why = sg.can_reach(CAN, FRONT, CFG, above=above)
    assert not ok and "to lift it" in why
    assert sg.can_raise(CAN, FRONT, CFG, above + 0.1) == pytest.approx(0.12)
    assert sg.can_raise(CAN, FRONT, CFG) == pytest.approx(
        sg.CAN_RAISE_MAX_M
    )  # the ceiling far over it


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

    def gripper_state(self):
        return types.SimpleNamespace(position=0.7)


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
    pm = types.ModuleType("place_motion")
    pm.Refused = type("Refused", (Exception,), {})
    pm.CHECK_WITHIN, pm.LINE_STEP_DEG = 0.05, 1.0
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
    cw.check_local_path = lambda *a, **k: arm.events.append(("check", a[-1]))
    to = types.ModuleType("take_out")

    def step(name, exc):
        arm.events.append((name,))
        if fail and fail[0] == name:
            if fail[1]:
                arm.q[1] += 0.3
            raise exc(f"{name} refused")

    def grab(arm_, camera, model, execute, log, progress, view, **kw):
        arm.events.append(
            ("grab", execute, kw, (grasp.CAN_DEPTH_M, grasp.CAN_LATERAL_M, grasp.HYBRID_RAISE_M))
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
        step("lift", pm.Refused)
        to.execute_withdrawal(
            arm_, model, cand["pre"], cfg, ctx, log, {"out_target": np.array([0.7, 0, 0.3])}
        )
        return {"executed": True}

    def execute_withdrawal(*a, **k):
        arm.events.append(("withdrew",))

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


@pytest.mark.parametrize("cls", ["can", "cup"])
def test_a_can_or_cup_runs_grab_can_hybrid_with_our_target_and_constants_put_back(cls):
    world = World()
    out, arm, (grasp, *_) = grab(item(cls), world=world, above=0.2)
    (_, execute, kw, consts) = arm.events[0]
    assert out["route"] == sg.CAN and execute is True and out["raised"]
    assert kw["route"] == "hybrid" and kw["target"] == "can" and kw["yaw_deg"] == pytest.approx(0.0)
    assert np.allclose(kw["container"], item(cls).center)
    room = 0.2 - 0.02 - (CAN.bottom + CAN.size[2])
    assert consts == pytest.approx((0.04, 0.0, min(0.15, room - 0.03)))
    assert (grasp.CAN_DEPTH_M, grasp.CAN_LATERAL_M, grasp.HYBRID_RAISE_M) == (0.061, -0.021, 0.15)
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
    assert names == ["grasp_pose", "standoffs", "check", "plan", "lift"]  # no withdrawal, no carry
    assert arm.events[1] == ("standoffs", 0.0)  # the joystick backs it out
    _, point, reach_in, depth, up, pitch, heading = arm.events[0]
    assert to_front(FRONT, point) == pytest.approx([FOOD.depth, FOOD.lateral, FOOD.bottom + 0.059])
    assert (reach_in, depth, up, pitch) == (0.30, -0.015, 0.0, 20.0) and np.allclose(heading, N)
    assert out["lifted"] and out["withdrawal_planned_to"] == [0.7, 0, 0.3] and out["gripper"] == 0.7
    assert to.execute_withdrawal.__name__ == "execute_withdrawal"  # put back
    (checker,) = pm.checkers
    assert checker.closed and "fridge_peering_shelf_under" in checker.boxes


def test_take_out_cfg_is_the_cavity_take_out_on_the_driver_api():
    c = sg.take_out_cfg(CFG)
    assert c["straight_insertion"] and c["motion_speed_scale"] == 1.0 and c["grip_open"] == 0.5
    assert (
        c["take_lift"] == 0.02
        and c["impedance_in"] == 0.10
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
        grab(item("can", depth=0.28), front=FRONT)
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
    v = tl.views(arm, grab_mode="grasp", row_gap_m=0.08)
    io = FakeIo(buttons=[(1.0, sv.GRAB), (2.0, sv.GRAB)])
    out = sv.ShelfView(v, io, sv.Settings(redetect=False)).run()
    assert len(calls) == 2 and out["ended"] == "grab" and out["grab"]["executed"] is False
    assert any("refused, nothing moved" in m for m in v._log.lines)
    assert libs  # the real modules are never imported here


def test_node_params_repeat_shelf_grabs():
    from test_fragment import params

    node = params()
    assert {k: node[k] for k in sg.PARAMS} == sg.PARAMS
