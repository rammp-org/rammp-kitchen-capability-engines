"""strategies/container.py offline: the food container's grasp strategy with a fake brim detector,
a fake arm and stand-ins for grab_container's grasp, scene and stream modules (the real ones need
ROS: the arm test image). The brim point nearest the gripper and its float-demo offset, the call
into grab_container's hybrid grab with the detection handed in, the miss check, refusals before the
arm moved and failures after, the look's pose under a low shelf, and the client for the proposed
detect_brim action on grab_container's node."""

import json
import math
import types

import numpy as np
import pytest
from fridge_peering_mode import shelf_grab as sg
from fridge_peering_mode import strategies as strats
from fridge_peering_mode.strategies import container as ct
from test_shelf_grab import CFG, FRONT, item

CFG_C = {**CFG, **ct.PARAMS}
FOOD = item("food container", depth=0.05, lateral=0.02, bottom=-0.05, size=(0.17, 0.17, 0.09))
N = np.array([1.0, 0.0, 0.0])  # FRONT's normal: into the fridge along the arm's x
TILT = math.radians(80.0)


def grasp_orientation(yaw_deg):
    """grab_container's side pinch, enough of it: tool z the approach (80 deg from vertical along
    yaw), y as vertical as the approach allows."""
    y = math.radians(yaw_deg)
    a = np.array([math.sin(TILT) * math.cos(y), math.sin(TILT) * math.sin(y), -math.cos(TILT)])
    s = np.array([0.0, 0.0, 1.0]) - a[2] * a
    s /= np.linalg.norm(s)
    return np.column_stack([np.cross(s, a), s, a])


class Arm:
    def __init__(self, closes_to=0.93):
        self.q = np.zeros(7)
        self.grip, self.closes_to = 0.0, closes_to
        self.gripped = []
        self.tool = np.array([0.55, 0.07, 0.10])  # at the look: in front of the container

    def raw_joints(self):
        return self.q.copy()

    def get_state(self):
        return {"ee_pos": [*self.tool, 0.0, 0.0, 0.0, 1.0]}

    def gripper_state(self):
        return types.SimpleNamespace(position=self.grip)

    def gripper(self, position, **kw):
        self.gripped.append(position)
        self.grip = position
        return True

    def robot_description(self):
        return "<robot/>"


class Ctx:
    def __init__(self):
        self.progressed, self.checks = [], 0

    def checkpoint(self):
        self.checks += 1

    def progress(self, phase, pct, message="", *a, **k):
        self.progressed.append((phase, message))


def libs(arm, fail=None):
    """grab_container's grasp, scene and stream stand-ins. grab() runs as the real one does for the
    hybrid route: its camera read (locate_edge), grasp_targets, then (executing) the arm moves, the
    gripper closes and held() is called before the raise. fail: "plan" (before moving) or "push"
    (after)."""
    g = types.ModuleType("grasp")
    g.Abort = type("Abort", (Exception,), {})
    g.GRIP_OPEN, g.GRIP_SETTLE_S, g.GRIP_FORCE, g.GRIP_SPEED = 0.35, 2.0, 0.5, 1.0
    g.GRASP_OFFSET_BASE = np.array([-0.008, 0.0, -0.021])
    g.HYBRID_RAISE_M, g.HYBRID_STANDOFFS_M = 0.15, (0.08, 0.06, 0.04)
    g.PRE_SEEDS, g.PRE_MAX_CHANGE_DEG, g.PRE_J2_MAX_DEG = 64, 100.0, -40.0
    g.PRE_LIMIT_DEG = np.array([np.inf, 122.4, np.inf, 141.4, np.inf, 113.8, np.inf])
    g.grasp_orientation = grasp_orientation
    g.calls = []

    def locate_edge(*a, **k):  # the real one reads the wrist camera: never here
        raise AssertionError("grab_container's own camera read ran")

    def nearest_pre(*a, **k):
        raise AssertionError("the unsolved nearest_pre ran")

    def grasp_targets(p, yaw_deg):
        R = grasp_orientation(yaw_deg)
        p = np.asarray(p, float) + g.GRASP_OFFSET_BASE
        return p - 0.10 * R[:, 2], p, p + np.array([0.0, 0.0, 0.06]), R

    def grab(arm_, camera, model, execute, log, progress, view, route="streamed", yaw_deg=0.0,
             container=None, checkpoint=lambda: None, held=lambda: None, **kw):  # fmt: skip
        edge, source, _, ring = g.locate_edge(camera, model, yaw_deg, container, view, "ring", log,
                                              None, 4, checkpoint)  # fmt: skip
        _, p_grasp, _, _ = g.grasp_targets(edge, yaw_deg)
        g.calls.append(dict(execute=execute, route=route, yaw=yaw_deg, view=np.asarray(view),
                            edge=np.asarray(edge), source=source, ring=ring,
                            raise_m=g.HYBRID_RAISE_M, j2=g.PRE_J2_MAX_DEG,
                            nearest_pre=g.nearest_pre, stream_move=st.stream_move))  # fmt: skip
        progress("grasp", 10.0, "opening")
        if fail == "plan":
            raise g.Abort("approach: cuRobo found no path to the pre-grasp -- arm not commanded")
        if not execute:
            return {"executed": False, "route": route, "grasp_point": p_grasp.tolist()}
        arm_.q[1] += 0.3
        if fail == "push":
            raise g.Abort("push: 12 N -- HOLDING HERE")
        arm_.grip = arm_.closes_to
        progress("grasp", 70.0, "closing")
        held()
        return {"executed": True, "route": route, "grasp_point": p_grasp.tolist(), "raised": True}

    g.locate_edge, g.nearest_pre, g.grasp_targets, g.grab = (
        locate_edge, nearest_pre, grasp_targets, grab
    )  # fmt: skip

    sc = types.ModuleType("scene")
    sc.VIEW_BACK_M, sc.VIEW_UP_M = 0.15, 0.25
    sc.seen = []

    def view_pose(c, R_grasp, tool_T_cam):
        a = R_grasp[:, 2]
        back = np.array([a[0], a[1], 0.0]) / np.hypot(a[0], a[1])
        p_cam = np.asarray(c) - sc.VIEW_BACK_M * back + np.array([0.0, 0.0, sc.VIEW_UP_M])
        sc.seen.append((np.asarray(c), sc.VIEW_BACK_M, sc.VIEW_UP_M, tool_T_cam))
        return p_cam - tool_T_cam[1], np.array([0.0, 0.0, 0.0, 1.0])

    sc.view_pose = view_pose
    st = types.ModuleType("stream")
    st.stream_move = lambda *a, **k: {}
    return g, sc, st


class Detector:
    def __init__(self, brim=None, why=None):
        self.brim, self.why, self.asked, self.warmed = brim, why, [], 0

    def warm(self):
        self.warmed += 1

    def detect(self, yaw_deg, checkpoint, log):
        self.asked.append(yaw_deg)
        checkpoint()
        if self.why:
            raise ct.BrimNotFound(self.why)
        return self.brim


def ring_at(dx=0.0, dy=0.0, dz=0.0, centre=True):
    """The brim grab_container would fit on FOOD: centred where the scan put it, moved by
    (dx, dy, dz)."""
    c = ct.brim_centre_scan(FOOD, FRONT, CFG_C) + np.array([dx, dy, dz])
    return ct.Brim(
        edge=c - ct.BRIM_RADIUS_M * N,
        radius=ct.BRIM_RADIUS_M,
        centre=c if centre else None,
        evidence={"spread_m": 0.002, "conf": 0.95},
    )


def run(brim=None, why=None, fail=None, closes_to=0.93, cfg=None, execute=True, presolve=None,
        tool=None, above=None):  # fmt: skip
    arm = Arm(closes_to)
    if tool is not None:
        arm.tool = np.asarray(tool, float)
    g, sc, st = libs(arm, fail)
    det = Detector(ring_at() if brim is None and why is None else brim, why)
    s = ct.ContainerStrategy(det, libs=(g, sc, st), presolve=presolve, execute=execute)
    ctx = Ctx()
    lines = []
    out = s.grasp(FOOD, FRONT, {**CFG_C, **(cfg or {})}, arm, ctx, lines.append,
                  strats.GrabEnv(above=above))  # fmt: skip
    return out, arm, g, det, ctx, lines


# ------------------------------------------------------------------ the grasp point


def test_straight_in_front_the_brim_point_is_the_rings_near_edge_on_the_fridges_normal():
    c = ct.brim_centre_scan(FOOD, FRONT, CFG_C)
    out, arm, g, det, ctx, _ = run(tool=[0.55, c[1], 0.10])
    call = g.calls[0]
    assert call["route"] == "hybrid" and call["execute"] is True
    assert call["yaw"] == pytest.approx(0.0)
    np.testing.assert_allclose(call["edge"], c - ct.BRIM_RADIUS_M * N, atol=1e-9)
    assert call["source"] == "grab_container_node" and call["ring"]["conf"] == 0.95
    assert out["route"] == sg.TAKE_OUT and out["motion_route"] == "hybrid"
    assert out["item_id"] == FOOD.item_id and ctx.progressed[0][0] == "detect"


def test_a_gripper_off_to_one_side_takes_the_brim_point_nearest_it():
    c = ct.brim_centre_scan(FOOD, FRONT, CFG_C)
    tool = c + np.array([-0.40, 0.08, 0.10])  # 8 cm left of the centre, 40 cm out
    out, _, g, *_ = run(tool=tool)
    yaw = math.degrees(math.atan2(-0.08, 0.40))
    assert g.calls[0]["yaw"] == pytest.approx(yaw)
    edge = g.calls[0]["edge"]
    np.testing.assert_allclose(np.hypot(*(edge - c)[:2]), ct.BRIM_RADIUS_M, atol=1e-9)
    # no point of the ring is nearer the gripper (level)
    ring = [
        c + ct.BRIM_RADIUS_M * np.array([math.cos(t), math.sin(t), 0])
        for t in np.linspace(0, 6.28, 360)
    ]
    nearest = min(np.hypot(*(p - tool)[:2]) for p in ring)
    assert np.hypot(*(edge - tool)[:2]) <= nearest + 1e-6
    assert out["approach_yaw_deg"] == pytest.approx(yaw)


def test_the_approach_turns_at_most_20_deg_off_the_fridges_normal():
    c = ct.brim_centre_scan(FOOD, FRONT, CFG_C)
    yaw, skew = ct.approach_yaw(c, c + np.array([-0.2, 0.2, 0.0]), FRONT)
    assert skew == pytest.approx(-45.0) and yaw == pytest.approx(-ct.SKEW_MAX_DEG)


def test_the_float_demo_offset_is_in_left_up_of_the_front_on_a_turned_front():
    turned = {**FRONT, "normal": np.array([0.0, 1.0, 0.0]),
              "R": np.column_stack([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])}  # fmt: skip
    d = ct.brim_offset(turned, {"grab_container_brim_offset_m": [0.01, 0.02, -0.03]})
    np.testing.assert_allclose(d, [-0.02, 0.01, -0.03], atol=1e-12)  # left of +y is -x


def test_the_offset_moves_the_point_grab_container_is_given():
    off = [0.01, -0.02, 0.005]
    out, _, g, *_ = run(cfg={"grab_container_brim_offset_m": off})
    np.testing.assert_allclose(out["brim_offset"], off, atol=1e-12)  # FRONT: in x, left y, up z
    np.testing.assert_allclose(g.calls[0]["edge"] - out["brim"]["edge"], off, atol=1e-12)


def test_no_centre_reported_takes_the_edge_grab_container_found_for_the_yaw_asked():
    brim = ring_at(0.01, 0.0, 0.0, centre=False)
    out, _, g, det, *_ = run(brim=brim)
    assert det.asked == [pytest.approx(g.calls[0]["yaw"])]
    np.testing.assert_allclose(g.calls[0]["edge"], brim.edge, atol=1e-12)


# ------------------------------------------------------------------ grab_container's grab


def test_grab_container_gets_our_raise_and_j2_cap_and_its_constants_come_back():
    out, _, g, *_ = run(above=0.10)  # the shelf over it 10 cm above the front's centre
    room = sg.headroom(FOOD, FRONT, CFG_C, 0.10) - CFG_C["grab_headroom_margin_m"]
    assert g.calls[0]["raise_m"] == pytest.approx(min(CFG_C["grab_container_lift_m"], room))
    assert g.calls[0]["j2"] == CFG_C["grab_pre_j2_max_deg"]
    assert g.HYBRID_RAISE_M == 0.15 and g.PRE_J2_MAX_DEG == -40.0
    with pytest.raises(AssertionError, match="own camera read"):
        g.locate_edge()  # put back
    assert out["raise_m"] == pytest.approx(g.calls[0]["raise_m"])


def test_a_dry_run_plans_only_and_solves_nothing():
    calls = []
    out, arm, g, *_ = run(execute=False, presolve=lambda *a: calls.append(a))
    assert g.calls[0]["execute"] is False and not out["executed"] and calls == []
    assert not arm.q.any()


def test_held_on_the_brim_goes_on_to_the_raise():
    out, arm, *_, lines = run(closes_to=0.935)
    assert out["raised"] and arm.gripped == []
    assert any("closed on the brim at 0.935" in s for s in lines)


def test_closed_on_nothing_is_a_miss_reopened_before_the_raise():
    with pytest.raises(sg.GrabFailed, match=sg.MISSED):
        run(closes_to=0.983)  # the twin's empty close


# ------------------------------------------------------------------ refusals and failures


def test_no_brim_seen_is_refused_nothing_moved_and_grab_never_called():
    arm = Arm()
    g, sc, st = libs(arm)
    det = Detector(why="ring not seen stably (2/5 good frames)")
    s = ct.ContainerStrategy(det, libs=(g, sc, st), presolve=None)
    with pytest.raises(sg.GrabRefused, match="ring not seen stably.*Grab again"):
        s.grasp(FOOD, FRONT, CFG_C, arm, Ctx(), lambda s: None)
    assert g.calls == [] and not arm.q.any()


def test_a_brim_far_from_the_chosen_container_is_refused():
    with pytest.raises(sg.GrabRefused, match="12 cm from the food container chosen"):
        run(brim=ring_at(0.0, 0.12))


@pytest.mark.parametrize("fail, err", [("plan", sg.GrabRefused), ("push", sg.GrabFailed)])
def test_their_abort_is_refused_before_the_arm_moved_and_failed_after(fail, err):
    arm = Arm()
    g, sc, st = libs(arm, fail)
    s = ct.ContainerStrategy(Detector(ring_at()), libs=(g, sc, st), presolve=None)
    with pytest.raises(err):
        s.grasp(FOOD, FRONT, CFG_C, arm, Ctx(), lambda s: None)
    assert g.HYBRID_RAISE_M == 0.15 and g.PRE_J2_MAX_DEG == -40.0


def test_a_cancel_propagates_and_puts_the_constants_back():
    class Cancelled(Exception):
        pass

    arm = Arm()
    g, sc, st = libs(arm)

    def stop():
        raise Cancelled()

    def grab(*a, **k):
        assert g.HYBRID_RAISE_M != 0.15
        stop()

    g.grab = grab
    s = ct.ContainerStrategy(Detector(ring_at()), libs=(g, sc, st), presolve=None)
    with pytest.raises(Cancelled):
        s.grasp(FOOD, FRONT, CFG_C, arm, Ctx(), lambda s: None)
    assert g.HYBRID_RAISE_M == 0.15


# ------------------------------------------------------------------ the can's checks, reused


def _found(raise_m=0.02, min_j6=25.0):
    w = {"j6": [-60.0, -min_j6], "min_abs_j6": min_j6, "swing_j5_j7": [2.0, 3.0],
         "manip_min": 0.05, "min_abs_j4": 40.0, "raise_m": raise_m,
         "push": [[0.0, 1.0], [[0.1] * 7, [0.2] * 7], [[0.0] * 7] * 2],
         "raise": [[0.0, 1.0], [[0.2] * 7, [0.3] * 7], [[0.0] * 7] * 2]}  # fmt: skip
    return w


def test_the_pre_grasp_is_presolved_from_the_detected_point_and_answers_grab_containers_search():
    got = {}

    def presolve(urdf, targets, q_now, consts, checkpoint, timeout_s, p_grasp, raise_m, min_elbow,
                 scene):  # fmt: skip
        got.update(targets=targets, consts=consts, p_grasp=p_grasp, raise_m=raise_m, scene=scene,
                   timeout=timeout_s)  # fmt: skip
        return [([0.5] * 7, 0.2, _found()), "not needed", "not needed"], 0.4

    out, _, g, *_ = run(presolve=presolve)
    call = g.calls[0]
    _, p_grasp, _, R = g.grasp_targets(call["edge"], call["yaw"])
    np.testing.assert_allclose(got["p_grasp"], p_grasp)
    for (pre, _), s in zip(got["targets"], g.HYBRID_STANDOFFS_M, strict=True):
        np.testing.assert_allclose(pre, p_grasp - s * R[:, 2])
    assert got["consts"]["PRE_J2_MAX_DEG"] == CFG_C["grab_pre_j2_max_deg"]
    assert got["timeout"] == CFG_C["grab_ik_timeout_s"]
    assert {"goal_boxes", "path_boxes"} <= set(got["scene"])
    # grab_container's own nearest_pre was answered from the solve, and put back after
    assert call["nearest_pre"] is not g.nearest_pre
    assert call["nearest_pre"](None, got["targets"][0][0], None, np.zeros(7)) == ([0.5] * 7, 0.2)


def test_the_raise_is_cut_to_what_the_elbow_allows():
    def presolve(*a):
        return [([0.5] * 7, 0.2, _found(raise_m=0.012)), "not needed", "not needed"], 0.1

    out, _, g, *_ = run(presolve=presolve)
    assert g.calls[0]["raise_m"] == pytest.approx(0.012) and g.HYBRID_RAISE_M == 0.15


def test_a_wrist_singularity_on_the_push_follows_the_checked_joints():
    def presolve(*a):
        return [([0.5] * 7, 0.2, _found(min_j6=3.0)), "not needed", "not needed"], 0.1

    out, _, g, *_ = run(presolve=presolve)
    assert g.calls[0]["stream_move"].__name__ == "stream_move"  # joint_push's
    assert g.calls[0]["stream_move"] is not libs(Arm())[2].stream_move


# ------------------------------------------------------------------ the look


def test_the_look_is_grab_containers_view_at_our_distance_and_height():
    arm = Arm()
    g, sc, st = libs(arm)
    T_cam_G = np.eye(4)
    T_cam_G[:3, 3] = [0.0, 0.06, -0.10]  # the tool 10 cm behind the camera, 6 cm below
    s = ct.ContainerStrategy(Detector(), libs=(g, sc, st), presolve=None)
    T = s.pre_look(FOOD, FRONT, CFG_C, strats.GrabEnv(T_cam_tool=T_cam_G))
    c, back, up, (R, t) = sc.seen[0]
    np.testing.assert_allclose(c, ct.brim_centre_scan(FOOD, FRONT, CFG_C))
    assert (back, up) == (0.30, 0.15) and (sc.VIEW_BACK_M, sc.VIEW_UP_M) == (0.15, 0.25)
    np.testing.assert_allclose(t, [0.0, -0.06, 0.10])
    assert T.shape == (4, 4)
    np.testing.assert_allclose(T[:3, 3], c - 0.30 * N + [0, 0, 0.15] - t)


def test_under_a_low_shelf_the_look_comes_down_so_the_shelf_does_not_hide_the_brim():
    cfg = CFG_C
    hb = FOOD.bottom + cfg["grab_brim_height_m"]
    top = FOOD.bottom + FOOD.size[2]
    for above, want in ((None, 0.15), (top + 0.05 + cfg["grab_shelf_thickness_m"], None)):
        up, note = ct.look_up(FOOD, FRONT, cfg, above)
        if want is not None:
            assert up == want and note == ""
            continue
        # the sight line to the far edge, where it enters the fridge (the front: the camera is out)
        zc = FOOD.depth + FOOD.size[0] / 2
        zf, zcam = zc + ct.BRIM_RADIUS_M, zc - cfg["grab_container_look_back_m"]
        h0 = hb + up * zf / (zf - zcam)
        limit = above - cfg["grab_shelf_thickness_m"] - ct.LOOK_MARGIN_M
        assert up < 0.15 and h0 == pytest.approx(limit) and "the shelf over it" in note


def test_a_shelf_right_over_the_brim_keeps_the_floor_and_says_so():
    above = FOOD.bottom + FOOD.size[2] + CFG_C["grab_shelf_thickness_m"]  # on its lid
    up, note = ct.look_up(FOOD, FRONT, CFG_C, above)
    assert up == ct.LOOK_UP_MIN_M and "may hide the brim's far side" in note


def test_pre_look_without_the_camera_transform_says_so():
    with pytest.raises(ValueError, match="T_cam_tool"):
        ct.ContainerStrategy(Detector(), libs=libs(Arm()), presolve=None).pre_look(
            FOOD, FRONT, CFG_C
        )


def test_it_is_the_registrys_strategy_for_the_container():
    s = strats.strategy_for(FOOD, execute=False, world=None, log=print)
    assert isinstance(s, ct.ContainerStrategy) and isinstance(s, strats.GraspStrategy)
    assert s.route == sg.TAKE_OUT and s.execute is False


class TakeOut:
    """shelf_grab.grab_selected's stand-in: the take-out's calls recorded."""

    def __init__(self):
        self.calls = []

    def __call__(self, item, **kw):
        self.calls.append((item.item_id, kw))
        return {"executed": True, "lifted": True, "route": sg.TAKE_OUT}


@pytest.mark.parametrize("missing", ["no detect_brim", "node not up"])
def test_without_detect_brim_the_container_falls_back_to_the_take_out_and_says_so(missing):
    """Today's grab_container: its engine rejects the detect_brim goal (an action_id it doesn't
    have), or its node isn't up. The container is grabbed by microwave_grab's take-out (the route
    before the pipeline) from where the arm is, at once, the log and the result saying which path
    ran; the next grasp goes straight to the take-out without asking again."""
    import time

    client = Client(accepted=False) if missing == "no detect_brim" else Client(up=False)
    arm = Arm()
    g, sc, st = libs(arm)
    det = ct.GrabContainerBrim(action_type=Kind, client=client)
    take = TakeOut()
    world, base_ok = object(), (lambda: None)
    s = ct.ContainerStrategy(det, libs=(g, sc, st), presolve=None, take_out=take, world=world,
                             base_ok=base_ok)  # fmt: skip
    lines = []
    t0 = time.monotonic()
    out = s.grasp(FOOD, FRONT, CFG_C, arm, Ctx(), lines.append, strats.GrabEnv())
    assert time.monotonic() - t0 < ct.SERVER_WAIT_S + 1.0 and g.calls == []
    assert out["container_path"] == "take_out" and out["lifted"]
    assert take.calls[0][0] == FOOD.item_id
    kw = take.calls[0][1]
    assert kw["world"] is world and kw["base_ok"] is base_ok and kw["arm"] is arm
    assert any("microwave_grab's take-out (fallback" in m for m in lines)
    asked = len(client.goals)
    s.grasp(FOOD, FRONT, CFG_C, arm, Ctx(), lines.append, strats.GrabEnv())
    assert len(take.calls) == 2 and len(client.goals) == asked
    assert s.last["path"] == "take_out"


def test_with_detect_brim_the_take_out_is_not_used():
    arm = Arm()
    g, sc, st = libs(arm)
    take = TakeOut()
    s = ct.ContainerStrategy(Detector(ring_at()), libs=(g, sc, st), presolve=None, take_out=take)
    out = s.grasp(FOOD, FRONT, CFG_C, arm, Ctx(), lambda m: None, strats.GrabEnv())
    assert take.calls == [] and out["container_path"] == "detect_brim"


def test_without_an_engine_the_brim_is_refused_not_crashed():
    det = ct.make().detector
    with pytest.raises(ct.NoDetector, match="no wrist camera|no engine"):
        det.detect(0.0, lambda: None, lambda m: None)


class Planned:
    """shelf_grab.TakeOutPlan's stand-in."""

    def __init__(self, q0):
        self.q0, self.closed = np.asarray(q0, dtype=float), 0

    def close(self):
        self.closed += 1


def test_without_detect_brim_warm_plans_the_take_out_from_the_move_outs_end(monkeypatch):
    """No detect_brim (the take-out from then on): warm plans it from env.q_pre with the arm's
    plans only (reviewer-9: 5 s after the move out while warm idled); the grasp hands that plan to
    the take-out, and it is closed when the take-out ends."""
    asked = []

    def ahead(item, front, cfg, arm, q0, above=None, world=None, **_):
        asked.append((item.item_id, np.asarray(q0).copy(), arm, world))
        return Planned(q0)

    monkeypatch.setattr(sg, "take_out_ahead", ahead)
    det = Detector()
    det.down = "grab_container's node is not up"
    take, world, arm = TakeOut(), object(), Arm()
    s = ct.ContainerStrategy(det, libs=libs(arm), presolve=None, take_out=take, world=world)
    planner, q_pre = object(), np.full(7, 0.1)
    s.warm(FOOD, FRONT, CFG_C, strats.GrabEnv(q_pre=q_pre, planner=planner))
    assert len(asked) == 1 and asked[0][2] is planner and asked[0][3] is world
    np.testing.assert_allclose(asked[0][1], q_pre)
    s.grasp(FOOD, FRONT, CFG_C, arm, Ctx(), lambda m: None, strats.GrabEnv())
    plan = take.calls[0][1]["planned"]
    assert isinstance(plan, Planned) and plan.closed == 1
    s.grasp(FOOD, FRONT, CFG_C, arm, Ctx(), lambda m: None, strats.GrabEnv())
    assert "planned" not in take.calls[1][1]  # used once: the next grasp plans its own


def test_a_failed_plan_ahead_leaves_the_take_out_to_plan_at_the_grasp(monkeypatch):
    def ahead(*a, **k):
        raise RuntimeError("cuRobo is busy")

    monkeypatch.setattr(sg, "take_out_ahead", ahead)
    det = Detector()
    det.down = "no detect_brim"
    take, lines = TakeOut(), []
    s = ct.ContainerStrategy(det, libs=libs(Arm()), presolve=None, take_out=take)
    s.warm(FOOD, FRONT, CFG_C, strats.GrabEnv(q_pre=np.zeros(7), planner=object()))
    s.grasp(FOOD, FRONT, CFG_C, Arm(), Ctx(), lines.append, strats.GrabEnv())
    assert "planned" not in take.calls[0][1]
    assert any("not planned ahead (RuntimeError('cuRobo is busy'))" in m for m in lines)


def test_the_take_out_uses_its_plan_ahead_only_where_it_was_planned_from(monkeypatch):
    planned_here, ran = [], []

    def plan(item, front, cfg, arm, checkpoint, progress, log, execute, above, *libs_q0):
        planned_here.append(libs_q0[-1])
        return Planned(libs_q0[-1])

    monkeypatch.setattr(sg, "_take_out_plan", plan)
    monkeypatch.setattr(sg, "_take_out_run", lambda p, *a, **k: ran.append(p) or {"lifted": True})
    arm, lines = Arm(), []
    at = sg.TakeOutPlan(sg._plan_key(FOOD), arm.q.copy(), None, {}, {}, {}, None, {}, 4.2)
    sg._take_out(FOOD, FRONT, CFG_C, arm, Ctx(), lines.append, True, None, None, None, None,
                 planned=at)  # fmt: skip
    assert ran == [at] and planned_here == []
    assert any("planned during the move out (4.2 s)" in m for m in lines)
    off = sg.TakeOutPlan(sg._plan_key(FOOD), arm.q + np.radians(2.0), None, {}, {}, {}, None, {},
                         4.2)  # fmt: skip
    sg._take_out(FOOD, FRONT, CFG_C, arm, Ctx(), lines.append, True, None, None, None, None,
                 planned=off)  # fmt: skip
    assert len(planned_here) == 1 and ran[-1] is not off
    assert any("2.0 deg from where it was planned from" in m for m in lines)


def test_warm_is_once_per_item():
    det = Detector()
    s = ct.ContainerStrategy(det, libs=libs(Arm()), presolve=None)
    for _ in range(3):
        s.warm(FOOD, FRONT, CFG_C, None)
    assert det.warmed == 1


# ------------------------------------------------------------------ the node's detect_brim action


class Future:
    def __init__(self, value, ready=True):
        self.value, self.ready = value, ready

    def done(self):
        return self.ready

    def result(self):
        return self.value


class Result:
    STATUS_SUCCESS, STATUS_FAILED = 1, 2

    def __init__(self, status, payload=None, error_code=""):
        self.status, self.error_code = status, error_code
        self.payload_json = json.dumps(payload or {})


class Kind:
    class Goal:
        def __init__(self, **kw):
            self.__dict__.update(kw)


class Client:
    def __init__(self, result=None, up=True, accepted=True, hang=False):
        self.result, self.up, self.accepted, self.hang = result, up, accepted, hang
        self.goals, self.cancelled = [], 0

    def wait_for_server(self, timeout_sec):
        return self.up

    def send_goal_async(self, goal):
        self.goals.append(goal)
        client = self

        class Handle:
            accepted = client.accepted

            def get_result_async(self):
                res = types.SimpleNamespace(result=types.SimpleNamespace(result=client.result))
                return Future(res, ready=not client.hang)

            def cancel_goal_async(self):
                client.cancelled += 1

        return Future(Handle())


PAYLOAD = {"edge": [0.9, 0.0, 0.07], "centre": [0.98, 0.0, 0.07], "radius": 0.0841,
           "spread_m": 0.003, "fit_rms_m": 0.002, "conf": 0.94, "rejected": "none",
           "frame": "arm_mount"}  # fmt: skip


def test_the_client_asks_detect_brim_for_the_yaw_and_reads_the_ring():
    client = Client(Result(Result.STATUS_SUCCESS, PAYLOAD))
    det = ct.GrabContainerBrim(frame="arm_mount", action_type=Kind, client=client)
    brim = det.detect(12.5, lambda: None, lambda s: None)
    goal = client.goals[0]
    assert goal.action_id == "detect_brim" and json.loads(goal.params_json) == {"yaw_deg": 12.5}
    np.testing.assert_allclose(brim.centre, [0.98, 0.0, 0.07])
    assert brim.radius == 0.0841 and brim.evidence["conf"] == 0.94
    np.testing.assert_allclose(brim.point_facing(0.0), [0.98 - 0.0841, 0.0, 0.07])


@pytest.mark.parametrize(
    "client, why",
    [
        (Client(up=False), "not up"),  # a NoDetector: the take-out instead
        (Client(Result(1, PAYLOAD), accepted=False), "has no detect_brim action yet"),
        (Client(Result(2, {"why": "ring not seen stably (0/5 good frames)"}, "refused")),
         "ring not seen stably"),
        (Client(Result(2, {}, "refused")), "refused"),
        (Client(Result(1, {**PAYLOAD, "frame": "base_link"})), "not 'arm_mount'"),
    ],
)  # fmt: skip
def test_the_client_says_why_there_is_no_brim(client, why):
    det = ct.GrabContainerBrim(frame="arm_mount", action_type=Kind, client=client)
    with pytest.raises(ct.BrimNotFound, match=why):
        det.detect(0.0, lambda: None, lambda s: None)


def test_a_stop_while_grab_container_looks_cancels_its_goal():
    class Cancelled(Exception):
        pass

    client = Client(Result(1, PAYLOAD), hang=True)
    calls = []

    def checkpoint():
        calls.append(1)
        if len(calls) > 3:
            raise Cancelled()

    det = ct.GrabContainerBrim(action_type=Kind, client=client)
    with pytest.raises(Cancelled):
        det.detect(0.0, checkpoint, lambda s: None)
    assert client.cancelled == 1


def test_the_client_gives_up_after_its_timeout_and_cancels():
    client = Client(Result(1, PAYLOAD), hang=True)
    det = ct.GrabContainerBrim(action_type=Kind, client=client, timeout_s=0.05)
    with pytest.raises(ct.BrimNotFound, match="took over"):
        det.detect(0.0, lambda: None, lambda s: None)
    assert client.cancelled == 1


# ------------------------------------------------------------------ parameters


def test_node_params_repeat_the_containers():
    from test_fragment import params

    node = params()
    assert {k: node[k] for k in ct.PARAMS} == ct.PARAMS


def test_problems():
    assert ct.problems(CFG_C) == []
    bad = {**CFG_C, "grab_container_brim_offset_m": [0.0, 0.1], "grab_container_look_up_m": 0.01}
    assert len(ct.problems(bad)) == 2


def test_the_servers_wait_is_in_warm_and_a_node_found_down_there_costs_the_grasp_nothing():
    waits = []

    class Counting(Client):
        def wait_for_server(self, timeout_sec):
            waits.append(timeout_sec)
            return self.up

    up = ct.GrabContainerBrim(frame="arm_mount", action_type=Kind,
                              client=Counting(Result(Result.STATUS_SUCCESS, PAYLOAD)))  # fmt: skip
    up.warm()
    up.detect(0.0, lambda: None, lambda s: None)
    assert waits == [ct.SERVER_WAIT_S]  # in warm only
    down = ct.GrabContainerBrim(action_type=Kind, client=Counting(up=False))
    down.warm()
    with pytest.raises(ct.NoDetector, match="not up"):
        down.detect(0.0, lambda: None, lambda s: None)
    assert waits == [ct.SERVER_WAIT_S] * 2  # warm's; detect did not wait again
    no_engine = ct.GrabContainerBrim()
    no_engine.warm()
    assert "no engine" in no_engine.down
