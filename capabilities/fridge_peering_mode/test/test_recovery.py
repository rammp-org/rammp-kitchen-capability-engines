"""The grab's automatic recovery (recovery.py, grab_recovery.py) offline, on test_pipeline's rig
(gen_1_5's chain, a driver that jumps to each trajectory's end, a counting body check, a fake
strategy). Every branch: what it does, what the user is asked, how many extra arm moves, wrist
looks and chair drives it costs, and that each automatic recovery runs at most once per grab."""

import types
from dataclasses import replace

import numpy as np
import pytest
import test_lookat  # noqa: F401 -- stubs rammp_arm and capability_engine when not installed
from fridge_peering_mode import base_follow as bf
from fridge_peering_mode import failures, routes
from fridge_peering_mode import geometry as geo
from fridge_peering_mode import grab_recovery as gr
from fridge_peering_mode import pipeline as pl
from fridge_peering_mode import recovery as rc
from fridge_peering_mode import shelf_grab as sg
from fridge_peering_mode.items import to_front
from fridge_peering_mode.shelf_view import BACK_OUT, CARRY, GRAB, PICK, RETRY
from test_pipeline import LV, Strategy, prepared, rig
from test_shelf_view import CAN, FRONT, FakeIo


@pytest.fixture(autouse=True)
def fail_dir(tmp_path, monkeypatch):
    """Every refusal's bundle (failures.write) in the test's own directory."""
    d = tmp_path / "fpm_fail"
    monkeypatch.setattr(failures, "FAIL_DIR", str(d))
    return d


def at(item, d=(0.0, 0.0, 0.0), iid=None, **kw):
    """`item` moved by d (S), as a detection (its own id)."""
    c = np.asarray(item.center, dtype=float) + np.asarray(d, dtype=float)
    return replace(item, item_id=iid or item.item_id + "_seen", center=tuple(c), **kw)


def refuse_then(first_why, then=None, times=1):
    """A grasp that refuses `times` times with first_why, then grabs (or calls `then`)."""
    calls = []

    def grasp(arm, ctx):
        calls.append(1)
        if len(calls) <= times:
            raise sg.GrabRefused(first_why)
        if then is not None:
            return then(arm, ctx)
        arm.grip = 0.5
        return {"executed": True}

    grasp.calls = calls
    return grasp


class Seen(Strategy):
    """Strategy recording the item each grasp was given."""

    def __init__(self, grasp, route=sg.CAN, feasible=None):
        super().__init__(grasp=grasp)
        self.route, self.items = route, []
        if feasible is not None:
            self.feasible_at = feasible

    def grasp(self, item, front, cfg, arm, ctx, log, env):
        self.items.append(item)
        return super().grasp(item, front, cfg, arm, ctx, log, env)


def done(r, monkeypatch):
    monkeypatch.setattr(r.a.pipeline, "_back_off", lambda *a: True)


def looker(*answers):
    """look_items' stand-in: each call the next answer (a list of items), then the last again."""
    calls = []

    def look(front):
        calls.append(front)
        got = answers[min(len(calls), len(answers)) - 1]
        return (list(got), "") if got is not None else (None, "no wrist camera")

    look.calls = calls
    return look


MOVE = (-0.04, 0.06, 0.0)  # 7.2 cm nearer and left: still clear of the fridge's left wall
MISMATCH = (
    "the last look: the nearest can is 13.9 cm from where it was expected (grab_refine_tol_m 5 cm)"
)
NOT_SEEN = "the can's brim isn't seen from here (no ring): check it is in view, then Grab again"


def recovery(got_or_r):
    return got_or_r.a.pipeline.last["recovery"]


# ------------------------------------------------------------------ pure: the look's decision


def test_the_only_one_near_the_expected_spot_is_retargeted_with_its_id_and_class():
    seen = at(CAN, (0.0, 0.139, 0.0), cls="soda can")
    d = rc.decide(CAN, [seen])
    assert d.kind == rc.RETARGET and d.moved_m == pytest.approx(0.139)
    assert d.item.item_id == CAN.item_id and d.item.cls == CAN.cls
    np.testing.assert_allclose(d.item.center, seen.center)


def test_the_one_within_the_tolerance_wins_over_others_further_off():
    near, far = at(CAN, (0.0, 0.03, 0.0), "a"), at(CAN, (0.0, -0.15, 0.0), "b")
    d = rc.decide(CAN, [far, near], tol_m=0.05)
    assert d.kind == rc.RETARGET and d.item.center == near.center


def test_several_near_it_are_a_pick_and_none_is_none():
    a, b = at(CAN, (0.0, 0.10, 0.0), "a"), at(CAN, (0.0, -0.12, 0.0), "b")
    d = rc.decide(CAN, [a, b, at(CAN, (0.0, 0.5, 0.0), "far")])
    assert d.kind == rc.PICK and [c.item_id for c in d.candidates] == ["a", "b"]
    assert rc.decide(CAN, [replace(a, cls="cup")]).kind == rc.NONE
    assert rc.decide(CAN, []).why.startswith("no can within 20 cm")


def test_a_candidate_on_another_scanned_item_is_that_item_not_this_one():
    other = at(CAN, (0.0, 0.12, 0.0), "can_2")
    seen_other = at(CAN, (0.0, 0.125, 0.0), "x")
    assert rc.decide(CAN, [seen_other], others=[other]).kind == rc.NONE
    d = rc.decide(CAN, [seen_other, at(CAN, (0.0, -0.08, 0.0), "y")], others=[other])
    assert d.kind == rc.RETARGET and d.item.center == at(CAN, (0.0, -0.08, 0.0)).center


def test_the_drinking_cup_goes_to_the_cup_with_a_blue_handle():
    cup = replace(CAN, item_id="cup_1", cls="cup", handle=True)
    plain = at(cup, (0.0, 0.06, 0.0), "p", handle=False)
    blue = at(cup, (0.0, -0.11, 0.0), "q", handle=True)
    d = rc.decide(cup, [plain, blue], handle_first=True)
    assert d.kind == rc.RETARGET and d.item.center == blue.center and d.item.handle
    assert rc.decide(cup, [plain, blue]).kind == rc.PICK  # not the drinking cup: both


@pytest.mark.parametrize(
    "why, kind, failed",
    [
        (MISMATCH, rc.LOOK, False),
        ("the brim found is 12 cm from the food container chosen: another container?", rc.LOOK,
         False),
        (NOT_SEEN, rc.LOOK, False),
        ("the last look for the cup's handle: no detection", rc.LOOK, False),
        ("turn the cup about 20 deg clockwise (seen from above) so its handle points left", None,
         False),
        ("the arm can't reach in front of the cup's handle (no IK)", rc.DRIVE, False),
        ("the can is too near the back wall for the open gripper", rc.DRIVE, False),
        (f"{sg.MISSED}: the gripper closed to 0.970 on the can, reopened", rc.REGRASP, True),
        (f"{sg.MISSED}: the gripper closed to 0.970 on the can, reopened", None, False),
        ("a force of 14 N on the gripper", None, True),
    ],
)  # fmt: skip
def test_each_failure_has_its_branch(why, kind, failed):
    reason = failures.explain(why, "can", "3 grasp", held=True, moved=failed)
    assert rc.kind_of(reason, failed) == kind


def test_the_last_looks_mismatch_reads_as_a_mismatch_with_its_distance():
    r = failures.explain(MISMATCH, "cup", "3 grasp", held=True)
    assert r.check == "scan_mismatch" and r.line.startswith("the cup is 14 cm from where")


# ------------------------------------------------------------------ pure: views and the drive


def cam_at(p, look_at_pt):
    from fridge_peering_mode.poses import look_at

    T = np.eye(4)
    T[:3, :3] = look_at(p, look_at_pt, np.array([0.0, 0.0, 1.0]))
    T[:3, 3] = p
    return T


def test_visibility_counts_the_item_in_frame_and_clear_of_shelves_items_and_grazing():
    c = np.asarray(CAN.center, dtype=float)
    square = cam_at(c - [0.30, 0.0, 0.0], c)
    s, why = rc.visibility(CAN, FRONT, square)
    assert s == pytest.approx(1.0) and why == ""
    # from over the shelf over the can, looking down into it: through that shelf
    high = cam_at(c + [-0.30, 0.0, 0.25], c)
    s, why = rc.visibility(CAN, FRONT, high, above=CAN.bottom + 0.14)
    assert s < 0.5 and why == "through the shelf over it"
    # another item right in front of it
    blocker = at(CAN, (-0.10, 0.0, 0.0), "can_9")
    s, why = rc.visibility(CAN, FRONT, square, others=[blocker])
    assert s < 0.5 and why == "through can_9"
    # from far to the side: grazing
    side = cam_at(c + [-0.10, 0.40, 0.0], c)
    s, why = rc.visibility(CAN, FRONT, side)
    assert s == 0.0 and "grazing" in why
    # the camera looking away: out of the frame
    away = cam_at(c - [0.30, 0.0, 0.0], c + [0.0, 1.0, 0.0])
    assert rc.visibility(CAN, FRONT, away)[0] < 0.5


def test_the_views_rank_one_round_an_item_in_the_way_first():
    c = np.asarray(CAN.center, dtype=float)
    here = cam_at(c - [0.25, 0.0, 0.0], c)
    blocker = at(CAN, (-0.09, 0.0, 0.0), "can_9", size=(0.03, 0.03, 0.10))
    views, pre = rc.rank_views(CAN, FRONT, here, others=[blocker])
    assert pre.score < 0.5 and pre.why == "through can_9"
    assert views and views[0].name in ("left", "right", "up-left", "up-right")
    assert all(v.score >= rc.VIEW_MIN_SCORE for v in views)
    # aimed with the camera's roll kept: its x stays as level as it was (no wrist spin)
    R0, R1 = here[:3, :3], views[0].T_S_cam[:3, :3]
    assert abs(R1[2, 0] - R0[2, 0]) < 0.05


def test_the_drive_is_searched_nearest_zero_forward_then_back_and_bounded():
    asked = []

    def only(bs):
        def f(b):
            asked.append(round(b, 3))
            return any(abs(b - x) < 1e-9 for x in bs), f"no IK at {b:+.2f}"

        return f

    assert rc.drive_search(only([-0.05]), room_m=0.30)[0] == pytest.approx(-0.05)
    assert asked == [0.0, 0.05, -0.05]
    asked.clear()
    b, why, tried = rc.drive_search(only([]), room_m=0.30)
    assert b is None and len(tried) == rc.DRIVE_PROBES and why == "no IK at +0.00"
    assert asked == [0.0, 0.05, -0.05, 0.10, -0.10, 0.15]
    asked.clear()
    assert rc.drive_search(only([0.10]), room_m=0.07)[0] is None  # past the chair's room
    assert 0.10 not in asked
    assert rc.drive_search(only([0.0]), room_m=0.3)[0] == 0.0  # the model sees no drive


def test_each_recovery_is_taken_once_per_grab():
    t = rc.Tally()
    assert t.take(rc.LOOK) and not t.take(rc.LOOK) and t.take(rc.VIEW)
    assert t.to_dict()["used"] == ["look", "view"]


# ------------------------------------------------------------------ LOOK -> RETARGET


def test_a_mismatch_with_one_can_near_is_retargeted_with_no_press_and_one_look(monkeypatch):
    """Snorlax 12-09: the can 13.9 cm from where it was expected. One look finds one can near
    the spot: grasped there, no hold, no extra move."""
    io = FakeIo()
    strat = Seen(refuse_then(MISMATCH))
    r = rig(strategy=strat, io=io)
    done(r, monkeypatch)
    moved = at(CAN, MOVE)
    r.a.pipeline.looker = looker([moved])
    prepared(r)
    got = r.a.grab(CAN)
    assert got["home_after"] and len(strat.items) == 2
    np.testing.assert_allclose(strat.items[1].center, moved.center)
    assert strat.items[1].item_id == CAN.item_id
    rec = got["pipeline"]["recovery"]
    assert (rec["moves"], rec["looks"], rec["drives"]) == (0, 1, 0)
    # the move out, then the leg onto the found can's pre-look (its grasp starts at its
    # pre-grasp: the can's presolve_here, not #142's search)
    assert len(r.arm.sent) == 2
    assert np.allclose(r.arm.q, r.arm.sent[1][1][-1][1])
    assert not [sc for _, sc in io.screens if sc.phase == pl.HELD]
    shown = [sc for _, sc in io.screens if sc.phase == gr.RECOVERING]
    assert shown[0].message == "the can is 7 cm from where the scan saw it: grabbing it there"


def test_a_retarget_out_of_reach_holds_and_retry_takes_the_one_found(monkeypatch):
    """Found 10 cm left, too near the fridge's left wall for the open fingers: no grasp by
    itself; the hold says why, and Retry tries the can where it was found."""
    io = FakeIo(buttons=[(0.3, RETRY), (0.6, BACK_OUT)])
    strat = Seen(refuse_then(MISMATCH, times=9))
    r = rig(strategy=strat, io=io)
    far = at(CAN, (0.0, 0.10, 0.0))
    r.a.pipeline.looker = looker([far])
    prepared(r)
    got = r.a.grab(CAN)
    assert got == {"ended": "back"} and len(strat.items) == 2
    held = [sc for _, sc in io.screens if sc.phase == pl.HELD]
    assert held[0].message == "the can is 8.5 cm from the fridge's left wall: Retry or Back out"
    np.testing.assert_allclose(strat.items[1].center, far.center)


# ------------------------------------------------------------------ LOOK -> VIEW


def fake_view(r, dq_deg=(3.0, 0, 0, 0, 0, 0, 0), name="left"):
    """A checked view plan: J1 turned dq_deg from the route's end (the real check: test below)."""
    from fridge_peering_mode import twitch as tw

    def plan_views(item, front, env, q_pre):
        q_pre = np.asarray(q_pre, dtype=float)
        q_view = q_pre + np.radians(dq_deg)
        paths = []
        for q0, q1 in ((q_pre, q_view), (q_view, q_pre)):
            pts = tw.min_jerk(q0, q1, 1.0)
            paths.append(bf.JointPath(True, "", *(np.array([p[j] for p in pts]) for j in range(3))))
        view = rc.View(name, np.eye(4), 0.9)
        return gr._ViewPlan(item.item_id, view, paths[0], paths[1], q_view), ""

    r.a.pipeline._plan_views = plan_views


def test_not_seen_moves_to_the_checked_view_looks_once_and_grasps_from_there(monkeypatch):
    io = FakeIo()
    strat = Seen(refuse_then(NOT_SEEN))
    r = rig(strategy=strat, io=io)
    done(r, monkeypatch)
    fake_view(r)
    r.a.pipeline.looker = looker([], [at(CAN, (0.0, 0.01, 0.0))])  # none, then there
    route = prepared(r)
    got = r.a.grab(CAN)
    assert got["home_after"] and len(strat.items) == 2
    rec = got["pipeline"]["recovery"]
    assert (rec["moves"], rec["looks"]) == (1, 2) and rec["used"] == ["look", "view"]
    assert len(r.arm.sent) == 2  # the move out, the view (the grasp from there)
    q_view = route.path.q[-1] + np.radians([3.0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(r.arm.sent[1][1][-1][1], q_view, atol=1e-9)
    shown = [sc.message for _, sc in io.screens if sc.phase == gr.RECOVERING]
    assert shown == ["the can isn't seen well from here: looking from the left"]


def test_found_where_expected_while_the_strategys_look_failed_goes_to_a_view(monkeypatch):
    """The cup's handle not found, the cup itself where the scan put it: a retarget would change
    nothing, a better view of it may."""
    strat = Seen(refuse_then("the last look for the cup's handle: no detection"))
    r = rig(strategy=strat)
    done(r, monkeypatch)
    fake_view(r)
    r.a.pipeline.looker = looker([at(CAN, (0.0, 0.005, 0.0))])
    prepared(r)
    got = r.a.grab(CAN)
    assert got["home_after"] and got["pipeline"]["recovery"]["used"] == ["look", "view"]
    assert len(r.arm.sent) == 2


def test_seen_from_neither_view_goes_back_to_the_pre_look_and_holds(monkeypatch):
    io = FakeIo(buttons=[(0.5, BACK_OUT)])
    strat = Seen(refuse_then(NOT_SEEN, times=9))
    r = rig(strategy=strat, io=io)
    fake_view(r)
    r.a.pipeline.looker = looker([], [])
    route = prepared(r)
    got = r.a.grab(CAN)
    assert got == {"ended": "back"} and len(strat.items) == 1
    rec = r.a.pipeline.last["recovery"]
    assert (rec["moves"], rec["looks"]) == (2, 2)
    # the move out, the view, back from it (at the pre-look), then Back out along the route
    assert len(r.arm.sent) == 4
    np.testing.assert_allclose(r.arm.sent[2][1][-1][1], route.path.q[-1], atol=1e-9)
    held = [sc for _, sc in io.screens if sc.phase == pl.HELD]
    assert held[0].message.startswith("the camera didn't find the can")


def test_back_out_from_a_view_returns_by_the_views_way_first(monkeypatch):
    io = FakeIo(buttons=[(0.5, BACK_OUT)])
    strat = Seen(refuse_then(NOT_SEEN, times=9))
    r = rig(strategy=strat, io=io)
    fake_view(r)
    r.a.pipeline.looker = looker([], [at(CAN, (0.0, 0.03, 0.0))])
    route = prepared(r)
    got = r.a.grab(CAN)  # the grasp from the view refused again: held there, then Back out
    assert got == {"ended": "back"} and len(strat.items) == 2
    # out, the view, back from the view, back along the route
    assert len(r.arm.sent) == 4
    np.testing.assert_allclose(r.arm.sent[2][1][-1][1], route.path.q[-1], atol=1e-9)
    np.testing.assert_allclose(r.arm.q, route.path.q[0], atol=1e-6)


def placed(c):
    """The can with its centre at c (S), its bottom 6 cm under it (front heights)."""
    h = float(to_front(FRONT, c)[2])
    return replace(CAN, center=tuple(c), height=h, bottom=h - 0.06)


def test_a_view_is_checked_against_the_fridge_the_items_and_the_body_while_the_arm_moves(
    monkeypatch,
):
    """The real _plan_views on the rig: an item in front of the target, the pre-look near the
    wrist's singularity (J6 15 deg): an 8 cm view turns J5/J7 47-67 deg, refused at
    VIEW_MAX_JOINT_DEG; allowed more, the best view's way there and back is clearance- and
    body-checked and remembered (sent with no second check)."""
    r = rig()
    route = prepared(r)
    p = r.a.pipeline
    T = LV.cameras(route.path.q[-1:])[0]
    T_S = geo.invert_transform(p._frames[0]) @ T
    it = placed(T_S[:3, 3] + 0.22 * T_S[:3, 2])
    blk = replace(CAN, item_id="can_2", center=tuple(T_S[:3, 3] + 0.15 * T_S[:3, 2]),
                  size=(0.03, 0.03, 0.10))  # fmt: skip
    r.v._last_found = [it, blk]
    p._scan_front = dict(FRONT)
    env = p.env(it, FRONT)
    plan, why = p._plan_views(it, dict(FRONT), env, route.path.q[-1])
    assert plan is None and "turns a joint" in why
    monkeypatch.setattr(gr, "VIEW_MAX_JOINT_DEG", 120.0)
    calls = r.guard.calls
    plan, why = p._plan_views(it, dict(FRONT), env, route.path.q[-1])
    assert plan is not None, why
    assert plan.view.name in ("left", "right", "up-left", "up-right")
    assert r.guard.calls == calls + 2  # there and back
    np.testing.assert_allclose(plan.there.q[0], route.path.q[-1])
    np.testing.assert_allclose(plan.back.q[-1], route.path.q[-1])


def test_a_view_through_a_fridge_box_is_refused(monkeypatch):
    r = rig()
    route = prepared(r)
    p = r.a.pipeline
    monkeypatch.setattr(gr, "VIEW_MAX_JOINT_DEG", 120.0)
    monkeypatch.setattr(
        type(LV),
        "clearance",
        lambda self, qs, boxes: (
            (-0.05, "fridge_peering_left_wall") if len(np.atleast_2d(qs)) > 1 else (0.10, "")
        ),
    )
    T = LV.cameras(route.path.q[-1:])[0]
    T_S = geo.invert_transform(p._frames[0]) @ T
    it = placed(T_S[:3, 3] + 0.22 * T_S[:3, 2])
    r.v._last_found = [it, replace(CAN, item_id="can_2", size=(0.03, 0.03, 0.1),
                                   center=tuple(T_S[:3, 3] + 0.15 * T_S[:3, 2]))]  # fmt: skip
    p._scan_front = dict(FRONT)
    plan, why = p._plan_views(it, dict(FRONT), p.env(it, FRONT), route.path.q[-1])
    assert plan is None and "fridge_peering_left_wall" in why


# ------------------------------------------------------------------ LOOK -> PICK


def three_cans():
    return [at(CAN, (0.0, y, 0.0), f"c{k}") for k, y in enumerate((0.09, -0.12, 0.15))]


def test_several_cans_near_it_are_numbered_left_to_right_and_a_tap_picks_one(monkeypatch):
    io = FakeIo()
    io.tapped = lambda: getattr(io, "_pick_id", None) if io.t >= 0.4 else None
    strat = Seen(refuse_then(MISMATCH))
    r = rig(strategy=strat, io=io)
    done(r, monkeypatch)
    r.a.pipeline.looker = looker(three_cans())
    prepared(r)

    def show(sc):
        io.screens.append((io.t, sc))
        if sc.phase == gr.PICKING:
            io._pick_id = sc.items[2].item_id  # the third from the left

    io.show = show
    got = r.a.grab(CAN)
    assert got["home_after"] and len(strat.items) == 2
    pick = [sc for _, sc in io.screens if sc.phase == gr.PICKING][0]
    assert [lab for _, lab in pick.labels] == ["1", "2", "3"]
    # left to right as the user sees them: the front's +a (left) first
    lat = [float(np.asarray(i.center)[1]) for i in pick.items]
    assert lat == sorted(lat, reverse=True)
    np.testing.assert_allclose(strat.items[1].center, pick.items[2].center)
    rec = got["pipeline"]["recovery"]
    assert (rec["moves"], rec["looks"]) == (0, 1) and "pick" in rec["used"]
    assert len(r.arm.sent) == 2  # the move out, the leg onto the picked can's pre-look


def test_the_stick_picks_too_right_then_up(monkeypatch):
    from test_shelf_view import flicks

    io = FakeIo(stick=flicks("right", "up", start=0.3, every=0.5))
    strat = Seen(refuse_then(MISMATCH))
    r = rig(strategy=strat, io=io)
    done(r, monkeypatch)
    r.a.pipeline.looker = looker(three_cans())
    prepared(r)
    r.a.grab(CAN)
    pick = [sc for _, sc in io.screens if sc.phase == gr.PICKING][0]
    np.testing.assert_allclose(strat.items[1].center, pick.items[1].center)


def test_a_pick_let_go_holds_with_pick_on_screen_among_the_choices(monkeypatch):
    io = FakeIo(buttons=[(0.3, BACK_OUT), (1.0, PICK), (1.5, GRAB)])
    strat = Seen(refuse_then(MISMATCH))
    r = rig(strategy=strat, io=io)
    done(r, monkeypatch)
    r.a.pipeline.looker = looker(three_cans())
    prepared(r)
    got = r.a.grab(CAN)
    assert got["home_after"] and len(strat.items) == 2
    held = [sc for _, sc in io.screens if sc.phase == pl.HELD]
    assert held[0].buttons == (PICK, RETRY, BACK_OUT)
    assert held[0].message.startswith("3 cans near where the scan saw it: tap the one to grab")


# ------------------------------------------------------------------ DRIVE


def test_cant_reach_drives_the_computed_distance_then_grasps_with_no_press(monkeypatch):
    """No IK in front of the handle: the strategy's reach model searched nearest 0 says 10 cm
    in; the drive-in drives it (the grasp starts by itself in its window), then the grasp."""
    io = FakeIo()
    asked = []

    def feasible(item, front, cfg, env):
        asked.append(round(env.chair_b, 3))
        return env.chair_b >= 0.099, "no IK"

    strat = Seen(refuse_then("the arm can't reach in front of the cup's handle (no IK)"),
                 feasible=feasible)  # fmt: skip
    r = rig(monkeypatch, strategy=strat, io=io, base=True)
    done(r, monkeypatch)
    monkeypatch.setattr(bf.ap, "chair_room", lambda *a, **k: (0.30, "approach_base_max_m"))
    prepared(r)
    drives = []

    def drive(item, fwd, q0, need, goal=None):
        drives.append(goal)
        return types.SimpleNamespace(chair_progress=lambda: goal), bf.GRAB

    monkeypatch.setattr(r.a, "_direct_drive", drive)
    got = r.a.grab(CAN)
    assert got["home_after"] and len(strat.items) == 2
    assert asked == [0.0, 0.05, -0.05, 0.1]
    assert drives == [pytest.approx(0.10 + routes.DIRECT_DRIVE_EXTRA_M)]
    np.testing.assert_allclose(
        strat.items[1].center,
        np.asarray(CAN.center) - [0.10 + routes.DIRECT_DRIVE_EXTRA_M, 0, 0],
        atol=1e-9,
    )
    rec = got["pipeline"]["recovery"]
    assert (rec["moves"], rec["looks"], rec["drives"]) == (0, 0, 1)
    assert not [sc for _, sc in io.screens if sc.phase == pl.HELD]
    shown = [sc.message for _, sc in io.screens if sc.phase == gr.RECOVERING]
    assert shown == ["can't reach the can from here: drive 10 cm closer; the grab goes on by "
                     "itself"]  # fmt: skip


def test_too_close_backs_the_chair_on_the_stick_then_grasps(monkeypatch):
    def feasible(item, front, cfg, env):
        return env.chair_b <= -0.049, "no IK"

    strat = Seen(refuse_then("the arm can't reach in front of the cup's handle (no IK)"),
                 feasible=feasible)  # fmt: skip
    r = rig(monkeypatch, strategy=strat, base=True)
    done(r, monkeypatch)
    prepared(r)
    backs = []

    def wheels_back(f, item, done_, home=False, front=None, remaining=None):
        backs.append(remaining(0.0, 0.0))
        return -0.05

    monkeypatch.setattr(r.a, "_wheels_back", wheels_back)
    got = r.a.grab(CAN)
    assert got["home_after"] and backs == [pytest.approx(0.05)]
    np.testing.assert_allclose(strat.items[1].center, np.asarray(CAN.center) + [0.05, 0, 0],
                               atol=1e-9)  # fmt: skip


def test_the_reasons_own_drive_goes_straight_to_the_drive_guide(monkeypatch):
    """A geometric refusal with its distance (12-09 reviewer: reach and the back wall to the drive
    guide, not a re-look): no search, no look."""
    strat = Seen(refuse_then("the pre-look pose is 7 cm past the guided route's reach"))
    r = rig(monkeypatch, strategy=strat, base=True)
    done(r, monkeypatch)
    r.a.pipeline.looker = looker([])
    prepared(r)
    drives = []
    monkeypatch.setattr(
        r.a,
        "_direct_drive",
        lambda item, fwd, q0, need, goal=None: (
            drives.append(goal) or types.SimpleNamespace(chair_progress=lambda: 0.08),
            bf.GRAB,
        ),
    )
    got = r.a.grab(CAN)
    assert got["home_after"] and drives == [pytest.approx(0.07 + routes.DIRECT_DRIVE_EXTRA_M)]
    assert r.a.pipeline.looker.calls == []


def test_no_drive_found_holds_with_adjust(monkeypatch):
    io = FakeIo(buttons=[(0.3, BACK_OUT)])
    strat = Seen(refuse_then("the arm can't reach in front of the cup's handle (no IK)", times=5),
                 feasible=lambda *a: (False, "no IK"))  # fmt: skip
    r = rig(monkeypatch, strategy=strat, io=io, base=True)
    monkeypatch.setattr(r.a.pipeline, "_drive_need", lambda *a: (None, "no IK"))
    prepared(r)
    assert r.a.grab(CAN) == {"ended": "back"}
    held = [sc for _, sc in io.screens if sc.phase == pl.HELD]
    assert held[0].buttons[-2:] == ("adjust", BACK_OUT)


# ------------------------------------------------------------------ REGRASP


def miss_after_moving(arm, ctx):
    import time

    time.sleep(0.05)
    arm._arm.q = arm._arm.q + np.radians([0, 2.0, 0, 0, 0, 0, 0])
    arm._arm.grip = 0.35  # reopened to #142's opening
    time.sleep(0.05)
    raise sg.GrabFailed(f"{sg.MISSED}: the gripper closed to 0.970 on the can, reopened")


def test_a_miss_reverses_looks_again_and_grasps_once_more_then_holds(monkeypatch):
    """Run 20: the close came back empty at 0.97. Reversed to the pre-look (its own path), one
    look, one grasp more; a second miss holds (no third), Back out returns to shelf view."""
    io = FakeIo(buttons=[(0.5, BACK_OUT)])
    strat = Seen(refuse_then("", then=None, times=0))
    strat._grasp = miss_after_moving
    r = rig(strategy=strat, io=io)
    r.a.pipeline.looker = looker([at(CAN, (0.0, 0.02, 0.0))])
    route = prepared(r)
    got = r.a.grab(CAN)
    assert got == {"ended": "back"} and len(strat.items) == 2
    rec = r.a.pipeline.last["recovery"]
    assert rec["used"] == ["look", "regrasp"] and (rec["moves"], rec["looks"]) == (0, 1)
    np.testing.assert_allclose(strat.items[1].center, at(CAN, (0.0, 0.02, 0.0)).center)
    held = [sc for _, sc in io.screens if sc.phase == pl.HELD]
    assert held[0].message == "the gripper closed on nothing: Retry"
    np.testing.assert_allclose(r.arm.q, route.path.q[0], atol=1e-6)


def test_the_cans_close_on_nothing_is_a_miss_reopened_before_the_raise(monkeypatch):
    import sys

    from fridge_peering_mode.strategies import can as can_strat

    class Abort(Exception):
        pass

    grasp = types.SimpleNamespace(GRIP_OPEN=0.35, GRIP_SETTLE_S=2.0, GRIP_FORCE=0.5,
                                  GRIP_SPEED=1.0, Abort=Abort)  # fmt: skip
    monkeypatch.setitem(sys.modules, "grab_container", types.SimpleNamespace(grasp=grasp))
    monkeypatch.setitem(sys.modules, "grab_container.grasp", grasp)
    sent, lines = [], []
    arm = types.SimpleNamespace(gripper_state=lambda: types.SimpleNamespace(position=pos[0]),
                                gripper=lambda v, **k: sent.append(v))  # fmt: skip
    pos = [0.25]
    held = can_strat.miss_check(arm, {}, lines.append)
    held()
    assert sent == [] and "closed on the can at 0.250" in lines[-1]
    pos[0] = 0.975
    with pytest.raises(Abort, match=sg.MISSED):
        held()
    assert sent == [0.35]


# ------------------------------------------------------------------ nothing loops


def test_a_grasp_that_always_refuses_tries_each_recovery_once_then_holds(monkeypatch):
    """Every look finds the can moved again and every grasp is refused for it: one retarget, one
    view, then the hold: at most 3 grasps, 2 looks, 2 moves (the view and back) whatever happens."""
    io = FakeIo(buttons=[(0.5, BACK_OUT)])
    strat = Seen(refuse_then(MISMATCH, times=99))
    r = rig(strategy=strat, io=io)
    fake_view(r)
    r.a.pipeline.looker = looker([at(CAN, MOVE)], [at(CAN, MOVE)])
    prepared(r)
    got = r.a.grab(CAN)
    assert got == {"ended": "back"}
    rec = r.a.pipeline.last["recovery"]
    assert len(strat.items) == 3 and rec["looks"] == 2 and rec["moves"] == 2
    assert sorted(rec["used"]) == ["look", "view"]
    assert len(r.a.pipeline.looker.calls) == 2


def test_retry_after_the_hold_starts_no_second_round_of_recovery(monkeypatch):
    io = FakeIo(buttons=[(0.5, RETRY), (1.5, BACK_OUT)])
    strat = Seen(refuse_then(MISMATCH, times=99))
    r = rig(strategy=strat, io=io)
    r.a.pipeline.looker = looker([at(CAN, MOVE)])
    prepared(r)
    r.a.grab(CAN)
    rec = r.a.pipeline.last["recovery"]
    # 1 grasp, the retarget's, (no view: none checked), Retry's: 3; one look only
    assert len(strat.items) == 3 and rec["looks"] == 1


def test_recovery_off_holds_at_once():
    io = FakeIo(buttons=[(0.3, BACK_OUT)])
    strat = Seen(refuse_then(MISMATCH))
    r = rig(strategy=strat, io=io, cfg={"grab_recover_auto": False})
    r.a.pipeline.looker = looker([at(CAN, (0.0, 0.1, 0.0))])
    prepared(r)
    assert r.a.grab(CAN) == {"ended": "back"} and r.a.pipeline.looker.calls == []


def test_each_decision_is_written_beside_the_failures_bundle(monkeypatch, fail_dir):
    import json

    strat = Seen(refuse_then(MISMATCH))
    r = rig(strategy=strat)
    done(r, monkeypatch)
    r.a.pipeline.looker = looker([at(CAN, MOVE)])
    prepared(r)
    r.a.grab(CAN)
    (d,) = list(fail_dir.iterdir())
    got = json.loads((d / "recovery.json").read_text())
    assert got["used"] == ["look"] and got["decisions"][0][0] == "look"
    assert any("recovery look: retarget 7.2 cm" in s for s in r.log.lines)


# ------------------------------------------------------------------ the route's variants


def test_a_route_the_body_check_refuses_is_replaced_by_the_next_variant_before_grab():
    """Runs 8-10, 21: parked a few cm off, the guided route came 2-8 mm inside the lap's margin.
    The next variant is planned and checked in the route cache; Grab sends it at once."""
    r0 = rig()
    first = prepared(r0)
    key = first.path.q.tobytes()
    r = rig(refuse=lambda q: "arm_half_arm_1_link 9.4 cm from person/lap (needs 10)"
            if np.asarray(q).tobytes() == key else "")  # fmt: skip
    route = prepared(r)
    assert route.path is not None and route.checked.ok
    assert route.variant == routes.VARIANTS[1].name
    assert route.tried == [(routes.VARIANTS[0].name, "the move out: arm_half_arm_1_link 9.4 cm "
                                                     "from person/lap (needs 10)")]  # fmt: skip
    got = r.a.grab(CAN)
    assert got["home_after"] or got.get("executed")
    np.testing.assert_allclose(r.arm.sent[0][1][-1][1], route.path.q[-1])


def test_no_variant_passing_refuses_with_the_first_reason_and_nothing_moves():
    r = rig(refuse=lambda q: "arm_forearm_link 2.0 cm from person/lap (needs 10 cm)"
            if len(q) > 5 else "")  # fmt: skip
    route = prepared(r)
    assert not route.checked.ok and len(route.tried) == len(routes.VARIANTS)
    assert f"(and {len(routes.VARIANTS) - 1} other route(s))" in route.why
    assert r.a.grab(CAN) is None and r.arm.sent == []


def test_a_variant_follows_the_guided_route_longer_and_still_ends_on_the_pre_look():
    import test_pipeline as tp

    T_B_S = np.eye(4)
    for var in routes.VARIANTS:
        route = routes.plan(LV, np.eye(4), tp.Q0, T_B_S, tp.pre_look_past(0.02),
                            np.array([1.0, 0.0, 0.0]), variant=var)  # fmt: skip
        assert route.path is not None, (var, route.why)
        assert route.variant == var.name and route.at_pre_look
        assert routes.at_pose(LV.cameras(route.path.q[-1:])[0], tp.pre_look_past(0.02))[0]


# ------------------------------------------------------------------ holding after a failure


def test_holding_the_item_after_a_failure_offers_carry_home(monkeypatch):
    def stuck_lift(arm, ctx):
        import time

        time.sleep(0.05)
        arm._arm.q = arm._arm.q + np.radians([0, 2.0, 0, 0, 0, 0, 0])
        arm._arm.grip = 0.5
        time.sleep(0.05)
        raise sg.GrabFailed("the lift: not moving")

    io = FakeIo(buttons=[(0.3, CARRY)])
    strat = Seen(refuse_then("", times=0))
    strat._grasp = stuck_lift
    r = rig(strategy=strat, io=io)
    backed = []
    monkeypatch.setattr(r.a.pipeline, "_back_off", lambda *a: backed.append(1) or True)
    monkeypatch.setattr(r.a, "_grab_stopped", lambda *a: None)
    prepared(r)
    got = r.a.grab(CAN)
    held = [sc for _, sc in io.screens if sc.phase == pl.HELD]
    assert held[0].buttons == (CARRY, BACK_OUT)
    assert got["home_after"] and backed == [1] and got["carry_after_failure"]
    assert len(strat.items) == 1


def test_holding_the_item_and_back_out_goes_home_as_before(monkeypatch):
    def stuck_lift(arm, ctx):
        import time

        time.sleep(0.05)
        arm._arm.q = arm._arm.q + np.radians([0, 2.0, 0, 0, 0, 0, 0])
        arm._arm.grip = 0.5
        time.sleep(0.05)
        raise sg.GrabFailed("the lift: not moving")

    io = FakeIo(buttons=[(0.3, BACK_OUT)])
    strat = Seen(refuse_then("", times=0))
    strat._grasp = stuck_lift
    r = rig(strategy=strat, io=io)
    monkeypatch.setattr(r.a, "_grab_stopped", lambda *a: None)
    prepared(r)
    assert r.a.grab(CAN) == {"ended": "exit", "why": "grab_failed"}


def test_the_pick_and_carry_buttons_have_labels():
    from fridge_peering_mode import shelf_io

    assert shelf_io.BUTTONS[PICK]["label"] == "Pick on screen"
    assert shelf_io.BUTTONS[CARRY]["label"] == "Carry home"


def test_the_cups_reach_model_is_the_grabs_own_feasibility_where_the_chair_would_be(monkeypatch):
    from fridge_peering_mode import cup_grab
    from fridge_peering_mode import strategies as st
    from fridge_peering_mode.strategies import cup

    asked = []

    def feasible(item, front, cfg, above, urdf=None, libs=None, log=None):
        asked.append((item.item_id, above, urdf))
        return False, "the arm can't reach in front of the cup's handle (no IK)"

    monkeypatch.setattr(cup_grab, "feasible", feasible)
    s = cup.CupStrategy(libs="libs", robot_description=lambda: "<urdf/>")
    env = st.GrabEnv(above=0.42)
    ok, why = s.feasible_at(CAN, FRONT, {}, env)
    assert not ok and why.endswith("(no IK)")
    assert asked == [(CAN.item_id, 0.42, "<urdf/>")]
