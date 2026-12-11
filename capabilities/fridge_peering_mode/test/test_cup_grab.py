"""cup_grab.py: the cup by the drinking task's handle grasp. Its geometry (the handle where the
scan's cup puts it, the turn, the room beside and over it), the mask filter round the cup, the
refusals that say how to stage the cup, and the grab's steps on stand-ins of rammp_drinking and
microwave_grab (the real ones in the arm test image: test_cup_grab_libs.py)."""

import math
import sys
import types
from dataclasses import replace

import numpy as np
import pytest
import test_lookat  # noqa: F401  (the rammp_arm stub, where the real one is not installed)
from fridge_peering_mode import base_follow as bf
from fridge_peering_mode import cup_grab as cg
from fridge_peering_mode import shelf_grab as sg
from fridge_peering_mode.items import to_front
from test_shelf_grab import CFG, FRONT, Ctx, N, World, fake_libs, item, near

_ra = sys.modules["rammp_arm"]
for _k, _v in (("JOINTS", [f"joint_{i}" for i in range(1, 8)]), ("GO_TO_SPEED_SCALE", 0.3)):
    if not hasattr(_ra, _k):
        setattr(_ra, _k, _v)

TOP = 0.095  # the chair fridge's top shelf (front height): 0.285 m to the ceiling
FLOOR = -0.38  # its floor: 0.455 m to the top shelf's underside


def cup(lateral=-0.06, depth=0.075, bottom=TOP, front=FRONT):
    """The drinking cup in use (rammp-drinking docs/snorlax-site.md, 12-07) as the scan places
    it: 8.9 cm across, 14.4 cm to its rim (the straw does not show in depth), on the top shelf
    where it is staged."""
    return replace(item("cup", depth=depth, lateral=lateral, bottom=bottom,
                        size=(0.089, 0.089, 0.144), front=front), handle=True)  # fmt: skip


# rammp-feeding's CAD cup (the twin's): docs/shelf_view.md, "The cup"
CAD = {"grab_cup_handle_above_bottom_m": 0.150, "grab_cup_height_m": 0.270,
       "grab_cup_reach_min_m": 0.82}  # fmt: skip


def cad_cup(lateral=-0.06, depth=0.075, bottom=FLOOR, front=FRONT):
    """The CAD cup as the scan places it, on the floor where it is staged: 20.5 cm to its lid."""
    return replace(item("cup", depth=depth, lateral=lateral, bottom=bottom,
                        size=(0.089, 0.089, 0.205), front=front), handle=True)  # fmt: skip


# ------------------------------------------------------------------ geometry


def test_the_nominal_handle_points_left_its_window_facing_the_arm():
    c = cup()
    p, R = cg.nominal_handle(c, FRONT)
    q = to_front(FRONT, p) - to_front(FRONT, cg.cup_axis(c, FRONT))
    assert q == pytest.approx([0.0, cg.HANDLE_TO_AXIS_M, cg.HANDLE_ABOVE_BOTTOM_M])
    assert R[:, 2] == pytest.approx(-FRONT["normal"]) and R[:, 0] == pytest.approx([0, 0, 1])
    assert cg.handle_turn_deg(R, FRONT) == pytest.approx(0.0, abs=1e-9)
    for psi in (-5.0, 20.0, 35.0):
        assert cg.handle_turn_deg(cg.nominal_handle(c, FRONT, psi)[1], FRONT) == pytest.approx(psi)


def test_the_grasp_point_is_drinkings_inside_offset_on_the_nominal_handle():
    c = cup()
    g = to_front(FRONT, cg.grasp_point(c, FRONT, CFG))
    a = to_front(FRONT, cg.cup_axis(c, FRONT))
    off = cg.SITE["drinking.grasp.inside_top_m"]  # x up, y left, z toward the arm
    assert g == pytest.approx(
        a + [-off[2], cg.HANDLE_TO_AXIS_M + off[1], cg.HANDLE_ABOVE_BOTTOM_M + off[0]]
    )
    assert np.allclose(sg.grasp_point(c, FRONT, CFG), cg.grasp_point(c, FRONT, CFG))


@pytest.mark.parametrize(
    "lateral, door, ok",
    [
        (-0.06, 95.0, True),  # the staging: the first that cuRobo takes in front of the handle
        (-0.05, 95.0, False),  # cuRobo's spheres 12 of 20 mm off the door's bins
        (-0.035, 95.0, False),  # twin 12-08: 3 mm into them, GRAPH_FAIL
        (0.0, 95.0, False),  # 23 mm into the bins at true size
        (-0.03, 180.0, True),  # folded flat: no bins in the opening
        (0.06, 180.0, False),  # the gripper in the left wall (35 mm at true size)
    ],
)
def test_the_gripper_beside_the_handle_needs_room_from_the_doors_bins(lateral, door, ok):
    cfg = {**CFG, "door_open_deg": door}
    why = cg.wall_room(cup(lateral), FRONT, cfg)
    assert (why == "") is ok, why
    if not ok:
        assert ("open door's bins" if door < 180 else "fridge's left wall") in why
        assert "move the cup" in why and "to the right" in why


def test_the_cup_lifted_needs_0_20_m_to_the_shelf_over_it():
    cfg = {**sg.PARAMS, **CFG}
    assert cg.headroom_need(cfg) == pytest.approx(0.170 + 0.02 + 0.01)  # drinking's 0.170
    front = near(0.2)
    c = cup(front=front)
    thick = cfg["grab_shelf_thickness_m"]
    ok, why = sg.can_reach(c, front, cfg, above=TOP + 0.19 + thick)
    assert not ok and why.startswith("no room over the cup on this shelf: 19 cm"), why
    assert sg.can_reach(c, front, cfg, above=TOP + 0.201 + thick) == (True, "")
    assert sg.can_reach(c, front, cfg, above=None) == (True, "")  # the ceiling: 0.285 m


def test_the_cad_cup_needs_0_30_m_so_not_the_top_shelf():
    cfg = {**sg.PARAMS, **CFG, **CAD}
    assert cg.headroom_need(cfg) == pytest.approx(0.270 + 0.02 + 0.01)  # its straw's top
    front = near(0.1)
    ok, why = sg.can_reach(cad_cup(bottom=TOP, front=front), front, cfg, above=None)
    assert not ok and "no room over the cup" in why  # the top shelf: 0.285 m to the ceiling
    thick = cfg["grab_shelf_thickness_m"]
    c = cad_cup(front=front)
    ok, why = sg.can_reach(c, front, cfg, above=FLOOR + 0.29 + thick)
    assert not ok and why.startswith("no room over the cup on this shelf: 29 cm"), why
    assert sg.can_reach(c, front, cfg, above=FLOOR + 0.301 + thick) == (True, "")
    ok, why = sg.can_reach(cad_cup(front=near(0.2)), near(0.2), cfg)
    assert not ok and "the grab needs 0.82 m" in why


def test_grab_ready_for_the_cup_is_its_own_reach():
    cfg = {**sg.PARAMS, **CFG}
    far_front = near(-0.2)
    far, close = cup(front=far_front), cup(front=near(0.4))
    ok, why = sg.can_reach(far, far_front, cfg)
    assert not ok and "the grab reaches 1.10 m" in why
    ok, why = sg.can_reach(close, near(0.4), cfg)
    assert not ok and "the grab needs 0.60 m" in why


def test_the_cup_boxes_hold_the_cylinder():
    R = cg.nominal_handle(cup(), FRONT)[1]
    boxes = cg.cup_boxes(np.zeros(3), R)
    assert len(boxes) == 4 and all(b["dims"][2] == pytest.approx(cg.CUP_TOP_M) for b in boxes)
    straw = cg.cup_boxes(np.zeros(3), R, top=0.205, straw=0.27)[-1]
    assert straw["name"].endswith("cup_straw") and straw["dims"] == pytest.approx(
        (0.127, 0.025, 0.065)
    )
    a = cg.front_axes(FRONT)[1]  # to the robot's left: the straw is right of the axis, at the top
    assert np.asarray(straw["position"]) @ a == pytest.approx(-0.0635)
    assert straw["position"][2] == pytest.approx(0.2375)
    for t in np.linspace(0.0, 2 * math.pi, 73):  # every point of its wall is in one of them
        p = cg.CUP_RADIUS_M * np.array([math.cos(t), math.sin(t), 0.0]) * 0.999
        assert any(_inside(b, p + [0, 0, 0.05]) for b in boxes)


def _inside(box, p):
    from scipy.spatial.transform import Rotation

    R = Rotation.from_euler("xyz", box["rpy_deg"], degrees=True).as_matrix()
    d = R.T @ (np.asarray(p) - np.asarray(box["position"]))
    return bool(np.all(np.abs(d) <= np.asarray(box["dims"]) / 2 + 1e-9))


# ------------------------------------------------------------------ the handle: masks and refusals


def look_at(c, masks, front=FRONT):
    """A WristLook from a camera 0.35 m in front of the cup's handle, level, looking into the
    fridge; `masks` [(label, score, (depth along n from the front, lateral, height))]: a 6 x 6 px
    patch at that place each."""
    n = np.asarray(front["normal"], float)
    up = np.array([0.0, 0.0, 1.0])
    a = np.cross(up, n)
    p_h, _ = cg.nominal_handle(c, front)
    o = p_h - 0.35 * n
    Rc = np.column_stack([-a, -up, n])  # optical x right, y down, z forward
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rc, o
    K = np.array([[400.0, 0, 320], [0, 400.0, 200], [0, 0, 1]])
    labels = np.zeros((400, 640), np.uint16)
    depth = np.zeros((400, 640))
    dets = []
    for k, (label, score, q) in enumerate(masks, start=1):
        from fridge_peering_mode.items import from_front

        pc = Rc.T @ (from_front(front, q) - o)
        u, v = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
        r0, c0 = int(round(v)) - 3, int(round(u)) - 3
        labels[r0 : r0 + 6, c0 : c0 + 6] = k
        depth[r0 : r0 + 6, c0 : c0 + 6] = pc[2]
        dets.append((k, label, score, (c0, r0, c0 + 6, r0 + 6)))
    return cg.WristLook(labels, dets, depth, K, K, T)


def test_only_masks_on_the_ring_round_the_cup_reach_drinkings_finder():
    c = cup()
    ax = to_front(FRONT, cg.cup_axis(c, FRONT))
    hp = to_front(FRONT, cg.nominal_handle(c, FRONT)[0])
    look = look_at(c, [
        ("blue handle", 0.9, tuple(hp)),
        ("blue handle", 0.8, (ax[0] + 0.05, ax[1] + 0.30, ax[2] + 0.03)),  # the bowl, 30 cm left
        ("blue handle", 0.7, (ax[0], ax[1] + 0.08, ax[2] + 0.26)),  # over the cup, on a shelf
    ])  # fmt: skip
    logs = []
    robot = cg._Robot(look, cg.on_ring(c, FRONT, look, logs.append))
    got = robot.detect("camera", ["blue handle"], 0.3)
    assert len(got) == 1 and got[0].score == 0.9 and got[0].mask.sum() == 36
    assert len([m for m in logs if "not this cup's handle" in m]) == 2


class FakeHandle:
    def __init__(self, p, R, score=0.9, points=500):
        self.p, self.R, self.score, self.points = np.asarray(p), np.asarray(R), score, points

    def to_json(self):
        return {"p": self.p.tolist()}


def fake_drinking(handle=None, error=None, seat_at=0.52):
    """rammp_drinking's handle, pick_checks and D() as cup_grab uses them."""
    calls = []

    def find(robot, arm, out):
        calls.append("find")
        if error:
            raise error
        return handle

    def grasp_poses(h):
        R = (
            np.asarray(h.R) @ np.array([[0, 1.0, 0], [0, 0, -1.0], [-1.0, 0, 0]]).T
        )  # any level tool
        keys = ("pre", "inside_bottom", "inside_top", "lifted")
        off = {k: np.asarray(cg.SITE[f"drinking.grasp.{k}_m"]) for k in keys}
        return {k: (h.p + h.R @ v, R) for k, v in off.items()}

    def seat_verdict(at, push, S):
        ok = S["stop_min"] <= at <= S["stop_max"]
        return ok, "seated" if ok else "flank", f"the fingers stopped at {at:.2f}"

    seat = dict(stop_min=0.49, stop_max=0.545, retry=dict(use=True, max_shift_m=0.008))
    settings = {"seat": seat, "arm_shape": dict(use=True, min_margin_deg=28.0)}
    D = types.SimpleNamespace(
        handle=types.SimpleNamespace(prompts=["blue handle", "cup handle"], score_threshold=0.3),
        grasp=types.SimpleNamespace(
            gripper_closed=0.9,
            gripper_open=0.0,
            open_speed=0.2,
            open_force=0.2,
            lock_margin=0.05,
            min_limit_margin_deg=8.0,
            gripper_timeout_s=5.0,
        ),  # fmt: skip
    )
    return types.SimpleNamespace(
        handle=types.SimpleNamespace(find=find, grasp_poses=grasp_poses),
        checks=types.SimpleNamespace(seat_verdict=seat_verdict, setting=lambda G, k: settings[k]),
        actions=types.SimpleNamespace(fingers=lambda arm: arm.gripper_state().position),
        config=types.SimpleNamespace(grip_args=lambda speed, force: (speed or 0.2, force or 0.2)),
        D=lambda: D,
        arm=lambda look: None,
        calls=calls,
        seat_at=seat_at,
    )


@pytest.mark.parametrize(
    "psi, words",
    [
        (0.0, ""),
        (34.0, ""),
        (-4.0, ""),
        (
            -15.0,
            r"turn the cup about 10 deg anticlockwise \(seen from above\) so its handle "
            r"points left",
        ),
        (
            45.0,
            r"turn the cup about 10 deg clockwise \(seen from above\) so its handle points left",
        ),
    ],
)
def test_the_handles_turn_is_checked_and_the_refusal_says_which_way(psi, words):
    c = cup()
    h = FakeHandle(*cg.nominal_handle(c, FRONT, psi))
    cfg = {**sg.PARAMS, **CFG}
    if not words:
        assert cg.find_handle(c, FRONT, cfg, look_at(c, []), print, fake_drinking(h)) is h
        return
    with pytest.raises(sg.GrabRefused, match=words):
        cg.find_handle(c, FRONT, cfg, look_at(c, []), print, fake_drinking(h))


def test_a_handle_pointing_right_or_none_seen_is_refused_with_how_to_stage_it():
    c = cup()
    cfg = {**sg.PARAMS, **CFG}
    p, R = cg.nominal_handle(c, FRONT)
    right = FakeHandle(p - 2 * cg.HANDLE_TO_AXIS_M * R[:, 1], R)  # the cup to its left
    with pytest.raises(sg.GrabRefused, match=r"handle points left \(it points right\)"):
        cg.find_handle(c, FRONT, cfg, look_at(c, []), print, fake_drinking(right))
    none = fake_drinking(error=RuntimeError("SAM3 found no handle (blue handle)"))
    with pytest.raises(sg.GrabRefused, match="no handle to grasp on the cup .SAM3 found no handle"):
        cg.find_handle(c, FRONT, cfg, look_at(c, []), print, none)


# ------------------------------------------------------------------ the grab, on stand-ins


class CupArm:
    """The arm as the cup's grab drives it: cuRobo plans a straight joint line; the gripper stops
    at `seat_at` when opened in the handle."""

    def __init__(self, seat_at=0.52, plan_ok=True):
        self.q, self.g, self.events = np.zeros(7), 0.0, []
        self.seat_at, self.plan_ok = seat_at, plan_ok

    def raw_joints(self):
        return self.q.copy()

    def plan_to_joints(self, q, start):
        self.events.append(("plan",))
        qs = np.linspace(start, q, 5)
        msg = "" if self.plan_ok else "GRAPH_FAIL"
        return types.SimpleNamespace(
            success=self.plan_ok, message=msg, t=np.linspace(0, 1, 5), q=qs, qd=np.zeros_like(qs)
        )

    def execute_joint_trajectory(self, names, points, **kw):
        pts = list(points)
        self.q = np.asarray(pts[-1][1], float)
        self.events.append(("trajectory", len(pts)))
        return types.SimpleNamespace(error_code=1, error_string="")

    def gripper(self, position, timeout_s=None, force=None, *, speed=None):
        self.g = self.seat_at if position < 0.1 else float(position)
        self.events.append(("gripper", round(float(position), 2)))
        return True

    def gripper_state(self):
        return types.SimpleNamespace(position=self.g)


def cup_libs(arm, lib):
    """lib (fake_drinking) with microwave_grab's place_motion, collision_world and take_out
    stand-ins: IK always solves, lines are three points, checks pass unless told."""
    pm = types.SimpleNamespace(
        Refused=type("Refused", (Exception,), {}), GRIPPER_FULL_RAD=0.8, LINE_STEP_DEG=0.5,
        SUCCESSFUL=1, dense=lambda qs, step: qs, checked=[],
    )  # fmt: skip

    class Model:
        """IK at pre: every joint at Model.at (0.5: a turn past cup_grab.LEG_MAX_RAD from the
        arm's zeros, so cuRobo plans the move to pre); the tool at the joints' first three."""

        at = 0.5

        def ik(self, p, quat, seed, restarts=0):
            return np.asarray(seed, float) * 0 + Model.at

        def fk(self, q):
            T = np.eye(4)
            T[:3, 3] = np.asarray(q, float)[:3]
            return T

    def pose_lengths(model, qs):
        return list(np.linalg.norm(np.diff(np.asarray(qs, float)[:, :3], axis=0), axis=1))

    pm.pose_lengths = pose_lengths
    pm.Model_cls = Model

    class Checker:
        def __init__(self, model, boxes, within=None):
            self.names = [b["name"] for b in boxes]

        def close(self):
            pm.checked.append("closed")

    def plan_line(model, q, delta, name="line", step=0.004):
        return [np.asarray(q, float) + k * 0.01 for k in range(3)]

    pm.Model, pm.Checker, pm.plan_line = Model, Checker, plan_line
    cw = types.SimpleNamespace(InvalidGeometry=type("InvalidGeometry", (ValueError,), {}))

    def check_local_path(
        checker, qs, dense, step, clear_m, checkpoint, phase, report=None, fingers=()
    ):
        pm.checked.append(
            (
                phase,
                clear_m,
                tuple(round(f, 3) for f in fingers),
                any("cup0" in n for n in checker.names),
            )
        )

    cw.check_local_path = check_local_path

    def run_insertion_plan(arm_, model, plan, speed, max_scale, label, gains=None, settle_s=None):
        arm.events.append(("line", label, speed))
        arm.q = np.asarray(plan[-1], float)

    to = types.SimpleNamespace(
        run_insertion_plan=run_insertion_plan, straight_plan=lambda m, qs: qs
    )
    return types.SimpleNamespace(**vars(lib), pm=pm, cw=cw, take_out=to)


def run_cup(execute=True, seat_at=0.52, plan_ok=True, look_ok=True, psi=0.0, ctx=None):
    front = near(0.2)
    c = cup(front=front)
    arm = CupArm(seat_at, plan_ok)
    lib = fake_drinking(FakeHandle(*cg.nominal_handle(c, front, psi)))
    libs = cup_libs(arm, lib)
    looked = []

    def look(prompts, threshold):
        looked.append((tuple(prompts), threshold))
        return (look_at(c, [], front), "") if look_ok else (None, "SAM 3 did not answer in 20 s")

    world = World()
    kw = dict(front=front, cfg={**sg.PARAMS, **CFG}, arm=arm, ctx=ctx or Ctx(), log=lambda s: None,
              world=world, execute=execute, libs=fake_libs(arm), look=look,
              cup_libs=libs)  # fmt: skip
    return (lambda: sg.grab_selected(c, **kw)), arm, libs, looked, world


def test_the_way_in_the_deepest_reseat_and_the_lift_are_checked_before_anything_moves():
    """The way in and drinking's deepest re-seat (seat.retry.max_shift_m further in) with the
    fingers closed (0.9) against the fridge and, apart, the cup; the lift with them as they lock
    (0.52) and closed. The pick itself (drinking's steps on this arm): test_cup_grab_drinking.py."""
    go, arm, libs, looked, world = run_cup(execute=False)
    out = go()
    assert looked == [(("blue handle", "cup handle"), 0.3)]  # drinking's prompts at the last look
    assert out["route"] == sg.CUP and out["executed"] is False
    checks = [c for c in libs.pm.checked if c != "closed"]
    assert checks == [
        ("the way in", 0.01, (0.72,), False),
        ("the way in (the cup)", 0.0, (0.72,), True),
        ("the deepest re-seat", 0.01, (0.72,), False),
        ("the deepest re-seat (the cup)", 0.0, (0.72,), True),
        ("the lift", 0.01, (0.414, 0.72), False),
    ]
    assert world.pushed[-1][0] == "grab" and "fridge_peering_cup0" in world.pushed[-1][1]


def test_drinkings_arm_shape_order_roomy_first_then_the_roomiest():
    why = []
    margins = {0: 12.0, 1: 40.0, 2: 5.0, 3: 20.0, 4: None}

    def judge(k, q):
        return None if margins[k] is None else (margins[k], ("way", k))

    got = [k for k, _q, _p in cg.shapes(list(range(5)), judge, 28.0, 8.0, why)]
    assert got == [1, 3, 0]  # >= 28 nearest first, then >= 8 the roomiest first; 5 deg refused
    assert len(why) == 1 and "5.0 deg from its limit" in why[0]


@pytest.mark.parametrize(
    "kw, words",
    [
        (dict(look_ok=False), "the last look for the cup's handle: SAM 3 did not answer"),
        (dict(plan_ok=False), "no way into the cup's handle: arm shape 1: cuRobo: GRAPH_FAIL"),
        (dict(psi=-20.0), "turn the cup about 15 deg anticlockwise"),
    ],
)
def test_refusals_move_nothing(kw, words):
    go, arm, _, _, _ = run_cup(**kw)
    with pytest.raises(sg.GrabRefused, match=words):
        go()
    assert not [e for e in arm.events if e[0] not in ("plan", "gripper")] and np.allclose(arm.q, 0)
    if kw.get("look_ok", True):  # closed from the look on, then back to where they were
        assert [e for e in arm.events if e[0] == "gripper"] == [("gripper", 0.9), ("gripper", 0.0)]


class PreviewCtx(Ctx):
    """The pipeline's _GrabCtx as far as a strategy sees it: preview() records."""

    def __init__(self):
        super().__init__()
        self.previews = []

    def preview(self, pts, state, what="path", k=0, n=0, reason=""):
        self.previews.append((state, what, k, n, reason, None if pts is None else len(pts)))


@pytest.mark.parametrize("plan_ok", [True, False])
def test_each_arm_shape_tried_shows_on_the_feed_and_changes_nothing(plan_ok):
    """reviewer-10 §2: every arm shape the cup's search tries is previewed (the gripper's way in
    from drinking's pre, the same for every shape) and its end said: refused with its reason, or
    taken; the grab's own checks and result are the same as without the preview."""
    ctx = PreviewCtx()
    go, arm, libs, _, _ = run_cup(execute=False, plan_ok=plan_ok, ctx=ctx)
    go_plain, _, libs_plain, _, _ = run_cup(execute=False, plan_ok=plan_ok)
    if plan_ok:
        assert go()["executed"] is False and go_plain()["executed"] is False
        assert ctx.previews[-1][0] == "accepted"
    else:
        with pytest.raises(sg.GrabRefused):
            go()
        with pytest.raises(sg.GrabRefused):
            go_plain()
        assert [p[0] for p in ctx.previews[:2]] == ["trying", "rejected"]
        assert "GRAPH_FAIL" in ctx.previews[1][4]
    assert ctx.previews[0][:2] == ("trying", "arm shape") and ctx.previews[0][3] >= 1
    assert all(p[5] in (3, 4) for p in ctx.previews)  # pre, in, up (and the gripper now)
    assert libs.pm.checked == libs_plain.pm.checked


def test_a_dry_run_plans_only():
    go, arm, _, _, _ = run_cup(execute=False)
    out = go()
    assert out["executed"] is False and arm.events == [("plan",)] and np.allclose(arm.q, 0)


# ------------------------------------------------------------------ before the drive-in


def test_the_chair_stops_where_the_cup_has_a_way_in(monkeypatch):
    """chair_stop: the deepest b (5 cm steps back from the window's) where feasible holds; twin
    12-08: at the ride's 31 cm every shape was in the door."""
    seen = []

    def feasible(item, front, cfg, above, urdf=None, libs=None, log=None):
        b = float(FRONT["origin"][0] - front["origin"][0])  # the front moved -b along N
        seen.append(round(b, 2))
        return b <= 0.2 + 1e-9, "no way into the cup's handle: the door"

    monkeypatch.setattr(cg, "feasible", feasible)
    assert cg.chair_stop(cup(), FRONT, CFG, None, N, 0.05, 0.31, log=lambda s: None) == (
        pytest.approx(0.16),
        "",
    )
    assert seen == [0.31, 0.26, 0.21, 0.16]


def test_stop_interrupts_the_cups_way_in_search(monkeypatch):
    """abb25fc (snorlax 12-09): a Stop waited 34 s for chair_stop's search to end; every depth it
    tries polls the checkpoint first."""
    seen = []

    class Stopped(Exception):
        pass

    def feasible(item, front, cfg, above, urdf=None, libs=None, log=None):
        seen.append(front["origin"][0])
        return False, "no way into the cup's handle: the door"

    def checkpoint():
        if len(seen) >= 2:
            raise Stopped

    monkeypatch.setattr(cg, "feasible", feasible)
    with pytest.raises(Stopped):
        cg.chair_stop(cup(), FRONT, CFG, None, N, 0.05, 0.31, log=lambda s: None,
                      checkpoint=checkpoint)  # fmt: skip
    assert len(seen) == 2  # of 6 depths and 2 x 2 shifted tries


def test_no_way_in_at_any_depth_is_refused_with_how_far_to_move_the_cup(monkeypatch):
    def feasible(item, front, cfg, above, urdf=None, libs=None, log=None):
        lateral = float(to_front(front, np.asarray(item.center))[1])  # + left
        return lateral <= -0.10 + 1e-9, "no way into the cup's handle: the door"

    monkeypatch.setattr(cg, "feasible", feasible)
    b, why = cg.chair_stop(cup(lateral=-0.06), FRONT, CFG, None, N, 0.05, 0.31, log=print)
    assert b is None and why.endswith("(the chair 5-31 cm in): move the cup 4 cm to the right")
    assert (
        bf.refusal_note(f"the grab can't reach it: {why}; room") == "Move the cup 4 cm to the right"
    )


def test_the_panel_names_the_real_reason():
    """Twin 12-08: the arm's forearm link in the fridge's door read "Can't reach without passing
    over your arm"."""
    door = (
        "no way into the cup's handle: arm shape 2: the way in: arm_forearm_link vs "
        "fridge_peering_door clearance -66.000 mm below 10.000 mm"
    )
    assert bf.refusal_note(door) == (
        "Can't reach past the fridge's door. Open the door wider or drive a little right"
    )
    user = "arm_bracelet_link 3.0 cm from the user's forearm (needs 5.0 cm: ...)"
    assert bf.refusal_note(user) == "Can't reach without passing over your arm"
    assert bf.refusal_note("2.0 cm from arm_forearm_link vs forearm/0") == (
        "Can't reach without passing over your arm"
    )
    near_you = "arm_half_arm_1_link 4.2 cm from person/lap (needs 10 cm)"
    assert bf.refusal_note(near_you) == "Can't reach without coming too close to you"
    turn = (
        "turn the cup about 10 deg clockwise (seen from above) so its handle points left: its "
        "opening is turned +45 deg from facing the arm"
    )
    assert bf.refusal_note(turn) == (
        "Turn the cup about 10 deg clockwise (seen from above) so its handle points left"
    )
    assert bf.refusal_note("the pre-grasp IK failed") == ""


# ------------------------------------------------------------------ 12-09's cuts


def straight_pm():
    """place_motion's pose_lengths and Refused on a point arm (the tool at the first three)."""
    return types.SimpleNamespace(
        Refused=type("Refused", (Exception,), {}),
        pose_lengths=lambda m, qs: list(
            np.linalg.norm(np.diff(np.asarray(qs, float)[:, :3], axis=0), axis=1)
        ),
    )


@pytest.mark.parametrize("L, mps", [(0.066, 0.010), (0.067, 0.04), (0.02, 0.08), (0.06, 0.10)])
def test_a_line_cruises_at_its_speed_never_slower_than_the_minimum_jerk(L, mps):
    pm = straight_pm()
    qs = [np.r_[0.0, 0.0, z, np.zeros(4)] for z in np.linspace(0.0, L, int(L / 0.001) + 1)]
    plan = cg.cruise_plan(pm, None, qs, mps)
    T, mj = float(plan.t[-1]), 1.875 * L / mps
    v = np.diff(np.asarray(plan.q)[:, 2]) / np.diff(plan.t)
    assert float(np.max(v)) <= mps * (1 + 1e-9)  # the peak is drinking's speed, no more
    assert T <= mj + 1e-9 and np.allclose(plan.q, qs)  # the checked waypoints, faster
    a = max(1.642 * mps**2 / L, cg.LINE_ACCEL_MPS2)
    vp = min(mps, np.sqrt(a * L))
    assert T == pytest.approx(L / vp + vp / a, rel=1e-6)
    assert np.allclose(plan.qd[[0, -1]], 0.0)


def test_the_slow_part_of_the_way_in_takes_about_its_length_over_its_speed():
    """The insert's guarded part (6.6 cm at approach_mps 0.010): 6.7 s, the minimum-jerk 12.4."""
    qs = [np.r_[0.0, 0.0, z, np.zeros(4)] for z in np.linspace(0.0, 0.066, 67)]
    assert cg.cruise_plan(straight_pm(), None, qs, 0.010).t[-1] == pytest.approx(6.7, abs=0.01)


def test_a_few_cm_to_pre_is_a_checked_joint_line_not_cuRobo(monkeypatch):
    go, arm, libs, _, _ = run_cup(execute=False)  # (the pick itself: test_cup_grab_drinking)
    monkeypatch.setattr(libs.pm.Model_cls, "at", 0.02)  # pre 0.02 rad from the arm's zeros
    go()
    assert arm.events == []  # no cuRobo
    names = [c[0] for c in libs.pm.checked if c != "closed"]
    assert "to in front of the handle (a joint line)" in names
    assert "to in front of the handle (a joint line) (the cup)" in names


def test_the_nominal_handles_shapes_seed_the_ik_and_the_full_search_waits(monkeypatch):
    go, arm, libs, _, _ = run_cup(execute=False)
    calls = []
    real = libs.pm.Model_cls.ik

    def ik(self, p, quat, seed, restarts=0):
        calls.append(np.asarray(seed, float))
        return real(self, p, quat, seed, restarts)

    monkeypatch.setattr(libs.pm.Model_cls, "ik", ik)
    prep = cg.Prep(None, [np.full(7, 0.5), np.full(7, -0.5)], [], 1.0)
    orig = cg.grab_cup
    monkeypatch.setattr(cg, "grab_cup", lambda *a, **k: orig(*a, **{**k, "prep": lambda: prep}))
    out = go()
    assert out["executed"] is False
    assert len(calls) == 3  # the arm's joints and the two shapes: no drinking seeds, no draws
