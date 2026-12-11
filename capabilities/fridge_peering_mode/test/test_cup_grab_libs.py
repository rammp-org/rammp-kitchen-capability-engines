r"""cup_grab on the REAL rammp_drinking (40697ba, its rammp_feeding 8b2d7f0) and microwave_grab,
offline: the drinking task's handle finder on a rendered handle (its window 107 x 64 mm, facing
the camera from the last look), and the grasp planned on gen_1_5's arm model with a fake arm
(cuRobo's plan its start and goal, execute jumps to the end, the gripper stops at the seat when
opened, the body check body_layers'). Skipped unless rammp_drinking, microwave_grab, OpenCV and
FPM_GRAB_URDF are there. From the repo root, the two sources unpacked from the Dockerfile's
archives into $LIBS/rammp-drinking and $LIBS/rammp-feeding:

    C=/repo/capabilities; P=/repo/capability_engine:$C/fridge_peering_mode
    P=$P:$C/fridge_peering_mode/test:$C/microwave_grab:$C/grab_container
    P=$P:/libs/rammp-drinking:/libs/rammp-feeding
    docker run --rm -e HOME=/tmp -e PYTHONPATH=$P \
      -e FPM_GRAB_URDF=$C/fridge_peering_mode/test/gen_1_5_arm.urdf \
      -v $PWD:/repo -v $LIBS:/libs -w /repo rammp-arm-test:gs-cv2 \
      sh -c 'pip install -q --user pillow && python3 -m pytest -q \
      capabilities/fridge_peering_mode/test/test_cup_grab_libs.py'
"""

import os
import re
import types

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("rammp_drinking.handle")
pm = pytest.importorskip("microwave_grab.place_motion")
URDF = os.environ.get("FPM_GRAB_URDF", "")
if not (URDF and os.path.exists(URDF)):
    pytest.skip("needs FPM_GRAB_URDF (gen_1_5)", allow_module_level=True)

from fridge_peering_mode import cup_grab as cg  # noqa: E402
from fridge_peering_mode import shelf_grab as sg  # noqa: E402
from test_cup_grab import CAD, FLOOR, TOP, cad_cup, cup  # noqa: E402
from test_shelf_grab import CFG, FRONT, Ctx, N, World, fake_libs, near  # noqa: E402

from capability_engine import sim  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])
WIN_H, WIN_W, POST, BAR, SILL = 0.107, 0.064, 0.012, 0.017, 0.010


@pytest.fixture(scope="module")
def model():
    import rammp_arm

    tool_z = rammp_arm.TOOL_Z
    sim.reset_for_tests()
    sim.make_sim(URDF)
    yield pm.Model()
    sim.reset_for_tests()
    rammp_arm.TOOL_Z = tool_z


def render(c, front, psi=0.0, bowl=True, back=0.33, rise=0.10, cfg=None):
    """A WristLook of the cup's handle: its frame (posts POST, top bar BAR, sill SILL round the
    WIN_H x WIN_W window) flat in its plane, the window's centre where nominal_handle puts it,
    seen from `back` m in front of it and `rise` m above, looking at it; with `bowl`, a blue patch
    12 cm left of the window (21 cm from the cup's axis: the bowl). 640 x 400, f 398 (the
    OAK-D's)."""
    p, R = cg.nominal_handle(c, front, psi, cfg)
    n = np.asarray(front["normal"], float)
    o = p - back * n + rise * UP
    z = (p - o) / np.linalg.norm(p - o)
    x = np.cross(z, UP)
    x /= np.linalg.norm(x)
    Rc = np.column_stack([x, np.cross(z, x), z])
    K = np.array([[398.4, 0, 338.0], [0, 398.3, 203.2], [0, 0, 1]])
    v, u = np.mgrid[0:400, 0:640]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    d = rays @ Rc.T  # in S, per unit optical depth
    t = ((p - o) @ R[:, 2]) / (d @ R[:, 2])  # optical depth to the handle's plane
    q = (o + d * t[..., None] - p) @ R[:, :2]  # (up, left) on the plane from the window's centre
    up, left = q[..., 0], q[..., 1]
    outer = (np.abs(left) <= WIN_W / 2 + POST) & (up <= WIN_H / 2 + BAR) & (up >= -WIN_H / 2 - SILL)
    window = (np.abs(left) < WIN_W / 2) & (np.abs(up) < WIN_H / 2)
    frame = outer & ~window
    labels = np.where(frame, 1, 0).astype(np.uint16)
    depth = np.where(frame, t, 0.0)
    dets = [(1, "blue handle", 0.91, (0.0, 0.0, 1.0, 1.0))]
    if bowl:
        pb = p + 0.12 * R[:, 1] - 0.02 * UP
        pc = Rc.T @ (pb - o)
        ub, vb = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
        r0, c0 = int(vb) - 15, int(ub) - 25
        labels[r0 : r0 + 30, c0 : c0 + 50] = 2
        depth[r0 : r0 + 30, c0 : c0 + 50] = pc[2]
        dets.insert(0, (2, "blue handle", 0.95, (c0, r0, c0 + 50, r0 + 30)))  # scored higher
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rc, o
    return cg.WristLook(labels, dets, depth, K, K, T), p


def test_drinkings_finder_places_the_window_and_the_bowl_is_dropped():
    front = near(0.2)
    c = cup(front=front)
    look, p = render(c, front)
    logs = []
    h = cg.find_handle(c, front, {**sg.PARAMS, **CFG}, look, logs.append)
    assert np.linalg.norm(h.p - p) < 0.004, (h.p, p)  # the window's centre, from its top and post
    assert abs(cg.handle_turn_deg(h.R, front)) < 1.0
    assert any("not this cup's handle" in m for m in logs)  # the bowl, scored higher, dropped


def test_a_turned_handle_is_measured_and_refused_with_the_way_to_turn_it():
    front = near(0.2)
    c = cup(front=front)
    look, _ = render(c, front, psi=-20.0)
    with pytest.raises(sg.GrabRefused, match="anticlockwise"):
        cg.find_handle(c, front, {**sg.PARAMS, **CFG}, look, print)


class Arm:
    """The robot's arm as the grab sees it: cuRobo's plan a two-point joint line (its start and
    goal), execute jumps to the end, check_path the body check move_guard.GuardedArm runs
    (body_layers.check_path on the user's and the seat's boxes)."""

    def __init__(self, model, q):
        self.model, self.q, self.g, self.moves = model, np.asarray(q, float), 0.0, []

    def raw_joints(self):
        return self.q.copy()

    def robot_description(self):  # cuRobo's goal test in front of the handle (goal_check)
        return open(URDF).read()

    def get_state(self):
        return {"ee_pos": [*self.model.fk(self.q)[:3, 3], 0, 0, 0, 1]}

    def plan_to_joints(self, q, start):
        qs = np.array([start, q], float)
        t = np.array([0.0, 2.0])
        return types.SimpleNamespace(
            success=True, message="", t=t, q=qs, qd=np.gradient(qs, t, axis=0)
        )

    def check_path(self, q_path, label, kind="stream"):
        from fridge_peering_mode import body_layers
        from fridge_peering_mode.move_guard import MoveRefused

        pc = body_layers.check_path(np.asarray(q_path, float), sim.make_sim())
        if not pc.ok:
            raise MoveRefused(f"{label}: {pc.why}")

    def execute_joint_trajectory(self, names, points, **kw):
        pts = list(points)
        self.moves.append(("trajectory", len(pts)))
        self.q = np.asarray(pts[-1][1], float)
        return types.SimpleNamespace(error_code=pm.SUCCESSFUL, error_string="")

    def gripper(self, position, timeout_s=None, force=None, *, speed=None):
        self.g = 0.52 if position < 0.1 else float(position)  # opened: stops on the posts
        self.moves.append(("gripper", position))
        return True

    def gripper_state(self):
        return types.SimpleNamespace(position=self.g, present=True)

    def ee_state(self):  # drinking's force guard and checks: nothing on the tool
        return types.SimpleNamespace(force=np.zeros(3), torque=np.zeros(3), age_s=0.0)


def _start(model, c, front, cfg=None, fridge=True, at=None):
    """Where the approach leaves the arm: the tool level at drinking's pre (or `at`, a 4x4 tool
    pose), in an arm shape clear of the user (body_layers) and (`fridge`) 1 cm off the fridge and
    its door, as the approach's own checks leave it."""
    from fridge_peering_mode import body_layers
    from fridge_peering_mode.obstacles import fridge_boxes
    from scipy.spatial.transform import Rotation

    lib = cg.drinking()
    p, R = cg.nominal_handle(c, front, cfg=cfg)
    pre, Rt = lib.handle.grasp_poses(types.SimpleNamespace(p=p, R=R))["pre"]
    if at is not None:
        pre, Rt = np.asarray(at)[:3, 3], np.asarray(at)[:3, :3]
    quat = Rotation.from_matrix(Rt).as_quat()
    seed = np.radians([0, 40, 0, 110, 0, -60, 90])
    checker = pm.Checker(model, fridge_boxes(front, {**sg.PARAMS, **CFG, **(cfg or {})}))
    try:
        for q in cg.pre_candidates(model, np.asarray(pre), quat, seed, n_random=48):
            if fridge and checker.clearance(q, closed=0.72)[0] < 0.01:
                continue
            if body_layers.check_path(np.asarray([q]), sim.make_sim()).ok:
                return q
    finally:
        checker.close()
    raise AssertionError("no arm shape at drinking's pre clear of the user and the fridge")


def _grab(model, c, front, cfg, execute=True, fridge=True):
    look, _ = render(c, front, cfg=cfg)
    arm = Arm(model, _start(model, c, front, cfg, fridge))
    out = sg.grab_selected(
        c, front=front, cfg={**sg.PARAMS, **cfg}, arm=arm, ctx=Ctx(), log=print, world=World(),
        execute=execute, libs=fake_libs(arm), look=lambda prompts, thr: (look, ""),
    )  # fmt: skip
    return out, arm


def test_the_staged_cup_top_shelf_right_of_centre_door_95_is_grabbed(model):
    front = near(0.2)
    c = cup(lateral=-0.06, front=front)
    out, arm = _grab(model, c, front, CFG)
    assert out["route"] == sg.CUP and out["lifted"] and out["seat"]["kind"] == "seated"
    assert [m[0] for m in arm.moves] == [
        "gripper",  # closed (0.9)
        "trajectory",  # cuRobo's plan to pre
        "trajectory",  # drinking's fast part of the way in (0.04 m/s)
        "trajectory",  # its slow part under the force guard (0.010 m/s)
        "gripper",  # opened in the handle: stops at the seat
        "trajectory",  # the lift
    ]
    lifted = model.fk(arm.q)[:3, 3]
    assert lifted[2] == pytest.approx(out["inside"][2] + 0.02, abs=0.003)


def test_the_strategy_grabs_the_staged_cup_from_its_pre_look(model):
    """strategies/cup.py: the arm at its pre-look (an arm shape there clear of the user and the
    fridge), the handle seen from about where the wrist camera is there (0.33 m out of the window:
    the pre-look 19.5 cm out, the camera about 13 cm behind the tool point), then the grab."""
    from fridge_peering_mode.strategies import GrabEnv
    from fridge_peering_mode.strategies.cup import CupStrategy

    front = near(0.2)
    c = cup(lateral=-0.06, front=front)
    s = CupStrategy(world=World())
    cfg = {**CFG, "grab_cup_scene_offset_m": [0.0, 0.0, 0.0]}  # the staged cup, no float offset
    T = s.pre_look(c, front, cfg)
    arm = Arm(model, _start(model, c, front, cfg, at=T))
    assert np.allclose(model.fk(arm.q)[:3, 3], T[:3, 3], atol=1e-3)
    look, _ = render(c, front, back=0.33, rise=0.03)
    env = GrabEnv(wrist=lambda prompts, thr: (look, ""))
    s.warm(c, front, cfg, env)
    out = s.grasp(c, front, cfg, arm, Ctx(), print, env)
    assert out["route"] == sg.CUP and out["lifted"] and out["seat"]["kind"] == "seated"
    assert [m[0] for m in arm.moves] == ["gripper", "trajectory", "trajectory", "trajectory",
                                         "gripper", "trajectory"]  # fmt: skip


def test_the_cup_on_the_floor_with_the_door_at_95_is_refused_nothing_moved(model):
    front = near(0.2)
    c = cup(lateral=-0.06, bottom=FLOOR, front=front)
    with pytest.raises(sg.GrabRefused, match="no way into the cup's handle"):
        # no shape at pre is clear of both the user and the door: start from one clear of the user
        _grab(model, c, front, CFG, fridge=False)


def test_the_cad_cup_on_the_floor_right_of_centre_door_95_is_refused_near_a_joint_limit(model):
    """Every arm shape clear of the door passes 2.5-3.2 deg from a joint limit on its way in and
    up: drinking's arm_shape refuses under min_limit_margin_deg (8). Grabbed before 12-09, when
    the shapes' joint limits were not judged."""
    front = near(0.1)  # its grasp point 0.84 m from the arm (level)
    with pytest.raises(sg.GrabRefused, match="deg from its limit on the way"):
        _grab(model, cad_cup(front=front), front, {**CFG, **CAD})


def test_the_cad_cup_with_the_chair_further_in_is_refused_nothing_moved(model):
    front = near(0.2)  # 0.75 m: under the CAD cup's grab_cup_reach_min_m, which Grab ready keeps
    with pytest.raises(sg.GrabRefused, match="no way into the cup's handle"):
        _grab(model, cad_cup(front=front), front, {**CFG, **CAD, "grab_cup_reach_min_m": 0.6},
              fridge=False)  # fmt: skip


def test_the_cad_cup_has_no_room_on_the_top_shelf():
    front = near(0.1)
    cfg = {**sg.PARAMS, **CFG, **CAD}
    ok, why = sg.can_reach(cad_cup(bottom=TOP, front=front), front, cfg)
    assert not ok and "no room over the cup" in why


# ------------------------------------------------------------------ before the drive-in (feasible)


def test_feasible_takes_the_staged_cup_and_refuses_it_3_5_cm_right_for_curobos_goal(model):
    """Twin 12-08 (f316e0a): 3.5 cm right of centre, every shape at true size, near a joint limit
    (drinking's arm_shape) or cuRobo's spheres in the door; 6 cm right is the first that passes."""
    urdf = open(URDF).read()
    front = near(0.2)
    cfg = {**sg.PARAMS, **CFG}
    assert cg.feasible(cup(lateral=-0.06, front=front), front, cfg, None, urdf) == (True, "")
    ok, why = cg.feasible(cup(lateral=-0.035, front=front), front, cfg, None, urdf)
    assert not ok and "no way into the cup's handle" in why
    assert cg.feasible(cup(lateral=-0.035, front=front), front, cfg, None, None) == (True, "")


def test_the_chair_stops_short_of_where_the_arm_folds_into_the_door(model):
    """The twin's ride went 31 cm in; there the cup 6 cm right has no shape (the forearm in the
    door, the elbow at the user's lap); 10 cm back it has (5 cm back before 12-09: that shape
    passes within 8 deg of a joint limit, drinking's arm_shape refuses it)."""
    urdf = open(URDF).read()
    cfg = {**sg.PARAMS, **CFG}
    b, why = cg.chair_stop(cup(lateral=-0.06), FRONT, cfg, None, N, 0.0, 0.31, urdf, log=print)
    assert (b, why) == (pytest.approx(0.21), "")
    b, why = cg.chair_stop(cup(lateral=-0.035), FRONT, cfg, None, N, 0.0, 0.31, urdf, log=print)
    assert b is None and re.search(r"move the cup \d+ cm to the right$", why), why
