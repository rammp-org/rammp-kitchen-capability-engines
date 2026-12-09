"""scan_mode "lookat": the look-at orientation (poses.look_at), and the run with fake arm, TF and
scanner: one arm move before navigation, none while navigating, none for Grab with grab_execute
false, and exit by the look-at trajectory in reverse."""

import sys
import types
from dataclasses import dataclass, field

import numpy as np
import pytest
from fridge_peering_mode import items as itm
from fridge_peering_mode import pan, poses
from fridge_peering_mode import shelf_view as sv

# arm_views imports the arm's module and the engine's error: stubbed when not installed
for _name, _attrs in (
    (
        "rammp_arm",
        dict(
            FRAME="arm_mount",
            TOOL_Z=0.0,
            GO_TO_SPEED_SCALE=0.3,
            JOINTS=[f"arm_joint_{i}" for i in range(1, 8)],
            CONTINUOUS=[0, 2, 4, 6],
        ),
    ),
    (
        "capability_engine",
        dict(
            EngineError=type(
                "EngineError",
                (Exception,),
                {
                    "__init__": lambda self, code, msg, recoverable=True: Exception.__init__(
                        self, msg
                    )
                },
            )
        ),
    ),
    ("rclpy", {}),
    ("rclpy.time", dict(Time=lambda *a, **k: None)),
    ("tf2_ros", dict(TransformException=type("TransformException", (Exception,), {}))),
):
    if _name not in sys.modules:
        _m = types.ModuleType(_name)
        _m.__dict__.update(_attrs)
        sys.modules[_name] = _m

from fridge_peering_mode import arm_views as av  # noqa: E402
from test_shelf_view import CAN, CUP, FOOD1, FOOD2, FRONT, FakeIo  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])


# ------------------------------------------------------------------ the orientation


@pytest.mark.parametrize(
    "p, target",
    [
        ((0.3, 0.0, 0.5), (0.8, 0.0, 0.3)),
        ((0.2, 0.3, 0.9), (0.9, -0.2, 0.1)),
        ((0.5, -0.4, 0.2), (0.6, 0.5, 0.6)),
    ],
)
def test_look_at_points_the_optical_axis_at_the_target_upright(p, target):
    p, target = np.array(p), np.array(target)
    R = poses.look_at(p, target, UP)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.linalg.det(R) == pytest.approx(1.0)
    d = (target - p) / np.linalg.norm(target - p)
    assert np.allclose(R[:, 2], d)  # the optical axis hits the target
    assert abs(R[:, 0] @ UP) < 1e-9  # image right is level
    assert R[:, 1] @ UP < 0  # image down is down: upright
    # the target projects to the image's centre
    t_cam = R.T @ (target - p)
    assert t_cam[2] > 0 and np.allclose(t_cam[:2], 0.0, atol=1e-9)


def test_look_at_refuses_straight_down():
    with pytest.raises(ValueError):
        poses.look_at((0, 0, 1), (0, 0, 0), UP)


def test_candidates_start_with_no_shift_and_stay_within_the_max():
    p0, target = np.array([0.3, 0.0, 0.5]), np.array([0.8, 0.0, 0.3])
    c = poses.lookat_candidates(p0, target, UP, 0.10)
    assert np.allclose(c[0], p0)
    assert all(np.linalg.norm(q - p0) <= 0.10 + 1e-9 for q in c)
    assert np.allclose(c[1], p0 + [-0.05, 0, 0])  # first shift: back from the target, level
    assert poses.lookat_candidates(p0, target, UP, 0.0) == [pytest.approx(p0)]


# ------------------------------------------------------------------ the run, with fakes


@dataclass
class Plan:
    success: bool
    message: str
    t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    q: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))
    qd: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))
    planning_time: float = 0.0


Q0 = np.array([0.0, 0.3, 0.0, 1.6, 0.0, 0.8, 0.0])
CONT = [0, 2, 4, 6]  # J1, J3, J5, J7
HOME = np.array([0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785])  # presets.home
P0 = np.array([0.3, 0.0, 0.5])  # the camera at the start, level, looking along +x
LEVEL = np.column_stack([[0, -1.0, 0], [0, 0, -1.0], [1.0, 0, 0]])


class FakeArm:
    """No kinematics: a planned goal's joints map to its tool (= camera) pose. `turns`: the joint
    turn (rad) of each plan_to_pose in turn (then 0.2)."""

    def __init__(self, turns=(), joint=5, wrap=False):
        self.q, self.T = Q0.copy(), _T(LEVEL, P0)
        self.turns, self.poses, self.events, self.last_error = list(turns), {}, [], ""
        self.joint, self.wrap = joint, wrap  # the joint a plan_to_pose turns; read wrapped

    def raw_joints(self):
        q = self.q.copy()
        if self.wrap:  # as the real driver reports the continuous joints: in (-pi, pi]
            q[CONT] = (q[CONT] + np.pi) % (2 * np.pi) - np.pi
        return q

    def get_state(self):
        return {}

    def _plan(self, start, q_goal):
        start = np.asarray(start, float)
        return Plan(
            True,
            "",
            np.array([0.0, 0.5, 1.0]),
            np.array([start, (start + q_goal) / 2, q_goal]),
            np.ones((3, 7)) * 0.1,
        )

    def plan_to_pose(self, pos, quat, start):
        turn = self.turns.pop(0) if self.turns else 0.2
        q = np.asarray(start, float).copy()
        q[self.joint] += turn
        self.poses[tuple(np.round(q, 6))] = av.geo.transform_from_pq(pos, quat)
        self.events.append(("plan_pose", turn))
        return self._plan(start, q)

    def plan_to_joints(self, q_goal, start):
        self.events.append(("plan_joints",))
        return self._plan(start, np.asarray(q_goal, float))

    def execute_joint_trajectory(self, names, points, speed_scale=1.0, feedback=None, **kw):
        points = list(points)
        assert av.joint_distance(points[0][1], self.q) < 0.03, "not from the arm's joints"
        assert av.path_turn([p[1] for p in points]) <= np.pi, "a joint turns past half a turn"
        ts = [p[0] for p in points]
        assert ts[0] == 0.0 and all(b > a for a, b in zip(ts, ts[1:], strict=False))
        self.events.append(
            ("execute", speed_scale, np.array(points[0][1]), np.array(points[-1][1]))
        )
        self.q = np.asarray(points[-1][1], float).copy()
        self.T = self.poses.get(tuple(np.round(self.q, 6)), _T(LEVEL, P0))
        return types.SimpleNamespace(error_code=0, error_string="")

    def go_to_preset(self, name):
        self.events.append(("preset", name))
        self.q, self.T = HOME.copy(), _T(LEVEL, P0)  # the driver's preset: HOME
        return True

    def executes(self):
        return [e for e in self.events if e[0] == "execute"]


def _T(R, p):
    return av.geo.make_transform(R, p)


class FakeTF:
    def __init__(self, arm):
        self.arm = arm

    def lookup_transform(self, target, source, _t):
        T = np.eye(4) if source != "cam" or target != "arm_mount" else self.arm.T
        q, p = av.geo.matrix_to_quat(T[:3, :3]), T[:3, 3]
        return types.SimpleNamespace(
            transform=types.SimpleNamespace(
                translation=types.SimpleNamespace(x=p[0], y=p[1], z=p[2]),
                rotation=types.SimpleNamespace(x=q[0], y=q[1], z=q[2], w=q[3]),
            )
        )


K = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])


class FakeScanner:
    merge_m, topics = 0.05, ("depth", "info")

    def __init__(self, arm):
        self.arm, self.calls = arm, 0

    def camera(self):
        return K, 640, 480

    def detect_parts(self):
        self.calls += 1
        still = pan.Still(None, av.geo.invert_transform(self.arm.T), K, 640, 480, 0)
        return [FOOD1, CAN, FOOD2, CUP], [], "", still


class Log:
    def __init__(self):
        self.lines = []

    def info(self, m):
        self.lines.append(m)

    warning = info


class Ctx:
    def checkpoint(self):
        pass

    def progress(self, *a):
        pass


CFG = dict(
    driver_ee_frame="ee",
    camera_frame="cam",
    static_tf_timeout_s=1.0,
    scan_overview_standoffs_m=[0.5],
    scan_overview_span_m=0.5,
    scan_overview_inset_m=0.05,
    scan_overview_down=0.5,
    scan_heights=[0.3],
    scan_across=0.5,
    scan_standoffs_m=[0.2],
    scan_height_offsets_m=[0.0],
    scan_settle_s=0.0,
    grab_standoff_m=0.3,
    home_preset="home",
    unwind_limits=False,
    unwind_extra_rad=0.05,
    unwind_max_rad=0.25,
    pan_max_zoom=3.0,
    pan_margin=0.05,
    scan_mode="lookat",
    lookat_max_shift_m=0.10,
    lookat_speed=0.5,
    lookat_max_joint_deg=90.0,
    grab_execute=False,
    home_joints_rad=[0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785],
    home_tol_deg=2.0,
)
TARGET = np.array([0.8, 0.0, 0.3])


def views(arm, **cfg):
    log = Log()
    engine = types.SimpleNamespace(arm=arm, get_logger=lambda: log)
    v = av.PanViews(
        engine,
        Ctx(),
        {**CFG, **cfg},
        FRONT,
        FakeScanner(arm),
        None,
        FakeTF(arm),
        lambda: None,
        lookat_target=(TARGET, "test"),
    )
    return v


def run(arm, buttons, **cfg):
    v = views(arm, **cfg)
    io = FakeIo(buttons=buttons)
    calls = {}
    scan = v.scan

    def counted_scan():
        out = scan()
        calls["after_scan"] = len(arm.executes())
        return out

    v.scan = counted_scan
    out = sv.ShelfView(v, io, sv.Settings(redetect=False)).run()
    return v, io, out, calls


def test_lookat_grab_planned_moves_the_arm_once():
    arm = FakeArm()
    v, io, out, calls = run(arm, [(1.0, sv.GRAB)])
    assert calls["after_scan"] == 1  # the look-at, and nothing else before navigation
    assert len(arm.executes()) == 1  # none while navigating, none for the grab
    assert v._scanner.calls == 1  # one SAM 3 detect
    assert out["ended"] == "grab" and out["grab"]["executed"] is False
    assert [e[0] for e in arm.events].count("plan_pose") == 2  # the look-at, the grab (planned)
    assert io.screens[-1][1].panel == sv.GRAB_PLANNED
    assert not [e for e in arm.events if e[0] == "preset"]
    # the look-at turned the camera to the target, from where it was, at half the go_to speed
    ex = arm.executes()[0]
    assert ex[1] == pytest.approx(0.5 * 0.3)
    R, p = arm.T[:3, :3], arm.T[:3, 3]
    assert np.allclose(p, P0)
    assert np.allclose(R[:, 2], (TARGET - P0) / np.linalg.norm(TARGET - P0))


def test_lookat_exit_runs_the_look_at_in_reverse_then_on_to_home():
    # shelf view started at Q0, not home: the reverse goes back there, then the home preset
    arm = FakeArm()
    v, _, out, calls = run(arm, [(1.0, sv.EXIT)])
    assert out["ended"] == "exit" and calls["after_scan"] == 1
    there, back = arm.executes()
    assert np.allclose(back[2], there[3]) and np.allclose(back[3], Q0)  # reversed, to the start
    assert back[1] == pytest.approx(there[1])
    assert "plan_joints" not in [e[0] for e in arm.events]
    assert arm.events[-1] == ("preset", "home") and np.allclose(arm.q, HOME)
    assert any("largest joint 0.00 deg from home" in m for m in v._log.lines)


def test_lookat_exit_from_home_is_the_reverse_alone():
    arm = FakeArm()
    arm.q = HOME.copy()  # shelf view started at home
    v, _, out, _ = run(arm, [(1.0, sv.EXIT)])
    assert out["ended"] == "exit"
    assert not [e for e in arm.events if e[0] == "preset"] and len(arm.executes()) == 2
    assert np.allclose(arm.q, HOME)
    assert any("it started at home" in m for m in v._log.lines)


def test_lookat_exit_without_home_joints_always_ends_at_the_preset():
    arm = FakeArm()
    arm.q = HOME.copy()
    run(arm, [(1.0, sv.EXIT)], home_joints_rad=[])
    assert arm.events[-1] == ("preset", "home")


def test_joint_distance_wraps():
    a = np.zeros(7)
    b = np.zeros(7)
    b[2] = 2 * np.pi - 0.01  # a continuous joint a turn round
    assert av.joint_distance(a, b) == pytest.approx(0.01)
    b[4] = 0.05
    assert av.joint_distance(a, b) == pytest.approx(0.05)
    b[3] = 2 * np.pi - 0.01  # J4 is not continuous: not wrapped
    assert av.joint_distance(a, b) == pytest.approx(2 * np.pi - 0.01)


def test_lookat_exit_with_j3_read_wrapped_reverses_and_ends_at_home():
    # the 12-08 case: from home the look-at turns J3 3.12 -> 3.52, which the driver reads -2.76
    arm = FakeArm(turns=[0.4], joint=2, wrap=True)
    arm.q = HOME.copy()
    v, _, out, _ = run(arm, [(1.0, sv.EXIT)])
    assert out["ended"] == "exit"
    there, back = arm.executes()
    assert there[3][2] == pytest.approx(HOME[2] + 0.4)  # read as -2.76
    assert back[2][2] == pytest.approx(HOME[2] + 0.4 - 2 * np.pi)  # from the wrapped reading
    assert back[3][2] == pytest.approx(HOME[2] - 2 * np.pi)  # 0.4 rad back, not a turn round
    assert not [e for e in arm.events if e[0] in ("preset", "plan_joints")]
    assert av.joint_distance(arm.raw_joints(), HOME) == pytest.approx(0.0, abs=1e-9)
    assert any("it started at home" in m for m in v._log.lines)


def test_no_move_turns_a_joint_past_half_a_turn():
    arm = FakeArm()
    v = views(arm)
    q1 = Q0.copy()
    q1[2] += 2 * np.pi  # the same pose a whole turn round
    plan = arm._plan(Q0, q1)
    with pytest.raises(Exception, match="would turn 360 deg"):
        v._execute(plan, "test")
    ok, why = av.smooth_joint_move(arm, Q0, q1)
    assert not ok and "would turn 360 deg" in why
    assert not arm.executes()


def test_lookat_rejects_a_plan_turning_a_joint_too_far():
    arm = FakeArm(turns=[2.0])  # the pure rotation flips a joint 115 deg: rejected
    v, _, out, _ = run(arm, [(1.0, sv.EXIT)])
    assert [e[1] for e in arm.events if e[0] == "plan_pose"][:2] == [2.0, 0.2]
    assert any("rejected" in m for m in v._log.lines)
    assert np.linalg.norm(arm.executes()[0][3] - Q0) == pytest.approx(0.2)


def _rev(q_end):
    return Plan(True, "", np.array([0.0, 1.0]), np.array([q_end, Q0]), np.zeros((2, 7)))


@pytest.mark.parametrize(
    "deg, route", [(0.0, "reverse"), (2.9, "reverse"), (3.1, "preset"), (20.0, "preset")]
)
def test_home_route_reverses_within_the_tolerance(deg, route):
    q_end = Q0 + 0.2
    q_now = q_end.copy()
    q_now[2] += np.radians(deg)
    got, off = av.home_route(q_now, _rev(q_end), np.radians(3.0))
    assert got == route and off == pytest.approx(np.radians(deg))
    assert av.home_route(q_now, None, np.radians(3.0))[0] == "preset"


@pytest.mark.parametrize("turns", [-1, 1])
def test_same_turn_matches_a_wrapped_reading(turns):
    # J3 ends past pi in the plan; /joint_states reports it a whole turn away (wrapped)
    q_end = Q0 + 0.2
    q_end[2] = np.pi + 0.38
    q_now = q_end.copy()
    q_now[2] -= 2 * np.pi * turns
    q_now[3] += np.radians(1.5)  # J4 is not continuous: left as it is
    rev = av.same_turn(_rev(q_end), q_now)
    got, off = av.home_route(q_now, rev, np.radians(3.0))
    assert got == "reverse" and off == pytest.approx(np.radians(1.5))
    assert rev.q[-1][2] == pytest.approx(Q0[2] - 2 * np.pi * turns)  # the whole path moved with it
    assert av.home_route(q_now, _rev(q_end), np.radians(3.0))[0] == "preset"  # unshifted: 360 deg
    assert av.same_turn(None, q_now) is None


def test_home_settled_off_the_end_moves_onto_it_then_reverses():
    arm = FakeArm()
    arm.q = HOME.copy()  # started at home: the reverse is the whole way back
    v = views(arm)
    v.scan()
    end = arm.q.copy()
    arm.q = arm.q + np.radians(1.0)  # settled a little after the move
    v.home()
    kinds = [e[0] for e in arm.events]
    assert kinds[-3:] == ["plan_joints", "execute", "execute"]  # onto the end, then reversed
    assert np.allclose(arm.executes()[-2][3], end) and np.allclose(arm.executes()[-1][3], HOME)
    assert "preset" not in kinds


def test_home_far_off_the_end_goes_to_the_preset():
    arm = FakeArm()
    v = views(arm)
    v.scan()
    arm.q = arm.q + 0.1  # 5.7 deg: moved since
    n = len(arm.executes())
    v.home()
    assert arm.events[-1] == ("preset", "home") and len(arm.executes()) == n


def test_home_preset_failing_backs_off_and_retries():
    arm = FakeArm()
    v = views(arm)
    v.scan()
    arm.q = arm.q + 0.1
    answers = [False, True]
    arm.go_to_preset = lambda name: arm.events.append(("preset", name)) or answers.pop(0)
    v.home()
    kinds = [e[0] for e in arm.events]
    assert kinds[-4:] == ["preset", "plan_pose", "execute", "preset"]
    lines = " | ".join(v._log.lines)
    assert "attempt 1" in lines and "backing the camera off 0.10 m" in lines
    assert "attempt 2" in lines


def test_reverse_plan():
    p = Plan(
        True,
        "",
        np.array([0.0, 0.4, 1.0]),
        np.array([[0.0] * 7, [0.5] * 7, [1.0] * 7]),
        np.array([[0.0] * 7, [1.0] * 7, [0.0] * 7]),
    )
    r = av.reverse_plan(p)
    assert np.allclose(r.t, [0.0, 0.6, 1.0])
    assert np.allclose(r.q[:, 0], [1.0, 0.5, 0.0]) and np.allclose(r.qd[1], -1.0)
    assert av.reverse_plan(None) is None and av.reverse_plan(Plan(False, "x")) is None


def test_duplicate_sam3_detections_are_covered_not_items():
    labels = np.zeros((480, 640), dtype=np.uint16)
    labels[200:280, 300:340] = 1
    labels[100:150, 500:560] = 3
    dets = [
        (1, "cup", 0.9, (300, 200, 340, 280)),
        (2, "cup", 0.6, (302, 201, 340, 280)),  # "mug" on the same cup: no pixels left
        (3, "can", 0.5, (500, 100, 560, 150)),
        (4, "can", 0.4, (501, 100, 560, 151)),  # pixels left but the same box
    ]
    kept, covered = itm.drop_covered(dets, labels)
    assert [d[0] for d in kept] == [1, 3] and sorted(d[0] for d in covered) == [2, 4]
    depth = np.full((480, 640), 0.45)
    _, notes = itm.items_from_masks(
        labels, [dets[1]], depth, K, np.eye(4), FRONT, erode_px=0, z_range=(0.1, 1.2), stamp_ns=0
    )
    assert notes == []  # no "0 depth points" for it


def test_lookat_target_source():
    lookat_from = poses.lookat_from
    assert lookat_from("auto", True) == "front"
    assert lookat_from("auto", False) == "orchestrator"
    assert lookat_from("front", False) == "front"
    assert lookat_from("orchestrator", True) == "orchestrator"
    assert lookat_from("ahead", False) == "ahead" and lookat_from("ahead", True) == "ahead"


class FakeTwitch:
    def __init__(self, arm):
        self.arm, self.aimed = arm, []

    def aim(self, item_id):
        self.aimed.append(item_id)

    def centre(self):
        self.arm.events.append(("centre",))

    def stop(self):
        self.arm.events.append(("stop",))


def test_pan_twitch_aims_each_selection_and_exit_centres_before_the_reverse():
    arm = FakeArm()
    v = views(arm, pan_twitch=True)
    fake = FakeTwitch(arm)
    v._twitch_prepare = lambda items: setattr(v, "_twitch", fake)
    io = FakeIo(buttons=[(1.0, sv.EXIT)])
    out = sv.ShelfView(v, io, sv.Settings(redetect=False)).run()
    assert out["ended"] == "exit" and fake.aimed  # the selection shown was aimed at
    kinds = [e[0] for e in arm.events]
    assert kinds.index("centre") < len(kinds) - 1 - kinds[::-1].index("execute")  # then reverse
    assert v._twitch is None
    v.close()  # nothing left to stop


def test_lookat_without_an_arm_model_plans_as_before():
    arm = FakeArm()  # no robot_description: no Level, plan_to_pose as before
    v, _, out, _ = run(arm, [(1.0, sv.EXIT)], lookat_level=True, pan_twitch=True)
    assert out["ended"] == "exit" and v._level is None and v._twitch is None
    assert any("no arm model" in m for m in v._log.lines)


def test_the_measured_back_wall_is_used_past_2_cm_capped_at_8_cm():
    from fridge_peering_mode.arm_views import apply_back_wall

    class Log:
        def __init__(self):
            self.lines = []

        def info(self, m):
            self.lines.append(m)

        warning = info

    cfg = {"obstacle_body_depth_m": 0.3683, "obstacle_wall_m": 0.02}
    inner = 0.3483
    log = Log()
    near = apply_back_wall(cfg, (inner + 0.015, 900, ""), log)
    assert near["obstacle_body_depth_m"] == cfg["obstacle_body_depth_m"]
    assert (
        near["back_wall_measured_m"] == pytest.approx(inner + 0.015)
        and "model kept" in log.lines[-1]
    )
    deeper = apply_back_wall(cfg, (inner + 0.05, 900, ""), log)
    assert deeper["obstacle_body_depth_m"] == pytest.approx(0.3683 + 0.05)
    far = apply_back_wall(cfg, (inner + 0.20, 900, ""), log)
    assert (
        far["obstacle_body_depth_m"] == pytest.approx(0.3683 + 0.08) and "capped" in log.lines[-1]
    )
    shallow = apply_back_wall(cfg, (inner - 0.04, 900, ""), log)
    assert shallow["obstacle_body_depth_m"] == pytest.approx(0.3683 - 0.04)
    assert apply_back_wall(cfg, (None, 3, "too few"), log) is cfg and cfg == {
        "obstacle_body_depth_m": 0.3683, "obstacle_wall_m": 0.02,
    }  # fmt: skip


def test_the_look_at_runs_with_its_largest_joint_at_lookat_joint_speed_rad_s():
    plan = types.SimpleNamespace(
        t=np.linspace(0.0, 4.0, 41), q=np.outer(np.linspace(0.0, 1.0, 41), np.full(7, 0.4))
    )
    arm = types.SimpleNamespace()
    v = views(arm, lookat_joint_speed_rad_s=0.6)
    scale = v._lookat_run_scale(plan)  # the plan peaks at 0.1 rad/s at scale 1
    assert scale == pytest.approx(1.0)  # capped at the driver's 1.0: the plan's own limits
    v = views(arm, lookat_joint_speed_rad_s=0.05)
    assert v._lookat_run_scale(plan) == pytest.approx(0.5)
    assert any("lookat_joint_speed_rad_s 0.05" in m for m in v._log.lines)
    v = views(arm, lookat_joint_speed_rad_s=0.0)  # off: lookat_speed's scale, as before
    assert v._lookat_run_scale(plan) == pytest.approx(v._lookat_speed_scale())
