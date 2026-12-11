r"""cup_grab's pick on the REAL rammp_drinking (40697ba) and rammp_feeding (8b2d7f0): drinking's own
steps (actions._insert, _open_in_handle, _seat, _reseat, _seat_fail, out_of_handle, check_held,
pick_up's hold loop) driving a stand-in arm through cup_grab's _DrinkArm, _Force and _grip. The arm
is a point: its joints' first three are the tool's position (the orientation drinking's level
grasp), each line run point by point with its motion monitor polled; the gripper stops where the
test says when opened in the handle; /ee_state reads the force the test puts on the tool.
Skipped unless rammp_drinking and rammp_feeding import (pure Python; no ROS). From the repo root,
the two sources unpacked from the Dockerfile's archives into $LIBS:

    PYTHONPATH=$LIBS/rammp-drinking:$LIBS/rammp-feeding uv run --no-project --with numpy \
      --with pytest --with opencv-python-headless --with pyyaml --with scipy --with pillow \
      python3 -m pytest -q capabilities/fridge_peering_mode/test/test_cup_grab_drinking.py
"""

import time
import types
from contextlib import contextmanager

import numpy as np
import pytest
from test_cup_grab import cup, look_at  # noqa: F401  (also the rammp_arm stub's JOINTS)
from test_shelf_grab import CFG, Ctx, World, fake_libs, near

pytest.importorskip("rammp_drinking")
pytest.importorskip("rammp_feeding")

from fridge_peering_mode import cup_grab as cg  # noqa: E402
from fridge_peering_mode import shelf_grab as sg  # noqa: E402

PEAK = 0.16  # the stand-in straight_plan's tool speed before scaling (take_out's nominal peak)
STEP = 0.001  # plan_line's step (every line a few points: a line, not a plan)


@pytest.fixture(scope="module")
def lib():
    return cg.drinking()


@pytest.fixture(autouse=True)
def quick_settle(lib):
    """drinking's hold_settle (the fingers' rest judged over 0.5 s) shortened: the stand-in's
    fingers never creep."""
    HS = lib.D().grasp.hold_settle
    old = dict(HS)
    HS["window_s"], HS["timeout_s"] = 0.05, 1.0
    yield
    HS.update(old)


class Model:
    """The tool at the joints' first three, drinking's level grasp orientation R."""

    def __init__(self, R):
        self.R = np.asarray(R, dtype=float)

    def fk(self, q, link="tool"):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.R, np.asarray(q, dtype=float)[:3]
        return T

    def ik(self, p, quat, seed, restarts=0, **kw):
        return np.r_[np.asarray(p, dtype=float), np.zeros(4)]


def motion_libs(lib, h, R, arm):
    """lib with the handle found at h, and place_motion / collision_world / take_out stand-ins for
    the point arm."""
    pm = types.SimpleNamespace(
        Refused=type("Refused", (Exception,), {}), GRIPPER_FULL_RAD=0.8, LINE_STEP_DEG=0.5,
        SUCCESSFUL=1, START_TOL_DEG=1.0, SETTLE_AFTER_S=0.0, dense=lambda qs, step: qs,
        wrap_deg=np.degrees, checked=[],
    )  # fmt: skip
    pm.Model = lambda: Model(R)

    class Checker:
        def __init__(self, model, boxes, within=None):
            self.names = [b["name"] for b in boxes]

        def close(self):
            pass

    def plan_line(model, q, delta, name="line", step=STEP):
        n = max(1, int(np.ceil(np.linalg.norm(delta) / step)))
        q = np.asarray(q, dtype=float)
        return [
            q + np.r_[k / n * np.asarray(delta, dtype=float), np.zeros(4)] for k in range(n + 1)
        ]

    def pose_lengths(model, qs):
        qs = np.asarray(qs, dtype=float)
        return list(np.linalg.norm(np.diff(qs[:, :3], axis=0), axis=1))

    pm.Checker, pm.plan_line, pm.pose_lengths = Checker, plan_line, pose_lengths
    cw = types.SimpleNamespace(InvalidGeometry=type("InvalidGeometry", (ValueError,), {}))

    def check_local_path(checker, qs, dense, step, clear_m, checkpoint, phase, fingers=()):
        pm.checked.append((phase, tuple(round(f, 3) for f in fingers)))

    cw.check_local_path = check_local_path

    def straight_plan(model, qs):
        qs = np.asarray(qs, dtype=float)
        t = np.r_[0.0, np.cumsum(pose_lengths(model, qs))] / PEAK
        return types.SimpleNamespace(q=qs, t=t, qd=np.zeros_like(qs))

    handle = types.SimpleNamespace(
        find=lambda robot, arm, out: h, grasp_poses=lib.handle.grasp_poses
    )
    return types.SimpleNamespace(
        handle=handle, checks=lib.checks, actions=lib.actions, config=lib.config, D=lib.D,
        arm=lambda look: None, pm=pm, cw=cw,
        take_out=types.SimpleNamespace(straight_plan=straight_plan),
    )  # fmt: skip


class PointArm:
    """The arm as cup_grab drives it. `opens`: where the fingers stop at each opening in the handle
    (the last one repeated); `force(T)`: the force on the tool at tool position T."""

    def __init__(self, q, opens=(0.52,), force=None):
        self.q, self.g = np.asarray(q, dtype=float), 0.0
        self.opens, self.force = list(opens), force or (lambda T: np.zeros(3))
        self.events = []

    def raw_joints(self):
        return self.q.copy()

    def plan_to_joints(self, q, start):
        qs = np.array([start, q], dtype=float)
        return types.SimpleNamespace(success=True, message="", t=np.array([0.0, 2.0]), q=qs,
                                     qd=np.zeros_like(qs))  # fmt: skip

    def execute_joint_trajectory(self, names, points, speed_scale=1.0, monitor=None, **kw):
        pts = list(points)
        start = self.q[:3].copy()
        for _t, q, _qd in pts[1:]:
            self.q = np.asarray(q, dtype=float)
            if monitor is not None:
                time.sleep(0.0015)  # (each /ee_state reading its own)
                if monitor():
                    self.events.append(("line", start, self.q[:3].copy(), peak(pts, speed_scale),
                                        "STOPPED"))  # fmt: skip
                    return types.SimpleNamespace(error_code=2, error_string="PREEMPTED")
        # the move to pre (cuRobo's plan, or cup_grab.leg's joint line): "trajectory"
        to_pre = self.label == "grab: to in front of the cup's handle"
        kind = "line" if len(pts) > 2 and not to_pre else "trajectory"
        self.events.append((kind, start, self.q[:3].copy(), peak(pts, speed_scale), bool(monitor)))
        return types.SimpleNamespace(error_code=1, error_string="")

    label = ""

    @contextmanager
    def labelled(self, kind, label, keep=False):  # move_guard.GuardedArm's
        old, self.label = self.label, label
        try:
            yield
        finally:
            self.label = old

    def gripper(self, position, timeout_s=None, force=None, *, speed=None):
        if position < 0.1:
            self.g = self.opens.pop(0) if len(self.opens) > 1 else self.opens[0]
        else:
            self.g = float(position)
        self.events.append(("gripper", round(float(position), 2), force, speed))
        return True

    def gripper_state(self):
        return types.SimpleNamespace(position=self.g, present=True)

    def ee_state(self):
        return types.SimpleNamespace(force=self.force(self.q[:3]), torque=np.zeros(3), age_s=0.0)


def staged(lib, opens=(0.52,), force=None):
    front = near(0.2)
    c = cup(front=front)
    p, R = cg.nominal_handle(c, front)
    from rammp_drinking.handle import Handle

    h = Handle(p, R, 500, 0.9, [0.13, 0.09])
    P = lib.handle.grasp_poses(h)
    start = np.r_[P["pre"][0] + [0.0, 0.0, 0.05], np.zeros(4)]
    arm = PointArm(start, opens, force(h) if force else None)
    libs = motion_libs(lib, h, P["pre"][1], arm)
    logs = []
    # drinking's own poses on the handle: without the cup's float-demo offset (node.py's default)
    cfg = {**sg.PARAMS, **CFG, "grab_cup_scene_offset_m": [0.0, 0.0, 0.0]}
    kw = dict(front=front, cfg=cfg, arm=arm, ctx=Ctx(), log=logs.append,
              world=World(), execute=True, libs=fake_libs(arm), cup_libs=libs,
              look=lambda prompts, thr: (look_at(c, [], front), ""))  # fmt: skip
    return (lambda: sg.grab_selected(c, **kw)), arm, h, P, logs


def in_handle(h, T):
    """T in the handle's frame (x up, y left, z out of its face toward the arm)."""
    return np.asarray(h.R).T @ (np.asarray(T, dtype=float) - np.asarray(h.p))


def peak(pts, speed_scale):
    """The tool's fastest stretch (m/s) of points (t, q, qd) run at speed_scale (the point arm's
    tool: q's first three)."""
    t = np.array([p[0] for p in pts], dtype=float) / max(float(speed_scale), 1e-9)
    p = np.array([np.asarray(q, dtype=float)[:3] for _, q, _ in pts])
    if len(t) < 2:
        return 0.0
    return float(np.max(np.linalg.norm(np.diff(p, axis=0), axis=1) / np.maximum(np.diff(t), 1e-9)))


def lines(arm):
    """(from, to, the tool's peak speed m/s, monitored) of each straight line sent."""
    return [(e[1], e[2], e[3], e[4]) for e in arm.events if e[0] == "line"]


def grips(arm):
    return [e[1] for e in arm.events if e[0] == "gripper"]


def test_drinkings_pick_seated_at_the_first_opening(lib):
    go, arm, h, P, logs = staged(lib)
    out = go()
    assert out["lifted"] and out["seat"] == {"at": 0.52, "kind": "seated", "openings": 1,
                                             "shift_m": 0.0}  # fmt: skip
    assert [e[0] for e in arm.events] == [
        "gripper",
        "trajectory",
        "line",
        "line",
        "gripper",
        "line",
    ]
    assert arm.events[0][1:] == (0.9, 0.2, 0.2)  # closed to gripper_closed, drinking's force, speed
    assert arm.events[4][1:] == (0.0, 0.2, 0.2)  # opened slowly and softly: open_force, open_speed
    fast, slow, lift = lines(arm)
    # pre: 14.5 cm in front of the window, 3.4 cm over its centre, 6.7 mm left
    assert in_handle(h, fast[0]) == pytest.approx([0.0343, 0.0067, 0.145], abs=1e-6)
    # fast (0.04, unguarded) until the closed fingertips (48 mm past the tool) are 30 mm off its
    # face
    assert in_handle(h, fast[1])[2] == pytest.approx(0.048 + 0.030, abs=1e-6)
    assert fast[2] == pytest.approx(0.04) and fast[3] is False
    # then at Snorlax's approach_mps 0.010 under the force guard, to inside_top (12 mm off the face)
    assert in_handle(h, slow[1]) == pytest.approx([0.0343, 0.0067, 0.012], abs=1e-6)
    assert slow[2] == pytest.approx(0.010) and slow[3] is True
    # straight up grab_cup_lift_m at drinking's lift_mps
    assert lift[1] - lift[0] == pytest.approx([0.0, 0.0, 0.02], abs=1e-6)
    assert lift[2] == pytest.approx(0.08)
    assert any("the fingers stopped at 0.52" in m for m in logs)  # drinking's own log lines


def test_a_flank_is_jiggled_in_place_as_drinking_does(lib):
    go, arm, *_ = staged(lib, opens=(0.58, 0.52))
    out = go()
    assert out["seat"]["kind"] == "seated" and out["seat"]["openings"] == 2
    assert grips(arm) == [0.9, 0.0, 0.9, 0.0]  # opened, closed and opened again in place
    assert len(lines(arm)) == 3  # no move between the openings


def test_still_on_a_flank_after_three_jiggles_it_reseats_4_mm_deeper(lib):
    go, arm, h, P, _ = staged(lib, opens=(0.58, 0.58, 0.58, 0.58, 0.52))
    out = go()
    assert out["seat"] == {"at": 0.52, "kind": "seated", "openings": 5, "shift_m": 0.004}
    _fast, slow, reseat, lift = lines(arm)
    assert in_handle(h, reseat[1]) - in_handle(h, slow[1]) == pytest.approx(
        [0, 0, -0.004], abs=1e-6
    )
    assert reseat[3] is True  # under the insert's force guard
    assert grips(arm) == [0.9, *[0.0, 0.9] * 4, 0.0]


def test_never_seated_closes_backs_out_to_pre_and_fails(lib):
    go, arm, h, P, _ = staged(lib, opens=(0.62,))
    with pytest.raises(
        sg.GrabFailed, match=r"not seated in the handle \(flank\) after 12 openings"
    ):
        go()
    assert grips(arm)[-1] == 0.9  # closed again
    shifts = [in_handle(h, e[1])[2] for e in lines(arm)[2:-1]]
    assert shifts == pytest.approx([0.008, 0.004])  # 4 mm deeper twice: max_tries 3, max_shift 8
    last = lines(arm)[-1]  # back out at approach_fast_mps to the re-seated handle's pre
    assert in_handle(h, last[1]) == pytest.approx([0.0343, 0.0067, 0.145 - 0.008], abs=1e-6)
    assert last[2] == pytest.approx(0.04)


def test_the_handle_met_on_the_way_in_stops_and_backs_out(lib):
    def force(h):
        z = np.asarray(h.R)[:, 2]

        def f(T):  # the handle pushing back (out of its face) once the tool is 30 mm off it
            return 3.0 * z if in_handle(h, T)[2] < 0.030 else np.zeros(3)

        return f

    go, arm, h, P, _ = staged(lib, force=force)
    with pytest.raises(sg.GrabFailed, match="the fingers met the handle on the way in"):
        go()
    stopped = [e for e in arm.events if e[-1] == "STOPPED"]
    assert len(stopped) == 1 and in_handle(h, stopped[0][2])[2] < 0.030
    assert in_handle(h, arm.q[:3]) == pytest.approx([0.0343, 0.0067, 0.145], abs=1e-6)  # pre
    assert grips(arm) == [0.9]  # never opened


def test_fingers_opened_fully_with_nothing_on_them_missed(lib):
    go, arm, h, *_ = staged(lib, opens=(0.0,))
    with pytest.raises(sg.GrabFailed, match="missed the handle: the fingers opened fully"):
        go()
    assert grips(arm) == [0.9, 0.0, 0.9]
    assert in_handle(h, arm.q[:3])[2] == pytest.approx(0.145, abs=1e-6)
