"""The take-out's drive-out (drive_out.py) offline: the trigger's distance, the phases with a fake chair (odometry,
commands) and a fake arm (FK), and the node's hooks (_drive_out_hooks, loaded with `ast`) against a fake self.base:
SHARED asked for once, refused or no joystick -> the arm's own withdrawal, a base that leaves SHARED -> stopped,
driving handed back at the end. No ROS, no hardware."""

import ast
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "microwave_grab"


def load(name):
    spec = importlib.util.spec_from_file_location(f"drive_out_test_{name}", PACKAGE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


D = load("drive_out")
LOW = 0  # the MIB's LOW profile: 0.35 m/s forward and back, 1 rad/s turn
DT = 1.0 / D.RATE_HZ


class Chair:
    """The chair as the MIB drives it: the commanded speed reached at `accel`, stopped LAPSE_S after the last
    command. Its odometry's forward speed is the true one times `odom_gain` (1: honest)."""

    def __init__(self, accel=0.5, odom_gain=1.0):
        self.accel, self.odom_gain = accel, odom_gain
        self.v = self.x = 0.0
        self.cmd, self.cmd_at = 0.0, -1.0

    def command(self, t, v):
        self.cmd, self.cmd_at = v, t

    def advance(self, t, dt):
        target = self.cmd if t - self.cmd_at <= D.LAPSE_S else 0.0
        step = self.accel * dt
        v1 = self.v + max(-step, min(step, target - self.v))
        self.x += 0.5 * (self.v + v1) * dt
        self.v = v1

    def odom_vx(self):
        return self.v * self.odom_gain


def drive(logic, chair, depth_at, stick, arm_state=lambda t: None, until=10.0):
    """Tick `logic` at RATE_HZ against `chair` until DONE or `until` s: [(t, step, chair x)]."""
    out, t = [], 0.0
    while t < until:
        step = logic.tick(
            t, stick(t), chair.odom_vx(), depth_at(chair.x) if logic.phase == D.BACK else None, LOW, arm_state(t)
        )
        out.append((t, step, chair.x))
        if step.phase == D.DONE:
            break
        chair.command(t, step.v)
        chair.advance(t, DT)
        t += DT
    return out


def test_stick_twist_is_the_mibs_enabled_drive():
    assert D.stick_twist(0.0, -1.0, 0) == (-0.35, -0.0)
    assert D.stick_twist(0.5, 1.0, 1) == (0.75, -0.5)
    assert D.stick_twist(0.0, -1.0, 1)[0] == -0.4  # NORMAL backs slower than it goes forward
    assert D.stick_twist(0.0, -3.0, 2)[0] == -1.0  # clipped to full stick
    assert D.stick_twist(0.0, -1.0, 7)[0] == -0.35  # an unknown profile: LOW


def test_held_item_depth_follows_the_tool_rigidly():
    T = np.eye(4)
    T[:3, 3] = [0.80, -0.20, 0.30]
    held = D.HeldItem(
        T, [0.85, -0.20, 0.27], [1.0, 0.0, 0.0], 0.1676, [0.0, 0.0, 0.06], [0.90, -0.20, 0.20], [1.0, 0.0, 0.0]
    )
    # the far edge, 0.85 + 0.1676 - 0.90 past the mouth
    assert held.depth(T) == pytest.approx(0.1176)
    back = T.copy()
    back[0, 3] -= 0.25
    assert held.depth(back) == pytest.approx(0.1176 - 0.25)
    # pitched nose-up about the grasp: the far edge rises, its depth shrinks (cos), never grows
    c, s = math.cos(math.radians(22)), math.sin(math.radians(22))
    pitched = T.copy()
    pitched[:3, :3] = [[c, 0, -s], [0, 1, 0], [s, 0, c]]
    assert held.depth(pitched) < held.depth(T)


def test_the_arm_starts_home_when_the_container_is_clear_m_out():
    depth0, clear = 0.20, 0.15
    logic = D.Logic(clear, 1.0, 0.10, 0.5)
    chair = Chair()
    ticks = drive(logic, chair, lambda x: depth0, lambda t: (0.0, -1.0), until=6.0)  # the arm holds: FK constant
    starts = [(t, step, x) for t, step, x in ticks if step.start_retract]
    assert len(starts) == 1
    _, step, x = starts[0]
    assert -x == pytest.approx(depth0 + clear, abs=0.02)  # the chair backed depth0 + clear, within a tick's travel
    assert step.out_m >= clear
    before = [s for _, s, _ in ticks if s.phase == D.BACK]
    assert all(s.out_m < clear for s in before)
    assert before[-1].frac > 0.9 and before[0].frac == pytest.approx(0.0, abs=0.01)


def test_the_trigger_scales_with_how_squarely_the_oven_faces_the_chair():
    logic = D.Logic(0.15, math.cos(math.radians(20)), 0.10, 0.5)
    chair = Chair()
    ticks = drive(logic, chair, lambda x: 0.20, lambda t: (0.0, -1.0), until=6.0)
    _, _, x = next(e for e in ticks if e[1].start_retract)
    assert -x == pytest.approx(0.35 / math.cos(math.radians(20)), abs=0.02)


def test_only_the_pull_back_drives_until_the_arm_is_home():
    logic = D.Logic(0.15, 1.0, 0.10, 0.5)
    step = logic.tick(0.0, (1.0, 1.0), 0.0, 0.20, LOW)  # forward and turning: nothing
    assert (step.v, step.w) == (0.0, 0.0)
    step = logic.tick(DT, (0.6, -0.5), 0.0, 0.20, LOW)  # back and turning: back at the stick's speed, no turn
    assert step.v == pytest.approx(-0.175) and step.w == 0.0
    logic.phase = D.RETRACT
    step = logic.tick(2 * DT, (0.6, -1.0), -0.01, None, LOW, "moving")
    assert step.v == pytest.approx(-0.35) and step.w == 0.0
    step = logic.tick(3 * DT, (0.6, -1.0), -0.02, None, LOW, "home")
    assert step.phase == D.DRIVE and step.v == pytest.approx(-0.35) and step.w == pytest.approx(-0.6)
    step = logic.tick(4 * DT, (0.0, 1.0), -0.02, None, LOW, "home")
    assert step.v == pytest.approx(0.35)  # with the arm home the stick drives as in ENABLED, forward too


def test_the_arm_held_short_of_home_keeps_the_chair_backing_only():
    logic = D.Logic(0.15, 1.0, 0.10, 0.5)
    logic.phase = D.RETRACT
    step = logic.tick(0.0, (0.0, 1.0), 0.0, None, LOW, "held")
    assert step.phase == D.HELD and step.v == 0.0


def test_driving_is_handed_back_once_the_stick_is_centred():
    logic = D.Logic(0.15, 1.0, 0.10, 0.5)
    logic.phase = D.DRIVE
    t, phases = 0.0, []
    for k in range(40):
        stick = (0.0, -1.0) if k < 10 else (0.0, 0.03)
        phases.append(logic.tick(t, stick, 0.0, None, LOW, "home").phase)
        t += DT
        if phases[-1] == D.DONE:
            break
    assert phases[-1] == D.DONE
    assert phases.index(D.DONE) * DT == pytest.approx(10 * DT + D.CENTRED_S, abs=DT)


def test_over_reporting_odometry_never_fires_the_trigger_early():
    honest = drive(D.Logic(0.15, 1.0, 0.10, 0.5), Chair(), lambda x: 0.20, lambda t: (0.0, -1.0), until=6.0)
    fast = drive(D.Logic(0.15, 1.0, 0.10, 0.5), Chair(odom_gain=1.2), lambda x: 0.20, lambda t: (0.0, -1.0), until=6.0)
    t_honest = next(t for t, s, _ in honest if s.start_retract)
    t_fast = next(t for t, s, _ in fast if s.start_retract)
    assert t_fast >= t_honest - 1e-9  # the smaller estimate (the commands') fires it


def test_a_chair_that_does_not_move_is_stopped_not_triggered():
    logic = D.Logic(0.15, 1.0, 0.10, 0.5)
    chair = Chair(odom_gain=0.0)  # odometry sees nothing: blocked, or the MIB not driving on the twists
    with pytest.raises(D.Stopped, match="disagree by 1[0-9] cm"):
        drive(logic, chair, lambda x: 0.20, lambda t: (0.0, -1.0), until=6.0)
    assert logic.phase == D.BACK


def test_the_commanded_model_stops_when_the_commands_lapse():
    travel = D.Travel(0.5)
    travel.command(0.0, -0.35)
    travel.back(1.0)  # 0.25 m/s after 0.5 m/s^2 for 0.3 s, then coasting down from there
    v_at = travel._v
    assert v_at > -0.16  # never past what LAPSE_S of acceleration gives
    assert travel.back(5.0) == pytest.approx(travel.back(10.0))  # stopped


# ------------------------------------------------------------------ run(): the loop on fake io


class FakeIO:
    def __init__(self, chair, depth_at, stick, fail_send_at=None):
        self.t, self.chair, self.depth_at, self._stick = 0.0, chair, depth_at, stick
        self.sent, self.stops, self.shown, self.logs = [], 0, [], []
        self.fail_send_at = fail_send_at

    def checkpoint(self):
        pass

    def now(self):
        return self.t

    def sleep(self, s):
        self.chair.advance(self.t, s)
        self.t += s

    def odom_vx(self):
        return self.chair.odom_vx()

    def stick(self):
        return self._stick(self.t)

    def depth(self):
        return self.depth_at(self.chair.x)

    def profile(self):
        return LOW

    def send(self, v, w):
        if self.fail_send_at is not None and self.t >= self.fail_send_at:
            raise RuntimeError("the MIB left SHARED for ESTOP")
        self.sent.append((self.t, v, w))
        self.chair.command(self.t, v)

    def stop(self):
        self.stops += 1

    def show(self, step):
        self.shown.append(step.phase)

    def log(self, msg):
        self.logs.append(msg)


def stick_back_then_centred(release_at):
    return lambda t: (0.0, -1.0) if t < release_at else (0.0, 0.0)


def test_run_backs_out_brings_the_arm_home_and_ends_on_a_centred_stick():
    io = FakeIO(Chair(), lambda x: 0.20, stick_back_then_centred(3.0))
    asked = []

    def retract(back_m):
        asked.append(back_m)
        return True

    summary = D.run(io, D.Logic(0.15, 1.0, 0.10, 0.5), retract)
    assert len(asked) == 1 and asked[0] == pytest.approx(0.35, abs=0.02)
    assert summary["arm_home"] and summary["backed_at_trigger_m"] == pytest.approx(0.35, abs=0.02)
    assert all(w == 0.0 for _, _, w in io.sent)
    assert io.stops >= 1
    assert io.shown[0] == D.BACK and D.RETRACT in io.shown and D.DRIVE in io.shown


def test_run_stops_the_chair_when_the_base_leaves_shared():
    io = FakeIO(Chair(), lambda x: 0.20, stick_back_then_centred(9.0), fail_send_at=0.5)
    retract = Mock()
    with pytest.raises(RuntimeError, match="ESTOP"):
        D.run(io, D.Logic(0.15, 1.0, 0.10, 0.5), retract)
    assert io.stops == 1
    retract.assert_not_called()


def test_run_raises_the_arms_stop_and_stops_the_chair():
    io = FakeIO(Chair(), lambda x: 0.20, stick_back_then_centred(9.0))

    def retract(back_m):
        raise RuntimeError("Level carry stopped: e-stop")

    with pytest.raises(RuntimeError, match="Level carry stopped"):
        D.run(io, D.Logic(0.15, 1.0, 0.10, 0.5), retract)
    assert io.stops == 1


# ------------------------------------------------------------------ the node's hooks on a fake self.base


class BaseError(Exception):
    pass


class Cancelled(Exception):
    pass


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.on_sleep = []

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += s
        for f in self.on_sleep:
            f(s)


class FakeBase:
    def __init__(self, chair, clock, refuse=None, leave_shared_at=None):
        self.chair, self.clock, self.refuse, self.leave_shared_at = chair, clock, refuse, leave_shared_at
        self.modes, self.twists, self.stops = [], [], 0
        clock.on_sleep.append(lambda s: chair.advance(clock.t, s))

    def request_mode(self, mode, profile=None):
        if self.refuse and mode == "shared":
            raise BaseError(self.refuse)
        self.modes.append(mode)

    def odometry(self):
        return SimpleNamespace(twist=SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=self.chair.v))))

    def send_twist(self, v, w):
        if self.leave_shared_at is not None and self.clock.t >= self.leave_shared_at:
            raise BaseError("the MIB left SHARED for ESTOP")
        self.twists.append((v, w))
        self.chair.command(self.clock.t, v)

    def stop(self):
        self.stops += 1


def node_functions(clock, monkeypatch):
    """_drive_out_hooks and _DriveIO from the node's source, with stand-ins for its imports."""
    tree = ast.parse((PACKAGE / "microwave_grab_node.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_drive_out_hooks")
    io_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_DriveIO")
    for name, attrs in (
        ("capability_engine", {}),
        ("capability_engine.base", {"MIB_STATUS_TOPIC": "/rammp/mib/status"}),
        ("rammp_base_interfaces", {}),
        ("rammp_base_interfaces.msg", {"MibStatus": "MibStatus"}),
        ("rammp_peripheral_interfaces", {}),
        ("rammp_peripheral_interfaces.msg", {"XYTwist": "XYTwist"}),
    ):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    class Refused(Exception):
        pass

    names = dict(
        np=np,
        time=SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep),
        drive_out=D,
        ui_text=SimpleNamespace(DRIVE_BACK="back", DRIVE_HOME="home", DRIVE_LET_GO="let go", DRIVE_ARM_HELD="held"),
        collision_world=SimpleNamespace(BRIM_DIAMETER=0.1676),
        rammp_arm=SimpleNamespace(TOOL_Z=0.12),
        place_motion=SimpleNamespace(Refused=Refused),
        BaseError=BaseError,
        Cancelled=Cancelled,
        qos_profile_sensor_data=None,
    )
    exec(compile(ast.Module(body=[io_cls, method], type_ignores=[]), "microwave_grab_node.py", "exec"), names)
    return names["_drive_out_hooks"], Refused


def fake_self(base, clock, start=None, returns=True):
    subs = {}
    q = np.array([0.80, -0.20, 0.30, 0.0, 0.0, 0.0, 0.0])
    node = SimpleNamespace(
        base=base,
        arm=SimpleNamespace(raw_joints=lambda: q),
        _start_joints=start,
        create_action_subscription=lambda typ, topic, cb, qos: subs.__setitem__(typ, cb),
        _drive_out_return=Mock(return_value=returns),
    )
    return node, subs, q


def model():
    def fk(q):
        T = np.eye(4)
        T[:3, 3] = np.asarray(q, dtype=float)[:3]
        return T

    return SimpleNamespace(fk=fk)


def scene():
    oven = SimpleNamespace(b0=np.array([0.90, -0.20, 0.20]), n=np.array([1.0, 0.0, 0.0]), yaw_deg=0.0)
    return {"cavity": {"oven": oven}, "metadata": {"obstacles": []}}


CFG = dict(
    drive_out_clear_m=0.15,
    drive_out_accel_mps2=0.5,
    drive_out_disagree_m=0.10,
    drive_out_person_clear_m=0.10,
    joystick_timeout_s=0.25,
    joystick_topic="/rammp/joystick/xy_twist",
    flange_to_tip=0.17955,
    take_exit_speed_scale=0.6,
)
CAND = dict(target=np.array([0.825, -0.20, 0.27]), heading=np.array([1.0, 0.0, 0.0]))
RIM = dict(point=np.array([0.85, -0.20, 0.25]))


def hooks_for(monkeypatch, base, clock, joystick=lambda t: (0.0, -1.0), returns=True):
    hooks, refused = node_functions(clock, monkeypatch)
    node, subs, q = fake_self(base, clock, start=np.zeros(7), returns=returns)
    ctx = SimpleNamespace(checkpoint=lambda: None, progress=Mock(), ui=None)
    prepare, run = hooks(node, model(), scene(), CAND, RIM, dict(CFG), ctx, Mock())
    if joystick is not None:
        clock.on_sleep.append(
            lambda s: subs["XYTwist"](SimpleNamespace(x=joystick(clock.t)[0], y=joystick(clock.t)[1]))
        )
        subs["XYTwist"](SimpleNamespace(x=0.0, y=0.0))
    subs["MibStatus"](SimpleNamespace(active_profile=LOW))
    return prepare, run, node, q, refused, ctx


def test_hooks_ask_for_shared_once_back_out_and_hand_driving_back(monkeypatch):
    clock = FakeClock()
    base = FakeBase(Chair(), clock)
    prepare, run, node, q, _, ctx = hooks_for(
        monkeypatch, base, clock, joystick=lambda t: (0.0, -1.0) if t < 3.0 else (0.0, 0.0)
    )
    prepare()
    summary = run(q)
    assert base.modes == ["shared", "manual"]
    assert summary["arm_home"] and summary["driving_handed_back"]
    # the container's far edge 0.85 + 0.1676 - 0.90 = 11.8 cm in, out 15 cm: 26.8 cm of backing
    assert summary["depth_at_start_m"] == pytest.approx(0.118, abs=0.002)
    assert summary["backed_at_trigger_m"] == pytest.approx(0.268, abs=0.02)
    node._drive_out_return.assert_called_once()
    assert node._drive_out_return.call_args.args[3] == pytest.approx(0.268, abs=0.02)  # the oven's boxes moved by it
    assert all(w == 0.0 and v <= 0.0 for v, w in base.twists)
    assert base.stops >= 1
    assert [c.args[0] for c in ctx.progress.call_args_list][:2] == ["drive_out", "drive_out"]


@pytest.mark.parametrize("problem", ["refused", "no joystick", "never prepared"])
def test_hooks_fall_back_to_the_arms_withdrawal_when_the_chair_cant_be_driven(monkeypatch, problem):
    clock = FakeClock()
    base = FakeBase(Chair(), clock, refuse="the MIB is in ESTOP" if problem == "refused" else None)
    prepare, run, node, q, _, _ = hooks_for(
        monkeypatch, base, clock, joystick=None if problem == "no joystick" else (lambda t: (0.0, -1.0))
    )
    if problem != "never prepared":
        prepare()
    assert run(q) is None
    assert base.twists == [] and "manual" not in base.modes
    node._drive_out_return.assert_not_called()


def test_hooks_stop_the_chair_and_hold_the_arm_when_the_base_leaves_shared(monkeypatch):
    clock = FakeClock()
    base = FakeBase(Chair(), clock, leave_shared_at=0.6)
    prepare, run, node, q, refused, _ = hooks_for(monkeypatch, base, clock)
    prepare()
    with pytest.raises(refused, match="STOPPED holding the container, the chair stopped: .*ESTOP"):
        run(q)
    assert base.stops >= 1 and base.modes == ["shared"]
    node._drive_out_return.assert_not_called()


def test_hooks_refuse_bad_settings_before_anything_moves(monkeypatch):
    clock = FakeClock()
    hooks, refused = node_functions(clock, monkeypatch)
    node, _, _ = fake_self(FakeBase(Chair(), clock), clock)
    ctx = SimpleNamespace(checkpoint=lambda: None, progress=Mock(), ui=None)
    with pytest.raises(refused, match="positive and finite"):
        hooks(node, model(), scene(), CAND, RIM, {**CFG, "drive_out_clear_m": 0.0}, ctx, Mock())


# ------------------------------------------------------------------ the return's check against the user's body


def test_the_person_boxes_ship_with_the_package_unpadded():
    B = load("body_check")
    boxes = {b["name"]: b for b in B.person_boxes()}
    assert set(boxes) == {"person/hips", "person/lap", "person/legs", "person/torso"}
    assert boxes["person/lap"]["dims"] == pytest.approx([0.4320, 0.3557, 0.0804])  # as the layer writes it


def test_a_path_nearer_the_user_than_clear_m_is_refused_and_the_checker_closed():
    B = load("body_check")
    checker = Mock()
    checker.clearance.side_effect = lambda q, closed: (float(q[0]), "arm_half_arm_1_link vs person/lap")
    made = []

    def make(within):
        made.append(within)
        return checker

    least, pair, why = B.path_clearance(make, [[0.30], [0.12], [0.106]], 0.10)
    assert why == "" and least == pytest.approx(0.106) and made == [pytest.approx(0.15)]
    least, pair, why = B.path_clearance(make, [[0.30], [0.09], [0.20]], 0.10)
    assert "point 1 of the path comes 9.0 cm from the user" in why and least == pytest.approx(0.09)
    assert checker.close.call_count == 2
