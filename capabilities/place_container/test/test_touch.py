"""Place Mug's motion and its touch on the way down (touch.py, lower.lower_until_touch), on an arm made of a spring.

python3 -m pytest -q capabilities/place_container/test/test_touch.py
"""

import ast
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from place_container import plan, touch

FILE = Path(__file__).resolve().parents[1] / "place_container" / "lower.py"
TABLE, BELOW = 0.193, 0.051  # m: the table, and the hand's lowest part under the tool


def test_run_passes_the_corners_without_stopping():
    path = np.zeros((3, 7))
    path[1:, 0], path[2:, 1] = 0.4, 0.4  # a right angle
    t, q, qd = touch.run(path, [2.0, 2.0], 1.0)
    np.testing.assert_allclose(q[[0, -1]], path[[0, -1]])
    assert t[-1] == pytest.approx(5.0, abs=0.05)
    assert not qd[0].any() and not qd[-1].any()
    speed = np.linalg.norm(qd, axis=1)
    assert np.abs(qd).max() <= 0.2 + 1e-6  # no joint faster than between two knots
    assert speed[(t > 1.0) & (t < 4.0)].min() > 0.1  # never at rest on the way
    assert np.abs(np.diff(qd, axis=0)).max() < 0.02  # nor a jerk


class ArmError(Exception):
    pass


class Arm:
    """A compliant arm whose only joint (the first) is its tool's height: a spring (K N/m) with friction, sagging under
    the drink as it goes compliant, then stopped by the table `hang` under the tool (None: no table there)."""

    def __init__(self, hang, weight=4.0, stiff=180.0, friction=2.0, sag=0.02, z=0.373, hold_ends=0, **driver):
        self.hold_ends = hold_ends  # how the driver ends the holds after the touch
        self.speed = driver.get("speed", lambda t: 1.0)  # its speed scale, t s into the lowering
        self.raises = driver.get("raises")  # s into the lowering at which its goal fails
        self.snag_z = driver.get("snag_z")  # the hand catches at this height, until the lowering's goal ends
        self.reports_until = driver.get("reports_until", np.inf)  # s, the last of its joint states
        self.hang, self.weight, self.stiff, self.friction, self.sag = hang, weight, stiff, friction, sag
        self.z, self.now, self.sent, self.holding = z, 0.0, [], None

    def raw_joints(self):
        return np.r_[self.z, np.zeros(6)]

    def joint_states(self):
        if self.now > self.reports_until + 0.5:
            raise ArmError("/joint_states is stale")
        return SimpleNamespace(position=self.raw_joints())

    def ee_state(self):
        zeros = np.zeros(3)
        return SimpleNamespace(position=self.raw_joints()[:3], linear=zeros, angular=zeros, force=zeros, torque=zeros)

    def step(self, command, dt=0.01):
        self.now += dt
        dip = self.sag * np.exp(-(((self.now - 0.7) / 0.45) ** 2))
        rest, band = command - self.weight / self.stiff - dip, self.friction / self.stiff
        self.z = float(np.clip(self.z, rest - band, rest + band))
        if self.hang is not None:
            self.z = max(self.z, TABLE + self.hang)
        if self.snag_z is not None:
            self.z = max(self.z, self.snag_z)

    def execute_joint_trajectory(self, names, points, control_mode=None, monitor=None, feedback=None, **_):
        self.sent.append((control_mode, points))
        if control_mode == "position":
            return SimpleNamespace(error_code=0, error_string="")
        t0, t, end = self.now, 0.0, points[-1][0]
        while t < end:
            t += 0.01 * (self.speed(self.now - t0) if monitor is not None else 1.0)
            self.holding = np.interp(t, [p[0] for p in points], [p[1][0] for p in points])
            self.step(self.holding)
            if feedback is not None:
                feedback(SimpleNamespace(fraction_complete=t / end))
            if monitor is not None and self.raises is not None and self.now - t0 > self.raises:
                raise ArmError("execute_joint_trajectory: no result in 35 s -- goal cancelled")
            if monitor is not None and monitor():
                self.snag_z = None
                return SimpleNamespace(error_code=-9, error_string="stopped")
        last = control_mode == "impedance" and monitor is None
        if last and self.hold_ends == "raises":
            raise ArmError("arm is E-STOPPED")
        return SimpleNamespace(error_code=self.hold_ends if last else 0, error_string="")


def lowered(arm, monkeypatch):
    """lower_until_touch on `arm`: (where the hand is, what it was refused for or "")."""
    tree = ast.parse(FILE.read_text())
    names = {"points", "Recorder", "hold_goal", "lower_until_touch"}
    body = [n for n in tree.body if isinstance(n, ast.Assign) or getattr(n, "name", "") in names]
    clock = SimpleNamespace(monotonic=lambda: arm.now + 1.0, time=time.time, sleep=lambda s: arm.step(arm.holding, s))
    scope = dict(np=np, time=clock, touch=touch, Refused=plan.Refused, explain_failure=plan.explain_failure)
    scope |= dict(JOINTS=[], IMPEDANCE="impedance", POSITION="position", LATEST_WINS=1, SUCCESSFUL=0)
    scope |= dict(ArmError=ArmError, _unwrap_from=lambda start, knots: list(knots))
    exec(compile(ast.Module(body=body, type_ignores=[]), str(FILE), "exec"), scope)

    def fk(q):
        T = np.eye(4)
        T[2, 3] = q[0]
        return T

    zs = np.linspace(arm.z, TABLE + plan.MIN_TOOL_HEIGHT - scope["UNDER_TABLE"], 81)  # (mug_path.further_down)
    qs = np.c_[zs, np.zeros((81, 6))]
    cfg = dict(gains={}, mug_lower_speed=0.04, table_z=TABLE)
    try:
        scope["lower_until_touch"](arm, SimpleNamespace(fk=fk), (zs, qs), cfg, BELOW, scope["Recorder"](), print)
    except plan.Refused as e:
        return arm.z, str(e)
    return arm.z, ""


@pytest.mark.parametrize("hang", [0.01, 0.03, 0.045, 0.062, 0.08, 0.11, 0.14, 0.17])  # under 0.056: the old limit
@pytest.mark.parametrize("weight", [0.0, 3.0, 8.0])
def test_a_drink_of_any_size_and_weight_is_put_on_the_table(monkeypatch, hang, weight):
    arm = Arm(hang, weight)
    z, refused = lowered(arm, monkeypatch)
    assert not refused
    assert z == pytest.approx(TABLE + hang, abs=1e-3)
    assert arm.now < 11.0


@pytest.mark.parametrize("ends", [-8, "raises"])
def test_an_e_stop_on_the_table_lets_nothing_go(monkeypatch, ends):
    arm = Arm(0.10, hold_ends=ends)
    _, refused = lowered(arm, monkeypatch)
    assert "STOPPED" in refused and "nothing let go" in refused


@pytest.mark.parametrize("weight", [0.0, 3.0, 8.0])
@pytest.mark.parametrize("friction", [0.0, 1.5, 3.0])
def test_it_never_lets_go_over_nothing_nor_goes_under_its_limit(monkeypatch, weight, friction):
    arm = Arm(None, weight, friction=friction)
    z, refused = lowered(arm, monkeypatch)
    assert "nothing let go" in refused and "table's height" in refused
    assert TABLE + BELOW - 0.055 <= z <= TABLE + BELOW - 0.045  # its lowest part, 5 cm under the table's height
    assert arm.sent[-1][0] == "position"  # and it doesn't sink from there


def test_the_stall_after_the_sag_is_not_the_table():
    """Gone compliant, the hand falls 3 cm, then hangs there until the command has come down to it (gen_1_5)."""
    feel = touch.Touch()
    for t in np.arange(0.0, 8.0, 0.01):
        command = 0.373 - 0.02 * t
        z = min(0.373 - 0.03 * min(t, 1.0), 0.343, command + 0.005 if t > 2.0 else 1.0)
        assert not feel.update(t, z, command)
    assert feel.followed


@pytest.mark.parametrize("t_called,z,commanded", [(5.8, 0.360, 0.366), (7.5, 0.327, 0.329)])
def test_the_two_drops_of_2026_12_10(t_called, z, commanded):
    """The force said table; the hand was level with its command, still going down."""
    feel = touch.Touch()
    for t in np.arange(0.0, t_called, 0.01):
        command = commanded + 0.008 * (t_called - t)
        assert not feel.update(t, command + (z - commanded), command)


@pytest.mark.parametrize("slow", [0.02, 0.15, 0.5])
def test_an_arm_slowed_on_the_way_down_is_not_on_the_table(monkeypatch, slow):
    arm = Arm(None, speed=lambda t: 1.0 if t < 2.2 else slow)
    _, refused = lowered(arm, monkeypatch)
    assert "nothing let go" in refused
    arm = Arm(0.09, speed=lambda t: 1.0 if t < 2.2 else slow)
    z, refused = lowered(arm, monkeypatch)
    assert not refused and z == pytest.approx(TABLE + 0.09, abs=1e-3)  # only later


@pytest.mark.parametrize("snag_z", [0.34, 0.32, 0.29])
@pytest.mark.parametrize("weight", [0.0, 8.0])
def test_a_hand_that_caught_on_something_and_came_free_lets_nothing_go(monkeypatch, snag_z, weight):
    arm = Arm(None, weight, snag_z=snag_z)
    _, refused = lowered(arm, monkeypatch)
    assert "sank" in refused and "nothing let go" in refused
    assert arm.sent[-1][0] == "position"


@pytest.mark.parametrize("driver", [dict(raises=2.0), dict(reports_until=2.0)])
def test_a_lowering_the_driver_fails_is_stopped_and_said_so(monkeypatch, driver):
    arm = Arm(0.10 if "raises" in driver else None, **driver)
    _, refused = lowered(arm, monkeypatch)
    assert refused.startswith("STOPPED") and "nothing let go" in refused
    assert arm.sent[-1][0] == "position" or arm.reports_until < np.inf


def test_the_line_down_goes_on_as_far_under_the_table_as_the_hand_may_come(monkeypatch):
    """The touch is read from the command going on past the hand: it must still do so at the hand's new limit."""
    mug_path = pytest.importorskip("place_container.mug_path")
    asked = []

    def search(model, chair, q, p_to, R_to, *_):
        asked.append(p_to)
        return [q - np.r_[d, np.zeros(6)] for d in (0.01, 0.02, 0.03)]

    def fk(q):
        T = np.eye(4)
        T[2, 3] = q[0]
        return T

    monkeypatch.setattr(mug_path.level_path, "search_line", search)
    zs = np.array([0.30, 0.25, 0.213])
    qs = np.c_[zs, np.zeros((3, 6))]
    z, q = mug_path.further_down(SimpleNamespace(fk=fk), None, (zs, qs), 0.03)
    np.testing.assert_allclose(asked[0], [0.0, 0.0, 0.183])
    np.testing.assert_allclose(z, [0.30, 0.25, 0.213, 0.203, 0.193, 0.183])
    np.testing.assert_allclose(q[:, 0], z)
    assert len(zs) == 3  # the stored line is left as it was
