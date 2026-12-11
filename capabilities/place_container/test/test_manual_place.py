"""Manual Place on Table (manual_place.py, microwave_place's drive-in place for a table) and its streamed lowering
(stream.py), on a numerical arm (microwave_place's test_drive_in.py, for the table): it lets go only of a container
that stands on something. No hardware. Needs capability_engine's imports (the arm test image)."""

import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

for path in ("capabilities/place_container", "capability_engine"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / path))
pytest.importorskip("capability_engine.arm")

import rammp_arm  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from place_container import manual_place as drive_in  # noqa: E402
from place_container import plan as pm  # noqa: E402
from place_container import stream  # noqa: E402

HAND = Rotation.from_euler("y", 90, degrees=True)  # pointing along +x
READY = np.array([0.75, -0.15, 0.33, 0.0, 0.0, 0.0, 0.0])
CFG = dict(
    manual_ready_joints=READY.tolist(), manual_lower_m=0.08, manual_lower_speed=0.015, manual_ready_speed_scale=0.3
)


class Cancelled(Exception):
    pass


class Gantry:
    """An arm whose first three joints are the tool's position and whose hand never turns."""

    def fk(self, q, link="tool"):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = HAND.as_matrix(), np.asarray(q, dtype=float)[:3]
        return T

    def ik(self, pos, quat, seed, **kwargs):
        return np.r_[pos, np.asarray(seed, dtype=float)[3:]]


class Arm:
    """A joint_velocity session on a Gantry, on a clock of its own. The held container meets `floor` (tool z) and pushes
    back; a `bump` (a tool z) pushes for 0.1 s as the hand first passes it."""

    def __init__(self, monkeypatch, q=READY, floor=None, bump=None, cancel_at=None, side=0.0, opens=True):
        self.q, self.qd, self.t = np.array(q, dtype=float), np.zeros(7), 0.0
        self.floor, self.bump, self.cancel_at, self.side, self.opens = floor, bump, cancel_at, side, opens
        self.position, self.let_go_at, self.open, self.nan_from = 0.95, None, False, np.inf
        self.bumped = None  # when
        self.presets = []
        self.preset_ok = True
        self.last_error = ""
        self.on_sleep = None
        clock = SimpleNamespace(monotonic=lambda: self.t, sleep=self.sleep)
        for module in (stream, drive_in):
            monkeypatch.setattr(module, "time", clock)

    def sleep(self, dt):
        self.t += dt
        self.q = self.q + self.qd * dt
        if self.on_sleep is not None:
            self.on_sleep(self.t)

    def get_state(self):
        return {}

    def not_ready(self):
        return None

    def raw_joints(self):
        return self.q.copy()

    def ee_state(self):
        up, moving = -5.5, np.abs(self.qd).max() > 1e-4
        if moving:
            up -= 2.0  # the arm's own friction, lowering
        if self.floor is not None and self.q[2] < self.floor:
            up += min(3000.0 * (self.floor - self.q[2]), 40.0)
        if self.bump and self.q[2] < self.bump:
            self.bumped = self.t if self.bumped is None else self.bumped
            up += 9.0 if self.t < self.bumped + 0.1 else 0.0
        at = self.q[:3] - HAND.apply([0.0, 0.0, rammp_arm.TOOL_Z])
        force = [self.side if moving else 0.0, 0.0, float("nan") if self.t >= self.nan_from else up]
        return SimpleNamespace(position=at, orientation=HAND.as_quat(), force=force)

    @contextmanager
    def stream(self, controller):
        assert controller == "joint_velocity"
        self.open = True
        try:
            yield self
        finally:
            self.open, self.qd = False, np.zeros(7)

    def send(self, qd):
        if self.cancel_at is not None and self.t >= self.cancel_at:
            raise Cancelled()
        self.qd = np.zeros(7) + qd

    def gripper(self, position):
        self.let_go_at = float(self.q[2])
        if self.opens:
            self.position = position

    def gripper_state(self):
        return SimpleNamespace(position=self.position)

    def go_to_joint_config(self, joints, label, speed_scale):
        self.q = np.array(joints, dtype=float)
        return True

    def go_to_preset(self, name, speed_scale=None):
        self.presets.append((name, speed_scale))
        if self.cancel_at is not None and self.t >= self.cancel_at:
            raise Cancelled()
        return self.preset_ok


def context(cancel_at=None, arm=None):
    progress = []

    def checkpoint():
        if cancel_at is not None and arm is not None and arm.t >= cancel_at:
            raise Cancelled()

    return SimpleNamespace(
        checkpoint=checkpoint,
        progress=lambda phase, pct, message="", pausable=True: progress.append((phase, pct, pausable)),
        seen=progress,
        write_world_state=Mock(return_value=True),
    )


def set_down(arm, execute=True, cfg=CFG, *, odom=None, say=None, ctx=None):
    ctx = context() if ctx is None else ctx
    return drive_in.set_down(arm, Gantry(), cfg, execute, ctx, lambda m: None, odom=odom, say=say), ctx


@pytest.mark.parametrize("floor", [0.315, 0.27, 0.256])
def test_it_lowers_until_the_container_stands_and_lets_go_there(monkeypatch, floor):
    arm = Arm(monkeypatch, floor=floor)
    result, ctx = set_down(arm)
    assert result["executed"] and not arm.open
    assert floor - 0.006 < arm.let_go_at <= floor
    assert arm.q[2] == arm.let_go_at and arm.position == drive_in.RELEASE_OPEN  # and stays there
    ctx.write_world_state.assert_called_once_with(gripper={"holding": None})
    assert ctx.seen == [("lower", 0.0, False), ("open", 0.5, False)]  # never offered to be paused


@pytest.mark.parametrize("bump", [None, 0.32])
def test_with_nothing_under_it_it_does_not_let_go(monkeypatch, bump):
    arm = Arm(monkeypatch, bump=bump)
    with pytest.raises(pm.Refused, match="^STOPPED holding the container, not let go: .* standing on anything"):
        set_down(arm)
    assert arm.let_go_at is None and arm.position == 0.95
    assert arm.q[2] >= 0.33 - 0.08 - 0.001


def test_a_bump_on_the_way_is_not_the_bottom(monkeypatch):
    arm = Arm(monkeypatch, floor=0.28, bump=0.32)
    set_down(arm)
    assert arm.bumped is not None and arm.let_go_at <= 0.28


def test_an_arm_that_can_go_no_further_down_after_a_bump_is_stopped_holding(monkeypatch):
    arm = Arm(monkeypatch, bump=0.32)
    plan, calls = pm.plan_descent, []

    def once(*args, **kwargs):
        calls.append(args)
        if len(calls) > 1:
            raise pm.Refused("lower: can't go straight down from z=0.320")
        return plan(*args, **kwargs)

    monkeypatch.setattr(pm, "plan_descent", once)
    with pytest.raises(pm.Refused, match="^STOPPED holding the container: lower"):
        set_down(arm)
    assert arm.let_go_at is None


def test_it_lowers_only_from_the_ready_pose(monkeypatch):
    arm = Arm(monkeypatch, q=READY + [0, 0, 0, np.radians(5), 0, 0, 0], floor=0.28)
    with pytest.raises(pm.Refused, match="5 deg from the table ready pose.*nothing moved"):
        set_down(arm)
    assert arm.t == 0.0


def test_a_dry_run_moves_nothing(monkeypatch):
    arm = Arm(monkeypatch, floor=0.28)
    result, ctx = set_down(arm, execute=False)
    assert result == {"executed": False, "lowers_cm": 8.0}
    assert arm.t == 0.0 and ctx.seen == []


def test_a_push_from_the_side_stops_it_holding(monkeypatch):
    arm = Arm(monkeypatch, floor=0.28, side=13.0)
    with pytest.raises(pm.Refused, match="^STOPPED holding the container: lowering: force"):
        set_down(arm)
    assert arm.let_go_at is None


@pytest.mark.parametrize("since", [0.0, 2.0])  # before, and on the way down
def test_a_force_that_is_not_known_stops_it_holding(monkeypatch, since):
    """/ee_state is NaN while the arm reports a fault, and NaN is never over a limit: it would watch nothing."""
    arm = Arm(monkeypatch, floor=0.28)
    arm.nan_from = since
    with pytest.raises(pm.Refused, match="^STOPPED holding the container: .*not a number"):
        set_down(arm)
    assert arm.let_go_at is None and arm.t < since + 1.0


def test_a_cancel_stops_it_holding(monkeypatch):
    arm = Arm(monkeypatch, floor=0.28, cancel_at=2.0)
    with pytest.raises(Cancelled):
        set_down(arm)
    assert arm.let_go_at is None and not arm.open


def test_a_gripper_that_does_not_open_still_holds(monkeypatch):
    arm, ctx = Arm(monkeypatch, floor=0.28, opens=False), context()
    with pytest.raises(pm.Refused, match="^STOPPED.*only opened to 0.95"):
        drive_in.set_down(arm, Gantry(), CFG, True, ctx, lambda m: None)
    ctx.write_world_state.assert_not_called()


# -- Get Ready -------------------------------------------------------------------------------------------------------


def get_ready(arm, execute=True, cfg=CFG):
    ctx = context()
    return drive_in.get_ready(arm, Gantry(), cfg, execute, ctx, lambda m: None), ctx


def test_get_ready_goes_to_the_pose(monkeypatch):
    arm = Arm(monkeypatch, q=READY + [-0.4, 0.2, 0.1, 1, 0, 0, 0])
    result, ctx = get_ready(arm)
    assert result["executed"] and ctx.seen == [("ready", 0.0, False)]
    np.testing.assert_allclose(arm.q, READY)
    assert get_ready(Arm(monkeypatch, q=READY + 1.0), execute=False)[0]["executed"] is False


def test_from_under_the_pose_it_comes_straight_up_first(monkeypatch):
    """A place that felt no bottom leaves the hand there, maybe over the table's edge."""
    arm = Arm(monkeypatch, q=READY - [0, 0, 0.06, 0, 0, 0, 0])
    arm.go_to_joint_config = Mock(return_value=True)
    get_ready(arm)
    np.testing.assert_allclose(arm.q, READY, atol=0.01)
    away = Arm(monkeypatch, q=READY - [0.3, 0, 0.06, 0, 0, 0, 0])
    before = away.q.copy()
    away.go_to_joint_config = Mock(return_value=False)
    away.last_error = "IK_FAIL"
    with pytest.raises(pm.Refused, match="^STOPPED.*ready pose.*IK_FAIL"):
        get_ready(away)
    np.testing.assert_array_equal(away.q, before)


@pytest.mark.parametrize("joints", [[0.0] * 6, [0.0] * 6 + [float("nan")], ["a"] * 7])
def test_a_pose_that_is_not_seven_angles_is_refused(monkeypatch, joints):
    arm = Arm(monkeypatch)
    for do in (get_ready, set_down):
        with pytest.raises(pm.Refused, match="manual_ready_joints.*nothing moved"):
            do(arm, cfg=dict(CFG, manual_ready_joints=joints))


@pytest.mark.parametrize("bad", [dict(manual_lower_speed=0.0), dict(manual_lower_speed=0.05), dict(manual_lower_m=0.3)])
def test_a_lowering_that_would_hit_hard_or_go_far_is_refused(monkeypatch, bad):
    with pytest.raises(pm.Refused, match="manual_lower.*nothing moved"):
        set_down(Arm(monkeypatch, floor=0.28), cfg=dict(CFG, **bad))


# -- auto-retract upon joystick reverse ------------------------------------------------------------------------------


def test_backed_out_m_projects_onto_anchor_heading():
    assert drive_in.backed_out_m((1.0, 2.0, 0.0), (0.75, 2.0, 0.0)) == pytest.approx(0.25)
    assert drive_in.backed_out_m((1.0, 2.0, 0.0), (1.30, 2.0, 0.0)) == pytest.approx(-0.30)
    assert drive_in.backed_out_m((1.0, 2.0, 0.0), (1.0, 2.5, 0.0)) == pytest.approx(0.0)
    yaw = np.pi / 2
    assert drive_in.backed_out_m((0.0, 0.0, yaw), (0.0, -0.25, yaw)) == pytest.approx(0.25)
    yaw2 = 1.2
    dx, dy = -0.25 * np.cos(yaw2), -0.25 * np.sin(yaw2)
    assert drive_in.backed_out_m((2.0, -1.0, yaw2), (2.0 + dx, -1.0 + dy, yaw2 + 0.3)) == pytest.approx(0.25)


def test_auto_retract_on_reverse_homes_arm_once_clear(monkeypatch):
    arm = Arm(monkeypatch, floor=0.28)
    yaw = 1.2
    # Chair stays parked until t_open + 1.0 s, then reverses at 0.25 m/s along -heading.
    state = {"pose": (1.0, -0.5, yaw), "t_open": None}

    def on_sleep(t):
        if arm.let_go_at is not None and state["t_open"] is None:
            state["t_open"] = t
        if state["t_open"] is not None and t >= state["t_open"] + 1.0:
            backed = 0.25 * (t - (state["t_open"] + 1.0))
            state["pose"] = (1.0 - backed * np.cos(yaw), -0.5 - backed * np.sin(yaw), yaw)

    arm.on_sleep = on_sleep
    messages = []
    cfg = dict(CFG, manual_retract_m=0.25, manual_retract_timeout_s=30.0)
    result, ctx = set_down(arm, cfg=cfg, odom=lambda: (*state["pose"], arm.t), say=messages.append)

    assert result["executed"] is True
    assert result["retracted"] is True
    assert result["backed_m"] >= 0.25
    assert arm.presets == [("home", 0.3)]  # manual_ready_speed_scale
    phases = [p[0] for p in ctx.seen]
    assert "back_out" in phases and "retract" in phases
    assert all(p[2] is False for p in ctx.seen)  # every phase non-pausable
    assert any("25 cm" in m for m in messages)
    assert messages[-1] == "Clear of the table. The arm is going home."
    # Quantized messages never repeat back-to-back (no panel redraw spam)
    assert all(a != b for a, b in zip(messages, messages[1:], strict=False))


def test_auto_retract_counts_reverse_started_during_gripper_open(monkeypatch):
    arm = Arm(monkeypatch, floor=0.28)
    state = {"x": 0.0}

    def on_sleep(_t):
        if arm.let_go_at is not None:
            state["x"] = -0.30  # user already backed 30 cm while fingers opened

    arm.on_sleep = on_sleep
    cfg = dict(CFG, manual_retract_m=0.25, manual_retract_timeout_s=30.0)
    result, _ = set_down(arm, cfg=cfg, odom=lambda: (state["x"], 0.0, 0.0, arm.t))

    assert result["retracted"] is True
    assert result["backed_m"] == pytest.approx(0.30)
    assert arm.presets == [("home", 0.3)]


def test_auto_retract_ignores_forward_and_in_place_turning(monkeypatch):
    arm = Arm(monkeypatch, floor=0.28)
    state = {"pose": (0.0, 0.0, 0.0), "t_open": None}

    def on_sleep(t):
        if arm.let_go_at is not None and state["t_open"] is None:
            state["t_open"] = t
        if state["t_open"] is None:
            return
        dt = t - state["t_open"]
        if dt < 1.0:
            state["pose"] = (0.30, 0.0, 0.0)  # drove forward, not reverse
        elif dt < 2.0:
            state["pose"] = (0.0, 0.0, np.pi / 2)  # turned in place, not reverse
        else:
            state["pose"] = (-0.26, 0.0, np.pi / 2)  # reversed clear

    arm.on_sleep = on_sleep
    cfg = dict(CFG, manual_retract_m=0.25, manual_retract_timeout_s=30.0)
    result, _ = set_down(arm, cfg=cfg, odom=lambda: (*state["pose"], arm.t))

    assert result["retracted"] is True
    assert arm.t >= state["t_open"] + 2.0
    assert arm.presets == [("home", 0.3)]


def test_auto_retract_skips_safely_when_no_odometry(monkeypatch):
    arm = Arm(monkeypatch, floor=0.28)
    cfg = dict(CFG, manual_retract_m=0.25, manual_retract_timeout_s=30.0)
    result, _ = set_down(arm, cfg=cfg, odom=lambda: None)

    assert result["executed"] is True
    assert result["retracted"] is False
    assert result["retract_skipped"] == "no /base/odom"
    assert arm.presets == []


def test_auto_retract_skips_safely_when_odometry_goes_stale(monkeypatch):
    arm = Arm(monkeypatch, floor=0.28)
    state = {"t_open": None, "last_odom": 0.0}

    def on_sleep(t):
        if arm.let_go_at is not None and state["t_open"] is None:
            state["t_open"] = t
        # Keep odometry fresh until 0.5 s after opening, then freeze its timestamp.
        if state["t_open"] is None or t < state["t_open"] + 0.5:
            state["last_odom"] = t

    arm.on_sleep = on_sleep
    cfg = dict(CFG, manual_retract_m=0.25, manual_retract_timeout_s=30.0)
    result, _ = set_down(arm, cfg=cfg, odom=lambda: (-0.10, 0.0, 0.0, state["last_odom"]))

    assert result["executed"] is True
    assert result["retracted"] is False
    assert result["retract_skipped"] == "odometry stopped"
    assert arm.presets == []


def test_auto_retract_times_out_safely_with_progress_heartbeat(monkeypatch):
    arm = Arm(monkeypatch, floor=0.28)
    cfg = dict(CFG, manual_retract_m=0.25, manual_retract_timeout_s=12.0)
    result, ctx = set_down(arm, cfg=cfg, odom=lambda: (0.0, 0.0, 0.0, arm.t))

    assert result["executed"] is True
    assert result["retracted"] is False
    assert result["retract_skipped"] == "timeout"
    assert arm.presets == []
    back_beats = [p for p in ctx.seen if p[0] == "back_out"]
    assert len(back_beats) >= 3  # initial + >=2 periodic heartbeats across 12 s (every 5 s)


def test_auto_retract_progress_never_goes_back(monkeypatch):
    arm = Arm(monkeypatch, floor=0.28)

    def odom():  # back 15 cm, forward 10, back clear
        t = arm.t - start[0] if start else 0.0
        return (-0.15 if t < 6 else (-0.05 if t < 12 else -0.30)) if start else 0.0, 0.0, 0.0, arm.t

    start = []
    arm.on_sleep = lambda t: start.append(t) if arm.let_go_at is not None and not start else None
    result, ctx = set_down(arm, cfg=dict(CFG, manual_retract_m=0.25, manual_retract_timeout_s=30.0), odom=odom)
    assert result["retracted"] is True
    pcts = [p[1] for p in ctx.seen]
    assert pcts == sorted(pcts) and pcts[-1] == 1.0


@pytest.mark.parametrize("opening, cleared", [(True, True), (False, False)])
def test_a_stop_as_the_hand_opens_says_it_holds_nothing(monkeypatch, opening, cleared):
    """The driver holds the last gripper command: an opening under way finishes after the Stop."""
    arm, ctx = Arm(monkeypatch, floor=0.28), context()

    def gripper(position):
        arm.let_go_at = float(arm.q[2])
        arm.position = 0.80 if opening else arm.position

    def checkpoint():
        if arm.let_go_at is not None:
            raise Cancelled()

    arm.gripper, ctx.checkpoint = gripper, checkpoint
    with pytest.raises(Cancelled):
        set_down(arm, ctx=ctx)
    assert ctx.write_world_state.called is cleared


def test_auto_retract_cancel_during_back_out_stops_immediately(monkeypatch):
    arm = Arm(monkeypatch, floor=0.28)
    cancel_at = [None]

    def on_sleep(t):
        if arm.let_go_at is not None and cancel_at[0] is None:
            cancel_at[0] = t + 0.3

    arm.on_sleep = on_sleep
    ctx = context()

    def checkpoint():
        if cancel_at[0] is not None and arm.t >= cancel_at[0]:
            raise Cancelled()

    ctx.checkpoint = checkpoint
    cfg = dict(CFG, manual_retract_m=0.25, manual_retract_timeout_s=30.0)
    with pytest.raises(Cancelled):
        set_down(arm, cfg=cfg, odom=lambda: (0.0, 0.0, 0.0, arm.t), ctx=ctx)
    assert arm.presets == []


def test_auto_retract_that_cannot_go_home_fails(monkeypatch):
    arm = Arm(monkeypatch, floor=0.28)
    arm.preset_ok = False
    arm.last_error = "PLANNING_FAILED"
    state = {"x": 0.0}

    def on_sleep(_t):
        if arm.let_go_at is not None:
            state["x"] = -0.30

    arm.on_sleep = on_sleep
    cfg = dict(CFG, manual_retract_m=0.25, manual_retract_timeout_s=30.0)
    ctx = context()
    with pytest.raises(pm.Refused, match="STOPPED on the way home, the container placed: PLANNING_FAILED"):
        set_down(arm, cfg=cfg, odom=lambda: (state["x"], 0.0, 0.0, arm.t), ctx=ctx)
    ctx.write_world_state.assert_called_with(gripper={"holding": None})  # placed all the same
    assert arm.presets == [("home", 0.3)]


def test_auto_retract_cancel_and_arm_error_during_home_propagate(monkeypatch):
    from capability_engine.driver_state import ControlTaken

    for exc_type in (Cancelled, ControlTaken):
        arm = Arm(monkeypatch, floor=0.28)
        state = {"x": 0.0}

        def on_sleep(_t, state=state, arm=arm):
            if arm.let_go_at is not None:
                state["x"] = -0.30

        def fail_preset(name, speed_scale=None, exc_type=exc_type):
            raise exc_type("stopped")

        arm.on_sleep = on_sleep
        arm.go_to_preset = fail_preset
        cfg = dict(CFG, manual_retract_m=0.25, manual_retract_timeout_s=30.0)
        with pytest.raises(exc_type):
            set_down(arm, cfg=cfg, odom=lambda state=state, arm=arm: (state["x"], 0.0, 0.0, arm.t))


def test_odom_watcher_subscribes_read_only_and_filters_nan():
    from place_container import node as node_mod

    recorded = {}

    class Stub:
        def create_action_subscription(self, msg_type, topic, cb, qos):
            recorded["topic"] = topic
            recorded["cb"] = cb

    odom = node_mod.Capability._odom_watcher(Stub())
    assert recorded["topic"] == "/base/odom"
    assert odom() is None

    def msg(x, y, yaw):
        return SimpleNamespace(
            pose=SimpleNamespace(
                pose=SimpleNamespace(
                    position=SimpleNamespace(x=x, y=y),
                    orientation=SimpleNamespace(x=0.0, y=0.0, z=float(np.sin(yaw / 2)), w=float(np.cos(yaw / 2))),
                )
            )
        )

    recorded["cb"](msg(1.5, -0.5, 0.8))
    sample = odom()
    assert sample is not None
    assert sample[:3] == pytest.approx((1.5, -0.5, 0.8))
    # NaN odometry is ignored, preserving the last valid sample (which will naturally go stale if no more arrive).
    recorded["cb"](msg(float("nan"), 0.0, 0.0))
    assert odom()[:3] == pytest.approx((1.5, -0.5, 0.8))


def test_auto_retract_disabled_when_zero(monkeypatch):
    arm = Arm(monkeypatch, floor=0.28)
    odom = Mock(return_value=(-0.50, 0.0, 0.0, 0.0))
    cfg = dict(CFG, manual_retract_m=0.0, manual_retract_timeout_s=30.0)
    result, ctx = set_down(arm, cfg=cfg, odom=odom)

    assert result["executed"] is True and result["retracted"] is False
    assert arm.presets == []
    assert [p[0] for p in ctx.seen] == ["lower", "open"]


@pytest.mark.parametrize(
    "bad",
    [
        dict(manual_retract_m=-0.1),
        dict(manual_retract_m=1.5),
        dict(manual_retract_m=float("nan")),
        dict(manual_retract_m=0.25, manual_retract_timeout_s=0.0),
        dict(manual_retract_m=0.25, manual_retract_timeout_s=-5.0),
    ],
)
def test_invalid_retract_params_refused_before_motion(monkeypatch, bad):
    arm = Arm(monkeypatch, floor=0.28)
    with pytest.raises(pm.Refused, match="manual_retract_.*nothing moved"):
        set_down(arm, cfg=dict(CFG, **bad))
    assert arm.t == 0.0


# -- the node's part -------------------------------------------------------------------------------------------------


def test_the_fragments_and_the_node_agree_on_the_pose():
    import ast

    import yaml

    here = Path(drive_in.__file__).resolve().parents[1]
    body = ast.parse((here / "place_container" / "node.py").read_text()).body
    params = next(
        n.value
        for n in body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "PARAMS"
    )
    node = {
        k.value: ast.literal_eval(v)
        for k, v in zip(params.keys, params.values, strict=True)
        if k.value.startswith("manual_")
    }
    for name in ("rammp-alternative.yaml",):  # the mock has no params (ros2 launch mock:=true)
        fragment = yaml.safe_load((here / name).read_text())["params"]
        assert {k: v for k, v in fragment.items() if k.startswith("manual_")} == node
    assert len(drive_in.ready_joints(node)) == 7
