"""The live chair line-up: the guide's states and sentences on a fake clock (microwave_grab's dock_guide, copied),
and the node's loop on a scripted camera. No ROS."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_dock_zone import EngineError, apply_instruction, fit_at, node_method

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from microwave_place import dock_guide as G  # noqa: E402
from microwave_place import dock_zone  # noqa: E402

BOUNDS = ((0.80, 0.90), (0.20, 0.30), (-5, 5))
POSE_B = (0.790, -0.252, 1.2)
TARGET = (0.85, 0.25, 0)
MOVE = "Move the chair to the right, about 50 cm"


def guide():
    return G.Guide(0, 120, BOUNDS, 0.01, 2)


def test_guide_states_and_fresh_confirmation():
    g = guide()
    assert g.update(0) == G.LOOKING
    assert g.update(1, POSE_B) == MOVE
    assert g.update(2, TARGET) == G.HOLD
    assert g.update(3, TARGET) == G.READY
    assert not g.accepts(2.9, 3.1)
    assert g.accepts(3.1, 3.2)
    assert not g.accepts(3.1, 6.1)
    assert g.update(4) == G.HOLD
    assert not g.accepts(4.1, 4.2)
    assert g.update(8) == G.UNSEEN
    assert g.update(120) == G.TIMEOUT
    assert MOVE in g.timeout_message()


def test_small_change_keeps_message_and_axis_hysteresis():
    g = guide()
    assert g.update(1, (0.79, 0.16, 0)) == "Move the chair to the right, about 9 cm"
    assert g.update(1.3, (0.77, 0.17, 0)) == "Move the chair to the right, about 9 cm"
    assert g.update(2, (0.775, 0.17, 0)) == "Move the chair to the right, about 8 cm"
    assert g.update(3, (0.73, 0.17, 0)) == "Move the chair back, about 12 cm"


def test_small_overshoot_waits_before_reversing_and_lost_view_keeps_instruction():
    g = guide()
    assert g.update(1, (0.85, 0.19, 0)) == "Move the chair to the right, about 6 cm"
    assert g.update(2) == g.last_advice
    assert g.update(3, (0.85, 0.31, 0)) == G.HOLD
    assert g.update(4, (0.85, 0.31, 0)) == G.HOLD
    assert g.update(5, (0.85, 0.31, 0)) == "Move the chair to the left, about 6 cm"


def test_missing_observation_differs_from_missing_camera():
    g = guide()
    assert g.update(0, fault=True) == G.FAULT
    assert g.update(5) == G.UNSEEN
    assert G.locate_fault("last reasons: no TF arm_mount <- scene_camera")
    assert G.locate_fault("SAM3 service /sam3/detect not available")
    assert not G.locate_fault("last reasons: SAM3 found no 'microwave cavity'")
    assert guide().update(5) == G.UNSEEN
    assert g.update(6, POSE_B) == MOVE
    assert g.update(7, fault=True) == MOVE
    assert g.update(11, fault=True) == G.FAULT


def test_pose_b_first_move_reduces_lateral_miss_under_rigid_transform():
    fit = fit_at(*POSE_B)
    moved = dock_zone.pose_from_fit(apply_instruction(fit, MOVE))
    assert BOUNDS[1][0] <= moved[1] <= BOUNDS[1][1]
    assert moved[0] == pytest.approx(POSE_B[0])
    assert moved[2] == pytest.approx(POSE_B[2])


class Cancelled(Exception):
    pass


class NotLocated(Exception):
    pass


def scripted(poses, *, panel=False, cancel_at=None, duration=120):
    """The node's _line_up_dock on a camera that returns the fits of `poses` (None: not located), one a second."""
    import json

    clock = SimpleNamespace(now=0)
    poses = iter(poses)
    detector = SimpleNamespace(NotLocated=NotLocated, SceneCamera=Mock())
    ctx = SimpleNamespace(dock_ui=Mock() if panel else None, dock_press=None)

    def checkpoint():
        if cancel_at is not None and clock.now >= cancel_at:
            raise Cancelled()

    ctx.checkpoint = checkpoint

    def locate(*args, **kwargs):
        clock.now += 1
        kwargs["checkpoint"]()
        pose = next(poses)
        if pose is None:
            raise NotLocated("last reasons: SAM3 found no 'inside of microwave'")
        if panel and ctx.dock_ui.send.call_args.args[0] == G.READY:
            ctx.dock_press = clock.now - 0.25
        return {"fit": fit_at(*pose), "scene": {"stamp": clock.now}}

    detector.locate = Mock(side_effect=locate)
    scope = dict(
        dock_guide=G,
        dock_zone=dock_zone,
        json=json,
        EngineError=EngineError,
        microwave_detection=detector,
        rammp_arm=SimpleNamespace(FRAME="arm_mount"),
        time=SimpleNamespace(monotonic=lambda: clock.now),
    )
    cfg = dict(dock_check=True, dock_line_up_s=duration, frames=3, timeout_s=20.0, agree_m=0.01, agree_deg=2.0)
    cfg.update({f"dock_{axis}": pair for axis, pair in zip(dock_zone.AXES, BOUNDS, strict=True)})
    node = SimpleNamespace(cfg=cfg, _save=lambda name, record: None)
    node._check_dock = lambda fit, log, refuse=True: node_method("_check_dock", scope)(node, fit, log, refuse=refuse)
    log = Mock()
    return (
        lambda: node_method("_line_up_dock", scope)(node, ctx, log, ("depth", "info", "detections")),
        ctx,
        log,
        detector,
    )


def said(log):
    prefix = "dock guide: "
    return [call.args[0].removeprefix(prefix) for call in log.call_args_list if call.args[0].startswith(prefix)]


@pytest.mark.parametrize("panel", [False, True])
def test_node_guides_from_todays_parking_and_refits_before_the_place(panel):
    poses = [POSE_B, (0.85, -0.03, 0), (0.85, 0.15, 0), TARGET, TARGET, TARGET]
    if panel:
        poses.append(TARGET)
    line_up, ctx, log, detector = scripted(poses, panel=panel)
    loc, record = line_up()
    assert record["inside"] and loc["scene"]["stamp"] == len(poses)
    messages = said(log)
    assert messages.index(MOVE) < messages.index(G.HOLD) < messages.index(G.READY)
    assert "Move the chair to the right, about 30 cm" in messages
    assert [call.args[3] for call in detector.locate.call_args_list] == [3] + [1] * (5 if panel else 4) + [3]
    assert detector.SceneCamera.call_count == 1
    if panel:
        buttons = [{"button_id": "place", "label": "Put in"}, {"button_id": "stop", "label": "Stop"}]
        assert any(call.args == (G.READY, buttons) for call in ctx.dock_ui.send.call_args_list)


def test_start_inside_goes_straight_on():
    line_up, ctx, log, detector = scripted([TARGET], panel=True)
    _, record = line_up()
    assert record["inside"] and detector.locate.call_count == 1
    assert G.READY not in [call.args[0] for call in ctx.dock_ui.send.call_args_list]


def test_cancel_while_lining_up():
    line_up, _, _, _ = scripted([POSE_B], cancel_at=2)
    with pytest.raises(Cancelled):
        line_up()


def test_timeout_refuses_with_the_last_instruction():
    line_up, _, _, _ = scripted([POSE_B, None, None], duration=3)
    with pytest.raises(EngineError, match=MOVE) as error:
        line_up()
    assert error.value.recoverable and error.value.error_code == "refused"


def test_chair_moved_after_the_confirmation_is_not_accepted():
    outside = (0.85, 0.15, 0)
    line_up, _, _, _ = scripted([POSE_B, TARGET, TARGET, TARGET, outside, outside], panel=True, duration=6)
    with pytest.raises(EngineError, match=G.TIMEOUT):
        line_up()
