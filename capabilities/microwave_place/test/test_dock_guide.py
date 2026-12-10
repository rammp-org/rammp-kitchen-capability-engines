"""Offline dock line-up with a scripted camera and a fake clock (microwave_grab's guide and its tests, with this
task's sentence and button)."""

import json
import sys
from math import hypot
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_dock_zone import EngineError, apply_instruction, fit_at, node_method

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from microwave_place import dock_guide as G  # noqa: E402
from microwave_place import dock_zone, fit_worker, microwave_detection  # noqa: E402

BOUNDS = ((0.80, 0.90), (0.20, 0.30), (-5, 5))
POSE_B = (0.790, -0.252, 1.2)
TARGET = (0.85, 0.25, 0)
MOVE = "Move the chair to the right, about 50 cm"


@pytest.fixture(autouse=True)
def fit_here(monkeypatch):
    """locate's fits in this process, not fit_worker's: the fits here are fakes."""
    monkeypatch.setattr(fit_worker, "start", lambda: None)
    monkeypatch.setattr(
        fit_worker,
        "fit",
        lambda shot, checkpoint=None: microwave_detection.fit_interior(
            shot["depth_m"], shot["K"], shot["world_T_cam"], shot["mask"]
        ),
    )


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


def test_large_sideways_miss_backs_up_before_moving_right():
    bounds = ((0.80, 0.90), (0.30, 0.40), (-5, 5))
    g = G.Guide(0, 120, bounds, 0.01, 2, back_up_m=0.15)
    assert g.update(1, POSE_B) == "Move the chair back, about 26 cm"
    assert g.update(2, (1.049, POSE_B[1], POSE_B[2])) == "Move the chair back, about 1 cm"
    assert g.update(3, (1.05, POSE_B[1], POSE_B[2])) == "Move the chair to the right, about 60 cm"
    assert g.update(3.9, (0.7, 0.15, 55), still=False) == "Move the chair to the right, about 60 cm"
    assert g.update(4, (1.05, 0.35, 0)) == "Move the chair closer, about 20 cm"
    assert g.update(5, (0.85, 0.35, 0)) == G.HOLD
    assert g.update(6, (0.85, 0.35, 0)) == G.READY


def test_retreat_first_keeps_small_corrections_and_handles_both_sides():
    g = G.Guide(0, 120, BOUNDS, 0.01, 2, back_up_m=0.15)
    assert g.update(1, (0.85, 0.16, 0)) == "Move the chair to the right, about 9 cm"
    assert g.update(2, (0.85, 0.55, 0)) == "Move the chair back, about 20 cm"
    assert g.update(3, (1.06, 0.55, 0)) == "Move the chair to the left, about 30 cm"


def test_off_square_route_corrects_heading_at_the_backed_off_depth():
    bounds = ((0.80, 0.90), (0.30, 0.40), (-5, 5))
    g = G.Guide(0, 120, bounds, 0.01, 2, back_up_m=0.15)
    assert g.update(1, (0.807, -0.234, -6.5)) == "Move the chair back, about 25 cm"
    assert g.update(2, (1.05, -0.234, -6.5)) == "Turn the chair to the right, about 6 deg"
    assert g.update(3, (1.05, -0.10, 0)) == "Move the chair to the right, about 45 cm"
    assert g.update(4, (1.05, 0.29, 0)) == "Move the chair to the right, about 6 cm"
    assert g.update(5, (1.05, 0.35, 0)) == "Move the chair closer, about 20 cm"


class Cancelled(Exception):
    pass


class NotLocated(Exception):
    pass


def scripted(poses, *, panel=False, cancel_at=None, duration=120, speeds=(), period=None):
    """The node's _line_up_dock on a camera that returns the fits of `poses` (None: not located), a second a frame
    (or `period`), with the base's odometry at `speeds` (None: no odometry) four times a second meanwhile."""
    clock = SimpleNamespace(now=0)
    poses, speeds = iter(poses), iter(speeds)
    detector = SimpleNamespace(NotLocated=NotLocated, SceneCamera=Mock())
    ctx = SimpleNamespace(dock_ui=Mock() if panel else None, dock_press=None)

    def checkpoint():
        if cancel_at is not None and clock.now >= cancel_at:
            raise Cancelled()

    ctx.checkpoint = checkpoint

    def locate(*args, **kwargs):
        speed = next(speeds, 0.0)
        velocity = SimpleNamespace(linear=SimpleNamespace(x=speed, y=0.0), angular=SimpleNamespace(z=0.0))
        odom = SimpleNamespace(twist=SimpleNamespace(twist=velocity))
        callback = node.create_action_subscription.call_args.args[2]
        wait = 1.0 if period is None else period * args[3]
        for _ in range(round(wait * 4)):
            clock.now += 0.25
            if speed is not None:
                callback(odom)
        assert wait <= args[4] or duration < 5
        kwargs["checkpoint"]()
        pose = next(poses)
        if pose is None:
            raise NotLocated("last reasons: SAM3 found no 'inside of microwave'")
        if isinstance(pose, str):
            raise NotLocated(pose)
        if panel and ctx.dock_ui.send.call_args.args[0] == G.READY:
            ctx.dock_press = clock.now - 0.25
        return {"fit": fit_at(*pose), "scene": {"stamp": clock.now}, "asked": args[3]}

    detector.locate = Mock(side_effect=locate)
    scope = dict(
        dock_guide=G,
        dock_zone=dock_zone,
        json=json,
        hypot=hypot,
        Odometry=object,
        ODOM_TOPIC="/base/odom",
        qos_profile_sensor_data=object(),
        EngineError=EngineError,
        microwave_detection=detector,
        rammp_arm=SimpleNamespace(FRAME="arm_mount"),
        time=SimpleNamespace(monotonic=lambda: clock.now),
    )
    cfg = dict(dock_check=True, dock_line_up_s=duration, frames=3, timeout_s=20.0, agree_m=0.01, agree_deg=2.0)
    cfg.update({f"dock_{axis}": pair for axis, pair in zip(dock_zone.AXES, BOUNDS, strict=True)})
    node = SimpleNamespace(cfg=cfg, _save=lambda name, record: None, create_action_subscription=Mock())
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


def asked(detector):
    return [call.args[3] for call in detector.locate.call_args_list]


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
    assert asked(detector) == [3] + [1] * (5 if panel else 4) + [3]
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


def test_crawl_below_camera_agreement_does_not_start_motion():
    # Camera poses agree to 1 cm, but the chair creeps at 3 mm/s.
    poses = [POSE_B, (0.880, 0.25, 0), (0.877, 0.25, 0), (0.874, 0.25, 0), *[TARGET] * 4]
    line_up, _, _, detector = scripted(poses, speeds=[0.0, 0.003, 0.003, 0.003])
    line_up()
    assert asked(detector) == [3] + [1] * 6 + [3]


def test_odometry_motion_during_refit_blocks_the_place_even_when_fits_match():
    line_up, _, _, _ = scripted(
        [POSE_B, TARGET, TARGET, TARGET, TARGET], speeds=[0.0, 0.0, 0.0, 0.003, 0.0], duration=4.5
    )
    with pytest.raises(EngineError, match=G.TIMEOUT):
        line_up()


def test_stillness_requires_fresh_odometry():
    odom = G.ChairStillness()
    assert not odom.still_since(5, 4)
    odom.observe(5, 0.003, 0.0)
    odom.observe(5.1, 0.0, 0.0)
    assert not odom.still_since(5.1, 4)
    assert odom.still_since(5.1, 5.01)
    assert not odom.still_since(6, 5.01)
    odom.observe(6.1, 0.0, 0.0)
    assert not odom.still_since(6.1, 5.01)


@pytest.mark.parametrize("frames", [1, 3])
def test_a_completed_fit_leaves_no_extra_detector_request(monkeypatch, frames):
    detector = Mock()
    detector.collect.return_value = (dict(depth_m=None, K=None, world_T_cam=None, mask=None), None)
    fit = dict(point=TARGET, insertion_axis=[1.0, 0.0, 0.0], floor_z=0.23)
    fitting = Mock(side_effect=[microwave_detection.NotDetected("view cut off"), *[fit] * frames])
    monkeypatch.setattr(microwave_detection, "fit_interior", fitting)

    result = microwave_detection.locate(None, "arm_mount", (), frames, 3.0, 0.01, 2.0, Mock(), camera=detector)

    assert result["frames"] == frames
    assert detector.request.call_count == frames + 1
    detector.cancel.assert_not_called()


@pytest.mark.parametrize("initial_odom", [None, 0.0])
def test_no_odometry_falls_back_once_and_waits_for_confirmation_span(initial_odom):
    line_up, _, log, detector = scripted([POSE_B, *[TARGET] * 8], speeds=[initial_odom, *[None] * 8])
    line_up()
    assert log.call_args_list.count(((f"dock guide: {G.NO_ODOMETRY}",), {})) == 1
    assert len(detector.locate.call_args_list) == 9
    assert detector.locate.call_args.kwargs["min_span_s"] == 6.0


def test_fit_only_needs_three_camera_stamps_and_does_not_accept_crawl():
    g = guide()
    for i in range(9):
        assert g.update(i, (0.88 - 0.003 * i, 0.25, 0), fit_only=True, stamp=float(i)) == G.HOLD
    assert g.update(9, TARGET, fit_only=True, stamp=9.0) == G.HOLD
    assert g.update(12, TARGET, fit_only=True, stamp=11.0) == G.HOLD
    g.observe_fit(3.0, 1)
    assert g.update(13, TARGET, fit_only=True, stamp=13.0) == G.HOLD
    assert g.update(15, TARGET, fit_only=True, stamp=15.0) == G.READY


@pytest.mark.parametrize("period", [2.0, 3.5])
def test_slow_fits_reach_ready_without_false_camera_fault(period):
    line_up, _, log, _ = scripted([POSE_B, TARGET, TARGET, TARGET], period=period)
    line_up()
    messages = said(log)
    assert G.HOLD in messages and G.READY in messages
    assert G.UNSEEN not in messages and G.FAULT not in messages


def test_a_pending_slow_reply_does_not_report_a_vision_fault():
    g = guide()
    g.observe_fit(10.5, 3)
    assert not G.locate_fault("no 1 consecutive detected frames (last reasons: -)")
    assert g.update(4, TARGET) == G.HOLD
    assert g.update(8, locating=True) == G.HOLD
    assert g.update(8.1, TARGET) == G.READY


def test_confirmation_fit_spans_four_seconds_and_skips_a_creeping_sequence(monkeypatch):
    stamps = iter(range(9))
    detector = Mock()
    detector.collect.side_effect = lambda *_: (
        dict(depth_m=None, K=None, world_T_cam=None, mask=None, stamp=next(stamps)),
        None,
    )
    points = [(0.88 - 0.003 * t, 0.25, 0.0) for t in range(5)] + [(0.868, 0.25, 0.0)] * 4
    fitting = Mock(side_effect=[dict(point=point, insertion_axis=[1.0, 0.0, 0.0], floor_z=0.23) for point in points])
    monkeypatch.setattr(microwave_detection, "fit_interior", fitting)

    result = microwave_detection.locate(
        None, "arm_mount", (), 3, 10.0, 0.01, 2.0, Mock(), camera=detector, min_span_s=4.0
    )

    assert result["asked"] == 6
    assert result["frames"] == 5
    detector.cancel.assert_not_called()


def test_camera_confirmation_tolerates_a_missed_pair_but_requires_fresh_fits(monkeypatch):
    detector = Mock()

    def make_shot(stamp):
        return dict(depth_m=None, K=None, world_T_cam=None, mask=None, stamp=stamp), None

    detector.collect.side_effect = [make_shot(0.0), (None, "no depth frame"), make_shot(2.0), make_shot(4.0)]
    monkeypatch.setattr(
        microwave_detection,
        "fit_interior",
        Mock(return_value=dict(point=TARGET, insertion_axis=[1, 0, 0], floor_z=0.23)),
    )
    result = microwave_detection.locate(
        None, "arm_mount", (), 3, 10.0, 0.01, 2.0, Mock(), camera=detector, min_span_s=4.0, max_sample_gap_s=2.5
    )
    assert result["asked"] == 4
    assert result["frames"] == 3


def test_pairing_losses_follow_fit_cadence_and_a_fit_resets_them():
    g = guide()
    g.observe_fit(3.5, 1)
    reason = f"no 1 consecutive detected frames (last reasons: {G.PAIRING_MISS})"
    assert [g.locate_problem(t, reason) for t in (1.0, 2.0, 7.9)] == [(False, True)] * 3
    assert g.locate_problem(8.0, reason) == (True, False)
    g.observe_fit(3.5, 1)
    assert g.locate_problem(12.0, reason) == (False, True)
    assert g.locate_problem(16.0, reason) == (False, True)
    assert g.locate_problem(16.5, f"last reasons: no cavity mask; {G.PAIRING_MISS})") == (False, False)
    assert g.locate_problem(22.0, reason) == (False, True)
    assert g.locate_problem(22.1, "last reasons: no TF arm_mount <- scene_camera") == (True, False)


def test_two_missed_pairs_after_an_occlusion_do_not_speak_a_vision_fault():
    reason = f"no 1 consecutive detected frames (last reasons: {G.PAIRING_MISS})"
    line_up, _, log, _ = scripted([POSE_B, None, reason, reason, TARGET, TARGET, TARGET], period=2.5)
    line_up()
    messages = said(log)
    assert G.FAULT not in messages and G.READY in messages
