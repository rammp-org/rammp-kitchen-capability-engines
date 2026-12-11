"""Offline dock line-up with a scripted camera and a fake clock."""

import sys
from math import atan2
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_dock_zone import apply_instruction, dock_node, fit_at, load_node
from test_microwave_grab_ui_flow import EngineError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from microwave_grab import dock_guide as G
from microwave_grab import dock_zone, microwave_detection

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


def scripted(poses, *, panel=False, cancel_at=None, duration=120, speeds=(), period=None):
    clock = SimpleNamespace(now=0)
    speeds = iter(speeds)
    odometry_x = [0.0]
    cls = load_node(
        {"_grab_collision_world", "_check_dock", "_line_up_dock"},
        dock_guide=G,
        atan2=atan2,
        Odometry=object,
        ODOM_TOPIC="/base/odom",
        qos_profile_sensor_data=object(),
        time=SimpleNamespace(monotonic=lambda: clock.now),
        UI_MOVING={"pick_from_microwave": "Grabbing the tupperware: the arm is moving."},
    )
    node = dock_node(cls, fit_at(*POSE_B))
    node.create_action_subscription = Mock()
    node.cfg.update(
        cavity_model=True, dock_line_up_s=duration, frames=3, timeout_s=20.0, cavity_heading="oven", planner_config=""
    )
    node.cfg.update({f"dock_{axis}": pair for axis, pair in zip(dock_zone.AXES, BOUNDS, strict=True)})
    scope = cls._grab_collision_world.__wrapped__.__globals__
    detector = scope["microwave_detection"]
    detector.SceneCamera = Mock()
    detector.FLOOR = 0.016
    scope["collision_world"].planner_settings = Mock(return_value=(0, "", set()))
    scope["collision_world"].robot_spheres = Mock()
    scope["collision_world"].cavity_boxes = Mock(return_value=[])
    ctx = SimpleNamespace(dock_ui=Mock() if panel else None, dock_press=None, progress=Mock())

    def checkpoint():
        if cancel_at is not None and clock.now >= cancel_at:
            raise Cancelled()

    ctx.checkpoint = checkpoint

    def next_fit(*args, **kwargs):
        # Planning can start only once line-up gave back a fresh final fit.
        assert node.arm.mock_calls == []
        speed = next(speeds, 0.0)
        callback = node.create_action_subscription.call_args.args[2]
        wait = 1.0 if period is None else period * args[3]
        for _ in range(round(wait * 4)):
            clock.now += 0.25
            if speed is not None:
                odometry_x[0] += speed * 0.25  # the chair driving at `speed` (m/s)
                position = SimpleNamespace(x=odometry_x[0], y=0.0)
                level = SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
                callback(
                    SimpleNamespace(pose=SimpleNamespace(pose=SimpleNamespace(position=position, orientation=level)))
                )
        assert wait <= args[4] or duration < 5
        kwargs["checkpoint"]()
        pose = next(poses)
        if pose is None:
            raise detector.NotLocated("last reasons: SAM3 found no 'microwave cavity'")
        if isinstance(pose, str):
            raise detector.NotLocated(pose)
        if panel and ctx.dock_ui.send.call_args.args[0] == G.READY:
            ctx.dock_press = clock.now - 0.25
        return {"fit": fit_at(*pose), "scene": {"stamp": clock.now}, "asked": args[3]}

    detector.locate.side_effect = next_fit
    return node, ctx, Mock(), detector


@pytest.mark.parametrize("panel", [False, True])
def test_node_guides_from_pose_b_and_refits_before_planner(panel):
    poses = [POSE_B, (0.85, -0.03, 0), (0.85, 0.15, 0), TARGET, TARGET, TARGET]
    if panel:
        poses.append(TARGET)
    node, ctx, log, detector = scripted(iter(poses), panel=panel)
    with node._grab_collision_world(ctx, log, check_dock=True) as scene:
        assert scene["dock"]["inside"]
    messages = [
        call.args[0].removeprefix("dock guide: ")
        for call in log.call_args_list
        if call.args[0].startswith("dock guide: ")
    ]
    assert messages.index(MOVE) < messages.index(G.HOLD) < messages.index(G.READY)
    assert "Move the chair to the right, about 30 cm" in messages
    frames_calls = [call.args[3] for call in detector.locate.call_args_list]
    assert frames_calls == [3] + [1] * (5 if panel else 4) + [3]
    dock_saves = [call for call in node._save.call_args_list if call.args[0] == "last_dock.json"]
    assert len(dock_saves) == 1
    assert dock_saves[0].args[1]["inside"]
    assert [call.args[2] for call in ctx.progress.call_args_list if call.args[0] == "dock"] == messages
    assert not any(call.args[0].startswith("dock: ") for call in log.call_args_list)
    assert detector.SceneCamera.call_count == 1
    assert node.arm.set_obstacles.call_count == 2
    if panel:
        assert any(
            call.args
            == (G.READY, [{"button_id": "take_out", "label": "Take out"}, {"button_id": "stop", "label": "Stop"}])
            for call in ctx.dock_ui.send.call_args_list
        )


def test_start_inside_bypasses_ready_and_extra_fits():
    node, ctx, log, detector = scripted(iter([TARGET]), panel=True)
    with node._grab_collision_world(ctx, log, check_dock=True):
        pass
    assert detector.locate.call_count == 1
    assert G.READY not in [call.args[0] for call in ctx.dock_ui.send.call_args_list]


def test_cancel_mid_fit_keeps_arm_and_planner_untouched():
    node, ctx, log, _ = scripted(iter([POSE_B]), cancel_at=2)
    with pytest.raises(Cancelled), node._grab_collision_world(ctx, log, check_dock=True):
        pytest.fail("line-up continued after cancel")
    assert node.arm.mock_calls == []


def test_timeout_keeps_last_advice_and_never_contacts_planner():
    node, ctx, log, _ = scripted(iter([POSE_B, None, None]), duration=3)
    with pytest.raises(EngineError, match=MOVE) as error, node._grab_collision_world(ctx, log, check_dock=True):
        pytest.fail("line-up continued after timeout")
    assert error.value.recoverable
    assert node.arm.mock_calls == []


def test_moved_after_confirmation_cannot_reach_planner():
    outside = (0.85, 0.15, 0)
    node, ctx, log, _ = scripted(iter([POSE_B, TARGET, TARGET, TARGET, outside, outside]), panel=True, duration=6)
    with pytest.raises(EngineError, match=G.TIMEOUT), node._grab_collision_world(ctx, log, check_dock=True):
        pytest.fail("a moved chair was accepted")
    assert node.arm.mock_calls == []


def test_crawl_below_camera_agreement_does_not_start_motion():
    # Camera poses agree to 1 cm, but the chair creeps at 3 mm/s.
    poses = [POSE_B, (0.880, 0.25, 0), (0.877, 0.25, 0), (0.874, 0.25, 0), *[TARGET] * 4]
    speeds = [0.0, 0.02, 0.02, 0.02]
    node, ctx, log, detector = scripted(iter(poses), speeds=speeds)
    with node._grab_collision_world(ctx, log, check_dock=True):
        pass
    frames_calls = [call.args[3] for call in detector.locate.call_args_list]
    assert frames_calls == [3] + [1] * 6 + [3]
    assert node.arm.set_obstacles.call_count == 2


def test_odometry_motion_during_refit_blocks_arm_even_when_fits_match():
    node, ctx, log, _ = scripted(
        iter([POSE_B, TARGET, TARGET, TARGET, TARGET]), speeds=[0.0, 0.0, 0.0, 0.02, 0.0], duration=4.5
    )
    with pytest.raises(EngineError, match=G.TIMEOUT), node._grab_collision_world(ctx, log, check_dock=True):
        pytest.fail("world loaded while the chair was moving")
    assert node.arm.mock_calls == []


def test_stillness_requires_fresh_odometry():
    odom = G.ChairStillness()
    assert not odom.still_since(5, 4)
    odom.observe(5.0, 0.0, 0.0, 0.0)
    odom.observe(5.05, 0.006, 0.0, 0.0)  # 6 mm: moving
    assert not odom.still_since(5.05, 4)
    for k in range(1, 8):  # parked at the new spot, 10 Hz
        odom.observe(5.0 + k / 10, 0.006, 0.0, 0.0)
    assert not odom.still_since(5.6, 5.55)  # the move is still inside the 0.6 s window
    assert odom.still_since(5.7, 5.61)
    assert not odom.still_since(6.3, 5.61)  # stale
    odom.observe(6.3, 0.006, 0.0, 0.0)
    assert not odom.still_since(6.3, 5.61)


def test_stillness_from_the_pose_not_the_twist():
    odom = G.ChairStillness()
    for k in range(10):  # 50 Hz, a parked chair's 0.7 mm jitter
        odom.observe(1 + k / 50, 0.0007 * (k % 2), 0.0, 0.0)
    assert odom.still_since(1.18, 1.03)
    odom.observe(1.2, 0.006, 0.0, 0.0)  # 6 mm within 0.6 s: moving
    assert not odom.still_since(1.2, 1.03)
    odom.observe(1.9, 0.006, 0.0, 0.0)
    odom.observe(1.92, 0.006, 0.0, G.radians(1.2))  # turning 1.2 deg
    assert not odom.still_since(1.92, 1.91)


def headed(monkeypatch, headings_deg, frames, **kwargs):
    """locate on scripted fits of these headings, one per detector frame."""
    detector = Mock()
    detector.collect.side_effect = [
        (dict(depth_m=None, K=None, world_T_cam=None, mask=None, stamp=float(i)), None)
        for i in range(len(headings_deg))
    ] + [(None, None)]  # then the detector's wait runs out
    fits = [
        dict(point=TARGET, insertion_axis=[np.cos(np.radians(h)), np.sin(np.radians(h)), 0.0], floor_z=0.23, deg=h)
        for h in headings_deg
    ]
    monkeypatch.setattr(microwave_detection, "fit_interior", Mock(side_effect=fits))
    return microwave_detection.locate(None, "arm_mount", (), frames, 3.0, 0.01, 2.0, Mock(), camera=detector, **kwargs)


def test_parked_fit_drops_an_outlier_and_acts_on_the_median_heading(monkeypatch):
    result = headed(monkeypatch, [3.4, 9.0, 2.6, 3.1, 2.9], 5)
    assert result["frames"] == 4 and result["asked"] == 5
    assert result["fit"]["deg"] in (2.9, 3.1)  # nearest the median of the four kept (3.0)
    assert np.degrees(np.arctan2(result["insertion_axis"][1], result["insertion_axis"][0])) == pytest.approx(3.0)


def test_parked_fit_waits_until_most_of_the_window_agrees(monkeypatch):
    result = headed(monkeypatch, [0.0, 4.0, 8.0, 8.5], 3)
    assert result["asked"] == 4 and result["frames"] == 2 and result["fit"]["deg"] in (8.0, 8.5)
    with pytest.raises(microwave_detection.NotLocated, match="no 3 consecutive detected frames"):
        headed(monkeypatch, [0.0, 4.0, 8.0], 3)


def test_moving_chair_fit_still_needs_every_frame_to_agree(monkeypatch):
    with pytest.raises(microwave_detection.NotLocated):
        headed(monkeypatch, [3.0, 9.0, 3.1, 2.9, 3.0], 5, min_span_s=3.0)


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
    poses = [POSE_B, *[TARGET] * 8]
    node, ctx, log, detector = scripted(iter(poses), speeds=[initial_odom, *[None] * 8])
    with node._grab_collision_world(ctx, log, check_dock=True):
        pass
    assert log.call_args_list.count(((f"dock guide: {G.NO_ODOMETRY}",), {})) == 1
    assert len(detector.locate.call_args_list) == 9
    assert detector.locate.call_args.kwargs["min_span_s"] == 6.0
    assert node.arm.set_obstacles.call_count == 2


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
    node, ctx, log, _ = scripted(iter([POSE_B, TARGET, TARGET, TARGET]), period=period)
    with node._grab_collision_world(ctx, log, check_dock=True):
        pass
    messages = [entry.args[0] for entry in log.call_args_list]
    assert f"dock guide: {G.HOLD}" in messages and f"dock guide: {G.READY}" in messages
    assert not any(word in messages for word in (f"dock guide: {G.UNSEEN}", f"dock guide: {G.FAULT}"))
    assert node.arm.set_obstacles.call_count == 2


def test_a_pending_slow_reply_does_not_report_a_vision_fault():
    g = guide()
    g.observe_fit(10.5, 3)
    assert not G.locate_fault("no 1 consecutive detected frames (last reasons: -)")
    assert g.update(4, TARGET) == G.HOLD
    assert g.update(8, locating=True) == G.HOLD
    assert g.update(8.1, TARGET) == G.READY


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
    poses = iter([POSE_B, None, reason, reason, TARGET, TARGET, TARGET])
    node, ctx, log, _ = scripted(poses, period=2.5)
    with node._grab_collision_world(ctx, log, check_dock=True):
        pass
    messages = [entry.args[0] for entry in log.call_args_list]
    assert f"dock guide: {G.FAULT}" not in messages
    assert f"dock guide: {G.READY}" in messages
    assert node.arm.set_obstacles.call_count == 2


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
