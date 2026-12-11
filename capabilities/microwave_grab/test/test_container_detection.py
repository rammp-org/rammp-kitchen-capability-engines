"""Offline regression checks for container-only depth selection and frame agreement."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "container_detection", Path(__file__).parents[1] / "microwave_grab" / "rim_detection.py"
)
detection = importlib.util.module_from_spec(spec)
spec.loader.exec_module(detection)


def test_nearest_50_valid_points_and_transform():
    depth = 0.4 + np.arange(400).reshape(20, 20) * 0.00001
    mask = np.ones_like(depth, dtype=bool)
    depth[5, 5] = np.nan
    depth[6, 6] = 0.1
    depth[7, 7] = 2.1
    mask[8, 8] = False
    transform = np.eye(4)
    transform[:3, 3] = [1, 2, 3]
    point, info = detection.container_point(depth, mask, np.eye(3), transform)
    zs = depth.ravel()[:50]
    us = np.arange(50) % 20
    vs = np.arange(50) // 20
    np.testing.assert_allclose(point, [1 + (us * zs).mean(), 2 + (vs * zs).mean(), 3 + zs.mean()])
    assert len(info["pixels_uv"]) == 50


def test_isolated_near_and_far_spikes_rejected_before_nearest_selection():
    depth = np.full((20, 20), 0.5)
    depth[8, 8], depth[10, 10] = 0.25, 1.5
    point, info = detection.container_point(depth, np.ones_like(depth, bool), np.eye(3), np.eye(4))
    assert point[2] == pytest.approx(0.5)
    assert info["depth_outliers_px"] == 2
    assert [8, 8] not in info["pixels_uv"]
    assert [10, 10] not in info["pixels_uv"]


def test_real_depth_slope_preserved():
    depth = np.tile(np.linspace(0.4, 0.6, 40), (40, 1))
    ys, xs, stats = detection.select_depth_pixels(depth, np.ones_like(depth, bool))
    assert len(xs) == 50
    assert stats["depth_outliers_px"] == 0
    assert np.mean(depth[ys, xs]) < 0.41


def test_sparse_mask_support_refused():
    depth = np.full((30, 30), 0.5)
    mask = np.zeros_like(depth, bool)
    mask[::4, ::4] = True
    point, why = detection.container_point(depth, mask, np.eye(3), np.eye(4))
    assert point is None
    assert "filtered" in why


def test_too_few_valid_points_refused():
    point, why = detection.container_point(np.ones((2, 2)), np.ones((2, 2), bool), np.eye(3), np.eye(4))
    assert point is None
    assert "need 50" in why


def test_a_streak_uses_the_pose_each_frame_was_taken_with():
    """A brim frame carries the pose looked up when it was taken: by the end of a slow streak tf2 (10 s) no longer
    has the first frame's stamp, as on the robot 2026-12-07."""
    mask = np.ones((20, 20), bool)
    poses = [np.eye(4) for _ in range(3)]
    for i, pose in enumerate(poses):
        pose[2, 3] = i  # each frame's camera 1 m higher
    shots = iter(dict(container=mask, depth_m=np.full((20, 20), 0.5), depth_msg=None, pose=pose) for pose in poses)

    def tf_gone(msg):
        raise LookupError("extrapolation into the past")

    camera = SimpleNamespace(shot=lambda *args: (next(shots), None), K=lambda: np.eye(3), _pose=tf_gone)
    result = detection.detect_container(camera, "container", 0.5, 3, 0.85, 5, lambda msg: None, lambda: None)
    assert result["point"][2] == pytest.approx(0.5 + 1.0)  # the mean of the three frames' own poses


@pytest.mark.parametrize("disagree", [False, True])
def test_frame_averaging_and_agreement_reset(disagree):
    mask = np.ones((20, 20), bool)
    other = np.zeros_like(mask)
    other[:, :1] = True
    depths = [0.4, 0.5, 0.6] if not disagree else [0.3, 0.35, 0.4, 0.5, 0.6]
    masks = [mask] * len(depths)
    if disagree:
        masks[1] = other
    shots = iter(
        dict(container=m, depth_m=np.full((20, 20), z), depth_msg=None) for m, z in zip(masks, depths, strict=True)
    )
    camera = SimpleNamespace(shot=lambda *args: (next(shots), None), K=lambda: np.eye(3), _pose=lambda msg: np.eye(4))
    result = detection.detect_container(camera, "container", 0.5, 3, 0.85, 5, lambda msg: None, lambda: None)
    assert result["attempts"] == len(depths)
    assert result["point"][2] == pytest.approx(0.5)
    assert result["iou_min"] == 1.0
    assert len(result["info"]["depths_m"]) == 3
    assert all(len(d) == 50 for d in result["info"]["depths_m"])
    if disagree:
        assert result["rejected"]["masks disagree with the streak"] == 2


def test_brim_detector_selects_the_best_brim_and_restores_raw_pixel_coordinates():
    from unittest.mock import Mock

    image = np.arange(6).reshape(2, 3, 1)
    expected = np.array([[0, 1, 0], [0, 0, 1]])
    masks = Mock()
    masks.data = {2: Mock()}
    masks.data[2].cpu().numpy.return_value = np.rot90(expected)
    model = Mock()
    model.predict.return_value = [
        SimpleNamespace(
            masks=masks,
            names={0: "lid", 1: "grabber"},
            boxes=SimpleNamespace(cls=np.array([0, 1, 1]), conf=np.array([0.97, 0.71, 0.81])),
        )
    ]
    pose = np.eye(4)
    pose[2, :3] = [1.0, 0.0, 0.0]

    mask, score = detection.brim_mask(model, image, pose)

    np.testing.assert_array_equal(model.predict.call_args.args[0], np.rot90(image))
    assert model.predict.call_args.kwargs == dict(conf=0.5, retina_masks=True, verbose=False)
    np.testing.assert_array_equal(mask, expected)
    assert score == pytest.approx(0.81)


def test_brim_detector_rejects_a_lid_without_a_brim():
    from unittest.mock import Mock

    model = Mock()
    model.predict.return_value = [
        SimpleNamespace(masks=object(), names={0: "lid"}, boxes=SimpleNamespace(cls=np.array([0])))
    ]
    assert detection.brim_mask(model, np.zeros((2, 3, 3)), np.eye(4)) is None


def test_yolo_agreement_cannot_reuse_the_same_rgb_or_depth(monkeypatch):
    from unittest.mock import Mock

    camera = detection.WristCamera.__new__(detection.WristCamera)
    camera.detector = "brim_yolo"
    camera._bridge = Mock()
    camera._load_brim_model = Mock()
    camera._checkpoint = Mock()
    camera._brim_model = None
    camera._lock = detection.threading.Lock()
    camera._after_color = camera._after_depth = -1
    camera._pose = Mock(return_value=np.eye(4))
    camera._depth_shot = Mock(side_effect=lambda *_: ({"frame": "shot"}, None))
    taken = ({"frame": "shot", "pose": camera._pose.return_value}, None)  # the frame, with the pose it was taken at

    def message(ns):
        return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=ns)))

    camera._colors = [message(5)]
    camera._depths = [message(5)]
    mask = Mock(return_value=(np.ones((2, 3), bool), 0.8))
    monkeypatch.setattr(detection, "brim_mask", mask)
    assert camera.shot("", 0.5, detection.time.monotonic() + 1) == taken

    # A new color alone does not constitute a fresh RGB-D pair.
    camera._colors.append(message(10))
    assert camera.shot("", 0.5, detection.time.monotonic() + 0.02) == (None, None)
    camera._depths.append(message(10))
    assert camera.shot("", 0.5, detection.time.monotonic() + 1) == taken
    # A fresh pair reuses the already loaded model.
    camera._load_brim_model.assert_called_once()
    assert mask.call_count == 2


def _fake_torch(monkeypatch, cuda):
    import sys

    fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda, get_device_name=lambda i: "Orin (nvgpu)"))
    monkeypatch.setitem(sys.modules, "torch", fake)


@pytest.mark.parametrize("cuda", [True, False])
def test_the_warm_up_at_start_runs_both_shapes_and_a_take_out_waits_for_it(monkeypatch, tmp_path, cuda):
    import sys
    import threading
    from unittest.mock import Mock

    from microwave_grab import brim_engine

    _fake_torch(monkeypatch, cuda)
    weights = tmp_path / "brim.pt"
    weights.write_bytes(b"weights")
    order, predicting, kwargs = [], threading.Event(), []

    def predict(image, **kw):
        predicting.set()
        detection.time.sleep(0.05)  # the take-out below asks for the model meanwhile
        order.append(f"warm-up image {image.shape}")
        kwargs.append(kw)
        return [SimpleNamespace(masks=None)]

    model = SimpleNamespace(predict=predict)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=Mock(return_value=model)))
    monkeypatch.setattr(brim_engine, "_MODELS", {})
    log, warn = Mock(), Mock()
    warm = threading.Thread(target=detection.warm_brim_model, args=(str(weights), "", log, warn))
    warm.start()
    assert predicting.wait(2)
    assert detection.load_brim_model(str(weights), "", Mock()) is model
    order.append("the take-out has the model")
    warm.join()
    # each shape warmed, then each timed once more
    shapes = ["warm-up image (400, 640, 3)", "warm-up image (640, 400, 3)"]
    assert order == shapes + shapes + ["the take-out has the model"]
    sys.modules["ultralytics"].YOLO.assert_called_once()  # one model, loaded once
    device = dict(device=0) if cuda else dict(device="cpu")
    assert kwargs == [dict(conf=0.5, retina_masks=True, verbose=False, **device)] * 4
    ready = log.call_args.args[0]
    assert ready.startswith("brim YOLO ready: torch weights (.pt) on ")
    assert ("cuda:0 (Orin (nvgpu))" if cuda else "on CPU") in ready and "ms per image" in ready
    if cuda:
        warn.assert_not_called()
    else:
        warn.assert_called_once()
        assert "CPU" in warn.call_args.args[0] and "NVIDIA runtime" in warn.call_args.args[0]


@pytest.mark.parametrize("cuda", [True, False])
def test_a_take_out_predicts_on_the_device_the_model_was_loaded_for(monkeypatch, tmp_path, cuda):
    import sys
    from unittest.mock import Mock

    from microwave_grab import brim_engine

    _fake_torch(monkeypatch, cuda)
    weights = tmp_path / "brim.pt"
    weights.write_bytes(b"weights")
    model = Mock()
    model.predict.return_value = [SimpleNamespace(masks=None)]
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=Mock(return_value=model)))
    monkeypatch.setattr(brim_engine, "_MODELS", {})
    log, warn = Mock(), Mock()
    assert detection.load_brim_model(str(weights), "", log, warn) is model
    assert detection.brim_mask(model, np.zeros((4, 6, 3), np.uint8), np.eye(4)) is None
    device = dict(device=0) if cuda else dict(device="cpu")
    assert model.predict.call_args.kwargs == dict(conf=0.5, retina_masks=True, verbose=False, **device)
    if cuda:
        assert "brim.pt on cuda:0 (Orin (nvgpu))" in log.call_args.args[0]
        warn.assert_not_called()
    else:
        assert "ON THE CPU" in warn.call_args.args[0] and "NVIDIA runtime" in warn.call_args.args[0]


@pytest.mark.parametrize("cuda", [True, False])
def test_a_tensorrt_engine_runs_on_the_gpu_without_half(monkeypatch, cuda):
    from microwave_grab import brim_engine

    _fake_torch(monkeypatch, cuda)
    how = brim_engine.runs_on(Path("brim-gpu-640-fp16-abc.engine"))
    assert how["kind"] == "TensorRT engine" and how["gpu"] is cuda
    # the engine is FP16 as built; without CUDA it cannot load, so no CPU device is forced on it
    assert how["predict"] == (dict(device=0) if cuda else {})


def test_without_torch_the_weights_say_cpu(monkeypatch):
    import sys

    from microwave_grab import brim_engine

    monkeypatch.setitem(sys.modules, "torch", None)  # importing it raises ImportError
    how = brim_engine.runs_on(Path("brim.pt"))
    assert (how["device"], how["gpu"], how["predict"]) == ("CPU", False, dict(device="cpu"))


@pytest.mark.parametrize("outcome", ["ready", "error", "cancel", "timeout"])
def test_cold_model_load_polls_stop_and_deadline(outcome):
    import threading
    import time

    started, release = threading.Event(), threading.Event()
    model = object()

    class Cancelled(Exception):
        pass

    def load():
        started.set()
        assert release.wait(2)
        if outcome == "error":
            raise ValueError("invalid engine")
        return model

    def checkpoint():
        assert started.wait(1)
        if outcome == "cancel":
            raise Cancelled("Stop")
        if outcome in ("ready", "error"):
            release.set()

    camera = detection.WristCamera.__new__(detection.WristCamera)
    camera._load_brim_model = load
    camera._checkpoint = checkpoint
    camera._brim_model = None
    before = time.monotonic()
    try:
        if outcome == "cancel":
            with pytest.raises(Cancelled, match="Stop"):
                camera._wait_brim_model(before + 1)
        elif outcome == "error":
            with pytest.raises(detection.NotDetected, match="invalid engine"):
                camera._wait_brim_model(before + 1)
        elif outcome == "timeout":
            assert not camera._wait_brim_model(before + 0.05)
            assert camera._brim_model is None
            assert not camera._brim_loading.done()
        else:
            assert camera._wait_brim_model(before + 1)
            assert camera._brim_model is model
        assert time.monotonic() - before < 0.5
    finally:
        release.set()
        camera._brim_loading.result(timeout=1) if outcome != "error" else None


def _ring(size=60, r_out=25, r_in=18):
    yy, xx = np.mgrid[:size, :size]
    d = np.hypot(yy - size / 2, xx - size / 2)
    return (d <= r_out) & (d >= r_in)


def test_the_brim_height_is_the_median_over_the_whole_brim_not_its_nearest_edge():
    """Camera looking straight down from 1 m: the brim mask's depth gives its height, outliers and all."""
    brim = _ring()
    depth = np.full(brim.shape, 0.5)
    depth[: brim.shape[0] // 2] = 0.51  # the far half 1 cm lower: the median, not the 50 nearest, sets it
    depth[30, 5] = 0.3  # a spike: dropped by the local check
    T = np.diag([1.0, -1.0, -1.0, 1.0])
    T[2, 3] = 1.0  # camera 1 m up, looking down
    K = np.array([[600.0, 0, 30], [0, 600.0, 30], [0, 0, 1]])
    z, info = detection.brim_height(depth, brim, K, T)
    assert 0.49 <= z <= 0.50
    assert info["px"] > 800
    assert len(info["points"]) <= detection.OUTLINE_POINTS + 10


def test_too_little_brim_depth_gives_no_height():
    brim = _ring()
    depth = np.zeros(brim.shape)  # stereo lost the brim
    z, why = detection.brim_height(depth, brim, np.eye(3), np.eye(4))
    assert z is None
    assert "need" in why


@pytest.mark.parametrize("why", ["near", "sparse"])
def test_a_brim_seen_too_near_or_with_too_little_depth_gives_no_height(why):
    brim = _ring()
    depth = np.full(brim.shape, 0.6 if why == "sparse" else 0.32)
    if why == "sparse":
        depth[: brim.shape[0] * 3 // 5] = 0.0  # stereo lost the far side
    z, reason = detection.brim_height(depth, brim, np.eye(3), np.eye(4))
    assert z is None
    assert ("from the camera" if why == "near" else "of the brim") in reason


def _brim_camera(heights):
    brim = _ring()
    shots = iter(dict(container=brim, depth_m=np.full(brim.shape, h), depth_msg=None) for h in heights)
    return SimpleNamespace(
        detector="brim_yolo", shot=lambda *args: (next(shots), None), K=lambda: np.eye(3), _pose=lambda msg: np.eye(4)
    )


def test_a_brim_yolo_streak_measures_the_brim_height_and_keeps_its_outline():
    result = detection.detect_container(
        _brim_camera([0.600, 0.604, 0.602]), "c", 0.5, 3, 0.85, 5, lambda msg: None, lambda: None
    )
    assert result["brim_z"] == pytest.approx(0.602)
    assert result["brim_z_info"]["spread_m"] == pytest.approx(0.002)
    assert result["outline"].shape[1] == 3
    # every agreeing frame's mask, depth and pose, for the run's record
    assert len(result["frames"]) == 3
    assert result["frames"][0]["mask"].dtype == bool and result["frames"][0]["pose"].shape == (4, 4)
    assert result["frames"][1]["depth_m"][30, 5] == pytest.approx(0.604)


def test_brim_heights_that_disagree_drop_the_oldest_frames_until_the_rest_agree():
    # [0.60, 0.63, 0.60]: 0.63 is the odd one; dropping 0.60 leaves [0.63, 0.60], which still disagree, so only the
    # newest 0.60 stays, and two more frames complete the streak
    result = detection.detect_container(
        _brim_camera([0.60, 0.63, 0.60, 0.601, 0.602, 0.603]), "c", 0.5, 3, 0.85, 5, lambda msg: None, lambda: None
    )
    assert any(k.startswith("brim heights disagree") for k in result["rejected"])
    assert result["attempts"] == 5
    assert result["brim_z"] == pytest.approx(0.601)
    assert result["brim_z_info"]["frames_m"] == pytest.approx([0.60, 0.601, 0.602])


def test_an_old_outlier_height_costs_one_frame_not_the_streak():
    """Persistent depth noise on 12-10 reset the whole streak on every outlier until the 60 s timeout: now only the
    frames that disagree with the newest go, and the next agreeing frame completes the streak."""
    result = detection.detect_container(
        _brim_camera([0.63, 0.60, 0.601, 0.602, 0.65]), "c", 0.5, 3, 0.85, 5, lambda msg: None, lambda: None
    )
    assert result["attempts"] == 4  # resetting the whole streak would need 6
    assert result["rejected"] == {"brim heights disagree ([0.63, 0.6, 0.601] m)": 1}
    assert result["brim_z_info"]["frames_m"] == pytest.approx([0.60, 0.601, 0.602])


def _no_brim_camera(answers, detector="brim_yolo"):
    """A camera whose shots are given: "none" a frame the model saw with no brim, "tf" a frame the model never saw,
    "brim" a frame with a brim (that never completes a streak: each mask disagrees with the last), then the deadline."""
    ring = _ring()
    answers = iter(answers)

    def shot(*args):
        kind = next(answers, None)
        if kind == "none":
            return None, f"{detection.NO_BRIM} at score >= {detection.BRIM_CONF}"
        if kind == "tf":
            return None, "no wrist TF for brim YOLO (LookupException)"
        if kind == "brim":
            mask = np.roll(ring, shot.rolls * 20, axis=1)
            shot.rolls += 1
            return dict(container=mask, depth_m=np.full(ring.shape, 0.6), depth_msg=None), None
        return None, None  # the deadline

    shot.rolls = 0
    return SimpleNamespace(detector=detector, shot=shot, K=lambda: np.eye(3), _pose=lambda msg: np.eye(4))


def _detect(camera, timeout_s=30):
    return detection.detect_container(camera, "c", 0.5, 3, 0.85, timeout_s, lambda msg: None, lambda: None)


def test_frames_in_a_row_without_a_brim_end_the_detection_early():
    n = detection.RIM_NO_BRIM_FRAMES
    with pytest.raises(detection.NotDetected, match=f"YOLO found no brim in the last {n} frames") as error:
        _detect(_no_brim_camera(["none"] * (n + 50)))
    assert f"({n} tries in " in str(error.value)


def test_a_brim_restarts_the_count_and_frames_the_model_did_not_see_do_not_count():
    n = detection.RIM_NO_BRIM_FRAMES
    # n - 1 without, one with a brim, then n - 1 without with unseen frames (no TF) among them: never n in a row
    answers = ["none"] * (n - 1) + ["brim"] + ["none"] * (n // 2) + ["tf"] * 5 + ["none"] * (n - 1 - n // 2)
    with pytest.raises(detection.NotDetected, match="agreeing frames within") as error:
        _detect(_no_brim_camera(answers))
    assert "in the last" not in str(error.value)
    # ... and the n-th frame the model saw without a brim, unseen frames aside, ends it
    with pytest.raises(detection.NotDetected, match=f"in the last {n} frames"):
        _detect(_no_brim_camera(answers + ["none"]))


def test_sam3_never_ends_early_on_missing_brims():
    with pytest.raises(detection.NotDetected, match="agreeing frames within"):
        _detect(_no_brim_camera(["none"] * (detection.RIM_NO_BRIM_FRAMES + 10), detector="sam3"))


def test_a_model_still_loading_gives_no_frame_to_count():
    """A frame waits for the model before it is counted: a model that does not load by the deadline ends the shot
    with no reason (the detection's timeout), never a frame without a brim."""
    import threading
    from unittest.mock import Mock

    release = threading.Event()
    camera = detection.WristCamera.__new__(detection.WristCamera)
    camera.detector = "brim_yolo"
    camera._load_brim_model = lambda: release.wait(2)
    camera._checkpoint = Mock()
    camera._brim_model = None
    camera._lock = detection.threading.Lock()
    camera._after_color = camera._after_depth = -1
    camera._pose = Mock(return_value=np.eye(4))
    stamp = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=5)))
    camera._colors, camera._depths = [stamp], [stamp]
    try:
        assert camera.shot("", 0.5, detection.time.monotonic() + 0.05) == (None, None)
    finally:
        release.set()


def test_sam3_measures_no_brim_height():
    mask = np.ones((20, 20), bool)
    shots = iter(dict(container=mask, depth_m=np.full((20, 20), 0.5), depth_msg=None) for _ in range(3))
    camera = SimpleNamespace(shot=lambda *args: (next(shots), None), K=lambda: np.eye(3), _pose=lambda msg: np.eye(4))
    result = detection.detect_container(camera, "c", 0.5, 3, 0.85, 5, lambda msg: None, lambda: None)
    assert result["brim_z"] is None
    assert result["outline"] is None


def _looking_down(h=1.0):
    """A camera `h` m over the glass plane z=0, looking straight down: (K, T camera -> world)."""
    K = np.array([[300.0, 0, 100], [0, 300.0, 100], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[2, 3] = h
    return K, T


def test_the_glass_is_the_lowest_dense_layer_round_the_brim():
    """Round the brim: the container's sides (8 cm) and the glass (z 0.234) it stands on; the glass is the answer."""
    K, T = _looking_down()
    depth = np.full((200, 200), 1.0 - 0.234)  # the glass
    yy, xx = np.mgrid[0:200, 0:200]
    r = np.hypot(yy - 100, xx - 100)
    depth[r < 40] = 1.0 - 0.30  # the container's lid / sides seen inside and just round the brim
    brim = (r >= 30) & (r < 36)
    depth[brim] = 1.0 - 0.32
    depth[(r >= 36) & (r < 42)] = 1.0 - 0.27  # the side just outside the brim
    z, info = detection.glass_height(depth, brim, K, T, 0.32)
    assert z == pytest.approx(0.234, abs=0.003)
    assert info["px"] >= detection.GLASS_MIN_PX // 2


def test_no_glass_without_pixels_under_the_brim():
    K, T = _looking_down()
    depth = np.full((200, 200), 1.0 - 0.32)
    brim = np.zeros((200, 200), bool)
    brim[95:105, 80:120] = True
    z, why = detection.glass_height(depth, brim, K, T, 0.32)
    assert z is None and "under the brim" in why


def test_glass_frames_that_disagree_are_not_used():
    K, T = _looking_down()
    frames = []
    for glass in (0.234, 0.260):
        depth = np.full((200, 200), 1.0 - glass)
        brim = np.zeros((200, 200), bool)
        brim[95:105, 80:120] = True
        depth[brim] = 1.0 - 0.32
        frames.append(dict(mask=brim, depth_m=depth, pose=T))
    out = detection.glass_measurement(frames, 0.32, K, lambda *_: None)
    assert out["glass_z"] is None and "disagree" in out["glass_z_info"]["why"]
    out = detection.glass_measurement(frames[:1], 0.32, K, lambda *_: None)
    assert out["glass_z"] == pytest.approx(0.234, abs=0.003)
