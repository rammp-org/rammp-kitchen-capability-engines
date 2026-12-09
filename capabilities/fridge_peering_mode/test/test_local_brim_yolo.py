"""Offline tests for local GPU YOLO brim detection (LocalBrim, BrimModelLoader,
WristCameraAdapter) and the EE_STALE_S bump."""

from __future__ import annotations

import math
import threading
import types

import numpy as np
import pytest
import test_lookat  # noqa: F401
from fridge_peering_mode import base_follow as bf
from fridge_peering_mode import strategies as st
from fridge_peering_mode.strategies import container as ct
from test_container_strategy import CFG_C, FOOD, Arm, Ctx, FRONT, libs


def test_ee_stale_threshold_tolerates_jetson_jitter():
    assert bf.EE_STALE_S >= 0.25


def test_resolve_brim_weights_finds_in_repo_pt_file():
    w = ct.resolve_brim_weights()
    assert w.name == ct.BRIM_WEIGHTS and w.is_file()


def test_brim_model_loader_preloads_in_background_and_handles_missing_runtime():
    sentinel = object()
    called = []
    loader = ct.BrimModelLoader(load_fn=lambda log: (called.append(True), sentinel)[1]).start()
    assert loader.get() is sentinel
    assert called == [True]

    # Failure surfaces cleanly as NoDetector (never crashes node startup)
    def fail(log):
        raise ImportError("no ultralytics")

    bad = ct.BrimModelLoader(load_fn=fail).start()
    with pytest.raises(ct.NoDetector, match="no ultralytics"):
        bad.get()


def test_brim_model_loader_honours_cancel_while_waiting():
    gate = threading.Event()

    class Cancelled(Exception):
        pass

    def slow(log):
        gate.wait(5.0)
        return object()

    loader = ct.BrimModelLoader(load_fn=slow).start()
    ticks = [0]

    def cp():
        ticks[0] += 1
        if ticks[0] >= 2:
            raise Cancelled()

    try:
        with pytest.raises(Cancelled):
            loader.get(checkpoint=cp)
    finally:
        gate.set()


@pytest.mark.parametrize("turns_in", [0, 1, 2, 3])
def test_wrist_camera_adapter_upright_rotation_preserves_3d_backprojection(turns_in):
    """For any 90-deg roll of the wrist camera, WristCameraAdapter turns the image upright
    (world +z aligned with image -y), converts RGB->BGR, and transforms K and pose_in_base so a
    pixel back-projects to the exact same 3D ray in arm_mount."""
    # Camera looking along +x in arm_mount, upright when turns_in == 0:
    # cam +z = world +x, cam +x = world -y, cam +y = world -z (so -y_cam = +z_world)
    R_upright = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    # Roll the raw camera clockwise by turns_in quarter-turns (inverse of _QUARTER^turns_in)
    R_raw = R_upright @ np.linalg.matrix_power(ct._QUARTER.T, turns_in)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R_raw, np.array([0.4, -0.1, 0.3])

    h, w = 48, 64
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[10, 20] = [10, 20, 30]  # R=10, G=20, B=30
    depth = np.full((h, w), 0.5, dtype=np.float32)
    K = np.array([[500.0, 0.0, 31.0], [0.0, 480.0, 23.0], [0.0, 0.0, 1.0]])

    class FakeWrist:
        def __init__(self):
            self.n = 0

        def latest(self):
            self.n += 1
            return st.WristFrame(rgb, depth, K, K, T, stamp_ns=self.n * 1_000_000)

    cam = ct.WristCameraAdapter(FakeWrist())
    bgr, dm = cam.frame(0.5)
    assert cam.stamp == 1_000_000
    assert dm.shape == bgr.shape[:2]
    R_out, t_out = cam.pose_in_base(cam.stamp)
    # After turning upright, image -y (-(R_out[:, 1])) points along world +z
    assert float(-R_out[2, 1]) == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(t_out, T[:3, 3])
    # RGB->BGR conversion preserved
    assert set(map(tuple, bgr.reshape(-1, 3))) == {(0, 0, 0), (30, 20, 10)}
    # Verify intrinsics + pose round-trip: pixel where colour landed back-projects to same world ray
    ys, xs = np.nonzero(bgr[:, :, 0] == 30)
    u_rot, v_rot = float(xs[0]), float(ys[0])
    fx, fy, cx, cy = cam.intrinsics()
    ray_rot = R_out @ np.array([(u_rot - cx) / fx, (v_rot - cy) / fy, 1.0])
    ray_raw = R_raw @ np.array([(20.0 - K[0, 2]) / K[0, 0], (10.0 - K[1, 2]) / K[1, 1], 1.0])
    np.testing.assert_allclose(
        ray_rot / np.linalg.norm(ray_rot), ray_raw / np.linalg.norm(ray_raw), atol=1e-9
    )


def test_local_brim_detects_from_wrist_and_runs_hybrid_container_grasp():
    fake_model = object()
    loader = ct.BrimModelLoader(load_fn=lambda log: fake_model).start()

    class Abort(Exception):
        pass

    seen = {}

    def fake_detect_ring(camera, model, yaw_deg, checkpoint):
        seen["model"] = model
        seen["yaw"] = yaw_deg
        bgr, dm = camera.frame(0.5)
        assert bgr is not None and dm is not None
        return np.array([0.85, 0.02, 0.08]), {
            "radius": 0.084,
            "spread_m": 0.002,
            "fit_rms_m": 0.001,
            "conf": 0.92,
            "rejected": "none",
        }

    det = ct.LocalBrim(loader=loader, detect_fn=fake_detect_ring)
    arm = Arm()
    g, sc, stm = libs(arm)
    strat = ct.ContainerStrategy(det, libs=(g, sc, stm), presolve=None)
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    depth = np.ones((32, 32), dtype=np.float32) * 0.4
    K = np.array([[300.0, 0.0, 16.0], [0.0, 300.0, 16.0], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])

    class FakeWrist:
        def __init__(self):
            self.n = 0

        def latest(self):
            self.n += 1
            return st.WristFrame(rgb, depth, K, K, T, stamp_ns=self.n)

    env = st.GrabEnv(wrist=FakeWrist())
    out = strat.grasp(FOOD, FRONT, CFG_C, arm, Ctx(), lambda s: None, env=env)
    assert out["container_path"] == "detect_brim"
    assert seen["model"] is fake_model
    assert g.calls[0]["source"] == "local_brim_yolo"
    y = math.radians(seen["yaw"])
    expected_centre = [0.85 + 0.084 * math.cos(y), 0.02 + 0.084 * math.sin(y), 0.08]
    np.testing.assert_allclose(out["brim"]["centre"], expected_centre, atol=1e-6)

    # Abort from detect_ring maps to BrimNotFound (and GrabRefused in strategy)
    det_abort = ct.LocalBrim(
        loader=loader,
        detect_fn=lambda *a: (_ for _ in ()).throw(Abort("ring not seen stably")),
    )
    det_abort.set_wrist(FakeWrist())
    with pytest.raises(ct.BrimNotFound, match="ring not seen stably"):
        det_abort.detect(0.0, lambda: None, lambda s: None)


def test_make_uses_local_brim_and_engine_preload_and_falls_back_when_unavailable():
    loader = ct.BrimModelLoader(
        load_fn=lambda log: (_ for _ in ()).throw(ImportError("no ultralytics"))
    ).start()
    engine = types.SimpleNamespace(fpm_brim_loader=loader)
    strat = ct.make(engine=engine)
    assert isinstance(strat.detector, ct.LocalBrim)
    assert strat.detector._loader is loader
    strat.detector.warm()
    assert "no ultralytics" in strat.detector.down
