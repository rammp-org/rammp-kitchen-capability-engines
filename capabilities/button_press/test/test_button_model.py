"""Tests for the button model's path from five keypoints to a DomeFit, on a synthetic panel (no model, no camera)."""

import numpy as np
import pytest

from button_press import button_model as bm
from button_press import dome_pattern as dp

FX = 398.4  # gen_1_5's wrist camera
PITCH_MM = 19.3


def truth(z, centre=(350.0, 200.0)):
    """The five dome pixels, in dp.NAMES order, of a panel facing the camera at depth z."""
    return np.array(centre) + PITCH_MM / 1000 * FX / z * dp.LAYOUT


def look(monkeypatch, kp, z=0.33):
    """button_model.detect on a flat panel at depth z, the model answering `kp` (None: no button block)."""
    monkeypatch.setattr(bm, "keypoints", lambda bgr, engine_dir: None if kp is None else (np.asarray(kp), 0.9))
    return bm.detect(np.zeros((400, 640, 3), np.uint8), np.full((400, 640), z, np.float32), FX)


@pytest.mark.parametrize("z", [0.25, 0.33, 0.65, 0.92])
def test_the_models_keypoints_become_the_fit(monkeypatch, z):
    kp = truth(z)
    fit, why = look(monkeypatch, kp, z)
    assert why == ""
    for i, name in enumerate(dp.NAMES):
        assert np.hypot(*np.subtract(fit.px[name], kp[i])) < 0.5
    assert fit.z == pytest.approx(z, abs=1e-3)
    assert fit.s_mm == pytest.approx(PITCH_MM, abs=0.2)


def test_no_button_block_is_no_fit(monkeypatch):
    assert look(monkeypatch, None) == (None, "button model: no button block in the image")


def test_keypoints_off_the_layout_are_refused(monkeypatch):
    kp = truth(0.33)
    kp[4] += [0.0, 0.5 * PITCH_MM / 1000 * FX / 0.33]  # START half a pitch low
    assert look(monkeypatch, kp) == (None, "button model: its five keypoints are not the button layout")


def test_domes_named_in_another_order_are_refused(monkeypatch):
    kp = truth(0.33)[[0, 1, 2, 4, 3]]  # the model calls STOP "start_30s": the layout fit names them by position
    assert look(monkeypatch, kp) == (None, "button model: the layout fit and the model name the domes differently")


def test_a_button_without_depth_is_refused(monkeypatch):
    assert look(monkeypatch, truth(0.33), z=0.0) == (None, "button model: no depth at a button")


def test_a_button_outside_the_image_is_refused(monkeypatch):
    kp = truth(0.33, centre=(630.0, 200.0))
    assert look(monkeypatch, kp) == (None, "button model: a button is outside the image")


def test_closer_than_the_depth_camera_reads_is_too_close(monkeypatch):
    # measure_panel_frame_domes turns the TOO CLOSE prefix into "move the camera back"
    fit, why = look(monkeypatch, truth(0.18), z=0.18)
    assert fit is None
    assert why.startswith("TOO CLOSE")


# ---- scene_button: the target's dome in a scene camera frame ---------------------------------------------------

SCENE_K = (283.8, 283.7, 316.8, 196.5)  # gen_1_5's scene camera, 640x400
# the camera 0.5 m up, looking along the base's x: image right = -y, image down = -z
T_SCENE = np.array([[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.5], [0.0, 0.0, 0.0, 1.0]])
N_FRONT = np.array([-1.0, 0.0, 0.0])  # the microwave's front faces the arm, 0.9 m away
START = np.array([0.9, -0.10, 0.45])


def scene_px(p):
    c = T_SCENE[:3, :3].T @ (np.asarray(p) - T_SCENE[:3, 3])
    return np.array([SCENE_K[0] * c[0] / c[2] + SCENE_K[2], SCENE_K[1] * c[1] / c[2] + SCENE_K[3]])


def scene_look(monkeypatch, guess, scale=1.0, shift_m=0.0):
    """scene_button for start_30s. The frame is black with START's pixel white; the model answers the five domes
    where they are in the crop it is handed (found from the white pixel), spread `scale` times, moved shift_m."""
    domes = START + PITCH_MM / 1000 * (dp.LAYOUT - dp.LAYOUT[4]) @ np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    px = np.array([scene_px(p) for p in domes + [0.0, shift_m, 0.0]])
    bgr = np.zeros((400, 640, 3), np.uint8)
    u0, v0 = np.round(scene_px(START)).astype(int)
    bgr[v0, u0] = 255

    def model(crop, engine_dir):
        v, u = np.unravel_index(crop[..., 0].argmax(), crop.shape[:2])
        return [u, v] + (px - px[4]) * scale * bm.SCENE_ZOOM + (px[4] - scene_px(START)) * bm.SCENE_ZOOM, 0.9

    monkeypatch.setattr(bm, "keypoints", model)
    return bm.scene_button(bgr, SCENE_K, T_SCENE, np.asarray(guess), N_FRONT, "start_30s")


def test_the_scene_button_is_the_models_pixel_on_the_finders_front_plane(monkeypatch):
    p = scene_look(monkeypatch, START + [0.0, 0.04, -0.03])  # the finder's estimate, 5 cm off on the front
    assert np.linalg.norm(p - START) < 0.004  # a scene pixel is 3 mm there


def test_a_scene_block_of_the_wrong_size_is_not_the_buttons(monkeypatch):
    assert scene_look(monkeypatch, START, scale=2.0) is None


def test_a_scene_button_far_from_the_finders_is_not_taken(monkeypatch):
    assert scene_look(monkeypatch, START, shift_m=0.2) is None


# ---- start: the node's load, building the engine when the robot has none --------------------------------------


class FakeYOLO:
    def __init__(self, path, task):
        self.path = path

    def predict(self, *a, **kw):
        return []


def starting(monkeypatch, tmp_path, engine_there=False, build_fails=False):
    """bm.start with the loads and the build faked. Returns (the model it ends on, built?, log lines)."""
    import sys
    import types

    engine = tmp_path / "button_block_pose-gpu-640x416-fp16-x.engine"
    if engine_there:
        engine.write_bytes(b"")
    built, lines = [], []

    def load(engine_dir, log):
        bm._MODELS[engine_dir] = "weights on torch"

    def build(weights, engine_dir, log):
        if build_fails:
            raise RuntimeError("no GPU")
        built.append(engine_dir)
        engine.write_bytes(b"")

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    monkeypatch.setattr(bm, "_MODELS", {})
    monkeypatch.setattr(bm, "load", load)
    monkeypatch.setattr(bm, "build", build)
    monkeypatch.setattr(bm, "packaged_weights", lambda: tmp_path / "button_block_pose.pt")
    monkeypatch.setattr(bm, "engine_path", lambda engine_dir, weights: engine)
    bm.start(str(tmp_path), lines.append)
    return bm._MODELS[str(tmp_path)], bool(built), lines


def test_start_with_an_engine_builds_nothing(monkeypatch, tmp_path):
    model, built, _ = starting(monkeypatch, tmp_path, engine_there=True)
    assert model == "weights on torch" and not built  # load() took the engine; nothing to switch


def test_start_without_an_engine_builds_one_and_switches_to_it(monkeypatch, tmp_path):
    model, built, lines = starting(monkeypatch, tmp_path)
    assert built and isinstance(model, FakeYOLO) and model.path.endswith(".engine")
    assert lines[-1].startswith("button model: switched to")


def test_a_failed_build_stays_on_the_weights(monkeypatch, tmp_path):
    model, built, lines = starting(monkeypatch, tmp_path, build_fails=True)
    assert model == "weights on torch" and not built
    assert "staying on torch: no GPU" in lines[-1]
