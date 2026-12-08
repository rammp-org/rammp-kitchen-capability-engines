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
