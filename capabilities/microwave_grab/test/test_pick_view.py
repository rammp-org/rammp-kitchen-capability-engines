"""pick_view.py off the robot: the wrist feed's frame draws (in the feed's worker process: picklable). Skipped without
ramms_ui_tools (the image has it)."""

import pickle

import numpy as np
import pytest

try:
    from ramms_ui_tools.render import Overlay, render

    from microwave_grab import pick_view
except ImportError:  # no ramms_ui_tools
    pick_view = None

pytestmark = pytest.mark.skipif(pick_view is None, reason="ramms_ui_tools not installed")


def test_the_wrist_frame_draws():
    ov = pickle.loads(pickle.dumps(Overlay(title=pick_view.TITLE, hints=pick_view.HINTS)))
    out = render(np.full((480, 640, 3), 128, np.uint8), ov, bgr=False, aspect=1.0, height=720)
    assert out.shape[0] == 720
