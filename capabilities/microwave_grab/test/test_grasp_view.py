"""grasp_view.py off the robot: the projection, the upright turn, and that the frame draws (in the feed's worker
process: picklable). The drawing tests skip without ramms_ui_tools (the image has it)."""

import pickle

import numpy as np
import pytest

from microwave_grab import grasp_view as gv

try:
    from ramms_ui_tools.render import Overlay, render
except ImportError:  # no ramms_ui_tools
    render = None

K = np.array([[500.0, 0, 320], [0, 500.0, 200], [0, 0, 1]])


def _camera_looking_along_x():
    """arm_mount <- camera: optical axis +x, image right -y, image down -z (an upright camera looking forward)."""
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    return T


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_turned_pixels_land_where_np_rot90_puts_them(turns):
    img = np.zeros((40, 60), np.uint8)
    img[7, 11] = 255
    rot = np.rot90(img, turns)
    ((u, v),) = gv.turn_pixels([[11, 7]], turns, (60, 40))
    assert rot[int(v), int(u)] == 255


def test_an_upright_camera_is_not_turned_and_a_rolled_one_is():
    T = _camera_looking_along_x()
    assert gv.upright_turns(T) == 0
    rolled = T.copy()
    rolled[:3, :3] = T[:3, :3] @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)  # rolled 90 deg about the axis
    turns = gv.upright_turns(rolled)
    assert turns in (1, 3)
    # a point above the optical axis is above the centre once turned
    (uv,), _ = gv.project([[1.0, 0.0, 0.2]], rolled, K)
    ((u, v),) = gv.turn_pixels([uv], turns, (640, 400))
    assert v < 200 if turns % 2 == 0 else v < 320


def test_a_point_ahead_projects_and_one_behind_is_dropped():
    uv, front = gv.project([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], _camera_looking_along_x(), K)
    assert front.tolist() == [True, False]
    np.testing.assert_allclose(uv[0], [320, 200])


def test_the_fingertips_sit_at_the_opening():
    parts = gv.gripper_parts(0.043)
    tips = [p for p in parts if p[2] == gv.TIP[1]]
    inner = sorted(min(abs(x) for x in p[0]) for p in tips)
    assert inner == pytest.approx([0.0215, 0.0215])


def _state():
    ring = np.array([[1.0, 0.08 * np.cos(a), -0.1 + 0.02 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 40)])
    T_tool = gv.tool_pose([0.95, 0.0, -0.1], [0, 0.7071068, 0, 0.7071068])  # approach +x
    return dict(
        outline=ring, grasp=dict(T=T_tool, gap=0.043, target=np.array([0.95, 0, -0.1]), pre=np.array([0.7, 0, -0.1]))
    )


def test_the_layers_are_the_outline_the_gripper_and_the_line_in():
    layers = gv.layers(_state(), _camera_looking_along_x(), K, 0, (640, 400))
    kinds = [type(x).__name__ for x in layers]
    assert kinds.count("Polygons") == 2 and kinds.count("Target") == 1


def test_titles_follow_the_take_out():
    assert gv.title_for({}, "detect")[0] == gv.FINDING
    assert gv.title_for(_state(), "approach")[0] == gv.PLANNED
    assert gv.title_for(_state(), "close")[0] == gv.CLOSING
    assert gv.title_for(_state(), "lift")[0] == gv.HOLDING


@pytest.mark.skipif(render is None, reason="ramms_ui_tools not installed")
def test_the_grasp_frame_draws():
    layers = gv.layers(_state(), _camera_looking_along_x(), K, 0, (640, 400))
    ov = pickle.loads(pickle.dumps(Overlay(title=gv.PLANNED, hints=gv.HINTS_PLANNED, layers=layers)))
    out = render(np.full((400, 640, 3), 128, np.uint8), ov, bgr=False, aspect=1.0, height=720)
    assert out.shape[0] == 720
    assert (out != 128).any()
