"""The cavity fit on rendered frames of an oven of known pose: the front face above the opening, where depth sees
it, gives the oven's turn and the frame's depth; without it the control panel's face does; without either the mask
fit stands. Needs PyBullet (its software renderer) and OpenCV."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

p = pytest.importorskip("pybullet")
pytest.importorskip("cv2")

PACKAGE = Path(__file__).parents[1] / "microwave_grab"
spec = importlib.util.spec_from_file_location("grab_microwave_detection", PACKAGE / "microwave_detection.py")
det = importlib.util.module_from_spec(spec)
spec.loader.exec_module(det)

# the robot's scene camera (gen_1_5, 2026-12-06): on the chair's right, looking at the oven from its right
K = np.array([[283.78, 0.0, 316.84], [0.0, 283.7, 196.45], [0.0, 0.0, 1.0]])
T_CAM = np.array(
    [
        [0.3817, -0.1282, 0.9154, 0.1946],
        [-0.9219, 0.018, 0.3869, -0.6378],
        [-0.0661, -0.9916, -0.1113, 0.3914],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
W, H, NEAR, FAR = 640, 400, 0.05, 4.0
W2, TALL = det.OPENING[0] / 2, det.OPENING[1]


def oven_boxes(panel, rim):
    """The oven's front in its own coordinates (across +left, depth +in, height from the opening's bottom edge), as
    the robot's depth shows it: right of the opening a strip of the frame, then the control panel RECESS proud.
    Without `rim` the top is set back, so there is no front face above the opening."""
    return [
        *([((-W2 - 0.123, -W2 - det.PANEL_GAP), (-det.RECESS, det.DEPTH), (-0.06, TALL + 0.06))] if panel else []),
        ((-W2 - det.PANEL_GAP, -W2), (0.0, det.DEPTH), (-0.06, TALL + 0.06)),  # frame strip
        ((W2, W2 + 0.02), (0.0, det.DEPTH), (-0.06, TALL + 0.06)),  # left wall
        ((-W2, W2), (0.0 if rim else 0.10, det.DEPTH), (TALL, TALL + 0.06)),  # top
        ((-W2, W2), (0.0, det.DEPTH), (-0.06, 0.0)),  # bottom frame
        ((-W2, W2), (0.04, det.DEPTH), (-0.06, det.FLOOR)),  # glass, set back from the lip
        ((-W2, W2), (det.DEPTH, det.DEPTH + 0.06), (0.0, TALL)),  # back
    ]


def render(centre, yaw_deg, panel=True, rim=True):
    """(depth image, the mask of what is seen inside the cavity) for the oven's mouth bottom-middle at `centre`."""
    yaw = np.radians(yaw_deg)
    n, w = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    cid = p.connect(p.DIRECT)
    try:
        for (a0, a1), (s0, s1), (z0, z1) in oven_boxes(panel, rim):
            half = [(s1 - s0) / 2, (a1 - a0) / 2, (z1 - z0) / 2]
            pos = centre + n * (s0 + s1) / 2 + w * (a0 + a1) / 2 + np.array([0, 0, (z0 + z1) / 2])
            shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=cid)
            visual = p.createVisualShape(p.GEOM_BOX, halfExtents=half, physicsClientId=cid)
            p.createMultiBody(
                0, shape, visual, pos.tolist(), p.getQuaternionFromEuler([0, 0, yaw]), physicsClientId=cid
            )
        view = np.diag([1.0, -1.0, -1.0, 1.0]) @ np.linalg.inv(T_CAM)
        proj = np.array(
            [
                [2 * K[0, 0] / W, 0, (W - 2 * K[0, 2]) / W, 0],
                [0, 2 * K[1, 1] / H, -(H - 2 * K[1, 2]) / H, 0],
                [0, 0, -(FAR + NEAR) / (FAR - NEAR), -2 * FAR * NEAR / (FAR - NEAR)],
                [0, 0, -1, 0],
            ]
        )
        image = p.getCameraImage(
            W, H, view.T.ravel().tolist(), proj.T.ravel().tolist(), renderer=p.ER_TINY_RENDERER, physicsClientId=cid
        )
    finally:
        p.disconnect(cid)
    buffer, seen = np.asarray(image[3]).reshape(H, W), np.asarray(image[4]).reshape(H, W) >= 0
    depth = np.where(seen, FAR * NEAR / (FAR - (FAR - NEAR) * buffer), 0.0)
    v, u = np.mgrid[0:H, 0:W]
    points = np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    rel = points @ T_CAM[:3, :3].T + T_CAM[:3, 3] - centre
    inside = seen & (rel @ n > 0.003) & (np.abs(rel @ w) < W2 + 0.003) & (rel[..., 2] > -0.003)
    return depth, inside & (rel[..., 2] < TALL + 0.003)


def errors(fit, centre, yaw_deg):
    corners = np.asarray(fit["opening_corners"])
    off = (corners[0] + corners[1]) / 2 - centre
    yaw = np.degrees(np.arctan2(fit["insertion_axis"][1], fit["insertion_axis"][0]))
    return float(np.linalg.norm(off)), float(yaw - yaw_deg)


@pytest.mark.parametrize(
    ("x", "y", "yaw_deg"),
    [
        (0.80, -0.25, -5.0),  # about where the robot stood on 2026-12-06: the camera 35 deg off the mouth's normal
        (0.85, 0.15, -10.0),  # the mouth left of the arm: 60 deg off
    ],
)
@pytest.mark.parametrize(("rim", "source"), [(True, "rim"), (False, "panel")])
def test_front_face_gives_the_turn_and_depth(x, y, yaw_deg, rim, source):
    centre = np.array([x, y, 0.2126])
    depth, mask = render(centre, yaw_deg, rim=rim)
    fit = det.fit_interior(depth, K, T_CAM, mask)
    off, turn = errors(fit, centre, yaw_deg)
    assert fit["fit"]["heading_from"] == source
    assert (fit["fit"]["rim_points"] is not None) == rim and fit["fit"]["panel_points"] >= det.PANEL_MIN
    assert off < 0.005 and abs(turn) < 0.5
    assert fit["floor_z"] == pytest.approx(centre[2] + det.FLOOR, abs=0.004)


def test_rim_line_ignores_depth_smeared_towards_the_open_door():
    """The robot's depth by the hinge end of the strip reads up to 6 mm near (the open door's): that end is left
    out and the line most points lie on keeps the turn."""
    rng = np.random.default_rng(1)
    yaw, b = np.radians(3.0), np.array([0.9, -0.1, 0.2])
    n, w = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    a = rng.uniform(-W2, W2, 2000)
    s = rng.normal(0.0, 0.001, 2000) - np.clip(a - 0.08, 0.0, None) * 0.1  # falls away over the last 7 cm
    P = b + np.outer(a, w) + np.outer(s, n) + np.outer(TALL + rng.uniform(0.0, det.RIM, 2000), [0.0, 0.0, 1.0])
    normal, on_frame, used = det._rim_plane(P, np.r_[np.radians(7.0), b + 0.02 * n])
    assert np.degrees(np.arctan2(normal[1], normal[0])) == pytest.approx(3.0, abs=0.3)
    assert abs((on_frame - b) @ n) < 0.002 and used >= det.RIM_MIN


def test_front_face_alone_gives_the_turn():
    centre = np.array([0.80, -0.25, 0.2126])
    depth, mask = render(centre, -5.0, panel=False)
    fit = det.fit_interior(depth, K, T_CAM, mask)
    off, turn = errors(fit, centre, -5.0)
    assert fit["fit"]["heading_from"] == "rim" and fit["fit"]["panel_points"] is None
    assert off < 0.01 and abs(turn) < 0.5  # across, only the mask places the opening


def test_a_height_correction_moves_the_whole_oven_and_nothing_else():
    centre = np.array([0.80, -0.25, 0.2126])
    depth, mask = render(centre, -5.0)
    fit = det.fit_interior(depth, K, T_CAM, mask)
    low = det.raised(fit, -0.021)
    np.testing.assert_allclose(np.asarray(low["opening_corners"]) - fit["opening_corners"], [[0, 0, -0.021]] * 4)
    assert low["floor_z"] == pytest.approx(fit["floor_z"] - 0.021)
    assert low["point"][2] == pytest.approx(fit["point"][2] - 0.021) and low["point"][:2] == fit["point"][:2]
    assert low["insertion_axis"] == fit["insertion_axis"] and low["fit"] == fit["fit"]
    assert fit["floor_z"] == pytest.approx(centre[2] + det.FLOOR, abs=0.004)  # the fit itself is not changed


def test_without_the_front_face_or_the_panel_in_view_the_mask_fit_stands():
    centre = np.array([0.80, -0.25, 0.2126])
    depth, mask = render(centre, -5.0, panel=False, rim=False)
    fit = det.fit_interior(depth, K, T_CAM, mask)
    assert fit["fit"]["heading_from"] == "mask"
    assert fit["fit"]["panel_points"] is None and fit["fit"]["rim_points"] is None
    turn = np.degrees(np.arctan2(fit["insertion_axis"][1], fit["insertion_axis"][0]))
    assert turn == pytest.approx(fit["fit"]["mask_yaw_deg"], abs=0.01)
    assert errors(fit, centre, -5.0)[0] < 0.03
