"""The cavity fit on rendered frames of an oven of known pose: the front face above the opening, in depth, gives the
oven's turn and the frame's depth, and without enough of it nothing is detected. Needs PyBullet (its software renderer)
and OpenCV."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

p = pytest.importorskip("pybullet")
pytest.importorskip("cv2")

PACKAGE = Path(__file__).parents[1] / "microwave_place"
spec = importlib.util.spec_from_file_location("place_microwave_detection", PACKAGE / "microwave_detection.py")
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


def oven_boxes(panel):
    """The oven's front in its own coordinates (across +left, depth +in, height from the opening's bottom edge), as
    the robot's depth shows it: right of the opening a strip of the frame, then the control panel RECESS proud."""
    return [
        *([((-W2 - 0.123, -W2 - det.PANEL_GAP), (-det.RECESS, det.DEPTH), (-0.06, TALL + 0.06))] if panel else []),
        ((-W2 - det.PANEL_GAP, -W2), (0.0, det.DEPTH), (-0.06, TALL + 0.06)),  # frame strip
        ((W2, W2 + 0.02), (0.0, det.DEPTH), (-0.06, TALL + 0.06)),  # left wall
        ((-W2, W2), (0.0, det.DEPTH), (TALL, TALL + 0.06)),  # top
        ((-W2, W2), (0.0, det.DEPTH), (-0.06, 0.0)),  # bottom frame
        ((-W2, W2), (0.04, det.DEPTH), (-0.06, det.FLOOR)),  # glass, set back from the lip
        ((-W2, W2), (det.DEPTH, det.DEPTH + 0.06), (0.0, TALL)),  # back
    ]


def render(centre, yaw_deg, panel=True):
    """(depth image, the mask of what is seen inside the cavity) for the oven's mouth bottom-middle at `centre`."""
    yaw = np.radians(yaw_deg)
    n, w = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    cid = p.connect(p.DIRECT)
    try:
        for (a0, a1), (s0, s1), (z0, z1) in oven_boxes(panel):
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
def test_front_face_gives_the_turn_and_depth(x, y, yaw_deg):
    centre = np.array([x, y, 0.2126])
    depth, mask = render(centre, yaw_deg)
    fit = det.fit_interior(depth, K, T_CAM, mask)
    off, turn = errors(fit, centre, yaw_deg)
    assert fit["fit"]["rim_points"] >= det.RIM_MIN
    assert off < 0.005 and abs(turn) < 0.5
    assert fit["floor_z"] == pytest.approx(centre[2] + det.FLOOR, abs=0.004)


def test_the_control_panel_is_not_needed():
    centre = np.array([0.80, -0.25, 0.2126])
    depth, mask = render(centre, -5.0, panel=False)
    off, turn = errors(det.fit_interior(depth, K, T_CAM, mask), centre, -5.0)
    assert off < 0.01 and abs(turn) < 0.5


def above_opening(depth, centre, yaw_deg):
    """The pixels of `depth` on the oven's front face above its opening."""
    yaw = np.radians(yaw_deg)
    n, w = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    v, u = np.mgrid[0:H, 0:W]
    points = np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    rel = points @ T_CAM[:3, :3].T + T_CAM[:3, 3] - centre
    return (np.abs(rel @ w) < W2 + 0.02) & (np.abs(rel @ n) < 0.05) & (rel[..., 2] > TALL)


@pytest.mark.parametrize("keep", [0, 12])  # points of the face left: none, and under RIM_MIN
def test_too_little_of_the_front_face_is_not_detected(keep):
    """The mask alone reads the turn degrees off: it never stands in for the face."""
    centre = np.array([0.80, -0.25, 0.2126])
    depth, mask = render(centre, -5.0)
    face = np.flatnonzero(above_opening(depth, centre, -5.0))
    assert len(face) > det.RIM_MIN
    hidden = np.random.default_rng(0).permutation(face)[keep:]
    depth.ravel()[hidden] = 0.0
    with pytest.raises(det.NotDetected, match="front face above the opening"):
        det.fit_interior(depth, K, T_CAM, mask)


def test_the_front_face_must_span_the_opening():
    """Enough points, but all in a few cm of it: their turn is not trusted."""
    rng = np.random.default_rng(0)
    across = rng.uniform(-0.05, 0.0, 400)
    face = np.c_[rng.normal(0.0, 0.001, 400), across, rng.uniform(TALL + 0.005, TALL + 0.03, 400)]
    assert det._rim_plane(face, np.zeros(4)) is None
    wide = np.c_[rng.normal(0.0, 0.001, 400), rng.uniform(-0.14, 0.07, 400), face[:, 2]]
    normal, _, used = det._rim_plane(wide, np.zeros(4))
    assert used >= det.RIM_MIN and normal[1] == pytest.approx(0.0, abs=0.01)
    assert det._rim_plane(wide[: det.RIM_MIN - 1], np.zeros(4)) is None


def test_frame_depth_is_where_most_of_the_ring_lies():
    """Half the ring on something up to 5 cm in front of the frame (the twin's left dock: the cabinet's side and
    the door): the frame's depth is still the frame's, where the median reads 1.6 cm in front."""
    rng = np.random.default_rng(0)
    off = np.r_[rng.uniform(-det.IN_FRONT, -0.015, 1000), rng.normal(0.003, 0.001, 900)]
    assert np.median(off) < -0.015
    assert det._ring_depth(off) == pytest.approx(0.003, abs=0.001)
    assert det._ring_depth(off + 0.08) == pytest.approx(0.083, abs=0.001)  # a plane 8 cm off is still read as such
