"""front_measure: SAM 3's front and the depth cross-check on a ray-cast fridge in its cabinet."""

import numpy as np
import pytest
from fridge_peering_mode import front_measure as fm
from fridge_peering_mode import geometry as geo

FRONT_X, HW, Z0, Z1, DEPTH = 0.60, 0.225, 0.20, 0.70, 0.37
FACE_X = FRONT_X - 0.055  # the cabinet's face frame
DOOR_FACE = 0.0505  # the closed door's face in front of the body
W, H, F = 320, 240, 250.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
AXES = fm.robot_axes([1.0, 0, 0], [0, 0, 1.0])


def _box(lo, hi):
    return np.array(lo, float), np.array(hi, float)


BACK = FRONT_X + DEPTH
BODY = [  # the carcass, open at the front, and a shelf
    _box((BACK - 0.04, -HW, Z0), (BACK, HW, Z1)),
    _box((FRONT_X, HW - 0.04, Z0), (BACK, HW, Z1)),
    _box((FRONT_X, -HW, Z0), (BACK, -HW + 0.04, Z1)),
    _box((FRONT_X, -HW, Z1 - 0.04), (BACK, HW, Z1)),
    _box((FRONT_X, -HW, Z0), (BACK, HW, Z0 + 0.04)),
    _box((FRONT_X, -HW + 0.04, 0.45), (BACK - 0.04, HW - 0.04, 0.47)),
]
FRAME = [  # the cabinet's face frame round it, 20 mm thick
    _box((FACE_X, HW + 0.03, Z0 - 0.05), (FACE_X + 0.02, HW + 0.08, Z1 + 0.11)),
    _box((FACE_X, -HW - 0.08, Z0 - 0.05), (FACE_X + 0.02, -HW - 0.03, Z1 + 0.11)),
    _box((FACE_X, -HW - 0.08, Z1 + 0.06), (FACE_X + 0.02, HW + 0.08, Z1 + 0.11)),
    _box((FACE_X, -HW - 0.08, Z0 - 0.05), (FACE_X + 0.02, HW + 0.08, Z0 - 0.03)),
]
OPEN_DOOR = _box((FRONT_X - 0.45, HW + 0.01, Z0), (FRONT_X - 0.03, HW + 0.11, Z1))  # with bins
CLOSED_DOOR = _box((FRONT_X - DOOR_FACE, -HW, Z0), (FRONT_X - 0.006, HW, Z1))

# the scene camera: 1.1 m up, 0.2 m right of the arm, looking forward and 27 deg down
_z = np.array([1.0, 0.0, -0.5]) / np.linalg.norm([1.0, 0.0, -0.5])
_x = np.array([0.0, -1.0, 0.0])
T_S_CAM = geo.make_transform(np.column_stack([_x, np.cross(_z, _x), _z]), (-0.1, -0.2, 1.1))


def render(boxes):
    """(depth m, label: index into boxes + 1, 0 for none)."""
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - K[0, 2]) / F, (v - K[1, 2]) / F, np.ones((H, W))], -1)
    D = rays @ T_S_CAM[:3, :3].T
    o = T_S_CAM[:3, 3]
    best, label = np.full((H, W), np.inf), np.zeros((H, W), int)
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, (lo, hi) in enumerate(boxes, start=1):
            t1, t2 = (lo - o) / D, (hi - o) / D
            tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
            tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
            hit = (tmax >= tmin) & (tmin > 1e-6) & (tmin < best)
            best[hit], label[hit] = tmin[hit], k
    return np.where(np.isfinite(best), best, 0.0), label


def _det_box(m):
    ys, xs = np.nonzero(m)
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def sam(door="open", scores=None, door_found=True):
    """(labels, dets, depth): SAM 3's answer as its label image paints it (higher score wins)."""
    scores = {"fridge": 0.9, "door": 0.8, "interior": 0.95, **(scores or {})}
    door_box = {"open": [OPEN_DOOR], "closed": [CLOSED_DOOR], "none": []}[door]
    boxes = BODY + FRAME + door_box
    depth, lab = render(boxes)
    nb, nf = len(BODY), len(FRAME)
    body = (lab >= 1) & (lab <= nb)
    door_m = lab > nb + nf
    P = fm.lift(depth, K, T_S_CAM)
    inside = body & (np.nan_to_num(P[..., 0]) > FRONT_X + 0.02)
    masks = [("fridge", body | door_m)]
    if door_found and door_m.any():
        masks.append(("door", door_m))
    if door != "closed" and inside.any():
        masks.append(("interior", inside))
    labels, dets = np.zeros((H, W), np.uint16), []
    for mid, (_, m) in sorted(
        enumerate(masks, start=1), key=lambda x: scores[x[1][0]]
    ):  # lowest score first: the higher score owns the overlap
        labels[m] = mid
    for mid, (role, m) in enumerate(masks, start=1):
        dets.append((mid, role, scores[role], _det_box(m)))
    return labels, dets, depth


def odom3d_box():
    """The fridge body's box on the image (as odom3d's 2D box)."""
    c = np.array([[x, y, z] for x in (FRONT_X, BACK) for y in (-HW, HW) for z in (Z0, Z1)])
    p = (c - T_S_CAM[:3, 3]) @ T_S_CAM[:3, :3]
    u, v = F * p[:, 0] / p[:, 2] + W / 2, F * p[:, 1] / p[:, 2] + H / 2
    return (u.min(), v.min(), u.max(), v.max())


def test_open_door_front_and_interior_centre():
    labels, dets, depth = sam("open")
    # the door is scored under the fridge: it owns no pixels, only its box tells where it is
    assert not (labels == 2).any()
    got, why = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE)
    assert why == ""
    assert not got.closed
    assert got.offset == pytest.approx(FRONT_X, abs=0.015)
    assert got.lateral_from == "interior" and got.lateral == pytest.approx(0.0, abs=0.03)
    assert got.height == pytest.approx((Z0 + Z1) / 2, abs=0.02)  # not raised by the top


def test_door_left_in_biases_the_front_toward_the_robot():
    labels, dets, depth = sam("open", door_found=False)
    got, _ = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE)
    assert got.offset < FRONT_X - 0.1  # why the depth cross-check is there


def test_closed_door_face_plus_its_thickness():
    labels, dets, depth = sam("closed")
    got, why = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE)
    assert why == ""
    assert got.closed and got.lateral_from == "door"
    assert got.offset == pytest.approx(FRONT_X, abs=0.01)
    assert got.lateral == pytest.approx(0.0, abs=0.03)


def test_closed_door_found_only_as_a_box_under_the_fridge():
    labels, dets, depth = sam("closed", scores={"door": 0.5})
    assert not (labels == 2).any()
    got, why = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE)
    assert why == "" and got.closed
    assert got.offset == pytest.approx(FRONT_X, abs=0.01)


def test_no_door_and_no_inside_refused():
    labels, dets, depth = sam("none")
    dets = [d for d in dets if d[1] == "fridge"]
    got, why = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE)
    assert got is None and "neither" in why
    got, why = fm.sam_front(labels, [], depth, K, T_S_CAM, AXES, DOOR_FACE)
    assert got is None and "no fridge" in why


def test_interior_inside_the_door_box_is_the_door():
    labels, dets, depth = sam("closed")
    door_box = next(d[3] for d in dets if d[1] == "door")
    dets = dets + [(0, "interior", 0.9, door_box)]  # a closed door called "interior"
    got, _ = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE)
    assert got.closed


@pytest.mark.parametrize("door", ["open", "closed"])
def test_depth_plane_is_the_face_frame(door):
    labels, dets, depth = sam(door)
    got, _ = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE)
    roi = fm.plane_roi(got, depth, K)
    plane, why = fm.depth_plane(depth, K, T_S_CAM, roi, AXES, 5.0)
    assert why == ""
    off = fm.plane_offset(plane, AXES, 0.0, 0.45) + 0.055
    assert off == pytest.approx(FRONT_X, abs=0.012)


def test_depth_roi_leaves_out_the_door():
    labels, dets, depth = sam("open")
    got, _ = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE)
    roi = fm.plane_roi(got, depth, K)
    _, lab = render(BODY + FRAME + [OPEN_DOOR])
    door_px = lab == len(BODY) + len(FRAME) + 1
    assert door_px.sum() > 500 and not (roi & door_px).any()
    assert (roi & (lab > len(BODY)) & ~door_px).sum() > 300  # the face frame is in


def test_plane_turned_past_the_window_refused():
    rng = np.random.default_rng(1)
    yaw = np.radians(15.0)  # a door-like face, 15 deg off forward
    m = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    side = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    t, z = rng.uniform(-0.25, 0.25, 4000), rng.uniform(0.2, 0.7, 4000)
    P = 0.7 * m + t[:, None] * side + z[:, None] * np.array([0, 0, 1.0])
    N = np.tile(-m, (len(P), 1))
    plane = fm.face_plane(P, N, np.array([-0.1, -0.2, 1.1]), AXES[0], 5.0, AXES[2])
    assert plane is not None and "turned" in fm.turned(plane, AXES, 5.0)
    plane = fm.face_plane(P, N, np.array([-0.1, -0.2, 1.1]), AXES[0], 20.0, AXES[2])
    assert fm.turned(plane, AXES, 20.0) == ""  # inside a wider window: kept


def test_cross_check():
    assert fm.cross_check(0.60, [0.61, 0.605, None, 0.62], 4, 0.03) == (0.61, "")
    med, why = fm.cross_check(0.30, [0.60] * 10, 15, 0.03)
    assert med == 0.60 and "300 mm apart" in why
    med, why = fm.cross_check(0.60, [0.60, None, None, None], 4, 0.03)
    assert med is None and "1 of 4" in why


def test_front_dict():
    f = fm.front_dict(0.6, 0.02, 0.45, AXES, 0.4477, 0.8262, 0.3683)
    assert np.allclose(f["origin"], [0.6, 0.02, 0.45])
    assert np.allclose(f["R"][:, 2], [1, 0, 0]) and np.allclose(f["R"][:, 1], [0, 0, -1])
    assert (f["width"], f["height"], f["depth"]) == (0.4477, 0.8262, 0.3683)
