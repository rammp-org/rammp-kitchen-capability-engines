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
    got, why = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE, 2 * HW)
    assert why == ""
    assert not got.closed
    assert got.offset == pytest.approx(FRONT_X, abs=0.015)
    assert got.lateral_from == "opening" and got.lateral == pytest.approx(0.0, abs=0.005)
    assert fm.lateral_check(got.lateral, got.checks, 0.03)[0] == ""
    assert got.height == pytest.approx((Z0 + Z1) / 2, abs=0.02)  # not raised by the top


def test_door_left_in_biases_the_front_toward_the_robot():
    labels, dets, depth = sam("open", door_found=False)
    got, _ = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE, 2 * HW)
    assert got.offset < FRONT_X - 0.1  # why the depth cross-check is there


def test_closed_door_face_plus_its_thickness():
    labels, dets, depth = sam("closed")
    got, why = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE, 2 * HW)
    assert why == ""
    assert got.closed and got.lateral_from == "door"
    assert got.offset == pytest.approx(FRONT_X, abs=0.01)
    assert got.lateral == pytest.approx(0.0, abs=0.005)
    assert got.edges.width == pytest.approx(2 * HW, abs=0.01)


def test_closed_door_found_only_as_a_box_under_the_fridge():
    labels, dets, depth = sam("closed", scores={"door": 0.5})
    assert not (labels == 2).any()
    got, why = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE, 2 * HW)
    assert why == "" and got.closed
    assert got.offset == pytest.approx(FRONT_X, abs=0.01)


def test_no_door_and_no_inside_refused():
    labels, dets, depth = sam("none")
    dets = [d for d in dets if d[1] == "fridge"]
    got, why = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE, 2 * HW)
    assert got is None and "neither" in why
    got, why = fm.sam_front(labels, [], depth, K, T_S_CAM, AXES, DOOR_FACE, 2 * HW)
    assert got is None and "no fridge" in why


def test_interior_inside_the_door_box_is_the_door():
    labels, dets, depth = sam("closed")
    door_box = next(d[3] for d in dets if d[1] == "door")
    dets = dets + [(0, "interior", 0.9, door_box)]  # a closed door called "interior"
    got, _ = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE, 2 * HW)
    assert got.closed


@pytest.mark.parametrize("door", ["open", "closed"])
def test_depth_plane_is_the_face_frame(door):
    labels, dets, depth = sam(door)
    got, _ = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE, 2 * HW)
    roi = fm.plane_roi(got, depth, K)
    plane, why = fm.depth_plane(depth, K, T_S_CAM, roi, AXES, 5.0)
    assert why == ""
    off = fm.plane_offset(plane, AXES, 0.0, 0.45) + 0.055
    assert off == pytest.approx(FRONT_X, abs=0.012)


def test_depth_roi_leaves_out_the_door():
    labels, dets, depth = sam("open")
    got, _ = fm.sam_front(labels, dets, depth, K, T_S_CAM, AXES, DOOR_FACE, 2 * HW)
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


def test_lateral_check():
    assert fm.lateral_check(0.0, [("body_right", 0.004)], 0.03) == ("", pytest.approx(0.004))
    why, gap = fm.lateral_check(0.0, [("door_left", -0.01), ("door_right", 0.04)], 0.03)
    assert "40 mm apart" in why and "door right edge" in why and gap == pytest.approx(0.04)
    assert "no second measure" in fm.lateral_check(0.0, [], 0.03)[0]
    assert "sides weren't seen" in fm.lateral_check(None, [("body_right", 0.0)], 0.03)[0]


# ------------------------------------------------------------------ the twin's fridge (12-08)
# The fridge and cabinet as the twin builds them (demo-twin ws11-fridge/scene/build.py and
# fridge_cabinet.yaml): carcass 0.4477 x 0.8262 x 0.3683 m with 40 mm walls, white liner inside,
# two shelves 66 mm behind the front; door slab 44.5 mm, 50.5 mm in front of the body, liner and
# bins behind it, hinged on the left at a pin 19 mm behind its face; cabinet walls 32 mm clear of
# the fridge, their front 10 mm proud of the door's face. The body's front centre is the twin's
# truth, (0.970, 0.000, 0.2505) in arm_mount. The scene camera: gen_1_5's calibrated mount
# (rammp-deployments cameras.yaml), moved (+82, -39 mm), turned -1.6 deg and tilted 2.1 deg, with
# f 267 px on 640 x 400, the fit that puts this scene's boxes within 2 px of those SAM 3 returned
# in the twin's runs (29-front-sam3-c9d62cc sfa and sfc detect.jsonl).

TW_X, TW_Z, TW_W, TW_H, TW_D, TW_WALL = 0.970, 0.2505, 0.4477, 0.8262, 0.3683, 0.04
TW_SHAPE = (400, 640)
TW_K = np.array([[267.18, 0, 320.0], [0, 267.18, 200.0], [0, 0, 1.0]])


def _rot_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _twin_camera():
    body = geo.quat_to_matrix((0.0137645, 0.0170993, 0.2148372, 0.9764032))  # x fwd, z up
    optical = np.column_stack([-body[:, 1], -body[:, 2], body[:, 0]])
    c, s = np.cos(np.radians(2.107)), np.sin(np.radians(2.107))
    tilt = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    xyz = np.array([0.151329, -0.571954, 0.391385]) + [0.0823, -0.0386, 0.0]
    return geo.make_transform(_rot_z(-1.569) @ optical @ tilt, xyz)


TW_CAM = _twin_camera()


def _obb(lo, hi, role):
    lo, hi = np.array(lo, float), np.array(hi, float)
    return (lo + hi) / 2, np.eye(3), (hi - lo) / 2, role


def twin_scene(door_deg, y0=0.0):
    """[(centre, R, half size, role)]: role fridge, interior (the liner), door, or "" (the
    cabinet, the room)."""
    x0, x1 = TW_X, TW_X + TW_D
    yl, yr, zb, zt = y0 + TW_W / 2, y0 - TW_W / 2, TW_Z - TW_H / 2, TW_Z + TW_H / 2
    w, skin = TW_WALL, 0.003
    boxes = [
        _obb((x0, yl - w, zb), (x1, yl, zt), "fridge"),
        _obb((x0, yr, zb), (x1, yr + w, zt), "fridge"),
        _obb((x0, yr, zb), (x1, yl, zb + w), "fridge"),
        _obb((x0, yr, zt - w), (x1, yl, zt), "fridge"),
        _obb((x1 - w, yr, zb), (x1, yl, zt), "fridge"),
    ]
    a, b, c, d, back = yr + w, yl - w, zb + w, zt - w, x1 - w
    boxes += [
        _obb((x0, b - skin, c), (back, b, d), "interior"),
        _obb((x0, a, c), (back, a + skin, d), "interior"),
        _obb((x0, a, c), (back, b, c + skin), "interior"),
        _obb((x0, a, d - skin), (back, b, d), "interior"),
        _obb((back - skin, a, c), (back, b, d), "interior"),
    ]
    boxes += [
        _obb((x0 + 0.066, a, z), (back, b, z + 0.006), "interior") for z in (c + 0.3, c + 0.52)
    ]
    face, dz0, dz1 = x0 - 0.0505, zb + 0.019, zt - 0.012
    door = [
        _obb((face, yr, dz0), (face + 0.0445, yl, dz1), "door"),
        _obb(
            (face + 0.0445, yr + 0.048, dz0 + 0.06), (face + 0.07, yl - 0.048, dz1 - 0.06), "door"
        ),
    ]
    for k in range(4):
        z = dz0 + 0.12 + 0.17 * k
        door.append(
            _obb((face + 0.07, yr + 0.055, z), (face + 0.1067, yl - 0.055, z + 0.07), "door")
        )
    pin, R = np.array([face + 0.019, yl, 0.0]), _rot_z(-door_deg)  # the free edge swings out
    boxes += [(pin + R @ (c_ - pin), R @ r, h, role) for c_, r, h, role in door]
    cf, cl, cr = face - 0.010, yl + 0.032, yr - 0.032
    boxes += [
        _obb((cf, cl, -0.6), (cf + 0.61, cl + 0.0476, 1.3), ""),
        _obb((cf, cr - 0.0476, -0.6), (cf + 0.61, cr, 1.3), ""),
        _obb((cf, cr, zb - 0.05), (cf + 0.61, cl, zb), ""),
        _obb((cf, cr, zt + 0.06), (cf + 0.61, cl, zt + 0.108), ""),
        _obb((cf + 0.6, cr, -0.6), (cf + 0.61, cl, 1.3), ""),
        _obb((2.5, -3, -1), (2.6, 3, 3), ""),
    ]
    return boxes


def twin_render(boxes):
    """(depth m, role of the nearest box per pixel) on the twin's scene camera."""
    v, u = np.mgrid[0 : TW_SHAPE[0], 0 : TW_SHAPE[1]]
    rays = np.stack(
        [(u - TW_K[0, 2]) / TW_K[0, 0], (v - TW_K[1, 2]) / TW_K[1, 1], np.ones(u.shape)], -1
    )
    D, o = rays @ TW_CAM[:3, :3].T, TW_CAM[:3, 3]
    best, role = np.full(u.shape, np.inf), np.full(u.shape, "", dtype=object)
    with np.errstate(divide="ignore", invalid="ignore"):
        for c, R, h, r in boxes:
            ol, dl = R.T @ (o - c), D @ R
            t1, t2 = (-h - ol) / dl, (h - ol) / dl
            tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
            tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
            hit = (tmax >= tmin) & (tmin > 1e-6) & (tmin < best)
            best[hit], role[hit] = tmin[hit], r
    return np.where(np.isfinite(best), best, 0.0), role


def twin_sam(door_deg, grow_px=0, drop=0.0, y0=0.0):
    """(labels, dets, depth, role): the twin's SAM 3 answer (each mask its geoms' pixels, score
    0.9), its sfd degradation optionally: every mask grown grow_px and `drop` of its pixels
    dropped, painted interior, door, fridge (the order that gives sfd's pixel counts)."""
    depth, role = twin_render(twin_scene(door_deg, y0))
    rng = np.random.default_rng(0)
    labels, dets = np.zeros(TW_SHAPE, np.uint16), []
    for mid, r in enumerate(("interior", "door", "fridge"), start=1):
        m = fm._grow(role == r, grow_px)
        if drop:
            m &= rng.random(m.shape) >= drop
        labels[m] = mid
    for mid, r in enumerate(("interior", "door", "fridge"), start=1):
        if (labels == mid).any():
            dets.append((mid, r, 0.9, _det_box(labels == mid)))
    return labels, dets, depth, role


def old_centre(labels, dets, depth):
    """c9d62cc's lateral centre: the 8-92 percentile middle of the interior's points (door
    open), else of the closed door's face points."""
    reg, _ = fm.regions(labels, dets)
    n, a, _ = AXES
    P = fm.lift(depth, TW_K, TW_CAM)
    valid = np.isfinite(P).all(-1)
    if not reg.closed:
        return fm._mid(P[reg.interior & ~fm._grow(reg.door, fm.DOOR_DILATE_PX) & valid] @ a)
    pts = P[fm._shrink(reg.door, fm.DOOR_ERODE_PX) & valid]
    s = pts @ n
    h, e = np.histogram(s, np.arange(s.min() - 0.02, s.max() + 0.03, 0.01))
    i = int(np.argmax(np.convolve(h, [1, 1, 1], "same")))
    return fm._mid(pts[np.abs(s - (e[i] + e[i + 1]) / 2) < fm.PLANE_BAND_M] @ a)


TWIN_CASES = {  # case: (door deg, grow px, drop, the twin's old centre, c9d62cc's here)
    "sfa": (95.0, 0, 0.0, 0.0668, 0.0696),
    "sfc": (0.0, 0, 0.0, -0.0216, -0.0250),
    "sfd": (95.0, 4, 0.1, 0.0732, 0.0829),
}


@pytest.mark.parametrize("case", sorted(TWIN_CASES))
def test_twin_lateral_before_and_after(case):
    """Before (c9d62cc): +67, -22, +73 mm in the twin, +70, -25, +83 mm here. After: within 5 mm,
    and the check agrees within 7 mm."""
    deg, grow, drop, _, before = TWIN_CASES[case]
    labels, dets, depth, _ = twin_sam(deg, grow, drop)
    assert old_centre(labels, dets, depth) == pytest.approx(before, abs=0.002)
    got, why = fm.sam_front(labels, dets, depth, TW_K, TW_CAM, AXES, 0.0505, TW_W)
    assert why == "" and got.closed == (deg == 0.0)
    assert got.lateral_from == ("door" if deg == 0.0 else "opening")
    assert abs(got.lateral) < 0.005
    why, gap = fm.lateral_check(got.lateral, got.checks, 0.03)
    assert why == "" and gap < 0.007


def test_twin_why_the_interior_points_were_biased():
    """The camera, 0.6 m to the right, sees the left inside wall whole and only the right one's
    3 mm edge; the right half of the back wall is behind the carcass: 88% of the interior's
    points lie left of the centre, and its 92nd percentile is the left wall."""
    depth, role = twin_render(twin_scene(95.0))
    P = fm.lift(depth, TW_K, TW_CAM)
    a = P[role == "interior"] @ AXES[1]
    assert np.mean(a > 0) > 0.85
    assert np.percentile(a, 92) == pytest.approx(TW_W / 2 - TW_WALL, abs=0.004)
    assert np.percentile(a, 8) > -0.05  # the right side of the opening is 0.184 m out


def test_twin_rim_seen_both_sides():
    labels, dets, depth, _ = twin_sam(95.0)
    got, _ = fm.sam_front(labels, dets, depth, TW_K, TW_CAM, AXES, 0.0505, TW_W)
    inner = TW_W / 2 - TW_WALL
    assert got.edges.left == pytest.approx(inner, abs=0.003)
    assert got.edges.right == pytest.approx(-inner, abs=0.003)
    assert [k for k, _ in got.checks] == ["body_right"]  # the door is on the left


def test_twin_fridge_moved_sideways():
    labels, dets, depth, _ = twin_sam(95.0, y0=0.05)
    got, _ = fm.sam_front(labels, dets, depth, TW_K, TW_CAM, AXES, 0.0505, TW_W)
    assert got.lateral == pytest.approx(0.05, abs=0.005)
    assert fm.lateral_check(got.lateral, got.checks, 0.03)[0] == ""


def test_twin_wrong_width_refused():
    labels, dets, depth, _ = twin_sam(95.0)
    got, _ = fm.sam_front(labels, dets, depth, TW_K, TW_CAM, AXES, 0.0505, 0.52)
    why, gap = fm.lateral_check(got.lateral, got.checks, 0.03)
    assert "apart" in why and gap > 0.03


def test_twin_door_ajar_hides_one_rim_uses_visible_rim_and_width():
    """At 30 deg the door stands in front of the opening's left side: single-rim fallback uses
    the unobscured right rim plus the inner opening width and agrees with body_right."""
    labels, dets, depth, _ = twin_sam(30.0)
    got, _ = fm.sam_front(labels, dets, depth, TW_K, TW_CAM, AXES, 0.0505, TW_W)
    assert got.lateral == pytest.approx(0.0, abs=0.01) and got.lateral_from == "opening"
    why, gap = fm.lateral_check(got.lateral, got.checks, 0.03)
    assert why == "" and gap is not None and gap < 0.01


def test_twin_closed_door_degraded_masks():
    """Grown masks reach the cabinet's left wall, which crosses the door's plane in the gap: only
    the door face's largest part counts."""
    labels, dets, depth, _ = twin_sam(0.0, 4, 0.1)
    got, why = fm.sam_front(labels, dets, depth, TW_K, TW_CAM, AXES, 0.0505, TW_W)
    assert why == "" and got.closed
    assert abs(got.lateral) < 0.005 and got.edges.width == pytest.approx(TW_W, abs=0.01)


def test_cabinet_plane_recovers_angled_fridge_yaw_and_ignores_open_door():
    """When the chair approaches 14 deg crooked relative to the fridge and adjacent cabinet
    (with the door open), cabinet_plane_roi + cabinet_plane + cabinet_axes recover the true
    cabinet normal within 0.5 deg and align the fridge model parallel to the cabinet."""
    yaw_true = float(np.radians(14.0))
    n_true = np.array([np.cos(yaw_true), np.sin(yaw_true), 0.0])
    a_true = np.array([-np.sin(yaw_true), np.cos(yaw_true), 0.0])
    up = np.array([0.0, 0.0, 1.0])

    # Render a 240x320 synthetic scene: flat cabinet surround at n_true . p = 1.15 m,
    # fridge opening recessed 5.5 cm behind it (n_true . p = 1.205 m), back wall at 1.55 m,
    # and an angled open door on the left side.
    H, W = 240, 320
    K = np.array([[280.0, 0.0, 160.0], [0.0, 280.0, 120.0], [0.0, 0.0, 1.0]])
    T_S_cam = np.eye(4)
    # Camera optical +z -> arm_mount +x, +x -> -y, +y -> -z
    T_S_cam[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    T_S_cam[:3, 3] = np.array([0.0, 0.0, 0.45])

    vv, uu = np.mgrid[0:H, 0:W]
    rays_c = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1)
    rays_s = rays_c @ T_S_cam[:3, :3].T
    o = T_S_cam[:3, 3]

    def ray_plane(n_p, d_p):
        t = (d_p - float(o @ n_p)) / (rays_s @ n_p)
        P = o + t[..., None] * rays_s
        return t, P

    t_cab, P_cab = ray_plane(n_true, 1.15)
    t_body, P_body = ray_plane(n_true, 1.205)
    t_back, _ = ray_plane(n_true, 1.55)

    # Open door on left side (a_true > 0.23), angled 75 deg out toward robot
    n_door = np.array([np.cos(yaw_true - 1.1), np.sin(yaw_true - 1.1), 0.0])
    t_door, P_door = ray_plane(n_door, 0.90)

    lat_cab = P_cab @ a_true
    z_cab = P_cab @ up
    lat_body = P_body @ a_true
    z_body = P_body @ up

    in_opening = (np.abs(lat_body) <= 0.18) & (z_body >= 0.12) & (z_body <= 0.78)
    in_fridge = (np.abs(lat_body) <= 0.225) & (z_body >= 0.06) & (z_body <= 0.84)
    in_door = (lat_cab > 0.225) & (lat_cab < 0.42) & (z_cab >= 0.06) & (z_cab <= 0.84)
    in_cabinet = (
        ((lat_cab >= -0.65) & (lat_cab < -0.225)) | ((z_cab > 0.84) & (z_cab <= 1.05))
    ) & (z_cab >= 0.0)

    depth = np.full((H, W), np.nan, dtype=float)
    depth[in_cabinet] = t_cab[in_cabinet]
    depth[in_fridge] = t_body[in_fridge]
    depth[in_opening] = t_back[in_opening]
    depth[in_door] = t_door[in_door]

    labels = np.zeros((H, W), dtype=np.uint16)
    labels[in_fridge] = 1
    labels[in_opening] = 2
    labels[in_door] = 3

    def _box(m):
        ys, xs = np.nonzero(m)
        return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))

    dets = [
        (1, fm.FRIDGE, 0.95, _box(in_fridge)),
        (2, fm.INTERIOR, 0.92, _box(in_opening)),
        (3, fm.DOOR, 0.90, _box(in_door)),
    ]

    sam0, why = fm.sam_front(labels, dets, depth, K, T_S_cam, AXES, 0.0505, 0.45)
    assert why == "" and sam0 is not None
    roi = fm.cabinet_plane_roi(sam0, depth, K)
    plane, qual, p_why = fm.cabinet_plane(
        depth, K, T_S_cam, roi, AXES, yaw_deg=25.0, sam_offset=sam0.offset
    )
    assert p_why == "" and plane is not None and qual["trusted"]
    assert abs(qual["yaw_deg"] - 14.0) < 0.5
    assert qual["rms_mm"] < 2.0

    axes_cab, info = fm.cabinet_axes([(plane, qual)] * 3, AXES, 3)
    assert info["cabinet_aligned"]
    assert abs(info["cabinet_yaw_deg"] - 14.0) < 0.5
    # Re-projecting sam_front onto the cabinet-aligned normal hits true 1.205 m front depth cleanly
    sam_cab, why2 = fm.sam_front(labels, dets, depth, K, T_S_cam, axes_cab, 0.0505, 0.45)
    assert why2 == "" and sam_cab is not None
    assert abs(sam_cab.offset - 1.205) < 0.015

    # Without trusted planes, cabinet_axes safely falls back to robot_forward
    axes_fb, info_fb = fm.cabinet_axes([(None, None)] * 3, AXES, 3)
    assert not info_fb["cabinet_aligned"]
    assert np.allclose(axes_fb[0], AXES[0])
