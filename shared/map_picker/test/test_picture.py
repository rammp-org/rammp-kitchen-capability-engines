"""map_picker.picture on a synthetic frame: a camera 0.6 m over a flat table looking down at it at 50 deg."""

import numpy as np
import pytest

from map_picker import picture as mp

TABLE_Z = 0.18
W, H = 320, 240


def _camera(tilt_deg=0.0):
    """K, T (base <- optical) of a camera at (0, 0, 0.78) looking along +x, pitched 50 deg down."""
    K = np.array([[250.0, 0, W / 2], [0, 250.0, H / 2], [0, 0, 1.0]])
    pitch = np.radians(50.0)
    # optical axes in the base frame: z forward-down, x right (-y base), y down
    z = np.array([np.cos(pitch), 0.0, -np.sin(pitch)])
    x = np.array([0.0, -1.0, 0.0])
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = [0.0, 0.0, 0.78]
    return K, T


def _frame(table_z=TABLE_Z, slope=0.0, box=None):
    """Depth (metres along the optical axis) of the plane z = table_z + slope * x, and a box standing on it."""
    K, T = _camera()
    v, u = np.mgrid[0:H, 0:W]
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    ray = d @ T[:3, :3].T
    eye = T[:3, 3]
    s = (table_z - eye[2]) / (ray[..., 2] - slope * ray[..., 0])
    s = np.where(s > 0, s, 0.0)
    depth = s.copy()  # d has unit optical z: s is the depth
    if box is not None:  # a 6 cm tall disc at (x, y, r): nearer the camera where its top is seen
        bx, by, br = box
        top = (table_z + 0.06 - eye[2]) / ray[..., 2]
        px, py = eye[0] + top * ray[..., 0], eye[1] + top * ray[..., 1]
        on = np.hypot(px - bx, py - by) < br
        depth = np.where(on, top, depth)
    rgb = np.full((H, W, 3), 120, np.uint8)
    return depth.astype(np.float32), K, T, rgb


@pytest.fixture
def smap(tmp_path):
    xs, ys = np.meshgrid(np.arange(0.40, 0.90, 0.03), np.arange(-0.30, 0.31, 0.03), indexing="ij")
    x, y = xs.ravel(), ys.ravel()
    ok = x < 0.85  # the far row doesn't plan
    np.savez(
        tmp_path / "map.npz", x=x, y=y, ok=ok, q0=np.zeros(7), table_z=TABLE_Z, step=0.03, hand=np.full(len(x), "a")
    )
    return mp.SpotMap(tmp_path)


def test_map_loads_with_its_extra_arrays(smap):
    assert smap.extra["hand"][0] == "a"
    assert smap.at(0.40, -0.30) == 0
    assert smap.at(5.0, 5.0) == -1


def test_pickable_is_planned_on_the_table_and_not_blocked(smap):
    depth, K, T, rgb = _frame()
    blocked = np.full(len(smap.x), "", dtype=object)
    k = int(smap.at(0.61, 0.0))
    blocked[k] = "too near the open container"
    view = mp.look(smap, depth, K, T, 0.08, rgb=rgb, blocked=blocked)
    assert view.problem == ""
    assert abs(view.table_z - TABLE_Z) < 0.005
    assert view.pick.any()
    assert not view.pick[~smap.ok].any()
    assert not view.pick[k]


def test_what_stands_on_the_table_is_the_users_to_judge(smap):
    """An object and its shadow, inside the table, count as table: where the user puts theirs is theirs to see."""
    depth, K, T, rgb = _frame(box=(0.61, 0.0, 0.07))
    view = mp.look(smap, depth, K, T, 0.08, rgb=rgb)
    assert view.pick[int(smap.at(0.61, 0.0))]


def test_gaps_between_depth_rows_are_table_and_past_its_edge_is_not(smap):
    """The counter at a grazing view: three depth rows of four missing, none past y = 0.1 (the table's edge)."""
    depth, K, T, rgb = _frame()
    whole = mp.look(smap, depth, K, T, 0.08, rgb=rgb)
    v, u = np.mgrid[0:H, 0:W]
    x, y, _s = mp._on_plane(whole, u, v)
    depth[(v % 4 != 0) | (y > 0.1)] = 0.0
    view = mp.look(smap, depth, K, T, 0.08, rgb=rgb, min_table_points=100)
    inside = whole.pick & (smap.y < 0.1 - 0.08 - 0.03 - 0.03)
    assert inside.any() and view.pick[inside].mean() > 0.9
    assert not view.pick[smap.y > 0.1 - 0.08].any()


def test_a_table_not_at_the_maps_height_is_refused(smap):
    depth, K, T, rgb = _frame(table_z=TABLE_Z + 0.04)
    view = mp.look(smap, depth, K, T, 0.08, rgb=rgb, band=0.06)
    assert "not the" in view.problem and not view.pick.any()


def test_a_tilted_table_is_refused(smap):
    depth, K, T, rgb = _frame(slope=np.tan(np.radians(6.0)))
    view = mp.look(smap, depth, K, T, 0.08, rgb=rgb, band=0.2, z_tol=0.2)
    assert "tilted" in view.problem


def test_colour_and_depth_must_be_aligned(smap):
    depth, K, T, _ = _frame()
    with pytest.raises(ValueError, match="not aligned"):
        mp.look(smap, depth, K, T, 0.08, rgb=np.zeros((10, 10, 3), np.uint8))


def _tap_on(view, box, x, y, z=TABLE_Z):
    (uv,), _ = mp.project([[x, y, z]], view.K, view.T)
    u0, v0, u1, v1 = box
    return {
        "tap_point": [(uv[0] - u0) / (u1 - u0) * mp.OUT_SIZE[0], (uv[1] - v0) / (v1 - v0) * mp.OUT_SIZE[1]],
        "image_size": list(mp.OUT_SIZE),
        "stream_id": mp.OVERLAY_STREAM,
    }


def test_a_tap_snaps_to_the_nearest_pickable_spot(smap):
    depth, K, T, rgb = _frame()
    view = mp.look(smap, depth, K, T, 0.08, rgb=rgb)
    box = mp.crop_box(smap, view, 0.08)
    k, why = mp.tapped(smap, view, box, _tap_on(view, box, 0.611, 0.009))
    assert why == "" and k == int(smap.at(0.61, 0.0))


def test_a_tap_on_a_blocked_spot_says_why(smap):
    depth, K, T, rgb = _frame()
    blocked = np.full(len(smap.x), "", dtype=object)
    near = np.hypot(smap.x - 0.61, smap.y) < 0.08
    blocked[near] = "too near the open container"
    view = mp.look(smap, depth, K, T, 0.08, rgb=rgb, blocked=blocked)
    box = mp.crop_box(smap, view, 0.08)
    k, why = mp.tapped(smap, view, box, _tap_on(view, box, 0.61, 0.0), blocked=blocked, snap=0.01)
    assert k is None and why == "too near the open container"


def test_a_tap_off_the_map_says_the_arm_cant_reach(smap):
    depth, K, T, rgb = _frame()
    view = mp.look(smap, depth, K, T, 0.08, rgb=rgb)
    box = (0.0, 0.0, float(W), float(H))
    k, why = mp.tapped(smap, view, box, _tap_on(view, box, 1.6, 0.0))
    assert k is None and "can't reach" in why


def test_render_and_its_message_fields(smap):
    depth, K, T, rgb = _frame()
    view = mp.look(smap, depth, K, T, 0.08, rgb=rgb)
    box = mp.crop_box(smap, view, 0.08)
    img = mp.render(smap, view, box, 0.08, ring=(0.61, 0.0))
    assert img.shape == (mp.OUT_SIZE[1], mp.OUT_SIZE[0], 3)
    assert (img == mp.RING_OK).all(axis=-1).any()  # the outline is drawn
    f = mp.image_msg_fields(img)
    assert f["width"] == mp.OUT_SIZE[0] and len(f["data"]) == f["step"] * f["height"]


def test_start_offset_wraps(smap):
    assert smap.start_off_deg([2 * np.pi + 0.01] + [0.0] * 6) == pytest.approx(np.degrees(0.01))
