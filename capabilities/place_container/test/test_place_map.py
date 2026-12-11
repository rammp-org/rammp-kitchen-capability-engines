"""place_map.py (place_here's map picker) on spots.synthetic_scene's table: which spots can be picked, the picture,
taps, and the stored plans' encoding.

python3 -m pytest -q capabilities/place_container/test/test_place_map.py
"""

import lzma
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from place_container import place_map, spots

R = 0.087  # the container's footprint radius (plan.BOWL_RADIUS + plan.LIP_WIDTH)
BIAS = 0.01


def make_map(tmp_path, refuse=lambda x, y: False, table_z=spots.MOCK_TABLE["z"] + BIAS, step=0.02, plans=()):
    xs = np.round(np.arange(0.40, 1.30 + 1e-9, step), 3)
    ys = np.round(np.arange(-0.80, 0.70 + 1e-9, step), 3)
    x, y = np.meshgrid(xs, ys, indexing="ij")
    x, y = x.ravel(), y.ravel()
    ok = np.array([not refuse(a, b) for a, b in zip(x, y, strict=True)])
    d = tmp_path / "map"
    (d / "plans").mkdir(parents=True)
    np.savez(
        d / "map.npz",
        x=x,
        y=y,
        ok=ok,
        hand=np.where(ok, "-30 deg", ""),
        t=np.zeros(len(x)),
        why=np.where(ok, "", "refused"),
        q0=np.radians([29.9, -117.9, -178.6, -127.3, 2.1, -64.7, -14.5]),
        table_z=table_z,
        step=step,
    )
    for i, p in plans:
        (d / "plans" / f"{i}.pkl.xz").write_bytes(lzma.compress(pickle.dumps(place_map.encode(p), protocol=4)))
    return place_map.load(d)


def look(pmap, scene=None, **kw):
    scene = scene or spots.synthetic_scene()
    return place_map.look(scene, pmap, footprint_r=R, table_bias=BIAS, **kw)


def test_pickable_is_planned_and_on_the_table(tmp_path):
    pmap = make_map(tmp_path, refuse=lambda x, y: y > 0.3)  # the map: nothing plans left of y = 0.3
    v = look(pmap)
    assert v.problem == ""
    assert v.pick.any()
    assert not (v.pick & ~pmap.ok).any()  # only where the place plans
    assert not v.pick[pmap.y > 0.3].any()
    t = spots.MOCK_TABLE
    px, py = pmap.x[v.pick], pmap.y[v.pick]
    # the whole footprint on the table (as far as the camera sees it)
    assert (px - R >= t["x"][0] - 0.01).all() and (py - R >= t["y"][0] - 0.01).all()
    assert (py + R <= t["y"][1] + 0.01).all()
    assert abs(v.table_z - t["z"]) < 0.005


def test_what_stands_on_the_table_is_not_checked(tmp_path):
    pmap = make_map(tmp_path)
    v = look(pmap)
    # the cup (0.90..0.98, 0.00..0.08) is inside the table seen round it: spots by it stay pickable
    near_cup = (np.abs(pmap.x - 0.94) < 0.03) & (np.abs(pmap.y - 0.04) < 0.03)
    assert v.pick[near_cup].any()


def test_table_not_at_the_maps_height_is_refused(tmp_path):
    pmap = make_map(tmp_path, table_z=spots.MOCK_TABLE["z"] + BIAS + 0.08)
    v = look(pmap)
    assert not v.pick.any()
    assert v.problem
    pmap = make_map(tmp_path / "b", table_z=spots.MOCK_TABLE["z"] + BIAS + 0.04)  # in the band, past z_tol
    v = look(pmap)
    assert not v.pick.any()
    assert v.problem  # no table at that height: at most the sides of what stands on it, which don't fit a level plane


def test_tilted_table_is_refused(tmp_path):
    pmap = make_map(tmp_path)
    scene = spots.synthetic_scene()
    tilt = np.radians(5.0)  # the camera's tf off by 5 deg about x: the table looks tilted
    Rx = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    scene.T = scene.T.copy()
    scene.T[:3, :3] = Rx @ scene.T[:3, :3]
    v = look(pmap, scene)
    assert "tilted" in v.problem
    assert not v.pick.any()


def _tap_at(view, box, x, y, z):
    uv, _ = spots.project([[x, y, z]], view.K, view.T)
    u0, v0, u1, v1 = box
    w, h = place_map.OUT_SIZE
    return {
        "stream_id": place_map.OVERLAY_STREAM,
        "tap_point": [(uv[0, 0] - u0) / (u1 - u0) * w, (uv[0, 1] - v0) / (v1 - v0) * h],
        "image_size": [w, h],
    }


def test_tap_snaps_to_the_nearest_pickable_spot(tmp_path):
    pmap = make_map(tmp_path)
    v = look(pmap)
    box = place_map.crop_box(pmap, v, R)
    k0 = np.flatnonzero(v.pick)[len(np.flatnonzero(v.pick)) // 2]
    k, why = place_map.tapped(pmap, v, box, _tap_at(v, box, pmap.x[k0] + 0.004, pmap.y[k0] - 0.006, v.table_z))
    assert why == "" and k == k0
    # the scene camera's own image too
    uv, _ = spots.project([[pmap.x[k0], pmap.y[k0], v.table_z]], v.K, v.T)
    ev = {"stream_id": place_map.SCENE_STREAM, "tap_point": list(uv[0]), "image_size": list(v.size)}
    assert place_map.tapped(pmap, v, box, ev) == (k0, "")


def test_tap_off_the_planned_area_says_why(tmp_path):
    pmap = make_map(tmp_path, refuse=lambda x, y: y > 0.3)
    v = look(pmap)
    box = (0.0, 0.0, float(v.size[0]), float(v.size[1]))
    k, why = place_map.tapped(pmap, v, box, _tap_at(v, box, 0.8, 0.45, v.table_z))
    assert k is None and why == "the arm can't put the container down there"
    k, why = place_map.tapped(pmap, v, box, {"stream_id": "camera/other", "tap_point": [1, 1], "image_size": [2, 2]})
    assert k is None and "can't use a tap" in why


def test_render_shows_the_pickable_table_and_the_ring(tmp_path):
    pmap = make_map(tmp_path)
    scene = spots.synthetic_scene()
    scene.rgb = np.full(scene.depth_m.shape + (3,), 200, np.uint8)
    v = look(pmap, scene)
    box = place_map.crop_box(pmap, v, R)
    k = np.flatnonzero(v.pick)[0]
    img = place_map.render(pmap, v, box, R, ring=(pmap.x[k], pmap.y[k]))
    assert img.shape == (place_map.OUT_SIZE[1], place_map.OUT_SIZE[0], 3)
    assert (img == place_map.RING_OK).all(axis=-1).any()
    bright = (img > 150).all(axis=-1).mean()
    dim = (img < 100).all(axis=-1).mean()
    assert bright > 0.05 and dim > 0.05


def test_stored_plan_roundtrip_is_exact(tmp_path):
    rng = np.random.default_rng(0)
    p = SimpleNamespace(
        height=np.float64(0.19),
        knots=[rng.normal(size=7) for _ in range(3)],
        carry=(rng.normal(size=5), rng.normal(size=(5, 7)), rng.normal(size=(5, 7))),
        s_carry={"tilt_deg": 0.1, "clear_link": "arm_forearm_link"},
        approach=[("approach'", rng.normal(size=7)), ("approach", rng.normal(size=7))],
        table_tool=0.25,
    )
    pmap = make_map(tmp_path, plans=[(7, p)])
    q = pmap.plan(7)
    assert pmap.plan(8) is None
    assert q.height == pytest.approx(0.19) and isinstance(q.knots, list) and isinstance(q.carry, tuple)
    for a, b in zip(p.carry, q.carry, strict=True):
        assert np.array_equal(a, b)
    assert q.approach[1][0] == "approach" and np.array_equal(q.approach[1][1], p.approach[1][1])
    assert q.s_carry == p.s_carry


def test_start_offset_wraps(tmp_path):
    pmap = make_map(tmp_path)
    q = pmap.q0.copy()
    q[2] += 2 * np.pi + np.radians(0.2)
    assert pmap.start_off_deg(q) == pytest.approx(0.2, abs=1e-6)


def test_a_replaced_maps_plans_are_refused(tmp_path):
    pmap = make_map(tmp_path, plans=[(3, SimpleNamespace(a=1)), (4, SimpleNamespace(a=2))])
    assert pmap.plan(3).a == 1
    with np.load(tmp_path / "map" / "map.npz") as d:
        np.savez(tmp_path / "map" / "map.npz", **{**d, "table_z": 0.5})
    assert pmap.plan(3).a == 1  # already loaded: the loaded map's own
    with pytest.raises(ValueError, match="was replaced"):
        pmap.plan(4)


def test_a_file_that_names_code_is_not_a_plan(tmp_path):
    pmap = make_map(tmp_path)
    (tmp_path / "map" / "plans" / "3.pkl.xz").write_bytes(lzma.compress(pickle.dumps(print, protocol=4)))
    with pytest.raises(pickle.UnpicklingError, match="names builtins.print"):
        pmap.plan(3)


@pytest.mark.parametrize("name", ["map.npz", "plans/3.pkl.xz"])
def test_a_truncated_file_is_unreadable(tmp_path, name):
    pmap = make_map(tmp_path, plans=[(3, SimpleNamespace(a=1))])
    f = tmp_path / "map" / name
    f.write_bytes(f.read_bytes()[:40])
    with pytest.raises(place_map.UNREADABLE):
        place_map.load(tmp_path / "map") if name == "map.npz" else pmap.plan(3)


def test_whole_turns_from_the_start_are_told_apart(tmp_path):
    pmap = make_map(tmp_path)
    q = pmap.q0.copy()
    q[6] += 2 * np.pi
    assert pmap.start_off_deg(q) < 1e-6
    turns = place_map.whole_turns(pmap.q0, q)
    np.testing.assert_allclose(turns, [0, 0, 0, 0, 0, 0, 2 * np.pi])
    assert not place_map.whole_turns(pmap.q0, pmap.q0 + 0.5).any()


def test_spots_off_the_maps_height_on_a_table_tilted_within_the_limit_cannot_be_picked(tmp_path):
    pmap = make_map(tmp_path)
    scene = spots.synthetic_scene()
    tilt = np.radians(2.5)
    Rx = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    T, about = scene.T.copy(), np.array([0.85, 0.0, spots.MOCK_TABLE["z"]])  # the table turned about its own middle
    T[:3, :3], T[:3, 3] = Rx @ T[:3, :3], Rx @ (T[:3, 3] - about) + about
    scene.T = T
    v = look(pmap, scene, z_tol=0.015)
    assert v.problem == "" and v.pick.any()
    z = spots.plane_z(v.plane, pmap.x[v.pick], pmap.y[v.pick])
    assert (np.abs(z - (pmap.table_z - BIAS)) <= 0.015).all()


def coloured(scene, cloth=None):
    """`scene` (spots.synthetic_scene without boxes) with its picture: the table's top pale, the rest dark; `cloth`
    ((x0, x1), (y0, y1)): something dark there, at the table's height."""
    h, w = scene.depth_m.shape
    v, u = np.mgrid[0:h, 0:w]
    K, T, t = scene.K, scene.T, spots.MOCK_TABLE
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))], -1) @ T[:3, :3].T
    s = (t["z"] - T[2, 3]) / d[..., 2]
    x, y = T[0, 3] + s * d[..., 0], T[1, 3] + s * d[..., 1]
    on = (s > 0) & (x >= t["x"][0]) & (x <= t["x"][1]) & (y >= t["y"][0]) & (y <= t["y"][1])
    scene.rgb = np.where(on[..., None], np.array([215, 195, 175]), np.array([110, 95, 85])).astype(np.uint8)
    if cloth is not None:
        (x0, x1), (y0, y1) = cloth
        c = (s > 0) & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        scene.depth_m = np.where(c, s, scene.depth_m).astype(np.float32)
        scene.rgb[c] = (120, 90, 60)
    return scene


def noisy(scene, seed, sd=0.02):
    """`scene` with its depth off by `sd` of it, patch by patch, as the scene camera's is, some pixels without any."""
    rng = np.random.default_rng(seed)
    out = spots.Scene(scene.depth_m, scene.K, scene.T, stamp=seed)
    h, w = scene.depth_m.shape
    patch = np.kron(rng.normal(0, sd, (h // 8 + 1, w // 8 + 1)), np.ones((8, 8)))[:h, :w]
    out.depth_m = np.where(rng.random((h, w)) < 0.1, 0.0, scene.depth_m * (1 + patch)).astype(np.float32)
    out.rgb = getattr(scene, "rgb", None)
    return out


def test_several_frames_together_are_steadier_than_one():
    clean = coloured(spots.synthetic_scene(boxes=()))
    frames = [noisy(clean, k) for k in range(5)]
    both = place_map.fused(frames)
    seen = (clean.depth_m > 0) & (both.depth_m > 0)
    err = [np.abs(s.depth_m - clean.depth_m)[seen & (s.depth_m > 0)].mean() for s in (frames[0], both)]
    assert err[1] < 0.65 * err[0]
    assert both.stamp == 4 and both.rgb is frames[-1].rgb
    one = [spots.Scene(np.where(k < 2, 1.0, 0.0) * np.ones((2, 2)), clean.K, clean.T) for k in range(5)]
    assert not place_map.fused(one).depth_m.any()  # a pixel most frames have no depth at: none


def test_the_outline_takes_no_notice_of_gaps_or_things_on_the_table(tmp_path):
    pmap = make_map(tmp_path)
    clean = coloured(spots.synthetic_scene(boxes=()))
    all_of_it = look(pmap, clean, whole=True).pick
    v = look(pmap, place_map.fused([noisy(clean, k) for k in range(5)]), whole=True, max_tilt_deg=5.0)
    assert v.problem == "" and (v.pick & all_of_it).sum() > 0.85 * all_of_it.sum()


def test_what_is_at_the_tables_height_but_not_its_colour_is_not_table(tmp_path):
    pmap = make_map(tmp_path)
    t = spots.MOCK_TABLE
    edge = t["y"][1]
    plain = look(pmap, coloured(spots.synthetic_scene(boxes=())), whole=True)
    # a person's lap against the table's left edge
    scene = coloured(spots.synthetic_scene(boxes=()), cloth=((0.6, 1.1), (edge, edge + 0.25)))
    lap = look(pmap, scene, whole=True)
    assert lap.pick.any() and (pmap.y[lap.pick] + R <= edge + 0.01).all()
    assert (lap.pick & ~plain.pick).sum() <= 5


def test_a_tables_colour_that_cannot_be_found_is_a_problem(tmp_path, monkeypatch):
    monkeypatch.setattr(place_map, "table_by_colour", lambda view: None)
    v = look(make_map(tmp_path), coloured(spots.synthetic_scene(boxes=())), whole=True)
    assert "colour" in v.problem and not v.pick.any()


def test_whether_the_table_or_the_chair_has_moved(tmp_path):
    pmap = make_map(tmp_path)
    rng = np.random.default_rng(0)
    scene = coloured(spots.synthetic_scene(boxes=()))
    room = np.kron(rng.integers(0, 60, (50, 80, 1)), np.ones((8, 8, 1))).astype(np.uint8)
    scene.rgb = scene.rgb // 2 + room
    held, again = look(pmap, scene), look(pmap, scene)
    k = int(np.flatnonzero(held.pick)[held.pick.sum() // 2])
    assert place_map.moved(pmap, held, again, k) == ""
    again.seen = held.seen.copy()
    again.seen[100:250, 200:330] = 20  # someone walks through the picture
    assert place_map.moved(pmap, held, again, k) == ""
    again.seen = np.roll(held.seen, 10, axis=1)  # the chair turned
    assert "moved" in place_map.moved(pmap, held, again, k)
    again.seen, again.plane = held.seen, (held.plane[0], held.plane[1], held.plane[2] + 0.05)
    assert "moved" in place_map.moved(pmap, held, again, k)
    again.problem = "the table looks 7 degrees tilted"
    assert place_map.moved(pmap, held, again, k) == again.problem


def test_the_whole_table_has_no_holes_where_things_stand():
    seen = np.zeros((60, 80), bool)
    seen[10:50, 10:70] = True
    seen[25:35, 30:40] = False  # something on it
    seen[10:14, 40:50] = False  # a notch in its edge: a shadow
    seen[:, 52:55] = False  # ... and one across it
    seen[55, 75] = True  # a stray cell
    whole = place_map.whole_table(seen)
    assert whole[25:35, 30:40].all() and whole[11:14, 40:50].all() and whole[12:48, 52:55].all()
    assert not whole[55, 75] and not whole[:9].any() and not whole[:, 72:].any()


def test_a_spots_route(tmp_path):
    pmap = make_map(tmp_path)
    assert pmap.route(0) == []  # a map without any
    d = dict(np.load(tmp_path / "map" / "map.npz"))
    d["route"] = np.full(len(d["x"]), "", dtype="<U200")
    d["route"][3] = "[[0.5, 0.1, 0.43, 0.0], [0.7, 0.1, 0.43, -30.0]]"
    np.savez(tmp_path / "map" / "map.npz", **d)
    pmap = place_map.load(tmp_path / "map")
    assert pmap.route(3) == [[0.5, 0.1, 0.43, 0.0], [0.7, 0.1, 0.43, -30.0]] and pmap.route(4) == []


def test_a_plan_runs_whole_turns_on():
    q = np.linspace(0.0, 0.6, 14).reshape(2, 7)
    samples = (np.array([0.0, 1.0]), q, q * 0.1)
    p = SimpleNamespace(
        knots=list(q),
        line=([0.4, 0.3], q),
        descent=([0.3, 0.2], q),
        approach=[("approach", q[1])],
        carry=samples,
        appr=None,
        back=samples,
    )
    turns = np.array([0, 0, 2 * np.pi, 0, 0, 0, 0])
    out = place_map.turned_by(p, turns)
    for joints in (out.knots, out.line[1], out.descent[1], out.carry[1], out.back[1]):
        np.testing.assert_allclose(joints, q + turns)
    np.testing.assert_allclose(out.approach[0][1], q[1] + turns)
    np.testing.assert_allclose(out.carry[2], q * 0.1)  # the speeds are the same
    assert out.appr is None and out.line[0] == [0.4, 0.3]
