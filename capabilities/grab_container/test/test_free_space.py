"""free_space: odom3d's table_clear masks cast onto the table's top, the approach corridor, and which angles round
the container are free -- clear table, the container's blind spot and own ring, and over the table box's near edge
from the arm's side; anything else (past the table's sides, unseen table, what stands on it) is blocked."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from grab_container import free_space, grasp

W, H = 640, 400
K = (283.8, 283.7, 316.8, 196.5)  # the scene camera's
TOP = 0.70  # the table's top (arm frame z)
C = np.array([0.70, -0.20, TOP + 0.07])  # the container: its coarse point (the brim's height)
MARGIN = 0.02  # odom3d's clear_margin_m


def scene_camera():
    """The scene camera (R, t) in the arm's frame: beside the arm, 0.45 m above the top, looking at the container."""
    t = np.array([0.10, -0.10, TOP + 0.45])
    z = np.r_[C[:2], TOP] - t
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z]), t


def rect(centre, size, yaw=0.0):
    """A table: a rectangle in the arm's frame (centre, size along its own axes, turned `yaw` rad about z), as
    (on_table(xy), its box)."""
    ctr, half = np.asarray(centre, float), np.asarray(size, float) / 2
    U = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])  # rows: its x and y axes
    return (lambda xy: np.all(np.abs((xy - ctr) @ U.T) <= half, axis=1)), (ctr, np.asarray(size, float), yaw)


BIG = rect((0.9, 0.0), (1.2, 1.6))


def big_table(xy):
    return BIG[0](xy)


def message(R, t, table=BIG, not_clear=lambda xy: np.zeros(len(xy), bool), objects=(), container=C):
    """A table_clear message as odom3d makes it: per pixel, its ray cast onto the top; on the table it is "table
    clear", or "table" (not clear) where `not_clear(xy)` or within clear_margin_m of something standing on it.
    `objects` [(xy, radius)] stand on the table, and so does the container: their own footprint is in neither mask
    (odom3d leaves an object's pixels out), with a not-clear ring round it. The table's box is `table`'s."""
    on_table, (bc, bsize, byaw) = table
    fx, fy, cx, cy = K
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], -1) @ R.T
    s = (TOP - t[2]) / rays[..., 2]
    xy = (t[:2] + s[..., None] * rays[..., :2]).reshape(-1, 2)
    ok = (s.ravel() > 0) & on_table(xy)
    objs = [(np.asarray(container, float)[:2], grasp.RING_RADIUS_M), *objects]
    d = np.stack([np.linalg.norm(xy - np.asarray(o, float)[:2], axis=1) - r for o, r in objs]).min(axis=0)
    unseen = ok & (d < 0)
    blocked = ok & ~unseen & ((d < MARGIN) | not_clear(xy))
    labels = np.zeros(H * W, np.uint16)
    labels[ok & ~unseen & ~blocked], labels[blocked] = 2, 1
    # the table's box in the camera frame: its top at TOP (centre half its 0.04 m thickness below), turned by byaw
    centre = R.T @ (np.array([bc[0], bc[1], TOP - 0.02]) - t)
    q = Rotation.from_matrix(R.T @ Rotation.from_euler("z", byaw).as_matrix()).as_quat()  # x, y, z, w
    pose = SimpleNamespace(
        position=SimpleNamespace(x=centre[0], y=centre[1], z=centre[2]),
        orientation=SimpleNamespace(x=q[0], y=q[1], z=q[2], w=q[3]),
    )
    size = SimpleNamespace(x=bsize[0], y=bsize[1], z=0.04)
    obj = lambda cls, mid: SimpleNamespace(  # noqa: E731
        perception_class=cls,
        instance_id=f"table_1{'_clear' if mid == 2 else ''}",
        mask_id=mid,
        has_pose=True,
        pose=pose,
        size=size,
    )
    img = SimpleNamespace(height=H, width=W, step=2 * W, data=labels.tobytes())
    return SimpleNamespace(
        header=SimpleNamespace(frame_id="scene_camera_color_optical_frame"),
        objects=[obj("table", 1), obj("table clear", 2)],
        label_image=img,
    )


def free_map(**kw):
    R, t = scene_camera()
    return free_space.free_map(message(R, t, **kw), K, R, t)


def test_the_corridor_runs_back_from_the_brim_along_the_approach():
    for around in (0.0, 45.0, 90.0):
        pts = free_space.corridor(C, around)
        yaw = np.radians(grasp.approach_yaw(C, around))
        a = np.array([np.cos(yaw), np.sin(yaw)])
        s = (pts - C[:2]) @ a  # along the approach, from the container's centre
        assert s.max() < -grasp.RING_RADIUS_M + 1e-6  # behind the brim's edge
        assert s.min() >= -grasp.RING_RADIUS_M - free_space.CORRIDOR_LENGTH_M - 1e-6
        lat = (pts - C[:2]) @ np.array([-a[1], a[0]])
        assert np.abs(lat).max() <= free_space.CORRIDOR_WIDTH_M / 2 + 1e-6
        assert np.linalg.norm(pts - C[:2], axis=1).min() > grasp.RING_RADIUS_M  # not the container


def test_sweep_is_the_largest_turn_first_on_either_side():
    assert free_space.sweep(0, 90, 15) == [90.0, 75.0, 60.0, 45.0, 30.0, 15.0, 0.0]
    assert free_space.sweep(-90, 0, 30) == [-90.0, -60.0, -30.0, 0.0]
    assert free_space.sweep(-40, 0, 15) == [-40.0, -25.0, -10.0]  # never past the range (round gave +5)


def test_a_clear_table_frees_every_angle():
    fm = free_map()
    assert fm.tables and fm.tables[0][1] == pytest.approx(TOP)
    ctr, U, half = fm.boxes[0]  # the table's box, back in the arm's frame
    assert ctr == pytest.approx([0.9, 0.0], abs=1e-6) and half == pytest.approx([0.6, 0.8])
    assert np.abs(U) == pytest.approx(np.eye(2), abs=1e-6)
    ranked = free_space.rank(fm, C, free_space.sweep())
    assert all(r["free"] for r in ranked), ranked


def test_an_object_on_the_counter_clockwise_side_blocks_those_angles():
    """A box on the table beside the container, where the large angles' corridors run: those are blocked, the
    small ones stay free."""
    yaw90 = np.radians(grasp.approach_yaw(C, 90.0))
    behind90 = C[:2] - (grasp.RING_RADIUS_M + 0.08) * np.array([np.cos(yaw90), np.sin(yaw90)])
    fm = free_map(objects=[(behind90, 0.05)])
    free = {r["around"]: r["free"] for r in free_space.rank(fm, C, free_space.sweep())}
    assert not free[90.0] and not free[75.0]
    assert free[0.0] and free[15.0]


def test_a_cup_beside_the_container_on_the_arms_side_blocks_only_the_headings_past_it():
    """gen_1_5's counter: a cup (4 cm radius, odom3d's 2 cm margin) 18 cm from the container's centre, round the brim
    at -75 deg (the arm's side). Over -90..+90, the headings whose corridor passes it are blocked; the far side and
    0 deg stay free, and the default sweep (0..+90) never comes near it."""
    yaw = np.radians(grasp.approach_yaw(C, -75.0))
    cup = C[:2] - 0.18 * np.array([np.cos(yaw), np.sin(yaw)])
    fm = free_map(objects=[(cup, 0.04)])
    ranked = {r["around"]: r for r in free_space.rank(fm, C, free_space.sweep(-90, 90, 15))}
    for a in (-90.0, -75.0, -60.0):
        assert not ranked[a]["free"] and ranked[a]["blocked"] + ranked[a]["off"] > 0.05, ranked[a]
    for a in (-15.0, 0.0, 15.0, 45.0, 90.0):
        assert ranked[a]["free"] and ranked[a]["blocked"] == ranked[a]["off"] == 0.0, ranked[a]


def _beside_the_corridor(around, back, lateral):
    """The point `back` m behind the brim's edge along heading `around`, `lateral` m across it."""
    yaw = np.radians(grasp.approach_yaw(C, around))
    a = np.array([np.cos(yaw), np.sin(yaw)])
    return C[:2] - (grasp.RING_RADIUS_M + back) * a + lateral * np.array([-a[1], a[0]])


def test_an_obstacle_clipping_only_the_corridors_edge_blocks_it():
    """demo-twin: a cup whose footprint takes a few percent of the corridor's edge still meets the gripper's body;
    no share of the corridor may be blocked."""
    cup = _beside_the_corridor(0.0, 0.10, free_space.CORRIDOR_WIDTH_M / 2 + 0.025)
    fm = free_map(objects=[(cup, 0.03 - MARGIN)])  # its ring reaches 3 cm out
    r = {r["around"]: r for r in free_space.rank(fm, C, [0.0])}[0.0]
    assert 0 < r["blocked"] + r["off"] < 0.05, r  # a sliver of the corridor
    assert not r["free"]


def test_an_obstacle_behind_the_pre_grasp_blocks_the_heading():
    """The wrist reaches 22-26 cm behind the brim at the pre-grasp (demo-twin: into a microwave beside the
    counter): something 20 cm back along the approach blocks it."""
    box = _beside_the_corridor(0.0, 0.20, 0.0)
    fm = free_map(objects=[(box, 0.04 - MARGIN)])
    free = {r["around"]: r["free"] for r in free_space.rank(fm, C, free_space.sweep())}
    assert not free[0.0]
    assert free[90.0]


def test_past_the_tables_edge_is_never_free():
    """The table ends just past the container on the counter-clockwise side (beyond it: a wall, a fridge -- not
    seen as clear table): the angles whose corridor runs off the edge are blocked, though nothing stands there."""
    yaw90 = np.radians(grasp.approach_yaw(C, 90.0))
    a90 = np.array([np.cos(yaw90), np.sin(yaw90)])  # the table: from RING + 4 cm behind the container along a90 on
    back, ahead = grasp.RING_RADIUS_M + 0.04, 1.0  # ... to 1 m ahead
    fm = free_map(table=rect(C[:2] + a90 * (ahead - back) / 2, (ahead + back, 1.2), yaw90))
    free = {r["around"]: r["free"] for r in free_space.rank(fm, C, free_space.sweep())}
    assert not free[90.0]
    assert free[0.0]


class FakeTableClear:
    def __init__(self, msg):
        self.msg = msg

    def wait(self, timeout, after=None):
        return self.msg


class FakeCamera:
    def __init__(self, R, t):
        self.R, self.t = R, t

    def _raw_pose_in_base(self, stamp=None, frame=None):
        return self.R, self.t

    def intrinsics(self):
        return K


def test_free_angles_is_largest_first_and_logs_every_angle():
    R, t = scene_camera()
    logs = []
    free, ranked = free_space.free_angles(
        FakeTableClear(message(R, t)), FakeCamera(R, t), C, free_space.sweep(), logs.append
    )
    assert free == free_space.sweep() and len(ranked) == 7
    assert logs and logs[0].startswith("free space: +90°")


def test_no_table_clear_refuses():
    R, t = scene_camera()
    with pytest.raises(grasp.Abort, match="is odom3d up"):
        free_space.free_angles(FakeTableClear(None), FakeCamera(R, t), C, free_space.sweep(), lambda m: None)


def test_no_clear_table_refuses():
    R, t = scene_camera()
    nothing = message(R, t, table=(lambda xy: np.zeros(len(xy), bool), BIG[1]))
    with pytest.raises(grasp.Abort, match="no clear table"):
        free_space.free_angles(FakeTableClear(nothing), FakeCamera(R, t), C, free_space.sweep(), lambda m: None)


def test_no_free_angle_refuses_and_says_the_best():
    R, t = scene_camera()
    ring = lambda xy: np.linalg.norm(xy - C[:2], axis=1) < grasp.RING_RADIUS_M + 0.3  # noqa: E731
    walled = message(R, t, not_clear=ring)  # everything round the container not clear
    with pytest.raises(
        grasp.Abort, match=r"no clear approach on the table between \+0° and \+90° round the container \(best"
    ):
        free_space.free_angles(FakeTableClear(walled), FakeCamera(R, t), C, free_space.sweep(), lambda m: None)


@pytest.mark.parametrize(
    "raw",
    [
        "no /perception/table_clear -- is odom3d up? (the table's free space picks the approach)",
        "approach_free_space: no /perception/table_clear subscription",
        "/perception/table_clear shows no clear table round the container",
        "no clear approach on the table between +0° and +90° round the container (best +60°: 94% of its corridor)",
        "route check: driver tool pose disagrees with the robot description",
        "detected brim route refused at the view: local IK lost the view branch at 40%",
        "No clear grab route at 0.69 m from the arm mount. Details: -45° home to view: IK_FAIL",
    ],
)
def test_the_panel_words_these_refusals_without_topics_or_parameters(raw):
    from grab_container import ui_text

    what, todo = ui_text.reason(raw)
    for word in ("/perception", "table_clear", "approach_free_space", "odom3d", "IK_FAIL", "Details"):
        assert word not in what + (todo or ""), (raw, what, todo)
    assert todo


def near_edge_table(margin=0.02, half_width=0.8, container=C, yaw=None):
    """A table whose near edge (toward the arm) is `margin` in front of the container's brim: the approaches from
    the arm's side hang over it. Square to the arm's bearing, or turned to `yaw` (rad)."""
    c2 = np.asarray(container, float)[:2]
    yaw = np.arctan2(c2[1], c2[0]) if yaw is None else yaw
    x = np.array([np.cos(yaw), np.sin(yaw)])  # the table's depth, away from the arm
    near = (c2 @ x) - grasp.RING_RADIUS_M - margin
    depth = 1.0
    ctr = (near + depth / 2) * x + (c2 @ np.array([-x[1], x[0]])) * np.array([-x[1], x[0]])
    return rect(ctr, (depth, 2 * half_width), yaw)


def test_over_the_near_edge_from_the_arms_side_is_free():
    """The container at the table's near edge: the approaches from the arm's side reach in over the edge, from where
    the arm is. That space (before the near edge, within the table's breadth) is free."""
    fm = free_map(table=near_edge_table())
    ranked = {r["around"]: r for r in free_space.rank(fm, C, free_space.sweep())}
    assert ranked[0.0]["free"] and ranked[0.0]["near"] > 0.3, ranked[0.0]
    assert ranked[0.0]["off"] == 0.0


def test_past_the_tables_breadth_stays_blocked_beside_the_near_edge():
    """Off the table sideways (past its breadth: a wall, a fridge beside the counter) is never free, even next to
    the near edge."""
    r = C[:2] / np.linalg.norm(C[:2])
    s = np.array([-r[1], r[0]])
    fm = free_map(table=near_edge_table(half_width=grasp.RING_RADIUS_M + 0.03))
    pts = C[:2] - 0.3 * r + 0.4 * s  # before the near edge, but far past the breadth
    assert fm.classify(pts[None], C)[0] == "off"
    pts = C[:2] - 0.3 * r  # before the near edge, within the breadth
    assert fm.classify(pts[None], C)[0] == "near"


def test_the_blind_spot_round_the_container_is_reachable_but_unseen_table_is_not():
    """Unseen cells next to the container (the camera's blind spot behind it) are free; unseen table farther out,
    and cells seen as not clear, are not."""
    fm = free_map()
    fm.clear -= set(free_space._keys(free_space.corridor(C, 90.0)))  # as if the camera saw none of that corridor
    kinds = fm.classify(free_space.corridor(C, 90.0), C)
    d = np.linalg.norm(free_space.corridor(C, 90.0) - C[:2], axis=1)
    assert set(kinds[d < free_space.BLIND_SPOT_M - 0.01]) <= {"blind"}
    assert "off" in set(kinds[d > free_space.BLIND_SPOT_M + 0.03])
    box = C[:2] + np.array([0.0, 0.25])
    fm.blocked |= set(free_space._keys(box[None]))
    assert fm.classify(box[None], C)[0] == "blocked"


def test_the_containers_own_not_clear_ring_is_free_but_a_cup_beside_it_is_not():
    """odom3d marks the container's footprint not clear with a margin, and its depth noise spreads that a few cm
    past the brim (gen_1_5: cells 13.6 cm from the bowl's centre): that ring is the container's own, not in the
    way. A cup whose margin starts just past it is."""
    own = free_space.OWN_RED_M - 1.5 * free_space.CELL_M  # its outer cells reach out to OWN_RED_M
    ring = lambda xy: np.linalg.norm(xy - C[:2], axis=1) < own  # noqa: E731
    fm = free_map(not_clear=ring)
    ranked = {r["around"]: r for r in free_space.rank(fm, C, free_space.sweep(-90, 90, 15))}
    assert all(r["free"] and r["blocked"] == 0.0 for r in ranked.values()), ranked
    cup = _beside_the_corridor(-30.0, free_space.OWN_RED_M - grasp.RING_RADIUS_M + 0.06, 0.0)
    fm = free_map(objects=[(cup, 0.06 - MARGIN)])
    r = free_space.rank(fm, C, [-30.0])[0]
    assert not r["free"] and r["blocked"] > 0.0, r


def _on_table_axes(fm, k_side, past, along):
    """The point `past` m beyond the table box's side facing the arm along its axis k_side (negative: inside), `along`
    m from the box's centre along the other axis."""
    ctr, U, half = fm.boxes[0]
    a = np.zeros(2)
    arm = -ctr @ U.T
    a[k_side] = np.sign(arm[k_side]) * (half[k_side] + past)
    a[1 - k_side] = along
    return ctr + a @ U


def test_the_near_edge_band_is_free_away_from_the_tables_ends_only():
    """The grid's 2 cm cells straddle the near edge: an unseen point within EDGE_BAND_M inside the box's side that
    faces the arm counts as over the edge -- unless it is within EDGE_END_M of that side's end (demo-twin: the
    fridge bay's post stands right beside the counter's edge there)."""
    fm = free_map(table=near_edge_table())
    half = fm.boxes[0][2]

    def at(along):  # unseen, 1 cm inside the near edge
        p = _on_table_axes(fm, 0, -0.01, along)
        fm.clear.discard(free_space._keys(p[None])[0])
        return fm.classify(p[None], C)[0]

    assert at(0.25) == "near"  # beside the container (past its blind spot), far from either end
    assert at(half[1] - free_space.EDGE_END_M / 2) == "off"  # beside the table's end


def test_unseen_table_behind_a_box_flush_with_the_near_edge_is_not_over_it():
    """A wide box stands on the table flush with its near edge, beside the container: odom3d leaves its pixels out,
    so its footprint is unseen table. Past the edge band (EDGE_BAND_M from the side) it is inside the table's box:
    not over the edge (the nearest seen cell, the old near edge, lay behind it and called it near), and the headings
    through it are blocked. (A real box's own depth points mark its footprint not clear, at any band; only something
    flat and unseen within the band, at the edge, would read as over it.)"""
    fm0 = free_map(table=near_edge_table())
    ctr, U, _ = fm0.boxes[0]
    along = ((C[:2] - ctr) @ U.T)[1] - 0.20  # 20 cm aside
    box = _on_table_axes(fm0, 0, -0.07, along)  # 7 cm in from the edge, 7 cm round: from the edge to 14 cm in
    fm = free_map(table=near_edge_table(), objects=[(box, 0.07)])
    deep = [_on_table_axes(fm0, 0, -(free_space.EDGE_BAND_M + free_space.CELL_M + d), along) for d in (0.0, 0.02)]
    assert set(fm.classify(np.array(deep), C)) == {"off"}
    near_box = lambda a: np.linalg.norm(free_space.corridor(C, a) - box, axis=1).min() < 0.03  # noqa: E731
    through = [a for a in free_space.sweep(-90, 90, 15) if near_box(a)]
    assert through
    for r in free_space.rank(fm, C, through):
        assert not r["free"] and r["off"] > 0.0, r


@pytest.mark.parametrize("off_deg", [30.0, 50.0])
def test_an_edge_oblique_to_the_arms_bearing_is_measured_along_the_tables_own_axis(off_deg):
    """The table's near edge square to the arm frame's x, the container 30 or 50 deg off the edge's normal: the
    approaches from the arm's side still go over the edge, measured along the box's own axis. (Measured along the
    arm's bearing, -30 deg read 99% at 30 deg off, and 0 deg 98% at 50.)"""
    c = np.array([0.65 * np.cos(np.radians(-off_deg)), 0.65 * np.sin(np.radians(-off_deg)), TOP + 0.07])
    fm = free_map(table=near_edge_table(container=c, yaw=0.0), container=c)
    for r in free_space.rank(fm, c, [-30.0, -15.0, 0.0, 15.0, 30.0]):
        assert r["free"] and r["off"] == 0.0, r


def test_with_the_arm_off_a_corner_only_the_side_it_faces_most_is_near():
    """demo-twin's counter: the arm's base is past the table box's long side and, less, past its end, where the
    fridge bay stands. Past the long side is over the edge; past the end is not (the fridge bay's case)."""
    ctr, size = np.array([0.9, 0.95]), np.array([1.2, 1.6])  # the arm at (-0.9, -0.95): 0.3 past -x, 0.15 past -y
    fm = free_space.FreeMap(set(), set(), [("t", TOP)], [(ctr, np.eye(2), size / 2)])
    c = np.array([0.45, 0.25, TOP + 0.07])
    past_front = np.array([[0.25, 0.60], [0.20, 1.00]])  # past x = 0.3, within the side's length
    past_end = np.array([[0.70, 0.10], [0.90, 0.05]])  # past y = 0.15 (the end)
    assert set(fm.classify(past_front, c)) == {"near"}
    assert set(fm.classify(past_end, c)) == {"off"}


# ----------------------------------------------------------------------------- gen_1_5's counter, 18 placements
PLACEMENTS = Path(__file__).parent / "gen_1_5_counter_placements.json"


def placement_maps():
    """The recorded placements (gen_1_5_counter_placements.json, see its `source`): each one's FreeMap and container
    point."""
    doc = json.loads(PLACEMENTS.read_text())
    for p in doc["placements"]:
        boxes = [(np.array(b["centre"]), np.array(b["axes"]), np.array(b["half"])) for b in p["boxes"]]
        cells = lambda key, p=p: {tuple(int(v) for v in k.split(",")) for k in p[key].split()}  # noqa: E731
        fm = free_space.FreeMap(cells("clear"), cells("blocked"), p["tables"], boxes)
        yield p["name"], fm, np.array(p["container"])


def graspable(edge_band_m, lo=-45.0, hi=45.0):
    """The placements with a free heading in the sweep [lo, hi], at this EDGE_BAND_M."""
    old, free_space.EDGE_BAND_M = free_space.EDGE_BAND_M, edge_band_m
    try:
        return {
            name
            for name, fm, c in placement_maps()
            if any(r["free"] for r in free_space.rank(fm, c, free_space.sweep(lo, hi, 15)))
        }
    finally:
        free_space.EDGE_BAND_M = old


def test_the_counters_front_strip_does_not_refuse_a_container_near_the_edge():
    """gen_1_5, the microwave counter (2026-12-07): the container placed 18 ways a grab should reach, the arm at home.
    odom3d leaves the counter's last few cm before its front edge out of the top, so with a 2 cm band the corridors
    over that edge read as unseen table: 14 placements had a free heading over -45..+45. With the 6 cm default, 16:
    the two left are a lid lying flat in the corridors (18) and the container pushed back to 0.98 m (11)."""
    assert free_space.EDGE_BAND_M == 0.06
    at_6, at_2 = graspable(0.06), graspable(0.02)
    assert len(at_2) == 14 and len(at_6) == 16 and at_2 < at_6
    assert {n for n, _, _ in placement_maps()} - at_6 == {"11_innn", "18_bygvyhbj"}


def test_the_node_parameters_name_real_free_space_constants_within_their_ranges():
    """node.FREE_SPACE_PARAMS: each free_space_* parameter sets an existing free_space constant, and the constant's
    default is inside the range the node accepts."""
    tree = ast.parse((Path(free_space.__file__).parent / "node.py").read_text())
    node = next(
        n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "FREE_SPACE_PARAMS"
    )
    table = eval(compile(ast.Expression(node.value), "node.py", "eval"), {"grasp": grasp})
    assert set(table) == {
        "free_space_corridor_length_m",
        "free_space_corridor_width_m",
        "free_space_free_fraction",
        "free_space_blind_spot_m",
        "free_space_own_red_m",
        "free_space_edge_band_m",
        "free_space_edge_end_m",
    }
    for name, (const, lo, hi) in table.items():
        assert lo <= getattr(free_space, const) <= hi, name
