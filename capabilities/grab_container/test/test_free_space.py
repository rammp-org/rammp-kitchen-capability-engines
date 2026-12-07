"""free_space: odom3d's table_clear masks cast onto the table's top, the approach corridor, and which angles round
the container are free -- only clear table counts: past the table's edge (a wall, a fridge) is blocked."""

from types import SimpleNamespace

import numpy as np
import pytest

from grab_container import free_space, grasp

W, H = 640, 400
K = (283.8, 283.7, 316.8, 196.5)  # the scene camera's
TOP = 0.70  # the table's top (arm frame z)
C = np.array([0.70, -0.20, TOP + 0.07])  # the container: its coarse point (the brim's height)


def scene_camera():
    """The scene camera (R, t) in the arm's frame: beside the arm, 0.45 m above the top, looking at the container."""
    t = np.array([0.10, -0.10, TOP + 0.45])
    z = np.r_[C[:2], TOP] - t
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z]), t


def message(R, t, on_table, obstacle=lambda xy: np.zeros(len(xy), bool)):
    """A table_clear message: per pixel, its ray cast onto the top; on the table (`on_table(xy)`) it is "table
    clear", or "table" (not clear) where `obstacle(xy)` or within the container's disk (odom3d marks the
    container's footprint not clear)."""
    fx, fy, cx, cy = K
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], -1) @ R.T
    s = (TOP - t[2]) / rays[..., 2]
    xy = (t[:2] + s[..., None] * rays[..., :2]).reshape(-1, 2)
    ok = (s.ravel() > 0) & on_table(xy)
    near = np.linalg.norm(xy - C[:2], axis=1) < grasp.RING_RADIUS_M + 0.02
    blocked = ok & (obstacle(xy) | near)
    labels = np.zeros(H * W, np.uint16)
    labels[ok & ~blocked], labels[blocked] = 2, 1
    # the table's box in the camera frame: its top at TOP (centre half its 0.04 m thickness below)
    centre = R.T @ (np.array([0.9, 0.0, TOP - 0.02]) - t)
    pose = SimpleNamespace(position=SimpleNamespace(x=centre[0], y=centre[1], z=centre[2]))
    size = SimpleNamespace(x=1.2, y=1.6, z=0.04)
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


def big_table(xy):
    return (xy[:, 0] > 0.30) & (xy[:, 0] < 1.50) & (np.abs(xy[:, 1]) < 0.80)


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
    R, t = scene_camera()
    fm = free_space.free_map(message(R, t, big_table), K, R, t)
    assert fm.tables and fm.tables[0][1] == pytest.approx(TOP)
    ranked = free_space.rank(fm, C, free_space.sweep())
    assert all(r["free"] for r in ranked), ranked


def test_an_object_on_the_counter_clockwise_side_blocks_those_angles():
    """A box on the table beside the container, where the large angles' corridors run: those are blocked, the
    small ones stay free."""
    R, t = scene_camera()
    yaw90 = np.radians(grasp.approach_yaw(C, 90.0))
    behind90 = C[:2] - (grasp.RING_RADIUS_M + 0.08) * np.array([np.cos(yaw90), np.sin(yaw90)])
    box = lambda xy: np.linalg.norm(xy - behind90, axis=1) < 0.07  # noqa: E731
    fm = free_space.free_map(message(R, t, big_table, box), K, R, t)
    free = {r["around"]: r["free"] for r in free_space.rank(fm, C, free_space.sweep())}
    assert not free[90.0] and not free[75.0]
    assert free[0.0] and free[15.0]


def test_a_cup_beside_the_container_on_the_arms_side_blocks_only_the_headings_past_it():
    """gen_1_5's counter: a cup (4 cm radius, odom3d's 2 cm margin) 18 cm from the container's centre, round the brim
    at -75 deg (the arm's side). Over -90..+90, the headings whose corridor passes it are blocked; the far side and
    0 deg stay free, and the default sweep (0..+90) never comes near it."""
    R, t = scene_camera()
    yaw = np.radians(grasp.approach_yaw(C, -75.0))
    cup = C[:2] - 0.18 * np.array([np.cos(yaw), np.sin(yaw)])
    near_cup = lambda xy: np.linalg.norm(xy - cup, axis=1) < 0.04 + 0.02  # noqa: E731
    fm = free_space.free_map(message(R, t, big_table, near_cup), K, R, t)
    ranked = {r["around"]: r for r in free_space.rank(fm, C, free_space.sweep(-90, 90, 15))}
    for a in (-90.0, -75.0, -60.0):
        assert not ranked[a]["free"] and ranked[a]["blocked"] > 0.05, ranked[a]
    for a in (-15.0, 0.0, 15.0, 45.0, 90.0):
        assert ranked[a]["free"] and ranked[a]["blocked"] == 0.0, ranked[a]


def _beside_the_corridor(around, back, lateral, radius):
    """An obstacle's footprint test `back` m behind the brim's edge along heading `around`, `lateral` m across it."""
    yaw = np.radians(grasp.approach_yaw(C, around))
    a = np.array([np.cos(yaw), np.sin(yaw)])
    p = C[:2] - (grasp.RING_RADIUS_M + back) * a + lateral * np.array([-a[1], a[0]])
    return lambda xy: np.linalg.norm(xy - p, axis=1) < radius


def test_an_obstacle_clipping_only_the_corridors_edge_blocks_it():
    """demo-twin: a cup whose footprint takes a few percent of the corridor's edge still meets the gripper's body;
    no share of the corridor may be blocked."""
    R, t = scene_camera()
    cup = _beside_the_corridor(0.0, 0.10, free_space.CORRIDOR_WIDTH_M / 2 + 0.025, 0.03)
    fm = free_space.free_map(message(R, t, big_table, cup), K, R, t)
    r = {r["around"]: r for r in free_space.rank(fm, C, [0.0])}[0.0]
    assert 0 < r["blocked"] < 0.05, r  # a sliver of the corridor
    assert not r["free"]


def test_an_obstacle_behind_the_pre_grasp_blocks_the_heading():
    """The wrist reaches 22-26 cm behind the brim at the pre-grasp (demo-twin: into a microwave beside the
    counter): something 20 cm back along the approach blocks it."""
    R, t = scene_camera()
    box = _beside_the_corridor(0.0, 0.20, 0.0, 0.04)
    fm = free_space.free_map(message(R, t, big_table, box), K, R, t)
    free = {r["around"]: r["free"] for r in free_space.rank(fm, C, free_space.sweep())}
    assert not free[0.0]
    assert free[90.0]


def test_past_the_tables_edge_is_never_free():
    """The table ends just past the container on the counter-clockwise side (beyond it: a wall, a fridge -- not
    seen as clear table): the angles whose corridor runs off the edge are blocked, though nothing stands there."""
    R, t = scene_camera()
    yaw90 = np.radians(grasp.approach_yaw(C, 90.0))
    a90 = np.array([np.cos(yaw90), np.sin(yaw90)])
    edge = lambda xy: big_table(xy) & (((xy - C[:2]) @ -a90) < grasp.RING_RADIUS_M + 0.04)  # noqa: E731
    fm = free_space.free_map(message(R, t, edge), K, R, t)
    free = {r["around"]: r["free"] for r in free_space.rank(fm, C, free_space.sweep())}
    assert not free[90.0]
    assert free[0.0]


class FakeTableClear:
    def __init__(self, msg):
        self.msg = msg

    def wait(self, timeout):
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
        FakeTableClear(message(R, t, big_table)), FakeCamera(R, t), C, free_space.sweep(), logs.append
    )
    assert free == free_space.sweep() and len(ranked) == 7
    assert logs and logs[0].startswith("free space: +90°")


def test_no_table_clear_refuses():
    R, t = scene_camera()
    with pytest.raises(grasp.Abort, match="is odom3d up"):
        free_space.free_angles(FakeTableClear(None), FakeCamera(R, t), C, free_space.sweep(), lambda m: None)


def test_no_clear_table_refuses():
    R, t = scene_camera()
    nothing = message(R, t, lambda xy: np.zeros(len(xy), bool))
    with pytest.raises(grasp.Abort, match="no clear table"):
        free_space.free_angles(FakeTableClear(nothing), FakeCamera(R, t), C, free_space.sweep(), lambda m: None)


def test_no_free_angle_refuses_and_says_the_best():
    R, t = scene_camera()
    ring = lambda xy: np.linalg.norm(xy - C[:2], axis=1) < grasp.RING_RADIUS_M + 0.3  # noqa: E731
    walled = message(R, t, big_table, ring)  # everything round the container not clear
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


def near_edge_table(margin=0.02):
    """A table whose near edge (toward the arm) is just in front of the container: the approaches from the arm's
    side hang over it."""
    r = C[:2] / np.linalg.norm(C[:2])
    return lambda xy: big_table(xy) & ((xy @ r) > (C[:2] @ r) - grasp.RING_RADIUS_M - margin)


def test_over_the_near_edge_from_the_arms_side_is_free():
    """The container at the table's near edge: the approaches from the arm's side reach in over the edge, from where
    the arm is. That space (before the near edge, within the table's breadth) is free."""
    R, t = scene_camera()
    fm = free_space.free_map(message(R, t, near_edge_table()), K, R, t)
    ranked = {r["around"]: r for r in free_space.rank(fm, C, free_space.sweep())}
    assert ranked[0.0]["free"] and ranked[0.0]["near"] > 0.3, ranked[0.0]
    assert ranked[0.0]["off"] == 0.0


def test_past_the_tables_breadth_stays_blocked_beside_the_near_edge():
    """Off the table sideways (past its breadth: a wall, a fridge beside the counter) is never free, even next to
    the near edge."""
    R, t = scene_camera()
    r = C[:2] / np.linalg.norm(C[:2])
    s = np.array([-r[1], r[0]])
    narrow = lambda xy: near_edge_table()(xy) & (np.abs((xy - C[:2]) @ s) < grasp.RING_RADIUS_M + 0.03)  # noqa: E731
    fm = free_space.free_map(message(R, t, narrow), K, R, t)
    pts = C[:2] - 0.3 * r + 0.4 * s  # before the near edge, but far past the breadth
    assert fm.classify(pts[None], C)[0] == "off"
    pts = C[:2] - 0.3 * r  # before the near edge, within the breadth
    assert fm.classify(pts[None], C)[0] == "near"


def test_the_blind_spot_round_the_container_is_reachable_but_unseen_table_is_not():
    """Unseen cells next to the container (the camera's blind spot behind it) are free; unseen table farther out,
    and cells seen as not clear, are not."""
    R, t = scene_camera()
    fm = free_space.free_map(message(R, t, big_table), K, R, t)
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
    R, t = scene_camera()
    own = free_space.OWN_RED_M - 1.5 * free_space.CELL_M  # its outer cells reach out to OWN_RED_M
    ring = lambda xy: np.linalg.norm(xy - C[:2], axis=1) < own  # noqa: E731
    fm = free_space.free_map(message(R, t, big_table, ring), K, R, t)
    ranked = {r["around"]: r for r in free_space.rank(fm, C, free_space.sweep(-90, 90, 15))}
    assert all(r["free"] and r["blocked"] == 0.0 for r in ranked.values()), ranked
    cup = _beside_the_corridor(-30.0, free_space.OWN_RED_M - grasp.RING_RADIUS_M + 0.06, 0.0, 0.06)
    fm = free_space.free_map(message(R, t, big_table, cup), K, R, t)
    r = free_space.rank(fm, C, [-30.0])[0]
    assert not r["free"] and r["blocked"] > 0.0, r


def test_the_near_edge_band_is_free_away_from_the_tables_ends_only():
    """The grid's 2 cm cells straddle the near edge: a point within EDGE_BAND_M of it, on the table side but unseen,
    counts as over the edge -- unless it is within EDGE_END_M of the table's end across (demo-twin: the fridge
    bay's post stands right beside the counter's edge there)."""
    R, t = scene_camera()
    fm = free_space.free_map(message(R, t, near_edge_table()), K, R, t)
    r = C[:2] / np.linalg.norm(C[:2])
    s = np.array([-r[1], r[0]])
    seen_r, seen_s = fm.seen_xy @ r, fm.seen_xy @ s
    hi = np.percentile(seen_s, 99)

    def at(across):  # unseen, 1 cm onto the table side of its near edge there
        band = np.abs(seen_s - across) < free_space.NEAR_EDGE_BAND_M
        p = (seen_r[band].min() + 0.01) * r + across * s
        fm.clear.discard(free_space._keys(p[None])[0])
        return fm.classify(p[None], C)[0]

    assert at(C[:2] @ s + 0.25) == "near"  # beside the container (past its blind spot), far from either end
    assert at(hi - free_space.EDGE_END_M / 2) == "off"  # beside the table's end
