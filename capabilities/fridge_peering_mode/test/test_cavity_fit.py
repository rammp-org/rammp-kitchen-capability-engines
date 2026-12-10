"""The cavity fit on a fridge drawn by casting the wrist camera's rays at a box (no ROS)."""

import json

import numpy as np
import pytest
from fridge_peering_mode import cavity_fit as cf
from fridge_peering_mode import cavity_shadow as cs

K = np.array([[398.4, 0.0, 338.0], [0.0, 398.4, 203.2], [0.0, 0.0, 1.0]])
SIZE = (400, 640)
DEPTH = 0.33  # the box's, front to back


def camera(x, y, pan_deg=0.0, z=0.45):
    """T_S_cam of a level camera at (x, y, z) looking along +x turned by pan (optical: z ahead,
    x right, y down)."""
    a = np.radians(pan_deg)
    T = np.eye(4)
    T[:3, 0] = (np.sin(a), -np.cos(a), 0.0)
    T[:3, 1] = (0.0, 0.0, -1.0)
    T[:3, 2] = (np.cos(a), np.sin(a), 0.0)
    T[:3, 3] = (x, y, z)
    return T


def fridge(back=(1.25, -0.02), yaw_deg=0.0, width=0.38):
    """The walls as segments from above: the back, the two sides, the cabinet's face each side."""
    a = np.radians(yaw_deg)
    n, left = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    b, h = np.asarray(back, dtype=float), width / 2.0
    segs = [(b - h * left, b + h * left)]
    for sg in (1.0, -1.0):
        corner = b + sg * h * left
        mouth = corner - DEPTH * n
        segs += [(corner, mouth), (mouth, mouth + sg * 0.3 * left)]
    return segs


def render(segs, T, noise=0.0, rng=None, heights=(0.0, 0.9)):
    """The depth image (m; 0 where a ray meets nothing) of upright walls over `segs`."""
    h, w = SIZE
    v, u = np.mgrid[0:h, 0:w]
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))], axis=-1)
    d = d_cam @ T[:3, :3].T
    c = T[:3, 3]
    best = np.full((h, w), np.inf)
    for a, b in segs:
        e = b - a
        den = d[..., 0] * e[1] - d[..., 1] * e[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((a[0] - c[0]) * e[1] - (a[1] - c[1]) * e[0]) / den
            s = ((a[0] - c[0]) * d[..., 1] - (a[1] - c[1]) * d[..., 0]) / den
        z = c[2] + t * d[..., 2]
        hit = (t > 0) & (s >= 0) & (s <= 1) & (z > heights[0]) & (z < heights[1])
        best = np.where(hit & (t < best), t, best)
    depth = np.where(np.isfinite(best), best, 0.0)
    if noise:
        depth = depth + (rng or np.random.default_rng(0)).normal(size=depth.shape) * noise * (
            depth / 0.5
        ) ** 2 * (depth > 0)
    return depth


APPROACH = [(0.10, 0.05, 0), (0.35, 0.0, 0), (0.55, -0.04, 0), (0.68, 0.06, 6), (0.72, -0.08, -6)]
APPROACH += [(0.74, 0.0, 14), (0.74, 0.0, -14), (0.80, 0.03, 0)]


def track(segs, views=APPROACH, seed=None, noise=0.001):
    rng = np.random.default_rng(1)
    tr, cav = cf.CavityTracker(), None
    for x, y, pan in views:
        T = camera(x, y, pan)
        cav = tr.add(render(segs, T, noise, rng), K, T, seed)
    return tr, cav


def test_an_approach_recovers_the_box():
    _, cav = track(fridge(back=(1.25, -0.02), yaw_deg=3.0, width=0.38))
    assert cav.pinned and cav.walls == "both walls"
    assert abs(cav.yaw_deg - 3.0) < 0.5
    assert np.linalg.norm(np.array(cav.back) - (1.25, -0.02)) < 0.004
    assert abs(cav.width - 0.38) < 0.004


@pytest.mark.parametrize("width", [0.33, 0.42])
def test_the_width_is_measured_not_assumed(width):
    _, cav = track(fridge(width=width))
    assert cav.pinned
    assert abs(cav.width - width) < 0.004


def test_the_view_from_home_claims_the_back_wall_and_no_side_wall():
    segs = fridge(back=(1.25, -0.02), width=0.38)
    T = camera(0.10, 0.05)
    cav = cf.CavityTracker().add(render(segs, T, 0.001), K, T)
    # the side walls are in view, but at under SIDE_MIN_INCIDENCE_DEG: not measured
    assert cav.walls == "none" and not cav.pinned
    assert cav.sd_lateral > 0.02 and cav.sd_yaw_deg > 1.0
    assert abs(cav.back[0] - 1.25) < 0.005


def test_frames_of_the_same_view_add_nothing():
    segs = fridge()
    T = camera(0.10, 0.05)
    depth = render(segs, T, 0.001)
    tr = cf.CavityTracker()
    first = tr.add(depth, K, T)
    for _ in range(12):
        last = tr.add(depth, K, T)
    assert last.frames == 1 and last.sd_depth == first.sd_depth


def test_a_seeded_start_finds_the_box_from_a_front_that_is_off():
    segs = fridge(back=(1.25, -0.02), yaw_deg=2.0)
    front = {"origin": [0.82, 0.05, 0.4], "normal": [np.cos(-0.05), np.sin(-0.05), 0.0]}
    seed = cf.seed_from_front(front, 0.33)  # 10 cm short, 7 cm to the left, 5 deg off
    _, cav = track(segs, seed=seed)
    assert cav.pinned
    assert np.linalg.norm(np.array(cav.back) - (1.25, -0.02)) < 0.004
    vs = cf.versus_front(cav, front, 0.33, 0.3677)
    assert vs["depth"] == pytest.approx(0.10, abs=0.01)
    assert vs["lateral"] == pytest.approx(-0.0485, abs=0.006)
    assert vs["yaw_deg"] == pytest.approx(2.0 + np.degrees(0.05), abs=0.6)
    assert vs["width"] == pytest.approx(0.38 - 0.3677, abs=0.004)


def test_a_wall_the_rays_pass_through_is_not_there():
    segs = fridge(back=(1.25, 0.0))
    T = camera(0.7, 0.0)
    pts, cams = cf.rays(render(segs, T), K, T)
    S, comps = cf.score(pts, cams, 0.0, [1.25, 1.15], [0.0], 0.38, parts=True)
    assert S[0, 0] > 0 > S[1, 0]
    assert comps[0][3][0] == 0 and comps[1][3][0] > 100  # crossings


def test_the_gripper_and_the_bottom_rows_are_left_out():
    T = camera(0.7, 0.0)
    depth = render(fridge(), T)
    depth[:40, :] = 0.15  # a finger near the lens
    depth[380:, :] = 0.5  # the fingers at the bottom of the image
    pts, _ = cf.rays(depth, K, T, step=4)
    assert np.all(np.hypot(pts[:, 0] - 0.7, pts[:, 1]) > cf.GRIPPER_Z_M)
    assert not np.any(np.isclose(pts[:, 0], 1.2, atol=0.001))


def test_a_fridge_that_is_no_longer_there_restarts_the_fit():
    tr, cav = track(fridge(back=(1.25, -0.02)))
    assert cav.pinned
    moved = fridge(back=(1.40, 0.14))  # the chair backed away and to one side
    T = camera(0.80, 0.03)
    depth = render(moved, T, 0.001)
    for _ in range(cf.RECHECK_EVERY * cf.CONTRADICTED_FRAMES + 2):  # the arm has not moved
        cav = tr.add(depth, K, T)
    assert tr.restarts == 1
    assert abs(cav.back[0] - 1.40) < 0.006


def test_a_fridge_that_came_nearer_is_flagged_hidden_not_refitted():
    tr, cav = track(fridge(back=(1.25, -0.02)))
    assert cav.pinned and not cav.hidden
    T = camera(0.80, 0.03)
    depth = render(fridge(back=(1.12, -0.02)), T, 0.001)  # the chair drove 13 cm in
    for _ in range(cf.RECHECK_EVERY + 1):
        cav = tr.add(depth, K, T)
    assert cav.hidden and not cav.pinned and tr.restarts == 0
    assert abs(cav.back[0] - 1.25) < 0.004  # the box it had: said to be out of date, not moved


def test_no_back_wall_in_view_is_no_box():
    T = camera(0.1, 0.0, pan_deg=120.0)  # looking away
    assert cf.CavityTracker().add(render(fridge(), T), K, T) is None


def test_looks_in():
    seed = (1.25, 0.0, 0.0)
    assert cf.looks_in(camera(0.3, 0.0), seed)
    assert cf.looks_in(camera(0.7, 0.1, pan_deg=-15), seed)
    assert not cf.looks_in(camera(0.3, 0.0, pan_deg=90), seed)
    assert not cf.looks_in(camera(1.2, 0.0), seed)  # at the wall: nothing of it left to see


# -- the shadow


class Log:
    def __init__(self):
        self.lines = []

    def info(self, text):
        self.lines.append(text)


def shadow(tmp_path, views, front, log):
    segs, rng, it = fridge(back=(1.25, -0.02)), np.random.default_rng(2), iter(enumerate(views))

    def grab():
        got = next(it, None)
        if got is None:
            return None
        i, (x, y, pan) = got
        T = camera(x, y, pan)
        return render(segs, T, 0.001, rng), K, T, 1000 + i

    return cs.CavityShadow(
        grab, front, inner_depth=0.3283, inner_width=0.3677, out_dir=tmp_path, log=log, session="s"
    )


def test_the_shadow_records_and_reports_and_changes_nothing(tmp_path):
    front = {"origin": [0.90, 0.0, 0.4], "normal": [1.0, 0.0, 0.0], "width": 0.4477}
    before = json.dumps(front)
    log = Log()
    sh = shadow(tmp_path, APPROACH, front, log)
    recs = [sh.step() for _ in range(len(APPROACH) + 2)]
    assert recs[-1] is None and recs[-2] is None  # no new frame
    last = [r for r in recs if r][-1]
    assert last["cavity"]["pinned"]
    assert last["vs_front"]["depth"] == pytest.approx(1.25 - 0.90 - 0.3283, abs=0.005)
    assert json.dumps(front) == before
    lines = (tmp_path / "s" / "track.jsonl").read_text().splitlines()
    head = json.loads(lines[0])
    assert head["front"]["origin"] == [0.90, 0.0, 0.4] and head["inner_width"] == 0.3677
    assert len(lines) == 1 + len(APPROACH)
    saved = np.load(tmp_path / "s" / "frame_000.npz")
    assert saved["depth_mm"].dtype == np.uint16 and saved["T"].shape == (4, 4)
    assert "back wall (1.2" in log.lines[0] and "the front's model is off by" in log.lines[0]
    assert "cold starts" in sh.summary() and "frames" in sh.summary()


def test_the_shadow_waits_for_a_view_into_the_fridge(tmp_path):
    front = {"origin": [0.90, 0.0, 0.4], "normal": [1.0, 0.0, 0.0]}
    sh = shadow(tmp_path, [(0.1, 0.0, 100), (0.1, 0.0, 0)], front, Log())
    assert sh.step() is None and not sh.cold_ms  # looking away: nothing spent
    assert sh.step()["cavity"] is not None


def test_the_shadow_starts_again_when_the_front_in_use_moves(tmp_path):
    held = {"front": {"origin": [0.90, 0.0, 0.4], "normal": [1.0, 0.0, 0.0]}}
    sh = shadow(tmp_path, APPROACH, lambda: held["front"], Log())
    for _ in range(4):
        sh.step()
    # an approach shifts the front it holds with the chair (a new dict)
    held["front"] = {"origin": [0.96, 0.0, 0.4], "normal": [1.0, 0.0, 0.0]}
    rec = sh.step()
    assert rec["cold"] and rec["restarts"] == 1


def test_a_cold_start_that_finds_nothing_is_not_tried_again_at_once(tmp_path):
    front = {"origin": [0.90, 0.0, 0.4], "normal": [1.0, 0.0, 0.0]}
    blank = (np.zeros(SIZE), K, camera(0.1, 0.0))
    frames = iter(range(5))
    sh = cs.CavityShadow(
        lambda: (*blank, next(frames)), front, inner_depth=0.33, inner_width=0.37, log=Log()
    )
    assert sh.step()["cavity"] is None
    assert sh.step() is None and len(sh.cold_ms) == 1


def test_an_error_in_the_shadow_stays_in_the_shadow():
    log = Log()

    def grab():
        raise RuntimeError("no TF")

    sh = cs.CavityShadow(grab, None, inner_depth=0.33, inner_width=0.37, hz=500.0, log=log)
    sh.start()
    sh._thread.join(timeout=5.0)
    assert not sh._thread.is_alive()  # stopped itself after MAX_ERRORS
    said = [line for line in log.lines if "no TF" in line]
    assert len(said) == 1 and "the run is not affected" in said[0]
    sh.stop()
