"""gpd: the container's cloud from the wrist camera, GPD's output parsed, the coplanar filter, the brim's edge between
a grasp's fingers, and grasp.locate_edge's fallback to the ring detector. The last test runs the real detect_grasps
on a recorded wrist depth frame of a bowl from gen_1_5 (2026-12-06, wrist_bowl_2026-12-06.npz) when GPD is installed
(GPD_DIR, default /opt/gpd). Recorded fixtures are kept out of this repo, as box_opening's are: point
GRAB_CONTAINER_TEST_DATA at a copy, or put it in test/data (git ignores it). Without it, that test skips."""

import os
import time
from pathlib import Path

import numpy as np
import pytest

from grab_container import gpd, grasp

DATA = Path(os.environ.get("GRAB_CONTAINER_TEST_DATA") or Path(__file__).resolve().parent / "data")

H = 0.72  # the brim's height in the synthetic scene
TABLE = 0.65
C = np.array([1.0, 0.1])
R_OUT, R_IN, LIP = 0.0843, 0.07, 0.005
FLOOR = 0.008  # the rendered bowl's inside, below the brim (render casts no wall)


def brim_cloud(step=0.003, c=C):
    """A tupperware: a flat brim annulus (R_IN..R_OUT, LIP thick) on a bowl wall, on a table round it."""
    pts = []
    for x in np.arange(-0.25, 0.25, step):
        for y in np.arange(-0.25, 0.25, step):
            r = np.hypot(x, y)
            if r <= R_OUT and r >= R_IN:
                pts += [(c[0] + x, c[1] + y, H), (c[0] + x, c[1] + y, H - LIP)]
            elif r < R_IN:
                pts.append((c[0] + x, c[1] + y, H - 0.06))  # the bowl's inside
            else:
                pts.append((c[0] + x, c[1] + y, TABLE))
    for a in np.radians(np.arange(0, 360, 2)):  # the wall under the brim
        for z in np.arange(TABLE + 0.005, H - LIP, step):
            pts.append((c[0] + R_IN * np.cos(a), c[1] + R_IN * np.sin(a), z))
    return np.array(pts)


def test_crop_keeps_the_container_above_the_table():
    P = brim_cloud()
    Cp, table = gpd.crop(P, [*C, 0.7])
    assert abs(table - TABLE) < 1e-6
    assert Cp[:, 2].min() > TABLE + gpd.ABOVE_TABLE_M
    assert np.linalg.norm(Cp[:, :2] - C, axis=1).max() <= gpd.CROP_R_M


def test_crop_refuses_an_empty_view():
    P = brim_cloud()
    with pytest.raises(gpd.GpdFailed):
        gpd.crop(P, [3.0, 3.0, 0.7])  # nothing there


def test_parse_reads_the_patched_detect_grasps_output():
    text = (
        "Number of grasp candidates within workspace and gripper width: 2462\n"
        "GRASP 0 score -413.9000 width 0.0100 pos 1.16600 0.10700 0.72700 approach 0.90000 0.38000 0.08000 "
        "binormal 0.08000 0.03000 -0.99000 axis 0.38000 -0.92000 0.00000\n"
        "other output\n"
    )
    grasps, n = gpd.parse(text)
    assert n == 2462 and len(grasps) == 1
    g = grasps[0]
    assert g["score"] == pytest.approx(-413.9) and g["width"] == pytest.approx(0.01)
    assert np.allclose(g["pos"], [1.166, 0.107, 0.727]) and np.allclose(g["b"], [0.08, 0.03, -0.99])


def hand(pos, approach, binormal, score=0.0, width=0.01):
    a, b = np.asarray(approach, float), np.asarray(binormal, float)
    return dict(score=score, width=width, pos=np.asarray(pos, float), a=a / np.linalg.norm(a), b=b / np.linalg.norm(b))


def test_coplanar_keeps_grasps_in_the_gripper_plane_nearest_first():
    anchor, heading = np.array([0.8, 0.1, 0.8]), np.array([1.0, 0.0])
    near = hand([0.91, 0.105, H], [1, 0, 0], [0, 0, 1], score=-500)
    far = hand([1.07, 0.1, H], [1, 0, 0], [0, 0, 1], score=900)  # the far side: GPD likes it, it is farther
    off = hand([0.92, 0.14, H], [1, 0, 0], [0, 0, 1], score=900)  # 4 cm off the plane
    turned = hand([0.92, 0.1, H], [0.7, 0.7, 0], [0, 0, 1], score=900)  # approach 45 deg out of the plane
    side = hand([0.92, 0.1, H], [1, 0, 0], [0, 1, 0], score=900)  # closes across the plane
    kept = gpd.coplanar([far, off, turned, side, near], anchor, heading)
    assert [g["pos"][0] for g in kept] == [0.91, 1.07]
    assert kept[0]["off_plane_m"] == pytest.approx(0.005)


def test_edge_point_is_the_brim_edge_in_the_plane():
    P = brim_cloud()
    anchor, heading = np.array([0.8, C[1], 0.8]), np.array([1.0, 0.0])
    g = hand([C[0] - R_OUT - 0.02, C[1], H - LIP / 2], [1, 0, 0], [0, 0, 1], width=0.012)
    e = gpd.edge_point(P, g, anchor, heading)
    assert e is not None
    assert abs(e[0] - (C[0] - R_OUT)) < 0.004 and abs(e[1] - C[1]) < 1e-9 and abs(e[2] - (H - LIP / 2)) < 0.004


def test_edge_point_none_without_points_between_the_fingers():
    P = brim_cloud()
    g = hand([0.3, C[1], H], [1, 0, 0], [0, 0, 1])  # 60 cm short of the container: the hand holds air
    assert gpd.edge_point(P, g, np.array([0.2, C[1], 0.8]), np.array([1.0, 0.0])) is None


class FakeCamera:
    """frame()/intrinsics()/pose_in_base() of a camera that sees one depth image (metres) from pose (R, t), or a
    list of them in turn."""

    def __init__(self, dm, K, R, t):
        self.dms = dm if isinstance(dm, list) else [dm]
        self.K, self.R, self.t, self.stamp, self.n = tuple(K), R, t, None, 0

    def frame(self, timeout, after=None):
        dm = self.dms[self.n % len(self.dms)]
        self.n += 1
        self.stamp = self.n
        return np.zeros((*dm.shape, 3), np.uint8), dm

    def intrinsics(self):
        return self.K

    def pose_in_base(self, stamp=None):
        return self.R, self.t


def looking_down(c=C, up=0.3):
    """A camera `up` above the brim's centre, looking straight down."""
    R = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # optical z down, image x along -y
    return R, np.array([c[0], c[1], H + up])


def render(R, t, K=(398.4, 398.3, 320.0, 200.0), w=640, h=400, c=C):
    """The synthetic brim's depth image (metres) from the camera (R, t), by ray casting onto its planes. No wall is
    cast, so the bowl's inside is shallow (FLOOR below the brim), joined to the brim as a real wall joins them."""
    fx, fy, cx, cy = K
    v, u = np.mgrid[0:h, 0:w]
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], -1) @ R.T
    dm = np.zeros((h, w), np.float32)
    for zp in (TABLE, H - FLOOR, H):  # far to near: nearer surfaces overwrite
        s = (zp - t[2]) / rays[..., 2]
        p = t + s[..., None] * rays
        r = np.linalg.norm(p[..., :2] - c, axis=-1)
        on = {TABLE: r > R_OUT, H - FLOOR: r < R_IN, H: (r >= R_IN) & (r <= R_OUT)}[zp] & (s > 0)
        z_opt = s  # rays have unit optical z
        dm[on] = z_opt[on]
    return dm


def test_detect_returns_the_edge_of_the_coplanar_grasp(monkeypatch):
    R, t = looking_down()
    cam = FakeCamera(render(R, t), (398.4, 398.3, 320.0, 200.0), R, t)
    anchor, yaw = np.array([0.8, C[1], 0.85]), 0.0

    def fake_gpd(P, cam_pos, heading, threads, samples, checkpoint):  # hands at the near edge, and one off the plane
        assert len(samples) and np.all(np.abs(samples[:, 1] - anchor[1]) < gpd.SAMPLE_BAND_M)  # round the plane only
        return [
            hand([C[0] - R_OUT - 0.02, C[1] + 0.03, H], [1, 0, 0], [0, 0, 1], score=900),
            hand([C[0] - R_OUT - 0.02, C[1] + 0.004, H - LIP / 2], [1, 0, 0.05], [0, 0, 1], score=-500),
        ], 1234

    monkeypatch.setattr(gpd, "run_gpd", fake_gpd)
    edge, ev = gpd.detect(cam, [*C, 0.7], anchor, yaw)
    assert abs(edge[0] - (C[0] - R_OUT)) < 0.006 and abs(edge[1] - C[1]) < 1e-9
    assert ev["candidates"] == 1234 and ev["coplanar"] == 1 and ev["score"] == -500


def test_detect_fails_without_a_coplanar_grasp(monkeypatch):
    R, t = looking_down()
    cam = FakeCamera(render(R, t), (398.4, 398.3, 320.0, 200.0), R, t)
    monkeypatch.setattr(gpd, "run_gpd", lambda *a: ([hand([0.9, 0.3, H], [1, 0, 0], [0, 0, 1])], 10))
    with pytest.raises(gpd.GpdFailed, match="no coplanar grasp"):
        gpd.detect(cam, [*C, 0.7], np.array([0.8, C[1], 0.85]), 0.0)


def test_locate_edge_uses_gpd_and_never_loads_the_ring_detector(monkeypatch):
    monkeypatch.setattr(
        gpd,
        "detect",
        lambda *a: (
            np.array([1.0, 0.0, 0.7]),
            {
                "coplanar": 3,
                "selected": 9,
                "candidates": 100,
                "points": 5000,
                "off_plane_m": 0.001,
                "width_m": 0.01,
                "time_s": 1.0,
            },
        ),
    )
    loads = []
    edge, source, ev, ring = grasp.locate_edge(
        None, None, 0.0, [1, 0, 0.7], [0.8, 0, 0.9], "gpd", lambda m: None, get_model=lambda: loads.append(1)
    )
    assert source == "gpd" and ring is None and ev["coplanar"] == 3 and not loads


def test_locate_edge_falls_back_to_the_ring_detector(monkeypatch):
    def no_grasp(*a):
        raise gpd.GpdFailed("no coplanar grasp (5 of 900 candidates selected, 0 coplanar)")

    ring = {"radius": 0.0843, "spread_m": 0.001, "fit_rms_m": 0.002, "conf": 0.9, "rejected": "none"}
    monkeypatch.setattr(gpd, "detect", no_grasp)
    monkeypatch.setattr(grasp, "detect_ring", lambda camera, model, yaw, cp: (np.array([1.0, 0.0, 0.7]), ring))
    loads = []
    edge, source, ev, r = grasp.locate_edge(
        None, None, 0.0, [1, 0, 0.7], [0.8, 0, 0.9], "gpd", lambda m: None, get_model=lambda: loads.append(1) or "yolo"
    )
    assert source == "ring" and r is ring and "no coplanar grasp" in ev["failed"] and loads == [1]


def test_locate_edge_names_both_failures(monkeypatch):
    def no_grasp(*a):
        raise gpd.GpdFailed("GPD took over 20 s")

    def no_ring(*a):
        raise grasp.Abort("ring not seen stably (2/5 good frames; rejected: no ring detected x3)")

    monkeypatch.setattr(gpd, "detect", no_grasp)
    monkeypatch.setattr(grasp, "detect_ring", no_ring)
    with pytest.raises(grasp.Abort, match=r"^ring not seen stably .*; gpd: GPD took over 20 s"):
        grasp.locate_edge(None, "yolo", 0.0, [1, 0, 0.7], [0.8, 0, 0.9], "gpd", lambda m: None)


def test_locate_edge_ring_only_skips_gpd(monkeypatch):
    monkeypatch.setattr(gpd, "detect", lambda *a: pytest.fail("gpd ran"))
    monkeypatch.setattr(
        grasp,
        "detect_ring",
        lambda *a: (np.zeros(3), {"radius": 0.0843, "spread_m": 0, "fit_rms_m": 0, "conf": 1, "rejected": "none"}),
    )
    _, source, ev, _ = grasp.locate_edge(None, "yolo", 0.0, [1, 0, 0.7], [0.8, 0, 0.9], "ring", lambda m: None)
    assert source == "ring" and ev is None


@pytest.mark.skipif(not os.access(gpd.BIN, os.X_OK), reason=f"GPD not installed ({gpd.BIN})")
def test_real_gpd_on_a_wrist_frame_finds_the_near_brim_in_the_gripper_plane():
    """gen_1_5 2026-12-06: a blue bowl with a flange and a glass insert, the wrist camera over it, the gripper
    heading at the flange. GPD's own best grasps take the insert from above; in the gripper's plane the nearest is
    a pinch of the flange's near edge, about 1 cm thick."""
    path = DATA / "wrist_bowl_2026-12-06.npz"
    if not path.exists():
        pytest.skip(f"recorded fixture {path.name} is not in {DATA} (set GRAB_CONTAINER_TEST_DATA)")
    d = np.load(path)
    cam = FakeCamera(d["depth_mm"].astype(np.float32) / 1000.0, d["K"], d["R"], d["t"])
    edge, ev = gpd.detect(cam, d["container"], d["anchor"], float(d["yaw_deg"]))
    heading = np.array([np.cos(np.radians(d["yaw_deg"])), np.sin(np.radians(d["yaw_deg"]))])
    ahead = float((edge[:2] - d["anchor"][:2]) @ heading)
    assert 0.08 < ahead < 0.16  # the flange's near edge, ~11 cm ahead of the gripper (the insert is farther)
    assert 0.70 < edge[2] < 0.75  # at the flange's height (0.73), below the insert's rim (0.76)
    assert ev["width_m"] < 0.05 and abs(ev["off_plane_m"]) < gpd.PLANE_TOL_M


def sleeper(tmp_path, seconds=30):
    """A stand-in detect_grasps that only sleeps (its pid in a file)."""
    exe = tmp_path / "detect_grasps"
    exe.write_text(f"#!/bin/sh\necho $$ > {tmp_path}/pid\nsleep {seconds}\n")
    exe.chmod(0o755)
    return str(exe)


def test_a_cancel_while_gpd_runs_kills_it(tmp_path, monkeypatch):
    class Cancelled(Exception):
        pass

    monkeypatch.setattr(gpd, "BIN", sleeper(tmp_path))
    calls = []

    def checkpoint():
        calls.append(1)
        if len(calls) > 3:
            raise Cancelled()

    t0 = time.monotonic()
    with pytest.raises(Cancelled):
        gpd.run_gpd(brim_cloud(step=0.02), [0, 0, 1.0], [1.0, 0.0], 1, None, checkpoint)
    assert time.monotonic() - t0 < 2.0  # a few polls, not GPD's 30 s
    pid = int((tmp_path / "pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)  # killed and reaped


def test_gpd_past_its_timeout_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(gpd, "BIN", sleeper(tmp_path))
    monkeypatch.setattr(gpd, "TIMEOUT_S", 0.3)
    with pytest.raises(gpd.GpdFailed, match="took over"):
        gpd.run_gpd(brim_cloud(step=0.02), [0, 0, 1.0], [1.0, 0.0], 1)


def test_locate_edge_falls_back_when_gpd_cannot_run(monkeypatch):
    """GPD failing to start (OSError) or a degenerate cloud (ValueError) falls back too, and says why."""
    ring = {"radius": 0.0843, "spread_m": 0.001, "fit_rms_m": 0.002, "conf": 0.9, "rejected": "none"}
    monkeypatch.setattr(grasp, "detect_ring", lambda camera, model, yaw, cp: (np.zeros(3), ring))
    for err in (OSError("exec format error"), ValueError("zero-size array")):

        def broken(*a, err=err):
            raise err

        monkeypatch.setattr(gpd, "detect", broken)
        _, source, ev, _ = grasp.locate_edge(None, "yolo", 0.0, [1, 0, 0.7], [0.8, 0, 0.9], "gpd", lambda m: None)
        assert source == "ring" and type(err).__name__ in ev["failed"]


def test_a_cancel_during_gpd_is_not_taken_for_a_failure(monkeypatch):
    """The action's Cancelled raised by checkpoint() while GPD runs propagates: no fallback, no grasp."""

    class Cancelled(Exception):  # the engine's (capability_engine.engine.Cancelled) is an Exception too
        pass

    def cancelled(*a):
        raise Cancelled()

    monkeypatch.setattr(gpd, "detect", cancelled)
    monkeypatch.setattr(grasp, "detect_ring", lambda *a: pytest.fail("fell back after a cancel"))
    with pytest.raises(Cancelled):
        grasp.locate_edge(None, "yolo", 0.0, [1, 0, 0.7], [0.8, 0, 0.9], "gpd", lambda m: None)


def test_frames_whose_edges_disagree_give_no_grasp(monkeypatch):
    """The chosen grasp's edge is found in each frame; one frame reading the brim 2 cm off (this camera's depth on
    the brim wanders) and the frames disagree past AGREE_M: no grasp, the reason says how far apart."""
    R, t = looking_down()
    K = (398.4, 398.3, 320.0, 200.0)
    dms = [render(R, t), render(R, t), render(R, t, c=C + [0.02, 0.0])]
    monkeypatch.setattr(
        gpd, "run_gpd", lambda *a: ([hand([C[0] - R_OUT - 0.02, C[1], H - LIP / 2], [1, 0, 0], [0, 0, 1])], 50)
    )
    with pytest.raises(gpd.GpdFailed, match="mm apart"):
        gpd.detect(FakeCamera(dms, K, R, t), [*C, 0.7], np.array([0.8, C[1], 0.85]), 0.0)
    # all three alike: the grasp holds
    edge, ev = gpd.detect(FakeCamera([dms[0]] * 3, K, R, t), [*C, 0.7], np.array([0.8, C[1], 0.85]), 0.0)
    assert ev["spread_m"] <= gpd.AGREE_M


def test_a_stalled_wrist_camera_is_checkpointed(monkeypatch):
    """No new wrist frames: the wait runs the checkpoint every FRAME_WAIT_S, so a Stop ends it then."""

    class Cancelled(Exception):
        pass

    class Stalled(FakeCamera):
        def frame(self, timeout, after=None):
            time.sleep(timeout)
            return None

    R, t = looking_down()
    calls = []

    def checkpoint():
        calls.append(1)
        if len(calls) == 2:
            raise Cancelled()

    t0 = time.monotonic()
    with pytest.raises(Cancelled):
        gpd.detect(
            Stalled(render(R, t), (398.4, 398.3, 320.0, 200.0), R, t),
            [*C, 0.7],
            [0.8, C[1], 0.85],
            0.0,
            checkpoint=checkpoint,
        )
    assert time.monotonic() - t0 < gpd.FRAME_WAIT_S + 0.3
