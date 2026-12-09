"""The grab's progress on the feed, offline (grab_progress.py; reviewer round 3 (b)): drawn through
the real feed (shelf_io.ShelfFeed.frame) and the real RosIo hooks on a stored scan, the camera's
approach simulated: each frame is the scan photo zoomed about the item as a camera that much
nearer along its axis would see it (no depth: a planar stand-in), with that camera's pose given to
the feed, so the reticle is projected exactly as on the arm. GIFs, PNGs and the draw times.

    uv run --no-project --with numpy --with scipy --with opencv-python-headless --with pillow \
        python3 capabilities/fridge_peering_mode/tools/progress_preview.py <out dir> [scan stem]

    grab.gif     Grab pressed on the drinking cup: Reach (the move out's 4 s counted down, the
                 reticle growing as the camera closes in), Grasp, Carry (back off, "Going home…",
                 the carry's move); grab_reach.png and grab_grasp.png from it
    drive.gif    the drive-in: "Forward 18 cm" ... "Hold!" in green, "Resuming…" once the chair
                 has stopped in the band, until the move out is sent; drive.png its "Hold!"
    backoff.gif  the back-off: "Back 30 cm" ... "Clear!", "Going home…"; backoff.png its middle
    draw_times.txt  ms per frame: the feed's in-process frame (projection, overlay, draw,
                 message) and the toolkit's render alone, in the render worker and in-process
"""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guide_preview as gpv  # noqa: E402 -- sets the package and toolkit paths

FPS = 10.0
DT = 1.0 / FPS


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def closer(T, d):
    T = np.array(T, dtype=float)
    T[2, 3] -= d
    return T


def zoomed(rgb, T, K, item, d):
    """The photo as a camera d m nearer along its axis sees the item's plane: scaled about the
    item's projection by z / (z - d)."""
    p = T[:3, :3] @ np.asarray(item.center, float) + T[:3, 3]
    u, v = K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]
    s = float(p[2]) / float(p[2] - d)
    M = np.array([[s, 0.0, (1 - s) * u], [0.0, s, (1 - s) * v]])
    return cv2.warpAffine(rgb, M, (rgb.shape[1], rgb.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)  # fmt: skip


def main(argv) -> int:
    gpv._stub_ros()
    from fridge_peering_mode import drive_guide as dg
    from fridge_peering_mode import grab_progress as gp
    from fridge_peering_mode import handle_label, shelf_io
    from fridge_peering_mode import rows as rw
    from fridge_peering_mode.shelf_view import GRABBING, Screen
    from ramms_ui_tools import style
    from ramms_ui_tools.preview import write_gif, write_png

    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(argv[2]) if len(argv) > 2 else gpv.DEFAULT_SCAN
    front, items, still, rgb = gpv.load(stem)
    items = handle_label.mark(items, [still], front, lambda img: (rgb, False))
    top = rw.group_rows(items, 0.08)[0]
    cup = next((i for i in top.items if i.handle), top.items[0])
    T0, K = np.asarray(still.T_cam_S, float), np.asarray(still.K, float)
    info = types.SimpleNamespace(k=list(K.ravel()), width=still.width, height=still.height)

    log = types.SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    cfg = {"ui_overlay_hz": 10.0, "pan_live": False, "pan_max_zoom": 2.0, "pan_margin": 0.05,
           "wrist_color_topic": "c", "wrist_camera_info_topic": "i"}  # fmt: skip
    feed = shelf_io.ShelfFeed(types.SimpleNamespace(get_logger=lambda: log), None, cfg, None, front)
    clock = Clock()
    io = object.__new__(shelf_io.RosIo)  # the real hooks, without ROS
    io._feed, io._panels_done = feed, types.SimpleNamespace(is_set=lambda: True)
    io._guides, io._guide_said, io._guide_last = dg.Guides(clock=clock), None, None
    io._send = lambda *a, **k: None
    io.grab = gp.GrabTracker(clock=clock)
    feed.set_grab(io.grab)
    pose = {}
    feed._T_at = lambda image: pose.get(id(image))
    feed._T_cam_S = feed._T_at
    times = {"frame": [], "render": [], "worker": []}
    renders = []  # (source, overlay, kw) as the feed sent each frame to its renderer

    from fridge_peering_mode import annotate

    class Recorded:
        """The feed's renderer, in-process, keeping what it was given (the worker's inputs)."""

        in_worker = False

        @staticmethod
        def render(image, overlay, **kw):
            renders.append((image, overlay, kw))
            return annotate.render(image, overlay, **kw)

    feed._renderer = Recorded()

    def frame(screen, d):
        d = max(float(d), 0.0)  # the photo can't show more than the scan saw: no further back
        img = gpv._Img(zoomed(rgb, T0, K, cup, d))
        pose[id(img)] = closer(T0, d)
        t0 = time.perf_counter()
        msg = feed.frame(img, info, screen)
        times["frame"].append(time.perf_counter() - t0)
        clock.t += DT
        return np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.width, 3)

    def gif(frames, name):
        keep = (style.ROLE_PROGRESS, style.ROLE_SELECTED, style.SUCCESS, style.ROLE_PROGRESS_TRACK)
        n = len(frames)
        return write_gif(frames, out / name, fps=FPS, scale=0.5, palette=(0, n // 3, 2 * n // 3,
                         n - 1), keep=keep)  # fmt: skip

    name = cup.cls.capitalize()
    moving = Screen(GRABBING, title=f"{name}: moving to it", hints=("hold < or > to exit",))
    made = []

    # ---- grab.gif: Reach -> Grasp -> Carry
    frames = []
    io._track(Screen(GRABBING, items=tuple(top.items), selected=cup.item_id))
    for _ in range(4):  # the press: the cached route sent (planning shown as typical)
        frames.append(frame(moving, 0.0))
    io.grab_step(gp.REACH, cup)
    io.grab_move(4.0, "grab: the move out")
    reach = [0.18 * (1 - np.cos(np.pi * k / 40)) / 2 for k in range(41)]  # eased, 18 cm closer
    for d in reach:
        frames.append(frame(moving, d))
    made.append(write_png(frames[4 + 20], out / "grab_reach.png"))
    d_pre = reach[-1]
    io.grab_step(gp.GRASP, cup)
    grasp = Screen(GRABBING, title=f"{name}: reaching in", message="Reaching in")
    for _ in range(10):
        frames.append(frame(grasp, d_pre))
    io.grab_move(2.5, "grab: in front of the handle")
    for k in range(25):
        frames.append(frame(grasp, d_pre + 0.06 * k / 24))
    made.append(write_png(frames[-12], out / "grab_grasp.png"))
    closing = Screen(GRABBING, title=f"{name}: closing on it", message="Closing on it")
    for _ in range(8):
        frames.append(frame(closing, d_pre + 0.06))
    backing = Screen(GRABBING, title=f"{name}: backing out", hints=("v back",))
    for k in range(20):
        left = 0.20 * (1 - k / 19)
        io.show_backoff(left, 1.0 + 0.2 - left, panel=False)
        frames.append(frame(backing, d_pre + 0.06 - 0.3 * k / 19))
    io.clear_guide()
    for _ in range(4):
        frames.append(frame(backing, d_pre - 0.24))
    io.grab_move(3.2, "carry")
    home = Screen(GRABBING, title=f"{name}: bringing it out")
    for k in range(32):
        frames.append(frame(home, d_pre - 0.24 - 0.05 * k / 31))
    made.append(gif(frames, "grab.gif"))

    # ---- drive.gif: the drive-in, "Hold!", "Resuming…" until the move out
    io.grab.end()
    io.clear_guide()
    io._track(Screen(GRABBING, items=tuple(top.items), selected=cup.item_id))
    drive = Screen(GRABBING, title=f"{name}: drive up to it",
                   hints=("^ drive forward", "v back", "hold < or > to exit"))  # fmt: skip
    rng = np.random.default_rng(0)
    frames, hold_at = [], None
    path = list(np.linspace(1.38, 1.205, 30)) + [1.205] * 8
    for k, now in enumerate(path):
        g = io.show_drive(1.20, float(now) + rng.normal(0.0, 0.0015), panel=False)
        frames.append(frame(drive, 0.0))
        if g.there and hold_at is None:
            hold_at = k
    io.clear_guide()  # the auto-grab: the drive-in returns
    for _ in range(6):  # the move out planned from here
        frames.append(frame(moving, 0.0))
    io.grab_step(gp.REACH, cup)
    io.grab_move(4.0, "grab: the move out")
    for k in range(10):
        frames.append(frame(moving, 0.18 * k / 40))
    made += [gif(frames, "drive.gif"), write_png(frames[hold_at + 1], out / "drive.png")]

    # ---- backoff.gif
    io.grab.end()
    io._track(Screen(GRABBING, items=tuple(top.items), selected=cup.item_id))
    io.grab_step(gp.GRASP, cup)
    frames = []
    for left in list(np.linspace(0.30, 0.0, 34)) + [0.0] * 4:
        io.show_backoff(float(left) + rng.normal(0.0, 0.0015), 1.0 + 0.3 - left, panel=False)
        frames.append(frame(backing, 0.24 - 0.3 * (0.3 - left) / 0.3))
    io.clear_guide()
    for _ in range(8):
        frames.append(frame(backing, -0.06))
    made += [gif(frames, "backoff.gif"), write_png(frames[16], out / "backoff.png")]

    # ---- draw times: the toolkit's render alone, in the worker (as on the robot) and in-process
    r = shelf_io.FeedRenderer(worker=True)
    t_end = time.monotonic() + 10.0
    while not r.in_worker and time.monotonic() < t_end:
        time.sleep(0.05)
    for src, ov, kw in renders:
        t0 = time.perf_counter()
        annotate.render(src, ov, **kw)
        times["render"].append(time.perf_counter() - t0)
        if r.in_worker:
            t0 = time.perf_counter()
            r.render(src, ov, **kw)
            times["worker"].append(time.perf_counter() - t0)
    r.close()
    lines = []
    for k, v in times.items():
        if v:
            ms = sorted(1000.0 * x for x in v)
            over = [i for i, x in enumerate(v) if x > 0.042]
            lines.append(f"{k}: median {ms[len(ms) // 2]:.1f} ms, p95 "
                         f"{ms[int(0.95 * (len(ms) - 1))]:.1f}, max {ms[-1]:.1f} over {len(ms)} "
                         f"frames (budget 42; over it: frames {over})")  # fmt: skip
    (out / "draw_times.txt").write_text("\n".join(lines) + "\n")
    made.append(out / "draw_times.txt")
    sys.stdout.write("\n".join(str(p) for p in made) + "\n" + "\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
