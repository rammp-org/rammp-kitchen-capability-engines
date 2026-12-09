"""The grab's perceived speed on the feed, offline (reviewer-10; reviewer-11 P5(b)): drawn through
the real feed (shelf_io.ShelfFeed.frame) and the real RosIo and GrabTracker hooks on a stored scan,
the camera's approach simulated as in progress_preview.py (the scan photo zoomed about the item as
a camera that much nearer along its axis would see it, with that camera's pose given to the feed).
The candidate paths are a stand-in corridor (arm_mount, from under the wrist camera to the item's
pre-look); on the arm they are the route's own FK points. GIFs, PNGs and the draw times.

    uv run --no-project --with numpy --with scipy --with opencv-python-headless --with pillow \
        python3 capabilities/fridge_peering_mode/tools/speed_preview.py <out dir> [scan stem]

    start.gif     the action's first seconds: the live feed from the tap, "Homing arm…", then
                  "Measuring fridge…", the scan line sweeping (before: nothing until the scan)
    plotting.gif  Grab on the drinking cup, its route not cached: "Plotting path…", each variant
                  as it is checked (marching dashes, "Checking path 1/4…"), one refused ("Near
                  lap · trying 2/4", fading), one taken ("Path clear"), its rail as the arm
                  moves out, the move's own seconds counted down
    grasp.gif     the cup at its pre-look: "Finding blue handle…" with the scan line (SAM 3),
                  "Planning handle grasp…", the arm shapes tried as chips over the way in
    carry.gif     the back-off guide, the carry's turns as chips (behind the camera: no path)
    badges.gif    choosing: an item past the arm's reach labelled "drive +N cm" once the route
                  cache has it; badges.png one frame
    draw_times.txt  ms per frame: the feed's in-process frame and the toolkit's render alone, in
                  the render worker (as on the robot) and in-process; budget 42 ms (24 Hz)
"""

from __future__ import annotations

import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guide_preview as gpv  # noqa: E402 -- sets the package and toolkit paths
import progress_preview as ppv  # noqa: E402

FPS = 10.0
DT = 1.0 / FPS


def corridor(T, item, n=24):
    """A move out's tool points (arm_mount) from just under the camera at T (S to the optical
    frame) to 14 cm in front of `item`, bowed up and to the side as the guided route is."""
    cam = -T[:3, :3].T @ T[:3, 3]
    a = cam + np.array([0.02, 0.0, -0.06])
    b = np.asarray(item.center, dtype=float) + np.array([-0.14, 0.0, 0.02])
    s = np.linspace(0.0, 1.0, n)[:, None]
    bow = np.sin(np.pi * s) * np.array([0.0, 0.02, 0.04])
    return a + s * (b - a) + bow


def way_in(T, item):
    """The cup's way in as cup_grab's preview draws it: the gripper (under the camera at T),
    drinking's pre, into the handle's window, up by the lift."""
    cam = -T[:3, :3].T @ T[:3, 3]
    c = np.asarray(item.center, dtype=float)
    pre = c + np.array([-0.16, 0.05, 0.0])
    inside = c + np.array([-0.04, 0.05, 0.0])
    up = inside + np.array([0.0, 0.0, 0.03])
    return np.array([cam + np.array([0.03, 0.0, -0.07]), pre, inside, up])


def main(argv) -> int:
    gpv._stub_ros()
    from fridge_peering_mode import annotate, handle_label, shelf_io
    from fridge_peering_mode import drive_guide as dg
    from fridge_peering_mode import grab_progress as gp
    from fridge_peering_mode import rows as rw
    from fridge_peering_mode.shelf_grab import CUP
    from fridge_peering_mode.shelf_view import CHOOSING, GRABBING, SCANNING, Screen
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

    clock = ppv.Clock()
    shelf_io.time = types.SimpleNamespace(monotonic=clock, sleep=lambda s: None)  # the scan line
    log = types.SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    cfg = {"ui_overlay_hz": 24.0, "pan_live": False, "pan_max_zoom": 2.0, "pan_margin": 0.05,
           "wrist_color_topic": "c", "wrist_camera_info_topic": "i"}  # fmt: skip
    feed = shelf_io.ShelfFeed(types.SimpleNamespace(get_logger=lambda: log), None, cfg, None, None)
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
    renders = []

    class Recorded:
        in_worker = False

        @staticmethod
        def render(image, overlay, **kw):
            renders.append((image, overlay, kw))
            return annotate.render(image, overlay, **kw)

    feed._renderer = Recorded()
    jitter = np.random.default_rng(1)

    def frame(screen, d=0.0, shake=0.0):
        d = max(float(d), 0.0)
        img = gpv._Img(ppv.zoomed(rgb, T0, K, cup, d))
        T = ppv.closer(T0, d)
        if shake:  # a live camera: a hair of motion so the stills don't look frozen
            T[:2, 3] += jitter.normal(0.0, shake, 2)
        pose[id(img)] = T
        t0 = time.perf_counter()
        msg = feed.frame(img, info, screen)
        times["frame"].append(time.perf_counter() - t0)
        clock.t += DT
        return np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.width, 3)

    def gif(frames, name):
        keep = (style.ROLE_PROGRESS, style.ROLE_SELECTED, style.SUCCESS, style.ROLE_SCAN,
                style.ROLE_TEXT_SECONDARY, style.ROLE_PROGRESS_TRACK)  # fmt: skip
        n = len(frames)
        return write_gif(frames, out / name, fps=FPS, scale=0.5,
                         palette=(0, n // 3, 2 * n // 3, n - 1), keep=keep)  # fmt: skip

    made = []
    name = cup.cls.capitalize()

    # ---- start.gif: the tap, homing, measuring the fridge, then the session's scan
    frames = []
    feed.say(shelf_io.HOMING)
    for _ in range(25):
        frames.append(frame(feed._screen, shake=0.0005))
    feed.say(shelf_io.MEASURING)
    for _ in range(30):
        frames.append(frame(feed._screen, shake=0.0005))
    feed.set_front(front)
    scan = Screen(SCANNING, panel="Scanning the fridge. The arm is moving.")
    for _ in range(10):
        frames.append(frame(scan))
    made += [gif(frames, "start.gif"), write_png(frames[30], out / "start.png")]

    # ---- plotting.gif: an uncached Grab on the cup
    frames = []
    io._track(Screen(GRABBING, items=tuple(top.items), selected=cup.item_id))
    moving = Screen(GRABBING, title=f"{name}: moving to it", hints=("hold < or > to exit",))
    io.grab_doing(gp.PLOTTING)
    for _ in range(6):
        frames.append(frame(moving))
    pts = corridor(T0, cup)
    n = 4
    io.grab_preview(pts, gp.TRYING, "path", 0, n, item_id=cup.item_id)
    for _ in range(9):
        frames.append(frame(moving))
    io.grab_preview(pts, gp.REJECTED, "path", 0, n, "arm_forearm_link 6.2 cm from person/lap",
                    cup.item_id)  # fmt: skip
    pts2 = corridor(T0, cup) + np.sin(np.linspace(0, np.pi, len(pts)))[:, None] * np.array(
        [0.0, -0.05, 0.0]
    )  # the next variant (on the arm its own FK points)
    io.grab_preview(pts2, gp.TRYING, "path", 1, n, item_id=cup.item_id)
    for _ in range(12):
        frames.append(frame(moving))
    io.grab_preview(pts2, gp.ACCEPTED, "path", 1, n, item_id=cup.item_id)
    for _ in range(4):
        frames.append(frame(moving))
    made.append(write_png(frames[-2], out / "plotting_clear.png"))
    io.grab_move(4.0, "grab: the move out")
    reach = [0.18 * (1 - np.cos(np.pi * k / 40)) / 2 for k in range(41)]
    for d in reach:
        frames.append(frame(moving, d))
    made += [gif(frames, "plotting.gif"), write_png(frames[8], out / "plotting_trying.png"),
             write_png(frames[16], out / "plotting_rejected.png"),
             write_png(frames[-30], out / "plotting_rail.png")]  # fmt: skip
    d_pre = reach[-1]

    # ---- grasp.gif: the cup's look and its arm shapes
    frames = []
    io.grab_step(gp.GRASP, cup)
    grasp = Screen(GRABBING, title=f"{name}: reaching in")
    io.grab_doing(gp.LOOK_LABELS[CUP], True)  # ScannerWrist.segment: SAM 3's look
    for _ in range(22):
        frames.append(frame(grasp, d_pre, shake=0.0003))
    made.append(write_png(frames[10], out / "grasp_finding.png"))
    io.grab_doing(*gp.phase_label("plan", "planning the way into the cup's handle"))
    for _ in range(6):
        frames.append(frame(grasp, d_pre))
    way = way_in(ppv.closer(T0, d_pre), cup)
    for k, ok in ((0, False), (1, False), (2, True)):
        io.grab_preview(way, gp.TRYING, "arm shape", k, 5, item_id=cup.item_id)
        for _ in range(6):
            frames.append(frame(grasp, d_pre))
        if ok:
            io.grab_preview(way, gp.ACCEPTED, "arm shape", k, 5, item_id=cup.item_id)
        else:
            why = ("arm shape: joint 6 3.1 deg from its limit" if k == 0
                   else "cuRobo: GRAPH_FAIL")  # fmt: skip
            io.grab_preview(way, gp.REJECTED, "arm shape", k, 5, why, cup.item_id)
        for _ in range(5):
            frames.append(frame(grasp, d_pre))
    made.append(write_png(frames[-8], out / "grasp_shapes.png"))
    io.grab_move(1.1, "grab: to the measured pre")
    for k in range(14):
        frames.append(frame(grasp, d_pre + 0.06 * k / 13))
    made.append(gif(frames, "grasp.gif"))

    # ---- carry.gif: the back-off, the carry's turns behind the camera
    frames = []
    backing = Screen(GRABBING, title=f"{name}: backing out", hints=("v back",))
    io.show_backoff(0.25, 1.0, panel=False)
    for k, state in ((0, gp.TRYING), (0, gp.REJECTED), (1, gp.TRYING), (1, gp.REJECTED),
                     (2, gp.TRYING), (2, gp.ACCEPTED)):  # fmt: skip
        io.grab_preview(None, state, "carry", k, 10, "J4 at its limit")
        for _ in range(5):
            left = max(0.0, 0.25 - 0.006 * len(frames))
            io.show_backoff(left, 1.25 - left, panel=False)
            frames.append(frame(backing, d_pre + 0.06 - 0.3 * len(frames) / 60))
    made.append(write_png(frames[14], out / "carry.png"))
    for _ in range(10):
        left = max(0.0, 0.25 - 0.006 * len(frames))
        io.show_backoff(left, 1.25 - left, panel=False)
        frames.append(frame(backing, d_pre + 0.06 - 0.3 * len(frames) / 60))
    made.append(gif(frames, "carry.gif"))
    io.clear_guide()
    io.grab.end()

    # ---- badges.gif: choosing, the route cache's verdicts arriving
    frames = []
    from fridge_peering_mode import pan

    boxes = pan.boxes_on(still, top.items, front)
    far = next((i for i in top.items if i.item_id != cup.item_id), top.items[-1])
    crop = pan.crop([b for b in boxes.values() if b], boxes[cup.item_id], still.width,
                    still.height, 2.0, 0.05)  # fmt: skip
    choose = Screen(CHOOSING, items=tuple(top.items), selected=cup.item_id, title="Row 1 of 2",
                    hints=("< > item", "^ v row", "hold at an end to exit"), still=still,
                    crop=crop)  # fmt: skip
    io.route_badge(None)
    for _ in range(8):
        frames.append(frame(choose))
    io.route_badge(far.item_id, gp.drive_badge(0.118))  # RouteCache: 11.8 cm past the reach
    for _ in range(12):
        frames.append(frame(choose))
    made += [gif(frames, "badges.gif"), write_png(frames[-1], out / "badges.png")]

    # ---- draw times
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
    paths = [k for k, (_, ov, _) in enumerate(renders)
             if any(isinstance(x, gp.PathPreview) for x in ov.layers)]  # fmt: skip
    lines = []
    for k, v in times.items():
        if v:
            ms = sorted(1000.0 * x for x in v)
            over = [i for i, x in enumerate(v) if x > 0.042]
            lines.append(f"{k}: median {ms[len(ms) // 2]:.1f} ms, p95 "
                         f"{ms[int(0.95 * (len(ms) - 1))]:.1f}, max {ms[-1]:.1f} over {len(ms)} "
                         f"frames (budget 42; over it: frames {over})")  # fmt: skip
            if k != "worker" and paths:
                mp = sorted(1000.0 * v[i] for i in paths if i < len(v))
                lines.append(f"  {k}, the {len(mp)} frames with a path drawn: median "
                             f"{mp[len(mp) // 2]:.1f} ms, max {mp[-1]:.1f}")  # fmt: skip
    (out / "draw_times.txt").write_text("\n".join(lines) + "\n")
    made.append(out / "draw_times.txt")
    sys.stdout.write("\n".join(str(p) for p in made) + "\n" + "\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
