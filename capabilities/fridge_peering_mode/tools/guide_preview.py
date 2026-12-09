"""Shelf view's feed for the grab pipeline, offline: the chair guides (step 2's drive, step 4's
back-off), the labels (only the drinking cup reads "cup: blue handle") and a tap on an item, drawn
through the real feed (shelf_io.ShelfFeed.frame, in-process) on a stored scan. GIFs and PNGs, no
ROS.

    uv run --no-project --with numpy --with scipy --with opencv-python-headless --with pillow \
        python3 capabilities/fridge_peering_mode/tools/guide_preview.py <out dir> [scan stem]

The scan stem is a /tmp/fpm_model record (<stem>.json + <stem>.png, arm_views._dump_model); the
default is the test's (test/data/scan_20261209-153054: snorlax 12-09, cropped round the shelves).

    shelf.png     choosing on the top row: the drinking cup's label, a tap's ripple on it
    shelf_other_cup.png   a row with another cup or mug: its label is "cup"
    drive.gif     step 2: the chair 1.65 m from the fridge driving to 1.20 (odometry noise, a
                  slight overshoot, back, stop); drive.png its middle
    backoff.gif   step 4: 0.35 m to back up, then "Going home"; backoff.png its middle
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np

CAP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAP))
sys.path.insert(0, str(CAP.parents[1] / "shared" / "ramms_ui_tools"))

FPS = 10.0
DEFAULT_SCAN = CAP / "test" / "data" / "scan_20261209-153054"


class _Img:
    """sensor_msgs/Image enough for the feed."""

    def __init__(self, arr=None):
        self.header = types.SimpleNamespace(
            frame_id="cam", stamp=types.SimpleNamespace(sec=0, nanosec=0)
        )
        if arr is not None:
            self.height, self.width = arr.shape[:2]
            self.encoding, self.step, self.data = "rgb8", arr.shape[1] * 3, arr.tobytes()


def _stub_ros() -> None:
    msg = types.SimpleNamespace(Image=_Img)
    sys.modules.setdefault("sensor_msgs", types.SimpleNamespace(msg=msg))
    sys.modules.setdefault("sensor_msgs.msg", msg)
    sys.modules.setdefault("rammp_arm", types.SimpleNamespace(FRAME="arm_mount"))


def load(stem: Path):
    from fridge_peering_mode import pan
    from fridge_peering_mode.items import Item, merge

    d = json.loads(stem.with_suffix(".json").read_text())
    front = {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in d["front"].items()}
    items = [
        Item(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in i.items()})
        for i in d["items"]
    ]
    items = merge(items, 0.05)  # the scan's dedupe (item_merge_m) as it is now, not as recorded
    rgb = cv2.cvtColor(cv2.imread(str(stem.with_suffix(".png"))), cv2.COLOR_BGR2RGB)
    s = d["still"]
    still = pan.Still(_Img(rgb), np.asarray(s["T_cam_S"]), np.asarray(s["K"]), rgb.shape[1],
                      rgb.shape[0])  # fmt: skip
    return front, items, still, rgb


def _frame(feed, screen) -> np.ndarray:
    out = feed.frame(None, None, screen)
    return np.frombuffer(bytes(out.data), np.uint8).reshape(out.height, out.width, 3)


def main(argv) -> int:
    _stub_ros()
    from fridge_peering_mode import drive_guide as dg
    from fridge_peering_mode import handle_label, pan, shelf_io
    from fridge_peering_mode import rows as rw
    from fridge_peering_mode.shelf_view import CHOOSING, GRABBING, Screen
    from ramms_ui_tools import style
    from ramms_ui_tools.preview import write_gif, write_png

    def gif(frames, path):  # one palette from the start, middle and end, the guide's colours kept
        keep = (style.ROLE_PROGRESS, style.ROLE_SELECTED, style.ROLE_PROGRESS_TRACK)
        n = len(frames)
        return write_gif(frames, path, fps=FPS, scale=0.5, palette=(0, n // 2, n - 1), keep=keep)

    out = Path(argv[1])
    stem = Path(argv[2]) if len(argv) > 2 else DEFAULT_SCAN
    front, items, still, rgb = load(stem)
    items = handle_label.mark(items, [still], front, lambda img: (rgb, False))
    log = types.SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    cfg = {"ui_overlay_hz": 24.0, "pan_live": False, "pan_max_zoom": 2.0, "pan_margin": 0.05,
           "wrist_color_topic": "c", "wrist_camera_info_topic": "i"}  # fmt: skip
    feed = shelf_io.ShelfFeed(types.SimpleNamespace(get_logger=lambda: log), None, cfg, None, front)

    # choosing on the top row, the drinking cup selected, a tap on it
    rows = rw.group_rows(items, 0.08)
    top = rows[0]
    cup = next((i for i in top.items if i.handle), top.items[0])
    boxes = pan.boxes_on(still, top.items, front)
    crop = pan.crop([b for b in boxes.values() if b], boxes[cup.item_id], still.width,
                    still.height, 2.0, 0.05)  # fmt: skip
    hints = ("< > item", "^ v row", "hold at an end to exit")
    choose = Screen(CHOOSING, items=tuple(top.items), selected=cup.item_id, title="Row 1 of "
                    f"{len(rows)}", hints=hints, still=still, crop=crop)  # fmt: skip
    _frame(feed, choose)
    layout, drawn = feed._shown
    b = dict(drawn)[cup.item_id]
    feed.tap(layout.to_frame(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)))
    feed._ripple = (feed._ripple[0], feed._ripple[1], feed._ripple[2] - 0.12)  # mid-ripple
    made = [write_png(_frame(feed, choose), out / "shelf.png")]
    feed._ripple = None
    # the row with another cup (a mug: "cup"), its first item selected
    for k, r in enumerate(rows):
        if any(i.cls == "cup" and not i.handle for i in r.items):
            bx = pan.boxes_on(still, r.items, front)
            sel = r.items[0]
            c2 = pan.crop([b for b in bx.values() if b], bx[sel.item_id], still.width,
                          still.height, 2.0, 0.05)  # fmt: skip
            other = Screen(CHOOSING, items=tuple(r.items), selected=sel.item_id, still=still,
                           title=f"Row {k + 1} of {len(rows)}", hints=hints, crop=c2)  # fmt: skip
            made.append(write_png(_frame(feed, other), out / "shelf_other_cup.png"))
            break

    # step 2: drive from 1.65 m to 1.20 m (base_link from the fridge front)
    grab = Screen(GRABBING, items=tuple(top.items), selected=cup.item_id, still=still, crop=crop,
                  message=f"Moving in front of the {cup.cls}")  # fmt: skip
    rng = np.random.default_rng(0)
    g, frames = dg.Guides(), []
    path = list(np.linspace(1.65, 1.17, 40)) + list(np.linspace(1.17, 1.205, 10)) + [1.205] * 12
    for now in path:
        feed.set_guide(g.drive(1.20, float(now) + rng.normal(0.0, 0.004)))
        frames.append(_frame(feed, grab))
    made += [gif(frames, out / "drive.gif"),
             write_png(frames[20], out / "drive.png")]  # fmt: skip

    # step 4: back off 0.35 m, then the arm goes home
    g, frames = dg.Guides(), []
    hold = Screen(GRABBING, still=still, crop=crop, message=f"Got the {cup.cls}")
    for left in list(np.linspace(0.35, -0.01, 36)) + [-0.01] * 12:
        fridge = 1.05 + (0.35 - max(left, 0.0))
        feed.set_guide(g.backoff(float(left) + rng.normal(0.0, 0.004), fridge))
        frames.append(_frame(feed, hold))
    made += [gif(frames, out / "backoff.gif"),
             write_png(frames[18], out / "backoff.png")]  # fmt: skip
    sys.stdout.write("\n".join(str(p) for p in made) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
