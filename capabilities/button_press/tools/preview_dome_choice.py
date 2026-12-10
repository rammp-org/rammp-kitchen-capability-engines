"""Offline preview of the button choice on the screen (dome_screen.py), on a drawn stand-in for the wrist image at the
staging pose: the Comfee's control strip, five chrome domes, seen from above at a slant. No ROS, no robot.

Every simulated tap goes the engine's way: a point on our frame becomes a RammpUI event dict at RammpUI's own image
size, dome_choice.map_tap() maps it through the published frame's layout to image pixels, and the Chooser decides.

    <state>.png          the overlay on a drawn RammpUI screen with the side panel (a mock of RammpUI's layout)
    <state>_overlay.png  the overlay frame alone (720 x 720), as the engine publishes it
      choose     the five domes, nothing picked
      miss       a tap between the domes: "No button there", nothing picked
      selected   Start 30s picked by a tap (yellow), "Press Start 30s?" with Press, Choose another, Stop
      pressing   Defrost (picked by a tap just beside it) being pressed: the chosen dome alone, the step in words
    choice.gif           the whole sequence, small

    cd capabilities/button_press
    uv run --no-project --python 3.10 --with numpy --with opencv-python-headless --with pillow \\
        --with "ramms-ui-tools @ <ramms-demo-ui-tools checkout>" python tools/preview_dome_choice.py [out_dir]

It needs shared/capability_ui on the path (the script adds it) and ramms_ui_tools.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[3] / "shared/capability_ui")]

from ramms_ui_tools import Feed, InProcessRenderer  # noqa: E402
from ramms_ui_tools.preview import write_gif, write_png  # noqa: E402
from ramms_ui_tools.taps import Finger  # noqa: E402

from button_press import dome_choice, dome_screen  # noqa: E402
from button_press.dome_choice import Chooser, Domes  # noqa: E402
from button_press.dome_pattern import LAYOUT, NAMES  # noqa: E402

W, H = 640, 400  # the wrist image (D405 colour at 640 x 400)
PITCH_PX = 44.0  # the dome pitch at the staging pose's ~25 cm, frontal
TOP_MID = (330.0, 175.0)  # the top-middle dome, frontal
UI_SIZE = (1280, 1280)  # RammpUI reports taps in its own image size, not ours
FPS = 10.0
CREAM, PRINT, DOOR = (222, 214, 190), (90, 86, 80), (38, 36, 34)  # stand-in scene (RGB)
PRINTED = {  # the panel's own printing above each dome, stand-in scene
    "power_level": "MICRO",
    "wgt_time_defrost": "DEFROST",
    "timer_clock": "TIMER/CLOCK",
    "stop_eco": "STOP/ECO",
    "start_30s": "START/+30SEC",
}


def keystone() -> np.ndarray:
    """The view's homography: frontal panel -> the wrist camera looking down at it (the pitched press stages above)."""
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[18, 6], [W - 30, 0], [W - 4, H], [4, H - 10]])
    return cv2.getPerspectiveTransform(src, dst)


def dome_px_frontal() -> dict:
    x, y = TOP_MID
    return {n: (x + PITCH_PX * LAYOUT[i][0], y + PITCH_PX * LAYOUT[i][1]) for i, n in enumerate(NAMES)}


def scene():
    """(the stand-in wrist image, RGB, and dome_choice.Domes as the measurement would give them)."""
    img = np.zeros((H, W, 3), np.uint8)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    shade = 1.0 - 0.18 * (yy / H) - 0.08 * np.abs(xx / W - 0.55)
    img[:] = (np.array(CREAM, np.float32) * shade[..., None]).clip(0, 255).astype(np.uint8)
    cv2.rectangle(img, (0, 0), (120, H), DOOR, -1)  # the door's dark window edge, left
    cv2.line(img, (126, 0), (126, H), (180, 172, 150), 3, cv2.LINE_AA)
    cv2.circle(img, (330, 40), 70, (60, 58, 56), -1, cv2.LINE_AA)  # the dial, above
    cv2.circle(img, (330, 40), 70, (200, 200, 205), 5, cv2.LINE_AA)
    for name, (u, v) in dome_px_frontal().items():
        r = int(PITCH_PX * dome_choice.DOME_R)
        text = PRINTED[name]
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
        cv2.putText(img, text, (int(u - tw / 2), int(v - r - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, PRINT, 1, cv2.LINE_AA)
        cv2.circle(img, (int(u), int(v)), r + 3, (120, 116, 108), -1, cv2.LINE_AA)  # the dark rim
        for k in range(r, 0, -1):  # chrome: dark edge to a bright middle
            g = int(150 + 100 * (1 - k / r))
            cv2.circle(img, (int(u), int(v)), k, (g, g, g + 4), -1, cv2.LINE_AA)
        cv2.circle(img, (int(u - r * 0.3), int(v - r * 0.35)), max(2, r // 4), (255, 255, 255), -1, cv2.LINE_AA)
    Hm = keystone()
    img = cv2.warpPerspective(img, Hm, (W, H), borderMode=cv2.BORDER_REPLICATE)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    rng = np.random.default_rng(3)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 3, img.shape).astype(np.int16), 0, 255).astype(np.uint8)
    pts = np.float32([dome_px_frontal()[n] for n in NAMES]).reshape(-1, 1, 2)
    px = cv2.perspectiveTransform(pts, Hm).reshape(-1, 2)
    domes = Domes(
        px={n: tuple(map(float, p)) for n, p in zip(NAMES, px, strict=True)},
        s_px=PITCH_PX,
        s_mm=19.3,
        image_size=(W, H),
    )
    return img, domes


def event_at(feed, frame_xy):
    """The RammpUI event for a tap at our frame point `frame_xy`, at RammpUI's image size."""
    lay = feed.layout
    return {
        "type": "image_tapped",
        "stream_id": dome_choice.OVERLAY_STREAM_ID,
        "tap_point": [frame_xy[0] * UI_SIZE[0] / lay.width, frame_xy[1] * UI_SIZE[1] / lay.height],
        "image_size": list(UI_SIZE),
    }


def rammpui(frame: np.ndarray, title: str, message: str, buttons, progress=None) -> np.ndarray:
    """`frame` on a drawn RammpUI screen (portrait 1080 x 1920, its layout copied from a screenshot of RammpUI on the
    chair: the camera panel in a white frame at x 50-1030, y 254-1234, the side panel as a card below it with the
    title, the message and the buttons in upper case, three to a row). A mock of RammpUI, not RammpUI. RGB."""
    from PIL import Image, ImageDraw, ImageFont
    from ramms_ui_tools import style

    font = str(style.FONT_FILES[style.DEFAULT_FONT])
    W_, H_ = 1080, 1920
    yy = np.linspace(0, 1, H_, dtype=np.float32)[:, None, None]
    bg = (np.array([214, 222, 232], np.float32) * (1.0 - 0.06 * yy)).astype(np.uint8)  # RammpUI's pale sky
    img = Image.fromarray(np.broadcast_to(bg, (H_, W_, 3)).copy())
    d = ImageDraw.Draw(img)
    f = lambda px: ImageFont.truetype(font, px)  # noqa: E731
    d.rectangle((0, 0, W_, 74), fill=style.BAND)
    d.text((32, 37), "Active", font=f(30), fill=style.TEXT_SECONDARY, anchor="lm")
    d.text((975, 37), "PARKED", font=f(30), fill=style.WHITE, anchor="rm")
    d.rounded_rectangle((262, 152, 818, 226), 37, fill=style.BAND)
    d.rounded_rectangle((270, 160, 536, 218), 30, fill=style.ITEM_BLUE)
    d.text((403, 189), "Robot view", font=f(32), fill=style.WHITE, anchor="mm")
    d.text((677, 189), "Scene camera", font=f(32), fill=style.TEXT_SECONDARY, anchor="mm")
    d.rounded_rectangle((40, 244, 1040, 1244), 18, fill=style.WHITE)
    img.paste(Image.fromarray(cv2.resize(frame, (980, 980), interpolation=cv2.INTER_AREA)), (50, 254))
    rows = [buttons[k : k + 3] for k in range(0, len(buttons), 3)]
    card_h = 150 + 46 * len(message) + (40 if progress is not None else 0) + 96 * len(rows)
    y0 = 1890 - card_h
    d.rounded_rectangle((60, y0, 1020, 1890), 60, fill=style.BAND)
    d.text((110, y0 + 70), title, font=f(44), fill=style.WHITE, anchor="lm")
    y = y0 + 120
    for line in message:
        d.text((110, y), line, font=f(32), fill=style.WHITE)
        y += 46
    if progress is not None:
        y += 8
        d.rounded_rectangle((110, y, 970, y + 16), 8, fill=style.LETTERBOX)
        d.rounded_rectangle((110, y, 110 + int(860 * progress), y + 16), 8, fill=style.ROLE_PROGRESS)
        y += 32
    y += 20
    for row in rows:
        x = 113
        for b in row:
            d.rounded_rectangle((x, y, x + 270, y + 74), 16, fill=style.ITEM_BLUE)
            label = b["label"].upper()
            px = 40
            while px > 20 and d.textlength(label, font=f(px)) > 250:
                px -= 2
            d.text((x + 135, y + 37), label, font=f(px), fill=style.WHITE, anchor="mm")
            x += 292
        y += 96
    return np.asarray(img)


def wrapped(text: str) -> list:
    import textwrap

    return textwrap.wrap(text, 42)


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    img, domes = scene()
    frames, screens = [], []
    panel = [None]  # (title, message lines, buttons, progress) the side panel shows

    def publish(frame):
        frames.append(frame)
        screens.append(rammpui(frame, *panel[0]))

    clock = [0.0]
    feed = Feed(
        publish, hz=FPS, aspect=1.0, height=dome_screen.FRAME_H, renderer=InProcessRenderer(), clock=lambda: clock[0]
    )
    feed.set_source((img, False))
    chooser = Chooser(domes, taps=True)
    discs, crop = dome_screen.discs_of(domes), domes.crop()
    finger = [None]
    stop = {"button_id": "stop", "label": "Stop"}

    def choose_panel():
        message, buttons = chooser.panel()
        panel[0] = ("Press a button", wrapped(message), [*buttons, stop], None)

    def overlay(now):
        ov = dome_screen.choose_overlay(chooser, discs, crop, now)
        if finger[0] is not None:
            xy, pressed = finger[0]
            ov = replace(ov, layers=(*ov.layers, Finger(xy, pressed)))
        return ov

    feed.set_overlay(overlay)
    choose_panel()

    def tick(seconds):
        for _ in range(int(round(seconds * FPS))):
            feed.tick()
            clock[0] += 1.0 / FPS

    def tap(source_xy):
        frame_xy = feed.layout.to_frame(source_xy)
        finger[0] = (source_xy, False)
        tick(0.4)
        finger[0] = (source_xy, True)
        got = dome_choice.map_tap(feed.layout, event_at(feed, frame_xy))
        hit = chooser.tap(got[0], got[1], clock[0], dome_choice.slack_source_px(feed.layout))
        choose_panel()
        print(f"tap at frame {np.round(frame_xy, 1)} -> image {np.round(got[0], 1)}: {hit}")  # noqa: T201
        tick(0.3)
        finger[0] = None
        return hit

    def save(name):
        write_png(frames[-1], out / f"{name}_overlay.png")
        write_png(cv2.resize(screens[-1], (540, 960), interpolation=cv2.INTER_AREA), out / f"{name}.png")

    tick(1.2)
    save("choose")
    gap = np.mean([domes.px["timer_clock"], domes.px["start_30s"]], axis=0) + (domes.s_px * 0.9, -domes.s_px * 0.9)
    assert tap(tuple(gap)).name is None  # nothing there: said in words, nothing picked
    save("miss")
    tick(0.9)
    s = domes.px["start_30s"]
    assert tap((s[0] + 3, s[1] - 2)).name == "start_30s"
    tick(0.5)
    save("selected")
    tick(0.6)
    d = domes.px["wgt_time_defrost"]
    assert tap((d[0] - domes.s_px * 0.36, d[1] + 2)).how == "near"  # just beside Defrost still picks it
    tick(0.8)
    assert chooser.button("press") == "wgt_time_defrost"
    steps = (
        ("Planning the press", 0.5),
        ("Reaching for the button", 0.6),
        ("Pressing the button", 0.7),
        ("Moving back", 0.9),
    )
    for words, pct in steps:
        msg = f"{words}: Defrost, 1 press. The arm is moving."
        panel[0] = ("Press a button", wrapped(msg), [stop], pct)
        feed.set_overlay(dome_screen.pressing_overlay("wgt_time_defrost", discs, crop, words))
        tick(0.8)
        if words == "Pressing the button":
            save("pressing")
    small = [cv2.resize(f, (360, 640), interpolation=cv2.INTER_AREA) for f in screens]
    yellow = next(k for k, f in enumerate(frames) if k and chooser.picked and k > len(frames) // 3)
    write_gif(small, out / "choice.gif", fps=FPS, palette=(0, yellow, len(small) - 1))
    print(f"{len(frames)} frames -> {out}")  # noqa: T201


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "out")
