"""Draws the buttons' pictures into img/ (once, on a Mac with Pillow), in the app's own style."""

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SIZE, S = 120, 4  # the app's round buttons are 120 px on its 1080 x 1920 screen; drawn S x larger
SLATE, SLATE_DOWN, TRACK = (40, 50, 78), (76, 107, 180), (62, 74, 112)
WHITE, BLUE = (255, 255, 255), (64, 112, 240)
DIM = (112, 120, 146)
N_TURN = 24
C = SIZE * S / 2


def ball(d, x, y, r, color):
    d.ellipse([x - r, y - r, x + r, y + r], fill=color)


def ready(pressed=False, ink=WHITE):
    im = Image.new("RGB", (SIZE * S, SIZE * S), SLATE_DOWN if pressed else SLATE)
    d = ImageDraw.Draw(im)
    for line in (
        [(-27, -1), (0, -25), (27, -1)],
        [(-19, -5), (-19, 23), (19, 23), (19, -5)],
        [(-6, 22), (-6, 8), (6, 8), (6, 22)],
    ):
        points = [(C + x * S, C + y * S) for x, y in line]
        d.line(points, fill=ink, width=5 * S)
        for x, y in points:  # round joints and ends
            ball(d, x, y, 2.5 * S, ink)
    return im.resize((SIZE, SIZE), Image.LANCZOS)


def moving(k):
    im = Image.new("RGB", (SIZE * S, SIZE * S), SLATE)
    d = ImageDraw.Draw(im)
    m, start = 9 * S, 360 * k / N_TURN - 90
    ring = [m, m, SIZE * S - m, SIZE * S - m]
    d.arc(ring, 0, 360, fill=TRACK, width=6 * S)
    d.arc(ring, start, start + 110, fill=BLUE, width=6 * S)
    r = C - m - 3 * S
    for a in (math.radians(start), math.radians(start + 110)):
        ball(d, C + r * math.cos(a), C + r * math.sin(a), 3 * S, BLUE)
    h = 15 * S
    d.rounded_rectangle([C - h, C - h, C + h, C + h], radius=5 * S, fill=WHITE)
    return im.resize((SIZE, SIZE), Image.LANCZOS)


def gripper(word, spread, color=SLATE, ink=WHITE):
    """The hand, its fingers `spread` apart each side, over the word for what a tap does."""
    im = Image.new("RGB", (SIZE * S, SIZE * S), color)
    d = ImageDraw.Draw(im)
    for points in (
        [(0, -42), (0, -32)],
        [(-spread, -32), (spread, -32)],
        [(-spread, -32), (-spread, 4)],
        [(spread, -32), (spread, 4)],
    ):
        points = [(C + x * S, C + y * S) for x, y in points]
        d.line(points, fill=ink, width=6 * S)
        for x, y in points:
            ball(d, x, y, 3 * S, ink)
    font = ImageFont.truetype("/System/Library/Fonts/Avenir Next.ttc", 21 * S, index=0)
    d.text((C, C + 29 * S), word, font=font, fill=ink, anchor="mm")
    return im.resize((SIZE, SIZE), Image.LANCZOS)


if __name__ == "__main__":
    out = Path(__file__).parent / "img"
    out.mkdir(exist_ok=True)
    ready().save(out / "ready.png")
    ready(True).save(out / "ready_down.png")
    for name, word, spread in (("open", "OPEN", 23), ("close", "CLOSE", 8)):
        gripper(word, spread).save(out / f"{name}.png")
        gripper(word, spread, SLATE_DOWN).save(out / f"{name}_down.png")
    gripper("...", 15, SLATE_DOWN).save(out / "busy.png")
    ready(ink=DIM).save(out / "ready_off.png")
    gripper("GRIP", 15, ink=DIM).save(out / "grip_off.png")
    for k in range(N_TURN):
        moving(k).save(out / f"moving{k:02d}.png")
