"""Draw the Comfee front's flat face and the pictures the chrome reflects.

    uv run python textures.py

Writes assets/T_Face<N>.png with assets/faces.json (each variant's button centres, so render.py
puts the domes where the labels are), assets/T_Env<N>.png (rooms seen in the chrome, lat-long),
assets/T_Noise.png and assets/T_Tile<N>.png, T_Wood<N>.png for the surroundings.

Face coordinates are millimetres on the panel: origin the DEFROST button, x right, y down.
Measured 2026-12-08 from the wrist frames at 24 and 35 cm (run press_20261208_063913 / 063239),
pixels back-projected onto the depth plane; good to about 1 mm near the buttons, 3 mm at the
door's far side.
"""

import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).parent / "assets"
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FACE = (-394.0, -175.0, 46.0, 68.0)  # left, top, right, bottom of the microwave's front
SIZE = (4096, 2048)
BUTTONS = [(-19.95, -0.11), (0.0, 0.0), (20.0, -0.11), (-9.58, 19.97), (10.57, 20.2)]  # measured at 24 cm
GAP_X = -34.6  # the line between the door and the control panel
WINDOW = (-324.6, -135.7, -91.8, 23.0)
DISPLAY = (3.5, -126.4, 24.4)
KNOB = (1.3, -56.3)
BAR = (0.0, 48.3, 26.6, 8.0)  # DOOR OPEN bar: centre, width, height
KINDS = ["comfee"] * 12 + ["blank", "blank", "grid", "grid", "row", "row"]


def px(x, y):
    return (x - FACE[0]) / (FACE[2] - FACE[0]) * SIZE[0], (y - FACE[1]) / (FACE[3] - FACE[1]) * SIZE[1]


def box(x0, y0, x1, y1):
    return [*px(x0, y0), *px(x1, y1)]


def text(draw, words, x, y, height, fill, stretch=1.0):
    """Words centred on (x, y) mm with capital letters `height` mm tall."""
    font = ImageFont.truetype(FONT, int(height * SIZE[1] / (FACE[3] - FACE[1]) / 0.72))
    draw.text(px(x, y), words, font=font, fill=fill, anchor="mm", stroke_width=1 if height > 2 else 0, stroke_fill=fill)


def face(index, kind):
    rng = random.Random(4100 + index)
    ink = rng.randint(8, 70)
    base = rng.randint(222, 238)
    img = Image.new("RGB", SIZE, (base, base, base))
    d = ImageDraw.Draw(img)
    # The embossed funnel from the knob down to the buttons, as a faint tone step.
    tone = base - rng.randint(0, 16)
    d.polygon([px(-16, -56), px(19, -56), px(36, 44), px(-34, 44)], fill=(tone,) * 3)
    img = img.filter(ImageFilter.GaussianBlur(9))
    d = ImageDraw.Draw(img)
    d.rectangle(box(GAP_X - 0.8, FACE[1], GAP_X + 0.8, FACE[3]), fill=(40, 40, 38))
    # Door window: dark glass with faint reflections of the room.
    d.rounded_rectangle(box(*WINDOW), radius=px(18 + FACE[0], 0)[0], fill=(70, 70, 66))
    inner = [WINDOW[0] + 3, WINDOW[1] + 3, WINDOW[2] - 3, WINDOW[3] - 3]
    d.rounded_rectangle(box(*inner), radius=px(15 + FACE[0], 0)[0], fill=(9, 9, 11))
    glass = Image.new("RGB", SIZE, (0, 0, 0))
    g = ImageDraw.Draw(glass)
    for _ in range(rng.randint(2, 9)):
        x, y = rng.uniform(inner[0], inner[2] - 40), rng.uniform(inner[1], inner[3] - 30)
        shade = rng.randint(6, 50)
        g.rectangle(
            box(x, y, x + rng.uniform(15, 110), y + rng.uniform(8, 70)), fill=(shade, shade, shade + rng.randint(0, 18))
        )
    mask = Image.new("L", SIZE, 0)
    ImageDraw.Draw(mask).rounded_rectangle(box(*inner), radius=px(15 + FACE[0], 0)[0], fill=255)
    img.paste(Image.blend(img, glass.filter(ImageFilter.GaussianBlur(6)), 0.85), mask=mask)
    d = ImageDraw.Draw(img)
    text(d, "comfee", -214, 35.5, 5.5, (70, 70, 72))
    # Display glass with its digits.
    cx, cy, r = DISPLAY
    d.ellipse(box(cx - r - 3.5, cy - r - 3.5, cx + r + 3.5, cy + r + 3.5), fill=(60, 60, 60))
    d.ellipse(box(cx - r, cy - r, cx + r, cy + r), fill=(6, 6, 9))
    digits = rng.choice(["0:00", "0:00", "0:30", "1:00", "12:45", "", "8:88", "2:15"])
    text(d, digits, cx, cy, 9.0, (40, 130, 255))
    for row, words in enumerate(
        ("A1 POPCORN     A2 POTATO     A3 PIZZA", "A4 VEGETABLE   A5 BEVERAGE   A6 DINNER PLATE")
    ):
        text(d, words, 3.5, -91 + 5.4 * row, 1.7, (ink + 70,) * 3)
    text(d, "WGT./TIME/MENU", 1.3, -78, 2.6, (ink,) * 3)
    text(d, "-", -21.5, -67, 3.5, (ink,) * 3)
    text(d, "+", 23.5, -67, 3.5, (ink,) * 3)
    d.ellipse(box(KNOB[0] - 18.6, KNOB[1] - 18.6, KNOB[0] + 18.6, KNOB[1] + 18.6), fill=(base - 55,) * 3)
    buttons = []
    if kind == "comfee":
        pitch = rng.uniform(0.955, 1.015)  # 19.0 to 20.2 mm, the spread of the detector's own measurements
        row = rng.uniform(-0.6, 0.6)
        buttons = [(x * pitch + rng.uniform(-0.25, 0.25), y * pitch + (row if y > 5 else 0)) for x, y in BUTTONS]
        jx, jy = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)  # the print is not exactly on the buttons
        b = buttons
        text(d, "MICRO.", b[0][0] + jx, b[0][1] - 12.6 + jy, 2.5, (ink,) * 3)
        text(d, "DEFROST", b[1][0] + jx, b[1][1] - 12.6 + jy, 2.5, (ink,) * 3)
        text(d, "TIMER/", b[2][0] + jx, b[2][1] - 17.4 + jy, 2.5, (ink,) * 3)
        text(d, "CLOCK", b[2][0] + jx, b[2][1] - 12.4 + jy, 2.5, (ink,) * 3)
        text(d, "3SEC.", b[2][0] + 2.5 + jx, b[2][1] + 10.4 + jy, 1.7, (ink + 60,) * 3)
        text(d, "STOP", b[3][0] + jx, b[3][1] + 11.4 + jy, 2.5, (ink,) * 3)
        text(d, "ECO", b[3][0] + jx, b[3][1] + 16.4 + jy, 2.5, (ink,) * 3)
        text(d, "START", b[4][0] + jx, b[4][1] + 11.4 + jy, 2.5, (ink,) * 3)
        text(d, "+30SEC.", b[4][0] + jx, b[4][1] + 16.4 + jy, 2.5, (ink,) * 3)
    elif kind == "grid":  # another oven's flat membrane keypad
        for i in range(4):
            for j in range(3):
                x, y = -20 + 20 * j, -12 + 14 * i
                d.rounded_rectangle(
                    box(x - 8, y - 5, x + 8, y + 5),
                    radius=12,
                    outline=(ink,) * 3,
                    width=5,
                    fill=(base - rng.randint(0, 40),) * 3,
                )
                text(d, rng.choice("0123456789"), x, y, 4.0, (ink,) * 3)
    elif kind == "row":  # a row of printed spots with labels, no buttons
        for j in range(4):
            x = -24 + 16 * j
            d.ellipse(box(x - 4, 0, x + 4, 8), outline=(ink,) * 3, width=6)
            text(d, rng.choice(["POWER", "TIME", "CLOCK", "AUTO", "STOP", "START"]), x, 14, 2.2, (ink,) * 3)
    if kind in ("comfee", "blank"):
        x, y, w, h = BAR
        d.rounded_rectangle(
            box(x - w / 2 - 0.6, y - h / 2 - 0.6, x + w / 2 + 0.6, y + h / 2 + 0.9), radius=40, fill=(base - 70,) * 3
        )
        d.rounded_rectangle(box(x - w / 2, y - h / 2, x + w / 2, y + h / 2), radius=36, fill=(min(255, base + 12),) * 3)
        text(d, "DOOR OPEN", x + 2, y + 7.4, 2.1, (ink,) * 3)
    grain = np.random.default_rng(index).normal(0, 1.6, (SIZE[1], SIZE[0], 1))
    out = np.clip(np.asarray(img, np.float32) + grain, 0, 255).astype(np.uint8)
    Image.fromarray(out).filter(ImageFilter.GaussianBlur(0.7)).save(OUT / f"T_Face{index}.png")
    return dict(kind=kind, buttons=buttons)


def room(index):
    """What a chrome dome sees: a lat-long picture of a room, bright ceiling lights at the top."""
    rng = np.random.default_rng(900 + index)
    h, w = 256, 512
    wall = rng.uniform(0.35, 1.4) * np.array([rng.uniform(0.85, 1.1), rng.uniform(0.9, 1.05), 1.0])
    img = np.ones((h, w, 3), np.float32) * wall
    rows = np.linspace(0, 1, h)[:, None, None]
    img *= 1.3 - 1.15 * rows**1.5  # lighter towards the ceiling, a dark floor
    for _ in range(rng.integers(2, 9)):  # ceiling lights and windows
        x, y = rng.integers(0, w), rng.integers(0, int(h * 0.45))
        cv2.rectangle(
            img,
            (int(x), int(y)),
            (int(x + rng.integers(8, 70)), int(y + rng.integers(4, 24))),
            [float(rng.uniform(2.5, 9.0))] * 3,
            -1,
        )
    for _ in range(rng.integers(3, 12)):  # doors, furniture, people
        x, y = rng.integers(0, w), rng.integers(int(h * 0.3), h)
        shade = float(rng.uniform(0.02, 1.1))
        cv2.rectangle(
            img,
            (int(x), int(y)),
            (int(x + rng.integers(10, 120)), int(y + rng.integers(10, 90))),
            [shade * float(rng.uniform(0.7, 1.2)), shade, shade * float(rng.uniform(0.7, 1.2))],
            -1,
        )
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), float(rng.uniform(0.6, 3.5)))
    for _ in range(rng.integers(3, 14)):  # lamps and glints: the specks on the real domes
        x, y = int(rng.integers(0, w)), int(rng.integers(0, int(h * 0.6)))
        cv2.circle(img, (x, y), int(rng.integers(1, 5)), [float(rng.uniform(4, 9))] * 3, -1)
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    # 8-bit sRGB of radiance / 9: render.py's Gain gives the scale back, lights stay above white.
    lin = np.clip(img / 9.0, 0, 1)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    cv2.imwrite(str(OUT / f"T_Env{index}.png"), (srgb * 255).astype(np.uint8))


def surroundings():
    rng = random.Random(72391)
    for n in range(4):
        tile = Image.new("RGB", (512, 512), tuple(rng.randint(95, 140) for _ in range(3)))
        d = ImageDraw.Draw(tile)
        hgt, wid = rng.choice([(24, 64), (32, 64), (64, 64), (16, 48)])
        for row, y in enumerate(range(0, 512, hgt)):
            for x in range(-(wid // 2) * (row % 2), 512, wid):
                t = rng.randint(120, 215)
                d.rectangle(
                    (x + 1, y + 1, x + wid - 2, y + hgt - 2), fill=(t, t - rng.randint(0, 8), t - rng.randint(0, 16))
                )
        tile.save(OUT / f"T_Tile{n}.png")
        tone = np.array([rng.randint(110, 215), rng.randint(90, 180), rng.randint(60, 150)], np.float32)
        streak = cv2.GaussianBlur(
            np.random.default_rng(n).normal(0, 1, (512, 512)).astype(np.float32), (0, 0), 1.0, sigmaY=40
        )
        wood = np.clip(tone + 260 * streak[:, :, None], 0, 255).astype(np.uint8)
        Image.fromarray(wood).save(OUT / f"T_Wood{n}.png")
    noise = cv2.GaussianBlur(np.random.default_rng(5).uniform(0, 1, (256, 512, 1)).astype(np.float32), (0, 0), 9)
    noise = (noise - noise.min()) / (noise.max() - noise.min())
    cv2.imwrite(str(OUT / "T_Noise.png"), (np.repeat(noise[:, :, None], 3, axis=2) * 255).astype(np.uint8))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    faces = [face(i, kind) for i, kind in enumerate(KINDS)]
    (OUT / "faces.json").write_text(json.dumps(dict(face=FACE, faces=faces), indent=1))
    for i in range(24):
        room(i)
    surroundings()
