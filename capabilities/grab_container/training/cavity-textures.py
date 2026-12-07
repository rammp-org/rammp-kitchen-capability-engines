"""Create generic warning, perforated panel and backsplash textures for set dressing."""

import random

from PIL import Image, ImageDraw

rng = random.Random(72391)
tile = Image.new("RGB", (512, 384), (120, 117, 111))
d = ImageDraw.Draw(tile)
for row, y in enumerate(range(0, 384, 24)):
    for x in range(-32 * (row % 2), 512, 64):
        t = rng.randint(121, 173)
        d.rectangle((x + 1, y + 1, x + 63, y + 22), fill=(t, t - 3, t - 8))
tile.save("T_CavityTile.png")
vent = Image.new("RGB", (256, 256), (198, 197, 190))
d = ImageDraw.Draw(vent)
for y in range(15, 248, 12):
    for x in range(13 + (y // 12 % 2) * 5, 249, 12):
        d.ellipse((x, y, x + 5, y + 5), fill=(55, 55, 53))
vent.save("T_CavityVent.png")
warn = Image.new("RGB", (512, 128), (226, 224, 211))
d = ImageDraw.Draw(warn)
d.rectangle((0, 0, 511, 32), fill=(151, 46, 25))
d.text((24, 6), "CAUTION  /  HOT SURFACES", fill="white", font_size=24)
for i, line in enumerate(("Use care when removing heated containers.", "Keep the opening clear during operation.")):
    d.text((24, 45 + i * 26), line, fill="black", font_size=18)
warn.save("T_CavityWarning.png")
