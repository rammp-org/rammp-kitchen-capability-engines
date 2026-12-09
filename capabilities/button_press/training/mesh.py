"""Lathe the Comfee front's 3D parts as OBJ, in Unreal centimetres, axis +z.

The flat face (labels, window, display glass) is a texture (textures.py). These are the parts
that stand off it. Dome profiles are unit radius and unit height: render.py scales each to the
frame's dome radius and height, so one profile covers a range of shapes.
"""

from math import cos, pi, sin, sqrt
from pathlib import Path

STEPS = 20
RADII = [i / STEPS for i in range(STEPS + 1)]
PROFILES = {
    # Button domes, apex (0, 1) to edge (1, 0).
    "DomeCap": [(r, 1 - r * r) for r in RADII],  # shallow spherical cap
    "DomeHalf": [(r, sqrt(max(0.0, 1 - r * r))) for r in RADII],  # half sphere
    "DomeFlat": [(r, 1.0 if r < 0.6 else 0.5 + 0.5 * cos(pi * (r - 0.6) / 0.4)) for r in RADII],  # flat, rolled edge
    "DomeCone": [(r, 1 - r**1.3) for r in RADII],
    "DomeBull": [(r, (1 - r**4) ** 0.5) for r in RADII],  # flat middle, steep edge
    "Disc": [(0, 0), (1, 0)],  # the dark gap and the recess round a button, scaled per frame
    "KnobBezel": [(1.46, 0), (1.77, 0), (1.77, 0.35), (1.62, 0.5), (1.46, 0.5)],
    "KnobCap": [(0, 1.5), (1.3, 1.5), (1.42, 1.44), (1.46, 1.3), (1.46, 0)],
    "DisplayBezel": [(2.44, 0), (2.44, 0.25), (2.6, 0.32), (2.75, 0.25), (2.75, 0)],
    # The door handle stands on z: chrome ends, a black grip with grooves every 2.35 cm.
    "HandleEnd": [(0, -0.75), (0.5, -0.7), (0.8, -0.4), (0.85, 0), (0.85, 0.9), (0.8, 1.3), (0.5, 1.6), (0, 1.65)],
}
GRIP = (-2.0, 12.1)  # cm above DEFROST's height


def grip_profile():
    points, z = [(0, GRIP[0])], GRIP[0]
    while z < GRIP[1]:
        top = min(z + 2.2, GRIP[1])
        points += [(0.85, z), (0.85, top)]
        if top < GRIP[1]:
            points += [(0.74, top + 0.03), (0.74, top + 0.12)]
        z = top + 0.15
    return [*points, (0, GRIP[1])]


def write_obj(path, profile, segments=48):
    lines = []
    for r, z in profile:
        for k in range(segments):
            angle = k * 2 * pi / segments
            lines.append(f"v {r * cos(angle):.7f} {-r * sin(angle):.7f} {z:.7f}")
    lines.append("s 1")
    for j in range(len(profile) - 1):
        for k in range(segments):
            a = j * segments + k + 1
            b = j * segments + (k + 1) % segments + 1
            lines.append(f"f {a} {a + segments} {b + segments} {b}")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    out = Path(__file__).parent / "assets"
    out.mkdir(exist_ok=True)
    for part, profile in {**PROFILES, "HandleGrip": grip_profile()}.items():
        write_obj(out / f"{part}.obj", profile)
