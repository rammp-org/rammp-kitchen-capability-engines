"""Lathe the container parts in Unreal centimeters, with the table at z=0."""

from math import cos, pi, sin
from pathlib import Path

PROFILES = {
    "Jar": [
        (0, 0),
        (4.7, 0),
        (5.0, 0.3),
        (5.35, 5.4),
        (5.50, 8.4),
        (5.48, 8.65),
        (5.23, 8.65),
        (5.20, 8.4),
        (4.75, 0.36),
        (0, 0.36),
    ],
    "Brim": [(5.33, 5.1), (8.37, 5.1), (8.43, 5.16), (8.43, 5.44), (8.37, 5.5), (5.33, 5.5), (5.33, 5.1)],
    "Sleeve": [
        (4.2, 0.15),
        (4.95, 0.15),
        (5.35, 0.4),
        (5.60, 1.0),
        (6.33, 4.35),
        (6.65, 5.12),
        (5.35, 5.12),
        (5.25, 4.3),
        (4.8, 0.55),
        (4.2, 0.55),
        (4.2, 0.15),
    ],
    "Lid": [
        (0, 0),
        (5.40, 0),
        (5.68, 0.18),
        (5.70, 0.70),
        (5.56, 0.91),
        (5.23, 0.99),
        (3.1, 1.02),
        (2.85, 1.13),
        (2.72, 1.49),
        (2.49, 1.58),
        (0, 1.58),
    ],
}


def write_obj(path, profile, segments=128, fluted=False):
    lines = []
    for r, z in profile:
        for k in range(segments):
            angle = k * 2 * pi / segments
            groove = 0.13 * cos(24 * angle) * sin(pi * z / 5.2) if fluted and r > 5.3 else 0.0
            radius = r + groove
            lines.append(f"v {radius*cos(angle):.7f} {-radius*sin(angle):.7f} {z:.7f}")
    lines.append("s 1")
    for j in range(len(profile) - 1):
        for k in range(segments):
            a = j * segments + k + 1
            b = j * segments + (k + 1) % segments + 1
            lines.append(f"f {a} {a+segments} {b+segments} {b}")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    for part, profile in PROFILES.items():
        write_obj(Path(__file__).parent / f"{part}.obj", profile, fluted=part == "Sleeve")
