"""Rotations and transforms (numpy): what shelf view and the fridge front need."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def axis_vector(spec: str) -> np.ndarray:
    """'+z' -> [0, 0, 1], '-x' -> [-1, 0, 0]. A bare 'z' means '+z'."""
    s = str(spec).strip().lower()
    if len(s) == 1:
        s = "+" + s
    if len(s) != 2 or s[0] not in "+-" or s[1] not in _AXIS_INDEX:
        raise ValueError(f"axis must look like '+z' or '-x', got {spec!r}")
    v = np.zeros(3)
    v[_AXIS_INDEX[s[1]]] = 1.0 if s[0] == "+" else -1.0
    return v


def quat_to_matrix(q_xyzw: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in q_xyzw)
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        raise ValueError("zero-norm quaternion")
    s = 2.0 / n
    return np.array(
        [
            [1.0 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1.0 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1.0 - s * (x * x + y * y)],
        ]
    )


def matrix_to_quat(r: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (x, y, z, w) with w >= 0 (Shepperd)."""
    m = np.asarray(r, dtype=float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = [
            (m[2, 1] - m[1, 2]) / s,
            (m[0, 2] - m[2, 0]) / s,
            (m[1, 0] - m[0, 1]) / s,
            0.25 * s,
        ]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [
            0.25 * s,
            (m[0, 1] + m[1, 0]) / s,
            (m[0, 2] + m[2, 0]) / s,
            (m[2, 1] - m[1, 2]) / s,
        ]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [
            (m[0, 1] + m[1, 0]) / s,
            0.25 * s,
            (m[1, 2] + m[2, 1]) / s,
            (m[0, 2] - m[2, 0]) / s,
        ]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [
            (m[0, 2] + m[2, 0]) / s,
            (m[1, 2] + m[2, 1]) / s,
            0.25 * s,
            (m[1, 0] - m[0, 1]) / s,
        ]
    qa = np.array(q)
    qa /= np.linalg.norm(qa)
    return -qa if qa[3] < 0.0 else qa


def detector_rotation(normal: Sequence[float], up: Sequence[float]) -> np.ndarray:
    """The plane detector's (and fridge_front_frame's) axes for a face with this normal: z =
    normal, y = world DOWN projected into the face, x = y cross z (right, as seen from the robot).
    """
    z = np.asarray(normal, dtype=float)
    z = z / np.linalg.norm(z)
    down = -np.asarray(up, dtype=float)
    down = down / np.linalg.norm(down)
    y = down - float(down @ z) * z
    if float(np.linalg.norm(y)) < 1e-3:
        raise ValueError("plane is horizontal; no 'down' direction on its face")
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    x = x / np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def make_transform(r: np.ndarray, p: Sequence[float]) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = r
    t[:3, 3] = np.asarray(p, dtype=float)
    return t


def transform_from_pq(p: Sequence[float], q_xyzw: Sequence[float]) -> np.ndarray:
    return make_transform(quat_to_matrix(q_xyzw), p)


def invert_transform(t: np.ndarray) -> np.ndarray:
    r_t = t[:3, :3].T
    return make_transform(r_t, -r_t @ t[:3, 3])
