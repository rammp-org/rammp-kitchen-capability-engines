"""Guided parking's camera overlay: where the handle should be, drawn on the camera's live image.

While the driver makes a guided step, the open's camera (the wrist camera at the look pose, which rides on the chair)
shows the handle where it is; the overlay adds a ghost handle where the open wants it (the parking target: handle
position and height, the bar vertical), so the driver lines the real handle up with the ghost. The handle as the
guidance estimates it now (the last look, carried along by the chair's odometry) is drawn thinner, so the driver sees
the two converge even where the real handle is hard to see.
"""

import numpy as np
from capability_engine import Cancelled

TARGET_BGR = (80, 220, 80)  # the ghost: where the handle should be
ESTIMATE_BGR = (0, 200, 255)  # where the guidance thinks it is now
SAMPLES = 24  # points along each bar


def bar(centre, length):
    """Points (SAMPLES, 3) along a vertical handle bar of `length` (m) centred on `centre` (arm_mount)."""
    centre = np.asarray(centre, float)
    return centre + np.linspace(-length / 2, length / 2, SAMPLES)[:, None] * np.array([0.0, 0.0, 1.0])


def project(points, K, base_T_cam):
    """Pixels (N, 2) of arm_mount `points` (N, 3) in a camera with intrinsics `K` posed at `base_T_cam` (4x4, the camera
    in arm_mount); NaN for a point behind the camera."""
    cam_T_base = np.linalg.inv(np.asarray(base_T_cam, float))
    p = np.asarray(points, float) @ cam_T_base[:3, :3].T + cam_T_base[:3, 3]
    uv = np.full((len(p), 2), np.nan)
    front = p[:, 2] > 0.05
    q = p[front] @ np.asarray(K, float).T
    uv[front] = q[:, :2] / q[:, 2:3]
    return uv


def draw(bgr, K, base_T_cam, target, estimate=None, length=0.25):
    """A copy of camera image `bgr` with the ghost handle at `target` (arm_mount centre of the bar) and, if given, the
    estimated handle at `estimate`."""
    out = np.ascontiguousarray(bgr).copy()
    for centre, colour, width in ((target, TARGET_BGR, 9), (estimate, ESTIMATE_BGR, 3)):
        if centre is not None:
            _polyline(out, project(bar(centre, length), K, base_T_cam), colour, width)
    return out


def _polyline(image, uv, colour, width):
    """Draw pixels `uv` (N, 2; NaN skipped) joined in order, `width` px thick, onto `image` in place."""
    uv = uv[np.isfinite(uv).all(axis=1)]
    if len(uv) < 2:
        return
    steps = [np.linspace(a, b, int(np.ceil(np.abs(b - a).max())) + 2) for a, b in zip(uv[:-1], uv[1:], strict=False)]
    points = np.round(np.vstack(steps)).astype(int)
    h, w = image.shape[:2]
    r = width // 2
    for du in range(-r, r + 1):
        for dv in range(-r, r + 1):
            u, v = points[:, 0] + du, points[:, 1] + dv
            keep = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            image[v[keep], u[keep]] = colour


class Throttle:
    """Calls `fn` at most once every `period_s`, a failure logged once and then skipped (the overlay never stops a
    guidance step)."""

    def __init__(self, fn, period_s, clock, warn):
        self.fn, self.period_s, self.clock, self.warn = fn, period_s, clock, warn
        self.last, self.warned = -np.inf, False

    def __call__(self, *args):
        now = self.clock()
        if now - self.last < self.period_s:
            return
        self.last = now
        try:
            self.fn(*args)
        except Cancelled:  # camera.grab's checkpoint: the cancel goes through now, not a step later
            raise
        except Exception as error:  # noqa: BLE001 -- a lost frame or a UI hiccup: the guidance goes on
            if not self.warned:
                self.warned = True
                self.warn(f"guidance overlay: {error!r} (further failures not logged)")
