"""The fridge's interior as a box fitted to the wrist camera's depth, from above.

What is assumed of the fridge is its shape, not its size: the walls are upright, the two side walls
parallel, the back wall square to them. What is fitted, in arm.frame (gravity-aligned, so "from
above" is its xy plane):

  yaw     of the back wall's normal (INTO the fridge) about up
  back    the back wall's inner face, as its centre between the side walls
  width   between the side walls' inner faces

Every depth pixel is a ray from the camera to the surface it ended on. A box is scored by what the
rays say of it (score()): a ray that ends on one of its walls supports it (on a side wall,
loosely when it meets the wall too flat to measure it); a ray that crosses one
of its walls and ends well beyond says the wall is not there (a wall is opaque); a surface in the
back wall's plane that carries on past a side wall says the "back wall" is a wider surface (a
cabinet's face, the room's wall). The gripper is cut out of the image (rays()).

The first frame is searched over a grid (cold_start(): the score has several peaks, a filter alone
would settle on the nearest), round the run's front when there is one. Each frame after it updates
a small bank of filters (WallFilter: an iterated information filter on [yaw, back, left, right]
about a pivot at the fridge), started on the best modes with several widths. CavityTracker reports
the one the rays have supported best over the run.

What one view can and cannot tell (measured on the 12-09 float demos and the demo twin):

  - the back wall's depth: any view that sees a stretch of it (from 1.1 m, within 1-4 mm of what
    the close views say)
  - its yaw: the stereo depth's error grows with the square of the range and is the same from
    frame to frame of one view (11 mm rms on the back wall from 1.1 m, 2 mm from 0.5 m), so the
    view from home reads the yaw 4 deg off and a close view to 0.5 deg. The filter weighs a ray
    by its range (SIGMA_AT_M), counts a wall as N_EFF independent rays a view however many pixels
    it covers, and counts a frame by how far the camera has moved since the last one it used
    (VIEW_STEP_M): its spreads are then about what the 12-09 frames show. Frames of a view it
    already has are not used at all, so a still arm costs nothing
  - a side wall: only rays that meet it at SIDE_MIN_INCIDENCE_DEG or more, over 8 cm of its depth.
    The wrist's stereo depth puts a wall seen at a grazing angle 15-35 mm inside where it is
    (12-09, 4-20 deg from about 1 m; within 1.5 mm at 20-30 deg from 0.35-0.5 m), so the view from
    home measures no side wall: the width and the centre across come from a view close in, or from
    well to one side. A pan about the camera's own centre adds nothing.
  - Cavity.walls says which of them the answer stands on; Cavity.pinned is both.

Pure numpy: no ROS, no arm. Nothing here moves anything.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

SIGMA_M = 0.006  # the depth noise a wall's support is weighed with (score())
SIGMA_GRAZING_M = 0.02  # ... and a grazing ray's side-wall support (score())
SIGMA_NEAR_M = 0.003  # the filter's: a ray's depth noise within SIGMA_AT_M ...
SIGMA_AT_M = 0.5  # ... and growing with the square of the range beyond it
N_EFF = 6  # independent rays a wall is worth in one view: the depth's error is patchy, not white
VIEW_STEP_M = 0.03  # camera travel that makes a frame a new view (a turn counts at TURN_ARM_M)
TURN_ARM_M = 0.5
VIEW_MIN = 0.2  # a frame less new than this fraction of a view is not used
LAG_S = 0.15  # a moving camera's pose is taken as wrong by its speed times this (12-09's
# recordings: frames taken at 0.085 m/s put the back wall 10-15 mm deep; the robot's own TF at
# the frame's stamp may do better, which the shadow's record will show)
SIDE_REACH_M = 0.33  # side walls are looked for this far in front of the back wall, no farther
SIDE_MIN_INCIDENCE_DEG = 20.0  # a ray meeting a side wall flatter than this does not measure it
_STEEP = float(np.tan(np.radians(SIDE_MIN_INCIDENCE_DEG)))
GRIPPER_Z_M = 0.26  # nearer than this along the optical axis is the gripper, not the fridge
KEEP_ROWS = 0.9  # the image's bottom tenth is the fingers
MAX_RANGE_M = 2.0
MIN_POINTS = 300  # fewer rays than this in a frame: no update
WIDTHS_M = (0.33, 0.37, 0.41)  # the bank's starting widths; the filter moves each to what it sees
FORGET = 0.98  # per audit: a filter's evidence is what the rays said of it over the run
CONTRADICTED = 0.5  # crossings per supporting ray above which a frame contradicts the box
CONTRADICTED_FRAMES = 4  # that many audits in a row: the box is wrong (the chair moved), restart
SHORT_M = 0.05
HIDDEN = 6.0  # rays ending short of the back wall per ray on it above which the wall is hidden
RECHECK_EVERY = 5  # frames of a view it already has between checks of the box against them
SEED_REACH_M = 0.30  # a seeded cold start looks this far round the seed
SEED_YAW_DEG = 8.0
MIN_BACK_SUPPORT = 60.0  # a cold-start mode needs this much of a back wall (weighted rays)


def rays(depth_m, K, T_S_cam, step: int = 6):
    """(points (n, 2), cameras (n, 2)): where the depth image's rays end and start, from above in
    arm.frame. Every `step`th pixel, the gripper and invalid depth left out."""
    depth_m = np.asarray(depth_m)
    T = np.asarray(T_S_cam, dtype=float)
    h, w = depth_m.shape
    r0 = step // 2
    rows = slice(r0, int(h * KEEP_ROWS), step)
    v, u = np.mgrid[rows, r0:w:step]
    z = depth_m[rows, r0::step].astype(float)
    ok = np.isfinite(z) & (z > GRIPPER_Z_M) & (z < MAX_RANGE_M)
    z, u, v = z[ok], u[ok], v[ok]
    cam = np.stack([(u - K[0][2]) / K[0][0] * z, (v - K[1][2]) / K[1][1] * z, z], axis=-1)
    pts = cam @ T[:3, :3].T + T[:3, 3]
    return pts[:, :2], np.repeat(T[None, :2, 3], len(pts), axis=0)


def _to_box(xy, yaw):
    """xy (n, 2) as (along the normal, to its left) columns (n, 1)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return (xy[:, 0] * c + xy[:, 1] * s)[:, None], (-xy[:, 0] * s + xy[:, 1] * c)[:, None]


def _side_support(off, beside, steep):
    """Rays ending `off` from a side wall's line, per box: a steep one counts when it is on the
    line; a grazing one, whose depth is 15-35 mm out, counts half when it is within a few cm (it
    cannot place the wall, but it says there is one: a back wall stands between walls, a patch
    of cabinet face does not)."""
    sharp = np.exp(-0.5 * (off / SIGMA_M) ** 2) * steep
    loose = 0.5 * np.exp(-0.5 * (off / SIGMA_GRAZING_M) ** 2) * ~steep
    return ((sharp + loose) * beside).sum(0)


def score(pts, cams, yaw, backs, centres, width, parts: bool = False):
    """What the rays say of the boxes with their back wall at each of `backs` (along the normal)
    and centred at each of `centres` (to its left), at one yaw and width: an array (len(backs),
    len(centres)), higher is better. parts: also, per back, (back, left, right, crossings, spill)
    summed over the rays."""
    px, py = _to_box(pts, yaw)
    cx, cy = _to_box(cams, yaw)
    centres = np.asarray(centres, dtype=float)[None, :]
    yl, yr = centres + width / 2.0, centres - width / 2.0
    dx, dy = px - cx, py - cy
    steep = np.abs(dy) > _STEEP * np.abs(dx)
    out = np.zeros((len(backs), centres.shape[1]))
    comps = []
    for i, xb in enumerate(backs):
        xa = xb - SIDE_REACH_M
        back = (np.exp(-0.5 * ((px - xb) / SIGMA_M) ** 2) * ((py > yr) & (py < yl))).sum(0)
        beside = (px > xa) & (px < xb + 0.01)
        left = _side_support(py - yl, beside, steep)
        right = _side_support(py - yr, beside, steep)
        with np.errstate(divide="ignore", invalid="ignore"):
            # a ray crosses a wall when its segment meets the wall and ends 3 sigma beyond it
            t = (xb - cx) / dx
            y_at = cy + t * dy
            through = (t > 0) & (t < 1) & (y_at > yr) & (y_at < yl) & ((px - xb) > 3 * SIGMA_M)
            for wall in (yl, yr):
                t = (wall - cy) / dy
                x_at = cx + t * dx
                through = through | (
                    (t > 0)
                    & (t < 1)
                    & (x_at > xa)
                    & (x_at < xb)
                    & (np.abs(py - wall) > 3 * SIGMA_M)
                )
        crossings = through.sum(0)
        past_left = (py > yl + 0.02) & (py < yl + 0.12)
        past_right = (py < yr - 0.02) & (py > yr - 0.12)
        spill = ((np.abs(px - xb) < 2 * SIGMA_M) & (past_left | past_right)).sum(0)
        out[i] = (
            back
            + 2.0 * np.minimum(left, 400)
            + 2.0 * np.minimum(right, 400)
            - 2.0 * crossings
            - 2.0 * spill
        )
        comps.append((back, left, right, crossings, spill))
    return (out, comps) if parts else out


def _to_frame(yaw, xb, yc):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([xb * c - yc * s, xb * s + yc * c])


def cold_start(pts, cams, width: float = 0.37, seed=None, n_modes: int = 3):
    """Up to `n_modes` distinct boxes the rays support, best first: dicts of yaw (rad), p (the
    back wall's centre, xy), score. seed (x, y, yaw rad): look only SEED_REACH_M and SEED_YAW_DEG
    round it (the run's front moved back by the fridge's depth); None: everywhere in view
    (several times slower)."""
    if seed is None:
        yaws = np.radians(np.arange(-14.0, 14.1, 2.0))
    else:
        yaws = float(seed[2]) + np.radians(np.arange(-SEED_YAW_DEG, SEED_YAW_DEG + 0.1, 2.0))
    cands = []
    for yaw in yaws:
        c, s = np.cos(yaw), np.sin(yaw)
        if seed is None:
            x_range, y_range = (0.3, 2.1), (-0.7, 0.7)
        else:
            xs, ys = seed[0] * c + seed[1] * s, -seed[0] * s + seed[1] * c
            x_range = (xs - SEED_REACH_M, xs + SEED_REACH_M)
            y_range = (ys - SEED_REACH_M, ys + SEED_REACH_M)
        along = pts[:, 0] * c + pts[:, 1] * s
        hist, edges = np.histogram(
            along, bins=int(round((x_range[1] - x_range[0]) / 0.005)), range=x_range
        )
        smooth = np.convolve(hist, np.ones(3), "same")
        peaks = [
            k
            for k in range(2, len(hist) - 2)
            if smooth[k] >= 30 and smooth[k] == smooth[k - 2 : k + 3].max()
        ]
        peaks = sorted(peaks, key=lambda k: -smooth[k])[:4]
        if not peaks:
            continue
        backs = [edges[k] + 0.0025 for k in peaks]
        centres = np.arange(y_range[0], y_range[1], 0.01)
        S, comps = score(pts, cams, yaw, backs, centres, width, parts=True)
        for i, xb in enumerate(backs):
            j = int(np.argmax(S[i]))
            if comps[i][0][j] >= MIN_BACK_SUPPORT:
                cands.append((float(S[i, j]), float(yaw), float(xb), float(centres[j])))
    cands.sort(reverse=True)
    modes = []
    for sc, yaw, xb, yc in cands:
        p = _to_frame(yaw, xb, yc)
        if all(np.linalg.norm(p - m["p"]) > 0.07 for m in modes):
            modes.append({"score": sc, "yaw": yaw, "p": p})
        if len(modes) >= n_modes:
            break
    for m in modes:  # two passes of a finer grid round each
        yaw = m["yaw"]
        (xb,), (yc,) = _to_box(m["p"][None], yaw)
        xb, yc = float(xb[0]), float(yc[0])
        for sy, sx, sa in ((0.006, 0.005, 1.0), (0.003, 0.0025, 0.5)):
            best = None
            for a in yaw + np.radians(sa) * np.arange(-2, 3):
                # the grid is about the box's own centre, so a step in yaw keeps it in place
                (xa,), (ya,) = _to_box(_to_frame(yaw, xb, yc)[None], a)
                backs = float(xa[0]) + sx * np.arange(-2, 3)
                centres = float(ya[0]) + sy * np.arange(-3, 4)
                S = score(pts, cams, a, backs, centres, width)
                i, j = np.unravel_index(np.argmax(S), S.shape)
                if best is None or S[i, j] > best[0]:
                    best = (float(S[i, j]), float(a), float(backs[i]), float(centres[j]))
            m["score"], a, xb_new, yc_new = best
            p = _to_frame(a, xb_new, yc_new)
            yaw = a
            (xb,), (yc,) = _to_box(p[None], yaw)
            xb, yc = float(xb[0]), float(yc[0])
        m["yaw"], m["p"] = yaw, _to_frame(yaw, xb, yc)
    return modes


class WallFilter:
    """An iterated information filter on [yaw, back, left wall, right wall] in the frame of a
    pivot at the fridge (so yaw and position do not trade against each other over a long arm).
    A wall is updated only by a frame that sees 40 rays on it, spread over 8 cm of its depth for
    a side wall and meeting it at SIDE_MIN_INCIDENCE_DEG or more. Between frames the box may have
    moved (the chair), which shifts both side walls together: while a side wall is out of view the
    centre across grows less certain; the width, once measured, stays."""

    def __init__(self, yaw: float, pivot, width: float):
        self.pivot = np.asarray(pivot, dtype=float)
        self.th = np.array([yaw, 0.0, width / 2.0, -width / 2.0])
        self.width0 = float(width)
        self.info = np.diag(1.0 / np.array([np.radians(4.0), 0.03, 0.05, 0.05]) ** 2)
        self.seen = {"back": 0, "left": 0, "right": 0}
        self.last = {}
        self.evidence = 0.0

    def _in_box(self, pts):
        c, s = np.cos(self.th[0]), np.sin(self.th[0])
        q = pts - self.pivot
        return q[:, 0] * c + q[:, 1] * s, -q[:, 0] * s + q[:, 1] * c

    def update(self, pts, cams, weight: float = 1.0, pose_sigma: float = 0.0) -> dict:
        """One frame's rays, counted as `weight` of a view, the camera's pose uncertain by
        `pose_sigma` (m). Returns {wall: rays used}."""
        both = "left" in self.last and "right" in self.last
        across, width = (2e-4 if both else 1e-3), 5e-5  # m per frame
        Q = np.diag(np.array([np.radians(0.03), 2e-4, 0.0, 0.0]) ** 2)
        Q[2:, 2:] = across**2 * np.ones((2, 2)) + width**2 * np.array([[1.0, -1.0], [-1.0, 1.0]])
        self.info = np.linalg.inv(np.linalg.inv(self.info) + Q)
        used = {}
        for it in range(2):
            _, xb, yl, yr = self.th
            xf, yf = self._in_box(pts)
            cxf, cyf = self._in_box(cams)
            steep = np.abs(yf - cyf) > _STEEP * np.abs(xf - cxf)
            far = np.maximum(1.0, np.hypot(xf - cxf, yf - cyf) / SIGMA_AT_M) ** 2
            sd = np.sqrt(np.diag(np.linalg.inv(self.info)))
            rows = []

            def add(mask, r, J, scale, name, span_of=None, rows=rows, far=far):
                n = int(mask.sum())
                if n < 40:
                    return
                if span_of is not None:
                    lo, hi = np.percentile(span_of[mask], (5, 95))
                    if hi - lo < 0.08:
                        return
                r, J = r[mask], J[mask]
                sigma = np.hypot(scale * SIGMA_NEAR_M * far[mask], pose_sigma)
                huber = np.minimum(1.0, 1.5 * sigma / np.maximum(np.abs(r), 1e-9))
                rows.append((J, r, huber / sigma**2 * weight * min(1.0, N_EFF / n)))
                used[name] = n

            def gate(k, name, sd=sd):
                return max(0.035 if self.seen[name] < 5 else 0.012, min(0.05, 3 * sd[k]))

            z, o = np.zeros(len(xf)), np.ones(len(xf))
            on_back = np.abs(xf - xb) < np.maximum(
                max(0.012, min(0.03, 3 * sd[1])), 2.5 * SIGMA_NEAR_M * far
            )
            between = (yf < yl - 0.015) & (yf > yr + 0.015)
            add(on_back & between, xf - xb, np.c_[yf, -o, z, z], 1.0, "back")
            beside = (xf > xb - 0.25) & (xf < xb - 0.02) & steep
            add(
                beside & (np.abs(yf - yl) < gate(2, "left")),
                yf - yl,
                np.c_[-xf, z, -o, z],
                1.3,
                "left",
                xf,
            )
            add(
                beside & (np.abs(yf - yr) < gate(3, "right")),
                yf - yr,
                np.c_[-xf, z, z, -o],
                1.3,
                "right",
                xf,
            )
            if not rows:
                break
            J = np.concatenate([a for a, _, _ in rows])
            r = np.concatenate([b for _, b, _ in rows])
            w = np.concatenate([c for _, _, c in rows])
            info = self.info + (J * w[:, None]).T @ J
            self.th = self.th - np.linalg.solve(info, (J * w[:, None]).T @ r)
            if it == 1:
                self.info = info
        for name in used:
            self.seen[name] += 1
        self.last = used
        return used

    def walls_measured(self) -> int:
        return int(self.seen["left"] >= 2) + int(self.seen["right"] >= 2)

    def box(self):
        """(yaw rad, the back wall's centre xy, width) in arm.frame."""
        yaw, xb, yl, yr = self.th
        c, s = np.cos(yaw), np.sin(yaw)
        centre = self.pivot + xb * np.array([c, s]) + (yl + yr) / 2.0 * np.array([-s, c])
        return float(yaw), centre, float(yl - yr)

    def audit(self, pts, cams):
        """(score, {back, left, right, crossings, spill, short}) of the box as it stands. short:
        the rays that were on their way to the back wall and ended over SHORT_M before it."""
        yaw, centre, width = self.box()
        (xb,), (yc,) = _to_box(centre[None], yaw)
        xb, yc = float(xb[0]), float(yc[0])
        S, comps = score(pts, cams, yaw, [xb], [yc], width, parts=True)
        names = ("back", "left", "right", "crossings", "spill")
        out = {k: float(v[0]) for k, v in zip(names, comps[0], strict=True)}
        (px, py), (cx, cy) = _to_box(pts, yaw), _to_box(cams, yaw)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (xb - cx) / (px - cx)
            y_at = cy + t * (py - cy)
        short = (t > 1) & (np.abs(y_at - yc) < width / 2.0) & (xb - px > SHORT_M)
        out["short"] = float(short.sum())
        return float(S[0, 0]), out


@dataclass
class Cavity:
    """The fitted box. Lengths in m, angles in degrees, arm.frame."""

    yaw_deg: float  # of the normal into the fridge about up; 0 is arm.frame's +x
    back: tuple  # the back wall's inner face, at the centre between the side walls (x, y)
    width: float  # between the side walls' inner faces
    sd_yaw_deg: float
    sd_depth: float  # of the back wall along the normal
    sd_lateral: float  # of the centre across
    sd_width: float
    seen: dict  # frames that updated each wall
    walls: str  # what the centre across stands on: "both walls", "left wall", "right wall", "none"
    frames: int  # frames used
    views: float  # the camera travel they cover, in VIEW_STEP_M: what the spreads shrink with
    start_width: float  # the winning filter's starting width
    hidden: bool = False  # CavityTracker.hidden: the box is not what the camera sees now
    audit: dict = field(default_factory=dict)  # the last checked frame's rays on it

    @property
    def pinned(self) -> bool:
        """Both side walls and the yaw are measurements: seen steeply and near enough."""
        ok = self.walls == "both walls" and self.sd_width < 0.004 and self.sd_yaw_deg < 1.0
        return ok and not self.hidden

    @property
    def normal(self) -> np.ndarray:
        a = np.radians(self.yaw_deg)
        return np.array([np.cos(a), np.sin(a), 0.0])

    def to_json(self) -> dict:
        d = asdict(self)
        d["back"] = [round(float(v), 4) for v in self.back]
        for k in ("yaw_deg", "sd_yaw_deg"):
            d[k] = round(d[k], 3)
        for k in ("width", "sd_depth", "sd_lateral", "sd_width", "start_width"):
            d[k] = round(d[k], 4)
        d["audit"] = {k: round(v, 1) for k, v in self.audit.items()}
        d["pinned"] = self.pinned
        return d


def versus_front(cavity: Cavity, front: dict, inner_depth: float, inner_width: float) -> dict:
    """How far the run's front (its origin and normal, fridge_front.py's convention) and the
    configured sizes are from the fitted box: where the front's model puts the back wall
    (`inner_depth` behind the front, on its normal) against where the box has it.

      depth    + : the box's back wall is farther along the front's normal than the model's
      lateral  + : the box's centre is to the left of the front's (seen from the robot)
      yaw_deg  + : the box is turned anticlockwise from the front's normal, seen from above
      width    + : the box is wider than `inner_width`"""
    n = np.asarray(front["normal"], dtype=float)[:2]
    n = n / np.linalg.norm(n)
    left = np.array([-n[1], n[0]])
    d = np.asarray(cavity.back, dtype=float) - np.asarray(front["origin"], dtype=float)[:2]
    yaw = np.degrees(np.arctan2(n[1], n[0]))
    return {
        "depth": float(d @ n - inner_depth),
        "lateral": float(d @ left),
        "yaw_deg": float((cavity.yaw_deg - yaw + 180.0) % 360.0 - 180.0),
        "width": float(cavity.width - inner_width),
    }


def seed_from_front(front: dict, inner_depth: float):
    """(x, y, yaw rad) where the front's model puts the back wall's centre: cold_start's seed."""
    n = np.asarray(front["normal"], dtype=float)[:2]
    n = n / np.linalg.norm(n)
    p = np.asarray(front["origin"], dtype=float)[:2] + inner_depth * n
    return float(p[0]), float(p[1]), float(np.arctan2(n[1], n[0]))


def looks_in(T_S_cam, seed, max_angle_deg: float = 40.0) -> bool:
    """The camera is in front of the seeded back wall and looks toward it."""
    T = np.asarray(T_S_cam, dtype=float)
    to_wall = np.array([seed[0], seed[1]]) - T[:2, 3]
    dist = float(np.linalg.norm(to_wall))
    axis = T[:2, 2]
    level = float(np.linalg.norm(axis))
    if dist < 1e-6 or level < 1e-6:
        return False
    n = np.array([np.cos(seed[2]), np.sin(seed[2])])
    ahead = float(to_wall @ n) > GRIPPER_Z_M
    return ahead and float(axis @ to_wall) / (level * dist) > np.cos(np.radians(max_angle_deg))


class CavityTracker:
    """Frames in, the fitted box out. add() starts cold on the first frame that shows a back wall,
    then updates the bank; the answer is the filter that has measured the most side walls and,
    among those, the one the rays have supported best over the run (each audit's score, forgotten
    at FORGET per audit: a filter that was right while both walls were in view stays ahead when
    later frames show only the back wall). restarts counts the cold starts after the first: the
    box was contradicted CONTRADICTED_FRAMES audits in a row (rays through its walls: the fridge is
    farther or to one side of where it was. One that came nearer hides the box instead, as an
    item in the way does: that is flagged (hidden), not restarted on; the caller resets on what it
    knows of the chair, as cavity_shadow.py does on the run's front)."""

    def __init__(self, widths=WIDTHS_M, n_modes: int = 2, audit_every: int = 2, step: int = 6):
        self.widths, self.n_modes = tuple(widths), int(n_modes)
        self.audit_every, self.step = int(audit_every), int(step)
        self.bank: list[WallFilter] = []
        self.frames = 0
        self.restarts = 0
        self.views = 0.0  # camera travel the bank has been updated over, in VIEW_STEP_M
        self._best = 0
        self._bad = 0
        self._audit = {}
        self._view = None  # the camera's pose at the last frame used
        self._last = None  # (pose, stamp ns or None) of the last frame given
        self._repeats = 0
        # the last check found the back wall not where the box has it, with something nearer in
        # its place: an item or the hand in the way, or the fridge has come nearer (the chair)
        self.hidden = False

    def reset(self) -> None:
        self.bank, self.frames, self._best, self._bad, self._audit = [], 0, 0, 0, {}
        self.hidden = False
        self.views, self._view, self._last, self._repeats = 0.0, None, None, 0

    @staticmethod
    def _travel(T, T0) -> float:
        """How far the camera is from where it was at T0: its move plus its turn at TURN_ARM_M."""
        cos = float(np.clip(T[:3, 2] @ T0[:3, 2], -1.0, 1.0))
        return float(np.linalg.norm(T[:3, 3] - T0[:3, 3])) + TURN_ARM_M * float(np.arccos(cos))

    def add(self, depth_m, K, T_S_cam, seed=None, stamp_ns=None) -> Cavity | None:
        """One wrist depth frame (m) with its intrinsics and the camera's pose in arm.frame, and
        its stamp when there is one (the camera's speed: LAG_S). Returns the box as it stands, or
        None while there is none (too few rays, no back wall in view)."""
        T = np.asarray(T_S_cam, dtype=float)
        speed = 0.0
        if self._last is not None and stamp_ns is not None and self._last[1] is not None:
            dt = (int(stamp_ns) - self._last[1]) * 1e-9
            speed = self._travel(T, self._last[0]) / dt if dt > 1e-3 else 0.0
        self._last = (T, None if stamp_ns is None else int(stamp_ns))
        weight = 1.0 if self._view is None else min(1.0, self._travel(T, self._view) / VIEW_STEP_M)
        if self.bank and weight < VIEW_MIN:
            # the view it already has: nothing new to learn. Every RECHECK_EVERY such frames the
            # box is checked against the rays all the same: arm.frame rides on the chair, so a
            # chair that drove shows only in the depth
            self._repeats += 1
            if self._repeats % RECHECK_EVERY == 0:
                pts, cams = rays(depth_m, K, T_S_cam, 3 * self.step)
                if len(pts) >= MIN_POINTS // 9:
                    self._audit = self.bank[self._best].audit(pts, cams)[1]
                    self._check(self._audit)
            return self._restart_if_contradicted()
        pts, cams = rays(depth_m, K, T_S_cam, self.step)
        if len(pts) < MIN_POINTS:
            return self.cavity()
        if not self.bank:
            coarse = rays(depth_m, K, T_S_cam, 2 * self.step if seed is not None else 8)
            modes = cold_start(*coarse, seed=seed, n_modes=self.n_modes)
            if not modes:
                return None
            self.bank = [WallFilter(m["yaw"], m["p"], w) for m in modes for w in self.widths]
            self._best = len(self.widths) // 2
        for f in self.bank:
            f.update(pts, cams, weight, LAG_S * speed)
        self._view, self.views = T, self.views + weight
        if self.frames % self.audit_every == 0:
            sub = slice(None, None, 3)
            audits = [f.audit(pts[sub], cams[sub]) for f in self.bank]
            for f, (sc, _) in zip(self.bank, audits, strict=True):
                f.evidence = FORGET * f.evidence + weight * sc
            # a filter that has measured both side walls is ahead of one that has measured one: a
            # box too wide is contradicted by nothing (the true wall's rays end inside it)
            self._best = max(
                range(len(self.bank)),
                key=lambda k: (self.bank[k].walls_measured(), self.bank[k].evidence),
            )
            self._audit = audits[self._best][1]
            self._check(self._audit)
        self.frames += 1
        return self._restart_if_contradicted()

    def _check(self, audit: dict) -> None:
        support = audit["back"] + audit["left"] + audit["right"]
        bad = audit["crossings"] > CONTRADICTED * max(support, 20.0)
        self._bad = self._bad + 1 if bad else 0
        self.hidden = audit["short"] > HIDDEN * max(audit["back"], 5.0)

    def _restart_if_contradicted(self) -> Cavity | None:
        if self._bad < CONTRADICTED_FRAMES:
            return self.cavity()
        restarts = self.restarts + 1
        self.reset()
        self.restarts = restarts
        return None

    def cavity(self) -> Cavity | None:
        if not self.bank:
            return None
        f = self.bank[self._best]
        yaw, centre, width = f.box()
        P = np.linalg.inv(f.info)
        sd = np.sqrt(np.diag(P))
        left, right = f.seen["left"] >= 2, f.seen["right"] >= 2
        walls = (
            "both walls"
            if left and right
            else "left wall"
            if left
            else "right wall"
            if right
            else "none"
        )
        return Cavity(
            yaw_deg=float(np.degrees(yaw)),
            back=(float(centre[0]), float(centre[1])),
            width=width,
            sd_yaw_deg=float(np.degrees(sd[0])),
            sd_depth=float(sd[1]),
            sd_lateral=float(0.5 * np.sqrt(max(P[2, 2] + P[3, 3] + 2 * P[2, 3], 0.0))),
            sd_width=float(np.sqrt(max(P[2, 2] + P[3, 3] - 2 * P[2, 3], 0.0))),
            seen=dict(f.seen),
            walls=walls,
            frames=self.frames,
            views=round(self.views, 2),
            start_width=f.width0,
            hidden=self.hidden,
            audit=dict(self._audit),
        )
