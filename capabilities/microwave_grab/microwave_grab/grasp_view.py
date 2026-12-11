"""Pick From Microwave's wrist camera on the UI: the container's outline, the planned grasp and cuRobo's plans, from
the look at the view pose until the gripper closes on the brim.

What is drawn (picklable layers, ramms_ui_tools' overlay feed; adapted from fridge_peering_mode's grab view, PR #212,
without its selection and scan line):

    outline   the brim's points the detection measured (rim_detection.brim_height, arm_mount), projected on every
              frame and drawn as their outline: the container's rim as the wrist camera saw it
    gripper   the 2F-85 at the planned grasp (palm, jaws and fingertips as boxes in the tool frame, the fingertips at
              the opening the take-out reaches in with), projected the same way
    target    a crosshair on the grasp point and an arrow from the pre-grasp to it (the line in)
    paths     every plan self.arm answers while the view watches it (watch_arm: plan_to_pose / plan_to_joints), as
              the door opens draw theirs (door_common's ui_view and ui_layers): the plan being checked as blue
              dashes marching from its start to its goal, a refused one as grey dashes fading out, the newest plan
              that worked solid blue (its tool path, FK at FK_SAMPLES of its joints) and the few before it thinner.
              A plan cuRobo found and our own checks then refused (refused(): the take-out's clearance check turning
              a stand-off down) is refused too: what stays blue is the route the take-out will run (it plans all its
              legs before it moves), never a stand-off it gave up. The plans made before the container was found
              (the move to the view pose) are dropped when it is. A path is drawn only beyond PATH_NEAR_M of the
              lens and inside the picture (every approach starts at the tool, just in front of the lens)
Every frame is projected with the wrist camera's pose at that frame's stamp (TF; the latest when the stamp's isn't in
yet), and the picture is turned by quarter turns so the image's up stays the world's up as the hand rolls to pinch the
brim. From the lift on nothing is drawn but the title: the container is in the hand. Read-only: nothing here changes
what is detected, planned or sent (a watched plan's answer goes back untouched). Pure numpy and cv2, except
GraspView (ROS through ramms_ui_tools.ros).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

FEED_HZ = 15.0
NEAR_M = 0.05  # points nearer the camera than this are not drawn
OUTLINE_RGB = (0, 225, 190)  # the container: teal
OUTLINE_EDGE_RGB = (80, 255, 220)
GRIPPER_RGB = (60, 215, 245)  # the gripper at the grasp: cyan (the paths are the darker blue)
TARGET_RGB = (255, 50, 120)  # the grasp point and the line in: magenta
DARK = (0x30, 0x37, 0x48)
# cuRobo's plans (watch_arm), in the door opens' colours (ramms_ui_tools.style, door_common's ui_layers)
PATH_RGB = (0x60, 0x80, 0xCC)  # style.ACCENT_HOVER (ROLE_PROGRESS): a plan that worked, the one being checked
REFUSED_RGB = (0xB7, 0xC0, 0xD6)  # style.TEXT_SECONDARY: a refused plan
FK_SAMPLES = 24  # tool points drawn of each plan that worked (door_common's ui_view.FK_SAMPLES)
PATHS_KEPT = 4  # the plans that worked drawn: the newest solid, the ones before it thinner
REFUSED_KEPT = 6  # refused plans remembered (each drawn only while it fades)
RECORD_KEPT = 64  # plans kept for the run's record (record()): a take-out answers about 10
REFUSED_FADE_S = 2.0  # a refused plan fades out over this
EARLIER_ALPHA = 0.7  # the plans that worked before the newest
# A path is cut where it comes nearer the camera than this. At the view pose the tool is 12 cm in front of the lens
# (7 cm below its axis), and every approach leaves it along the line of sight: that part projects as a stroke from
# under the picture to its centre (the camera axis' vanishing point, on 12-11 the wall above the oven) and back down,
# which reads as the hand going up over the oven. Beyond 30 cm a cm of tool motion moves at most 13 px on the 640 px
# picture (f 398 px), and the stand-offs' pre-grasps are 40-60 cm out: what is drawn is the approach coming down to
# the mouth.
PATH_NEAR_M = 0.30
MARCH_PX_S = 60.0  # the dashes of the plan being checked march this fast (px at 720)
DASH_PX, GAP_PX = 20.0, 14.0
CHOSEN, EARLIER, REFUSED, TRYING = "chosen", "earlier", "refused", "trying"

FINDING = "Finding the tupperware"
PLANNING = "Tupperware found"
PLANNED = "Planned grasp"
CLOSING = "Closing on the rim"
HOLDING = "Holding the tupperware"
HINTS_PLANNED = ("Cyan: the gripper at the grasp", "Pink: where it reaches in")
HINTS_PATHS = ("Blue: a path the planner found", "Grey: one refused")  # planning, once a plan is drawn
DRAWN_UNTIL = ("lift", "retract", "return", "done")  # progress phases from which only the title shows

# The 2F-85 in the tool frame (x: the line between the fingers, z: the approach; arm_robotiq_85_base_link 0.120 m
# behind the tool point, gen_1_5_arm.urdf), as fridge_peering_mode's grab view draws it: (name, x, y, z ranges). The
# fingertips' x comes from the opening (gripper_parts).
PALM = ((-0.038, 0.038), (-0.038, 0.038), (-0.120, -0.045))
JAW = ((0.032, 0.068), (-0.014, 0.014), (-0.068, -0.020))  # the open hand's; moved in with the tips
TIP_WIDTH = 0.018
TIP = ((-0.013, 0.013), (-0.022, 0.030))  # y, z
OPEN_TIP_INNER = 0.038  # x of an open fingertip's inner face


def gripper_parts(gap):
    """The 2F-85's boxes in the tool frame with the fingertips' inner faces `gap` (m) apart: ((x0, x1), (y0, y1),
    (z0, z1)) each, palm, then the two jaws and the two tips."""
    inner = max(0.0, float(gap) / 2.0)
    shift = inner - OPEN_TIP_INNER
    parts = [PALM]
    for sign in (1.0, -1.0):
        jaw_x = sorted(sign * (x + shift) for x in JAW[0])
        tip_x = sorted(sign * x for x in (inner, inner + TIP_WIDTH))
        parts.append((tuple(jaw_x), JAW[1], JAW[2]))
        parts.append((tuple(tip_x), *TIP))
    return tuple(parts)


def box_corners(T, box):
    """The 8 corners (arm_mount) of a tool-frame box ((x0, x1), (y0, y1), (z0, z1)) at the tool pose T (4x4)."""
    (x0, x1), (y0, y1), (z0, z1) = box
    local = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=float)
    return local @ T[:3, :3].T + T[:3, 3]


def tool_pose(target, quat):
    """4x4 tool pose from a position and an (x, y, z, w) quaternion."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(np.asarray(quat, dtype=float)).as_matrix()
    T[:3, 3] = np.asarray(target, dtype=float)
    return T


def upright_turns(T_mount_cam):
    """Quarter turns (np.rot90's k) that bring the camera image's up nearest the world's up; brim_mask's rule."""
    z = T_mount_cam[2, :2]
    return int(np.argmax([-z[1], z[0], z[1], -z[0]]))


def turn_pixels(uv, turns, size):
    """Pixels (N x 2, u v) of a `size` (w, h) image in the image np.rot90(image, turns) makes."""
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    w, h = size
    u, v = uv[:, 0], uv[:, 1]
    k = turns % 4
    if k == 0:
        return uv
    if k == 1:
        return np.column_stack((v, w - 1 - u))
    if k == 2:
        return np.column_stack((w - 1 - u, h - 1 - v))
    return np.column_stack((h - 1 - v, u))


def project(points, T_mount_cam, K):
    """arm_mount points to pixels: (N x 2 pixels, N bools in front of the camera)."""
    T_cam = np.linalg.inv(T_mount_cam)
    C = np.asarray(points, dtype=float).reshape(-1, 3) @ T_cam[:3, :3].T + T_cam[:3, 3]
    front = C[:, 2] >= NEAR_M
    z = np.where(front, C[:, 2], 1.0)
    uv = np.column_stack((K[0, 0] * C[:, 0] / z + K[0, 2], K[1, 1] * C[:, 1] / z + K[1, 2]))
    return np.clip(uv, -2.0e4, 2.0e4), front


def hull(uv):
    """The 2D convex hull of pixels as a tuple of (u, v), or None for fewer than 3."""
    if len(uv) < 3:
        return None
    pts = cv2.convexHull(np.asarray(uv, dtype=np.float32)).reshape(-1, 2)
    return tuple((float(u), float(v)) for u, v in pts) if len(pts) >= 3 else None


@dataclass(frozen=True)
class Polygons:
    """Filled, outlined polygons in source pixels, with an optional label pill above them."""

    polys: tuple
    fill: tuple
    edge: tuple
    alpha: float = 0.3
    label: str = ""
    z: float = 24.0

    def draw(self, canvas, layout) -> None:
        pts = [np.round([layout.to_frame(p) for p in poly]).astype(np.int32) for poly in self.polys if len(poly) >= 3]
        if not pts:
            return
        layer = canvas.img.copy()
        cv2.fillPoly(layer, pts, canvas.c(self.fill))
        cv2.addWeighted(layer, self.alpha, canvas.img, 1.0 - self.alpha, 0.0, dst=canvas.img)
        cv2.polylines(canvas.img, pts, True, canvas.c(self.edge), max(2, canvas.px(2.5)), cv2.LINE_AA)
        if self.label:
            allp = np.vstack(pts)
            fs = canvas.px(14)
            tw, th = canvas.text_size(self.label, fs)
            px, py = canvas.px(7), canvas.px(4)
            ax0, ay0, ax1, ay1 = layout.area
            cx = int((allp[:, 0].min() + allp[:, 0].max()) // 2)
            x0 = max(ax0 + 4, min(ax1 - tw - 2 * px - 4, cx - tw // 2 - px))
            y0 = max(ay0 + 4, min(ay1 - th - 2 * py - 4, int(allp[:, 1].min()) - th - 2 * py - canvas.px(6)))
            canvas.round_rect(x0, y0, x0 + tw + 2 * px, y0 + th + 2 * py, canvas.px(6), DARK)
            canvas.text(self.label, x0 + px, y0 + py, fs, self.edge)


@dataclass(frozen=True)
class Target:
    """The grasp point (a crosshair) and the line in to it (an arrow from the pre-grasp), source pixels."""

    target: tuple
    start: tuple | None = None
    z: float = 26.0

    def draw(self, canvas, layout) -> None:
        dark, ink = canvas.c(DARK), canvas.c(TARGET_RGB)
        c = tuple(int(round(x)) for x in layout.to_frame(self.target))
        if self.start is not None:
            s = tuple(int(round(x)) for x in layout.to_frame(self.start))
            for col, t in ((dark, max(3, canvas.px(5))), (ink, max(2, canvas.px(2.5)))):
                cv2.arrowedLine(canvas.img, s, c, col, t, cv2.LINE_AA, tipLength=0.12)
        r, arm = max(8, canvas.px(12)), max(14, canvas.px(20))
        for col, t in ((dark, max(3, canvas.px(5))), (ink, max(2, canvas.px(2.5)))):
            cv2.line(canvas.img, (c[0] - arm, c[1]), (c[0] + arm, c[1]), col, t, cv2.LINE_AA)
            cv2.line(canvas.img, (c[0], c[1] - arm), (c[0], c[1] + arm), col, t, cv2.LINE_AA)
            cv2.circle(canvas.img, c, r, col, t, cv2.LINE_AA)


def project_path(points, T_mount_cam, K, near=PATH_NEAR_M):
    """The polyline `points` (N x 3, arm_mount) on the image of a camera at T_mount_cam with intrinsics K: a tuple of
    runs (M x 2 source px), cut where it comes nearer the camera than `near` (a segment crossing that plane is cut on
    it), so a point behind the camera is never drawn. () when nothing is in front. Copied from door_common's
    ui_layers.project_path (which takes the camera's inverse pose)."""
    P = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(P) < 2:
        return ()
    T = np.linalg.inv(np.asarray(T_mount_cam, dtype=float))
    C = P @ T[:3, :3].T + T[:3, 3]
    runs, run = [], []
    for a, b in zip(C[:-1], C[1:]):  # noqa: B905 -- equal lengths
        za, zb = float(a[2]), float(b[2])
        if za < near and zb < near:
            if len(run) > 1:
                runs.append(run)
            run = []
            continue
        if za < near:  # entering: cut at the plane
            a = a + (b - a) * ((near - za) / (zb - za))
        if zb < near:  # leaving
            b = a + (b - a) * ((near - float(a[2])) / (zb - float(a[2])))
        if not run:
            run = [a]
        run.append(b)
        if zb < near:
            runs.append(run)
            run = []
    if len(run) > 1:
        runs.append(run)
    out = []
    for r in runs:
        Q = np.asarray(r, dtype=float)
        u = np.clip(K[0, 0] * Q[:, 0] / Q[:, 2] + K[0, 2], -2.0e4, 2.0e4)  # cv2's AA lines take < 2^15
        v = np.clip(K[1, 1] * Q[:, 1] / Q[:, 2] + K[1, 2], -2.0e4, 2.0e4)
        out.append(np.column_stack((u, v)))
    return tuple(out)


def paths_for(legs, trying, now):
    """What to draw of the plans watched: ((points N x 3, kind, age s), ...) bottom first. `legs`: dict(points, ok, t)
    oldest first; `trying`: (points, t) of the plan being checked, or None. The last PATHS_KEPT that worked (the
    newest CHOSEN, the others EARLIER), the refused ones younger than REFUSED_FADE_S, then the one being checked."""
    good = [g for g in legs if g["ok"]][-PATHS_KEPT:]
    out = [(g["points"], EARLIER, now - g["t"]) for g in good[:-1]]
    out += [(g["points"], REFUSED, now - g["t"]) for g in legs if not g["ok"] and now - g["t"] < REFUSED_FADE_S]
    if good:
        out.append((good[-1]["points"], CHOSEN, now - good[-1]["t"]))
    if trying is not None:
        out.append((trying[0], TRYING, now - trying[1]))
    return tuple(p for p in out if p[0] is not None and len(p[0]) >= 2)


def _resample(pts, step):
    """(points every `step` px along the polyline, their arc lengths); door_common's ui_layers._resample."""
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(d)]
    if s[-1] <= 0.0:
        return pts[:1], s[:1]
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1), t


def _dashes(Q, canvas, offset):
    """The dashed pieces of the polyline Q (frame px), the pattern moved `offset` px along it; door_common's
    ui_layers._dashes."""
    period = canvas.px(DASH_PX) + canvas.px(GAP_PX)
    pts, s = _resample(Q, max(1.0, canvas.px(3)))
    on = ((s - offset) % period) < canvas.px(DASH_PX)
    segs, cur = [], []
    for p, o in zip(pts, on):  # noqa: B905
        if o:
            cur.append(p)
        elif cur:
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    return [np.asarray(g) for g in segs if len(g) > 1]


@dataclass(frozen=True)
class PathLine:
    """A plan's tool path on the image: `runs` of source px points, drawn as `kind`: CHOSEN solid blue on a dark
    edge, EARLIER the same thinner at EARLIER_ALPHA, TRYING blue dashes marching along it, REFUSED grey dashes fading
    out over REFUSED_FADE_S; a dot at its end. Adapted from door_common's ui_layers.PathPreview (Alex's grab progress
    view), so the take-out's plans read as the door opens' do."""

    runs: tuple
    kind: str = CHOSEN
    age_s: float = 0.0
    z: float = 23.0  # under the container, the gripper and the line in

    def alpha(self):
        if self.kind == REFUSED:
            return max(0.0, 1.0 - self.age_s / REFUSED_FADE_S)
        return EARLIER_ALPHA if self.kind == EARLIER else 1.0

    def draw(self, canvas, layout) -> None:
        a = self.alpha()
        if a <= 0.02 or not self.runs:
            return
        lines = [np.array([layout.to_frame(p) for p in r], dtype=float) for r in self.runs]
        lines = [P for P in lines if len(P) > 1]
        if not lines:
            return
        allp = np.vstack(lines)
        pad = canvas.px(16)
        # drawn in the picture only: a path leaving it (under it, toward the hand) is cut at its edge, not drawn on
        # the bands around it
        sx0, sy0, sx1, sy1 = getattr(layout, "shown", (0, 0, canvas.w, canvas.h))
        x0 = max(int(sx0), int(np.floor(allp[:, 0].min())) - pad)
        y0 = max(int(sy0), int(np.floor(allp[:, 1].min())) - pad)
        x1 = min(int(sx1), canvas.w, int(np.ceil(allp[:, 0].max())) + pad)
        y1 = min(int(sy1), canvas.h, int(np.ceil(allp[:, 1].max())) + pad)
        if x1 <= x0 or y1 <= y0:
            return
        roi = canvas.img[y0:y1, x0:x1]
        dst = roi if a >= 0.999 else roi.copy()
        bold = self.kind in (CHOSEN, TRYING)
        t = max(2, canvas.px(5 if bold else 3))
        edge = t + max(2, canvas.px(4 if bold else 3))
        k = 16.0  # sub-pixel points (shift 4): the dashes march smoothly
        dark, ink = canvas.c(DARK), canvas.c(REFUSED_RGB if self.kind == REFUSED else PATH_RGB)
        for P in lines:
            Q = P - (x0, y0)
            if self.kind in (TRYING, REFUSED):
                off = self.age_s * canvas.px(MARCH_PX_S) if self.kind == TRYING else 0.0
                segs = [np.round(g * k).astype(np.int32) for g in _dashes(Q, canvas, off)]
            else:
                segs = [np.round(Q * k).astype(np.int32)]
            if segs:
                cv2.polylines(dst, segs, False, dark, edge, cv2.LINE_AA, 4)
                cv2.polylines(dst, segs, False, ink, t, cv2.LINE_AA, 4)
        end = lines[-1][-1] - (x0, y0)
        ce = (int(round(end[0])), int(round(end[1])))
        r = max(3, canvas.px(7 if bold else 5))
        cv2.circle(dst, ce, r + max(1, canvas.px(3)), dark, -1, cv2.LINE_AA)
        cv2.circle(dst, ce, r, ink, -1, cv2.LINE_AA)
        if dst is not roi:
            cv2.addWeighted(dst, float(a), roi, 1.0 - float(a), 0.0, dst=roi)


def layers(state, T_mount_cam, K, turns, size):
    """The layers for one frame: the plans' paths, the container's outline, the gripper at the grasp and the line in,
    from `state` (paths: paths_for's; outline: N x 3 brim points; grasp: dict(T, gap, pre, target)), projected with
    this frame's camera pose and turned with the picture."""
    out = []

    def px(points):
        uv, front = project(points, T_mount_cam, K)
        return turn_pixels(uv, turns, size), front

    for points, kind, age in state.get("paths", ()):
        runs = project_path(points, T_mount_cam, K)
        runs = tuple(tuple(map(tuple, turn_pixels(r, turns, size).tolist())) for r in runs)
        if runs:
            out.append(PathLine(runs, kind, float(age)))

    outline = state.get("outline")
    if outline is not None and len(outline) >= 3:
        uv, front = px(outline)
        poly = hull(uv[front])
        if poly is not None:
            out.append(Polygons((poly,), OUTLINE_RGB, OUTLINE_EDGE_RGB, 0.25, "Tupperware"))
    grasp = state.get("grasp")
    if grasp is not None:
        polys = []
        for box in gripper_parts(grasp["gap"]):
            uv, front = px(box_corners(grasp["T"], box))
            poly = hull(uv[front]) if front.all() else None
            if poly is not None:
                polys.append(poly)
        if polys:
            out.append(Polygons(tuple(polys), GRIPPER_RGB, GRIPPER_RGB, 0.3, z=25.0))
        uv, front = px(np.array([grasp["target"], grasp["pre"]]))
        if front[0]:
            out.append(Target(tuple(uv[0]), tuple(uv[1]) if front[1] else None))
    return tuple(out)


def title_for(state, phase):
    """The overlay's title and hints for this phase of the take-out."""
    if phase in DRAWN_UNTIL:
        return HOLDING, ()
    if phase == "close":
        return CLOSING, ()
    if state.get("grasp") is not None:
        return PLANNED, HINTS_PLANNED
    if state.get("outline") is not None:
        return PLANNING, HINTS_PATHS if state.get("paths") else ()
    return FINDING, ()


def plan_ends(args, kwargs, to_pose, fk):
    """A plan request's start and goal tool points (arm_mount, K x 3), from plan_to_pose(pos, quat, start_joints,
    ...)'s or plan_to_joints(q_goal, start_joints, ...)'s arguments: the line drawn while it is checked or once it
    is refused (as door_common's ui_view). Without `fk` only a pose plan's goal."""
    goal = args[0] if args else kwargs.get("pos" if to_pose else "q_goal")
    start = args[1 + to_pose] if len(args) > 1 + to_pose else kwargs.get("start_joints")
    pts = []
    if start is not None and fk is not None:
        pts.append(np.asarray(fk(np.atleast_2d(np.asarray(start, dtype=float))), dtype=float).reshape(-1, 3)[0])
    if goal is not None and to_pose:
        pts.append(np.asarray(goal, dtype=float)[:3])
    elif goal is not None and fk is not None:
        pts.append(np.asarray(fk(np.atleast_2d(np.asarray(goal, dtype=float))), dtype=float).reshape(-1, 3)[0])
    return np.asarray(pts, dtype=float).reshape(-1, 3)


class GraspView:
    """The take-out's wrist feed with the grasp drawn on it (start() once the wrist camera exists, stop() in a
    finally), and cuRobo's plans once watch_arm(self.arm) is called (undone by stop()). `phase()` gives the take-out's
    progress phase (_PhaseCtx.phase). Anything that fails here is logged and only the picture is lost. record() is
    what it drew, for the run's files (re-drawn offline on the bag's wrist frames)."""

    def __init__(self, engine, ctx, ui, phase, log, clock=time.monotonic, wall=time.time):
        self._engine, self._ctx, self._ui, self._phase, self._log = engine, ctx, ui, phase, log
        self._clock, self._wall = clock, wall
        self._lock = threading.Lock()
        self._state = {}
        # the plans answered: dict(points N x 3 arm_mount, ok, t, n, ...), oldest first; ok: cuRobo found it and our
        # own checks have not refused it (refused())
        self._legs = []
        self._n = 0  # the next plan's number
        self._attempt = 0  # the number of the first plan refused() turns down: the stand-off being checked
        self._record = []  # every plan answered (the same dicts as _legs'), oldest first, for record()
        self._container_s = None  # wall time the container was found (the plans before it dropped)
        self._trying = None  # (start -> goal points, t) of the plan being checked
        self._unwatch = []  # (object, attribute, its own value before or None): what unwatch_arm restores
        self._oopsed = set()
        self._frame = None  # (T_mount_cam, turns, (w, h)) of the source last decoded
        self._camera = self._feed = None

    def start(self, camera):
        from ramms_ui_tools import ros as uiros
        from ramms_ui_tools.feed import Feed

        if self._feed is not None:
            return
        self._camera = camera
        try:
            logger = self._engine.get_logger()
            feed = Feed(
                self._ctx.publish_overlay_image,
                hz=FEED_HZ,
                aspect=1.0,
                height=720,
                decode=self._decode,
                encode=lambda frame, bgr, source: uiros.image_msg(frame, bgr, getattr(source, "header", None)),
                log=logger.info,
                warn=logger.warning,
            )
            uiros.subscribe_camera(self._engine, feed, camera.color_topic)
            feed.set_overlay(self._overlay)
            feed.start()
            self._feed = feed
            self._ui.show_overlay()
        except Exception as error:  # noqa: BLE001 -- only the picture is lost
            self._log(f"grasp view: not shown ({error!r})")

    def stop(self):
        self.unwatch_arm()
        feed, self._feed = self._feed, None
        if feed is None:
            return
        try:
            feed.stop()
        finally:
            self._ui.hide_overlay()

    # -- cuRobo's plans (as door_common's ui_view.UiView.watch_arm) ---------------------------------------------------

    def watch_arm(self, arm, fk=None):
        """Note every plan `arm` (self.arm) answers -- plan_to_pose(pos, quat, start_joints, ...) and
        plan_to_joints(q_goal, start_joints, ...) -- wrapped on the instance until stop() and passed through
        untouched: same arguments, same answer, same exception. `fk`: joints (N, 7) -> tool positions (N, 3)
        arm_mount, to draw a plan's tool path; None: kinematics.Chain on arm.robot_description() (without it only a
        pose plan's goal is known, and nothing of a plan is drawn)."""
        try:
            if fk is None:
                try:
                    from .kinematics import Chain

                    fk = Chain(arm.robot_description()).positions
                except Exception as error:  # noqa: BLE001 -- the plans without their paths
                    self._oops("the arm's model", error)
                    fk = None
            for name in ("plan_to_pose", "plan_to_joints"):
                plan = getattr(arm, name, None)
                if plan is None:
                    continue
                self._unwatch.append((arm, name, vars(arm).get(name)))
                setattr(arm, name, self._watched(plan, name == "plan_to_pose", fk))
        except Exception as error:  # noqa: BLE001 -- the view never stops a take-out
            self._oops("watch_arm", error)

    def unwatch_arm(self):
        """Undo watch_arm: each wrapped attribute back as it was on the instance (removed when it was the class's)."""
        for arm, name, before in reversed(self._unwatch):
            try:
                if before is None:
                    if name in vars(arm):
                        delattr(arm, name)
                else:
                    setattr(arm, name, before)
            except Exception as error:  # noqa: BLE001
                self._oops("unwatch_arm", error)
        self._unwatch = []

    def _watched(self, plan, to_pose, fk):
        def watched(*args, **kwargs):
            ends, asked = None, self._wall()
            try:
                ends = plan_ends(args, kwargs, to_pose, fk)
                with self._lock:
                    self._trying = (ends, self._clock())
            except Exception as error:  # noqa: BLE001 -- preserve the planner's answer
                self._oops("the plan's ends", error)
            try:
                out = plan(*args, **kwargs)
            finally:
                with self._lock:
                    self._trying = None
            try:
                self._note(out, ends, fk, "plan_to_pose" if to_pose else "plan_to_joints", asked)
            except Exception as error:  # noqa: BLE001 -- preserve the planner's answer
                self._oops("the plan", error)
            return out

        return watched

    def _note(self, out, ends, fk, call, asked):
        """One planner answer: a plan that worked as its tool path (FK at FK_SAMPLES of its joints), a refused one
        as start -> goal."""
        ok = bool(getattr(out, "success", False))
        q = getattr(out, "q", None)
        points = ends
        if ok and fk is not None and q is not None and len(q):
            q = np.asarray(q, dtype=float)
            q = q[np.unique(np.linspace(0, len(q) - 1, FK_SAMPLES).round().astype(int))]
            points = np.asarray(fk(q), dtype=float).reshape(-1, 3)
        if points is None:
            return
        leg = dict(
            points=np.asarray(points, dtype=float).reshape(-1, 3),
            ok=ok,
            t=self._clock(),
            call=call,
            planned=ok,  # cuRobo's answer; `ok` turns False if our checks refuse it
            ends=None if ends is None else np.asarray(ends, dtype=float).reshape(-1, 3),
            asked_s=asked,
            answered_s=self._wall(),
            refused=None,  # our checks' reason, refused()
        )
        with self._lock:
            leg["n"], self._n = self._n, self._n + 1
            self._record = (self._record + [leg])[-RECORD_KEPT:]
            self._keep(self._legs + [leg])

    def _keep(self, legs):
        """The legs drawn: the last PATHS_KEPT that worked and REFUSED_KEPT refused (under the lock)."""
        good = [g for g in legs if g["ok"]][-PATHS_KEPT:]
        bad = [g for g in legs if not g["ok"]][-REFUSED_KEPT:]
        self._legs = [g for g in legs if any(g is x for x in good + bad)]

    def refused(self, reason=""):
        """Our own checks turned down what was planned since the last call (the take-out's stand-off: cuRobo found the
        approach, then the clearance check refused its line in or lift): those plans fade out grey like the planner's
        refusals instead of staying blue as the route. Never raises."""
        try:
            now, wall = self._clock(), self._wall()
            with self._lock:
                for g in self._legs + self._record:
                    if g["n"] >= self._attempt and g["refused"] is None and g["planned"]:
                        g.update(ok=False, t=now, refused=str(reason), refused_s=wall)
                self._attempt = self._n
                self._keep(self._legs)
        except Exception as error:  # noqa: BLE001 -- the view never stops a take-out
            self._oops("refused", error)

    def record(self):
        """What the paths layer drew, for the run's files: each plan answered (oldest first) with its call, the wall
        times it was asked and answered, cuRobo's answer (planned), the tool points drawn (arm_mount; the start ->
        goal of one cuRobo refused, also drawn as `ends` while it was checked), and our checks' refusal (reason and
        time) if any; the wall time the container was found (the plans before it were dropped); the drawing's
        constants. With the bag's wrist frames and TF, layers() re-draws any frame offline. Never raises."""
        try:
            with self._lock:
                plans = [{k: v for k, v in g.items() if k != "t"} for g in self._record]
                container = self._container_s
        except Exception as error:  # noqa: BLE001 -- saved in a finally: never hides the take-out's own error
            return dict(error=repr(error))
        return dict(
            plans=plans,
            container_s=container,
            path_near_m=PATH_NEAR_M,
            fk_samples=FK_SAMPLES,
            paths_kept=PATHS_KEPT,
            refused_fade_s=REFUSED_FADE_S,
        )

    def _oops(self, where, error):
        if where not in self._oopsed:  # once each: a plan is answered many times
            self._oopsed.add(where)
            try:
                self._log(f"grasp view: {where} not drawn ({error!r})")
            except Exception:  # noqa: BLE001, S110 -- a log that fails loses only the line
                pass

    # -- the container and the grasp ----------------------------------------------------------------------------------

    def set_container(self, rim):
        """The container found: its outline drawn, and the plans before it (the move to the view pose, already made:
        not the take-out's) no longer."""
        outline = rim.get("outline")
        with self._lock:
            self._state = {**self._state, "outline": None if outline is None else np.asarray(outline, dtype=float)}
            self._legs = []
            self._attempt = self._n
            self._container_s = self._wall()

    def set_grasp(self, cand, gap):
        grasp = dict(
            T=tool_pose(cand["target"], cand["quat"]),
            gap=float(gap),
            target=np.asarray(cand["target"], dtype=float),
            pre=np.asarray(cand["pre"], dtype=float),
        )
        with self._lock:
            self._state = {**self._state, "grasp": grasp}

    def _decode(self, msg):
        from ramms_ui_tools import ros as uiros

        arr, bgr = uiros.image_array(msg)
        if arr is None:
            return None, bgr
        T = self._camera.pose_nowait(msg)
        turns = 0 if T is None else upright_turns(T)
        self._frame = (T, turns, (arr.shape[1], arr.shape[0]))
        return np.ascontiguousarray(np.rot90(arr, turns)), bgr

    def state(self):
        """What the next frame draws: the container, the grasp and paths_for's paths (now)."""
        with self._lock:
            state = self._state
            paths = paths_for(self._legs, self._trying, self._clock())
        return {**state, "paths": paths} if paths else state

    def _overlay(self, now):
        from ramms_ui_tools.render import Overlay

        state = self.state()
        title, hints = title_for(state, self._phase())
        drawn = ()
        frame = self._frame
        if frame is not None and frame[0] is not None and title not in (HOLDING,):
            try:
                drawn = layers(state, frame[0], self._camera.K(), frame[1], frame[2])
            except Exception:  # noqa: BLE001 -- no camera_info yet: the picture without the drawing
                drawn = ()
        return Overlay(title=title, hints=hints, layers=drawn)
