"""Pick From Microwave's wrist camera on the UI: the container's outline and the planned grasp, from the look at the view
pose until the gripper closes on the brim.

What is drawn (picklable layers, ramms_ui_tools' overlay feed; adapted from fridge_peering_mode's grab view, PR #212,
without its selection, scan line and path previews):

    outline   the brim's points the detection measured (rim_detection.brim_height, arm_mount), projected on every
              frame and drawn as their outline: the container's rim as the wrist camera saw it
    gripper   the 2F-85 at the planned grasp (palm, jaws and fingertips as boxes in the tool frame, the fingertips at
              the opening the take-out reaches in with), projected the same way
    target    a crosshair on the grasp point and an arrow from the pre-grasp to it (the line in)

Every frame is projected with the wrist camera's pose at that frame's stamp (TF; the latest when the stamp's isn't in
yet), and the picture is turned by quarter turns so the image's up stays the world's up as the hand rolls to pinch the
brim. From the lift on nothing is drawn but the title: the container is in the hand. Read-only: nothing here changes
what is detected, planned or sent. Pure numpy and cv2, except GraspView (ROS through ramms_ui_tools.ros).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

FEED_HZ = 15.0
NEAR_M = 0.05  # points nearer the camera than this are not drawn
OUTLINE_RGB = (0, 225, 190)  # the container: teal
OUTLINE_EDGE_RGB = (80, 255, 220)
GRIPPER_RGB = (60, 215, 245)  # the gripper at the grasp: light blue
TARGET_RGB = (255, 50, 120)  # the grasp point and the line in: magenta
DARK = (0x30, 0x37, 0x48)

FINDING = "Finding the tupperware"
PLANNING = "Tupperware found"
PLANNED = "Planned grasp"
CLOSING = "Closing on the rim"
HOLDING = "Holding the tupperware"
HINTS_PLANNED = ("Blue: the gripper at the grasp", "Pink: where it reaches in")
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


def layers(state, T_mount_cam, K, turns, size):
    """The layers for one frame: the container's outline, the gripper at the grasp and the line in, from `state`
    (outline: N x 3 brim points; grasp: dict(T, gap, pre, target)), projected with this frame's camera pose and turned
    with the picture."""
    out = []

    def px(points):
        uv, front = project(points, T_mount_cam, K)
        return turn_pixels(uv, turns, size), front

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
        return PLANNING, ()
    return FINDING, ()


class GraspView:
    """The take-out's wrist feed with the grasp drawn on it (start() once the wrist camera exists, stop() in a
    finally). `phase()` gives the take-out's progress phase (_PhaseCtx.phase). Anything that fails here is logged and
    only the picture is lost."""

    def __init__(self, engine, ctx, ui, phase, log):
        self._engine, self._ctx, self._ui, self._phase, self._log = engine, ctx, ui, phase, log
        self._lock = threading.Lock()
        self._state = {}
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
        feed, self._feed = self._feed, None
        if feed is None:
            return
        try:
            feed.stop()
        finally:
            self._ui.hide_overlay()

    def set_container(self, rim):
        outline = rim.get("outline")
        with self._lock:
            self._state = {**self._state, "outline": None if outline is None else np.asarray(outline, dtype=float)}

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

    def _overlay(self, now):
        from ramms_ui_tools.render import Overlay

        with self._lock:
            state = self._state
        title, hints = title_for(state, self._phase())
        drawn = ()
        frame = self._frame
        if frame is not None and frame[0] is not None and title not in (HOLDING,):
            try:
                drawn = layers(state, frame[0], self._camera.K(), frame[1], frame[2])
            except Exception:  # noqa: BLE001 -- no camera_info yet: the picture without the drawing
                drawn = ()
        return Overlay(title=title, hints=hints, layers=drawn)
