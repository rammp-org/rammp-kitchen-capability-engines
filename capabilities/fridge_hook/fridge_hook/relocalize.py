"""Where the fridge is now: measured with the scene camera before the close, the wheelchair moved since the open.

The open's door file is true in the arm's base frame as the open ended. The arm rides on the wheelchair, so moving the
chair moves the whole fridge in that frame: along x and y, and turned about vertical. When an executed open ends, one
scene-camera frame is kept as the reference (`capture_reference`; no fit then, so the open does not wait for one).
Before the close, the scene camera looks again and both frames get close_base's look (base_close.fit_planes and
find_door: the open door's plane and the cabinet front): the fridge's pose in each, as the cabinet front's direction
and the door's hinge on it. The move between them, taken in the fridge's own frame and laid onto the
door file's, carries the door file (`moved_door`) in memory only: the file and its reference stay a pair, so every close
measures against the same reference.

The scene camera, not the wrist: the wrist looks past the hand, and holding the container it sees the container where
the fridge should be (12-09 20:13: the wrist fit put the fridge 14 cm sideways and 6 deg turned, odometry and the scene
camera ~1 cm and ~1 deg; the 20:14 wrist fits refused at 15% and 12%), and it took 14-27 s (SAM 3, a grid search and
ICP) before the arm moved. The scene look takes ~2 s (Orin, offline), in forked children (forked.run), both at once.

Taken in the fridge's frame because the scene camera's own pose on the chair (its tf) is off from the arm's by several
degrees: on 12-09 its cabinet front was 9-11 deg turned from the door file's (from the wrist), and 6 deg from the
wrist's own look on the same 20:14 frame. That turn is the same in both frames, so it drops out of the fridge's move
relative to itself; laying that move onto the door file's fridge leaves an error of about the move times the door
file's own heading error, plus the turn times the distance between find_door's hinge and the door file's (each a few
mm for a 30 cm, 5 deg move).

12-09 runs replayed offline (scene frames from the bags, the open's last frame as the reference): 20:13 close, the
chair parked since the open: 0.8-2.8 cm and 0.5-1.9 deg over 3 frames (the wrist said 14 cm). 20:14 closes, the chair
moved ~35 cm by hand: (+12..+13, -30..-33) cm, -3.0..-5.3 deg over 6 frames, within 3.1 cm and 2.3 deg of each other.
The morning's closes, the chair still: 0.4-2.1 cm, 0.1-1.3 deg over 4 frames. Base odometry agrees with the parked
chairs (its heading wanders +-2 deg parked, so it can't check the 20:14 move closer than that).
"""

import json
import threading
import time

import numpy as np

from fridge_hook._door import common as dc
from fridge_hook._door.common import Refused, say

from . import base_close, forked
from . import constants as F

REF_FILE_NAME = "door_ref.npz"  # next to the door file
# the door file's positions and directions (arm base frame) that a move of the fridge carries; the rest are sizes,
# heights and angles of the door itself
POINT_KEYS = (
    "hinge",
    "hinge_pivot",
    "hinge_estimate",
    "closed_grasp_pos",
    "closed_handle",
    "closed_hold_pos",
    "front_hold",
    "door_mid",
    "detected_edge",
)
VECTOR_KEYS = ("closed_normal",)


def ref_file():
    """The reference frame's file, next to the door file (door_common sets where that is)."""
    return dc.DOOR_FILE.parent / REF_FILE_NAME


# --- geometry: pure functions (offline-testable on saved frames) ---------------------------------------------------


def look(frame):
    """close_base's look on a scene frame (depth_mm, K, base_T_cam): the fridge's pose in the frame's base frame,
    {at: its hinge as find_door places it (x, y: on the door's back skin where its face meets the cabinet front),
    yaw: the cabinet front's outward normal (rad),
    open_deg: the door's angle, front_m: the cabinet front's width seen}; None when it finds no door and cabinet
    front."""
    points, _ = base_close.cloud(frame)
    door = base_close.find_door(base_close.fit_planes(points, np.asarray(frame["base_T_cam"], float)[:3, 3]))
    if door is None:
        return None
    n = np.asarray(door["front_n"], float)
    span = door["front_span"]
    return {
        "at": [float(v) for v in door["hinge"]],
        "yaw": float(np.arctan2(n[1], n[0])),
        "open_deg": float(abs(door["open_deg"])),
        "front_m": float(span[1] - span[0]),
    }


def _wrap(a):
    return float(np.arctan2(np.sin(a), np.cos(a)))


def _r2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def fridge_move(ref, cur, door):
    """The fridge's move x = (dx, dy, yaw) in the arm's base frame from look `ref` to look `cur`: their relative pose
    (cur in ref's fridge frame, which the scene camera's own pose error leaves alone) laid onto the door file's
    fridge (its hinge, its closed door's outward normal)."""
    turn = _wrap(cur["yaw"] - ref["yaw"])
    local = _r2(-ref["yaw"]) @ (np.asarray(cur["at"], float) - np.asarray(ref["at"], float))
    normal = np.asarray(door["closed_normal"], float)
    origin = np.asarray(door["hinge"], float)[:2]
    moved = origin + _r2(float(np.arctan2(normal[1], normal[0]))) @ local
    t = moved - _r2(turn) @ origin
    return np.array([float(t[0]), float(t[1]), turn])


def moved_door(door, x):
    """`door` (a door dict) carried by the fridge's move x = (dx, dy, yaw) in the arm's base frame."""
    rot = _rz(x[2])
    out = dict(door)
    for k in POINT_KEYS:
        if out.get(k) is not None:
            p = np.asarray(out[k], float)
            q = rot[:2, :2] @ p[:2] + np.asarray(x[:2], float)
            out[k] = [float(q[0]), float(q[1]), *map(float, p[2:])]
    for k in VECTOR_KEYS:
        if out.get(k) is not None:
            out[k] = [float(c) for c in rot @ np.asarray(out[k], float)]
    return out


def trusted(x, ref, cur):
    """Why the move is not trusted, or ''."""
    if float(np.hypot(x[0], x[1])) > F.RELOC_MAX_MOVE_M:
        return f"a move of {np.hypot(x[0], x[1]) * 100:.0f} cm (at most {F.RELOC_MAX_MOVE_M * 100:.0f})"
    if abs(np.degrees(x[2])) > F.RELOC_MAX_TURN_DEG:
        return f"a turn of {np.degrees(x[2]):+.0f} deg (at most {F.RELOC_MAX_TURN_DEG:.0f})"
    swung = cur["open_deg"] - ref["open_deg"]
    if abs(swung) > F.RELOC_MAX_DOOR_SWING_DEG:
        return (
            f"the door is open {cur['open_deg']:.0f} deg now, {ref['open_deg']:.0f} when the open ended (it moved, or "
            f"the look found another surface; at most {F.RELOC_MAX_DOOR_SWING_DEG:.0f} deg apart)"
        )
    return ""


# --- on the robot -------------------------------------------------------------------------------------------------


def _frame(camera):
    """A scene frame taken after this call (depth_mm, K, base_T_cam, as WristCamera.grab gives it)."""
    camera.require_frames_after_now()
    frame = camera.grab(timeout_s=F.RELOC_FRAME_WAIT_S)
    if frame.get("base_T_cam") is None:
        raise RuntimeError("no transform from the scene camera to the arm's base")
    return frame


def capture_reference(camera):
    """Keep a scene-camera frame as the reference the close measures the fridge's move against, with the door file as
    it is now (call when an executed open ends: the door file is then true). No fit here: the close fits it. Never
    raises: without a reference the close plans against the door file as before."""
    try:
        door = load_door_or_none()
        ref_file().unlink(missing_ok=True)
        if door is None or camera is None:
            return
        frame = _frame(camera)
        np.savez(
            ref_file(),
            depth_mm=np.asarray(frame["depth_mm"], np.float32),
            K=np.asarray(frame["K"], float),
            base_T_cam=np.asarray(frame["base_T_cam"], float),
            hinge=np.asarray(door["hinge"], float),
            door_open_deg=float(door["door_open_deg"]),
            taken=time.time(),
        )
        say("fridge reference kept for the close: one scene-camera frame")
    except Exception as e:  # noqa: BLE001 -- the open has finished either way
        say(f"fridge reference NOT kept ({e!r}); the close won't measure the wheelchair's move")


def load_door_or_none():
    """The door file, or None without one."""
    return json.loads(dc.DOOR_FILE.read_text()) if dc.DOOR_FILE.exists() else None


def _looks(frames, poll):
    """look() on each frame, each in its own forked child, all at once (in the node they would share the interpreter
    lock with its callbacks); a child that gives no answer is looked at here instead."""
    out = [None] * len(frames)

    def one(i):
        try:
            out[i] = ("ok", forked.run(lambda: look(frames[i]), poll=poll))
        except forked.NoAnswer:
            out[i] = ("ok", look(frames[i]))
        except BaseException as e:  # noqa: BLE001 -- a cancel from poll: raised below, in the caller's thread
            out[i] = ("raise", e)

    threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(len(frames))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for kind, value in out:
        if kind == "raise":
            raise value
    return [value for _, value in out]


def relocalize(camera, door, poll=None):
    """`door` carried to where the fridge is now (the wheelchair moved since the open), and the move found (dx, dy,
    yaw). Without a scene camera or a reference for this door file it says so and returns (door, None): the close then
    plans against the door file as before. Raises Refused when the scene look finds no fridge or its move is not
    trusted (trusted). `poll()`: the action's checkpoint, run while the looks work."""
    path = ref_file()
    if camera is None:
        say("  fridge NOT re-measured: no scene camera")
        return door, None
    if not path.exists():
        say("  fridge NOT re-measured: no reference from the open (an open from before this, or a dry run)")
        return door, None
    ref = np.load(path)
    if "depth_mm" not in ref:
        say("  fridge NOT re-measured: the reference is the wrist camera's (an open from before this)")
        return door, None
    if float(np.linalg.norm(np.asarray(ref["hinge"], float)[:2] - np.asarray(door["hinge"], float)[:2])) > 1e-3:
        say("  fridge NOT re-measured: the reference is from another door file (an open since it, or a dry run's)")
        return door, None
    t0 = time.monotonic()
    try:
        now = _frame(camera)
    except RuntimeError as e:
        raise Refused(f"measuring where the fridge is: {e} (relocalize false plans against the door file)") from e
    then = {k: ref[k] for k in ("depth_mm", "K", "base_T_cam")}
    ref_look, cur_look = _looks([then, now], poll)
    for name, seen in (("when the open ended", ref_look), ("now", cur_look)):
        if seen is None:
            raise Refused(
                f"measuring where the fridge is: the scene camera finds no open door and cabinet front {name} -- is "
                "the door open, and the fridge in the scene camera's view? (relocalize false plans against the door "
                "file)"
            )
    x = fridge_move(ref_look, cur_look, door)
    say(
        f"  fridge re-measured (scene camera): moved {x[0] * 100:+.1f} cm along x, {x[1] * 100:+.1f} cm along y, "
        f"turned {np.degrees(x[2]):+.1f} deg since the open; door open {ref_look['open_deg']:.0f} deg then, "
        f"{cur_look['open_deg']:.0f} now ({time.monotonic() - t0:.1f} s)"
    )
    why = trusted(x, ref_look, cur_look)
    if why:
        raise Refused(f"measuring where the fridge is: {why} -- not trusted (relocalize false: the door file as it is)")
    return moved_door(door, x), x
