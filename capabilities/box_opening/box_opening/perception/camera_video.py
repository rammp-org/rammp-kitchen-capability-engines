"""A video of what the wrist and the scene cameras see, side by side, while
the lid comes off and is set down (owner 2026-10-29: "create a video of what
the wrist and scene cameras see during the lid placement so i can see too").

The frames come from the grabbers the mission already holds, so nothing new
is subscribed: VIDEO_FPS times a second each camera's newest colour frame is
fitted into a PANEL_W x PANEL_H panel, the panels side by side under a
caption (the seconds since the start and the step under way), and the
picture is kept JPEG-encoded in memory. Nothing is written while the arm
moves (detection_set.MissionFrames' rule): finish() writes the MP4 once the
run has ended, with ffmpeg's H.264 where there is an ffmpeg, else OpenCV's.
The sampling thread runs at nice 19 (the arm driver's real-time loop has
CPU 11 to itself, isolcpus). BOX_OPENING_VIDEO=0 turns it off.

The engine's run (reach_lid_off._finish_video, _video_apart) has the MP4
written by a process of its own (finish(apart=True), write_apart): the run
hands it the pictures in one file and ends; a run by hand writes it itself,
as before. 2026-11-30 17:56 the run wrote it itself
after its last motion and its STOP line, with OpenCV's writer (the image has
no ffmpeg; 15.5 ms a picture, 8.4 s for that run's 540), and nothing reached
the engine until it was done: 5.9 s in, the owner pressed Cancel, and the
goal ended cancelled instead of with the run's own end."""

import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

VIDEO_FPS = 10
PANEL_W, PANEL_H = 640, 360
CAPTION_H = 30  # even, as the picture's height must be: yuv420p's MP4 refuses an odd one
CAPTION_SCALE = 0.6  # the caption's font scale, shrunk where a caption would run past the picture's edge
# at most this long: a run that stops holding the lid keeps its first minutes
VIDEO_MAX_S = 180.0
JPEG_QUALITY = 80  # 80 kB a picture against 93 at 85, composed as fast; the MP4 re-encodes at crf 26
VIDEOS_KEPT = 20  # newest videos kept of each tag; older ones are pruned (read when it prunes)
STALE_S = 1.0  # a camera with no new frame for this long says so on its panel
# ffmpeg took 1.6 s for a 25 s run, ~12 s at most for VIDEO_MAX_S; OpenCV's writer 15.5 ms a
# picture on the robot (the 2026-11-30 17:55 run's 540 in 8.4 s, ~28 s for VIDEO_MAX_S). Either is
# cut here: the writer apart (main) ends within it, and nothing of the run waits for it
ENCODE_TIMEOUT_S = 60.0
# the pictures handed to the writer apart, beside the MP4 it writes from them: <mp4>FRAMES_SUFFIX,
# each picture its length (4 bytes, big-endian) and its JPEG; the writer removes it once done
FRAMES_SUFFIX = ".frames"


def enabled(env=None):
    """Whether runs record the video: on unless BOX_OPENING_VIDEO=0."""
    env = os.environ if env is None else env
    return env.get("BOX_OPENING_VIDEO", "1").strip() != "0"


def _stamp_key(stamp):
    """A frame stamp as something == compares: (sec, nanosec) of a ROS Time."""
    if stamp is None:
        return None
    sec = getattr(stamp, "sec", None)
    return stamp if sec is None else (int(sec), int(getattr(stamp, "nanosec", 0)))


def _fit(img):
    """`img` (BGR, or grey) scaled to fit a PANEL_W x PANEL_H panel, centred:
    (the panel, the scale, (x, y) of the image's corner in it)."""
    import cv2

    panel = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
    img = np.asarray(img)
    if img.ndim == 2:
        img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    s = min(PANEL_W / float(w), PANEL_H / float(h))
    sw, sh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    x, y = (PANEL_W - sw) // 2, (PANEL_H - sh) // 2
    panel[y : y + sh, x : x + sw] = cv2.resize(img[:, :, :3], (sw, sh), interpolation=cv2.INTER_AREA)
    return panel, s, (x, y)


def caption_scale(text, width, scale=CAPTION_SCALE, margin=8):
    """The font scale `text` is drawn at so it fits `width` px from `margin`
    to `margin`: `scale`, or smaller where it would run past the edge (the
    one-motion captions needed 1 293 and 1 296 px of 1 280, '... 1.6 mm
    past the tabl')."""
    import cv2

    (w, _h), _base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)
    room = width - 2 * margin
    return scale if w <= room else scale * room / float(w)


def _text(img, text, org, scale=0.55, color=(255, 255, 255)):
    """`text` at `org`, white on a black outline: readable on any picture."""
    import cv2

    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


class CameraVideo:
    """The cameras `sources` ((name, grabber with .color and .color_stamp),
    left to right) recorded from start() to finish(), the MP4 written into
    `out_dir` as <tag>-<when it started>.mp4. mark() sets the caption;
    overlay() draws a line on one camera's panel (the lid's spot)."""

    def __init__(self, sources, out_dir, tag="lid-video", fps=VIDEO_FPS, max_s=VIDEO_MAX_S):
        self.sources = [(str(n), g) for n, g in sources if g is not None]
        self.out_dir = Path(out_dir)
        self.tag = tag
        self.fps = float(fps)
        self.max_frames = int(max_s * self.fps)
        self.caption = ""
        self.frames = []  # (seconds since start, JPEG bytes), in order
        self.path = None  # the MP4 finish() wrote (apart: the one its writer writes)
        self.writer = None  # finish(apart=True)'s writer: the process writing the MP4 (a Popen)
        self._overlays = {}  # source name -> (polyline in its full frame's pixels, text)
        self._seen = {}  # source name -> (its newest stamp, when that stamp first came)
        self._stop = threading.Event()
        self._thread = None
        self._t0 = None
        self._when = None
        self._done = False

    def start(self):
        """Start recording (on a thread of its own). Returns self."""
        if self._thread is None and self.sources:
            self._t0 = time.monotonic()
            self._when = time.strftime("%Y%m%d-%H%M%S")
            self._thread = threading.Thread(target=self._loop, name="camera-video", daemon=True)
            self._thread.start()
        return self

    def mark(self, text):
        """The caption from now on: the step under way."""
        self.caption = str(text)

    def overlay(self, name, uv, text=""):
        """A closed line through pixels `uv` (N x 2, the camera `name`'s full
        frame) drawn on its panel from now on, `text` beside it; None clears it."""
        self._overlays[name] = None if uv is None else (np.asarray(uv, float).reshape(-1, 2), str(text))

    def _loop(self):
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)  # this thread only (Linux)
        except (AttributeError, OSError):
            pass
        period = 1.0 / self.fps
        nxt = time.monotonic()
        while not self._stop.is_set() and len(self.frames) < self.max_frames:
            now = time.monotonic()
            try:
                jpg = self.compose(now)
            except Exception:  # a picture that cannot be made is one frame short, never the run's problem
                jpg = None
            if jpg is not None:
                self.frames.append((now - self._t0, jpg))
            nxt = max(nxt + period, time.monotonic())  # behind, it drops samples: finish() keeps the timeline
            self._stop.wait(max(0.0, nxt - time.monotonic()))

    def compose(self, now):
        """One picture: each camera's panel, the caption over them. JPEG bytes."""
        import cv2

        canvas = np.zeros((CAPTION_H + PANEL_H, PANEL_W * len(self.sources), 3), np.uint8)
        for i, (name, g) in enumerate(self.sources):
            img = getattr(g, "color", None)
            key = _stamp_key(getattr(g, "color_stamp", None))
            last = self._seen.get(name)
            if last is None or last[0] != key:
                self._seen[name] = last = (key, now)
            label = name
            if img is None:
                panel = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
                label += " - no frame"
            else:
                panel, s, (x0, y0) = _fit(img)
                ov = self._overlays.get(name)
                if ov is not None and len(ov[0]):
                    pts = np.round(ov[0] * s + [x0, y0]).astype(np.int32)
                    cv2.polylines(panel, [pts.reshape(-1, 1, 2)], True, (0, 255, 0), 2, cv2.LINE_AA)
                    if ov[1]:
                        top = pts[np.argmin(pts[:, 1])]
                        _text(panel, ov[1], (int(top[0]) - 40, max(14, int(top[1]) - 8)), 0.5, (0, 255, 0))
                if key is not None and now - last[1] > STALE_S:
                    label += " - no new frame for %.1f s" % (now - last[1])
            _text(panel, label, (8, PANEL_H - 10))
            canvas[CAPTION_H:, i * PANEL_W : (i + 1) * PANEL_W] = panel
        caption = "%5.1f s  %s" % (now - self._t0, self.caption)
        _text(canvas, caption, (8, CAPTION_H - 9), caption_scale(caption, canvas.shape[1]))
        ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        return buf.tobytes() if ok else None

    def stop(self):
        """Stop sampling; nothing is written."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)

    def timeline(self):
        """The frames as the video plays them, VIDEO_FPS a second: each slot
        the newest picture taken by then (a sample the thread was late for
        shows the one before it, so the video runs in real time)."""
        out, j = [], 0
        if not self.frames:
            return out
        for k in range(int(self.frames[-1][0] * self.fps) + 1):
            while j + 1 < len(self.frames) and self.frames[j + 1][0] <= k / self.fps:
                j += 1
            out.append(self.frames[j][1])
        return out

    def finish(self, caption=None, hold_s=1.0, apart=False):
        """Stop and write the MP4: its path, or None with no picture taken or
        none written. `caption`: the last picture's, held `hold_s` (how the
        run ended). Once only. Run it once the arm no longer needs this
        process. `apart`: written by a process of its own (write_apart, its
        Popen self.writer) while this one goes on, the path returned where it
        will be; where that process cannot be started this raises, and
        nothing is written here (what the run's end must never wait for)."""
        if self._done:
            return self.path
        self._done = True
        self.stop()
        if caption is not None and self.frames:
            self.mark(caption)
            now = time.monotonic()
            try:
                jpg = self.compose(now)
            except Exception:  # the last picture is the one before
                jpg = None
            if jpg is not None:
                self.frames += [(now - self._t0, jpg), (now - self._t0 + hold_s, jpg)]
        frames = self.timeline()
        if not frames:
            return None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / ("%s-%s.mp4" % (self.tag, self._when))
        if apart:
            self.writer = write_apart(frames, self.fps, path, self.tag)
            self.path = path
            return path
        self.path = _ffmpeg(frames, self.fps, path) or _opencv(frames, self.fps, path)
        _prune(self.out_dir, self.tag)
        return self.path


def write_apart(frames, fps, path, tag):
    """The JPEGs `frames` (timeline's) handed to a process of its own that
    writes the MP4 at `path` from them as finish would (main), at nice 19,
    in a session of its own (no Ctrl+C meant for the run reaches it), while
    the caller goes on: they are put in <path>FRAMES_SUFFIX first (~80 kB a
    picture: tens of ms for a run's), which that process removes once done,
    and it keeps the newest VIDEOS_KEPT of `tag`. Its Popen. Where the file
    cannot be written or the process not started, this raises and leaves
    nothing behind."""
    tmp = Path(str(path) + FRAMES_SUFFIX)
    try:
        with open(tmp, "wb") as f:
            for jpg in frames:
                f.write(struct.pack(">I", len(jpg)))
                f.write(jpg)
        nice = shutil.which("nice")
        cmd = [sys.executable, "-m", __name__, str(tmp), str(path), "%g" % fps, str(tag)]
        return subprocess.Popen(
            ([nice, "-n", "19"] if nice else []) + cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except BaseException:
        _unlink(tmp)
        raise


def read_frames(path):
    """The JPEGs write_apart put in the file `path`, in order."""
    data = Path(path).read_bytes()
    out, i = [], 0
    while i + 4 <= len(data):
        (n,) = struct.unpack_from(">I", data, i)
        out.append(data[i + 4 : i + 4 + n])
        i += 4 + n
    return out


def main(argv=None):
    """write_apart's process, `python3 -m box_opening.perception.camera_video
    <frames file> <mp4> <fps> <tag>`: the MP4 written from the frames file as
    finish writes it (ffmpeg's, else OpenCV's), within ENCODE_TIMEOUT_S; the
    newest VIDEOS_KEPT of `tag` kept; the frames file removed whatever
    happens. Exit 0 with a video written, 1 without."""
    tmp, path, fps, tag = (sys.argv[1:] if argv is None else argv)[:4]
    tmp, path = Path(tmp), Path(path)
    written = None
    try:
        frames = read_frames(tmp)
        if frames:
            deadline = time.monotonic() + ENCODE_TIMEOUT_S
            written = _ffmpeg(frames, float(fps), path) or _opencv(frames, float(fps), path, deadline=deadline)
    finally:
        _unlink(tmp)
        _prune(path.parent, tag)
    return 0 if written is not None else 1


def _unlink(path):
    try:
        Path(path).unlink()
    except OSError:
        pass


def _ffmpeg(frames, fps, path):
    """The JPEGs `frames` into an H.264 MP4 at `path` by ffmpeg (at nice 19):
    `path`, or None without an ffmpeg or where it failed."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        return None
    cmd = [
        exe,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "image2pipe",
        "-framerate",
        "%g" % fps,
        "-c:v",
        "mjpeg",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "26",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    nice = shutil.which("nice")
    try:
        r = subprocess.run(
            ([nice, "-n", "19"] if nice else []) + cmd,
            input=b"".join(frames),
            capture_output=True,
            timeout=ENCODE_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return path if r.returncode == 0 and path.exists() and path.stat().st_size > 0 else None


def _opencv(frames, fps, path, deadline=None):
    """The JPEGs `frames` by OpenCV: an MP4 (mp4v) at `path`, else a motion
    JPEG .avi beside it. The file's path, or None. `deadline` (a
    time.monotonic()): no picture after the first is written past it, the
    video ending there (the writer apart's bound, main)."""
    import cv2

    first = cv2.imdecode(np.frombuffer(frames[0], np.uint8), cv2.IMREAD_COLOR)
    size = (first.shape[1], first.shape[0])
    for p, code in ((path, "mp4v"), (path.with_suffix(".avi"), "MJPG")):
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*code), fps, size)
        if w.isOpened():
            for i, f in enumerate(frames):
                if i and deadline is not None and time.monotonic() > deadline:
                    break
                w.write(cv2.imdecode(np.frombuffer(f, np.uint8), cv2.IMREAD_COLOR))
            w.release()
            if p.exists() and p.stat().st_size > 0:
                return p
        _drop_empty(p)  # a writer that failed leaves an empty file: no video beside the one that plays
    return None


def _drop_empty(path):
    try:
        if path.exists() and path.stat().st_size == 0:
            path.unlink()
    except OSError:
        pass


def _prune(out_dir, tag, kept=None):
    """Keep the newest `kept` (None: VIDEOS_KEPT, read now) of <tag>-* in `out_dir`."""
    kept = VIDEOS_KEPT if kept is None else int(kept)
    try:
        for f in sorted(Path(out_dir).glob("%s-*" % tag))[:-kept]:
            f.unlink()
    except OSError:
        pass


if __name__ == "__main__":
    sys.exit(main())
