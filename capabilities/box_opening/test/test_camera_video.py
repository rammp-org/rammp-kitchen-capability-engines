"""The lid-off's video of what the wrist and the scene cameras see
(perception/camera_video): owner 2026-10-29, "create a video of what the
wrist and scene cameras see during the lid placement so i can see too"."""

import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from box_opening.models.container import ContainerPose
from box_opening.perception import camera_video as cvid
from box_opening.tasks import reach_lid_off as rlo


def _cam(grey, h, w, stamp=1):
    return SimpleNamespace(color=np.full((h, w, 3), grey, np.uint8), color_stamp=stamp)


def test_the_two_cameras_side_by_side_under_the_caption_are_written_as_an_mp4_that_plays_in_real_time(tmp_path):
    """Each camera's newest frame fitted into its panel (the wrist's 4:3,
    the scene's 16:9), wrist left and scene right under the caption; the
    MP4 plays as long as the recording ran, the last picture held a
    second, and the newest VIDEOS_KEPT are kept."""
    wrist, scene = _cam(80, 480, 640), _cam(160, 720, 1280)
    for i in range(cvid.VIDEOS_KEPT + 2):
        (tmp_path / ("lid-video-20261029-0000%02d.mp4" % i)).write_bytes(b"old")
    v = cvid.CameraVideo([("wrist", wrist), ("scene", scene)], tmp_path, fps=20).start()
    v.mark("GRIP: the fingers open on the way down to the knob")
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.6:
        scene.color_stamp += 1
        time.sleep(0.02)
    path = v.finish("the end: the lid set down, the arm home")
    assert path is not None and path.suffix == ".mp4" and path.stat().st_size > 0
    cap = cv2.VideoCapture(str(path))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, img = cap.read()
    assert ok and (w, h) == (2 * cvid.PANEL_W, cvid.CAPTION_H + cvid.PANEL_H)
    assert n == len(v.timeline()) and n / 20.0 == pytest.approx(0.6 + 1.0, abs=0.25)
    mid = cvid.CAPTION_H + cvid.PANEL_H // 2
    assert int(img[mid, cvid.PANEL_W // 2].mean()) == pytest.approx(80, abs=12)  # the wrist, left
    assert int(img[mid, cvid.PANEL_W + cvid.PANEL_W // 2].mean()) == pytest.approx(160, abs=12)  # the scene, right
    # the 16:9 scene fills its 16:9 panel; the 4:3 wrist fills its height, black beside it
    assert int(img[mid, cvid.PANEL_W + 10].mean()) == pytest.approx(160, abs=12)
    assert int(img[mid, 10].mean()) < 20
    assert len(list(tmp_path.glob("lid-video-*"))) == cvid.VIDEOS_KEPT and path.exists()
    assert v.finish("again") == path  # once only


def test_a_camera_with_no_frame_is_a_black_panel_and_no_camera_records_nothing(tmp_path):
    v = cvid.CameraVideo(
        [("wrist", SimpleNamespace(color=None, color_stamp=None)), ("scene", _cam(200, 720, 1280))], tmp_path
    )
    v._t0 = time.monotonic()
    img = cv2.imdecode(np.frombuffer(v.compose(time.monotonic()), np.uint8), cv2.IMREAD_COLOR)
    mid = cvid.CAPTION_H + cvid.PANEL_H // 2
    assert int(img[mid, cvid.PANEL_W // 2].mean()) < 20 and int(img[mid, cvid.PANEL_W * 3 // 2].mean()) > 180
    none = cvid.CameraVideo([("wrist", None), ("scene", None)], tmp_path).start()
    assert none._thread is None and none.finish("the end") is None and not list(tmp_path.iterdir())


def test_a_sample_taken_late_shows_the_picture_before_it_so_the_video_keeps_real_time():
    v = cvid.CameraVideo([], ".", fps=10)
    v.frames = [(0.0, b"a"), (0.25, b"b"), (0.30, b"c")]
    assert v.timeline() == [b"a", b"a", b"a", b"c"]


def test_runs_record_it_unless_told_not_to():
    assert cvid.enabled({}) and cvid.enabled({"BOX_OPENING_VIDEO": "1"})
    assert not cvid.enabled({"BOX_OPENING_VIDEO": "0"})


def test_the_lid_s_spot_is_drawn_where_the_scene_camera_sees_that_place():
    """The scene camera 1 m over the spot looking straight down (fx 500,
    centre 320,240); the box the scene camera put 20 mm further along x
    than the wrist's aim: the rim is drawn 20 mm along x of the spot (10
    px), the lid's radius round it."""
    marks = {}
    video = SimpleNamespace(overlay=lambda name, uv, text: marks.update({name: (np.asarray(uv), text)}))
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [0.5, 0.0, 1.0]
    loc = SimpleNamespace(
        base_to_color=lambda: T, grab=SimpleNamespace(k=np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]]))
    )
    ctx = SimpleNamespace(
        lid_video=video,
        scene_locator=loc,
        model=SimpleNamespace(lid_dims=(0.10, 0.10, 0.03)),
        cpose=ContainerPose(xyz=(0.70, 0.0, 0.0), yaw=0.0),
    )
    fix = SimpleNamespace(pose=ContainerPose(xyz=(0.72, 0.0, 0.0), yaw=0.0))
    rlo._video_spot(ctx, (None, None, fix, None), ContainerPose(xyz=(0.5, 0.0, 0.0), yaw=0.0))
    uv, text = marks["scene"]
    assert text == "the lid goes here"
    assert uv.mean(axis=0) == pytest.approx([330.0, 240.0], abs=0.5)
    assert np.linalg.norm(uv - uv.mean(axis=0), axis=1) == pytest.approx(25.0, abs=0.5)
    # no scene camera's pose: nothing drawn, nothing raised
    marks.clear()
    loc.base_to_color = lambda: None
    rlo._video_spot(ctx, (None, None, fix, None), ContainerPose(xyz=(0.5, 0.0, 0.0), yaw=0.0))
    assert not marks


def test_the_lid_s_spot_drawn_after_a_followed_slide_is_where_it_was_drawn_before_it():
    """The box slid 30 mm and the run followed it (follow_box): the scene camera's error at the box is what
    it was before the slide, so the rim drawn for the same spot is the rim drawn before the follow — not
    moved back by the slide, which the scene camera never saw."""
    marks = {}
    video = SimpleNamespace(overlay=lambda name, uv, text: marks.update({name: (np.asarray(uv), text)}))
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = [0.5, 0.0, 1.0]
    loc = SimpleNamespace(
        base_to_color=lambda: T, grab=SimpleNamespace(k=np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]]))
    )
    ctx = SimpleNamespace(
        lid_video=video,
        scene_locator=loc,
        model=SimpleNamespace(lid_dims=(0.10, 0.10, 0.03)),
        cpose=ContainerPose(xyz=(0.70, 0.0, 0.0), yaw=0.0),
        held_xy=None,
        home_ahead=None,
    )
    fix = SimpleNamespace(pose=ContainerPose(xyz=(0.72, 0.0, 0.0), yaw=0.0))
    drop = ContainerPose(xyz=(0.5, 0.0, 0.0), yaw=0.0)
    rlo._video_spot(ctx, (None, None, fix, None), drop)
    before = marks["scene"][0]
    rlo.follow_box(ctx, (0.030, -0.010), (0.7, 0.0, 0.1), (0.7, 0.0, 0.1), "slid")
    marks.clear()
    rlo._video_spot(ctx, (None, None, fix, None), drop)
    assert marks["scene"][0] == pytest.approx(before)


def test_a_long_caption_shrinks_to_fit_the_picture_and_a_short_one_does_not(tmp_path):
    """Sweep startup_cpu-g-caption-fit: the one-motion captions needed 1 293
    and 1 296 px of the 1 280 and ran off the edge ('... 1.6 mm past the
    tabl'). Ink stays inside the caption band's last columns now."""
    long = (
        "CLOSE on the knob, then ONE MOTION: LIFT, CLEAR, CARRY to [0.56, -0.37] (beside the box) and SET DOWN, "
        "1.6 mm past the table"
    )
    v = cvid.CameraVideo([("wrist", _cam(0, 480, 640)), ("scene", _cam(0, 720, 1280))], tmp_path)
    v._t0 = time.monotonic()
    v.mark(long)
    img = cv2.imdecode(np.frombuffer(v.compose(time.monotonic()), np.uint8), cv2.IMREAD_COLOR)
    band = img[: cvid.CAPTION_H]
    assert int(band[:, -6:].max()) < 60  # no caption ink at the right edge
    assert int(band[:, : img.shape[1] // 2].max()) > 200  # ... and the caption is there
    assert cvid.caption_scale(long, 2 * cvid.PANEL_W) < cvid.CAPTION_SCALE
    assert cvid.caption_scale("  2.0 s  GRIP", 2 * cvid.PANEL_W) == cvid.CAPTION_SCALE
    assert cvid.CAPTION_H % 2 == 0 and (cvid.CAPTION_H + cvid.PANEL_H) % 2 == 0  # yuv420p needs even sizes


def test_the_prune_reads_how_many_videos_to_keep_when_it_prunes(tmp_path, monkeypatch):
    for i in range(5):
        (tmp_path / ("lid-video-20261102-0000%02d.mp4" % i)).write_bytes(b"v")
    monkeypatch.setattr(cvid, "VIDEOS_KEPT", 2)
    cvid._prune(tmp_path, "lid-video")
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "lid-video-20261102-000003.mp4",
        "lid-video-20261102-000004.mp4",
    ]


def test_a_writer_that_fails_leaves_no_empty_video_beside_the_one_that_plays(tmp_path, monkeypatch):
    """OpenCV's mp4v writer can open, write nothing and leave a 0-byte .mp4
    beside the motion-JPEG .avi that does play: that empty file goes."""

    class Writer:
        def __init__(self, path, fourcc, fps, size):
            self.path = path
            open(path, "wb").close()  # created empty, as a failed writer leaves it

        def isOpened(self):  # noqa: N802 - cv2's name
            return True

        def write(self, img):
            if self.path.endswith(".avi"):
                with open(self.path, "ab") as f:
                    f.write(b"x")

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoWriter", Writer)
    ok, jpg = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))
    got = cvid._opencv([jpg.tobytes()] * 3, 10, tmp_path / "lid-video-x.mp4")
    assert got == tmp_path / "lid-video-x.avi" and sorted(p.name for p in tmp_path.iterdir()) == ["lid-video-x.avi"]


def _pictures(n, grey=90):
    """`n` pictures of the run's size (wrist and scene side by side under the caption), JPEG."""
    ok, jpg = cv2.imencode(".jpg", np.full((cvid.CAPTION_H + cvid.PANEL_H, 2 * cvid.PANEL_W, 3), grey, np.uint8))
    return [(i / 10.0, jpg.tobytes()) for i in range(n)]


def test_at_the_runs_end_the_mp4_is_written_by_a_process_of_its_own_while_the_run_goes_on(tmp_path, monkeypatch):
    """2026-11-30 17:56: the run wrote its video itself after its last motion and its STOP line (OpenCV's
    writer, the image having no ffmpeg: 15.5 ms a picture, 540 of them), and nothing reached the engine
    until it was done; 5.9 s in, the owner pressed Cancel. finish(apart=True) hands the pictures to a
    process of its own (in a file beside the MP4) and returns where the MP4 will be: nothing is encoded
    in the run's process. That process writes it as finish would, the last picture held, removes the
    pictures' file and keeps the newest VIDEOS_KEPT."""
    for i in range(cvid.VIDEOS_KEPT + 2):
        (tmp_path / ("lid-video-20261029-0000%02d.mp4" % i)).write_bytes(b"old")

    def here(*a, **k):
        raise AssertionError("encoded in the run's own process")

    monkeypatch.setattr(cvid, "_ffmpeg", here)
    monkeypatch.setattr(cvid, "_opencv", here)
    v = cvid.CameraVideo([("wrist", _cam(80, 480, 640)), ("scene", _cam(160, 720, 1280))], tmp_path)
    v._t0, v._when = time.monotonic() - 3.0, "20261130-175551"
    v.frames = _pictures(30)
    t0 = time.monotonic()
    path = v.finish("the end: exit 1", apart=True)
    handed_s = time.monotonic() - t0
    assert path == tmp_path / "lid-video-20261130-175551.mp4" and v.path == path and handed_s < 1.0
    assert v.writer is not None and v.writer.wait(60) == 0  # (the test waits for it; the run does not)
    cap = cv2.VideoCapture(str(path))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(v.timeline()) and cap.read()[0]
    assert not list(tmp_path.glob("*" + cvid.FRAMES_SUFFIX))  # the pictures' file removed once written
    assert len(list(tmp_path.glob("lid-video-*"))) == cvid.VIDEOS_KEPT and path.exists()
    assert v.finish("again", apart=True) == path  # once only


def test_a_writer_that_cannot_be_started_raises_and_nothing_is_written_in_the_run(tmp_path, monkeypatch):
    """No process to write the MP4: the run is told (_finish_video says so) and writes nothing itself,
    the pictures' file gone with it."""
    import subprocess

    def refused(*a, **k):
        raise OSError("no process for it")

    monkeypatch.setattr(subprocess, "Popen", refused)
    v = cvid.CameraVideo([("wrist", _cam(80, 480, 640))], tmp_path)
    v._t0, v._when = time.monotonic() - 1.0, "20261130-175551"
    v.frames = _pictures(5)
    with pytest.raises(OSError):
        v.finish("the end", apart=True)
    assert v.writer is None and not list(tmp_path.iterdir())


def test_the_writer_apart_reads_the_pictures_as_they_were_handed_and_stops_at_its_deadline(tmp_path, monkeypatch):
    """The pictures' file gives back every JPEG in order; OpenCV's writer writes no picture past its
    deadline but the first (the writer apart is bounded: ENCODE_TIMEOUT_S), the video ending there."""
    import subprocess

    started = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: started.append((cmd, kw)) or "writer")
    frames = [jpg for _t, jpg in _pictures(4)] + [b"\xff\xd8x"]
    assert cvid.write_apart(frames, 10, tmp_path / "x.mp4", "x") == "writer"
    ((cmd, kw),) = started
    assert cmd[cmd.index("-m") + 1 :] == [
        "box_opening.perception.camera_video",
        str(tmp_path / "x.mp4.frames"),
        str(tmp_path / "x.mp4"),
        "10",
        "x",
    ]
    assert kw["start_new_session"] and kw["stdout"] == subprocess.DEVNULL  # no Ctrl+C of the run's, no pipe of its
    assert cvid.read_frames(tmp_path / "x.mp4.frames") == frames
    got = cvid._opencv(frames[:4], 10, tmp_path / "lid-video-y.mp4", deadline=time.monotonic() - 1.0)
    assert got == tmp_path / "lid-video-y.mp4" and int(cv2.VideoCapture(str(got)).get(cv2.CAP_PROP_FRAME_COUNT)) == 1
