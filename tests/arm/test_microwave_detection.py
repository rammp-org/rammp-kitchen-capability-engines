"""The microwave's handle from SAM 3's masks (handle_source "sam3"): which instance is the handle,
what the door is fitted to, and the look that falls back to depth."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from door_common import common as dc
from door_common import open_door as shared


@pytest.fixture
def perception(monkeypatch):
    """door_common.perception and the microwave's, without open3d / message_filters (not in these
    tests' image)."""
    for name in ("open3d", "message_filters"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    from door_common import perception as shared_perception
    from microwave import perception as microwave_perception

    return shared_perception, microwave_perception


def _mask(rows, cols):
    m = np.zeros((40, 64), bool)
    m[rows, cols] = True
    return m


BODY = _mask(slice(10, 30), slice(10, 40))  # the microwave
BAR = _mask(slice(12, 28), slice(30, 34))  # its handle
SPOON = _mask(slice(10, 30), slice(50, 54))  # a spoon in a cup beside it


def _camera(monkeypatch, bodies):
    asked = []

    def sam3_detect(prompts=None):
        asked.append(prompts)
        return bodies, {}

    monkeypatch.setattr(dc, "camera", lambda: SimpleNamespace(sam3_detect=sam3_detect))
    return asked


def test_the_handle_is_sam3s_instance_on_the_microwave_not_the_best_scoring(
    perception, monkeypatch
):
    _, mp = perception
    asked = _camera(monkeypatch, [(0.98, BODY, "microwave")])
    det = mp.HandleDetector()
    picked = det.pick_handle_mask([(0.9, SPOON, "handle"), (0.8, BAR, "handle")], {})
    assert picked is BAR
    assert asked == [["microwave"]]  # a call of its own: one reply holds one mask per pixel
    assert np.array_equal(det.door_region(np.zeros((40, 64, 3)), None, None), BODY)


def test_a_microwave_mask_that_leaves_the_handle_out_still_owns_it(perception, monkeypatch):
    _, mp = perception
    _camera(monkeypatch, [(0.98, BODY & ~BAR, "microwave")])
    det = mp.HandleDetector()
    assert det.pick_handle_mask([(0.9, BAR, "handle")], {}) is BAR
    assert np.array_equal(det.body_mask, BODY)  # the door's points include the bar's


@pytest.mark.parametrize(
    ("bodies", "instances"),
    [
        ([], [(0.9, BAR, "handle")]),  # SAM 3 found no microwave
        ([(0.98, BODY, "microwave")], [(0.9, SPOON, "handle")]),  # no handle on it
        ([(0.98, BODY, "microwave")], [(0.9, _mask(slice(14, 16), slice(30, 33)), "handle")]),
        ([(0.98, BODY, "microwave")], []),
    ],
)
def test_no_handle_on_the_microwave_is_a_miss(perception, monkeypatch, bodies, instances):
    _, mp = perception
    _camera(monkeypatch, bodies)
    det = mp.HandleDetector()
    det.body_mask = BODY  # an earlier look's
    assert det.pick_handle_mask(instances, {}) is None
    assert det.body_mask is None


def test_a_look_from_depth_fits_the_door_to_the_box_not_an_earlier_mask(perception, monkeypatch):
    dp, mp = perception
    seen = []
    monkeypatch.setattr(
        dp.HandleDetector, "detect", lambda self, *a, **k: seen.append((self.body_mask, k))
    )
    det = mp.HandleDetector()
    det.body_mask = BODY
    det.detect(None, None, None, None, box="box", handle_mask=BAR)
    det.detect(None, None, None, None, box="box")
    assert seen[0][0] is BODY and seen[0][1]["handle_mask"] is BAR
    assert seen[1][0] is None and seen[1][1] == {"box": "box", "handle_mask": None, "debug": None}
    assert det.door_region(
        np.zeros((40, 64, 3)), "box", None
    ).all()  # the whole image, cropped to the box


def _frame(name):
    return dict(name=name, rgb=None, K=None, depth_mm=None, base_T_cam=None, box=None)


def _looks(monkeypatch, sam3_replies, else_depth):
    """detect_handle with a camera whose SAM 3 answers `sam3_replies` in turn. Returns the handle
    mask the detector was given on each detect, and the name of each frame saved."""
    replies = iter(sam3_replies)
    camera = SimpleNamespace(
        wait_for_frames=lambda _: True,
        sam3_detect=lambda: next(replies),
        grab=lambda: _frame("grabbed"),
    )
    given, saved = [], []

    class Detector:
        def pick_handle_mask(self, instances, frame=None):
            return instances[0][1]

        def detect(self, *a, box=None, handle_mask=None):
            given.append(handle_mask)
            return dict(
                handle=np.array([0.7, -0.1, 0.33]),
                quat=np.zeros(4),
                normal=np.array([-1.0, 0.0, 0.0]),
                door_z=(0.25, 0.45),
                door_mid=np.array([0.7, 0.05, 0.35]),
                hinge=np.array([0.72, 0.24, 0.33]),
            )

    monkeypatch.setattr(dc, "camera", lambda: camera)
    monkeypatch.setattr(shared, "MAKE_DETECTOR", Detector)
    monkeypatch.setattr(shared, "HANDLE_SOURCE", "sam3")
    monkeypatch.setattr(shared, "SAM3_ELSE_DEPTH", else_depth)
    monkeypatch.setattr(shared, "_save_frame", lambda f, *_: saved.append(f["name"]))
    monkeypatch.setattr(shared, "_checkpoint", lambda: None)
    monkeypatch.setattr(shared.time, "sleep", lambda s: None)
    shared.detect_handle()
    return given, saved


SAM3S = ([(0.9, BAR, "handle")], _frame("sam3's"))


def test_a_look_sam3_gives_no_mask_for_takes_the_handle_from_depth(monkeypatch):
    given, saved = _looks(monkeypatch, [([], None), SAM3S], else_depth=True)
    assert saved == ["grabbed", "sam3's"]  # look 1 on a grabbed frame, look 2 on SAM 3's own
    assert given[0] is None and given[1] is BAR


def test_without_the_fallback_a_look_waits_for_sam3(monkeypatch):
    given, saved = _looks(monkeypatch, [([], None), SAM3S, SAM3S], else_depth=False)
    assert saved == ["sam3's", "sam3's"]
    assert all(g is BAR for g in given)


def test_the_camera_asks_sam3_for_the_prompts_it_is_given(perception):
    dp, _ = perception
    asked = []
    reply = SimpleNamespace(
        success=True, message="0 instances", detections=SimpleNamespace(objects=[])
    )

    class Client:
        srv_name, srv_type = "/sam3", SimpleNamespace(Request=lambda **k: asked.append(k) or k)

        def wait_for_service(self, timeout_sec):
            return True

        def call_async(self, req):
            return SimpleNamespace(add_done_callback=lambda cb: cb(None), result=lambda: reply)

    cam = object.__new__(dp.WristCamera)
    cam._sam3, cam.sam3_prompts, cam.color_topic, cam.sam3_threshold = (
        Client(),
        ["handle"],
        "/c",
        0.3,
    )
    assert cam.sam3_detect(prompts=["microwave"]) == ([], None)
    assert cam.sam3_detect() == ([], None)
    assert [k["prompts"] for k in asked] == [["microwave"], ["handle"]]
