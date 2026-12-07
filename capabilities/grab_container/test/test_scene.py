"""scene.selected_container: the orchestrator's detection of the selected container (its world state's record
at the activate) as the run's coarse point, only when it is fresh; and Camera.to_base in a named tf frame."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from grab_container import scene
from grab_container.camera import Camera

FRAME = "scene_camera_rgb_camera_optical_frame"


class FakeCamera:
    def to_base(self, p_cam, frame=None):
        self.asked = (list(p_cam), frame)
        return np.asarray(p_cam) + 1.0


def record(age_s=0.5, **over):
    """The orchestrator's ObjectRecord (dataclasses.asdict) of a tracked container last visible `age_s` ago."""
    return {
        "instance_id": "food_container_1",
        "perception_class": "food container",
        "last_pose": {"x": 0.1, "y": 0.2, "z": 0.9, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0},
        "last_size": {"x": 0.17, "y": 0.17, "z": 0.07},
        "pose_frame_id": FRAME,
        "last_seen": time.time() - age_s,
        **over,
    }


def test_a_fresh_detection_is_the_boxs_centre_in_the_arms_frame():
    camera = FakeCamera()
    c = scene.selected_container(record(), camera)
    assert camera.asked == ([0.1, 0.2, 0.9], FRAME)
    assert c == pytest.approx([1.1, 1.2, 1.9])


@pytest.mark.parametrize(
    "rec",
    [
        {},  # a goal with no selection
        record(last_pose=None, pose_frame_id=""),  # perception has not placed it in 3D
        record(pose_frame_id=""),
        record(last_seen=None),  # never seen visible
        record(age_s=scene.SELECTED_FRESH_S + 1.0),  # hidden since (the arm in front of it)
    ],
)
def test_no_point_without_a_fresh_pose(rec):
    assert scene.selected_container(rec, FakeCamera()) is None


def test_camera_to_base_in_a_named_frame_asks_tf_for_it_without_an_image():
    """The detection's frame is looked up as it is: no wait for this camera's first image, no image turn."""
    asked = []

    def lookup_transform(target, source, at, timeout):
        asked.append((target, source))
        rotation = SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
        return SimpleNamespace(
            transform=SimpleNamespace(rotation=rotation, translation=SimpleNamespace(x=1.0, y=2.0, z=3.0))
        )

    camera = Camera.__new__(Camera)
    camera.arm_frame, camera.cam_frame, camera.turns = "arm_mount", "", 1
    camera.tfbuf = SimpleNamespace(lookup_transform=lookup_transform)
    camera.get = lambda name, max_age=None: None  # no image yet
    t0 = time.monotonic()
    assert camera.to_base([0.1, 0.2, 0.3], FRAME) == pytest.approx([1.1, 2.2, 3.3])
    assert asked == [("arm_mount", FRAME)] and time.monotonic() - t0 < 0.5
