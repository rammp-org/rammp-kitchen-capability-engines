"""bag.RunBag's run record: the arm's state thinned to its rate, /rosout by level (this node's from INFO)."""

from types import SimpleNamespace

import pytest

pytest.importorskip("rosbag2_py")  # (and message_filters): the ROS images
pytest.importorskip("message_filters")
from microwave import bag  # noqa: E402


def _recorder(state_hz):
    rec = bag.RunBag.__new__(bag.RunBag)
    rec.written, rec._t = [], 0
    rec._own = "microwave"
    rec._state_period_ns = {t: int(1e9 / hz) if hz else 0 for t, hz in state_hz.items()}
    rec._last_frame, rec._lock = {}, bag.threading.Lock()
    rec._now = lambda: rec._t
    rec._write = lambda topic, msg, t: rec.written.append((topic, t))
    return rec


def test_the_arm_state_is_thinned_to_its_rate():
    rec = _recorder({"/joint_states": bag.ARM_HZ})
    for k in range(50):  # 0.5 s at 100 Hz
        rec._t = k * 10_000_000
        rec._on_state("/joint_states", SimpleNamespace())
    assert len(rec.written) == 5


@pytest.mark.parametrize(
    ("name", "level", "kept"),
    [("microwave", 20, True), ("microwave", 10, False), ("kinova_driver", 20, False), ("kinova_driver", 30, True)],
)
def test_rosout_keeps_this_nodes_info_and_everyones_warnings(name, level, kept):
    rec = _recorder({"/rosout": bag.EVERY})
    rec._on_state("/rosout", SimpleNamespace(name=name, level=level))
    rec._on_state("/rosout", SimpleNamespace(name=name, level=level))  # EVERY: both, at the same instant
    assert len(rec.written) == (2 if kept else 0)
