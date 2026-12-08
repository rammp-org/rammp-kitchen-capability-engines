"""shelf_io's feed: the published Image's data is an array.array('B'), which rclpy's setter takes
as it is (given bytes it checks every byte in Python: the 12-08 chair run's 380 ms frames)."""

import array
import sys
import types

import numpy as np

# shelf_io imports the arm's module: stubbed for the import only (test_lookat stubs it fully)
_stubbed = "rammp_arm" not in sys.modules
if _stubbed:
    sys.modules["rammp_arm"] = types.SimpleNamespace(FRAME="arm_mount")
from fridge_peering_mode import shelf_io  # noqa: E402

if _stubbed:
    del sys.modules["rammp_arm"]


def test_image_data_is_an_unsigned_byte_array_of_the_pixels():
    frame = np.random.default_rng(0).integers(0, 256, (72, 72, 3), dtype=np.uint8)
    data = shelf_io.image_data(frame)
    assert isinstance(data, array.array) and data.typecode == "B"
    assert bytes(data) == frame.tobytes()


def test_image_data_of_a_view_is_its_pixels_in_order():
    frame = np.arange(10 * 12 * 3, dtype=np.uint8).reshape(10, 12, 3)
    view = frame[2:8, 3:9]  # not contiguous
    assert bytes(shelf_io.image_data(view)) == np.ascontiguousarray(view).tobytes()
