"""place_here's scene-camera message conversions (place_container.scene), on stand-in messages: no ROS."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from place_container import scene


def image(array, encoding, pad=0):
    array = np.ascontiguousarray(array)
    rows = [row.tobytes() + b"\0" * pad for row in array]
    return NS(
        width=array.shape[1],
        height=array.shape[0],
        step=array.shape[1] * array.itemsize + pad,
        encoding=encoding,
        is_bigendian=False,
        data=b"".join(rows),
    )


def test_depth_in_millimetres_or_metres_comes_back_in_metres():
    mm = np.array([[0, 1000], [250, 65535]], dtype=np.uint16)
    np.testing.assert_allclose(scene.depth_metres(image(mm, "16UC1", pad=4)), mm / 1000.0, rtol=1e-6)
    m = np.array([[0.5, np.nan]], dtype=np.float32)
    np.testing.assert_allclose(scene.depth_metres(image(m, "32FC1")), [[0.5, 0.0]])
    with pytest.raises(ValueError, match="encoding"):
        scene.depth_metres(image(m, "rgb8"))


def test_the_label_image_is_mask_ids_or_none():
    labels = np.array([[0, 1, 2], [3, 0, 1]], dtype=np.uint16)
    np.testing.assert_array_equal(scene.label_array(image(labels, "mono16", pad=2)), labels)
    assert scene.label_array(NS(width=0, height=0, step=0, is_bigendian=False, data=b"")) is None


def test_a_transform_becomes_a_matrix():
    s = np.sqrt(0.5)  # 90 deg about z
    tf = NS(translation=NS(x=1.0, y=2.0, z=3.0), rotation=NS(x=0.0, y=0.0, z=s, w=s))
    T = scene.matrix(tf)
    np.testing.assert_allclose(T[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(T[:3, 3], [1, 2, 3])


def header(t):
    return NS(stamp=NS(sec=int(t), nanosec=round((t - int(t)) * 1e9)))


def detections(t, *classes):
    objs = [NS(perception_class=c, mask_id=i + 1, state=0, STATE_VISIBLE=0) for i, c in enumerate(classes)]
    return NS(header=header(t), objects=objs)


def test_a_mask_is_used_with_the_depth_frame_it_was_computed_on():
    depths = [NS(header=header(10.0 + k / 15)) for k in range(6)]
    assert scene.paired(depths, detections(10.0 + 2 / 15, "microwave", "table")) is depths[2]


def test_no_table_mask_or_no_matching_depth_frame_is_no_pair():
    depths = [NS(header=header(10.0 + k / 15)) for k in range(6)]
    assert scene.paired(depths, None) is None
    assert scene.paired(depths, detections(10.0, "microwave")) is None  # no table
    assert scene.paired(depths, detections(9.0, "table")) is None  # its depth frame is gone
    unmasked = detections(10.0, "table")
    unmasked.objects[0].mask_id = 0
    assert scene.paired(depths, unmasked) is None


def table_clear(t, taken=True, clear=True):
    """odom3d's /perception/table_clear for one table: `table` (the part of its top that is taken) and `table clear`;
    a part with no pixels is occluded, without a mask."""
    objs = [
        NS(perception_class=c, mask_id=m if seen else 0, state=0 if seen else 1, STATE_VISIBLE=0)
        for c, seen, m in (("table", taken, 1), ("table clear", clear, 2))
    ]
    return NS(header=header(t), objects=objs)


def test_table_clear_gives_the_clear_part_as_the_table_and_the_rest_as_taken():
    depths = [NS(header=header(10.0 + k / 15)) for k in range(6)]
    both = table_clear(10.0)
    assert scene.paired(depths, both, scene.CLEAR_CLASSES) is depths[0]
    assert scene.masks(both, scene.CLEAR_CLASSES) == [(scene.spots.TAKEN_CLASS, 1), (scene.spots.TABLE_CLASS, 2)]
    bare = table_clear(10.0, taken=False)  # nothing on it: only the clear part has a mask
    assert scene.paired(depths, bare, scene.CLEAR_CLASSES) is depths[0]
    assert scene.masks(bare, scene.CLEAR_CLASSES) == [(scene.spots.TABLE_CLASS, 2)]
    assert scene.paired(depths, table_clear(10.0, taken=False, clear=False), scene.CLEAR_CLASSES) is None
    # the segmenter's own detections: its table is the table, the other classes as they are
    raw = detections(10.0, "microwave", "table")
    assert scene.masks(raw, scene.SEGMENTER_CLASSES) == [("microwave", 1), (scene.spots.TABLE_CLASS, 2)]
