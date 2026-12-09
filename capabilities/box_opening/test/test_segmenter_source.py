"""The scene camera's box from sheppy's scene segmenter: which of its boxes
become candidates, where the lid band above a holder box lies, and when its
messages may be used at all. Pure: no ROS graph, no model."""

from types import SimpleNamespace

import pytest

from box_opening.perception import segmenter_source as sg

WH = (640, 400)
FOOD = ("food container",)
# what RF-DETR-S published on the 10-27 16:24 frame the OWL missed ("saw no
# box in 15.0 s"), and the microwave it boxes on 10-22 18:32
HOLDER_162417 = (157.75, 216.38, 255.62, 260.5)
OBJECTS_162417 = [
    ("food container", 0.881, HOLDER_162417),
    ("drink cup", 0.593, (378.0, 127.12, 448.75, 237.88)),
    ("microwave", 0.889, (201.0, 112.19, 418.75, 244.5)),
    ("table", 0.209, (1.41, 206.25, 638.0, 386.75)),
]


def test_only_the_containers_classes_become_candidates():
    cands = sg.segmenter_candidates(OBJECTS_162417, FOOD, WH)
    assert len(cands) == 1  # the microwave outscores it and is no candidate at all
    assert cands[0].score == pytest.approx(0.881) and cands[0].det_box == pytest.approx(HOLDER_162417)


def test_a_holder_box_becomes_the_band_where_its_lid_stands():
    (c,) = sg.segmenter_candidates(OBJECTS_162417, FOOD, WH)
    assert c.kind == "band"
    assert c.box == pytest.approx((171.45, 196.53, 241.92, 220.79), abs=0.01)
    assert c.holder == pytest.approx(HOLDER_162417)  # the band's anchor: the holder itself
    band, anchored = sg.lid_band((112, 217, 216, 260), WH)  # 10-27 16:22's holder
    assert anchored and band == pytest.approx((126.56, 197.65, 201.44, 221.30), abs=0.01)


def test_a_lid_boxed_on_its_holder_goes_as_it_is_and_a_cut_holder_is_grown():
    """Flatbot 2026-10-22 18:32: RF-DETR boxed the holder, cut by the frame's
    left edge, and the lid on it as a second bowl."""
    holder, lid = (0.0, 227.38, 159.0, 293.0), (25.31, 204.12, 132.38, 242.38)
    cands = sg.segmenter_candidates([("food container", 0.699, holder), ("food container", 0.314, lid)], FOOD, WH)
    assert [c.kind for c in cands] == ["lid", "grown"]
    assert cands[0].box == pytest.approx(lid) and cands[0].holder is None and cands[0].score == pytest.approx(0.314)
    assert cands[1].box == pytest.approx((0.0, 194.57, 159.0, 293.0), abs=0.01)
    assert cands[1].holder is None  # the holder lies inside a grown box: nothing to anchor
    assert cands[1].det_box == pytest.approx(holder)
    assert sg.stacked_on(lid, [holder]) and not sg.stacked_on(holder, [lid])


def test_the_three_best_are_offered_clamped_to_the_frame():
    objs = [
        ("food container", s, (100.0 + 120 * i, 200.0, 180.0 + 120 * i, 250.0))
        for i, s in enumerate((0.3, 0.9, 0.5, 0.7))
    ]
    cands = sg.segmenter_candidates(objs, FOOD, WH)
    assert [c.score for c in cands] == [0.9, 0.7, 0.5]
    edge = sg.segmenter_candidates([("food container", 0.6, (560.0, 200.0, 655.0, 260.0))], FOOD, WH)
    assert edge[0].det_box[2] == 640.0 and edge[0].kind == "grown"  # past the right edge: clamped, and cut there
    as_is = sg.segmenter_candidates(objs, FOOD, WH, box_kind="as_is")
    assert [c.kind for c in as_is] == ["as_is"] * 3
    assert as_is[0].box == pytest.approx(objs[1][2]) and as_is[0].holder is None
    with pytest.raises(ValueError):
        sg.segmenter_candidates(objs, FOOD, WH, box_kind="lid")


def _obj(cls="food container", score=0.88, box=HOLDER_162417, state=0, instance_id="food_container_1"):
    return SimpleNamespace(perception_class=cls, score=score, box=list(box), state=state, instance_id=instance_id)


def _msg(objects, stamp=(100, 5), frame_id="scene_camera_color_optical_frame", wh=WH):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=stamp[0], nanosec=stamp[1]), frame_id=frame_id),
        objects=objects,
        label_image=SimpleNamespace(width=wh[0], height=wh[1]),
    )


def test_a_message_keeps_only_what_can_be_lifted():
    nan = float("nan")
    m = _msg(
        [
            _obj(),
            _obj(state=1),  # occluded: tracked, not seen this frame
            _obj(box=(nan, 216.0, 255.0, 260.0)),
            _obj(box=(250.0, 216.0, 150.0, 260.0)),  # empty
            _obj(score=1.2),
            _obj(box=(600.0, 216.0, 645.0, 260.0)),  # beyond the 640 px label image
            _obj(cls="drink cup"),
        ]
    )
    f = sg.frame_of(m, FOOD, now_s=12.5)
    assert f.objects == (("food container", pytest.approx(0.88), pytest.approx(HOLDER_162417)),)
    assert f.n_objects == 7 and f.recv_s == 12.5
    assert f.stamp_ns == 100 * 1_000_000_000 + 5 and f.frame_id == "scene_camera_color_optical_frame" and f.wh == WH
    # no masks sent (a 0 x 0 label image): nothing to check the box against
    f = sg.frame_of(_msg([_obj(box=(600.0, 216.0, 645.0, 260.0))], wh=(0, 0)), FOOD, now_s=0.0)
    assert len(f.objects) == 1 and f.wh == (0, 0)
    assert sg.stamp_ns(None) is None


class _Node:
    def __init__(self):
        self.subs = []

    def create_subscription(self, msg_type, topic, cb, qos):
        self.subs.append((msg_type, topic, cb))
        return object()


def _rung(import_types=None):
    class Detected:
        @staticmethod
        def get_fields_and_field_types():
            return {"perception_class": "string", "box": "float[4]", "size": "geometry_msgs/Vector3"}

    node = _Node()
    rung = sg.SegmenterRung(node, FOOD, import_types=import_types or (lambda: (object, Detected)))
    rung.t_subscribed = 0.0
    return rung, node


def _frame(recv_s, stamp_s=10.0, frame_id="scene_camera_color_optical_frame", wh=WH):
    return sg.SegFrame(recv_s, int(stamp_s * 1e9), frame_id, wh, (), 0)


def test_the_segmenter_is_live_only_from_the_scene_camera_at_its_size_and_fresh():
    rung, node = _rung()
    assert rung.available and node.subs[0][1] == sg.SEGMENTER_TOPIC == "/perception/object_detections"
    cam = ("scene_camera_color_optical_frame", WH, int(10.2e9))  # the grabber's own newest colour frame
    assert rung.state(0.5, *cam) == "waiting"  # its first second: no word yet is no failure yet
    assert rung.state(1.1, *cam) == "silent"
    assert "SILENT" in rung.describe("silent") and "scene_segmenter: rfdetr" in rung.describe("silent")
    rung.latest = _frame(recv_s=5.0)
    assert rung.state(5.3, *cam) == "live"
    assert rung.state(6.1, *cam) == "silent"  # nothing for over a second since the last
    rung.latest = _frame(recv_s=5.0, frame_id="")  # the mock: an empty frame_id and its own clock
    assert rung.state(5.3, *cam) == "wrong_camera"
    assert "the mock?" in rung.describe("wrong_camera", *cam)
    rung.latest = _frame(recv_s=5.0, frame_id="wrist_camera_color_optical_frame")
    assert rung.state(5.3, *cam) == "wrong_camera"
    assert "'wrist_camera_color_optical_frame', not the scene camera" in rung.describe("wrong_camera", *cam)
    rung.latest = _frame(recv_s=5.0, wh=(1280, 720))
    assert rung.state(5.3, *cam) == "wrong_size" and "1280x720" in rung.describe("wrong_size", *cam)
    rung.latest = _frame(recv_s=5.0, wh=(0, 0))  # no masks: no size to compare
    assert rung.state(5.3, *cam) == "live"
    rung.latest = _frame(recv_s=5.0, stamp_s=10.0)
    ahead = (cam[0], WH, int(11.5e9))  # the camera 1.5 s past the segmenter's newest frame
    assert rung.state(5.3, *ahead) == "stale" and "1.5 s older" in rung.describe("stale", *ahead)
    # an explicit frame is judged, not the newest
    assert rung.state(5.3, *cam, frame=None) == "silent"


class _GraphNode(_Node):
    """A node whose graph has `n[0]` publishers on a topic, counting the queries."""

    def __init__(self, n):
        super().__init__()
        self.n, self.asked = n, 0

    def count_publishers(self, topic):
        assert topic == sg.SEGMENTER_TOPIC
        self.asked += 1
        return self.n[0]


def test_with_a_selected_container_only_its_boxes_and_its_lid_are_read():
    """The run opens the container the user selected (the orchestrator's
    instance_id, perception's tracked id): another container on the table is
    never offered, and a box stacked on the selected one (its lid, boxed as a
    second bowl) is. `selected` says whether the container was in the frame;
    without an instance_id every box of the classes is read, as before."""
    holder = HOLDER_162417
    lid = (holder[0] + 15.0, holder[1] - 30.0, holder[2] - 15.0, holder[1] + 5.0)  # stacked on the holder
    other = (420.0, 216.0, 500.0, 260.0)  # a second container, beside it
    m = _msg(
        [
            _obj(box=holder, instance_id="food_container_2"),
            _obj(box=lid, score=0.5, instance_id="food_container_7"),
            _obj(box=other, score=0.95, instance_id="food_container_3"),
        ]
    )
    assert sg.stacked_on(lid, [holder])
    f = sg.frame_of(m, FOOD, now_s=0.0, instance_id="food_container_2")
    assert [o[2] for o in f.objects] == [pytest.approx(holder), pytest.approx(lid)] and f.selected is True
    assert f.n_objects == 3
    f = sg.frame_of(m, FOOD, now_s=0.0, instance_id="food_container_9")  # not in this frame
    assert f.objects == () and f.selected is False
    f = sg.frame_of(m, FOOD, now_s=0.0)
    assert len(f.objects) == 3 and f.selected is None
    rung, node = _rung()
    rung.instance_id = "food_container_3"
    _type, _topic, cb = node.subs[0]
    cb(m)
    assert [o[2] for o in rung.latest.objects] == [pytest.approx(other)] and rung.latest.selected is True


def test_from_a_fix_on_the_selected_container_is_followed_by_where_it_was():
    """Review round 2: perception drops a track unseen for ~2 s (track_buffer_frames 10 at 5 Hz),
    and the box it acquires again gets a new id, as when the arm hides the box through a press.
    From a fix on (`near`: where the selected one was boxed then), a frame without its id takes
    the box that overlaps that most, FOLLOW_IOU or more, and says which id it took; never another
    container's, nor its lid's box alone."""
    holder = HOLDER_162417
    lid = (holder[0] + 15.0, holder[1] - 30.0, holder[2] - 15.0, holder[1] + 5.0)
    other = (420.0, 216.0, 500.0, 260.0)
    again = (holder[0] + 4.0, holder[1] + 2.0, holder[2] + 3.0, holder[3] + 1.0)  # a few px on, under a new id
    m = _msg(
        [
            _obj(box=again, instance_id="food_container_8"),
            _obj(box=lid, score=0.5, instance_id="food_container_9"),
            _obj(box=other, score=0.95, instance_id="food_container_3"),
        ]
    )
    assert sg.box_iou(again, holder) > sg.FOLLOW_IOU > sg.box_iou(lid, holder)
    f = sg.frame_of(m, FOOD, now_s=0.0, instance_id="food_container_2")  # by id alone: lost
    assert f.objects == () and f.selected is False and f.followed is None
    f = sg.frame_of(m, FOOD, now_s=0.0, instance_id="food_container_2", near=holder)
    assert [o[2] for o in f.objects] == [pytest.approx(again), pytest.approx(lid)]  # it, and its lid stacked on it
    assert f.selected is True and f.followed == "food_container_8" and f.mine == pytest.approx(again)
    # its own id in the frame: read by it, wherever `near` is
    m2 = _msg([_obj(box=holder, instance_id="food_container_2"), _obj(box=again, instance_id="food_container_8")])
    f = sg.frame_of(m2, FOOD, now_s=0.0, instance_id="food_container_2", near=other)
    assert [o[2] for o in f.objects] == [pytest.approx(holder)] and f.followed is None
    # nothing overlapping where it was: the lid alone, another container — not taken
    m3 = _msg([_obj(box=lid, instance_id="food_container_9"), _obj(box=other, instance_id="food_container_3")])
    f = sg.frame_of(m3, FOOD, now_s=0.0, instance_id="food_container_2", near=holder)
    assert f.objects == () and f.selected is False
    # the rung follows from where follow() says
    rung, node = _rung()
    rung.instance_id = "food_container_2"
    _type, _topic, cb = node.subs[0]
    cb(m)
    assert rung.latest.objects == ()
    rung.follow(None)  # a fix with no box of its own: nothing to follow from
    assert rung.near is None
    rung.follow(holder)
    cb(m)
    assert rung.latest.followed == "food_container_8" and rung.latest.selected is True


def test_box_iou_is_the_intersection_over_the_union():
    """The scene study (11-05, I-V9 and E-S3): box_iou divided the intersection by the SUM of the
    two areas, so identical boxes scored 0.5. The overlap is now counted once."""
    a = (100.0, 200.0, 200.0, 300.0)
    assert sg.box_iou(a, a) == pytest.approx(1.0)
    assert sg.box_iou(a, (150.0, 200.0, 250.0, 300.0)) == pytest.approx(1 / 3)  # half of each: 50 / 150
    assert sg.box_iou(a, (100.0, 200.0, 150.0, 300.0)) == pytest.approx(0.5)  # half of it, inside it
    assert sg.box_iou(a, (150.0, 250.0, 250.0, 350.0)) == pytest.approx(1 / 7)  # a quarter of each: 25 / 175
    assert sg.box_iou(a, (200.0, 200.0, 300.0, 300.0)) == 0.0  # side by side
    assert sg.box_iou(a, (300.0, 50.0, 400.0, 150.0)) == 0.0  # apart
    b = (130.0, 180.0, 260.0, 290.0)
    assert sg.box_iou(a, b) == pytest.approx(sg.box_iou(b, a))
    assert sg.box_iou((5.0, 5.0, 5.0, 5.0), (5.0, 5.0, 5.0, 5.0)) == 0.0  # no area at all


def test_a_box_is_followed_from_follow_iou_on_as_before_the_union_fix():
    """FOLLOW_IOU was 0.3 of the old ratio inter / (A + B); 3/7 is the same decision as an IoU. A
    box the size of where the selected one was, slid 40 px of its 100 sideways, overlaps it
    60 / 140 = 3/7 (the old ratio 6000 / 20000 = 0.3): taken. Slid 41 px (59 / 141): not."""
    near = (100.0, 200.0, 200.0, 300.0)

    def followed(dx):
        box = (near[0] + dx, near[1], near[2] + dx, near[3])
        m = _msg([_obj(box=box, instance_id="food_container_8")])
        return sg.frame_of(m, FOOD, now_s=0.0, instance_id="food_container_2", near=near)

    assert sg.box_iou((140.0, 200.0, 240.0, 300.0), near) == sg.FOLLOW_IOU  # exactly at it
    for dx, taken in ((0.0, True), (39.0, True), (40.0, True), (41.0, False), (60.0, False)):
        f = followed(dx)
        assert f.selected is taken and f.followed == ("food_container_8" if taken else None), dx
    # the old ratio's decision at its 0.3, wherever two such boxes lie
    for dx in range(0, 101, 5):
        for dy in range(0, 101, 5):
            b = (near[0] + dx, near[1] + dy, near[2] + dx, near[3] + dy)
            old = (100.0 - dx) * (100.0 - dy) / 20000.0
            assert (old >= 0.3) == (sg.box_iou(near, b) >= sg.FOLLOW_IOU), (dx, dy)


def test_a_selected_lid_box_is_resolved_to_the_holder_under_it():
    """Review round 2's algorithm risk: RF-DETR boxes the lid as a second food container stacked
    on the holder, with its own id, which the orchestrator lists as selectable. With that id
    selected, the holder was dropped and the lid's box taken for a holder: its lid band lay above
    the real lid. Now the selection resolves to the holder under it, its lid on it: the gate is
    offered the lid as it is and the band above the holder, never a band above the lid."""
    holder = HOLDER_162417
    lid = (holder[0] + 15.0, holder[1] - 30.0, holder[2] - 15.0, holder[1] + 5.0)
    m = _msg(
        [_obj(box=holder, instance_id="food_container_2"), _obj(box=lid, score=0.5, instance_id="food_container_7")]
    )
    f = sg.frame_of(m, FOOD, now_s=0.0, instance_id="food_container_7")
    assert [o[2] for o in f.objects] == [pytest.approx(holder), pytest.approx(lid)]
    assert f.selected is True and f.resolved == "food_container_2" and f.mine == pytest.approx(holder)
    cands = sg.segmenter_candidates(f.objects, FOOD, WH)
    assert [(c.kind, c.box) for c in cands] == [("lid", pytest.approx(lid)), ("band", pytest.approx(_band(holder)))]
    assert all(c.box != pytest.approx(_band(lid)) for c in cands)  # what the lid alone made: above the real lid
    # the holder selected, as usual: nothing to resolve
    f = sg.frame_of(m, FOOD, now_s=0.0, instance_id="food_container_2")
    assert f.resolved is None and [o[2] for o in f.objects] == [pytest.approx(holder), pytest.approx(lid)]
    # the rung reads the holder's id from then on, the selected lid's again where it is gone
    rung, node = _rung()
    rung.instance_id = "food_container_7"
    _type, _topic, cb = node.subs[0]
    cb(m)
    assert rung.holder_id == "food_container_2" and rung.latest.resolved == "food_container_2"
    cb(_msg([_obj(box=holder, instance_id="food_container_2")]))  # the lid's box not drawn in this frame
    assert [o[2] for o in rung.latest.objects] == [pytest.approx(holder)] and rung.latest.selected is True
    cb(_msg([_obj(box=holder, instance_id="food_container_9"), _obj(box=lid, instance_id="food_container_7")]))
    assert rung.holder_id == "food_container_9"  # the holder's track lost and found again: resolved again
    cb(_msg([_obj(box=lid, instance_id="food_container_7")]))  # the lid's box alone: never taken for a holder
    assert rung.latest.objects == () and rung.latest.selected is False


def _band(holder):
    return sg.lid_band(holder, WH)[0]


def test_a_segmenter_nothing_publishes_is_absent_at_once_not_after_a_silent_second():
    """A profile that does not select the segmenter: no message will ever
    come, and it is said at once rather than after SEG_SILENT_S. One that has
    a publisher still gets its first second; a node that cannot say keeps the
    timer."""
    n = [0]
    node = _GraphNode(n)
    rung = sg.SegmenterRung(node, FOOD, import_types=lambda: (object, type("D", (), {"size": None})))
    rung.t_subscribed = 0.0
    cam = ("scene_camera_color_optical_frame", WH, int(10.2e9))
    assert rung.state(0.0, *cam) == "absent"
    d = rung.describe("absent")
    assert d.startswith("ABSENT: nothing publishes /perception/object_detections") and "scene_segmenter: rfdetr" in d
    n[0] = 1  # it comes up: the graph is asked again only after SEG_GRAPH_S
    assert rung.state(0.2, *cam) == "absent" and node.asked == 1
    assert rung.state(0.0 + sg.SEG_GRAPH_S, *cam) == "waiting" and node.asked == 2
    assert rung.state(1.1, *cam) == "silent"  # published, but nothing came in its first second
    rung.latest = _frame(recv_s=1.2)
    asked = node.asked
    assert rung.state(1.3, *cam) == "live" and node.asked == asked  # a message: the graph is not asked
    rung, _node = _rung()  # a node with no graph to ask: the timer alone
    assert rung.state(0.5, *cam) == "waiting" and rung.state(1.1, *cam) == "silent"


def test_a_message_the_rung_cannot_read_never_reaches_the_perception_executor():
    """An exception in the callback would end the executor's spin, and with
    it every camera the mission's perception thread serves."""
    rung, node = _rung()
    _type, _topic, cb = node.subs[0]
    cb(_msg([_obj()]))
    good = rung.latest
    cb(SimpleNamespace(header=SimpleNamespace(stamp=None, frame_id="x"), objects=None, label_image=None))
    assert rung.latest is good and rung.count == 1 and "TypeError" in rung.cb_error
    assert "could not be read: TypeError" in rung.describe("silent")


def test_a_segmenter_this_install_cannot_read_is_unavailable_and_says_why():
    def missing():
        raise ImportError("No module named 'rammp_perception_interfaces'")

    rung, node = _rung(import_types=missing)
    assert not rung.available and node.subs == [] and rung.state(0.0) == "unavailable"
    assert "does not import" in rung.why and rung.describe("unavailable") == rung.why

    class OldDetected:
        @staticmethod
        def get_fields_and_field_types():
            return {"perception_class": "string", "box": "float[4]"}  # before rammp-interfaces-ros2#16

    rung, node = _rung(import_types=lambda: (object, OldDetected))
    assert not rung.available and node.subs == [] and "no size" in rung.why


def test_the_installed_interfaces_are_read_as_the_running_node_publishes_them():
    """The callback on a real ObjectDetections, as rammp-perception's
    detection node builds it (header copied from the camera image, every
    object VISIBLE, a mono16 label image the image's size)."""
    msgs = pytest.importorskip("rammp_perception_interfaces.msg")
    from sensor_msgs.msg import Image

    node = _Node()
    rung = sg.SegmenterRung(node, FOOD)
    assert rung.available, rung.why
    msg_type, topic, cb = node.subs[0]
    assert msg_type is msgs.ObjectDetections and topic == sg.SEGMENTER_TOPIC
    m = msgs.ObjectDetections()
    m.header.stamp.sec, m.header.stamp.nanosec = 1761582257, 5
    m.header.frame_id = "scene_camera_color_optical_frame"
    m.label_image = Image(height=400, width=640, encoding="mono16")
    for cls, score, box in OBJECTS_162417:
        m.objects.append(
            msgs.DetectedObject(
                perception_class=cls,
                score=score,
                state=msgs.DetectedObject.STATE_VISIBLE,
                box=[float(v) for v in box],
                mask_id=1,
            )
        )
    cb(m)
    f = rung.latest
    assert rung.count == 1 and f.n_objects == 4 and f.wh == WH and f.frame_id == "scene_camera_color_optical_frame"
    assert [o[0] for o in f.objects] == ["food container"] and f.objects[0][2] == pytest.approx(HOLDER_162417)
    assert f.stamp_ns == 1761582257 * 1_000_000_000 + 5


# --- how many containers the scene camera has, and a selected id it no longer has (2026-11-20) ---------------
_LID = (HOLDER_162417[0] + 15.0, HOLDER_162417[1] - 30.0, HOLDER_162417[2] - 15.0, HOLDER_162417[1] + 5.0)
_OTHER = (420.0, 216.0, 500.0, 260.0)


def test_a_frame_says_how_many_containers_of_the_classes_it_holds():
    """A lid boxed as a second bowl on its holder is one container with it; a second container beside it is two;
    the microwave and the table are none. The count is of the whole frame, whichever container is selected."""
    one = _msg(
        [
            _obj(box=HOLDER_162417, instance_id="food_container_5"),
            _obj(box=_LID, score=0.5, instance_id="food_container_7"),
            _obj(cls="microwave", box=(201.0, 112.19, 418.75, 244.5), instance_id="microwave_1"),
        ]
    )
    assert sg.stacked_on(_LID, [HOLDER_162417])
    f = sg.frame_of(one, FOOD, now_s=0.0)
    assert f.containers == 1 and f.lone == "food_container_5"
    f = sg.frame_of(one, FOOD, now_s=0.0, instance_id="food_container_2")  # the selected id is not in it
    assert f.containers == 1 and f.lone == "food_container_5" and f.selected is False and f.adopted is None
    two = _msg(
        [_obj(box=HOLDER_162417, instance_id="food_container_5"), _obj(box=_OTHER, instance_id="food_container_3")]
    )
    f = sg.frame_of(two, FOOD, now_s=0.0, instance_id="food_container_5")
    assert f.containers == 2 and f.lone is None and f.selected is True
    none = _msg([_obj(cls="microwave", box=(201.0, 112.19, 418.75, 244.5), instance_id="microwave_1")])
    f = sg.frame_of(none, FOOD, now_s=0.0, instance_id="food_container_5")
    assert f.containers == 0 and f.lone is None


def _lone_rung(selected="food_container_2"):
    rung, _node = _rung()
    rung.instance_id = selected
    return rung


def _feed(rung, objects, t):
    """One segmenter message of `objects`, arriving at `t` s: read as the rung's callback reads it."""
    rung.take(sg.frame_of(_msg(objects), FOOD, t, rung.instance_id, rung.near, rung.holder_id, rung.alias))
    return rung.latest


def test_a_selected_id_no_frame_holds_takes_the_one_container_of_its_classes():
    """RAMMP 1.5, 2026-11-20 13:42: the goal came with food_container_2, that id was in none of the scene
    camera's detections, and the run ended in 10 s with one container on the table. The one container the
    frames hold, under one other id for LONE_FRAMES frames over LONE_S, is read as the selected one."""
    rung = _lone_rung()
    one = [
        _obj(box=HOLDER_162417, instance_id="food_container_5"),
        _obj(box=_LID, score=0.5, instance_id="food_container_7"),
    ]
    for i in range(sg.LONE_FRAMES - 1):
        f = _feed(rung, one, 10.0 + 0.3 * i)
        assert f.selected is False and rung.alias is None
    f = _feed(rung, one, 10.0 + 0.3 * (sg.LONE_FRAMES - 1))  # the fifth, 1.2 s after the first
    assert rung.alias == "food_container_5" and f.selected is False  # read as it from the next frame on
    f = _feed(rung, one, 11.5)
    assert f.selected is True and f.adopted == "food_container_5" and f.mine == pytest.approx(HOLDER_162417)
    assert [o[2] for o in f.objects] == [pytest.approx(HOLDER_162417), pytest.approx(_LID)]  # its lid with it
    # the selected id itself, back in a frame, is read first
    back = [_obj(box=HOLDER_162417, instance_id="food_container_2")]
    f = _feed(rung, back, 11.6)
    assert f.selected is True and f.adopted is None


def test_enough_frames_in_too_short_a_time_are_not_yet_a_stale_id():
    """Five frames at 15 Hz are a third of a second: a detection missed that long is back within the second."""
    rung = _lone_rung()
    one = [_obj(box=HOLDER_162417, instance_id="food_container_5")]
    for i in range(sg.LONE_FRAMES + 3):
        _feed(rung, one, 10.0 + i / 15.0)
    assert rung.alias is None
    _feed(rung, one, 10.0 + sg.LONE_S)
    assert rung.alias == "food_container_5"


def test_two_containers_or_a_selected_one_in_view_or_a_fix_before_take_no_other_id():
    """Two containers of the classes and the selected id gone: nothing says which was selected. The selected one
    in a frame ends the row. And from a fix on, the selected container is followed by where it was boxed: a
    neighbour left alone in view while the arm hides the selected one is not it."""
    one = [_obj(box=HOLDER_162417, instance_id="food_container_5")]
    two = one + [_obj(box=_OTHER, instance_id="food_container_3")]
    rung = _lone_rung()
    for i in range(12):
        _feed(rung, two, 10.0 + 0.3 * i)
    assert rung.alias is None
    # a row of the one container, broken by a frame that holds two, starts again
    rung = _lone_rung()
    for i in range(sg.LONE_FRAMES - 1):
        _feed(rung, one, 10.0 + 0.3 * i)
    _feed(rung, two, 11.3)
    _feed(rung, one, 11.6)
    assert rung.alias is None
    # ... and by a frame with the selected id in it
    rung = _lone_rung()
    for i in range(sg.LONE_FRAMES - 1):
        _feed(rung, one, 10.0 + 0.3 * i)
    _feed(rung, [_obj(box=HOLDER_162417, instance_id="food_container_2")], 11.3)
    _feed(rung, one, 11.6)
    assert rung.alias is None
    # a frame with none of the classes neither counts nor ends the row
    rung = _lone_rung()
    for i in range(sg.LONE_FRAMES - 1):
        _feed(rung, one, 10.0 + 0.3 * i)
    _feed(rung, [], 11.3)
    _feed(rung, one, 11.6)
    assert rung.alias == "food_container_5"
    # another id alone in view starts its own row
    rung = _lone_rung()
    for i in range(sg.LONE_FRAMES - 1):
        _feed(rung, one, 10.0 + 0.3 * i)
    _feed(rung, [_obj(box=_OTHER, instance_id="food_container_3")], 11.3)
    assert rung.alias is None
    # from a fix on, nothing is taken this way
    rung = _lone_rung()
    rung.follow(_OTHER)
    for i in range(12):
        _feed(rung, one, 10.0 + 0.3 * i)
    assert rung.alias is None and rung.latest.selected is False
    # without a selection there is nothing to take for it
    rung = _lone_rung(selected=None)
    for i in range(12):
        _feed(rung, one, 10.0 + 0.3 * i)
    assert rung.alias is None


def test_only_one_container_is_the_most_any_frame_of_the_last_two_seconds_held():
    """Where the scene camera has one container of the classes, no neighbour can be taken for it. The most any
    frame of the window held, not the newest: a neighbour missed in one frame is still a neighbour."""
    one = [_obj(box=HOLDER_162417, instance_id="food_container_5")]
    two = one + [_obj(box=_OTHER, instance_id="food_container_3")]
    rung = _lone_rung("food_container_5")
    assert rung.containers_seen(10.0) == (0, 0) and not rung.only_one(10.0)
    _feed(rung, one, 10.0)
    _feed(rung, one, 10.2)
    assert not rung.only_one(10.3)  # two frames: too few to say
    _feed(rung, [], 10.4)  # (a frame that missed it does not make it none, nor two)
    assert rung.containers_seen(10.5) == (3, 1) and rung.only_one(10.5)
    _feed(rung, two, 10.6)
    _feed(rung, one, 10.8)
    assert rung.containers_seen(10.9) == (5, 2) and not rung.only_one(10.9)
    # ... until that frame is older than the window
    for i in range(4):
        _feed(rung, one, 11.0 + 0.5 * i)
    assert not rung.only_one(12.55) and rung.only_one(10.6 + sg.ONE_WINDOW_S + 0.05)
    assert not rung.only_one(20.0)  # nothing heard for long: not said
    # a rung that reads no selection counts the same way
    free = _lone_rung(selected=None)
    for i in range(3):
        _feed(free, two, 10.0 + 0.2 * i)
    assert free.containers_seen(10.5) == (3, 2)


def _adopted(selected="food_container_2", other="food_container_5", box=HOLDER_162417):
    """A rung that has read `other`, alone in view for LONE_S, for the selected id no frame held."""
    rung = _lone_rung(selected)
    one = [_obj(box=box, instance_id=other)]
    for i in range(sg.LONE_FRAMES):
        _feed(rung, one, 10.0 + 0.3 * i)
    assert rung.alias == other
    return rung, one


def test_the_one_read_for_a_selected_id_is_read_only_alone_in_the_frame_and_two_of_the_kind_end_it():
    """Review of 2026-11-20: A (selected, _2) and B (_3) in view, A hidden for a second, so B alone is read for
    it; A back under a new id (_4), and as first written every frame {A: 4, B: 3} read B as the selected one and
    two of them committed a fix on B. What a row of lone frames establishes is that B is the only container of
    its kind in view, no more: a frame with two of the kind is not that, and ends it."""
    rung, b_alone = _adopted(other="food_container_3", box=_OTHER)
    f = _feed(rung, b_alone, 12.0)
    assert f.selected is True and f.adopted == "food_container_3"
    both = [_obj(box=HOLDER_162417, instance_id="food_container_4"), _obj(box=_OTHER, instance_id="food_container_3")]
    f = _feed(rung, both, 12.1)
    assert f.selected is False and f.adopted is None and f.objects == ()  # never read with a second one in view
    assert rung.alias is None  # ... and ended by it
    # B alone again: nothing is read for the selected id until a whole row has stood again
    f = _feed(rung, b_alone, 12.2)
    assert f.selected is False and rung.alias is None
    for i in range(1, sg.LONE_FRAMES):
        _feed(rung, b_alone, 12.2 + 0.3 * i)
    assert rung.alias == "food_container_3"
    # the selected id itself back in a frame ends it too
    rung, one = _adopted()
    f = _feed(rung, [_obj(box=_OTHER, instance_id="food_container_2")], 12.0)
    assert f.selected is True and f.adopted is None and rung.alias is None
    f = _feed(rung, one, 12.1)
    assert f.selected is False


def test_from_a_fix_on_where_it_was_boxed_comes_before_the_one_read_for_it_and_no_other_is_taken_up():
    """`near` (where the selected container was boxed at the last fix) says more than "the only one in view": it is
    asked first, and the one read for the selected id only where no box is there. Once there is a fix no other
    id is taken up: a neighbour left alone in view while the arm hides the selected one is not it."""
    rung, one = _adopted()
    rung.follow(HOLDER_162417)  # a fix was made on it
    f = _feed(rung, one, 12.0)
    assert f.selected is True and f.followed == "food_container_5" and f.adopted is None  # by where it was
    assert rung.alias == "food_container_5"  # (kept: the follow is not the selected id come back)
    # the same one container, boxed elsewhere in the image (the chair moved a little): still it, by the alias
    moved = [_obj(box=_OTHER, instance_id="food_container_5")]
    f = _feed(rung, moved, 12.1)
    assert f.selected is True and f.adopted == "food_container_5" and f.followed is None
    # another id alone in view, after a fix: not taken up, however long it stands
    other = [_obj(box=_OTHER, instance_id="food_container_9")]
    for i in range(3 * sg.LONE_FRAMES):
        f = _feed(rung, other, 13.0 + 0.3 * i)
    assert f.selected is False and rung.alias == "food_container_5"
    # with both in view, the one where the selected container was boxed is followed, the alias ended
    both = one + other
    f = _feed(rung, both, 20.0)
    assert f.selected is True and f.followed == "food_container_5" and rung.alias is None


def test_what_was_read_for_a_selected_id_is_forgotten_where_the_box_is():
    """A line-up's end (the chair moved since): where the container was boxed, the id read for it and the row
    that would make one are all forgotten, and established again from where the chair stands now."""
    rung, one = _adopted()
    rung.follow(HOLDER_162417)
    rung.forget()
    assert rung.near is None and rung.alias is None
    f = _feed(rung, one, 12.0)
    assert f.selected is False and rung.alias is None  # one frame is no row
    for i in range(1, sg.LONE_FRAMES):
        _feed(rung, one, 12.0 + 0.3 * i)
    assert rung.alias == "food_container_5"


def test_a_row_does_not_reach_across_a_time_nothing_of_the_kind_was_seen_in():
    """Frames that hold none of the kind neither count nor end the row, but five lone frames gathered over
    minutes are no row: more than LONE_GAP_S between one and the next, and it starts again."""
    rung = _lone_rung()
    one = [_obj(box=HOLDER_162417, instance_id="food_container_5")]
    t = 10.0
    for _ in range(sg.LONE_FRAMES + 2):  # one lone frame a minute, nothing of the kind between
        _feed(rung, one, t)
        _feed(rung, [], t + 1.0)
        t += 60.0
    assert rung.alias is None
    # within the gap, frames with none of the kind do not break it
    rung = _lone_rung()
    for i in range(sg.LONE_FRAMES):
        _feed(rung, one, 10.0 + 0.6 * i)
        _feed(rung, [], 10.3 + 0.6 * i)
    assert rung.alias == "food_container_5"


def test_the_microwave_is_kept_with_its_mask_beside_the_containers_frames():
    """Owner 2026-12-04: where the counter has no spot the lid goes on top of the microwave, "the scene camera
    will always see it". The segmenter's frames are read for the container's classes only (frame_of); its
    best-scored microwave of a message is kept beside them with its mask, the pixels of the label image that
    hold its mask_id (kept_of: SegmenterRung.kept), or with no mask where the message sent none."""
    import numpy as np

    labels = np.zeros((4, 6), np.uint16)
    labels[1:3, 2:5] = 7
    mw = _obj(cls="microwave", score=0.6, box=(2.0, 1.0, 5.0, 3.0), instance_id="microwave_1")
    mw.mask_id = 7
    weaker = _obj(cls="microwave", score=0.3, box=(0.0, 0.0, 1.0, 1.0), instance_id="microwave_2")
    weaker.mask_id = 0
    m = _msg([_obj(), mw, weaker], wh=(6, 4))
    m.label_image.data, m.label_image.encoding, m.label_image.is_bigendian, m.label_image.step = (
        labels.astype("<u2").tobytes(),
        "mono16",
        0,
        12,
    )
    got = sg.kept_of(m, sg.KEEP_CLASSES, now_s=3.0)
    assert set(got) == {"microwave"} and got["microwave"].score == 0.6 and got["microwave"].wh == (6, 4)
    assert (got["microwave"].mask == (labels == 7)).all()
    assert all(o[0] != "microwave" for o in sg.frame_of(m, FOOD, now_s=3.0).objects)  # never the container's
    del m.label_image.data  # no masks sent: the box alone
    assert sg.kept_of(m, sg.KEEP_CLASSES, now_s=3.0)["microwave"].mask is None
