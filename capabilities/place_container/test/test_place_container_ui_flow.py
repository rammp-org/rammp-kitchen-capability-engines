"""Offline UI flow tests for place_here's tap-to-place: the node's production methods run without ROS or hardware.

The methods are loaded through `ast` (node.py imports ROS at module level) with the shared capability_ui.RunUI, the
real spots/ui modules, and a fake ctx that behaves as the engine's: UI events delivered one at a time, a cancel flag
that checkpoint() raises on, update_user_panel() False with no UI session. cancel_own_run is stubbed to set that
flag, as the engine's own cancel does. The place itself (_act) is a stub: these test the flow, not the motion."""

import ast
import collections
import contextlib
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "capabilities/place_container/place_container/node.py"

sys.path.insert(0, str(ROOT / "shared/capability_ui"))

from capability_ui.panels import STOP, STOPPED_MESSAGE, RunUI  # noqa: E402

from place_container import spots, table_view, ui  # noqa: E402
from place_container.scene import NoTableMask  # noqa: E402

METHODS = {
    "_place_here",
    "_place_here_run",
    "_pick_spot",
    "_find_spots",
    "_pick_spot_view",
    "_look",
    "_look_with",
    "_fuse",
    "_hand_exclusion",
    "_preferred_spot",
    "_preferred_target",
    "_table_z",
    "_marked_spot",
}


def engine_classes():
    tree = ast.parse((ROOT / "capability_engine/capability_engine/engine.py").read_text())
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ("EngineError", "Cancelled")]
    scope = {}
    exec(compile(ast.Module(body=classes, type_ignores=[]), "engine.py", "exec"), scope)
    return scope["EngineError"], scope["Cancelled"]


EngineError, Cancelled = engine_classes()


class Refused(Exception):
    pass


PLAN = SimpleNamespace(BOWL_RADIUS=0.055, LIP_WIDTH=0.03175, Refused=Refused)


def load(**scope):
    """_PanelContext and the Capability class with only METHODS, no bases."""
    tree = ast.parse(NODE.read_text())
    body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ("_PanelContext", "_Overlay")]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
    body.append(cls)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(NODE), "exec"), scope)
    return scope


def tap(instance_id):
    return {"type": "object_tapped", "instance_id": instance_id}


def press(button_id):
    return {"type": "button", "button_id": button_id}


class FakeCtx:
    """The engine's ctx as the UI sees it. `script`: for each panel with a button other than Stop, the events the user
    makes on it (in order); once the script is used up, a panel with Done gets Done."""

    def __init__(self, script=(), session=True):
        self.script, self.session = list(script), session
        self.sent, self.progressed = [], []
        self.overlays, self.overlay_visible = [], []
        self.events = collections.deque()
        self._lock = threading.Lock()
        self._cancelled = threading.Event()

    def update_user_panel(self, panel_json=None, objects=None, selected_instance_id=None):
        self.sent.append(dict(panel=panel_json, objects=objects, selected=selected_instance_id))
        buttons = [b["button_id"] for b in (panel_json or {}).get("buttons", [])]
        if self.session and any(b != STOP["button_id"] for b in buttons):
            if self.script:
                events = self.script.pop(0)
            else:
                events = [press("done")] if "done" in buttons else []
            with self._lock:
                self.events.extend(events)
        return self.session

    def publish_overlay_image(self, image):
        self.overlays.append(image)
        return self.session

    def set_overlay_visible(self, visible):
        self.overlay_visible.append(visible)
        return self.session

    def poll_ui_event(self):
        with self._lock:
            return self.events.popleft() if self.events else None

    def push(self, event):
        with self._lock:
            self.events.append(event)

    def progress(self, phase, pct, message="", pausable=True):
        self.progressed.append(phase)

    def cancel(self):
        self._cancelled.set()

    def cancelled(self):
        return self._cancelled.is_set()

    def checkpoint(self):
        if self.cancelled():
            raise Cancelled()

    def panels(self):
        return [s["panel"] for s in self.sent if s["panel"] is not None]


CFG = {
    "allow_execute": True,
    "spot_step": 0.09,
    "spot_edge_margin": 0.03,
    "spot_clearance": 0.03,
    "reach": [0.70, 1.10],
    "table_z_range": [-0.10, 0.50],
    "max_table_tilt_deg": 3.0,
    "table_check_tol": 0.03,
    "table_z_bias": 0.01,
    "scene_wait_s": 3.0,
    "scene_depth_topic": "/scene_camera/depth/image_rect_raw",
    "scene_info_topic": "/scene_camera/color/camera_info",
    "detections_topic": "/perception/object_detections_raw",
    "max_spot_age_min": 30.0,
    "picker_view": False,  # the tappable spots; the picture picker's own tests turn it on
    "scene_color_topic": "/scene_camera/color/image_raw",
    "view_frames": 5,
    "table_clear_topic": "",  # the segmenter's table first; odom3d's table_clear has its own tests
    "table_sam3_prompt": "",  # no SAM3 fallback; its own tests turn it on
    "sam3_service": "/perception/sam3/detect",
    "sam3_score_min": 0.5,
}


@pytest.fixture
def make():
    """make(script, mock=True, session=True, marked=None, act=None, camera=None) -> (node, ctx)."""

    def build(script=(), mock=True, session=True, marked=None, act=None, camera=None, sam3=None):
        ctx = FakeCtx(script, session)
        scope = load(
            EngineError=EngineError,
            Cancelled=Cancelled,
            RunUI=RunUI,
            cancel_own_run=lambda engine: engine.test_ctx.cancel(),
            spots=spots,
            ui=ui,
            plan=PLAN,
            time=time,
            rammp_arm=SimpleNamespace(FRAME="arm_mount"),
            SceneCamera=camera or Mock(side_effect=AssertionError("no camera in mock")),
            NoTableMask=NoTableMask,
            Sam3=sam3 or Mock(side_effect=AssertionError("no SAM3 here")),
            table_view=table_view,
            threading=threading,
            SimpleNamespace=SimpleNamespace,
            _image_msg=lambda image: image,
            np=np,
        )
        node = scope["Capability"]()
        node.test_ctx = ctx
        node.mock, node.orchestrated = mock, session
        node.cfg = dict(CFG)
        node.get_logger = Mock(return_value=Mock())
        node._recording = lambda *args: contextlib.nullcontext(None)
        node._act = Mock(side_effect=act) if act else Mock(return_value={"executed": not mock, "mock": mock})
        node._load = Mock(return_value=marked) if marked else Mock(side_effect=Refused("no marked spot"))
        node.arm = Mock()
        node.arm.get_state.return_value = {"ee_pos": [0.2, -0.4, 0.6]}
        return node, ctx

    return build


@pytest.fixture(scope="module")
def mock_spots():
    found = spots.find_spots(spots.synthetic_scene(), footprint_r=PLAN.BOWL_RADIUS + PLAN.LIP_WIDTH)
    return [o["instance_id"] for o in spots.ui_objects(found.spots, spots.synthetic_scene())], found


def picker_panels(ctx):
    pickers = ("place", "look")
    return [s for s in ctx.sent if s["panel"] and any(b["button_id"] in pickers for b in s["panel"]["buttons"])]


def test_tap_then_place_here_places_at_that_spot(make, mock_spots):
    ids, found = mock_spots
    spot = found.by_id()[ids[3]]
    node, ctx = make([[tap(ids[3]), press("place")]])
    result = node._place_here({}, ctx)
    action, params, _ = node._act.call_args.args
    assert action == "place_here"
    assert params["x"] == spot["x"] and params["y"] == spot["y"]
    assert params["table_z"] == pytest.approx(0.20 + CFG["table_z_bias"], abs=0.003)  # biased up
    assert result["spot"] == params
    picker = picker_panels(ctx)[0]
    assert picker["panel"]["message"].startswith(ui.PICK)
    assert [b["label"] for b in picker["panel"]["buttons"]] == ["Place here", "Stop"]  # no marked spot saved
    assert {o["source"] for o in picker["objects"]} == {"scene"} and len(picker["objects"]) == len(ids)
    assert any(s["selected"] == ids[3] and s["panel"] is None for s in ctx.sent)  # the highlight follows the tap
    assert "Mock:" in ctx.panels()[-1]["message"] and ui.PLACED in ctx.panels()[-1]["message"]


def test_place_here_without_a_tap_asks_again(make, mock_spots):
    ids, _ = mock_spots
    node, ctx = make([[press("place")], [tap("not_a_spot"), tap(ids[0]), press("place")]])
    node._place_here({}, ctx)
    pickers = picker_panels(ctx)
    assert len(pickers) == 2 and pickers[1]["panel"]["message"].startswith(ui.TAP_FIRST)
    assert node._act.call_count == 1
    assert not any(s["selected"] == "not_a_spot" for s in ctx.sent)  # a tap on something else is not a choice


def test_the_marked_spot_is_offered_when_it_is_valid(make, mock_spots):
    marked = {"x": 0.9, "y": -0.2, "table_z": 0.2, "time": time.time() - 60}
    node, ctx = make([[press("marked")]], marked=marked)
    node._place_here({}, ctx)
    assert [b["label"] for b in picker_panels(ctx)[0]["panel"]["buttons"]] == ["Place here", "Use marked spot", "Stop"]
    assert node._act.call_args.args[1] == {}  # {} = the marked spot (_place loads and checks it again)
    old = dict(marked, time=time.time() - 3600)
    node, ctx = make([[tap(mock_spots[0][0]), press("place")]], marked=old)
    node._place_here({}, ctx)
    assert "Use marked spot" not in [b["label"] for b in picker_panels(ctx)[0]["panel"]["buttons"]]


def test_a_camera_that_disagrees_with_the_arm_offers_no_spots(make):
    marked = {"x": 0.9, "y": -0.2, "table_z": 0.10, "time": time.time() - 60}  # the arm felt the table 10 cm lower
    node, ctx = make([[press("marked")]], marked=marked)
    node._place_here({}, ctx)
    picker = picker_panels(ctx)[0]
    assert picker["objects"] == [] and "calibration" in picker["panel"]["message"]
    assert [b["label"] for b in picker["panel"]["buttons"]] == ["Look again", "Use marked spot", "Stop"]


def test_execution_disabled_is_refused_before_anything(make):
    node, ctx = make(mock=False)
    node.cfg["allow_execute"] = False
    with pytest.raises(EngineError, match="allow_execute"):
        node._place_here({}, ctx)
    node._act.assert_not_called()
    assert picker_panels(ctx) == []
    assert ctx.panels()[-1]["title"].endswith("not started") and ctx.panels()[-1]["buttons"][0]["label"] == "Done"


def test_the_place_shows_its_phases_with_stop(make, mock_spots):
    ids, _ = mock_spots

    def act(action, params, pctx):
        pctx.progress("carry", 0.0)
        pctx.progress("lower", 0.0)
        return {"executed": False, "mock": True}

    node, ctx = make([[tap(ids[0]), press("place")]], act=act)
    node._place_here({}, ctx)
    moving = [p for p in ctx.panels() if p.get("progress")]
    assert [p["progress"]["phase"] for p in moving] == ["carry", "lower"]
    assert all(p["buttons"] == [STOP] for p in moving)
    assert moving[1]["message"] == ui.PHASES["lower"][0]
    assert ctx.progressed == ["carry", "lower"]  # the orchestrator's feedback too


def test_stop_during_the_place_cancels_and_says_where_the_container_is(make, mock_spots):
    ids, _ = mock_spots

    def act(action, params, pctx):
        pctx.progress("lower", 0.0)
        pctx.push(press("stop"))  # the user presses Stop while the arm moves
        deadline = time.monotonic() + 5
        while not pctx.cancelled() and time.monotonic() < deadline:
            time.sleep(0.01)
        pctx.checkpoint()  # raises Cancelled, as self.arm does
        raise AssertionError("not cancelled")

    node, ctx = make([[tap(ids[0]), press("place")]], act=act)
    with pytest.raises(Cancelled):
        node._place_here({}, ctx)
    last = ctx.panels()[-1]
    assert last["title"].endswith("stopped") and last["message"].startswith(STOPPED_MESSAGE)
    assert "may still be in the hand" in last["message"]
    assert node._act.call_count == 1


def test_a_refusal_before_moving_goes_back_to_the_picker(make, mock_spots):
    ids, _ = mock_spots
    outcomes = [EngineError("refused", "adjust: no arm pose puts the tool there", True), {"executed": True}]

    def act(action, params, pctx):
        out = outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    node, ctx = make([[tap(ids[0]), press("place")], [tap(ids[1]), press("place")]], act=act)
    node._place_here({}, ctx)
    pickers = picker_panels(ctx)
    assert len(pickers) == 2 and pickers[1]["panel"]["message"].startswith("Couldn't place it there: ")
    assert "no arm pose" not in pickers[1]["panel"]["message"]  # plain words, not the log's
    assert node._act.call_count == 2


def test_a_failure_after_the_arm_moved_is_shown_and_ends_it(make, mock_spots):
    ids, _ = mock_spots
    error = EngineError(
        "refused",
        "STOPPED: the hand stopped at tool z=0.312, 4 cm above where the bottom meets the table -- it hit something "
        "else; NOT letting go (holding in impedance). Next: look at what is under the container; take it out of the "
        "hand, then reset",
        True,
    )
    node, ctx = make([[tap(ids[0]), press("place")]], act=lambda *a: (_ for _ in ()).throw(error))
    with pytest.raises(EngineError, match="STOPPED"):
        node._place_here({}, ctx)
    last = ctx.panels()[-1]
    text = last["message"].replace("</>\n<body-sm-light>", " ")
    assert last["title"].endswith("failed") and "touched something 4 cm above the table" in text
    assert "still in the hand" in text and "Take the container out of the hand" in text
    assert len(picker_panels(ctx)) == 1


def test_standalone_mock_places_at_the_first_free_spot(make):
    node, ctx = make(session=False)
    node._place_here({}, ctx)
    params = node._act.call_args.args[1]
    assert set(params) == {"x", "y", "table_z"}


def test_goal_params_skip_the_picker(make):
    node, ctx = make()
    node._place_here({"x": 0.9, "y": -0.1, "table_z": 0.2}, ctx)
    assert node._act.call_args.args[1] == {"x": 0.9, "y": -0.1, "table_z": 0.2}
    assert picker_panels(ctx) == []


def test_on_the_robot_the_scene_camera_is_read_and_a_tilted_view_refused(make):
    scene = spots.synthetic_scene()
    grabbed = Mock()
    grabbed.grab.return_value = scene
    camera = Mock(return_value=grabbed)
    node, ctx = make([[tap(picker_ids_of(scene)[0]), press("place")]], mock=False, camera=camera)
    node._place_here({}, ctx)
    assert camera.call_args.args[1:] == (
        "arm_mount",
        CFG["scene_depth_topic"],
        CFG["scene_info_topic"],
        CFG["detections_topic"],
    )
    assert node._act.call_args.args[1]["table_z"] == pytest.approx(0.21, abs=0.003)
    # the same frame read with a mount 10 deg off: no spots, the reason on the panel
    rot = np.eye(4)
    c, s = np.cos(np.radians(10)), np.sin(np.radians(10))
    rot[1:3, 1:3] = [[c, -s], [s, c]]
    grabbed.grab.return_value = spots.Scene(scene.depth_m, scene.K, scene.T @ rot, scene.labels, scene.objects)
    node, ctx = make([[press("stop")]], mock=False, camera=camera)
    with pytest.raises(Cancelled):
        node._place_here({}, ctx)
    picker = picker_panels(ctx)[0]
    assert picker["objects"] == [] and "tilted" in picker["panel"]["message"]


def test_a_camera_that_isnt_ready_says_so(make):
    grabbed = Mock()
    grabbed.grab.side_effect = RuntimeError("no depth or camera_info from the scene camera")
    node, ctx = make([[press("look")], [press("stop")]], mock=False, camera=Mock(return_value=grabbed))
    with pytest.raises(Cancelled):
        node._place_here({}, ctx)
    pickers = picker_panels(ctx)
    assert len(pickers) == 2 and "isn't sending images" in pickers[0]["panel"]["message"]
    assert grabbed.grab.call_count == 2  # Look again looked again
    node._act.assert_not_called()


def test_no_table_mask_from_the_segmenter_says_so_and_offers_no_spots(make):
    """The segmenter runs but hasn't found the table: no depth-only guess at it, the picker says why."""
    grabbed = Mock()
    grabbed.grab.side_effect = NoTableMask(
        "the segmenter didn't see the table in 3 s (/perception/object_detections_raw: no table mask)"
    )
    node, ctx = make([[press("stop")]], mock=False, camera=Mock(return_value=grabbed))
    with pytest.raises(Cancelled):
        node._place_here({}, ctx)
    picker = picker_panels(ctx)[0]
    assert picker["objects"] == [] and "can't make out the table" in picker["panel"]["message"]
    assert "isn't sending images" not in picker["panel"]["message"]


def test_an_uncalibrated_camera_still_lets_the_marked_spot_place(make):
    """Before the scene camera is calibrated there is no tf from it to the arm: the picker says so (not "isn't sending
    images") and Use marked spot still places."""
    grabbed = Mock()
    grabbed.grab.side_effect = RuntimeError("no tf arm_mount <- scene_camera_color_optical_frame (LookupException)")
    marked = {"x": 0.9, "y": -0.2, "table_z": 0.2, "time": time.time() - 60}
    node, ctx = make([[press("marked")]], mock=False, marked=marked, camera=Mock(return_value=grabbed))
    node._place_here({}, ctx)
    picker = picker_panels(ctx)[0]
    text = picker["panel"]["message"].replace("</>\n<body-sm-light>", " ")
    assert picker["objects"] == [] and "doesn't know where the scene camera is" in text and "isn't sending" not in text
    assert [b["label"] for b in picker["panel"]["buttons"]] == ["Look again", "Use marked spot", "Stop"]
    assert node._act.call_args.args[1] == {}  # {} = the marked spot


def picker_ids_of(scene):
    found = spots.find_spots(scene, footprint_r=PLAN.BOWL_RADIUS + PLAN.LIP_WIDTH)
    return [o["instance_id"] for o in spots.ui_objects(found.spots, scene)]


@pytest.fixture(autouse=True)
def _no_ui_wrap(monkeypatch):
    """Messages are compared whole here; capability_ui's own tests cover the UI's line wrapping."""
    from capability_ui import panels as ui_panels

    monkeypatch.setattr(ui_panels, "WRAP_CHARS", 10**6)


# -- the picture picker (picker_view): the table as a picture, the container's outline at the spot with the most room


def test_the_picture_picker_shows_the_spot_and_places_there(make):
    node, ctx = make([[press("place")]])
    node.cfg["picker_view"] = True
    result = node._place_here({}, ctx)
    action, params, _ = node._act.call_args.args
    assert action == "place_here"
    assert params["table_z"] == pytest.approx(spots.MOCK_TABLE["z"] + CFG["table_z_bias"], abs=0.003)
    x, y = params["x"], params["y"]
    assert 0.70 <= np.hypot(x, y) <= 1.10  # in reach
    for _, (x0, y0), (x1, y1), _ in spots.MOCK_BOXES:  # clear of the cup and the microwave
        gap = np.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1))
        assert gap >= PLAN.BOWL_RADIUS + PLAN.LIP_WIDTH + CFG["spot_clearance"] - 0.015
    assert result["spot"] == params
    picker = picker_panels(ctx)[0]
    assert picker["panel"]["message"].startswith("The picture shows the table") and picker["objects"] is None
    assert [b["label"] for b in picker["panel"]["buttons"]] == ["Place here", "Look again", "Stop"]
    assert ctx.overlays and ctx.overlays[0].shape == (500, 800, 3)  # the picture, on the overlay feed
    assert ctx.overlay_visible == [True, False]  # shown while asking, hidden after
    looking = [x for x in ctx.sent if x["panel"] and x["panel"]["message"] == ui.LOOKING]
    assert looking and [b["label"] for b in looking[0]["panel"]["buttons"]] == ["Stop"]  # Stop works while it looks


def _picker_view():
    """The view the mock picker shows (node._fuse on the made-up table)."""
    return table_view.fuse(
        [spots.synthetic_scene()],
        footprint_r=PLAN.BOWL_RADIUS + PLAN.LIP_WIDTH,
        edge_margin=CFG["spot_edge_margin"],
        clearance=CFG["spot_clearance"],
        reach=tuple(CFG["reach"]),
        max_tilt_deg=CFG["max_table_tilt_deg"],
    )


def _image_tap(v, x, y, size=(640, 400)):
    ((u, w),), _ = table_view.project(v, [[x, y, float(spots.plane_z(v.plane, x, y))]])
    return {
        "type": "image_tapped",
        "stream_id": "engine/overlay",
        "tap_point": [u * size[0] / 800, w * size[1] / 500],
        "image_size": list(size),
    }


def test_a_tap_on_the_picture_moves_the_spot_and_places_there(make):
    """The user taps a green part of the picture away from the offered spot: the outline moves there (a new
    overlay frame), the panel says so, and Place here places at the tapped spot."""
    v = _picker_view()
    ii, jj = np.nonzero(v.free)
    xs, ys = v.lo[0] + (ii + 0.5) * v.cell, v.lo[1] + (jj + 0.5) * v.cell
    k = int(np.argmax(np.hypot(xs - v.spot["x"], ys - v.spot["y"])))
    x, y = float(xs[k]), float(ys[k])
    assert np.hypot(x - v.spot["x"], y - v.spot["y"]) > 0.12
    node, ctx = make([[_image_tap(v, x, y)], [press("place")]])
    node.cfg["picker_view"] = True
    node._place_here({}, ctx)
    _, params, _ = node._act.call_args.args
    assert np.hypot(params["x"] - x, params["y"] - y) <= v.cell + 1e-6
    assert params["table_z"] == pytest.approx(spots.MOCK_TABLE["z"] + CFG["table_z_bias"], abs=0.003)
    assert ui.VIEW_TAPPED in [p["message"] for p in ctx.panels()]
    assert len(ctx.overlays) >= 2  # the picture again, with the outline where it was tapped
    assert not np.array_equal(
        ctx.overlays[0].data if hasattr(ctx.overlays[0], "data") else ctx.overlays[0],
        ctx.overlays[-1].data if hasattr(ctx.overlays[-1], "data") else ctx.overlays[-1],
    )


def test_a_tap_where_the_container_does_not_fit_keeps_the_spot(make):
    """A tap on an object on the table: the panel says the container doesn't fit there, and Place here places at
    the spot that was offered."""
    v = _picker_view()
    _, (x0, y0), (x1, y1), _ = spots.MOCK_BOXES[0]
    node, ctx = make([[_image_tap(v, (x0 + x1) / 2, (y0 + y1) / 2)], [press("place")]])
    node.cfg["picker_view"] = True
    node._place_here({}, ctx)
    _, params, _ = node._act.call_args.args
    assert np.hypot(params["x"] - v.spot["x"], params["y"] - v.spot["y"]) < 1e-3
    refused = [p["message"] for p in ctx.panels() if "doesn't fit" in p["message"]]
    assert refused and "tap inside the green" in refused[0]


def test_the_picture_picker_looks_again(make):
    node, ctx = make([[press("look")], [press("place")]])
    node.cfg["picker_view"] = True
    node._place_here({}, ctx)
    assert len(picker_panels(ctx)) == 2 and node._act.call_count == 1


def test_the_picture_picker_says_why_there_is_no_spot(make):
    grabbed = Mock()
    grabbed.grab.side_effect = NoTableMask("the segmenter didn't see the table in 3 s (x: no table mask)")
    node, ctx = make([[press("stop")]], mock=False, camera=Mock(return_value=grabbed))
    node.cfg["picker_view"] = True
    with pytest.raises(Cancelled):
        node._place_here({}, ctx)
    picker = picker_panels(ctx)[0]
    assert "can't make out the table" in picker["panel"]["message"]
    assert [b["label"] for b in picker["panel"]["buttons"]] == ["Look again", "Stop"] and not ctx.overlays
    node._act.assert_not_called()


def test_the_picture_picker_falls_back_to_sam3_without_the_segmenters_table(make):
    """No table mask from the segmenter (a counter seen edge-on): the same look with SAM3's table masks."""
    sam3 = Mock()
    grabbed = Mock()
    grabbed.grab.side_effect = lambda *a, sam3=None, **k: (
        spots.synthetic_scene() if sam3 is not None else (_ for _ in ()).throw(NoTableMask("didn't see the table"))
    )
    make_sam3 = Mock(return_value=sam3)
    node, ctx = make([[press("place")]], mock=False, camera=Mock(return_value=grabbed), sam3=make_sam3)
    node.cfg.update(picker_view=True, table_sam3_prompt="table top")
    node._place_here({}, ctx)
    make_sam3.assert_called_once_with(node, CFG["sam3_service"], "table top", 0.5, CFG["scene_color_topic"])
    assert grabbed.grab.call_args.kwargs["sam3"] is sam3
    assert node._act.call_count == 1 and ctx.overlays  # placed from SAM3's picture
    said = [x["panel"]["message"] for x in ctx.sent if x["panel"]]
    assert said.index(ui.LOOKING) < said.index(ui.LOOKING_HARDER)  # told it's taking longer before SAM3's look


def test_the_picture_picker_takes_the_table_from_odom3ds_table_clear(make):
    grabbed = Mock()
    grabbed.grab.side_effect = lambda *a, **k: spots.synthetic_scene()
    camera = Mock(return_value=grabbed)
    node, ctx = make([[press("place")]], mock=False, camera=camera)
    node.cfg.update(picker_view=True, table_clear_topic="/perception/table_clear")
    node.count_publishers = Mock(return_value=1)
    node._place_here({}, ctx)
    assert camera.call_args.args[-1] == "/perception/table_clear"  # subscribed: odom3d works it out only then
    assert grabbed.grab.call_count == CFG["view_frames"] and all(c.kwargs["clear"] for c in grabbed.grab.call_args_list)
    assert node._act.call_count == 1 and ctx.overlays


def all_taken():
    """odom3d's table_clear with no clear part: the whole top is taken."""
    sc = spots.synthetic_scene()
    return spots.Scene(sc.depth_m, sc.K, sc.T, sc.labels, [(spots.TAKEN_CLASS, 1)] + sc.objects[1:])


@pytest.mark.parametrize(
    "from_clear, clear_grabs",
    [
        (NoTableMask("odom3d didn't see the table"), 1),  # it tracks no table there
        (RuntimeError("no new frame from the scene camera since the last one"), 1),  # it stopped publishing
        (all_taken, CFG["view_frames"]),  # its table has no room
    ],
    ids=["no table", "stalled", "no room"],
)
def test_the_picture_picker_falls_back_to_the_segmenter_without_a_spot_from_table_clear(make, from_clear, clear_grabs):
    """No spot from odom3d's table_clear, whatever the reason: the same look with the segmenter's table."""

    def grab(*args, clear=False, **kwargs):
        if not clear:
            return spots.synthetic_scene()
        if isinstance(from_clear, Exception):
            raise from_clear
        return from_clear()

    grabbed = Mock()
    grabbed.grab.side_effect = grab
    node, ctx = make([[press("place")]], mock=False, camera=Mock(return_value=grabbed))
    node.cfg.update(picker_view=True, table_clear_topic="/perception/table_clear")
    node.count_publishers = Mock(return_value=1)
    node._place_here({}, ctx)
    sources = [c.kwargs["clear"] for c in grabbed.grab.call_args_list]
    assert sources == [True] * clear_grabs + [False] * CFG["view_frames"]
    assert node._act.call_count == 1 and ctx.overlays  # placed from the segmenter's picture


def test_the_picture_picker_skips_a_table_clear_nobody_publishes(make):
    """A deployment whose odom3d is from before table_clear: no wait for it, the segmenter's table as before."""
    grabbed = Mock()
    grabbed.grab.side_effect = lambda *a, **k: spots.synthetic_scene()
    camera = Mock(return_value=grabbed)
    node, ctx = make([[press("place")]], mock=False, camera=camera)
    node.cfg.update(picker_view=True, table_clear_topic="/perception/table_clear")
    node.count_publishers = Mock(return_value=0)
    node._place_here({}, ctx)
    assert camera.call_args.args[-1] == ""
    assert not any(c.kwargs["clear"] for c in grabbed.grab.call_args_list) and node._act.call_count == 1


def test_the_picture_picker_doesnt_ask_sam3_when_the_camera_is_down(make):
    grabbed = Mock()
    grabbed.grab.side_effect = RuntimeError("no depth or camera_info from the scene camera")
    node, ctx = make([[press("stop")]], mock=False, camera=Mock(return_value=grabbed))
    node.cfg.update(picker_view=True, table_sam3_prompt="table top")
    with pytest.raises(Cancelled):
        node._place_here({}, ctx)  # the default Sam3 stand-in raises if it is made
    assert grabbed.grab.call_count == 1


def test_placed_but_not_back_at_the_start_is_said_not_retried():
    from place_container import ui as pui

    said = pui.placed_message("back to the start: a joint moves 173 deg (empty hand: big_turn allows it)")
    assert "on the table" in said and "stayed by it" in said and "back at its start" not in said
    assert pui.placed_message(None) == pui.PLACED


# -- which rule orders the spots: the microwave's where it is seen (the kitchen counter), the preferred spot elsewhere


def _look_args(make, microwave_points, preferred, cups=(), **cfg):
    """(avoid, prefer) _look_with hands _fuse, with the segmenter seeing the microwave or not, and `cups`
    [(x, y, score)] of the drink cup class."""
    node, _ = make()
    node.cfg.update(place_away_from="microwave", place_away_gap=0.15, preferred_spot=preferred, **cfg)
    camera = Mock()
    camera.object_centres.return_value = list(cups)
    camera.grab.side_effect = lambda *a, **k: SimpleNamespace(stamp=time.time())
    camera.object_points.return_value = microwave_points
    node._fuse = Mock(return_value=SimpleNamespace())
    node._look_with(SimpleNamespace(camera=camera, checkpoint=lambda: None), None)
    camera.object_points.assert_called_once_with("microwave")
    _, avoid, prefer = node._fuse.call_args.args
    return avoid, prefer


def test_where_the_microwave_is_seen_its_rule_orders_the_spots_even_with_a_preferred_spot(make):
    points = np.array([[0.9, 0.3], [0.95, 0.35]])
    avoid, prefer = _look_args(make, points, [0.49, -0.17])
    assert avoid is points and prefer is None


def test_where_the_microwave_is_not_seen_the_preferred_spot_orders_them(make):
    assert _look_args(make, None, [0.49, -0.17]) == (None, (0.49, -0.17))


def test_no_preferred_spot_and_no_microwave_the_spots_nearest_the_arm(make):
    assert _look_args(make, None, [0.0, 0.0]) == (None, None)


def test_the_preferred_spot_uses_preferred_reach_and_the_microwave_rule_reach(make):
    """The feeding spot (0.52 m out) is closer than the counter's reach starts: offered only with preferred_reach."""
    node, _ = make(mock=False)
    node.cfg.update(preferred_reach=[0.45, 1.10], reach_filter=False, reach_filter_greedy=True)
    near = (0.49, -0.17)
    scene = spots.synthetic_scene()
    node._hand_exclusion = lambda: ()
    v_pref = node._fuse([scene], None, near)
    v_away = node._fuse([scene], np.array([[2.0, 2.0]]), None)

    def r_min(v):
        ii, jj = np.nonzero(v.free)
        return float(np.hypot(v.lo[0] + (ii + 0.5) * v.cell, v.lo[1] + (jj + 0.5) * v.cell).min()) if len(ii) else None

    assert r_min(v_away) is None or r_min(v_away) >= 0.70 - 0.01
    assert r_min(v_pref) is not None and r_min(v_pref) < 0.70


# -- the feeding spot beside the fork holder (a "drink cup" to the segmenter), wherever the chair parks

HOLDER, OFFSET = (0.548, 0.013), [-0.054, -0.181]  # 2026-12-08: the holder, and the container beside it from it
FEED = dict(
    preferred_next_to="drink cup",
    preferred_offset=OFFSET,
    preferred_next_to_radius=0.25,
    preferred_next_to_min_score=0.5,
)
SPOT = [HOLDER[0] + OFFSET[0], HOLDER[1] + OFFSET[1]]


@pytest.mark.parametrize("shift", [(0.0, 0.0), (0.12, -0.08), (-0.10, 0.15)])
def test_the_feeding_spot_follows_the_fork_holder_wherever_the_chair_parks(make, shift):
    """The chair parked `shift` off (the table, holder and cup all move by it in arm_mount): the container's target
    is the holder's offset, not the fixed spot; the real cup further along the table is not taken for the holder."""
    holder = (HOLDER[0] + shift[0], HOLDER[1] + shift[1], 0.71)
    cup = (0.892 + shift[0], -0.375 + shift[1], 0.48)
    _, prefer = _look_args(make, None, SPOT, cups=[cup, holder], **FEED)
    assert prefer == pytest.approx((holder[0] + OFFSET[0], holder[1] + OFFSET[1]), abs=1e-3)


def test_no_fork_holder_near_where_it_was_falls_back_to_the_fixed_spot(make):
    _, prefer = _look_args(make, None, SPOT, cups=[(0.892, -0.375, 0.9)], **FEED)
    assert prefer == tuple(SPOT)


def test_the_microwave_still_wins_over_the_fork_holder(make):
    points = np.array([[0.9, 0.3]])
    avoid, prefer = _look_args(make, points, SPOT, cups=[(*HOLDER, 0.7)], **FEED)
    assert avoid is points and prefer is None
