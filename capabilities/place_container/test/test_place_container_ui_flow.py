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

from place_container import place_map, spots, table_view, ui  # noqa: E402
from place_container.scene import NoTableMask  # noqa: E402

METHODS = {
    "_place_here",
    "_place_here_run",
    "_looking",
    "_pick_spot",
    "_map_name",
    "_map_look",
    "_spot_for_tap",
    "_panel_title",
    "_pick_spot_map",
    "_find_spots",
    "_pick_spot_view",
    "_look",
    "_look_with",
    "_fuse",
    "_hand_exclusion",
    "_preferred_spot",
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
    cls.body.append(ast.parse('ITEM = "container"').body[0])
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
    "place_map": "",
    "place_map_plan_tol_deg": 0.1,
    "place_map_lineup_deg": 3.0,
    "place_map_hz": 50.0,
    "place_map_frames": 5,
    "place_map_max_tilt_deg": 5.0,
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
            place_map=place_map,
            MAP_STALE_S=2.0,
            NO_STOP_S=0.05,
            contextlib=contextlib,
            threading=threading,
            SimpleNamespace=SimpleNamespace,
            _image_msg=lambda image: image,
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
    assert ctx.panels()[-1]["title"].endswith("not started") and ctx.panels()[-1]["buttons"][0]["label"] == "OK"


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
    assert "still closed on the container" in last["message"]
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
    assert last["title"] == "Couldn't place the container"
    assert text.startswith("The arm is still holding the container. It touched something 4 cm sooner than expected")
    assert "Have someone hold the container" in text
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
    assert picker["objects"] == [] and "calibration isn't loaded" in text and "isn't sending" not in text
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
    assert picker["panel"]["message"].startswith("Green shows where the container fits") and picker["objects"] is None
    assert [b["label"] for b in picker["panel"]["buttons"]] == ["Place here", "Look again", "Stop"]
    assert ctx.overlays and ctx.overlays[0].shape == (500, 800, 3)  # the picture, on the overlay feed
    assert ctx.overlay_visible == [True, False]  # shown while asking, hidden after
    looking = [x for x in ctx.sent if x["panel"] and x["panel"]["message"] == ui.LOOKING]
    assert looking and looking[0]["panel"]["buttons"] == []  # no Stop yet (test_a_second_tap ...)


def test_a_second_tap_on_what_opened_the_picker_does_not_stop_it(make):
    """The Stop that would be under that tap isn't there for NO_STOP_S, however quick the look is (2026-12-10)."""
    node, ctx = make([[]], mock=False)
    run_ui = RunUI(ctx, "Placing the container", cancel=ctx.cancel)
    type(node)._looking.__wrapped__.__globals__["NO_STOP_S"] = 0.3
    shown, t0 = [], time.monotonic()
    real = ctx.update_user_panel

    def watched(panel_json=None, **kw):
        shown.append((time.monotonic() - t0, [b["label"] for b in panel_json["buttons"]]))
        return real(panel_json=panel_json, **kw)

    ctx.update_user_panel = watched
    with node._looking(ctx, run_ui, ui.LOOKING):
        pass  # at once
    assert time.monotonic() - t0 >= 0.3
    assert shown[0][1] == [] and all(t >= 0.3 for t, labels in shown if "Stop" in labels)


def test_a_changed_message_does_not_bring_the_stop_early_but_keeps_it(make):
    node, ctx = make([[]], mock=False)
    run_ui = RunUI(ctx, "Placing the container", cancel=ctx.cancel)
    type(node)._looking.__wrapped__.__globals__["NO_STOP_S"] = 0.2
    with node._looking(ctx, run_ui, ui.LOOKING) as say:
        say(ui.LOOKING_HARDER)
        assert ctx.sent[-1]["panel"]["buttons"] == []
        time.sleep(0.4)
        assert ctx.sent[-1]["panel"]["buttons"] == [STOP]
        say(ui.LOOKING)
        assert ctx.sent[-1]["panel"]["buttons"] == [STOP]


def test_a_long_look_can_be_stopped(make):
    node, ctx = make([[]], mock=False)
    run_ui = RunUI(ctx, "Placing the container", cancel=ctx.cancel)
    with pytest.raises(Cancelled):
        with node._looking(ctx, run_ui, ui.LOOKING):
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:  # the look, until Stop's cancel reaches it
                ctx.checkpoint()
                if any(p["panel"] and p["panel"]["buttons"] == [STOP] for p in ctx.sent) and not ctx.events:
                    ctx.push(press("stop"))
                time.sleep(0.01)
    assert run_ui.user_stopped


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
    assert refused and "Tap inside the green" in refused[0]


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
    assert "container is down" in said and "still next to it" in said and "back at its start" not in said
    assert pui.placed_message(None) == pui.PLACED
    assert pui.placed_message(None, "PLANNING_FAILED IK_FAIL") == pui.NOT_HOME


# -- the map picker: the table measured once and held ----------------------------------------------------------------


def _map_scene(tilt_deg=0.0, shift=0):
    """spots.synthetic_scene's bare table in colour; `tilt_deg`: seen that much tilted; `shift`: its picture that many
    pixels over."""
    scene = spots.synthetic_scene(boxes=())
    z = scene.depth_m
    v, u = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
    ray = np.stack([(u - scene.K[0, 2]) / scene.K[0, 0], (v - scene.K[1, 2]) / scene.K[1, 1], np.ones(z.shape)], -1)
    p = (ray * z[..., None]) @ scene.T[:3, :3].T + scene.T[:3, 3]
    on = (z > 0) & (np.abs(p[..., 2] - spots.MOCK_TABLE["z"]) < 0.01)
    room = np.kron(np.random.default_rng(0).integers(0, 90, (50, 80, 1)), np.ones((8, 8, 1)))
    scene.rgb = np.where(on[..., None], np.array([215, 195, 175]), room).astype(np.uint8)
    scene.rgb = np.roll(scene.rgb, shift, axis=1)
    a = np.radians(tilt_deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    about = np.array([0.85, 0.0, spots.MOCK_TABLE["z"]])
    scene.T = scene.T.copy()
    scene.T[:3, :3], scene.T[:3, 3] = Ry @ scene.T[:3, :3], Ry @ (scene.T[:3, 3] - about) + about
    return scene


class MapCamera:
    """scene.SceneCamera for the map picker: `measures`, what each measurement (a batch of 5 frames, on the action's
    own thread) sees; `live`, what the live picture does. `after` is called every nth live frame."""

    def __init__(self, measures, live, after=None, nth=8):
        self.measures, self.live, self.after, self.nth = measures, live, after, nth
        self.main, self.n_main, self.n_live, self.stamp = threading.current_thread(), 0, 0, 0.0
        self.lock = threading.Lock()

    def newest_stamp(self):
        return self.stamp

    def grab(self, timeout_s, checkpoint=lambda: None, newer_than=None):
        checkpoint()
        with self.lock:
            self.stamp += 1.0
            stamp = self.stamp
        if threading.current_thread() is self.main:
            kw = self.measures[min(self.n_main // 5, len(self.measures) - 1)]
            self.n_main += 1
        else:
            time.sleep(0.005)
            kw = self.live
            self.n_live += 1
            if self.after is not None and self.n_live % self.nth == 0:
                self.after()
        scene = _map_scene(**kw)
        scene.stamp = stamp
        return scene


def _with_map(make, measures, script, live=None, push=()):
    xs, ys = np.meshgrid(np.arange(0.6, 1.1, 0.02), np.arange(-0.3, 0.3, 0.02), indexing="ij")
    pmap = SimpleNamespace(
        x=xs.ravel(),
        y=ys.ravel(),
        ok=np.ones(xs.size, bool),
        hand=np.full(xs.size, "-30 deg"),
        step=0.02,
        table_z=spots.MOCK_TABLE["z"] + CFG["table_z_bias"],
        start_off_deg=lambda q: 0.0,
        route=lambda k: [],
    )
    pmap.x0, pmap.y0 = pmap.x.min(), pmap.y.min()
    for name in ("cell", "at", "bounds"):
        setattr(pmap, name, getattr(place_map.PlaceMap, name).__get__(pmap))
    pmap.grid = np.arange(xs.size).reshape(xs.shape)
    k = int(pmap.at(0.85, 0.05))
    scene = spots.synthetic_scene()
    (uv,), _ = spots.project(np.array([[pmap.x[k], pmap.y[k], spots.MOCK_TABLE["z"]]]), scene.K, scene.T)
    touch = {
        "type": "image_tapped",
        "stream_id": place_map.SCENE_STREAM,
        "tap_point": [float(c) for c in uv],
        "image_size": [640, 400],
    }
    cam = MapCamera(measures, live or {}, after=lambda: [ctx.push(touch if e == "tap" else e) for e in push])
    script = [[touch if e == "tap" else e for e in events] for events in script]
    node, ctx = make(script, mock=False, camera=lambda *a: cam)
    node.cfg["place_map"] = "counter"
    node._place_map = lambda: pmap
    node.arm.raw_joints.return_value = np.zeros(7)
    node._act.return_value = {"executed": True}
    return node, ctx, k, cam


def test_the_spots_hold_still_while_the_user_picks(make):
    """2026-12-10: single frames that looked past the tilt limit put every spot out, and the picked one with them."""
    node, ctx, k, cam = _with_map(make, [{}], [["tap"]], live=dict(tilt_deg=7.0), push=[press("place")])
    node._place_here({}, ctx)
    assert cam.n_live >= 8  # the live picture went on, every frame of it tilted
    assert node._act.call_args.args[1]["map_spot"] == k
    assert not any("calibration" in p["message"] for p in ctx.panels())
    assert ui.MAP_CHECK in [p["message"] for p in ctx.panels()]
    assert cam.n_main == 10  # 5 frames to pick on, 5 at Place here


@pytest.mark.parametrize("change", [dict(shift=20), dict(tilt_deg=8.0)])
def test_a_chair_that_moved_is_picked_for_again(make, change):
    node, ctx, k, _ = _with_map(make, [{}, change, {}], [], push=["tap", press("place")])
    node._place_here({}, ctx)
    asked = [s["panel"]["message"] for s in picker_panels(ctx)]
    assert node._act.call_count == 1
    assert any(m.startswith(ui.MAP_GONE) or "calibration" in m for m in asked[1:])


def test_a_table_too_tilted_at_first_is_measured_again_until_it_is_not(make):
    node, ctx, k, cam = _with_map(make, [dict(tilt_deg=8.0), {}], [[]], push=["tap", press("place")])
    node._place_here({}, ctx)
    assert any("calibration" in p["message"] for p in ctx.panels())
    assert node._act.call_args.args[1]["map_spot"] == k


def test_the_live_picture_is_over_when_the_picker_is(make):
    """No thread of the picker's is left to write over the place's panels, or to wait on a camera that has gone."""
    node, ctx, k, cam = _with_map(make, [{}], [["tap"]], push=[press("place")])
    before = threading.active_count()
    node._place_here({}, ctx)
    assert threading.active_count() <= before
    n = cam.n_live
    time.sleep(0.1)
    assert cam.n_live == n


def test_no_phase_is_offered_as_pausable(make):
    """A pause is only taken between motions: one pressed during a carry would do nothing until it ended."""
    node, ctx = make()
    seen = []
    ctx.progress = lambda phase, pct, message="", pausable=True: seen.append((phase, pausable))
    pctx = type(node)._place_here.__globals__["_PanelContext"](ctx, "place")
    pctx.progress("carry", 0.0)
    pctx.progress("look", 0.0, pausable=True)  # a step that says so still can
    assert seen == [("carry", False), ("look", True)]
