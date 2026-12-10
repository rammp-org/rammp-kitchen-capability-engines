"""fridge_hook.close_view over door_common.ui_view: what the UI shows while close_base looks and plans. Runs on numpy,
OpenCV and ramms_ui_tools alone: a fake RunUI and a synthetic camera (no ROS: the live feed is not started)."""

import pickle
import time
from pathlib import Path

import numpy as np
from door_common import ui_layers as ul
from door_common import ui_view as uv
from ramms_ui_tools.parking import StatusPill
from ramms_ui_tools.progress import Checklist, WaitPill
from ramms_ui_tools.render import render

from fridge_hook import close_view as cv

ROOT = Path(__file__).resolve().parents[3]
# close_base's lines (base_close.run), holding: two turns of the hand refused, the third chosen
LOOKING = "close_base: looking at the open door (scene camera)"
PLANNING = "close_base: planning round the door (open 92 deg)"
DECLINED = "close_base: option {n} declined (the hand turned +0 deg): reach-round: no level plan to the waypoint"
CHOSEN = "close_base: plan: Close line 41.0 cm with 25.0 cm of forward base travel"
AFTER = [
    "close_base: reaching round the door",
    "close_base: pushing the door shut, the wheelchair driving forward",
    "close_base: moving the arm back home",
]
# the open door as base_close.view_door gives it (free edge, normal, hinge side), the 12-09 park's look
DOOR = {"handle": [0.60, 0.14, 0.62], "normal": [0.03, -1.0, 0.0], "hinge": [1.03, 0.15, 0.62]}
ROUTE = [[0.45, -0.05, 0.62], [0.50, 0.30, 0.62], [0.66, 0.24, 0.62], [0.66, 0.24, 0.62], [0.95, -0.05, 0.62]]


class FakeUI:
    def __init__(self):
        self.panels, self.overlay = [], []

    def moving(self, text, pct=None, phase=""):
        self.panels.append((text, pct, phase))

    def show_overlay(self):
        self.overlay.append(True)

    def hide_overlay(self):
        self.overlay.append(False)


def _frame():
    """A 640x400 camera behind the chair, looking along +x (arm frame) at the door."""
    K = np.array([[500.0, 0, 320], [0, 500.0, 200], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # camera z = arm x, camera x = -arm y
    T[:3, 3] = [-0.30, 0.05, 0.90]
    return {"rgb": np.full((400, 640, 3), 90, np.uint8), "K": K, "base_T_cam": T}


def _view(ui=None, holding=False, clock=None):
    view = cv.CloseView(ui or FakeUI(), cv.script(holding), clock=clock or time.monotonic)
    view.begin()  # no engine: no live feed
    return view


def _overlay(view, now=None):
    f = _frame()
    return view.overlay(np.linalg.inv(f["base_T_cam"]), f["K"], (640, 400), now)


def _of(overlay, kind):
    return [x for x in overlay.layers if type(x) is kind]


def _plan(view, refused=2):
    """close_base's look and search as base_close.run says and hands them: `refused` options, then the chosen one."""
    view.say(LOOKING)
    view.say(PLANNING)
    view.on_look(_frame(), "scene", 1, DOOR, None)
    for n in range(1, refused + 1):
        view.leg(ROUTE[:3], False)
        view.say(DECLINED.format(n=n))
    view.leg(ROUTE, True)
    view.say(CHOSEN)


def test_the_panel_follows_the_close_and_counts_its_options():
    ui = FakeUI()
    view = _view(ui, holding=True)
    _plan(view)
    for line in AFTER:
        view.say(line)
    steps = cv.steps(True)
    assert [t for t, _, _ in ui.panels] == [
        steps[cv.LOOKING_STAGE][0],
        steps[cv.PLANNING_STAGE][0].format(n=1),
        steps[cv.PLANNING_STAGE][0].format(n=2),
        steps[cv.PLANNING_STAGE][0].format(n=3),
        "Found a way round the door. The arm is about to move.",
        "Reaching round the fridge door with the container in the hand.",
        "Pushing the fridge door shut with the container in the hand. The arm and the wheelchair are moving.",
        "Moving the arm back.",
    ]
    pcts = [p for _, p, _ in ui.panels]
    assert pcts == sorted(pcts)  # the bar never goes back
    assert ui.overlay == [True, False]  # up at the look, down as the arm reaches round


def test_the_routes_on_the_scene_camera_and_the_close_words_on_the_card():
    t = [100.0]
    view = _view(clock=lambda: t[0])
    view.say(LOOKING)
    view.say(PLANNING)
    view.on_look(_frame(), "scene", 1, DOOR, None)
    ov = _overlay(view)
    assert _of(ov, Checklist)[0].steps == cv.STEPS_CARD == ("Look", "Plan", "Close")
    assert len(_of(ov, ul.Reticle)) == 1  # the ring on the door's free edge, where the hand reaches round
    view.leg(ROUTE[:3], False)
    (trying,) = _of(_overlay(view), ul.PathPreview)
    assert trying.state == ul.TRYING
    view.say(DECLINED.format(n=1))
    t[0] += 0.1
    assert [p.state for p in _of(_overlay(view), ul.PathPreview)] == [ul.REJECTED]  # fading out in grey
    view.leg(ROUTE, True)
    view.say(CHOSEN)
    ov = _overlay(view)
    assert [p.state for p in _of(ov, ul.PathPreview)] == [ul.ACCEPTED] and _of(ov, StatusPill)[0].text == uv.PATH_CLEAR
    (card,) = _of(ov, ul.FromAbove)
    assert card.door == (tuple(DOOR["hinge"][:2]), tuple(DOOR["handle"][:2]))  # the open door from above
    assert _of(ov, Checklist)[0].current == 2 and _of(ov, Checklist)[0].steps == cv.STEPS_CARD
    pickle.dumps(ov)  # the feed draws it in a worker process
    img = render(np.full((400, 640, 3), 90, np.uint8), ov, bgr=True, aspect=1.0, height=720)
    assert img.shape == (720, 720, 3)


def test_the_look_pill_names_the_door():
    view = _view()
    view.say(LOOKING)
    view.on_look(_frame(), "scene", 1, DOOR, None)  # before the planning line: still looking
    assert [p.text for p in _of(_overlay(view), WaitPill)] == [cv.LOOKING_PILL]


def test_a_refused_close_leaves_its_last_frame_up_and_a_stop_takes_it_down():
    ui = FakeUI()
    view = _view(ui, holding=True)
    view.say(LOOKING)
    view.say(PLANNING)
    view.on_look(_frame(), "scene", 1, DOOR, None)
    view.leg(ROUTE[:3], False)
    view.say(DECLINED.format(n=1))
    view.end(failed=True)
    assert ui.overlay == [True]  # still shown: the orchestrator takes it down when the action ends
    ov = _overlay(view)
    assert ov.message == uv.FAILED[1] and _of(ov, Checklist)[0].failed  # "No safe way found"
    assert [p.state for p in _of(ov, ul.PathPreview)] == [ul.REJECTED]
    for failed, after in ((False, []), (True, AFTER[:1])):  # a Stop or a success: down now; once moving: already
        other = FakeUI()
        v = _view(other)
        _plan(v, refused=0)
        for line in after:
            v.say(line)
        v.end(failed=failed)
        assert other.overlay == [True, False]


def test_the_node_shows_it_for_a_ui_close_only_and_ends_it_once():
    node = (ROOT / "capabilities/fridge_hook/fridge_hook/node.py").read_text()
    close = node[node.index("    def _close_base(") :]
    close = close[: close.index("\n    def ", 10)]
    assert 'if self.cfg.get("ui_planning_view") and getattr(self, "_ui", None) is not None:' in close
    assert "view=view" in close and close.count("view.end(failed=failed)") == 1
    assert close.index("failed = False\n        except Cancelled:") < close.index("except dc.Refused")
