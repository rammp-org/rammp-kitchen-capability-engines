"""fridge_hook.ui_view over door_common.ui_view: what the UI shows while an open looks and plans. Runs on numpy, OpenCV
and ramms_ui_tools alone: a fake RunUI, a fake planner, a synthetic camera (no ROS: the live feed is not started)."""

import pickle
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
from door_common import ui_layers as ul
from door_common import ui_view as uv
from ramms_ui_tools.parking import StatusPill
from ramms_ui_tools.progress import Checklist, WaitPill
from ramms_ui_tools.render import render

from fridge_hook import ui_view as fv

PathPreview = ul.PathPreview

ROOT = Path(__file__).resolve().parents[3]
MEASURED = dict(
    handle_centre_to_face_m=0.081,
    pin_behind_face_m=0.019,
    hinge_along_door_m=0.365,
    door_width_m=0.44958,
    door_above_handle_m=0.381,
    door_below_handle_m=0.3937,
    handle_length_m=0.3302,
)
HANDLE, NORMAL, HINGE = [0.881, -0.164, 0.345], [-1.0, 0.0, 0.0], [0.981, 0.201, 0.445]

# the lines of the 12-08 19:49 open on the chair (runs/20261208_194915_open), timestamps cut
OPEN = [
    "===== OPEN: detect, plan the whole open (cuRobo) =====",
    "  look 1: handle [ 0.8809 -0.1632  0.3416]  hinge -  door normal [-1.    -0.001 -0.   ]  door z -",
    "detections agree to 0.6 cm, doors to 0 deg, after 2 look(s); no hinge detected",
    "hinge: handle + measured offset [0.1   0.365 0.   ] (door frame) = [0.981  0.2011 0.4446]",
    "  hook lag 65° declined: back off after hook pull: cuRobo rejects it (LIBRARY_VALIDATION_FAILED: ...)",
    "  hook lag 60° declined: back off after hook pull: cuRobo rejects it (LIBRARY_VALIDATION_FAILED: ...)",
    "  hook preflight: 19.0 s of the 40 s allowed",
    "  preflight selected the stationary hook pull (the hand ends 55 deg behind the door)",
    "approach: 2 leg(s), 4.0 s, one trajectory ...",
    "  gripper after close: 0.678, estimated gap 27.3 mm, motor current 0.050",
    "swing: 1 leg(s), 1.3 s, one trajectory under joint impedance ...",
    "  hook angle from the tool and bar geometry: 92.8°",
    "===== back off after hook pull =====",
    "BACK OFF AFTER HOOK PULL DONE",
    "OPEN OK",
]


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
    """A 640x400 camera 0.6 m behind the handle, looking along +x (arm frame) at it."""
    K = np.array([[500.0, 0, 320], [0, 500.0, 200], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # camera z = arm x, camera x = -arm y
    T[:3, 3] = [0.28, -0.164, 0.40]
    return {"rgb": np.full((400, 640, 3), 90, np.uint8), "K": K, "base_T_cam": T}


def _goal(pos, path="free", hinge=None):
    return types.SimpleNamespace(pos=np.asarray(pos, float), path=path, hinge=hinge, through=None, label="leg")


def _view(ui=None, clock=None):
    view = uv.UiView(ui or FakeUI(), fv.script(MEASURED), clock=clock or time.monotonic)
    view.begin()  # no engine: no live feed
    return view


def _overlay(view, now=None):
    f = _frame()
    return view.overlay(np.linalg.inv(f["base_T_cam"]), f["K"], (640, 400), now)


def _of(overlay, kind):
    return [x for x in overlay.layers if type(x) is kind]


def test_the_panel_follows_the_open_and_counts_the_options():
    ui = FakeUI()
    view = _view(ui)
    view.on_look(_frame(), "1", 1, {"handle": HANDLE, "normal": NORMAL}, None)
    for line in OPEN:
        view.say(line)
    texts = [t for t, _, _ in ui.panels]
    assert texts == [
        fv.LOOKING[0],
        fv.PLANNING[0].format(n=1),
        fv.PLANNING[0].format(n=2),
        fv.PLANNING[0].format(n=3),
        fv.PLANNED[0],
        "Reaching for the handle.",
        "Gripping the handle.",
        "Pulling the door open.",
        "Letting go of the handle.",
        "Moving the hand away from the door.",
        "Moving the arm back.",
    ]
    pcts = [p for _, p, _ in ui.panels]
    assert pcts == sorted(pcts)  # the bar never goes back
    assert ui.overlay == [True, False]  # shown at the look, taken down when the approach starts


def test_a_line_from_another_thread_never_touches_the_panel():
    ui = FakeUI()
    view = _view(ui)
    t = threading.Thread(target=view.say, args=(OPEN[0],))
    t.start()
    t.join()
    assert ui.panels == [] and view.stage == 1  # the stage is still followed


def test_the_planner_answers_pass_through_and_become_routes():
    answers = iter([("plan-a", None), (None, "IK_FAIL"), ("plan-c", None)])

    class Planner:
        def leg(self, goal, q_start, start_pose=None, from_arm=False):
            out = next(answers)
            if out == "raise":
                raise RuntimeError("boom")
            return out

    planner = Planner()
    view = _view()
    view.watch_legs(planner)
    view.say(OPEN[3])  # planning
    assert planner.leg(_goal([0.79, -0.16, 0.45]), None) == ("plan-a", None)
    assert planner.leg(_goal([0.87, -0.16, 0.45]), None, from_arm=True) == (None, "IK_FAIL")
    view.say(OPEN[4])  # declined: that route is refused
    assert planner.leg(_goal([0.79, -0.16, 0.45]), None) == ("plan-c", None)
    routes = view.routes.all()
    assert [r["state"] for r in routes] == ["refused", "trying"]
    assert len(routes[0]["points"]) == 2 and len(routes[0]["bad"]) == 1
    view.say(OPEN[7])  # chosen
    view.say(OPEN[8])  # approach: legs after this are not part of the search
    answers = iter([("late", None)])
    planner.leg(_goal([0.5, 0.3, 0.45]), None)
    assert [r["state"] for r in view.routes.all()] == ["refused", "chosen"]

    class Raising:
        def leg(self, goal, q_start):
            raise ValueError("cuRobo down")

    raising = Raising()
    _view().watch_legs(raising)
    with pytest.raises(ValueError, match="cuRobo down"):
        raising.leg(_goal([0.8, 0, 0.4]), None)


def test_an_arc_leg_follows_the_door_about_the_hinge():
    start, end = np.array([0.8188, -0.1447, 0.4483]), np.array([0.6041, 0.3276, 0.4483])
    pts = uv.leg_points(_goal(end, "arc", HINGE), start)
    r = [np.hypot(*(p[:2] - np.array(HINGE[:2]))) for p in pts]
    assert len(pts) > 10 and np.allclose(pts[-1], end)
    r0, r1 = (np.hypot(*(p[:2] - np.array(HINGE[:2]))) for p in (start, end))
    assert min(r0, r1) - 1e-6 <= min(r) and max(r) <= max(r0, r1) + 1e-6  # about the hinge, not a chord across it
    assert uv.leg_points(_goal(end, "arc", HINGE), None) == [pytest.approx(end)]  # nothing to start from: the goal
    through = types.SimpleNamespace(pos=end, path="through", through=[(start, None), (end, None)])
    assert len(uv.leg_points(through)) == 2


def test_the_bar_moves_with_the_search(monkeypatch):
    monkeypatch.setattr(uv, "PANEL_MIN_S", 0.0)
    ui = FakeUI()
    view = _view(ui)
    view.say(OPEN[0])
    view.on_look(_frame(), "1", 1, {"handle": HANDLE, "normal": NORMAL}, None)
    view.on_look(_frame(), "2", 1, {"handle": HANDLE, "normal": NORMAL}, None)
    view.say(OPEN[3])

    class Planner:
        def leg(self, goal, q_start):
            return ("plan", None)

    planner = Planner()
    view.watch_legs(planner)
    seen = [view.progress()]
    for k in range(20):
        planner.leg(_goal([0.8, -0.16 + 0.01 * k, 0.45]), None)
        seen.append(view.progress())
    assert seen == sorted(seen) and seen[0] == uv.LOOKED and seen[-1] < 1.0  # every leg a step, never "done"
    view.say(OPEN[7])  # a route is chosen
    assert view.progress() == 1.0
    pcts = [p for _, p, _ in ui.panels]
    assert pcts == sorted(pcts) and len(set(pcts)) > 10 and pcts[-1] == uv.BAR_PCT[1]
    texts = [t for t, _, _ in ui.panels]
    assert texts.count(fv.PLANNING[0].format(n=1)) > 10  # the same words, the bar moving under them


def test_white_is_the_best_so_far_and_blue_dashes_the_option_being_checked():
    t = [100.0]
    view = _view(clock=lambda: t[0])
    assert _of(_overlay(view), PathPreview) == []  # nothing before the first look
    view.say(OPEN[0])
    view.on_look(_frame(), "1", 1, {"handle": HANDLE, "normal": NORMAL}, None)
    ov = _overlay(view)
    assert len(_of(ov, ul.Reticle)) == 1 and _of(ov, WaitPill)[0].text == "Looking for the handle"
    assert ov.crop == (120, 0, 520, 400)  # square: the UI's panel is
    view.on_look(_frame(), "2", 1, None, None)  # a look that missed never replaces one that found the handle
    assert len(_of(_overlay(view), ul.Reticle)) == 1
    view.say(OPEN[3])  # searching
    P = [[0.79, -0.16, 0.45], [0.87, -0.16, 0.45], [0.82, -0.14, 0.45], [0.60, 0.33, 0.45]]
    view.leg(P[:2], True)
    view.leg(P[2:], False)
    (trying,) = _of(_overlay(view), PathPreview)
    assert trying.state == ul.TRYING and _of(_overlay(view), Checklist)[0].current == 1
    view.say(OPEN[4])  # declined: option 1 is refused
    t[0] += 0.1
    ov = _overlay(view)
    assert [p.state for p in _of(ov, PathPreview)] == [ul.BEST, ul.REJECTED]  # the part that planned, and the ghost
    assert _of(ov, WaitPill)[0].text == "No plan · trying option 2"  # the refusal's reason, read before the next
    view.leg(P[:2], True)  # option 2 (a path needs two points to be drawn)
    t[0] += 1.5
    ov = _overlay(view)
    assert [p.state for p in _of(ov, PathPreview)] == [ul.BEST, ul.TRYING]  # the ghost has faded
    assert _of(ov, WaitPill)[0].text == "Checking option 2"
    assert [s for _, s in _of(ov, ul.FromAbove)[0].paths] == [ul.BEST, ul.TRYING]
    view.say(OPEN[7])  # preflight selected: chosen
    ov = _overlay(view)
    assert [p.state for p in _of(ov, PathPreview)] == [ul.ACCEPTED] and _of(ov, StatusPill)[0].text == uv.PATH_CLEAR
    assert _of(ov, Checklist)[0].current == 2
    pickle.dumps(ov)  # the feed draws it in a worker process
    img = render(np.full((400, 640, 3), 90, np.uint8), ov, bgr=True, aspect=1.0, height=720)
    assert img.shape == (720, 720, 3)


def test_paths_behind_the_camera_are_cut_at_its_near_plane():
    T = np.linalg.inv(_frame()["base_T_cam"])  # the camera at x 0.28 looking along +x
    K = _frame()["K"]
    (run,) = ul.project_path([[0.20, -0.164, 0.40], [0.88, -0.164, 0.40]], T, K)
    assert run[0] == pytest.approx((320.0, 200.0))  # starts where it crosses the near plane, on the axis
    assert ul.project_path([[0.0, 0, 0.4], [0.1, 0, 0.4]], T, K) == ()  # all behind: nothing
    assert ul.short_reason("cuRobo rejects it (LIBRARY_VALIDATION_FAILED)") == "No plan"
    assert ul.short_reason("tilt 10 deg: no IK at the line-up") == "Out of reach"


def test_a_failure_before_the_arm_moves_leaves_its_last_frame_up():
    ui = FakeUI()
    view = _view(ui)
    view.on_look(_frame(), "1", 1, {"handle": HANDLE, "normal": NORMAL}, None)
    view.say(OPEN[3])
    view.leg([[0.79, -0.16, 0.45], [0.87, -0.16, 0.45]], False)
    view.end(failed=True)
    assert ui.overlay == [True]  # still shown: the orchestrator takes it down when the action ends
    assert [r["state"] for r in view.routes.all()] == ["refused"]
    ov = _overlay(view)
    assert ov.message == uv.FAILED[1] and _of(ov, Checklist)[0].failed
    assert [p.state for p in _of(ov, PathPreview)] == [ul.REJECTED]  # what was tried, in grey
    for failed in (False, True):  # a success, a Stop: down now. A failure once the arm moved: it already was
        other = FakeUI()
        v = _view(other)
        v.on_look(_frame(), "1", 1, {"handle": HANDLE, "normal": NORMAL}, None)
        if failed:
            v.say(OPEN[8])
        v.end(failed=failed)
        assert other.overlay == [True, False]


def test_a_broken_hook_never_stops_the_open():
    logged = []
    view = fv.view(types.SimpleNamespace(), MEASURED, log=logged.append)
    view.begin()
    view.say(OPEN[0])  # no moving() on this ui
    view.on_look({"rgb": None}, "1", 1, {"handle": None}, None)
    view.end()
    assert logged


def test_it_is_on_for_an_open_from_the_ui():
    node = (ROOT / "capabilities/fridge_hook/fridge_hook/node.py").read_text()
    assert '"ui_planning_view": True,' in node
    fragment = (ROOT / "capabilities/fridge_hook/rammp-alternative.yaml").read_text()
    assert "\n  ui_planning_view: true\n" in fragment
    on = 'self.cfg.get("ui_planning_view") and getattr(self, "_ui", None) is not None:'
    assert f'if action_id == "open" and {on}' in node  # an open from the UI (close_base's: test_fridge_hook_close_view)
    assert node.count("view.end(failed=") == 2  # the open's, close_base's
    retry = node.index("if not self._ui_ask_retry(ui, leg[0], label, error):")
    assert node.index("ui.hide_overlay()  # the failed try's last picture", retry) - retry < 300
