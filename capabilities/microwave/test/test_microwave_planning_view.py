"""microwave.ui_view over door_common.ui_view: what the UI shows while the open looks and plans. Runs on numpy and
OpenCV alone: a fake RunUI, a fake self.arm, a synthetic camera, the lines of a real open."""

import types
from pathlib import Path

import numpy as np
import pytest
from door_common import ui_layers as ul
from door_common import ui_view as uv

from microwave import ui_view as mv

ROOT = Path(__file__).resolve().parents[3]
HANDLE, NORMAL, HINGE = [0.6672, -0.1536, 0.3208], [-1.0, 0.013, 0.0], [0.7317, 0.1346, 0.3037]
DET = {"handle": HANDLE, "normal": NORMAL, "hinge": HINGE}


class FakeUI:
    def __init__(self):
        self.panels, self.overlay = [], []

    def moving(self, text, pct=None, phase=""):
        self.panels.append((text, pct, phase))

    def show_overlay(self):
        self.overlay.append(True)

    def hide_overlay(self):
        self.overlay.append(False)


class Arm:
    """self.arm's two planning calls, answering from `answers` (True: planned, False: refused)."""

    def __init__(self, answers):
        self.answers, self.asked = list(answers), []

    def plan_to_pose(self, pos, quat, start_joints, hold=0, *, deadline=None):
        return self._answer(("pose", pos))

    def plan_to_joints(self, q_goal, start_joints, *, deadline=None):
        return self._answer(("joints", q_goal))

    def _answer(self, ask):
        self.asked.append(ask)
        ok = self.answers.pop(0)
        if ok == "raise":
            raise RuntimeError("cuRobo down")
        q = np.linspace([0.0] * 7, [1.0] * 7, 40) if ok else None
        return types.SimpleNamespace(success=ok, q=q, message="" if ok else "IK_FAIL")


def fk(qs):
    """A stand-in arm model: joints 0..1 sweep the tool in front of the door."""
    qs = np.atleast_2d(qs)
    return np.c_[0.55 + 0.05 * qs[:, 0], -0.15 + 0.1 * qs[:, 1], np.full(len(qs), 0.35)]


def _frame():
    """A 640x400 camera 0.4 m in front of the handle, looking along +x (arm frame) at it."""
    K = np.array([[500.0, 0, 320], [0, 500.0, 200], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # camera z = arm x, camera x = -arm y
    T[:3, 3] = [0.25, -0.05, 0.36]
    return {"rgb": np.full((400, 640, 3), 90, np.uint8), "K": K, "base_T_cam": T}


def _view(ui=None):
    view = mv.view(ui or FakeUI())
    view.begin()  # no engine: no live feed
    return view


def _layers(view, kind):
    f = _frame()
    return [x for x in view.overlay(np.linalg.inv(f["base_T_cam"]), f["K"], (640, 400)).layers if type(x) is kind]


Q = [0.1] * 7
IK_FAIL = "cuRobo can't plan it (MotionGenStatus.IK_FAIL: no collision-free joint solution AT the goal)"

# the 12-09 04:10 open on the chair (runs/20261209_041044_open), timestamps cut; ("pose" | "joints", planned) for
# the plans asked in between, ("look", n) for its looks
OPEN = [
    "===== OPEN: grasp + swing =====",
    f"  view pose moved [-13.1 7.1 0.6] cm with the door: {IK_FAIL} -- the fixed view",  # not the search's
    ("joints", True),  # the view pose: not the search's
    "already at the view pose (0.0 cm) -- detecting from here",
    ("look", 1),
    "  look 1: handle [0.6668 -0.1536 0.3214]  hinge [0.7096 0.1133 0.2896]  door normal [-1 0.007 0]",
    ("look", 2),
    "detections agree to 0.2 cm, doors to 1 deg, after 2 look(s); hinges to 0.5 cm",
    ("pose", True),
    ("pose", True),
    ("pose", True),
    "  tilt  0 deg: 1 arm configuration(s) (1 from cuRobo) -> no line-up + straight-in passes",
    "  tilt 10 deg: 9 arm configuration(s) -> no line-up + straight-in passes",
    "  tilt 25 deg: 9 arm configuration(s) -> swing 50 deg fits, 1 deg from the J4/J6 guards",
    ("joints", True),  # the way to the line-up: where every push-open option starts
    "planned in 5.41 s (8 process(es))",
    "to line-up while what follows the swing is checked ...",
    ("pose", True),
    ("pose", False),
    f"  push-open, the hand 0 deg off straight down, fingertips 8.0 cm over the door top: 'up and back': {IK_FAIL}",
    ("pose", False),
    f"  push-open, the hand 0 deg off straight down, fingertips 6.5 cm over the door top: 'up and back': {IK_FAIL}",
    ("pose", True),
    ("pose", True),
    ("pose", True),
    ("pose", True),
    "chosen: tilt 25 deg nose-down, 0 deg from the left, swing 50 deg, line-up 15 cm out; grasp [0.6512 -0.1533]",
    "grasp: tracking 0.0 cm",
    "gripper after close: 0.7870 (can't confirm a grasp on this rig -- watch it)",
    "swing 50 deg: sending the 14 checked waypoints' joints ...",
    ("joints", True),  # after the grasp: not the search's
    "===== release + push further open =====",
    "push-open: back off the door, to 'home' -- one blended motion through 2 checked plans (corners 0.3 cm)",
    "\nto the 'home' preset ...",
    "OPEN OK",
]


def _run(view, arm, events, upto=None):
    for event in events[:upto]:
        if isinstance(event, str):
            view.say(event)
        elif event[0] == "look":
            view.on_look(_frame(), str(event[1]), 1, DET, None)
        elif event[0] == "pose":
            arm.plan_to_pose(HANDLE, [0, 0, 0, 1], Q)
        else:
            arm.plan_to_joints(Q, Q)


def _answers(events):
    return [e[1] for e in events if isinstance(e, tuple) and e[0] != "look"]


def test_the_panel_follows_the_open_and_counts_the_options():
    ui, arm = FakeUI(), Arm(_answers(OPEN))
    view = _view(ui)
    view.watch_arm(arm, fk)
    _run(view, arm, OPEN)
    texts = [t for t, _, _ in ui.panels]
    assert texts == [
        mv.LOOKING[0],
        mv.PLANNING[0].format(n=1),
        mv.PLANNING[0].format(n=2),
        mv.PLANNING[0].format(n=3),
        mv.CHECKING[0].format(n=1),  # the push-open's options, from the way to the line-up
        mv.CHECKING[0].format(n=2),
        mv.CHECKING[0].format(n=3),
        mv.PLANNED[0],
        "Gripping the handle.",
        "Moving the arm back.",  # the Stop panel's own words (node._PanelCtx) in between
    ]
    pcts = [p for _, p, _ in ui.panels]
    assert pcts == sorted(pcts)  # the bar never goes back
    assert ui.overlay == [True, False]  # shown at the look, taken down as the hand takes the handle


def test_every_push_open_option_starts_from_the_way_in_and_the_swing():
    arm = Arm(_answers(OPEN))
    view = _view()
    view.watch_arm(arm, fk)
    upto = OPEN.index("planned in 5.41 s (8 process(es))") + 1
    _run(view, arm, OPEN, upto)
    way_in = list(view.routes.prefix)
    assert len(way_in) > 1 and view.routes.closed == [] and view.routes.option == 1  # the options start again
    _run(view, arm, OPEN[upto:], OPEN.index("grasp: tracking 0.0 cm") - upto)
    routes = view.routes.all()
    assert [r["state"] for r in routes] == ["refused", "refused", "chosen"]
    chosen = routes[-1]["points"]
    assert np.allclose(chosen[: len(way_in)], way_in)  # the way to the line-up, then
    assert np.allclose(chosen[len(way_in)], HANDLE)  # in to the handle, then the swing about the hinge
    r = [np.hypot(*(p[:2] - np.array(HINGE[:2]))) for p in chosen[len(way_in) + 1 : len(way_in) + 5]]
    assert np.ptp(r) < 0.05
    assert routes[1]["bad"] and routes[1]["good_legs"] == 0  # refused at its first plan: crossed at its goal
    assert view.routes.best is routes[-1]  # the one it will run
    n = view.routes.legs
    _run(view, arm, OPEN[OPEN.index("grasp: tracking 0.0 cm") :])
    assert view.routes.legs == n  # plans after the grasp are not drawn


def test_which_lines_refuse_an_option():
    refused = [
        "  tilt  0 deg: 1 arm configuration(s) (1 from cuRobo) -> no line-up + straight-in passes",
        "  tilt  0 deg: 11 arm configuration(s) -> swing: waypoint 8: ik_err 0.01cm, reach 0.742, jump 9.9deg",
        f"  push-open, the hand 0 deg off straight down, fingertips 8.0 cm over the door top: 'up and back': {IK_FAIL}",
        "  push-open, the hand 30 deg off straight down, fingertips 8.0 cm over the door top: 'over the door': J1 "
        "would turn 95 deg (max 90): the arm would change it",
    ]
    kept = [
        "  tilt 25 deg: 9 arm configuration(s) -> swing 50 deg fits, 1 deg from the J4/J6 guards",
        "push-open: the hand 30 deg off straight down, fingertips 8.0 cm over the door top; every move checked",
        "push-open: back off the handle: cuRobo's plan checked (31 samples, 1.0 s at 0.6 x), run as it is",
    ]
    assert all(mv.SCRIPT.refused.search(line) for line in refused)
    assert not any(mv.SCRIPT.refused.search(line) for line in kept)


def test_the_arm_answers_pass_through_and_end_puts_them_back():
    arm = Arm([True, False, "raise"])
    view = _view()
    view.watch_arm(arm, None)  # no arm model: each plan drawn by its goal
    view.say(OPEN[0])
    view.say(OPEN[7])  # searching
    assert arm.plan_to_pose(HANDLE, [0, 0, 0, 1], Q).success
    assert not arm.plan_to_pose([0.7, 0.0, 0.5], [0, 0, 0, 1], start_joints=Q).success
    with pytest.raises(RuntimeError, match="cuRobo down"):
        arm.plan_to_joints(Q, Q)
    (route,) = view.routes.all()
    assert np.allclose(route["bad"][0], [0.7, 0.0, 0.5]) and route["good_legs"] == 1
    assert "plan_to_pose" in vars(arm)
    view.end()
    assert "plan_to_pose" not in vars(arm) and "plan_to_joints" not in vars(arm)  # the class's own again


def test_the_feed_shows_the_handle_the_door_and_the_chosen_route():
    arm = Arm(_answers(OPEN))
    view = _view()
    view.watch_arm(arm, fk)
    _run(view, arm, OPEN, OPEN.index("grasp: tracking 0.0 cm"))
    (chosen,) = _layers(view, ul.PathPreview)
    assert chosen.state == ul.ACCEPTED
    assert len(_layers(view, ul.Reticle)) == 1
    (card,) = _layers(view, ul.FromAbove)
    assert card.door is not None and [s for _, s in card.paths] == [ul.ACCEPTED]
    hinge, edge = mv.door_line(DET)
    assert np.allclose(hinge, HINGE)
    out = np.linalg.norm((edge - hinge)[:2]) - np.linalg.norm((np.array(HANDLE) - hinge)[:2])
    assert out == pytest.approx(mv.DOOR_PAST_HANDLE_M)  # the free edge just past the handle
    assert mv.door_line({"handle": HANDLE, "normal": NORMAL}) is None and mv.join(None, HANDLE, None) == []
    crop = view.overlay(np.linalg.inv(_frame()["base_T_cam"]), _frame()["K"], (640, 400)).crop
    assert crop[2] - crop[0] == crop[3] - crop[1] == round(mv.SCRIPT.zoom * 400)  # square, round the handle


def test_a_failure_before_the_grasp_leaves_its_last_frame_up():
    ui, arm = FakeUI(), Arm(_answers(OPEN))
    view = _view(ui)
    view.watch_arm(arm, fk)
    _run(view, arm, OPEN, OPEN.index(("pose", False)) + 1)
    view.end(failed=True)
    assert ui.overlay == [True]  # still shown: the orchestrator takes it down when the action ends
    assert view.overlay().message == uv.FAILED[1]


def test_it_is_on_by_default_for_the_open_and_the_close():
    node = (ROOT / "capabilities/microwave/microwave/node.py").read_text()
    assert '"ui_planning_view": True,' in node
    # a press from the UI: the open's view on the wrist camera, the close's on the scene camera
    assert 'self._planning_view(ui) if action_id == "open" else self._close_planning_view(ui, params)' in node
    assert node.count("view.end(failed=") == 1
    retry = node.index("ui_text.retry(action_id, str(error), said, arm_error)")
    assert node.index("ui.hide_overlay()  # the failed try's last picture", retry) - retry < 300
    fragment = (ROOT / "capabilities/microwave/rammp-alternative.yaml").read_text()
    assert "  ui_planning_view: true\n" in fragment
