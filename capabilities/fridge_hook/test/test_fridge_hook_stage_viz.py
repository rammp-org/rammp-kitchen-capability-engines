"""fridge.stage_viz: the opt-in live view of the open's stages. The pure parts run on numpy alone; the publishers run
against a recording node (no ROS graph, nothing spun)."""

import json
import os
import re
import time
import types
from pathlib import Path

import numpy as np
import pytest

from fridge_hook import stage_viz as sv

ROOT = Path(__file__).resolve().parents[3]
CONSOLE = (
    Path(os.getenv("FRIDGE_HOOK_REPLAY_ROOT", "")) / "capabilities/fridge/test/fixtures/stage_console_sim_open.log"
)  # WS11-MON5's executed open, simulation
MEASURED = dict(
    handle_centre_to_face_m=0.070,
    pin_behind_face_m=-0.021,
    hinge_along_door_m=0.374,
    door_width_m=0.44958,
    door_above_handle_m=0.381,
    door_below_handle_m=0.3937,
    handle_length_m=0.2032,
)


def _lines():
    if not CONSOLE.is_file():
        pytest.skip("requires the local WS11 simulation trace")
    return [re.sub(r"^\d\d:\d\d:\d\d \w+ ", "", x) for x in CONSOLE.read_text().splitlines()]


def _door():
    g = sv.door_geometry([0.7576, -0.1747, 0.395], [-0.987, 0.16, 0.0], MEASURED)
    return dict(hinge=g["hinge"].tolist(), closed_grasp_pos=[0.7255, -0.1695, 0.395], open_sign=1.0)


def _plan():
    goal = types.SimpleNamespace(pos=np.array([0.6, -0.2, 0.4]), through=None)
    swing = types.SimpleNamespace(pos=np.array([0.5, 0.0, 0.4]), through=[(np.array([0.6, -0.1, 0.4]), None)] * 3)
    joined = types.SimpleNamespace(t=np.linspace(0, 1, 5), q=np.linspace(0, 1, 5)[:, None] * np.ones(7))
    return dict(
        cand=dict(pos=np.array([0.7255, -0.1695, 0.395]), quat=np.array([0.0, 0.0, 0.0, 1.0])),
        door=_door(),
        swing_deg=50,
        approach=types.SimpleNamespace(goals=[goal, goal], joined=joined),
        swing=types.SimpleNamespace(goals=[swing], joined=None),
        after=types.SimpleNamespace(motion=None),
    )


def test_stages_and_numbers_are_read_off_a_whole_open():
    tracker = sv.Tracker()
    tracker.reset(0.0)
    seen = []
    for i, line in enumerate(_lines()):
        if tracker.line(line, float(i)):
            seen.append(tracker.index)
    assert seen == [1, 2, 3, 5, 6, 7, 8, 9, 10, 11]
    n = tracker.numbers
    assert (n["preflight_s"], n["preflight_allowed_s"], n["plans"], n["s_per_plan"]) == (4.3, 90.0, 10.0, 0.23)
    assert (n["grasp_tracking_cm"], n["jaw_after_close"], n["grasp_gap_mm"], n["jaw_current"]) == (
        0.0,
        0.744,
        21.8,
        0.573,
    )
    assert (n["door_deg_after_pull"], n["arc_radius_m"], n["arc_rms_mm"], n["hinge_shift_cm"]) == (
        48.9,
        0.352,
        0.1,
        1.8,
    )
    assert n["rejected"] == 12.0 and n["yaw_deg"] == 9.2 and n["jaw_after_release"] == 0.0
    assert n["handle"] == [0.7576, -0.1747, 0.395] and n["hinge"] == [0.8657, 0.1867, 0.395]
    assert n["plan"].startswith("side grasp, tilt -10 deg")
    assert tracker.run_dir.endswith("20261130_165229_open")
    status = json.loads(json.dumps(tracker.status(100.0)))
    assert status["stage"] == "withdrawn" and status["stages"]["pull"]["dur_s"] > 0


def test_the_end_of_the_open_and_a_refusal_are_seen():
    assert sv.stage_of("OPEN OK") == (0, "done") and sv.stage_of("OPEN STOPPED (dry run)") == (0, "done")
    assert sv.stage_of("  SAM 3: 2 instance(s) (2 instances in 650 ms)") is None
    assert sv.numbers_of("  SAM 3: 2 instance(s) (2 instances in 650 ms)") == {"sam3_ms": 650.0}
    assert "stop" in sv.numbers_of("swing: STOPPED (PATH_TOLERANCE_VIOLATED joint 2)")


def test_door_geometry_is_the_hinge_the_open_computes():
    """2026-11-19 on the chair, run 235252: 'handle (mean) [0.6017 -0.3082 0.4182]', 'door normal [-1. 0.012 -0.]',
    'hinge: handle + measured offset [0.117 0.368 0.] (door frame) = [0.7229 0.0586 0.4182]'."""
    then = dict(MEASURED, handle_centre_to_face_m=0.070, pin_behind_face_m=0.04675, hinge_along_door_m=0.3683)
    g = sv.door_geometry([0.6017, -0.3082, 0.4182], [-1.0, 0.012, 0.0], then)
    assert np.allclose(g["hinge"], [0.7229, 0.0586, 0.4182], atol=1.5e-3)
    assert abs(g["yaw_deg"] - 0.69) < 0.01
    right = sv.door_geometry([0.6017, -0.3082, 0.4182], [-1.0, 0.0, 0.0], then, hinge_direction=-1)
    assert right["hinge"][1] < -0.3082  # a right-hinged door: the pin on the other side of the handle


def test_look_markers_draw_the_handle_bar_plane_normal_and_hinge():
    specs = sv.look_markers([0.6, -0.3, 0.42], [-1.0, 0.0, 0.0], MEASURED)
    by = {s["ns"]: s for s in specs}
    assert set(by) == {"handle", "bar", "door_plane", "door_normal", "hinge"}
    bar = np.array(by["bar"]["points"])
    assert np.isclose(bar[1, 2] - bar[0, 2], MEASURED["handle_length_m"]) and np.allclose(bar[:, :2], [0.6, -0.3])
    plane = by["door_plane"]
    assert np.isclose(plane["pos"][0], 0.67) and plane["scale"][1:] == (MEASURED["door_width_m"], 0.381 + 0.3937)
    assert np.allclose(np.array(by["door_normal"]["points"][1]) - [0.6, -0.3, 0.42], [-0.15, 0, 0])
    assert np.allclose(by["hinge"]["points"][0][:2], [0.6 + 0.049, -0.3 + 0.374])


def test_world_markers_are_one_box_per_obstacle():
    boxes = [
        {"name": "door", "position": [0.7, 0.0, 0.4], "rpy_deg": [0, 0, 90.0], "dims": [0.45, 0.1, 0.8]},
        {"name": "body", "position": [0.9, 0.0, 0.4], "rpy_deg": [0, 0, 0.0], "dims": [0.35, 0.48, 0.84]},
    ]
    specs = sv.world_markers(boxes)
    assert [s["id"] for s in specs] == [0, 1] and {s["ns"] for s in specs} == {"world"}
    assert specs[0]["scale"] == (0.45, 0.1, 0.8) and np.allclose(specs[0]["quat"], [0, 0, np.sqrt(0.5), np.sqrt(0.5)])


def test_plan_markers_draw_the_grasp_the_arc_and_the_tool_path():
    plan = _plan()
    specs = sv.plan_markers(plan)
    assert [s["ns"] for s in specs].count("grasp") == 3
    arc = np.array(next(s for s in specs if s["ns"] == "arc" and s["id"] == 0)["points"])
    hinge = np.array(plan["door"]["hinge"])
    radii = np.linalg.norm(arc[:, :2] - hinge[:2], axis=1)
    assert np.allclose(radii, radii[0]) and len(arc) == 26
    assert abs(sv.hand_angle_deg(plan["door"], arc[-1]) - 50.0) < 1e-6
    rest = np.array(next(s for s in specs if s["ns"] == "arc" and s["id"] == 1)["points"])
    assert abs(sv.hand_angle_deg(plan["door"], rest[-1]) - 90.0) < 1e-6
    assert {s["id"] for s in specs if s["ns"] == "tool_path"} == {0, 1}


def test_planned_joints_and_the_deviation_from_them():
    planned = sv.planned_joints(_plan())
    assert set(planned) == {"approach_t", "approach_q"} and planned["approach_q"].shape == (5, 7)
    assert sv.path_deviation_deg(np.full(7, 0.5), planned) < 1e-4
    assert abs(sv.path_deviation_deg(np.r_[0.5 + np.radians(3), np.full(6, 0.5)], planned) - 3.0) < 1e-3
    assert np.isnan(sv.path_deviation_deg(np.zeros(7), {}))


def test_overlay_marks_the_mask_and_the_handle():
    pytest.importorskip("cv2")
    K = np.array([[400.0, 0, 320], [0, 400.0, 200], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]  # the camera looks along the arm's +x
    mask = np.zeros((400, 640), bool)
    mask[150:250, 300:320] = True
    frame = dict(rgb=np.zeros((400, 640, 3), np.uint8), handle_mask=mask, K=K, base_T_cam=T)
    det = dict(handle=np.array([0.6, 0.0, 0.0]), normal=np.array([-1.0, 0.0, 0.0]))
    img = sv.overlay(frame, det, MEASURED, text=["look 1 try 1"])
    assert img.shape == (400, 640, 3) and img.dtype == np.uint8 and not frame["rgb"].any()
    assert img[160, 302].tolist() == [0, 127, 127]  # the mask, tinted
    assert img[200, 320].tolist() == [0, 0, 255]  # the handle point, at the image centre
    missed = sv.overlay(frame, None, MEASURED, text=sv.look_text("1", 2, None, types.SimpleNamespace(last_miss="why")))
    assert missed[200, 330].tolist() == [0, 0, 0]


class _Recorder:
    def __init__(self):
        self.published = {}

    def create_publisher(self, _type, topic, _qos):
        sent = self.published.setdefault(topic, [])
        return types.SimpleNamespace(publish=sent.append)

    def create_subscription(self, _type, topic, callback, _qos, **_):
        self.heard = callback
        return None

    def get_logger(self):
        return types.SimpleNamespace(info=lambda *_: None, warning=lambda *_: None)

    def get_clock(self):
        from builtin_interfaces.msg import Time

        return types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=Time))


def test_marker_array_message():
    pytest.importorskip("visualization_msgs")
    from builtin_interfaces.msg import Time
    from visualization_msgs.msg import Marker

    msg = sv.to_marker_array(sv.look_markers([0.6, -0.3, 0.42], [-1.0, 0.0, 0.0], MEASURED), Time(), clear=("world",))
    assert msg.markers[0].action == Marker.DELETEALL and msg.markers[0].ns == "world"
    assert [m.ns for m in msg.markers[1:]] == ["handle", "bar", "door_plane", "door_normal", "hinge"]
    assert all(m.header.frame_id == "arm_mount" and m.action == Marker.ADD for m in msg.markers[1:])
    assert msg.markers[1].type == Marker.SPHERE and len(msg.markers[2].points) == 2
    assert msg.markers[3].color.a == pytest.approx(0.35)


def test_the_publishers_follow_an_open(tmp_path):
    pytest.importorskip("visualization_msgs")
    node = _Recorder()
    viz = sv.StageViz(node, MEASURED)
    arm = types.SimpleNamespace(
        get_state=lambda: {"position": [0.5] * 7, "ee_pos": [0.7, -0.17, 0.395, 0, 0, 0, 1], "gripper_pos": 0.74}
    )
    plans = types.SimpleNamespace(LAST_PLAN=None)
    logged = []
    say = viz.tee(logged.append)
    viz.begin(arm, plans)
    say(f"run log: {tmp_path}")
    for line in _lines()[2:25]:
        say(line)
    assert len(logged) == 24  # every line still reaches the node's logger, first
    viz.on_world(
        [{"name": "door", "position": [0.7, 0, 0.4], "rpy_deg": [0, 0, 0], "dims": [0.1, 0.45, 0.8]}], "closed"
    )
    assert viz.settle()
    plans.LAST_PLAN = _plan()
    deadline = time.monotonic() + 5.0
    while not (tmp_path / "stage_plan.npz").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.3)
    viz.end()
    with np.load(tmp_path / "stage_plan.npz") as saved:
        assert saved["approach_q"].shape == (5, 7)
    spaces = {m.ns for msg in node.published[sv.TOPIC_MARKERS] for m in msg.markers}
    assert {"world", "grasp", "arc", "tool_path", "plan_hinge"} <= spaces
    status = json.loads(node.published[sv.TOPIC_STATUS][-1].data)
    assert status["stage"] == "grasp search" and status["numbers"]["world_boxes"] == 1.0
    numbers = node.published[sv.TOPIC_NUMBERS][-1].data
    assert len(numbers) == len(sv.NUMBERS) and numbers[2] == pytest.approx(0.74)
    assert numbers[4] == pytest.approx(0.0, abs=1e-3)  # on the planned path


def test_a_look_publishes_its_image_and_markers():
    pytest.importorskip("visualization_msgs")
    pytest.importorskip("cv2")
    node = _Recorder()
    viz = sv.StageViz(node, MEASURED)
    T = np.eye(4)
    T[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    K = np.array([[400.0, 0, 320], [0, 400.0, 200], [0, 0, 1]])
    frame = dict(rgb=np.zeros((400, 640, 3), np.uint8), handle_mask=None, K=K, base_T_cam=T)
    viz.on_look(frame, "1", 1, None, types.SimpleNamespace(last_miss="250 handle points with depth (needs 300)"))
    assert viz.settle()
    assert (
        len(node.published[sv.TOPIC_IMAGE]) == 1
        and sv.TOPIC_MARKERS not in node.published
        or not node.published[sv.TOPIC_MARKERS]
    )
    det = dict(handle=np.array([0.6, 0.0, 0.0]), normal=np.array([-1.0, 0.0, 0.0]))
    viz.on_look(frame, "1", 2, det, types.SimpleNamespace(last_door_normal=None))
    assert viz.settle()
    image = node.published[sv.TOPIC_IMAGE][-1]
    assert image.format == "jpeg" and bytes(image.data[:2]) == b"\xff\xd8"
    assert {m.ns for m in node.published[sv.TOPIC_MARKERS][-1].markers} >= {"handle", "bar", "door_plane", "hinge"}


def test_a_broken_view_never_reaches_the_open():
    pytest.importorskip("visualization_msgs")
    viz = sv.StageViz(_Recorder(), MEASURED)
    viz.on_look({"rgb": None}, "1", 1, None, None)
    viz.on_world([{"name": "bad"}], "closed")
    viz.on_say(None)
    viz.begin(types.SimpleNamespace(get_state=lambda: 1 / 0), types.SimpleNamespace(LAST_PLAN={"broken": True}))
    time.sleep(0.5)
    viz.end()


def test_it_is_off_unless_asked_for():
    node = (ROOT / "capabilities/fridge_hook/fridge_hook/node.py").read_text()
    assert '"stage_viz_enabled": False,' in node
    assert 'if self.cfg["stage_viz_enabled"] and not self.mock:' in node
    shared = (ROOT / "capabilities/fridge_hook/fridge_hook/_door/open_door.py").read_text()
    assert "\nLOOK_HOOK = None" in shared and "if LOOK_HOOK is not None:" in shared
    world = (ROOT / "capabilities/fridge_hook/fridge_hook/world.py").read_text()
    assert "self.on_push = None" in world and "if self.on_push is not None:" in world


def _viz_with_log():
    node = _Recorder()
    warned = []
    node.get_logger = lambda: types.SimpleNamespace(warning=warned.append)
    return node, sv.StageViz(node, MEASURED), warned


def test_a_dry_goal_that_ends_right_after_its_plan_still_gets_it(tmp_path):
    # WS11-STAGE2, real graph: a dry goal ended 0.01 s after the plan, between two 5 Hz reads
    pytest.importorskip("visualization_msgs")
    node, viz, warned = _viz_with_log()
    arm = types.SimpleNamespace(
        get_state=lambda: {"position": [0.5] * 7, "ee_pos": [0.7, -0.17, 0.395, 0, 0, 0, 1], "gripper_pos": 0.0}
    )
    plans = types.SimpleNamespace(LAST_PLAN=None)
    viz.begin(arm, plans)
    viz.on_say(f"run log: {tmp_path}")
    assert viz.settle()
    plans.LAST_PLAN = _plan()
    viz.end()
    assert (tmp_path / "stage_plan.npz").exists()
    assert {"grasp", "arc", "tool_path"} <= {m.ns for m in node.published[sv.TOPIC_MARKERS][-1].markers}
    assert not warned


def test_a_client_that_connects_late_gets_every_marker():
    # the topic is latched with depth 1: its last message must hold the look, the world and the plan together
    pytest.importorskip("visualization_msgs")
    from visualization_msgs.msg import Marker

    node, viz, _ = _viz_with_log()
    box = {"name": "door", "position": [0.7, 0, 0.4], "rpy_deg": [0, 0, 0], "dims": [0.1, 0.45, 0.8]}
    viz.publish_markers(sv.look_markers([0.6, -0.3, 0.42], [-1.0, 0.0, 0.0], MEASURED))
    viz.on_world([box, box], "closed")
    assert viz.settle()
    viz.publish_markers(sv.plan_markers(_plan()), clear=("grasp", "arc", "plan_hinge", "tool_path"))
    viz.on_world([box], "blend")
    assert viz.settle()
    last = node.published[sv.TOPIC_MARKERS][-1].markers
    assert last[0].action == Marker.DELETEALL and all(m.action == Marker.ADD for m in last[1:])
    assert {"handle", "bar", "door_plane", "hinge", "world", "grasp", "arc", "tool_path"} <= {m.ns for m in last}
    assert sum(m.ns == "world" for m in last) == 1  # the newest world only
    viz.begin(types.SimpleNamespace(get_state=dict), types.SimpleNamespace(LAST_PLAN=None))
    viz.end()
    assert [m.action for m in node.published[sv.TOPIC_MARKERS][-1].markers] == [Marker.DELETEALL]


def test_the_collision_world_stage_reaches_the_status_topic():
    pytest.importorskip("visualization_msgs")
    node, viz, _ = _viz_with_log()
    viz.on_say("hinge: handle + measured offset [0.1 0.2 0.0] (door frame) = [0.8657 0.1867 0.395]")
    viz.on_world([], "closed")
    assert viz.settle()
    assert json.loads(node.published[sv.TOPIC_STATUS][-1].data)["stage"] == "collision world"


def test_a_failure_is_logged_once_and_swallowed():
    pytest.importorskip("visualization_msgs")
    _, viz, warned = _viz_with_log()
    viz.on_world([{"name": "bad"}], "closed")
    viz.on_world([{"name": "bad"}], "closed")
    assert viz.settle()
    assert len(warned) == 1 and "world" in warned[0] and "unaffected" in warned[0]


def test_the_previous_goals_plan_is_not_drawn_or_saved_for_the_next_open(tmp_path):
    # WS11-STAGE2, real graph: the open after a dry goal showed and saved the dry goal's plan until its own arrived
    pytest.importorskip("visualization_msgs")
    node, viz, warned = _viz_with_log()
    arm = types.SimpleNamespace(
        get_state=lambda: {"position": [0.5] * 7, "ee_pos": [0.7, -0.17, 0.395, 0, 0, 0, 1], "gripper_pos": 0.0}
    )
    plans = types.SimpleNamespace(LAST_PLAN=_plan())  # left by the goal before
    viz.begin(arm, plans)
    viz.on_say(f"run log: {tmp_path}")
    time.sleep(0.5)
    assert not (tmp_path / "stage_plan.npz").exists()
    assert all(m.ns == "" for msg in node.published[sv.TOPIC_MARKERS] for m in msg.markers)
    assert np.isnan(node.published[sv.TOPIC_NUMBERS][-1].data[4])
    plans.LAST_PLAN = _plan()  # this open's own
    viz.end()
    assert (tmp_path / "stage_plan.npz").exists()
    assert "grasp" in {m.ns for m in node.published[sv.TOPIC_MARKERS][-1].markers}
    assert not warned


# --- WS11-VIZ1: the search list, the pull's force, the stops, the top-down picture ---------------------------------


class _Planner:
    """Planner's two entry points as the view wraps them: leg() asks cuRobo through _ask() unless it has the answer
    or solves the leg itself."""

    def __init__(self, answers):
        self.answers, self.cached, self.plans, self.asked = list(answers), 0, 0, []

    def _ask(self, request, label):
        self.asked.append(label)
        return request()

    def leg(self, goal, q_start, start_pose=None, from_arm=False):
        kind, message = self.answers.pop(0)
        if kind == "raise":
            raise RuntimeError(message)
        if kind == "reused":
            self.cached += 1
            return None, message
        if kind == "local":  # a leg along the door: solved here, its segments checked by cuRobo
            self._ask(lambda: types.SimpleNamespace(success=True, message=""), goal.label)
            self._ask(lambda: types.SimpleNamespace(success=True, message=""), goal.label)
            return "plan", None
        res = self._ask(lambda: types.SimpleNamespace(success=kind == "ok", message=message), goal.label)
        self.plans += 1
        return ("plan", None) if res.success else (None, f"{goal.label}: cuRobo found no plan ({message})")


IK = "MotionGenStatus.IK_FAIL: no collision-free joint solution AT the goal"
ANSWERS = (("fail", IK), ("fail", IK), ("reused", IK), ("local", None), ("ok", ""), ("raise", "cancelled"))


def _drive(planner):
    out = []
    for i, _ in enumerate(ANSWERS):
        path = "arc" if ANSWERS[i][0] == "local" else "free"
        goal = types.SimpleNamespace(label=f"line-up {i}", pos=np.array([0.5 + 0.01 * i, 0.0, 0.3]), path=path)
        try:
            out.append(planner.leg(goal, np.zeros(7)))
        except RuntimeError as e:
            out.append(("raised", str(e)))
    blend = planner._ask(
        lambda: types.SimpleNamespace(success=False, message="LIBRARY_VALIDATION_FAILED: 14/118"), "blend"
    )
    return out, blend.message, planner.asked, planner.cached, planner.plans


def test_watching_the_planner_changes_no_answer_and_lists_every_request():
    pytest.importorskip("visualization_msgs")
    plain = _drive(_Planner(ANSWERS))
    node = _Recorder()
    viz = sv.StageViz(node, MEASURED)
    watched = _Planner(ANSWERS)
    viz.watch_planner(watched)
    assert _drive(watched) == plain  # same answers, same exception, same requests, same counters
    viz.on_say('    candidate rejected {"candidate": "tilt +25", "reason": "line-up: cuRobo found no plan"}')
    viz.on_say("  plan: tilt 25 deg, hand up; push-open OK")
    assert viz.settle()
    table = viz.search.table()
    assert [(r["kind"], r["why"]) for r in table["rows"]] == [
        ("plan", "ik_fail"),
        ("plan", "ik_fail"),
        ("local", "ok"),
        ("plan", "ok"),
        ("blend", "validation"),
    ]
    assert [r["checks"] for r in table["rows"]] == [0, 0, 2, 0, 0]
    assert sv.failure_kind("push: point 19/56: J4 at -142 deg, within 6 deg of its limit") == "joint_limit"
    assert table["summary"]["requests"] == 5 and table["summary"]["failed"] == 3 and table["summary"]["reused"] == 1
    assert table["summary"]["failed_by_kind"] == {"ik_fail": 2, "validation": 1}
    assert table["candidates"][0]["candidate"] == "tilt +25" and table["candidates"][0]["requests"] == 5
    assert table["rows"][0]["verdict"].startswith("rejected: line-up") and table["rows"][0]["pos"] == [0.5, 0.0, 0.3]
    assert len(node.published[sv.TOPIC_SEARCH_CALL]) == 5
    assert node.published[sv.TOPIC_SEARCH_CALL][0].data.startswith("1 ik_fail plan line-up 0")
    text = sv.search_text(table)
    assert "5 planner requests" in text and "ik_fail 2, validation 1" in text and "1 answers reused" in text
    specs = sv.search_markers(table["rows"])
    assert [s["ns"] for s in specs].count("search") == 4 and [s["text"] for s in specs if s["ns"] == "search_n"] == [
        "1",
        "2",
    ]
    viz.publish_search()
    assert json.loads(node.published[sv.TOPIC_SEARCH][-1].data)["summary"]["failed"] == 3


def test_with_the_view_off_nothing_is_wrapped_and_no_stop_exists():
    """stage_viz_enabled false: the node makes no StageViz, so the planner keeps its own methods, the look hook and
    the world hook stay None, and a goal that names stop_after is refused before anything runs."""
    node = (ROOT / "capabilities/fridge_hook/fridge_hook/node.py").read_text()
    assert node.count("stage.watch_planner(planner)") == 1 and node.count("stage.begin(") == 1
    begin = node.index("        if stage is not None:  # the live view: it listens, nothing else changes")
    assert begin < node.index("stage.watch_planner(planner)") < node.index("ctx.progress(action_id, 0.0, note or")
    assert 'if getattr(self, "_stage", None) is None or step_through or stops - set(stage_viz.STOPS):' in node
    assert 'stops = params.get("stop_after") or [] if action_id == "open" and not release_only else []' in node
    opened = (ROOT / "capabilities/fridge_hook/fridge_hook/open_door.py").read_text()
    assert opened.count('getattr(planner, "confirm_plan", bool)()') == 1  # no stop without the node's stepper
    planner = _Planner(ANSWERS)
    assert "leg" not in vars(planner) and "_ask" not in vars(planner)  # only watch_planner puts them there


def test_failure_kinds():
    assert sv.failure_kind(IK) == "ik_fail"
    assert sv.failure_kind("blend: LIBRARY_VALIDATION_FAILED: plan rejected by post-validation") == "validation"
    assert sv.failure_kind("INVALID_START_STATE_WORLD_COLLISION") == "start"
    assert sv.failure_kind("approach: the plan ends 2.1 cm from its goal") == "end_error"
    assert sv.failure_kind("") == "ok" and sv.failure_kind("something else") == "other"


def test_hand_force_in_the_door_frame_and_the_seal():
    door = dict(hinge=[0.8, 0.4, 0.3], open_sign=1.0)
    ee = [0.7, 0.0, 0.3]  # the hand, 0.41 m from the hinge
    r = np.array([0.7 - 0.8, 0.0 - 0.4]) / np.hypot(0.1, 0.4)
    tangent = np.array([-r[1], r[0]])
    rest = np.array([1.0, 2.0, 3.0])
    pull = 30.0 * tangent - 10.0 * r  # the hand pulls 30 N along the arc and pushes 10 N toward the hinge
    opening, to_hinge, size = sv.hand_force(door, ee, rest - np.r_[pull, 0.0], rest)
    assert (
        opening == pytest.approx(30.0) and to_hinge == pytest.approx(10.0) and size == pytest.approx(np.hypot(30, 10))
    )
    seal = sv.SealWatch()
    readings = [(0.0, 5.0), (0.8, 22.0), (1.7, 38.5), (2.4, 30.0), (3.0, 9.0), (10.0, 4.0)]
    marks = [seal.sample(deg, f, [0.7, 0.0, 0.3]) for deg, f in readings]
    assert marks == [False, False, False, False, True, False]
    assert seal.numbers() == dict(seal_peak_n=38.5, seal_peak_deg=1.7, seal_broke_deg=3.0)
    weak = sv.SealWatch()
    assert (
        not any(weak.sample(d, f, ee) for d, f in [(0.5, 5.0), (1.0, 1.0)]) and "seal_broke_deg" not in weak.numbers()
    )


def test_the_grip_margin_is_the_checks():
    from fridge_hook import pull_checks

    assert sv.GRIP_LOST_MARGIN == pull_checks.GRIP_LOST_MARGIN


def test_the_stops_are_the_nodes_confirm_phases():
    node = (ROOT / "capabilities/fridge_hook/fridge_hook/node.py").read_text()
    for name, (phase, holding, way_out) in sv.STOPS.items():
        assert sv.STOP_BEFORE[phase] == name
        if phase != "plan":
            assert f'"{phase}": "' in node  # a phase the touchscreen's step-through confirms too
        assert ("release_only" in way_out) == (holding or name in ("approach", "release"))
    assert [n for n, (_, holding, _) in sv.STOPS.items() if holding] == ["close", "pull"]


def test_a_stop_waits_for_its_own_continue(tmp_path):
    pytest.importorskip("visualization_msgs")
    import threading

    node = _Recorder()
    viz = sv.StageViz(node, MEASURED)
    say = lambda text: node.heard(types.SimpleNamespace(data=text))  # noqa: E731
    out = []
    t = threading.Thread(target=lambda: out.append(viz.wait_step("close", 5.0, lambda: None)))
    t.start()
    time.sleep(0.2)
    waiting = json.loads(node.published[sv.TOPIC_STATUS][-1].data)["waiting"]
    assert waiting["after"] == "close" and waiting["holding_handle"] and "release_only" in waiting["way_out"]
    goal = waiting["goal"]
    assert waiting["answer"] == [f"continue close {goal}", f"stop close {goal}"]
    for other in (f"continue approach {goal}", "continue close", "continue close 0-ffff", "stop"):
        say(other)  # another stop's, another goal's, or an unnamed answer does not release this one
    time.sleep(0.3)
    assert t.is_alive()
    say(f"continue close {goal}")
    t.join(2.0)
    assert viz.settle()
    assert out == ["continue"] and json.loads(node.published[sv.TOPIC_STATUS][-1].data)["waiting"] is None
    assert viz.wait_step("pull", 0.3, lambda: None) == "timeout"
    t = threading.Thread(target=lambda: out.append(viz.wait_step("pull", 5.0, lambda: None)))
    t.start()
    time.sleep(0.2)
    say(f"stop pull {goal}")  # the earlier wait's token does not answer this one
    time.sleep(0.3)
    assert t.is_alive()
    say(json.loads(node.published[sv.TOPIC_STATUS][-1].data)["waiting"]["answer"][1])
    t.join(2.0)
    assert out[-1] == "stop"

    def cancelled():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):  # the action's checkpoint: a cancel ends the wait
        viz.wait_step("search", 5.0, cancelled)


def test_the_top_down_picture_and_the_plane_distance():
    handle, normal = [0.69, 0.05, 0.31], [-1.0, 0.0, 0.0]
    numbers = dict(chair_advised_back_cm=10.0, chair_advised_left_cm=8.0, chair_commanded_back_cm=9.0)
    specs = sv.base_markers(handle, normal, MEASURED, 1, numbers, [(0.0, 0.0), (-0.05, 0.0), (-0.09, 0.0)])
    by = {(s["ns"], s["id"]): s for s in specs}
    plane = by[("base_plane", 0)]["points"]
    assert plane[0][0] == pytest.approx(0.69 + 0.070) and abs(plane[0][1] - plane[1][1]) == pytest.approx(2.4)
    assert by[("base_advised", 0)]["points"][1] == pytest.approx((-0.10, 0.08, 0.0))
    assert by[("base_commanded", 0)]["points"][1][0] == pytest.approx(-0.09)
    assert len(by[("base_path", 0)]["points"]) == 3
    assert sv.plane_distance(handle, normal, MEASURED) == pytest.approx(0.76)
    assert sv.plane_distance(handle, normal, MEASURED, moved=(-0.09, 0.0)) == pytest.approx(0.85)
    assert sv.chair_travel((1.0, 2.0, np.pi / 2), (1.0, 2.5, np.pi / 2)) == pytest.approx((0.5, 0.0))


def test_the_pause_after_the_release_and_the_chair_lines():
    tracker = sv.Tracker()
    tracker.reset(0.0)
    tracker.line("released: gripper 0.00", 10.0)
    tracker.line("===== off the handle, round the door, push further open =====", 10.1)
    tracker.line(
        "off the handle + round the door + push-open: 4 leg(s), 25.2 s, one trajectory under joint impedance ...", 41.0
    )
    assert tracker.numbers["after_release_pause_s"] == 31.0
    tracker.line("  -> move the wheelchair ~10 cm back from the fridge", 42.0)
    tracker.line("  -> move the wheelchair ~8 cm to its left", 42.0)
    tracker.line("drive_base: driving the wheelchair 9 cm back at 0.05 m/s", 43.0)
    n = tracker.numbers
    assert (n["chair_advised_back_cm"], n["chair_advised_left_cm"], n["chair_commanded_back_cm"]) == (10.0, 8.0, 9.0)


def test_the_pull_numbers_are_published(tmp_path):
    pytest.importorskip("visualization_msgs")
    node = _Recorder()
    viz = sv.StageViz(node, MEASURED)
    state = {"position": [0.5] * 7, "ee_pos": [0.7255, -0.1695, 0.395, 0, 0, 0, 1], "gripper_pos": 0.0}
    wrench = {"force": np.array([1.0, 1.0, 0.0])}
    arm = types.SimpleNamespace(get_state=lambda: state, ee_state=lambda: types.SimpleNamespace(force=wrench["force"]))
    plan = _plan()
    plans = types.SimpleNamespace(LAST_PLAN=None, LAST_CHECKS={})
    viz.begin(arm, plans)
    plans.LAST_PLAN = plan
    viz.on_look(dict(rgb=None), "1", 1, None, None)
    assert viz.settle()
    viz._tick()  # jaws open: the rest wrench
    viz.on_say("gripper after close: 0.744, estimated gap 21.8 mm, motor current 0.573")
    assert viz.settle()
    state["gripper_pos"] = 0.744
    viz._tick()
    viz.on_say("swing: 1 leg(s), 12.3 s, one trajectory under joint impedance ...")
    assert viz.settle()
    door = plan["door"]
    r = np.array(state["ee_pos"][:2]) - np.array(door["hinge"][:2])
    tangent = np.array([-r[1], r[0]]) / np.linalg.norm(r)
    wrench["force"] = np.array([1.0, 1.0, 0.0]) - np.r_[30.0 * tangent, 0.0]
    viz._tick()
    wrench["force"] = np.array([1.0, 1.0, 0.0]) - np.r_[3.0 * tangent, 0.0]
    plans.LAST_CHECKS["grip"] = {"held": True}
    viz._tick()
    viz.end()
    numbers = dict(zip(sv.NUMBERS, node.published[sv.TOPIC_NUMBERS][-2].data, strict=True))
    assert numbers["hand_force_opening_n"] == pytest.approx(3.0, abs=1e-3)
    assert numbers["grip_latch"] == pytest.approx(0.744) and numbers["grip_lost_above"] == pytest.approx(0.794)
    assert numbers["seal_broken"] == 1.0
    status = json.loads(node.published[sv.TOPIC_STATUS][-1].data)
    assert status["numbers"]["seal_peak_n"] == 30.0 and status["numbers"]["checks"] == {"grip": {"held": True}}
    assert "seal" in {m.ns for m in node.published[sv.TOPIC_MARKERS][-1].markers}


def test_the_hook_pulls_stages_are_read_off_its_lines():
    lines = (
        "===== OPEN: detect, plan the whole open (cuRobo) =====",
        "detections agree to 0.1 cm, doors to 0 deg, after 2 look(s); no hinge detected",
        "hinge: handle + measured offset [0.1   0.365 0.   ] (door frame) = [0.7994 0.3424 0.3276]",
        "  hook preflight: 8.0 s of the 40 s allowed",
        "  preflight selected the stationary hook pull (the hand ends 65 deg behind the door)",
        "approach: 2 leg(s), 12.1 s, one trajectory ...",
        "  the grasp is on the plan (0.0 deg off): the swing and what follows it as planned up front",
        "swing: 1 leg(s), 20.3 s, one trajectory under joint impedance ...",
        "  hook angle from the tool and bar geometry: 93.3 deg",
        "===== back off after hook pull =====",
        "BACK OFF AFTER HOOK PULL DONE",
        "OPEN OK",
    )
    tracker, log, seen = sv.Tracker(), sv.SearchLog(), []
    log.add("plan", "line up 12 cm out", True, "", 0.4, 1.0)
    for i, line in enumerate(lines):
        if tracker.line(line, float(i)):
            seen.append(tracker.index)
        log.line(line)
    assert seen == [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 0] and tracker.numbers["hook_preflight_s"] == 8.0
    assert log.candidates[0]["verdict"] == "used" and log.rows[0]["candidate"].startswith("hook pull")
