"""The planner's world is the one its deployment starts it with
(rammp_curobo's world_empty.yaml): box opening builds, writes and sends
none (owner 2026-10-29). WorldStore keeps the run's measured table and the
bench file's robot settings for the mission's own geometry."""

from types import SimpleNamespace

import pytest
import yaml

from box_opening.models.container import ContainerModel, ContainerPose
from box_opening.worlds import PLANNER_WORLD, WorldStore

CFG = "capabilities/box_opening/config/containers/oxo_pop.yaml"
BENCH = "capabilities/box_opening/config/world_bench.yaml"
FLATBOT = "capabilities/box_opening/config/world_flatbot.yaml"


def test_every_world_a_leg_names_is_the_planners_own_and_nothing_is_written(tmp_path, monkeypatch):
    """Owner 2026-10-29: "we need to be using the standard world empty yaml
    that everyone is using. we need to not dynamically populate objects into
    the yaml and we need to move away from statically adding a table". Every
    kind of world a leg plans in — whatever box, pad, lid or contact it once
    described — is rammp_curobo's world_empty.yaml by name, and no file is
    written; the name keeps its kind (the runner's gates read the prefix)."""
    monkeypatch.setenv("BOX_OPENING_STATE", str(tmp_path))
    m = ContainerModel.load(CFG)
    cp = ContainerPose(xyz=(0.55, -0.40, 0.30), yaw=0.0)
    for bench in (BENCH, FLATBOT):
        store = WorldStore(bench)
        store.table_top_z, store.table_extent = 0.30, (0.45, 1.10, -0.90, -0.10)
        assert store.push_name("bench", model=m) == ("bench", PLANNER_WORLD)
        assert store.push_name("bench", model=None, tag="bare") == ("bench_bare", PLANNER_WORLD)
        assert store.push_name("full", model=m, cpose=cp, container_pad_xy=0.03) == ("full", PLANNER_WORLD)
        assert store.push_name("full", model=m, cpose=cp, lid_at=cp, tag="lid") == ("full_lid", PLANNER_WORLD)
        assert store.push_name("interaction", model=m, cpose=cp, contact_z=0.31, depth_max=0.02, tag="button") == (
            "interaction_button",
            PLANNER_WORLD,
        )
    assert PLANNER_WORLD == "world_empty.yaml"
    assert not list(tmp_path.rglob("*.yaml"))  # no world file anywhere under the state dir
    with pytest.raises(ValueError):
        WorldStore(FLATBOT).push_name("kitchen")


def test_the_client_sends_the_planner_nothing(monkeypatch):
    """Box opening hands the planner no world and, the table box switched off (the default), no box either:
    PlannerClient.set_world records the name and calls no service."""
    from box_opening import worlds
    from box_opening.runtime.client import PlannerClient

    monkeypatch.delenv(worlds.PLANNER_TABLE_BOX_ENV, raising=False)
    client = SimpleNamespace(world_held=None)  # no _send_boxes: a service call would raise
    ok, msg = PlannerClient.set_world(client, PLANNER_WORLD)
    assert ok and client.world_held == PLANNER_WORLD and "sends the planner nothing" in msg
    PlannerClient.planner_own_world(client)  # nor after a way HOME is planned
    PlannerClient.planner_own_world(client, 1.0)  # nor as a run ends


def test_the_measured_table_is_the_missions_and_overrides_the_bench_files():
    """The table the scene camera measures each run is the mission's own
    (the lid's spot, the set-down's height) — never the planner's. The lab
    bench's file states one; flatbot's states none (the chair goes to a
    different table every time) until the scene camera measures it."""
    bench = WorldStore(BENCH)
    with open(BENCH) as f:
        t = next(o for o in yaml.safe_load(f)["obstacles"] if o["name"] == "table")
    assert bench.table_top_z == pytest.approx(t["position"][2] + t["dims"][2] / 2)
    flatbot = WorldStore(FLATBOT)
    assert flatbot.table_top_z is None and flatbot.table_extent is None
    flatbot.table_top_z, flatbot.table_extent = 0.2933, (0.45, 1.10, -0.90, -0.10)
    assert flatbot.table_top_z == pytest.approx(0.2933)
    assert flatbot.table_extent == (0.45, 1.10, -0.90, -0.10)
    assert flatbot.base_frame == "arm_mount"


def test_the_flatbot_world_file_carries_only_keys_worldstore_reads():
    """world_flatbot.yaml once set depth_collision: true, which nothing read,
    under a comment claiming OAK depth streamed into the planner's collision
    world. It holds the robot's settings, no table."""
    with open(FLATBOT) as f:
        w = yaml.safe_load(f)
    assert set(w) <= {
        "base_frame",
        "table_normal_base",
        "wrist_camera_config",
        "scene_camera_config",
        "external_static_tf",
        "obstacles",
    }
    assert "table" not in {o["name"] for o in w["obstacles"]}
    # nor a 'floor' that reads as a keep-out: nothing here reaches the planner (worlds.py)
    assert w["obstacles"] == []


# --- the one thing box opening hands the planner: the measured table, a box, while a way HOME is planned ---
# (owner 2026-11-12; a box through the planner's update_scene, never a file or a world's name: #88)

TABLE_Z, TABLE_XY = 0.2159, (0.35, 1.10, -1.0, 0.6)


@pytest.fixture
def table_on(monkeypatch):
    """The switch on (the node's planner_table_box) and a planner that pads its world 20 mm a side."""
    from box_opening import worlds

    monkeypatch.setenv(worlds.PLANNER_TABLE_BOX_ENV, "1")
    monkeypatch.setattr(worlds, "planner_padding", lambda: 0.02)


def _table_world(z=TABLE_Z, extent=TABLE_XY):
    """The world a leg names while a way HOME is planned over a table measured at `z`, seen over `extent`."""
    store = WorldStore(FLATBOT)
    store.table_top_z, store.table_extent = z, extent
    with store.home_plans():
        return store.push_name("bench")[1]


def _padded(box, pad):
    """(x0, x1, y0, y1, top, bottom) of `box` as the planner holds it: every side out by its world_padding
    (rammp_curobo's compose_cuboids: dims + 2 * padding about the same centre)."""
    (x, y, z), (dx, dy, dz) = box["position"], box["dims"]
    return (x - dx / 2 - pad, x + dx / 2 + pad, y - dy / 2 - pad, y + dy / 2 + pad, z + dz / 2 + pad, z - dz / 2 - pad)


def test_the_table_world_is_one_box_the_measured_table_and_nothing_is_written(tmp_path, monkeypatch, table_on):
    from box_opening import worlds

    monkeypatch.setenv("BOX_OPENING_STATE", str(tmp_path))
    world = _table_world()
    box = worlds.table_box(world)
    assert set(box) == {"name", "position", "dims"} and box["name"] == worlds.TABLE_BOX == "box_opening_table"
    assert worlds.table_box(PLANNER_WORLD) is None  # the planner's own world: no box of ours
    # padded by the planner, the box is the seen extent, its top HOME_TABLE_DROP_M under the measured one and
    # HOME_TABLE_DEPTH_M of block under it: the solid the world file's table padded to (worlds.PlannerTable,
    # to #88), whose obstacle had this position and these dims
    top = TABLE_Z - worlds.HOME_TABLE_DROP_M
    assert box["dims"] == pytest.approx([0.75 - 0.04, 1.6 - 0.04, worlds.HOME_TABLE_DEPTH_M])
    assert box["position"] == pytest.approx([0.725, -0.2, top - 0.02 - worlds.HOME_TABLE_DEPTH_M / 2], abs=1e-4)
    assert _padded(box, 0.02) == pytest.approx((*TABLE_XY, top, top - 0.04 - worlds.HOME_TABLE_DEPTH_M), abs=1e-4)
    assert _table_world() == world  # the same table is the same world
    assert _table_world(z=0.2656) != world
    # a planner that pads more is handed a smaller box: what it holds is the same extent and top
    monkeypatch.setattr(worlds, "planner_padding", lambda: 0.035)
    assert _padded(worlds.table_box(_table_world()), 0.035)[:5] == pytest.approx((*TABLE_XY, top), abs=1e-4)
    assert not list(tmp_path.rglob("*"))  # no file in the state folder


def test_only_inside_home_plans_and_only_with_a_measured_table_does_a_leg_name_the_table_world(table_on):
    from box_opening import worlds

    store = WorldStore(FLATBOT)
    assert store.home_table_block() is None  # nothing measured
    with store.home_plans() as held:
        assert not held and store.push_name("bench", tag="bare") == ("bench_bare", PLANNER_WORLD)
    store.table_top_z = TABLE_Z
    assert store.home_table_block() is None  # a height with no extent is no block
    store.table_extent = (0.50, 0.53, -1.0, 0.6)
    assert store.home_table_block() is None  # an extent thinner than the padding: no block
    store.table_extent = TABLE_XY
    assert store.home_table_block() == pytest.approx((*TABLE_XY, TABLE_Z - worlds.HOME_TABLE_DROP_M))
    assert store.push_name("bench", tag="bare") == ("bench_bare", PLANNER_WORLD)  # outside: the planner's own
    with store.home_plans() as held:
        name, world = store.push_name("full", model=None)
        assert held and store.home_table_held and name == "full" and worlds.table_box(world)
        with store.home_plans(table=False) as inner:
            assert not inner and store.push_name("bench")[1] == PLANNER_WORLD
        assert store.push_name("bench")[1] == world
    assert not store.home_table_held and store.push_name("full", model=None) == ("full", PLANNER_WORLD)


def test_with_the_switch_off_or_the_planners_padding_unknown_no_table_world_is_named(monkeypatch, table_on):
    from box_opening import worlds

    store = WorldStore(FLATBOT)
    store.table_top_z, store.table_extent = TABLE_Z, TABLE_XY
    assert store.home_table_block() is not None
    monkeypatch.setattr(worlds, "planner_padding", lambda: None)  # the planner's config off (body_layers "")
    assert store.home_table_block() is None
    monkeypatch.setattr(worlds, "planner_padding", lambda: 0.02)
    for off in ("0", "", "true"):  # the node sets "1" or "0"
        monkeypatch.setenv(worlds.PLANNER_TABLE_BOX_ENV, off)
        assert not worlds.table_box_on() and store.home_table_block() is None
    monkeypatch.delenv(worlds.PLANNER_TABLE_BOX_ENV)  # the default
    assert not worlds.table_box_on()
    with store.home_plans() as held:
        assert not held and store.push_name("bench") == ("bench", PLANNER_WORLD)


def test_the_planners_padding_is_its_configs_as_the_body_check_reads_it(monkeypatch):
    from box_opening import worlds
    from box_opening.runtime import approach

    monkeypatch.setattr(approach, "body_model", lambda: SimpleNamespace(padding_m=0.03))
    assert worlds.planner_padding() == pytest.approx(0.03)
    monkeypatch.setattr(approach, "body_model", lambda: None)
    assert worlds.planner_padding() is None


def _client(answer=lambda boxes: (True, "ok")):
    """A PlannerClient's set_world on a stand-in whose update_scene answers `answer(boxes)` ((ok, message); ok
    None: no answer); .sent lists the boxes of each request."""
    from box_opening.runtime.client import PlannerClient

    sent = []

    def send(boxes, exit_s=None):
        sent.append(list(boxes))
        return answer(boxes)

    c = SimpleNamespace(world_held=None, _send_boxes=send, sent=sent)
    c.set_world = lambda w, exit_s=None: PlannerClient.set_world(c, w, exit_s)
    c.planner_own_world = lambda exit_s=None: PlannerClient.planner_own_world(c, exit_s)
    return c


def test_the_client_sends_the_table_box_and_clears_it(table_on):
    from box_opening import worlds

    world = _table_world()
    box = worlds.table_box(world)
    c = _client()
    assert c.set_world(world)[0] and c.sent == [[box]]
    assert c.set_world(world) == (True, "held") and len(c.sent) == 1
    assert c.set_world(PLANNER_WORLD)[0] and c.sent[-1] == [] and c.world_held == PLANNER_WORLD
    assert c.set_world(PLANNER_WORLD) == (True, "held") and len(c.sent) == 2
    c.planner_own_world()  # nothing of ours is held: nothing sent
    assert len(c.sent) == 2
    c.set_world(world)
    c.planner_own_world()
    assert c.sent[-2:] == [[box], []] and c.world_held == PLANNER_WORLD
    fresh = _client()  # a run's first plan, not a home: cleared, whatever a run that died left in the planner
    assert fresh.set_world(PLANNER_WORLD)[0] and fresh.sent == [[]]
    fresh.planner_own_world()
    assert fresh.sent == [[]]


def test_a_table_box_the_planner_refuses_leaves_it_none_and_the_plan_goes_on(table_on):
    world = _table_world()
    c = _client(lambda boxes: (False, "frame_id is 'base_link'") if boxes else (True, "ok"))
    assert c.set_world(world)[0]  # the plan goes on, the planner without the table
    # what the planner held was unknown: cleared, so the refusal leaves none
    assert c.world_held == PLANNER_WORLD and c.sent[-1] == [] and len(c.sent) == 2
    ok, msg = c.set_world(world)  # asked again, refused again
    assert ok and "frame_id" in msg and c.world_held == PLANNER_WORLD
    assert len(c.sent) == 3  # ... and nothing to clear: a refusal keeps the boxes it had, none
    c.planner_own_world()
    assert len(c.sent) == 3


def test_a_table_box_that_gets_no_answer_may_still_land_and_is_cleared_when_the_plans_are_made(table_on):
    world = _table_world()
    answers = [(None, "update_scene did not answer in 10 s")]
    c = _client(lambda boxes: answers.pop(0) if answers else (True, "ok"))
    ok, msg = c.set_world(world)
    assert ok and "did not answer" in msg and c.world_held == world  # the plan goes on; the box counts as held
    assert c.set_world(world) == (True, "held") and len(c.sent) == 1  # not asked for again leg by leg
    c.planner_own_world()
    assert c.sent[-1] == [] and c.world_held == PLANNER_WORLD


def test_a_clear_that_fails_is_asked_again_before_the_next_plan(table_on):
    world = _table_world()
    up = [True]
    c = _client(lambda boxes: (True, "ok") if up[0] else (None, "update_scene did not answer in 10 s"))
    c.set_world(world)
    up[0] = False
    c.planner_own_world()
    assert c.world_held == world  # the planner may still hold the table
    up[0] = True
    assert c.set_world(PLANNER_WORLD)[0] and c.sent[-1] == [] and c.world_held == PLANNER_WORLD


def test_a_table_box_whose_wait_raises_after_it_was_sent_is_still_cleared_as_the_run_ends(table_on):
    """A Ctrl+C while the request's answer is waited for: the box may be in the planner, so it counts as held
    from before it is sent, and the clear at exit goes out."""
    world = _table_world()

    def interrupted(boxes):
        if boxes:
            raise KeyboardInterrupt
        return True, "ok"

    c = _client(interrupted)
    assert c.set_world(PLANNER_WORLD)[0] and c.world_held == PLANNER_WORLD
    with pytest.raises(KeyboardInterrupt):
        c.set_world(world)
    assert c.world_held == world
    c.planner_own_world()
    assert c.sent[-1] == [] and c.world_held == PLANNER_WORLD


def test_the_exit_clear_is_bounded_and_a_runs_own_clears_keep_their_timeouts(table_on):
    world = _table_world()
    waits = []
    c = _client()
    send = c._send_boxes
    c._send_boxes = lambda boxes, exit_s=None: (waits.append(exit_s), send(boxes))[1]
    c.set_world(world)
    c.planner_own_world()  # a run's own clear, after its plans
    c.set_world(world)
    c.planner_own_world(1.0)  # the exit's
    assert waits == [None, None, None, 1.0] and c.world_held == PLANNER_WORLD


class _Scene:
    """The planner's update_scene service, as a PlannerClient holds it: every request kept, answered at once
    (`answers` False: never). `up` False: the service is not there, and waiting for it takes `clock` its time."""

    def __init__(self, up=True, answers=True, clock=None):
        self.up, self.answers, self.clock, self.requests, self.waited = up, answers, clock, [], []

    def wait_for_service(self, timeout_sec=None):
        self.waited.append(timeout_sec)
        if not self.up and self.clock is not None:
            self.clock[0] += timeout_sec
        return self.up

    def call_async(self, request):
        self.requests.append(request)
        done = self.answers
        result = SimpleNamespace(success=True, message="world_empty.yaml + 1 added")
        return SimpleNamespace(done=lambda: done, result=lambda: result)


@pytest.fixture
def clock(monkeypatch):
    """[now]: the client module's clock, which only a wait moves (a spin by its timeout; _Scene's service wait)."""
    from box_opening.runtime import client

    now = [0.0]

    def spin_once(node, timeout_sec=0.0):
        now[0] += timeout_sec

    monkeypatch.setattr(client, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(client.rclpy, "spin_once", spin_once)
    return now


def _real(scene, aborted=False):
    """A PlannerClient's own set_world, _send_boxes and planner_own_world on a stand-in whose update_scene
    service is `scene` (_Scene); `aborted`: a Ctrl+C has been asked for (the CLI's abort flag)."""
    from box_opening.runtime.client import PlannerClient

    c = SimpleNamespace(world_held=None, _update_scene=scene, _base_frame="arm_mount", node=None)
    c._abort = SimpleNamespace(requested=aborted)
    c._send_boxes = lambda boxes, exit_s=None: PlannerClient._send_boxes(c, boxes, exit_s)
    c.set_world = lambda w, exit_s=None: PlannerClient.set_world(c, w, exit_s)
    c.planner_own_world = lambda exit_s=None: PlannerClient.planner_own_world(c, exit_s)
    return c


def test_the_request_is_update_scene_replace_in_the_planning_frame_with_no_path_or_world_name(table_on, clock):
    pytest.importorskip("rammp_curobo_interfaces")
    from box_opening import worlds
    from box_opening.runtime import client

    assert not hasattr(client, "SetWorld")  # box opening holds no set_world client
    c = _real(_Scene())
    box = worlds.table_box(_table_world())
    assert c._send_boxes([box]) == (True, "world_empty.yaml + 1 added")
    assert c._send_boxes([]) == (True, "world_empty.yaml + 1 added")
    table, clear = c._update_scene.requests
    assert type(table).__name__ == "UpdateScene_Request"
    assert table.frame_id == "arm_mount" and table.replace is True and list(table.remove) == []
    (sent,) = table.boxes
    assert sent.name == "box_opening_table"
    p, q, d = sent.pose.position, sent.pose.orientation, sent.dims
    assert [p.x, p.y, p.z] == pytest.approx(box["position"]) and [d.x, d.y, d.z] == pytest.approx(box["dims"])
    assert (q.x, q.y, q.z, q.w) == (0.0, 0.0, 0.0, 1.0)  # upright
    assert clear.frame_id == "arm_mount" and clear.replace is True and list(clear.boxes) == []  # the clear
    assert clock[0] == 0.0  # a service that is there and answers: nothing is waited for


def test_a_runs_scene_call_gives_up_after_2_s_for_the_service_and_10_s_for_the_answer_the_exits_after_1_s_each(
    table_on, clock
):
    """The real waits, on the client's clock: no service, nothing was sent (False, as a refusal); no answer in
    time, the request may still land (None)."""
    pytest.importorskip("rammp_curobo_interfaces")
    from box_opening import worlds

    box = worlds.table_box(_table_world())
    for exit_s, service_s, answer_s in ((None, 2.0, 10.0), (1.0, 1.0, 1.0)):
        clock[0] = 0.0
        c = _real(_Scene(up=False, clock=clock))
        assert c._send_boxes([box], exit_s)[0] is False and not c._update_scene.requests
        assert clock[0] == pytest.approx(service_s)
        clock[0] = 0.0
        c = _real(_Scene(answers=False, clock=clock))
        ok, msg = c._send_boxes([box], exit_s)
        assert ok is None and "did not answer" in msg and len(c._update_scene.requests) == 1
        assert answer_s <= clock[0] <= answer_s + 0.11


def test_once_a_ctrl_c_is_asked_for_a_runs_scene_calls_wait_for_nothing_and_the_exit_clear_waits_its_bound(
    table_on, clock
):
    """A lookahead's plans run while a motion flies, and that motion's cancel is sent only when they return
    (PlannerClient.execute): with a planner that never answers, a scene call must not hold the cancel up. The
    request still goes out, unanswered it may still land, and the box stays held for the clear at exit, which
    runs after the Ctrl+C and waits its own second whatever the flag."""
    pytest.importorskip("rammp_curobo_interfaces")
    world = _table_world()
    scene = _Scene(answers=False, clock=clock)
    c = _real(scene, aborted=True)
    assert c.set_world(world)[0] and c.world_held == world  # sent, its answer not waited for: it counts as held
    c.planner_own_world()  # the clear after the plans: sent, not waited for either
    assert clock[0] == 0.0 and [len(r.boxes) for r in scene.requests] == [1, 0]
    assert c.world_held == world  # no answer: the exit clear's to reconcile
    c.planner_own_world(1.0)
    assert [len(r.boxes) for r in scene.requests] == [1, 0, 0] and 1.0 <= clock[0] <= 1.11


def test_once_a_ctrl_c_is_asked_for_a_missing_service_is_not_waited_for_either(table_on, clock):
    pytest.importorskip("rammp_curobo_interfaces")
    world = _table_world()
    scene = _Scene(up=False, clock=clock)
    c = _real(scene, aborted=True)
    c.world_held = world  # a box sent before the Ctrl+C
    c.planner_own_world()
    assert clock[0] == 0.0 and not scene.requests and c.world_held == world
    c.planner_own_world(1.0)  # the exit clear: its second for the service, no longer
    assert clock[0] == pytest.approx(1.0) and not scene.requests and c.world_held == world

    class AbortedWhileWaiting(_Scene):
        def wait_for_service(self, timeout_sec=None):
            c._abort.requested = True  # the Ctrl+C lands during the first wait
            return super().wait_for_service(timeout_sec)

    clock[0] = 0.0
    c = _real(AbortedWhileWaiting(up=False, clock=clock))
    c.world_held = world
    c.planner_own_world()
    assert clock[0] == pytest.approx(0.25)  # the wait under way ends, and no other is begun
