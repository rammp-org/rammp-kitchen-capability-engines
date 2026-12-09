"""The lid's spot picked by the user on a preplanned map (tasks/lid_map, lid_pick.py, press_demo --lid-map): the
map's files, the engine's answer on stdin, the run's clock, and full runs (test_reach_lid_off's _full_flow) that
take the lid to the holding pose, ask, and fly the picked spot's stored carry."""

import io
import json
import math
import sys
import time

import numpy as np
import pytest
import test_reach_lid_off as trlo
from conftest import leg as make_leg

from box_opening.models.container import ContainerModel, ContainerPose
from box_opening.tasks import lid_map as lm
from box_opening.tasks import reach_lid_off as rlo
from box_opening.tasks.press_demo import LineUpEar, place_quat

HOLD = [0.3, -1.2, -3.1, -2.1, 0.0, -1.0, -0.25]
TABLE_Z = trlo.BUTTON[2] - 0.121  # the table _full_flow's scene camera measures


def _write_map(path, spots, model, table_z=TABLE_Z, hold=HOLD, ok=None, quat_turn=0.0):
    """A lid map at `path`: `spots` (x, y) with the hand straight down at yaw 0, each carry a short joint path from
    `hold` to over its spot (hover 0.3 m up), its attitude press_demo.place_quat's (turned by `quat_turn` rad)."""
    (path / "plans").mkdir(parents=True)
    ok = np.ones(len(spots), bool) if ok is None else np.asarray(ok, bool)
    np.savez(
        path / "map.npz",
        x=np.array([s[0] for s in spots]),
        y=np.array([s[1] for s in spots]),
        ok=ok,
        q0=np.array(hold),
        table_z=float(table_z),
        step=0.03,
        yaw=np.zeros(len(spots)),
        why=np.array([""] * len(spots)),
    )
    for i, (x, y) in enumerate(spots):
        if not ok[i]:
            continue
        quat = list(place_quat(model, ContainerPose((x, y, table_z), quat_turn)))
        q = [list(hold), [v + 0.01 for v in hold], [v + 0.02 for v in hold]]
        lm.save_plan(path, i, ["joint_%d" % k for k in range(1, 8)], q, quat, [x, y, table_z + 0.3], [x, y, table_z])
    return lm.load(path)


@pytest.fixture
def pink():
    return ContainerModel.load(trlo.PINK)


def test_a_lid_map_keeps_each_spots_carry_as_saved(tmp_path, pink):
    m = _write_map(tmp_path / "m", [(0.5, 0.0), (0.5, 0.03)], pink, ok=[True, False])
    p = m.plan(0)
    assert p["q"][0] == pytest.approx(HOLD) and p["hover"][2] == pytest.approx(TABLE_Z + 0.3)
    assert m.plan(1) is None and m.plan(7) is None  # no plan where the map has none, nor off the map
    assert m.start_off_deg(HOLD) == pytest.approx(0.0)


def test_a_map_without_yaws_is_not_a_lid_map(tmp_path):
    (tmp_path / "plans").mkdir()
    np.savez(tmp_path / "map.npz", x=[0.5], y=[0.0], ok=[True], q0=np.zeros(7), table_z=0.2, step=0.03)
    with pytest.raises(ValueError, match="not a lid map"):
        lm.load(tmp_path)


def test_the_ear_hears_the_picked_spot_as_a_go_and_forgets_it_next_round():
    ear = LineUpEar(io.StringIO('{"lid_spot": 4}\n'))
    for _ in range(100):
        if ear.heard():
            break
        time.sleep(0.01)
    assert ear.go and ear.spot == 4
    ear.again()  # the pipe has ended since: a stop from the start, no spot
    assert ear.stop and ear.spot is None


def test_a_spot_that_is_not_a_whole_number_is_not_heard():
    ear = LineUpEar(io.StringIO('{"lid_spot": true}\n{"lid_spot": "3"}\n'))
    time.sleep(0.1)
    assert ear.spot is None and not ear.go and ear.stop  # the pipe closed with no go: a stop


def test_the_run_clock_does_not_count_the_users_pick(monkeypatch):
    now = [100.0]
    env = {rlo.RUN_BUDGET_ENV: json.dumps({"s": 90.0, "from": 100.0, "go": False})}
    clock = rlo.RunClock(env=env, now=lambda: now[0])
    now[0] = 160.0
    assert clock.left_s() == pytest.approx(30.0)
    clock.pause(45.0)
    assert clock.left_s() == pytest.approx(75.0)


def test_blocked_spots_are_the_containers_no_land_circle_and_round_the_spots_tried(ctx, tmp_path, pink):
    ctx.model = pink
    spots = [(x, y) for x in np.arange(0.4, 0.9, 0.03) for y in np.arange(-0.6, 0.3, 0.03)]
    m = _write_map(tmp_path / "m", spots, pink)
    ctx.cpose = ContainerPose((0.66, -0.57, TABLE_Z), 0.0)
    why = lm.blocked(ctx, m, tried=[(0.5, 0.0)])
    r = rlo.no_land_radius(pink)
    near_box = np.hypot(m.x - 0.66, m.y + 0.57) < r
    assert (why[near_box] == lm.BLOCKED_NEAR_BOX).all() and near_box.any()
    near_tried = (np.hypot(m.x - 0.5, m.y) < max(pink.lid_dims[:2])) & ~near_box
    assert (why[near_tried] == lm.BLOCKED_TRIED).all() and near_tried.any()
    assert (why[~near_box & ~near_tried] == "").all()


def _lid_map_flow(ctx, monkeypatch, tmp_path, answers, spots=((0.4, 0.2), (0.4, 0.26)), quat_turn=0.0, **kw):
    """_full_flow with the lid map on: the map at tmp_path/map (its table the one the run measures), the holding
    pose reached by a stand-in that puts the arm there, and the user's `answers` (a spot index, or None for "put
    the lid back") given in turn to each pick the run asks for. Returns _full_flow's (code, rec, chain, rows) and
    the pick messages asked."""
    pink = ContainerModel.load(trlo.PINK)
    ctx.lid_map = _write_map(tmp_path / "map", list(spots), pink, quat_turn=quat_turn)
    ctx.lid_hold = list(HOLD)
    asked, queue = [], list(answers)
    held = []

    def to_hold(ctx_, cfg_, runner_, hold):
        held.append(list(ctx_.client.live))
        runner_.run([make_leg("lid:to-hold", start=list(ctx_.client.live), end=list(hold))], execute=True)
        return None, False

    def request(ctx_, lmap, n, blocked_why, why_again=None):
        return {"pick": {"n": n, "blocked": [str(w) for w in blocked_why], "again": why_again}}

    def ask(ctx_, runner_, msg):
        asked.append(msg["pick"])
        return queue.pop(0)

    monkeypatch.setattr(lm, "to_hold", to_hold)
    monkeypatch.setattr(lm, "pick_request", request)
    monkeypatch.setattr(lm, "ask", ask)
    got = trlo._full_flow(ctx, monkeypatch, tmp_path, [(trlo.BUTTON, 0.4), (trlo.UP, 9.0)], one_motion=False, **kw)
    return (*got, asked, held)


def test_the_picked_spots_stored_carry_flies_from_the_holding_pose_and_sets_the_lid_down(ctx, monkeypatch, tmp_path):
    code, rec, _chain, rows, asked, held = _lid_map_flow(ctx, monkeypatch, tmp_path, [1])
    assert code == 0 and len(asked) == 1 and asked[0]["again"] is None
    assert not any(name == "lid:carry" for name, _ in rec.plans)  # stored: never planned in the run
    carry = rec.legs["lid:carry"]
    assert [p.positions for p in carry.traj.points][0] == pytest.approx(HOLD)
    order = [e for e in rec.events if e in ("lid:clear", "lid:to-hold", "lid:carry", "place:touch", "place:open")]
    assert order == ["lid:clear", "lid:to-hold", "lid:carry", "place:touch", "place:open"]
    ((drop, how),) = rec.setdowns
    assert drop.xyz[:2] == pytest.approx((0.4, 0.26)) and drop.xyz[2] == pytest.approx(TABLE_Z) and how == "met"
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert spot["tier"] == "picked" and spot["map_spot"] == 1


def test_no_table_felt_backs_up_returns_to_hold_and_asks_again_with_that_spot_dimmed(ctx, monkeypatch, tmp_path):
    code, rec, _chain, rows, asked, held = _lid_map_flow(ctx, monkeypatch, tmp_path, [0, 1], setdown=["never", "met"])
    assert code == 0 and len(asked) == 2 and len(held) == 2
    assert asked[1]["again"].startswith("no table was felt where the lid went down")
    assert asked[1]["blocked"][0] == lm.BLOCKED_TRIED and asked[0]["blocked"][0] == ""
    assert [d.xyz[:2] for d, _ in rec.setdowns] == [pytest.approx((0.4, 0.2)), pytest.approx((0.4, 0.26))]
    after = rec.events[rec.events.index("place:touch") + 1 :]
    assert after[:2] == ["lid:back-up", "lid:to-hold"]  # up, then back to the holding pose before asking
    assert "place:open" in rec.events and rec.events.count("place:open") == 1  # let go once: where it met the table


def test_put_the_lid_back_takes_it_back_onto_the_box(ctx, monkeypatch, tmp_path, capsys):
    code, rec, _chain, rows, asked, _held = _lid_map_flow(ctx, monkeypatch, tmp_path, [None])
    assert code == 1 and "lid:carry" not in rec.events and "place:open" not in rec.events
    after = rec.events[rec.events.index("lid:to-hold") + 1 :]
    assert after[:4] == ["lid:back-over", "lid:put-back", "lid:release", "lid:rise-off"] and after[-1] == "home"
    assert "PUT BACK: the user asked for the lid back on the box, or picked no spot" in capsys.readouterr().out


def test_a_map_planned_for_another_set_down_attitude_is_refused_at_the_spot_and_asked_again(ctx, monkeypatch, tmp_path):
    code, rec, _chain, rows, asked, _held = _lid_map_flow(ctx, monkeypatch, tmp_path, [0, None], quat_turn=0.3)
    assert code == 1 and "lid:carry" not in rec.events
    assert "set-down attitude" in asked[1]["again"] and asked[1]["blocked"][0] == lm.BLOCKED_TRIED
    (refused,) = (r for r in rows if r["leg"] == "lid_pick" and r.get("stage") == "refused")
    assert refused["spot"] == 0


def test_with_the_lid_map_nothing_is_chosen_before_the_press_but_a_table_off_the_maps_height_stops_the_run(
    ctx, monkeypatch, tmp_path
):
    pink = ContainerModel.load(trlo.PINK)
    ctx.lid_map = _write_map(tmp_path / "map", [(0.4, 0.2)], pink, table_z=TABLE_Z + 0.05)
    ctx.lid_hold = list(HOLD)
    code, rec, _chain, rows = trlo._full_flow(
        ctx, monkeypatch, tmp_path, [(trlo.BUTTON, 0.4)], spot_before=True, one_motion=False
    )
    assert code == 1 and "depth:press" not in rec.events
    (before,) = (r for r in rows if r["leg"] == "lid_spot_before")
    assert before["map_off_m"] == pytest.approx(-0.05)
    assert any("from the" in (r.get("why") or "") for r in rows if r["leg"] == "reach_refused")


def test_the_engine_reads_the_runs_pick_request_once(tmp_path):
    from box_opening import node

    pick = {"n": 1, "map": "/state/maps/x", "again": None}
    code = "import json, sys; print('@@ ' + json.dumps({'pick': %r})); sys.stdout.flush()" % (pick,)
    run_ = node.Run([sys.executable, "-c", code], env=None, log=lambda *a: None, talk=True)
    for _ in range(200):
        got = run_.take_pick()
        if got is not None:
            break
        time.sleep(0.01)
    assert got == pick and run_.take_pick() is None


def test_the_engine_hands_the_run_the_lid_map_and_its_holding_pose(monkeypatch, tmp_path):
    from box_opening import node

    eng = node.Capability.__new__(node.Capability)
    params = dict(node.PARAMS, lid_map="counter", lid_hold_deg=[1.0, 2, 3, 4, 5, 6, 7], state_dir=str(tmp_path))
    monkeypatch.setattr(node.Capability, "_param", lambda self, name: params[name])
    monkeypatch.setattr(node.Capability, "_rest_args", lambda self: [])
    monkeypatch.setattr(node, "executable", lambda name: name)
    monkeypatch.setattr(node, "config_path", lambda name, sub=None: name)
    argv = eng._argv("open_box")
    i = argv.index("--lid-map")
    assert argv[i + 1] == str(tmp_path / "maps" / "counter")
    assert [float(v) for v in argv[i + 3 : i + 10]] == [1.0, 2, 3, 4, 5, 6, 7]
    params["lid_hold_deg"] = [1.0, 2.0]
    with pytest.raises(node.EngineError, match="lid_hold_deg must be 7"):
        eng._argv("open_box")
    params["lid_map"] = ""
    assert "--lid-map" not in eng._argv("open_box")


def test_the_pickers_blocked_spots_come_from_the_runs_reasons():
    from box_opening.lid_pick import blocked_array

    out = blocked_array(5, {"too near": [0, 4], "tried": [2, 9]})
    assert list(out) == ["too near", "", "tried", "", "too near"]


def test_a_holding_pose_not_the_maps_start_stops_the_run_before_it_moves(tmp_path, pink):
    from types import SimpleNamespace

    from box_opening.tasks.press_demo import lid_map_or_exit

    _write_map(tmp_path / "m", [(0.5, 0.0)], pink)
    args = SimpleNamespace(guide=True, lid_map=str(tmp_path / "m"), lid_hold_deg=[math.degrees(v) for v in HOLD])
    lmap, hold = lid_map_or_exit(args)
    assert hold == pytest.approx(HOLD)
    args.lid_hold_deg = [math.degrees(v) + 2.0 for v in HOLD]
    with pytest.raises(SystemExit, match="from the lid map's start"):
        lid_map_or_exit(args)
    args.lid_hold_deg, args.guide = [math.degrees(v) for v in HOLD], False
    with pytest.raises(SystemExit, match="needs --guide"):
        lid_map_or_exit(args)


def test_the_lid_is_planned_to_the_holding_pose_and_flown_there(ctx, monkeypatch, tmp_path):
    from box_opening.runtime import approach
    from box_opening.runtime.runner import Runner

    monkeypatch.setattr(approach, "_chain", lambda: trlo._Chain())
    runner = Runner(ctx.client, log_dir=tmp_path)
    why, moved = lm.to_hold(ctx, None, runner, HOLD)
    assert why is None and not moved
    assert ctx.client.joint_targets[-1] == pytest.approx(HOLD) and ctx.client.live == pytest.approx(HOLD)
    sent = len(ctx.client.executed)
    assert lm.to_hold(ctx, None, runner, HOLD) == (None, False) and len(ctx.client.executed) == sent  # there already


def test_a_way_to_the_holding_pose_low_over_the_canister_is_refused_before_anything_flies(ctx, monkeypatch, tmp_path):
    from box_opening.runtime import approach
    from box_opening.runtime.runner import Runner

    monkeypatch.setattr(approach, "_chain", lambda: trlo._Chain())
    monkeypatch.setattr(rlo, "lid_low_over_box", lambda ctx_, pts, held, **kw: "the lid 12 mm under the canister's top")
    runner = Runner(ctx.client, log_dir=tmp_path)
    why, moved = lm.to_hold(ctx, None, runner, HOLD)
    assert "the lid 12 mm under the canister's top" in why and not moved and not ctx.client.executed
