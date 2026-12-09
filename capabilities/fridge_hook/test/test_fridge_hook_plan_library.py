"""The hook's plan library: lookups, lag order, seeds and the settings gate."""

import json

import numpy as np
import pytest
import yaml

from fridge_hook import plan_library
from fridge_hook.plan_library import PlanLibrary, build, door_yaw_deg

Q = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]


def entry(x, y, z=0.32, yaw=0.0, ok=True, lag=55.0, q=Q):
    return dict(h=[x, y, z], yaw=yaw, ok=ok, lag=lag if ok else None, q_lineup=q if ok else None, q_grasp=None)


def test_door_yaw_is_the_heading_into_the_door():
    assert door_yaw_deg([-1.0, 0.0, 0.0]) == pytest.approx(0.0)
    th = np.radians(10.0)
    assert door_yaw_deg([-np.cos(th), -np.sin(th), 0.0]) == pytest.approx(10.0)


def test_near_weighs_a_degree_of_yaw_as_a_centimetre():
    lib = PlanLibrary([entry(0.85, -0.25), entry(0.85, -0.25, yaw=3.0), entry(0.90, -0.25)])
    near = lib.near([0.85, -0.25, 0.32], 0.0)
    assert [round(d, 4) for d, _ in near] == [0.0, 0.03]
    assert lib.near([0.85, -0.25, 0.32], 0.0, radius=0.02) == [(0.0, lib.entries[0])]


def test_lag_order_puts_the_neighbours_lag_first_and_keeps_every_lag():
    lib = PlanLibrary([entry(0.85, -0.25, lag=55.0), entry(0.86, -0.25, lag=55.0), entry(0.85, -0.24, lag=45.0)])
    assert lib.lag_order([0.85, -0.25, 0.32], 0.0, (65.0, 60.0, 55.0, 45.0)) == (55.0, 45.0, 65.0, 60.0)
    # nothing near: the configured order
    assert lib.lag_order([0.5, 0.5, 0.32], 0.0, (65.0, 60.0, 55.0, 45.0)) == (65.0, 60.0, 55.0, 45.0)
    # failures do not vote
    lib = PlanLibrary([entry(0.85, -0.25, ok=False)])
    assert lib.lag_order([0.85, -0.25, 0.32], 0.0, (65.0, 55.0)) == (65.0, 55.0)


def test_seed_only_from_a_near_handle_that_hooked():
    lib = PlanLibrary([entry(0.85, -0.25, ok=False), entry(0.87, -0.25, q=[0.0] * 7), entry(0.95, -0.25)])
    np.testing.assert_array_equal(lib.seed([0.85, -0.25, 0.32], 0.0), np.zeros(7))
    assert lib.seed([0.80, -0.25, 0.32], 0.0) is None  # 7 cm from the nearest that hooked


def test_feasible_and_best_target():
    entries = [entry(0.85 + 0.02 * i, -0.25 + 0.02 * j, ok=(i, j) != (2, 2)) for i in range(3) for j in range(3)]
    lib = PlanLibrary(entries)
    assert lib.feasible([0.89, -0.21, 0.32], 0.0, radius=0.021) == (2, 3)  # the failed corner and its two neighbours
    best = lib.best_target(yaw=0.0, radius=0.021)
    hooked, planned = lib.feasible(best["h"], best["yaw"], radius=0.021)
    assert best["ok"] and hooked == planned == 5  # the middle: every neighbour hooked, the most of them


def test_build_from_bench_rows():
    rows = [
        dict(x=0.85, y=-0.25, z=0.32, yaw=0.0, ok=True, lag=55.0, plan={"q_approach_legs": [Q, [0.0] * 7]}),
        dict(x=0.85, y=-0.25, z=0.32, yaw=0.0, ok=False),  # a repeat: the first kept
        dict(x=0.95, y=-0.25, z=0.32, yaw=0.0, ok=False, why="no plan"),
        dict(x=0.90, y=-0.25, z=0.32, yaw=0.0, ok=True, lag=45.0),  # hooked, joints not recorded: no seed
    ]
    lib = build(rows, {"a": 1}, "test")
    assert lib["meta"] == {"settings": {"a": 1}, "note": "test", "planned": 3}
    assert [(e["h"][0], e["ok"], e.get("lag")) for e in lib["entries"]] == [
        (0.85, True, 55.0),
        (0.95, False, None),
        (0.9, True, 45.0),
    ]
    assert lib["entries"][0]["q_lineup"] == Q and "q_grasp" not in lib["entries"][0]
    assert "q_lineup" not in lib["entries"][2] and set(lib["entries"][1]) == {"h", "yaw", "ok"}


def write_config(tmp_path, robot="a: 1\n"):
    (tmp_path / "robot.yml").write_text(robot)
    (tmp_path / "planner.yaml").write_text("robot: robot.yml\n")
    return str(tmp_path / "planner.yaml")


CFG = {
    "mount_tilt_deg": 30,
    "start_joints_deg": [65.96, -49.42, -122.8, -130.55, 132.09, 104.52, 4.2],
    "open_hook_tilt_deg": 5,
    "open_hook_lags_deg": [65.0, 60.0, 55.0, 45.0],
    "open_hook_lineup_m": 0.08,
    "open_hook_firm_deg": 8.0,
    "open_grasp_offset_m": 0.10,
    "handle_length_m": 0.3302,
    "open_profile": "hook",
    "grasp": "front",
    "hinge_side": "left",
}


def test_the_library_is_used_only_with_the_settings_it_was_built_with(tmp_path):
    planner = write_config(tmp_path)
    built = plan_library.settings(CFG, planner)
    path = tmp_path / "lib.jsonl"
    path.write_text(plan_library.dumps(build([dict(x=0.85, y=-0.25, z=0.32, yaw=0.0, ok=False)], built)))
    logs = []
    assert PlanLibrary.load(path, plan_library.settings(dict(CFG), planner), log=logs.append) is not None
    # tuples (a ROS parameter's list) compare as the file's lists
    same = dict(CFG, open_hook_lags_deg=(65.0, 60.0, 55.0, 45.0), open_hook_lineup_m=0.08)
    assert PlanLibrary.load(path, plan_library.settings(same, planner), log=logs.append) is not None
    other = dict(CFG, open_hook_tilt_deg=25)
    assert PlanLibrary.load(path, plan_library.settings(other, planner), log=logs.append) is None
    assert "open_hook_tilt_deg" in logs[-1]
    # another robot model or chair layers: another planner config digest
    write_config(tmp_path, robot="a: 2\n")
    assert PlanLibrary.load(path, plan_library.settings(CFG, planner), log=logs.append) is None
    assert "planner_config_sha256" in logs[-1]
    assert PlanLibrary.load(tmp_path / "missing.json", None, log=logs.append) is None


def test_worlds_other_engines_write_at_run_time_do_not_change_the_digest(tmp_path):
    """feeding and drinking write task_worlds/*.yaml into the robot's planner config directory while the chair runs."""
    planner = write_config(tmp_path)
    before = plan_library.config_digest(planner)
    (tmp_path / "task_worlds").mkdir()
    (tmp_path / "task_worlds" / "feeding_world.yaml").write_text("cuboid: {}\n")
    assert plan_library.config_digest(planner) == before
    (tmp_path / "layer_seat.yaml").write_text("obstacles: []\n")  # a chair layer is part of the model
    assert plan_library.config_digest(planner) != before


def test_the_cli_builds_from_the_fragment(tmp_path):
    planner = write_config(tmp_path)
    frag = tmp_path / "fragment.yaml"
    frag.write_text(yaml.safe_dump({"id": "fridge_hook", "params": CFG}))
    runs = tmp_path / "runs.jsonl"
    runs.write_text(
        json.dumps(dict(x=0.85, y=-0.25, z=0.32, yaw=0.0, ok=True, lag=55.0, plan={"q_approach_legs": [Q, Q]})) + "\n"
    )
    out = tmp_path / "lib.jsonl"
    plan_library.main([str(out), str(frag), planner, str(runs)])
    lib = PlanLibrary.load(out, plan_library.settings(CFG, planner), log=lambda _: None)
    assert lib.ok_count() == 1


def test_the_packaged_library_matches_the_fragment():
    """The library shipped with the package was built with the fragment's hook settings (the planner config is the
    deployment's, checked at startup)."""
    from pathlib import Path

    root = Path(plan_library.__file__).parent
    packaged = root / "hook_library.jsonl"
    if not packaged.exists():
        pytest.skip("no packaged library")
    frag = yaml.safe_load((root.parent / "rammp-alternative.yaml").read_text())["params"]
    built = plan_library.read(packaged)["meta"]["settings"]
    expected = json.loads(json.dumps({k: frag.get(k) for k in plan_library.SETTINGS_KEYS}))
    assert {k: built.get(k) for k in plan_library.SETTINGS_KEYS} == expected


def test_a_library_not_used_is_a_warning(tmp_path):
    """Loaded: info. Not used (unreadable, or built with other settings): warn, so a run without it is visible."""
    planner = write_config(tmp_path)
    path = tmp_path / "lib.jsonl"
    path.write_text(plan_library.dumps(build([dict(x=0.85, y=-0.25, z=0.32, yaw=0.0, ok=False)], dict())))
    info, warn = [], []
    assert PlanLibrary.load(path, plan_library.settings(CFG, planner), log=info.append, warn=warn.append) is None
    assert not info and "not used" in warn[-1]
    assert PlanLibrary.load(tmp_path / "missing.jsonl", None, log=info.append, warn=warn.append) is None
    assert not info and len(warn) == 2
    assert PlanLibrary.load(path, None, log=info.append, warn=warn.append) is not None
    assert "planned handles" in info[-1] and len(warn) == 2
