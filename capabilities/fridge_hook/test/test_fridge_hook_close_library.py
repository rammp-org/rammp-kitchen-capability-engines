"""The close's plan library: lookups, the preferred push start, building it and the settings gate."""

import json

import pytest

from fridge_hook import close_library
from fridge_hook import constants as F
from fridge_hook.close_library import CloseLibrary, build, door_key


def pick(edge=-0.10, z_rel=0.58, yaw=0.0, pitch=0.0, via=True):
    return dict(edge=edge, z_rel=z_rel, yaw=yaw, pitch=pitch, via=via)


def entry(x, y, yaw=0.0, deg=94.0, strategy="flick", ok=True, retreat=0.2, **kw):
    return dict(h=[x, y], yaw=yaw, deg=deg, strategy=strategy, ok=ok, pick=pick(**kw) if ok else None, retreat=retreat)


def test_the_key_is_the_hinge_the_doors_yaw_and_how_far_it_is_open():
    door = {"hinge": [1.0, 0.2, 0.26], "closed_normal": [-1.0, 0.0, 0.0]}
    assert door_key(door, 94.0) == pytest.approx((1.0, 0.2, 0.0, 94.0))


def test_near_weighs_yaw_and_opening_and_keeps_to_its_strategy():
    lib = CloseLibrary(
        [entry(1.0, 0.2), entry(1.0, 0.2, yaw=3.0), entry(1.0, 0.2, deg=90.0), entry(1.0, 0.2, strategy="push")]
    )
    near = lib.near((1.0, 0.2, 0.0, 94.0), "flick")
    assert [round(d, 4) for d, _ in near] == [0.0, 0.02, 0.03]
    assert [e["strategy"] for _, e in lib.near((1.0, 0.2, 0.0, 94.0), "push")] == ["push"]


def test_prefer_takes_the_neighbours_push_start_and_its_back_out():
    lib = CloseLibrary(
        [
            entry(1.00, 0.20, yaw=45.0 * 0, edge=-0.05, retreat=0.15),
            entry(1.02, 0.20, edge=-0.05, retreat=0.15),
            entry(1.00, 0.22, edge=-0.10),  # outvoted
            entry(1.01, 0.20, ok=False),  # a failure doesn't vote
        ]
    )
    got = lib.prefer((1.0, 0.2, 0.0, 94.0), "flick")
    assert got == dict(edge=-0.05, z_rel=0.58, yaw=0.0, pitch=0.0, via=True, retreat=0.15)
    assert lib.prefer((1.0, 0.2, 0.0, 94.0), "push") is None  # none of that strategy
    assert lib.prefer((0.5, 0.5, 0.0, 94.0), "flick") is None  # nothing near


def test_build_keeps_every_close_plan_keyed_on_the_door_it_saw():
    dry = dict(ok=True, door_key=[1.0, 0.2, 3.0, 94.0], pick=dict(pick(), radius=0.55, z=0.42), retreat_m=0.2)
    moved = dict(ok=True, door_key=[1.05, 0.2, 3.0, 94.0], pick=dict(pick(via=False)), retreat_m=0.15)
    rows = [
        dict(hold=1, dry=dry, moved=moved),
        dict(hold=1, dry=dry),  # a repeat: the first kept
        dict(hold=0, dry=dict(ok=False, door_key=[0.9, 0.4, -8.0, 94.0], why="no push start")),
    ]
    lib = build(rows, {"k": 1}, note="test")
    assert lib["meta"] == dict(settings={"k": 1}, note="test", planned=3)
    a, b, c = lib["entries"]
    assert a == dict(h=[1.0, 0.2], yaw=3.0, deg=94.0, strategy="flick", ok=True, pick=pick(), retreat=0.2)
    assert b["h"] == [1.05, 0.2] and b["pick"]["via"] is False and b["retreat"] == 0.15
    assert c == dict(h=[0.9, 0.4], yaw=-8.0, deg=94.0, strategy="push", ok=False, pick=None, retreat=None)


def test_used_only_when_built_with_these_settings(tmp_path):
    expected = {"mount_tilt_deg": 30.0, "close_search_sha256": "abc"}
    path = tmp_path / "close_library.jsonl"
    lib = build([], expected)
    path.write_text(close_library.dumps(lib))
    info, warn = [], []
    assert CloseLibrary.load(path, expected, log=info.append, warn=warn.append) is not None
    assert "planned doors" in info[-1] and not warn
    # not used (built with other settings, or missing): a warning, so a run without it is visible
    other = dict(expected, close_search_sha256="other")
    assert CloseLibrary.load(path, other, log=info.append, warn=warn.append) is None
    assert "built with other close_search_sha256" in warn[-1]
    assert CloseLibrary.load(tmp_path / "missing.jsonl", expected, log=info.append, warn=warn.append) is None
    assert len(warn) == 2 and len(info) == 1


def test_the_search_digest_follows_the_constants_that_shape_the_search(monkeypatch):
    before = close_library.search_digest()
    monkeypatch.setattr(F, "CLOSE_YAWS_DEG", (0, 45))
    assert close_library.search_digest() != before


def test_settings_carry_the_node_parameters_and_both_digests(tmp_path):
    (tmp_path / "planner.yaml").write_text("a: 1\n")
    cfg = {"mount_tilt_deg": 30.0, "chair_back_dir": (1.0, 0.0), "hinge_side": "right", "other": 5}
    got = close_library.settings(cfg, str(tmp_path / "planner.yaml"))
    assert got["chair_back_dir"] == [1.0, 0.0] and "other" not in got
    assert got["close_search_sha256"] == close_library.search_digest()
    assert len(got["planner_config_sha256"]) == 64
    assert json.loads(json.dumps(got)) == got


def test_the_packaged_library_matches_the_fragment_and_the_search():
    """The library shipped with the package was built with the fragment's settings and the close's search constants
    as they are (the planner config is the deployment's, checked at startup): a change to either needs a new sweep."""
    from pathlib import Path

    import yaml

    root = Path(close_library.__file__).parent
    packaged = root / "close_library.jsonl"
    if not packaged.exists():
        pytest.skip("no packaged library")
    frag = yaml.safe_load((root.parent / "rammp-alternative.yaml").read_text())["params"]
    built = close_library.read(packaged)["meta"]["settings"]
    expected = json.loads(json.dumps({k: frag.get(k) for k in close_library.SETTINGS_KEYS}))
    assert {k: built.get(k) for k in close_library.SETTINGS_KEYS} == expected
    assert built["close_search_sha256"] == close_library.search_digest()


def test_a_library_with_a_malformed_entry_is_not_used(tmp_path):
    path = tmp_path / "close_library.jsonl"
    path.write_text(close_library.dumps(dict(meta=dict(settings={}), entries=[dict(h=[1.0, 0.2], deg=94.0)])))
    info, warn = [], []
    assert CloseLibrary.load(path, None, log=info.append, warn=warn.append) is None
    assert "malformed entry" in warn[-1] and not info
