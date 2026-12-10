import json
from types import SimpleNamespace

import numpy as np
import pytest

from microwave import placement


def test_a_chair_square_to_the_door():
    chair = placement.chair_in_microwave([0.7, 0.0, 0.3], [-1.0, 0.0, 0.0])
    assert chair == pytest.approx({"out_m": 0.7, "right_m": 0.0, "up_m": -0.3, "yaw_deg": 0.0})


def test_the_normal_is_taken_pointing_out_toward_the_chair():
    a = placement.chair_in_microwave([0.7, 0.1, 0.3], [-1.0, 0.0, 0.0])
    assert placement.chair_in_microwave([0.7, 0.1, 0.3], [1.0, 0.0, 0.0]) == a


def test_left_right_and_turn_as_seen_facing_the_microwave():
    """The handle on the arm base's right (y < 0): the chair stands to the handle's left. The door's normal turned
    toward the base's left: the chair is turned to the right of square."""
    assert placement.chair_in_microwave([0.7, -0.15, 0.3], [-1.0, 0.0, 0.0])["right_m"] == pytest.approx(-0.15)
    t = np.radians(10.0)
    chair = placement.chair_in_microwave([0.7, 0.0, 0.3], [-np.cos(t), -np.sin(t), 0.0])
    assert chair["yaw_deg"] == pytest.approx(10.0)
    assert np.hypot(chair["out_m"], chair["right_m"]) == pytest.approx(0.7, abs=1e-3)  # the same distance, seen turned


def test_each_run_is_logged_and_appended_with_its_outcome(tmp_path, monkeypatch):
    monkeypatch.setattr(placement.dc, "DATA_DIR", tmp_path)
    monkeypatch.setattr(placement.dc, "DEBUG_FILES", True)
    events = []
    log = SimpleNamespace(dir=tmp_path / "20261209_050000_open", event=lambda kind, **kw: events.append((kind, kw)))
    placement.record(log, "open", [0.7, 0.0, 0.3], [-1.0, 0.0, 0.0], "detected", True)
    placement.record(log, "close", [0.7, 0.0, 0.3], [-1.0, 0.0, 0.0], "door file", False, RuntimeError("stopped"))
    lines = [json.loads(line) for line in (tmp_path / placement.PLACEMENTS_FILE).read_text().splitlines()]
    assert [(e["task"], e["ok"], e["error"]) for e in lines] == [("open", True, None), ("close", False, "stopped")]
    assert lines[0]["run"] == "20261209_050000_open" and lines[0]["chair_in_microwave"]["out_m"] == 0.7
    assert [k for k, _ in events] == ["placement", "placement"]


def test_without_debug_files_the_run_is_logged_but_no_file_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(placement.dc, "DATA_DIR", tmp_path)
    monkeypatch.setattr(placement.dc, "DEBUG_FILES", False)
    events = []
    log = SimpleNamespace(dir=tmp_path / "20261209_050000_open", event=lambda kind, **kw: events.append((kind, kw)))
    placement.record(log, "open", [0.7, 0.0, 0.3], [-1.0, 0.0, 0.0], "detected", True)
    assert [k for k, _ in events] == ["placement"]
    assert list(tmp_path.iterdir()) == []


def test_a_failed_write_doesnt_stop_the_task(tmp_path, monkeypatch):
    monkeypatch.setattr(placement.dc, "DATA_DIR", tmp_path / "missing")
    monkeypatch.setattr(placement.dc, "DEBUG_FILES", True)
    log = SimpleNamespace(dir=tmp_path, event=lambda *a, **kw: None)
    placement.record(log, "open", [0.7, 0.0, 0.3], [-1.0, 0.0, 0.0], "detected", True)
