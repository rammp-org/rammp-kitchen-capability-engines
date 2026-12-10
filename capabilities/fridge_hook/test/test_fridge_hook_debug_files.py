"""logged_run with the debug files off and on, and its cleanup when the run log's close fails."""

import numpy as np
import pytest

from fridge_hook import motion
from fridge_hook._door import common as dc


class _Arm:
    def get_state(self):
        return {"position": np.zeros(7), "ee_pos": np.zeros(7), "gripper_pos": 0.0}


class _Cancelled(Exception):
    pass


@pytest.fixture
def runs(monkeypatch, tmp_path):
    monkeypatch.setattr(dc, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(dc, "grab_frames", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("no camera")))
    monkeypatch.setattr(motion, "BAG", None)
    return tmp_path / "runs"


def test_debug_files_off_leaves_nothing_on_disk(monkeypatch, runs):
    monkeypatch.setattr(dc, "DEBUG_FILES", False)
    seen = []

    def task():
        seen.append(motion._CONSOLE)  # noqa: SLF001
        return True

    assert motion.logged_run("open", _Arm(), {}, 1.0, task) is True
    assert seen == [None]
    assert not runs.exists()


def test_debug_files_on_keeps_the_run_log(monkeypatch, runs):
    monkeypatch.setattr(dc, "DEBUG_FILES", True)
    assert motion.logged_run("open", _Arm(), {}, 1.0, lambda: True) is True
    (run,) = runs.iterdir()
    assert {"run.json", "console.log"} <= {p.name for p in run.iterdir()}
    assert motion._CONSOLE is None  # noqa: SLF001


def test_a_failed_close_keeps_the_runs_outcome_and_still_stops_the_bag(monkeypatch, runs):
    monkeypatch.setattr(dc, "DEBUG_FILES", True)
    stopped = []
    monkeypatch.setattr(motion, "BAG", lambda run_dir: "rec")
    monkeypatch.setattr(motion, "_start_bag", lambda run_dir: "rec")
    monkeypatch.setattr(motion, "_stop_bag", stopped.append)

    def full_disk(self, ok):
        raise OSError("No space left on device")

    monkeypatch.setattr(dc.RunLog, "close", full_disk)

    def task():
        raise _Cancelled

    with pytest.raises(_Cancelled):
        motion.logged_run("open", _Arm(), {}, 1.0, task)
    assert stopped == ["rec"]
    assert motion._CONSOLE is None  # noqa: SLF001
    assert motion.logged_run("open", _Arm(), {}, 1.0, lambda: True) is True  # the close's error is said, not raised


def test_a_rosbag_without_debug_files_gets_a_folder_of_its_own(monkeypatch, runs):
    monkeypatch.setattr(dc, "DEBUG_FILES", False)
    started = []
    monkeypatch.setattr(motion, "BAG", lambda run_dir: "rec")
    monkeypatch.setattr(motion, "_start_bag", lambda run_dir: started.append(run_dir) or "rec")
    monkeypatch.setattr(motion, "_stop_bag", lambda rec: None)
    assert motion.logged_run("close", _Arm(), {}, 1.0, lambda: True) is True
    (run,) = started
    assert run.is_dir() and run.name.endswith("_close") and not any(run.iterdir())
