"""tools/log_vs_timing.py: a node log's run cut into the reviewer's phases (offline)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import log_vs_timing as lt  # noqa: E402

LOG = """\
[INFO] [100.000] [fridge_peering_mode]: shelf view: base SHARED in 0.40 s, front held in 2.90 s
[INFO] [110.000] [fridge_peering_mode]: scan times (s): total 9.0: {SCAN}
[INFO] [115.000] [fridge_peering_mode]: shelf view: grab (the panel)
[INFO] [115.100] [fridge_peering_mode]: shelf view: grab can_1
[INFO] [115.800] [fridge_peering_mode]: move [line] grab: the move out: {MOVE}
[INFO] [124.000] [fridge_peering_mode]: grab: can_1: top 0.061
[INFO] [130.500] [fridge_peering_mode]: raised + holding
[INFO] [132.500] [fridge_peering_mode]: carry: the arm holds the can at home's tool point, level
[INFO] [141.000] [fridge_peering_mode]: shelf view: driving handed back
""".format(
    SCAN="setup 0.10, world 0.20, plan 1.00, move 1.50, settle 0.30, detect 2.20, sam3_wait 1.00, "
    "capture 0.00, depth 0.30, items 0.60",
    MOVE="400 points over 7.8 s, start [0]",
)


def test_a_run_is_cut_into_the_reviewers_phases(tmp_path):
    p = tmp_path / "node.log"
    p.write_text(LOG)
    (run,) = lt.runs(lt.read(p))
    got, at, missing = lt.robot_phases(run)
    assert missing == []
    assert got["Base SHARED + scene capture"] == pytest.approx(3.3)
    assert got["Look-at move || scene SAM 3"] == pytest.approx(2.8)
    assert got["Settle + wrist SAM 3 + items"] == pytest.approx(3.4)
    assert got["Grab press -> motion"] == pytest.approx(0.7)  # "grab can_1", not "(the panel)"
    assert got["Guided route || warm"] == pytest.approx(8.2)
    assert got["Grasp"] == pytest.approx(6.5)
    assert got["Back-out || early carry search"] == pytest.approx(2.0)
    assert got["Carry home + release"] == pytest.approx(8.5)
    (move,) = lt.robot_moves(run)
    assert move[:3] == ("grab: the move out", "line", 7.8)
