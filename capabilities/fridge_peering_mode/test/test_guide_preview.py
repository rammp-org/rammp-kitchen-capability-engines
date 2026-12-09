"""tools/guide_preview.py renders the chair guides and the labels through the real feed, offline
(in a process of its own: it stubs sensor_msgs and rammp_arm)."""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PIL")

TOOL = Path(__file__).resolve().parents[1] / "tools" / "guide_preview.py"
SCAN = Path(__file__).resolve().parent / "data" / "scan_20261209-153054.json"


def test_the_preview_renders_every_guide(tmp_path):
    if not SCAN.exists():  # the recorded scan it draws on, kept out of git (test/data)
        pytest.skip(f"the recorded scan {SCAN.name} is not in test/data (git ignores it)")
    done = subprocess.run(
        [sys.executable, str(TOOL), str(tmp_path)], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    for name in ("shelf.png", "drive.gif", "drive.png", "backoff.gif", "backoff.png"):
        assert (tmp_path / name).stat().st_size > 0, name


def test_the_progress_preview_renders_the_grab_and_times_it(tmp_path):
    if not SCAN.exists():
        pytest.skip(f"the recorded scan {SCAN.name} is not in test/data (git ignores it)")
    tool = TOOL.parent / "progress_preview.py"
    done = subprocess.run(
        [sys.executable, str(tool), str(tmp_path)], capture_output=True, text=True, timeout=180
    )
    assert done.returncode == 0, done.stderr
    for name in ("grab.gif", "drive.gif", "backoff.gif", "grab_reach.png", "drive.png"):
        assert (tmp_path / name).stat().st_size > 0, name
    assert "render: median" in (tmp_path / "draw_times.txt").read_text()
