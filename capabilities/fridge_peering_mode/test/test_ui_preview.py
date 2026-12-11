"""tools/ui_preview.py renders the scan, pan and countdown sequences to PNG frames and an MP4, and
one frame stays well inside the 24 Hz budget."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "ui_preview", Path(__file__).parents[1] / "tools" / "ui_preview.py"
)
up = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(up)


def test_the_preview_renders_every_sequence(tmp_path):
    assert up.main(["ui_preview", str(tmp_path), "320", "180"]) == 0
    for name in ("scan", "pan", "countdown"):
        assert len(list((tmp_path / name).glob("*.png"))) >= 24
        assert (tmp_path / f"{name}.mp4").stat().st_size > 0
    assert "1280x720" in (tmp_path / "timing.txt").read_text()


def test_a_frame_is_cheap_at_720p():
    t = up.timing(1280, 720, n=20)
    assert t["scan"] < 10.0 and t["navigate"] < 20.0  # ms; the budget at 24 Hz is 41.7
