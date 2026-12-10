"""Box opening's line-up with the table (box_opening.table_guide over shared/table_line_up): Open only once lined
up, the container at the sweet spot the node is given."""

import pytest

pytest.importorskip("table_line_up")
pytest.importorskip("ramms_ui_tools")

from table_line_up import run as line_up_run  # noqa: E402

from box_opening import table_guide  # noqa: E402


def test_the_open_task_offers_open_only_once_lined_up_with_the_container_at_the_sweet_spot():
    task = table_guide.open_task((0.65, -0.02))
    assert (task.button, task.anyway) == ("Open", "")
    assert task.sweet == (0.65, -0.02) and task.item_classes == ("food container",)
    assert task.heading_deg == 0.0


def test_the_line_up_runs_the_shared_guide_with_the_open_task_and_says_a_time_out(monkeypatch):
    seen = {}

    def run(engine, ctx, ui, task, topics, log, **kw):
        seen.update(task=task, topics=topics, **kw)
        raise TimeoutError("no one lined up within 300 s")

    monkeypatch.setattr(line_up_run, "run", run)
    with pytest.raises(TimeoutError, match="no one lined up"):
        table_guide.line_up(None, None, None, ("c", "d", "i"), print, (0.65, 0.0), (0.06, 0.08, 8.0), 300.0)
    assert seen["task"].button == "Open" and seen["topics"] == ("c", "d", "i")
    assert seen["timeout_s"] == 300.0 and seen["tolerance"].along == 0.06
