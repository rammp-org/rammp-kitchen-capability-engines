"""What place_container puts on the user's UI panel (place_container.ui): pure, no ROS."""

import pytest

from place_container import ui


def test_a_phase_shows_in_words_with_a_progress_bar():
    panel = ui.progress_panel("place", "lower")
    assert panel["title"] == "Placing the container"
    assert panel["message"] == "Lowering it onto the table"
    assert panel["progress"] == {"phase": "lower", "pct": 45.0, "pausable": False}
    assert "buttons" not in panel  # nothing to press while the arm moves


def test_the_phases_go_forward():
    pct = [ui.PHASES[p][1] for p in ("plan", "carry", "lower", "open", "retreat")]
    assert pct == sorted(pct) and all(0 < p < 100 for p in pct)
    assert all(p in ui.PHASES for p in ui.MOCK_PHASES)


def test_an_unknown_phase_shows_its_message_without_a_bar():
    panel = ui.progress_panel("place", "something_new", "doing something new")
    assert panel["message"] == "doing something new" and "progress" not in panel


def test_a_failure_shows_the_whole_reason_and_an_ok_button():
    why = "the spot is 0.83 m from the base axis -- move the spot"
    panel = ui.error_panel("place", why)
    assert panel["title"] == "Couldn't place the container"
    assert panel["message"] == why
    assert panel["buttons"] == [{"button_id": ui.OK, "label": "OK"}]
    assert ui.error_panel("reset", why)["title"] == "Couldn't go back to the start"


def test_only_the_ok_button_counts_as_ok():
    assert ui.is_ok({"type": "button", "button_id": ui.OK})
    assert not ui.is_ok({"type": "button", "button_id": "stop"})
    assert not ui.is_ok({"type": "object_tapped", "instance_id": ui.OK})
    assert not ui.is_ok(None)


def test_the_panels_are_json_the_bridge_takes():
    import json

    for panel in (ui.progress_panel("place", "carry"), ui.error_panel("mark", "x"), ui.done_panel("place", "Done")):
        assert set(panel) <= {"title", "message", "progress", "buttons"}  # docs/UI_JSON_SCHEMA.md
        json.dumps(panel)


def test_mock_walks_the_real_phases():
    assert ui.progress_panel("place_here", "return")["message"].startswith("Moving the arm away")
    assert ui.MOCK_PHASES[-1] == "return" and ui.title("place_here") == ui.title("place")


def test_the_picker_says_what_to_do_and_why_it_asks_again():
    assert ui.pick_message(12).startswith(ui.PICK) and "12" in ui.pick_message(12)
    assert ui.pick_message(3, ui.TAP_FIRST).startswith(ui.TAP_FIRST)
    text = ui.no_spot_message("the table looks 10 degrees tilted", marked=True)
    assert "10 degrees tilted" in text and "Use marked spot" in text and "ask the operator" in text
    assert "marked" not in ui.no_spot_message("x", marked=False)
    assert {b["label"] for b in (ui.PLACE, ui.MARKED, ui.LOOK)} == {"Place here", "Use marked spot", "Look again"}


def test_a_stop_says_where_the_container_was_left():
    for phase in (None, "plan", "carry", "lower"):
        assert "still closed on the container" in ui.stopped_note(phase)
    assert "may still be holding" in ui.stopped_note("open")
    for phase in ("retreat", "return", "reset"):
        assert "on the table" in ui.stopped_note(phase)


@pytest.fixture(autouse=True)
def _no_ui_wrap(monkeypatch):
    """Messages are compared whole here; capability_uis own tests cover the UIs line wrapping."""
    from capability_ui import panels as ui_panels

    monkeypatch.setattr(ui_panels, "WRAP_CHARS", 10**6)


def test_the_drinks_panels_say_drink():
    panel = {"title": ui.title("place_here"), "message": ui.MAP_TAPPED, "buttons": [ui.PLACE]}
    said = ui.about("drink", panel)
    assert said["title"] == "Placing the drink" and said["message"].startswith("The drink will go in the yellow circle")
    assert said["buttons"] == panel["buttons"] and ui.about("container", panel) == panel
    failed = ui.failure_message(
        "place_here", "STOPPED: the hand came down to tool z=0.194 (the table's height is 0.193) without feeling it"
    )
    assert ui.about("drink", {"message": failed})["message"].startswith(
        "The arm has stopped and is still holding the drink."
    )
