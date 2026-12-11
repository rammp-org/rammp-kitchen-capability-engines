"""Which door file the close plans from (close_door.door_for_close): the open's while it holds an open door, else the
kept one (close_default_door). No ROS or hardware: the function is loaded through `ast`.

    uv run --no-project --with pytest python3 -m pytest -q capabilities/microwave/test/test_close_door_file.py
"""

import ast
import json
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "microwave" / "close_door.py"


class Refused(Exception):
    pass


def load():
    tree = ast.parse(SOURCE.read_text())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "door_for_close"]
    keep += [n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "OPEN_FROM_DEG"]
    scope = {"json": json, "Path": Path, "Refused": Refused}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(SOURCE), "exec"), scope)
    return scope["door_for_close"]


door_for_close = load()


def write(path, **door):
    path.write_text(json.dumps(door))
    return path


def test_the_opens_file_is_used_while_it_holds_an_open_door(tmp_path):
    live = write(tmp_path / "door.json", door_open_deg=88.0, who="live")
    kept = write(tmp_path / "kept.json", door_open_deg=90.0, who="kept")
    door, source = door_for_close(live, str(kept))
    assert door["who"] == "live" and source == str(live)


@pytest.mark.parametrize("live", [None, {"door_open_deg": 0.0}, {"door_open_deg": 12.0}, {"hinge": [0, 0]}, "not json"])
def test_the_kept_file_is_used_when_the_opens_has_no_open_door(tmp_path, live):
    path = tmp_path / "door.json"
    if isinstance(live, dict):
        write(path, **live)
    elif live is not None:
        path.write_text(live)
    kept = write(tmp_path / "kept.json", door_open_deg=90.0, who="kept")
    door, source = door_for_close(path, str(kept))
    assert door["who"] == "kept" and source == str(kept)


def test_a_goals_door_deg_keeps_the_opens_file(tmp_path):
    live = write(tmp_path / "door.json", door_open_deg=0.0, who="live")
    kept = write(tmp_path / "kept.json", door_open_deg=90.0, who="kept")
    assert door_for_close(live, str(kept), door_deg=80.0)[0]["who"] == "live"


@pytest.mark.parametrize(
    "live, kept, words",
    [
        (None, "", "need "),  # no kept file set: as before
        (None, "missing.json", "need "),
        ({"hinge": [0, 0]}, "", "no door_open_deg"),
        ({"door_open_deg": 0.0}, "", "open only 0 deg"),
        ({"door_open_deg": 0.0}, {"door_open_deg": 5.0}, "open only 0 deg"),  # a kept file with no open door
    ],
)
def test_no_open_door_in_either_refuses_as_before(tmp_path, live, kept, words):
    path = tmp_path / "door.json"
    if live is not None:
        write(path, **live)
    if isinstance(kept, dict):
        kept = str(write(tmp_path / "kept.json", **kept))
    elif kept:
        kept = str(tmp_path / kept)
    with pytest.raises(Refused, match=words):
        door_for_close(path, kept)
