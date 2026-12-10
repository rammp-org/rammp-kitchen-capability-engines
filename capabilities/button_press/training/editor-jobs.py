"""Run a render job, then take further batches in the same editor.

Staged on the render machine as render.py beside job.py (this directory's render.py). A batch is
asked for by writing editor-job-<lane>.json, e.g. {"output": "v1", "count": 20000, "start": 60};
{"quit": true} closes the editor, and so do 15 idle minutes.
"""

import json
import os
import runpy
import time
import traceback
from pathlib import Path

import unreal

ROOT = Path(__file__).resolve().parent
LANE = os.getenv("BTN_LANE", "0")  # several editors can render side by side, one lane each
COMMAND = ROOT / f"editor-job-{LANE}.json"
CHUNK = 50  # frames a tick: the editor frees destroyed actors between ticks, and a frame slows as they pile up
state = dict(last=time.monotonic(), jobs=0, job=None, busy=False)


def begin():
    state["jobs"] += 1
    os.environ["BTN_REV"] = str(state["jobs"])  # each batch builds its materials afresh
    state["next"] = int(os.getenv("BTN_START", "0"))
    state["end"] = state["next"] + int(os.environ["BTN_COUNT"])
    state["job"] = True


def clear():
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    for actor in actors.get_all_level_actors():
        if "ButtonSynth" in map(str, actor.tags):
            actors.destroy_actor(actor)
    state["job"] = None


def step():
    try:
        if state["job"] is True:
            state["job"] = runpy.run_path(str(ROOT / "job.py"))
        count = min(CHUNK, state["end"] - state["next"])
        state["job"]["main"](state["next"], count)
        state["next"] += count
        if state["next"] >= state["end"]:
            clear()
            (ROOT / f"render-success-{LANE}.json").write_text(
                json.dumps({"output": os.environ["BTN_OUTPUT"], "count": int(os.environ["BTN_COUNT"])})
            )
    except Exception:
        (ROOT / f"error-{LANE}.txt").write_text(traceback.format_exc())
        unreal.log_error(traceback.format_exc())
        clear()
    finally:
        state["last"] = time.monotonic()


def tick(_):
    if state["busy"]:  # importing assets pumps the editor's tick from inside step()
        return
    if state["job"]:
        state["busy"] = True
        step()
        state["busy"] = False
        return
    if time.monotonic() - state["last"] > 900:
        unreal.SystemLibrary.quit_editor()
        return
    if COMMAND.exists():
        options = json.loads(COMMAND.read_text())
        COMMAND.unlink()
        if options.pop("quit", False):
            unreal.SystemLibrary.quit_editor()
            return
        os.environ.update({f"BTN_{key.upper()}": str(value) for key, value in options.items()})
        for stale in (f"error-{LANE}.txt", f"render-success-{LANE}.json"):
            if (ROOT / stale).exists():
                (ROOT / stale).rename(ROOT / f"{stale}-{int(time.time())}")
        begin()


unreal.EditorPythonScripting.set_keep_python_script_alive(True)
begin()
callback_handle = unreal.register_slate_post_tick_callback(tick)
