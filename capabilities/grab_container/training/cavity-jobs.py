"""Run a render job, then accept reviewed batches in the same local editor."""

import json
import os
import runpy
import time
import traceback
from pathlib import Path

import unreal

ROOT = Path(__file__).resolve().parent
COMMAND = ROOT / "editor-job.json"
last_job = time.monotonic()


def render():
    global last_job
    try:
        runpy.run_path(str(ROOT / "cavity-job.py"))["main"]()
        (ROOT / "render-success.json").write_text(
            json.dumps({"output": os.environ["BRIM_OUTPUT"], "count": int(os.environ["BRIM_COUNT"])})
        )
    except Exception:
        (ROOT / "error.txt").write_text(traceback.format_exc())
        unreal.log_error(traceback.format_exc())
        actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        for actor in actors.get_all_level_actors():
            if "BrimSynth" in map(str, actor.tags):
                actors.destroy_actor(actor)
    finally:
        last_job = time.monotonic()


def tick(_):
    if time.monotonic() - last_job > 900:
        unreal.SystemLibrary.quit_editor()
        return
    if COMMAND.exists():
        options = json.loads(COMMAND.read_text())
        COMMAND.unlink()
        if options.pop("quit", False):
            unreal.SystemLibrary.quit_editor()
            return
        os.environ.update({f"BRIM_{key.upper()}": str(value) for key, value in options.items()})
        error = ROOT / "error.txt"
        if error.exists():
            error.rename(ROOT / f"error-{int(time.time())}.txt")
        render()


unreal.EditorPythonScripting.set_keep_python_script_alive(True)
# Await a cavity job.
callback_handle = unreal.register_slate_post_tick_callback(tick)
