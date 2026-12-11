"""Where the chair (the arm's base) stands relative to the microwave, logged on every open and close, so a later step
can guide the user back to a placement that worked.

The microwave's frame: origin at the closed door's handle (the open's detection; the close reads it back from the door
file), x out of the door (its outward normal, level: toward the chair), z up, y = z x x -- to the right of someone
facing the microwave. The chair's pose in it: `out_m` (how far out from the door face at the handle), `right_m`,
`up_m` (the arm base's height relative to the handle) and `yaw_deg` (the arm base's x axis turned from pointing
straight at the door; positive: turned to the right of someone facing the microwave).

Each record goes into the run log (event "placement") and, with debug files on (common.DEBUG_FILES), is appended to
DATA_DIR/placements.jsonl with the outcome. Nothing reads the file back."""

import json
import time

import numpy as np
from door_common import common as dc
from door_common.common import say

PLACEMENTS_FILE = "placements.jsonl"  # in dc.DATA_DIR


def chair_in_microwave(handle, normal):
    """The arm base's pose in the microwave's frame from the closed door's handle position and outward normal, both in
    the arm base's frame: {out_m, right_m, up_m, yaw_deg}."""
    handle = np.asarray(handle, dtype=float)
    x = np.r_[np.asarray(normal, dtype=float)[:2], 0.0]
    x /= np.linalg.norm(x)
    if float(x[:2] @ -handle[:2]) < 0:  # outward: toward the arm base
        x = -x
    z = np.array([0.0, 0.0, 1.0])
    rot = np.column_stack([x, np.cross(z, x), z])  # the microwave's axes in the arm base's frame
    base = -rot.T @ handle
    heading = rot.T @ np.array([1.0, 0.0, 0.0])  # the arm base's x axis in the microwave's frame
    return {
        "out_m": round(float(base[0]), 4),
        "right_m": round(float(base[1]), 4),
        "up_m": round(float(base[2]), 4),
        "yaw_deg": round(float(np.degrees(np.arctan2(heading[1], -heading[0]))), 2),
    }


def record(log, task, handle, normal, source, ok, error=None, **extra):
    """Log where the chair stood for this `task` run ("open" / "close"): the run log `log`'s "placement" event, a line
    of the console, and (common.DEBUG_FILES) a line of DATA_DIR/placements.jsonl with whether the run succeeded
    (`ok`, `error`). `source`: where the handle and normal came from. Never raises: a failed write is said."""
    try:
        chair = chair_in_microwave(handle, normal)
        entry = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "task": task,
            "run": log.dir.name,
            "ok": bool(ok),
            "error": None if error is None else str(error),
            "source": source,
            "chair_in_microwave": chair,
            "handle_in_base": [round(float(v), 4) for v in handle],
            "normal_in_base": [round(float(v), 4) for v in normal],
            **extra,
        }
        log.event("placement", **entry)
        side = "right" if chair["right_m"] >= 0 else "left"
        say(
            f"placement ({task}): the arm base {chair['out_m'] * 100:.0f} cm out from the door at the handle, "
            f"{abs(chair['right_m']) * 100:.0f} cm to its {side} (facing it), turned {chair['yaw_deg']:+.1f} deg "
            f"from square -- {PLACEMENTS_FILE}"
        )
        if not dc.DEBUG_FILES:
            return
        with open(dc.DATA_DIR / PLACEMENTS_FILE, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:  # noqa: BLE001 -- the log must not stop the task
        say(f"  (placement not logged: {e!r})")
