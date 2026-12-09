"""The button's top as the arm's own presses found it, learned per container (owner 2026-12-07: "the robot learns,
from its own presses, how high the button's top stands above the table"; nothing measured by hand).

Each compliant press whose pads met the button inside its contact band (depth_press.compliant_hold: met, not
refused) keeps where that was, as the cameras measure a top (reach_lid_off.met_top_z: the point the heights go by
less the fingers past it and their leaning corner), over the table the press went by, in
<state_dir>/learned/<container>.json: the newest LEARNED_KEEP of each camera's table. Where LEARNED_MIN or more of
the camera's table this press goes by are kept, the press's slow part starts LEARNED_MARGIN_M of the real pads over
the highest of them on today's table (depth_press.compliant_stroke's learned_top_z) instead of TOUCH_SLOW_M over the
press's top (reach_press THE PRESS'S TOP). Nothing else is learned: the contact band's refusal, the 12 N stop, the
15 N ceiling and the depth backstop go by the press's top as before. A file that cannot be read or written is no
file: the press goes by its top, and the run goes on.

Each camera's table is its own pool: on RAMMP 1.5 the wrist camera reads the table 13-16 mm under the scene
camera's (press_demo.say_tables, 2026-12-03's runs), so the same button stands that much higher over the wrist's;
a top learned over the scene camera's table, put on the wrist's, would start the slow part that much too low.
"""

import json
import math
import os
import tempfile
import time
from pathlib import Path

from box_opening import LOGGER as log
from box_opening.constants import state_dir

# The newest this many presses of each camera's table are kept (owner 2026-12-07: "the newest ~10"): the button and
# the cameras' mounts as they are now, not as they were a week of re-aims ago
LEARNED_KEEP = 10
# ... and this many are what a learned top needs before the press goes by it: fewer, the press's top as before
LEARNED_MIN = 3
# The real pads stand this much over the learned top where the slow part starts (owner 2026-12-07 via the lead:
# ~15 mm). It is P3's own margin (2026-12-04: TOUCH_SLOW_M 35 mm of the point the heights go by over the press's
# top, the pads FINGERS_PAST_MODEL_M 20 mm past it): at full speed the approach flies ~40 mm/s and a button met in
# it is ~5 N past the 12 N read by the time the stroke stops (build-1204b-press's report), so the stroke must have
# slowed before the pads reach it. The highest top kept, not the median: the presses since 2026-12-03 met the
# button 104-114 mm over the scene camera's table and 120-129 mm over the wrist's (run records), a spread of 10 mm
# in each, and a button higher than expected is the one that is met fast
LEARNED_MARGIN_M = 0.015
# A learned top this much or more under the container's own (its model's button over the table) is no measure of
# this box (another box under the container's name, the tables of the presses learned from misread): the press goes
# by its top as before. The presses since 2026-12-03 stood 7-17 mm under the model's over the scene camera's table
LEARNED_UNDER_MODEL_MAX_M = 0.025
# a top over the table outside this is no button's (m): not kept, not read
LEARNED_SANE_M = (0.0, 0.5)
# BOX_OPENING_LEARN=0: nothing is read or kept (the tests' conftest: no test's presses teach another's)
LEARN_ENV = "BOX_OPENING_LEARN"


def enabled(env=None):
    """Whether presses are learned from and gone by: on unless BOX_OPENING_LEARN=0."""
    env = os.environ if env is None else env
    return env.get(LEARN_ENV, "1").strip() != "0"


def container_of(ctx):
    """The container's name (its config file's stem: ankou_pink), or None."""
    path = getattr(ctx, "config_path", None)
    return (Path(str(path)).stem or None) if path else None


def _file(container):
    return state_dir() / "learned" / ("%s.json" % container)


def _sane(s):
    try:
        h = float(s["top_over_table_m"])
    except (KeyError, TypeError, ValueError):
        return False
    return math.isfinite(h) and LEARNED_SANE_M[0] < h < LEARNED_SANE_M[1] and isinstance(s.get("table_by"), str)


def read(container):
    """Every press kept for `container` ([{top_over_table_m, table_by, ...}], oldest first); [] where none is, or
    the file cannot be read or says nothing a press could: no file then."""
    if not container or not enabled():
        return []
    try:
        got = json.loads(_file(container).read_text())
        return [s for s in got["presses"] if isinstance(s, dict) and _sane(s)]
    except Exception:  # noqa: BLE001 - a file that cannot be read is no file: the press goes by its top
        return []


def learn(container, top_over_table_m, table_by, **said):
    """Keep one press of `container`: its button's top `top_over_table_m` over the table of `table_by` (the camera's
    whose table the press went by), `said` beside it for the record; the newest LEARNED_KEEP of each table's, written
    whole (a temporary file renamed over the old). Returns whether it was kept; never raises."""
    if not container or not enabled():
        return False
    s = dict(top_over_table_m=round(float(top_over_table_m), 4), table_by=str(table_by), t=round(time.time(), 1))
    s.update(said)
    if not _sane(s):
        return False
    try:
        kept = read(container) + [s]
        same = [k for k in kept if k["table_by"] == s["table_by"]]
        kept = [k for k in kept if k["table_by"] != s["table_by"]] + same[-LEARNED_KEEP:]
        f = _file(container)
        f.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f.name + ".", dir=str(f.parent))
        try:
            with os.fdopen(fd, "w") as out:
                json.dump({"container": container, "presses": kept}, out)
            os.replace(tmp, f)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return True
    except Exception as e:  # noqa: BLE001 - a press not kept stops nothing
        log.info("[press_demo] (the press's button top was not kept for %s: %s)" % (container, e))
        return False


def expected(container, table_z, table_by, model_top_z, floor_z=None):
    """What the presses kept for `container` over the table of `table_by` say of the button's top on today's table at
    `table_z`: a dict with `n` (how many are kept), `table_z`, `table_by`, `high_m` (the highest top over the table,
    None with none) and `top_z`: today's table + `high_m`, no lower than `floor_z` (the cameras' highest top: where
    they put the lid higher, the press goes by theirs), or None where fewer than LEARNED_MIN are kept or the top
    stands LEARNED_UNDER_MODEL_MAX_M or more under `model_top_z` (the container's own; `why` says so)."""
    tops = [float(s["top_over_table_m"]) for s in read(container) if s["table_by"] == table_by] if container else []
    tops = tops[-LEARNED_KEEP:]
    out = dict(n=len(tops), table_z=float(table_z), table_by=table_by, high_m=max(tops) if tops else None)
    out.update(top_z=None, why=None)
    if len(tops) < LEARNED_MIN:
        return out
    z = float(table_z) + out["high_m"]
    if model_top_z is not None and float(model_top_z) - z >= LEARNED_UNDER_MODEL_MAX_M:
        out["why"] = "%.0f mm under the container's own top %.3f: no measure of this box" % (
            1000 * (float(model_top_z) - z),
            float(model_top_z),
        )
        return out
    out["top_z"] = max(z, float(floor_z)) if floor_z is not None else z
    return out


def table_words(table_by):
    """The camera whose table it is, in the run's words."""
    return {"wrist": "the wrist camera's table", "scene": "the scene camera's table"}.get(table_by, "the run's table")
