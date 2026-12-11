"""What place_container shows on the user's UI panel (ctx.update_user_panel; the shapes are in
docs/UI_JSON_SCHEMA.md). Pure: no ROS, so it is tested on its own.

Every phase the action reports with ctx.progress() is also put on the panel, in words, with a
progress bar; every failure is put on it with an OK button before the action ends with the error
(the panel closes when the action ends, so an error not shown before then is never seen).

place_here (the UI's tap on a table) runs on capability_ui.RunUI instead: the spot picker, then the
place under a progress panel with Stop, then Stopped / failed / Done notices. Its words are here too.
"""

import re

from capability_ui import clean, failure_text, sentence, wrap  # wrap: lines Unreal can show (one rich-text run a line)
from capability_ui import explain as plain_explain

OK = "ok"  # the error panel's button
PLACE_HERE = "Place Container on Table"  # the one-tap action's label on the UI's action list

# place_here's spot picker: its buttons (RunUI adds Stop)
PLACE = {"button_id": "place", "label": "Place here"}
MARKED = {"button_id": "marked", "label": "Use marked spot"}
LOOK = {"button_id": "look", "label": "Look again"}
PICK = "Tap where to put the container, then press Place here."
TAP_FIRST = "You haven't picked a spot yet. "
MOVING = "Getting ready to place the container. The arm will move soon. Press Stop to stop it."
PLACED = "Done. The container is down and the arm is home."
NOT_HOME = "The container is down. The arm couldn't get home, so it stopped at its starting position."


def placed_message(not_back=None, not_home=None):
    """place_here's Done notice; `not_back`: why the arm didn't go back to its start after the place (it stayed by
    the container, the hand open); `not_home`: why it didn't go home from there."""
    if not not_back:
        return NOT_HOME if not_home else PLACED
    return (
        f"The container is down, but the arm is still next to it. {reason(not_back)[0]} "
        "Ask the operator to move the arm before the next step."
    )


REFUSED_OFF = (
    "Placing is switched off on this robot (allow_execute is false). Start place_container with "
    "allow_execute:=true, with someone at the e-stop."
)
# the same refusal on the panel, for the person in the chair (REFUSED_OFF stays the action's error, for the log)
REFUSED_OFF_UI = "Placing is turned off on this robot. Ask the operator to turn it on."

TITLES = {
    "place_here": "Placing the container",
    "place": "Placing the container",
    "mark": "Marking the spot",
    "retreat": "Backing the hand away",
    "reset": "Going back to the start",
}
FAILED_TITLES = {
    "place_here": "Couldn't place the container",
    "place": "Couldn't place the container",
    "mark": "Couldn't mark the spot",
    "retreat": "Couldn't back the hand away",
    "reset": "Couldn't go back to the start",
}
# A phase (what execute() reports with ctx.progress) -> what the user reads, and how far along the
# action is then (%). The carry's own legs (adjust, lift, transit, ...) are reported under their
# names when they run as separate moves.
# place_here's picture picker, while it looks at the table
LOOKING = "Looking for a free spot on the table."
LOOKING_HARDER = "Still looking. This can take a few more seconds."
PHASES = {
    "plan": ("Checking the plan", 5),
    "to_start": ("Moving the arm into position first", 8),
    "carry": ("Carrying the container over to the spot", 15),
    "adjust": ("Straightening the container", 10),
    "lift": ("Lifting the container", 12),
    "transit": ("Carrying the container over to the spot", 20),
    "transit-reconfigure": ("Carrying the container over to the spot", 20),
    "lower": ("Lowering it onto the table", 45),
    "open": ("Letting go", 70),
    "retreat": ("Moving the arm away", 85),
    "return": ("Moving the arm away and back to where it started", 85),
    "reset": ("Moving the arm back to where it started", 50),
    "home": ("Going home", 95),
}
# mock place: the phases it walks through, and how long it shows each (s)
MOCK_PHASES = ("carry", "lower", "open", "return")
MOCK_PHASE_S = 1.0


def about(item, panel):
    """`panel` (InteractionPanel's dict) about `item`, where its words say "container"."""

    def words(text):
        return re.sub(r"\bcontainer\b", item, text) if isinstance(text, str) else text

    return {key: words(value) for key, value in panel.items()}


def title(action_id):
    return TITLES.get(action_id, action_id)


def progress_panel(action_id, phase, message=""):
    """The panel while `action_id` is in `phase`: its title, the phase in words, a progress bar.
    A phase not in PHASES shows `message` (or its own name) and no bar."""
    text, pct = PHASES.get(phase, (message or phase, None))
    panel = {"title": title(action_id), "message": wrap(text)}
    if pct is not None:
        # no pause control: a pause in the middle of the lowering or the retreat is not offered
        panel["progress"] = {"phase": phase, "pct": float(pct), "pausable": False}
    return panel


def done_panel(action_id, message):
    return {
        "title": title(action_id),
        "message": wrap(message),
        "progress": {"phase": "done", "pct": 100.0, "pausable": False},
    }


def error_panel(action_id, message):
    """The panel for a failed action: what went wrong (the refusal's own words: what happened,
    where, what to do next) and an OK button."""
    return {
        "title": FAILED_TITLES.get(action_id, f"{title(action_id)}: failed"),
        "message": wrap(message),
        "buttons": [{"button_id": OK, "label": "OK"}],
    }


VIEW = (
    "Green shows where the container fits. The yellow circle is where it will go. Tap another green spot to move it, "
    "then press Place here."
)
# a tap on the picture (node._pick_spot_view): it took, or why not
VIEW_TAPPED = "The container will go in the yellow circle. Press Place here, or tap another green spot."


LOOKING_MAP = "Looking at the table."
MAP_PICK = (
    "Tap a clear spot in the bright part of the table, then press Place here. The robot doesn't check for things "
    "already there."
)
MAP_TAPPED = "The container will go in the yellow circle. Press Place here, or tap another bright spot."
MAP_CHECK = "Checking that the table hasn't moved."
MAP_GONE = "The table or the wheelchair moved. "


def map_tap_refused(why):
    """The map picker's text after a tap it can't use: `why` (place_map.tapped), then what to do."""
    return f"{why[:1].upper()}{why[1:]}. Tap inside the bright part of the table."


def view_message(note=""):
    """The picture picker's text (node._pick_spot_view): `note` (why it is asking again) first."""
    return f"{note}{VIEW}"


def tap_refused_message(why):
    """The picture picker's text after a tap it can't use: `why` (table_view.tapped), then what to do."""
    return f"{why[:1].upper()}{why[1:]}. Tap inside the green."


def pick_message(n_spots, note=""):
    """The picker's text: `note` (why it is asking again) first."""
    return f"{note}{PICK} ({n_spots} free spots shown.)"


# Why the picker has no spot to offer (spots.Search.problem, node._find_spots): what happened (words, or a
# function of the match; None = the problem's own words), what to do. The first match wins.
LOOK_AGAIN = "then press Look again"
# The scene camera can't be trusted (not calibrated yet, or its mount moved): the arm's own mark still can. The
# engine runs one action at a time and the picker reads the marked spot once, so the mark comes after a Stop.
MARK_INSTEAD = " Or press Stop and ask the operator to mark a spot."
_CALIBRATION = r"calibration|tilted|no tf "
_PROBLEMS = (
    (
        # SceneCamera.grab: images arrive but there is no transform from the camera to the arm (most often the
        # camera's calibration isn't loaded yet; it can also come up late, hence Look again)
        r"camera isn't ready \(no tf ",
        "The wheelchair camera's calibration isn't loaded.",
        f"Ask the operator to load it, {LOOK_AGAIN}.",
    ),
    (
        r"depth must be aligned to colour",
        "The wheelchair camera isn't set up right.",
        f"Ask the operator to check it, {LOOK_AGAIN}.",
    ),
    (
        r"camera isn't ready",
        "The wheelchair camera isn't sending images.",
        f"Ask the operator to check the camera, {LOOK_AGAIN}.",
    ),
    (
        r"depth image is empty",
        "The wheelchair camera isn't sending images.",
        f"Ask the operator to check the camera, {LOOK_AGAIN}.",
    ),
    (
        # SceneCamera.grab: the segmenter (or SAM3) runs but hasn't found the table (out of view, or covered by the arm)
        r"didn't see the table",
        "The robot can't make out the table in the wheelchair camera's view.",
        f"Make sure the table is in front of the arm and nothing blocks the camera's view of it, {LOOK_AGAIN}.",
    ),
    (
        r"sees no table in reach",
        "The wheelchair camera doesn't see a table within the arm's reach.",
        f"Make sure the table is in front of the arm and in the camera's view, {LOOK_AGAIN}.",
    ),
    (
        r"no flat table surface",
        "The wheelchair camera can't find a flat table surface.",
        f"Make sure the table is in front of the arm and in the camera's view, {LOOK_AGAIN}.",
    ),
    (
        r"too little of the table",
        "The wheelchair camera sees too little of the table.",
        f"Move anything blocking the camera's view of the table, {LOOK_AGAIN}.",
    ),
    (
        r"table looks (\d+) degrees tilted",
        lambda m: f"The table looks {m[1]} degrees tilted, so the camera's calibration is off.",
        "The camera's mount on the wheelchair may have moved: ask the operator to check it.",
    ),
    (  # the map picker's own (place_map.look), and its live picture's (node._pick_spot_map)
        r"sees no table at the counter's height",
        "The camera can't find the table.",
        f"Park at the table and keep the camera's view clear, {LOOK_AGAIN}.",
    ),
    (
        r"the live picture stopped",
        "The camera picture stopped.",
        "Press Stop, then start again.",
    ),
    (
        r"no part of the table where the arm",
        "The arm can't reach the part of the table the camera sees.",
        "Move the wheelchair until part of the table lights up.",
    ),
    (
        r"sees the table (\d+) cm (higher|lower) than the counter",
        lambda m: f"The table looks {m[1]} cm {m[2]} than the one the arm is set up for.",
        "Ask the operator for help.",
    ),
    (
        r"can't be told by its colour",
        "The camera can't tell where the table's edges are.",
        f"Clear some space on the table, {LOOK_AGAIN}.",
    ),
    (
        r"sees the table (\d+) cm (higher|lower) than the arm measured",
        lambda m: f"The table looks {m[1]} cm {m[2]} than it was before, so the camera's calibration is off.",
        "The camera's mount on the wheelchair may have moved: ask the operator to check it.",
    ),
    (
        _CALIBRATION,
        None,  # the problem's own words: how far off, and that it is the camera's mount
        "The camera's mount on the wheelchair may have moved: ask the operator to check it.",
    ),
    (
        r"none of the table the camera sees is within the arm's reach",
        "The table the wheelchair camera sees is out of the arm's reach.",
        # in_reach == 0: the table may be too near the arm as well as too far
        f"Move the wheelchair so the table is within the arm's reach, {LOOK_AGAIN}.",
    ),
    (
        r"no free spot big enough",
        "There is no free space on the table big enough for the container within the arm's reach.",
        f"Clear a space on the table, {LOOK_AGAIN}.",
    ),
)


def no_spot_message(problem, marked, note=""):
    """No spot to offer: why, and what the user can do. When the scene camera can't be trusted and there is no
    marked spot, it says how to get one (the marked spot needs no camera)."""
    text, todo = clean(problem), "Press Look again to try again."
    if not str(problem or "").strip():  # every spot in reach taken, or too near the edge
        text = "There is no free space on the table within the arm's reach."
        todo = f"Clear a space on the table, {LOOK_AGAIN}."
    for pattern, said, then in _PROBLEMS:
        m = re.search(pattern, str(problem))
        if m:
            text, todo = (said(m) if callable(said) else said or text), then
            break
    if marked:
        other = " Or press Use marked spot to place at the spot marked earlier."
    else:
        other = MARK_INSTEAD if re.search(_CALIBRATION, str(problem)) else ""
    return f"{note}Can't pick a spot yet. {text} {todo}{other}"


def no_map_spot_message(problem, marked):
    """no_spot_message for the map picker, whose picture refreshes by itself: there is no Look again to press."""
    text = no_spot_message(problem, marked)
    return text.replace(f", {LOOK_AGAIN}.", ".").replace(" Press Look again to try again.", "")


def table_note(why):
    """The picker's note when the table's height can't be measured at the tapped spot (node._table_z's why)."""
    m = re.search(r"(\d+) cm off the table's plane", str(why))
    if m:
        return (
            f"The table at that spot is {m[1]} cm higher or lower than the rest of the table (something may be "
            "there). Tap another spot. "
        )
    return "The table's height couldn't be measured at that spot. Tap another spot. "


# --- failures in plain words -------------------------------------------------------------------------------------
# A refusal or a stop (plan.Refused / EngineError messages, written for the log) -> what happened, what to do.
# The first match wins. Each entry: (pattern, function of the match -> (what happened, what to do or None)).
TAP_OTHER = "Tap a different spot."
KEEP_UPRIGHT = "Move the arm a little, keeping the container upright, then try again."
HOLD_IT = "Have someone hold the container before you open the gripper."
_FAILURES = (
    (
        r"can't get level from here: it would tilt ([\d.]+) deg",
        lambda m: (
            f"From where the arm is now, the container would tip {m[1]} degrees on the way.",
            KEEP_UPRIGHT,
        ),
    ),
    (
        r"can't get level from here|too steeply up or down to tell",
        lambda m: ("The arm can't safely level the container from where it is now.", KEEP_UPRIGHT),
    ),
    (
        r"isn't holding a drink",
        lambda m: (
            "The gripper is open, so there is nothing to place.",
            "Put the container in the gripper, then try again.",
        ),
    ),
    (
        r"\bmap '[^']*' can't be read",
        lambda m: ("The robot's map of the table is missing.", "Ask the operator to load it."),
    ),
    (r"line-up: not lined up", lambda m: ("Lining up took too long.", "Try again.")),
    (
        r"line-up: no scene camera",
        lambda m: ("The wheelchair camera isn't sending images.", "Ask the operator to check it."),
    ),
    (
        r"line-up: (no TF|the place's spot needs odom|no odometry)",
        lambda m: ("The robot can't tell where the wheelchair is.", "Ask the operator for help."),
    ),
    (
        r"maybe inside the microwave",
        lambda m: (
            "The arm may still be inside the microwave, so it didn't move.",
            "Drive straight back, then try again.",
        ),
    ),
    (
        r"^(?!STOPPED)(?=.*can't get to the place's starting position)",
        lambda m: (
            "The arm can't get to its starting position safely from where it is.",
            "Move the arm closer to the wheelchair, then try again.",
        ),
    ),
    (
        r"allow_execute is false",
        lambda m: (
            "Placing is turned off on this robot.",
            "Ask the operator to turn it on.",
        ),
    ),
    (
        r"^mock: a failure at '([^']+)'",
        lambda m: (f"Mock test: a failure at the {m[1]} step, as set up.", "Run it again without the test failure."),
    ),
    (
        r"isn't holding the container",
        lambda m: (
            "The gripper isn't holding the container.",
            "Put the container in the gripper, then try again.",
        ),
    ),
    (
        r"the gripper is at [\d.]+, still closed",
        lambda m: (
            "The gripper is still closed, so backing the hand away would drag the container.",
            "Open the gripper, then back the hand away.",
        ),
    ),
    (
        r"the gripper only opened to ([\d.]+)",
        lambda m: (
            "The gripper opened only partway, so the arm stayed where it is.",
            "Ask the operator for help.",
        ),
    ),
    (
        r"the hand stopped at tool z=[-\d.]+, (-?\d+) cm above where the bottom meets the table",
        lambda m: (
            f"It touched something {m[1]} cm sooner than expected, so the arm didn't let go.",
            HOLD_IT,
        ),
    ),
    (
        r"the hand came down to the table's height .* without feeling|went down \d+ cm without stopping on anything",
        lambda m: ("It lowered the container but didn't feel the table, so it didn't let go.", HOLD_IT),
    ),
    (
        r"the hand sank [\d.]+ cm after the touch",
        lambda m: (
            "The container didn't seem to be standing on the table, so the arm didn't let go.",
            HOLD_IT,
        ),
    ),
    (
        r"the hand came down to the table's height .* without feeling the drink touch it",
        lambda m: (
            "The hand came all the way down without feeling the drink touch the table, so it didn't let go.",
            "Take the drink out of the hand, then send the arm home and try again.",
        ),
    ),
    (
        r"the hand sank [\d.]+ cm after the touch",
        lambda m: (
            "The drink didn't seem to be standing on the table, so the arm didn't let go.",
            "Take the drink out of the hand, then send the arm home and try again.",
        ),
    ),
    (
        r"the container is ([\d.]+) deg (?:from how the start held it|off level)\D*?\(max ([\d.]+)",
        lambda m: (
            f"The container tilted {m[1]} degrees on the way, so the arm stopped before lowering it.",
            "Ask the operator to move the arm.",
        ),
    ),
    (
        r"the arm ended ([\d.]+) deg from the planned line's start|the arm is ([\d.]+) deg from the approach's start",
        lambda m: (
            "The arm didn't line up with the spot, so it stopped above it.",
            "Ask the operator to move the arm.",
        ),
    ),
    (
        r"can only go down to tool z=[-\d.]+ here, (-?\d+) cm above where the bottom meets the table -- the spot is "
        r"([\d.]+) m from the base axis",
        lambda m: (
            "The arm can't reach down to the table at that spot.",
            TAP_OTHER,
        ),
    ),
    (
        r"move the spot to ([\d.]+)-([\d.]+) m from the base axis",
        lambda m: (
            "That spot is out of the arm's reach.",
            TAP_OTHER,
        ),
    ),
    (
        r"ANOTHER arm posture reaches it",
        lambda m: (
            "The arm can't reach that spot safely.",
            TAP_OTHER,
        ),
    ),
    (r"no arm pose puts the tool", lambda m: ("That spot is out of the arm's reach.", TAP_OTHER)),
    (
        r"can't go straight down from tool z=[-\d.]+ m at ([\d.]+) m",
        lambda m: (
            "The arm can't lower the container straight down at that spot.",
            TAP_OTHER,
        ),
    ),
    (
        r"chair and user boxes",
        lambda m: (
            "The arm would pass too close to the wheelchair or to you on the way to that spot.",
            "Tap a spot further from the wheelchair.",
        ),
    ),
    (
        r"would tilt ([\d.]+) deg \(max ([\d.]+)\)",
        lambda m: (
            f"The container would tilt {m[1]} degrees on the way to that spot.",
            TAP_OTHER,
        ),
    ),
    (r"a joint at \d+ deg/s", lambda m: ("The motion to that spot would be too fast for the arm.", TAP_OTHER)),
    (
        r"^back to the start: ",
        lambda m: (
            "The arm can't find a way back to its start position from here.",
            "Ask the operator to move the arm.",
        ),
    ),
    (
        r"past a joint limit|a joint jumps|a joint moves \d+ deg",
        lambda m: ("The arm can't bend far enough to reach that spot.", TAP_OTHER),
    ),
    (
        r"bottom ([\d.]+) cm over the table \(min (\d+)\)",
        lambda m: (f"The container would pass too low over the table ({m[1]} cm; it needs {m[2]} cm).", TAP_OTHER),
    ),
    (
        r"no carry height plans",
        lambda m: ("The arm couldn't find a safe height to carry the container to that spot.", TAP_OTHER),
    ),
    (
        r"leaves the vertical|approach down to the slow line is not straight",
        lambda m: ("The arm can't lower the container straight down at that spot.", TAP_OTHER),
    ),
    (
        r"points too steeply up or down",
        lambda m: (
            "The hand is pointing too steeply up or down for the arm to plan the move.",
            "Turn the hand closer to level, then try again.",
        ),
    ),
    (
        r"the hand is (\d+) deg from holding the container (\d+) deg down \(max (\d+)",
        lambda m: (
            f"The container is held {m[1]} degrees off the angle placing needs (it can correct up to " f"{m[3]}).",
            "Grip the container again, closer to straight, then try again.",
        ),
    ),
    (
        r"the arm moved ([\d.]+) deg while (the place was|its way was) planned",
        lambda m: (
            "The arm was moved while the robot was getting ready, so it didn't start.",
            "Keep the arm still, then try again.",
        ),
    ),
    (
        r"tool frame at .*?([\d.]+) cm apart",
        lambda m: (
            "The gripper isn't set up right for placing.",
            "Ask the operator to check it.",
        ),
    ),
    (
        r"the marked spot is (\d+) min old",
        lambda m: (
            f"The marked spot is {m[1]} minutes old, so the wheelchair or table may have moved since.",
            "Tap a spot on the table instead, or mark the spot again.",
        ),
    ),
    (
        r"before the arm moved on the chair",
        lambda m: (
            "A saved position is from before the arm was last moved on the wheelchair, so it can't be " "trusted.",
            "Ask the operator to save it again (mark the spot, or save the start position).",
        ),
    ),
    (
        r"no marked spot",
        lambda m: ("There is no marked spot to place at.", "Tap a spot on the table instead, or mark a spot first."),
    ),
    (
        r"no start position|start\.json",
        lambda m: (
            "The arm's start position isn't saved.",
            "Ask the operator to put the arm at its start and save it.",
        ),
    ),
    (
        r"can't save .* in ",
        lambda m: ("The robot couldn't save its records to disk.", "Ask the operator to check the robot's disk."),
    ),
    (
        r"rosbag|recording|bag",
        lambda m: (
            "The robot couldn't start recording, so it didn't move.",
            "Ask the operator for help.",
        ),
    ),
    (
        r"retreat: can't back out from here",
        lambda m: (
            "The hand can't back straight away from here.",
            "Move the hand clear by hand control (teleop), then try again.",
        ),
    ),
    (
        r"big_turn|give all of x, y and table_z|lower_speed|vz_stop",
        lambda m: (
            "The request had settings placing can't use, so nothing moved.",
            "Ask the operator to check the settings sent with the request.",
        ),
    ),
    (r"the arm can't be commanded now: (.*?)\. Next", lambda m: plain_explain(m[1])),
)
# A motion's failure as plan.explain_failure words it ("... Next: ... [driver: <the driver's words>]"): the
# driver's words read here (place_container's own cases first, then capability_ui's for the driver and planner)
_ARM_FAILURES = (
    (
        r"\bIK[_ ]?FAIL|\bNO IK\b|\bIK SOLUTION",
        ("The arm can't reach the position it needs there without hitting something.", TAP_OTHER),
    ),
    (
        r"INVALID_START|START COLLIDES",
        (
            "The arm is too close to the wheelchair to start.",
            "Move the arm a little away from it, then try again.",
        ),
    ),
    (
        r"COLLI(?!SION-FREE)",
        ("That spot is too close to the wheelchair for the arm.", "Tap a spot further from the wheelchair."),
    ),
    (r"PLANNER BUSY", ("The arm was busy with another task.", "Wait a moment, then try again.")),
    (
        r"CONSTRAINT_VIOLATED|\bHOLD\b",
        ("The arm couldn't keep the container level on the way.", "Try again."),
    ),
    (
        r"\bBLEND:",
        ("The arm couldn't find a smooth way to move.", "Try again."),
    ),
    (
        r"CM FROM THE GOAL|JOINTS WITHIN",
        (
            "The arm stopped short of where it was going: something may be in its way.",
            "Check for anything touching the arm or the container.",
        ),
    ),
)
_TRAJOPT = r"TRAJOPT|DT_EXCEPTION|FINETUNE|PLANNING_FAILED|NO PLAN"


def _arm_reason(raw):
    """(what happened, what to do) for a motion failure plan.explain_failure worded ("[driver: ...]" at its end)."""
    m = re.search(r"\[driver: (.*)\]\s*$", raw, re.S)
    driver = m[1] if m else raw
    up = driver.upper()
    for pattern, answer in _ARM_FAILURES:
        if re.search(pattern, up):
            return answer
    reason, todo = plain_explain(driver)
    if reason == clean(driver) and re.search(_TRAJOPT, up):  # no rule of capability_ui's knew it
        return "The arm couldn't find a smooth path.", "Try again."
    if reason == clean(driver):  # nothing knew it: say what the arm was doing, never the driver's raw words
        return "The arm's motion didn't complete.", "Check for anything in the arm's way, then try again."
    return reason, todo


def reason(raw):
    """(what happened, what to do or None) for a place_container failure message `raw`, in plain words."""
    text = " ".join(str(raw or "").split())
    if "[driver:" in text:
        return _arm_reason(text)
    for pattern, said in _FAILURES:
        m = re.search(pattern, text)
        if m:
            return said(m)
    return plain_explain(text)


def state(action_id, raw):
    """Where the container, the gripper and the arm are left, from the failure's message."""
    text = str(raw or "")
    if action_id in ("place", "place_here"):
        if re.search(r"container is down, the gripper open|\(gripper open\)", text):
            return "The container is on the table and the gripper is open. The arm is holding still."
        if "STOPPED in reset" in text:
            return "The container is on the table. The arm stopped on its way back to its start and is holding still."
        if "STOPPED on the way home" in text:
            return "The container is on the table. The arm stopped on its way home and is holding still."
        if "gripper only opened" in text:
            return "The gripper is still around the container."
        if "NOT letting go" in text:
            return "The arm is still holding the container."
        if "STOPPED" in text:
            return "The arm has stopped and is still holding the container."
        return "Nothing moved."
    return "The arm is holding still where it stopped." if "STOPPED" in text else "Nothing moved."


def failure_message(action_id, raw):
    """The final failure panel's text: what happened, where things are left, what to do."""
    said, todo = reason(raw)
    if todo == TAP_OTHER or (todo or "").startswith("Tap a spot"):
        if "STOPPED" in str(raw):  # the arm has moved: no picker to tap on any more
            todo = "Ask the operator to move the arm back, then try again at a different spot."
        elif action_id != "place_here":  # a direct action: no picker
            todo = todo.replace("Tap", "Choose", 1)
    if action_id in ("place", "place_here"):  # first whether the container is still held
        return failure_text(state(action_id, raw), said, todo)
    return failure_text(said, state(action_id, raw), todo)


def retry_note(raw):
    """The picker's note after a refusal before anything moved: why, and what to do (the picker says to tap)."""
    said, todo = reason(raw)
    elsewhere = not todo or todo == TAP_OTHER or todo.startswith("Tap a spot")
    what, then = ("Couldn't place it there", "") if elsewhere else ("Couldn't start", f" {sentence(todo)}")
    return f"{what}: {sentence(said)[0].lower()}{sentence(said)[1:]}{then} "


def bug_message(action_id):
    """A bug's panel: no exception class or traceback, where things may be, who can look."""
    where = (
        "It may still be holding the container."
        if action_id in ("place", "place_here")
        else "The arm is holding still."
    )
    return failure_text(
        "Something went wrong, so the arm stopped",
        where,
        "Ask the operator for help",
    )


def stopped_note(phase):
    """What a Stop left behind, from the last phase the place reported."""
    if phase in ("retreat", "return", "reset", "home"):
        return "The container is on the table; the gripper had let go of it."
    if phase == "open":
        return "The gripper was opening. It may still be holding the container."
    return "The gripper is still closed on the container."


def is_button(event, button_id):
    """Whether a poll_ui_event() result is a tap on `button_id`."""
    return bool(event) and event.get("type") == "button" and event.get("button_id") == button_id


def is_ok(event):
    """Whether a poll_ui_event() result is the error panel's OK."""
    return is_button(event, OK)
