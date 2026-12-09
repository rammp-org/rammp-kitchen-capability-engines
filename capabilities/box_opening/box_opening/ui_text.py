"""What open_box's final notices on the UI say: Done, Stopped, or what went wrong, in plain words, with the state the
arm and the gripper are left in and what to do next. The log and the action's result keep the run's own message (its
last STOP line); the panel never shows leg names, exit codes or parameter names.

Text only: nothing here decides anything. No ROS imports (the UI tests load it).
"""

from capability_ui import wording as W

from .guide import K_FAULT, K_NOT_CHOSEN, K_SEVERAL

TITLE = "Opening the container"

DONE = "The container is open. The lid is on the table beside it."
# said on the run's panel as the lid is let go on the table, while the arm goes back to rest (node.SAY_OPEN_AT_LID_DOWN,
# the brief of 2026-12-07, item 22): not the end of the action, whose Done (or failure) comes once the arm is home
OPEN_GOING_HOME = "The container is open. The arm is going back to rest."
# said under the line-up's words while the arm driver plays every motion below its full speed (its global_speed_scale:
# the arm control panel's slider, 50 % by default; node.DRIVER_SPEED_FOLLOWED, the brief of 2026-12-07, item 19). A
# word, not a refusal: box opening never sets the driver's scale
SLOW_ARM = "The arm's speed is turned down to {pct} %. It will move slowly."
# a run that ended its own way (exit 0) with no lid set down and let go in its rows: said, never hidden
DONE_NO_LID = "The run finished, but the lid may not be off. Check the container."
STOPPED = "Stopped. The arm is holding still where it was."
# the run did not end on its own Ctrl+C and was killed (node: "a motion may still be in flight"): no state is said
KILLED = "The run had to be ended by force."
HELD = "The lid is still in the gripper."
HELD_TODO = "Someone needs to take it out before the next try."
CHECK_ARM = "Check where the arm is before the next try."

# error_code (node.error_for and execute's own) -> (what happened, the state left in, what to do). None: not said.
# A state is said only where the run's own STOP line says it (node.STOP_CODES, docs/interface.md "Errors").
WORDS = {
    "bad_params": ("The request had settings this action doesn't take.", "Nothing moved.", None),
    "not_ready": (
        "The robot wasn't ready: the arm driver, planner, cameras or gripper didn't answer.",
        "Nothing moved.",
        "Check they are running, then try again.",
    ),
    "not_found": (
        "The container wasn't found.",
        "Nothing was pressed.",
        "Make sure the container is on the table in view of the camera, then try again.",
    ),
    "not_home": (
        "The arm couldn't get to its start pose.",
        "Nothing was pressed.",
        "Check nothing is in the arm's way, then try again.",
    ),
    "arm_holds": (
        "The arm stopped part way.",
        "The arm is holding still where it stopped.",
        "Someone needs to clear it before the next try.",
    ),
    # the STOP line is said before the way home, whose failure says no STOP of its own: where the arm is, unknown
    "contact_early": (
        "The hand touched something before the button, so the press was stopped.",
        None,
        "Check nothing is in the way, then try again.",
    ),
    "contact_late": (
        "The button wasn't where the camera saw it, so the press was stopped.",
        None,
        "Check the container hasn't moved, then try again.",
    ),
    "watch_failed": ("The arm couldn't feel the press, so it stopped.", None, CHECK_ARM),
    "box_moved": (
        "The press moved the container.",
        None,
        "Check the container is still standing on the table, then try again.",
    ),
    # both STOP lines are said once the arm is home (tasks/reach_lid_off: "the arm is home, but the lid slipped",
    # "the lid is back on the box, and the arm is home"); a put-back that holds is arm_holds
    "lid_dropped": ("The lid slipped out of the gripper.", "The arm is home.", "Check where the lid is."),
    "lid_put_back": (
        "The lid wouldn't come off, so the arm put it back on the container.",
        "The arm is home.",
        "Try again.",
    ),
    "not_popped": ("The button was pressed, but the lid didn't pop up.", None, "Try again."),
    "no_button": ("The camera couldn't find the container's button.", "Nothing was pressed.", None),
    "no_press": ("The arm couldn't press the button from here.", "Nothing was pressed.", None),
    # the lid's spot is chosen before the arm reaches out (tasks/reach_lid_off.choose_spot_before_press)
    "no_spot": ("The arm found no place on the table to put the lid down.", "Nothing was pressed.", None),
    "arm_halted": (
        "The arm was halted: the emergency stop, or another program took control.",
        "The arm is stopped where it was.",
        "Release the emergency stop and check the arm before the next try.",
    ),
    "stopped": (KILLED, None, CHECK_ARM),
    "timeout": (
        "The run took too long and was stopped.",
        "The arm is holding still where it stopped.",
        "Check the arm, then try again.",
    ),
    "not_lined_up": (
        "The container wasn't where the arm can open it in time.",
        "Nothing was pressed.",
        "Line up again, then press Open the container.",
    ),
    "line_up_unavailable": ("Lining up couldn't start.", "Nothing was pressed.", None),
}

# An end whose error code's words are not true of it says what it was instead: the error carries one of these keys
# as its `says` (node.saying), and here is (what happened, what to do, None: its code's). Where the arm is stays its
# code's: "Nothing was pressed." for every one. Box opening's own, each true of every case that shows it (the review
# of 2026-11-19): a line-up's three ends that share not_lined_up with "not in place" and are not that, its fourth
# request to be guided in one goal, and the three ends of a find or a line-up on what no moving of the chair cures
# (not_found; guide.K_*). None of them tells the person to change what stands on the table.
NO_ANSWER, UI_GONE, NOT_SEEN, DISAGREE = "no_answer", "ui_gone", "not_seen", "disagree"
SAYS = {
    # the person was in place and asked, and did not answer
    NO_ANSWER: ("No answer came in time.", None),
    # the bridge stopped showing the line-up's panel (it refused the goal's token, or its app went)
    UI_GONE: ("The screen lost the arm's panel.", None),
    NOT_SEEN: ("The arm never saw the container.", None),
    DISAGREE: ("Ready three times, and the arm could not go on.", "Try again."),
    # something in view that nothing ties to the selected container: it may be the very one chosen
    K_NOT_CHOSEN: ("The arm cannot tell which container you chose.", "Choose it again, then try again."),
    # two lid-sized tops: the second may be no container at all
    K_SEVERAL: ("The arm cannot choose between two things that could be the container.", "Try again."),
    # a camera, its pose or calibration, the scene segmenter, the watch: all that "vision" is here
    K_FAULT: ("The arm's vision is not working.", "Try again."),
}

NOT_ALLOWED = (
    "Opening the container is switched off on this robot: it runs only when someone is at the emergency stop. "
    "Nothing moved."
)


def slow_arm(scale):
    """SLOW_ARM for the driver's speed scale `scale` (0-1), or "" where it is not heard (None) or is full speed (as it
    is said, to the nearest per cent)."""
    try:
        pct = round(100.0 * float(scale))
    except (TypeError, ValueError):
        return ""
    return SLOW_ARM.format(pct=pct) if 0 < pct < 100 else ""


def done(result):
    """The Done notice for open_box's `result`."""
    return DONE if result.get("lid_off") else DONE_NO_LID


def stopped(held=False, killed=False):
    """The notice after the user's Stop: the run's Ctrl+C stopped the motion in flight. `killed`: the run did not
    end on it and was killed, so where the arm stopped is not known."""
    if killed:
        return W.failure_text(f"Stopped. {KILLED}", HELD if held else None, HELD_TODO if held else CHECK_ARM)
    return W.failure_text(STOPPED, HELD if held else None, HELD_TODO if held else None)


def failure(error_code, message, killed=False, says=None):
    """The failed notice for an EngineError (`error_code`, its `message`): the code's own words, else the shared
    rules' plain words for the raw message (an e-stop, a planner failure), and where the arm is. `killed`: the
    run was killed (its stop's last resort), and no state is said. `says`: the error's own key in SAYS, where its
    code's words are not true of it (what happened and what to do; where the arm is stays the code's)."""
    held = "still in the fingers" in str(message)
    if error_code in WORDS:
        reason, state, todo = WORDS[error_code]
    else:
        reason, todo = W.explain(message)
        state = None if todo else CHECK_ARM
    if says in SAYS:
        reason, own_todo = SAYS[says]
        todo = own_todo or todo
    if killed:
        reason = reason if reason == KILLED else f"{reason} {KILLED}"
        state, todo = None, CHECK_ARM
    if held:
        # where the arm is stays said beside the lid; "nothing moved" or "pressed" cannot be true with it held
        state = f"{state} {HELD}" if state and state.startswith("The arm") else HELD
        todo = HELD_TODO
    return W.failure_text(reason, state, todo)


def unexpected(error):
    """The failed notice for an exception that is not an EngineError (a bug, a lost service)."""
    return W.failure_text(W.explain(f"{type(error).__name__}: {error}")[0], None, CHECK_ARM)
