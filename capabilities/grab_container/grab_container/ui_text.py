"""What grab_container's UI panels say: each step of the grab in words, what the hand holds after a stop or failure,
and a failure in plain words (numbers kept) with what to do. The log keeps the full message; the panel never shows
planner or driver codes or parameter names.

Text only: nothing here decides whether to retry or what the action returns. No ROS imports (the UI tests load it).
"""

import re

from capability_ui import wording as W

TITLE = "Grab container from table"
# The button on a tupperware tap: it picks it up off the table, by its brim (grab_container's ring detector).
LABEL = "Grab Container from Table"
FAILED_TITLE = "Couldn't grab the container"
RETRY_LABEL = "Grab"
MOVING = "Grabbing the container. The arm is moving. Press Stop to stop it."
# grab doesn't check the grip after closing (grasp.grab: "confirm by eye"), so Done doesn't claim one
DONE = "Done. Check that the gripper is holding the container."
DONE_NOT_RAISED = "The gripper closed, but the arm didn't lift. Check that it is holding the container."
DONE_NOT_RETURNED = (
    "The gripper closed and lifted, but the arm couldn't get home. Check that it is holding the container."
)

# (phase as execute() reports it, gripper closing?) -> the progress panel's words and bar (%). `grasp` is reported
# twice: opening (10 %) and closing (70 %).
PHASES = {
    "home": ("Moving the arm home first.", 0.0),
    "locate": ("Looking for the container.", 2.0),
    "route": ("Checking the way to the container.", 3.0),
    "view": ("Moving the arm above the container.", 5.0),
    "detect": ("Looking at the container's rim.", 8.0),
    "open": ("Opening the gripper.", 10.0),
    "approach": ("Reaching for the rim. The arm is moving.", 30.0),
    "close": ("Closing the gripper on the rim.", 70.0),
    "raise": ("Lifting the container. The arm is moving.", 85.0),
    "return": ("Bringing the container home. The arm is moving.", 95.0),
}


def step(phase, pct=0.0):
    """The step of the grab a progress report (`phase`, `pct`) is: PHASES' key, or `phase` itself."""
    if phase == "grasp":
        return "close" if float(pct) >= 50.0 else "open"
    return phase


def progress(phase, pct=0.0, message=""):
    """(words, bar %) for the progress panel."""
    return PHASES.get(step(phase, pct), (W.sentence(message or phase), None))


def hand(step_):
    """What the hand holds after a stop or failure in `step_` (step(): the run's last progress report)."""
    notes = {
        "open": "The gripper is open above the container. It isn't holding anything.",
        "approach": "The gripper is open near the rim. It isn't holding anything.",
        "close": "The gripper was closing. It may be holding the container.",
        "raise": "The gripper is closed on the rim. Check that it is holding the container.",
        "return": "The gripper is closed and the arm was going home. Check that it is holding the container.",
    }
    return notes.get(step_, "Nothing was picked up.")


def _lower(text):
    """`text` with a lower-case first letter, for use mid-sentence; an all-caps word (a code) is left as it is."""
    if not text or text[1:2].isupper():
        return text
    return text[:1].lower() + text[1:]


def reason(raw):
    """(what happened, what to do or None) for grab's failure message `raw` (node.py's EngineError, grasp.Abort's
    words)."""
    text = re.sub(r"\s*--\s*(the arm holds where it is|HOLDING HERE|arm not commanded|not grasping)\b\.?", "", str(raw))
    text = " ".join(text.split())

    def why(inner):
        return _lower(W.explain(inner)[0])

    def todo(inner):
        return W.explain(inner)[1]

    rules = (
        (
            r"^home: (.*)",
            lambda m: (f"The arm couldn't get home: {why(m[1])}", todo(m[1])),
        ),
        (
            r"no /perception/object_detections",
            lambda m: (
                "The wheelchair camera isn't finding objects.",
                "Ask the operator to check it.",
            ),
        ),
        (
            r"no '[^']*' >= [\d.]+ in the scene camera",
            lambda m: (
                "The wheelchair camera can't see the container.",
                "Make sure nothing is in front of it.",
            ),
        ),
        (
            r"no scene camera colour \+ depth",
            lambda m: ("The wheelchair camera isn't sending images.", "Ask the operator to check it."),
        ),
        (
            r"(\d+) mask pixels with depth",
            lambda m: (
                "The wheelchair camera can't see the container clearly.",
                "Make sure nothing is in front of it.",
            ),
        ),
        (
            r"^No clear grab route at ([\d.]+) m from the arm mount",
            lambda m: (
                "The arm can't find a safe way to the container, so it stayed home.",
                "Move the wheelchair or the container so it is right in front of the arm, then try again.",
            ),
        ),
        (
            r"no /perception/table_clear",
            lambda m: (
                "The robot can't tell what is on the table.",
                "Ask the operator to check the camera.",
            ),
        ),
        (
            r"shows no clear table round the container",
            lambda m: (
                "The camera can't see clear table around the container.",
                "Make sure the container stands on the table, in the wheelchair camera's view.",
            ),
        ),
        (
            r"no clear approach on the table",
            lambda m: (
                "Something on the table is in the way, or the container is too near the edge.",
                "Move what is next to the container, or move it toward the middle of the table.",
            ),
        ),
        (
            r"route check: driver tool pose disagrees",
            lambda m: (
                "The robot isn't sure where its arm is, so it didn't reach in.",
                "Ask the operator for help.",
            ),
        ),
        (
            r"detected brim route refused at the view",
            lambda m: (
                "The arm can't find a safe way to the rim.",
                "Move the container a little toward the middle of the table, then try again.",
            ),
        ),
        (
            r"^view: (.*)",
            lambda m: (
                f"The arm couldn't get above the container: {why(m[1])}",
                todo(m[1]) or "Move the wheelchair so the container is within reach.",
            ),
        ),
        (
            r"no camera_info|tf \S+ <- .* unavailable",
            lambda m: ("The arm camera isn't sending images.", "Ask the operator to check it."),
        ),
        (
            r"ring not seen stably \((\d+)/(\d+) good frames",
            lambda m: (
                "The arm camera couldn't see the container's rim clearly.",
                "Make sure nothing is on top of it.",
            ),
        ),
        (
            r"frames disagree by (\d+) mm",
            lambda m: (
                "The arm camera couldn't get a steady look at the rim.",
                "Keep the container still.",
            ),
        ),
        (
            r"can't reach the brim this close",
            lambda m: (
                "The arm can't reach the rim this close.",
                "Move the container further away, then try again.",
            ),
        ),
        (
            r"no safe way to the brim from here",
            lambda m: ("The arm can't find a safe way to the rim.", "Move the container a little, then try again."),
        ),
        (
            r"force [\d.]+ N off its start",
            lambda m: ("The arm felt something in its way and stopped.", "Check what it is touching."),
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
            r"^approach: (.*)",
            lambda m: (f"The arm stopped on its way to the rim: {why(m[1])}", todo(m[1])),
        ),
    )
    for pattern, make in rules:
        m = re.search(pattern, text)
        if m:
            return make(m)
    return W.explain(text)


def failure(raw, hand_note=""):
    """The failed panel's message (Done only): what happened, what the hand holds, what to do."""
    what, todo = reason(raw)
    return W.failure_text(what, hand_note, todo)


def retry(raw):
    """The retry panel's message (RunUI.retry adds "Press <label> to try again.")."""
    what, todo = reason(raw)
    return W.failure_text(what, "The arm is holding still. Nothing was picked up", todo)


def unexpected(error, hand_note=""):
    """A failure that isn't one of grab's own (an arm error such as the e-stop, the detector's weights, or a bug)."""
    what, todo = W.explain(f"{type(error).__name__}: {error}")
    return W.failure_text(what, hand_note, todo)


def disabled():
    return f"{TITLE} is turned off on this robot. Ask the operator to turn it on."
