"""What grab_container's UI panels say: each step of the grab in words, what the hand holds after a stop or failure,
and a failure in plain words (numbers kept) with what to do. The log keeps the full message; the panel never shows
planner or driver codes or parameter names.

Text only: nothing here decides whether to retry or what the action returns. No ROS imports (the UI tests load it).
"""

import re

from capability_ui import wording as W

TITLE = "Grab tupperware"
# The button on a tupperware tap. microwave_place's take_out is the demo's "Grab Tupperware"; this one pinches the
# brim (grab_container's ring detector), so it says so.
LABEL = "Grab Tupperware by Brim"
RETRY_LABEL = "Grab"
MOVING = "Grabbing the tupperware by its brim: the arm is moving."
# grab doesn't check the grip after closing (grasp.grab: "confirm by eye"), so Done doesn't claim one
DONE = (
    "The gripper closed on the tupperware's brim, lifted it and brought it back to the start position. Check by eye "
    "that it is holding it."
)
DONE_NOT_RAISED = "The gripper closed on the tupperware's brim, but the lift didn't run. Check the grip by eye."
DONE_NOT_RETURNED = (
    "The gripper closed on the tupperware's brim and lifted it, but the arm couldn't bring it back to the start "
    "position: it is holding it where it lifted it. Check the grip by eye."
)

# (phase as execute() reports it, gripper closing?) -> the progress panel's words and bar (%). `grasp` is reported
# twice: opening (10 %) and closing (70 %).
PHASES = {
    "home": ("Moving to the start position. The arm is moving.", 0.0),
    "locate": ("Finding the tupperware with the scene camera.", 2.0),
    "route": ("Checking a safe way for the arm to reach the tupperware.", 3.0),
    "view": ("Moving the wrist camera above the tupperware. The arm is moving.", 5.0),
    "detect": ("Finding the tupperware's brim with the wrist camera.", 8.0),
    "open": ("Opening the gripper.", 10.0),
    "approach": ("Reaching in to the brim. The arm is moving.", 30.0),
    "close": ("Closing the gripper on the brim.", 70.0),
    "raise": ("Lifting the tupperware a little. The arm is moving.", 85.0),
    "return": ("Bringing the tupperware back to the start position. The arm is moving.", 95.0),
}


# The same panels for grab_can (a soda can's side, the fingers closing side to side; no wrist detection)
CAN = {
    "TITLE": "Grab can",
    "LABEL": "Grab can",
    "MOVING": "Grabbing the can from the side: the arm is moving.",
    "DONE": "The gripper closed on the can, lifted it and brought it back to the start position. Check by eye that "
    "it is holding it.",
    "DONE_NOT_RAISED": "The gripper closed on the can, but the lift didn't run. Check the grip by eye.",
    "DONE_NOT_RETURNED": "The gripper closed on the can and lifted it, but the arm couldn't bring it back to the start "
    "position: it is holding it where it lifted it. Check the grip by eye.",
}
CAN_PHASES = {
    **PHASES,
    "view": ("Moving the wrist camera above the can. The arm is moving.", 5.0),
    "detect": ("Working out where to hold the can.", 8.0),
    "approach": ("Reaching in around the can. The arm is moving.", 30.0),
    "close": ("Closing the gripper gently on the can.", 70.0),
    "raise": ("Lifting the can. The arm is moving.", 85.0),
    "return": ("Bringing the can back to the start position. The arm is moving.", 95.0),
}
CAN_HAND = {
    "open": "The hand is above the can; nothing is held.",
    "approach": "The open hand is at or near the can; nothing is held.",
    "close": "The gripper was closing on the can: it may be holding it.",
    "raise": "The gripper is closed on the can: check by eye that it is holding it.",
    "return": "The gripper is closed on the can, on the way back: check by eye that it is holding it.",
}


def words(target="brim"):
    """The run's panel words: TITLE, LABEL, MOVING, DONE, DONE_NOT_RAISED, DONE_NOT_RETURNED (grasp's target)."""
    if target == "can":
        return dict(CAN)
    return {
        "TITLE": TITLE,
        "LABEL": LABEL,
        "MOVING": MOVING,
        "DONE": DONE,
        "DONE_NOT_RAISED": DONE_NOT_RAISED,
        "DONE_NOT_RETURNED": DONE_NOT_RETURNED,
    }


def step(phase, pct=0.0):
    """The step of the grab a progress report (`phase`, `pct`) is: PHASES' key, or `phase` itself."""
    if phase == "grasp":
        return "close" if float(pct) >= 50.0 else "open"
    return phase


def progress(phase, pct=0.0, message="", target="brim"):
    """(words, bar %) for the progress panel."""
    phases = CAN_PHASES if target == "can" else PHASES
    return phases.get(step(phase, pct), (W.sentence(message or phase), None))


def hand(step_, target="brim"):
    """What the hand holds after a stop or failure in `step_` (step(): the run's last progress report)."""
    if target == "can":
        return CAN_HAND.get(step_, "Nothing has been grasped.")
    notes = {
        "open": "The hand is above the tupperware; nothing is held.",
        "approach": "The open hand is at or near the tupperware's brim; nothing is held.",
        "close": "The gripper was closing on the brim: it may be holding the tupperware.",
        "raise": "The gripper is closed on the brim: check by eye that it is holding the tupperware.",
        "return": "The gripper is closed on the brim, on the way back: check by eye that it is holding the tupperware.",
    }
    return notes.get(step_, "Nothing has been grasped.")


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
            lambda m: (f"The arm couldn't get to its start position: {why(m[1])}", todo(m[1])),
        ),
        (
            r"no /perception/object_detections",
            lambda m: (
                "The scene camera's object detector isn't sending anything.",
                "Check that the scene camera and its detector are running.",
            ),
        ),
        (
            r"no '[^']*' >= [\d.]+ in the scene camera",
            lambda m: (
                "The scene camera can't see the tupperware.",
                "Make sure the tupperware is in the scene camera's view, nothing in front of it.",
            ),
        ),
        (
            r"no scene camera colour \+ depth",
            lambda m: ("The scene camera isn't sending images.", "Check that the scene camera is running."),
        ),
        (
            r"(\d+) mask pixels with depth",
            lambda m: (
                "The scene camera can't measure how far away the tupperware is.",
                "Make sure the tupperware is in the scene camera's view, nothing in front of it.",
            ),
        ),
        (
            r"^No clear grab route at ([\d.]+) m from the arm mount",
            lambda m: (
                f"The arm stayed at home because it found no safe way to reach the tupperware {m[1]} m away.",
                "Move the wheelchair or the tupperware so it sits comfortably in front of the arm, then try again.",
            ),
        ),
        (
            r"no /perception/table_clear",
            lambda m: (
                "The map of what's free on the table isn't coming, so the arm can't choose a way in.",
                "Check that the object tracker is running, or ask for help.",
            ),
        ),
        (
            r"shows no clear table round the container",
            lambda m: (
                "The camera can't see clear table around the tupperware.",
                "Make sure the tupperware stands on the table, in the scene camera's view.",
            ),
        ),
        (
            r"no clear approach on the table",
            lambda m: (
                "Things on the table, or its edge, block every way for the hand to reach the tupperware's brim.",
                "Move what is next to the tupperware, or move it toward the middle of the table.",
            ),
        ),
        (
            r"route check: driver tool pose disagrees",
            lambda m: (
                "The arm's position doesn't match its model, so the way in can't be checked.",
                "Ask for help: the arm driver may need a restart.",
            ),
        ),
        (
            r"detected brim route refused at the view",
            lambda m: (
                "From above the tupperware, the arm found no safe way in to the brim it saw.",
                "Move the tupperware a little toward the middle of the table, then try again.",
            ),
        ),
        (
            r"^view: (.*)",
            lambda m: (
                f"The arm couldn't move the wrist camera above the tupperware: {why(m[1])}",
                todo(m[1]) or "Move the wheelchair so the tupperware is within reach.",
            ),
        ),
        (
            r"no camera_info|tf \S+ <- .* unavailable",
            lambda m: ("The wrist camera isn't sending usable images.", "Check that the wrist camera is running."),
        ),
        (
            r"ring not seen stably \((\d+)/(\d+) good frames",
            lambda m: (
                f"The wrist camera couldn't find the tupperware's brim steadily ({m[1]} of {m[2]} frames).",
                "Make sure the tupperware's brim is in view of the wrist camera, with nothing on top of it.",
            ),
        ),
        (
            r"frames disagree by (\d+) mm",
            lambda m: (
                f"The wrist camera's views of the brim disagreed by {m[1]} mm, so the hand didn't reach in.",
                "Keep the tupperware still.",
            ),
        ),
        (
            r"^approach: (.*)",
            lambda m: (f"The arm stopped on its way in to the brim: {why(m[1])}", todo(m[1])),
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
    return W.failure_text(what, "The arm is holding still. Nothing has been grasped", todo)


def unexpected(error, hand_note=""):
    """A failure that isn't one of grab's own (an arm error such as the e-stop, the detector's weights, or a bug)."""
    what, todo = W.explain(f"{type(error).__name__}: {error}")
    return W.failure_text(what, hand_note, todo)


def disabled():
    return (
        f"{TITLE} is turned off: this robot's grab_container capability was started with arm motion off. An "
        "operator has to restart it with arm motion on, for a supervised run."
    )
