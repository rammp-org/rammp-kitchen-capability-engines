"""What microwave_place's UI panels say when a grab (take_out) or a place doesn't finish: what happened in plain words
(numbers kept), what the hand holds and where (the node's _hand_note), and what to do. The log keeps the full message;
the panel never shows planner or driver codes or parameter names, and never hides the reason behind a generic sentence.

Text only: nothing here decides whether to retry or what the action returns. No ROS imports (the UI tests load it).
"""

import re

from capability_ui import wording as W


def _lower(text):
    """`text` with a lower-case first letter, for use mid-sentence; an all-caps word (a code) is left as it is."""
    if not text or text[1:2].isupper():
        return text
    return text[:1].lower() + text[1:]


def _places(where):
    """The phrases a message uses for the place of the run: `where` "microwave" or "fridge" names it; "any" (the UI's
    one grab, wherever the tupperware is: the node's site) names no place, as the node's _site_words and _hand_note."""
    if where in ("microwave", "fridge"):
        the = "the " + where
        return {
            "in": f" in {the}",
            "front": f"in front of {the}",
            "opening": f"{the}'s opening",
            "out": f"back out of {the}",
            "ahead": f"Move the wheelchair so {the} is straight ahead and within reach.",
            "seen": f"Make sure the container is in {the}, near the front, and in view of the wrist camera.",
            "nearer": f"Move the container nearer the front middle of {the}, or the wheelchair closer.",
        }
    return {
        "in": "",
        "front": "in front of the tupperware",
        "opening": "the tupperware",
        "out": "back from the tupperware",
        "ahead": "Move the wheelchair so the tupperware is within reach.",
        "seen": "Make sure the tupperware is in view of the wrist camera.",
        "nearer": "Move the tupperware or the wheelchair closer.",
    }


def reason(raw, where="microwave"):
    """(what happened, what to do or None) for the failure message `raw` of a run at `where` ("microwave",
    "fridge", or "any": the UI's grab, which names no place)."""
    text = " ".join(str(raw or "").split())
    if text.startswith(
        ("Move the chair ", "Turn the chair ", "Time ran out while lining up", "The arm's vision is not working")
    ):  # the dock check's advice (dock_zone), as it is
        return text, None
    at = _places(where)

    def why(inner):
        return _lower(W.explain(inner)[0])

    def todo(inner):
        return W.explain(inner)[1]

    rules = (
        # before anything moved: setup, perception, planning
        (
            r"rosbag|run bag|RecordingError",
            lambda m: (
                "The run recording couldn't start, so the action didn't run.",
                "An operator has to check the recording setup (disk space, the bag folder).",
            ),
        ),
        # the place, whole messages: the reasons inside them match the rules below
        (
            r"is its door open\?",
            lambda m: (
                "The scene camera couldn't see inside the microwave.",
                "Make sure the microwave door is fully open and the microwave is in the scene camera's view.",
            ),
        ),
        (
            r"where the arm is now: every plan starts here",
            lambda m: (
                "The container is too close to something where the arm is now.",
                "Move the wheelchair a little away from it.",
            ),
        ),
        (
            r"goes left of where the arm starts",
            lambda m: (
                "The microwave is too far to the left: the arm only goes right from its start, clear of the door.",
                "Move the wheelchair a little to the left.",
            ),
        ),
        (
            r"no way in found",
            lambda m: (
                "No safe way to put the container in the microwave was found from here.",
                "Move the wheelchair so the microwave is straight ahead and within reach, with its door fully open.",
            ),
        ),
        (
            r"hand NOT backed out: (?!the gripper)|can't go straight back|straight back isn't known to be clear",
            lambda m: (
                "The arm can't come straight back out of the microwave from here, so it stopped.",
                "Bring the hand out by hand or with teleop.",
            ),
        ),
        (
            r"SAM3 service \S+ not available within ([\d.]+) s",
            lambda m: (
                f"The object detector didn't respond in {m[1]} s.",
                "Check that the detector (SAM 3) is running.",
            ),
        ),
        (
            r"no SAM3 '?(\w+)'? frame in ([\d.]+) s",
            lambda m: (
                f"The scene camera's detector sent nothing in {m[2]} s.",
                "Check that the scene camera and the detector (SAM 3) are running.",
            ),
        ),
        (
            r"no (\d+) consecutive detected frames .*? in ([\d.]+) s \((\d+) of (\d+) SAM3 frames detected",
            lambda m: (
                f"The scene camera couldn't locate the microwave steadily (found in {m[3]} of {m[4]} frames in "
                f"{m[2]} s).",
                "Make sure the microwave is in the scene camera's view, its door fully open, and "
                "nothing in front of it.",
            ),
        ),
        (
            r"no cavity mask|cavity mask too small|depth points seen through the opening|best fit|known-size opening",
            lambda m: (
                "The scene camera couldn't make out the microwave's opening.",
                "Make sure the microwave door is fully open and nothing blocks the opening.",
            ),
        ),
        (
            r"the container not seen in (\d+) agreeing frames within ([\d.]+) s \((\d+) tries",
            lambda m: (
                f"The wrist camera couldn't find the container{at['in']} ({m[3]} tries in {m[2]} s).",
                at["seen"],
            ),
        ),
        (
            r"no wrist camera_info|wrist depth \S+ px",
            lambda m: ("The wrist camera isn't sending usable images.", "Check that the wrist camera is running."),
        ),
        (
            r"scene depth encoding|SAM3's mask is \S+ px",
            lambda m: (
                "The scene camera's images don't match what the detector expects.",
                "An operator has to check the scene camera's settings.",
            ),
        ),
        (
            r"can't save \S+ in",
            lambda m: (
                "The microwave capability couldn't save its local state.",
                "An operator has to check the capability's state directory.",
            ),
        ),
        (
            r"take-out home failed: (.*)",
            lambda m: (
                f"The arm couldn't get to its starting position {at['front']}: {why(m[1])}",
                todo(m[1]) or "Move the arm a little clear (teleop).",
            ),
        ),
        (
            r"take-out approach: cuRobo refused: (.*)",
            lambda m: (
                f"The arm can't find a safe path to {at['opening']}: {why(m[1])}",
                at["ahead"],
            ),
        ),
        (
            r"pre-grasp is ([\d.]+) cm / ([\d.]+) deg off target",
            lambda m: (
                f"The arm couldn't line up in front of the container ({m[1]} cm / {m[2]} degrees off).",
                at["ahead"],
            ),
        ),
        (
            r"the line in ends ([\d.]+) cm / ([\d.]+) deg off the grasp|the arm can't go straight (\d+) cm of (\d+)|"
            r"can't go straight down",
            lambda m: (
                "The arm can't reach straight in to the container from here.",
                at["nearer"],
            ),
        ),
        (
            r"cuRobo exit turns the held container ([\d.]+) deg",
            lambda m: (
                f"The only way out found would tip the container {m[1]} degrees, so the grab didn't start.",
                None,
            ),
        ),
        (
            r"cuRobo exit|exit: trajectory|retreat endpoint",
            lambda m: (
                f"The arm can't find a safe way {at['out']} with the container.",
                at["ahead"],
            ),
        ),
        (
            r"the arm is ([\d.]+) deg from where the plan starts",
            lambda m: (f"The arm moved after planning ({m[1]} degrees off), so nothing was sent.", None),
        ),
        # after the arm started
        (
            r"force ([\d.]+) N off its start",
            lambda m: (f"The hand felt an unexpected push ({m[1]} N), so the arm stopped.", None),
        ),
        (
            r"(?:approach|out|out and home|pull back): [\d.]+ mm / [\d.]+ deg off",
            lambda m: ("The arm strayed from its path, so it stopped.", None),
        ),
        (
            r"holding the container, not let go",
            lambda m: ("There isn't room to open the gripper in the microwave, so the hand didn't let go.", None),
        ),
        (
            r"the gripper opened to ([\d.]+), not",
            lambda m: (f"The gripper didn't open as far as it should ({m[1]}), so the hand didn't back out.", None),
        ),
        (
            r"the gripper only opened to ([\d.]+)",
            lambda m: (f"The gripper only opened part way ({m[1]}), so the hand didn't back out.", None),
        ),
        (
            r"the gripper only closed to ([\d.]+)",
            lambda m: (
                f"The gripper closed less than expected ({m[1]}): it may not have the container, so it didn't " "lift.",
                None,
            ),
        ),
        (
            r"the fingers are still moving",
            lambda m: ("The fingers were still moving after closing, so the arm didn't lift.", None),
        ),
        (
            r"([\d.]+) cm off the grasp",
            lambda m: (
                f"The hand ended {m[1]} cm from the grasp point{at['in']}, so the gripper didn't close.",
                None,
            ),
        ),
        (
            r"impedance hold ended ?(.*)",
            lambda m: ("The arm didn't settle, so it stopped.", None),
        ),
        (
            r"(?:the tilt|the approach|cuRobo approach|cuRobo exit|[\w -]+) (?:failed|did not complete) \((.*)\)",
            lambda m: (f"The arm stopped part way: {why(m[1])}", todo(m[1])),
        ),
    )
    for pattern, make in rules:
        m = re.search(pattern, text)
        if m:
            return make(m)
    inner = re.sub(r"^STOPPED(?: [^:]*)?: ", "", text)
    return W.explain(inner)


def failure(raw, where="microwave", hand=""):
    """The failed panel's message (Done only): what happened, what the hand holds (`hand`, the node's _hand_note),
    what to do."""
    what, todo = reason(raw, where)
    return W.failure_text(what, hand, todo)


def retry(raw, where="microwave"):
    """The retry panel's message (RunUI.retry adds "Press <label> to try again.")."""
    what, todo = reason(raw, where)
    return W.failure_text(what, "The arm is holding still", todo)


def unexpected(error, hand=""):
    """A failure that isn't one of the action's own (an arm error such as the e-stop, or a bug)."""
    what, todo = W.explain(f"{type(error).__name__}: {error}")
    return W.failure_text(what, hand, todo)


def disabled(title):
    return (
        f"{title} is turned off: this robot's microwave_place capability was started with arm motion off. An "
        "operator has to restart it with arm motion on, for a supervised run."
    )


def fridge_unmodeled(title):
    return (
        f"{title} is turned off: the arm's path into the fridge isn't checked against the fridge, its shelves or "
        "the open door. An operator can turn it on only for a supervised run with a clear path."
    )
