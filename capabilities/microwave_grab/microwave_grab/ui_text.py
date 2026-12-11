"""What microwave_grab's UI panels say when a grab (take_out) or a place doesn't finish: what happened in plain words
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
            "front": f"at {the}",
            "opening": f"{the}",
            "out": f"out of {the}",
            "ahead": "Adjust chair and try again.",
            "seen": f"Check container is visible in {the}.",
            "nearer": "Move chair closer and try again.",
        }
    return {
        "in": "",
        "front": "at the container",
        "opening": "the container",
        "out": "back",
        "ahead": "Adjust chair and try again.",
        "seen": "Check container is in view.",
        "nearer": "Move chair closer and try again.",
    }


def _short_chair_move(text):
    """Shorten 'Move the chair back, about 5 cm: ...' -> 'Back up ~5 cm'."""
    m = re.search(r"Move the chair back, about (\d+) cm", text)
    if m:
        return f"Back up ~{m[1]} cm."
    m = re.search(r"Move the chair closer, about (\d+) cm", text)
    if m:
        return f"Move forward ~{m[1]} cm."
    m = re.search(r"Move the chair to the (left|right), about (\d+) cm", text)
    if m:
        return f"Move {m[1]} ~{m[2]} cm."
    m = re.search(r"Turn the chair to the (left|right), about (\d+) deg", text)
    if m:
        return f"Turn {m[1]} ~{m[2]}°."
    return None


def _short_planner_refusal(text):
    """Summarize raw multi-candidate planner refusals into a short touchscreen prompt (full details stay in logs)."""
    short = _short_chair_move(text)
    if short:
        return short
    low = text.lower()
    if "microwave_top" in low:
        return "Too tight near top — adjust chair."
    if "open_door" in low:
        return "Too close to open door — adjust chair."
    if "glass" in low:
        return "Too close to turntable — adjust chair."
    return "Can't reach from here — adjust chair."


def reason(raw, where="microwave"):
    """(what happened, what to do or None) for the failure message `raw` of a run at `where` ("microwave",
    "fridge", or "any": the UI's grab, which names no place)."""
    text = " ".join(str(raw or "").split())
    if text.startswith(
        ("Move the chair ", "Turn the chair ", "Time ran out while lining up", "The arm's vision is not working")
    ):
        short = _short_chair_move(text)
        if short:
            return short, None
        if text.startswith("Time ran out"):
            return "Line-up timed out.", None
        if text.startswith("The arm's vision"):
            return "Camera not ready.", None
        return text, None
    dock_planner_refusal = "The chair is in the zone; the planner refused:"
    if dock_planner_refusal in text or "no checked cavity take-out route" in text:
        return _short_planner_refusal(text), None
    at = _places(where)

    def why(inner):
        return _lower(W.explain(inner)[0])

    def todo(inner):
        return W.explain(inner)[1]

    rules = (
        # before anything moved: setup, perception, planning
        (
            r"rosbag|run bag|RecordingError",
            lambda m: ("Recording failed.", "Check disk space."),
        ),
        (
            r"SAM3 service \S+ not available within ([\d.]+) s",
            lambda m: ("Detector offline.", "Check perception."),
        ),
        (
            r"no SAM3 '?(\w+)'? frame in ([\d.]+) s",
            lambda m: ("No camera frames.", "Check scene camera."),
        ),
        (
            r"no (\d+) consecutive detected frames .*? in ([\d.]+) s \((\d+) of (\d+) SAM3 frames detected",
            lambda m: ("Microwave opening not seen.", "Keep door open and clear."),
        ),
        (
            r"no cavity mask|cavity mask too small|depth points seen through the opening|best fit|known-size opening",
            lambda m: ("Microwave opening not seen.", "Keep door open and clear."),
        ),
        (
            r"no SAM3 'microwave' mask|depth points on SAM3's 'microwave' mask|'microwave' depth points at or behind",
            lambda m: ("Microwave not seen.", "Center microwave in view."),
        ),
        (
            r"the container not seen in (\d+) agreeing frames within ([\d.]+) s \((\d+) tries|YOLO found no brim",
            lambda m: ("Container not seen.", None),
        ),
        (
            r"no wrist camera_info|wrist depth \S+ px",
            lambda m: ("Wrist camera offline.", None),
        ),
        (
            r"scene depth encoding|SAM3's mask is \S+ px",
            lambda m: ("Scene camera mismatch.", None),
        ),
        (
            r"cuRobo refused microwave(?: door)? obstacles|update_scene",
            lambda m: ("Planner scene failed.", None),
        ),
        (
            r"can't save \S+ in",
            lambda m: ("Could not save state.", None),
        ),
        (
            r"take-out home failed: (.*)",
            lambda m: (f"Could not move to start: {why(m[1])}", todo(m[1])),
        ),
        (
            r"take-out approach: cuRobo refused: (.*)",
            lambda m: (f"Can't reach {at['opening']}: {why(m[1])}", at["ahead"]),
        ),
        (
            r"pre-grasp is ([\d.]+) cm / ([\d.]+) deg off target",
            lambda m: ("Could not align with container.", at["ahead"]),
        ),
        (
            r"the line in ends ([\d.]+) cm / ([\d.]+) deg off the grasp|the arm can't go straight (\d+) cm of (\d+)|"
            r"can't go straight down",
            lambda m: ("Can't reach straight in.", at["nearer"]),
        ),
        (
            r"cuRobo exit turns the held container ([\d.]+) deg",
            lambda m: ("Exit path would tip container.", None),
        ),
        (
            r"cuRobo exit|exit: trajectory|retreat endpoint",
            lambda m: (f"No clear path {at['out']}.", at["ahead"]),
        ),
        (
            r"nothing passed: (.*)",
            lambda m: ("No clear path into microwave.", "Adjust chair and try again."),
        ),
        (
            r"the arm is ([\d.]+) deg from where the plan starts",
            lambda m: ("Arm moved before start.", None),
        ),
        # after the arm started
        (
            r"driver did not take the approach",
            lambda m: ("Arm fault.", "Clear fault and try again."),
        ),
        (
            r"the hand is ([\d.]+) cm / ([\d.]+) deg from the target -- not lowering",
            lambda m: ("Missed target — didn't lower.", None),
        ),
        (
            r"went down (\d+) cm without stopping on anything",
            lambda m: ("No turntable contact — holding.", None),
        ),
        (
            r"(\d+) cm above where the bottom meets the table -- it hit something else",
            lambda m: (f"Hit obstacle {m[1]} cm up — holding.", None),
        ),
        (
            r"the gripper only opened to ([\d.]+)",
            lambda m: ("Gripper didn't open fully.", None),
        ),
        (
            r"the gripper only closed to ([\d.]+)",
            lambda m: ("Missed rim — arm stopped.", None),
        ),
        (
            r"the fingers are still moving",
            lambda m: ("Gripper still moving — stopped.", None),
        ),
        (
            r"([\d.]+) cm off the grasp",
            lambda m: ("Missed grasp point — stopped.", None),
        ),
        (
            r"impedance hold (?:at the start )?ended ?(.*)|not still in impedance",
            lambda m: ("Arm didn't settle — stopped.", None),
        ),
        (
            r"the back-out ended ([\d.]+) cm from its planned end",
            lambda m: ("Back-out stopped short.", None),
        ),
        (
            r"(?:the tilt|the approach|cuRobo approach|cuRobo exit|[\w -]+) (?:failed|did not complete) \((.*)\)",
            lambda m: (f"Arm stopped: {why(m[1])}", todo(m[1])),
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
    return W.failure_text(what, "", todo)


def unexpected(error, hand=""):
    """A failure that isn't one of the action's own (an arm error such as the e-stop, or a bug)."""
    what, todo = W.explain(f"{type(error).__name__}: {error}")
    return W.failure_text(what, hand, todo)


def disabled(title):
    return f"{title} disabled (arm motion off)."


def fridge_unmodeled(title):
    return f"{title} disabled (fridge unmodeled)."
