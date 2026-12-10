"""What the two buttons show, from the engines' /<id>/status messages. No ROS here."""

import json

ENGINE = "/go_home/status"
STALE_S = 3.0  # engines say their state at 1 Hz
GRIP_STALE_S = 1.0
OPEN_AT = 0.10  # the gripper counts as open at or below this (0 open .. 1 closed)


def button_states(heard, grip, now):
    """(Home's, the gripper's). `heard`: topic -> (text, when); `grip`: (position, when) or None.

    Home: "ready", "moving" (it is Stop) or "off". The gripper's: "open" or "close", which is
    what a tap does now, "busy" or "off". Off: dimmed, a tap does nothing."""
    said = {}
    for topic, (text, when) in heard.items():
        try:
            status = json.loads(text)
        except ValueError:
            continue
        if isinstance(status, dict) and now - when <= STALE_S:
            said[topic] = status
    running = {t for t, s in said.items() if s.get("state") in ("executing", "paused")}
    if ENGINE in running:
        home = said[ENGINE].get("action") == "home"
        return ("moving", "off") if home else ("off", "busy")
    if running or not said.get(ENGINE, {}).get("registered"):
        return "off", "off"
    if grip is None or now - grip[1] > GRIP_STALE_S:
        return "ready", "off"
    return "ready", "close" if grip[0] <= OPEN_AT else "open"
