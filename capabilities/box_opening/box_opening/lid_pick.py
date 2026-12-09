"""The engine's side of the lid map (tasks/lid_map): the user picks where the lid goes.

The run, with the lid at its holding pose, asks with {"pick": ...} (lid_map.pick_request): the map it plans from,
the scene camera's colour and depth topics with the intrinsics and pose (the arm's frame) the run itself uses, the
lid's radius, and the spots that can't be picked and why (the open container's no-land circle, the spots tried).
Here, for as long as the user picks: those two topics are subscribed (this action only), each new frame becomes the
picture (map_picker.look, render) on the UI's overlay feed, a tap snaps to the nearest spot the lid can be set down
at and shows the lid's outline there, and "Put the lid here" answers with it (checked on the newest frame first).
"Put the lid back" answers None, as does no answer in `timeout_s`; Stop cancels the action (RunUI), and the run,
the arm at rest holding the lid, stops there.
"""

import threading
import time

import numpy as np
from map_picker import (
    SpotMap,
    crop_box,
    depth_metres,
    image_msg_fields,
    look,
    render,
    rgb_array,
    tap_xy,
    tapped,
)

PICK_HZ = 3.0  # the live picture's refresh rate
PLACE = {"button_id": "lid_here", "label": "Put the lid here"}
BACK = {"button_id": "lid_back", "label": "Put the lid back"}
LOOKING = "Looking at the table with the scene camera."
PICK = (
    "Tap where the lid goes: the bright part of the table is where the arm can put it down. Then press Put the lid "
    "here."
)
TAPPED = "The yellow circle is where the lid will go. Press Put the lid here, or tap somewhere else in the bright part."
TAP_FIRST = "Tap the bright part of the table first. "
GONE = "The camera no longer sees the table there. Tap another spot in the bright part. "
AGAIN = "The lid didn't go down there: %s. "


def blocked_array(n, by_why):
    """Per spot, why it can't be picked ("" where it can), from the run's {why: [spot indices]}."""
    out = np.full(n, "", dtype=object)
    for why, idx in (by_why or {}).items():
        idx = np.asarray([int(i) for i in idx], int)
        out[idx[(idx >= 0) & (idx < n)]] = str(why)
    return out


class Overlay:
    """The picture on this run's overlay feed (RunUI.publish_overlay_image), sent again every second while it is up
    (the UI shows a feed, not one picture), hidden by close(). With no UI session it does nothing."""

    def __init__(self, run_ui, image_type):
        self._ui, self._type = run_ui, image_type
        self._msg, self._quit, self._thread = None, threading.Event(), None

    def show(self, image):
        self._msg = self._type(**image_msg_fields(image))
        if not self._ui.publish_overlay_image(self._msg) or self._thread is not None:
            return
        self._ui.show_overlay()
        self._thread = threading.Thread(target=self._resend, daemon=True)
        self._thread.start()

    def _resend(self):
        while not self._quit.wait(1.0):
            self._ui.publish_overlay_image(self._msg)

    def close(self):
        if self._thread is None:
            return
        self._quit.set()
        self._thread.join(2.0)
        self._ui.hide_overlay()


class Frames:
    """The newest colour and depth frames of the scene camera's two topics, subscribed for this action only
    (engine.create_action_subscription)."""

    def __init__(self, engine, color_topic, depth_topic):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image

        self._lock = threading.Lock()
        self.color = self.depth = None
        engine.create_action_subscription(Image, color_topic, self._set("color"), qos_profile_sensor_data)
        engine.create_action_subscription(Image, depth_topic, self._set("depth"), qos_profile_sensor_data)

    def _set(self, name):
        def store(msg):
            with self._lock:
                setattr(self, name, msg)

        return store

    def newest(self):
        """(colour message, depth message), either None until it has come."""
        with self._lock:
            return self.color, self.depth


def _stamp(msg):
    return msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec


def pick(engine, run_ui, asked, timeout_s, log):
    """The user's pick on the lid map the run asked about (`asked`: the {"pick": ...} message's body): the spot's
    index, or None (Put the lid back, or no answer in `timeout_s`). Raises (Cancelled) on Stop. Every decision is
    logged; a map that isn't the run's, or a picture that can't be made, says so and returns None (the lid goes
    back on the box: the run's own last resort)."""
    from sensor_msgs.msg import Image

    try:
        smap = SpotMap(asked["map"])
    except (OSError, ValueError, KeyError) as e:
        log.error(f"lid map: {asked.get('map')!r} can't be read here ({e}): no spot picked, the lid goes back")
        return None
    if smap.id != asked.get("map_id"):
        log.error(f"lid map: {smap.path} isn't the map the run plans from (id {smap.id}): no spot picked")
        return None
    blocked = blocked_array(len(smap.x), asked.get("blocked"))
    K, T = np.asarray(asked["K"], float), np.asarray(asked["T"], float)
    lid_r = float(asked["lid_r"])
    frames = Frames(engine, asked["color"], asked["depth"])
    lock = threading.Lock()
    st = dict(view=None, box=None, k=None, bad=None, problem=None)
    overlay = Overlay(run_ui, Image)
    quit_ = threading.Event()
    again = asked.get("again")
    note = (AGAIN % again) if again else ""

    def show():  # with `lock` held
        v, box = st["view"], st["box"]
        if v is None or box is None:
            return
        if st["k"] is not None and not v.pick[st["k"]]:
            st["k"] = None  # something now stands there
        ring = (smap.x[st["k"]], smap.y[st["k"]]) if st["k"] is not None else st["bad"]
        overlay.show(render(smap, v, box, lid_r, ring=ring, ring_ok=st["k"] is not None))

    def frame(last):
        color, depth = frames.newest()
        if color is None or depth is None or (last is not None and _stamp(depth) <= last):
            return None
        rgb, d = rgb_array(color), depth_metres(depth)
        if rgb.shape[:2] != d.shape:
            raise ValueError(
                f"the scene camera's colour is {rgb.shape[1]}x{rgb.shape[0]} and its depth {d.shape[1]}x{d.shape[0]}:"
                f" the picker needs depth aligned to the colour image ({asked['depth']})"
            )
        return look(smap, d, K, T, lid_r, rgb=rgb, stamp=_stamp(depth), blocked=blocked)

    def take(view):
        with lock:
            st["view"] = view
            if st["box"] is None:
                st["box"] = (
                    crop_box(smap, view, lid_r)
                    if view.plane is not None
                    else (0.0, 0.0, float(view.size[0]), float(view.size[1]))
                )
            show()
            changed = view.problem != st["problem"]
            st["problem"] = view.problem
        if changed and view.problem:
            log.info(f"lid map picker: {view.problem}")
        return changed

    def message():
        if st["problem"]:
            return f"The arm can't put the lid on the table now: {st['problem']}. Press Put the lid back."
        return TAPPED if st["k"] is not None else PICK

    def refresh():
        last, period = None, 1.0 / PICK_HZ
        while not quit_.is_set():
            t0 = time.monotonic()
            try:
                view = frame(last)
            except Exception as e:  # the picture can't be made: nothing can be picked
                log.error(f"lid map picker: the live picture stopped ({type(e).__name__}: {e})")
                with lock:
                    st["problem"] = f"the live picture stopped ({e})"
                    if st["view"] is not None:
                        st["view"].problem = st["problem"]
                run_ui.select_object(None, message=message())
                return
            if view is not None:
                last = view.stamp
                if take(view):
                    run_ui.select_object(None, message=message())
            quit_.wait(max(0.0, period - (time.monotonic() - t0)))

    def on_image_tap(event):
        with lock:
            v, box = st["view"], st["box"]
            if v is None or v.plane is None or box is None:
                return
            k, why = tapped(smap, v, box, event, blocked=blocked)
            if k is None:
                xy, _ = tap_xy(v, box, event)
                st["k"], st["bad"] = None, xy
                show()
                text = f"{why[:1].upper()}{why[1:]}. Tap inside the bright part of the table."
            else:
                st["k"], st["bad"] = k, None
                show()
                text = TAPPED
        log.info(
            f"lid map picker: tap {event.get('tap_point')} on {event.get('stream_id')}: "
            + (f"spot {k} at [{smap.x[k]:.3f}, {smap.y[k]:.3f}]" if k is not None else why)
        )
        run_ui.select_object(None, message=text)

    run_ui.moving(LOOKING)
    thread = threading.Thread(target=refresh, daemon=True)
    thread.start()
    deadline = time.monotonic() + float(timeout_s)
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                log.warning(f"lid map picker: no spot picked in {timeout_s:.0f} s: the lid goes back on the box")
                return None
            answer = run_ui.ask(f"{note}{message()}", [PLACE, BACK], timeout_s=left, on_image_tap=on_image_tap)
            note = ""
            if answer is None:
                log.warning("lid map picker: no answer (or no UI): the lid goes back on the box")
                return None
            if answer == BACK["button_id"]:
                log.info("lid map picker: the user asked for the lid back on the box")
                return None
            with lock:
                k, v = st["k"], st["view"]
                ok = k is not None and v is not None and not v.problem and bool(v.pick[k])
            if k is None:
                note = TAP_FIRST
                continue
            if not ok:
                note = GONE
                continue
            log.info(f"lid map picker: the lid goes to spot {k} at [{smap.x[k]:.3f}, {smap.y[k]:.3f}]")
            return int(k)
    finally:
        quit_.set()
        thread.join(2.0)
        overlay.close()
