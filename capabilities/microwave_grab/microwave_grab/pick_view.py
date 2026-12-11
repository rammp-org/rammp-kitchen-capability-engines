"""Manual Pick From Microwave, while the driver lines the open fingers up with the brim: the wrist camera's feed on the
UI (ramms_ui_tools' overlay feed), with a title and the next move in words. Nothing is measured from it."""

from contextlib import contextmanager

from ramms_ui_tools.render import Overlay

FEED_HZ = 15.0
TITLE = "Line up the fingers"
HINTS = ("Drive until the rim is between the fingers", "then tap Grab")


@contextmanager
def wrist_feed(engine, ctx, ui, topic, log):
    """The wrist camera on the UI's overlay while the block runs; taken down after, whatever the block raises. A feed
    that can't start is logged and skipped: the question still runs."""
    from ramms_ui_tools import ros as uiros

    feed = None
    try:
        feed = uiros.overlay_feed(ctx, hz=FEED_HZ, logger=engine.get_logger())
        uiros.subscribe_camera(engine, feed, topic)
        feed.set_overlay(Overlay(title=TITLE, hints=HINTS))
        feed.start()
        ui.show_overlay()
    except Exception as error:  # noqa: BLE001 -- only the picture is lost
        log(f"wrist feed: not shown ({error!r})")
    try:
        yield
    finally:
        if feed is not None:
            try:
                feed.stop()
            finally:
                ui.hide_overlay()
