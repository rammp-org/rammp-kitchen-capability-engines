"""close_base's words and cues for the chair's planning view (door_common.ui_view, the node's `ui_planning_view`), as
the fridge open's (ui_view.py): while close_base looks and plans, the UI's camera overlay is the live scene camera with
every route it checks drawn on it (the reach round the door's free edge, then the push line) and a "From above" card,
until the arm starts to move. close_base says its steps ("close_base: ...", base_close.run) and hands the view its look
(view_door) and each route (route_points): with the container in the hand, each turn of the hand is an option.

The shared view's words are the open's in two places, set here for the close: the card's steps (Look, Plan, Close) and
the pill while it looks (the door, not the handle)."""

import re
from dataclasses import replace

from door_common.ui_view import Script, UiView

LOOKING_STAGE, PLANNING_STAGE, REACHING_STAGE = 1, 3, 6
STAGES = (
    (LOOKING_STAGE, r"^close_base: looking"),
    (PLANNING_STAGE, r"^close_base: planning"),
    (REACHING_STAGE, r"^close_base: reaching round"),
    (7, r"^close_base: pushing"),
    (8, r"^close_base: moving the arm back"),
)
STEPS_CARD = ("Look", "Plan", "Close")
LOOKING_PILL = "Looking at the door"


def steps(holding):
    """The panel's text, phase and percent at each stage; holding: with the container in the hand."""
    still = "The arm is holding still."
    held = " with the container in the hand" if holding else ""
    moving = "The arm and the wheelchair are moving."
    return {
        LOOKING_STAGE: (f"Looking at the open fridge door. {still}", "Looking", 10.0),
        PLANNING_STAGE: (
            f"Found the door. Working out a safe way round it{held} (checking option {{n}}). {still}",
            "Planning",
            25.0,
        ),
        REACHING_STAGE: (f"Reaching round the fridge door{held}.", "Reaching", 45.0),
        7: (f"Pushing the fridge door shut{held}. {moving}", "Closing", 65.0),
        8: ("Moving the arm back.", "Moving away", 90.0),
    }


def script(holding=False):
    """close_base's Script."""

    def door_line(det):
        return det["hinge"], det["handle"]  # the door as the look saw it: its hinge side to its free edge

    return Script(
        stages=STAGES,
        steps=steps(holding),
        planning=(PLANNING_STAGE,),
        planned=(
            "Found a way round the door. The arm is about to move.",
            "Planning",
            40.0,
        ),
        hide_at=REACHING_STAGE,
        refused=re.compile(r"^close_base: option \d+ declined"),
        chosen=re.compile(r"^close_base: plan: "),
        door_line=door_line,
    )


class CloseView(UiView):
    """The shared view with the close's words on the card and the pill. `taps`: the press's SceneTaps, for the live
    feed's image and camera info (one subscription each for every try in the press); None: the view subscribes."""

    def __init__(self, *args, taps=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._taps = taps

    def _start_feed(self):
        if self._taps is None:
            return super()._start_feed()
        if self._feed is not None or self._engine is None or self._get_camera is None:
            return None
        from door_common.ui_view import FEED_HZ
        from ramms_ui_tools import ros as uiros

        cam = self._get_camera()
        self._camera = (cam.tf_buffer, cam.base_frame)
        self._taps.attach("info", self._on_info)
        feed = uiros.overlay_feed(self.ui, hz=FEED_HZ, logger=self._engine.get_logger())
        self._taps.attach("image", feed.set_source)
        feed.set_overlay(self._frame)
        feed.start()
        self._feed = feed
        return None

    def _stop_feed(self):
        feed = self._feed
        super()._stop_feed()
        if self._taps is not None and feed is not None:
            self._taps.detach("image", feed.set_source)
            self._taps.detach("info", self._on_info)

    def overlay(self, T_cam_S=None, K=None, size=None, now=None):
        from ramms_ui_tools.progress import Checklist, WaitPill

        shown = super().overlay(T_cam_S, K, size, now)

        def close_words(layer):
            if isinstance(layer, Checklist):
                return replace(layer, steps=STEPS_CARD)
            if isinstance(layer, WaitPill) and layer.text.startswith("Looking for the handle"):
                return replace(layer, text=LOOKING_PILL)
            return layer

        return replace(shown, layers=tuple(close_words(layer) for layer in shown.layers))


def view(ui, holding=False, log=None, taps=None):
    """close_base's planning view (`taps`: the press's SceneTaps, or None)."""
    return CloseView(ui, script(holding), log=log, taps=taps)
