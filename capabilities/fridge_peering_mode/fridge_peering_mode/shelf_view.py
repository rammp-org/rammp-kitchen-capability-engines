"""Shelf view, one run: scan, then the user steps between the items with the joystick, then grab or
exit (docs/shelf_view.md has the user flow and the requirements R1-R6).

    scan      Views.scan(): the arm takes the wrist camera in front of the fridge and finds every
              item. Nothing found: "Nothing to grab in the fridge", then exit.
    rows      the items grouped into rows (rows.py); Views.prepare() readies every row's view
              right away, so a step to another row is quick (R1). A row that can't be shown is
              dropped ("Can't reach the bottom row"). The first row shown is the one closest to the
              arm's base, with its middle item selected.
    navigate  a flick left / right moves the selection in the row; up / down moves to the next
              row (Views.show_row: the view changes). A tap on an item's box on the feed selects
              it (Io.tapped, the item's id; optional: an Io without it has no taps). Views.view()
              is the part of which image is shown for the row and the selected item. Pushing
              toward a side with no next item starts the exit countdown; held exit_hold_s, it
              exits. Each row reached may be
              re-detected (Views.start_redetect); items gone are dropped, a neighbour selected,
              and a row that empties disappears.
    grab      the panel's Grab: Views.grab() moves the camera level and centred on the selected
              item; the run ends there, the arm holding (the drinking task's grab starts from it).
              No plan to it: "Can't reach the cup", nothing moved, and the user chooses again.
    exit      an edge held, the panel's Exit, or nothing to grab: Views.home() (the home preset),
              then once the stick has been centred centred_s, Io.hand_back() releases the base and
              hands driving back (R5).
    stop      the panel's Stop, a cancel, an e-stop or losing the base: Io.checkpoint() or a move
              raises, or Io.base_lost() says so (SessionError base_not_shared). The arm holds where
              it is and driving is NOT handed back: that is the caller's finally.

The Views behind the rows is one interface: (b) a digital pan within the scan's wrist image(s),
the arm still (arm_views.PanViews, the default: view() gives the image and the crop), or (a) an arm
move per row (arm_views.ArmViews: view() gives none, the feed is the live camera). What the user
sees goes out as a Screen through Io.show(): the feed draws it on the wrist image (annotate.py),
the panel shows its sentence and buttons. Progress goes to the orchestrator at least every
progress_s (R6).

Pure: the views and the io are passed in (fakes in the tests). No ROS.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import rows as rw
from .annotate import row_title
from .gestures import Centred, GestureParams, StickInput
from .items import missing
from .shelf_grab import ROUTES, cup_as_can_why, route_of

# phases (the Screen's and progress()'s)
SCANNING, MOVING, CHOOSING, GRABBING, EXITING, LET_GO = (
    "scanning",
    "moving",
    "choosing",
    "grabbing",
    "exiting",
    "let_go",
)
GRAB, EXIT = "grab", "exit"  # the panel's buttons (with Stop, which cancels)
# after a grab refused or failed at the item's pre-look, the arm holding there (pipeline.py); PICK:
# several of the item's class where it should be, numbered on the live feed (recovery.py)
RETRY, ADJUST, BACK_OUT, PICK = "retry", "adjust", "back_out", "pick"
CONTINUE = "continue"  # user confirmed wall/ceiling risk is safe to continue anyway (pipeline.py)
CARRY = "carry"  # an item in the fingers after a failure: carry it home (pipeline.py)
# nothing found: the arm holds at the look (reviewer 12-09: going home lost the look); TILT is
# offered when the views can tilt the camera (Views.tilt, optional)
NOTHING_HELD, TILT = "nothing", "tilt"
NOTHING_TRIES = 2  # Retry / Tilt scan again at most this many times, then only Exit


def grabbable(item) -> bool:
    """False for an item whose class has a grab its look rules out (shelf_grab.route_of: a cup
    without the blue handle, wider than the can's grab): no Grab button, a Grab press ignored."""
    return ROUTES.get(item.cls) is None or route_of(item) is not None


NOTHING = "Nothing to grab in the fridge"
GRAB_PLANNED = "Grab planned (arm not moved in this test build)"
LET_GO_TEXT = "Let go of the joystick to drive"
CHOOSE_TEXT = (
    "Choose an item with the joystick, then press Grab. Hold the joystick at an end to exit."
)


class SessionError(Exception):
    """Shelf view could not go on; the arm holds where it is. `code` is the action's error code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Screen:
    """What the user sees now: the feed draws it on the wrist image, the panel shows `panel`."""

    phase: str
    items: tuple = ()  # the shown row's items (boxed on the feed)
    selected: str | None = None  # the selected item's id
    title: str = ""  # "Row 1 of 2"
    hints: tuple = ()
    message: str = ""  # a banner on the feed
    countdown: tuple | None = None  # (direction, fraction) of the exit countdown
    still: object = None  # (b) digital pan: the stored wrist image shown (None: the live one)
    crop: tuple | None = None  # (b) digital pan: the part of the image shown
    buttons: tuple = ()  # the panel's buttons besides Stop
    panel: str = ""  # the panel's sentence
    progress: float | None = None  # the panel's progress bar, 0-1 (None: no bar)
    labels: tuple = ()  # ((item_id, label), ...): a box's label instead of its grab's ("1", "2")


@dataclass
class Settings:
    row_gap_m: float = 0.08
    gestures: GestureParams = field(default_factory=GestureParams)
    loop_s: float = 1.0 / 30.0  # the joystick's rate
    progress_s: float = 5.0  # progress at least this often (R6: the orchestrator's 120 s)
    note_s: float = 3.0  # a note ("Can't reach the bottom row") stays on the feed this long
    refusal_s: float = 5.0  # a refused grab's reason stays on the feed and the panel this long
    redetect: bool = True  # re-detect each row reached and drop the items gone
    match_m: float = 0.06  # a re-detected item within this of a known one is that one
    arm_point: tuple = (0.0, 0.0, 0.0)  # the arm's base in S: the first row is the closest to it
    # exit: no joystick sample this long while waiting for it to be centred -> driving is not
    # handed back (the base is left IDLE; the user re-enables it from the HMI)
    no_stick_s: float = 5.0


class ShelfView:
    """One run. `views`: Views (moves_arm, scan, prepare, show_row, view, start_redetect,
    take_redetect, grab, home); `io`: Io (now, sleep, checkpoint, progress, stick, button,
    base_lost, show, info, warn, hand_back; tapped, optional)."""

    def __init__(self, views, io, settings: Settings | None = None):
        self.views, self.io = views, io
        self.s = settings or Settings()
        self.stick = StickInput(self.s.gestures)
        self.shelf = None
        self._t0 = None
        self._last_progress = -1e9
        self._phase = SCANNING
        self._note, self._note_until = "", 0.0
        self.metrics = {"scan_s": None, "first_row_s": None, "row_moves": [], "dropped": []}

    # ------------------------------------------------------------------ the run

    def run(self) -> dict:
        io = self.io
        self._t0 = io.now()
        self._show(SCANNING, panel="Scanning the fridge. The arm is moving.")
        self._progress(SCANNING, 0.0, "scanning the fridge", force=True)
        found = list(self.views.scan())
        self.metrics["scan_s"] = round(io.now() - self._t0, 2)
        io.info(f"shelf view: scan found {len(found)} item(s) in {self.metrics['scan_s']} s")
        for it in found:
            if why := cup_as_can_why(it):
                io.info(f"shelf view: {it.item_id}: no grab: {why}")
        if not found:
            found = self._nothing()
            if not found:
                return self._exit("nothing_found", NOTHING)
        rows = rw.group_rows(found, self.s.row_gap_m)
        order = sorted(range(len(rows)), key=lambda k: _dist(rows[k].centroid(), self.s.arm_point))
        self._progress(SCANNING, 50.0, f"{len(found)} item(s) found: planning the views")
        why_not = self.views.prepare(rows, [rows[k].row_id for k in order])
        reachable = [r for r in rows if not why_not.get(r.row_id)]
        for k, r in enumerate(rows):
            if why_not.get(r.row_id):
                name = rw.row_name(k, len(rows))
                io.warn(f"shelf view: the {name} row can't be shown: {why_not[r.row_id]}")
                self.metrics["dropped"].append(name)
                self._set_note(f"Can't reach the {name} row")
        if not reachable:
            return self._exit("unreachable", "Can't reach any item in the fridge")
        first = min(
            range(len(reachable)), key=lambda k: _dist(reachable[k].centroid(), self.s.arm_point)
        )
        self.shelf = rw.Shelf(reachable, first)
        self._go_row(None)
        self.metrics["first_row_s"] = round(io.now() - self._t0, 2)
        self._show(CHOOSING)
        self._progress(CHOOSING, 100.0, self._where(), force=True)
        io.info(f"shelf view: first row shown {self.metrics['first_row_s']} s after the start")
        return self._navigate()

    def _nothing(self) -> list:
        """Nothing found: the arm holds at the look, the live feed on; Retry scans again, Tilt
        (when the views have tilt()) tilts the camera and scans, each NOTHING_TRIES times at most;
        Exit, or the stick held to a side, exits. -> the items a scan found, or [] (exit)."""
        io, views = self.io, self.views
        can_tilt = callable(getattr(views, "tilt", None))
        tries = 0
        while True:
            left = tries < NOTHING_TRIES
            buttons = ((RETRY, TILT) if can_tilt else (RETRY,)) if left else ()
            ask = ["Retry looks again", "Tilt looks lower"][: len(buttons)]
            panel = f"{NOTHING}. " + (", ".join(ask) + " or " if ask else "") + "Exit."
            io.info(f"shelf view: nothing found: the arm holds at the look ({tries} rescans)")
            self.stick.disarm()
            k, choice = 0, None
            while choice is None:
                io.checkpoint()
                self._check_base()
                now = io.now()
                self._progress(NOTHING_HELD, 0.0, "nothing found: Retry or Exit")
                if k % 4 == 0:
                    cd = self.stick.countdown(now)
                    io.show(Screen(NOTHING_HELD, message=NOTHING, buttons=(*buttons, EXIT),
                                   hints=("hold < or > to exit",), countdown=cd,
                                   panel=panel))  # fmt: skip
                k += 1
                b = io.button()
                if b in buttons or b == EXIT:
                    choice = b
                    break
                ev = self.stick.update(io.stick(), now, lambda d: False)
                if ev is not None and ev.kind == "exit":
                    choice = EXIT
                    break
                io.sleep(self.s.loop_s)
            if choice == EXIT:
                return []
            tries += 1
            io.info(f"shelf view: nothing found: {choice}")
            self._show(SCANNING, panel="Scanning the fridge again.")
            if choice == TILT:
                views.tilt()
            found = list(views.scan())
            io.info(f"shelf view: {choice}: {len(found)} item(s)")
            if found:
                return found

    def _navigate(self) -> dict:
        io, s = self.io, self.s
        self.stick.disarm()  # a stick already held (driving up to the fridge) must not fire
        while True:
            io.checkpoint()
            self._check_base()
            now = io.now()
            self._progress(CHOOSING, 100.0, self._where())
            got = self.views.take_redetect() if s.redetect else None
            if got is not None and self._redetected(*got):
                return self._exit("nothing_left", NOTHING)
            button = io.button()
            if (
                button == GRAB
                and grabbable(self.shelf.selected)
                and (out := self._grab()) is not None
            ):
                return out
            if button == EXIT:
                return self._exit("exit_button")
            tapped = io.tapped() if hasattr(io, "tapped") else None
            if tapped is not None and tapped != self.shelf.selected.item_id:
                row_changed = self.shelf.select(tapped)
                if row_changed is not None:
                    io.info(f"shelf view: tap -> {tapped}")
                    self.stick.disarm()  # a stick held while tapping must not step off it
                    if row_changed:
                        self._go_row(now)
            event = self.stick.update(io.stick(), now, self.shelf.can_step)
            if event is not None and event.kind == "exit":
                io.info(f"shelf view: held {event.direction} past the last item: exit")
                return self._exit(f"edge_{event.direction}")
            if event is not None:  # a step
                row_changed = self.shelf.step(event.direction)
                io.info(
                    f"shelf view: {event.direction} -> {self.shelf.selected.item_id}"
                    + (
                        f" (row {self.shelf.row + 1} of {len(self.shelf.rows)})"
                        if row_changed
                        else ""
                    )
                )
                if row_changed:
                    self._go_row(now)
            self._show(CHOOSING)
            io.sleep(s.loop_s)

    def _go_row(self, flicked_at) -> None:
        """Show the selected row: the view changes (the arm moves, in (a))."""
        row = self.shelf.current
        if self.views.moves_arm:
            self._show(MOVING, panel="Moving the camera to the next row.")
            self._progress(MOVING, 0.0, "moving the camera", force=True)
        called = self.io.now()
        started = self.views.show_row(row.row_id)
        if flicked_at is not None and started is not None:
            self.metrics["row_moves"].append(round(called - flicked_at + started, 3))
        self.stick.disarm()
        if self.s.redetect:
            self.views.start_redetect(row)

    def _redetected(self, row_id, seen) -> bool:
        """Drop the shown row's items a re-detect did not see. True when nothing is left."""
        if self.shelf.current.row_id != row_id:
            return False  # an old answer: the view has changed since
        gone = missing(self.shelf.current.items, seen, self.s.match_m)
        if not gone:
            return False
        self.io.warn(f"shelf view: {', '.join(gone)} not seen again: dropped")
        changed = self.shelf.remove(gone)
        if self.shelf.empty:
            return True
        if changed:
            self._go_row(None)
        return False

    def _grab(self) -> dict:
        item = self.shelf.selected
        self.io.info(f"shelf view: grab {item.item_id}")
        text = (
            f"Moving in front of the {item.cls}."
            if getattr(self.views, "grab_execute", True)
            else f"Planning the grab of the {item.cls}."
        )
        self._show(GRABBING, message=text, panel=text)
        self._progress(GRABBING, 0.0, f"to {item.item_id}", force=True)
        pose = self.views.grab(item)
        if pose is not None and pose.get("ended") == "exit":  # approach: exit after backing out
            return self._exit(pose.get("why", "approach_exit"))
        if pose is not None and pose.get("ended") == "back":  # approach: pulled back to the start
            note = getattr(self.views, "grab_note", "")
            if note:  # backed out after a refusal: why, for a few seconds
                self._set_note(note, self.s.refusal_s)
            self._show(CHOOSING)
            self._progress(CHOOSING, 100.0, self._where(), force=True)
            return None
        if pose is None:  # no plan to it: nothing moved, choose again
            why = getattr(self.views, "grab_why", "") or "no plan to it"
            self.io.warn(f"shelf view: {item.item_id} not grabbed, nothing moved: {why}")
            self._set_note(
                getattr(self.views, "grab_note", "") or f"Can't reach the {item.cls}",
                self.s.refusal_s,
            )
            self._show(CHOOSING)
            self._progress(CHOOSING, 100.0, self._where(), force=True)
            return None
        if pose.get("home_after"):  # approach: grabbed and backed out; home, then hand back
            # carried: the retreat's carry already took the arm home, the item level
            out = self._exit("grabbed", f"Got the {item.cls}", home=not pose.get("carried"))
            out.update(ended="grab", why="grab", selected_item=item.to_dict(), grab=pose)
            return out
        if pose.get("executed") is False:  # grab_execute false: planned only, the arm stays
            self._show(GRABBING, message=GRAB_PLANNED, panel=GRAB_PLANNED)
            self._progress(
                GRABBING, 100.0, f"grab of {item.item_id} planned, not moved", force=True
            )
        else:
            self._progress(GRABBING, 100.0, f"in front of {item.item_id}", force=True)
        return self._result("grab", "grab", selected_item=item.to_dict(), grab=pose)

    def _exit(self, why: str, message: str = "", home: bool = True) -> dict:
        io = self.io
        io.info(
            f"shelf view: exit ({why}): " + ("the arm goes home" if home else "the arm is home")
        )
        if home:
            panel = (f"{message}. " if message else "") + "Going home: the arm is moving."
            self._show(EXITING, message=message or "Going home", panel=panel)
            self._progress(EXITING, 0.0, f"exit ({why}): home", force=True)
            self.views.home()
        # R5: the MIB drives at once on ENABLE, whatever the stick says
        centred = Centred(self.s.gestures)
        self._progress(LET_GO, 0.0, "waiting for the stick to be centred", force=True)
        last_sample = io.now()
        while True:
            sample, now = io.stick(), io.now()
            if centred.update(sample, now):
                break
            if sample is not None:
                last_sample = now
            elif now - last_sample > self.s.no_stick_s:
                io.warn(
                    f"shelf view: no joystick for {self.s.no_stick_s:g} s: driving NOT "
                    f"handed back (re-enable it from the HMI)"
                )
                return self._result("exit", why, driving="no joystick: left IDLE")
            io.checkpoint()
            self._check_base()
            self._progress(LET_GO, 0.0, "waiting for the stick to be centred")
            self._show(LET_GO, message=LET_GO_TEXT, panel=LET_GO_TEXT + ".")
            io.sleep(self.s.loop_s)
        driving = io.hand_back()
        if driving:
            io.checkpoint()  # a cancel during the hand-back is a Stop, not an exit
        io.info(
            "shelf view: driving handed back"
            if not driving
            else f"shelf view: driving NOT handed back: {driving}"
        )
        return self._result("exit", why, driving="enabled" if not driving else driving)

    # ------------------------------------------------------------------ helpers

    def _where(self) -> str:
        """The progress message while choosing: the row shown and the selected item."""
        sh = self.shelf
        return f"row {sh.row + 1} of {len(sh.rows)} shown, {sh.selected.item_id} selected"

    def _check_base(self) -> None:
        why = self.io.base_lost()
        if why:
            raise SessionError("base_not_shared", f"{why} -- the arm holds where it is")

    def _progress(self, phase, pct, message, force=False) -> None:
        now = self.io.now()
        if force or phase != self._phase or now - self._last_progress >= self.s.progress_s:
            self._last_progress, self._phase = now, phase
            self.io.progress(phase, pct, message)

    def _set_note(self, text: str, seconds: float | None = None) -> None:
        """`text` on the feed (and, choosing, the panel) for `seconds` (note_s)."""
        self._note = text
        self._note_until = self.io.now() + (self.s.note_s if seconds is None else seconds)

    def _show(self, phase: str, message: str = "", panel: str = "") -> None:
        note = self._note if self._note and self.io.now() < self._note_until else ""
        if not message and note:
            message = note
        sh = self.shelf
        if sh is None or sh.empty or phase in (SCANNING, EXITING, LET_GO):
            self.io.show(Screen(phase, message=message, panel=panel or message))
            return
        row = sh.current
        hints = []
        if len(row.items) > 1:
            hints.append("< > item")
        if len(sh.rows) > 1:
            hints.append("^ v row")
        hints.append("hold at an end to exit")
        still, crop = (
            self.views.view(row, sh.selected) if phase in (CHOOSING, MOVING) else (None, None)
        )
        self.io.show(
            Screen(
                phase,
                items=tuple(row.items),
                selected=sh.selected.item_id,
                title=row_title(sh.row, len(sh.rows)),
                hints=tuple(hints) if phase == CHOOSING else (),
                message=message,
                countdown=self.stick.countdown(self.io.now()) if phase == CHOOSING else None,
                still=still,
                crop=crop,
                buttons=(
                    ((GRAB, EXIT) if grabbable(sh.selected) else (EXIT,))
                    if phase == CHOOSING
                    else ()
                ),
                panel=panel or ((note or CHOOSE_TEXT) if phase == CHOOSING else message),
            )
        )

    def _result(self, ended: str, why: str, **extra) -> dict:
        sh = self.shelf
        out = {
            "ended": ended,
            "why": why,
            "rows": 0 if sh is None or sh.empty else len(sh.rows),
            "items": 0 if sh is None or sh.empty else len(sh.items()),
            "seconds": round(self.io.now() - self._t0, 2),
            **self.metrics,
        }
        out.update(extra)
        return out


def _dist(a, b) -> float:
    return float(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b, strict=True)) ** 0.5)
