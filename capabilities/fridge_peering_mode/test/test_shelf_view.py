"""shelf_view.py's state machine, driven by fake views and a fake io on a virtual clock: scan ->
navigate -> grab | exit | stop."""

from dataclasses import replace

import numpy as np
import pytest
from fridge_peering_mode import shelf_view as sv
from fridge_peering_mode.items import Item, from_front

N, A, UP = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
FRONT = dict(
    origin=np.array([0.8, 0.0, 0.3]),
    R=np.column_stack([-A, -UP, N]),
    normal=N,
    width=0.45,
    height=0.83,
    depth=0.37,
)


def item(iid, lateral, bottom, size=(0.06, 0.06, 0.1), depth=0.15):
    h = bottom + size[2] / 2
    c = from_front(FRONT, (depth + size[0] / 2, lateral, h))
    return Item(
        iid, iid.rsplit("_", 1)[0], 0.8, tuple(c), size, depth, lateral, h, bottom, (0, 0, 1, 1), 0
    )


# R3: 2 food containers and a can on the top shelf, a cup on the bottom one (closer to the arm)
FOOD1, CAN, FOOD2 = (
    item("food_1", 0.12, 0.10),
    item("can_1", 0.0, 0.11),
    item("food_2", -0.12, 0.09),
)
CUP = replace(item("cup_1", 0.05, -0.25), handle=True)  # the drinking cup (its blue handle seen)
ITEMS = [FOOD1, CAN, FOOD2, CUP]


class Cancelled(Exception):
    pass


class FakeViews:
    moves_arm = True

    def __init__(self, items=ITEMS, unreachable=None, redetects=None):
        self.items, self.unreachable = list(items), dict(unreachable or {})
        self.redetects = list(redetects or [])  # [(seen items)] answered in turn, per row shown
        self.calls, self.pending = [], None

    def scan(self):
        self.calls.append(("scan",))
        return self.items

    def prepare(self, rows, order):
        self.calls.append(("prepare", tuple(order)))
        return {r.row_id: self.unreachable.get(r.row_id, "") for r in rows}

    def show_row(self, row_id):
        self.calls.append(("show_row", row_id))
        return 0.1

    def view(self, row, selected):
        return None, None

    def start_redetect(self, row):
        if self.redetects:
            self.pending = (row.row_id, self.redetects.pop(0))

    def take_redetect(self):
        got, self.pending = self.pending, None
        return got

    def grab(self, it):
        self.calls.append(("grab", it.item_id))
        return {"camera": [0, 0, 0]}

    def home(self):
        self.calls.append(("home",))

    def rows_shown(self):
        return [c[1] for c in self.calls if c[0] == "show_row"]


class FakeIo:
    """A virtual clock (sleep advances it); the stick and buttons scripted on it."""

    def __init__(self, stick=None, buttons=(), cancel_at=None, base_lost_at=None, limit=60.0):
        self.t = 0.0
        self.stick_fn = stick or (lambda t: (0.0, 0.0))
        self.buttons = sorted(buttons)
        self.cancel_at, self.base_lost_at, self.limit = cancel_at, base_lost_at, limit
        self.screens, self.progresses, self.logs, self.handed_back = [], [], [], []

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s
        if self.t > self.limit:
            raise AssertionError(f"the run did not end by t={self.limit}")

    def checkpoint(self):
        if self.cancel_at is not None and self.t >= self.cancel_at:
            raise Cancelled()

    def progress(self, phase, pct, message):
        self.progresses.append((self.t, phase))

    def stick(self):
        return self.stick_fn(self.t)

    def button(self):
        if self.buttons and self.buttons[0][0] <= self.t:
            return self.buttons.pop(0)[1]
        return None

    def base_lost(self):
        return (
            "the base left SHARED"
            if (self.base_lost_at is not None and self.t >= self.base_lost_at)
            else ""
        )

    def show(self, screen):
        self.screens.append((self.t, screen))

    def info(self, msg):
        self.logs.append(msg)

    warn = info

    def hand_back(self):
        self.handed_back.append(self.t)
        return ""


def script(*steps):
    """A stick from [(until t, (x, y))], centred after the last."""

    def fn(t):
        for until, xy in steps:
            if t < until:
                return xy
        return (0.0, 0.0)

    return fn


def flicks(*dirs, start=1.0, every=0.5):
    """One short push per direction, every `every` s from `start`."""
    xy = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "up": (0.0, 1.0), "down": (0.0, -1.0)}
    steps, t = [], start
    for d in dirs:
        steps += [(t, (0.0, 0.0)), (t + 0.2, xy[d])]
        t += every
    return script(*steps)


def run(views=None, io=None, **settings):
    views, io = views or FakeViews(), io or FakeIo()
    out = sv.ShelfView(views, io, sv.Settings(**settings)).run()
    return out, views, io


def selected_over_time(io):
    return [s.selected for _, s in io.screens if s.phase == sv.CHOOSING]


def test_full_session_scan_navigate_every_item_grab():
    # starts on the bottom row (closest to the arm): the cup. Up -> top row (nearest across: the
    # can), left -> food_1, right, right -> food_2, then Grab
    io = FakeIo(stick=flicks("up", "left", "right", "right"), buttons=[(4.0, sv.GRAB)])
    out, views, io = run(io=io)
    assert out["ended"] == "grab" and out["selected_item"]["item_id"] == "food_2"
    assert views.rows_shown() == [1, 0]
    seen = []
    for s in selected_over_time(io):
        if not seen or seen[-1] != s:
            seen.append(s)
    assert seen == ["cup_1", "can_1", "food_1", "can_1", "food_2"]
    assert ("grab", "food_2") in views.calls and ("home",) not in views.calls
    assert io.handed_back == []  # grab ends with the joystick not driving
    assert out["rows"] == 2 and out["items"] == 4 and len(out["row_moves"]) == 1
    assert out["scan_s"] is not None and out["first_row_s"] is not None


def test_the_choosing_screen():
    io = FakeIo(buttons=[(0.5, sv.GRAB)])
    run(io=io)
    s = next(s for _, s in io.screens if s.phase == sv.CHOOSING)
    assert (
        s.title == "Row 2 of 2"
        and s.selected == "cup_1"
        and s.buttons == (sv.GRAB, sv.ADD_OBJ, sv.RESCAN, sv.EXIT)
    )
    assert "^ v row" in s.hints and "< > item" not in s.hints  # one item in that row
    assert [i.item_id for i in s.items] == ["cup_1"]
    assert io.screens[0][1].phase == sv.SCANNING


def test_a_wide_plain_cup_shows_no_grab_button_and_a_grab_press_is_ignored():
    plain = replace(CUP, handle=False, size=(0.09, 0.09, 0.1))  # wider than the can's grab
    views = FakeViews(items=[FOOD1, CAN, FOOD2, plain])
    io = FakeIo(buttons=[(0.5, sv.GRAB), (1.0, sv.EXIT)])
    run(views=views, io=io)
    s = next(s for _, s in io.screens if s.phase == sv.CHOOSING)
    assert s.selected == "cup_1" and s.buttons == (sv.ADD_OBJ, sv.RESCAN, sv.EXIT)
    assert not [c for c in views.calls if c[0] == "grab"]
    assert sv.grabbable(CUP) and sv.grabbable(CAN) and not sv.grabbable(plain)
    assert sv.grabbable(replace(CUP, handle=False))  # 6 cm across: grabbed as a can
    assert any("cup_1: no grab: a plain cup 9.0 cm wide" in m for m in io.logs)


def test_left_right_does_not_move_the_arm_and_no_auto_repeat():
    # up to the top row, then hold right for 3 s: one step only, no exit (can_1 -> food_2 is a
    # step; the hold that follows is past the end... so hold only 1 s)
    io = FakeIo(
        stick=script((1.0, (0, 0)), (1.2, (0, 1.0)), (2.0, (0, 0)), (3.0, (1.0, 0))),
        buttons=[(5.0, sv.GRAB)],
    )
    out, views, io = run(io=io)
    assert views.rows_shown() == [1, 0]  # the right step moved no view
    assert out["selected_item"]["item_id"] == "food_2"


@pytest.mark.parametrize(
    "push, before",
    [
        ((-1.0, 0.0), []),  # left of the only item in the bottom row
        ((1.0, 0.0), []),
        ((0.0, -1.0), []),  # down past the bottom row
        ((0.0, 1.0), [(1.0, (0, 0)), (1.2, (0, 1.0)), (2.0, (0, 0))]),  # top row, then up again
    ],
)
def test_exit_by_holding_past_each_edge(push, before):
    t0 = before[-1][0] if before else 1.0
    io = FakeIo(stick=script(*before, (t0, (0, 0)), (t0 + 3.0, push)))
    out, views, io = run(io=io)
    assert out["ended"] == "exit" and out["why"].startswith("edge_")
    assert ("home",) in views.calls and len(io.handed_back) == 1
    # the countdown was on screen, and the exit came 1.5 s after the push
    counts = [s.countdown for _, s in io.screens if s.countdown]
    assert counts and counts[-1][1] > 0.9
    home_t = next(t for t, s in io.screens if s.phase == sv.EXITING)
    assert home_t == pytest.approx(t0 + 1.5, abs=0.05)
    # driving only once the stick has been centred 0.5 s after the hold ended
    assert io.handed_back[0] >= t0 + 3.0 + 0.5 - 1e-6


@pytest.mark.parametrize(
    "push, before",
    [
        ((-1.0, 0.0), []),
        ((1.0, 0.0), []),
        ((0.0, -1.0), []),
        ((0.0, 1.0), [(1.0, (0, 0)), (1.2, (0, 1.0)), (2.0, (0, 0))]),
    ],
)
def test_letting_go_cancels_the_countdown(push, before):
    # held 1 s of the 1.5 s, let go: the countdown runs on screen, then stops; no exit
    t0 = before[-1][0] if before else 1.0
    io = FakeIo(
        stick=script(*before, (t0, (0, 0)), (t0 + 1.0, push)), buttons=[(t0 + 3.0, sv.GRAB)]
    )
    out, _, io = run(io=io)
    assert out["ended"] == "grab"
    shown = [(t, s.countdown) for t, s in io.screens if s.phase == sv.CHOOSING]
    running = [c for t, c in shown if c and t0 < t < t0 + 1.0]
    assert running and running[-1][1] > 0.5
    assert all(c is None for t, c in shown if t > t0 + 1.1)


def test_exit_button():
    out, views, io = run(io=FakeIo(buttons=[(1.0, sv.EXIT)]))
    assert out["ended"] == "exit" and out["why"] == "exit_button" and io.handed_back
    assert out["driving"] == "enabled"


def test_let_go_message_until_centred():
    # the stick held right through the exit: "Let go of the joystick to drive" until released
    io = FakeIo(stick=script((5.0, (1.0, 0))), buttons=[(1.0, sv.EXIT)])
    out, _, io = run(io=io)
    let_go = [t for t, s in io.screens if s.phase == sv.LET_GO]
    assert let_go and all(
        s.message == sv.LET_GO_TEXT for _, s in io.screens if s.phase == sv.LET_GO
    )
    assert io.handed_back[0] == pytest.approx(5.5, abs=0.1)  # one 1/30 s tick


def test_a_dropped_joystick_does_not_count_as_centred():
    io = FakeIo(stick=lambda t: None if t < 4.0 else (0.0, 0.0), buttons=[(1.0, sv.EXIT)])
    run(io=io)
    assert io.handed_back[0] >= 4.5 - 1e-6


def test_nothing_found_holds_at_the_look_and_exit_goes_home():
    """Reviewer 12-09: nothing found no longer goes home at once: the arm holds at the look with
    the live feed and Retry / Exit; Exit goes home as before."""
    io = FakeIo(buttons=[(0.5, sv.EXIT)])
    out, views, io = run(views=FakeViews(items=[]), io=io)
    assert out["ended"] == "exit" and out["why"] == "nothing_found"
    held = [s for _, s in io.screens if s.phase == sv.NOTHING_HELD]
    assert held[0].buttons == (sv.RETRY, sv.EXIT) and held[0].still is None  # the live feed
    assert any(s.message == sv.NOTHING for _, s in io.screens if s.phase == sv.EXITING)
    assert views.calls == [("scan",), ("home",)] and io.handed_back


def test_nothing_found_retry_scans_again_and_goes_on_with_what_it_finds():
    class Later(FakeViews):
        def scan(self):
            self.calls.append(("scan",))
            return [] if len(self.calls) == 1 else self.items

    io = FakeIo(buttons=[(0.5, sv.RETRY), (2.0, sv.GRAB)])
    out, views, io = run(views=Later(), io=io)
    assert out["ended"] == "grab" and views.calls[:2] == [("scan",), ("scan",)]


def test_nothing_found_tilt_when_the_views_can_and_rescans_are_bounded():
    class Tilting(FakeViews):
        def tilt(self):
            self.calls.append(("tilt",))

    io = FakeIo(buttons=[(0.5, sv.TILT), (1.0, sv.RETRY), (1.5, sv.RETRY), (2.0, sv.EXIT)])
    out, views, io = run(views=Tilting(items=[]), io=io)
    assert out["why"] == "nothing_found"
    assert views.calls == [("scan",), ("tilt",), ("scan",), ("scan",), ("home",)]
    held = [s for _, s in io.screens if s.phase == sv.NOTHING_HELD]
    assert held[0].buttons == (sv.RETRY, sv.TILT, sv.EXIT) and held[-1].buttons == (sv.EXIT,)


def test_nothing_found_the_stick_held_to_a_side_exits():
    io = FakeIo(stick=script((0.5, (0, 0)), (3.0, (1.0, 0))))  # pushed right 0.5 to 3 s
    out, views, io = run(views=FakeViews(items=[]), io=io)
    assert out["why"] == "nothing_found" and views.calls == [("scan",), ("home",)]
    home_t = next(t for t, s in io.screens if s.phase == sv.EXITING)
    assert home_t == pytest.approx(2.0, abs=0.05)  # held 1.5 s


def test_an_unreachable_row_is_dropped_with_a_note():
    views = FakeViews(unreachable={1: "IK_FAIL"})
    io = FakeIo(stick=flicks("down"), buttons=[(3.0, sv.GRAB)])
    out, views, io = run(views=views, io=io)
    assert views.rows_shown() == [0] and out["dropped"] == ["bottom"]
    assert out["selected_item"]["item_id"] == "can_1"
    assert any(s.message == "Can't reach the bottom row" for _, s in io.screens)
    # the prepare order put the closest row first
    assert ("prepare", (1, 0)) in views.calls


def test_no_row_reachable_exits():
    out, views, _ = run(views=FakeViews(unreachable={0: "x", 1: "y"}))
    assert out["why"] == "unreachable" and ("home",) in views.calls


def test_stop_holds_the_arm_and_does_not_hand_back():
    io = FakeIo(cancel_at=2.0)
    with pytest.raises(Cancelled):
        run(io=io)
    assert io.handed_back == []


def test_losing_the_base_stops():
    io = FakeIo(base_lost_at=2.0)
    views = FakeViews()
    with pytest.raises(sv.SessionError) as e:
        run(views=views, io=io)
    assert e.value.code == "base_not_shared" and ("home",) not in views.calls
    assert io.handed_back == []


def test_losing_the_base_while_waiting_to_hand_back():
    io = FakeIo(stick=script((10.0, (1.0, 0))), buttons=[(1.0, sv.EXIT)], base_lost_at=3.0)
    with pytest.raises(sv.SessionError):
        run(io=io)
    assert io.handed_back == []


def test_a_redetect_drops_a_missing_item_and_selects_its_neighbour():
    # the top row re-detected without the can: the selection (the can) moves to food_2
    views = FakeViews(redetects=[[CUP], [FOOD1, FOOD2]])
    io = FakeIo(stick=flicks("up"), buttons=[(3.0, sv.GRAB)])
    out, views, io = run(views=views, io=io)
    assert out["selected_item"]["item_id"] == "food_2" and out["items"] == 3


def test_a_row_that_empties_disappears():
    # the bottom row re-detected empty: it goes, and the view moves to the top row
    views = FakeViews(redetects=[[]])
    io = FakeIo(buttons=[(3.0, sv.GRAB)])
    out, views, io = run(views=views, io=io)
    assert views.rows_shown() == [1, 0] and out["rows"] == 1
    assert out["selected_item"]["item_id"] == "can_1"


def test_everything_gone_exits():
    views = FakeViews(items=[CUP], redetects=[[]])
    out, views, io = run(views=views)
    assert out["why"] == "nothing_left" and ("home",) in views.calls


def test_progress_at_least_every_5_s():
    io = FakeIo(stick=script((20.0, (0, 0)), (30.0, (1.0, 0))), buttons=[(20.0, sv.EXIT)])
    run(io=io)
    times = [t for t, _ in io.progresses]
    assert max(np.diff(times)) <= 5.0 + 1.0 / 30 + 1e-6  # within a tick
    assert times[-1] >= 30.0  # through the wait for the stick too


def test_a_stick_held_at_the_start_does_not_fire():
    io = FakeIo(stick=script((3.0, (0.0, 1.0))), buttons=[(4.0, sv.GRAB)])
    out, views, _ = run(io=io)
    assert views.rows_shown() == [1] and out["selected_item"]["item_id"] == "cup_1"


def test_redetect_off():
    views = FakeViews(redetects=[[]])
    out, views, _ = run(views=views, io=FakeIo(buttons=[(1.0, sv.GRAB)]), redetect=False)
    assert out["selected_item"]["item_id"] == "cup_1"


def test_no_row_in_progress_until_the_first_row_is_shown():
    # the twin harness takes the first progress naming a "row", and the first panel offering
    # Grab, as the first row shown (R2)
    io, views, log = FakeIo(buttons=[(1.0, sv.GRAB)]), FakeViews(), []
    io.progress = lambda phase, pct, message: log.append(("progress", phase, message))
    io.show = lambda screen: log.append(("screen", screen.phase, screen.buttons))
    show_row = views.show_row
    views.show_row = lambda rid: (log.append(("show_row", rid, None)), show_row(rid))[1]
    sv.ShelfView(views, io, sv.Settings()).run()
    shown = next(k for k, e in enumerate(log) if e[0] == "show_row")
    first_row = next(k for k, e in enumerate(log) if e[0] == "progress" and "row" in e[2])
    first_grab = next(k for k, e in enumerate(log) if e[0] == "screen" and sv.GRAB in e[2])
    assert first_row > shown and first_grab > shown
    assert log[first_row][1] == sv.CHOOSING and "row 2 of 2" in log[first_row][2]


def test_a_silent_joystick_does_not_trap_the_exit():
    io = FakeIo(stick=lambda t: None, buttons=[(1.0, sv.EXIT)])
    out, views, io = run(io=io)
    assert out["ended"] == "exit" and io.handed_back == [] and "IDLE" in out["driving"]
    assert ("home",) in views.calls


def test_a_cancel_during_the_hand_back_is_a_stop():
    io = FakeIo(buttons=[(1.0, sv.EXIT)])

    def hand_back():
        io.cancel_at = io.t
        return "cancelled while waiting for IDLE"

    io.hand_back = hand_back
    with pytest.raises(Cancelled):
        run(io=io)


class PanViews(FakeViews):
    """(b): the arm stays still; the view is a crop of a stored image, on the selected item."""

    moves_arm = False

    def show_row(self, row_id):
        self.calls.append(("show_row", row_id))
        return 0.0

    def view(self, row, selected):
        return f"still of {row.row_id}", (row.row_id, selected.item_id)


def test_digital_pan_follows_the_selection_without_moving():
    views = PanViews()
    io = FakeIo(stick=flicks("up", "left", "right", "right", start=1.0), buttons=[(4.0, sv.GRAB)])
    out, _, _ = run(views, io)
    assert out["ended"] == "grab"
    choosing = [s for _, s in io.screens if s.phase == sv.CHOOSING]
    assert all(s.crop == (s.crop[0], s.selected) and s.still for s in choosing)
    assert len({s.crop for s in choosing}) >= 4  # the crop changed with every flick
    assert not [s for _, s in io.screens if s.phase == sv.MOVING]
    assert all(s.still is None for _, s in io.screens if s.phase == sv.GRABBING)
    assert not [p for p in io.progresses if p[1] == sv.MOVING]


def test_a_grab_that_cannot_be_planned_lets_the_user_choose_again():
    views = FakeViews()
    grab = views.grab
    views.grab = lambda it: None if it.item_id == "cup_1" else grab(it)
    io = FakeIo(stick=flicks("up", start=2.0), buttons=[(1.0, sv.GRAB), (3.0, sv.GRAB)])
    out, _, _ = run(views, io)
    assert out["ended"] == "grab" and out["selected_item"]["item_id"] == "can_1"
    assert any(s.message == "Can't reach the cup" for _, s in io.screens)


def test_a_refused_approach_shows_why_on_the_panel_for_a_few_seconds():
    # twin 12-08 (c904d3b): every grab refused, the panel back to "Choose an item..." with no reason
    views = FakeViews()
    note = "Can't reach without passing over your arm"

    def refused(it):
        views.calls.append(("grab", it.item_id))
        views.grab_note, views.grab_why = note, "half_arm_2_link 3.7 cm from the user's forearm"
        return None

    views.grab = refused
    io = FakeIo(buttons=[(1.0, sv.GRAB)], stick=script((12.0, (0.0, 0.0)), (20.0, (1.0, 0.0))))
    run(views, io)
    after = [(t, s) for t, s in io.screens if s.phase == sv.CHOOSING and t >= 1.0]
    shown = [t for t, s in after if s.panel == note and s.message == note]
    assert shown and min(shown) - 1.0 < 0.2 and max(shown) - 1.0 >= sv.Settings().refusal_s - 0.2
    assert any(s.panel == sv.CHOOSE_TEXT for t, s in after if t > 1.0 + sv.Settings().refusal_s)
    assert any("forearm" in m for m in io.logs)  # the reason itself, logged


class ApproachingViews(FakeViews):
    """grab() as base_follow.ApproachViews answers it: "back" (pulled back to the line's start)
    the first time, then "exit" (held sideways: it backed out by itself)."""

    def __init__(self, answers):
        super().__init__()
        self.answers = list(answers)

    def grab(self, it):
        self.calls.append(("grab", it.item_id))
        return self.answers.pop(0)


def test_approach_back_returns_to_choosing_then_its_exit_goes_home_and_hands_back():
    views = ApproachingViews([{"ended": "back"}, {"ended": "exit", "why": "approach_exit"}])
    io = FakeIo(buttons=[(0.5, sv.GRAB), (1.0, sv.GRAB)])
    out, views, io = run(views=views, io=io)
    assert out["ended"] == "exit" and out["why"] == "approach_exit"
    assert [c for c in views.calls if c[0] in ("grab", "home")] == [
        ("grab", "cup_1"),
        ("grab", "cup_1"),
        ("home",),
    ]
    assert io.handed_back  # the stick was centred: driving handed back
    # no "Can't reach" note for a pull-back: choosing again, as it was
    assert not any("Can't reach" in (s.message or "") for _, s in io.screens)


# ------------------------------------------------------------------ taps on the feed


class TapIo(FakeIo):
    """FakeIo with taps on the feed: [(t, item_id)] (RosIo.tapped: the item under the tap)."""

    def __init__(self, taps=(), **kw):
        super().__init__(**kw)
        self.taps = sorted(taps)

    def tapped(self):
        if self.taps and self.taps[0][0] <= self.t:
            return self.taps.pop(0)[1]
        return None


def test_a_tap_selects_the_item_in_the_row_shown_and_grab_takes_it():
    # the bottom row first (cup_1); a tap on the top row's food_2 goes there; Grab takes it
    io = TapIo(taps=[(1.0, "food_2")], buttons=[(2.0, sv.GRAB)])
    out, views, io = run(io=io)
    assert out["ended"] == "grab" and out["selected_item"]["item_id"] == "food_2"
    assert views.rows_shown() == [1, 0]  # the tap moved to the top row
    assert any("tap -> food_2" in m for m in io.logs)


def test_a_tap_and_the_joystick_both_select():
    # a tap on food_1 (top row), then a flick right: the can
    io = TapIo(taps=[(1.0, "food_1")], stick=flicks("right", start=2.0), buttons=[(3.5, sv.GRAB)])
    out, _, io = run(io=io)
    assert out["selected_item"]["item_id"] == "can_1"


def test_a_tap_on_nothing_known_changes_nothing():
    io = TapIo(taps=[(1.0, "gone_9"), (1.2, "cup_1")], buttons=[(2.0, sv.GRAB)])
    out, views, _ = run(io=io)
    assert out["selected_item"]["item_id"] == "cup_1" and views.rows_shown() == [1]


class AddBoxViews(FakeViews):
    def __init__(self, added, **kw):
        super().__init__(**kw)
        self.added = added

    def add_object_from_box(self, x0, y0, x1, y1):
        self.calls.append(("add_box", (x0, y0, x1, y1)))
        return [self.added], "box"


class BoxTapIo(TapIo):
    def __init__(self, tap_pts=(), **kw):
        super().__init__(**kw)
        self.tap_pts = sorted(tap_pts)

    def clear_tap_points(self):
        pass

    def tap_point(self):
        if self.tap_pts and self.tap_pts[0][0] <= self.t:
            return self.tap_pts.pop(0)[1]
        return None


def test_rescan_button_rescans_and_updates_items():
    views = FakeViews(items=[CUP])
    scans = [[CUP], [CUP, FOOD1]]
    views.scan = lambda: (views.calls.append(("scan",)) or scans.pop(0))
    io = FakeIo(buttons=[(0.5, sv.RESCAN), (2.0, sv.GRAB)])
    out, views, _ = run(views=views, io=io)
    assert len([c for c in views.calls if c[0] == "scan"]) == 2
    assert out["ended"] == "grab" and out["items"] == 2


def test_add_object_two_tap_box_adds_and_selects_item():
    added = replace(item("food_9", 0.0, 0.90), cls="food container")
    views = AddBoxViews(added=added, items=[CUP])
    io = BoxTapIo(
        buttons=[(0.5, sv.ADD_OBJ), (3.0, sv.GRAB)],
        tap_pts=[(1.0, (100.0, 120.0)), (1.5, (220.0, 260.0))],
    )
    out, views, _ = run(views=views, io=io)
    assert ("add_box", (100.0, 120.0, 220.0, 260.0)) in views.calls
    assert out["ended"] == "grab" and out["selected_item"]["item_id"] == "food_container_1"
