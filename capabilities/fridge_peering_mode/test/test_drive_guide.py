"""drive_guide.py: the grab pipeline's chair guides (step 2's drive, step 4's back-off): their
words, the hysteresis on them, and the layers on the feed. No ROS."""

import pickle

import numpy as np
import pytest

pytest.importorskip("PIL")

from fridge_peering_mode import annotate as an  # noqa: E402
from fridge_peering_mode import drive_guide as dg  # noqa: E402
from ramms_ui_tools import style  # noqa: E402
from ramms_ui_tools.parking import MiniMap  # noqa: E402

SQ = {"aspect": 1.0, "height": 720}


def draw(guide, overlay=None):
    img = np.full((400, 640, 3), 120, np.uint8)
    return an.render(img, guide.apply(overlay or an.Overlay(title="Row 1")), bgr=False, **SQ)


def count(img, rgb, tol=0):
    return int(np.sum(np.all(np.abs(img.astype(int) - np.array(rgb)) <= tol, axis=-1)))


@pytest.mark.parametrize(
    "target, now, state, hint",
    [
        (1.2, 1.45, dg.FORWARD, "^ 0.25 m forward"),
        (1.2, 1.9, dg.FORWARD, "^ 0.7 m forward"),
        (1.2, 1.08, dg.BACK, "v 0.1 m back"),
        (1.2, 1.22, dg.THERE, "Stop here"),
    ],
)
def test_drive_says_which_way_and_how_far(target, now, state, hint):
    g = dg.drive(target, now)
    assert g.state == state and g.hint == hint
    assert g.to_go_m == pytest.approx(now - target)
    assert g.goal.x == pytest.approx(now - target) and g.face.x == pytest.approx(now)


def test_the_panel_sentence_says_the_same_as_the_feed():
    g = dg.drive(1.2, 1.45)
    assert g.sentence.startswith("Drive forward 0.25 m.")
    assert dg.drive(1.2, 1.0).sentence.startswith("Back up 0.2 m")
    assert dg.backoff(0.3).sentence.startswith("Back up 0.3 m.")
    assert dg.backoff(0.0).sentence == "Stop here. The arm is going home."


def test_the_words_do_not_flicker_on_odometry_noise():
    g = dg.Guides()
    said = {g.drive(1.2, 1.2 + d).hint for d in (0.275, 0.276, 0.274, 0.277, 0.273)}
    assert len(said) == 1  # 0.275 is a rounding edge: it keeps what it first said
    assert g.drive(1.2, 1.2 + 0.2).hint == "^ 0.2 m forward"  # a real change shows


def test_there_has_hysteresis():
    g = dg.Guides(tolerance_m=0.03)
    assert g.drive(1.2, 1.235).state == dg.FORWARD
    assert g.drive(1.2, 1.225).state == dg.THERE
    assert g.drive(1.2, 1.24).state == dg.THERE  # within 1.5 x the tolerance: still there
    assert g.drive(1.2, 1.25).state == dg.FORWARD


def test_the_track_fills_from_where_the_guide_started():
    g = dg.Guides()
    assert g.drive(1.2, 1.6).fraction == pytest.approx(0.0)
    assert g.drive(1.2, 1.4).fraction == pytest.approx(0.5)
    assert g.drive(1.2, 1.2).fraction == 1.0
    b = dg.Guides()
    assert b.backoff(0.4).fraction == pytest.approx(0.0)
    assert b.backoff(0.1).fraction == pytest.approx(0.75)
    done = b.backoff(-0.05)
    assert done.there and done.fraction == 1.0 and done.title == "Going home"


def test_a_new_kind_starts_afresh():
    g = dg.Guides()
    g.drive(1.2, 1.6)
    assert g.backoff(0.3).fraction == pytest.approx(0.0)


def test_layers_band_and_map_and_they_pickle():
    g = dg.drive(1.2, 1.5)
    band, cue, card = g.layers()
    assert isinstance(band, dg.DriveBand) and isinstance(card, MiniMap)
    assert isinstance(cue, dg.DriveCue) and cue.words == "Forward 30 cm" and cue.arrow == "^"
    assert band.arrow == "^" and band.words == "0.3 m forward" and band.end == dg.TARGET
    assert dg.backoff(0.2).band().end == dg.HOME
    assert pickle.loads(pickle.dumps(g.apply(an.Overlay()))) is not None  # the worker gets it


def test_the_band_replaces_the_hints_and_the_message_stays_a_pill():
    ov = an.Overlay(title="Row 1", hints=("< > item",), message="Moving in front of the cup")
    out = dg.drive(1.2, 1.5).apply(ov)
    assert out.hints == () and out.message == "" and out.title == "Drive closer"
    pill = [x for x in out.layers if type(x).__name__ == "MessagePill"]
    assert pill and pill[0].text == "Moving in front of the cup"
    card = next(x for x in out.layers if isinstance(x, MiniMap))
    assert card.top is False  # the map keeps off the top corners under a message


def test_drawn_the_target_is_yellow_and_the_progress_blue():
    g = dg.Guides()
    g.drive(1.2, 1.6)
    out = draw(g.drive(1.2, 1.4))
    band = out[642:]
    assert count(band, style.ROLE_PROGRESS, 2) > 200  # the track's fill
    assert count(band, style.ROLE_SELECTED) == 0  # yellow is the map's target only
    assert count(out[78:642], style.ROLE_SELECTED, 2) > 50


def test_every_state_draws_at_small_sizes():
    for g in (dg.drive(1.2, 2.5), dg.drive(1.2, 1.0), dg.drive(1.2, 1.2), dg.backoff(0.6, 1.3)):
        for h in (360, 720):
            img = np.zeros((400, 640, 3), np.uint8)
            out = an.render(img, g.apply(an.Overlay()), bgr=True, aspect=1.0, height=h)
            assert out.shape == (h, h, 3)


def test_a_bad_tolerance_is_refused():
    with pytest.raises(ValueError):
        dg.Guides(tolerance_m=0.0)


def test_default_footprint_is_gen15():
    g = dg.drive(1.2, 1.45)
    assert g.footprint == dg.GEN15_FOOTPRINT
    assert g.footprint.front == pytest.approx(0.61)
    assert g.footprint.back == pytest.approx(-0.59)


def test_lateral_align_guide_sign_hysteresis_pickle_and_render():
    """Fridge at y < 0 in arm_mount (e.g. 11:37 run at -0.167 m) sits right of the arm -> Right;
    fridge near y = 0 (11:39 run at -0.011 m) -> Aligned; y > 0 -> Left. Must render cleanly and
    pickle for the render worker."""
    import pickle

    tr = dg.LateralTracker(target_m=0.0, tol_m=0.08)

    # 11:37 run: fridge center 16.7 cm right of arm_mount -> steer RIGHT 17 cm
    g_right = tr.update(-0.167, dist_m=1.12)
    assert not g_right.aligned
    assert g_right.direction == "right"
    assert g_right.cm == 17
    assert g_right.panel_text == "Right 17 cm (1.12 m)"

    # 11:39 run: fridge center 1.1 cm right of arm_mount -> Aligned
    g_ok = tr.update(-0.011, dist_m=0.98)
    assert g_ok.aligned
    assert g_ok.direction == ""
    assert g_ok.panel_text == "Aligned (0.98 m)"

    # Hysteresis: stays aligned at 9 cm (< 8 * 1.25 = 10 cm), exits at 12 cm -> Left 12 cm
    assert tr.update(0.09, dist_m=0.98).aligned
    g_left = tr.update(0.12, dist_m=0.95)
    assert not g_left.aligned
    assert g_left.direction == "left"
    assert g_left.cm == 12
    assert g_left.panel_text == "Left 12 cm (0.95 m)"

    # Renders at 360 and 720 px and survives pickle round-trip (FeedRenderer worker)
    img = np.zeros((480, 640, 3), np.uint8)
    for g in (g_right, g_ok, g_left):
        ov = pickle.loads(pickle.dumps(g.apply(an.Overlay(title="Fridge", message="ignored"))))
        assert ov.message == ""
        for h in (360, 720):
            out = an.render(img, ov, bgr=True, aspect=1.0, height=h)
            assert out.shape == (h, h, 3)
