"""The knob read from over the lid after a press (tasks/reach_lid_off: HOVER_CHECK, plan_hover, hover_verdict): the
owner's item of 2026-11-30, "it can just check by hovering over the opened lid". What the wrist reads from there
(frames rendered as test_button_aim's are, the wrist's stereo floor as it has been since 2026-11-12), what that
reading decides, and where the hover stands on flatbot's own kinematics over 17:55's box and how long its way takes
against the way back to the look pose. Pictures and kinematics: no planner, no arm. Not flown."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from test_button_aim import BOX_H, BUTTON_XY, FLAT_TABLE_Z, OAK_K, PINK, ROT_DOWN, _h0, render

from box_opening.models.container import ContainerModel
from box_opening.perception.button_aim import find_button
from box_opening.runtime.legs import merge_groups
from box_opening.tasks import depth_press as dp
from box_opening.tasks import reach_lid_off as rlo
from box_opening.tasks import reach_press as rp
from box_opening.tasks.press_demo import knob_call

pytestmark = pytest.mark.usefixtures("home_20261021")

# The wrist's stereo since 2026-11-12: nothing nearer than this has depth (every wrist frame saved since holds none
# nearer, 0.238 m in most; to 2026-11-03 they read down to 0.16 m). 17:55's sight frame read the lid's middle at
# 0.242 m where its pose puts it at 0.185.
WRIST_DEPTH_FLOOR_M = 0.238
# 17:55's own: the wrist's colour intrinsics (its frames' k), and the lens in the hand as that run read it
# (the console's "wrist lens (-5.4, +69.5, -97.5) mm from the tool frame"), the camera's axes the hand's turned
# half a turn about the lens's (its sight frame's rot_cam against the hand straight down)
K_1755 = np.array([[398.443, 0.0, 337.992], [0.0, 398.350, 203.154], [0.0, 0.0, 1.0]])
LENS_1755 = [-0.0054, 0.0695, -0.0975]
R_HAND_CAM_1755 = np.diag([-1.0, -1.0, 1.0])
BUTTON_1755 = (0.6095, -0.367, 0.2476)  # 17:55's sighted button, its top as the look measured it


@pytest.fixture(scope="module")
def pink():
    return ContainerModel.load(PINK)


def _floored(depth):
    """`depth` as the wrist's stereo gives it since 2026-11-12: none nearer than WRIST_DEPTH_FLOOR_M."""
    out = np.array(depth, np.float32)
    out[out < WRIST_DEPTH_FLOOR_M] = 0.0
    return out


def _hover_frame(m, back, up, lens_above):
    """(colour, depth floored, cam, the button's top) straight down from a lens `lens_above` over the pink box's
    lid, `back` m back toward the arm from over its button, the knob `up` m proud of the lid."""
    h0 = _h0(m)
    xy = np.asarray(BUTTON_XY, float)
    cam = np.r_[xy - back * xy / np.linalg.norm(xy), h0 + lens_above]
    color, depth = render(cam, ROT_DOWN, [(BUTTON_XY, h0, up)], h0 - BOX_H)
    return color, _floored(depth), cam, np.r_[xy, h0 + up]


# ---- what the wrist reads from over the lid ------------------------------------------------------------------


@pytest.mark.parametrize("back", [0.0, 0.06, 0.08])
@pytest.mark.parametrize("up, call", [(0.0, "shut"), (0.0009, "shut"), (0.009, "open")])
def test_from_the_hover_the_wrist_reads_a_popped_knob_up_and_a_flush_one_shut(pink, back, up, call):
    """Straight down from HOVER_LENS_ABOVE_M over the lid, over the button or up to 8 cm back toward the arm (as
    plan_hover may stand it), the stereo's floor applied: the look's own aim (find_button, its straight-down path)
    finds the button within 3 mm of its centre (a popped knob seen 12-16 deg aslant shows its side; the hover's
    reading is judged against depth_press.SLIDE_OK_M's 15 mm, and the grip does not go by it) and reads the knob's
    height over the lid ring round it within 2 mm: 17:55's two readings from the look pose, +0.9 mm before the
    press and +9.3 after, called as they were."""
    color, depth, cam, top = _hover_frame(pink, back, up, rlo.HOVER_LENS_ABOVE_M)
    s, why = find_button(color, depth, OAK_K, ROT_DOWN, cam, FLAT_TABLE_Z, pink, prior_xy=tuple(top[:2]))
    assert why is None, why
    assert not s.oblique
    assert math.hypot(s.xyz[0] - top[0], s.xyz[1] - top[1]) < 0.003
    assert s.above_lid_m == pytest.approx(up, abs=0.002)
    assert knob_call(1000.0 * s.above_lid_m) == call


def test_from_where_the_sight_stood_the_wrist_has_no_depth_on_the_button_and_the_hover_is_above_its_floor(pink):
    """17:55's sight stood the lens 0.185 m over the button: inside the stereo's floor, the frame holds no depth on
    the lid, and the aim reads nothing there (the real frame read the lid 57 mm too far and every circle was
    refused). The hover stands the lens HOVER_LENS_ABOVE_M over the top: a knob popped 10 mm proud is still
    0.27 m off, as far as the look pose's own readings that read it right (0.27-0.29 m)."""
    color, depth, cam, top = _hover_frame(pink, 0.0, 0.009, 0.185)
    s, why = find_button(color, depth, OAK_K, ROT_DOWN, cam, FLAT_TABLE_Z, pink, prior_xy=tuple(top[:2]))
    assert s is None and "no depth at the centre" in why, why
    assert rlo.HOVER_LENS_ABOVE_M - 0.010 >= 0.27 > WRIST_DEPTH_FLOOR_M


# ---- what the reading decides --------------------------------------------------------------------------------

SEEN = (0.61, -0.37, 0.2576)  # where the box was last seen (the look's aim: its knob's top)
LID = 0.2467  # the lid the look read before the press


def _read(up, dxy=(0.0, 0.0), dz=0.0, found=True, lid_before=LID):
    """hover_verdict on a reading `dxy` from SEEN, its lid `dz` from LID, the knob `up` mm over it."""
    if not found:
        return rlo.hover_verdict(None, "no circle", None, None, SEEN, lid_before)
    lid = LID + dz
    point = (SEEN[0] + dxy[0], SEEN[1] + dxy[1], lid + (0.0 if up is None else up / 1000.0))
    return rlo.hover_verdict((point, 0.0), "2/2 frames", up, point, SEEN, lid_before)


@pytest.mark.parametrize(
    "kw, grip, why",
    [
        (dict(up=9.3), True, ""),
        (dict(up=9.3, lid_before=None), True, ""),  # no lid read before: none judged (knob_look's own)
        (dict(up=6.0), True, ""),
        (dict(up=5.9), False, "the knob 5.9 mm above the lid, not up"),
        (dict(up=0.9), False, "the knob 0.9 mm above the lid, not up"),
        (dict(up=None), False, "the knob height not read"),
        (dict(up=9.3, dxy=(0.0149, 0.0)), True, ""),
        (dict(up=9.3, dxy=(0.0, -0.016)), False, "the button 16 mm from where the box was last seen (more than 15)"),
        (dict(up=9.3, dz=0.0039), True, ""),
        (dict(up=9.3, dz=0.0041), False, "its lid +4 mm from where the look before the press read it"),
        (dict(up=9.3, dz=-0.0041), False, "its lid -4 mm from where the look before the press read it"),
        (dict(up=9.3, dz=0.0096), False, "its lid +10 mm from where the look before the press read it"),
        (dict(up=None, found=False), False, "the wrist does not find the button from over the lid (no circle)"),
    ],
)
def test_the_grip_goes_from_over_the_lid_only_where_the_look_pose_would_grip_as_it_is(kw, grip, why):
    """knob_look's rules on the hover's reading: the knob up (6.0 mm or more), the button within SLIDE_OK_M of
    where the box was last seen, its lid less than HOVER_LID_SAME_M (4 mm, the least a released lid rises) from
    where the look read it before the press. A lid risen or moved, a slide, a knob down or unread, no button: not
    gripped from there, and said why — the look pose judges it."""
    read = _read(**kw)
    assert read.grip is grip
    assert read.why.startswith(why) if why else read.why == ""
    assert read.found is kw.get("found", True)
    if read.found:
        assert read.seen == pytest.approx(
            (SEEN[0] + kw.get("dxy", (0, 0))[0], SEEN[1] + kw.get("dxy", (0, 0))[1], read.seen[2])
        )


# ---- where the hover stands, on flatbot's own kinematics ------------------------------------------------------


def _flown_s(legs):
    """How long `legs` take as the runner flies them: each merged group re-timed at its legs' own speeds under a
    compliant run's profile (reach_press.flown_s, per leg), rest to rest, summed."""
    from box_opening.runtime.retime import retime_group

    total = 0.0
    for group in merge_groups(legs):
        trajs = [lg.traj for lg in group if len(lg.traj.points) > 1]
        if trajs:
            speeds = [float(lg.speed) for lg in group if len(lg.traj.points) > 1]
            total += float(retime_group(trajs, speeds, rp.JOINT_VMAX, rp.compliant_retime())[1]["duration_s"])
    return total


@pytest.mark.parametrize("button", [BUTTON_1755, (0.62 * math.cos(-0.349), 0.62 * math.sin(-0.349), 0.3125)])
def test_on_flatbot_the_hover_stands_the_lens_over_the_lid_and_its_way_is_quicker_than_the_way_back(
    ctx, monkeypatch, button
):
    """flatbot's URDF, the press's way in onto 17:55's button (0.71 m out, its top 0.248) and onto one 0.62 m out,
    the arm held at the stroke's end. plan_hover: the rise up the stroke and hover:up from its start, one execution
    every line of which the runner flies; at its end the lens HOVER_LENS_ABOVE_M over the top, over the button or
    back toward the arm from over it by one of HOVER_BACK_M, the button whole in the picture; the grip's way down
    from there hover:up flown back, then the grip's stroke from the stroke's start onto the lid. The hover's way
    there and the grip's way down from it, to where the last stretch starts, take less time than today's way back
    to the look pose and the grip's way in from there (re-timed here: 3.2 s against 9.8 at 0.71 m, 3.6 against 6.9
    at 0.62 m)."""
    from test_press_sight import _way

    chain, cfg, way, _legs = _way(ctx, monkeypatch, button)
    monkeypatch.setattr(dp, "lens_in_hand", lambda ctx_, grab, still_since_ns=None: (list(LENS_1755), R_HAND_CAM_1755))
    grab = SimpleNamespace(k=K_1755, color=np.zeros((400, 640, 3), np.uint8), dist=None)
    q_held = [float(v) for v in way.stroke.legs[-1][1][-1]]
    top = lid = float(button[2])
    hover, why = rlo.plan_hover(ctx, cfg, way, q_held, button, top, lid, grab)
    assert why is None, why
    assert [lg.name for lg in hover.legs] == ["depth:rise", "hover:up"] and len(merge_groups(hover.legs)) == 1
    for lg in hover.legs:
        assert dp.line_refusal(chain, [list(p.positions) for p in lg.traj.points]) is None, lg.name
    R, t = (np.asarray(v, float) for v in chain.fk(hover.line[-1]))
    lens = t + R @ np.asarray(LENS_1755)
    assert lens[2] - top == pytest.approx(rlo.HOVER_LENS_ABOVE_M, abs=0.001) == hover.lens_above_m
    xy = np.asarray(button[:2])
    toward = -xy / np.linalg.norm(xy)
    assert hover.back_m in rlo.HOVER_BACK_M
    assert lens[:2] == pytest.approx(xy + hover.back_m * toward, abs=0.001)
    assert rp._sight_in_view(R @ R_HAND_CAM_1755, lens, K_1755, None, (400, 640), xy, top, ctx.model) is None
    # the grip's way down from there: hover:up back to the stroke's start, then the grip's stroke onto the lid
    assert hover.grip.move == [] and hover.grip.down.walked and hover.grip.down.pts == hover.line[::-1]
    assert hover.line[0] == pytest.approx(way.stroke.q0) and hover.grip.stroke.q0 == pytest.approx(way.stroke.q0)
    assert hover.grip.stroke.pad_z == pytest.approx(lid - rlo.GRIP_BELOW_LID_M)
    grip = rp.way_in_legs(ctx, cfg, hover.grip, air=False)
    assert [lg.name for lg in grip] == ["reach:slide-in", "grip:approach", "grip:down"]
    # against today's: the way back to the look pose, then the grip's way in from there
    back, kind, why = rlo.way_back_legs(ctx, way, q_held)
    assert kind is None, why
    today, why = rlo.solve_grip_way(ctx, cfg, button, way.plan.tilt_deg, rlo._look_joints(way), lid)
    assert today is not None, why
    today_in = rp.way_in_legs(ctx, cfg, today, air=False)
    assert today_in[-1].name == "grip:down"
    hover_s = _flown_s(hover.legs) + _flown_s(grip[:-1])
    today_s = _flown_s(back) + _flown_s(today_in[:-1])
    assert hover_s < today_s, (hover_s, today_s)
    print(
        "[hover] button r %.3f: back %.0f mm; hover %.2f s (up %.2f, down %.2f) against today's %.2f s (back %.2f, in "
        "%.2f)"
        % (
            float(np.linalg.norm(xy)),
            1000 * hover.back_m,
            hover_s,
            _flown_s(hover.legs),
            _flown_s(grip[:-1]),
            today_s,
            _flown_s(back),
            _flown_s(today_in[:-1]),
        )
    )


def test_a_stroke_whose_hand_leans_so_far_that_the_grip_shifts_is_left_to_the_look_pose(ctx, monkeypatch, pink):
    """Review of 2026-12-01 (S3): a hand leaning more than ~10 deg grips with the knob under its pads' low half, a
    shift out from the arm (grip_shift_m) that the look pose's grip and the grip straight from the press make. From
    the hover the grip would come down the stroke's own line, the pads meeting the knob's side 4.6-5.5 mm higher at
    25-30 deg: no hover is planned for such a stroke, and the look pose grips it. Straight down nothing shifts."""
    ctx.model = pink
    xy = (0.66, -0.2)
    monkeypatch.setattr(dp, "lens_in_hand", lambda ctx_, grab, still_since_ns=None: (list(LENS_1755), R_HAND_CAM_1755))
    monkeypatch.setattr(rp, "_rise_legs", lambda ctx_, stroke, q, world: ([], True, None))
    grab = SimpleNamespace(k=K_1755, color=np.zeros((400, 640, 3), np.uint8), dist=None)
    for lean in (15, 25, 30):
        quat = rp.reach_quat(pink, xy, lean)
        way = SimpleNamespace(stroke=SimpleNamespace(quat=quat), down=SimpleNamespace(short_deg=float(lean)), plan=None)
        hover, why = rlo.plan_hover(ctx, None, way, [0.0] * 7, (*xy, 0.30), 0.30, 0.30, grab)
        assert hover is None and rlo.grip_shift_m(quat) > 0.0
        assert why.startswith("the hand leans %d deg, and its grip comes down " % lean), why
        assert why.endswith("further out from the arm: the look pose's grip makes that shift")
    assert rlo.grip_shift_m(rp.reach_quat(pink, xy, 0)) == 0.0
