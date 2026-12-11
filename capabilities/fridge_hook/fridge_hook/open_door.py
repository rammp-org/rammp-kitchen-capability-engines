"""Open the fridge: detect the handle, grasp it, swing the door open and let go while still moving, then push it on (or
go round it).

The node's `grasp` selects "auto" (the default), "side" (side_grasp.py) or "front" (fingers across the bar,
GRASP_PITCHES_DEG, each with the hand either way up). The side grasp differs only up to the hand being off the handle:
- its grasps: SIDE_TILTS_DEG (level first, then out to 40 deg nose-up / nose-down), in along the door from the hinge
  side, 20 deg off its face, one finger between the bar and the door, from a line-up SIDE_SLIDE_M back along the
  hand's level approach (cuRobo), then the slide (local IK) against side_grasp.hold_world;
- its swing: the bar carried round the hinge, the hand turning about it up to SIDE_HAND_LAGS_DEG less than the door (the
  first lag whose swing and back-off plan), checked against the door where it is at each step too;
- its back-off (push_open.back_off_goals): SIDE_BACK_OFF_M back along the hand's axis, off the bar; SIDE_BACK_OUT_M
  out from the door (cuRobo, the hand turned to unbend the wrist); then (cuRobo, round the door and handle) to where
  the front grasp's back-off would have left the hand. From there the push-open (its wheelchair move included), the
  full pull's way round the door, the placement advice and the close are the front grasp's code;
- if no grasp gives a whole open, each is tried again from other arm configurations (side_configs, SIDE_CONFIGS).

1. Detect: door_common's detection (two agreeing looks), with this fridge's values (`configure`): the handle from
   SAM 3's mask on the detection camera, the door's direction from the printed handle's model fit to the mask's depth
   (`door_normal: handle_model`, door_normal.py, the side grasp's method). The hinge is measured from the handle
   (hinge_along_door_m, ...). The grasp is at the middle of the bar, or `grasp_offset_m` above it (below if
   negative), within the measured bar (`set_grasp_offset`).
2. Plan everything before anything moves (planning.py) -- for each grasp in turn, the grasps that worked before first
   (proven.py: what planned and ran on the arm, then constants.PROVEN_SEEDS), then the rest (GRASP_PITCHES_DEG tilts,
   + nose-down and - nose-up, each with the hand either way up); the first whose approach, swing and what follows all
   plan is used:
   - the approach: cuRobo to a line-up point PREGRASP_STANDOFF_M straight out from the grasp (the closed door, its
     handle and the cabinet in its world), then straight in (local IK). If no grasp's swing plans from the arm
     configuration cuRobo chose, the line-up is planned again from others (ALT_CONFIG_SEEDS: elbow turned, wrist
     flipped) and reached by a joint-space plan;
   - the swing: ONE smooth leg round the hinge with the door to exactly `swing_deg`, the hand turning with it, ending
     at rest there (local IK, the spare joint keeping J2/J4/J6 off their limits);
   - what follows (push_open.PushOpen, ReleaseAround, ReleaseBackOff), from the swing's planned end: straight back off
     the handle first.
3. Execute the approach, confirm that the gripper closed on the bar, then swing under joint impedance. An empty
   close gets one wrist re-look and retry. The gripper opens and is checked again after the door stops. The arm
   plans what follows from its measured state and executes it under impedance.

Refusals raise door_common.common.Refused: the arm holds where it is.
"""

import json
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from functools import partial
from itertools import chain
from pathlib import Path
from threading import Event

import numpy as np
import rammp_arm
import yaml
from scipy.spatial.transform import Rotation as R

from fridge_hook._door import common as dc
from fridge_hook._door import open_door as shared
from fridge_hook._door import timing
from fridge_hook._door.common import Refused, quiet, save_door_geometry, say

from . import constants as F
from . import plan_library, proven, relocalize
from . import planning as pl
from . import pull_checks as C
from . import push_open as P
from . import side_grasp as S
from .door_sweep import SweepBlocked, check_open
from .motion import load_door, logged_run, opened
from .push_open import PushOpen, back_off_goals, push_after_chair_move
from .world import FridgeModel, configure_handle

GRASP_TRACK_ABORT_M = 0.03  # the approach must end the tool this close to the grasp, or the gripper stays open
HOOK_ANGLE_DEG = 94.0
HOOK_CLOSURE = 0.82
# the hook's squeeze (the gripper's force setting; the normal close is GRASP_FORCE 0.5): the node's open_hook_force.
# Pad friction at this squeeze is all that holds the bar while the seal breaks; too much and the bar cannot turn
HOOK_FORCE = 0.15
# Firm, then light (WS11-HOOK3; the node's open_hook_firm_deg, 0 = off: the light pinch from the closed door). The jaws
# close as the Standard grasp does (GRASP_FORCE, the close that held 26-39 N of seal three times on the chair on
# 2026-11-30), the hand pulls the door this far turning WITH it (no lag: the bar cannot turn in a firm grip), stops,
# the jaws go to the light pinch, and the rest of the pull is the hook's. The real seal let go by 1.7-3.3 deg of door
# travel from the hand (WS11-REAL1), so 8 deg is over twice that.
HOOK_FIRM_DEG = 0.0
HOOK_FIRM_RANGE_DEG = (6.0, 30.0)  # what open_hook_firm_deg may be when it is not 0
HOOK_FIRM_SHORT_DEG = 2.0  # the firm pull counts when the hand ends within this of HOOK_FIRM_DEG
# Past this door angle (from the hand) the hook pull no longer judges its grip: the door is most of the way open, and
# a bar loosening in the jaws there (12-09 at 82 and 94 deg, 12-10 at 84 deg) stopped the pull or failed an open the
# hook was still carrying. A loosening after it is only logged; the open is judged by the angle the hand reached.
HOOK_GRIP_CHECK_UNTIL_DEG = 70.0
# The 2F-85 holds its squeeze when only the force setting drops (a current ceiling on a screw that does not back-drive),
# so the jaws open this much of their travel (3.4 mm of gap) and close again at HOOK_FORCE, the arm still.
HOOK_RELAX_OPEN = 0.04
# the jaws loosen only if the door has stopped resisting: the hand's opening force at the hold (driver estimate, less
# its value before the jaws closed). Real door past the seal: 2-5 N, estimate good to +-3 N; the seal: 26-39 N
# (WS11-REAL1). The node's open_hook_relax_force_n.
HOOK_RELAX_MAX_FORCE_N = 13.0
# the arm further than this from the planned stop after the jaws loosen: the rest of the pull is planned again
HOOK_RELAX_REPLAN_DEG = 0.9  # under planning.START_TOL_DEG; 0.5 re-planned (3-4 s, the arm still) for a 0.6 deg settle
HOOK_BACK_OFF_M = 0.05
# A hook open that fails after its jaws closed on the bar lets go of the handle and backs off before it reports the
# failure, instead of leaving the arm stopped at the handle with the jaws closed for release_only (as until 12-09:
# grips lost at 82 and 94 deg, 12-08 at 92, each left so). A grip lost in the light pull ends as the pull does: the
# jaws open, the back-off is planned again from where the arm stopped, the arm goes home, and the open counts if the
# door is at 90 to HOOK_ANGLE_DEG + 2. Any other failure from the close on (a grip lost in the firm pull, a door still
# held by its seal, the light squeeze failing, a pull stopped part way, the fingers reopened): release_only's release
# and back-off (execute_or_let_go). Never after a stop or cancel (Cancelled), an arm fault (an ArmError: nothing is
# asked of the arm), or in step-through (every motion confirmed). The node's open_hook_let_go.
HOOK_LET_GO = False
# the driver's preset the arm goes to after a completed hook open and its back-off (the node's open_hook_home_preset;
# '' = stay off the handle). Planned by cuRobo against the open door and the cabinet, pushed first.
HOOK_HOME_PRESET = ""
# the hook grasp's tilt (deg, + nose-down; the node's open_hook_tilt_deg). 25: the front grasp's first tilt, as before.
# Level (0): the hand turns about the vertical bar without rolling about its own axis (J7).
HOOK_TILT_DEG = 25
# the hook's line-up distance straight out from the grasp (the node's open_hook_lineup_m); 0: the front grasp's first
# (12 cm). At the handle heights the chair's looks gave on 2026-11-30 cuRobo finds no joint solution 12 cm out and does
# 8 cm out (WS11-PLAN2, WS11-HOOK3); the Standard opens of that night lined up 8 cm out
HOOK_LINEUP_M = 0.0
# the hook's planning budget before any motion (the node's open_hook_preflight_s). Desktop: 2.6-4.0 s for a hook
# that plans (WS11-MON4); the Orin plans 5-6x slower (1.3 s a plan, 2026-11-30), so the 12 s this was until
# WS11-HOOK2 declined every hook there and paid 12 s for it
HOOK_PREFLIGHT_S = 40.0
# the hook approach's cuRobo plan (the free move to the line-up) is abandoned after this long, and the hook declined
# (the node's open_hook_approach_plan_s; 0: no limit but HOOK_PREFLIGHT_S). Offline (gen_1_5, the twin's cuRobo on an
# Orin) every approach of a handle that hooked planned within 1.59 s (1495 of them), and the 17 that took over 3 s (up
# to 10.8 s) were handles 60-66 cm out that refused anyway. The robot's one recorded approach (2026-12-08) took
# 0.95 s, 1.4-2.3x the same handle's offline
HOOK_APPROACH_PLAN_S = 0.0
HOOK_DEFAULT_SPEED = 0.7
HOOK_EARLY_PULL_SCALE = 0.90
HOOK_EARLY_PULL_SPEEDUP = 0.90 / 0.595
HOOK_SLOW_FROM_DEG = 60.0
HOOK_FALLBACK_SETTLE_MARGIN_DEG = 3.0
HOOK_LOAD_WINDOW_DEG = (83.0, 92.0)  # where the late pull's hinge moment is read (reported, not a gate)
HOOK_RELEASE_BACK_OFFS_M = (0.05, 0.04, 0.03)  # release_only after a hook stop: the first that plans
HOOK_EXIT_LIMIT_MARGIN_DEG = 9.0
# how far the hand ends behind the door (the bar turns that much in the jaws), in the order tried: the node's
# open_hook_lags_deg. More lag bends the wrist (J6) less: at the chair's park of 2026-11-30 these three end within
# 6 deg of J6's limit between 84 and 94 deg of the pull, and 65 and 70 do not (WS11-HOOK2)
HOOK_LAGS_DEG = (55.0, 60.0, 45.0)
# the hook's plan library (plan_library.PlanLibrary; the node's open_hook_library), or None: what the planner found
# offline for handles near this one orders the lags tried and seeds the approach. None: today's search, unseeded
PLAN_LIBRARY = None
# The hook refused before any planning when at least LIBRARY_REFUSE_MIN planned handles lie within plan_library.NEAR_M
# of this one and none of them hooked (the node's open_hook_library_refuse; False: planned as any other). Left out in
# turn on the 0.368 m sweep (3 cm grid, 6 deg of yaw), the rule refused 895 of the 1,490 handles cuRobo refused and 2
# of the 840 that hooked. Offline only: a robot run has not checked it
LIBRARY_REFUSE = False
LIBRARY_REFUSE_MIN = 4
# The node's open_jaws_on_approach. False: closed jaws open before the approach, the arm still (2026-12-08 on the chair:
# 3 s from the order to the approach's start). True: they open while the approach runs (the plan accepted, as
# before). They must read open (<= 0.2) by the time the tool is JAWS_OPEN_BY_M from the grasp, or the arm stops there.
# On 12-08 the jaws went from 0.96 to 0.2 in 1.35 s once moving (<= 0.8 s after the order: open by ~2.2 s), and the
# approach reached the line-up 2.2 s after it was sent and 6 cm out 0.8 s later (~3.0 s). The fingertips reach 4.1 cm
# past the tool point, so they meet the bar ~3-4 cm before the grasp
JAWS_ON_APPROACH = False
JAWS_OPEN_BY_M = 0.06
# The node's open_hook_home_ahead: (preset name) -> the arm node's joints for it (7, rad; its presets.<name>, which
# go_to_preset goes to), or None when it cannot say. Set: the way to HOOK_HOME_PRESET is planned while the arm backs
# off the bar (HomeAhead), and run when the back-off has ended. None: go_to_preset after the back-off, the arm still
# while the driver plans it
PRESET_JOINTS = None
REPLAN_DEG = 1.0  # after the grasp, the swing is planned again from the real joints if they are further than this off
# The node's open_grip_check and open_door_angle_check (pull_checks.MODES), for every profile. off: as before.
# Grip: report says when the bar left the jaws during the pull; stop also stops the arm there. Door angle: report
# gives the door's least verified angle in the result; stop also fails a goal whose door is not verified open.
GRIP_CHECK = "off"
DOOR_ANGLE_CHECK = "off"
LAST_CHECKS = {}  # the running open's findings (run clears it; the node puts it in the result)


DOOR_NORMALS = ("handle_model", "handle", "plane", "square")
# per method: two looks' door normals must agree within this (deg). handle_model: the side grasp's estimator calls two
# consecutive fits agreeing within 3 deg ok (11-06 still looks: within 0.7 deg typically, 2.9 at most); handle: on the
# RealSense frames, two looks within 5 deg put 90% of doors within 8.5 deg; plane: 11-04's looks were 31 deg apart
NORMAL_AGREE_DEG = {"handle_model": 3.0, "handle": 5.0, "plane": 10.0, "square": 10.0}


def _make_detector(handle_centre_to_face_m, door_normal="handle_model", hinge_direction=1):
    """The handle detector for one detect_handle. `door_normal` (DOOR_NORMALS): where each look's door normal comes
    from -- handle_model: surface depth beside the SAM 3 mask sets yaw, checked against the printed handle model;
    handle: the bar's front and its plate as
    parallel planes; plane: a door-plane fit over the whole image; square: the door taken as square to the arm."""
    if door_normal == "handle_model":
        from .door_normal import make_detector  # numpy / scipy; the ROS side (open3d) only when called

        return make_detector(handle_centre_to_face_m=handle_centre_to_face_m, hinge_direction=hinge_direction)
    from .perception import HandleDetector  # here, not at import: open3d, which the planning tests don't have

    return HandleDetector(
        handle_centre_to_face_m, door_normal == "square", door_normal == "handle", hinge_direction=hinge_direction
    )


PLACEMENT_CELL_M = 0.05  # constants.PLACEMENT_CELLS' grid step: a handle within half of it of a cell is in that cell
PLACEMENT_SIM_PULL_DEG = 60  # the pull and handle height the cells come from (constants.MOUNTS) ...
PLACEMENT_SIM_Z_M = 0.315
PLACEMENT_Z_TOL_M = 0.05  # ... a handle further than this off that height gets a note that the placement may differ
PLACEMENT_INSET_M = 0.01  # the advice aims this far inside the region (the edge of a cell is where planning gets flaky)
PLACEMENT_DEADBAND_M = 0.02  # ... and never asks for a move smaller than this along an axis: two detections of the same
# placement differ by 1-3 cm (11-09: 2.8 cm between one run's looks), so a 1 cm move is noise -- the source of the
# "1 cm back", then "1 cm closer" advice of 11-09


BASE_MOVES = True  # the running open's base_moves (run sets it): False leaves CELLS_NEEDING_BASE_MOVE out of the advice


def _cells():
    """constants.PLACEMENT_CELLS, less the cells that need the push's wheelchair move when the open may not plan one."""
    cells = [tuple(c) for c in F.PLACEMENT_CELLS or ()]
    if BASE_MOVES:
        return cells
    drop = {(round(cx, 2), round(cy, 2)) for cx, cy in F.CELLS_NEEDING_BASE_MOVE}
    return [c for c in cells if (round(c[0], 2), round(c[1], 2)) not in drop]


def _placement_move(x, y):
    """The smallest handle displacement (dx, dy) (m, arm_mount) that puts the handle (x, y) PLACEMENT_INSET_M inside a
    cell whose four neighbours planned too (constants.PLACEMENT_CELLS: well inside, not on the edge; all cells if none
    is), each axis under PLACEMENT_DEADBAND_M dropped. (0, 0): inside, or close enough that detection noise is larger.
    The nearest POINT of the region, not the nearest cell's centre: a handle already right along one axis gets no move
    along it, and two detections a centimetre apart get the same advice."""
    cells = _cells()
    half = PLACEMENT_CELL_M / 2
    if any(abs(x - cx) <= half and abs(y - cy) <= half for cx, cy in cells):
        return 0.0, 0.0
    have = {(round(cx / PLACEMENT_CELL_M), round(cy / PLACEMENT_CELL_M)) for cx, cy in cells}

    def inside(c):
        i, j = round(c[0] / PLACEMENT_CELL_M), round(c[1] / PLACEMENT_CELL_M)
        return all(n in have for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)))

    pool = [c for c in cells if inside(c)] or cells
    reach = half - PLACEMENT_INSET_M
    moves = [
        (float(np.clip(x, cx - reach, cx + reach)) - x, float(np.clip(y, cy - reach, cy + reach)) - y)
        for cx, cy in pool
    ]
    dx, dy = min(moves, key=lambda m: m[0] ** 2 + m[1] ** 2)
    return (dx if abs(dx) >= PLACEMENT_DEADBAND_M else 0.0), (dy if abs(dy) >= PLACEMENT_DEADBAND_M else 0.0)


def chair_moves(dx, dy):
    """The wheelchair moves (words) that move the handle by (dx, dy) in arm_mount: it moves the other way."""

    def cm(d):
        return f"~{max(1, round(abs(d) * 100))} cm"

    out = []
    if dx < 0:
        out.append(f"move the wheelchair {cm(dx)} closer to the fridge")
    elif dx > 0:
        out.append(f"move the wheelchair {cm(dx)} back from the fridge")
    if dy > 0:
        out.append(f"move the wheelchair {cm(dy)} to its right")
    elif dy < 0:
        out.append(f"move the wheelchair {cm(dy)} to its left")
    return out


def placement_moves(handle, normal):
    """The wheelchair moves (words) that get the handle into the placement that passed in sim, and the handle's move
    (dx, dy); [] when it is inside already (or off by less than detection noise)."""
    x, y = float(handle[0]), float(handle[1])
    yaw = float(np.degrees(np.arctan2(-normal[1], -normal[0])))
    if F.PLACEMENT_CELLS:
        dx, dy = _placement_move(x, y)
    else:  # the box: the nearest point of it, the same deadband
        dx = float(np.clip(x, *F.PLACEMENT_X)) - x
        dy = float(np.clip(y, *F.PLACEMENT_Y)) - y
        dx, dy = (d if abs(d) >= PLACEMENT_DEADBAND_M else 0.0 for d in (dx, dy))
    moves = chair_moves(dx, dy)
    if yaw > F.PLACEMENT_YAW_DEG[1]:
        moves.append(f"turn the wheelchair ~{yaw - F.PLACEMENT_YAW_DEG[1]:.0f} deg so its front swings left")
    elif yaw < F.PLACEMENT_YAW_DEG[0]:
        moves.append(f"turn the wheelchair ~{F.PLACEMENT_YAW_DEG[0] - yaw:.0f} deg so its front swings right")
    return moves, (dx, dy)


def _where(handle, normal):
    yaw = round(float(np.degrees(np.arctan2(-normal[1], -normal[0])))) + 0.0  # + 0.0: no "-0"
    return (
        f"handle at x {float(handle[0]):.2f} y {float(handle[1]):.2f}, door yaw {yaw:+.0f} deg; the open planned in "
        f"sim with x {F.PLACEMENT_X[0]:.2f}-{F.PLACEMENT_X[1]:.2f}, y {F.PLACEMENT_Y[0]:.2f} to "
        f"{F.PLACEMENT_Y[1]:.2f}, yaw {F.PLACEMENT_YAW_DEG[0]:+.0f} to {F.PLACEMENT_YAW_DEG[1]:+.0f}"
    )


def placement_primary(handle, normal):
    """For a refusal that IS about feasibility (no grasp gives a whole open that plans): where to move the wheelchair,
    from the sim's placement; "" when the handle is inside it already."""
    moves, _ = placement_moves(handle, normal)
    if not moves:
        return ""
    return f"\n  Wheelchair placement ({_where(handle, normal)}): " + "; ".join(moves) + "."


def placement_secondary(handle, normal):
    """For a refusal about something else: the same advice, said to be secondary; "" when the handle is inside the
    placement already."""
    moves, _ = placement_moves(handle, normal)
    if not moves:
        return ""
    return (
        "\n  (Separately -- NOT the cause of this stop: the wheelchair is also outside the area where the open "
        f"planned in sim ({_where(handle, normal)}). Once the error above is fixed: " + "; ".join(moves) + ".)"
    )


def placement_advice(handle, normal, start_joints=None, level=True):
    """Where to move the wheelchair to get the handle into the placement that passed in sim (a guide: the open's own
    planning decides, and on a refusal search_placement asks it): logged after every detection."""
    x, y = float(handle[0]), float(handle[1])
    yaw = float(np.degrees(np.arctan2(-normal[1], -normal[0])))
    moves, (dx, dy) = placement_moves(handle, normal)
    lines = [
        f"placement: handle x {x:.3f} y {y:.3f}, yaw {yaw:+.1f} deg (passed in sim: x {F.PLACEMENT_X[0]:.2f}-"
        f"{F.PLACEMENT_X[1]:.2f}, y {F.PLACEMENT_Y[0]:.2f} to {F.PLACEMENT_Y[1]:.2f}, yaw "
        f"{F.PLACEMENT_YAW_DEG[0]:+.0f} to {F.PLACEMENT_YAW_DEG[1]:+.0f})"
    ]
    if dx or dy:
        lines[0] += (
            f"; into where the {PLACEMENT_SIM_PULL_DEG} deg open planned in sim: handle x {x + dx:.2f} y {y + dy:.2f}"
        )
    if F.PLACEMENT_CELLS and abs(float(handle[2]) - PLACEMENT_SIM_Z_M) > PLACEMENT_Z_TOL_M:
        lines.append(
            f"  (that sim had the handle {PLACEMENT_SIM_Z_M:.2f} m above the arm base; this one is "
            f"{float(handle[2]):.2f} m: the placement may differ)"
        )
    lines += [f"  -> {m}" for m in moves] or ["  -> inside that placement (a sim guide: the plan decides)"]
    if len(moves) > 1:
        lines.append("  (re-check after each move: turning the chair also shifts the handle)")
    if level and start_joints is not None and np.degrees(start_joints[0]) < 0:  # that pose is the level arm's
        lines.append(f"  -> start from the web app's Fridge start pose (J1 now {np.degrees(start_joints[0]):.0f} deg)")
    return "\n".join(lines)


_HANDLE_LENGTH = F.MEASURED["handle_length_m"]  # configure sets these two
_DOOR_Z_FROM_HANDLE = (-F.MEASURED["door_below_handle_m"], F.MEASURED["door_above_handle_m"])


EARLY_EMPTY_ATTEMPTS = 3


def configure(
    data_dir,
    mount_tilt_deg=0,
    door_normal="handle_model",
    grasp="auto",
    *,
    hinge_side="left",
    early_empty_view_switch=False,
    preflight_s=None,
    release_back_off_min_m=0.0,
    look_max_age_s=0.0,
    hook_preflight_s=None,
    hook_approach_plan_s=None,
    hook_library_refuse=None,
    jaws_on_approach=None,
    hook_let_go=None,
    hook_lags_deg=None,
    hook_force=None,
    hook_firm_deg=None,
    hook_relax_force_n=None,
    hook_lineup_m=None,
    grasp_deeper_m=0.0,
    hook_home_preset="",
    hook_hold_before_release=False,
    hook_tilt_deg=25,
    swing_checks="pose",
    pull_kq=None,
    pull_zeta=None,
    pull_torque_limit=None,
    pull_path_tol_rad=None,
    grip_check="off",
    door_angle_check="off",
    push_first=(),
    release_replan="search",
    plan_during_pull=False,
    release_reuse_m=None,
    push_point_deg=None,
    replan_while_releasing=False,
    cabinet_bay_file="",
    cabinet_inflation_m=0.0,
    **measured,
):
    """Everything the detection and the door model need from the fridge: call once at startup. `mount_tilt_deg`: a key
    of constants.MOUNTS. `door_normal`: how each look measures the door's direction (_make_detector, DOOR_NORMALS;
    handle_model and handle need SAM 3's mask). `grasp`: constants.GRASPS. `measured`: constants.MEASURED's names."""
    if door_normal not in DOOR_NORMALS:
        raise ValueError(f"door_normal must be one of {', '.join(DOOR_NORMALS)}, not {door_normal!r}")
    if hinge_side not in ("left", "right"):
        raise ValueError("hinge_side must be left or right when facing the fridge")
    hinge_direction = 1 if hinge_side == "left" else -1
    global _HANDLE_LENGTH, _DOOR_Z_FROM_HANDLE, OPEN_PREFLIGHT_S, LOOK_MAX_AGE_S
    global OPEN_POLICY_S, FRONT_SEARCH_S, SIDE_FIXED_SEARCH_S, HOOK_PREFLIGHT_S, HOOK_LAGS_DEG
    global GRIP_CHECK, DOOR_ANGLE_CHECK, HOOK_FORCE, HOOK_FIRM_DEG, HOOK_RELAX_MAX_FORCE_N, HOOK_LINEUP_M
    global HOOK_HOME_PRESET, HOOK_TILT_DEG, HOOK_APPROACH_PLAN_S, LIBRARY_REFUSE, JAWS_ON_APPROACH, HOOK_LET_GO
    HOOK_HOME_PRESET = str(hook_home_preset)
    P.HOLD_BEFORE_RELEASE = bool(hook_hold_before_release)
    if not -40 <= int(hook_tilt_deg) <= 40:
        raise ValueError("open_hook_tilt_deg must be from -40 to 40 deg")
    HOOK_TILT_DEG = int(hook_tilt_deg)
    if swing_checks not in ("pose", "stretch", "local"):
        raise ValueError("open_swing_checks must be pose, stretch or local")
    pl.SEGMENT_CHECKS = swing_checks
    if hook_lineup_m is not None:
        if hook_lineup_m != 0 and not 0.05 <= hook_lineup_m <= 0.20:
            raise ValueError("open_hook_lineup_m must be 0 (the front grasp's) or from 0.05 to 0.20 m")
        HOOK_LINEUP_M = float(hook_lineup_m)
    if not 0 <= grasp_deeper_m <= 0.02:
        raise ValueError("open_grasp_deeper_m must be from 0 to 0.02 m")
    if pull_kq is not None:
        kq, limit, tol = (np.asarray(v, float) for v in (pull_kq, pull_torque_limit, pull_path_tol_rad))
        if kq.shape != (7,) or not ((kq > 0) & (kq <= 400)).all():
            raise ValueError("open_pull_kq must be seven values from 0 to 400 N m/rad")
        if limit.shape != (7,) or not ((limit > 0) & (limit <= F.PULL_GAINS["torque_limit"])).all():
            raise ValueError(f"open_pull_torque_limit must be seven values up to {F.PULL_GAINS['torque_limit']}")
        if tol.shape != (7,) or not ((tol >= 0.05) & (tol <= 0.5)).all():
            raise ValueError("open_pull_path_tol_rad must be seven values from 0.05 to 0.5 rad")
        if not 0.3 <= pull_zeta <= 2.0:
            raise ValueError("open_pull_zeta must be from 0.3 to 2")
        F.PULL_GAINS = {"kq": tuple(kq), "zeta": float(pull_zeta), "torque_limit": tuple(limit)}
        F.PULL_PATH_TOL_RAD = tuple(tol)
    if hook_firm_deg is not None:
        if hook_firm_deg != 0 and not HOOK_FIRM_RANGE_DEG[0] <= hook_firm_deg <= HOOK_FIRM_RANGE_DEG[1]:
            raise ValueError("open_hook_firm_deg must be 0 (off) or from 6 to 30 deg")
        HOOK_FIRM_DEG = float(hook_firm_deg)
    if hook_relax_force_n is not None:
        if not np.isfinite(hook_relax_force_n) or not hook_relax_force_n > 0:
            raise ValueError("open_hook_relax_force_n must be positive")
        HOOK_RELAX_MAX_FORCE_N = float(hook_relax_force_n)
    if hook_force is not None:
        if not 0.0 <= hook_force <= 1.0:
            raise ValueError("open_hook_force must be from 0 to 1")
        HOOK_FORCE = float(hook_force)
    if hook_lags_deg is not None:
        lags = tuple(float(lag) for lag in hook_lags_deg)
        if not lags or not all(0.0 <= lag <= HOOK_ANGLE_DEG for lag in lags):
            raise ValueError(f"open_hook_lags_deg must be one or more angles from 0 to {HOOK_ANGLE_DEG:g} deg")
        HOOK_LAGS_DEG = lags
    if hook_preflight_s is not None:
        if not hook_preflight_s > 0:
            raise ValueError("open_hook_preflight_s must be positive")
        HOOK_PREFLIGHT_S = float(hook_preflight_s)
    if hook_approach_plan_s is not None:
        if hook_approach_plan_s < 0:
            raise ValueError("open_hook_approach_plan_s must be 0 (no limit) or positive")
        HOOK_APPROACH_PLAN_S = float(hook_approach_plan_s)
    if hook_library_refuse is not None:
        LIBRARY_REFUSE = bool(hook_library_refuse)
    if jaws_on_approach is not None:
        JAWS_ON_APPROACH = bool(jaws_on_approach)
    if hook_let_go is not None:
        HOOK_LET_GO = bool(hook_let_go)
    P.configure_planning(
        push_first, release_replan, plan_during_pull, release_reuse_m, push_point_deg, replan_while_releasing
    )
    GRIP_CHECK = C.mode(grip_check, "open_grip_check")
    DOOR_ANGLE_CHECK = C.mode(door_angle_check, "open_door_angle_check")
    if look_max_age_s < 0:
        raise ValueError("open_look_max_age_s must be 0 (no limit) or positive")
    LOOK_MAX_AGE_S = float(look_max_age_s)
    if preflight_s is not None:
        if not preflight_s > 0:
            raise ValueError("open_preflight_s must be positive")
        OPEN_PREFLIGHT_S = float(preflight_s)
        # grasp auto's three limits were set with the 8 s default on a desktop planner: they keep their proportion to
        # it, so a larger budget for a slower planner reaches the automatic search too
        scale = OPEN_PREFLIGHT_S / _DEFAULT_PREFLIGHT_S
        OPEN_POLICY_S, FRONT_SEARCH_S, SIDE_FIXED_SEARCH_S = (scale * limit for limit in _DEFAULT_POLICY_S)
    if release_back_off_min_m and not 0.04 <= release_back_off_min_m <= F.SIDE_BACK_OFF_M:
        raise ValueError(f"open_release_back_off_min_m must be 0 (off) or 0.04 to {F.SIDE_BACK_OFF_M} m")
    F.SIDE_BACK_OFF_MIN_M = float(release_back_off_min_m)
    m = {**F.MEASURED, **measured}
    bay_model = {}
    if cabinet_bay_file:
        if not np.isfinite(cabinet_inflation_m) or cabinet_inflation_m < 0:
            raise ValueError("cabinet_inflation_m must be finite and nonnegative")
        if m["side_counter_width_m"] > 0:
            raise ValueError("choose cabinet_bay_file or side counters")
        profile = yaml.safe_load(Path(cabinet_bay_file).read_text())
        height = float(profile["handle_height_m"])
        boxes = profile["cabinet_bay"]
        if not np.isfinite(height) or height <= 0 or not isinstance(boxes, list) or not boxes:
            raise ValueError("cabinet_bay_file must specify a positive handle height and nonempty cabinet boxes")
        faces = np.asarray(profile.get("inflation_faces", np.ones((3, 2))), float)
        if faces.shape != (3, 2) or not np.isin(faces, (0, 1)).all():
            raise ValueError("cabinet inflation_faces must be three [negative, positive] pairs of 0 or 1")
        settle_margin = float(profile.get("push_settle_margin_deg", 0.0))
        if not np.isfinite(settle_margin) or not 0 <= settle_margin <= 110 - F.PUSH_OPEN_TO_DEG:
            raise ValueError("cabinet push_settle_margin_deg must keep the push target between 90 and 110 degrees")
        bay_model = dict(
            cabinet_bay=boxes,
            cabinet_push_settle_margin=settle_margin,
            cabinet_handle_height=height,
            cabinet_inflation=cabinet_inflation_m,
            cabinet_inflation_faces=faces.tolist(),
        )
    _HANDLE_LENGTH = float(m["handle_length_m"])
    configure_handle(_HANDLE_LENGTH)
    _DOOR_Z_FROM_HANDLE = (-m["door_below_handle_m"], m["door_above_handle_m"])
    F.configure(data_dir, mount_tilt_deg, grasp)
    mount = F.MOUNTS[mount_tilt_deg]
    # the hinge and the door's face from the handle (where the fingers close), as they are measured. The offset in the
    # door's frame: into it, along it, up. A wrong one drags the door or the fridge during the swing
    hinge_offset = np.array(
        [
            m["handle_centre_to_face_m"] + m["pin_behind_face_m"],
            hinge_direction * m["hinge_along_door_m"],
            0.0,
        ]
    )
    shared.configure(
        MAKE_DETECTOR=partial(_make_detector, m["handle_centre_to_face_m"], door_normal, hinge_direction),
        FIND_HINGE=shared.hinge_measured(hinge_offset, from_handle=True),
        GRIP_EXT=shared.GRASP_PADS_PAST_TOOL - F.HANDLE_BAR_CENTER_DEPTH_M,
        VERTICAL_CORR=F.VERTICAL_CORR,
        GRASP_X_ADJUST=float(grasp_deeper_m),
        GRASP_FORCE=F.GRASP_FORCE,
        # no gates on where the handle is or how high the grasp is: cuRobo's plans decide what can be done
        PLAUSIBLE_X=None,
        PLAUSIBLE_Y=None,
        PLAUSIBLE_Z=None,
        MIN_Z=None,
        MAX_Z=None,
        HINGE_RADIUS_RANGE=None,  # the measured hinge is always hinge_along_door_m from the grasp
        # no detected hinge to compare: the two looks' door normals directly
        NORMAL_AGREE_DEG=NORMAL_AGREE_DEG[door_normal],
        MAX_REACH=mount["max_reach"],  # a grasp further out refuses before planning, with the placement advice
        PLACEMENT_NOTE=partial(placement_advice, level=mount_tilt_deg == 0),
        DOOR_MODEL=dict(
            face_behind_grasp=m["handle_centre_to_face_m"],
            door_t=m["door_depth_m"],
            door_past_handle=m["door_width_m"] - m["hinge_along_door_m"],
            body_depth=m["body_depth_m"],
            body_width=m["body_width_m"],
            body_height=m["body_height_m"],
            support_height=m["support_height_m"],
            support_floor_z=m["support_floor_z_m"],
            side_width=m["side_counter_width_m"],
            counter_body_gap=m["side_counter_body_gap_m"],
            **bay_model,
        ),
        DOOR_FACE_BEHIND_HANDLE=m["handle_centre_to_face_m"],
        DOOR_Z_FROM_HANDLE=_DOOR_Z_FROM_HANDLE,  # the camera sees only part of it
        KEEP_ARM_IN_FRAMES=True,
        EARLY_EMPTY_ATTEMPTS=(
            EARLY_EMPTY_ATTEMPTS if early_empty_view_switch and os.getenv("FRIDGE_LEGACY_LOOK_RETRIES") != "1" else None
        ),
    )


def grasp_offset_limit():
    """How far above or below the middle of the bar the grasp may be (m): the finger pads stay GRASP_END_MARGIN_M in
    from either end of the measured bar."""
    return max(0.0, _HANDLE_LENGTH / 2 - F.GRASP_END_MARGIN_M)


def set_grasp_offset(offset):
    """Grasp `offset` (m) above the detected middle of the bar (below if negative) for this run; Refused beyond
    grasp_offset_limit. door_common's grasp height is the bar's middle + VERTICAL_CORR, and the door's top and bottom
    are placed from that grasp height (DOOR_Z_FROM_HANDLE), so both move with the offset."""
    limit = grasp_offset_limit()
    if abs(offset) > limit + 1e-9:
        raise Refused(
            f"grasp_offset_m {offset:+.3f} is off the handle: at most +-{limit:.3f} for a "
            f"{_HANDLE_LENGTH * 100:.1f} cm bar (handle_length_m), keeping the finger pads "
            f"{F.GRASP_END_MARGIN_M * 100:.0f} cm in from its ends."
        )
    lo, hi = _DOOR_Z_FROM_HANDLE
    shared.configure(VERTICAL_CORR=F.VERTICAL_CORR + offset, DOOR_Z_FROM_HANDLE=(lo - offset, hi - offset))
    if offset:
        say(f"grasping {abs(offset) * 100:.1f} cm {'above' if offset > 0 else 'below'} the middle of the bar")


# --- the door, the grasp, the swing -----------------------------------------------------------------------------------


def opening_sign(n, hinge, handle):
    """DoorFrame's sense for a door that opens toward the arm (its free edge moves out along the closed normal `n`)."""
    n2 = np.asarray(n, float)[:2] / np.linalg.norm(np.asarray(n, float)[:2])
    e = np.asarray(handle, float)[:2] - np.asarray(hinge, float)[:2]
    e -= n2 * (e @ n2)
    return 1.0 if (-e[1] * n2[0] + e[0] * n2[1]) > 0 else -1.0


def closed_door(geom, h, grasp_pos, cand=None):
    """The door dict of the closed door: the door file's fields, from the detection `geom`, the handle `h` and the
    grasp's tool point (`grasp_pos`: the door's frame is built on it). `cand`: the grasp (grasp_candidates'), if the
    hand holds the door anywhere but at grasp_pos (the side grasp: grasp_pos is then side_grasp.door_reference): where
    it holds the bar (closed_hold_pos, and hold_in_tool: that point in the tool frame), which the door's angle is read
    from (hand_angle), and where the front grasp would have held it (front_hold)."""
    hold, in_tool = np.asarray(grasp_pos, float), np.zeros(3)
    if cand is not None and cand.get("bar") is not None:
        hold = np.asarray(cand["bar"], float)
        in_tool = R.from_quat(cand["quat"]).inv().apply(hold - np.asarray(cand["pos"], float))
    n, hinge = np.asarray(geom["n"], float), np.asarray(geom["hinge"], float)
    door = dict(
        closed_normal=list(n),
        closed_grasp_pos=list(map(float, grasp_pos)),
        closed_handle=list(map(float, h)),
        handle_mid_z=float(geom["h_raw"][2] + F.VERTICAL_CORR),
        door_z=list(map(float, h[2] + np.asarray(shared.DOOR_Z_FROM_HANDLE))),
        hinge=list(hinge),
        door_open_deg=0.0,
        handle_length_m=_HANDLE_LENGTH,
        closed_hold_pos=list(map(float, hold)),
        hold_in_tool=list(map(float, in_tool)),
        grasp=("side" if cand.get("side") else "front") if cand is not None else F.GRASP,
        **({"front_hold": list(map(float, cand["front"]))} if cand is not None and cand.get("front") else {}),
        **shared.door_model(n, grasp_pos, h),
    )
    if door.get("cabinet_bay"):
        look_handle = list(map(float, geom["h_raw"]))
        anchor = geom.get("cabinet_anchor")
        if anchor is None:
            anchor = [*look_handle, float(np.arctan2(-n[1], -n[0]))]
        door["cabinet_anchor"] = anchor
        door["cabinet_sweep_handle_z"] = look_handle[2]
        door["support_floor_z"] = anchor[2] - door.pop("cabinet_handle_height")
        if geom.get("grasp_retry"):
            # A fresh grasp validates the standard push from a new look.
            # Do not extend it using the original look's settling margin.
            door["cabinet_push_settle_margin"] = 0.0
    door["open_sign"] = opening_sign(n, hinge, h)
    return door


def swung(pos, quat, hinge, sign, deg):
    """Tool pose (`pos`, `quat`) carried round the vertical hinge axis through `hinge` with the door, `deg` open."""
    rot = R.from_euler("z", sign * deg, degrees=True)
    p = np.asarray(pos, float) - np.asarray(hinge, float)
    return np.asarray(hinge, float) + rot.apply(p), (rot * R.from_quat(quat)).as_quat()


def hand_angle(door, ee):
    """The door's opening (deg, signed as DoorFrame.angle_of) from the hand holding the handle at tool pose `ee` (x y
    z qx qy qz qw): how far the point it holds the bar by (hold_in_tool) has turned about the hinge from where it was
    on the closed door (closed_hold_pos). A door file without them: the tool point against closed_grasp_pos."""
    ref = np.asarray(door.get("closed_hold_pos") or door["closed_grasp_pos"], float)[:2]
    p = np.asarray(ee[:3], float)
    if door.get("hold_in_tool") is not None and len(ee) >= 7:
        p = p + R.from_quat(np.asarray(ee[3:7], float)).apply(np.asarray(door["hold_in_tool"], float))
    d = p[:2] - np.asarray(door["hinge"], float)[:2]
    g = ref - np.asarray(door["hinge"], float)[:2]
    return float(np.degrees(np.arctan2(g[0] * d[1] - g[1] * d[0], g @ d)))


class ArcTrace:
    """While it is open (`with`): the tool's position (x y, arm_mount) every 1/HINGE_FIT_HZ s, while the gripper is
    closed -- the hand on the handle, so the path is the door's arc. With `hold` (the door file's hold_in_tool) also
    the held point of the bar (held_xy): on the door's arc however the hand turns about the bar."""

    def __init__(self, ai, hold=None):
        self.ai, self.xy, self.held_xy = ai, [], []
        self.hold = None if hold is None else np.asarray(hold, float)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2.0)

    def sample(self):
        st = self.ai.get_state()
        if float(st["gripper_pos"]) > 0.5:
            ee = np.asarray(st["ee_pos"], float)
            self.xy.append(ee[:2])
            if self.hold is not None and len(ee) >= 7:
                self.held_xy.append((ee[:3] + R.from_quat(ee[3:7]).apply(self.hold))[:2])
        return st

    def _sample(self):
        while not self._stop.wait(1.0 / F.HINGE_FIT_HZ):
            try:
                self.sample()
            except Exception:  # a missed sample only thins the fit
                pass


class HookLoadTrace(ArcTrace):
    """ArcTrace, and the arm wrench's resisting moment about the hinge during the last moving part of the pull. The
    moment is reported only: a door swinging freely on its hinge resists with almost nothing (WS11-MON4: -0.085 to
    0.107 N m over ten held pulls), so it cannot say whether the bar is still in the jaws: pull_checks.GripWatch
    does."""

    def __init__(self, ai, door):
        super().__init__(ai, door.get("hold_in_tool"))
        self.door = door
        self.hinge = np.asarray(door["hinge"], float)
        self.sign = door["open_sign"]
        self.samples = []

    def sample(self):
        st = super().sample()
        pose = st["ee_pos"]
        angle = self.sign * hand_angle(self.door, pose)
        if not HOOK_LOAD_WINDOW_DEG[0] <= angle <= HOOK_LOAD_WINDOW_DEG[1]:
            return st
        wrench = self.ai.ee_state()
        if wrench.frame_id != "arm_mount":
            return st
        # The driver reports the environment's external wrench at the flange in arm_mount.
        radius = np.asarray(wrench.position) - self.hinge
        moment = self.sign * (np.cross(radius, wrench.force)[2] + wrench.torque[2])
        if np.isfinite(moment):
            self.samples.append(float(moment))
        return st

    def moment(self):
        load = -float(np.median(self.samples)) if self.samples else float("nan")
        say(
            f"  hook late pull: {load:.3f} N m resisting hinge moment from {len(self.samples)} samples "
            "(reported only: a free door gives none)"
        )
        return load


def fit_circle(xy):
    """The least-squares circle through points `xy` (N, 2): (centre, radius, RMS off it m, the arc it spans deg)."""
    p = np.asarray(xy, float)
    cx, cy, c = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p**2).sum(axis=1), rcond=None)[0]
    centre = np.array([cx, cy])
    r = float(np.sqrt(c + cx**2 + cy**2))
    d = p - centre
    rms = float(np.sqrt(np.mean((np.linalg.norm(d, axis=1) - r) ** 2)))
    span = float(np.degrees(np.ptp(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))))
    return centre, r, rms, span


def record_swing_hinge(xy):
    """The hinge from the swing's path `xy` (ArcTrace), into the door file (hinge and hinge_pivot) when the fit is
    good (HINGE_FIT_*); else the estimate stays. Also says it as the node's measured offset, from the handle. Returns
    True when the door file has the fitted hinge."""
    if len(xy) < 10:
        say(f"  hinge from the swing: {len(xy)} samples with the gripper closed -- not fitted, the estimate stays")
        return False
    door = load_door()
    old = np.asarray(door["hinge"], float)
    centre, r, rms, span = fit_circle(xy)
    shift = float(np.linalg.norm(centre - old[:2]))
    n = np.asarray(door["closed_normal"], float)[:2]
    n /= np.linalg.norm(n)
    d = centre - np.asarray(door["closed_handle"], float)[:2]
    into, along = float(d @ -n), float(d @ np.array([n[1], -n[0]]))  # as hinge_measured: -n, n x z
    msg = (
        f"hinge from the swing's arc: {np.round(centre, 4)}, radius {r:.3f} m, {rms * 1000:.1f} mm RMS over "
        f"{span:.0f} deg, {shift * 100:.1f} cm from the estimate (from the handle: {into:.3f} m into the door, "
        f"{along:.3f} m along it)"
    )
    if span < F.HINGE_FIT_MIN_DEG or rms > F.HINGE_FIT_MAX_RMS_M or shift > F.HINGE_FIT_MAX_SHIFT_M:
        say(
            f"  {msg} -- not used (needs {F.HINGE_FIT_MIN_DEG:.0f} deg, {F.HINGE_FIT_MAX_RMS_M * 1000:.0f} mm RMS, "
            f"{F.HINGE_FIT_MAX_SHIFT_M * 100:.0f} cm): the estimate stays"
        )
        return False
    hinge = [float(centre[0]), float(centre[1]), float(old[2])]
    save_door_geometry(hinge=hinge, hinge_pivot=hinge, hinge_estimate=old.tolist())
    say(f"  {msg} -- the door file's hinge now")
    return True


def record_hand_angle(ee):
    """After the swing, the hand still on the handle: the door's angle and sense from it, into the door file (as
    door_common's record_door_angle, read against where the hand held the closed door)."""
    door = load_door()
    a = hand_angle(door, ee)
    save_door_geometry(door_open_deg=abs(a), open_sign=float(np.sign(a) or 1.0))


def grasp_candidates(geom, grasp=None, pitches=None):
    """The grasps tried, in order: each tilt (+ nose-down, - nose-up), the hand up then upside down (fingers across the
    bar both ways). Dicts {pitch, flip, h, pos, quat}. A tilt whose grasp door_common refuses (beyond MAX_REACH) is
    skipped. The side grasp (F.GRASP "side"): side_grasp.candidates."""
    if (grasp or F.GRASP) in ("auto", "side"):
        return S.candidates(geom)
    out = []
    for pitch in F.GRASP_PITCHES_DEG if pitches is None else pitches:
        try:
            with quiet():
                h, g = shared.grasp_pose(geom["h_raw"], geom["orient"], geom["n"], pitch)
        except Refused as e:
            say(f"  tilt {pitch:2d} deg: {e}")
            continue
        for flip in (False, True):
            quat = np.asarray(g.orientation, float)
            if flip:
                quat = (R.from_quat(quat) * R.from_euler("z", 180, degrees=True)).as_quat()
            pos = np.asarray(g.position, float)
            if geom.get("grasp_retry"):
                # Try a slightly shallower bite after the re-look, within the printed bar.
                pos = pos + F.GRASP_RETRY_OUT_M * np.asarray(geom["n"], float)
            out.append(dict(pitch=pitch, flip=flip, h=np.asarray(h, float), pos=pos, quat=quat))
    return out


def lineup_point(cand, standoff):
    """`standoff` straight back from the grasp along its level approach (= out of the door face)."""
    approach = R.from_quat(cand["quat"]).as_matrix()[:, 2]
    approach[2] = 0.0
    return cand["pos"] - approach / np.linalg.norm(approach) * standoff


def approach_goals(model, cand, standoff, q_lineup=None, lineup_label=None):
    """To the line-up point (a free leg; or a joint-space one to `q_lineup`, cuRobo's joints for it), then straight in
    (the side grasp: the slide along the door, against side_grasp.hold_world). `lineup_label`: the joint leg's label
    (default: another arm configuration's)."""
    pre = lineup_point(cand, standoff)
    if q_lineup is None:
        first = pl.free(
            pre,
            cand["quat"],
            f"line up {standoff * 100:.0f} cm out",
            model.full(0.0),
            blend=0.03,
            world_label="the closed door",
        )
    else:
        first = pl.to_joints(
            q_lineup,
            pre,
            cand["quat"],
            lineup_label or f"line up {standoff * 100:.0f} cm out (other arm configuration)",
            model.full(0.0),
            blend=0.03,
            world_label="the closed door",
        )
    if cand.get("side"):
        return [
            first,
            pl.line(
                cand["pos"],
                cand["quat"],
                "slide in to the handle",
                hand_world(model, 0.0),
                world_label="the closed door, the side grasp's window (face recessed)",
            ),
        ]
    return [
        first,
        pl.line(
            cand["pos"],
            cand["quat"],
            "straight in to the handle",
            hand_world(model, 0.0),
            world_label="the closed door, hand window",
        ),
    ]


def standoffs(cand):
    """The line-up distances tried for grasp `cand`, in order: the one that worked before first (cand["proven"])."""
    return proven.first(
        (cand.get("proven") or {}).get("standoff"), F.SIDE_SLIDE_M if cand.get("side") else F.PREGRASP_STANDOFF_M
    )


def hand_lags(cand):
    """List side hand lags with the previously successful lag first."""
    if not cand.get("side"):
        return [0.0]
    return proven.first((cand.get("proven") or {}).get("lag"), F.SIDE_HAND_LAGS_DEG)


def proven_file():
    """The record of the grasps that planned and ran (proven.py), next to the door file."""
    return dc.DOOR_FILE.parent / proven.FILE_NAME


@timing.timed("debug_proven")
def record_proven(plan, geom, source):
    """Record `plan`'s grasp as one that worked (`source`: "plan" or "arm"), for the next search to try first."""
    err = proven.record(
        proven_file(), proven.make_record(plan["door"]["grasp"], plan, geom["h_raw"], geom["n"], source)
    )
    if err:
        say(f"  (could not record the grasp that worked: {err})")


def hand_world(model, deg):
    """The door open `deg` with a window round the hand on the handle (and the handle) left out: onto or off it. The
    side grasp's: side_grasp.hold_world."""
    if model.door.get("grasp") == "side":
        return S.hold_world(model, (deg,))
    return model.holding(
        (deg,), model.df.u_handle, float(model.door["handle_mid_z"]), F.HAND_WINDOW_U_M, F.HAND_WINDOW_Z_M
    )


def swing_goals(model, cand, swing, lag=0.0, span=None, lag_from=0.0):
    """Holding the handle: ONE leg round the hinge with the door to exactly `swing` deg, the hand turning with it,
    ending at rest there (the gripper opens only after: user, 11-09). Points every SWING_POINT_DEG along the arc (local
    IK through them). The side grasp: the hand turns about the bar `lag` deg less than the door
    (side_grasp.swing_poses), and each step is checked against the door where it is then, too (side_grasp.swing_worlds:
    its arm runs alongside the door). `span`: only the part of that swing between these two door angles (the hook's
    firm pull and the rest); `lag_from`: side_grasp.swing_poses'. Returns [goal]."""
    df = model.df
    a, b = span or (0.0, swing)
    n = max(2, int(np.ceil((b - a) / SWING_POINT_DEG)))
    degs = [a + (b - a) * k / n for k in range(1, n + 1)]
    if cand.get("side") or cand.get("hook"):
        poses = S.swing_poses(cand, df, swing, lag, degs, lag_from)
    else:
        poses = [swung(cand["pos"], cand["quat"], df.hinge, df.sign, d) for d in degs]
    # the door turns with the hand, so no one world can hold it: the swing is checked against the cabinet (with the
    # planner's chair layers and the arm itself), as the old planner's pull was
    goal = pl.through(
        poses,
        f"swing to {b:.0f} deg",
        model.cabinet(),
        world_label="the cabinet (the door turns with the hand)",
        segment_worlds=S.swing_worlds(model, degs, start_deg=a) if cand.get("side") or cand.get("hook") else None,
    )
    if cand.get("hook"):
        # Speed up the middle of the stroke, keeping the original cap as the
        # door approaches the late-pull retention window.
        contact_scale = rammp_arm.JOINT_SPEED * rammp_arm.contact_speed_scale() / pl.LOCAL_JOINT_SPEED
        goal.speed = min(HOOK_EARLY_PULL_SCALE, contact_scale * HOOK_EARLY_PULL_SPEEDUP)
        goal.caps = [min(1.0, contact_scale / goal.speed) if deg >= HOOK_SLOW_FROM_DEG else 1.0 for deg in degs]
    return [goal]


SWING_POINT_DEG = 2.0  # the swing's path: a pose every this much door


def seeds(q0):
    """Start joints for planning the line-up from other arm configurations (ALT_CONFIG_SEEDS)."""
    out = []
    for kind, deg in F.ALT_CONFIG_SEEDS:
        q = np.array(q0, float)
        if kind == "J3":
            q[2] += np.radians(deg)
        else:  # the other wrist branch: the same hand
            q[4], q[5], q[6] = q[4] + np.pi, -q[5], q[6] + np.pi
        out.append((f"{kind} {deg:+.0f}" if kind == "J3" else "wrist flipped", q))
    return out


class Infeasible(Refused):
    """The live placement did not yield a complete motion within preflight."""

    def __init__(self, message, *, payload=None):
        super().__init__(message)
        self.payload = payload


class StagingRequired(Refused):
    def __init__(self, payload):
        self.payload = {"executed": False, **payload}
        super().__init__(payload["reason"] + " -- " + payload["staging_reason"])


OPEN_PREFLIGHT_S = 8.0
# The open moves on the handle and door its look measured, however long the search then took. Past this age (s) at the
# first motion it refuses instead, and the next goal looks again; 0 = no limit
LOOK_MAX_AGE_S = 0.0
OPEN_POLICY_S = 20.0
FRONT_SEARCH_S = 12.0
SIDE_FIXED_SEARCH_S = 7.0
_DEFAULT_PREFLIGHT_S = OPEN_PREFLIGHT_S
_DEFAULT_POLICY_S = (OPEN_POLICY_S, FRONT_SEARCH_S, SIDE_FIXED_SEARCH_S)


def base_rotation_hint(normal):
    yaw = float(np.degrees(np.arctan2(-normal[1], -normal[0])))
    correction = yaw - float(np.clip(yaw, *F.PLACEMENT_YAW_DEG))
    if correction:
        direction = "left" if correction > 0 else "right"
        return {"base_rotation_deg": correction, "suggestion": f"Rotate base by {abs(correction):.1f}° {direction}."}
    return {}


def plan_open(planner, geom, q0, swing, after, *, staging=None, adaptive_pull=False, progress=None, prediction=None):
    """Plan the live open with one deadline shared by all strategies."""
    policy = F.GRASP == "auto" and adaptive_pull and isinstance(after, PushOpen)
    previous_deadline = planner.deadline
    start = time.monotonic()
    plans, plan_s = planner.plans, planner.plan_s
    deadline = start + (OPEN_POLICY_S if policy else OPEN_PREFLIGHT_S)
    if previous_deadline is not None:
        deadline = min(deadline, previous_deadline)
    strategies = (
        (("front", True, FRONT_SEARCH_S), ("side", False, SIDE_FIXED_SEARCH_S), ("side", True, OPEN_POLICY_S))
        if policy
        else (("side" if F.GRASP == "auto" else F.GRASP, adaptive_pull, OPEN_PREFLIGHT_S),)
    )
    if prediction is not None:
        strategies = tuple(sorted(strategies, key=lambda strategy: strategy[0] != prediction["grasp"]))
    diagnostics = []
    failure = None
    sweep_failure = None
    try:
        for grasp, adaptive, limit in strategies:
            now = time.monotonic()
            if now >= deadline:
                break
            planner.deadline = min(now + limit, deadline)
            if progress is not None:
                detail = "adaptive pull" if adaptive else f"{swing:g}° pull"
                progress(min(0.99, (now - start) / (deadline - start)), f"Planning {grasp} grasp, {detail}")
            try:
                result = _plan_open(
                    planner,
                    geom,
                    np.asarray(q0),
                    swing,
                    after,
                    diagnostics,
                    staging,
                    adaptive,
                    grasp,
                    prediction=prediction,
                )
                planner.check_deadline()
                return result
            except SweepBlocked as e:
                sweep_failure = e
            except (Infeasible, pl.OverBudget) as e:
                failure = e
        if failure is not None:
            raise failure
        if sweep_failure is not None:
            raise sweep_failure
        raise pl.OverBudget("open preflight deadline reached")
    except SweepBlocked as e:
        raise Infeasible(str(e), payload=e.payload) from e
    except (Infeasible, pl.OverBudget) as e:
        counts = Counter("line-up" if item["stage"].startswith("line up") else item["stage"] for item in diagnostics)
        raise Infeasible(
            str(e),
            payload={
                "executed": False,
                "reason": str(e),
                "failure_counts": dict(counts.most_common(4)),
                "candidates": diagnostics,
                **base_rotation_hint(geom["n"]),
            },
        ) from e
    finally:
        planner.deadline = previous_deadline
        # how much of the budget (open_preflight_s) this planner needs: the number to read before raising or lowering it
        plans = planner.plans - plans
        say(
            f"  open preflight: {time.monotonic() - start:.1f} s of the {deadline - start:.0f} s allowed, {plans} plans"
            + (f", {(planner.plan_s - plan_s) / plans:.2f} s a plan" if plans else "")
        )


def _plan_open(planner, geom, q0, swing, after, diagnostics, staging, adaptive_pull, grasp, *, prediction=None):
    """Plan the whole open from joints `q0` (see the module): every grasp with cuRobo's own arm configuration first,
    then every grasp from the other configurations (seeds). Returns the plan dict; raises Refused (with why)."""
    planner.search()
    cands = grasp_candidates(geom, grasp)
    if not cands:
        raise Infeasible("no grasp: every tilt's grasp is out of reach")
    # the door model is the same for every grasp (the face is placed from the handle); the file keeps the chosen one's
    model = FridgeModel(closed_door(geom, cands[0]["h"], cands[0].get("ref", cands[0]["pos"]), cands[0]))
    push = after if isinstance(after, PushOpen) else None
    adaptive_pull = adaptive_pull and push is not None
    angles = (swing,)
    if adaptive_pull:
        # The gate uses the first angle to identify the full pull that permits a base move.
        angles = (
            P.pull_angles(swing)
            if grasp == "side"
            else (swing,) + tuple(angle for angle in (45, 50, 55) if angle < swing)
        )
    pull_angles = check_open(model, planner.world, angles, push)
    collision = planner.preflight_start(
        model.full(0.0),
        q0,
        np.radians(F.START_JOINTS_DEG) if staging is None else staging,
        grasp_retry=bool(geom.get("grasp_retry")),
    )
    if collision:
        raise StagingRequired(collision)
    # the grasps that worked before first (proven.py), each with its line-up and lag first; the rest in their order
    prefs = proven.preferred(proven.load(proven_file()) + list(F.PROVEN_SEEDS), grasp, geom["h_raw"], geom["n"])
    if prediction is not None and prediction["grasp"] == grasp:
        key = (round(prediction["pitch"]), prediction["flip"])
        prefs = [(key, prediction), *(item for item in prefs if item[0] != key)]
    cands = proven.order(cands, prefs)
    first_tried = [c["proven"] for c in cands if c.get("proven")]
    if first_tried:
        say(f"  tried first (worked before): {'; '.join(proven.describe(r) for r in first_tried)}")
    tried = []

    def fail(name, why, detail=None):
        item = dict(detail or {}, candidate=name)
        item.setdefault("stage", why.partition(":")[0])
        item.setdefault("reason", why)
        diagnostics.append(item)
        tried.append(f"{name}: {why}")
        say("    candidate rejected " + json.dumps(item))

    def side_pull_options(cand, insert_joints, name):
        preferred_lag = hand_lags(cand)[0] if (cand.get("proven") or {}).get("lag") is not None else None
        for angle in pull_angles:
            ranked = []
            for lag in F.SIDE_HAND_LAGS_DEG:
                why, margin = side_sweep_score(planner, model, cand, angle, lag, insert_joints)
                if why:
                    fail(f"{name}, {angle:g}°, lag {lag:g}°", why, {"previous_limit_margin_deg": margin})
                else:
                    ranked.append((lag == preferred_lag, margin, lag))
            for _, _, lag in sorted(ranked, reverse=True):
                yield angle, lag

    def grasp_and_swing(cand, hint_name=None, seed=None, lineup=None):
        """The approach and the swing for grasp `cand` (from another arm configuration: `seed`; or `lineup`, (standoff,
        joints): the side grasp's configurations, side_configs), or None."""
        if cand.get("side"):
            name = S.name(cand)
        else:
            name = f"tilt {cand['pitch']} deg, hand {'upside down' if cand['flip'] else 'up'}"
        if hint_name:
            name += f", {hint_name}"
        for standoff in standoffs(cand) if lineup is None else (lineup[0],):
            q_lineup = None if lineup is None else lineup[1]
            if seed is not None:  # cuRobo's line-up joints, planned from another configuration
                goal = pl.free(
                    lineup_point(cand, standoff),
                    cand["quat"],
                    "line up (from another configuration)",
                    model.full(0.0),
                    world_label="the closed door",
                )
                leg, why = planner.leg(goal, seed)
                if leg is None or not len(leg.q):
                    fail(name, why or "line-up: planner returned no samples", planner.last_failure)
                    continue
                q_lineup = leg.q[-1]
            goals = approach_goals(model, cand, standoff, q_lineup)
            lineup_motion, why = planner.motion(goals[:1], q0, from_arm=True)
            if lineup_motion is None:
                fail(f"{name}, {standoff:.3f} m", why, planner.last_failure)
                continue
            line_goal = goals[0]
            line_pose = (line_goal.pos, line_goal.quat)
            options = iter((angle, 0.0) for angle in sorted(pull_angles))
            if cand.get("side"):
                insert_joints, why, margin = local_path(planner, goals[1:], lineup_motion.q_end, line_pose)
                if insert_joints is None:
                    fail(name, why, {"previous_limit_margin_deg": margin})
                    continue
                options = side_pull_options(cand, insert_joints, name)
            first = next(options, None)
            if first is None:
                continue
            insert, why = planner.motion(goals[1:], lineup_motion.q_end, start_pose=line_pose)
            if insert is None:
                fail(f"{name}, {standoff:.3f} m", why, planner.last_failure)
                if not cand.get("side") and pl.goal_unreachable(why):
                    break
                continue
            approach = pl.Motion(lineup_motion.goals + insert.goals, lineup_motion.legs + insert.legs, q0)
            for angle, lag in chain((first,), options):
                sw, why = planner.motion(
                    swing_goals(model, cand, angle, lag), approach.q_end, start_pose=(cand["pos"], cand["quat"])
                )
                if sw is not None and cand.get("side"):
                    end = (sw.goals[-1].pos, sw.goals[-1].quat)
                    off, why = planner.motion(back_off_goals(model, angle, end), sw.q_end, start_pose=end)
                    if off is None:
                        why, sw = f"swing OK but {why}", None
                if sw is None:
                    fail(name, why)
                    continue
                label = S.name(cand, lag) + (f", {hint_name}" if hint_name else "") if lag else name
                found = dict(
                    name=label,
                    cand=cand,
                    standoff=standoff,
                    approach=approach,
                    swing=sw,
                    hint=hint_name,
                    lag=lag,
                    swing_deg=angle,
                )
                if not adaptive_pull:
                    return found
                complete = after_swing(found)
                if complete is not None:
                    return complete
            if not adaptive_pull:
                break
        return None

    def after_swing(found):
        c = found["cand"]
        door = closed_door(geom, c["h"], c.get("ref", c["pos"]), c)
        sw = found["swing"]
        angle = found["swing_deg"]
        swung_door = opened(door, angle)
        args = (planner, swung_door, sw.q_end, (sw.goals[-1].pos, sw.goals[-1].quat))
        # The normal policy keeps the established pull for a base move. Experimental docking can
        # opt into checked translations after short pulls too.
        if push is not None and P.PLAN_DURING_PULL:
            # open_plan_during_pull: only the exit (release + straight back-off) is planned and checked before motion
            ok, msg = after.plan(*args, in_place=angle < swing if adaptive_pull else None, exit_only=True)
        else:
            ok, msg = after.plan(*args, in_place=angle < swing) if adaptive_pull else after.plan(*args)
        if not ok:
            fail(found["name"], f"after swing: {msg}")
            return None
        phases = [("approach", found["approach"], model.cabinet())]
        if push is not None:
            phases.extend(
                (
                    ("pull", sw, model.cabinet()),
                    ("push" if not push.chair_move else "release", push.motion, FridgeModel(swung_door).cabinet()),
                )
            )
            if push.chair_move:
                moved = FridgeModel(P.shifted(swung_door, push.chair_move, push.chair_dir))
                phases.append(("push after chair move", push.push, moved.cabinet()))
        previous = q0
        for label, motion, obstacles in phases:
            try:
                samples = planner.join(motion, obstacles).joined.q
                if len(samples):
                    if np.max(np.abs(samples[0] - previous)) >= np.radians(pl.START_TOL_DEG):
                        raise Refused("joint discontinuity at the start of the joined trajectory")
                    previous = samples[-1]
            except (pl.OverBudget, pl.PlannerBusy):
                raise
            except Refused as e:
                fail(found["name"], f"{label} join: {e}")
                return None
        say(f"  plan: {found['name']}, line-up {found['standoff'] * 100:.0f} cm out, swing {angle} deg; {msg}")
        return dict(found, door=door, model=model, after_msg=msg)

    def configs(cand):
        return side_configs(planner, model, cand, q0, pull_angles[0])

    try:
        return _search(cands, grasp_and_swing, None if adaptive_pull else after_swing, q0, tried, configs)
    except pl.OverBudget as e:
        raise Infeasible(f"{e}; {len(tried)} grasps failed before it: {why_not(tried)}") from e


def local_path(planner, goals, joints, pose):
    """Follow the same IK branch and step guard as the collision-checked planner legs."""
    q = np.asarray(joints, float)
    margin = planner.limit_margin(q)
    for goal in goals:
        poses, _ = pl.path_poses(goal, np.asarray(pose[0], float), np.asarray(pose[1], float))
        for k, (p, quat) in enumerate(poses):
            planner.check_budget()
            nq, why = planner.fk.ik(p, quat, q)
            if nq is None:
                return None, f"{goal.label}: point {k + 1}/{len(poses)}: {why}", margin
            if np.degrees(np.max(np.abs(nq - q))) > pl.MAX_STEP_DEG:
                return None, f"{goal.label}: point {k + 1}/{len(poses)}: a joint jumps", margin
            q = nq
            margin = min(margin, planner.limit_margin(q))
        pose = (goal.pos, goal.quat)
    return q, "", margin


def side_sweep_score(planner, model, cand, swing, lag, q_grasp):
    (goal,) = swing_goals(model, cand, swing, lag)
    back = back_off_goals(model, swing, (goal.pos, goal.quat))[0]
    _, why, margin = local_path(planner, (goal, back), q_grasp, (cand["pos"], cand["quat"]))
    return why, margin


def side_configs(planner, model, cand, q0, swing):
    """Rank line-up configurations by minimum joint clearance through insert, pull and back-off."""
    standoff = F.SIDE_SLIDE_M[0]
    pos = lineup_point(cand, standoff)
    found = []
    for name, seed in S.config_seeds(q0):
        planner.check_budget()
        q, _ = planner.fk.ik(pos, cand["quat"], seed)
        if q is None:
            continue
        for wrapped in planner.fk.wrist_equivalents(q):
            if any(np.max(np.abs(wrapped - item[2])) < np.radians(S.SAME_CONFIG_DEG) for item in found):
                continue
            goals = approach_goals(model, cand, standoff, wrapped)
            grasp, _, insert_margin = local_path(planner, goals[1:], wrapped, (pos, cand["quat"]))
            if grasp is None:
                continue
            for lag in F.SIDE_HAND_LAGS_DEG:
                why, margin = side_sweep_score(planner, model, cand, swing, lag, grasp)
                if not why:
                    label = name if np.array_equal(wrapped, q) else f"{name}, alternate wrist wrap"
                    found.append((min(insert_margin, margin), label, wrapped))
                    break
    found.sort(key=lambda item: (-item[0], np.max(np.abs(q0 - item[2]))))
    return [(name, (standoff, q)) for _, name, q in found[: F.SIDE_CONFIGS]]


def _search(cands, grasp_and_swing, after_swing, q0, tried, configs=None):
    """The first whole open that plans: for each grasp in `cands`' order (proven.order: what worked before first), its
    approach and swing, then at once what follows the swing -- the first grasp where all of it plans is used, the rest
    are never tried. 1. with cuRobo's own arm configuration; 2. only if no grasp's swing planned at all, from the other
    configurations (seeds), the first that swings per grasp; 3. the side grasp (`configs`: side_configs), if nothing
    gave a whole open, every grasp again from its own other configurations."""
    any_swung = False
    for cand in cands:
        found = grasp_and_swing(cand)
        if found:
            any_swung = True
            done = found if after_swing is None else after_swing(found)
            if done:
                return done
    if not any_swung:
        say(
            f"  no grasp's approach + swing plans with the arm configurations cuRobo chose ({len(tried)} tried); "
            "trying others"
        )
        for cand in cands:
            for hint_name, seed in seeds(q0):
                found = grasp_and_swing(cand, hint_name, seed)
                if found:
                    done = found if after_swing is None else after_swing(found)
                    if done:
                        return done
                    break
    if configs is not None and any(c.get("side") for c in cands):
        say(
            f"  no whole open with the arm configurations tried ({len(tried)} attempts); the side grasp's others "
            f"(up to {F.SIDE_CONFIGS} per grasp, the most wrist room first)"
        )
        for cand in cands:
            for hint_name, lineup in configs(cand):
                found = grasp_and_swing(cand, hint_name, lineup=lineup)
                done = found if after_swing is None else found and after_swing(found)
                if done:
                    return done
    raise Infeasible(f"no grasp gives a whole open that cuRobo plans ({len(tried)} tried): {why_not(tried)}")


PLACEMENT_SEARCH_MOVES_M = (0.05, 0.10, 0.15)  # on a refused open: the handle shifted this far (along each axis and
# both at once), as wheelchair moves would shift it -- after the sim table's own suggestion -- and the open planned
# again there: the advice the planner itself checked
PLACEMENT_SEARCH_S = 30.0  # shared budget for an explicitly requested dry-run placement search


def _shifted_geom(geom, d):
    """The detection `geom` with the handle and hinge moved by `d` (dx, dy) in arm_mount: the fridge as it would stand
    after a wheelchair move (no turn)."""
    out = dict(geom)
    for k in ("h_raw", "hinge"):
        if out.get(k) is not None:
            out[k] = np.asarray(out[k], float) + np.r_[d[0], d[1], 0.0]
    return out


def search_placement(planner, geom, q0, swing, make_after, hint=(0.0, 0.0), *, adaptive_pull=False):
    """After the open refused where the wheelchair stands: plan it again with the fridge shifted as wheelchair moves
    would shift it -- first the sim table's suggestion `hint` (dx, dy, the handle's move), then PLACEMENT_SEARCH_MOVES_M
    along each axis and diagonally, smallest first (among equal sizes, those along `hint` first) -- each try the whole
    open's search with its own budget, all within PLACEMENT_SEARCH_S. Returns the advice in words: the first move after
    which the whole open plans, or that none did (and which were not tried, if time ran out)."""
    if PLACEMENT_SEARCH_S <= 0:
        return ""
    hint = np.round(np.asarray(hint, float), 2)
    ring = set()
    for m in PLACEMENT_SEARCH_MOVES_M:
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1):
                if sx or sy:
                    ring.add((round(sx * m, 3), round(sy * m, 3)))
    order = sorted(ring, key=lambda d: (round(float(np.hypot(*d)), 3), -float(np.dot(d, hint)), d))
    if hint.any():
        h = (float(hint[0]), float(hint[1]))
        order = [h] + [d for d in order if d != h]
    t0 = time.monotonic()
    deadline = t0 + PLACEMENT_SEARCH_S
    tried = 0
    say(
        f"  searching for a wheelchair placement where the open plans: {len(order)} moves (up to "
        f"{max(PLACEMENT_SEARCH_MOVES_M) * 100:.0f} cm{', the sim advice first' if hint.any() else ''}), "
        f"each a full plan, stopping at the first that plans -- cancel the goal to stop it"
    )
    for d in order:
        if time.monotonic() - t0 > PLACEMENT_SEARCH_S:
            break
        tried += 1
        t1 = time.monotonic()
        try:
            with quiet():
                previous_deadline = planner.deadline
                planner.deadline = min(deadline, t1 + OPEN_PREFLIGHT_S)
                try:
                    plan_open(planner, _shifted_geom(geom, d), q0, swing, make_after(), adaptive_pull=adaptive_pull)
                finally:
                    planner.deadline = previous_deadline
        except (
            Infeasible,
            StagingRequired,
            pl.StartNotClear,
        ) as e:  # doesn't plan there (the fridge moved onto the arm's start: neither)
            say(f"    handle moved {np.round(d, 2).tolist()} m: no ({_short_why(e)}, {time.monotonic() - t1:.0f} s)")
            continue
        except Refused as e:  # something that no placement changes (the planner, ...): stop searching
            return f"\n  (the placement search stopped: {_short_why(e)})"
        moves = " and ".join(chair_moves(*d))
        return (
            f"\n  -> checked by planning it: the open plans with the fridge shifted {np.round(d, 2).tolist()} m "
            f"-- {moves}, then dry-run it again ({tried} moves tried, {time.monotonic() - t0:.0f} s)"
        )
    if tried < len(order):
        return (
            f"\n  -> checked by planning it: none of the first {tried} wheelchair moves made the open plan; the "
            f"other {len(order) - tried} were not tried in {PLACEMENT_SEARCH_S:.0f} s"
        )
    return (
        f"\n  -> checked by planning it: no wheelchair move of up to {max(PLACEMENT_SEARCH_MOVES_M) * 100:.0f} cm "
        f"made the open plan ({tried} tried, {time.monotonic() - t0:.0f} s) -- within that, the refusal is not "
        "about where the wheelchair is"
    )


def _short_why(e):
    """A refusal's reason, short: what failed most."""
    why = str(e).split(" -- ")[0]
    return why if len(why) <= 110 else why[:107] + "..."


def why_not(tried):
    """The failed attempts ("<grasp>: <leg>: <why>") summed up by where and why they failed, most first."""
    import collections
    import re

    kinds = collections.Counter()
    for t in tried:
        parts = t.split(": ", 2)
        leg, why = (parts[1], parts[2]) if len(parts) == 3 else (t, "")
        leg = re.sub(r"\(.*", "", leg).strip()
        status = re.search(r"MotionGenStatus\.(\w+)", why)
        why = status.group(1) if status else re.sub(r"[-+]?\d+(\.\d+)?", "#", why)[:70]
        kinds[f"{leg}: {why}"] += 1
    return "; ".join(f"{n}x {k}" for k, n in kinds.most_common(4))


LAST_PLAN = None  # the last plan_open's plan (+ geom), e.g. to save a dry run's door


@timing.timed("detect")
def detect(ai, *, for_docking=False):
    """door_common's detection and the measured hinge: the geometry dict plan_open takes, and the placement advice."""
    st = ai.get_state()
    q0 = np.asarray(st["position"], dtype=float)
    shared.FRAME_ARM = ai
    h_raw, orient, n, door_z, door_mid, hinge_seen = shared.detect_handle()
    if shared.PLACEMENT_NOTE is not None:
        say(shared.PLACEMENT_NOTE(h_raw, n, q0))
    geom = geometry_from_handle(h_raw, n, orient, hinge_seen, door_z, door_mid, for_docking=for_docking)
    return geom, q0


DETECTOR_HANDLE_QUAT = np.array(
    [-0.5, 0.5, 0.5, -0.5]
)  # every look's handle orientation (_door.perception.HANDLE_QUAT)


def geometry_from_handle(h_raw, n, orient=None, hinge_seen=None, door_z=None, door_mid=None, *, for_docking=False):
    """detect()'s geometry dict for handle `h_raw` (arm_mount) on a door of outward normal `n`: from a look, or from no
    look (the orchestrator's detection, or a look carried along by the chair's odometry; `orient` then the detector's
    fixed handle orientation). `for_docking`: with the closed fridge's model (closed_model), unchecked for reach."""
    h_raw, n = np.asarray(h_raw, float), np.asarray(n, float)
    orient = DETECTOR_HANDLE_QUAT if orient is None else orient
    try:
        settings = {"check_reach": False} if for_docking else {}
        hinge, h, grasp, hinge_fields = shared.FIND_HINGE(h_raw, orient, n, hinge_seen, **settings)
    except Refused as e:
        raise Refused(f"{e}{placement_secondary(h_raw, n)}") from e
    geom = dict(
        h_raw=h_raw,
        orient=orient,
        n=n,
        hinge=hinge,
        hinge_seen=hinge_seen,
        door_z=door_z,
        door_mid=door_mid,
        hinge_fields=hinge_fields,
    )
    if for_docking:
        geom["closed_model"] = FridgeModel(closed_door(geom, h, grasp.position))
    return geom


@timing.timed("wrist_relook")
def detect_with_wrist_relook(ai, planner, camera, scene_model):
    """Search for the vertical bar from two collision-checked viewpoints after an empty wrist look."""
    try:
        return detect(ai)
    except shared.NoHandleProposal as first:
        try:
            model = scene_model()
        except Refused as error:
            raise shared.NoHandleProposal(f"{first}; no scene geometry for a wrist re-look: {error}") from error
        frame = camera.grab()
        if frame is None or frame["base_T_cam"] is None:
            raise
        obstacles = model.full(0.0)
        normal = np.asarray(model.df.n)
        across = np.cross([0.0, 0.0, 1.0], normal)
        camera_pose = frame["base_T_cam"]
        original = ai.get_state()
        pos, quat = np.asarray(original["ee_pos"][:3]), original["ee_pos"][3:7]
        tool_rotation = R.from_quat(quat)
        # Translate 4 cm across the vertical bar and 3 cm outward, aiming back toward the
        # same point. The outward margin also gives the checked move more door clearance.
        distance = float(np.linalg.norm(model.door["closed_handle"] - camera_pose[:3, 3]))
        yaw = np.arctan2(0.04, distance + 0.03)
        for side in (1, -1):
            state = ai.get_state()
            target = pos + 0.03 * normal + side * 0.04 * across
            rotation = (R.from_rotvec(side * yaw * np.array([0.0, 0.0, 1.0])) * tool_rotation).as_quat()
            label = f"wrist handle re-look {side:+d}"
            goal = pl.free(target, rotation, label, obstacles, blend=0.0)
            planner.search()
            motion, why = planner.motion(
                [goal], state["position"], start_pose=(state["ee_pos"][:3], state["ee_pos"][3:7]), from_arm=True
            )
            if motion is None:
                say(f"  {label}: {why}")
                continue
            planner.join(motion, obstacles, label, speed=0.10)
            if not planner.run(motion, label):
                raise Refused(f"{label} did not reach the checked pose.") from first
            camera.require_frames_after_now()
            try:
                return detect(ai)
            except shared.NoHandleProposal:
                continue
        raise shared.NoHandleProposal(f"{first}; the checked wrist re-looks had no usable proposal.") from first


@timing.timed("raised_relook")
def detect_after_arrival_relook(ai, planner, camera, obstacles):
    """Take raised wrist views and return to the parked arm before any further drive."""
    original = ai.get_state()
    joints = np.asarray(original["position"], float)
    pos = np.asarray(original["ee_pos"][:3])
    quat = np.asarray(original["ee_pos"][3:7])
    moved = False
    try:
        for degrees in (12, -12):
            rotation = (R.from_euler("z", degrees, degrees=True) * R.from_quat(quat)).as_quat()
            label = f"raised wrist look {degrees:+d} degrees"
            target = pos + [-0.035, 0.0, 0.07]
            goal = pl.free(target, rotation, label, obstacles, blend=0.0)
            state = ai.get_state()
            planner.search()
            path, _ = planner.motion(
                [goal], state["position"], start_pose=(state["ee_pos"][:3], state["ee_pos"][3:7]), from_arm=True
            )
            if path is None:
                continue
            planner.join(path, obstacles, label, speed=0.10)
            if not planner.run(path, label):
                raise Refused(f"{label} did not reach its checked pose.")
            moved = True
            camera.require_frames_after_now()
            try:
                geom, _ = detect(ai, for_docking=True)
            except shared.NoHandleProposal:
                continue
            break
        else:
            raise shared.NoHandleProposal("The raised wrist views found no fridge handle.")
    except Refused:
        if moved:
            _park_after_arrival_relook(ai, planner, joints, pos, quat, obstacles)
        raise
    _park_after_arrival_relook(ai, planner, joints, pos, quat, obstacles)
    return geom, np.asarray(ai.joint_states().position, float)


def _park_after_arrival_relook(ai, planner, joints, pos, quat, obstacles):
    label = "return to the parked arm pose"
    state = ai.get_state()
    goal = pl.to_joints(joints, pos, quat, label, obstacles, blend=0.0)
    planner.search()
    path, why = planner.motion(
        [goal], state["position"], start_pose=(state["ee_pos"][:3], state["ee_pos"][3:7]), from_arm=True
    )
    if path is None:
        raise Refused(f"Could not {label}: {why}")
    planner.join(path, obstacles, label, speed=0.10)
    if not planner.run(path, label):
        raise Refused(f"Could not {label}.")


class GraspUnconfirmed(Refused):
    """The fingers did not stop at the expected handle width."""


class GripLost(Refused):
    """The bar left the jaws during the pull (pull_checks.GripWatch) and the arm was stopped."""


class LetGo(Refused):
    """A hook open that failed after its jaws closed on the bar, then let go of the handle (execute_or_let_go)."""


def may_let_go(plan):
    """Whether a failure of this open lets go of the handle first (HOOK_LET_GO): a hook whose jaws closed on the bar,
    not in step-through (CONFIRM_PHASE: every motion there is confirmed)."""
    return bool(HOOK_LET_GO and plan.get("grasped") and plan["cand"].get("hook") and not plan.get("step_through"))


def execute_or_let_go(ai, planner, plan, **kw):
    """execute_open; a refusal or a stop of a hook open after its jaws closed on the bar (may_let_go) first lets go of
    the handle and backs off (let_go), then is reported: a refusal as LetGo, with what the let-go did. A stop or
    cancel (Cancelled) and an arm fault (an ArmError) are not refusals: they pass with nothing more asked of the arm."""
    plan["step_through"] = getattr(planner, "confirm_phase", None) is not None
    try:
        swung = execute_open(ai, planner, plan, **kw)
    except Refused as error:
        if not may_let_go(plan):
            raise
        why = without_recovery(str(error))
        record = let_go(ai, planner, why)
        raise LetGo(f"{why} Then: {record['words']}") from error
    if not swung and may_let_go(plan):
        let_go(ai, planner, "the hook pull stopped with the hand on the handle")
    return swung


def without_recovery(text):
    """`text` without its sentences that ask for release_only (the let-go has done what they ask)."""
    kept = [p for p in re.split(r"(?<=[.;])\s+", str(text)) if "release_only" not in p]
    return " ".join(kept).strip() or str(text)


def let_go(ai, planner, why):
    """release_only's release and back-off (release_back_off) from wherever the hand is, after a failure with the jaws
    on the bar. A back-off that doesn't plan leaves the jaws closed and the arm where it is, as before; one that
    stops short leaves the jaws open. Kept in LAST_CHECKS["let_go"] (the node's error says it)."""
    say(f"\n{why} -- the jaws are on the bar: letting go of the handle and backing off (open_hook_let_go)")
    record = LAST_CHECKS["let_go"] = dict(why=why, backed_off=False, released=False)
    try:
        record["backed_off"] = bool(release_back_off(ai, planner, True))
        record["released"] = True
    except Refused as e:
        record["error"] = str(e)
        record["released"] = "the jaws are open" in str(e)
    try:
        record["door_deg"] = float(load_door()["door_open_deg"])
    except Exception:  # noqa: BLE001 -- the door's angle is only reported
        record["door_deg"] = None
    if record["backed_off"]:
        record["words"] = "the hand let go of the handle and the arm backed off it."
    elif record["released"]:
        record["words"] = f"the hand let go of the handle, but the back-off stopped ({record.get('error', 'short')})."
    else:
        record["words"] = f"the hand did not let go: {record.get('error', '')}"
    say(f"  let go: {record['words']}")
    return record


def save_lost_door_angle(watch, hand_deg, sign):
    """Before a GripLost in the hook pull: the door file's door_open_deg to where the door had got -- the grip watch's
    angle when the jaws lost the bar (the door is free from there), else the hand's at the stop (`hand_deg`). Neither
    valid: the file is left as it is. Returns the angle saved, or None."""
    lost = None if watch.lost is None else watch.lost.get("door_deg")
    deg = abs(float(lost)) if lost is not None and np.isfinite(lost) else float(hand_deg)
    if not np.isfinite(deg):
        say("  door file: no valid door angle at the grip loss -- left as it was")
        return None
    save_door_geometry(door_open_deg=float(np.clip(deg, 0.0, 180.0)), open_sign=sign)
    say(f"  door file: the door ~{deg:.0f} deg open, where the grip was lost")
    return deg


def note_pull(plan, deg, watch, trace):
    """LAST_CHECKS["pull"]: what the pull showed about the door (door_check reads it when the open ends)."""
    door = plan["door"]
    xy = getattr(trace, "held_xy", None) or []
    radius = np.linalg.norm(np.asarray(door["closed_hold_pos"], float)[:2] - np.asarray(door["hinge"], float)[:2])
    LAST_CHECKS["pull"] = dict(
        pull_deg=float(deg),
        pull_target_deg=float(plan["swing_deg"]),
        grip=watch.report(),
        arc=C.arc_check(fit_circle(xy) if len(xy) >= 10 else None, radius),
    )


def door_check(want_deg, pushed_to_deg=None):
    """The door's least verified angle at the end of the open (pull_checks.door_evidence), said and kept in
    LAST_CHECKS["door"]. False only when open_door_angle_check is stop and the pull is short or unverified."""
    pull = LAST_CHECKS.get("pull")
    if pull is None:
        return True
    found = C.door_evidence(
        want_deg, pull["pull_deg"], pull["pull_target_deg"], pull["grip"], pushed_to_deg=pushed_to_deg, arc=pull["arc"]
    )
    LAST_CHECKS["door"] = found
    least = "nothing" if found["door_deg_min"] is None else f"at least {found['door_deg_min']:.0f} deg"
    say(f"DOOR CHECK {found['verdict'].upper()}: {least} of {want_deg:.0f} verified -- {found['why']}")
    return found["verdict"] in ("ok", "pull_only") or DOOR_ANGLE_CHECK != "stop"


@timing.timed("grasp_close")
def confirm_grasp(ai, *, hold_on_failure=False):
    if ai.gripper(1.0, force=F.GRASP_FORCE) is False:
        raise Refused("Gripper close did not complete. Check whether the hand is on the handle.")
    grip = ai.gripper_state() if hasattr(ai, "gripper_state") else None
    position = float(grip.position if grip is not None else ai.get_state()["gripper_pos"])
    gap = F.GRIPPER_STROKE_M * (1.0 - position)
    current = f", motor current {grip.current:.3f}" if grip is not None and np.isfinite(grip.current) else ""
    say(f"  gripper after close: {position:.3f}, estimated gap {gap * 1000:.1f} mm{current}")
    if grip is not None and not grip.present:
        raise Refused("Gripper feedback unavailable. Check whether the hand is on the handle.")
    if not F.GRASP_GAP_MIN_M <= gap <= F.GRASP_GAP_MAX_M:
        if hold_on_failure:
            raise Refused(f"Grasp unconfirmed ({gap * 1000:.1f} mm). Check whether the hand is on the handle.")
        P._release(ai)
        if 0.0 <= gap < F.GRASP_GAP_MIN_M:
            raise GraspUnconfirmed(
                f"Grasp unconfirmed (empty close, estimated gap {gap * 1000:.1f} mm). Gripper opened."
            )
        raise GraspUnconfirmed(
            f"Grasp unconfirmed (closure too wide or invalid, estimated gap {gap * 1000:.1f} mm). Gripper opened."
        )


@timing.timed("grasp_retry_view")
def retry_grasp_view(ai, planner, plan):
    """Retreat through the insertion corridor and return to the original viewing pose."""
    approach = plan["approach"]
    insertion = approach.goals[-1]
    lineup = approach.goals[-2]
    st = ai.get_state()
    planner.search()
    retreat_goal = pl.line(lineup.pos, lineup.quat, "back to the line-up", insertion.world, contact=False)
    view_pos, view_quat = planner.tool(approach.q0)
    view_goal = pl.to_joints(approach.q0, view_pos, view_quat, "back to the wrist look", lineup.world)
    retreat, why = planner.motion(
        [retreat_goal, view_goal],
        st["position"],
        start_pose=(st["ee_pos"][:3], st["ee_pos"][3:7]),
        from_arm=True,
    )
    if retreat is None:
        raise Refused(f"Grasp retry could not retreat: {why}")
    planner.join(retreat, plan["model"].cabinet())
    if not planner.run(retreat, "back to the wrist look"):
        raise Refused("Grasp retry could not reach the wrist look.")


def can_replan_swing(plan, measured_deg, end_error):
    """Allow the adaptive push to recover a small endpoint miss after a completed, fitted pull."""
    after = plan.get("after")
    if after is None:
        return False
    if measured_deg >= F.SWING_REPLAN_MIN_DEG:
        return True
    return (
        isinstance(after, PushOpen)
        and measured_deg >= plan["swing_deg"] - F.SWING_ANGLE_TOL_DEG
        and end_error <= F.SWING_RECOVERY_MAX_ERROR_M
    )


def held_point(door, ee):
    """Where the hand holds the bar (arm_mount), from tool pose `ee`: hand_angle's point."""
    p = np.asarray(ee[:3], float)
    if door.get("hold_in_tool") is not None and len(ee) >= 7:
        p = p + R.from_quat(np.asarray(ee[3:7], float)).apply(np.asarray(door["hold_in_tool"], float))
    return p


def hand_force(ai, samples=10):
    """The driver's estimate of the force on the hand (N, arm_mount), averaged over ~0.2 s; None if the arm client has
    none."""
    if not hasattr(ai, "ee_state"):
        return None
    out = []
    for _ in range(samples):
        out.append(np.asarray(ai.ee_state().force, float)[:3])
        time.sleep(0.02)
    return np.mean(out, axis=0)


def hook_firm_pull(ai, planner, plan, watch, rest):
    """Firm, then light (HOOK_FIRM_DEG): the jaws are closed firmly on the bar. Pull the door through its seal to
    HOOK_FIRM_DEG, the hand turning with it, and stop; if the door has let go (the hand got there and its opening
    force is back under HOOK_RELAX_MAX_FORCE_N), open the jaws a little and close them at the hook's light squeeze, the
    arm still. `watch`: the firm pull's grip watch; `rest`: hand_force before the jaws closed. Returns (the rest of
    the pull, its grip watch latched on the light close, that closure), or None when it stopped with the bar in the
    firm jaws (release_only is the way out). A bar that left the jaws raises GripLost, as in the one-stage pull."""
    model, door = plan["model"], plan["door"]

    def angle():
        return model.df.sign * hand_angle(door, ai.get_state()["ee_pos"])

    sw = plan["swing"]
    say(
        f"hook, firm then light: firm pull through the seal to {HOOK_FIRM_DEG:g} deg "
        f"({float(sw.joined.t[-1]):.1f} s), a stop there to loosen the jaws, then the hook pull"
    )
    ok = planner.run(
        sw, "swing", impedance={**F.PULL_GAINS, "path_tol": F.PULL_PATH_TOL_RAD}, tol=F.SWING_END_TOL_M, monitor=watch
    )
    finished = planner.finished
    deg = angle()
    firm_grip = watch.report()
    LAST_CHECKS["grip"] = firm_grip
    say(f"  firm pull: {watch.words()}; the door ~{deg:.1f} deg open from the hand")
    save_door_geometry(door_open_deg=float(np.clip(deg, 0.0, 180.0)), open_sign=model.df.sign)
    if watch.lost is not None:
        raise GripLost(
            f"{watch.words()} in the firm pull through the seal. The arm stopped; the jaws are closed on nothing and "
            "the door is free. Check the door, then send the open with release_only true to open the jaws and back off."
        )
    force = None if rest is None else hand_force(ai)
    opening = None
    if force is not None:
        opening = C.opening_force(force, rest, door["hinge"], held_point(door, ai.get_state()["ee_pos"]), model.df.sign)
    stuck = None
    if not finished:
        stuck = "the firm pull stopped part way"
    elif not ok:
        stuck = "the firm pull missed its checked tracking tolerance"
    elif not np.isfinite(deg) or abs(deg - HOOK_FIRM_DEG) > HOOK_FIRM_SHORT_DEG:
        stuck = f"the hand ended the firm pull at {deg:.1f} deg of {HOOK_FIRM_DEG:g}"
    elif opening is None or not np.isfinite(opening):
        stuck = "no valid opening force at the switch"
    elif abs(opening) > HOOK_RELAX_MAX_FORCE_N:
        stuck = (
            f"the door still resists the hand with {abs(opening):.0f} N at {deg:.1f} deg (over the "
            f"{HOOK_RELAX_MAX_FORCE_N:g} N of open_hook_relax_force_n): the seal has not let go, or the door drags"
        )
    squeeze = dict(firm_deg=HOOK_FIRM_DEG, door_deg_at_switch=float(deg), firm_closure=firm_grip["closure_at_grasp"])
    if opening is not None:
        squeeze["opening_force_at_switch_n"] = float(opening)
    LAST_CHECKS["hook_squeeze"] = squeeze
    if not stuck and not watch.held:
        stuck = "insufficient firm grip samples at the switch"
    if stuck:
        squeeze["stopped"] = stuck
        say(
            f"  hook: {stuck} -- the jaws stay firm on the bar, the arm holds, the door ~{deg:.0f} deg open. Recovery: "
            "send the open with release_only true (it lets go and backs off along the hand)."
        )
        return None
    say(
        "  the door has let go"
        + ("" if opening is None else f" ({opening:.1f} N of opening force at the hold)")
        + f": jaws to the light squeeze ({HOOK_FORCE:g})"
    )
    started = time.monotonic()
    firm_feedback = ai.gripper_state() if hasattr(ai, "gripper_state") else None
    firm_closure = float(firm_feedback.position if firm_feedback is not None else ai.get_state()["gripper_pos"])
    if (firm_feedback is not None and not firm_feedback.present) or not 0.2 < firm_closure <= 1.0:
        raise Refused("Invalid firm jaw position at the Hook switch. The arm holds.")
    target = firm_closure - HOOK_RELAX_OPEN
    loosened = ai.gripper(target, force=HOOK_FORCE, open_threshold=target + 0.01)
    if loosened is False or ai.gripper(HOOK_CLOSURE, force=HOOK_FORCE) is False:
        raise Refused(
            f"The jaws did not go to the light squeeze with the door ~{deg:.0f} deg open: they may be loose on the "
            "bar. The arm holds. Check, then send the open with release_only true."
        )
    grip = ai.gripper_state() if hasattr(ai, "gripper_state") else None
    position = float(grip.position if grip is not None else ai.get_state()["gripper_pos"])
    if (grip is not None and not grip.present) or not np.isfinite(position) or position <= 0.2:
        raise Refused(
            f"No valid closed gripper feedback after the light close, the door ~{deg:.0f} deg open. The arm holds. "
            "Check, then send the open with release_only true."
        )
    if position >= HOOK_CLOSURE - C.EMPTY_MARGIN:
        raise GripLost(
            f"The light close met no bar with the door ~{deg:.0f} deg open (the jaws reached {position:.3f}, the "
            "empty position). The arm holds; the door is free. Send the open with release_only true."
        )
    st = ai.get_state()
    after = model.df.sign * hand_angle(door, st["ee_pos"])
    squeeze.update(light_closure=position, relax_s=time.monotonic() - started, door_deg_after_relax=float(after))
    say(
        f"  jaws {firm_closure:.3f} firm -> {position:.3f} light in {squeeze['relax_s']:.1f} s; the hand's door angle "
        f"{deg:.1f} -> {after:.1f} deg"
    )
    light = plan["light_swing"]
    off = float(np.degrees(np.max(np.abs(pl._short_delta(light.q0, st["position"])))))
    if off > HOOK_RELAX_REPLAN_DEG:
        # the arm settles when the squeeze changes: the rest of the pull from where it is, through the same poses
        say(f"  the arm is {off:.1f} deg off the planned stop -- planning the rest of the pull again from it")
        goals = swing_goals(
            model, plan["cand"], HOOK_ANGLE_DEG, plan["lag"], (max(after, HOOK_FIRM_DEG), HOOK_ANGLE_DEG), HOOK_FIRM_DEG
        )
        light, why = planner.motion(goals, st["position"], start_pose=(st["ee_pos"][:3], st["ee_pos"][3:7]))
        if light is None:
            raise Refused(
                f"the rest of the hook pull from the stop: {why} -- stopping, the light jaws on the bar, the door "
                f"~{after:.0f} deg open. Send the open with release_only true."
            )
        planner.join(light, model.cabinet())
    relatched = C.GripWatch(
        lambda: ai.get_state()["gripper_pos"],
        position,
        stop=True,
        empty=HOOK_CLOSURE,
        angle=angle,
        force=watch.force,
        quiet_from_deg=HOOK_GRIP_CHECK_UNTIL_DEG,
    )
    return light, relatched, position


class JawsOnTheWay:
    """The approach with the jaws opening as it runs (JAWS_ON_APPROACH): stopped if they do not read open by the time
    the tool is JAWS_OPEN_BY_M from the grasp, the fingertips still short of the bar."""

    def __init__(self, ai, planner, approach, open_by_s):
        self.ai, self.planner, self.approach, self.open_by_s = ai, planner, approach, open_by_s

    @classmethod
    def of(cls, ai, planner, approach):
        """For an approach whose last leg goes straight in at least JAWS_OPEN_BY_M; else None (open them first)."""
        if len(approach.goals) < 2 or approach.joined is None:
            return None
        lineup, grasp = (np.asarray(g.pos, float) for g in approach.goals[-2:])
        run_in = float(np.linalg.norm(grasp - lineup))
        if run_in <= JAWS_OPEN_BY_M:
            return None
        return cls(ai, planner, approach, planner.passes(approach, grasp + (lineup - grasp) * JAWS_OPEN_BY_M / run_in))

    def jaws(self):
        grip = self.ai.gripper_state() if hasattr(self.ai, "gripper_state") else None
        position = float(grip.position if grip is not None else self.ai.get_state()["gripper_pos"])
        return position, grip is None or grip.present

    def run(self):
        """True when the approach reached the grasp with the jaws open; False when it stopped short (the driver);
        Refused when the jaws were not open in time (the arm stopped JAWS_OPEN_BY_M or more out) or did not open."""
        wait = dc.gripper_on_the_move(self.ai, 0.0, "approach", speed=F.GRIP_OPEN_SPEED)
        t0, late = time.monotonic(), []

        def monitor():
            if late or time.monotonic() - t0 < self.open_by_s:
                return bool(late)
            position, _ = self.jaws()
            if position > 0.2:
                late.append(position)
            return bool(late)

        reached = None
        try:
            reached = self.planner.run(self.approach, "approach", monitor=monitor)
        finally:
            try:
                opened = wait()  # the jaws' order finishes either way: opening on nothing leaves them safe
            except BaseException:
                if reached is not None:  # the approach finished: the gripper's own failure is the one to report
                    raise
                opened = False
        position, present = self.jaws()
        if late:
            raise Refused(
                f"The jaws were not open {JAWS_OPEN_BY_M * 100:.0f} cm before the grasp (at {late[0]:.2f}; now "
                f"{position:.2f}): the arm stopped short of the handle, the door untouched. Send the open again."
            )
        if opened is False or not present or not 0.0 <= position <= 0.2:
            raise Refused(f"The gripper did not open on the approach (at {position:.2f}) -- stopped before closing.")
        return reached


def execute_open(ai, planner, plan, *, fast=False, on_contact=None):
    """Approach, confirm closure, swing under impedance, then release at rest. `on_contact(True)`: called with the
    hand at the handle, before the gripper closes on it."""
    cand, model = plan["cand"], plan["model"]
    confirm = getattr(planner, "confirm_phase", None)
    if confirm is not None:
        confirm("approach")
    if "looked_at" in plan:
        age = time.monotonic() - plan["looked_at"]
        say(f"  the look this open was planned on is {age:.0f} s old at the first motion")
        if 0 < LOOK_MAX_AGE_S < age:
            raise Refused(
                f"The look this open was planned on is {age:.0f} s old (open_look_max_age_s {LOOK_MAX_AGE_S:g}): the "
                "door or the chair may have moved since -- refusing before any motion. Send the open again."
            )
    st = ai.get_state()
    on_the_way = None
    if float(st["gripper_pos"]) > 0.2:
        if confirm is not None:
            raise Refused("Step-through requires open jaws before approach. Check whether the hand is on the handle.")
        on_the_way = JawsOnTheWay.of(ai, planner, plan["approach"]) if JAWS_ON_APPROACH else None
        if on_the_way is None:
            say("gripper is closed -- opening it first")
            P._release(ai)
    reached = on_the_way.run() if on_the_way is not None else planner.run(plan["approach"], "approach")
    if not reached:
        raise Refused("Did not reach the grasp -- ABORT before closing the gripper.")
    e = float(np.linalg.norm(np.asarray(ai.get_state()["ee_pos"][:3]) - cand["pos"]))
    say(f"grasp: tracking {e * 100:.1f} cm")
    if e > GRASP_TRACK_ABORT_M:
        raise Refused(f"Tracking {e * 100:.1f} cm at the grasp -- ABORT, gripper untouched.")
    if on_contact is not None:
        on_contact(True)
    # The door file before the fingers close: a stop from here on can leave the hand on the handle, and release_only
    # backs off against this door (WS11-MON4: a cancel during the close left no door file, so it refused).
    dc.DOOR_FILE.unlink(missing_ok=True)
    relocalize.ref_file().unlink(missing_ok=True)
    save_door_geometry(**plan["door"], door_mid=plan.get("door_mid"))
    hook = cand.get("hook", False)
    if not hook:
        if confirm is not None:
            confirm("close")
            confirm_grasp(ai, hold_on_failure=getattr(planner, "hold_on_failure", True))
        else:
            confirm_grasp(ai)

    # the swing (and what follows it) from where the arm really is, if that is off the plan: a new search (the time the
    # detection and the approach took doesn't count against it)
    planner.search()
    st = ai.get_state()
    sw = plan["swing"]
    off = float(np.degrees(np.max(np.abs(pl._short_delta(sw.q0, st["position"])))))
    if off > REPLAN_DEG:
        if hook:
            raise GraspUnconfirmed("Hook pull start differs from preflight. The gripper is open.")
        say(f"  the grasp joints are {off:.1f} deg off the plan's -- planning the swing again from them")
        real = dict(cand, pos=np.asarray(st["ee_pos"][:3]), quat=np.asarray(st["ee_pos"][3:7]))
        sw, why = planner.motion(
            swing_goals(model, real, plan["swing_deg"], plan.get("lag", 0.0)),
            st["position"],
            start_pose=(real["pos"], real["quat"]),
        )
        if sw is None:
            raise Refused(f"swing from the real grasp: {why} -- stopping, the hand on the handle (door closed).")
        # the swing changed, so what follows it is checked again from the new swing's end
        after = plan["after"]
        deg_end = plan["swing_deg"]
        ok, msg = after.plan(planner, opened(plan["door"], deg_end), sw.q_end, (sw.goals[-1].pos, sw.goals[-1].quat))
        say(f"after-swing re-check from the real grasp: {msg}")
        if not ok:
            raise Refused(
                f"{msg} from the real grasp -- stopping BEFORE the swing, the hand on the handle (door closed)."
            )
    else:
        # the grasp is on the plan, so the swing is the planned one and what follows it was checked up front from the
        # same swing end: checking it again would only repeat that (it held the arm still ~6 s at the handle, 11-12)
        say(f"  the grasp is on the plan ({off:.1f} deg off): the swing and what follows it as planned up front")
    save_door_geometry(**plan["hinge_fields"])
    # Reuse the checked preflight pull when the measured grasp agrees.
    if sw.joined is None:
        planner.join(sw, model.cabinet())
    after = plan.get("after")
    if getattr(after, "exit_only", False) is True:
        # open_plan_during_pull: the push is planned from here on, while the driver runs the pull (the planner is
        # idle then); the exit checked before motion stays what follows the release until that plan is made
        after.ahead = P.PullAhead(
            after, planner, opened(plan["door"], plan["swing_deg"]), sw.q_end, (sw.goals[-1].pos, sw.goals[-1].quat)
        )
    firm = hook and plan.get("light_swing") is not None  # firm, then light (HOOK_FIRM_DEG)
    if firm:
        rest = hand_force(ai)  # before the jaws close: closing them loads the hand by 18-30 N on the chair
        confirm_grasp(ai)  # the Standard grasp's close and its check
        hook_closure_at_grasp = float(ai.get_state()["gripper_pos"])
        plan["grasped"] = True  # the jaws on the bar: a failure from here lets go first (execute_or_let_go)
    elif hook:
        if timing.timed("hook_close")(ai.gripper)(HOOK_CLOSURE, force=HOOK_FORCE) is False:
            raise Refused("Could not close to the hook position.")
        grip = ai.gripper_state() if hasattr(ai, "gripper_state") else None
        position = float(grip.position if grip is not None else ai.get_state()["gripper_pos"])
        hook_closure_at_grasp = position
        if (grip is not None and not grip.present) or not np.isfinite(position) or position <= 0.2:
            raise Refused("No valid closed gripper feedback after the hook command.")
        if position >= HOOK_CLOSURE - C.EMPTY_MARGIN:
            P._release(ai)
            raise Refused(
                f"The hook close met no bar (the jaws reached {position:.3f}, the empty position). Gripper opened; "
                "the door is closed."
            )
        plan["grasped"] = True  # the jaws on the bar: a failure from here lets go first (execute_or_let_go)
    # the grip, watched while the pull runs: the hook's retention evidence (always, and it stops the pull), and the
    # opt-in checks of every profile
    watch = None
    if hook or GRIP_CHECK != "off" or DOOR_ANGLE_CHECK != "off":
        watch = C.GripWatch(
            lambda: ai.get_state()["gripper_pos"],
            hook_closure_at_grasp if hook else st["gripper_pos"],
            stop=hook or GRIP_CHECK == "stop",
            empty=HOOK_CLOSURE if hook and not firm else None,
            angle=lambda: model.df.sign * hand_angle(plan["door"], ai.get_state()["ee_pos"]),
            force=(lambda: np.linalg.norm(ai.ee_state().force)) if hasattr(ai, "ee_state") else None,
            quiet_from_deg=HOOK_GRIP_CHECK_UNTIL_DEG if hook else None,
        )
    if confirm is not None:
        confirm("pull")
    if firm:
        light = hook_firm_pull(ai, planner, plan, watch, rest)
        if light is None:
            return False
        sw, watch, hook_closure_at_grasp = light
    say(f"swing {plan['swing_deg']} deg, to a stop there ({float(sw.joined.t[-1]):.1f} s); then the gripper opens")
    # the door, not the plan, sets where the hand ends (F.SWING_END_TOL_M): judged by the angle it reached
    trace = HookLoadTrace(ai, plan["door"]) if hook else ArcTrace(ai, plan["door"].get("hold_in_tool"))
    with trace as arc:
        ok = planner.run(
            sw,
            "swing",
            impedance={**F.PULL_GAINS, "path_tol": F.PULL_PATH_TOL_RAD},
            tol=F.SWING_END_TOL_M,
            **({} if watch is None else {"monitor": watch}),
        )
    finished = planner.finished  # the driver ran the whole swing (no stop), wherever the hand ended
    final = ai.get_state()
    if watch is not None:
        LAST_CHECKS["grip"] = watch.report()
        say(f"  {watch.words()}")
        if watch.peak_force is not None:
            say(
                f"  hand force (driver estimate): {watch.rest_force:.1f} N at rest, peak {watch.peak_force:.1f} N"
                + ("" if watch.peak_force_deg is None else f" with the door at {abs(watch.peak_force_deg):.0f} deg")
            )
    if hook:
        closure = float(final["gripper_pos"])
        say(f"  hook finger closure: {hook_closure_at_grasp:.3f} at grasp, {closure:.3f} after pull")
        arc.moment()
        inferred = model.df.sign * hand_angle(plan["door"], final["ee_pos"])
        say(f"  hook angle from the tool and bar geometry: {inferred:.1f}°")
        # The door file stays whatever happens from here: release_only backs off against it (WS11-MON4: this route
        # deleted it at every stop, so the recovery refused with the jaws on the bar).
        if not np.isfinite(closure) or closure <= 0.2:
            say("  hook: the fingers reopened during the pull -- the hand is not holding the handle")
            return False
        if watch.lost is not None or (not watch.ignores_end() and watch.is_empty(closure)):
            # the door file first: the angle the door had reached, so release_only backs off against it and a close
            # sees the door open, not the firm pull's HOOK_FIRM_DEG (12-09: a close refused at "open only ~8 deg")
            lost_deg = save_lost_door_angle(watch, inferred, model.df.sign)
            if may_let_go(plan) and lost_deg is not None:
                # the door is free (12-09: 82 and 94 deg, the arm then left stopped at the handle): let go and back
                # off as at the pull's end, the back-off planned again from where the arm stopped
                say(
                    f"  {watch.words()}, the door ~{lost_deg:.0f} deg open: the jaws open and the arm backs off, as at "
                    "the pull's end (open_hook_let_go)"
                )
                note_pull(plan, lost_deg, watch, arc)
                plan["hook_short"] = not 90.0 <= lost_deg <= HOOK_ANGLE_DEG + 2
                plan["hook_grip_lost_deg"] = float(lost_deg)
                plan["after"].replan = True
                P._release(ai, early=fast, hold=True)
                return True
            raise GripLost(
                f"{watch.words()} during the hook pull. The arm stopped; the jaws are closed on nothing and the door "
                "is free. Check the door, then send the open with release_only true to open the jaws and back off."
            )
        save_door_geometry(door_open_deg=float(np.clip(inferred, 0.0, 180.0)), open_sign=model.df.sign)
        note_pull(plan, inferred, watch, arc)
        if not finished:
            say(
                f"  hook pull stopped part way, the bar in the jaws, the door ~{inferred:.0f} deg open. Recovery: send "
                "the open with release_only true (it lets go and backs off along the hand)."
            )
            return False
        # the pull ran to its end with the bar in the jaws: let go and back off wherever the door is (never left
        # holding it); the angle decides whether the open counts
        plan["hook_short"] = not 90.0 <= inferred <= HOOK_ANGLE_DEG + 2
        plan["after"].replan = not ok or abs(inferred - HOOK_ANGLE_DEG) > 1.0
        P._release(ai, early=fast, hold=True)
        return True
    if watch is not None and watch.lost is not None and watch.stop:
        save_door_geometry(door_open_deg=float(abs(watch.lost["door_deg"] or 0.0)))
        raise GripLost(
            f"{watch.words()}. The arm stopped there instead of finishing the open in free air; the jaws are closed "
            "on nothing and the door is free. Check the door, then send the open with release_only true to open the "
            "jaws and back off."
        )
    fitted = record_swing_hinge(arc.xy)  # the real hinge, for the angle below and all after (the push-open, the close)
    record_hand_angle(final["ee_pos"])  # the hand still holds the handle: it says where the door is
    deg = float(load_door()["door_open_deg"])
    if watch is not None:
        note_pull(plan, deg, watch, arc)
    if ok and deg < plan["swing_deg"] - F.SWING_ANGLE_TOL_DEG:
        say(f"  the door is ~{deg:.0f} deg open, over {F.SWING_ANGLE_TOL_DEG:.0f} short of {plan['swing_deg']}")
        ok = False
    # ran to its end but short: what follows was planned for a door at swing_deg -- let go and plan it again against
    # the door as measured (F.SWING_REPLAN_MIN_DEG), never run the old plan
    end_error = float(np.linalg.norm(np.asarray(final["ee_pos"][:3]) - sw.goals[-1].pos))
    replan = not ok and finished and fitted and can_replan_swing(plan, deg, end_error)
    say(
        f"SWING {'DONE' if ok else 'SHORT' if replan else 'STOPPED SHORT'}: door ~{deg:.1f} deg, "
        f"EE {np.round(final['ee_pos'][:3], 4)}, gripper {float(final['gripper_pos']):.2f}"
    )
    if replan:
        say(
            f"  the swing ran to its end with the door at ~{deg:.0f} deg of {plan['swing_deg']}: letting go and "
            "planning what follows again, against the door where it is (the hinge from the swing's arc)"
        )
        plan["after"].replan = True
    elif not ok:
        return False
    if confirm is not None:
        confirm("release")
    if getattr(after, "exit_only", False) is True and P.REPLAN_WHILE_RELEASING and not replan:
        after.ahead.measured(load_door())  # open_replan_while_releasing: the door file is the measured door now
    P._release(ai, early=fast)  # held at the pull angle until the gripper clears the handle
    say(f"released: gripper {float(ai.get_state()['gripper_pos']):.2f}")
    return True


# --- what follows a full pull (push_open false) ---------------------------------------------------------------------


class _AfterPull:
    """What follows a full pull: plan from the hand on the handle, the gripper open (`plan`), run it re-planned from
    where the pull ended (`execute`)."""

    title = ""

    def __init__(self):
        self.motion = None

    def goals(self, model, deg, hold_pose, via):
        """The goals from `hold_pose` (on the handle); None: no such route (`via`)."""
        raise NotImplementedError

    def plan(self, planner, door, q_hold, hold_pose, from_arm=False):
        model = FridgeModel(door)
        deg = float(door["door_open_deg"])
        why = ""
        for via in (False, True):
            goals = self.goals(model, deg, hold_pose, via)
            if goals is None:
                break
            self.motion, why = planner.motion(goals, q_hold, start_pose=hold_pose, from_arm=from_arm)
            if self.motion is not None:
                return True, f"{self.title} OK{' (via a point past the free edge)' if via else ''}"
        return False, f"{self.title}: {why}"

    def dry_run(self, drive_chair):
        pass

    def execute(self, ai, planner, drive_chair=None):
        say(f"\n===== {self.title} =====")
        door = load_door()
        say(f"  {P.after_release(self, planner, ai, door)}")
        planner.join(self.motion, FridgeModel(door).cabinet())
        ok = planner.run(self.motion, self.title, impedance=P.AFTER_RELEASE)
        say(f"{self.title.upper()} {'DONE' if ok else 'STOPPED SHORT'}")
        return ok


class ReleaseAround(_AfterPull):
    """Back off the handle (the gripper open), then round the open door to its inner side, beside it, facing the
    fridge, upright. cuRobo routes round the free edge; only if it finds no way is it given one point past it."""

    title = "back off, round the door"

    def goals(self, model, deg, hold_pose, via):
        df = model.df
        out = back_off_goals(model, deg, hold_pose)
        pos, quat = out[-1].pos, out[-1].quat
        z = float(hold_pose[0][2])
        if via:
            d = df._rot(deg).T @ (pos[:2] - df.hinge[:2])
            v_now = float(d @ df.n) - df.mid
            out.append(
                pl.free(
                    df.pos(df.length + F.AROUND_EDGE_CLEAR_M[0], max(v_now, F.AROUND_OUT_M), deg, z),
                    quat,
                    "past the free edge",
                    model.full(deg),
                    blend=0.06,
                    world_label="the open door",
                )
            )
        out.append(
            pl.free(
                df.pos(F.AROUND_END_M[0], -F.AROUND_END_M[1], deg, z),
                P.facing_fridge(df, 1.0),
                "beside the door, inner side, upright",
                model.full(deg),
                blend=0.0,
                world_label="the open door",
            )
        )
        return out


class ReleaseBackOff(_AfterPull):
    """`around` False: back straight off the handle (the gripper open), nothing else (testing the grasp + pull
    alone)."""

    title = "back off the handle"

    def goals(self, model, deg, hold_pose, via):
        return None if via else back_off_goals(model, deg, hold_pose)


class HookBackOff(_AfterPull):
    """Clear the bar along the insertion axis on the exterior side."""

    title = "back off after hook pull"
    # The way home's speed_scale, as the approach's (run(): the hook's free speed); None: go_to_preset's own
    # (GO_TO_SPEED_SCALE, 0.21 at the UI's speed 0.7). On the chair 2026-12-09 that took 7.0 s home against the
    # approach's 4.6 s at a fifth of its joint speed.
    home_speed = None

    def __init__(self, distance=HOOK_BACK_OFF_M):
        super().__init__()
        self.distance = distance

    def execute(self, ai, planner, drive_chair=None):
        say(f"\n===== {self.title} =====")
        door = load_door()
        st = P.wait_settled(ai, planner.checkpoint)  # the jaws have just let the bar go: the wrist unloads
        off = np.inf
        if self.motion is not None:
            off = float(np.degrees(np.max(np.abs(pl._short_delta(self.motion.q0, st["position"])))))
        if getattr(self, "replan", False) or off > pl.START_TOL_DEG / 2:
            # The wrist settles when the light jaws let the bar go (2026-12-01, runs 109-113: 6 deg on J5 and J7), so
            # the withdrawal planned before the pull no longer starts at the arm. Off the bar along the hand's own axis
            # from where the arm is, against the door where the hand says it is: release_only's back-off, which
            # planned after every one of those runs.
            door = opened(door, abs(hand_angle(door, st["ee_pos"])))
            pose = (np.asarray(st["ee_pos"][:3]), np.asarray(st["ee_pos"][3:7]))
            planner.search()
            for distance in HOOK_RELEASE_BACK_OFFS_M:
                after = HookBackOff(distance)
                if after.plan(planner, door, st["position"], pose, from_arm=True)[0]:
                    say(f"  from where the release ended: {distance * 100:.0f} cm along the hand")
                    self.motion = after.motion
                    break
            else:
                raise Refused(
                    f"{self.title}: no withdrawal along the hand plans from where the arm is -- the hand is off the "
                    "handle (gripper open), the arm holds where it is"
                )
        else:
            say(f"  the plan checked before the swing (the arm {off:.1f} deg from its start)")
        model = FridgeModel(door)
        planner.join(self.motion, model.cabinet())
        home = None
        if HOOK_HOME_PRESET and PRESET_JOINTS is not None:
            home = HomeAhead(
                planner, model, float(door["door_open_deg"]), self.motion.joined.q[-1], speed=self.home_speed
            )
        # in position control, as release_only's: under the pull's soft wrist the hand ended 1.6 cm off this 5 cm move
        # (2026-12-01, run 118) and the open was called stopped short with the hand clear of the bar
        try:
            ok = planner.run(self.motion, self.title)
        finally:
            if home is not None:
                home.wait()  # its planner request ends before anything else is asked
        say(f"{self.title.upper()} {'DONE' if ok else 'STOPPED SHORT'}")
        if ok and HOOK_HOME_PRESET:
            ahead = home.take(ai) if home is not None else None
            if ahead is not None:
                say(f"  to the '{HOOK_HOME_PRESET}' preset, planned while the arm backed off")
                ok = planner.run(ahead, f"preset {HOOK_HOME_PRESET}")
            else:
                say(f"  to the '{HOOK_HOME_PRESET}' preset, the open door and the cabinet in the planner's world")
                # The withdrawn hand starts inside the padding around the handle.
                planner.push_world(model.no_handle(float(door["door_open_deg"])), "the open door, no handle")
                fast = {} if self.home_speed is None else {"speed_scale": self.home_speed}
                ok = bool(ai.go_to_preset(HOOK_HOME_PRESET, **fast))
            say(f"PRESET {HOOK_HOME_PRESET.upper()} {'DONE' if ok else 'NOT REACHED'}")
        return ok

    def goals(self, model, deg, hold_pose, via):
        if via:
            return None
        pos, quat = hold_pose
        pos = np.asarray(pos)
        hand = R.from_quat(quat)
        offset = hand.as_matrix()[:, 2] * self.distance
        end = pos - offset
        # Withdraw first, then ease J6 toward alignment with the arm reach.
        target = R.from_quat(S.unbend(end, quat))
        turn = (target * hand.inv()).as_rotvec()[2]
        orientation = (R.from_euler("z", np.clip(turn, *np.radians([-15, 15]))) * hand).as_quat()
        return [
            pl.through(
                [(pos - offset / 2, quat), (end, orientation)],
                self.title,
                S.hold_world(model, (max(0.0, deg - 2), deg + 2)),
            )
        ]


class HomeAhead:
    """The way to HOOK_HOME_PRESET planned while the back-off runs (the planner node is idle then; nothing here commands
    the arm): from the joints the back-off ends on, to the arm node's joints for the preset (PRESET_JOINTS), against
    the open door with no handle (the withdrawn hand starts inside the handle's padding) -- the world go_to_preset is
    asked in, at `speed` (the approach's: HookBackOff.home_speed), or go_to_preset's (GO_TO_SPEED_SCALE) if None."""

    WORLD = "the open door, no handle"

    def __init__(self, planner, model, door_deg, q_from, speed=None):
        self.planner, self.q_from, self.speed = planner, np.asarray(q_from, float), speed
        self.motion, self.message, self.thread = None, "not finished", None
        try:
            q = PRESET_JOINTS(HOOK_HOME_PRESET)
            pos, quat = planner.fk.poses(q) if q is not None else (None, None)
        except Exception as e:  # noqa: BLE001 -- go_to_preset then: the back-off runs either way
            self.message = f"the '{HOOK_HOME_PRESET}' preset's joints: {type(e).__name__}: {e}"
            return
        if q is None:
            self.message = f"the arm node gave no joints for its '{HOOK_HOME_PRESET}' preset"
            return
        world = model.no_handle(door_deg)
        self.goal = pl.to_joints(q, pos[0], quat[0], f"preset {HOOK_HOME_PRESET}", world, 0.0, self.WORLD)
        self.thread = threading.Thread(target=copy_context().run, args=(self._plan,), daemon=True)
        self.thread.start()

    def _plan(self):
        try:
            self.planner.search()
            motion, why = self.planner.motion([self.goal], self.q_from)
            if motion is None:
                self.message = why
                return
            self.planner.join(motion, self.goal.world, self.WORLD, speed=self.speed)
            self.motion, self.message = motion, "planned"
        except BaseException as e:  # noqa: BLE001 -- go_to_preset then (a cancel is the action's own to see)
            self.motion, self.message = None, f"{type(e).__name__}: {e}"

    def wait(self):
        if self.thread is not None:
            self.thread.join()

    def take(self, ai):
        """When the back-off has ended: the planned way home if it was made and the arm is where it starts, else None
        (go_to_preset), with why said."""
        self.wait()
        if self.motion is None:
            say(f"  the way to the '{HOOK_HOME_PRESET}' preset was not planned ahead: {self.message}")
            return None
        off = float(np.degrees(np.max(np.abs(pl._short_delta(self.q_from, ai.get_state()["position"])))))
        if off >= pl.START_TOL_DEG:
            say(f"  the back-off ended {off:.1f} deg from its plan: the '{HOOK_HOME_PRESET}' preset planned again")
            return None
        return self.motion


def _plan_hook(planner, plan, geom, lags=None):
    """Try a stationary hook from the already checked approach, the hand lags `lags` in order (HOOK_LAGS_DEG)."""
    model = plan["model"]
    original = plan["cand"]
    if original.get("side") or original["flip"]:
        return None
    cand = dict(original, bar=S.bar_point(original["h"], geom["n"]), hook=True)
    closed = closed_door(geom, cand["h"], cand["pos"], cand)
    try:
        check_open(model, planner.world, (HOOK_ANGLE_DEG + 2,), None)
        for lag in HOOK_LAGS_DEG if lags is None else lags:
            firm = None
            if HOOK_FIRM_DEG:
                # firm, then light: the pull in two parts with a stop between them, the hand lagging only in the second
                parts = [(0.0, HOOK_FIRM_DEG), (HOOK_FIRM_DEG, HOOK_ANGLE_DEG)]
                firm, why = planner.motion(
                    swing_goals(model, cand, HOOK_ANGLE_DEG, lag, parts[0], HOOK_FIRM_DEG),
                    plan["approach"].q_end,
                    start_pose=(cand["pos"], cand["quat"]),
                )
                swing = None
                if firm is not None:
                    at = firm.goals[-1]
                    swing, why = planner.motion(
                        swing_goals(model, cand, HOOK_ANGLE_DEG, lag, parts[1], HOOK_FIRM_DEG),
                        firm.q_end,
                        start_pose=(at.pos, at.quat),
                    )
            else:
                swing, why = planner.motion(
                    swing_goals(model, cand, HOOK_ANGLE_DEG, lag),
                    plan["approach"].q_end,
                    start_pose=(cand["pos"], cand["quat"]),
                )
            if swing is None:
                say(f"  hook lag {lag:g}° declined: {why}")
                continue
            after = HookBackOff()
            door = opened(closed, HOOK_ANGLE_DEG)
            end = swing.goals[-1]
            ok, why = after.plan(planner, door, swing.q_end, (end.pos, end.quat))
            if not ok:
                say(f"  hook lag {lag:g}° declined: {why}")
                continue
            planner.join(after.motion, model.cabinet())
            margin = planner.limit_margin(after.motion.joined.q)
            if margin < HOOK_EXIT_LIMIT_MARGIN_DEG:
                say(f"  hook lag {lag:g}° declined: only {margin:.1f}° of joint clearance on withdrawal")
                continue
            planner.join(swing, model.cabinet())
            if firm is not None:
                planner.join(firm, model.cabinet())
            return dict(
                plan,
                door=dict(closed, hook=True),
                cand=cand,
                # firm, then light: `swing` is the firm pull (it starts at the grasp), `light_swing` the rest
                **({"swing": swing} if firm is None else {"swing": firm, "light_swing": swing}),
                swing_deg=HOOK_ANGLE_DEG,
                lag=lag,
                name="stationary hook pull",
                after_msg="stationary hook pull and exterior release",
                after=after,
            )
    except Refused as e:
        say(f"  hook preflight declined: {e}")
    return None


def _library_hints(planner, geom, cand, standoff):
    """(lags in the order to try, line-up joints or None) from PLAN_LIBRARY for this handle; (HOOK_LAGS_DEG, None)
    without a library or with no planned handle near this one."""
    lib = PLAN_LIBRARY
    if lib is None:
        return HOOK_LAGS_DEG, None
    yaw = plan_library.door_yaw_deg(geom["n"])
    lags = lib.lag_order(geom["h_raw"], yaw, HOOK_LAGS_DEG)
    near = lib.seed(geom["h_raw"], yaw)
    seed = None
    if near is not None:
        seed, why = planner.fk.ik(lineup_point(cand, standoff), cand["quat"], near)
        if seed is None:
            say(f"  library seed: no IK at this line-up from its joints ({why})")
    hooked, planned = lib.feasible(geom["h_raw"], yaw)
    say(
        f"  plan library: {hooked} of {planned} planned handles near this one hooked; lags "
        f"{', '.join(f'{lag:g}' for lag in lags)}; {'seeded' if seed is not None else 'no seed'}"
    )
    return lags, seed


def _library_refuses(geom):
    """True (and why, said) when PLAN_LIBRARY planned at least LIBRARY_REFUSE_MIN handles near this one and none
    hooked."""
    lib = PLAN_LIBRARY
    if lib is None:
        return False
    yaw = plan_library.door_yaw_deg(geom["n"])
    hooked, planned = lib.feasible(geom["h_raw"], yaw)
    if planned < LIBRARY_REFUSE_MIN or hooked:
        return False
    h = np.asarray(geom["h_raw"], float)[:3]
    where = ""
    near = [e for _, e in lib.near(h, yaw, radius=np.inf, k=len(lib.entries)) if e.get("ok")]
    if near:
        e = near[0]
        d = (np.asarray(e["h"], float) - h) * 100
        where = (
            f"; the nearest that hooked had the handle {d[0]:+.0f} cm out, {d[1]:+.0f} cm left, door yaw "
            f"{float(e['yaw']):+.0f} deg"
        )
    say(
        f"  plan library: none of the {planned} planned handles within {plan_library.NEAR_M * 100:.0f} cm of this one "
        f"hooked -- the hook refused without planning{where}"
    )
    return True


def _hook_from(planner, goals, q0, model, cand, geom, lags):
    """The hook planned from approach `goals` (approach_goals), or None (the approach or every lag declined). SlowPlan
    when cuRobo had no approach within HOOK_APPROACH_PLAN_S."""
    planner.free_plan_s = HOOK_APPROACH_PLAN_S or None
    try:
        approach, why = planner.motion(goals, q0, from_arm=True)
    finally:
        planner.free_plan_s = None
    if approach is None:
        say(f"  hook approach declined: {why}")
        return None
    planner.join(approach, model.cabinet())
    return _plan_hook(planner, dict(cand=cand, model=model, approach=approach), geom, lags)


def _hook_preflight(planner, geom, q0, staging, free_speed=None):
    """Plan the validated front approach before searching the push fallback."""
    if F.GRASP == "side":
        return None
    cand = next((g for g in grasp_candidates(geom, "front", (HOOK_TILT_DEG,)) if not g["flip"]), None)
    say(f"  hook grasp tilt {HOOK_TILT_DEG} deg")
    if cand is None:
        return None
    model = FridgeModel(closed_door(geom, cand["h"], cand["pos"], cand))
    planner.search()
    try:
        parked = np.radians(F.START_JOINTS_DEG) if staging is None else staging
        if planner.preflight_start(model.full(0.0), q0, parked):
            return None
        standoff = HOOK_LINEUP_M or standoffs(cand)[0]
        if LIBRARY_REFUSE and _library_refuses(geom):
            return None
        lags, seed = _library_hints(planner, geom, cand, standoff)
        plan = None
        if seed is not None:
            # the joints the library's nearest handle lined up with: a joint plan there, and the hook from it
            goals = approach_goals(model, cand, standoff, seed, f"line up {standoff * 100:.0f} cm out (library seed)")
            try:
                plan = _hook_from(planner, goals, q0, model, cand, geom, lags)
            except (pl.OverBudget, pl.PlannerBusy, pl.StartNotClear, pl.SlowPlan):
                raise  # the unseeded search would meet the same (SlowPlan: cuRobo is still finishing the seeded plan)
            except Refused as e:
                say(f"  hook approach (library seed) declined: {e}")
            if plan is None:
                say("  the library's seed found no hook: the approach's pose goal, as without the library")
        if plan is None:
            plan = _hook_from(planner, approach_goals(model, cand, standoff), q0, model, cand, geom, lags)
        if plan is None:
            return None
        approach = plan["approach"]
        if free_speed is not None:
            # Keep the preflight and fallback request order for refused hooks.
            # A declined retime leaves the original checked approach in place.
            try:
                planner.join(approach, model.cabinet(), speed=free_speed)
            except Refused as error:
                say(f"  hook approach retime declined: {error}")
        planner.check_deadline()
        return plan
    except pl.SlowPlan as e:
        say(f"  hook approach declined: {e} (a handle this hard to reach refused before any other request)")
        return None
    except Refused as e:
        say(f"  hook approach declined: {e}")
        return None


def _select_open_plan(planner, geom, q0, staging, hook, fallback, hook_free_speed=None, hook_only=False):
    if not hook:
        return fallback()
    previous_deadline = planner.deadline
    deadline = time.monotonic() + HOOK_PREFLIGHT_S
    planner.deadline = deadline if previous_deadline is None else min(deadline, previous_deadline)
    started = time.monotonic()
    try:
        plan = _hook_preflight(planner, geom, q0, staging, hook_free_speed)
    finally:
        planner.deadline = previous_deadline
        say(f"  hook preflight: {time.monotonic() - started:.1f} s of the {HOOK_PREFLIGHT_S:.0f} s allowed")
    if plan is not None:
        say(f"  preflight selected the stationary hook pull (the hand ends {plan['lag']:g} deg behind the door)")
        return plan
    if hook_only:
        raise Refused("The hook pull does not plan from here and the goal set hook_fallback false: no other open tried")
    say("  hook preflight declined; searching the fast push open")
    return fallback()


def release_back_off(ai, planner, execute):
    """release_only: let go and back straight off the handle from wherever the hand is (a run that stopped holding
    it), against the door where the hand says it is."""
    say("\n===== release, back off the handle =====")
    door = load_door()
    st = ai.get_state()
    door = opened(door, abs(hand_angle(door, st["ee_pos"])))
    model = FridgeModel(door)

    def plan(st):
        planner.search()
        pose = (np.asarray(st["ee_pos"][:3]), np.asarray(st["ee_pos"][3:7]))
        if door.get("hook"):
            # the hook's hand has turned about the bar: off it along the hand's own axis, as its planned withdrawal
            for distance in HOOK_RELEASE_BACK_OFFS_M:
                after = HookBackOff(distance)
                if after.plan(planner, door, st["position"], pose, from_arm=True)[0]:
                    say(f"  hook back-off: {distance * 100:.0f} cm along the hand")
                    return after.motion, ""
        _, motion, why = P.plan_back_off(planner, model, float(door["door_open_deg"]), pose, st["position"], True)
        return motion, why

    motion, why = plan(st)
    if motion is None:
        raise Refused(f"back-off: {why} -- NOT releasing, arm untouched.")
    if not execute:
        say("DRY RUN (release + back-off) -- nothing commanded.")
        return True
    planner.join(motion, model.cabinet())
    P._release(ai, hold=bool(door.get("hook")))
    # The arm settles when the jaws let a loaded door go (WS11-HOOK2, 1.2 N m of hinge friction: 1.1 deg, and the
    # back-off planned before the release was refused with the jaws open): plan it again from where the arm is now.
    now = P.wait_settled(ai, planner.checkpoint)
    moved = float(np.degrees(np.max(np.abs(pl._short_delta(st["position"], now["position"])))))
    if moved > pl.START_TOL_DEG / 2:
        say(f"  the arm settled {moved:.1f} deg when the jaws opened -- planning the back-off again from there")
        motion, why = plan(now)
        if motion is None:
            raise Refused(f"back-off after the release: {why} -- the jaws are open, the arm holds where it is.")
        planner.join(motion, model.cabinet())
    return planner.run(motion, "back off the handle")


def save_planned_door(plan, push, after):
    """Write DOOR_FILE as the open just planned would leave it (a dry run's save_door): the closed door, the hinge, the
    door model, and the door at the planned push angle and dock (or the pull angle for a pull-only action).
    Replaces the file."""
    door = opened(plan["door"], plan["swing_deg"])
    door = P.planned_door_after(door, push, after if push else None)
    door.update(plan["hinge_fields"])
    dc.DOOR_FILE.unlink(missing_ok=True)
    save_door_geometry(**door, saved_by="dry-run open (save_door): the door as the planned open would leave it")
    say(
        f"door file {dc.DOOR_FILE}: saved as the planned open would leave it -- door open {door['door_open_deg']:.0f} "
        f"deg (sense {int(door['open_sign']):+d}), hinge {np.round(door['hinge'], 3)}. Open the door to that by hand "
        "before testing the close."
    )


def _predictive_dock(detect_at_dock, planner, make_after, swing, staging, adaptive_pull):
    """Use the scene to identify a candidate for wrist-confirmed replanning."""
    from capability_engine import ArmError

    from . import dock_ready

    stop = Event()
    future = None
    ready = Future()

    def checkpoint():
        if stop.is_set():
            raise Refused("The dock look is ready")
        planner.checkpoint()

    @timing.timed("speculative_preflight")
    def preview(geom, joints, delta, yaw, mount, route):
        inverse = R.from_rotvec([0, 0, -yaw])

        def point(value):
            return inverse.apply(np.asarray(value, float) + np.r_[mount - delta, 0]) - np.r_[mount, 0]

        h = point(geom["h_raw"])
        n = inverse.apply(geom["n"])
        orient = (inverse * R.from_quat(geom["orient"])).as_quat()
        mid = None if geom["door_mid"] is None else point(geom["door_mid"])
        seen = None if geom["hinge_seen"] is None else point(geom["hinge_seen"])
        try:
            hinge, _, _, fields = shared.FIND_HINGE(h, orient, n, seen)
            predicted = dict(
                geom, h_raw=h, n=n, orient=orient, door_mid=mid, hinge=hinge, hinge_seen=seen, hinge_fields=fields
            )
            speculative = pl.Planner(planner.arm, planner.world, planner.fk, checkpoint, planner.budget_s)
            if route and hasattr(planner.arm, "stream"):
                speculative.deadline = time.monotonic() + 1.5
                try:
                    motion = timing.timed("ready_arm_plan")(dock_ready.plan_ready)(
                        speculative, geom, predicted, joints, route, mount
                    )
                    if motion is not None:
                        ready.set_result(motion)
                except (Refused, ArmError, ValueError) as error:
                    say(f"  arm ready pose unavailable: {error}")
                finally:
                    speculative.deadline = None
            plan = plan_open(
                speculative, predicted, joints, swing, make_after(), staging=staging, adaptive_pull=adaptive_pull
            )
        except (Refused, ArmError, ValueError) as error:
            say(f"  scene preflight unavailable: {error}")
            return None
        return proven.make_record(plan["door"]["grasp"], plan, h, n, "plan")

    def on_route(*args):
        nonlocal future
        if future is None:
            future = pool.submit(copy_context().run, preview, *args)
            return lambda: ready.result() if ready.done() else None

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            geom, joints = detect_at_dock(on_route)
        finally:
            stop.set()
    prediction = None if future is None else future.result()
    if prediction is not None and (
        np.linalg.norm(geom["h_raw"] - prediction["handle"]) > 0.03
        or np.dot(geom["n"], prediction["normal"]) < np.cos(np.radians(3))
    ):
        prediction = None
    return geom, joints, prediction


def run(
    ai,
    planner,
    execute,
    swing_deg=None,
    push=True,
    release_only=False,
    speed=1.0,
    log_args=None,
    grasp_offset=0.0,
    save_door=False,
    around=True,
    chair_moved=False,
    chair_back_dir=F.CHAIR_BACK_DIR,
    drive_chair=None,
    base_moves=True,
    search_alternate_placements=False,
    staging=None,
    progress=None,
    detect_at_dock=None,
    detect_at_start=None,
    detect_retry=None,
    allow_short_handoff=False,
    short_reentry=False,
    fast=False,
    predictive=False,
    hook=False,
    hook_fallback=True,
    on_contact=None,
):
    """The open as the node runs it, logged to RUNS_DIR/<time>_open. `planner`: this action's planning.Planner.
    `on_contact(True)` when an executed open's contact with the door starts (the hand at the handle before the
    gripper closes; a release_only's or a chair_moved push's first step), `on_contact(False)` when it is over (what
    follows the pull has run; a grasp retry retreats). An open that stops in between leaves it to the caller.
    Pull to `swing_deg` when specified, or SWING_DEG without `push`. The automatic push-open searches front then side
    grasps. `grasp_offset`:
    grasp this far (m) above the middle of the bar (set_grasp_offset). `release_only`: let go and back off the handle,
    nothing else (when a run stopped holding it). `save_door`: a dry run that plans OK also writes DOOR_FILE as the
    planned open would leave it (save_planned_door). `around` (the full-pull path only, `push` false): False tests the
    pull alone -- after the swing just let go and back off the handle. With `push`, the open may stop after the pull and
    the back-off, asking for a wheelchair move (push_open.NEXT_STEP); `chair_moved` then does the rest: the push, from
    where the hand is (push_after_chair_move). `chair_back_dir`: which way moving the wheelchair back moves the fridge
    in the arm's frame. `drive_chair` (the goal's drive_base: base_drive.move_chair): the push-open's wheelchair move is
    driven by the base within this goal, not asked for. `base_moves` False: the open plans no wheelchair move at all
    (the push from where the chair stands, or it refuses), and the placement advice leaves out the cells that need
    one (constants CELLS_NEEDING_BASE_MOVE). `hook` tries a stationary partial-closure pull when the default opening
    angle is requested, with the normal checked push as a pre-motion fallback (`hook_fallback` False: it refuses
    before any motion instead). Its free-space approach uses full
    planner speed at the default hook speed. Returns True when it finished
    (or the dry run passed); raises Refused."""
    global BASE_MOVES
    P.NEXT_STEP, P.NEXT_MOVE, P.FINAL_ANGLE_DEG = "", 0.0, None
    BASE_MOVES = bool(base_moves)
    LAST_CHECKS.clear()

    if fast:
        planner.feedback_settle = True

    @timing.timed("open_task")
    def task():
        global LAST_PLAN
        if release_only:
            if execute and on_contact is not None:
                on_contact(True)  # the hand is on the handle
            return release_back_off(ai, planner, execute)
        if chair_moved:
            if not BASE_MOVES:
                raise Refused("chair_moved is the push after a wheelchair move, and base_moves false plans none.")
            if not push:
                raise Refused("chair_moved is for the push-open's push, after the open asked for a wheelchair move.")
            if execute and on_contact is not None:
                on_contact(True)  # the push
            return push_after_chair_move(ai, planner, execute, chair_back_dir)
        set_grasp_offset(grasp_offset)
        swing = swing_deg or (F.PUSH_OPEN_PULL_DEG if push else F.SWING_DEG)
        max_pull = F.PUSH_OPEN_TO_DEG - F.PUSH_OPEN_MIN_PUSH_DEG
        if push and swing > max_pull:  # push_open would refuse after the pull, holding the handle
            raise Refused(
                f"swing_deg {swing} leaves the push-open too little to push (it pushes on to {F.PUSH_OPEN_TO_DEG}): at "
                f"most {max_pull} with push_open, or push_open false for a full pull."
            )
        if execute and dc.DOOR_FILE.exists():
            # this open moves the door: a push an earlier open left waiting for a wheelchair move no longer fits it
            save_door_geometry(push_after_chair_move=None, close_chair_back=None)
        say("\n===== OPEN: detect, plan the whole open (cuRobo) =====")

        def make_after():
            if push:
                return PushOpen(
                    chair_back_dir,
                    base_moves=BASE_MOVES,
                    allow_short_handoff=allow_short_handoff,
                    short_reentry=short_reentry,
                    settle_margin_deg=HOOK_FALLBACK_SETTLE_MARGIN_DEG if hook and swing_deg is None else 0.0,
                )
            return ReleaseAround() if around else ReleaseBackOff()

        after = make_after()
        LAST_PLAN = None
        adaptive_pull = push and swing_deg is None and F.GRASP in ("auto", "side")
        prediction = None
        if predictive:
            geom, q0, prediction = _predictive_dock(detect_at_dock, planner, make_after, swing, staging, adaptive_pull)
        else:
            detect_initial = detect_at_dock or detect_at_start or partial(detect, ai)
            with timing.span("initial_observation"):
                geom, q0 = detect_initial()
        looked_at = time.monotonic()
        getattr(planner, "confirm_plan", bool)()  # stop_after look (node._step_open_phase); nothing without it
        h, n = geom["h_raw"], geom["n"]
        start = f"Start joints {np.round(np.degrees(q0), 1)}."
        hook_free_speed = min(1.0, speed / HOOK_DEFAULT_SPEED)
        try:
            plan = timing.timed("final_preflight")(_select_open_plan)(
                planner,
                geom,
                q0,
                staging,
                hook and push and swing_deg is None,
                lambda: plan_open(
                    planner,
                    geom,
                    q0,
                    swing,
                    after,
                    staging=staging,
                    adaptive_pull=adaptive_pull,
                    progress=progress,
                    prediction=prediction,
                ),
                hook_free_speed=hook_free_speed,
                hook_only=not hook_fallback,
            )
            if plan["cand"].get("hook"):
                after = plan["after"]
                after.home_speed = hook_free_speed  # home as fast as the approach came in
            if hook and push and swing_deg is None:
                took = plan["cand"].get("hook")
                LAST_CHECKS["route"] = f"hook, lag {plan['lag']:g} deg" if took else "push-open (hook declined)"
        except Infeasible as e:  # not plannable from here: where to put the wheelchair is the answer
            if e.payload.get("reason") == "door_sweep_blocked":
                raise
            _, hint = placement_moves(h, n)
            found = ""
            if search_alternate_placements and not execute:
                found = search_placement(planner, geom, q0, swing, make_after, hint, adaptive_pull=adaptive_pull)
            nomove = (
                " (base_moves false: no wheelchair move was planned; from this placement the push needs one)"
                if push and not BASE_MOVES
                else ""
            )
            message = f"{e}{nomove} -- refusing before any motion. {start}{placement_primary(h, n)}{found}"
            payload = e.payload
            if found:
                payload = {**payload, "checked_placement_advice": found.strip()}
            raise Infeasible(message, payload=payload) from e
        except StagingRequired as e:
            e.args = (f"{e} -- refusing before any motion. {start}{placement_secondary(h, n)}",)
            raise
        except Refused as e:  # something else (the arm's start, the planner, ...): placement only as an aside
            raise Refused(f"{e} -- refusing before any motion. {start}{placement_secondary(h, n)}") from e
        plan.update(after=after, hinge_fields=geom["hinge_fields"], door_mid=geom["door_mid"], looked_at=looked_at)
        LAST_PLAN = dict(plan, geom=geom, q0=q0)
        say(f"  planning: {planner.summary()}")
        if not plan["cand"].get("hook"):
            record_proven(plan, geom, "plan")  # the next search tries this grasp first (proven.py)
        if not execute:
            say(f"\nDRY RUN -- would grasp, then swing {plan['swing_deg']} deg. Nothing commanded.")
            after.dry_run(drive_chair)
            if save_door:
                save_planned_door(plan, push and not plan["cand"].get("hook"), after)
            return True
        try:
            swung = timing.timed("approach_and_pull")(execute_or_let_go)(
                ai, planner, plan, fast=fast, on_contact=on_contact
            )
        except GraspUnconfirmed as first:
            if plan["cand"].get("hook") and not hook_fallback:  # the retry below plans the push-open
                # the jaws are open and off the bar: back out to the wrist look (the start pose), as the retry does,
                # instead of leaving the hand at the handle
                if on_contact is not None:
                    on_contact(False)
                try:
                    retry_grasp_view(ai, planner, plan)
                except Refused as e:
                    raise Refused(
                        f"{first} Going back to the start pose failed ({e}): the arm holds at the handle, the jaws "
                        "open."
                    ) from first
                say(f"  {first} Back at the start pose.")
                raise Refused(
                    f"{first} The arm went back to the start pose; the door is closed. The goal set hook_fallback "
                    "false: no other open tried."
                ) from first
            say(f"  {first} Taking one new wrist look before trying again.")
            if on_contact is not None:
                on_contact(False)  # the retreat, the new look and the way back in are free moves
            retry_grasp_view(ai, planner, plan)
            try:
                geom, q0 = detect(ai) if detect_retry is None else detect_retry()
            except Refused as e:
                raise GraspUnconfirmed(f"{first} The retry wrist look failed: {e}") from e
            # A grasp retry updates the moving appliance. Retain the parked bay
            # registration in the arm planner from the initial look.
            geom = dict(geom, grasp_retry=True, cabinet_anchor=plan["door"].get("cabinet_anchor"))
            looked_at = time.monotonic()
            after = make_after()
            try:
                plan = timing.timed("retry_preflight")(plan_open)(
                    planner, geom, q0, swing, after, staging=staging, adaptive_pull=adaptive_pull
                )
            except Refused as error:
                raise Refused(f"{first} Could not plan a new grasp after retreating: {error}") from error
            plan.update(after=after, hinge_fields=geom["hinge_fields"], door_mid=geom["door_mid"], looked_at=looked_at)
            LAST_PLAN = dict(plan, geom=geom, q0=q0)
            swung = timing.timed("approach_and_pull")(execute_or_let_go)(
                ai, planner, plan, fast=fast, on_contact=on_contact
            )
        if not swung:
            if plan["cand"].get("hook"):
                if "let_go" in LAST_CHECKS:
                    say(f"Hook stopped; {LAST_CHECKS['let_go']['words']}")
                else:
                    say("Hook stopped in place. Check the door and the grip; release_only lets go and backs off.")
                return False
            holding = float(ai.get_state()["gripper_pos"]) > 0.2
            say(
                "swing did not finish -- stopping "
                + (
                    "(still holding the handle)."
                    if holding
                    else "(the gripper is OPEN: the hand is off or loose on the "
                    "handle; the door may move -- check it before release_only or a new open)."
                )
            )
            return False
        if not plan["cand"].get("hook"):
            record_proven(plan, geom, "arm")  # the swing finished on the arm: tried before ones that only planned
        confirm = getattr(planner, "confirm_phase", None)
        if confirm is not None:
            confirm("withdraw")
        ok = timing.timed("post_pull")(after.execute)(ai, planner, drive_chair)
        if on_contact is not None:
            on_contact(False)
        if plan["cand"].get("hook"):
            if ok:
                P.FINAL_ANGLE_DEG = float(load_door()["door_open_deg"])
            verified = door_check(90.0)
            if plan.get("hook_short"):
                lost = plan.get("hook_grip_lost_deg")
                deg = float(lost if lost is not None else load_door()["door_open_deg"])
                # the node's error: the hand let go and the arm backed off (and went home), not a stop at the handle
                LAST_CHECKS["hook_short"] = dict(door_deg=deg, grip_lost=lost is not None, backed_off=bool(ok))
                say(
                    f"Hook pull ended with the door ~{deg:.0f} deg open, outside 90 to {HOOK_ANGLE_DEG + 2:g}"
                    + (" (the grip was lost)" if lost is not None else "")
                    + f": the hand let go and {'backed off' if ok else 'the back-off stopped short'}; "
                    "the open does not count."
                )
                return False
            return ok and verified
        if ok and not P.NEXT_STEP:  # an open still waiting for its wheelchair move has not pushed yet
            ok = door_check(F.PUSH_OPEN_TO_DEG if push else swing, P.FINAL_ANGLE_DEG if push else None)
        return ok

    ok = logged_run("open", ai, log_args or {}, speed, task, fast=fast)
    say(f"\nOPEN {'OK' if ok else 'STOPPED'}{'' if execute else ' (dry run)'}")
    return ok
