"""Action `close`: push the microwave door shut, reaching over its top -- no grasp.

Where the door is comes from the caller (`door`, door_frame's fields): the node builds it from the microwave in the
orchestrator's world state (scene_door: odom3d's box, read right before the close plans), open as far as the push-open
leaves it (taken, not measured). The motion, all in arm_mount:

1. Above: one cuRobo joint move (reach: the open door in cuRobo's world) to a point above the open door's outer
   side, the gripper closing on the way (a narrower hand), the hand pointing down (tipped so the wrist leans back
   toward the arm), its lowest point ABOVE_TOP_M over the door's top.
2. Down: a straight line down beside the door's outer face, PRE_M off it, between the hinge and the handle (the handle
   sticks out of that face, so the hand stays U_FROM_HANDLE_M inside it), to the push height.
3. Sweep: a straight line from there to SEAT_FROM_M short of the closed door's front at that distance from the
   hinge, the hand's orientation held; the door swings nearly shut ahead of the hand.
4. Seat: slowly straight into the closed door's face (along its normal), up to EXT_M past where the hand's side meets
   it, ending when the force rises past `push_force_n` (the door against its frame, the latch).
5. Back off straight out from the closed door (BACK_OFF_M).
   The four lines run one after another on one joint-velocity impedance stream at 100 Hz (as the fridge's close_base,
   without the base). Only the seat watches the force; a seat that ends without meeting the door is a failure. No
   force ceiling of our own: the driver's contact detection (the task's joint thresholds) stops the arm on a hit.
6. To the driver's 'home' preset (go_to_preset: cuRobo plans, the driver runs it), the shut door, the body and the
   wall in cuRobo's world -- where the open and the other tasks end.

Before anything moves, the whole plan is checked on the arm's own model (/arm/robot_description): the joint move's
way by local IK from where the arm is (it keeps its shape), the lines by running the stream's own resolved-rate law
over them (joints kept LIMIT_MARGIN_DEG inside their limits), and the arm kept ARM_CLEAR_M clear of the open door, its
handle, the microwave body and the wall beside it (boxes from the door; WALL_*) on the way down, and of the body,
the wall and the door where the hand has it during the sweep and the seat; and the lines (down, sweep, seat, back-off)
clear of the chair's keep-out (the stream doesn't check it); and the gripper's and its camera's boxes HAND_CLEAR_M clear
of the open door, the handle, the body and the wall on the way down (the way laid out HAND_PRE_M off the door beyond
them, tried in that order). The hand's tilt, the way it leans, the
distance from the hinge and the push height are searched in that order of preference; the first that passes is run.
The search runs in a forked process of its own (plan_apart), off the node's callbacks.

Holding a container (`holding`: the tupperware microwave_grab took out, carried level with the fingers' line up): the
container is never tipped further than it was carried. The arm lifts straight up first, bringing the container exactly
level on the way (the carry on the arm left it 10 deg off), and from there the hand only turns about the vertical
(HOLD_HEADINGS_DEG); the gripper is left as it is. The motion is the same five steps, but the container (CONTAINER_*: a
17 cm tupperware held by its brim) is in every check: it clears the door, its handle, the body and the wall on the way
over and down, and the body and the wall during the sweep. A level hand can't push with the gripper: the container
sticks out past it on every side but the wrist's. So the container pushes the door, and a heading passes only if the
container, not the hand or its wrist camera, meets the door first (by HOLD_LEAD_M) at every angle the door passes
through. The way above the door runs through more knots (HOLD_APPROACH_KNOTS), clear of the chair's keep-out as
run_level checks it (the way back too), each move between two of them checked never to tip the container further than
it was (or HOLD_TILT_TOL_DEG), and it runs exactly as checked (run_level: one timed joint trajectory, not cuRobo's one
move nor its own way between the knots). With the hand level, the push's distance from the hinge is the container's (it
sits up to 9 cm nearer the hinge than the tool on the open door), and the container keeps HOLD_HINGE_CLEAR_M from the
hinge (pushed at its hinge end the door doesn't turn) and HOLD_HANDLE_CLEAR_M from the handle on the seat. The sweep
and the seat go slower (HOLD_V_SWEEP, HOLD_V_SEAT). At the end the arm goes back the way it came over (way_back,
checked when planning and again from where the back-off ends, run as run_level runs it) to just over where it started,
not home (the preset turns the fingers' line horizontal: the container on its side). It is planned from where the arm
is, never from the view pose.
"""

import contextlib
import itertools
import math
import multiprocessing
import re
import signal
import time

import numpy as np
from capability_engine import sim
from capability_engine.arm import GripperTarget, JointTarget
from door_common import common as dc
from door_common.common import Refused, say
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from . import placement, recording
from .constants import DOOR_PAST_HANDLE, DOOR_T, HINGE_BEHIND_FACE

# The goal's settings (the `close` action's schema) and their defaults.
CLOSE_DEFAULTS = {
    "push_force_n": 20.0,  # the push is done once the hand's force rises past this (the door against its frame)
    "push_z": None,  # arm_mount height of the push (m); None: searched (PUSH_ZS_FROM_MID_M)
    "door_deg": None,  # how far the door is open now (deg); None: the door's door_open_deg (scene_door.OPEN_DEG)
    "holding": None,  # the hand holds a container (keep it level); None or false: an empty hand
}

# -- the plan ---------------------------------------------------------------------------------------------------------
PUSH_ZS_FROM_MID_M = (0.0, 0.03, -0.03, 0.06)  # push heights tried holding, from the middle of the door's height
# ... and with an empty hand, below the door's top: the edge every door file agrees on (11.6-12.5 cm over the handle in
# the six on record; their bottoms 5.5-8.9 cm under it, the door taped 25.4 cm tall), so the wrist camera, 9-10 cm up
# the wrist from the tool point, passes over the door's top instead of pushing it (12-10's doors measured 17.7 and
# 19.7 cm tall: from their middle the push came 3-6 cm lower, and in the twin the camera pushed the door, 15-40 N)
PUSH_ZS_BELOW_TOP_M = (0.055, 0.045, 0.065)
CAMERA_ABOVE_TOP_M = 0.02  # an empty hand's wrist camera this far over the door's top on the sweep and the seat
U_FROM_HANDLE_M = (0.12, 0.15, 0.09)  # the hand this far in from the handle toward the hinge (along the door)
U_MIN_M = 0.10  # ... but never nearer the hinge than this
# the hand pointing down, tipped this much: a hand straight down can't reach the closed door's front (its wrist would
# be right over it, ~0.9 m out)
TILTS_DEG = (30.0, 45.0, 15.0)
# ... so its wrist leans toward (deg round from the closed door's normal, toward the open door's outer side): back
# toward the arm brings the wrist nearer at the end of the push; turned away from the open door keeps it off the handle
# but is harder to reach above the door
TOWARD_DEG = (0.0, 45.0)
# The fingers close across the door's face (tool x along the open door's outward normal): the gripper's narrow side
# runs along the door, toward the handle, and the backs of the closed fingers push.
APPROACH_STEPS = 60  # the way above the door: local IK this many steps along it (the arm keeps its shape)
APPROACH_KNOTS = 3  # ... run as one blended cuRobo motion through this many of them
APPROACH_BLEND_M = 0.05
PLAN_BUDGET_S = 30.0
TRY_SAMPLES = 16  # tool points of a candidate's way above the door, drawn (try_points)
TRY_POLL_S = 0.05  # plan_apart passes the search's candidates on this often
HAND_HALF_M = 0.05  # the hand's half width across the push (the gripper's base, the widest part)
PRE_M = 0.03  # the way down passes this far off the door's outer face (beyond the hand's reach toward it: points())
HANDLE_OUT_M = 0.05  # the handle sticks out this far from the door's face
ABOVE_TOP_M = 0.08  # the hand's lowest point this far over the door's top above it (12-08: at 0.05 cuRobo, the door in
#   its world padded DOOR_BOX_PAD_M, found the hand there 1 cm inside it and had no move there)
FINGER_BELOW_TOOL_M = 0.03  # the fingertips this far past the tool point
SEAT_FROM_M = 0.04  # the sweep ends this far out from the closed door's face (the door may meet its frame early)
EXT_M = 0.08  # the seat goes on this far into the face (the hand meets it within a few cm): it ends on the force
#   (12-10: at 0.06 a seat met the door 1.6 cm before its line's end and stopped at 6 N; the force builds over ~1 cm)
RETURNED_HOME = None  # whether the last close got back (home, or holding: over where it started); None: the door
# wasn't shut, or a dry run
BACK_OFF_M = 0.12  # after the push, straight out from the closed door this far (12-09: at 0.08 cuRobo took the start
# of the move home, the tool 11 cm off the face, to be in the padded shut-door box)
DOOR_FOUND_MAX_M = 0.06  # return_home: the shut door moved to where the seat found it, if within this of the model
BODY_DEPTH_M = 0.40  # the microwave's body behind the door's face
BODY_PAST_DOOR_M = 0.12  # ... and past the door's free edge (the control panel)
BODY_PAST_HINGE_M = 0.03  # ... and past the hinge's pivot, on the hinge's side
# The wall beside the microwave on its hinge side (the kitchen's cabinet side): WALL_GAP_M out from the microwave's
# side, from WALL_FRONT_M in front of the closed door's face (negative: behind it) back past the body's back. From the
# wrist camera's depth on 12-08 9 pm (the open's start frame, its door file minutes old): the wall's face 12-14 cm
# out from the hinge's pivot (the model: 11), its front edge 8 cm behind the door's face (the model: 5); nothing in
# front of the microwave there. (By hand, 12-09: 8 cm out, "9 cm in front of the hinge".) Its thickness and height are
# the model's: WALL_T_M thick, from WALL_BELOW_M under the door's bottom to WALL_ABOVE_M over its top
WALL_GAP_M = 0.08
WALL_FRONT_M = -0.05
WALL_T_M = 0.05
WALL_BELOW_M = 0.10
WALL_ABOVE_M = 0.60
OBSTACLE_NAMES = ("door", "handle", "body", "wall")  # boxes()'s, in its order (cuRobo's world)
ARM_CLEAR_M = 0.01  # the arm's capsules this far clear of the door, handle and body boxes
# ... and the gripper's and its camera's boxes this far on the way down (the capsules stop at the tool point's line:
# 12-10 the tilted gripper's box passed 0.4 cm off the door where the capsules said 2.1, and the stream left the line
# by 2-4 cm there; the hand met the door at 25 N on the way down). The 12-06 door at 105 deg allows 1.6 cm (its handle)
HAND_CLEAR_M = 0.015
# ... the way down laid out this far off the door beyond them (points()), tried in this order: the door's angle is the
# push-open's, not measured (a 5 deg error moves the door ~1.3 cm at the hand), but further out the point above the
# door can be out of the arm's reach
HAND_PRE_M = (0.03, 0.025, 0.02)
ARM_RADIUS_M = 0.05  # the arm's links as capsules of this radius
LIMIT_MARGIN_DEG = 8.0  # every joint this far inside its limits all along both lines
LINE_STEP_M = 0.01

# -- holding a container ----------------------------------------------------------------------------------------------
# The held container (microwave_place's place_motion model of microwave_grab's brim grasp): a level cylinder of the
# 17 cm tupperware's brim radius, its axis CONTAINER_REACH_M ahead of the tool along the hand's level heading, from
# CONTAINER_BELOW_M under the tool's height to CONTAINER_ABOVE_M over it
CONTAINER_RADIUS_M = 0.0843
CONTAINER_REACH_M = 0.102
CONTAINER_BELOW_M = 0.05
CONTAINER_ABOVE_M = 0.05
# The closed 2F-85 and the bracelet behind it as a box in the tool frame (their collision hulls, the fingers closed:
# x the fingers' line, z out past the fingertips), and the wrist camera's box on it (robot.yaml)
HAND_BOX_TOOL = ((-0.065, 0.065), (-0.04, 0.04), (-0.20, 0.045))
CAMERA_BOX_TOOL = ((-0.056, 0.056), (0.045, 0.092), (-0.14, -0.088))
# The hand turned about the vertical so its level heading points this far (deg) round from straight into the
# microwave (-n) toward the open door's outer side (+: away from the door), tried in this order
HOLD_HEADINGS_DEG = (-15.0, -30.0, 0.0, 15.0, -45.0, 30.0, -60.0, 45.0)
# ... and the container's axis this far in from the handle toward the hinge on the shut door (U_FROM_HANDLE_M, the
# tool's, with an empty hand): with a hand held level the push's u is the container's, not the tool's (points()).
# 12-09 on the arm, 0.14 in (the model's handle 3.6 cm off the container's side), the container caught the handle
HOLD_U_FROM_HANDLE_M = (0.17, 0.18, 0.16, 0.19)
HOLD_HANDLE_CLEAR_M = 0.03  # ... the container this far from the handle on the seat, pressing the shut door
HOLD_LEAD_M = 0.01  # the container meets the door at least this far ahead of the hand and its camera ...
HOLD_LEAD_STEP_DEG = 10.0  # ... at every door angle this far apart, from open to shut
# ... and the container this far from the hinge's pivot all the way down, through the sweep and the seat: a push
# laid out on the tool's u drove the container into the door's hinge end, 1.4 cm from the pivot, to the 28 N stop (twin,
# 12-08). Between that and the handle (HOLD_HANDLE_CLEAR_M) a 17 cm container has little room on a 30 cm door: 6 cm
# here refused every close 12-09 afternoon on the arm (its sweep's chord passes 4.7-5.9 cm from the pivot). At 4 cm the
# twin shuts that door (at 101 deg and at 90) and the 12-08 one, the container's brim alone on the door.
HOLD_HINGE_CLEAR_M = 0.04
HOLD_V_SWEEP = 0.05  # ... swept this fast (V_SWEEP with an empty hand): food in the hand, a softer first touch
# ... and seated this fast (V_SEAT): the container is stiffer than the fingers' pads; at V_SEAT it met the frame at
# 21 N and 36 N a tick later, with the door shut (twin, 12-08)
HOLD_V_SEAT = 0.02
HOLD_APPROACH_KNOTS = 12  # the way above the door through this many knots, run exactly (run_level) ...
HOLD_TILT_TOL_DEG = 2.0  # ... and the joints' straight line between two knots tips the hand at most this much
# holding, the carry the arm starts from must have the fingers' line within this of vertical (microwave_grab's level
# carry read 10.0 deg on the arm, 12-08 9 pm; the open's view pose and the close's push read 86-89)
HOLD_CARRY_TILT_DEG = 25.0

# -- the stream (as the fridge's close_base) --------------------------------------------------------------------------
KQ = [400.0, 400.0, 400.0, 400.0, 60.0, 60.0, 60.0]
GAINS = {"kq": KQ, "zeta": 1.0, "torque_limit": [39.0, 39.0, 39.0, 39.0, 9.0, 9.0, 9.0]}
DT = 0.01
SETTLE_S = 0.5  # zero joint velocities on the impedance (it takes the arm's weight) before the first line is anchored
V_LINE = 0.15  # m/s along a line in free air (down, back-off; the fridge close_base cap) ...
V_SWEEP = 0.10  # ... this fast on the sweep (pushing the door near its hinge takes the most force) ...
V_SEAT = 0.04  # ... and this slow on the seat
HAND_ACCEL = 0.6  # m/s^2, speeding up and slowing down
LEAD_M = 0.02  # the commanded point at most this far ahead of the tool: it bounds the push force (~ stiffness x lead)
# QD_MAX: no joint faster (rad/s); when one would be, every joint slows by the same factor, so the tool stays on its
# line (12-10 on the arm: clipped joint by joint, three joints at the cap from a near-straight elbow, the hand left
# the way down by 4-5 cm)
KP, KR, QD_MAX, EMAX = 4.0, 1.5, 0.6, 0.04
NO_PROGRESS_S = 3.0
# the push tolerates the door this far off along its normal either way (the box's door read 2.2-4.2 cm off on the arm,
# 12-11; twin, the 12-10 B door moved 5 cm: in, the sweep drove it into its frame at 153 N (empty) or stalled at 79 N
# and left it 13 deg open (holding); out, the seat had 3 cm of line left past the real door):
SEAT_EXTRA_M = 0.05  # the seat streams this far past its planned end (the planned and checked one: EXT_M) ...
SEAT_HOLD_S = 0.5  # ... and is done once the force has stayed past push_force_n this long, its command held where it
# was while it does (the force doesn't grow on): a latch's resistance can pass it for a moment with the door still
# moving (12-11, 1.8-2.8 cm more under 7-20 N after the first touch), and then the hand goes on
SEAT_MAX_N = 30.0  # ... and its command eases back while the force is past this (a stiff contact doesn't build on)
SWEEP_WATCH_M = 0.06  # the empty hand's sweep ends, done, on push_force_n within this far out of its end (the door met
# its frame early: the real door closer to the arm than the model); further out its force is the door's swing. Not
# holding: there the container can jam on the door with it open (twin, the door 5 cm closer: 21.5 N at 29 deg), and a
# sweep that stalls fails the close as before


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def door_frame(door, door_deg=None):
    """The door as the close uses it: hinge H (the pivot, x y), closed normal n (out, toward the arm) and e (along
    the closed door, hinge -> handle), the handle's distance from the hinge u_h, the door's width w, its front face's
    offset from the pivot along the normal `face`, its height z (bottom, top) and how far it is open (deg)."""
    H = np.asarray(door.get("hinge_pivot") or door["hinge"], float)[:2]
    n = _unit(np.asarray(door["closed_normal"], float)[:2])
    handle = np.asarray(door["closed_handle"], float)[:2]
    e = handle - H
    e = _unit(e - n * (e @ n))
    face = float((np.asarray(door["door_mid"], float)[:2] - H) @ n) if door.get("door_mid") else HINGE_BEHIND_FACE
    deg = door.get("door_open_deg") if door_deg is None else door_deg
    u_h = float((handle - H) @ e)
    return {
        "H": H,
        "n": n,
        "e": e,
        "u_h": u_h,
        "w": u_h + float(door.get("door_past_handle", DOOR_PAST_HANDLE)),
        "face": face,
        "z": tuple(float(v) for v in door["door_z"]),
        "deg": None if deg is None else float(deg),
    }


def along(df, deg):
    """The door's direction from the hinge (2D) when it is open `deg`: it swings its free edge out toward the arm."""
    t = math.radians(deg)
    return math.cos(t) * df["e"] + math.sin(t) * df["n"]


def outward(df, deg):
    """The door's front face normal (2D) when it is open `deg` (n when closed)."""
    t = math.radians(deg)
    return -math.sin(t) * df["e"] + math.cos(t) * df["n"]


def touch_deg(df, p, body=None):
    """How far open (deg) the door is when its front face meets the hand at tool point p: the face HAND_HALF_M off
    the tool point, clamped to [0, open]. `body` (holding: push_body's points, arm_mount, from the tool): the face
    meets the first of the points p + body instead."""
    if body is not None:
        return min(_touch_point(df, v, df["face"]) for v in np.asarray(p[:2]) + body[:, :2])
    return _touch_point(df, np.asarray(p[:2]), df["face"] + HAND_HALF_M)


def _touch_point(df, xy, c):
    v = xy - df["H"]
    r = float(np.linalg.norm(v))
    if r <= c:
        return 0.0
    beta = math.degrees(math.atan2(v @ df["n"], v @ df["e"]))
    return float(np.clip(beta - math.degrees(math.asin(c / r)), 0.0, df["deg"]))


def _box_corners(box):
    return np.array(list(itertools.product(*box)), float)


def container_axis(quat):
    """Where the held container's axis is (arm_mount, from the tool point, at the tool's height) with the hand at
    `quat`: CONTAINER_REACH_M ahead along the hand's level heading."""
    z = R.from_quat(quat).as_matrix()[:, 2]
    h = np.array([z[0], z[1], 0.0])
    return CONTAINER_REACH_M * h / max(float(np.linalg.norm(h)), 1e-9)


def container_tool(quat):
    """The held container's surface points (arm_mount, from the tool point) with the hand at `quat`: rings round
    its level axis at its bottom, the brim's height and its top, and their centres."""
    a = np.linspace(0.0, 2 * math.pi, 16, endpoint=False)
    ring = CONTAINER_RADIUS_M * np.c_[np.cos(a), np.sin(a), np.zeros_like(a)]
    out = []
    for dz in (-CONTAINER_BELOW_M, 0.0, CONTAINER_ABOVE_M):
        c = container_axis(quat) + np.r_[0.0, 0.0, dz]
        out.extend([c, *(c + ring)])
    return np.array(out)


def hand_tool(quat):
    """The hand's box and its camera's corners (arm_mount, from the tool point) with the hand at `quat`."""
    M = R.from_quat(quat).as_matrix()
    return np.vstack([_box_corners(HAND_BOX_TOOL), _box_corners(CAMERA_BOX_TOOL)]) @ M.T


def camera_bottom(quat):
    """The wrist camera's lowest point (m) over the tool point with the hand at `quat` (its box's corners)."""
    M = R.from_quat(quat).as_matrix()
    return float(np.min((_box_corners(CAMERA_BOX_TOOL) @ M.T)[:, 2]))


def push_body(quat):
    """Everything the held hand carries (arm_mount, from the tool point): (hand and camera corners, container)."""
    return hand_tool(quat), container_tool(quat)


def carry_tilt_deg(quat):
    """How far (deg) the held container is tipped with the hand at `quat`: its axis, the fingers' line (tool x),
    from the vertical."""
    x = R.from_quat(quat).as_matrix()[:, 0]
    return float(np.degrees(np.arccos(min(1.0, abs(float(x[2]))))))


def level_quat(quat0, heading=None):
    """The hand holding the container exactly level: the fingers' line vertical (up or down as at `quat0`), the tool
    level, pointing along `heading` (2D; None: where quat0 points). None when quat0's fingers' line is more than
    HOLD_CARRY_TILT_DEG off vertical (not the level carry's grasp)."""
    M = R.from_quat(quat0).as_matrix()
    if carry_tilt_deg(quat0) > HOLD_CARRY_TILT_DEG:
        return None
    x = np.array([0.0, 0.0, 1.0 if M[2, 0] > 0 else -1.0])
    z = np.r_[M[:2, 2] if heading is None else np.asarray(heading, float), 0.0]
    z = z / max(float(np.linalg.norm(z)), 1e-9)
    return R.from_matrix(np.column_stack([x, np.cross(z, x), z])).as_quat()


def hand_level_quat(df, quat0, heading_deg):
    """The hand holding the container level (level_quat), its level heading `heading_deg` round from straight into
    the microwave (-n) toward the open door's outer side. None as level_quat."""
    a = math.radians(heading_deg)
    return level_quat(quat0, math.cos(a) * -df["n"] + math.sin(a) * outward(df, df["deg"]))


def container_leads(df, quat):
    """Why the hand (or its camera) and not the container would meet the door somewhere between open and shut; ""
    when the container leads it by HOLD_LEAD_M all the way."""
    hand, box = push_body(quat)
    deg = df["deg"]
    for k in range(int(math.ceil(deg / HOLD_LEAD_STEP_DEG)) + 1):
        t = min(deg, k * HOLD_LEAD_STEP_DEG)
        f = np.r_[outward(df, t), 0.0]  # the face's normal: the door comes at the body from +f
        lead = float(np.max(-(box @ f)) - np.max(-(hand @ f)))
        if lead < HOLD_LEAD_M:
            return f"the hand, not the container, would meet the door at {t:.0f} deg (lead {100 * lead:.1f} cm)"
    return ""


def holding_now(setting, world_state, state):
    """Whether the close holds a container: (bool, why). Only the goal's `holding: true` gives the holding close;
    unset or false, the close pushes with an empty hand (12-11, the user: the empty push is the default, whatever the
    orchestrator's world state or the gripper reads). `world_state` and `state` are kept in the signature for the
    callers and ignored."""
    if setting:
        return True, "the goal says holding"
    if setting is None:
        return False, "the default; the goal's holding: true for a container"
    return False, "the goal says empty"


def boxes(df, deg, body=True, door=True):
    """The obstacles as (centre (3,), half extents (3,), yaw rad): the door open `deg` and its handle, and the body
    and the wall beside it (OBSTACLE_NAMES)."""
    z0, z1 = df["z"]
    zc, zh = (z0 + z1) / 2, (z1 - z0) / 2 + 0.01
    out = []
    if door:
        d, f = along(df, deg), outward(df, deg)
        yaw = math.atan2(d[1], d[0])
        c = df["H"] + d * df["w"] / 2 + f * (df["face"] - DOOR_T / 2)
        out.append((np.r_[c, zc], np.array([df["w"] / 2, DOOR_T / 2, zh]), yaw))
        c = df["H"] + d * df["u_h"] + f * (df["face"] + HANDLE_OUT_M / 2)
        out.append((np.r_[c, zc], np.array([0.02, HANDLE_OUT_M / 2, zh]), yaw))
    if body:
        e, n = df["e"], df["n"]
        u0, u1 = -BODY_PAST_HINGE_M, df["w"] + BODY_PAST_DOOR_M
        v0, v1 = df["face"] - DOOR_T - BODY_DEPTH_M, df["face"] - DOOR_T
        c = df["H"] + e * (u0 + u1) / 2 + n * (v0 + v1) / 2
        out.append((np.r_[c, zc], np.array([(u1 - u0) / 2, (v1 - v0) / 2, zh]), math.atan2(e[1], e[0])))
        out.append(wall_box(df))
    return out


def wall_box(df):
    """The wall beside the microwave on its hinge side (WALL_*), as boxes() gives a box."""
    e, n = df["e"], df["n"]
    u1 = -BODY_PAST_HINGE_M - WALL_GAP_M
    u0, v0, v1 = u1 - WALL_T_M, df["face"] - DOOR_T - BODY_DEPTH_M, df["face"] + WALL_FRONT_M
    z0, z1 = df["z"][0] - WALL_BELOW_M, df["z"][1] + WALL_ABOVE_M
    c = df["H"] + e * (u0 + u1) / 2 + n * (v0 + v1) / 2
    half = np.array([(u1 - u0) / 2, (v1 - v0) / 2, (z1 - z0) / 2])
    return np.r_[c, (z0 + z1) / 2], half, math.atan2(e[1], e[0])


def _capsule_points(fk, q, upto=None):
    """Points along the arm's links every ~3 cm, from joint 2 to the tool (or to joint `upto`)."""
    pts = fk.joint_points(q)[1 : None if upto is None else upto + 1]
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        k = max(1, int(np.linalg.norm(b - a) / 0.03))
        out.extend(a + (b - a) * (i / k) for i in range(1, k + 1))
    return np.array(out)


def clearance(points, obstacles):
    """Smallest distance (m) from any of `points` (N, 3) to the obstacle boxes, minus ARM_RADIUS_M (< 0: inside)."""
    best = np.inf
    for c, half, yaw in obstacles:
        cs, sn = math.cos(yaw), math.sin(yaw)
        local = points - c
        local = np.c_[cs * local[:, 0] + sn * local[:, 1], -sn * local[:, 0] + cs * local[:, 1], local[:, 2]]
        best = min(best, float(np.linalg.norm(np.maximum(np.abs(local) - half, 0.0), axis=1).min()))
    return best - ARM_RADIUS_M


def _box_clearance(points, obstacles):
    """Smallest distance (m) from any of `points` (N, 3) to the obstacle boxes (< 0 never: 0 inside)."""
    return clearance(points, obstacles) + ARM_RADIUS_M


def _hand_surface(quat, k=5):
    """Points over the surfaces of the hand's box and its camera's (arm_mount, from the tool point) at `quat`."""
    M = R.from_quat(quat).as_matrix()
    out = []
    for box in (HAND_BOX_TOOL, CAMERA_BOX_TOOL):
        g = [np.linspace(a, b, k) for a, b in box]
        pts = np.array(list(itertools.product(*g)))
        lo, hi = np.array([a for a, _ in box]), np.array([b for _, b in box])
        out.append(pts[np.any(np.isclose(pts, lo) | np.isclose(pts, hi), axis=1)])
    return np.vstack(out) @ M.T


def hand_quat(df, tilt_deg, toward_deg):
    """The hand pointing down, tipped `tilt_deg` so its wrist leans toward `toward_deg` (round from the closed door's
    normal n toward the open door's outer side), the fingers closing across the open door's face."""
    t, a = math.radians(tilt_deg), math.radians(toward_deg)
    f = np.r_[outward(df, df["deg"]), 0.0]
    lean = np.r_[_unit(math.cos(a) * df["n"] + math.sin(a) * f[:2]), 0.0]
    z = _unit(-math.cos(t) * np.array([0.0, 0.0, 1.0]) - math.sin(t) * lean)
    x = _unit(f - (f @ z) * z)
    return R.from_matrix(np.column_stack([x, np.cross(z, x), z])).as_quat()


def follow(fk, q, start, goal, quat, step=LINE_STEP_M):
    """The joints the stream's resolved-rate law takes along the straight line start -> goal (tool held at `quat`),
    from joints q: (list, "") or (None, why) when it leaves the joint limits or the line."""
    q = np.asarray(q, float)
    k = max(1, int(math.ceil(float(np.linalg.norm(goal - start)) / step)))
    target = R.from_quat(quat)
    out = []
    lower, upper = fk.lower + math.radians(LIMIT_MARGIN_DEG), fk.upper - math.radians(LIMIT_MARGIN_DEG)
    for i in range(1, k + 1):
        p = start + (goal - start) * (i / k)
        for _ in range(8):
            pos, qt = fk.pose(q)
            err = np.r_[p - pos, (target * R.from_quat(qt).inv()).as_rotvec()]
            if np.linalg.norm(err[:3]) < 5e-4 and np.linalg.norm(err[3:]) < 5e-3:
                break
            J = fk.jacobian(q)
            q = q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
        if np.linalg.norm(err[:3]) > 0.005 or np.linalg.norm(err[3:]) > 0.05:
            return None, f"the arm can't follow the line {100 * i / k:.0f}% along"
        bad = (q < lower) | (q > upper)
        if bad.any():
            j = int(np.argmax(bad))
            return None, f"J{j + 1} would come within {LIMIT_MARGIN_DEG:.0f} deg of its limit {100 * i / k:.0f}% along"
        out.append(q.copy())
    return out, ""


def reach_above(fk, q0, pos, quat, steps=APPROACH_STEPS, lift=False):
    """The arm's way from joints q0 to the tool at (pos, quat): local IK (fk.ik, on q0's branch: the arm keeps its
    shape) along the straight line there, the hand turning evenly. `lift` (holding): straight up to pos's height
    first, then across (a carry starts low, and the line straight there would take the container across the open
    door's top), the hand turning to `quat` on the way up (the container comes level there and stays level).
    (joints at each step, "") or (None, why)."""
    p0, quat0 = fk.pose(q0)
    corners = [p0, np.r_[p0[:2], max(p0[2], pos[2])], pos] if lift else [p0, pos]
    legs = np.array([float(np.linalg.norm(b - a)) for a, b in itertools.pairwise(corners)])
    ends = np.r_[0.0, np.cumsum(legs)] / max(float(legs.sum()), 1e-9)

    def at(a):  # the point a (0-1) of the way along the corners
        k = min(int(np.searchsorted(ends, a, side="right")) - 1, len(legs) - 1)
        f = (a - ends[k]) / max(ends[k + 1] - ends[k], 1e-9)
        return corners[k] + (corners[k + 1] - corners[k]) * f

    turn = Slerp([0.0, 1.0], R.from_quat([quat0, quat]))
    turned = ends[1] if lift and ends[1] > 0.05 else 1.0  # where the hand has finished turning
    q, out = np.asarray(q0, float), []
    lower, upper = fk.lower + math.radians(LIMIT_MARGIN_DEG), fk.upper - math.radians(LIMIT_MARGIN_DEG)
    for a in np.linspace(0.0, 1.0, steps + 1)[1:]:
        q, why = fk.ik(at(a), turn(min(1.0, a / turned)).as_quat(), q)
        if q is None:
            return None, f"{why} {100 * a:.0f}% of the way"
        if np.any(q < lower) or np.any(q > upper):
            return None, f"a joint within {LIMIT_MARGIN_DEG:.0f} deg of its limit {100 * a:.0f}% of the way"
        out.append(q)
    return out, ""


def points(df, u, z, body=None, axis=None, hand=None, hand_pre=HAND_PRE_M[0]):
    """The motion's points for a push u from the hinge at height z: above the door, the push start beside it (pre),
    the sweep's end (SEAT_FROM_M out from the hand's side on the closed door's face) and the seat's end (EXT_M past
    the closed face: of the two estimates, the deeper -- seat_face()). `body`
    (holding: everything the hand carries, arm_mount, from the tool point): what reaches furthest toward the door
    and lowest (the container) sets the offsets in place of the hand's HAND_HALF_M and FINGER_BELOW_TOOL_M; and
    `axis` (container_axis()): u is the container's, not the tool's, on the open door and on the closed one (with a
    level heading its offset along the door changes as the door turns under it). `hand` (the empty hand:
    hand_tool() at its orientation): the way down passes `hand_pre` off the open door beyond the furthest the hand
    and its camera reach toward it, if that is further out than PRE_M beyond HAND_HALF_M (12-10 on the arm: the
    tilted gripper reached 7.6 cm toward the door, its box 0.4 cm off it at the bottom of the way down)."""
    d, f = along(df, df["deg"]), outward(df, df["deg"])
    c = np.zeros(2) if axis is None else np.asarray(axis[:2], float)
    if body is None:
        out_open = out_shut = HAND_HALF_M
        if hand is not None:  # the way down HAND_PRE_M off the door beyond the hand's (and camera's) real reach
            out_open = max(HAND_HALF_M, float(np.max(-(np.asarray(hand)[:, :2] @ f))) + hand_pre - PRE_M)
        below = FINGER_BELOW_TOOL_M
    else:
        out_open = float(np.max(-(body[:, :2] @ f)))
        out_shut = float(np.max(-(body[:, :2] @ df["n"])))
        below = float(-np.min(body[:, 2]))
    pre = np.r_[df["H"] + d * (u - c @ d) + f * (df["face"] + out_open + PRE_M), z]
    above = np.r_[pre[:2], max(df["z"][1] + ABOVE_TOP_M + below, z)]
    # the tool, the hand's (or the container's) side on the closed door
    shut = np.r_[df["H"] + df["e"] * (u - c @ df["e"]) + df["n"] * (df["face"] + out_shut), z]
    n = np.r_[df["n"], 0.0]
    return above, pre, shut + n * SEAT_FROM_M, shut - n * (EXT_M + df["face"] - seat_face(df))


def seat_face(df):
    """The closed door's face (its offset from the pivot along n) as far as the seat goes: the deeper of the door
    file's (door_mid's) and the pivot's own (the open puts the pivot HINGE_BEHIND_FACE behind the face it saw). 12-10
    on the arm the hand met the shut door with the tool 3.5 and 4.0 cm out from the pivot, but door_mid put the face
    2.9 cm out in one and 0.1 in the other: the first seat ran out of line 1.6 cm past where it met the door (6 N, no
    progress) and failed."""
    return min(df["face"], HINGE_BEHIND_FACE)


def plan_one(fk, df, q0, z, u, tilt, toward, approach=None, quat=None, hand_pre=HAND_PRE_M[0]):
    """One candidate: the push at height z, u from the hinge, the hand's tilt (toward), the way down `hand_pre` off
    the door (the empty hand: points()). `approach`: reach_above's result for it, if known. `quat` (holding): the
    level hand's orientation, in place of tilt and toward (then the heading, deg); the container is in the checks.
    Returns (plan dict, "") or (None, why)."""
    holding = quat is not None
    quat = quat if holding else hand_quat(df, tilt, toward)
    body = np.vstack(push_body(quat)) if holding else None
    hand = None if holding else hand_tool(quat)
    above, pre, near, end = points(df, u, z, body, container_axis(quat) if holding else None, hand, hand_pre)
    approach, why = approach or reach_above(fk, q0, above, quat, lift=holding)
    if approach is None:
        return None, f"the way above the door: {why}"
    why = _check(fk, df, approach, above, pre, near, end, quat, holding)
    if why:
        return None, why
    n_knots = HOLD_APPROACH_KNOTS if holding else APPROACH_KNOTS
    knots = [approach[round(k * (len(approach) - 1) / n_knots)] for k in range(1, n_knots + 1)]
    if holding:
        why = _level_between(fk, [q0, *knots]) or _chair_keep_out(fk, q0, knots)
        if why:
            return None, f"the way above the door: {why}"
        # the way back, from about where the back-off ends: BACK_OFF_M out from the seat's end on the closed door
        down, _ = follow(fk, approach[-1], above, pre, quat)
        sweep, _ = follow(fk, down[-1], pre, near, quat)
        off = near + np.r_[df["n"], 0.0] * (BACK_OFF_M - SEAT_FROM_M)
        backed, why = follow(fk, sweep[-1], near, off, quat)
        if backed is None:
            return None, f"the back-off: {why}"
        back, why = way_back(fk, df, backed[-1], approach, above, pre, quat)
        if back is None:
            return None, why
        why = _chair_keep_out(fk, backed[-1], back)
        if why:
            return None, f"the way back: {why}"
    return {
        "z": z,
        "u": u,
        "tilt": tilt,
        "toward": toward,
        "hand_pre": None if holding else hand_pre,
        "holding": holding,
        "quat": quat,
        "above": above,
        "pre": pre,
        "near": near,
        "end": end,
        "back_dir": np.r_[df["n"], 0.0],
        "knots": knots,
        "q0": np.asarray(q0, float),
        "over": approach if holding else None,
    }, ""


def _check(fk, df, approach, above, pre, near, end, quat, holding=False):
    """Why the motion (the way above the door, down, then the sweep and the seat) can't run; "" when it can.
    `holding`: the container (at the hand's orientation as each pose has it) clears the door, the handle and the
    body on the way over and down, and the body during the sweep; and it, not the hand, meets the door."""
    if holding:
        why = container_leads(df, quat)
        if why:
            return why
    down, why = follow(fk, approach[-1], above, pre, quat)
    if down is None:
        return f"the way down: {why}"
    obstacles = boxes(df, df["deg"])
    for q in [*approach, *down]:
        gap = clearance(_capsule_points(fk, q), obstacles)
        if gap < ARM_CLEAR_M:
            return f"the way over and down passes {100 * gap:.1f} cm from the door, its handle, the body or the wall"
    hand = _hand_surface(quat)
    for q in down:
        gap = _box_clearance(fk.pose(q)[0] + hand, obstacles)
        if gap < HAND_CLEAR_M:
            return f"the way down takes the gripper or its camera {100 * gap:.1f} cm from the door, handle, body, wall"
        if holding:
            gap = _container_clearance(fk, q, obstacles)
            if gap < ARM_CLEAR_M:
                return f"the way over and down takes the container {100 * gap:.1f} cm from the door, handle, body, wall"
    sweep, why = follow(fk, down[-1], pre, near, quat)
    if sweep is None:
        return f"the sweep: {why}"
    seat, why = follow(fk, sweep[-1], near, end, quat)
    if seat is None:
        return f"the seat: {why}"
    body = boxes(df, df["deg"], door=False)
    for q in [*sweep, *seat]:
        # the arm up to the wrist clear of the door where the hand has it, and of the body: the hand pushes the door
        # and ends pressed on the closed door's face
        pos, qt = fk.pose(q)
        door = boxes(df, touch_deg(df, pos, np.vstack(push_body(qt)) if holding else None), body=False)
        gap = clearance(_capsule_points(fk, q, upto=6), door + body)
        if gap < ARM_CLEAR_M:
            return f"the push brings the arm {100 * gap:.1f} cm from the door, the body or the wall"
    if holding:
        for q in sweep:  # (on the seat the container is on the door's face, DOOR_T in front of the body)
            gap = _container_clearance(fk, q, body)
            if gap < ARM_CLEAR_M:
                return f"the sweep takes the container {100 * gap:.1f} cm from the microwave's body or the wall"
        for q in [*down, *sweep, *seat]:  # pushed at the hinge's end the door doesn't turn: the force only grows
            pos, qt = fk.pose(q)
            gap = float(np.min(np.linalg.norm(pos[:2] + container_tool(qt)[:, :2] - df["H"], axis=1)))
            if gap < HOLD_HINGE_CLEAR_M:
                return f"the push takes the container {100 * gap:.1f} cm from the hinge"
        # the container pushes the door's flat face, not its handle (it could slip off it): it passes the handle on
        # the sweep and presses the shut door HOLD_HANDLE_CLEAR_M off it
        for q, clear in [*((q, ARM_CLEAR_M) for q in sweep), *((q, HOLD_HANDLE_CLEAR_M) for q in seat)]:
            pos, qt = fk.pose(q)
            handle = boxes(df, touch_deg(df, pos, np.vstack(push_body(qt))), body=False)[1:]
            gap = _container_clearance(fk, q, handle)
            if gap < clear:
                return f"the push takes the container {100 * gap:.1f} cm from the handle"
    back, _ = follow(fk, seat[-1], end, end + np.r_[df["n"], 0.0] * BACK_OFF_M, quat)
    why = _chair_streamed([*down, *sweep, *seat, *(back or [])])
    if why:
        return f"the streamed lines: {why}"
    return ""


def _chair_streamed(path):
    """Why the streamed lines' joints (down, sweep, seat, back-off, as follow() samples them) come into the chair's
    keep-out (dc.keep_out_message, CHAIR_SIM_MARGIN_M); "" when they don't, or no keep-out is on. Both hands: the
    stream runs the lines as planned and nothing checks them on the way, so the plan does and the search moves on.
    Offline (12-09, the 12-08 door moved; data/mw_close_level/feasible), 7 of 512 empty-hand plans that passed took
    half_arm_1 or half_arm_2 1.4-1.5 cm from the user's lap or torso at the end of the sweep and the seat."""
    if not sim.keep_out_enabled():
        return ""
    rb = sim.make_sim()[1]
    return next((m for q in path if (m := dc.keep_out_message(rb, q))), "")


def way_back(fk, df, q, over, above, pre, quat):
    """Holding: the way from joints q (off the shut door) back over to where the close started, the way it came, the
    container level all the way: straight to where the sweep started (pre: beside where the door stood open, on
    the shut door's outer side) and up (the way down) to above the door, and back through the way over (`over`,
    reach_above's joints) to the top of its lift, over where the close started: it ends there, level (the carry
    itself, its tilt taken out, can sit within a few deg of J2's limit). Every joint kept LIMIT_MARGIN_DEG inside
    its limits, the arm and the container clear of the shut door, its handle and the body. (knots, "") or (None,
    why)."""
    q = np.asarray(q, float)
    way = []
    for name, a, b in (("back to where the sweep started", fk.pose(q)[0], pre), ("up", pre, above)):
        line, why = follow(fk, way[-1] if way else q, a, b, quat)
        if line is None:
            return None, f"the way back, {name}: {why}"
        way.extend(line)
    top = next((k for k, j in enumerate(over) if fk.pose(j)[0][2] >= above[2] - 0.005), len(over) - 1)
    way.extend(over[top:][::-1])
    obstacles = boxes(df, 0.0)
    for k in way:
        gap = min(clearance(_capsule_points(fk, k), obstacles), _container_clearance(fk, k, obstacles))
        if gap < ARM_CLEAR_M:
            return None, f"the way back passes {100 * gap:.1f} cm from the door, its handle, the body or the wall"
    n = max(HOLD_APPROACH_KNOTS, len(way) // 6)
    knots = [way[round(k * (len(way) - 1) / n)] for k in range(1, n + 1)]
    why = _level_between(fk, [q, *knots])
    return (knots, "") if not why else (None, f"the way back: {why}")


def _container_clearance(fk, q, obstacles):
    """The held container's clearance (m) from the obstacle boxes with the arm at q (its surface points)."""
    pos, quat = fk.pose(q)
    return clearance(pos + container_tool(quat), obstacles) + ARM_RADIUS_M


def _level_between(fk, qs):
    """Why the joints' straight line between consecutive configurations `qs` would tip the container more than it is
    at qs[0] (or than HOLD_TILT_TOL_DEG, when it starts nearly level); "" when it doesn't: the container only ever
    comes level."""
    most = max(carry_tilt_deg(fk.pose(qs[0])[1]), HOLD_TILT_TOL_DEG)
    for k, (a, b) in enumerate(itertools.pairwise(qs)):
        for t in np.linspace(0.0, 1.0, 6):
            off = carry_tilt_deg(fk.pose(a + (np.asarray(b) - a) * t)[1])
            if off > most:
                return f"the move to knot {k + 1} tips the container {off:.1f} deg"
    return ""


def plan(fk, df, q0, push_z=None, holding=False, on_try=None):
    """The first candidate (in order of preference) that passes; Refused when none does (or after PLAN_BUDGET_S).
    `holding`: the hand keeps the tilt it has at q0 and turns only about the vertical (HOLD_HEADINGS_DEG in place
    of TILTS_DEG x TOWARD_DEG; a plan's `toward` is then its heading). `on_try(points, ok, why)`: each candidate the
    search checks, its tool path (try_points) and whether it passed (the UI's planning view; plan_apart)."""
    z0, z1 = df["z"]
    mid = (z0 + z1) / 2
    zs = (
        [push_z]
        if push_z is not None
        else [mid + dz for dz in PUSH_ZS_FROM_MID_M if z0 + 0.04 <= mid + dz <= z1 - 0.04]
        if holding
        else [z1 - dz for dz in PUSH_ZS_BELOW_TOP_M if z0 + 0.04 <= z1 - dz <= z1 - 0.04]
    )
    us = [df["u_h"] - du for du in (HOLD_U_FROM_HANDLE_M if holding else U_FROM_HANDLE_M) if df["u_h"] - du >= U_MIN_M]
    if not zs or not us:
        raise Refused(f"no plan passes every gate -- refusing, arm untouched (door too small: z {z0:.2f}-{z1:.2f})")
    whys, t0, ways = {}, time.monotonic(), {}
    if holding:
        quat0 = fk.pose(q0)[1]
        hands = {h: hand_level_quat(df, quat0, h) for h in HOLD_HEADINGS_DEG}
        if any(q is None for q in hands.values()):
            raise Refused(
                f"holding a container, but the fingers' line is {carry_tilt_deg(quat0):.0f} deg off vertical, not"
                " microwave_grab's level carry -- refusing, arm untouched."
            )
        poses = [(0.0, h) for h in HOLD_HEADINGS_DEG]  # (tilt 0: the container level)
    else:
        hands, poses = {}, list(itertools.product(TILTS_DEG, TOWARD_DEG))
    offs = HAND_PRE_M[:1] if holding else HAND_PRE_M  # (holding: the container's reach sets the way down)
    for (tilt, toward), u, off, z in itertools.product(poses, us, offs, zs):
        if time.monotonic() - t0 > PLAN_BUDGET_S:
            whys["out of planning time"] = 1
            break
        quat = hands.get(toward) if holding else hand_quat(df, tilt, toward)
        if not holding and z + camera_bottom(quat) < z1 + CAMERA_ABOVE_TOP_M:
            whys["the wrist camera would come under the door's top"] = (
                whys.get("the wrist camera would come under the door's top", 0) + 1
            )
            continue
        key = (tilt, toward, u, off)  # the point above the door is the same for every push height
        if key not in ways:
            body = np.vstack(push_body(quat)) if holding else None
            axis = container_axis(quat) if holding else None
            hand = None if holding else hand_tool(quat)
            ways[key] = reach_above(fk, q0, points(df, u, z, body, axis, hand, off)[0], quat, lift=holding)
        p, why = plan_one(fk, df, q0, z, u, tilt, toward, ways[key], quat if holding else None, off)
        if on_try is not None:  # this candidate's own body and hand (those above are only made with a new way)
            held = (
                (np.vstack(push_body(quat)), container_axis(quat), None) if holding else (None, None, hand_tool(quat))
            )
            on_try(try_points(fk, q0, ways[key][0], points(df, u, z, *held, off)), p is not None, why)
        if p is not None:
            return p
        why = re.sub(r"-?[\d.]+ (cm|mm|deg)|\d+% (along|of the way)", "..", why)
        whys[why] = whys.get(why, 0) + 1
    worst = "; ".join(f"{w} ({k}x)" for w, k in sorted(whys.items(), key=lambda kv: -kv[1])[:3])
    raise Refused(f"no plan passes every gate -- refusing, arm untouched. Most common: {worst}")


def try_points(fk, q0, approach, motion, samples=TRY_SAMPLES):
    """A candidate's tool path for the UI's planning view (arm_mount): the way above the door (its joints through fk,
    `samples` of them; none planned: from where the tool is), then down, the sweep and the seat (`motion`, points())."""
    if approach is not None and len(approach):
        q = np.asarray(approach, float)
        way = [fk.pose(q[i])[0] for i in np.unique(np.linspace(0, len(q) - 1, samples).round().astype(int))]
    else:
        way = [fk.pose(np.asarray(q0, float))[0]]
    return [np.asarray(v, float)[:3].tolist() for v in (*way, *motion)]


def view_door(df):
    """The open door as the UI's planning view takes a look (UiView.on_look's det), arm_mount, at the door's middle
    height: the handle where the open left it (the view's ring), the door's outward normal, and its hinge."""
    z = float(np.mean(df["z"]))
    handle = df["H"] + along(df, df["deg"]) * df["u_h"] + outward(df, df["deg"]) * df["face"]
    return {"handle": np.r_[handle, z], "normal": np.r_[outward(df, df["deg"]), 0.0], "hinge": np.r_[df["H"], z]}


def _no_model_after_fork():
    raise sim.SimModelError(
        "the plan search's process can't read the arm's model (ROS doesn't work after a fork): the sim must be built"
        " before the search forks (plan_apart)"
    )


def _worker_init():
    """A forked worker dies on SIGTERM, which is how the pool ends it: the node's own handler, inherited, only begins
    the node's stop. And it never reads the arm's model: the model provider is the node's ROS subscription, which
    doesn't work in a forked process (12-09 on the arm: the chair check built the sim there, the read timed out after
    10 s, closing the subscription hung, and the search gave no answer for its 40 s). A sim not built before the fork
    is an error at once instead."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if sim.has_model_provider():
        sim.set_model_provider(_no_model_after_fork)


def _ready_to_fork(q0):
    """What the search's chair checks need, built here, before the fork (the forked process inherits it): the sim,
    from the arm's model (read through ROS, which works only here), and the chair's boxes in it (the keep-out adds them
    on its first check). Nothing when no keep-out is on."""
    if sim.keep_out_enabled():
        sim.keep_out_message(sim.make_sim()[1], np.asarray(q0, float))


_TRIES = None  # plan_apart's queue of the forked search's candidates (on_try), inherited by its process


def _send_try(points, ok, why):
    _TRIES.put((points, ok, why))


def _plan_sending(fk, df, q0, push_z, holding):
    return plan(fk, df, q0, push_z, holding, on_try=_send_try)


def plan_apart(fk, df, q0, push_z=None, holding=False, on_try=None, checkpoint=None):
    """plan() in a forked process of its own (as the open's plan search): in the node the search shares the
    interpreter with the callbacks of the arm's state. On snorlax (12-08) it ran 0.55 s alone, 0.89 s beside the
    arm's state and 1.36 s beside a wrist camera too; forked, 0.66 s beside either. The sim its chair checks use is
    built first, here (_ready_to_fork). `on_try(points, ok, why)`: called here, on this thread, with each candidate
    the search checks, as it checks them (sent from its process through a queue). Returns and raises what plan()
    does; Refused too when the process gives no answer. `checkpoint()`: between polls (the action's ctx.checkpoint:
    Stop heard while it searches, the process ended with the pool; a pause doesn't count against the budget)."""
    global _TRIES
    _ready_to_fork(q0)
    ctx = multiprocessing.get_context("fork")
    _TRIES = ctx.SimpleQueue() if on_try is not None else None
    try:
        with ctx.Pool(1, _worker_init) as pool:
            job = pool.apply_async(_plan_sending if on_try else plan, (fk, df, q0, push_z, holding))
            deadline = time.monotonic() + PLAN_BUDGET_S + 10.0
            while not job.ready() and time.monotonic() < deadline:
                job.wait(TRY_POLL_S)
                _pass_tries(on_try)
                if checkpoint is not None:
                    t = time.monotonic()
                    checkpoint()
                    deadline += time.monotonic() - t
            if not job.ready():
                raise Refused("the plan search stopped answering (its process lost?) -- nothing moved.")
            _pass_tries(on_try)
            return job.get()
    finally:
        _TRIES = None


def _pass_tries(on_try):
    """The candidates the search has sent so far, to on_try; a view that fails never stops the close."""
    while _TRIES is not None and not _TRIES.empty():
        points, ok, why = _TRIES.get()
        try:
            on_try(points, ok, why)
        except Exception as e:  # noqa: BLE001 -- the planning view only listens
            say(f"close: the planning view failed on a candidate, the close is unaffected: {e!r}")


# -- the stream -------------------------------------------------------------------------------------------------------
class Line:
    """Tool along a straight line, one tick at a time (tick()), orientation held; no I/O (stream_lines or a test feeds
    it). It ramps up at HAND_ACCEL to its speed and back down to stop at its end. Ends (self.why, self.done) on:
    - force past `force_done` (default: none, the force isn't watched) for 3 ticks and `hold_s`: done when `seat`
      (the door against its frame) or `watch`ed (only that close to the goal: the sweep meeting the shut door early),
      else not;
    - the line's end: done, except on a seat (it never met the door);
    - no progress, a tracking error: not done.
    The force is measured from `f0`: the line's first sample, or (carry_f0) the one the line before it started with --
    the seat starts with the hand already on the door. `offset`: the goal is this far from where the line starts."""

    def __init__(
        self,
        fk,
        goal,
        quat,
        force_done=math.inf,
        v=None,
        seat=False,
        offset=None,
        carry_f0=False,
        always=False,
        hold_s=0.0,
        watch=None,
    ):
        self.fk, self.goal, self.quat = fk, None if goal is None else np.asarray(goal, float), R.from_quat(quat)
        self.force_done, self.seat = force_done, seat
        self.hold_s = hold_s  # done once the force has stayed past force_done this long, the command held meanwhile
        # (outward normal (3,), m): the force watched only within m out of the goal along it, and done when past
        # force_done there (the sweep: the door met its frame before the line's end)
        self.watch = None if watch is None else (np.asarray(watch[0], float), float(watch[1]))
        self.t_touch = None
        self.v_max = (V_SEAT if seat else V_LINE) if v is None else v
        self.offset, self.carry_f0 = offset, carry_f0
        self.always = always  # stream_lines runs it after the line before it however that ended (the back-off)
        self.s_cmd = self.v = 0.0
        self.f0, self.touch, self.why, self.done = None, 0, None, False
        self.prog, self.peak = None, 0.0
        self.trace = []

    def anchor(self, start):
        """The line from `start` (the tool, where it really is) to the goal."""
        self.start = np.asarray(start, float)
        if self.offset is not None:
            self.goal = self.start + np.asarray(self.offset, float)
        self.L = float(np.linalg.norm(self.goal - self.start))
        self.u = (self.goal - self.start) / self.L

    def tick(self, now, q, force):
        """One DT: joints q, the measured force (3,). Returns joint velocities (7,)."""
        pos, quat = self.fk.pose(q)
        f = np.asarray(force, float)
        self.f0 = f.copy() if self.f0 is None else self.f0
        fmag = float(np.linalg.norm(f - self.f0))
        self.peak = max(self.peak, fmag)
        s = float((pos - self.start) @ self.u)
        self.prog = self.prog or (now, s)
        watched = self.watch is None or float((pos - self.goal) @ self.watch[0]) <= self.watch[1]
        self.touch = self.touch + 1 if watched and fmag > self.force_done else 0
        self.t_touch = (self.t_touch or now) if self.touch else None
        if self.touch >= 3 and now - self.t_touch >= self.hold_s:
            met = "" if self.watch is None else "met the shut door early: "
            self.why, self.done = f"{met}contact {fmag:.1f} N", self.seat or self.watch is not None
        elif self.touch:
            pass  # pressed past the force: held there (hold_s) before it counts, the line's end and progress aside
        elif s >= self.L - 0.003:
            self.why, self.done = ("line end, no contact", False) if self.seat else ("line end", True)
        elif s > self.prog[1] + 0.005:
            self.prog = (now, s)
        elif now - self.prog[0] > NO_PROGRESS_S:
            self.why = f"no progress at {100 * s:.1f} cm"
        if self.why:
            return np.zeros(7)
        brake = math.sqrt(2.0 * HAND_ACCEL * max(0.0, self.L - self.s_cmd))  # stop at the end, not past it
        self.v = min(self.v_max, self.v + HAND_ACCEL * DT, max(brake, 0.005))
        held = bool(self.touch and self.hold_s > 0)  # pressed past the force: held there, not pushed on ...
        if held and fmag > SEAT_MAX_N:  # ... and eased back past SEAT_MAX_N
            self.s_cmd = max(s, self.s_cmd - self.v_max * DT)
        elif not held:
            self.s_cmd = min(self.s_cmd + self.v * DT, s + LEAD_M, self.L)
        target = self.start + self.u * self.s_cmd
        err = target - pos
        if np.linalg.norm(err) > EMAX + LEAD_M:
            self.why = f"tracking error {100 * np.linalg.norm(err):.1f} cm"
            return np.zeros(7)
        lin = np.clip((0.0 if held else self.v) * self.u + KP * err, -0.25, 0.25)
        ang = np.clip(KR * (self.quat * R.from_quat(quat).inv()).as_rotvec(), -0.3, 0.3)
        J = self.fk.jacobian(q)
        qd = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.r_[lin, ang])
        qd *= min(1.0, QD_MAX / max(float(np.max(np.abs(qd))), 1e-9))  # slower, not off the line
        self.trace.append((now, s, self.s_cmd, fmag, *pos, *target))
        return qd


STALE_WHY = "stale or invalid arm state"


def shut(sweep, seat, ran):
    """Whether the streamed lines shut the door: the seat at its force (done), or -- the sweep run to its end, the
    door within SEAT_FROM_M of its frame -- the seat having pushed on past that however else it ended (its line's
    end under the force, no progress against the shut door, a tracking error pressed on it). Not on a stale arm
    state: nothing known of where the hand went. 12-11 on the arm: seats like that were reported failed closes."""
    if seat.done:
        return True
    return sweep.done and seat in ran and seat.why not in (None, STALE_WHY)


def stream_lines(arm, lines, clock=time):
    """Run `lines` one after another on ONE joint_velocity_impedance stream, a tick every DT, each anchored where the
    tool is when it starts. Stops at the first line that ends not done: its last command is zeros, and leaving the
    stream holds the arm -- except that a line marked `always` (the back-off) right after it still runs first, then
    the stream ends: a seat that ran to its line's end or stopped making progress has the hand pressed on the door,
    and leaving the stream there hands it back to the driver's default contact limits (J6 4 N.m) still pressed in,
    which trips them. A stale or non-finite arm state stops it at once, nothing more run. Returns the lines run."""
    ran, stopped = [], False
    with arm.stream("joint_velocity_impedance", gains=GAINS, timeout_s=0.2) as stream:
        for _ in range(round(SETTLE_S / DT)):  # the impedance takes the arm's weight: then anchor
            stream.send(np.zeros(7))
            clock.sleep(DT)
        for line in lines:
            if stopped and not line.always:
                break
            ran.append(line)
            if line.carry_f0 and len(ran) > 1:
                line.f0 = ran[-2].f0
            first = True
            while not line.why:
                now = clock.monotonic()
                js, ee = arm.joint_states(), arm.ee_state()
                q, force = np.asarray(js.position, float), np.asarray(ee.force[:3], float)
                if max(float(js.age_s), float(ee.age_s)) > 0.2 or not (
                    np.isfinite(q).all() and np.isfinite(force).all()
                ):
                    line.why = STALE_WHY
                    break
                if first:
                    line.anchor(line.fk.pose(q)[0])
                    first = False
                stream.send(line.tick(now, q, force))
                clock.sleep(max(0.0, DT - (clock.monotonic() - now)))
            if not line.done or stopped:
                stream.send(np.zeros(7))
                if stopped or line.why == STALE_WHY:
                    break
                stopped = True
    return ran


# -- the action -------------------------------------------------------------------------------------------------------
PLAN_START_TOL_DEG = 1.0  # the arm is where the way above the door was planned from if every joint is this close


def _joint_off_deg(qa, qb):
    """Largest single-joint difference (deg), the short way round."""
    d = np.asarray(qa, float) - np.asarray(qb, float)
    return float(np.degrees(np.max(np.abs((d + np.pi) % (2 * np.pi) - np.pi))))


def reach(ai, fk, df, p, speed, start=None):
    """Above the door (plan `p`), the gripper closing on the way -- the narrowest hand, closed before the way down.
    ONE cuRobo joint move to the checked way's last joints, with the open door, its handle, the body and the wall in
    cuRobo's world so it plans round them, checked as a free move (dc.free_move_problem) and, on the arm's own model,
    for ARM_CLEAR_M from them at every sample, then run exactly as planned at the free moves' speed. 12-08 on the arm,
    through APPROACH_KNOTS points of the checked way instead -- three legs planned one by one at full speed, then
    joined: J3 and J7 turned ~70 deg each on the first, the hand going 17 cm at 0.17 m/s, then 34 cm at up to 0.47.
    Where cuRobo has no such move, or this arm interface can't ask for one, those points as before -- from `start`, the
    joints the way was planned from, if given: the arm goes there first (a checked cuRobo move, no door in its world,
    as close_view_step's). Returns whether the arm got there."""
    label = "close: above the door"
    if all(hasattr(ai, a) for a in ("set_obstacles", "plan_to_joints", "execute_joint_trajectory")):
        obstacles = boxes(df, df["deg"])
        named = [(name, *box) for name, box in zip(OBSTACLE_NAMES, obstacles, strict=True)]
        with dc.door_in_curobo(ai, named, label) as inside:
            pl, why = None, "" if inside else "the door is not in cuRobo's world"
            if not why:
                here = np.asarray(ai.joint_states().position, float)
                pl, why = dc.free_move_problem(ai, here, p["knots"][-1], keep_shape=False)
            if not why:
                gap = min(clearance(_capsule_points(fk, q), obstacles) for q in np.asarray(pl.q, float))
                if gap < ARM_CLEAR_M:
                    why = f"cuRobo's path passes {100 * gap:.1f} cm from the door, its handle, the body or the wall"
            if not why:
                closed = dc.gripper_on_the_move(ai, 1.0, label)
                try:
                    ok = dc.run_checked_plan(ai, pl, label, dc.rammp_arm.GO_TO_SPEED_SCALE * speed)
                except BaseException:
                    with contextlib.suppress(BaseException):  # never left running; the move's error is the one raised
                        closed()
                    raise
                closed()
                return ok
        say(f"  {label}: not as one move ({why}) -- through {APPROACH_KNOTS} points of the checked way")
    if start is not None and _joint_off_deg(ai.joint_states().position, start) > PLAN_START_TOL_DEG:
        to = "close: to where the checked way starts"
        if not dc.checked_curobo_move(ai, start, to, keep_shape=False, from_under_floor=True):
            return False
    over = [JointTarget(q, blend_radius=APPROACH_BLEND_M, speed_scale=speed) for q in p["knots"][:-1]]
    over.append(JointTarget(p["knots"][-1], speed_scale=speed))
    # the gripper closes as the arm starts to move: the move returns once the arm is there and the fingers have stopped
    return ai.go_to_joint_configs(over, label, gripper=GripperTarget(1.0, speed=dc.GRIPPER_ON_THE_MOVE_SPEED))


def _cart_lengths(fk, path):
    """The tool's straight-line distance (m) between consecutive joints of `path` (rammp_arm.joint_trajectory's)."""
    return [float(np.linalg.norm(fk.pose(b)[0] - fk.pose(a)[0])) for a, b in itertools.pairwise(path)]


def _chair_keep_out(fk, q0, knots):
    """Why the level move from q0 through `knots`, timed as run_level times it, would come into the chair's keep-out
    (dc.trajectory_keep_out, what run_level checks before it moves); "" when it doesn't, or no keep-out is on. In the
    plan, so the search tries the next heading: 12-09 offline, half the holding plans at the first headings (-15,
    0) took half_arm_2 within 1.3-1.5 cm of the armrest on the lift, under the 1.5 cm margin: run_level refused
    them."""
    path = [np.asarray(q0, float), *(np.asarray(k, float) for k in knots)]
    return dc.trajectory_keep_out(path[0], path[1:], _cart_lengths(fk, path)) or ""


def run_level(ai, fk, q0, knots, label, speed):
    """Holding: from joints `q0` through joint `knots` EXACTLY, the joints' straight line between each two (the way
    _level_between checked: the container never tips further), as one timed trajectory (rammp_arm.joint_trajectory,
    the tool at the Cartesian speed, execute_joint_trajectory), checked for the chair's keep-out first. Not through
    cuRobo: it plans its own way between knots (12-08 on the arm, J3 and J7 turned ~70 deg on one leg of the reach),
    which could tip the container. The gripper is left as it is. Returns whether the arm got there."""
    if _joint_off_deg(ai.joint_states().position, q0) > PLAN_START_TOL_DEG:
        say(f"  {label}: the arm is not where this way was planned from -- not moving.")
        return False
    path = [np.asarray(q0, float), *(np.asarray(k, float) for k in knots)]
    lengths = _cart_lengths(fk, path)
    ko = dc.trajectory_keep_out(path[0], path[1:], lengths, speed)
    if ko is not None:
        say(f"  {label}: {ko} -- not moving.")
        return False
    samples = dc.rammp_arm.joint_trajectory(path[0], path[1:], lengths, speed)
    if samples is None:  # already there
        return True
    points = [(float(t), q, qd) for t, q, qd in zip(*samples, strict=True)]
    say(f"  {label}: {len(knots)} knots, the container kept level, {points[-1][0]:.1f} s")
    res = ai.execute_joint_trajectory(list(dc.rammp_arm.JOINTS), points, path_tolerance=dc.rammp_arm.PATH_TOL_RAD)
    if res.error_code != 0:
        say(f"  {label}: ended {res.error_string or res.error_code}")
    return res.error_code == 0


def door_found_m(fk, df, q_backed, near):
    """How far out (along the door's outward normal, toward the arm) the shut door is from where `df` has it, as the
    seat found it: the sweep ended SEAT_FROM_M out from df's shut face (`near`), the seat went on until the hand met
    the door, and the back-off then went BACK_OFF_M straight out (back_dir) to `q_backed`. 0 if it comes out more
    than DOOR_FOUND_MAX_M (not a measurement of the door then)."""
    found = float(np.dot(fk.pose(q_backed)[0] - np.asarray(near, float), np.r_[df["n"], 0.0])) - BACK_OFF_M
    found += SEAT_FROM_M
    return found if abs(found) <= DOOR_FOUND_MAX_M else 0.0


# the wrist camera's look before the empty close plans (scene_door.front_face) is taken from the driver's home, where
# the arm stood when it saw the microwave's front square on (12-10 and 12-11, every close from home)
PEER_JOINTS_DEG = (27.0, -114.9, 178.8, -125.2, 3.5, -67.6, 73.3)
PEER_NEAR_DEG = 5.0  # already this close to it (every joint): not moved


def to_peer(ai, df):
    """The empty hand, before the wrist camera's look: to the driver's HOME_PRESET (PEER_JOINTS_DEG) with the open
    door, its handle, the body and the wall in cuRobo's world, unless the arm is already within PEER_NEAR_DEG of it.
    Returns whether the arm is there; False (nothing moved) when cuRobo found no way. A goal the driver rejected or
    aborted raises ArmGoalFailed."""
    from .open_door import HOME_PRESET  # (pybullet behind it: imported here)

    q = np.degrees(np.asarray(ai.joint_states().position, float)[:7])
    off = (q - np.asarray(PEER_JOINTS_DEG) + 180.0) % 360.0 - 180.0
    if float(np.max(np.abs(off))) <= PEER_NEAR_DEG:
        return True
    label = f"close: to '{HOME_PRESET}' to look at the microwave"
    named = [(name, c, h, y) for name, (c, h, y) in zip(OBSTACLE_NAMES, boxes(df, df["deg"]), strict=True)]
    with dc.door_in_curobo(ai, named, label) as inside:
        there = bool(inside and ai.go_to_preset(HOME_PRESET))
    if not there and inside:
        goal_failed(ai, label)
    if not there:
        why = getattr(ai, "last_error", "") if inside else "the door is not in cuRobo's world"
        say(f"{label}: did not get there ({why}) -- the wrist camera looks from where the arm is")
    return there


class ArmGoalFailed(Exception):
    """An arm goal the driver rejected or aborted (an e-stop, control lost, a halt...): the action ends failed,
    nothing asked again (REVIEW_RULES C5). A plan cuRobo couldn't find is not one: nothing was sent."""


def goal_failed(ai, what):
    """After an arm call that returned False: ArmGoalFailed(`what`: why) unless `ai`'s last failure is a plan cuRobo
    couldn't find (PLANNING_FAILED: nothing moved, the arm is as it was)."""
    why = (getattr(ai, "last_error", "") or "").strip()
    if "PLANNING_FAILED" not in why:
        raise ArmGoalFailed(f"{what}: {why or 'the arm goal failed'}")


def return_home(ai, df, found_m=0.0):
    """After the back-off: to the driver's HOME_PRESET (go_to_preset), the shut door, its handle, the body and the
    wall in cuRobo's world (the driver runs the plan unseen; without them the arm stays). Returns whether it got
    there: False when cuRobo found no way (the door is shut, the arm holds). A goal the driver rejected or aborted
    raises ArmGoalFailed (goal_failed): not asked again.

    The back-off ends BACK_OFF_M out from where the seat met the real door, not the model: with the model a few cm in
    front of the real door, the arm's start is in the padded model (cuRobo, 22 twin back-offs: from 3 cm, the empty
    hand) and cuRobo refuses to plan (PLANNING_FAILED, INVALID_START_STATE: nothing sent). Then the model goes
    `found_m` out along the door's normal, where the seat found the door (door_found_m), and it is planned again;
    only deeper (found_m < 0), never toward the arm. Not at first: the seat presses ~2 cm into the door (twin), so
    the found door reads a little deep."""
    from .open_door import HOME_PRESET  # (pybullet behind it: imported here)

    label = f"close: to '{HOME_PRESET}'"

    def go(out_m):
        out = np.r_[df["n"], 0.0] * out_m
        named = [(name, c + out, h, y) for name, (c, h, y) in zip(OBSTACLE_NAMES, boxes(df, 0.0), strict=True)]
        with dc.door_in_curobo(ai, named, label) as inside:
            return bool(inside and ai.go_to_preset(HOME_PRESET)), inside

    home, inside = go(0.0)
    if not home and inside and found_m < 0 and "INVALID_START_STATE" in (getattr(ai, "last_error", "") or ""):
        say(f"{label}: the arm starts in the modelled door -- planned again with the door where the seat found it, "
            f"{-100 * found_m:.1f} cm deeper")  # fmt: skip
        home, inside = go(float(found_m))
    if not home and inside:
        goal_failed(ai, f"{label} (the door is shut)")
    if not home:
        why = getattr(ai, "last_error", "") if inside else "the door is not in cuRobo's world"
        say(f"{label}: did not get there ({why}) -- the door is shut, the arm holds")
    return home


def run(
    ai,
    fk,
    execute,
    speed=1.0,
    log_args=None,
    mock=False,
    pushing=contextlib.nullcontext,
    plan_from=None,
    view=None,
    door=None,
    checkpoint=None,
    **settings,
):
    """The close as the node runs it (CLOSE_DEFAULTS' settings), logged to RUNS_DIR/<time>_close (RunLog). `speed`
    scales the free moves (cuRobo's). `plan_from`: the joints the way above the door is planned from (default: where
    the arm is); the reach goes there from where the arm is (reach). `pushing()`: a context entered for the streamed
    lines, the close's contact with the door. Returns True when the door was pushed shut (or the dry run planned),
    False when a motion stopped short (the arm holds). Raises Refused when it can't plan (nothing moved). `holding` (a
    setting; None: an empty hand, holding_now()): the hand holds a container and the close keeps it level
    (module docstring); it is planned from where the arm is, whatever `plan_from` says. `view`: the UI's planning view
    (close_view; None: none), shown the door and every candidate the search checks, until the arm moves. `door`: where
    the door is (door_frame's fields, arm_mount; scene_door.door_from_box); None: refused.
    """
    global RETURNED_HOME
    RETURNED_HOME = None
    s = {**CLOSE_DEFAULTS, **settings}
    log = dc.RunLog("close", log_args or {"execute": execute, **s}, ai)
    recording.set_console(log.dir / "console.log" if dc.DEBUG_FILES else None)  # (as open_door.run)
    bag = recording.start_bag(log.dir)  # record_bag: the cameras, the arm's state and the logs, as the open's
    ok, error = False, None
    try:
        log.frame("close_start")
        if not s["push_force_n"] > 0.0:
            raise Refused(f"need push_force_n > 0, not {s['push_force_n']}")
        if door is None:
            raise Refused("no door to close (the microwave isn't in the world state) -- refusing.")
        if door.get("door_open_deg") is None and s["door_deg"] is None:
            raise Refused("the door has no door_open_deg -- refusing.")
        try:
            df = door_frame(door, s["door_deg"])
        except (KeyError, TypeError, ValueError) as e:
            raise Refused(f"the door is incomplete ({e!r}) -- refusing.") from e
        if df["deg"] < 30.0:
            raise Refused(f"the door is open only {df['deg']:.0f} deg -- nothing to push from.")
        holding = s["holding"]
        if holding is None:
            holding, why = holding_now(None, None, ai.get_state())
            say(f"close: {'holding a container' if holding else 'an empty hand'} ({why})")
        holding = bool(holding)
        if holding:  # planned from where the arm is: the way from the view pose would turn the container on its side
            plan_from = None
        start = np.asarray(ai.joint_states().position if plan_from is None else plan_from, float)
        say(f"close: planning the push (door open {df['deg']:.0f} deg)")
        tried = None
        if view is not None:
            view.on_look(None, "world state", 1, view_door(df), None)

            def tried(points, ok, why):
                view.leg(points, ok)
                if not ok:
                    view.say(f"close: option declined: {why}")  # the view's alone: the log has the search's summary

        p = plan_apart(fk, df, start, s["push_z"], holding, on_try=tried, checkpoint=checkpoint)
        hand = (
            f"the hand level as it holds the container, heading {p['toward']:.0f} deg"
            if holding
            else f"hand tilted {p['tilt']:.0f} deg (toward {p['toward']:.0f})"
        )
        say(
            f"close: door open {df['deg']:.0f} deg, hinge {np.round(df['H'], 3)},"
            f" handle {100 * df['u_h']:.0f} cm out;"
            f" push {100 * p['u']:.0f} cm from the hinge at z {p['z']:.3f}, {hand};"
            f" above {np.round(p['above'], 3)} -> down to"
            f" {np.round(p['pre'], 3)} -> sweep to {np.round(p['near'], 3)} -> seat to {np.round(p['end'], 3)}"
        )
        log.event("plan", **p)
        if not execute:
            say("\nDRY RUN (close) -- planned, nothing commanded.")
            ok = True
            return ok
        say("close: reaching above the door")
        if holding:
            reached = run_level(ai, fk, start, p["knots"], "close: above the door", speed)
        else:
            reached = reach(ai, fk, df, p, speed, None if plan_from is None else start)
        if not reached:
            say("close: did not reach the point above the door -- stopping.")
            return False
        log.event("gripper", cmd=None if holding else 1.0, force=None, measured=float(ai.get_state()["gripper_pos"]))
        if mock:  # the mock driver doesn't move under a stream: the lines are planned, not run
            ok = True
            return ok
        q = p["quat"]
        legs = {
            "down": Line(fk, p["pre"], q),
            "sweep": Line(
                fk,
                p["near"],
                q,
                s["push_force_n"],
                v=HOLD_V_SWEEP if holding else V_SWEEP,
                watch=None if holding else (np.asarray(p["back_dir"], float), SWEEP_WATCH_M),
            ),
            # streamed SEAT_EXTRA_M past its planned end: the real door deeper than the model still meets the hand
            # with LEAD_M to push on (the arm there is where a right model's plan, checked, would have it)
            "seat": Line(
                fk,
                np.asarray(p["end"], float) - np.asarray(p["back_dir"], float) * SEAT_EXTRA_M,
                q,
                s["push_force_n"],
                v=HOLD_V_SEAT if holding else None,
                seat=True,
                carry_f0=True,
                hold_s=SEAT_HOLD_S,
            ),
            # off the door: its peak force logged from the seat's (the hand still pressed on it)
            # ... and off the door whatever the seat ended with (stream_lines: `always`), inside pushing()'s limits
            "back-off": Line(fk, None, q, offset=p["back_dir"] * BACK_OFF_M, carry_f0=True, always=True),
        }
        with pushing():
            ran = stream_lines(ai, list(legs.values()))
        for name, line in zip(legs, ran, strict=False):
            say(f"close: {name} ended: {line.why} (peak force {line.peak:.1f} N)")
            log.event(name, why=line.why, peak_n=line.peak, trace=[[float(v) for v in t] for t in line.trace[::10]])
        last, seat = ran[-1], legs["seat"]
        if not shut(legs["sweep"], seat, ran):
            name, first = next((n, ln) for n, ln in zip(legs, ran, strict=False) if not ln.done)
            off = ""
            if legs["back-off"] in ran and name != "back-off":
                b = legs["back-off"]
                off = " -- backed off the door" if b.done else f" -- the back-off stopped too ({b.why})"
            say(f"close: the {name} stopped ({first.why}){off}; the arm holds where it is.")
            return False
        if not seat.done:
            say(f"close: the seat ended under {s['push_force_n']:g} N ({seat.why}) after a full sweep -- the door is "
                "shut")  # fmt: skip
        if not last.done:
            name = list(legs)[len(ran) - 1]
            # the door is shut: the close did its job; only the way back didn't happen
            say(f"close: the {name} stopped ({last.why}) -- the door is shut; the arm holds where it is.")
            RETURNED_HOME = False
            ok = True
            return ok
        if holding:  # back over where it started, level: the home preset would turn the container on its side
            here = np.asarray(ai.joint_states().position, float)
            back, why = way_back(fk, df, here, p["over"], p["above"], p["pre"], p["quat"])
            if back is None:
                say(f"close: {why} -- the door is shut; the arm holds where it is.")
                RETURNED_HOME = False
            elif not run_level(ai, fk, here, back, "close: back over the carry", speed):
                say("close: did not get back over where it started (holding the container level) -- the door is shut.")
                RETURNED_HOME = False
            else:
                RETURNED_HOME = True
            ok = True
            return ok
        # a door shut is a close done, home or not (12-11 on the arm: a missed way home was reported as a failed close)
        here = np.asarray(ai.joint_states().position, float)
        found = door_found_m(fk, df, here, p["near"])
        log.event("door_found", out_m=found)
        RETURNED_HOME = return_home(ai, df, found)
        ok = True
        return ok
    except BaseException as e:
        error = e
        log.event("stopped", error=repr(e))
        raise
    finally:
        if door is not None and door.get("closed_handle") and door.get("closed_normal"):
            # where the chair stood: the door as the world state's microwave put it
            placement.record(
                log, "close", door["closed_handle"], door["closed_normal"], door.get("source", ""), ok,
                error, door_open_deg=door.get("door_open_deg"),
            )  # fmt: skip
        log.event("close", ok=ok, returned_home=RETURNED_HOME)
        log.frame("close_end")
        log.close(ok)
        recording.stop_bag(bag)
        recording.set_console(None)
