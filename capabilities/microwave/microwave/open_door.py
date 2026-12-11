"""Open the microwave: go to the view pose, detect the handle, grasp it, swing the door open, let go and push it
further open -- one run.

On the robot, the microwave node's `open` action (started with sheppy; the arm moves only with the node's
allow_execute on AND the goal's execute), its params as JSON:

    make action CAP=microwave ACTION=open PARAMS='{"execute": false}'                     # dry run
    make action CAP=microwave ACTION=open PARAMS='{"execute": true, "view_only": true}'   # to the view pose, stop
    make action CAP=microwave ACTION=open PARAMS='{"execute": true, "speed": 0.5}'        # the open, half speed
    make action CAP=microwave ACTION=open PARAMS='{"execute": true, "push_open": false}'  # stop after the swing

On the bench (rammp_arm.RammpArm, no node):

    python3 -m microwave.open_door             # dry run
    python3 -m microwave.open_door --execute   # grasp, 50-deg swing, push-open
    python3 -m microwave.open_door --no-push-open --execute   # stop after the swing
    python3 -m microwave.open_door --release --execute       # after that: let go, back off, park

0. View pose (plan_view, _view_step): the scene camera's door face (or boxer's box) gives a pose in front of it,
   off to the side away from the user (VIEW_SIDES); its joints are asked of cuRobo (plan_to_joints) and refused if
   it can't plan them or would end elsewhere. The move there may start under the floor (FREE_MOVE_MIN_Z) and leave
   it: home with a container held level is 1 mm under it on the chair. The door it saw is kept (SCENE_DOOR) only
   from a look the arm didn't block, and reused while the arm is at the view pose. `view_only` stops there.
1. Detect (`perception.HandleDetector`): the door from the scene camera, depth -> door plane, the door edge
   farthest from the handle = hinge. The handle is SAM 3's mask of it, on SAM 3's mask of the microwave, which
   the door's points are cropped to (handle_source "sam3"); or, from depth alone ("depth", and any look SAM 3
   gives no mask for), the vertical cluster sticking out of the door plane. Looks until two agree within 3 cm
   (handle and hinge).
2. Plan everything before any motion (door_common.open_door.plan_open): over tilts and arm configurations, a
   line-up point 25 cm out (or less), straight in along the door normal, and the largest swing (75 down to 45 deg)
   whose whole arc passes the sim gates (IK, reach, joint jump, J4/J6 guards, the chair and user boxes with
   CHAIR_SIM_MARGIN_M to spare: cuRobo's arm is fatter). cuRobo can't be asked for a line or an arc, so it is
   given their checked joints as targets; each candidate, best first, is asked of it before any motion, and one it
   can't plan (or plans with a detour) is passed over for the next. Refused only when none passes, with where the
   microwave would work.
3. Execute, all cuRobo: to the line-up point and straight in (one blended motion), close, one blended swing. The
   hand stays on the handle at the end.

4. Push-open (default; `--no-push-open` to stop after the swing), from the door the swing left: open the gripper;
   cuRobo back PUSH_BACK_M off the handle, level, along the door's outward normal, the hand held (the fingers
   slide off the bar); cuRobo straight up from there (the fingertips PUSH_CLEAR_TRY_M over the door top, the most
   that plans), turning the hand to point down (PUSH_TILT_TRY_DEG off vertical, the least that plans; of the two
   such hands the one nearest the grip, no wrist flip), the gripper closing meanwhile (a narrower hand round the
   door); over to above the inside of the door, the hand held (HOLD_FIXED); down until the tool is at the door top,
   PUSH_BEHIND_DOOR_M behind its inner face at the handle; push toward the hinge until PUSH_HINGE_SHORT_M short of
   level with it, opening the door past 90 deg (saved as _pushed_open_deg); then back off the door and straight
   home (back the way it came first, _back_legs, only where cuRobo has no way home from behind the door). From
   up-and-back to inside the door is ONE blended motion, and the way back to home another
   (PUSH_BLENDED, self.arm.blend through the checked plans), both in position control; the move off the handle and
   the push run under GRASPED_GAINS. cuRobo is trusted with its moves (11-02) -- not
   sim-gated, and its world has no door: it is asked for each (plan_to_pose, nothing moves) from the planned swing's
   end before the grasp, and again from the real one before letting go.
5. Home (return_home), after the push-open: the driver's `home` preset (go_to_preset), the open door and the
   microwave's body in cuRobo's world for that move. The way back from the door already ends there when the robot's
   arm_presets.yaml gave its joints (HOME_JOINTS); else it goes from over the door. Not reached, the open is still
   done: the result says so (returned_home) and the arm holds.

`--release` (separate run, after the swing; instead of the push-open): open the gripper, then ONE blended cuRobo
motion: back straight off the handle, toward the base to clear the door's free edge, on to `PARK_JOINTS`
(constants) -- every leg asked of cuRobo before the gripper opens.

Under the engine: the node's `open` action (node.py -> `run`). With debug_files on, every run is recorded in
RUNS_DIR/<time>_open: the arm's joints (RunLog, arm.npz), the node's log, errors too (console.log); with record_bag
on, a size-capped rosbag there too (bag.RunBag: an occasional camera frame, colour and depth, and TF). On the bench:
the commands above (rammp_arm.RammpArm). Refusals raise door_common.common.Refused: the arm holds where it is.

The shared open (detect, plan, grasp, swing) is door_common.open_door; here is what is the microwave's: the view pose,
the scene camera or boxer finding the microwave, the push-open that follows the swing.
"""

import argparse
import collections
import json
import re
import sys
import threading
import time
from functools import partial
from types import SimpleNamespace

import numpy as np
import rammp_arm
from capability_engine import sim
from capability_engine.arm import IMPEDANCE as IMPEDANCE_MODE
from capability_engine.arm_messages import HOLD_FIXED, HOLD_NONE, Plan, PoseTarget
from door_common import common as dc
from door_common import open_door as shared
from door_common.common import (
    FINGERTIP_PAST_TOOL,
    DoorFrame,
    Refused,
    RunLog,
    captured,
    check_curobo_goal,
    quiet,
    release_and_back_off,
    save_door_geometry,
    say,
    short_delta,
)
from door_common.open_door import BACK_OFF_M, SWING_MAX_TRY_DEG, SWING_MIN_DEG
from scipy.spatial.transform import Rotation as R

from . import constants, placement, recording
from .constants import (
    BODY_DEPTH,
    GAINS_RIGID,
    GRASP_X_ADJUST,
    GRIP_EXT,
    HINGE_BEHIND_FACE,
    HINGE_PAST_EDGE,
    PUSH_OPEN_SPEED_SCALE,
    SWING_SPEED_SCALE,
    VERTICAL_CORR,
)

# --- view pose: before detecting, the wrist camera goes square in front of the microwave (placed from boxer's box, or
# without boxer from a first detection) ---
VIEW_DISTS = (0.40, 0.35, 0.45, 0.30)  # camera this far out from the box's front face (horizontally) ...
# 11-10: 0.35 first again, now the camera looks square at the face: closer, the door (handle to hinge) didn't fit
# 11-09: was 0.35 first -- with the arm 8 in further forward on the chair that put the hand over the user's lap, and
# every view pose IK'd into the person keep-out. The wrist OAK sees down to ~24 cm, so 0.25 is the closest
# 10-30: was 0.50 first -- at 50 cm a 1-2 cm handle bar is ~1 pixel of the OAK's 320x200 near-range depth and comes and
# goes between frames ("nothing protruding" / "no vertical bar" retries, and its height wandered)
VIEW_HEIGHTS = (0.15, 0.20, 0.10, 0.25, 0.05)  # ... and this far above the box's middle, looking down at the face's
# centre; the first (height, distance) that passes. Level at mid-height folded the elbow past its limit (10-30: J4
# ~210 deg, door 72 cm out); the hand-placed view that worked (10-28) had the camera ~20 cm above the door, looking down
VIEW_SIDES = (0.08, 0.04, 0.12, 0.0)  # ... and this far sideways along the face, toward the arm's left (+y): away
# from the user, who sits to the arm's right (-y), and toward the hinge. The camera looks straight at the face (square
# to it, tilted down), not back at the face's centre. Tried before the heights and distances. 11-10: 10 cm aside,
# looking back at the centre, saw the door at a slant with its hinge edge out of the image; the scene camera's face
# centre sits on the handle side (its door is short of the dark window). 15 cm first then put the handle at the
# image's edge (seen 11 cm of its 14, one look missed it): 8 cm first, the camera further out
# The view pose as fixed joints (deg), or None to place it from the scene camera's door (VIEW_DISTS/HEIGHTS/SIDES).
# 11-10: hand-placed -- the camera 0.61 m up, square to the door, 27 deg down, J4 44 deg from its limit; the placed
# ones folded J4 to within 7-11 deg, and the scene camera reads the door 13 cm short. For the microwave where it
# stood then (door face ~0.69 m out, handle ~26 cm to the user's side)
# 12-08: pitched 12 deg further down about the camera (it stays where it was; IK'd from the 11-11 teleoped view,
# (21.4, -43.8, -92.2, -110.6, -58.8, -93.8, -165.7), no joint more than 9 deg from it): from there the microwave
# filled only the image's lower half, the handle 15 px from its bottom edge; now the door is at its middle
VIEW_JOINTS_DEG = (23.2, -40.6, -92.0, -104.3, -50.1, -97.4, -169.1)
# 12-03: the fixed view moved with the door. The chair moved and the microwave stood 4 cm further out and 7 cm toward
# the user: from VIEW_JOINTS_DEG the hinge edge read 2.6-3.8 cm off (0.4-0.6 cm where the view was placed). With this
# on, VIEW_JOINTS_DEG's hand pose is shifted by how far the scene camera's door face is from VIEW_REF_FACE (where it
# was when that view saw the door well: 12-03 runs 22:02 and 23:12), the hand turned as there, and its joints IK'd
# from VIEW_JOINTS_DEG, so the arm keeps that shape. Position only: the scene camera's door normal is too noisy to
# turn the view by (23:13 read it 56 deg off). Falls back to VIEW_JOINTS_DEG if the moved view doesn't pass.
VIEW_FOLLOW_DOOR = True
VIEW_REF_FACE = np.array([0.723, -0.067, 0.300])  # the scene camera's door face (arm_mount) VIEW_JOINTS_DEG saw well
VIEW_FOLLOW_MAX_SHIFT_M = 0.20  # a larger shift is more likely a bad scene detection than a moved microwave
VIEW_FOLLOW_MAX_JOINT_DEG = 45.0  # every joint within this of VIEW_JOINTS_DEG: the same shape, not another branch
VIEW_SEED_DEG = (0.0, 15.0, 180.0, -130.0, 0.0, 55.0, 90.0)  # IK seed: Kinova's Home, the elbow the usual way
# (a start with J1 ~180 / J4 > 0 used to carry its flipped elbow into every plan, 10-29)
# ... and these when IK from it misses, lands past a guard or in the keep-out: PyBullet's IK ignores joint limits and
# one seed can settle on an impossible elbow (11-09: J4 225.8 deg for a microwave 47 cm out). The elbow the same
# way, more and less folded, and the arm swung toward either side
VIEW_GOAL_MATCH_DEG = 5.0  # cuRobo's plan to the view pose must end within this of the joints asked (every joint)
VIEW_MORE_SEEDS_DEG = (
    (0.0, 40.0, 180.0, -100.0, 0.0, 70.0, 90.0),
    (0.0, -10.0, 180.0, -145.0, 0.0, 40.0, 90.0),
    (-25.0, 15.0, 180.0, -130.0, 0.0, 55.0, 90.0),
    (25.0, 15.0, 180.0, -130.0, 0.0, 55.0, 90.0),
)
BOX_WAIT_S = 10.0  # wait this long for boxer's first microwave box
VIEW_AT_TOL_M = 0.05  # the hand this close to the view pose counts as there: a dry run goes on to detect and plan
VIEW_AT_JOINTS_DEG = 20.0  # ... with every joint this close to the view pose's too. 11-10: the hand was there on an
# arm folded the other way (J1 -105, toward the user), and every plan seeded from it put the forearm in the lap

# --- push-open (after the swing): let go, up and back, over to the inside of the door, down, push it further open ---
VIEW_MOVE_FASTER = 1.25  # the move to the view pose runs this much faster than the other free moves (12-09, the user:
#   a little faster; 0.75 x cuRobo's speed at CUROBO_SPEED 0.6 -- too fast for every move on 12-03, asked for this one)
PUSH_OPEN_SWING_DEG = 50  # the swing before the push-open
PUSH_CLEAR_TRY_M = (
    0.065,
    0.05,
)  # after letting go, cuRobo lifts the hand to cross the door with its fingertips
#   (pointing down) this far over the door top, the first that plans (12-03: was 5 / 3.75 / 2.5 cm, half of 11-02's
#   10 cm; the hand hit the door's top edge dropping in behind it; then 8 / 6.5 / 5; 12-09, the user: a little lower
#   than 8); the door top is a depth-fit estimate ...
PUSH_BACK_M = 0.08  # first, before going up, straight back this far from the handle, level, along the open door's
#   outward normal (toward where the swing came from), the hand held: the open fingers come off the handle bar
PUSH_BEHIND_DOOR_M = 0.08  # then the tool goes down this far behind the door's inner face, at the handle (12-03: was
#   0.05, the hand hit the door's top edge)
PUSH_TOOL_ABOVE_TOP_M = 0.0  # ... to this height above the door top, pointing down: the fingertips reach
#   FINGERTIP_PAST_TOOL (6 cm) below the top edge
# then push straight left (toward the hinge: further open), the hand's x and height kept, until it is level with the
# detected hinge (the door file's hinge): the door then stands square to the arm, ~90 deg (11-02: 6 and 12 cm along
# the door's normal didn't open it enough) -- stopping PUSH_HINGE_SHORT_M short of it
PUSH_OPEN_DOOR_DEG = 90.0  # the door's opening a push stopping PUSH_DOOR_90_SHORT_M short leaves, for the close:
#   taken, not measured (11-02: estimating it from the hand, which slides along the door as it pushes, said 106.7 deg
#   for ~90 by eye); a longer push adds what it turns the door past that (_pushed_open_deg)
PUSH_DOOR_90_SHORT_M = 0.03
PUSH_HINGE_SHORT_M = 0.0  # the tool stops this short of the hinge's y (12-08, the user: 3 cm short didn't push the
#   door far enough; 11-02: level with it opened the door further than 90 deg)
PUSH_BLEND_M = 0.02  # the stitched cuRobo motion passes its corners (up and back, above the door) this close, not
#   stopping; small, so it doesn't cut the corner over the door top
PUSH_TILT_TRY_DEG = (0, 30, 45, 60)  # the hand points down tilted this far from vertical, leaning away from the arm
#   base, the least that plans: straight down over the inside of the door the wrist runs out (11-02: J6 -104..-114,
#   at its guard, and IK 1-2 cm off on the way there)
PRE_PARK_X = 0.216

SCENE_CAMERA = None  # without boxer, the camera whose view of the door places the view pose (set_scene_camera)
SCENE_WAIT_S = 10.0  # wait this long for the scene camera's first frame
# The door as the scene camera saw it for the last view pose: {t, face, n, box, p_view}. At the view pose the arm stands
# between the scene camera and the door (11-10: the door then read 32 cm wide, not 47, and the hinge came out 10 cm
# short), so a run that starts there reuses this instead of looking again
SCENE_DOOR = None
SCENE_DOOR_CLEAR_M = 0.15  # ... kept only from a look with the hand this far from the view pose: out of the way
SCENE_DOOR_REUSE_S = 900.0  # ... if it is this recent (s) and the hand is still at that view pose (VIEW_AT_TOL_M)


def set_scene_camera(cam):
    """The scene camera (a perception.WristCamera on the scene camera's topics) for this action, or None."""
    global SCENE_CAMERA
    SCENE_CAMERA = cam


def _make_detector():
    from .perception import HandleDetector  # here, not at import: open3d, which the planning tests don't have

    return HandleDetector()


# mock (mock: true) only: a stand-in for the scene camera's door-face read (_box_face / _detected_face) at exactly
# the point plan_view calls one of them; VIEW_JOINTS_DEG being set here, the view pose itself is a fixed joint
# config checked against the real URDF either way -- these two only feed the wrist detection's crop box and the log
# line, so a rough value is fine.
MOCK_DOOR_FACE = np.array([0.55, 0.05, 0.25])  # matches door_common.open_door.MOCK_HANDLE's door, for one consistent
# mock geometry across the view and the grasp
MOCK_DOOR_NORMAL = np.array([-1.0, 0.0, 0.0])


# no arm link or the tool lower than this on a cuRobo path (door_common.common.FREE_MOVE_MIN_Z): the table top is
# ~0.19 in the arm's frame (11-10), + 5 cm
FREE_MOVE_MIN_Z = 0.24
# cuRobo's moves (go-to, and those run exactly as checked) at this fraction of their planned speed: rammp_arm's
# GO_TO_SPEED_SCALE, 0.3 by default, was slow (11-10). Its full-speed J2 acceleration (~26 rad/s^2) is ~5 here
CUROBO_SPEED = 0.6  # 12-03: 0.45 -> 0.75 (faster, asked), then 0.6 (0.75 too fast)


def configure(data_dir):
    """Everything door_common needs from the microwave: call once at startup."""
    constants.configure(data_dir)
    dc.FREE_MOVE_MIN_Z = FREE_MOVE_MIN_Z
    rammp_arm.GO_TO_SPEED_SCALE = CUROBO_SPEED  # the open and the close (one process)
    shared.configure(
        MAKE_DETECTOR=_make_detector,
        FIND_HINGE=shared.hinge_detected(HINGE_BEHIND_FACE, HINGE_PAST_EDGE),
        GRIP_EXT=GRIP_EXT,
        VERTICAL_CORR=VERTICAL_CORR,
        GRASP_X_ADJUST=GRASP_X_ADJUST,
        GRASPED_GAINS=GAINS_RIGID,
        SWING_SPEED_SCALE=SWING_SPEED_SCALE,
        CUROBO_PATHS=True,
        GRASP_FORCE=0.4,  # firmer: 0.25 (10-07) slipped off the bar on the exact swing, 11-10
        SWING_EXACT=True,  # the swing on its checked arc joints (move_joints), not cuRobo: 11-10
        APPROACH_EXACT=True,  # the straight-in run exactly as checked (move_joints), 11-10
    )


def _push_poses(door, ee, clear_m, tilt_deg):
    """The push-open's targets from the door file `door` as the swing left it (door_open_deg, open_sign) and the
    hand pose `ee` [x, y, z, qx, qy, qz, qw] at the swing's end: the fingertips crossing `clear_m` over the door top,
    the hand pointing down tilted `tilt_deg` from vertical away from the arm base. SimpleNamespace(df, deg, sign,
    up_back, above, inside, pushed, down (the hand's quat throughout), out (the open door's outward normal: pushing
    along it opens it further), how (the variant))."""
    sign, deg = float(door.get("open_sign", 1.0)), float(door["door_open_deg"])
    df = DoorFrame(door, sign)
    top = float(door["door_z"][1])
    out = df.pos(df.u_handle, 1.0, deg, 0.0) - df.pos(df.u_handle, 0.0, deg, 0.0)
    inside = df.pos(df.u_handle, -(df.t / 2 + PUSH_BEHIND_DOOR_M), deg, top + PUSH_TOOL_ABOVE_TOP_M)
    back = np.asarray(ee[:3], dtype=float) + out * PUSH_BACK_M  # straight back off the handle, level
    up_back = back.copy()  # then straight up from there
    up_z = top + clear_m + FINGERTIP_PAST_TOOL  # the tool, with the fingertips (pointing down) clear_m over the top
    up_back[2] = up_z
    above = np.r_[inside[:2], up_z]
    # tool z down, tilted away from the arm base (the fingertips then lean further behind the door, not into it); tool
    # y along the push: a finger pad meets the door
    away = np.r_[inside[:2], 0.0] / np.linalg.norm(inside[:2])
    t = np.radians(tilt_deg)
    z = np.cos(t) * np.array([0.0, 0.0, -1.0]) + np.sin(t) * away
    y = out - z * float(out @ z)
    y /= np.linalg.norm(y)
    # either finger pad can push: of the two hands pointing down (tool y along +-out), the one nearest the hand now,
    # so cuRobo doesn't spin the wrist half a turn on the way up (11-02: it flipped the hand)
    downs = [R.from_matrix(np.column_stack([np.cross(s_ * y, z), s_ * y, z])) for s_ in (1.0, -1.0)]
    now = R.from_quat(np.asarray(ee[3:7], dtype=float))
    down = min(downs, key=lambda r: (r * now.inv()).magnitude()).as_quat()
    return SimpleNamespace(
        df=df,
        deg=deg,
        sign=sign,
        back=back,
        grip=np.asarray(ee[3:7], dtype=float),
        up_back=up_back,
        above=above,
        inside=inside,
        pushed=np.r_[inside[0], df.hinge[1] - np.sign(df.hinge[1] - inside[1]) * PUSH_HINGE_SHORT_M, inside[2]],
        down=down,
        out=out,
        how=f"the hand {tilt_deg} deg off straight down, fingertips {clear_m * 100:.1f} cm over the door top",
    )


def _pushed_open_deg(P):
    """The door's opening the push leaves (P: _push_poses'): PUSH_OPEN_DOOR_DEG, plus the turn of a door standing
    square to the arm that moves its face at the push's x (that far from the hinge) the push's extra length past
    PUSH_DOOR_90_SHORT_M short."""
    extra = PUSH_DOOR_90_SHORT_M - PUSH_HINGE_SHORT_M
    return PUSH_OPEN_DOOR_DEG + float(np.degrees(np.arctan2(extra, abs(float(P.df.hinge[0] - P.pushed[0])))))


def _push_legs(P):
    """The push-open's cuRobo moves: (label, tool position, orientation hold) -- turning down on the first, then the
    hand held as it is (HOLD_FIXED), the last the push."""
    return (
        ("up and back", P.up_back, HOLD_NONE),
        ("over the door", P.above, HOLD_FIXED),
        ("down inside the door", P.inside, HOLD_FIXED),
        ("push open", P.pushed, HOLD_FIXED),
    )


def _back_legs(P):
    """After the push, back the way it came (as _push_legs, reversed): off the door to where the push started, up,
    back over the door to up-and-back -- the hand held pointing down -- so the arm can go home from there."""
    return (
        ("back off the door", P.inside, HOLD_FIXED),
        ("back up", P.above, HOLD_FIXED),
        ("back over the door", P.up_back, HOLD_FIXED),
    )


PUSH_RETRACES = {
    "back off the door": "push open",
    "back up": "down inside the door",
    "back over the door": "over the door",
}
# _back_legs' moves end where these began: each is that checked plan run backwards, not asked of cuRobo again (12-08:
# three of the eight plans the arm waits for before the grasp). {}: every move asked


def _retraced(pl):
    """cuRobo's plan `pl` run backwards: its joints in reverse order, each velocity reversed, in the same time."""
    t = np.asarray(pl.t, dtype=float)
    return Plan(
        True,
        "",
        t=t[-1] - t[::-1],
        q=np.asarray(pl.q, dtype=float)[::-1].copy(),
        qd=-np.asarray(pl.qd, dtype=float)[::-1],
    )


def _swings_past(qs):
    """Whether a joint on path `qs` goes FREE_MOVE_MAX_SWING_RAD past its straight start -> end range: of a plan's
    checks (dc.pose_plan_problem) the one that depends on which way the path is run."""
    off = np.abs(np.array([short_delta(qs[0], q) for q in qs]))
    return float((off.max(axis=0) - np.abs(short_delta(qs[0], qs[-1]))).max()) > dc.FREE_MOVE_MAX_SWING_RAD


PUSH_PLAN_TRIES = 2  # each push-open move is asked of cuRobo this many times for a plan that passes its checks
PUSH_AT_START_DEG = 3.0  # a previewed move runs as planned only if the arm is this close (every joint) to its start
PUSH_SETTLE_DEG = 1.0  # ... waited for (up to PUSH_SETTLE_S) after the previous move, the arm catching up
PUSH_SETTLE_S = 2.0
PUSH_STILL_DEG, PUSH_STILL_S = 0.15, 0.3  # ... but no longer once no joint has moved this far in this long: at rest
#   elsewhere (12-07/08: 1.2-1.5 deg off after letting go of the handle, the full 2 s waited in 2 of 5 opens)


def _push_moves(P):
    """EVERY push-open move in order, as it runs: (label, tool position, quat, hold, keep_shape) -- back off the
    handle (the hand as it gripped), up and back (the hand turning down: the wrist may turn far, no shape cap), over,
    down, push, then back the way it came (the hand held pointing down)."""
    (up_label, up_pos, up_hold), *legs = _push_legs(P)
    return (
        ("back off the handle", P.back, P.grip, HOLD_FIXED, True),
        (up_label, up_pos, P.down, up_hold, False),
        *((lb, pos, P.down, hold, True) for lb, pos, hold in legs),
        *((lb, pos, P.down, hold, True) for lb, pos, hold in _back_legs(P)),
    )


def _stitched(ai, P, legs, label, go_to, speeds=None):
    """`legs` (as _push_legs) as ONE stitched cuRobo motion, passing every corner but the last within PUSH_BLEND_M;
    `speeds` {leg label: speed_scale}. Returns True, or (False, why) -- and whether nothing moved (it failed planning,
    e.g. no blend server), so the legs can be run one at a time instead."""
    targets = [
        PoseTarget(tuple(pos), tuple(P.down), hold, PUSH_BLEND_M if k < len(legs) - 1 else 0.0, (speeds or {}).get(lb))
        for k, (lb, pos, hold) in enumerate(legs)
    ]
    say(f"push-open: {', '.join(lb for lb, _, _ in legs)} (cuRobo, one stitched motion) ...")
    if ai.go_to_ee_poses(targets, f"push-open: {label}", **go_to):
        return True, "", False
    why = getattr(ai, "last_error", "")
    return False, why, "PLANNING_FAILED" in why


def _plan_push_open(ai, door, ee, q, loud=False):
    """Ask cuRobo -- nothing moves -- for the push-open from the hand pose `ee` / joints `q` at the swing's end: EVERY
    move (_push_moves) from where the one before ends, each with the checks it runs under (dc.pose_plan_problem: the
    shape cap, the floor, joint swings, the end), for the first variant whose moves ALL pass -- the hand
    PUSH_TILT_TRY_DEG off straight down, the fingertips PUSH_CLEAR_TRY_M over the door top. 11-11: only "plans" was
    asked here, so a variant whose "over the door" reshaped J3 79 deg was chosen, the handle let go, and the run refused
    two moves in. cuRobo's world has no door or scene camera.
    The variant that last passed (PUSH_LAST_VARIANT: the planning before the grasp) is tried first, so the check while
    holding the handle is usually one variant's moves, not all of them (11-12: it held the handle a long time).
    Returns (P, [(label, Plan)], None) or (None, None, why)."""
    global PUSH_LAST_VARIANT
    whys = []
    asked = {}  # a move asked once per call: "back off the handle" is the same for every variant (11-19: 6 asks)
    variants = [(t, c) for t in PUSH_TILT_TRY_DEG for c in PUSH_CLEAR_TRY_M]
    if PUSH_LAST_VARIANT in variants:
        variants.remove(PUSH_LAST_VARIANT)
        variants.insert(0, PUSH_LAST_VARIANT)
    for tilt_deg, clear_m in variants:
        P = _push_poses(door, ee, clear_m, tilt_deg)
        if float((P.pushed - P.inside)[:2] @ P.out[:2]) <= 0:  # toward the hinge must open the door further
            return None, None, "push-open: the hinge's y is on the door's closing side of the hand -- refusing"
        start, plans = np.asarray(q, dtype=float), []
        for label, pos, quat, hold, keep_shape in _push_moves(P):
            back = _retraced(dict(plans)[PUSH_RETRACES[label]]) if label in PUSH_RETRACES else None
            # back the way it came, on the joints it came by -- from those joints (the move before may have been asked
            # of cuRobo instead, and end elsewhere), and where the way back passes the check that depends on the way
            if back is not None and np.allclose(back.q[0], start, atol=1e-6) and not _swings_past(back.q):
                plans.append((label, back))
                start = back.q[-1]
                continue
            key = (label, hold, keep_shape, *np.round(np.concatenate([start, pos, quat]), 6))
            if key not in asked:
                asked[key] = dc.pose_plan_problem(
                    ai, start, pos, quat, hold, keep_shape, PUSH_PLAN_TRIES, PUSH_MAX_JOINT_DEG if keep_shape else None
                )
            pl, why = asked[key]
            if why:
                whys.append(f"{P.how}: '{label}': {why}")
                if loud:
                    say(f"  push-open, {whys[-1]}")
                break
            plans.append((label, pl))
            start = np.asarray(pl.q, dtype=float)[-1]
        else:
            PUSH_LAST_VARIANT = (tilt_deg, clear_m)
            return P, plans, None
    return None, None, f"push-open: none of {len(whys)} variants passes every move (first: {whys[0]})"


# (tilt deg, clearance m) of the push-open variant that last passed _plan_push_open; to start with, the tilt that
# passed on gen_1_5 (12-08, at 8 cm): straight down (0 deg) found no joints for 'up and back' at any clearance, and a
# node's first open after a restart asked those three first (12-09 05:08: 4 s more holding the hand at the handle)
PUSH_LAST_VARIANT = (30, PUSH_CLEAR_TRY_M[0])
PUSH_REUSE_PLANS = True  # after the swing, the push-open's plans made before the grasp run again where they still fit
PUSH_REUSE_HAND_M = 0.025  # ... the swing left the hand this close to where they start (12-07/08: 0.1 to 2.0 cm),
PUSH_REUSE_SHORT_M = 0.01  # ... and no more than this further out from the door than that (the kept moves turn the hand
#   down PUSH_BACK_M back from the planned handle: this much less back from the real one),
PUSH_REUSE_DOOR_DEG = 3.0  # the door this close to the opening they were planned for,
PUSH_REUSE_JOINT_DEG = 8.0  # and every joint this close to their first joints (the same arm shape)
PUSH_REUSE_TURN_DEG = 4.0  # the new first move may turn the hand this far from how it grips, off the handle,
PUSH_REUSE_SIDE_M = 0.015  # and go this far sideways of straight back while the open fingers are still round the bar
PUSH_REUSE_ROUND_BAR_M = 0.05  # ... its first 5 cm back (the 2F-85's fingers; open, ~3 cm free either side of it)
PUSH_REUSE_END_DEG = 0.5  # it must end this close to the joints the kept plans go on from (a free move allows 2 deg)
PUSH_AHEAD_START_DEG = 1.0  # the move off the handle asked during the swing (PushOpen.during_swing) runs only if the
#   swing ended with every joint this close to where it was asked from (PUSH_SETTLE_DEG's)


def _push_plans_after_swing(ai, door, ee, q, cand):
    """The push-open's plans from where the swing really ended: the hand pose `ee`, joints `q`, the door file `door`.
    PushOpen.check planned every move for the chosen candidate `cand` before the grasp, from the planned swing's end.
    When the swing left the arm and the door close to that (PUSH_REUSE_*), only the first move is asked again -- back
    off the handle, from the swing's end to the joints the planned one ends on (asked while the swing ran,
    PushOpen.during_swing, if it ended within PUSH_AHEAD_START_DEG of that; else from here), checked as a free move,
    the hand staying as it grips, never going further into the door, and going straight back while the fingers are
    round the bar -- and the rest run as they were checked, starting where it ends (PUSH_REUSE_END_DEG). 12-08:
    asking all eight again held the handle 7 s. Where that first move doesn't pass, the first two are asked again
    instead (_off_the_handle_again). Otherwise, and when those don't pass either, every move is asked again
    (_plan_push_open). Returns as _plan_push_open."""
    kept = (cand or {}).get("push_open") if PUSH_REUSE_PLANS else None
    ahead = (kept or {}).pop("ahead", None)  # PushOpen.during_swing's ask, ended with the swing
    asked = ahead[1]() if ahead is not None else None
    if kept is None or not hasattr(ai, "plan_to_joints"):
        return _plan_push_open(ai, door, ee, q)
    P, plans = kept["P"], kept["plans"]
    first = np.asarray(plans[0][1].q, dtype=float)
    off = np.asarray(ee[:3], dtype=float) - P.back + P.out * PUSH_BACK_M  # the hand from where the plans took it to be
    hand, short = float(np.linalg.norm(off)), float(off @ P.out / np.linalg.norm(P.out))
    opened = abs(float(door["door_open_deg"]) - P.deg)
    joints = float(np.degrees(np.max(np.abs(short_delta(q, first[0])))))
    why, fits, when = "", False, ""  # fits: the swing ended where the plans were made for
    if hand > PUSH_REUSE_HAND_M or opened > PUSH_REUSE_DOOR_DEG or joints > PUSH_REUSE_JOINT_DEG:
        why = (
            f"the hand {hand * 100:.1f} cm, the door {opened:.1f} deg, the joints {joints:.1f} deg off the plans' start"
        )
    elif short > PUSH_REUSE_SHORT_M:
        why = f"the hand is {short * 100:.1f} cm further out than planned: the kept moves would start that much nearer"
    elif float(door.get("open_sign", 1.0)) != P.sign:
        why = "the door opened the other way"
    if not why:
        fits = True
        pl, why, when = None, "", "from the real joints"
        if asked is not None and shared._joint_dist_deg(q, ahead[0]) <= PUSH_AHEAD_START_DEG:
            pl, why = _onto_kept(ai, ee, ahead[0], first, P, asked)
            when = "during the swing"
            if why:
                say(f"push-open: the move off the handle asked during the swing: {why} -- asked again from here")
        if pl is None or why:
            pl, why = _onto_kept(ai, ee, q, first, P)
            when = "from the real joints"
    if why and fits:
        two, again = _off_the_handle_again(ai, ee, q, P, plans)
        if two is not None:
            say(
                f"push-open: back off the handle and {plans[1][0]} planned again from the real joints ({why}), the "
                "rest as checked before the grasp"
            )
            return P, [*two, *plans[2:]], None
        why = f"{why}; {again}"
    if why:
        say(f"push-open: asked again in full ({why})")
        return _plan_push_open(ai, door, ee, q)
    say(
        f"push-open: the swing ended {hand * 100:.1f} cm and {opened:.1f} deg from where the moves were planned: "
        f"back off the handle planned {when}, the rest as checked before the grasp"
    )
    return P, [(plans[0][0], pl), *plans[1:]], None


def _onto_kept(ai, ee, start, first, P, asked=None):
    """cuRobo's move off the handle from joints `start` onto the kept push-open's (`first`: its first plan's joints),
    `asked` if given (PushOpen.during_swing's), and why it can't run: checked as a free move, ending within
    PUSH_REUSE_END_DEG of the kept plans' start, the hand (from `ee`, where it is) staying as it grips, never going
    further into the door, going straight back while the fingers are round the bar. (plan, why)."""
    pl, why = dc.free_move_problem(ai, start, first[-1], asked=asked)
    if not why:
        end = float(np.degrees(np.max(np.abs(short_delta(np.asarray(pl.q, dtype=float)[-1], first[-1])))))
        why = f"it ends {end:.1f} deg off the kept plans' start" if end > PUSH_REUSE_END_DEG else ""
    if not why:
        scene, rb = sim.make_sim()
        grip, out = np.asarray(ee[3:7], dtype=float), P.out / np.linalg.norm(P.out)
        for k, qk in enumerate(np.asarray(pl.q, dtype=float)):
            pos, quat = sim.tool_pose(scene, rb, qk)
            turn = float(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(quat, grip)))))))
            moved = pos - np.asarray(ee[:3], dtype=float)
            back = float(moved @ out)
            side = float(np.linalg.norm(moved - back * out))
            if turn > PUSH_REUSE_TURN_DEG:
                why = f"sample {k}: the hand turns {turn:.1f} deg from its grip"
            elif back < -0.003:
                why = f"sample {k}: the hand goes {-back * 100:.1f} cm further into the door"
            elif back < PUSH_REUSE_ROUND_BAR_M and side > PUSH_REUSE_SIDE_M:
                why = f"sample {k}: the hand goes {side * 100:.1f} cm sideways, {back * 100:.1f} cm off the handle"
            if why:
                break
    return pl, why


def _off_the_handle_again(ai, ee, q, P, plans):
    """The kept push-open's first two moves from where the swing really ended (hand pose `ee`, joints `q`), for when
    cuRobo's one move from there onto the kept plans doesn't pass (_push_plans_after_swing): "back off the handle"
    as _plan_push_open asks it -- to the tool pose PUSH_BACK_M straight back from the real hand, held as it grips --
    then the move after it as cuRobo's joint move from where that ends to the joints the kept one ends on
    (PUSH_REUSE_END_DEG), checked as a free move. The other kept plans go on from there. 12-08 on the arm: cuRobo's
    one move bowed 1.6-1.8 cm off a straight line in 6 of 10 opens (the same answer however often it is asked), and
    asking all eight again held the handle 7 s. ([the two (label, Plan)], "") or (None, why not)."""
    out = P.out / np.linalg.norm(P.out)
    off, why = dc.pose_plan_problem(
        ai, q, np.asarray(ee[:3], dtype=float) + out * PUSH_BACK_M, ee[3:7], HOLD_FIXED, True, PUSH_PLAN_TRIES,
        PUSH_MAX_JOINT_DEG,
    )  # fmt: skip
    if why:
        return None, f"back off the handle, straight back: {why}"
    label, goal = plans[1][0], np.asarray(plans[1][1].q, dtype=float)[-1]
    up, why = dc.free_move_problem(ai, np.asarray(off.q, dtype=float)[-1], goal, keep_shape=False)
    if not why:
        end = float(np.degrees(np.max(np.abs(short_delta(np.asarray(up.q, dtype=float)[-1], goal)))))
        why = f"it ends {end:.1f} deg off the kept plans" if end > PUSH_REUSE_END_DEG else ""
    if why:
        return None, f"{label}, to where the kept one ends: {why}"
    return [(plans[0][0], off), (label, up)], ""


PUSH_RELEASE_CLEAR = 0.2  # the gripper (0 open .. 1 closed) this far open has let go of the handle (0.78 closed on it)


def _door_after_swing(geom, cand):
    """The door file as the open will have saved it after candidate `cand`'s swing (detection `geom`), or None without
    a detected door height."""
    if geom["door_z"] is None:
        return None
    door = dict(
        closed_normal=list(geom["n"]),
        closed_grasp_pos=list(cand["grasp"].position),
        closed_handle=list(cand["h"]),
        door_z=list(geom["door_z"]),
        hinge=list(geom["hinge_seen"]),  # as saved: the detected edge
    )
    # the opening as record_door_angle will save it after the swing (the hand's angle about that edge)
    a = DoorFrame(door, 1.0).angle_of(cand["wps"][-1][:3])
    door.update(door_open_deg=abs(a), open_sign=float(np.sign(a) or 1.0))
    return door


def _curobo_path(plan_fn, label):
    """cuRobo's own plan for one of the open's cuRobo moves (self.arm's plan_to_*: nothing moves), as joint lists, or
    None (says why)."""
    pl = plan_fn()
    if not pl.success:
        say(f"  cuRobo can't plan {label}: {pl.message}")
        return None
    say(f"  cuRobo planned {label}: {len(pl.q)} samples, {pl.t[-1]:.1f} s")
    return np.asarray(pl.q, dtype=float).tolist()


def _save_plan(ai, run_dir, push):
    """A dry run's plan, for render_plan: <run_dir>/plan.json -- the joints (rad) of the start, the line-up, the
    straight in, the swing, and the door as the open would save it; with self.arm, cuRobo's own paths for the line-up
    and (`push`) the push-open's moves -- asked of the planner, nothing moves."""
    if shared.LAST_PLAN is None:
        return
    q0, plan, geom = shared.LAST_PLAN["q0"], shared.LAST_PLAN["plan"], shared.LAST_PLAN["geom"]
    door = _door_after_swing(geom, plan)
    j = lambda qs: np.asarray(qs, dtype=float).tolist()  # noqa: E731
    out = dict(
        start=j(q0),
        line_up=j(plan["q_pre"]),
        straight_in=j(plan["leg"]),
        swing=j(plan["arc"]),
        swing_deg=plan["swing"],
        tilt_deg=plan["pitch"],
        door=door,
        push_open=None,
        line_up_curobo=None,
    )
    curobo = hasattr(ai, "plan_to_joints")
    if curobo:
        out["line_up_curobo"] = _curobo_path(lambda: ai.plan_to_joints(plan["q_pre"], ai.raw_joints()), "the line-up")
    if push and door is not None and curobo:
        P, plans, why = _plan_push_open(ai, door, list(plan["wps"][-1]), plan["arc"][-1])
        if plans is not None:
            say(f"  cuRobo planned the push-open: {P.how}")
            out["push_open"] = dict(
                how=P.how,
                legs=[dict(label=lb, joints=j(pl.q)) for lb, pl in plans],
                push=dict(to=j(P.pushed), quat=j(P.down)),  # the straight push, from where the last leg ends
                back=dict(to=j(P.back), quat=j(P.grip)),  # the straight back off the handle, before the first leg
            )
        else:
            say(f"  {why}")
    (run_dir / "plan.json").write_text(json.dumps(out))
    say(f"plan saved: {run_dir / 'plan.json'} -- render it: python3 -m microwave.render_plan {run_dir}")


class PushOpen(shared.AfterSwing):
    """Asks cuRobo for the push-open with the swing, against the door as the open will have saved it then, so a
    push-open cuRobo can't plan refuses BEFORE the grasp; `push_open` asks again from where the swing really ends.
    Without cuRobo (no plan_to_pose: the bench's mock) it can't check, and says so.
    ON_THE_WAY: a real run asks while the arm goes to the line-up (the planner is free then), so a push-open cuRobo
    can't plan stops there, before the hand touches the handle, and the open is planned again from the line-up."""

    ON_THE_WAY = True

    def __init__(self, ai):
        self.ai = ai

    def check(self, scene, rb, geom, cand, explain):
        if not hasattr(self.ai, "plan_to_pose"):
            return True, "push-open: not checked (no cuRobo)"
        door = _door_after_swing(geom, cand)
        if door is None:
            return False, "push-open: no door height detected (door_z) to place it"
        P, plans, why = _plan_push_open(self.ai, door, list(cand["wps"][-1]), cand["arc"][-1], loud=explain)
        # kept for after the swing (_push_plans_after_swing): the plans start at the planned swing's end
        cand["push_open"] = None if why else dict(door=door, P=P, plans=plans)
        return why is None, why or f"push-open OK ({P.how})"

    def during_swing(self, cand, q_end):
        """cuRobo's move off the handle onto the kept plans asked from the swing's end joints `q_end` while it runs
        (12-08: asked after it, 0.6 s holding the handle): _push_plans_after_swing checks it."""
        kept = cand.get("push_open")
        if kept is None or not PUSH_REUSE_PLANS or not hasattr(self.ai, "plan_to_joints"):
            return
        q_end, goal = np.asarray(q_end, dtype=float), np.asarray(kept["plans"][0][1].q, dtype=float)[-1]
        kept["ahead"] = (q_end, shared._on_the_move(lambda: self.ai.plan_to_joints(goal, q_end), "off the handle"))


def _pose_T(pos, quat):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.from_quat(quat).as_matrix(), pos
    return T


def _box_face(cam):
    """The front of boxer's microwave box: of its four side faces, the one whose outward normal points most toward
    the arm base. Returns (face centre at the box's mid height, outward normal); raises Refused without a box."""
    box, t0 = None, time.time()
    while box is None and time.time() - t0 < BOX_WAIT_S:
        with quiet():
            box = cam.appliance_box()
        if box is None:
            time.sleep(0.5)
    if box is None:
        cam.appliance_box()  # says why
        raise Refused(f"No microwave box from boxer ({cam.box_topic}) in {BOX_WAIT_S:g} s -- is it running?")
    c, Rb, size = box["center"], box["R"], box["size"]
    to_base = -c[:2] / np.linalg.norm(c[:2])
    n, half = max(
        ((s * Rb[:, i], size[i] / 2) for i in (0, 1) for s in (1.0, -1.0)), key=lambda t: float(t[0][:2] @ to_base)
    )
    n = np.r_[n[:2], 0.0] / np.linalg.norm(n[:2])
    face = c + n * half
    say(
        f"boxer microwave {box['score']:.2f}: center {np.round(c, 3)} size {np.round(size, 3)}; front face "
        f"{np.round(face, 3)} facing {np.round(n, 3)}"
    )
    return face, n


# The wrist detection's crop box is this much wider than the scene camera's door, each side. 11-10: the scene camera
# read the door 32 cm wide (its depth stops short of the dark window), and the wrist detection then found the "hinge"
# at the crop's edge (radius 23-25 cm, refused). Its hinge is the door edge farthest from the handle
DOOR_BOX_WIDTH_PAD_M = 0.05


def _door_box(door, score):
    """The microwave as a box behind the door the scene camera found -- `door` (door_face's) its front face, BODY_DEPTH
    deep, DOOR_BOX_WIDTH_PAD_M wider each side -- in boxer's box form, so the wrist detection crops its points to it
    the same way."""
    n = np.asarray(door["normal"], dtype=float)
    up = np.array([0.0, 0.0, 1.0])
    lo, hi = door["door_z"]
    face = np.r_[door["door_mid"][:2], (lo + hi) / 2]
    return {
        "center": face - n * BODY_DEPTH / 2,
        "R": np.column_stack([n, np.cross(up, n), up]),
        "size": np.array([BODY_DEPTH, door["width"] + 2 * DOOR_BOX_WIDTH_PAD_M, hi - lo]),
        "score": score,
        "source": "scene camera",
    }


def chair_moved(M):
    """The chair drove (the line-up, at the view pose) after the scene camera saw the door, and the arm blocks that
    camera from here: carry the door seen then -- the box the wrist detection crops to, and SCENE_DOOR -- to where it
    is now. `M` (4x4) takes arm-base points from before the drive to after it."""
    global SCENE_DOOR
    R, t = M[:3, :3], M[:3, 3]

    def moved(box):
        return None if box is None else dict(box, center=R @ box["center"] + t, R=R @ box["R"])

    cam = dc.camera()
    cam.fixed_box = moved(cam.fixed_box)
    if SCENE_DOOR is not None:
        door = SCENE_DOOR
        SCENE_DOOR = dict(door, face=R @ door["face"] + t, n=R @ door["n"], box=moved(door["box"]))


def _detected_face():
    """Without boxer: the scene camera's view of the door places the view pose -- the scene segmenter's microwave box
    (RF-DETR), the door plane in it (no handle: it is too small from there), the face's centre (the middle of
    its width and of its height) and its normal. That door, as a box, is also what the wrist detection crops to.
    Returns (face centre, outward normal); raises Refused if it finds no door."""
    cam = SCENE_CAMERA
    if cam is None:
        raise Refused("No scene camera to place the view pose -- is it configured (scene_*_topic), or set box_topic.")
    if not cam.wait_for_frames(SCENE_WAIT_S):
        raise Refused(f"No scene camera frames on {', '.join(cam.topics)} in {SCENE_WAIT_S:g} s -- is it up?")
    detector = _make_detector()
    for attempt in range(1, shared.MAX_EMPTY_RETRIES + 1):
        f = cam.grab()
        door = None
        if f["box2d"] is not None:
            detector.region_2d = f["box2d"]["xyxy"]
            door = detector.door_face(f["rgb"], f["K"], f["depth_mm"], f["base_T_cam"])
        shared._save_frame(f, "scene", attempt, door)
        if door is not None:
            break
        say(f"  no door in the scene camera (retry {attempt}/{shared.MAX_EMPTY_RETRIES})")
        time.sleep(0.5)
    else:
        raise Refused(
            f"No door in the scene camera after {shared.MAX_EMPTY_RETRIES} tries -- stopping before any motion."
        )
    face = np.r_[door["door_mid"][:2], float(np.mean(door["door_z"]))]
    say(
        f"door face {np.round(face, 3)} facing {np.round(door['normal'], 3)}, {door['width'] * 100:.0f} cm wide "
        f"(scene camera, {cam.box_class} {f['box2d']['score']:.2f})"
    )
    dc.camera().fixed_box = _door_box(door, f["box2d"]["score"])  # the wrist detection crops to it
    return face, np.asarray(door["normal"], dtype=float)


def _why_kind(text):
    """A refused goal's reason, coarsely: which keep-out box, past the guards, out of reach, or IK missed."""
    # "<link> 3.2 cm into person/lap (the chair ...)", "<link> 0.4 cm from person/lap, under the 1.5 cm margin"
    m = re.search(r"([\w/]+) -?[\d.]+ cm (?:into|from) ([\w/]+)", text)
    if m:
        return f"{m.group(1)} in {m.group(2) if m.group(2) != 'the' else 'the wheelchair keep-out'}"
    if "past the guards" in text:
        return "J4/J6 past the guards (elbow folded too far)"
    if "m out (max" in text:
        return "beyond the arm's reach"
    if "unreachable" in text:
        return "IK can't reach it"
    return text.strip()[:80] or "unknown"


def plan_view(ai, scene, rb, mock=False):
    """The view pose in front of the microwave: the wrist camera VIEW_DISTS out from its front face, VIEW_SIDES along it
    away from the user, VIEW_HEIGHTS above the face's middle, looking square at the face (tilted down). The face comes
    from boxer's box (box_topic) or, without boxer, from a first detection made from where the arm is. The hand pose
    comes from where the camera sits on it now (TF), its joints from IK seeded at VIEW_SEED_DEG (then
    VIEW_MORE_SEEDS_DEG), checked like any cuRobo goal and then asked of cuRobo itself (plan_to_joints, nothing moves):
    the first that cuRobo plans too. Returns the goal joints (to go_to_joint_config, so the arm arrives on that branch)
    and the hand's goal position; raises Refused. `mock`: MOCK_DOOR_FACE/MOCK_DOOR_NORMAL instead of the scene
    camera -- only this read is swapped, everything after (the IK search, cuRobo, the sim gates) runs unchanged."""
    global SCENE_DOOR
    cam = None if mock else dc.camera()  # mock: no camera is set (the node skips it) -- never touched below
    boxer = bool(getattr(cam, "box_topic", "")) if cam is not None else False
    hand = np.asarray(ai.get_state()["ee_pos"][:3], dtype=float)
    # the fixed view's hand: the arm is in the scene camera's way there, as at a view moved with the door
    fixed = [] if VIEW_JOINTS_DEG is None else [sim.tool_pose(scene, rb, np.radians(VIEW_JOINTS_DEG))[0]]

    def off_view(p_view):
        return min(float(np.linalg.norm(hand - np.asarray(p, dtype=float))) for p in [p_view, *fixed])

    reuse = (
        not mock
        and not boxer
        and SCENE_DOOR is not None
        and time.time() - SCENE_DOOR["t"] <= SCENE_DOOR_REUSE_S
        and off_view(SCENE_DOOR["p_view"]) <= VIEW_AT_TOL_M
    )
    if mock:
        say("mock: using MOCK_DOOR_FACE/MOCK_DOOR_NORMAL in place of the scene camera's door detection")
        face, n = MOCK_DOOR_FACE.copy(), MOCK_DOOR_NORMAL.copy()
    elif reuse:  # the arm is at the view pose, in the scene camera's way: the door as seen before it came here
        face, n = SCENE_DOOR["face"], SCENE_DOOR["n"]
        cam.fixed_box = SCENE_DOOR["box"]
        say(
            f"scene camera: reusing the door seen {time.time() - SCENE_DOOR['t']:.0f} s ago, before the arm came to "
            "the view pose (it now blocks the camera's view)"
        )
    else:
        face, n = _box_face(cam) if boxer else _detected_face()
    if VIEW_JOINTS_DEG is not None:
        remember = not boxer and not reuse and not mock
        followed = _following_view(ai, scene, rb, face) if VIEW_FOLLOW_DOOR and not mock else None
        if followed is None:
            return _fixed_view(ai, scene, rb, face, n, hand, remember)
        if remember and off_view(followed[1]) > SCENE_DOOR_CLEAR_M:
            SCENE_DOOR = dict(t=time.time(), face=face, n=n, box=cam.fixed_box, p_view=followed[1])
        return followed
    if mock:
        raise Refused("mock: VIEW_JOINTS_DEG must be set for a mock run (no hand-off for the dynamic view search).")
    f = cam.grab()
    if f["base_T_cam"] is None:
        raise Refused("No arm base <- camera transform -- can't place the camera for the view pose.")
    st = ai.get_state()
    tool_T_cam = np.linalg.inv(_pose_T(st["ee_pos"][:3], st["ee_pos"][3:7])) @ f["base_T_cam"]
    side_dir = np.array([-n[1], n[0], 0.0]) / max(float(np.linalg.norm(n[:2])), 1e-9)  # along the face, level ...
    side_dir *= 1.0 if side_dir[1] >= 0 else -1.0  # ... toward +y: away from the user
    seeds = [np.radians(s) for s in VIEW_MORE_SEEDS_DEG] + [np.asarray(st["position"], float)]  # + where it is now
    tried, whys = [], collections.Counter()
    # every (side, height, distance), away from the user first
    for side, height, dist in ((s, h, d) for s in VIEW_SIDES for h in VIEW_HEIGHTS for d in VIEW_DISTS):
        # optical frame: z square to the face, at the face point in front of the camera (tilted down), y down in the
        # image, x right
        aim = face + side_dir * side
        pos = aim + n * dist + np.array([0.0, 0.0, height])
        z = (aim - pos) / np.linalg.norm(aim - pos)
        y = np.array([0.0, 0.0, -1.0]) - z * -z[2]
        y /= np.linalg.norm(y)
        T_cam = np.eye(4)
        T_cam[:3, :3], T_cam[:3, 3] = np.column_stack([np.cross(y, z), y, z]), pos
        T_tool = T_cam @ np.linalg.inv(tool_T_cam)
        label = f"to view pose {dist * 100:.0f} cm out, {side * 100:.0f} cm aside, {height * 100:.0f} cm up"
        with captured() as lines:
            q = check_curobo_goal(
                scene,
                rb,
                label,
                pos=T_tool[:3, 3],
                quat=R.from_matrix(T_tool[:3, :3]).as_quat(),
                seed=np.radians(VIEW_SEED_DEG),
                more_seeds=seeds,
            )
        if q is None:
            whys[_why_kind(" ".join(lines))] += 1
        elif hasattr(ai, "plan_to_joints"):  # cuRobo has the last word: its arm (padded spheres) is fatter than ours
            start = ai.raw_joints() if hasattr(ai, "raw_joints") else st["position"]
            pl = ai.plan_to_joints(q, start)
            if not pl.success:  # 11-09: a pose our sim passed was cuRobo's IK_FAIL at motion time
                whys[f"cuRobo: {str(pl.message).split(':')[0][:60]}"] += 1
                q = None
            elif len(pl.q) and np.degrees(np.max(np.abs(short_delta(pl.q[-1], q)))) > VIEW_GOAL_MATCH_DEG:
                # cuRobo's pose fallback: the same hand pose on other joints (11-10: J1 swung 131 deg, J3 177, the arm
                # folded the other way, and the move then failed the joints check). Not these joints: the next
                whys["cuRobo ends on other joints (its pose fallback)"] += 1
                q = None
        if q is not None:
            say(
                f"view pose ({label}, looking {np.degrees(np.arcsin(-z[2])):.0f} deg down): camera "
                f"{np.round(pos, 3)}, joints {np.round(np.degrees(q), 1)}"
            )
            # remembered only if the arm was out of the camera's way (11-10: a look taken with the arm at the view
            # pose read the door 32 cm wide, and reusing it kept the hinge short)
            if not boxer and not reuse and float(np.linalg.norm(hand - T_tool[:3, 3])) > SCENE_DOOR_CLEAR_M:
                SCENE_DOOR = dict(t=time.time(), face=face, n=n, box=cam.fixed_box, p_view=T_tool[:3, 3])
            return q, T_tool[:3, 3]
        tried.append((label, T_tool))
    label, T_tool = tried[0]  # say why the preferred one failed
    check_curobo_goal(
        scene,
        rb,
        label,
        pos=T_tool[:3, 3],
        quat=R.from_matrix(T_tool[:3, :3]).as_quat(),
        seed=np.radians(VIEW_SEED_DEG),
        more_seeds=seeds,
    )
    say("  why they failed: " + ", ".join(f"{n} x {k}" for k, n in whys.most_common()))
    say(f"  the door face is {np.linalg.norm(face[:2]):.2f} m from the arm's base (60-65 cm is comfortable)")
    raise Refused(
        f"No view pose ({len(tried)} tried: {VIEW_DISTS} m out x {VIEW_SIDES} m aside x {VIEW_HEIGHTS} m up) passes "
        "the checks -- "
        "move the microwave or the robot."
    )


def _following_view(ai, scene, rb, face):
    """VIEW_JOINTS_DEG's view moved with the door (VIEW_FOLLOW_DOOR): its hand pose shifted by `face` - VIEW_REF_FACE,
    the joints IK'd from VIEW_JOINTS_DEG (within VIEW_FOLLOW_MAX_JOINT_DEG of them), checked like any cuRobo goal and
    asked of cuRobo (plan_to_joints, nothing moves). Returns (joints, the hand's position there), or None (says
    why): the fixed view then."""
    q_ref = np.radians(VIEW_JOINTS_DEG)
    pos_ref, quat = sim.tool_pose(scene, rb, q_ref)
    shift = np.asarray(face, dtype=float) - VIEW_REF_FACE
    moved = f"moved {np.round(shift * 100, 1)} cm with the door"
    if float(np.linalg.norm(shift)) > VIEW_FOLLOW_MAX_SHIFT_M:
        say(f"  view pose {moved}: more than {VIEW_FOLLOW_MAX_SHIFT_M * 100:.0f} cm, a bad door? -- the fixed view")
        return None
    pos = np.asarray(pos_ref, dtype=float) + shift
    q = check_curobo_goal(scene, rb, f"view pose {moved}", pos=pos, quat=np.asarray(quat, dtype=float), seed=q_ref)
    if q is None:
        say("  -- the fixed view")
        return None
    turn = float(np.degrees(np.max(np.abs(short_delta(q, q_ref)))))
    if turn > VIEW_FOLLOW_MAX_JOINT_DEG:
        say(
            f"  view pose {moved}: a joint {turn:.0f} deg from the fixed view's (max {VIEW_FOLLOW_MAX_JOINT_DEG:g}) "
            "-- the fixed view"
        )
        return None
    if hasattr(ai, "plan_to_joints"):
        start = ai.raw_joints() if hasattr(ai, "raw_joints") else ai.get_state()["position"]
        pl = ai.plan_to_joints(q, start)
        if not pl.success:
            say(f"  view pose {moved}: cuRobo can't plan it ({pl.message}) -- the fixed view")
            return None
    say(
        f"view pose ({moved}): hand {np.round(pos, 3)}, joints {np.round(np.degrees(q), 1)} (at most {turn:.0f} deg "
        f"from the fixed view's); the scene camera's door face {np.round(face, 3)}"
    )
    return q, pos


def _fixed_view(ai, scene, rb, face, n, hand, remember):
    """The view pose at VIEW_JOINTS_DEG: checked against the chair and user and asked of cuRobo (plan_to_joints,
    nothing moves). The scene camera's door (`face`, `n`) only crops the wrist detection, and is remembered as
    plan_view does. Returns (joints, the hand's position there); raises Refused."""
    global SCENE_DOOR
    q = np.radians(VIEW_JOINTS_DEG)
    pos = np.asarray(sim.tool_pose(scene, rb, q)[0], dtype=float)
    ko = sim.keep_out_message(rb, q)
    if ko is not None:
        raise Refused(f"The fixed view pose (VIEW_JOINTS_DEG) puts the arm in the keep-out: {ko}")
    if hasattr(ai, "plan_to_joints"):
        start = ai.raw_joints() if hasattr(ai, "raw_joints") else ai.get_state()["position"]
        pl = ai.plan_to_joints(q, start)
        if not pl.success:
            raise Refused(f"cuRobo can't plan to the fixed view pose (VIEW_JOINTS_DEG): {pl.message}")
    say(
        f"view pose (fixed joints {VIEW_JOINTS_DEG}): hand {np.round(pos, 3)}; the scene camera's door face "
        f"{np.round(face, 3)}, {float(np.linalg.norm(face[:2] - pos[:2])):.2f} m from the hand"
    )
    if remember and float(np.linalg.norm(hand - pos)) > SCENE_DOOR_CLEAR_M:
        SCENE_DOOR = dict(t=time.time(), face=face, n=n, box=dc.camera().fixed_box, p_view=pos)
    return q, pos


LINE_UP = None  # () -> None, set by the node for a UI open with ui_line_up: run at the view pose before the looks
#   (line_up.py: the person lines the chair up, guided on the UI); None: straight on to the looks
VIEW_STOP = None  # why the last open ended at the view pose (_view_step), or None: it went on past it


def _view_step(view_only, mock, ai, scene, rb, execute):
    """Go to the view pose, so the handle is always detected from the same place. Already there (VIEW_AT_TOL_M), a dry
    run goes on to detect and plan from it; elsewhere it stops, since it can't detect from where the arm isn't.
    Returns True when the open ends here, saying why in VIEW_STOP."""
    global VIEW_STOP
    VIEW_STOP = None
    q_view, p_view = plan_view(ai, scene, rb, mock=mock)
    st = ai.get_state()
    off = float(np.linalg.norm(np.asarray(st["ee_pos"][:3]) - p_view))
    joints_off = float(np.degrees(np.max(np.abs(short_delta(st["position"], q_view)))))
    if off <= VIEW_AT_TOL_M and joints_off > VIEW_AT_JOINTS_DEG:
        say(
            f"the hand is at the view pose ({off * 100:.1f} cm) but the arm is folded differently (a joint "
            f"{joints_off:.0f} deg off): going to the view pose's own joints"
        )
        off = float("inf")  # not there: move (or, a dry run, stop) as if elsewhere
    if off <= VIEW_AT_TOL_M:
        say(f"already at the view pose ({off * 100:.1f} cm) -- detecting from here")
        if view_only:
            say("\nAT THE VIEW POSE (view_only) -- stopping here.")
            VIEW_STOP = "view_only"
        return view_only
    if not execute:
        where = "to its joints" if off == float("inf") else f"{off * 100:.0f} cm away"
        say(
            f"\nDRY RUN -- would move to the view pose ({where}) and detect from there; nothing "
            "commanded. To dry-run the rest: a view_only goal (moves there), then this dry run again."
        )
        VIEW_STOP = "dry run, not at the view pose"
        return True
    # a closed gripper opens on the way (the grasp needs it open; open_task opens it once there otherwise): not on a
    # view_only goal, which only moves the arm
    opening = None
    if not view_only and hasattr(ai, "gripper") and float(st["gripper_pos"]) > 0.2:
        opening = dc.gripper_on_the_move(ai, 0.0, "to view pose: the gripper opens")
    try:
        moved = (
            # from wherever the arm was left, a start under the floor too
            dc.checked_curobo_move(
                ai,
                q_view,
                "to view pose",
                speed_scale=rammp_arm.GO_TO_SPEED_SCALE * VIEW_MOVE_FASTER,
                keep_shape=False,
                from_under_floor=True,
            )
            if hasattr(ai, "execute_joint_trajectory") and hasattr(ai, "raw_joints")
            else ai.go_to_joint_config(q_view, "to view pose")
        )
    except BaseException:
        if opening is not None:
            try:  # never left running; the move's own error is the one raised
                opening()
            except BaseException:  # noqa: BLE001
                pass
        raise
    if opening is not None:
        opening()
    if not moved:
        raise Refused("Did not reach the view pose -- stopping before detection.")
    time.sleep(1.0)  # let the camera frames catch up with the arm
    if view_only:
        say("\nAT THE VIEW POSE (view_only) -- stopping here.")
        VIEW_STOP = "view_only"
        return True
    return False


def view_joints():
    """The view pose's joints (VIEW_JOINTS_DEG), radians."""
    return np.radians(VIEW_JOINTS_DEG)


def _view_then_line_up(view_only, mock, *args):
    """_view_step, then (an open going on from the view pose, LINE_UP set) the chair's line-up."""
    stop = _view_step(view_only, mock, *args)
    if not stop and not mock and LINE_UP is not None:
        LINE_UP()
    return stop


def close_view_step(ai, execute):
    """Before the close: to the view pose (VIEW_JOINTS_DEG), so the close always plans from the same place -- the
    open ends at home. Already there (VIEW_AT_TOL_M and every joint within
    VIEW_AT_JOINTS_DEG): nothing moves. Elsewhere, a dry run stops (it can't plan from where the arm isn't): returns
    why; a real run moves there through a checked cuRobo move (cuRobo's world has no door: someone on the e-stop).
    Returns "" to go on with the close, else why it stops here (nothing commanded). Raises Refused."""
    if VIEW_JOINTS_DEG is None:
        return ""
    q_view = np.radians(VIEW_JOINTS_DEG)
    scene, rb = dc.make_sim()
    p_view = np.asarray(sim.tool_pose(scene, rb, q_view)[0], dtype=float)
    ko = sim.keep_out_message(rb, q_view)
    if ko is not None:
        raise Refused(f"The fixed view pose (VIEW_JOINTS_DEG) puts the arm in the keep-out: {ko}")
    st = ai.get_state()
    off = float(np.linalg.norm(np.asarray(st["ee_pos"][:3]) - p_view))
    joints_off = float(np.degrees(np.max(np.abs(short_delta(st["position"], q_view)))))
    if off <= VIEW_AT_TOL_M and joints_off <= VIEW_AT_JOINTS_DEG:
        say(f"close: at the view pose ({off * 100:.1f} cm) -- planning the close from here")
        return ""
    if not execute:
        why = (
            f"DRY RUN -- the close first goes to the view pose ({off * 100:.0f} cm / a joint {joints_off:.0f} deg "
            "away) and plans from there; nothing commanded. To dry-run the close: a view_only open goal (moves "
            "there), then this dry run again."
        )
        say(f"\n{why}")
        return why
    say(f"close: to the view pose first ({off * 100:.0f} cm away) ...")
    moved = (
        dc.checked_curobo_move(ai, q_view, "close: to view pose", keep_shape=False, from_under_floor=True)
        if hasattr(ai, "execute_joint_trajectory") and hasattr(ai, "raw_joints")
        else ai.go_to_joint_config(q_view, "close: to view pose")
    )
    if not moved:
        raise Refused("close: did not reach the view pose -- stopping before the close.")
    return ""


def open_task(
    ai,
    execute,
    max_swing=SWING_MAX_TRY_DEG,
    min_swing=SWING_MIN_DEG,
    view_only=False,
    push=False,
    on_grasp=None,
    mock=False,
    before_grasp=None,
):
    """Go to the view pose, then detect, plan, grasp, swing. `view_only`: stop at the view pose.
    `push`: the push-open follows, so each candidate's push-open is planned too before any motion. `before_grasp()`:
    called before the gripper closes on the handle. `on_grasp()`: called
    once the gripper has closed on the handle. `mock`: MOCK_DOOR_FACE/MOCK_HANDLE in place of both cameras; the
    planning, motion and sim gates after them run unchanged (already mock-aware of their own, arm.py-side).
    Returns True when the swing finished (or the dry run passed); raises Refused on any refusal."""
    return shared.open_task(
        ai,
        execute,
        max_swing,
        min_swing,
        after_swing=PushOpen(ai) if push else None,
        before_detect=partial(_view_then_line_up, view_only, mock),
        on_grasp=on_grasp,
        mock=mock,
        before_grasp=before_grasp,
    )


# the push-open's moves travel further than the line-up: their shape cap (the line-up's is 60, FREE_MOVE_MAX_JOINT_DEG).
# 11-10: 'over the door' turned J3 60.x deg and was refused
PUSH_MAX_JOINT_DEG = 90.0


def _pose_move(ai, pos, quat, label, hold, speed=None, held=False, keep_shape=True):
    """One push-open move: cuRobo's plan checked and run exactly as checked (dc.checked_pose_move) where the arm can,
    else cuRobo's own go_to_ee_pose. `held`: under the grasp's joint impedance (GRASPED_GAINS)."""
    gains = shared.GRASPED_GAINS if held else None
    if hasattr(ai, "execute_joint_trajectory") and hasattr(ai, "raw_joints"):
        return dc.checked_pose_move(ai, pos, quat, label, hold, speed, gains, keep_shape, PUSH_MAX_JOINT_DEG)
    go_to = {} if gains is None else dict(control_mode=IMPEDANCE_MODE, gains=gains)
    return ai.go_to_ee_pose(pos, quat, label, orientation_hold=hold, **go_to)


# The push-open's free moves run blended (one cuRobo motion through the checked plans' joints) in these two groups:
# off the handle (run exactly as checked, the open fingers round the bar, GRASPED_GAINS), then up, over and down
# inside the door; the push on its own (GRASPED_GAINS: it is the only move here that meets the door); then back from
# the door to home (12-08, the user: blend them all).
# The blended groups run in the driver's POSITION control, as the view and line-up moves do, not under GRASPED_GAINS:
# 12-08 18:40, under them (kq 400, the driver's most; damping ratio 1.5) and with the push in the first blend, the
# hand passed 8 cm short of the point above the door and 3 cm below the stop inside it, came down on the door and the
# driver stopped it on contact. 17:08, same stiffness at ratio 1.0 with a stop after up and back: within 1.4 cm; the
# twin, whose arm follows its plan: 2 cm. Under joint impedance the arm lags its plan with speed (abra 10-29: the
# stiffest profile kept to a path only at 0.3 x; position control at full speed, within 0.6 deg), and at ratio 1.0
# J6 ran 3-5 deg past each fast turn on the way back
PUSH_BLENDED = (
    ("up and back", "over the door", "down inside the door"),
    ("back off the door", "back up", "back over the door"),
)
PUSH_BLEND = True  # False: PUSH_BLENDED's moves one by one as their checked plans, a stop between them
PUSH_OVER_SPEED_SCALE = 0.6  # the way in (up, over, down inside the door) at this x the free moves' speed (12-08,
#   the user: slower)
PUSH_OVER_BLEND_M = 0.03  # ... passing its two corners this close, not PUSH_BLEND_M (12-08, the user: slightly
#   more). Rounding the corner over the inside of the door by 3 cm, the hand starts down ~7 cm before it, about where
#   its middle clears the door's inner face (PUSH_BEHIND_DOOR_M). 12-03, 5 cm over the top and 5 cm behind the door,
#   the hand hit the door's top edge dropping in
HOME_PRESET = "home"  # the open ends at this preset of the driver's (return_home), where the other tasks end
HOME_JOINTS = None  # ... its joints (rad), read by the node from the robot's arm_presets.yaml: the way back from the
#   door goes on to them in the same blended motion (12-08, the user: straight home, not stopping at the view pose).
#   None: the way back ends over the door and return_home's go_to_preset takes it from there
RETURNED_HOME = None  # whether the last open ended at HOME_PRESET, or None: it didn't get as far as going there


def _settled_off(ai, q):
    """How far (deg, the worst joint) the arm is from joints `q` once it has settled there: waits up to PUSH_SETTLE_S
    for it to come within PUSH_SETTLE_DEG, or to stop where it is (PUSH_STILL_DEG, PUSH_STILL_S). 12-03: a checked
    move ends when its trajectory's time is up, and under the push's compliant gains at 0.75x the arm was still
    catching up (31 deg/s, 4.4 deg short) when the next one began."""
    t0 = time.time()
    was, since = np.asarray(ai.raw_joints(), dtype=float), t0
    while True:
        now, at = time.time(), np.asarray(ai.raw_joints(), dtype=float)
        off = float(np.degrees(np.max(np.abs(short_delta(at, q)))))
        if np.degrees(np.max(np.abs(at - was))) > PUSH_STILL_DEG:
            was, since = at, now
        if off <= PUSH_SETTLE_DEG or now - t0 >= PUSH_SETTLE_S or now - since >= PUSH_STILL_S:
            return off
        time.sleep(0.02)


def _run_push_exact(ai, P, label, pl, speed, held):
    """One push-open move EXACTLY as _plan_push_open checked it (dc.run_checked_plan); planned and checked afresh from
    where the arm is (dc.checked_pose_move) if it isn't at the checked start (PUSH_AT_START_DEG). Raises Refused."""
    off = _settled_off(ai, np.asarray(pl.q, dtype=float)[0])
    say(f"push-open: {label} ...")
    if off <= PUSH_AT_START_DEG:
        ok = dc.run_checked_plan(ai, pl, f"push-open: {label}", speed, held)
    else:
        say(f"  push-open: {label}: the arm is {off:.1f} deg from the checked start -- planned again from here")
        moves = {lb: (pos, quat, hold, keep) for lb, pos, quat, hold, keep in _push_moves(P)}
        pos, quat, hold, keep = moves[label]
        ok = dc.checked_pose_move(ai, pos, quat, f"push-open: {label}", hold, speed, held, keep, PUSH_MAX_JOINT_DEG)
    if not ok:
        raise Refused(f"push-open: '{label}' stopped ({getattr(ai, 'last_error', '')}) -- the arm holds where it is.")


def _way_home(ai, start):
    """cuRobo's legs from joints `start` to HOME_JOINTS, each checked as a free move, with the open door in its world
    (_door_boxes): straight there, else by the fixed view pose. 12-08 in the twin: from over the door with J5 at -178
    deg the planner took home's J5 (3.5) the turn nearest the start, -356.5, inside its limit margin
    (GOAL_IN_LIMIT_MARGIN, go_to_preset the same) -- the view pose's J5 is between the two. ([Plan], why not)."""
    routes = [[HOME_JOINTS]]
    if VIEW_JOINTS_DEG is not None:
        routes.append([np.radians(VIEW_JOINTS_DEG), HOME_JOINTS])
    whys = []
    with dc.door_in_curobo(ai, _door_boxes(), f"to '{HOME_PRESET}'") as inside:
        if not inside:
            return [], "the door is not in cuRobo's world"
        for route in routes:
            q, legs = start, []
            for goal in route:
                pl, why = dc.free_move_problem(ai, q, goal, keep_shape=False)
                if why:
                    whys.append(why)
                    break
                legs.append(pl)
                q = np.asarray(pl.q, dtype=float)[-1]
            else:
                if len(route) > 1:
                    say(f"push-open: to '{HOME_PRESET}' by the view pose ({whys[0]})")
                return legs, ""
    return [], "; by the view pose: ".join(whys)


def _blend_legs(P, plans, labels, speeds, blend_m):
    """The checked plans `labels` as self.arm.blend takes them: (legs, each junction's radius, speeds, holds, the
    quats held), each leg at its own speed (`speeds` {label: speed_scale}) and keeping the hold it was planned
    with."""
    by = dict(plans)
    moves = {lb: (quat, hold) for lb, _, quat, hold, _ in _push_moves(P)}
    return (
        [by[lb] for lb in labels],
        [blend_m] * (len(labels) - 1),
        [speeds.get(lb) or rammp_arm.GO_TO_SPEED_SCALE for lb in labels],
        [moves[lb][1] for lb in labels],
        [moves[lb][0] for lb in labels],
    )


def _ask_blend(ai, legs, radius, sp, holds, quats):
    """The planner's one motion through `legs` (self.arm.blend: nothing moves): (it, "") or (None, why it isn't
    run). Its corners are the blend's own samples: the floor, as each plan it joins was checked."""
    bl = ai.blend(legs, radius, speed_scale=sp, hold=holds, hold_orientation=quats)
    if not bl.success:
        return None, f"no blend: {bl.message}"
    low = dc.path_below_floor(np.asarray(bl.q, dtype=float))
    return (None, f"the blend takes the {low}") if low else (bl, "")


def _blend_ahead(ai, P, plans, labels, speeds, blend_m):
    """_run_push_blended's blend of `labels`, passing each junction within `blend_m`, asked of the planner in a thread
    while the move before them runs: the plans were checked before the grasp, so it needs nothing from the arm
    (self.arm may be called from any thread during an action). 12-08: the arm stood 0.9 s after backing off the
    handle while it was asked. Returns wait(): blocks until the planner has answered, re-raises what the call raised
    (Cancelled), returns _ask_blend's answer. None where nothing is asked (PUSH_BLEND off, no blend in this arm
    interface)."""
    if not PUSH_BLEND or not hasattr(ai, "blend"):
        return None
    out = {}

    def run():
        try:
            out["got"] = _ask_blend(ai, *_blend_legs(P, plans, labels, speeds, blend_m))
        except BaseException as e:  # noqa: BLE001 -- handed to wait(), which re-raises it in the caller's thread
            out["error"] = e

    t = threading.Thread(target=run, name=f"blend: {', '.join(labels)}", daemon=True)
    t.start()

    def wait():
        t.join()
        if "error" in out:
            raise out["error"]
        return out["got"]

    return wait


def _run_push_blended(ai, P, plans, labels, speeds, held, home=False, ahead=None, only_home=False):
    """The checked plans `labels` (in order) as ONE motion: self.arm.blend joins them (one planner call), each leg at
    its own speed (`speeds` {label: speed_scale}) and keeping the hold it was planned with, passing each junction
    within PUSH_BLEND_M; `home` (with HOME_JOINTS): the way home (_way_home) after them, in the same motion. `ahead`
    (not with `home`): _blend_ahead's wait() for these plans, asked with its own radius while the move before them
    ran. The blend's corners are collision-checked by the planner; the result runs exactly. If it can't be blended
    (PUSH_BLEND off, the arm not at the first plan's start, no blend, a blend under the floor), the plans run one by
    one, the way home's too while the arm is at their start (PUSH_AT_START_DEG). Where the way home can't be planned
    or isn't run, it is left to return_home's go_to_preset -- or, with `only_home`, nothing moves and False is
    returned where there is no way home from these plans' end. 12-03: blending through every 4th checked waypoint had
    the driver plan 27 legs, each at cuRobo's minimum duration (over, down and push 39 s). Returns True; raises
    Refused."""
    by = dict(plans)
    legs, radius, sp, holds, quats = _blend_legs(P, plans, labels, speeds, PUSH_BLEND_M)
    name, way = ", ".join(labels), []
    why = "PUSH_BLEND off" if not PUSH_BLEND else "" if hasattr(ai, "blend") else "no blend in this arm interface"
    bl = None
    if ahead is not None:
        bl, why = ahead()
    if home and HOME_JOINTS is not None:
        way, home_why = _way_home(ai, np.asarray(legs[-1].q, dtype=float)[-1])
        for pl in way:
            legs.append(pl)
            sp.append(rammp_arm.GO_TO_SPEED_SCALE)
            holds.append(HOLD_NONE)
            quats.append(None)
            radius.append(PUSH_BLEND_M)
        if way:
            name += f", to '{HOME_PRESET}'"
        elif not only_home:
            say(f"push-open: to '{HOME_PRESET}': {home_why} -- left to go_to_preset")
        else:
            say(f"push-open: no way to '{HOME_PRESET}' straight from {labels[-1]} ({home_why})")
    if only_home and not way:
        return False
    if not why:
        off = _settled_off(ai, np.asarray(legs[0].q, dtype=float)[0])
        why = f"the arm is {off:.1f} deg from the first plan's start" if off > PUSH_AT_START_DEG else ""
    if not why and bl is None:
        bl, why = _ask_blend(ai, legs, radius, sp, holds, quats)
    if not why:
        corners = ", ".join(f"{c * 100:.1f}" for c in np.asarray(bl.corner_m, dtype=float))
        say(f"push-open: {name} -- one blended motion through {len(legs)} checked plans (corners {corners} cm)")
        if not dc.run_checked_plan(ai, bl, f"push-open: {name}", 1.0, held):
            raise Refused(f"push-open: {name} stopped ({getattr(ai, 'last_error', '')}) -- the arm holds where it is.")
    else:
        say(f"push-open: {', '.join(labels)} not blended ({why}) -- one checked move at a time")
        for lb in labels:
            _run_push_exact(ai, P, lb, by[lb], speeds.get(lb), held)
        for pl in way:
            if _settled_off(ai, np.asarray(pl.q, dtype=float)[0]) > PUSH_AT_START_DEG:
                break  # not where it was planned from: return_home's go_to_preset from here
            if not dc.run_checked_plan(ai, pl, f"push-open: to '{HOME_PRESET}'", None, held):
                why = getattr(ai, "last_error", "")
                raise Refused(f"push-open: to '{HOME_PRESET}' stopped ({why}) -- the arm holds where it is.")
    return True


def _run_push_plans(ai, P, plans, gains, on_release, on_pushed=None):
    """The push-open's moves as _plan_push_open checked them, in order: open the gripper, back off the handle
    (exact, GRASPED_GAINS), then PUSH_BLENDED's first motion in position control -- up and back, over the door, down
    inside it, at PUSH_OVER_SPEED_SCALE, its blend asked of the planner while the hand backs off the handle (12-08,
    the user: less waiting), the gripper closing meanwhile (a narrower hand round the door: closed ~1 s into the up
    and back, 12-08) --, the push (exact, GRASPED_GAINS, at its own speed), then, in position control, back off the
    door and, with HOME_JOINTS, straight on home; where there is no way home from there, PUSH_BLENDED's second
    motion -- back off the door, up, back over it -- and home from there. Saves the door's new opening and calls
    `on_pushed()` once the door is pushed, before the way back; returns True."""
    by = dict(plans)
    held = shared.GRASPED_GAINS if gains is not None else None
    push_speed = rammp_arm.GO_TO_SPEED_SCALE * PUSH_OPEN_SPEED_SCALE
    over = dict.fromkeys(PUSH_BLENDED[0], rammp_arm.GO_TO_SPEED_SCALE * PUSH_OVER_SPEED_SCALE)
    say("opening the gripper ...")
    # back as soon as the fingers are clear of the handle (they go on opening): no wait for them to stop
    if not ai.gripper(0.0, open_threshold=PUSH_RELEASE_CLEAR):
        say(f"  the gripper is not open past {PUSH_RELEASE_CLEAR:g} yet -- going on, as before")
    if on_release is not None:
        on_release()
    ahead = _blend_ahead(ai, P, plans, PUSH_BLENDED[0], over, PUSH_OVER_BLEND_M)
    gripper_done = None
    try:
        _run_push_exact(ai, P, "back off the handle", by["back off the handle"], None, held)
        gripper_done = dc.gripper_on_the_move(ai, 1.0, "push-open: a narrower hand round the door")
        _run_push_blended(ai, P, plans, PUSH_BLENDED[0], over, None, ahead=ahead)
    except BaseException:
        for wait in (ahead, gripper_done):
            try:  # never left running; the move's own error is the one raised
                if wait is not None:
                    wait()
            except BaseException:  # noqa: BLE001
                pass
        raise
    gripper_done()
    _run_push_exact(ai, P, "push open", by["push open"], push_speed, held)
    save_door_geometry(door_open_deg=_pushed_open_deg(P))
    say(f"door file: open {_pushed_open_deg(P):.0f} deg after the push (taken, not measured)")
    if on_pushed is not None:
        on_pushed()
    # 12-08, the user: back off the door and straight home, not up and back over the door first -- where cuRobo has a
    # way home from there; else back the way it came, then home
    if HOME_JOINTS is None:
        say(f"push-open: no '{HOME_PRESET}' joints (arm_presets' presets.home not found) -- back over the door first")
    if not _run_push_blended(ai, P, plans, PUSH_BLENDED[1][:1], {}, None, home=True, only_home=True):
        _run_push_blended(ai, P, plans, PUSH_BLENDED[1], {}, None, home=True)
    return True


def push_open(ai, execute, on_release=None, on_pushed=None):
    """After the swing: let go of the handle and push the door further open (see the module's step 4), all cuRobo.
    `on_release()`: called once the gripper has let go; `on_pushed()`: once the door is pushed open and its new
    opening saved to the door file -- before the way back, which a stop may cut short. Returns True when the push
    finished (or the dry run passed); raises Refused."""
    say("\n===== release + push further open =====")
    if not execute:
        say("  (asked of cuRobo above from the planned swing's end -- see the chosen tilt's line; asked again from the")
        say("   real one)")
        return True
    door = json.loads(dc.DOOR_FILE.read_text())
    st = ai.get_state()
    start = ai.raw_joints() if hasattr(ai, "raw_joints") else st["position"]
    cand = (shared.LAST_PLAN or {}).get("plan")
    P, plans, why = _push_plans_after_swing(ai, door, list(st["ee_pos"]), start, cand)
    if why:
        raise Refused(f"{why} from where the swing ended -- still holding the handle.")
    say(f"push-open: {P.how}; every move checked before letting go")
    gains = shared.grasped_impedance()
    if hasattr(ai, "execute_joint_trajectory") and hasattr(ai, "raw_joints"):
        return _run_push_plans(ai, P, plans, gains, on_release, on_pushed)
    go_to = {} if gains is None else dict(control_mode=IMPEDANCE_MODE, gains=shared.GRASPED_GAINS)
    say("opening the gripper ...")
    ai.gripper(0.0)
    time.sleep(0.5)
    if on_release is not None:
        on_release()
    # straight back off the handle, level, the hand held as it gripped: the open fingers slide off the bar
    say(f"push-open: back {PUSH_BACK_M * 100:.0f} cm off the handle (cuRobo, the hand held) ...")
    if not _pose_move(ai, P.back, P.grip, "push-open: back off the handle", HOLD_FIXED, held=gains is not None):
        raise Refused(f"push-open: backing off the handle stopped ({getattr(ai, 'last_error', '')}) -- the arm holds.")
    # up and back (the hand turning down) on its own, then close the gripper -- a narrower hand to take round the
    # door (11-02) -- then over the door, down behind it, the push: ONE cuRobo motion, stitched (go_to_ee_poses),
    # passing the corner above the door within PUSH_BLEND_M (none after: the push starts where it should), the hand
    # held, the push at its own speed
    (up_label, up_pos, up_hold), *legs = _push_legs(P)
    say(f"push-open: {up_label} (cuRobo) ...")
    # the hand turns from gripping to pointing down here: the wrist may turn far (no shape cap)
    if not _pose_move(ai, up_pos, P.down, f"push-open: {up_label}", up_hold, held=gains is not None, keep_shape=False):
        raise Refused(
            f"push-open: '{up_label}' stopped ({getattr(ai, 'last_error', '')}) -- the arm holds where it is."
        )
    say("closing the gripper (a narrower hand round the door) ...")
    ai.gripper(1.0)
    time.sleep(0.8)
    push_speed = rammp_arm.GO_TO_SPEED_SCALE * PUSH_OPEN_SPEED_SCALE
    targets = [
        PoseTarget(
            tuple(pos),
            tuple(P.down),
            hold,
            PUSH_BLEND_M if k == 0 else 0.0,
            push_speed if label == "push open" else None,
        )
        for k, (label, pos, hold) in enumerate(legs)
    ]
    say(f"push-open: {', '.join(label for label, _, _ in legs)} (cuRobo, one stitched motion) ...")
    if hasattr(ai, "execute_joint_trajectory") and hasattr(ai, "raw_joints"):  # one checked move per leg (11-10)
        for label, pos, hold in legs:
            speed = push_speed if label == "push open" else None
            if not _pose_move(ai, pos, P.down, f"push-open: {label}", hold, speed, held=gains is not None):
                raise Refused(f"push-open: '{label}' stopped -- the arm holds where it is.")
    elif not ai.go_to_ee_poses(targets, "push-open: over, down, push", **go_to):
        why = getattr(ai, "last_error", "")
        raise Refused(f"push-open: over, down, push stopped ({why}) -- the arm holds where it is.")
    # back the way it came, off the door and over it, so the arm can go home from there
    back = _back_legs(P)
    if hasattr(ai, "execute_joint_trajectory") and hasattr(ai, "raw_joints"):  # one checked move per leg (11-10)
        ok, why, unmoved = False, "", True
    else:
        ok, why, unmoved = _stitched(ai, P, back, "back the way it came", go_to)
    if not ok and not unmoved:
        raise Refused(f"push-open: back the way it came stopped ({why}) -- the arm holds where it is.")
    if not ok:
        say("push-open: cuRobo can't stitch them here -- back one move at a time")
        for label, pos, hold in back:
            say(f"push-open: {label} (cuRobo) ...")
            if not _pose_move(ai, pos, P.down, f"push-open: {label}", hold, held=gains is not None):
                raise Refused(
                    f"push-open: '{label}' stopped ({getattr(ai, 'last_error', '')}) -- the arm holds where it is."
                )
    # the door's new opening, for the close: taken as square to the arm -- the push stops at the hinge's y
    save_door_geometry(door_open_deg=_pushed_open_deg(P))
    say(f"door file: open {_pushed_open_deg(P):.0f} deg after the push (taken, not measured)")
    if on_pushed is not None:
        on_pushed()
    return True


def _door_boxes():
    """The door and the microwave's body as the door file has them (after the push: open), and the wall beside the
    microwave (close_door.wall_box), for cuRobo's world."""
    from . import close_door  # (it imports this module where it uses it)

    door = json.loads(dc.DOOR_FILE.read_text())
    at = DoorFrame(door, float(door.get("open_sign", 1.0))).bodies_point(float(door["door_open_deg"]))
    return [*dc.door_model_boxes(door, at)[0], ("wall", *close_door.wall_box(close_door.door_frame(door)))]


def return_home(ai):
    """After the push-open: to the driver's HOME_PRESET, cuRobo's plan run by the driver (go_to_preset), from where
    the push-open ends: home itself when its way back went on there (HOME_JOINTS; the driver then holds the arm
    without planning), else over the door. The driver runs that plan unseen, so the open door and the microwave's body
    (the door file's, as the push left it) are in cuRobo's world for it (dc.door_in_curobo); without them the arm
    stays where it is. Its world has no table. The door is open either way: a return that is refused or stops short is
    said and kept in RETURNED_HOME, and the arm holds where it stopped. Returns whether it got there."""
    global RETURNED_HOME
    say(f"\nto the '{HOME_PRESET}' preset ...")
    with dc.door_in_curobo(ai, _door_boxes(), f"to '{HOME_PRESET}'") as inside:
        RETURNED_HOME = bool(inside and ai.go_to_preset(HOME_PRESET))
    if not RETURNED_HOME:
        why = getattr(ai, "last_error", "") if inside else "the door is not in cuRobo's world"
        say(f"  did not reach '{HOME_PRESET}' ({why}) -- the door is open, the arm holds")
    return RETURNED_HOME


def run(
    ai,
    execute,
    swing_deg=None,
    push=True,
    speed=1.0,
    log_args=None,
    view_only=False,
    on_hold=None,
    mock=False,
    before_grasp=None,
    on_opened=None,
):
    """The open task as the node runs it (was door_task.py `open`): to the view pose, grasp + swing, then
    (`push`) let go, push the door further open and return home (return_home; RETURNED_HOME says whether it got
    there), all logged to RUNS_DIR/<time>_open (RunLog), with what the
    node logs in its console.log and (recording.BAG) a rosbag in its bag/. `speed` (0..1] scales every arm motion
    for this run only. `view_only`: stop at the view pose. `before_grasp()` before the gripper closes on the
    handle (the open's first contact with the door); `on_hold(True)` once the gripper
    closes on the handle, `on_hold(False)` once the push-open has let go of it; `on_opened()` once the push-open
    has finished, before the return home (a stop on the way home leaves the door open all the same). `mock`: the
    wrist/scene cameras' detections swapped for MOCK_* geometry -- the view pose, grasp, swing and push-open all
    still plan and run (ai.*, make_sim()) exactly as a real run would. Returns True when it finished
    (or the dry run passed); raises Refused."""
    import rammp_arm

    global RETURNED_HOME
    RETURNED_HOME = None
    saved = (rammp_arm.CART_SPEED, rammp_arm.JOINT_SPEED, rammp_arm.GO_TO_SPEED_SCALE)
    rammp_arm.CART_SPEED *= speed
    rammp_arm.JOINT_SPEED *= speed
    rammp_arm.GO_TO_SPEED_SCALE = max(0.01, rammp_arm.GO_TO_SPEED_SCALE * speed)
    log = RunLog("open", log_args or {}, ai)
    recording.set_console(log.dir / "console.log" if dc.DEBUG_FILES else None)
    recording.to_console("INFO", f"run log: {log.dir}")
    bag = recording.start_bag(log.dir)
    ok, error = False, None
    shared.LAST_DETECTION = None  # open_task sets it once it has detected the door
    try:
        log.frame("run_start")
        swing = swing_deg or (PUSH_OPEN_SWING_DEG if push else SWING_MAX_TRY_DEG)
        say("\n===== OPEN: grasp + swing =====")
        on_grasp = partial(on_hold, True) if on_hold else None
        shared.LAST_PLAN = None  # open_task sets it once it has a plan
        ok = open_task(
            ai,
            execute,
            swing,
            view_only=view_only,
            push=push and not view_only,
            on_grasp=on_grasp,
            mock=mock,
            before_grasp=before_grasp,
        )
        if ok and VIEW_STOP:  # ended at the view pose: no grasp, swing or push-open was planned or checked
            log.event("open", ok=ok, stopped_at_view_pose=VIEW_STOP)
            say(f"\nSTOPPED AT THE VIEW POSE ({VIEW_STOP}) -- nothing past it was planned or checked")
            return ok
        if not ok:
            say("swing did not finish -- stopping (still holding the handle).")
        elif push and not view_only:
            ok = push_open(ai, execute, partial(on_hold, False) if on_hold else None, on_opened)
            if ok and execute:
                return_home(ai)
        log.event("open", ok=ok, returned_home=RETURNED_HOME)
        if ok and not execute and not view_only and dc.DEBUG_FILES:  # the run dir exists only with debug files on
            _save_plan(ai, log.dir, push)
        say(f"\nOPEN {'OK' if ok else 'STOPPED'}{'' if execute else ' (dry run)'}")
        return ok
    except BaseException as e:
        error = e
        log.event("stopped", error=repr(e))
        recording.to_console("ERROR", f"stopped: {e!r}")
        raise
    finally:
        seen = shared.LAST_DETECTION
        if seen is not None:  # where the chair stood, from this open's detection
            hinge = None if seen["hinge"] is None else [round(float(v), 4) for v in seen["hinge"]]
            placement.record(log, "open", seen["handle"], seen["normal"], "detected", ok, error, hinge_in_base=hinge)
        log.close(ok)
        recording.stop_bag(bag)
        recording.set_console(None)
        rammp_arm.CART_SPEED, rammp_arm.JOINT_SPEED, rammp_arm.GO_TO_SPEED_SCALE = saved


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--execute", action="store_true", help="command the arm; omit for a dry run")
    a.add_argument(
        "--swing-deg",
        type=int,
        default=None,
        help=f"largest swing to try (deg; default {PUSH_OPEN_SWING_DEG} with the push-open, where the demo "
        f"starts, else {SWING_MAX_TRY_DEG})",
    )
    a.add_argument("--no-push-open", action="store_true", help="stop after the swing, still holding the handle")
    a.add_argument(
        "--release",
        action="store_true",
        help="after a --no-push-open swing: open the gripper, back off the handle, park",
    )
    args = a.parse_args()
    swing = args.swing_deg or (SWING_MAX_TRY_DEG if args.no_push_open else PUSH_OPEN_SWING_DEG)
    min_swing = SWING_MIN_DEG
    import rammp_arm

    from .perception import WristCamera

    configure(constants.BENCH_DATA_DIR)
    ai = rammp_arm.RammpArm()
    dc.set_camera(
        WristCamera(
            ai.node,
            "/wrist_camera/color/image_raw",
            "/wrist_camera/color/camera_info",
            "/wrist_camera/depth/image_rect_raw",
            rammp_arm.FRAME,
        )
    )
    set_scene_camera(
        WristCamera(
            ai.node,
            "/scene_camera/color/image_raw",
            "/scene_camera/color/camera_info",
            "/scene_camera/depth/image_rect_raw",
            rammp_arm.FRAME,
            box_class="microwave",
            box2d_topic="/perception/object_detections",
        )
    )
    try:
        _run(ai, args, swing, min_swing)
    except Refused as e:
        sys.exit(str(e))
    finally:
        ai.close()


def _run(ai, args, swing, min_swing):
    if args.release:
        release_and_back_off(ai, BACK_OFF_M, args.execute, pre_park_x=PRE_PARK_X, curobo=shared.CUROBO_PATHS)
    elif open_task(ai, args.execute, swing, min_swing) and not args.no_push_open and not VIEW_STOP:
        push_open(ai, args.execute)


if __name__ == "__main__":
    main()
