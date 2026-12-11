"""The push-open, the open's default: after the PUSH_OPEN_PULL_DEG pull, stopped there, and the release (the gripper
opened with the hand still), off the handle, round the door's free edge, and the door pushed to the checked final
angle with the side of the hand. The wheelchair moves first if needed.

The motion (planning.py), planned with the open before anything moves and again from where the release leaves the arm:
1. Straight back off the handle BACK_OFF_M (local IK; the door with a window round the hand in cuRobo's check).
2. Round the open door to the push start (cuRobo; door, handle, cabinet in its world): in behind the door,
   PUSH_OPEN_GAP_M off its inner face, the hand turned PARALLEL to the door (fingers along it toward the hinge, rolled
   so its flat side faces it) and PUSH_OPEN_DZ_M off the handle's height. cuRobo finds the way round the free edge;
   only if it finds none is it given one point, PUSH_OPEN_EDGE_CLEAR_M past the edge.
3. ONE leg (local IK, checked against the cabinet: it pushes the door): onto the inner face until the side of the
   hand is PUSH_OPEN_PRELOAD_M past touching it (the real hand's size, HAND_BOX_TOOL_M), round with the door to
   the checked final angle, the hand held in the door's frame, then PUSH_OPEN_AWAY_M straight off it.
   Then, in the same leg (no stop, the hand turning the short way), to in front of the middle of the fridge, facing
   into it, upright (finish_pose), the hand's real box PUSH_OPEN_FINISH_CLEAR_M clear of the open door and its handle
   all the way. The hand placements are tried for that first (plan_finished_push); if none plans, the push-open ends
   at the step-off.
A few hand placements are tried in order (PUSH_OPEN_AT_M x PUSH_OPEN_APPROACH_DEG x tool y up/down); the first whose
whole motion plans.

If none plans with the wheelchair where it is, the smallest move of CHAIR_MOVES_M after which one does (+ back,
- forward): the back-off runs alone, the hand waits while the chair moves (the push start's route is planned
from there against the door at CHAIR_MOVE_STEPS points along the move), and the rest is planned again against the door
where it really is. Without drive_base the goal ends there, asking for the move (NEXT_STEP); an open goal with
chair_moved then pushes (push_after_chair_move).
"""

import copy
import threading
import time
from contextvars import copy_context
from dataclasses import replace

import numpy as np
import rammp_arm
from capability_engine import ArmError
from capability_engine.driver_state import GoalRejected, StateTimeout
from scipy.spatial.transform import Rotation as R

from fridge_hook._door import timing
from fridge_hook._door.common import DoorFrame, Refused, save_door_geometry, say

from . import constants as F
from . import planning as pl
from . import side_grasp as S
from .close_door import _box_gap, _hand_points, move_chair
from .door_sweep import DoorSweep, SweepBlocked, bay_blocker, check_fixed, push_minimum
from .motion import load_door, opened, shifted
from .world import FridgeModel, hand_reach

RELEASE_CLEARANCE_M = 0.05

NEXT_STEP = ""  # what the person does next, said where the goal was sent (the node reads it): the wheelchair move
FINAL_ANGLE_DEG = None  # target of a successful planned or completed push
NEXT_MOVE = 0.0  # ... and that move (m, + back), for the UI's prompt; 0: none asked for

# WS11-PLAN1: three options that cut the planning of the push, all off unless the node sets them (configure_planning).
PUSH_FIRST = None  # open_push_first: the hand placement (u m from the hinge, approach deg, tool y up +1 / down -1)
# planned first, ending at the step-off (no search for the finish in front of the fridge); the usual search follows
# only if it does not plan
RELEASE_REPLAN = "search"  # open_release_replan: "same" plans the placement the checked plan used first when the
# push is planned again after the release, and backs the hand off the handle if nothing plans
PLAN_DURING_PULL = False  # open_plan_during_pull (needs open_push_first): before motion only the release and the
# straight back-off are planned and checked; the push is planned while the pull runs (PullAhead)
RELEASE_REUSE_M = F.PUSH_RELEASE_REUSE_M  # open_release_reuse_m: the checked plan is run after the release with the
# door's hinge and free edge up to this far from where it was planned. Beyond the built-in PUSH_RELEASE_REUSE_M its
# free-space legs (off the handle, round the door) are first checked again against the door as measured (recheck)
PUSH_POINT_DEG = float(F.PUSH_OPEN_POINT_DEG)  # open_push_point_deg: the push leg's poses, and the door worlds each
# step is checked against, every this much door (2 as built; up to 6: fewer, coarser checks of the same arc)
REPLAN_WHILE_RELEASING = False  # open_replan_while_releasing (needs open_plan_during_pull): PullAhead.measured
# open_hook_hold_before_release: before a hook's jaws open, the arm is held at its MEASURED joints in position control
# (hold_measured), so the wrist does not go back to the planned stop when the bar lets it go
HOLD_BEFORE_RELEASE = False
HOLD_S = 0.10  # the hold's trajectory: the measured joints at 0 and again at this time, in position control
HOLD_FRESH_S = 0.1  # ... sent only from a joint reading no older than this
HOLD_STILL_DEG_S = 3.0  # ... and with no joint faster than this (the twin's arm against a stopped door: 0.12 deg/s)
HOLD_CONFIRM_DEG = 0.2  # ... and confirmed when the arm ends this close to them (ten times the twin's measured error)
RELEASE_REPLAN_MODES = ("search", "same")
# After the jaws let a held bar go the arm keeps moving: the wrist unloads (2026-12-10 03:48: J5 4.7 deg over 1.2 s,
# still 1.8 deg/s when the back-off was planned from it, and 1.3 deg off by the time it was sent: refused; the other 7
# back-offs that night moved 0.4-1.2 deg in the 0.4-0.6 s after the release). What is planned after a release starts
# from the arm once it is still: no joint more than SETTLE_DEG over SETTLE_WINDOW_S ...
SETTLE_DEG = 0.1
SETTLE_WINDOW_S = 0.2
SETTLE_MAX_S = 2.0  # ... or after this long (a plan from an arm still moving is then refused by the start check)
SETTLE_POLL_S = 0.02


def configure_planning(
    push_first=(),
    release_replan="search",
    plan_during_pull=False,
    release_reuse_m=None,
    push_point_deg=None,
    replan_while_releasing=False,
):
    global PUSH_FIRST, RELEASE_REPLAN, PLAN_DURING_PULL, RELEASE_REUSE_M, PUSH_POINT_DEG, REPLAN_WHILE_RELEASING
    if replan_while_releasing and not plan_during_pull:
        raise ValueError("open_replan_while_releasing needs open_plan_during_pull")
    REPLAN_WHILE_RELEASING = bool(replan_while_releasing)
    point = float(F.PUSH_OPEN_POINT_DEG if push_point_deg is None else push_point_deg)
    if not F.PUSH_OPEN_POINT_DEG <= point <= 6.0:
        raise ValueError(f"open_push_point_deg must be from {F.PUSH_OPEN_POINT_DEG:g} (as built) to 6 deg")
    PUSH_POINT_DEG = point
    reuse = F.PUSH_RELEASE_REUSE_M if release_reuse_m is None else float(release_reuse_m)
    if reuse != F.PUSH_RELEASE_REUSE_M:
        raise ValueError(f"open_release_reuse_m must be {F.PUSH_RELEASE_REUSE_M:g} m until the push is revalidated")
    RELEASE_REUSE_M = reuse
    push_first = tuple(float(v) for v in push_first or ())
    if push_first and (len(push_first) != 3 or abs(push_first[2]) != 1.0):
        raise ValueError("open_push_first must be empty or [m from the hinge, approach deg, tool y up 1 or down -1]")
    if release_replan not in RELEASE_REPLAN_MODES:
        raise ValueError(f"open_release_replan must be one of {', '.join(RELEASE_REPLAN_MODES)}")
    if plan_during_pull and not push_first:
        raise ValueError("open_plan_during_pull needs open_push_first: a push known to plan from this park")
    PUSH_FIRST, RELEASE_REPLAN, PLAN_DURING_PULL = push_first or None, release_replan, bool(plan_during_pull)


def pull_angles(requested):
    """Prefer the largest default side pull that admits a push handoff."""
    return (requested,) + tuple(angle for angle in (50, 40, 30) if angle < requested)


def hand_quat(df, deg, approach_deg, y_up):
    """The hand behind the door open `deg`: approach level, `approach_deg` off "along the door toward the hinge"
    toward "into the cabinet"; tool y up/down (`y_up` +-1); then rolled PUSH_OPEN_ROLL_DEG about the approach."""
    e2, n2 = df._rot(deg) @ df.e, df._rot(deg) @ df.n
    a = np.radians(approach_deg)
    z = np.r_[-(np.cos(a) * e2 + np.sin(a) * n2), 0.0]
    y = np.array([0.0, 0.0, y_up])
    return (
        R.from_matrix(np.column_stack([np.cross(y, z), y, z])) * R.from_euler("z", F.PUSH_OPEN_ROLL_DEG, degrees=True)
    ).as_quat()


def facing_fridge(df, y_up):
    """Approach along the closed door's inward normal (into the fridge), tool y up (+1, upright -- as the grasp) or
    down (-1)."""
    fwd = -np.r_[df.n, 0.0]
    y = np.array([0.0, 0.0, y_up])
    return R.from_matrix(np.column_stack([np.cross(y, fwd), y, fwd])).as_quat()


def finish_pose(door, out=None):
    """Where the push-open ends: in front of the middle of the fridge's opening (PUSH_OPEN_FINISH_U of the door's width
    from the hinge, `out` -- default the first of PUSH_OPEN_FINISH_OUT_M -- out from the closed door's face, the door's
    mid-height), facing into the fridge, upright. (pos, quat)."""
    out = F.PUSH_OPEN_FINISH_OUT_M[0] if out is None else out
    df = DoorFrame(door, float(door.get("open_sign", 1.0)))
    lo, hi = (float(v) for v in door["door_z"])
    pos = df.pos(df.length * F.PUSH_OPEN_FINISH_U, df.t / 2 + out, 0.0, (lo + hi) / 2)
    return pos, facing_fridge(df, 1.0)


def back_off_goals(model, deg, pose, distance=None):
    """Off the handle from the tool pose `pose` (pos, quat) holding it, the door open `deg`: [back_off_goal]; for the
    side grasp then SIDE_BACK_OUT_M out from the door's face (its back-off leaves the hand alongside the door, inside
    cuRobo's padding of it) and on to where the front grasp's back-off would have left the hand."""
    back = back_off_goal(model, deg, pose, distance)
    if F.GRASP != "side":
        return [back]
    # out: cuRobo's own path (free space), not a straight line, and the hand turned about vertical toward the way the
    # arm reaches (side_grasp.unbend): after the side grasp's swing the wrist (J6) is near its limit, and a hand kept
    # turned along the door ends the move on it (11-10 sim: J6 114 of 119.7 deg, no plan could start from there)
    out = np.r_[model.df._rot(deg) @ model.df.n, 0.0]
    pos_out = back.pos + out * F.SIDE_BACK_OUT_M
    goals = [
        back,
        pl.free(
            pos_out,
            S.unbend(pos_out, back.quat),
            f"{F.SIDE_BACK_OUT_M * 100:.0f} cm out from the door",
            back.world,
            blend=0.03,
            world_label=back.world_label,
        ),
    ]
    # then (cuRobo, round the door and its handle) to where the front grasp's back-off would have left the hand -- in
    # front of the handle, facing the door, straight off it: the push-open (and what follows a full pull) go on from
    # there as they do after the front grasp. From the side grasp's own end the arm is in a configuration the push
    # can't follow (11-10 sim: J4 / J6 into their limits in every hand placement)
    front = model.door.get("front_hold")
    if front is not None:
        p, q = _swung(model.df, np.asarray(front[:3], float), np.asarray(front[3:7], float), deg)
        off = p - R.from_quat(q).as_matrix()[:, 2] * F.BACK_OFF_M
        goals.append(
            pl.free(
                off,
                q,
                "in front of the handle, as after a front grasp",
                model.full(deg),
                blend=0.03,
                world_label="the open door",
            )
        )
    return goals


def plan_back_off(planner, model, deg, pose, q, from_arm):
    """back_off_goals from the tool pose `pose` (joints `q`), planned: (goals, motion or None, why). From the measured
    arm (`from_arm`) with SIDE_BACK_OFF_MIN_M set, a back-off that ends in a joint's limit margin is tried shorter."""
    backs = back_off_goals(model, deg, pose)
    off, why = planner.motion(backs, q, start_pose=pose, from_arm=from_arm)
    if off is None and from_arm and F.GRASP == "side" and F.SIDE_BACK_OFF_MIN_M > 0 and "of its limit" in why:
        for shorter in np.arange(F.SIDE_BACK_OFF_M - 0.01, F.SIDE_BACK_OFF_MIN_M - 1e-9, -0.01):
            shorter_backs = back_off_goals(model, deg, pose, float(shorter))
            off, _ = planner.motion(shorter_backs, q, start_pose=pose, from_arm=from_arm)
            if off is not None:
                say(f"  {why}: backing {shorter * 100:.0f} cm off the handle instead")
                return shorter_backs, off, ""
    return backs, off, why


def _swung(df, pos, quat, deg):
    """Tool pose (pos, quat) on the closed door carried round the hinge with it, `deg` open."""
    rot = R.from_euler("z", df.sign * deg, degrees=True)
    return df.hinge + rot.apply(pos - df.hinge), (rot * R.from_quat(quat)).as_quat()


def back_off_goal(model, deg, pose, distance=None):
    """Straight back off the handle from the tool pose `pose` (pos, quat) holding it, the door open `deg`, along the
    hand's approach (the side grasp: SIDE_BACK_OFF_M or `distance`, against side_grasp.hold_world)."""
    pos, quat = np.asarray(pose[0], float), np.asarray(pose[1], float)
    approach = R.from_quat(quat).as_matrix()[:, 2]
    if F.GRASP == "side":  # back along the hand's own axis (the fingers' way off the bar, and away from the door
        # whatever the hand's turn on the bar: side_grasp.swing_poses' lag), only until the bar is past the fingertips
        distance = F.SIDE_BACK_OFF_M if distance is None else distance
        label = f"back {distance * 100:.0f} cm off the handle"
        return pl.line(
            pos - approach * distance,
            quat,
            label,
            S.hold_world(model, (deg,)),
            contact=False,
            blend=0.03,
            world_label="the door, the side grasp's window (face recessed)",
        )
    world = model.holding(
        (deg,),
        model.df.u_handle,
        float(model.door.get("handle_mid_z", model.door["closed_handle"][2])),
        F.HAND_WINDOW_U_M,
        F.HAND_WINDOW_Z_M,
    )
    return pl.line(
        pos - approach * F.BACK_OFF_M,
        quat,
        f"back {F.BACK_OFF_M * 100:.0f} cm off the handle",
        world,
        contact=False,
        blend=0.03,
        world_label="the door, hand window",
    )


def placements():
    """(u along the door from the hinge, fingers off along-the-door, tool y up/down) in the order tried."""
    return [(u, a, y) for u in F.PUSH_OPEN_AT_M for a in F.PUSH_OPEN_APPROACH_DEG for y in (1.0, -1.0)]


def push_goals(
    model,
    deg0,
    z_hold,
    placement,
    route_world,
    via_from=None,
    finish=None,
    *,
    end_deg=F.PUSH_OPEN_TO_DEG,
    edge_clearance=None,
):
    """The goals from the hand off the handle to the end of the push, for one hand placement: (optionally) a point past
    the free edge, the push start, onto the inner face, round with the door. `route_world`: what the route to the push
    start avoids. `via_from`: the back-off's tool position -- add the point past the free edge (its height and
    distance off the door). `finish` (pos, quat): after the step-off, on to there in the same leg."""
    u_push, approach_deg, y_up = placement
    df = model.df
    z_in = z_hold + F.PUSH_OPEN_DZ_M
    q_in = hand_quat(df, deg0, approach_deg, y_up)
    # the hand's side toward the inner face: how far the side of the hand reaches past the tool point toward the door
    side = hand_reach(q_in, np.r_[df._rot(deg0) @ df.n, 0.0], F.HAND_BOX_TOOL_M)
    v_push = -df.t / 2 - side + F.PUSH_OPEN_PRELOAD_M
    v_in = -(df.t / 2 + F.PUSH_OPEN_GAP_M)
    goals = []
    if via_from is not None:
        if edge_clearance is None:
            edge_clearance = F.PUSH_OPEN_EDGE_CLEAR_M
        d = df._rot(deg0).T @ (np.asarray(via_from[:2]) - df.hinge[:2])
        v_out = max(float(d @ df.n) - df.mid, F.AROUND_OUT_M)
        goals.append(
            pl.free(
                df.pos(df.length + edge_clearance, v_out, deg0, float(via_from[2])),
                q_in,
                f"past the free edge by {edge_clearance * 100:g} cm",
                route_world,
                blend=0.06,
                world_label="the open door",
            )
        )
    entry_u = u_push
    if model.door.get("cabinet_bay"):
        # Cross behind the free edge in the full world before moving inward.
        # The exact push point still sets the checked hand window.
        entry_u = max(entry_u, df.length + F.PUSH_OPEN_BAY_ENTRY_PAST_EDGE_M)
    goals.append(
        pl.free(
            df.pos(entry_u, v_in, deg0, z_in),
            q_in,
            "in behind the door",
            route_world,
            blend=0.02,
            world_label="the open door",
        )
    )
    # the push: ONE leg onto the inner face and round with the door (the hand held in the door's frame, a pose every
    # PUSH_OPEN_POINT_DEG) to exactly end_deg, where it comes to REST, still against the door: the door isn't
    # held. Slow down over the last PUSH_EASE_DEG to limit coast, independent of the requested speed.
    n = max(1, int(np.ceil((end_deg - deg0) / PUSH_POINT_DEG)))
    degs = [deg0] + [deg0 + (end_deg - deg0) * k / n for k in range(1, n + 1)]
    poses = [
        (df.pos(u_push, v_push, d, z_in), q_in if k == 0 else hand_quat(df, d, approach_deg, y_up))
        for k, d in enumerate(degs)
    ]
    worlds = {}
    for d in degs:
        if d not in worlds:  # each step against the door where it is then: its front panel, edges, inner part all but
            # round the hand
            worlds[d] = (
                f"the door at {d:.0f} deg (its front and edges; the hand's window left out)",
                model.pushed(d, u_push, z_in, *F.PUSH_DOOR_WINDOW_M, F.PUSH_DOOR_PANEL_M),
            )
    goals.append(
        pl.through(
            poses,
            f"onto the inner face, push to {end_deg:g} deg and stop there",
            model.cabinet(),
            caps=push_caps(degs),
            world_label="the cabinet (pushing)",
            segment_worlds=[worlds[d] for d in degs],
        )
    )
    # Move straight off the inner face from rest and optionally finish in front of the fridge.
    deg = float(end_deg)
    off = [(df.pos(u_push, v_push - F.PUSH_OPEN_AWAY_M, deg, z_in), hand_quat(df, deg, approach_deg, y_up))]
    label = f"{F.PUSH_OPEN_AWAY_M * 100:.0f} cm off the door"
    if finish is not None:
        off.append((np.asarray(finish[0], float), np.asarray(finish[1], float)))
        label += ", then in front of the fridge"
    goals.append(
        pl.through(
            off,
            label,
            model.cabinet(),
            world_label="the cabinet (off the door)",
            segment_worlds=[worlds[deg]] * len(off),
        )
    )
    return goals


def push_caps(degs):
    """The push leg's speed caps (fractions of planning.LOCAL_JOINT_SPEED) at the door angles `degs`: 1 until the last
    PUSH_EASE_DEG, then at most PUSH_END_JOINT_SPEED rad/s at the speed the run's contact legs get
    (planning.Planner.join scales a local leg by rammp_arm's joint and contact speeds, which the goal's `speed` has
    scaled already: this is planned inside the run). The leg ends at rest either way; this makes how slowly it gets
    there the same at any speed."""
    import rammp_arm

    scale = rammp_arm.JOINT_SPEED * rammp_arm.contact_speed_scale() / pl.LOCAL_JOINT_SPEED
    end = min(1.0, F.PUSH_END_JOINT_SPEED / max(1e-6, pl.LOCAL_JOINT_SPEED * scale))
    return [end if d >= degs[-1] - F.PUSH_EASE_DEG - 1e-6 else 1.0 for d in degs]


def finish_gap(model, step_off, finish, end_deg=F.PUSH_OPEN_TO_DEG):
    """How close (m) the hand's real box (HAND_BOX_TOOL_M) comes to the door at end_deg or its handle on the
    way from the step-off to `finish` (both (pos, quat)), the hand turning evenly as the leg does."""
    goal = pl.Goal(np.asarray(finish[0], float), np.asarray(finish[1], float), "", [], path="line")
    poses, _ = pl.path_poses(goal, np.asarray(step_off[0], float), np.asarray(step_off[1], float))
    boxes = model.slab(end_deg) + model.handle(end_deg)
    return min(min(_box_gap(_hand_points(p, q), b) for b in boxes) for p, q in poses)


def plan_finished_push(
    planner,
    door,
    q_off,
    off_pose,
    route_world,
    model=None,
    from_arm=False,
    *,
    end_deg=F.PUSH_OPEN_TO_DEG,
    short_reentry=False,
    first=None,
):
    """plan_push, ending in front of the fridge (finish_pose, the first of PUSH_OPEN_FINISH_OUT_M out from it that any
    hand placement plans); else the push ending at its step-off. `first`: a hand placement planned before all that,
    ending at its step-off. Returns (Motion, placement, how the push ends in words) or (None, why, "")."""
    if first is not None:
        for attempt in (1, 2):
            push, placed = plan_push(
                planner, door, q_off, off_pose, route_world, model, from_arm, end_deg=end_deg, only=tuple(first)
            )
            if push is not None:
                return push, placed, f"ends {F.PUSH_OPEN_AWAY_M * 100:.0f} cm off the door (the placement tried first)"
            if "START_STATE" in placed:
                return None, placed, ""
            if attempt == 1 and "in behind the door" not in placed:
                # cuRobo reached the push start, in an arm configuration the push then failed from (2 of 10
                # rehearsal re-plans): its answer varies from call to call, so ask once more before the whole search
                say(f"  the push placement tried first did not plan ({placed}): asking cuRobo once more")
                planner._cache.clear()
                continue
            break
        say(f"  the push placement tried first does not plan ({placed}): searching the others")
    no_finish = "no stand-off tried"
    for out in F.PUSH_OPEN_FINISH_OUT_M:
        fin = finish_pose(door, out)
        push, placed = plan_push(
            planner,
            door,
            q_off,
            off_pose,
            route_world,
            model,
            from_arm,
            finish=fin,
            end_deg=end_deg,
            short_reentry=short_reentry,
        )
        if push is not None:
            return push, placed, f"then {out * 100:.0f} cm in front of the fridge, facing it"
        if "START_STATE" in placed:
            return None, placed, ""
        no_finish = placed
    push, placed = plan_push(
        planner,
        door,
        q_off,
        off_pose,
        route_world,
        model,
        from_arm,
        end_deg=end_deg,
        short_reentry=short_reentry,
    )
    if push is None:
        return None, placed, ""
    return push, placed, f"ends {F.PUSH_OPEN_AWAY_M * 100:.0f} cm off the door (not on to in front of it: {no_finish})"


def plan_push(
    planner,
    door,
    q_off,
    off_pose,
    route_world,
    model=None,
    from_arm=False,
    finish=None,
    *,
    end_deg=F.PUSH_OPEN_TO_DEG,
    short_reentry=False,
    only=None,
):
    """The push from the hand off the handle (joints `q_off`, tool `off_pose`), the door as `door`: the first hand
    placement whose whole motion plans, cuRobo routing straight to the push start first, then via a point past the
    free edge. `finish` (pos, quat): the push's leg goes on to there (push_goals), the hand's real box at least
    PUSH_OPEN_FINISH_CLEAR_M off the door all the way. `only`: that one hand placement instead of placements().
    Returns (Motion, placement) or (None, why)."""
    model = model or FridgeModel(door)
    deg0 = float(door["door_open_deg"])
    why = "no placement tried"
    edge_clearances = (None, 0.08, F.PUSH_OPEN_EDGE_CLEAR_M) if short_reentry else (None, F.PUSH_OPEN_EDGE_CLEAR_M)
    for placement in placements() if only is None else (only,):
        u_push, approach_deg, _ = placement
        if approach_deg == 0 and model.df.length - u_push < F.PUSH_PARALLEL_EDGE_INSET_M:
            continue
        for clearance in edge_clearances:
            via = None if clearance is None else off_pose[0]
            goals = push_goals(
                model,
                deg0,
                float(off_pose[0][2]),
                placement,
                route_world,
                via_from=via,
                finish=finish,
                end_deg=end_deg,
                edge_clearance=clearance,
            )
            if finish is not None:
                gap = finish_gap(model, goals[-1].through[-2], finish, end_deg)
                if gap < F.PUSH_OPEN_FINISH_CLEAR_M:
                    why = f"on to in front of the fridge, the hand would come {gap * 100:.1f} cm from the door"
                    break
            motion, why = planner.motion(goals, q_off, start_pose=off_pose, from_arm=from_arm)
            if motion is not None:
                return motion, (*placement, via is not None)
            if "START_STATE" in why:  # the hand's start is blocked in this world: no placement changes that
                return None, why
            if pl.goal_unreachable(why):  # a pose of it can't be reached at all: a via point won't help
                break
    return None, why


def swept_world(door, move, chair_dir, skip_start=False):
    """The open door and its handle at CHAIR_MOVE_STEPS points along a wheelchair move of `move` (the arm, held, must
    clear them all) and the cabinet where the move ends. `skip_start`: leave out the door where it stands now (the
    points then run from one step along the move to its end): the arm is already there, maybe within the planner's
    padding of it, and every plan would refuse its start for a door the move takes away."""
    out = []
    steps = np.linspace(0.0, move, F.CHAIR_MOVE_STEPS + int(skip_start))[int(skip_start) :]
    for k, s in enumerate(steps):
        m = FridgeModel(shifted(door, float(s), chair_dir), prefix=f"m{k}_")
        deg = float(door["door_open_deg"])
        out += m.slab(deg) + m.handle(deg)
    return out + FridgeModel(shifted(door, move, chair_dir)).cabinet()


def _how(move):
    return f"~{abs(move) * 100:.0f} cm {'back' if move > 0 else 'forward'}"


def _after(move):
    """How the plan goes on after the back-off, in words."""
    return "no wheelchair move needed" if not move else f"after the wheelchair moves {_how(move)}"


def release_geometry(model, angle):
    """The hinge and free edge that determine the route around the released door."""
    df = model.df
    return np.array([df.hinge[:2], df.pos(df.length, 0.0, angle, 0.0)[:2]])


class PushOpen:
    """What follows the pull: plans the back-off, wheelchair move and push from the hand on the handle, the gripper
    open (`plan`), and runs them (`execute`), re-planned from where the pull really ended."""

    def __init__(
        self,
        chair_dir=F.CHAIR_BACK_DIR,
        base_moves=True,
        *,
        allow_short_handoff=False,
        short_reentry=False,
        settle_margin_deg=0.0,
    ):
        self.chair_dir = chair_dir
        self.allow_short_handoff = allow_short_handoff
        self.short_reentry = short_reentry
        self.settle_margin_deg = settle_margin_deg
        self.moves = F.CHAIR_MOVES_M if base_moves else (0.0,)  # base_moves false: the push from where the chair is
        self.chair_move = None
        self.motion = None  # back-off + push (no move), or the back-off alone (a move)
        self.push = None  # with a move: the push after it, as planned
        self.placement = None
        self.finish = ""  # how the push ends (plan_finished_push), in words
        self.in_place = False
        self.end_deg = None
        self.release_geometry = None
        self.exit_only = False  # the motion is the release's back-off alone: the push is planned during the pull
        self.ahead = None  # PullAhead: that plan, made while the pull runs

    @timing.timed("push_route_guard")
    def safe_routes(self, model, world, deg0, *, in_place):
        boxes, padding = world.door_sweep_boxes()
        minimum = push_minimum(deg0)
        if minimum > F.PUSH_OPEN_TO_DEG:
            return ()
        if bay_blocker(model, deg0, F.PUSH_OPEN_TO_DEG):
            return ()
        push = DoorSweep(model, boxes, deg0, F.PUSH_OPEN_TO_DEG, padding, push_grid=True)
        moves = (0.0,) if in_place and not self.allow_short_handoff else self.moves
        safe = []
        for move in moves:
            shift = np.r_[np.asarray(self.chair_dir) * move, 0.0]
            end_deg = push.clear_push_end(minimum, shift if move else None)
            if end_deg is None:
                continue
            if move and DoorSweep(model, boxes, deg0, deg0, padding, translation=shift, appliance=True).obstacle():
                continue
            safe.append((move, end_deg))
        return tuple(sorted(safe, key=lambda route: -route[1]))

    def plan(self, planner, door, q_hold, hold_pose, from_arm=False, *, in_place=None, exit_only=False):
        """From the hand on the handle (joints `q_hold`, tool `hold_pose`) with the door as `door` (open as far as the
        pull leaves it). `from_arm`: that is where the arm is now. `exit_only`: the checked back-off alone, the push
        left to PullAhead. Returns (ok, message)."""
        model = FridgeModel(door)
        deg0 = float(door["door_open_deg"])
        in_place = self.in_place if in_place is None else in_place
        routes = self.safe_routes(model, planner.world, deg0, in_place=in_place)
        if not routes:
            blocked = bay_blocker(model, deg0, F.PUSH_OPEN_TO_DEG)
            if blocked:
                return False, f"Door sweep blocked by fixed cabinet obstacle {blocked}."
            boxes, padding = planner.world.door_sweep_boxes()
            sweep = DoorSweep(model, boxes, deg0, min(push_minimum(deg0), F.PUSH_OPEN_TO_DEG), padding)
            return False, str(SweepBlocked(sweep.obstacle() or "the chair keep-out", sweep))
        settle_margin = door.get("cabinet_push_settle_margin", 0.0)
        if from_arm:
            settle_margin = max(settle_margin, self.settle_margin_deg)
        if settle_margin and (0.0, F.PUSH_OPEN_TO_DEG) in routes:
            # Try the longer push only if both sweeps clear it. Keep the
            # checked 90-degree path available.
            end = F.PUSH_OPEN_TO_DEG + settle_margin
            boxes, padding = planner.world.door_sweep_boxes()
            if not bay_blocker(model, deg0, end) and DoorSweep(model, boxes, deg0, end, padding).obstacle() is None:
                routes = ((0.0, end), *routes)
        backs, off, why = plan_back_off(planner, model, deg0, hold_pose, q_hold, from_arm)
        if off is None:
            return False, f"push-open: {why}"
        off_pose = (backs[-1].pos, backs[-1].quat)
        if exit_only:
            # the door sweep and the chair keep-out passed above (routes); the hand's own way to the push is not
            # planned yet: what is held is the exit, the back-off checked in the door's hand window
            end_deg = next((end for move, end in routes if move == 0), None)
            if end_deg is None:
                return False, "push-open: needs a wheelchair move, which open_plan_during_pull does not plan"
            self.in_place, self.chair_move, self.placement, self.finish = in_place, 0.0, None, ""
            self.end_deg, self.release_geometry = end_deg, release_geometry(model, deg0)
            self.motion, self.push, self.exit_only = off, None, True
            return True, "the release and the back-off checked; the push is planned during the pull"
        first = PUSH_FIRST
        if RELEASE_REPLAN == "same" and self.placement is not None:
            first = self.placement[:3]
        for move, end_deg in routes:
            if move == 0:
                moved, route = door, model.full(deg0)
            else:
                moved, route = shifted(door, move, self.chair_dir), swept_world(door, move, self.chair_dir)
            candidate_off = off
            push, placed, finish = plan_finished_push(
                planner,
                moved,
                off.q_end,
                off_pose,
                route,
                FridgeModel(moved),
                end_deg=end_deg,
                short_reentry=self.short_reentry and move == 0,
                first=first if move == 0 else None,
            )
            # The release window permits the normal back-off, but its endpoint can still overlap the
            # restored door or handle padding after the measured hinge has shifted.
            if push is None and from_arm and "INVALID_START_STATE_WORLD_COLLISION" in placed:
                normal = np.r_[model.df._rot(deg0) @ model.df.n, 0.0]
                clearance = pl.line(
                    off_pose[0] + normal * RELEASE_CLEARANCE_M,
                    off_pose[1],
                    "clear the padded door after release",
                    backs[0].world,
                    contact=False,
                )
                say(f"  the full door world refused the back-off endpoint: {placed}")
                extra, why = planner.motion([clearance], off.q_end, start_pose=off_pose)
                if extra is None:
                    continue
                push, placed, finish = plan_finished_push(
                    planner,
                    moved,
                    extra.q_end,
                    (clearance.pos, clearance.quat),
                    route,
                    FridgeModel(moved),
                    end_deg=end_deg,
                    short_reentry=self.short_reentry and move == 0,
                )
                # Preserve the individually checked contact-window path and its clearance endpoint.
                retreat_goals = [replace(goal, blend=0.0) for goal in off.goals]
                candidate_off = pl.Motion(retreat_goals + extra.goals, off.legs + extra.legs, off.q0)
            if push is None:
                why = placed
                continue
            self.in_place, self.exit_only = in_place, False
            self.chair_move, self.placement = move, placed
            self.finish = finish
            self.end_deg = end_deg
            self.release_geometry = release_geometry(model, deg0)
            if move == 0:
                self.motion, self.push = (
                    pl.Motion(candidate_off.goals + push.goals, candidate_off.legs + push.legs, candidate_off.q0),
                    None,
                )
            else:
                self.motion, self.push = candidate_off, push
            return True, f"push-open OK, {_after(move)} ({self.describe()}); the push to {end_deg:g} deg {self.finish}"
        if len(routes) == 1 and routes[0][0] == 0.0:
            return False, (
                f"push-open: no hand placement behind the door plans without a wheelchair move (last: {why})"
            )
        moves = ", ".join(f"{m * 100:+.0f}" for m in self.moves)
        return False, f"push-open: no hand placement behind the door plans (wheelchair moves {moves} cm; last: {why})"

    def recheck(self, planner, model, deg0):
        """The checked plan's legs that do not touch the door (straight off the handle, round the free edge), each
        checked by cuRobo against the door as measured now (`model`, open `deg0`): every state against that world, the
        chair's layers and the arm itself. The push legs touch the door by design and stay as checked (against the
        cabinet, and the door where the plan had it, at most RELEASE_REUSE_M away). Returns why it fails, or ''."""
        blocked = bay_blocker(model, deg0, self.end_deg)
        if blocked:
            return f"Door sweep blocked by fixed cabinet obstacle {blocked}."
        worlds = {
            "the door, hand window": lambda: back_off_goal(model, deg0, (np.zeros(3), np.r_[0.0, 0.0, 0.0, 1.0])).world,
            "the open door": lambda: model.full(deg0),
        }
        for goal, leg in zip(self.motion.goals, self.motion.legs, strict=True):
            if goal.path == "through":
                continue
            if F.GRASP == "side" or goal.world_label not in worlds:
                return f"no measured-door world for the leg '{goal.label}'"
            planner.push_world(worlds[goal.world_label](), f"{goal.world_label}, as measured")
            res = planner._ask(
                lambda goal=goal, leg=leg: planner.arm.blend(
                    [leg],
                    [],
                    speed_scale=[1.0],
                    hold=[goal.hold],
                    hold_orientation=[goal.quat if goal.hold != pl.HOLD_NONE else None],
                ),
                f"{goal.label}, against the door as measured",
            )
            if not res.success:
                return f"{goal.label}: {pl._short(res.message)}"
        return ""

    def back_off_exit(self, planner, ai, door, st, msg):
        """open_release_replan same / open_plan_during_pull, when no push plans after the release: the exit, straight
        back off the handle from where the arm is, checked in the door's hand window, and the goal refused there.
        Returns `msg` (with why) when the options are off or the back-off does not plan either."""
        if RELEASE_REPLAN != "same" and not PLAN_DURING_PULL:
            return msg
        model, pose = FridgeModel(door), (st["ee_pos"][:3], st["ee_pos"][3:7])
        _, off, why = plan_back_off(planner, model, float(door["door_open_deg"]), pose, st["position"], True)
        if off is None:
            return f"{msg}; the back-off does not plan either ({why})"
        planner.join(off, model.cabinet())
        if not planner.run(off, "off the handle", impedance=AFTER_RELEASE):
            raise Refused(f"{msg} -- the jaws opened, but the back-off stopped short")
        raise Refused(f"{msg} -- the hand let go and backed off the handle; the door is part open")

    def describe(self):
        u_push, approach_deg, y_up, via = self.placement
        return (
            f"hand {u_push * 100:.0f} cm from the hinge, fingers {approach_deg:+.0f} deg off along-the-door, tool y "
            f"{'up' if y_up > 0 else 'down'}{', via a point past the free edge' if via else ''}"
        )

    def dry_run(self, drive_chair):
        """The dry run's NEXT_STEP: what an executed open would do after the pull."""
        global NEXT_STEP, FINAL_ANGLE_DEG
        FINAL_ANGLE_DEG = self.end_deg
        move = self.chair_move or 0.0
        if not move:
            NEXT_STEP = (
                "Plan OK: after the pull it lets go, backs off the handle and pushes the door open "
                "(no wheelchair move)."
            )
        elif drive_chair is not None:
            NEXT_STEP = (
                f"Plan OK: after the pull it lets go, backs off the handle, DRIVES THE BASE {_how(move)} "
                "(drive_base) and pushes the door open."
            )
        else:
            NEXT_STEP = (
                f"Plan OK: after the pull it lets go, backs off the handle and stops, asking you to "
                f"{move_chair(move)[0].lower() + move_chair(move)[1:]}; then send the open with execute true and "
                "chair_moved true to push the door open."
            )
        say(f"  {NEXT_STEP}")

    def execute(self, ai, planner, drive_chair=None):
        """After the swing (stopped at its angle) and the release (the gripper opened with the hand still): planned
        again from where the arm is (else the plan checked before the swing, if the arm is where it starts), then off
        the bar, round the door and the push as ONE motion under joint impedance. With a wheelchair move: the back-off,
        then the move (driven, or asked for)."""
        global NEXT_STEP, NEXT_MOVE, FINAL_ANGLE_DEG
        say("\n===== off the handle, round the door, push further open =====")
        door = load_door()
        deg0 = float(door["door_open_deg"])
        if deg0 > F.PUSH_OPEN_TO_DEG - F.PUSH_OPEN_MIN_PUSH_DEG + 2:  # a pull may overshoot a little
            raise Refused(f"the door is already ~{deg0:.0f} deg open (push to {F.PUSH_OPEN_TO_DEG}).")
        model = FridgeModel(door)
        safe = self.safe_routes(model, planner.world, deg0, in_place=self.in_place)
        if self.ahead is not None:
            said = self.ahead.adopt(self)
            if said:
                say(f"  {said}")
        reuse = (
            (self.chair_move, self.end_deg) in safe
            and self.release_geometry is not None
            and np.max(np.linalg.norm(release_geometry(model, deg0) - self.release_geometry, axis=1))
            <= F.PUSH_RELEASE_REUSE_M
        )
        if (
            not reuse
            and RELEASE_REUSE_M > F.PUSH_RELEASE_REUSE_M
            and (self.chair_move, self.end_deg) in safe
            and self.release_geometry is not None
            and not self.chair_move
            and not self.exit_only
            and not getattr(self, "replan", False)
            and np.max(np.linalg.norm(release_geometry(model, deg0) - self.release_geometry, axis=1)) <= RELEASE_REUSE_M
        ):
            # open_release_reuse_m: the door is further from the plan than the built-in limit but inside the wider
            # one asked for: the plan's free-space legs against the door as measured before it may run
            with timing.span("release_recheck"):
                why = self.recheck(planner, model, deg0)
            reuse = not why
            say(
                "  the checked plan's legs off the handle and round the door "
                + (f"do not pass against the door as measured ({why})" if why else "pass against the door as measured")
            )
        if self.release_geometry is not None and self.motion is not None:  # why the checked plan is or is not reused
            moved = np.linalg.norm(release_geometry(model, deg0) - self.release_geometry, axis=1) * 100
            off = np.degrees(np.max(np.abs(pl._short_delta(self.motion.q0, ai.get_state()["position"]))))
            say(
                f"  checked plan against the door now: hinge {moved[0]:.1f} cm, free edge {moved[1]:.1f} cm from where "
                f"it was planned (reused within {F.PUSH_RELEASE_REUSE_M * 100:.1f} cm), the arm {off:.1f} deg from "
                f"its start (within {pl.START_TOL_DEG:g}), "
                f"door sweep {'clear' if (self.chair_move, self.end_deg) in safe else 'changed'}"
            )
        with timing.span("reentry_plan"):
            say(f"  {after_release(self, planner, ai, door, reuse=reuse)}")
        planner.join(self.motion, FridgeModel(door).cabinet())
        if self.exit_only:  # no push was planned (PullAhead never ran): the checked exit, and the open stops there
            if not planner.run(self.motion, "off the handle", impedance=AFTER_RELEASE):
                raise Refused("the push was not planned; the jaws opened, but the back-off stopped short.")
            raise Refused("the push was not planned; the hand let go and backed off the handle. The door is part open.")
        if not self.chair_move:
            ok = planner.run(self.motion, "off the handle + round the door + push-open", impedance=AFTER_RELEASE)
            say(f"PUSH-OPEN {'DONE' if ok else 'STOPPED SHORT'}")
            if ok:
                save_door_geometry(door_open_deg=self.end_deg)
                FINAL_ANGLE_DEG = self.end_deg
            return ok
        if not planner.run(self.motion, "off the handle", impedance=AFTER_RELEASE):
            return False
        move = self.chair_move
        if drive_chair is not None:
            # the hand stays where the back-off left it, clear of the door all through the move (planned so); the
            # push is then planned against the door shifted by the move the base really made
            say(f"\n>>> drive_base: driving the wheelchair {_how(move)} for the push")
            moved = drive_chair(move)  # within the base_tolerance of `move`, or it raises
            save_door_geometry(push_after_chair_move=float(moved))
            try:
                return push_after_chair_move(ai, planner, True, self.chair_dir)
            except SweepBlocked as e:
                raise Refused(f"{e} The pull and wheelchair move finished. The push was stopped before motion.") from e
        save_door_geometry(push_after_chair_move=float(move))
        NEXT_MOVE = float(move)
        NEXT_STEP = (
            f"Pull done and the hand is off the handle. {move_chair(move)}, then send the open with execute true and "
            "chair_moved true to push the door open."
        )
        say(f"\n>>> {NEXT_STEP}")
        return True


AFTER_RELEASE = {**F.PULL_GAINS, "path_tol": F.AFTER_RELEASE_PATH_TOL_RAD}  # everything after the release: compliant


@timing.timed("release")
def hold_measured(ai):
    """Hold the arm at its measured joints in position control: one trajectory with the measured joints at 0 and at
    HOLD_S, zero velocities. The driver changes to position control with its reference at the measured joints and runs
    the constant target (kinova-gen3-driver Supervisor::sampler_loop). Under the pull's impedance the reference stays
    at the planned stop, which the bar holds the wrist 5-10 deg off, and the wrist went back to it when the jaws opened
    (2026-12-01, seven hook releases: the tool moved 36-46 mm in 1 s). No streaming session: closing one can latch the
    joints of an earlier session. False (said) when nothing was sent -- the reading is old or not finite, the arm is
    moving, or the driver rejects the goal: the arm is as it was and the jaws open as before. Refused once the driver
    has accepted the hold and it cannot be confirmed (it fails, the reading after it is old, or the arm is over
    HOLD_CONFIRM_DEG from the joints sent): the jaws stay closed, for release_only."""

    def stop(reason):
        return Refused(
            f"release hold unconfirmed ({reason}) -- jaws kept closed. Check the door and grip, "
            "then use release_only."
        )

    try:
        js = ai.joint_states()
        speed = float(np.degrees(np.abs(js.velocity).max()))
        if (
            not np.isfinite(js.position).all()
            or not np.isfinite(speed)
            or not 0 <= js.age_s <= HOLD_FRESH_S
            or speed > HOLD_STILL_DEG_S
        ):
            raise ArmError(f"the joint reading is {js.age_s * 1e3:.0f} ms old, the fastest joint at {speed:.1f} deg/s")
        q, still = js.position, np.zeros(len(js.position))
    except ArmError as e:
        say(f"  no hold at the measured joints before the release ({e}) -- the jaws open as before")
        return False

    try:
        res = ai.execute_joint_trajectory(rammp_arm.JOINTS, [(0.0, q, still), (HOLD_S, q, still)])
    except (GoalRejected, StateTimeout) as e:
        say(f"  no hold at the measured joints before the release ({e}) -- the jaws open as before")
        return False
    except ArmError as e:
        raise stop(str(e)) from e
    if res.error_code != 0:
        raise stop(f"the driver ended the hold with {res.error_code} {res.error_string}")

    try:
        actual = ai.joint_states()
    except ArmError as e:
        raise stop(str(e)) from e
    off = float(np.degrees(np.abs(pl._short_delta(q, actual.position)).max()))
    if not 0 <= actual.age_s <= HOLD_FRESH_S or not 0 <= off <= HOLD_CONFIRM_DEG:
        raise stop(f"last joint reading {actual.age_s * 1e3:.0f} ms old, {off:.2f} deg from the requested hold")
    say(f"  the arm holds its measured joints in position control before the jaws open (now {off:.2f} deg from them)")
    return True


RELEASED = 0.2  # the jaws count as off the handle at or below this (0 open, 1 closed)


def _released(ai, opened):
    """(whether the gripper reads open, its position) after a gripper command that returned `opened`."""
    state = ai.gripper_state() if opened is not False and hasattr(ai, "gripper_state") else None
    position = float(state.position if state is not None else ai.get_state()["gripper_pos"])
    ok = opened is not False and (state is None or state.present) and 0.0 <= position <= RELEASED
    return ok, position


def _release(ai, *, early=False, hold=False):
    """Open the gripper, slowly, the hand still (the swing has stopped at its angle). Refused if the gripper's own
    reported position (its joint state, not a camera) still says closed: backing off then would drag the door. `hold`:
    a hook's release, which holds the measured joints first when HOLD_BEFORE_RELEASE is set.

    The open command streams until the fingers look still, judged 0.5 s after it starts. Jaws that start late (12-10
    22:37, the door at 94 deg loading the bar: still judged at 0.86 s with them yet to move, the open refused, then they
    opened on the latched command with the arm left at the handle) get up to the gripper's timeout more to reach
    RELEASED, the command resent; refused only if they never do."""
    if hold and HOLD_BEFORE_RELEASE:
        hold_measured(ai)
    kwargs = {"open_threshold": RELEASED} if early else {}
    opened = ai.gripper(0.0, speed=F.GRIP_OPEN_SPEED, **kwargs)
    ok, position = _released(ai, opened)
    if not ok and opened is not False and not early:
        say(f"  the jaws read {position:.2f} when the gripper stream stopped -- waiting for them to open")
        opened = ai.gripper(0.0, speed=F.GRIP_OPEN_SPEED, open_threshold=RELEASED)
        ok, position = _released(ai, opened)
        if ok:
            say(f"  the jaws opened late: {position:.2f}")
    if not ok:
        raise Refused("the gripper did not open -- the hand is still on the handle.")


def wait_settled(ai, checkpoint=None, clock=time.monotonic, sleep=time.sleep):
    """The arm's state once it is still after the jaws opened (SETTLE_DEG over SETTLE_WINDOW_S), or after SETTLE_MAX_S
    if it is not. Reads only: it commands nothing, the arm holds where it is. `checkpoint` (the planner's: the action's
    cancel and pause) is called on every read, so a cancel during the wait stops it."""
    t0 = clock()
    st = ai.get_state()
    ref, t_ref = np.asarray(st["position"], float), t0
    while True:
        if checkpoint is not None:
            checkpoint()
        sleep(SETTLE_POLL_S)
        st, now = ai.get_state(), clock()
        q = np.asarray(st["position"], float)
        if float(np.degrees(np.max(np.abs(pl._short_delta(ref, q))))) > SETTLE_DEG:
            ref, t_ref = q, now
        elif now - t_ref >= SETTLE_WINDOW_S:
            if now - t0 >= 2 * SETTLE_WINDOW_S:
                say(f"  the arm settled {now - t0:.1f} s after the jaws opened")
            return st
        if now - t0 >= SETTLE_MAX_S:
            say(f"  the arm still moving {SETTLE_MAX_S:g} s after the jaws opened -- planning from where it is now")
            return st


def after_release(after, planner, ai, door, *, reuse=True):
    """Reuse the checked plan if allowed and the arm is at its start. Otherwise replan after release.
    Returns what it did in words or raises Refused with the gripper open and the arm holding."""
    st = wait_settled(ai, planner.checkpoint)
    checked = dict(after.__dict__)
    first = checked.get("motion")
    # the plan checked before the swing, if the arm is where it starts (as close as any planned motion must be): no new
    # search, so no stop of its length between the pull and the push (a search from here held the arm ~23 s, 11-12)
    if reuse and first is not None and not getattr(after, "replan", False) and not getattr(after, "exit_only", False):
        off = float(np.degrees(np.max(np.abs(pl._short_delta(first.q0, st["position"])))))
        if off <= pl.START_TOL_DEG:
            return f"the plan checked before the swing (the arm {off:.1f} deg from its start)"
    planner.search()  # a new search: the swing's time doesn't count against it
    ok, msg = after.plan(planner, door, st["position"], (st["ee_pos"][:3], st["ee_pos"][3:7]), from_arm=True)
    if ok:
        return f"from where the release ended: {msg}"
    back_off = getattr(after, "back_off_exit", None)
    if back_off is not None:
        msg = back_off(planner, ai, door, st, msg)
    raise Refused(f"{msg} -- the hand is off the handle (gripper open), the arm holds where it is")


class PullAhead:
    """open_plan_during_pull: the push planned while the pull runs, from where the swing is planned to end (joints and
    tool) against the door at the angle it is pulled to -- the same plan the search makes before motion without this
    option, on a copy of `after`, so the checked exit `after` holds is untouched until adopt(). The planner node is
    idle while the driver runs the pull; nothing here commands the arm."""

    def __init__(self, after, planner, door, q_hold, hold_pose):
        self.planner, self.start = planner, (q_hold, hold_pose)
        self.plan = copy.copy(after)
        self.plan.ahead = None
        self.ok, self.message, self.passes = False, "not finished", 0
        self._go(door)

    def _go(self, door):
        self.passes += 1
        self.ok, self.message = False, "not finished"
        self.thread = threading.Thread(target=copy_context().run, args=(self._plan, door), daemon=True)
        self.thread.start()

    def _plan(self, door):
        try:
            self.planner.search()
            ok, message = self.plan.plan(self.planner, door, *self.start)
            if ok:
                self.planner.join(self.plan.motion, FridgeModel(door).cabinet())
            self.ok, self.message = ok, message
        except Exception as e:  # noqa: BLE001 -- a late plan that fails for any reason leaves the checked exit
            self.ok, self.message = False, f"{type(e).__name__}: {e}"

    def measured(self, door):
        """open_replan_while_releasing, called when the pull has ended and the door file holds the door as measured,
        before the jaws open: if the plan made during the pull is for a door further from that than the reuse limit
        (it could not run), plan again against the measured door, from the same start, while the jaws open. Never
        waits: a first plan still being made is left to finish."""
        if self.thread.is_alive() or not self.ok:
            return
        now = release_geometry(FridgeModel(door), float(door["door_open_deg"]))
        if np.max(np.linalg.norm(now - self.plan.release_geometry, axis=1)) > RELEASE_REUSE_M:
            self._go(door)

    def adopt(self, after):
        """After the release: wait for the plan and, if it was made, make it `after`'s (after_release then runs it
        only if the arm and the door are where it was planned for, as any plan checked before the swing). Returns
        what happened in words."""
        self.thread.join()
        after.ahead = None
        if not self.ok:
            return f"the push planned during the pull failed ({self.message})"
        for key in ("motion", "push", "placement", "finish", "end_deg", "chair_move", "release_geometry", "in_place"):
            setattr(after, key, getattr(self.plan, key))
        after.exit_only = False
        again = " and again against the door as measured, while the jaws opened" if self.passes > 1 else ""
        return f"planned during the pull{again}: {self.message}"


def push_after_chair_move(ai, planner, execute, chair_dir):
    """The push-open's last part, after the open asked for the wheelchair move and it was made: the push from where the
    hand is (off the handle), against the door file's door shifted by that move; the door file then holds the door
    where it now is. A dry run plans it only."""
    global FINAL_ANGLE_DEG
    door = load_door()
    move = door.get("push_after_chair_move")
    if not move:
        raise Refused("no push waiting for a wheelchair move: chair_moved is for after an open asked for one.")
    say(f"\n===== push further open, the wheelchair moved {_how(move)} =====")
    st = ai.get_state()
    if float(st["gripper_pos"]) > 0.2:
        raise Refused("gripper is closed -- the push starts with the hand off the handle, as the open left it.")
    moved = shifted(door, move, chair_dir)
    model = FridgeModel(moved)
    deg0 = float(moved["door_open_deg"])
    check_fixed(model, deg0, F.PUSH_OPEN_TO_DEG)
    boxes, padding = planner.world.door_sweep_boxes()
    minimum = push_minimum(deg0)
    if minimum > F.PUSH_OPEN_TO_DEG:
        raise Refused(f"the door is already ~{deg0:.0f} deg open, leaving too little travel for a push.")
    sweep = DoorSweep(model, boxes, deg0, F.PUSH_OPEN_TO_DEG, padding, push_grid=True)
    end_deg = sweep.clear_push_end(minimum)
    if end_deg is None:
        required = DoorSweep(model, boxes, deg0, minimum, padding)
        raise SweepBlocked(required.obstacle() or "the chair keep-out", required)
    pose = (np.asarray(st["ee_pos"][:3]), np.asarray(st["ee_pos"][3:7]))
    planner.search()  # a new search: the base's drive (or the goal before) doesn't count against it
    motion, placed, finish = plan_finished_push(
        planner, moved, st["position"], pose, model.full(deg0), model, from_arm=True, end_deg=end_deg
    )
    if motion is None:
        raise Refused(
            f"no hand placement behind the door plans from here, with the door {_how(move)} from where it was "
            f"recorded ({placed}) -- check the wheelchair moved as asked."
        )
    say(
        f"  push planned: {len(motion.goals)} legs, hand {placed[0] * 100:.0f} cm from the hinge; "
        f"push to {end_deg:g} deg, it {finish}"
    )
    if not execute:
        FINAL_ANGLE_DEG = end_deg
        say("  (dry run: the push plans from here; nothing moves)")
        return True
    planner.join(motion, model.cabinet())
    ok = planner.run(motion, "push-open", impedance=AFTER_RELEASE)
    say(f"PUSH-OPEN {'DONE' if ok else 'STOPPED SHORT'}")
    if ok:  # the door where it now is, for the close; no push waiting
        save_door_geometry(
            **{
                k: moved[k]
                for k in ("hinge", "hinge_pivot", "closed_grasp_pos", "closed_handle", "door_mid", "cabinet_anchor")
                if moved.get(k) is not None
            },
            door_open_deg=end_deg,
            push_after_chair_move=None,
        )
        FINAL_ANGLE_DEG = end_deg
    return ok


def planned_door_after(door, push, after):
    """The door at the planned push angle and dock, as saved by a dry run."""
    out = opened(door, after.end_deg) if push else dict(door)
    if push and after is not None and after.chair_move:
        out = shifted(out, after.chair_move, after.chair_dir)
    return out
