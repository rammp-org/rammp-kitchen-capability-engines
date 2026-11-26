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

from dataclasses import replace

import numpy as np
from door_common import timing
from door_common.common import DoorFrame, Refused, save_door_geometry, say
from scipy.spatial.transform import Rotation as R

from . import constants as F
from . import planning as pl
from . import side_grasp as S
from .close_door import _box_gap, _hand_points, move_chair
from .door_sweep import DoorSweep, SweepBlocked, push_minimum
from .motion import load_door, opened, shifted
from .world import FridgeModel, hand_reach

RELEASE_CLEARANCE_M = 0.05

NEXT_STEP = ""  # what the person does next, said where the goal was sent (the node reads it): the wheelchair move
FINAL_ANGLE_DEG = None  # target of a successful planned or completed push
NEXT_MOVE = 0.0  # ... and that move (m, + back), for the UI's prompt; 0: none asked for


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
    goals.append(
        pl.free(
            df.pos(u_push, v_in, deg0, z_in),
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
    n = max(1, int(np.ceil((end_deg - deg0) / F.PUSH_OPEN_POINT_DEG)))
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
):
    """plan_push, ending in front of the fridge (finish_pose, the first of PUSH_OPEN_FINISH_OUT_M out from it that any
    hand placement plans); else the push ending at its step-off. Returns (Motion, placement, how the push ends in
    words) or (None, why, "")."""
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
):
    """The push from the hand off the handle (joints `q_off`, tool `off_pose`), the door as `door`: the first hand
    placement whose whole motion plans, cuRobo routing straight to the push start first, then via a point past the
    free edge. `finish` (pos, quat): the push's leg goes on to there (push_goals), the hand's real box at least
    PUSH_OPEN_FINISH_CLEAR_M off the door all the way. Returns (Motion, placement) or (None, why)."""
    model = model or FridgeModel(door)
    deg0 = float(door["door_open_deg"])
    why = "no placement tried"
    edge_clearances = (None, 0.08, F.PUSH_OPEN_EDGE_CLEAR_M) if short_reentry else (None, F.PUSH_OPEN_EDGE_CLEAR_M)
    for placement in placements():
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

    @timing.timed("push_route_guard")
    def safe_routes(self, model, world, deg0, *, in_place):
        boxes, padding = world.door_sweep_boxes()
        minimum = push_minimum(deg0)
        if minimum > F.PUSH_OPEN_TO_DEG:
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

    def plan(self, planner, door, q_hold, hold_pose, from_arm=False, *, in_place=None):
        """From the hand on the handle (joints `q_hold`, tool `hold_pose`) with the door as `door` (open as far as the
        pull leaves it). `from_arm`: that is where the arm is now. Returns (ok, message)."""
        model = FridgeModel(door)
        deg0 = float(door["door_open_deg"])
        in_place = self.in_place if in_place is None else in_place
        routes = self.safe_routes(model, planner.world, deg0, in_place=in_place)
        if not routes:
            boxes, padding = planner.world.door_sweep_boxes()
            sweep = DoorSweep(model, boxes, deg0, min(push_minimum(deg0), F.PUSH_OPEN_TO_DEG), padding)
            return False, str(SweepBlocked(sweep.obstacle() or "the chair keep-out", sweep))
        if from_arm and self.settle_margin_deg and (0.0, F.PUSH_OPEN_TO_DEG) in routes:
            # Add room for the door to settle when this push is replanned from
            # the measured release. Keep the checked 90-degree path available.
            end = F.PUSH_OPEN_TO_DEG + self.settle_margin_deg
            boxes, padding = planner.world.door_sweep_boxes()
            if DoorSweep(model, boxes, deg0, end, padding).obstacle() is None:
                routes = ((0.0, end), *routes)
        backs, off, why = plan_back_off(planner, model, deg0, hold_pose, q_hold, from_arm)
        if off is None:
            return False, f"push-open: {why}"
        off_pose = (backs[-1].pos, backs[-1].quat)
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
            self.in_place = in_place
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
        reuse = (
            (self.chair_move, self.end_deg) in safe
            and self.release_geometry is not None
            and np.max(np.linalg.norm(release_geometry(model, deg0) - self.release_geometry, axis=1))
            <= F.PUSH_RELEASE_REUSE_M
        )
        with timing.span("reentry_plan"):
            say(f"  {after_release(self, planner, ai, door, reuse=reuse)}")
        planner.join(self.motion, FridgeModel(door).cabinet())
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
def _release(ai, *, early=False):
    """Open the gripper, slowly, the hand still (the swing has stopped at its angle). Refused if the gripper's own
    reported position (its joint state, not a camera) still says closed after the command: backing off then would drag
    the door."""
    kwargs = {"open_threshold": 0.2} if early else {}
    opened = ai.gripper(0.0, speed=F.GRIP_OPEN_SPEED, **kwargs)
    state = ai.gripper_state() if opened is not False and hasattr(ai, "gripper_state") else None
    position = state.position if state is not None else ai.get_state()["gripper_pos"]
    if opened is False or (state is not None and not state.present) or not 0.0 <= float(position) <= 0.2:
        raise Refused("the gripper did not open -- the hand is still on the handle.")


def after_release(after, planner, ai, door, *, reuse=True):
    """Reuse the checked plan if allowed and the arm is at its start. Otherwise replan after release.
    Returns what it did in words or raises Refused with the gripper open and the arm holding."""
    st = ai.get_state()
    checked = dict(after.__dict__)
    first = checked.get("motion")
    # the plan checked before the swing, if the arm is where it starts (as close as any planned motion must be): no new
    # search, so no stop of its length between the pull and the push (a search from here held the arm ~23 s, 11-12)
    if reuse and first is not None and not getattr(after, "replan", False):
        off = float(np.degrees(np.max(np.abs(pl._short_delta(first.q0, st["position"])))))
        if off <= pl.START_TOL_DEG:
            return f"the plan checked before the swing (the arm {off:.1f} deg from its start)"
    planner.search()  # a new search: the swing's time doesn't count against it
    ok, msg = after.plan(planner, door, st["position"], (st["ee_pos"][:3], st["ee_pos"][3:7]), from_arm=True)
    if ok:
        return f"from where the release ended: {msg}"
    raise Refused(f"{msg} -- the hand is off the handle (gripper open), the arm holds where it is")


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
                for k in ("hinge", "hinge_pivot", "closed_grasp_pos", "closed_handle", "door_mid")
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
