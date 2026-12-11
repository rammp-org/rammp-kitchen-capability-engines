"""place_mug's planning: a held drink carried perfectly level to a spot and put down there. No ROS; on the level
place's own path search (level_path.py), which it only calls.

The hand is level at the start (squared, to_start) and stays so; the middle of the gripper, where the drink is, goes
over the spot; the hand may turn about vertical (TURNS). The carry is straight to above the spot, or by a route: points
(x, y, z, turn) it goes through, at rest at each (level_path.timed_legs), for where the straight line runs a joint into
its limit. Every sample is checked as a container's.
"""

from types import SimpleNamespace

import numpy as np
import pybullet as p
import rammp_arm
from capability_engine import sim
from scipy.spatial.transform import Rotation

from . import level_path, plan, touch
from .plan import Refused, wrap

HAND = "as the hand holds the mug"
TURNS = (0, -30, 30, -60, 60, -90, 90, -120, 120)  # deg the hand may turn about vertical, the least first
TURN_STEP_DEG = 6.0  # a leg's knots are at most this much turn apart
EASY = np.radians([-4.0, 0.0, 4.0])  # elbow swings tried first: a path that swings it less is faster
RADIUS, ABOVE, BELOW = 0.045, 0.06, 0.13  # m: the held drink, about the middle of the gripper


class DrinkChair(level_path.Chair):
    """level_path.Chair with a drink held upright in the middle of the gripper, not a container pinched by its lip."""

    def __init__(self, model):
        super().__init__(model)
        self.length = ABOVE + BELOW
        shape = p.createCollisionShape(p.GEOM_CYLINDER, radius=RADIUS, height=self.length, physicsClientId=self.client)
        self.drink = p.createMultiBody(0, shape, basePosition=[0, 0, -10], physicsClientId=self.client)

    def clearance(self, q):
        held, self.up_tool = self.up_tool, None
        try:
            best = super().clearance(q)  # the arm alone
        finally:
            self.up_tool = held
        if held is None:
            return best
        T = self.model.fk(q)
        axis = T[:3, :3] @ held
        at = level_path.plan_pose_in_world(self.base, T[:3, 3] + axis * (ABOVE - self.length / 2))[0]
        turn = p.multiplyTransforms([0, 0, 0], self.base.orientation, [0, 0, 0], list(level_path.z_to(axis)))[1]
        p.resetBasePositionAndOrientation(self.drink, at, turn, physicsClientId=self.client)
        for pt in p.getClosestPoints(
            self.drink, self.body, level_path.CLEAR_WANT_M + 0.05, physicsClientId=self.client
        ):
            if pt[8] < best[0]:
                best = (float(pt[8]), "the drink", self.boxes[pt[4]])
        return best


def squared(R):
    """R made perfectly level: the hand pointing the same way but horizontally, rolled to the nearest of the four ways
    its sides are upright. Refused for a hand that points too steeply to tell."""
    z = np.array([R[0, 2], R[1, 2], 0.0])
    if np.linalg.norm(z) < 0.3:
        raise Refused("the hand points too steeply up or down to tell which way it faces")
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    ways = [np.stack([x, np.cross(z, x), z], 1) for x in (up, -up, np.cross(up, z), np.cross(z, up))]
    return max(ways, key=lambda W: float(np.trace(W.T @ R)))


WRIST = np.array([0, 0, 0, 0, 1, 0, 1]) * np.pi  # the wrist the other way round: J5 and J7 half a turn, J6 reversed


class MapAs:
    """A place map for an arm whose wrist is the other way round from the map's start (`flip`: the same hand pose, to
    under a mm, with joints 5 and 7 half a turn on and 6 reversed), or its hand rolled by quarter turns (`quarter`), and
    whose continuous joints read whole turns away: its start and its plans in the joints nearest `near`."""

    def __init__(self, pmap, flip, quarter, near):
        self._map, self._flip, self._quarter = pmap, flip, quarter
        self._by = (WRIST if flip else np.zeros(7)) + np.r_[np.zeros(6), quarter * np.pi / 2]
        c = list(rammp_arm.CONTINUOUS)
        self._by[c] += 2 * np.pi * np.round((np.asarray(near, float)[c] - self._joints(pmap.q0)[c]) / (2 * np.pi))
        self.q0 = self._joints(pmap.q0)
        self.id = f"{pmap.id}:{'flipped' if flip else 'as is'}:{quarter}"

    def __getattr__(self, name):
        return getattr(self._map, name)

    def near(self, q):
        """The same, in the whole turns nearest q."""
        return MapAs(self._map, self._flip, self._quarter, q)

    def _joints(self, q):
        q = np.array(q, dtype=float)
        if self._flip:
            q[..., 5] *= -1.0
        return q + self._by

    def _speeds(self, qd):
        qd = np.array(qd, dtype=float)
        if self._flip:
            qd[..., 5] *= -1.0
        return qd

    def start_off_deg(self, q):
        return float(np.degrees(np.max(np.abs(wrap(np.asarray(q, dtype=float)[:7] - self.q0)))))

    def turned(self, q):
        return bool(np.max(np.abs(np.asarray(q, dtype=float)[:7] - self.q0)) > np.pi)

    def plan(self, i):
        if self._quarter:
            return None  # checked with the hand as the map has it: rolled, its camera may be nearer the user
        p = self._map.plan(i)
        if p is None:
            return None
        p.knots = [self._joints(q) for q in p.knots]
        p.line, p.descent = ((z, self._joints(q)) for z, q in (p.line, p.descent))
        p.approach = [(name, self._joints(q)) for name, q in p.approach]
        for name in ("carry", "appr", "back"):
            samples = getattr(p, name)
            if samples is not None:
                t, q, qd = samples
                setattr(p, name, (t, self._joints(q), self._speeds(qd)))
        return p


def map_for(pmap, model, q):
    """`pmap` as the arm at joints q can run it (MapAs): of the ways its start can be reached with what the hand has up
    kept up, so the drink is never turned over, the one fewest degrees away. Refused if the map's start isn't level."""
    held = level_path.up_in_tool(squared(model.fk(q)[:3, :3]))
    ways = [MapAs(pmap, flip, quarter, q) for flip in (False, True) for quarter in range(4)]
    ways = [w for w in ways if level_path.tilt_from(model.fk(w.q0)[:3, :3], held) < 1.0]
    if not ways:
        raise Refused("can't get level from here: the map's start isn't level -- nothing moved")
    return min(ways, key=lambda w: w.start_off_deg(q))


def turned(R0, deg):
    return Rotation.from_rotvec([0.0, 0.0, np.radians(deg)]).as_matrix() @ R0


def heading(R0, deg):
    """The unit horizontal direction the hand points in, turned `deg` from R0's."""
    h = turned(R0, deg)[:, 2] * [1.0, 1.0, 0.0]
    return h / np.linalg.norm(h)


def hand_name(deg):
    return f"turned {deg:+d} deg" if deg else HAND


def level_start(model, q0):
    """Joints at q0's tool position and heading, the hand perfectly level, the elbow moved as little as it takes."""
    q, T = np.asarray(q0, float), model.fk(q0)
    by = Rotation.from_matrix(squared(T[:3, :3]) @ T[:3, :3].T).as_rotvec()
    for a in np.linspace(0, 1, 41)[1:]:
        R = Rotation.from_rotvec(a * by).as_matrix() @ T[:3, :3]
        J = level_path.jacobian(model, q)
        spare, J_pinv = level_path.null_direction(J), np.linalg.pinv(J)
        for swing in (0.0, 0.03, -0.03, 0.08, -0.08, 0.15, -0.15):
            got, why = level_path.solve_near_why(model, q + swing * spare, T[:3, 3], R, J_pinv)
            if got is not None:
                break
        else:
            raise Refused(f"no level start there: {why}")
        q = got
    return level_path.wrap_continuous(q)


def to_start(model, chair, q_from, q_to, up_tool, speed_scale, over_table, slack_deg=3.0):
    """(t, q, qd) from q_from to the level start q_to, every sample checked: what is held (its up at the start, up_tool
    in the tool frame) never tilted more than it is now (+ slack_deg); the arm, and what chair.set_container holds,
    outside the chair and user boxes (or no nearer than now); joint limits; and over_table(q), the height (m) of what
    is held over the table, at least a carry's (or no lower than it is now). Straight in the joints; else the hand
    straight to the start's pose, then the elbow to the start's. Refused if neither does."""
    q_from, q_to = np.asarray(q_from, dtype=float), np.asarray(q_to, dtype=float)
    q_to = rammp_arm._unwrap_from(q_from, [q_to])[0]
    T_to = model.fk(q_to)

    def joints(a, b):
        n = max(1, int(np.ceil(np.degrees(np.max(np.abs(b - a))) / 2.0)))
        return [a + (b - a) * s for s in np.linspace(0, 1, n + 1)[1:]]

    def straight():
        return [joints(q_from, q_to)]

    def by_the_hand():
        line = level_path.search_line(
            model, chair, q_from, T_to[:3, 3], T_to[:3, :3], level_path.CARRY_KNOT_M, "to the level start"
        )
        end = rammp_arm._unwrap_from(line[-1], [q_to])[0]
        return [line, joints(line[-1], end)]

    most = max(level_path.tilt_from(model.fk(q_from)[:3, :3], up_tool), level_path.MAX_TILT_DEG) + slack_deg
    least = min(level_path.CLEAR_MIN_M, chair.clearance(q_from)[0] - 1e-3)
    lowest = min(level_path.MIN_BOTTOM_ABOVE_TABLE, over_table(q_from)) - 1e-3
    first = None
    for way in (straight, by_the_hand):
        try:
            samples = level_path.timed_legs(q_from, way(), model, speed_scale)
            for q in samples[1][1:]:
                tilt, (c, link, box) = level_path.tilt_from(model.fk(q)[:3, :3], up_tool), chair.clearance(q)
                if tilt > most:
                    raise Refused(f"it would tilt {tilt:.0f} deg on the way")
                if (high := over_table(q)) < lowest:
                    raise Refused(f"it would come down to {high * 100:.1f} cm over the table on the way")
                if c < least:
                    raise Refused(f"{link} {c * 100:.1f} cm from {box}")
                bad = model.limit_violations(level_path.wrap_continuous(q))
                if bad and model.limit_violations(level_path.wrap_continuous(q_from)) != bad:
                    raise Refused(f"past a joint limit: {bad[0]}")
            return samples
        except Refused as e:
            first = first or e
    raise Refused(f"can't get level from here: {first} -- nothing moved")


def leg(model, chair, q_from, p_to, R_to, swings=level_path.NULL_STEPS):
    """The joint knots of one straight leg of the hand, turning as it goes (level_path.search_line, in pieces that turn
    at most TURN_STEP_DEG a knot)."""
    T = model.fk(q_from)
    by = Rotation.from_matrix(R_to @ T[:3, :3].T).as_rotvec()
    p_to, far = np.asarray(p_to, float), float(np.linalg.norm(np.asarray(p_to) - T[:3, 3]))
    knots_by_length = max(1, int(np.ceil(far / level_path.CARRY_KNOT_M)))
    n = max(1, int(np.ceil(np.degrees(np.linalg.norm(by)) / TURN_STEP_DEG / knots_by_length)))
    step = level_path.CARRY_KNOT_M / n  # ... so a knot turns at most TURN_STEP_DEG
    if far > level_path.CARRY_KNOT_M:
        return level_path.search_line(model, chair, q_from, p_to, R_to, step, "the carry", swings)
    out, q = [], q_from
    for s in np.linspace(0, 1, max(1, int(np.ceil(np.degrees(np.linalg.norm(by)) / TURN_STEP_DEG))) + 1)[1:]:
        R = Rotation.from_rotvec(s * by).as_matrix() @ T[:3, :3]
        at = T[:3, 3] + s * (p_to - T[:3, 3])
        out += level_path.search_line(model, chair, q, at, R, level_path.CARRY_KNOT_M, "the turn", swings)
        q = out[-1]
    return out


def mug_plan(
    model, chair, back_out, q0, up, spot, table_z, deg, route, speed, lower_from, swings=level_path.NULL_STEPS
):
    """The whole place of a mug: carried from q0 by `route` to above the spot, the hand turned `deg` from q0's, then
    down. A namespace as node._plan_level_sim's. `back_out(model, q, table_z)`: node._plan_back_out. Refused with the
    reason if any part doesn't plan."""
    T0 = model.fk(q0)
    R0 = T0[:3, :3]
    legs, q = [], np.asarray(q0, float)
    for x, y, z, t in route:
        legs.append(leg(model, chair, q, [x, y, z], turned(R0, t), swings))
        q = legs[-1][-1]
    R_to = turned(R0, deg)
    tip = R_to @ np.array([0.0, 0.0, model.tip_past_tool])
    low = level_path.MIN_BOTTOM_ABOVE_TABLE + plan.BOWL_DEPTH - tip[2]
    first = None
    # never lower: a drink reaches BELOW the gripper, further than a container's BOWL_DEPTH, and is 5 cm up at `low`
    for height in (low, max(low, T0[2, 3] - table_z)):
        try:
            top = leg(model, chair, q, [spot[0], spot[1], table_z + height], R_to, swings)
            break
        except Refused as e:
            first = first or e
    else:
        raise first
    carry = level_path.timed_legs(q0, [*legs, top], model, speed)
    s_carry = level_path.check_samples(model, chair, carry, up, table_z, "carry", speed)
    table_tool = table_z + level_path.tip_drop(model, top[-1])
    floor_z = table_tool + max(plan.BOWL_DEPTH - plan.PRESS_BELOW, plan.MIN_TOOL_HEIGHT)
    line = level_path.descent_line(model, chair, top[-1], floor_z)
    if not plan.reaches(line, table_tool):
        raise Refused(plan.reach_refusal(line, table_tool, spot) + " -- nothing moved")
    approach, descent = plan.split_approach(line, table_tool, lower_from)
    appr, s_appr = None, None
    if approach:
        k = len(line[0]) - len(descent[0])
        approach = [("approach'", qq) for qq in line[1][1:k]] + [("approach", line[1][k])]
        appr = level_path.timed(top[-1], [qq for _, qq in approach], model, speed)[0]
        s_appr = level_path.check_samples(
            model, chair, appr, up, table_z, "approach", speed, min_bottom=None, vertical=True
        )
    slow = (None, descent[1], np.zeros_like(descent[1]))
    s_line = level_path.check_samples(
        model, chair, slow, up, table_z, "line down", speed, min_bottom=None, vertical=True
    )
    q_meet = plan.hold_point(descent[1], descent[0], table_tool + plan.BOWL_DEPTH)
    back, s_back = back_out(model, np.asarray(descent[1][-1] if q_meet is None else q_meet, dtype=float), table_z)
    return SimpleNamespace(
        height=height,
        knots=top,
        carry=carry,
        s_carry=s_carry,
        table_tool=table_tool,
        floor_z=floor_z,
        line=line,
        approach=approach,
        descent=descent,
        appr=appr,
        s_appr=s_appr,
        s_line=s_line,
        back=back,
        s_back=s_back,
    )


BLEND_S = 1.0  # how long the carry's corners are rounded over
PACES = (1.0, 0.8, 0.6, 0.45, 0.3)  # the rounding and the speed, shares of the full: a tighter corner, taken as gently
OVER_SPOT_M = 0.01  # under the carry's height the hand is this near the line down


def chained(model, chair, place, up, table_z, speed, tool_speed):
    """The plan `place` (mug_plan's) with its carry and approach as one motion that rounds their corners: the hand
    at `tool_speed` (m/s), no joint past JOINT_SPEED x `speed`. Every sample is checked as the carry's are, and the hand
    is only under the carry's height right over the spot. Refused, with the reason, if no pace passes."""
    legs = [place.carry[1]] + ([place.appr[1]] if place.appr is not None else [])
    path = [np.asarray(legs[0][0], dtype=float)]
    for q in rammp_arm._unwrap_from(path[0], np.vstack(legs)):
        if np.max(np.abs(q - path[-1])) > 1e-5:
            path.append(q)
    tools = np.array([model.fk(q)[:3, 3] for q in path])
    joints = np.max(np.abs(np.diff(path, axis=0)), axis=1) / (rammp_arm.JOINT_SPEED * speed)
    seconds = np.maximum(np.linalg.norm(np.diff(tools, axis=0), axis=1) / tool_speed, joints)
    low = min(float(model.fk(q)[2, 3]) for q in legs[0])
    first = None
    for pace in PACES:
        t, q, qd = touch.run(path, seconds / pace, BLEND_S * pace)
        try:
            some = [*range(0, len(t) - 1, 2), len(t) - 1]  # at most 6 mm apart
            s = level_path.check_samples(
                model, chair, (t[some], q[some], qd[some]), up, table_z, "carry", speed, min_bottom=None
            )
            at = np.array([model.fk(x)[:3, 3] for x in q[some]])
            off = np.linalg.norm(at[:, :2] - tools[-1, :2], axis=1)[at[:, 2] < low - 1e-3]
            if off.size and off.max() > OVER_SPOT_M:
                raise Refused(
                    f"carry: {off.max() * 100:.1f} cm from the spot under the carry's height -- nothing moved"
                )
        except Refused as e:
            first = first or e
            continue
        return SimpleNamespace(**{**vars(place), "carry": (t, q, qd), "s_carry": s, "approach": [], "appr": None})
    raise first


def further_down(model, chair, descent, by):
    """The line down `descent` (its tool heights and joints), gone on straight down by `by` m, checked as the rest of it
    is. Refused if the arm can't."""
    zs, qs = descent
    T = model.fk(qs[-1])
    to = T[:3, 3] - [0.0, 0.0, by]
    knots = level_path.search_line(model, chair, qs[-1], to, T[:3, :3], level_path.LINE_KNOT_M, "line down", EASY)
    return np.r_[zs, [model.fk(q)[2, 3] for q in knots]], np.vstack([qs, knots])


def hand_below(model, q):
    """How far (m) the lowest part of the hand (the wrist's last link and all past it) is under the tool frame at q."""
    c, body = model.rb.physics_client_id, model.rb.robot_id
    model.fk(q)
    tool_z = p.getLinkState(body, model.rb.end_effector_id, physicsClientId=c)[4][2]
    links = range(sim.ARM[-1], p.getNumJoints(body, physicsClientId=c))
    return tool_z - min(p.getAABB(body, link, physicsClientId=c)[0][2] for link in links)
