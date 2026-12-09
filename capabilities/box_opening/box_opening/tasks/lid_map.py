"""The lid's spot picked by the user on a preplanned map (press_demo --lid-map).

Offline (tasks/lid_map_build, no robot): from one holding pose (the hand straight down, the lid level under it) a
carry to over every spot of a grid on the counter, the lid level and at one height all the way, each held out of the
chair and its user, off the joints' limits and inside the runner's own gate, its set-down's lines solved at the spot
for a table up to 3 cm off the map's. The map keeps every carry's joint path.

In a run, after the lift and the clear:
1. the arm takes the lid to the holding pose, the map's start (planned there and then, the lid kept over the
   container's top);
2. the run asks the engine for a spot (`@@ {"pick": ...}` on stdout, pick_request): the engine shows the user the
   scene camera's live picture with the spots that have a carry in full colour, those this run rules out (blocked)
   dimmed, and says {"lid_spot": i} on stdin, or {"stop": true} for the lid back on the box (also where no spot is
   picked in time);
3. spot i's stored carry flies as it is stored (a plan-free line: the runner flies it or refuses it, and never plans
   another in its place), then the set-down's lines from its end, made here for the table this run measured
   (reach_lid_off.setdown_after), watched as every set-down is (_fly_carry);
4. a set-down that feels no table: the lid is not let go; back up, back to the holding pose, the spot set aside, and
   the user asked again (MapPick.again), at most reach_lid_off.SETDOWN_SPOTS spots.
Nothing else picks the spot: there is no fallback to the run's own spot search.
"""

import json
import math
import sys
import time

import numpy as np
from map_picker import SpotMap

from box_opening import LOGGER as log
from box_opening.models.container import ContainerPose
from box_opening.primitives.core import PlanState, _full_world
from box_opening.runtime.guards import sanity_violations

PICK_MARK = "@@ "  # press_demo.LINE_UP_MARK: the engine reads such a line as a message (node.Run._read)
# the arm stands within this of the holding pose (rad, any joint) before a stored carry flies: well inside the
# runner's DRIFT_REPLAN_RAD (0.04), past which it refuses a plan-free line
AT_HOLD_RAD = 0.02
# a stored carry's hover at least this far over where the slow stretch of the set-down begins (m): the way down
# from it is a line of its own
HOVER_ABOVE_SLOW_M = 0.005
# the set-down's attitude this run (setdown_poses) and the map's at a spot agree within this (rad, the quaternions'
# angle): the map was planned for this container model and this arm's press attitude
QUAT_TOL_RAD = 0.02
# the way back up and to the holding pose after a set-down that felt no table (s): an estimate, a carry's SPOT_S
# less its set-down
HOLD_S = 5.0
# The open container's rim, from its centre (m): the bowl the lid comes off, place_container's plan.BOWL_RADIUS +
# LIP_WIDTH. The container's model (ankou_pink.yaml, 0.105 m across) is the lid's, narrower than the bowl under it
BOWL_RIM_M = 0.0868
Q_UNIT_RAD = 2e-4  # a map's joint angles are kept as whole numbers of this (int16)
XYZ_UNIT_M = 1e-4  # ... and its tool positions of this
BLOCKED_NEAR_BOX = "that's too near the open container"
BLOCKED_OVER_BOX = "the lid would pass too low over the open container"
BLOCKED_TRIED = "no table was felt there"


class LidMap(SpotMap):
    """A lid map (lid_map_build): SpotMap's arrays (q0: the holding pose), and per spot `yaw` (rad) and `quat`, the
    set-down's, and its carry: the joint path points path_at[i]:path_at[i+1] of `path_q` (from q0), the tool at each
    of them in `path_xyz` (m)."""

    def __init__(self, path):
        super().__init__(path)
        missing = [k for k in ("yaw", "quat", "path_q", "path_at", "path_xyz") if k not in self.extra]
        if missing:
            raise ValueError(f"{path}: not a lid map (no {', '.join(missing)})")
        e = self.extra
        self.yaw, self.quat = np.asarray(e["yaw"], float), np.asarray(e["quat"], float)
        self.path_q = np.asarray(e["path_q"], float) * Q_UNIT_RAD
        self.path_xyz = np.asarray(e["path_xyz"], float) * XYZ_UNIT_M
        self.path_at = np.asarray(e["path_at"], int)
        n = len(self.x)
        if len(self.path_at) != n + 1 or not (self.path_at[-1] == len(self.path_q) == len(self.path_xyz)):
            raise ValueError(f"{path}: the carries' points and their index differ in length")
        if not np.array_equal(np.diff(self.path_at) >= 2, self.ok):
            raise ValueError(f"{path}: a spot marked reachable has no carry, or one that isn't has")
        starts = self.path_q[self.path_at[:-1][self.ok]]
        if np.abs(starts - self.q0).max() > 2 * Q_UNIT_RAD:
            raise ValueError(f"{path}: a carry doesn't start at the holding pose")

    def plan(self, i):
        """Spot i's stored carry, (joint points (n, 7), tool positions (n, 3)), or None where the map has none."""
        i = int(i)
        if not 0 <= i < len(self.x) or not self.ok[i]:
            return None
        at = slice(self.path_at[i], self.path_at[i + 1])
        return self.path_q[at], self.path_xyz[at]


def load(path):
    return LidMap(path)


def save(out, x, y, q0, table_z, step, yaw, quat, paths, xyz):
    """lid_map_build's: the map at directory `out`, as LidMap reads it. `paths`, `xyz`: per spot its carry's joint
    points and the tool at them, None where it has none."""
    from pathlib import Path

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    some = [np.asarray(p, float) for p in paths if p is not None]
    tool = [np.asarray(p, float) for p in xyz if p is not None]
    np.savez_compressed(
        out / "map.npz",
        x=np.asarray(x, float),
        y=np.asarray(y, float),
        ok=np.array([p is not None for p in paths]),
        q0=np.asarray(q0, float),
        table_z=float(table_z),
        step=float(step),
        yaw=np.asarray(yaw, np.float32),
        quat=np.asarray(quat, float),
        path_at=np.cumsum([0] + [0 if p is None else len(p) for p in paths]).astype(np.int32),
        path_q=np.round(np.concatenate(some) / Q_UNIT_RAD).astype(np.int16),
        path_xyz=np.round(np.concatenate(tool) / XYZ_UNIT_M).astype(np.int16),
    )


def _quat_angle(a, b):
    d = abs(float(np.dot(np.asarray(a, float), np.asarray(b, float))))
    return 2.0 * math.acos(min(1.0, d))


def lid_radius(model):
    return 0.5 * max(float(model.lid_dims[0]), float(model.lid_dims[1]))


def no_land_radius(model):
    """How near the container's centre the lid's centre may never be set down (m): the run's own
    (reach_lid_off.no_land_radius), or the bowl's rim, the lid and the same gap between them, where that is more."""
    from box_opening.tasks import reach_lid_off as rlo

    return max(rlo.no_land_radius(model), BOWL_RIM_M + lid_radius(model) + rlo.NO_LAND_CLEAR_M)


def blocked(ctx, lmap, tried):
    """Per map spot, why it can't be picked this run ("" where it can): inside the open container's no-land radius
    (round every place the run has it); its stored carry brings the lid over the container lower than the top it came
    off (reach_lid_off.lid_low_over_box's question, asked of every stored carry at once from its kept tool positions:
    the hand points straight down all the way, so the lid's lowest point is as far under the tool as at the holding
    pose); or within a lid of a spot already tried (`tried`: [(x, y)])."""
    from box_opening.tasks import reach_lid_off as rlo

    out = np.full(len(lmap.x), "", dtype=object)
    near, lid_r = no_land_radius(ctx.model), lid_radius(ctx.model)
    for x, y in tried:
        out[np.hypot(lmap.x - x, lmap.y - y) < 2 * lid_r] = BLOCKED_TRIED
    _xy, low = rlo._lid_along(ctx, [list(lmap.q0)], list(lmap.q0))
    hang = float(lmap.path_xyz[0, 2]) - float(low[0])  # the lid's lowest point under the tool
    under = lmap.path_xyz[:, 2] - hang < rlo.box_top_z(ctx)
    spot = np.repeat(np.arange(len(lmap.x)), np.diff(lmap.path_at))
    for x, y in rlo.box_centres(ctx):
        over = np.hypot(lmap.path_xyz[:, 0] - x, lmap.path_xyz[:, 1] - y) < BOWL_RIM_M + lid_r
        out[np.unique(spot[under & over])] = BLOCKED_OVER_BOX
    for x, y in rlo.box_centres(ctx):
        out[np.hypot(lmap.x - x, lmap.y - y) < near] = BLOCKED_NEAR_BOX
    return out


def pick_request(ctx, lmap, n, blocked_why, why_again=None):
    """The {"pick": ...} message the engine shows the picker from: the map (its directory: the engine loads the same
    one), the scene camera (its colour and depth topics, intrinsics and pose in the arm's frame, as this run uses
    them), the lid's radius, the spots that can't be picked and why, and why it asks again (None the first time)."""
    loc = ctx.scene_locator
    grab = loc.grab
    T = loc.base_to_color()
    if T is None or grab.k is None:
        raise RuntimeError("the scene camera's pose or intrinsics are not known: the picker has no picture")
    by_why = {}
    for k, w in enumerate(blocked_why):
        if w:
            by_why.setdefault(str(w), []).append(k)
    return {
        "pick": {
            "n": int(n),
            "map": lmap.path,
            "map_id": lmap.id,
            "frame": ctx.worlds.base_frame,
            "color": grab._color_topic,
            "depth": grab._depth_topic,
            "K": np.asarray(grab.k, float).reshape(3, 3).tolist(),
            "T": np.asarray(T, float).reshape(4, 4).tolist(),
            "lid_r": lid_radius(ctx.model),
            "blocked": by_why,
            "again": why_again,
        }
    }


def ask(ctx, runner, msg):
    """Say `msg` to the engine and wait for its answer on stdin (ctx.ear, press_demo.LineUpEar): the spot's index,
    or None for the lid back on the box (a stop, the pipe closed). A cancel (Ctrl+C) raises KeyboardInterrupt.
    The wait is noted (lid_pick rows), and the run's clock does not count it (reach_lid_off.RunClock)."""
    ear = getattr(ctx, "ear", None)
    if ear is None:
        return None
    ear.again()
    t0 = time.monotonic()
    runner.note("lid_pick", stage="asked", n=msg["pick"]["n"], again=msg["pick"]["again"])
    sys.stdout.write(PICK_MARK + json.dumps(msg) + "\n")
    sys.stdout.flush()
    while not ear.heard():
        if getattr(getattr(ctx.client, "_abort", None), "requested", False):
            raise KeyboardInterrupt
        time.sleep(0.05)
    spot = getattr(ear, "spot", None) if ear.go else None
    waited = time.monotonic() - t0
    runner.note("lid_pick", stage="answered", spot=spot, waited_s=round(waited, 2))
    clock = getattr(ctx, "run_clock", None)
    if clock is not None:
        clock.pause(waited)
    return spot


def to_joints(ctx, runner, goal, name, what, floor_z=None):
    """The lid from where the arm stands to the joints `goal` (rad), planned now (the planner's path; held out of the
    chair and its user and kept over the container's top as every carry is, or, `floor_z`, over that height it has
    passed at already), flown as the leg `name`. Returns (why not, or None; whether the arm moved and stopped)."""
    from box_opening.runtime import approach
    from box_opening.runtime import kinematics as kin
    from box_opening.runtime.branches import nearest_branch
    from box_opening.tasks import reach_lid_off as rlo
    from box_opening.tasks import reach_press as rp

    runner.wait_still(what)
    q = [float(v) for v in ctx.client.joints()]
    goal = [float(v) for v in nearest_branch([float(v) for v in goal], q)]  # the turn of each free joint nearest
    if max(abs(a - b) for a, b in zip(q, goal, strict=True)) <= AT_HOLD_RAD:
        return None, False
    chain = approach._chain()
    world = _full_world(ctx)
    try:
        leg, _st = rp._plan_motion(
            ctx, PlanState(joints=q, chain=0), name, ("joints", list(goal)), world, rlo.TRANSIT_SPEED
        )
    except RuntimeError as e:
        return "the way to %s does not plan (%s)" % (what, rp._short(e)), False
    leg.traj = approach.on_branch_of(leg.traj, q)
    pts = [list(p.positions) for p in leg.traj.points]
    bad = sanity_violations(leg.traj, rlo.SANITY_MARGIN_RAD)
    why = ("it swings wide (%s)" % "; ".join(bad)) if bad else kin.body_refusal(chain, pts)
    if why is None:
        why = rlo.lid_low_over_box(ctx, pts, q, **({} if floor_z is None else {"floor_z": floor_z}))
    if why is not None:
        return "the way to %s: %s" % (what, why), False
    leg.goal_joints = [float(v) for v in pts[-1]]
    leg.gains = rlo.dp.COMPLIANT_GAINS
    log.info("[press_demo] the lid to %s (%s)" % (what, leg.name))
    res = runner.run([leg], execute=True)
    if not all(r.ok for r in res):
        last = res[-1]
        return "the way to %s %s (%s)" % (
            what,
            "stopped" if rlo._started(last) else "did not start",
            last.detail or last.outcome,
        ), rlo._started(last)
    return None, False


def to_hold(ctx, runner, hold):
    """The lid to the holding pose `hold` (rad): to_joints'."""
    return to_joints(ctx, runner, hold, "lid:to-hold", "the lid's holding pose")


def to_lift_top(ctx, runner):
    """The lid from the holding pose back to where its lift off the container ended (ctx.lid_lifted's top), for it to
    go back on the way it came off: to_joints', the lid no lower over the container than it was there."""
    from box_opening.tasks import reach_lid_off as rlo

    top = [float(v) for v in ctx.lid_lifted.q_top]
    _xy, low = rlo._lid_along(ctx, [top], [float(v) for v in ctx.client.joints()])
    return to_joints(ctx, runner, top, "lid:to-box", "over the container", floor_z=float(low[0]))


def stored_carry(ctx, cfg, lmap, k, spot_z):
    """Spot k's stored carry from the holding pose as a Carry: its joint path flown as it is kept (a plan-free line),
    then the set-down's lines from its end down to `spot_z`, this run's table under the lid
    (reach_lid_off.setdown_after). Asked again of what only this run knows: the set-down's attitude for its container
    model, the container (lid_low_over_box), the body check's boxes as they stand (carry_refusal: the chair, its
    user, the counter's edges it mapped). Returns (Carry, drop, None) or (None, None, why)."""
    from box_opening.runtime import approach
    from box_opening.runtime import kinematics as kin
    from box_opening.tasks import depth_press as dp
    from box_opening.tasks import reach_lid_off as rlo
    from box_opening.tasks import reach_press as rp

    got = lmap.plan(k)
    if got is None:
        return None, None, "the map has no carry to spot %d" % k
    drop = ContainerPose((float(lmap.x[k]), float(lmap.y[k]), float(spot_z)), float(lmap.yaw[k]))
    quat, contact, _hover = rlo.setdown_poses(ctx, drop)
    off = _quat_angle(quat, lmap.quat[k])
    if off > QUAT_TOL_RAD:
        return None, None, "the map's set-down attitude there isn't this run's (%.1f deg apart)" % math.degrees(off)
    path, tool = got
    hover = [float(v) for v in tool[-1]]
    if hover[2] < contact[2] + rlo.SETDOWN_SLOW_M + HOVER_ABOVE_SLOW_M:
        return (
            None,
            None,
            "its carry ends %.0f mm over the table, too low for the set-down's way down"
            % (1000 * (hover[2] - contact[2])),
        )
    # the same path on the turn of each joint the arm stands on (the driver reports a free joint within half a turn)
    turns = 2.0 * np.pi * np.round((np.asarray(ctx.client.joints(), float) - path[0]) / (2.0 * np.pi))
    pts = [[float(v) for v in q] for q in path + turns]
    chain, world = approach._chain(), _full_world(ctx)
    leg = dp.compliant_line(ctx, "lid:carry", pts, quat, rp.free_line_speed(ctx), world)
    bad = sanity_violations(leg.traj, rlo.SANITY_MARGIN_RAD)
    why = ("it swings wide (%s)" % "; ".join(bad)) if bad else kin.body_refusal(chain, pts)
    if why is None:
        why = rlo.lid_low_over_box(ctx, pts, pts[0])
    if why is not None:
        return None, None, "the stored carry to spot %d: %s" % (k, why)
    carry, why = rlo.setdown_after(ctx, cfg, chain, leg, quat, contact, hover, drop, world)
    if carry is None:
        return None, None, "spot %d's set-down: %s" % (k, why)
    why = rlo.carry_refusal(carry)
    if why is not None:
        return None, None, "spot %d: %s" % (k, why)
    return carry, drop, None


class MapPick:
    """The user's picks on the lid map for one run: the spots tried (felt no table there) and how many. Handed to
    _fly_carry / _release_and_home as their `search`: a set-down that feels no table comes back here (again)
    instead of reach_lid_off.another_spot."""

    def __init__(self, ctx, cfg, runner, eyes, lmap):
        from box_opening.tasks import reach_lid_off as rlo

        self.ctx, self.cfg, self.runner, self.eyes = ctx, cfg, runner, eyes
        self.lmap, self.hold = lmap, [float(v) for v in lmap.q0]
        self.tried = []  # (x, y) of each spot that felt no table
        self.spots = 0  # set-downs flown (reach_lid_off's search.spots: the run's spot count)
        self.clock = rlo.RunClock(runner)
        ctx.run_clock = self.clock  # ask() pauses it while the user picks

    def run(self, why_again=None):
        """The holding pose, the user's pick, the stored carry flown and set down (reach_lid_off._fly_carry); the
        lid back on the box where the user says so, no spot is picked, the run's checks refuse every spot picked
        in turn, or the spots run out. Returns the exit code."""
        from box_opening.tasks import reach_lid_off as rlo

        ctx, runner = self.ctx, self.runner
        why, moved = to_hold(ctx, runner, self.hold)
        if why is not None:
            if moved:
                log.info("[press_demo] STOP: %s — the arm holds the lid" % why)
                rlo.rp.let_go(ctx)
                return 1
            return rlo.put_lid_back(ctx, self.cfg, runner, why)
        if self.spots:
            # another spot after one that felt no table: only with time for its flight and the way back to the box
            # after it (reach_lid_off.SPOT_S's note), the user's picking not counted (RunClock.pause)
            left = self.clock.left_s()
            need = rlo.SPOT_S + HOLD_S + rlo.BOX_S + rlo.END_S
            if left is not None and left < need:
                return self._back(
                    "no time for another spot and the way back to the box after it (%.0f s left, %.0f needed)"
                    % (max(left, 0.0), need)
                )
        _node, watcher, scene_fix, _scene_q = self.eyes
        table_z = rlo._table_z(watcher, scene_fix, ctx.cpose)
        spot_z, moved_z = rlo.setdown_table_z(ctx, table_z, scene_fix)
        rlo._say_setdown_table(spot_z, moved_z, table_z)
        while True:
            if self.spots >= rlo.SETDOWN_SPOTS:
                return self._back("%d spots were tried" % self.spots)
            try:
                msg = pick_request(ctx, self.lmap, self.spots + 1, blocked(ctx, self.lmap, self.tried), why_again)
            except RuntimeError as e:
                return self._back(str(e))
            k = ask(ctx, runner, msg)
            if k is None:
                return self._back("the user asked for the lid back on the box, or picked no spot")
            carry, drop, why = stored_carry(ctx, self.cfg, self.lmap, int(k), spot_z)
            if carry is None:
                log.info("[press_demo] the picked spot is refused: %s — asking again" % why)
                runner.note("lid_pick", stage="refused", spot=int(k), why=why)
                self.tried.append((float(self.lmap.x[int(k)]), float(self.lmap.y[int(k)])))
                why_again = "the arm can't put the lid there after all (%s)" % why
                continue
            self.spots += 1
            runner.note(
                "lid_spot",
                xyz=[round(v, 4) for v in drop.xyz],
                tier="picked",
                chosen="by the user, on the lid map",
                map_spot=int(k),
                spot=self.spots,
            )
            log.info(
                "[press_demo] ONE MOTION: the stored carry to spot %d [%.2f, %.2f], picked by the user, and down onto "
                "the table" % (int(k), drop.xyz[0], drop.xyz[1])
            )
            return rlo._fly_carry(ctx, self.cfg, runner, carry, drop, "picked", self)

    def again(self, carry, drop, felt):
        """The set-down at `drop` felt no table (`felt`, the watch's words), the lid in the fingers: back up, the
        spot set aside, back to the holding pose and the user asked again (run). Returns the exit code."""
        from box_opening.tasks import reach_lid_off as rlo

        self.tried.append((float(drop.xyz[0]), float(drop.xyz[1])))
        self.runner.note("lid_spot_left", spot=self.spots, xyz=[round(float(v), 4) for v in drop.xyz], why=felt)
        log.info(
            "[press_demo] SET-DOWN: no table felt at [%.2f, %.2f] — %s; the lid is not let go: up with it, back to "
            "the holding pose, and the user picks again" % (drop.xyz[0], drop.xyz[1], felt)
        )
        code = rlo._back_up(self.ctx, self.runner, carry, felt, _full_world(self.ctx))
        if code is not None:
            return code
        return self.run(why_again="no table was felt where the lid went down (%s)" % felt)

    def _back(self, why):
        """The lid back on the container from the holding pose: to where its lift ended, then down the way it came up
        (reach_lid_off.put_lid_back, which goes straight from where the arm stands where the way to there did not
        start). Returns 1."""
        from box_opening.tasks import reach_lid_off as rlo

        stopped, moved = None, False
        if getattr(self.ctx.lid_lifted, "q_top", None) is not None:  # (else put_lid_back says there is no lift)
            stopped, moved = to_lift_top(self.ctx, self.runner)
        if stopped is not None and moved:
            log.info("[press_demo] STOP: %s — the arm holds the lid" % stopped)
            rlo.rp.let_go(self.ctx)
            return 1
        return rlo.put_lid_back(self.ctx, self.cfg, self.runner, why)
