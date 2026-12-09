"""The lid's spot picked by the user on a preplanned map (press_demo --lid-map).

Offline (tasks/lid_map_build): from one holding pose (the hand straight down, the lid level under it), the carry to
over every spot of a grid on the counter is planned as every carry is (reach_lid_off.plan_carry: the planner's path,
held out of the chair and its user) and kept, its joint path only (the runner times every leg).

In a run, after the lift and the clear:
1. the arm takes the lid to the holding pose (planned there and then, the lid kept over the canister's top);
2. the run asks the engine for a spot (`@@ {"pick": ...}` on stdout, pick_request): the engine shows the user the
   scene camera's live picture with the spots whose carry planned in full colour, the open container's no-land
   circle and the spots already tried dimmed, and says {"lid_spot": i} on stdin, or {"stop": true} for the lid
   back on the box (also where no spot is picked in time);
3. spot i's stored carry, asked again of this run's canister and the body check's boxes, then the set-down's lines
   from its hover, made here (reach_lid_off.setdown_after), and flown as every set-down is (_fly_carry, watched);
4. a set-down that feels no table: back up, back to the holding pose, the spot set aside, and the user asked again
   (MapPick.again), at most reach_lid_off.SETDOWN_SPOTS spots.
Nothing else picks the spot: there is no fallback to the run's own spot search.
"""

import json
import lzma
import math
import sys
import time
from pathlib import Path

import numpy as np
from map_picker import SpotMap

from box_opening import LOGGER as log
from box_opening.models.container import ContainerPose
from box_opening.primitives.core import PlanState, _full_world
from box_opening.runtime.guards import sanity_violations
from box_opening.runtime.legs import Kind, Leg
from box_opening.runtime.retime import positions_to_traj

PICK_MARK = "@@ "  # press_demo.LINE_UP_MARK: the engine reads such a line as a message (node.Run._read)
# the arm stands within this of the holding pose (rad, any joint) before a stored carry flies: well inside the
# runner's DRIFT_REPLAN_RAD (0.04), past which it would plan the leg again rather than fly it as stored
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
BLOCKED_NEAR_BOX = "that's too near the open container"
BLOCKED_TRIED = "no table was felt there"


class LidMap(SpotMap):
    """A lid map (lid_map_build): SpotMap's arrays, and per spot `yaw` (rad, the spot's set-down yaw), and
    plans/<i>.json.xz: {"names": joint names, "q": the carry's joint path from the holding pose (rad), "quat": the
    set-down attitude, "hover": where the carry ends, "contact": where it was planned to meet the table}."""

    def __init__(self, path):
        super().__init__(path)
        if "yaw" not in self.extra:
            raise ValueError(f"{path}: not a lid map (no yaw per spot)")
        self.yaw = np.asarray(self.extra["yaw"], float)
        self._plans = {}

    def plan(self, i):
        """Spot i's stored carry (a dict, see the class), or None where the map has none."""
        i = int(i)
        if i not in self._plans:
            f = Path(self.path) / "plans" / f"{i}.json.xz"
            if not (0 <= i < len(self.x)) or not self.ok[i] or not f.exists():
                return None
            self._plans[i] = json.loads(lzma.decompress(f.read_bytes()))
        return self._plans[i]


def load(path):
    return LidMap(path)


def save_plan(out, i, names, q, quat, hover, contact):
    """lid_map_build's: spot i's stored carry, as LidMap.plan reads it."""
    blob = {
        "names": list(names),
        "q": [[float(v) for v in p] for p in q],
        "quat": [float(v) for v in quat],
        "hover": [float(v) for v in hover],
        "contact": [float(v) for v in contact],
    }
    (Path(out) / "plans" / f"{int(i)}.json.xz").write_bytes(lzma.compress(json.dumps(blob).encode()))


def _quat_angle(a, b):
    d = abs(float(np.dot(np.asarray(a, float), np.asarray(b, float))))
    return 2.0 * math.acos(min(1.0, d))


def blocked(ctx, lmap, tried):
    """Per map spot, why it can't be picked this run ("" where it can): inside the open container's no-land radius
    (reach_lid_off.no_land_radius, round every place the run has the box), or within a lid of a spot already tried
    and felt no table at (`tried`: [(x, y)])."""
    from box_opening.tasks import reach_lid_off as rlo

    out = np.full(len(lmap.x), "", dtype=object)
    r = rlo.no_land_radius(ctx.model)
    for x, y in rlo.box_centres(ctx):
        out[np.hypot(lmap.x - x, lmap.y - y) < r] = BLOCKED_NEAR_BOX
    lid_d = max(float(ctx.model.lid_dims[0]), float(ctx.model.lid_dims[1]))
    for x, y in tried:
        out[(np.hypot(lmap.x - x, lmap.y - y) < lid_d) & (out == "")] = BLOCKED_TRIED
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
            "lid_r": 0.5 * max(float(ctx.model.lid_dims[0]), float(ctx.model.lid_dims[1])),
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


def to_hold(ctx, cfg, runner, hold):
    """The lid from where the arm stands to the holding pose `hold` (rad), planned now (the planner's path; held out
    of the chair and its user and kept over the canister's top as every carry is), flown. None, or why not (the
    arm still where it was: nothing flew, or it stopped and holds: `moved`). Returns (why, moved)."""
    from box_opening.runtime import approach
    from box_opening.runtime import kinematics as kin
    from box_opening.tasks import reach_lid_off as rlo
    from box_opening.tasks import reach_press as rp

    runner.wait_still("the lid's holding pose")
    q = [float(v) for v in ctx.client.joints()]
    if max(abs(a - b) for a, b in zip(q, hold, strict=False)) <= AT_HOLD_RAD:
        return None, False
    chain = approach._chain()
    world = _full_world(ctx)
    try:
        leg, _st = rp._plan_motion(
            ctx, PlanState(joints=q, chain=0), "lid:to-hold", ("joints", list(hold)), world, rlo.TRANSIT_SPEED
        )
    except RuntimeError as e:
        return "the way to the holding pose does not plan (%s)" % rp._short(e), False
    leg.traj = approach.on_branch_of(leg.traj, q)
    pts = [list(p.positions) for p in leg.traj.points]
    bad = sanity_violations(leg.traj, rlo.SANITY_MARGIN_RAD)
    why = ("it swings wide (%s)" % "; ".join(bad)) if bad else kin.body_refusal(chain, pts)
    if why is None:
        why = rlo.lid_low_over_box(ctx, pts, q)
    if why is not None:
        return "the way to the holding pose: %s" % why, False
    leg.goal_joints = [float(v) for v in pts[-1]]
    leg.gains = rlo.dp.COMPLIANT_GAINS
    log.info("[press_demo] the lid to its HOLDING POSE, for the user to pick its spot (%s)" % leg.name)
    res = runner.run([leg], execute=True)
    if not all(r.ok for r in res):
        last = res[-1]
        return "the way to the holding pose %s (%s)" % (
            "stopped" if rlo._started(last) else "did not start",
            last.detail or last.outcome,
        ), rlo._started(last)
    return None, False


def stored_carry(ctx, cfg, lmap, k, spot_z):
    """Spot k's stored carry from the holding pose, made into a Carry (reach_lid_off.setdown_after: the set-down's
    lines from its hover down to `spot_z`, this run's table under the lid) and asked again of what this run knows:
    the canister (lid_low_over_box), the body check's boxes as they stand (carry_refusal: the chair, its user, the
    counter's edges this run mapped), a path that swings wide. Returns (Carry, drop, None) or (None, None, why)."""
    from box_opening.runtime import approach
    from box_opening.runtime import kinematics as kin
    from box_opening.tasks import reach_lid_off as rlo

    p = lmap.plan(k)
    if p is None:
        return None, None, "the map has no carry to spot %d" % k
    drop = ContainerPose((float(lmap.x[k]), float(lmap.y[k]), float(spot_z)), float(lmap.yaw[k]))
    quat, contact, _hover = rlo.setdown_poses(ctx, drop)
    if _quat_angle(quat, p["quat"]) > QUAT_TOL_RAD:
        return (
            None,
            None,
            "the map's set-down attitude there isn't this run's (%.1f deg apart): rebuild the map"
            % (math.degrees(_quat_angle(quat, p["quat"]))),
        )
    quat = [float(v) for v in p["quat"]]
    hover = [float(v) for v in p["hover"]]
    if hover[2] < contact[2] + rlo.SETDOWN_SLOW_M + HOVER_ABOVE_SLOW_M:
        return (
            None,
            None,
            "the carry ends %.0f mm over the table, too low for the set-down's way down"
            % (1000 * (hover[2] - contact[2])),
        )
    chain = approach._chain()
    world = _full_world(ctx)
    pts = [[float(v) for v in q] for q in p["q"]]
    leg = Leg(
        name="lid:carry",
        kind=Kind.MOTION,
        traj=positions_to_traj(p["names"], pts),
        speed=rlo.TRANSIT_SPEED,
        guard=None,
        world=world[0],
        world_path=str(world[1]),
        chain=0,
        target=("pose", hover, quat),
        goal_joints=pts[-1],
    )
    bad = sanity_violations(leg.traj, rlo.SANITY_MARGIN_RAD)
    why = ("the stored carry swings wide (%s)" % "; ".join(bad)) if bad else kin.body_refusal(chain, pts)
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

    def __init__(self, ctx, cfg, runner, eyes, lmap, hold):
        from box_opening.tasks import reach_lid_off as rlo

        self.ctx, self.cfg, self.runner, self.eyes = ctx, cfg, runner, eyes
        self.lmap, self.hold = lmap, [float(v) for v in hold]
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
        why, moved = to_hold(ctx, self.cfg, runner, self.hold)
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
        """The lid back on the box from where the arm stands (reach_lid_off.put_lid_back). Returns 1."""
        from box_opening.tasks import reach_lid_off as rlo

        return rlo.put_lid_back(self.ctx, self.cfg, self.runner, why)
