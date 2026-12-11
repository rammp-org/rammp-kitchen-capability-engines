"""place_mug: its own engine (its own button on a tapped table) for a held drink, on place_container's picker and place.

The user taps where the middle of the gripper goes. The hand is made perfectly level first (the map's start), then the
drink is carried there level (mug_path.py), put down and let go, as a container is. Its map (tools/preplan_mug.py) has
a plan for every spot, from that start. A tap where the arm can't place takes the nearest clear spot it can.

    ros2 run place_container place_mug_node --ros-args -p allow_execute:=true -p mug_map:=drink_0deg
"""

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rammp_arm
from capability_engine import Action, run
from capability_engine.arm import SUCCESSFUL

from . import level_path, lower, mug_path, place_map, plan
from .node import Capability

PARAMS = {
    "mug_map": "",  # the preplanned map: a directory in state_dir/maps/, or a path
    "mug_radius_m": 0.045,  # the drink's: the picker's outline, spot_edge_margin from the table's edge
    "mug_nearest_m": 0.30,  # a tap, or a spot that won't plan, goes to a clear spot that works at most this far; 0: no
    "mug_nearest_s": 30.0,  # ... a spot that won't plan: looked for at most this long
    "mug_carry_speed": 0.14,  # m/s, the hand's on the way to above the spot, without stopping (mug_path.chained)
    "mug_lower_speed": 0.04,  # m/s, down to the table; the last 3 cm above it at half of it (lower.lower_until_touch)
}
MAX_SPEED = {"mug_carry_speed": 0.25, "mug_lower_speed": 0.10}  # m/s
LEVEL_SPEED = 0.3  # speed_scale of getting level: gently, there is a drink in the hand
LEVEL_START_DEG = 0.1  # within this of the map's start, the hand is there
NO_PLAN = "no hand angle plans"  # _place_level's refusal when the spot doesn't plan: nothing has moved


class _AtPhase:
    """An action's ctx that also calls `then` as the action gets to `phase`."""

    def __init__(self, ctx, phase, then):
        self._ctx, self._phase, self._then = ctx, phase, then

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def progress(self, phase, *args, **kwargs):
        if phase == self._phase:
            self._then()
        return self._ctx.progress(phase, *args, **kwargs)


class PlaceMug(Capability):
    ENGINE_ID = "place_mug"
    display_name = "Place drink"
    ITEM = "drink"
    SPEED_UP = 1.0
    actions = [Action("place_mug", "Place Drink on Table")]

    def __init__(self, **node_kwargs):
        super().__init__(**node_kwargs)
        self.mug = {name: self.declare_parameter(name, default).value for name, default in PARAMS.items()}
        for name, most in MAX_SPEED.items():
            if not 0.0 < float(self.mug[name]) <= most:
                raise ValueError(f"{name} is {self.mug[name]} m/s: it must be above 0 and at most {most}")

    def execute(self, action_id, params, ctx):
        try:
            return self._place_here(params, ctx)
        finally:  # nothing held between actions: the plans, the camera's picture
            self._level_memo = self._map_view = self._map_as = None

    def availability(self, instance_id, world_state):
        """Its one action (not Capability's place_here filter), unavailable when it would be refused."""
        offered = super(Capability, self).availability(instance_id, world_state)
        why = "" if self.mock else self._cannot_run()
        for a in offered if why else ():
            a.available, a.reason = False, why
        return offered

    def _cannot_run(self):
        if not self.cfg["allow_execute"]:
            return "placing is switched off on this robot"
        name = self._map_name()
        path = Path(name) if "/" in name else self.state_dir / "maps" / name
        return (
            "" if name and (path / "map.npz").is_file() else "this robot has no map of where the arm can place a drink"
        )

    # -- the picker ---------------------------------------------------------------------------------

    def _map_name(self):
        return str(self.mug["mug_map"] or "")

    def _map_look(self):
        return {**super()._map_look(), "footprint_r": float(self.mug["mug_radius_m"])}

    def _spot_for_tap(self, pmap, view, box, event):
        k, why = super()._spot_for_tap(pmap, view, box, event)
        if k is not None or view.problem:
            return k, why
        xy, _ = place_map.tap_xy(view, box, event)
        near = [] if xy is None else self._nearest(pmap, view, xy)
        if not near:
            return k, why
        k = near[0]
        off = float(np.hypot(pmap.x[k] - xy[0], pmap.y[k] - xy[1]))
        self.get_logger().info(f"place_mug: {why}: the nearest clear spot that works, {off * 100:.0f} cm away")
        return k, ""

    def _nearest(self, pmap, view, xy):
        """The map's spots on the table with nothing on them within mug_nearest_m of xy, nearest first: the user hasn't
        looked at these, so (unlike the spot they tap) the camera must see them clear."""
        d = np.hypot(pmap.x - xy[0], pmap.y - xy[1])
        k = np.flatnonzero(view.pick & view.clear & (d <= float(self.mug["mug_nearest_m"])))
        return [int(j) for j in k[np.argsort(d[k], kind="stable")]]

    _map_as = None  # the map as the arm runs it in this action (mug_path.map_for), once it is known

    def _place_map(self):
        return self._map_as or super()._place_map()

    # -- the place ----------------------------------------------------------------------------------

    def _place(self, model, params, execute, ctx, log):
        if float(self.arm.gripper_state().position) < 0.05 and not params.get("allow_empty_gripper", False):
            raise plan.Refused("the gripper is open: it isn't holding a drink -- nothing moved")
        self._check_tool_frame(model, self._joints(), log)  # before the arm goes anywhere on the model's word
        self._get_level(model, self._spot(params, log)[1], execute, ctx, log)
        return super()._place(model, params, execute, ctx, log)

    def _get_level(self, model, table_z, execute, ctx, log):
        """The hand perfectly level, always at the same pose: the map's start, which its plans run from. Anywhere else
        the arm goes there first, checked (mug_path.to_start)."""
        self._map_as = None
        try:
            pmap = self._place_map()
        except place_map.UNREADABLE as e:
            raise plan.Refused(f"the map {self._map_name()!r} can't be read ({e}) -- nothing moved") from e
        q = np.asarray(self.arm.raw_joints(), dtype=float)
        self._map_as = mug_path.map_for(pmap, model, q)
        goal, R, R_goal = self._map_as.q0, model.fk(q)[:3, :3], model.fk(self._map_as.q0)[:3, :3]
        self._R0 = R_goal
        off = float(np.degrees(np.max(np.abs(plan.wrap(q - goal)))))
        if off <= LEVEL_START_DEG:
            return
        ctx.checkpoint()
        chair = self._chair(model)
        up = level_path.up_in_tool(R_goal)
        chair.set_container(up)  # the drink too stays clear of the chair and user, not only the arm
        if model.fk(q)[2, 3] < table_z:
            raise plan.Refused("can't get level from here: the hand is lower than the table -- nothing moved")

        def over_table(at):
            return float(model.fk(at)[2, 3]) - mug_path.BELOW - table_z

        samples = mug_path.to_start(model, chair, q, goal, up, LEVEL_SPEED, over_table)
        down = float(-np.degrees(np.arcsin(np.clip(R[2, 2], -1.0, 1.0))))
        log(
            f"the hand points {down:.1f} deg down, {off:.1f} deg of joints from the level start: going there first "
            f"({samples[0][-1]:.1f} s)"
        )
        if not execute:
            return
        self._ready()
        ctx.checkpoint()
        ctx.progress("level", 0.0, "Leveling the drink first. The arm is moving.", pausable=False)
        res = self.arm.execute_joint_trajectory(
            rammp_arm.JOINTS, list(zip(*samples, strict=True)), path_tolerance=rammp_arm.PATH_TOL_RAD
        )
        if res.error_code != SUCCESSFUL:
            raise plan.Refused(
                "STOPPED getting level, nothing let go: "
                + plan.explain_failure(f"level ended {res.error_code} {res.error_string}", ["level"])
            )
        self._map_as = self._map_as.near(self.arm.raw_joints())  # a joint may read a whole turn on from the goal

    def _place_level(self, model, spot, table_z, q_now, execute, ctx, log):
        """The place at `spot`, or where it doesn't plan, at the nearest clear map spot that does (said in the log and
        on the panel). Only a refusal to plan, before the drink moved, moves the spot."""
        try:
            return super()._place_level(model, spot, table_z, q_now, execute, ctx, log)
        except plan.Refused as e:
            view = getattr(self, "_map_view", None)
            if not str(e).startswith(NO_PLAN) or self._map_spot is None or view is None:
                raise
            refused, asked = e, self._map_spot
        pmap, t0, tried = self._place_map(), time.monotonic(), 0
        for k in self._nearest(pmap, view, spot):
            if k == asked:
                continue
            ctx.checkpoint()
            if time.monotonic() - t0 > float(self.mug["mug_nearest_s"]):
                break
            tried += 1
            at = np.array([pmap.x[k], pmap.y[k]])
            off = float(np.hypot(*(at - np.asarray(spot))))
            self._map_spot, self._hand_first = k, str(pmap.hand[k])
            self._map_route = tuple(tuple(float(c) for c in p) for p in pmap.route(k))
            ctx.progress(
                "nearest",
                0.0,
                f"The arm can't place it there. Trying a clear spot {off * 100:.0f} cm away.",
                pausable=False,
            )
            log(f"the spot doesn't plan: trying x={at[0]:.3f} y={at[1]:.3f}, {off * 100:.0f} cm from it")
            try:
                result = super()._place_level(model, at, table_z, q_now, execute, ctx, log)
                return {**result, "placed_at": [float(v) for v in at]}  # not where the goal said
            except plan.Refused as e:
                if not str(e).startswith(NO_PLAN):
                    raise
        raise plan.Refused(f"{refused} -- and none of the {tried} nearest spots tried plans")

    def _lower_and_let_go(self, model, spot, table_z, q_now, descent, info, ctx, log, up_tool=None):
        def touched():
            off = level_path.tilt_from(model.fk(self._joints())[:3, :3], up_tool)
            log(f"on the table, before letting go: the hand is {off:.1f} deg off level")

        ctx = _AtPhase(ctx, "open", touched)
        return super()._lower_and_let_go(model, spot, table_z, q_now, descent, info, ctx, log, up_tool=up_tool)

    def _as_run(self, model, chair, p, up, table_z, speed, log):
        """The carry and the approach as one motion that doesn't stop on the way, and the line down as far under the
        table as the hand may come, so that its command still goes well past the hand there: the touch is read by it."""
        try:
            down = mug_path.further_down(model, chair, p.descent, lower.UNDER_TABLE)
            p = SimpleNamespace(**{**vars(p), "descent": down})  # a copy: `p` may be run again
        except plan.Refused as e:
            log(f"the arm can't go further down than the plan's line here ({e})")
        before = p.carry[0][-1] + (p.appr[0][-1] if p.appr is not None else 0.0)
        try:
            p = mug_path.chained(model, chair, p, up, table_z, speed, float(self.mug["mug_carry_speed"]))
        except plan.Refused as e:
            log(f"the carry can't be run without its stops ({e}): run with them, {before:.1f} s")
            return p
        log(f"the carry and the approach in one motion: {p.carry[0][-1]:.1f} s instead of {before:.1f} s")
        return p

    def _lower(self, model, descent, cfg, rec, log):
        below = mug_path.hand_below(model, descent[1][0])
        cfg = {**cfg, "mug_lower_speed": self.mug["mug_lower_speed"]}
        return lower.lower_until_touch(self.arm, model, descent, cfg, below, rec, log)

    # -- its planning -------------------------------------------------------------------------------

    def _chair(self, model):
        key = model.rb.physics_client_id
        if getattr(self, "_chair_cache", None) is None or self._chair_cache[0] != key:
            self._chair_cache = (key, mug_path.DrinkChair(model))
        return self._chair_cache[1]

    def _hand_headings(self, spot):
        out = [(mug_path.hand_name(t), mug_path.heading(self._R0, t)) for t in mug_path.TURNS]
        first = getattr(self, "_hand_first", "")
        return sorted(out, key=lambda h: h[0] != first)  # the map's first; the rest keep their order

    def _plan_level_sim(self, model, chair, q0, up, spot, table_z, heading, speed, route=()):
        R0 = model.fk(q0)[:3, :3]
        h = mug_path.heading(R0, 0)
        deg = float(np.degrees(np.arctan2(h[0] * heading[1] - h[1] * heading[0], h @ heading)))
        args = (model, chair, self._plan_back_out, q0, up, spot, table_z, deg, route, speed, self.cfg["lower_from"])
        try:
            return mug_path.mug_plan(*args, mug_path.EASY)
        except plan.Refused:
            return mug_path.mug_plan(*args)


def main():
    run(PlaceMug)


if __name__ == "__main__":
    main()
