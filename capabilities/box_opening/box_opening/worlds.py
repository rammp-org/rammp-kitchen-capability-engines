"""The planner's world: the one its deployment starts it with, never one
box opening makes.

Box opening sends the planner no world (owner, 2026-10-29: "we need to be
using the standard world empty yaml that everyone is using. we need to not
dynamically populate objects into the yaml and we need to move away from
statically adding a table"). The planner plans in the world it was started
with, rammp_curobo's world_empty.yaml on flatbot (the arm and nothing else),
and it refuses an empty scene sent at runtime (core/rammp_curobo/world.py:
compose_cuboids allows one only when the planner is built), so there is
nothing to send: PlannerClient.set_world sends nothing. What stands on the
table — the table itself, the box, what the cameras see — is the mission's
own, measured each run, and keeps no place in any planner world.

WorldStore keeps the run's measured table (table_top_z, table_extent) and
the bench file's robot settings; push_name names a leg's world (callers
gate on the name's prefix, "full"/"bench"/"interaction") and gives the
planner's: PLANNER_WORLD.

One exception, the owner's (2026-11-12): while a way HOME is planned the
planner is handed the table the run measured, and nothing else. The planner
knowing no table planned HOME through it (24 of 344 poses over a 29 in
table, and from both poses the arm was left in on 2026-11-10), and checking
its plans afterwards (core.under_table) refused what it could have planned
around: with the table in its world every one of those poses homed, plans
only, on the robot's planner. It is handed over as every capability hands
the planner an obstacle (#88): one box (TABLE_BOX) through the planner's
update_scene, replacing the boxes added to its world, and cleared the same
way when the plans are made (PlannerClient.set_world, planner_own_world).
No file is written and no path or world name is sent. Only where the
deployment switches it on (PLANNER_TABLE_BOX_ENV; off without it, and
everything above holds as it did), and nothing of it is kept from one run
to the next.
"""

import os
from contextlib import contextmanager

from box_opening import LOGGER as log
from box_opening.constants import load_yaml

# The world the planner holds, by name: rammp_curobo's own, the deployment's
# (configs/world_empty.yaml on flatbot)
PLANNER_WORLD = "world_empty.yaml"
# The margins box opening's own clearances over the box stand on (they were
# the container cuboid's err-tall top and the planner's per-side padding
# while box opening wrote the box into the planner's world; reach_press's
# clears keep the hand above them still)
ERR_TALL_M = 0.02
PLANNER_PADDING_M = 0.02
# What the cameras saw standing on the table, as clear_table.obstacle_boxes
# names its cuboids (perception/lid_room_view draws them)
SEEN_PREFIX = "seen_"


# The switch (the node's planner_table_box): "1" and the planner is handed the run's measured table, a box,
# while a way HOME is planned; anything else (the default) and box opening sends the planner nothing
PLANNER_TABLE_BOX_ENV = "BOX_OPENING_PLANNER_TABLE_BOX"
# The planner's table, as it stands padded: its top this far under the top
# the cameras measured. A hand resting near the table has buffered spheres
# reaching the measured top, and at the exact height the planner refuses
# such a start (2026-11-12, plans only: 21 of 28 poses homed at 0, 28 of 28
# at 20 mm); core.under_table still judges every plan at the measured top
HOME_TABLE_DROP_M = 0.02
HOME_TABLE_DEPTH_M = 1.0  # a block, not a slab: nothing is planned under the top
TABLE_BOX = "box_opening_table"


def planned_top_z(model, cpose):
    """The height box opening's clears over the box keep the hand above:
    the box's top, ERR_TALL_M taller, PLANNER_PADDING_M more — what the
    planner padded it to while the box was in its world (a start whose
    gripper spheres reached below this was refused, 2026-10-27/28)."""
    return float(cpose.xyz[2]) + float(model.dims[2]) + ERR_TALL_M + PLANNER_PADDING_M


def _table_top_z(bench):
    t = next((o for o in bench.get("obstacles", ()) if o["name"] == "table"), None)
    if t is None:
        return None
    return t["position"][2] + t["dims"][2] / 2


def table_box_on(env=None):
    """Whether the planner is handed the table box (PLANNER_TABLE_BOX_ENV is "1")."""
    return str((os.environ if env is None else env).get(PLANNER_TABLE_BOX_ENV, "")).strip() == "1"


def planner_padding():
    """The planner's world_padding (m a side), as its config says it: the one the body check reads
    (runtime/body.resolve; cuRobo's default where it names none). None where that config is off or unreadable:
    how far the planner grows a box is then unknown, and it is handed none."""
    from box_opening.runtime import approach

    try:
        model = approach.body_model()
    except RuntimeError as e:
        log.info("[worlds] the planner's config is unreadable (%s)" % e)
        return None
    return None if model is None else float(model.padding_m)


_TABLE_WORLDS = {}  # the table box of each table world a leg has named in this process, by that name


def table_box(world):
    """The box the planner holds in the world a leg names as `world`: the table's (a world obstacle's dict:
    name, position, dims, upright, in the planning frame) for a table world, None for any other (the planner's
    own: no box of box opening's)."""
    return _TABLE_WORLDS.get(str(world))


def _table_world(block, pad):
    """The name of the world that is the planner's own and `block` ((x0, x1, y0, y1, top): the table as the
    planner is to hold it), for a planner that pads `pad` a side: the box is that much smaller all round, a
    block HOME_TABLE_DEPTH_M deep, so that padded it is the block."""
    x0, x1, y0, y1, top = block
    box = {
        "name": TABLE_BOX,
        "position": [round((x0 + x1) / 2, 4), round((y0 + y1) / 2, 4), round(top - pad - HOME_TABLE_DEPTH_M / 2, 4)],
        "dims": [round(x1 - x0 - 2 * pad, 4), round(y1 - y0 - 2 * pad, 4), HOME_TABLE_DEPTH_M],
    }
    name = "%s@%s" % (TABLE_BOX, ",".join("%.4f" % v for v in box["position"] + box["dims"]))
    _TABLE_WORLDS[name] = box
    return name


class WorldStore:
    def __init__(self, bench_yaml_path, out_dir=None):
        with open(bench_yaml_path) as f:
            self._bench = load_yaml(f)
        self._surface_z = None  # runtime-measured surface; overrides YAML when set
        self._surface_xy = None  # (x0, x1, y0, y1): where the scene camera saw that surface
        self._home_world = []  # home_plans in force: the table world's name (table_box), or None

    @property
    def table_top_z(self):
        """Measured table-top height in the planning frame.

        Read from the bench YAML's 'table' obstacle when present; otherwise
        None until the scene camera measures the surface (set by press_demo
        after the first SceneFix)."""
        if self._surface_z is not None:
            return self._surface_z
        return _table_top_z(self._bench)

    @table_top_z.setter
    def table_top_z(self, value):
        self._surface_z = float(value) if value is not None else None

    @property
    def table_extent(self):
        """(x0, x1, y0, y1) where the scene camera saw the table, or None."""
        return self._surface_xy

    @table_extent.setter
    def table_extent(self, value):
        self._surface_xy = None if value is None else tuple(float(v) for v in value)

    @property
    def base_frame(self):
        """The planning root frame for this robot config ('base_link' on the
        bench, 'arm_mount' on flatbot)."""
        return self._bench.get("base_frame", "base_link")

    @property
    def external_static_tf(self):
        """True when an external node (e.g. sheppy's static_tf) already
        publishes /tf_static — the launch file must not spawn its own."""
        return bool(self._bench.get("external_static_tf", False))

    @property
    def wrist_camera_config(self):
        """Camera config name for the wrist camera, or None (use default)."""
        return self._bench.get("wrist_camera_config")

    @property
    def scene_camera_cfg(self):
        """Scene camera config dict for SceneGrabber, or None (use Gemini defaults)."""
        name = self._bench.get("scene_camera_config")
        if name is None:
            return None
        from box_opening.perception.d405 import camera_config

        return camera_config(name)

    @property
    def table_normal(self):
        """The table's normal in base_link as measured (see the yaml), or
        exactly +z when the bench file does not say."""
        n = self._bench.get("table_normal_base", [0.0, 0.0, 1.0])
        n = [float(v) for v in n]
        s = sum(v * v for v in n) ** 0.5 or 1.0
        return [v / s for v in n]

    def push_name(
        self, kind, model=None, cpose=None, contact_z=None, depth_max=None, lid_at=None, tag="", container_pad_xy=0.0
    ):
        """(the leg's world name, PLANNER_WORLD): `kind` ("bench", "full",
        "interaction") and `tag` name it as before — the runner's gates read
        the prefix — and nothing is built or written: what the arguments
        described (the box, its pad, the lid, the contact's plane) is no
        longer the planner's."""
        if kind not in ("bench", "full", "interaction"):
            raise ValueError("unknown world kind %r" % kind)
        held = self._home_world[-1] if self._home_world else None
        return kind + (("_" + tag) if tag else ""), held or PLANNER_WORLD

    @property
    def home_table_held(self):
        """Whether the planner is being handed the run's table just now (inside home_plans, with one)."""
        return bool(self._home_world and self._home_world[-1])

    def home_table_block(self):
        """(x0, x1, y0, y1, top): the table as the planner would hold it while a way HOME is planned (padded: the
        extent the scene camera saw, its top HOME_TABLE_DROP_M under the measured one), or None: the table box
        switched off, no table measured this run (a bench file's own table is not a measurement: it has no
        extent), the planner's padding unknown, or an extent too small to be a block."""
        if not table_box_on() or self._surface_z is None or self._surface_xy is None:
            return None
        pad = planner_padding()
        if pad is None:
            log.info("[worlds] the table box is on but the planner's config is off: the planner is handed none")
            return None
        x0, x1, y0, y1 = self._surface_xy
        if x1 - x0 <= 2 * pad or y1 - y0 <= 2 * pad:
            return None
        return (x0, x1, y0, y1, self._surface_z - HOME_TABLE_DROP_M)

    @contextmanager
    def home_plans(self, table=True):
        """While this holds, every leg's world is the run's measured table (push_name gives the table world's
        name: table_box), where home_table_block gives one and `table` allows it; otherwise the planner's own,
        as outside it. Yields whether the table world is in force. The caller has the table box cleared when it
        leaves (core.home_any)."""
        block = self.home_table_block() if table else None
        world = None if block is None else _table_world(block, planner_padding())
        self._home_world.append(world)
        try:
            yield world is not None
        finally:
            self._home_world.pop()
