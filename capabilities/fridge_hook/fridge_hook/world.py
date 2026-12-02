"""The fridge in cuRobo's collision world: the cabinet, the door at any angle and its handle, as boxes.

cuRobo plans every fridge motion, so it has to see the fridge. The planner takes a world as a scene YAML it reads
itself (/rammp_curobo/set_world with a path), so the node writes the scene into `planner_world_dir`, a directory the
planner container mounts at the same path, and asks the planner to load it. The planner composes its config's layers
into every world it loads (on flatbot the wheelchair's drive base, seat and occupant), so the chair stays in every
plan; a pushed scene replaces the robot's own world.yaml, so it lists that world's layers again (`base_layers`:
flatbot's floor). `restore` puts the robot's world back when the action ends.

Every box is in arm_mount and unpadded: the planner adds its world_padding (2 cm) on every side. The door model is the
door file's (door_common.common.DoorFrame): a slab `door_t` thick (the door with its bins) from the hinge to the free
edge over the door's height, turning about the hinge; the cabinet behind it, `body_depth` deep; the handle a bar
standing out of the door's face. What a motion may touch decides which of them its world has (FridgeScene).
"""

import os
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

from fridge_hook._door import timing
from fridge_hook._door.common import DoorFrame, Refused, door_dims, say

from . import door_sweep, world_budget

# the handle: a bar this far out of the door's face (measured 11-06), this wide along the door, and this much taller
# than its grippable straight length (its mounts)
HANDLE_PROTRUSION_M = 3.5 * 0.0254
HANDLE_WIDTH_M = 0.05
HANDLE_MOUNTS_M = 0.05
HANDLE_LENGTH_M = 8 * 0.0254  # for a door file without handle_length_m: the node's (configure_handle sets it)
MIN_DIM_M = 0.002  # a piece of a cut slab thinner than this is left out
SCENE_NAME = "fridge_world.yaml"


def _yaw_deg(xy):
    return float(np.degrees(np.arctan2(xy[1], xy[0])))


def _door_z(door):
    lo, hi = door["door_z"]
    return float(lo), float(hi)


class FridgeModel:
    """The door file's door as boxes. `door`: the door dict (door_common's door file, or the open's plan of it).
    `prefix`: put before every box's name (several copies of the fridge in one world: the door during a wheelchair
    move)."""

    def __init__(self, door, handle_length_m=None, prefix=""):
        self.door = door
        self.df = DoorFrame(door, float(door.get("open_sign", 1.0)))
        if handle_length_m is None:  # the door file's, else the node's handle_length_m
            handle_length_m = door.get("handle_length_m", HANDLE_LENGTH_M)
        self.handle_length = float(handle_length_m)
        self.prefix = prefix

    def _box(self, name, u, v, deg, z, du, dv, dz):
        """A box centred at door-frame (u, v) at opening `deg` and height z, `du` along the door, `dv` along its
        normal, `dz` tall."""
        df = self.df
        centre = df.pos(u, v, deg, z)
        n_now = df._rot(deg) @ df.n
        return {
            "name": self.prefix + name,
            "position": [round(float(x), 5) for x in centre],
            "rpy_deg": [0.0, 0.0, round(_yaw_deg(n_now), 4)],
            "dims": [round(float(dv), 5), round(float(du), 5), round(float(dz), 5)],
        }

    def support(self):
        """The stationary cabinet below the appliance: the appliance's own footprint (door slab plus body behind it),
        its front flush to the closed door."""
        height = self.door.get("support_height", 0.0)
        if height <= 0:
            return []
        df = self.df
        _, _, _, depth = door_dims(self.door)
        depth += df.t  # the footprint runs from the door's front face to the body's back
        width = self.door.get("body_width", df.length)
        z = self.door["support_floor_z"] + height / 2
        return [self._box("support_cabinet", df.length / 2, df.t / 2 - depth / 2, 0.0, z, width, depth, height)]

    def body(self):
        """The appliance behind the door and the support it sits on."""
        df = self.df
        _, _, _, depth = door_dims(self.door)
        lo, hi = _door_z(self.door)
        support = self.support()
        height = self.door.get("body_height", hi - lo)
        width = self.door.get("body_width", df.length)
        floor = self.door["support_floor_z"] if support else lo
        if support:
            lo = self.door["support_floor_z"] + self.door["support_height"]
        fridge = self._box("body", df.length / 2, -df.t / 2 - depth / 2, 0.0, lo + height / 2, width, depth, height)
        return [fridge, *support, *self.counters(width, floor, lo + height), *self.bay()]

    def bay(self, *, for_sweep=False):
        """Calibrated wood boxes anchored to the closed handle in every arm scene.

        cabinet_bay is a sequence of named boxes. Positions are depth inward,
        distance toward the free edge, and height, all relative to the closed
        handle. Dimensions follow those axes. A fitting update of the moving
        door hinge must leave the cabinet in its original location.
        """
        boxes = self.door.get("cabinet_bay", ())
        if not boxes:
            return []
        if self.door.get("side_width", 0.0) > 0:
            raise ValueError("choose cabinet_bay or side counters")
        handle = np.array(self.door["closed_handle"], float)
        inward = -self.df.n
        anchor = self.door.get("cabinet_anchor")
        if for_sweep:
            # The slab and bay move together under the registration error.
            # Test the relative assembly using the current door look.
            handle[2] = self.door.get("cabinet_sweep_handle_z", handle[2])
        elif anchor:
            handle = np.array(anchor[:3], float)
            inward = np.array([np.cos(anchor[3]), np.sin(anchor[3])])
        lateral = np.array([inward[1], -inward[0]])
        inflation = 0.0 if for_sweep else self.door.get("cabinet_inflation", 0.0)
        negative, positive = inflation * np.asarray(self.door.get("cabinet_inflation_faces", np.ones((3, 2)))).T
        offset = (positive - negative) / 2
        added_size = positive + negative
        result = []
        for box in boxes:
            position = np.asarray(box["position"], float)
            dims = np.asarray(box["dims"], float)
            if (
                position.shape != (3,)
                or dims.shape != (3,)
                or not np.isfinite(position).all()
                or not np.isfinite(dims).all()
                or np.any(dims <= 0)
            ):
                raise ValueError("invalid cabinet_bay box")
            depth, across, up = position + offset
            centre = handle + np.r_[depth * inward + across * lateral, up]
            result.append(
                dict(
                    name=f"{self.prefix}bay/{box['name']}",
                    position=centre.tolist(),
                    rpy_deg=[0.0, 0.0, _yaw_deg(inward)],
                    dims=(dims + added_size).tolist(),
                )
            )
        return result

    def counters(self, width, floor, top):
        """The counters either side of the appliance (door["side_width"] m wide each; 0, the default: none): solid
        from the floor to the appliance's top, as deep as the appliance, their fronts flush to the closed door's
        front face. With them nothing plans behind that plane beside the fridge."""
        side = float(self.door.get("side_width", 0.0))
        if side <= 0:
            return []
        df = self.df
        _, _, _, depth = door_dims(self.door)
        depth += df.t  # from the door's front face to the body's back, as the support
        gap = float(self.door.get("counter_body_gap", 0.0))
        if not np.isfinite(gap) or gap < 0:
            raise ValueError("side_counter_body_gap_m must be finite and nonnegative")
        return [
            self._box(
                f"counter_{name}",
                df.length / 2 + sign * ((width + side) / 2 + gap),
                df.t / 2 - depth / 2,
                0.0,
                (floor + top) / 2,
                side,
                depth,
                top - floor,
            )
            for name, sign in (("hinge_side", -1), ("free_side", 1))
        ]

    def slab(self, deg, tag="door", window=None, v=None):
        """The door slab open `deg`. `window` (u0, u1, z0, z1): leave this part of it out, through its thickness --
        where the hand holds or pushes it. `v` (v0, v1): only this layer of it (off its mid-plane, + out of the door's
        front), default all of it."""
        df = self.df
        lo, hi = _door_z(self.door)
        v0, v1 = (-df.t / 2, df.t / 2) if v is None else v
        vc, dv = (v0 + v1) / 2, v1 - v0
        if window is None:
            return [self._box(tag, df.length / 2, vc, deg, (lo + hi) / 2, df.length, dv, hi - lo)]
        u0, u1 = max(0.0, window[0]), min(df.length, window[1])
        z0, z1 = max(lo, window[2]), min(hi, window[3])
        pieces = [
            ("hinge_side", 0.0, u0, lo, hi),
            ("free_side", u1, df.length, lo, hi),
            ("below", u0, u1, lo, z0),
            ("above", u0, u1, z1, hi),
        ]
        out = []
        for name, ua, ub, za, zb in pieces:
            if ub - ua > MIN_DIM_M and zb - za > MIN_DIM_M:
                out.append(self._box(f"{tag}_{name}", (ua + ub) / 2, vc, deg, (za + zb) / 2, ub - ua, dv, zb - za))
        return out

    def pushed(self, deg, u, z, toward_hinge, toward_edge, half_z, panel):
        """The door open `deg` as a hand pushing its inner face at (door-frame `u`, height `z`) may touch it: its outer
        `panel` (the front face, and the outer part of every edge) whole; its inner part (the bins) with a window round
        the hand left out (`toward_hinge` and `toward_edge` along the door, `half_z` up and down); the handle; the
        cabinet. The hand may press into the inner face, never through to the front or round the free edge."""
        df = self.df
        front = df.t / 2
        window = (u - toward_hinge, u + toward_edge, z - half_z, z + half_z)
        return (
            self.body()
            + self.slab(deg, "door_panel", v=(front - panel, front))
            + self.slab(deg, "door_inner", window=window, v=(-front, front - panel))
            + self.handle(deg)
        )

    def handle(self, deg, tag="handle"):
        """The handle bar open `deg`."""
        df = self.df
        z = float(self.door.get("handle_mid_z", self.door["closed_handle"][2]))
        return [
            self._box(
                tag,
                df.u_handle,
                df.t / 2 + HANDLE_PROTRUSION_M / 2,
                deg,
                z,
                HANDLE_WIDTH_M,
                HANDLE_PROTRUSION_M,
                self.handle_length + HANDLE_MOUNTS_M,
            )
        ]

    # -- the worlds the motions plan in --

    def full(self, deg):
        """Everything: free-space moves round the fridge with the door open `deg`."""
        return self.body() + self.slab(deg) + self.handle(deg)

    def no_handle(self, deg):
        """The handle left out: onto or off it."""
        return self.body() + self.slab(deg)

    def cabinet(self):
        """The cabinet only: a move that pushes the door (it may touch it), and what every leg of a motion has."""
        return self.body()

    def holding(self, degs, u, z, half_u, half_z):
        """The hand holds the handle while the door goes from degs[0] to degs[-1]: the slab at each of `degs` with a
        window round the hand (door-frame `u`, height `z`, +-`half_u` / `half_z`), the handle left out."""
        window = (u - half_u, u + half_u, z - half_z, z + half_z)
        out = self.body()
        for k, deg in enumerate(degs):
            out += self.slab(deg, tag=f"door{k}", window=window)
        return out


def configure_handle(length_m):
    """The handle's grippable length (the node's handle_length_m), for door files that don't carry their own."""
    global HANDLE_LENGTH_M
    HANDLE_LENGTH_M = float(length_m)


class PlannerWorld:
    """Pushes scenes into the cuRobo planner (self.arm.set_world) and puts the robot's own world back.

    `write_dir`: where this node writes the scene; `planner_dir`: the same directory as the planner sees it (the
    planner container mounts it; the same path in both by default). `base_layers`: layer files (as the planner sees
    them) every pushed scene lists, standing in for the robot's world.yaml it replaces. `restore_world`: the world to
    put back, resolved by the planner next to its config. `extra`: obstacle dicts every scene also has (the level
    mount's stand-in for the chair)."""

    def __init__(
        self,
        arm,
        write_dir,
        planner_dir=None,
        base_layers=(),
        restore_world="world.yaml",
        extra=(),
        *,
        sweep_config=None,
    ):
        self.arm = arm
        self.write_dir = Path(write_dir)
        self.planner_dir = Path(planner_dir or write_dir)
        self.base_layers = list(base_layers)
        self.restore_world = restore_world
        self.extra = list(extra)
        self.sweep_config = sweep_config
        self._sweep_boxes = None
        self._budget_settings = None
        self._fit_cache = {}
        self.restore_needed = False
        self.loaded = None  # the obstacles the planner holds now (pushed by this action), None: not ours
        self.pushes = 0
        self.push_s = 0.0  # time spent pushing worlds (writing the scene, the planner loading it)
        self.on_push = None  # (obstacles, label) after each world the planner accepted: a live view (stage_viz)

    def door_sweep_boxes(self):
        if self._sweep_boxes is None:
            if self.sweep_config is None:
                boxes = [
                    box
                    for box in self.extra
                    if box["name"].partition("/")[0] in door_sweep.CHAIR_LAYERS | {"chair_stand_in"}
                ]
                self._sweep_boxes = boxes, door_sweep.LAYER_PADDING_M
            else:
                try:
                    self._sweep_boxes = door_sweep.deployment_boxes(self.sweep_config)
                except (OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError) as e:
                    raise Refused(f"Door sweep layers unavailable ({self.sweep_config}): {e}") from e
        return self._sweep_boxes

    def _box_budget(self):
        if self._budget_settings is None:
            budget, reserved, padding = world_budget.DEFAULT_BOX_BUDGET, 0, door_sweep.LAYER_PADDING_M
            if self.sweep_config is not None:
                path = Path(self.sweep_config)
                try:
                    config = yaml.safe_load(path.read_text())
                    settings = config.get("planner", {})
                    budget = int(settings.get("collision_cache_obb", budget))
                    padding = float(settings.get("world_padding", padding))
                    if budget < 1 or not np.isfinite(padding) or padding < 0:
                        raise ValueError("invalid collision cache capacity or world padding")
                    layers = {(path.parent / name).resolve() for name in [*config.get("layers", []), *self.base_layers]}
                    for layer in layers:
                        reserved += len(yaml.safe_load(layer.read_text())["obstacles"])
                except (OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError) as e:
                    raise Refused(f"Cannot count cuRobo collision boxes from {path}: {e}") from e
            self._budget_settings = dict(budget=budget, reserved=reserved, padding=padding)
        return self._budget_settings

    @timing.timed("world_push")
    def push(self, obstacles, label, *, deadline=None):
        """Make `obstacles` (+ `extra`) the planner's world. Nothing is sent if it holds exactly these already.
        Raises Refused if the planner refuses it."""
        obstacles = list(obstacles)
        required = obstacles
        # Chair and occupant geometry are fixed safety layers. Only room geometry is eligible for reduction.
        surrounding = [box for box in self.extra if box["name"].startswith("room_")]
        required = [box for box in self.extra if not box["name"].startswith("room_")] + required
        settings = self._box_budget()
        count = len(required)
        if count + len(surrounding) + settings["reserved"] > settings["budget"]:
            if count not in self._fit_cache:
                fitted = world_budget.fit_boxes(required, surrounding, label=label, **settings)
                self._fit_cache[count] = fitted[: len(fitted) - count]
            surrounding = self._fit_cache[count]
            obstacles = surrounding + required
        else:
            obstacles = self.extra + obstacles
        if obstacles == self.loaded:
            return
        t0 = time.monotonic()
        scene = {"base_frame": "arm_mount", "layers": self.base_layers, "obstacles": obstacles}
        self.write_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.write_dir / f".{SCENE_NAME}.tmp"
        tmp.write_text(f"# written by the fridge capability: {label}\n" + yaml.safe_dump(scene, sort_keys=False))
        os.replace(tmp, self.write_dir / SCENE_NAME)
        kwargs = {} if deadline is None else {"deadline": deadline}
        self.restore_needed = True
        self.loaded = None
        ok, msg = self.arm.set_world(str(self.planner_dir / SCENE_NAME), **kwargs)
        if not ok:
            raise Refused(f"the cuRobo planner refused the fridge's collision world ({label}): {msg}")
        self.loaded = obstacles
        self.pushes += 1
        self.push_s += time.monotonic() - t0
        if self.on_push is not None:
            self.on_push(obstacles, label)

    @timing.timed("world_restore")
    def restore(self):
        """Put the robot's own world back (also after a cancel). Says so if the planner refuses it."""
        if not self.restore_needed:
            return
        try:
            ok, msg = self.arm.set_world(self.restore_world, even_if_cancelled=True)
        except Exception as e:  # noqa: BLE001 -- the action is ending either way
            ok, msg = False, repr(e)
        self.loaded, self.pushes, self.push_s = None, 0, 0.0
        self.restore_needed = False
        if not ok:
            say(f"WARNING: could not put the planner's world back to {self.restore_world}: {msg}")


def hand_corners(pos, quat, box):
    """The 8 corners of the hand's box `box` (((x0, x1), (y0, y1), (z0, z1)) in the tool frame: constants
    HAND_BOX_TOOL_M) with the tool at (`pos`, `quat`), in arm_mount."""
    corners = np.array([[x, y, z] for x in box[0] for y in box[1] for z in box[2]], float)
    return np.asarray(pos, float) + R.from_quat(quat).apply(corners)


def hand_reach(quat, direction, box):
    """How far the hand's box reaches past the tool point along `direction` (arm_mount), the hand turned `quat`."""
    d = np.asarray(direction, float)
    return float(np.max((hand_corners(np.zeros(3), quat, box)) @ (d / np.linalg.norm(d))))


def chair_stand_in(behind_m):
    """The level mount's stand-in for the chair (no chair layers there): everything more than `behind_m` behind the
    arm base, on its right."""
    return {
        "name": "chair_stand_in",
        "position": [-behind_m - 0.5, -0.75, 0.0],
        "rpy_deg": [0.0, 0.0, 0.0],
        "dims": [1.0, 1.5, 2.0],
    }
