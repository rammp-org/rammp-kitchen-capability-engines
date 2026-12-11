"""The fridge in cuRobo's collision world while peer plans its moves: the carcass round the
opening and the open door with its bins, as boxes built on odom3d's fridge front
(fridge_front.FrontTracker).

The front is the fridge body's front face as odom3d's box gives it: origin at its centre, `normal`
level and INTO the fridge, `width` across, `height` up. Nothing here is measured from the fridge
itself; the depths, wall thicknesses and the door are parameters (defaults: demo-twin's
ws11-fridge/scene/fridge_cabinet.yaml, the ARCTIC CHEF in its plywood cabinet). Boxes are in
arm.frame, unpadded (the planner adds its world_padding), in the dict form self.arm.set_obstacles
takes (as the fridge and fridge_hook capabilities' world.py send them).

    carcass  the body's left and right walls, top, bottom and back, open at the front: each
             `obstacle_wall_m` into the body from its outer face, flush with its front, back to
             `obstacle_body_depth_m`
    cabinet  the cabinet round the body, `obstacle_cabinet_gap_m` out from it and
             `obstacle_cabinet_wall_m` thick: its sides, the rail `obstacle_cabinet_top_m` above
             the body and the floor under it, from its face frame `obstacle_cabinet_front_m` in
             front of the body back to `obstacle_body_depth_m`
    door     a slab `door_width_m` long and `door_depth_m` thick (the door with its bins) over the
             front's height, turned `door_open_deg` out toward the robot about a hinge pin on
             `door_hinge_side` (as seen from the robot), the pin `door_slab_m` -
             `door_pin_behind_face_m` in front of the body front at its side edge
"""

import math
import time

import numpy as np

PREFIX = "fridge_peering_"
CLEAR_S = 3.0
HINGE_SIDES = ("left", "right")


def rpy_deg(R: np.ndarray):
    """Extrinsic x-y-z (roll, pitch, yaw) of rotation R, degrees: what set_obstacles' rpy_deg means
    (scipy's from_euler("xyz"))."""
    pitch = math.asin(max(-1.0, min(1.0, -float(R[2, 0]))))
    if abs(math.cos(pitch)) > 1e-9:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:  # gimbal lock: put it all in yaw
        roll, yaw = 0.0, math.atan2(-float(R[0, 1]), float(R[1, 1]))
    return [round(math.degrees(a), 4) for a in (roll, pitch, yaw)]


def _box(name, centre, R, dims):
    return {
        "name": PREFIX + name,
        "position": [round(float(x), 5) for x in centre],
        "rpy_deg": rpy_deg(R),
        "dims": [round(float(d), 5) for d in dims],
    }


def front_axes(front):
    """(n into the fridge, a to the robot's left, up), level, in arm.frame."""
    n = np.asarray(front["normal"], dtype=float)
    up = -np.asarray(front["R"], dtype=float)[:, 1]
    up = up - float(up @ n) * n
    up /= np.linalg.norm(up)
    a = np.cross(up, n)
    return n, a, up


def fridge_boxes(front, cfg) -> list:
    """The carcass and the open door on `front` (a FrontTracker front dict), `cfg` the node's
    parameters (obstacle_*, door_*)."""
    n, a, up = front_axes(front)
    o = np.asarray(front["origin"], dtype=float)
    hw, hh = float(front["width"]) / 2.0, float(front["height"]) / 2.0
    depth, wall = float(cfg["obstacle_body_depth_m"]), float(cfg["obstacle_wall_m"])
    gap, cw = float(cfg["obstacle_cabinet_gap_m"]), float(cfg["obstacle_cabinet_wall_m"])
    top, proud = float(cfg["obstacle_cabinet_top_m"]), float(cfg["obstacle_cabinet_front_m"])
    out_a = hw + gap + cw  # the cabinet's outer side
    B = np.column_stack([n, a, up])  # box axes: x into the fridge, y left, z up

    def slab(name, n0, n1, a0, a1, z0, z1):
        centre = o + n * (n0 + n1) / 2 + a * (a0 + a1) / 2 + up * (z0 + z1) / 2
        return _box(name, centre, B, (n1 - n0, a1 - a0, z1 - z0))

    out = [
        slab("left_wall", 0.0, depth, hw - wall, hw, -hh, hh),
        slab("right_wall", 0.0, depth, -hw, -hw + wall, -hh, hh),
        slab("top", 0.0, depth, -hw, hw, hh - wall, hh),
        slab("bottom", 0.0, depth, -hw, hw, -hh, -hh + wall),
        slab("back", depth - wall, depth, -hw, hw, -hh, hh),
        slab("cabinet_left", -proud, depth, hw + gap, out_a, -hh - cw, hh + top + cw),
        slab("cabinet_right", -proud, depth, -out_a, -hw - gap, -hh - cw, hh + top + cw),
        slab("cabinet_top", -proud, depth, -out_a, out_a, hh + top, hh + top + cw),
        slab("cabinet_floor", -proud, depth, -out_a, out_a, -hh - cw, -hh),
    ]
    if cfg.get("model_door", True):  # Alex 12-09: ignored until it is seen to matter
        out = out + door_boxes(front, cfg)
    return out


def curobo_guard_boxes(front, cfg) -> list:
    """Chair/arm-fixed keep-out boxes pushed ONLY to cuRobo's collision world (never to
    fridge-relative geometry checks like SimCorridor, start_check, path_boxes, pre_grasp, or
    level.blocked):
      - arm_left_wall: virtual wall at +y in arm_mount keeping cuRobo off the unmodeled open door
        (clamped outside the fridge opening's left edge if the chair parked right of the fridge).
      - forearm_0: MoveGuard's forearm keep-out mirrored into cuRobo (+1 cm extra pad).
      - lap_guard: user's lap keep-out mirrored into cuRobo (+5 cm extra pad)."""
    out = []
    wall_y = float(cfg.get("arm_left_wall_y_m", 0.0) or 0.0)
    if wall_y > 0.0:
        proud = float(cfg.get("obstacle_cabinet_front_m", 0.0545))
        o = np.asarray(front["origin"], dtype=float) if front is not None else np.zeros(3)
        if front is not None:
            _, a, _ = front_axes(front)
            hw = float(front["width"]) / 2.0
            left_edge_y = float((o + hw * a)[1])
            wall_y = max(wall_y, left_edge_y + 0.02)
        x0, x1 = -0.35, max(0.45, float(o[0]) - proud)
        thick = 0.15
        z0, z1 = -0.30, 1.00
        out.append(
            {
                "name": PREFIX + "arm_left_wall",
                "position": [
                    round((x0 + x1) / 2.0, 5),
                    round(wall_y + thick / 2.0, 5),
                    round((z0 + z1) / 2.0, 5),
                ],
                "rpy_deg": [0.0, 0.0, 0.0],
                "dims": [round(x1 - x0, 5), thick, round(z1 - z0, 5)],
            }
        )
    forearm_flat = cfg.get("approach_forearm_box_m")
    if forearm_flat and cfg.get("curobo_forearm_obstacle", True):
        # Mirror MoveGuard's forearm keep-out into cuRobo (cuRobo's built-in person layer has no
        # arms). Keep extra_pad small (0.01 m -> 3.0 cm with cuRobo's 2 cm world_padding + 0.5 cm
        # sphere buffer) so home/look-at (~4.1 cm from forearm) never triggers START_IN_COLLISION.
        extra_pad = 0.01
        vals = [float(x) for x in forearm_flat]
        for k in range(0, len(vals) - (len(vals) % 6), 6):
            cx, cy, cz, dx, dy, dz = vals[k : k + 6]
            if min(dx, dy, dz) > 0.0:
                out.append(
                    {
                        "name": f"{PREFIX}forearm_{k // 6}",
                        "position": [round(cx, 5), round(cy, 5), round(cz, 5)],
                        "rpy_deg": [0.0, 0.0, 0.0],
                        "dims": [
                            round(dx + 2.0 * extra_pad, 5),
                            round(dy + 2.0 * extra_pad, 5),
                            round(dz + 2.0 * extra_pad, 5),
                        ],
                    }
                )
        # Keep cuRobo's wrist off the user's lap without blocking elbow-out demo goals (MoveGuard
        # checks 10 cm from unpadded lap; +2 cm here + 2 cm world_padding + 0.5 cm sphere buffer
        # = 4.5 cm so mid-shelf demo goals never trip 12 mm lap_guard collisions).
        out.append(
            {
                "name": PREFIX + "lap_guard",
                "position": [0.0127, -0.35075, 0.2774],
                "rpy_deg": [0.0, 0.0, 0.0],
                "dims": [0.4320 + 0.04, 0.3557 + 0.04, 0.0804 + 0.04],
            }
        )
    return out


def door_boxes(front, cfg) -> list:
    """The door slab (with its bins) open door_open_deg about its hinge pin."""
    n, a, up = front_axes(front)
    o = np.asarray(front["origin"], dtype=float)
    hw, hh = float(front["width"]) / 2.0, float(front["height"]) / 2.0
    s = 1.0 if cfg["door_hinge_side"] == "left" else -1.0
    width, thick = float(cfg["door_width_m"]), float(cfg["door_depth_m"])
    face = float(cfg["door_slab_m"]) - float(cfg["door_pin_behind_face_m"])  # pin in front of body
    pin = o + s * hw * a - face * n
    th = math.radians(float(cfg["door_open_deg"]))
    # closed, the door runs from the pin across the opening (-s a) with its bins behind it (+n);
    # opening turns both by th about up, the free edge swinging out toward the robot (-n)
    along = math.cos(th) * (-s * a) + math.sin(th) * (-n)
    inward = math.cos(th) * n + math.sin(th) * (-s * a)
    pin_in = float(cfg["door_pin_behind_face_m"])  # the outer face is this far out from the pin
    centre = pin + along * width / 2 + inward * (thick / 2 - pin_in)
    B = np.column_stack([inward, np.cross(up, inward), up])
    return [_box("door", centre, B, (thick, width, 2.0 * hh))]


def problems(cfg) -> list:
    out = []
    for name in (
        "obstacle_body_depth_m",
        "obstacle_wall_m",
        "door_width_m",
        "door_depth_m",
        "door_slab_m",
        "obstacle_cabinet_wall_m",
    ):
        if not cfg[name] > 0.0:
            out.append(f"{name} must be > 0, got {cfg[name]}")
    for name in (
        "obstacle_cabinet_gap_m",
        "obstacle_cabinet_top_m",
        "obstacle_cabinet_front_m",
        "door_pin_behind_face_m",
    ):
        if cfg[name] < 0.0:
            out.append(f"{name} must be >= 0, got {cfg[name]}")
    if not 0.0 <= cfg["door_open_deg"] <= 180.0:
        out.append(f"door_open_deg must be in [0, 180], got {cfg['door_open_deg']}")
    if cfg["door_hinge_side"] not in HINGE_SIDES:
        out.append(f"door_hinge_side must be one of {HINGE_SIDES}, got {cfg['door_hinge_side']!r}")
    return out


class PlannerWorld:
    """Sends the action's boxes to cuRobo (set_obstacles replaces the previous ones) and clears them
    as the action ends. As the fridge capability's world.PlannerWorld."""

    def __init__(self, arm, log):
        self.arm, self.log = arm, log
        self.sent = False
        self.loaded = None  # the boxes the planner holds now (this action's), None: unknown

    def push(self, boxes, label: str) -> bool:
        """Make `boxes` the planner's added boxes; True if it holds them. Nothing is sent if it
        holds exactly these already. A refusal is logged and planning goes on without them."""
        boxes = list(boxes)
        if boxes == self.loaded:
            return True
        self.sent = True  # an unanswered request may still land
        self.loaded = None
        ok, msg = self.arm.set_obstacles(boxes)
        if not ok:
            self.log.warning(
                f"the cuRobo planner refused the fridge's collision boxes ({label}): "
                f"{msg}; planning without them"
            )
            return False
        self.loaded = boxes
        self.log.info(f"cuRobo's world: {len(boxes)} fridge boxes ({label})")
        return True

    def clear(self) -> None:
        """Clear this action's boxes, also after a refusal, failure or cancel."""
        if not self.sent:
            return
        self.sent, self.loaded = False, None
        try:
            ok, msg = self.arm.set_obstacles(
                [], even_if_cancelled=True, deadline=time.monotonic() + CLEAR_S
            )
        except Exception as e:  # noqa: BLE001 -- the action is ending either way
            ok, msg = False, repr(e)
        if not ok:
            self.log.warning(f"could not clear the fridge's boxes from the planner: {msg}")
