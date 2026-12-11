"""Open microwave shell and door, in arm_mount. Geometry helpers have no ROS dependency.

The cavity stays empty. The saved closed-door handle/hinge estimate supplies the
finite door width and height; live cavity/body detection checks its registration.
"""

import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml


class InvalidGeometry(ValueError):
    pass


def _vector(value, name):
    a = np.asarray(value, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise InvalidGeometry(f"{name} must contain three finite coordinates")
    return a


def shell_boxes(oven, outer, opening, depth, recess, wall):
    """Top and two sides only; right side includes the control panel.

    outer is (left/right horizontal bounds, bottom/top height bounds) in the
    cavity's A/S/Z frame. A increases toward the viewer's left; S into the oven.
    """
    a0, a1, z0, z1 = np.asarray(outer, dtype=float)
    width, height = opening
    if not np.isfinite([a0, a1, z0, z1, width, height, depth, recess, wall]).all():
        raise InvalidGeometry("non-finite microwave dimensions")
    if min(width, height, depth, recess, wall) <= 0 or not (a0 < -width / 2 < width / 2 < a1 and z0 < 0 < height < z1):
        raise InvalidGeometry("outer microwave rectangle must surround the cavity")
    surrounds = [-width / 2 - a0, a1 - width / 2, -z0, z1 - height]
    if min(surrounds) < 0.005:
        raise InvalidGeometry("exterior fit leaves a wall thinner than 5 mm; incomplete body segmentation")
    return [
        oven.box("microwave_control_panel", (a0, -width / 2), (-recess, depth + wall), (z0, z1)),
        oven.box("microwave_left_wall", (width / 2, a1), (-recess, depth + wall), (z0, z1)),
        oven.box("microwave_top", (-width / 2, width / 2), (-recess, depth + wall), (height, z1)),
    ]


def door_box(oven, door, angle_deg, position_tol, yaw_tol_deg, opening, outer, recess):
    """Keep saved door dimensions, registering its inner edge to the live cavity left/front edge.

    A left-hinged door opens outward at the configured angle (90 degrees by
    default). The angle is assumed, not newly observed: the saved
    door_open_deg is not read (the opener's last write may be stale). Saved
    coordinates supply dimensions only; placement and heading come from the
    live cavity.
    """
    opening_width, opening_height = opening
    n = _vector(door["closed_normal"], "closed_normal")
    if np.linalg.norm(n[:2]) < 1e-6:
        raise InvalidGeometry("invalid closed door normal")
    n = np.r_[n[:2] / np.linalg.norm(n[:2]), 0.0]
    hinge = _vector(door["hinge"], "hinge")
    grasp = _vector(door["closed_grasp_pos"], "closed_grasp_pos")
    face_off = float(door.get("face_behind_grasp", 0.067))
    thickness = float(door.get("door_t", 0.04))
    past = float(door.get("door_past_handle", 0.06))
    heights = np.asarray(door["door_z"], dtype=float)
    if heights.shape != (2,) or not np.isfinite(heights).all() or heights[1] <= heights[0]:
        raise InvalidGeometry("door_z must contain measured bottom and top heights")
    if not np.isfinite([face_off, thickness, past, angle_deg, position_tol, yaw_tol_deg]).all():
        raise InvalidGeometry("invalid door settings")
    if not (0 < angle_deg <= 120 and 0 < thickness < 0.15 and 0 <= past < 0.2 and 0 < face_off < 0.3):
        raise InvalidGeometry("invalid door dimensions or opening angle")
    if position_tol <= 0 or not 0 < yaw_tol_deg < 45:
        raise InvalidGeometry("invalid saved-door alignment tolerances")
    # Use the saved relative span only to size the door. Its absolute hinge,
    # normal and heights are not registration constraints on the live cavity.
    face = grasp - n * face_off
    span = hinge - face
    along = span - n * float(span @ n)
    width = float(np.linalg.norm(along[:2])) + past
    if not 0.2 < width < 0.7:
        raise InvalidGeometry("implausible handle-to-hinge door width")
    # One live frame for the body, cavity and door: the saved hinge locates
    # no collision box. Its handle-to-hinge span supplies the door width only.
    a0, a1, z0, z1 = np.asarray(outer, dtype=float)
    if not np.isfinite([a0, a1, z0, z1, recess]).all() or recess <= 0:
        raise InvalidGeometry("invalid live exterior bounds")
    if not a0 < -opening_width / 2 < opening_width / 2 < a1 or not z0 < 0 < opening_height < z1:
        raise InvalidGeometry("live exterior must surround cavity before registering door")
    # At 90 degrees, the slab's rightmost surface is exactly the cavity's
    # left edge. Its whole thickness extends left, away from the opening.
    hinge = oven.b0 + opening_width / 2 * oven.w - recess * oven.n
    n, toward_hinge = -oven.n, oven.w
    # A left hinge opens outward with negative yaw about world up.
    a = -np.radians(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    centre = hinge + rot @ (-toward_hinge * width / 2 + n * thickness / 2)
    centre[2] = float(oven.b0[2] + (z0 + z1) / 2)
    normal = rot @ n
    return dict(
        name="microwave_open_door",
        position=centre.tolist(),
        dims=[thickness, width, float(heights[1] - heights[0]) + 0.04],
        rpy_deg=[0.0, 0.0, float(np.degrees(np.arctan2(normal[1], normal[0])))],
    )


def read_door(path):
    """Read saved dimensions; timestamps do not determine geometric validity."""
    path = Path(path)
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise InvalidGeometry("door.json must contain an object")
    return data


CLEAR_S = 3.0


def install_obstacles(arm, obstacles):
    """Install the scene or report the planner's refusal to the action."""
    from capability_engine.driver_state import Refused as ArmRefused

    try:
        ok, message = arm.set_obstacles(obstacles)
    except ArmRefused as error:
        raise InvalidGeometry(f"could not set microwave planner obstacles: {error}") from error
    if not ok:
        raise InvalidGeometry(f"cuRobo refused microwave obstacles: {message}")
    return message


@contextmanager
def loaded_obstacles(arm, boxes, log):
    """Install microwave boxes for a block and attempt cleanup even if the update is unanswered."""
    outgoing = [{**box, "name": f"microwave_grab_{box['name']}"} for box in boxes]
    try:
        yield install_obstacles(arm, outgoing)
    finally:
        try:
            ok, message = arm.set_obstacles([], even_if_cancelled=True, deadline=time.monotonic() + CLEAR_S)
        except Exception as error:
            ok, message = False, str(error)
        if not ok:
            log(f"WARNING: could not clear cuRobo microwave obstacles: {message}")


def read_saved_scene(path):
    """Read the scene saved at grasp time; a record without obstacles predates them: re-run detection."""
    try:
        metadata = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise InvalidGeometry(f"saved microwave collision model unavailable: {error}") from error
    if not isinstance(metadata, dict) or not isinstance(metadata.get("obstacles"), list) or not metadata["obstacles"]:
        raise InvalidGeometry("saved microwave scene has no obstacles; re-run detection")
    return metadata


def fixed_outer_bounds(opening, panel_width, border, left_wall):
    """A increases left: the control panel starts at the cavity's right edge."""
    width, height = opening
    values = [width, height, panel_width, border, left_wall]
    if not np.isfinite(values).all() or min(values) <= 0:
        raise InvalidGeometry("fixed microwave dimensions must be positive and finite")
    return [-width / 2 - panel_width, width / 2 + left_wall, -border, height + border]


BOUND_SLACK_M = 0.001  # m: a sample is skipped only when the motion bound leaves it this much more than required


def check_local_path(
    checker,
    samples,
    dense,
    step_deg,
    clearance_m,
    checkpoint,
    phase,
    report=None,
    fingers=(False, True),
    motion_bound=None,
):
    """Reject local IK routes that touch the same shell/door boxes used by cuRobo.

    Check the finger states in `fingers` (False fully open, True closed, a number: the knuckle angle in rad; default
    both extremes); the held container itself is not represented.

    `motion_bound` (place_motion.Checker.motion_bound(): per-joint radii, the farthest a clearance is measured):
    the samples it proves clear are skipped. Since the last sample measured for a finger state, no point of the arm
    has moved more than the joints' changes @ radii, so a sample is at most that much less clear than the last one
    measured; it is skipped while that still leaves it BOUND_SLACK_M above clearance_m. Only samples that cannot fail
    are skipped, so a path fails at the same first sample with the same clearance; the minimum reported is over the
    samples measured. None: every sample measured.
    """
    if not np.isfinite(clearance_m) or clearance_m < 0:
        raise InvalidGeometry("clear_min must be finite and nonnegative")
    worst = None
    radii, query_m = (None, None) if motion_bound is None else motion_bound
    clear = np.full(len(fingers), -np.inf)  # per finger state: the clearance the bound guarantees at this sample
    previous = None
    for index, q in enumerate(dense(samples, step_deg)):
        checkpoint()
        if radii is not None and previous is not None:
            step = np.asarray(q, dtype=float) - previous
            clear -= float(np.abs((step + np.pi) % (2 * np.pi) - np.pi) @ radii)  # the short way, as dense steps
        previous = np.asarray(q, dtype=float)
        for state, closed in enumerate(fingers):
            if clear[state] >= clearance_m + BOUND_SLACK_M:
                continue  # proven clear by the bound
            distance, pair = checker.clearance(q, closed=closed)
            if radii is not None:
                clear[state] = min(float(distance), query_m)  # nothing nearer: at least query_m away
            record = dict(
                phase=phase,
                sample=index,
                joints=np.asarray(q).tolist(),
                gripper_closed=closed,
                distance_mm=float(distance) * 1000,
                required_mm=clearance_m * 1000,
                pair=pair,
            )
            if worst is None or distance * 1000 < worst["distance_mm"]:
                worst = record
            if not np.isfinite(distance) or distance < clearance_m:
                if report is not None:
                    report(record)
                raise InvalidGeometry(
                    f"{phase}: {pair} clearance {distance * 1000:.3f} mm below {clearance_m * 1000:.3f} mm"
                )
    if report is not None and worst is not None:
        report(worst)


# --- the whole cavity (cavity_model) ---------------------------------------------------------------------------
# The take-out reaches in with the fingers stacked over and under the brim. Turned like that, cuRobo's gripper spheres
# (robot.yaml, + collision_sphere_buffer) reach ~2 cm further up and down than the 2F-85's hull, and the planner pads
# every pushed box by world_padding on top: with the cavity's real floor and ceiling in its world no grasp height is
# feasible. So cuRobo gets the cavity with its floor lowered and ceiling raised by exactly the sphere excess at the
# planned hand pose (measured each time, sphere_excess), and pre-shrunk by its padding (the same as no_pad_names,
# without changing the planner's config); the true-size cavity goes to the PyBullet check of every in-cavity path.

# The container holder's flat brim (BasicRAMMPContainerHolder.STL: a 3.8 mm flange 57.2-61.0 mm over its base, out to
# r 83.8 mm, the wall under it at r <= 60.3 mm).
BRIM_THICKNESS = 0.0038
BRIM_DIAMETER = 0.1676
THICK = (
    0.06  # every cavity box grown outward (into the shell, the counter) to at least this, so pre-shrinking leaves a box
)
GRIPPER_PREFIX = "arm_robotiq_85_"


def minimum_withdrawal(oven, brim_point, heading, mouth_clearance):
    """Bound the distance needed to bring the far edge of the holder past the mouth."""
    outward_progress = float(np.dot(heading, oven.n))
    if outward_progress <= 0.0:
        raise InvalidGeometry("the grasp heading does not withdraw through the microwave opening")
    # The detector point may be anywhere on the brim. The farthest part of
    # the holder can therefore be a full diameter further into the oven.
    inward = float(np.dot(brim_point - oven.b0, oven.n)) + BRIM_DIAMETER
    return max(0.0, inward + mouth_clearance) / outward_progress


def stand_off_outside(oven, target, heading, clearance):
    """The stand-off (m, back along `heading` from `target`) that leaves the pre-grasp `clearance` in front of the
    opening's frame plane: cuRobo takes the hand to there, and the straight line in runs only through the opening."""
    progress = float(np.dot(heading, oven.n))
    if progress <= 0.0:
        raise InvalidGeometry("the grasp heading does not enter the microwave opening")
    return max(0.0, float(np.dot(np.asarray(target) - oven.b0, oven.n)) + clearance) / progress


def cavity_boxes(oven, opening, depth, recess, floor, outer, wall, comp_down=0.0, comp_up=0.0, thick=THICK):
    """The open microwave around the cavity, in arm_mount: the control panel / right wall, the left wall, the ceiling,
    the back, the bottom frame under the opening and the turntable glass `floor` over it. comp_down lowers the glass
    and the bottom frame, comp_up raises the ceiling (sphere compensation; 0, 0 = true size)."""
    width, height = opening
    a0, a1, z0, z1 = np.asarray(outer, dtype=float)
    values = [width, height, depth, recess, floor, wall, comp_down, comp_up, thick]
    if not np.isfinite(values).all() or min(width, height, depth, recess, wall, thick) <= 0:
        raise InvalidGeometry("invalid cavity dimensions")
    if not (0 <= comp_down < floor + 0.05 and 0 <= comp_up < 0.05):
        raise InvalidGeometry(f"implausible sphere compensation {comp_down:.3f} / {comp_up:.3f} m")
    w2, back = width / 2, depth + wall
    return [
        oven.box("microwave_control_panel", (a0 - thick, -w2), (-recess, back + thick), (z0 - thick, z1 + thick)),
        oven.box("microwave_left_wall", (w2, a1 + thick), (-recess, back + thick), (z0 - thick, z1 + thick)),
        oven.box("microwave_top", (-w2, w2), (-recess, back + thick), (height + comp_up, z1 + thick)),
        oven.box("microwave_bottom", (-w2, w2), (-recess, back + thick), (z0 - thick, -comp_down)),
        oven.box("microwave_glass", (-w2, w2), (0.0, depth), (-thick, floor - comp_down)),
        oven.box("microwave_back", (-w2, w2), (depth, back + thick), (0.0, height)),
    ]


def pre_shrink(boxes, padding, no_pad_names=()):
    """Boxes the planner, padding each by `padding` per side, grows back to exactly these (the names it does not pad,
    `no_pad_names`, unchanged)."""
    out = []
    for b in boxes:
        if b["name"] in no_pad_names:
            out.append(dict(b))
            continue
        dims = np.asarray(b["dims"], dtype=float) - 2 * float(padding)
        if (dims <= 0.002).any():
            raise InvalidGeometry(f"{b['name']} is too thin to pre-shrink by the planner's {padding:.3f} m padding")
        out.append({**b, "dims": dims.tolist()})
    return out


def planner_boxes(boxes):
    """`boxes` under the names cuRobo holds them by (loaded_obstacles')."""
    return [{**box, "name": f"microwave_grab_{box['name']}"} for box in boxes]


def planner_settings(config_path):
    """(world_padding, robot.yaml path, no_pad_names) of the active planner config (RAMMP-CuRobo's defaults: padding
    0.02, only "pedestal" unpadded)."""
    path = Path(config_path)
    config = yaml.safe_load(path.read_text())
    planner = config.get("planner") or {}
    padding = float(planner.get("world_padding", 0.02))
    no_pad = frozenset(planner.get("no_pad_names", ["pedestal"]) or [])
    robot = Path(config.get("robot", "robot.yaml"))
    return padding, robot if robot.is_absolute() else path.parent / robot, no_pad


def robot_spheres(robot_yaml):
    """{link: [(centre, radius + collision_sphere_buffer)]} of cuRobo's robot file."""
    kin = yaml.safe_load(Path(robot_yaml).read_text())["robot_cfg"]["kinematics"]
    buffer = float(kin.get("collision_sphere_buffer", 0.0))
    return {
        link: [(np.asarray(s["center"], dtype=float), float(s["radius"]) + buffer) for s in spheres]
        for link, spheres in kin["collision_spheres"].items()
    }


def hand_extent(model, q, finger_angle, spheres):
    """How far the gripper reaches below and above its tool frame at joints q, in arm_mount: (hull_down, hull_up,
    sphere_down, sphere_up), m. The hull is the driver's URDF in the PyBullet sim with the fingers at `finger_angle`
    (rad), measured by closest points to two horizontal slabs; the spheres are cuRobo's on the same links, with the
    fingers open (cuRobo locks the gripper open)."""
    import pybullet as p
    from scipy.spatial.transform import Rotation

    from . import place_motion

    rb, cid = model.rb, model.rb.physics_client_id
    base = model.scene.robot_base_pose
    to_mount = Rotation.from_quat(base.orientation).inv()
    links = {}
    for j in range(p.getNumJoints(rb.robot_id, physicsClientId=cid)):
        name = p.getJointInfo(rb.robot_id, j, physicsClientId=cid)[12].decode()
        if name.startswith(GRIPPER_PREFIX):
            links[name] = j
    if not links:
        raise InvalidGeometry("the arm model has no arm_robotiq_85_* links")
    tool_z = float(model.fk(q)[2, 3])

    def sphere_extremes():
        place_motion.finger_clearance(rb, q, [], 0.0)  # sets the joints, gripper open
        lo, hi = np.inf, -np.inf
        for name, j in links.items():
            if name not in spheres:
                continue
            state = p.getLinkState(rb.robot_id, j, computeForwardKinematics=True, physicsClientId=cid)
            R = Rotation.from_quat(state[5]).as_matrix()
            for centre, radius in spheres[name]:
                c = to_mount.apply(np.asarray(state[4]) + R @ centre - np.asarray(base.position))
                lo, hi = min(lo, c[2] - radius), max(hi, c[2] + radius)
        return lo, hi

    s_lo, s_hi = sphere_extremes()
    slabs = []
    try:
        for side, z in (("below", tool_z - 0.40), ("above", tool_z + 0.40)):
            box = dict(name=side, position=[0.0, 0.0, z], rpy_deg=[0.0, 0.0, 0.0], dims=[4.0, 4.0, 0.02])
            slabs.append((side, z, place_motion._box_body(model, box)))
        place_motion.finger_clearance(rb, q, [], float(finger_angle))
        h_lo, h_hi = np.inf, -np.inf
        for side, z, body in slabs:
            for j in links.values():
                pts = p.getClosestPoints(rb.robot_id, body, 0.6, linkIndexA=j, physicsClientId=cid)
                if not pts:
                    continue
                d = min(pt[8] for pt in pts)
                if side == "below":
                    h_lo = min(h_lo, z + 0.01 + d)
                else:
                    h_hi = max(h_hi, z - 0.01 - d)
    finally:
        for _, _, body in slabs:
            p.removeBody(body, physicsClientId=cid)
    if not np.isfinite([s_lo, s_hi, h_lo, h_hi]).all():
        raise InvalidGeometry("could not measure the gripper's extent")
    return tool_z - h_lo, h_hi - tool_z, tool_z - s_lo, s_hi - tool_z


def finger_gap(model, q, finger_angle):
    """The fingertip links' clear distance (m) with the knuckle at `finger_angle` rad (PyBullet hull)."""
    import pybullet as p

    from . import place_motion

    rb, cid = model.rb, model.rb.physics_client_id
    place_motion.finger_clearance(rb, q, [], float(finger_angle))
    tips = {}
    for j in range(p.getNumJoints(rb.robot_id, physicsClientId=cid)):
        name = p.getJointInfo(rb.robot_id, j, physicsClientId=cid)[12].decode()
        if name in (GRIPPER_PREFIX + "left_finger_tip_link", GRIPPER_PREFIX + "right_finger_tip_link"):
            tips[name] = j
    if len(tips) != 2:
        raise InvalidGeometry("the arm model has no 2F-85 fingertip links")
    a, b = tips.values()
    pts = p.getClosestPoints(rb.robot_id, rb.robot_id, 0.2, linkIndexA=a, linkIndexB=b, physicsClientId=cid)
    if not pts:
        raise InvalidGeometry("could not measure the fingertip gap")
    return float(min(pt[8] for pt in pts))


def sphere_compensation(extent, residual=0.002):
    """(comp_down, comp_up): how far cuRobo's spheres overreach the hull, less `residual` (cuRobo stays this much more
    cautious than the hull); never negative."""
    hull_down, hull_up, sphere_down, sphere_up = extent
    return max(0.0, sphere_down - hull_down - residual), max(0.0, sphere_up - hull_up - residual)


def tool_band(glass_z, ceiling_z, extent, margin):
    """(lowest, highest) tool height that keeps the hull `margin` off the glass and the ceiling."""
    hull_down, hull_up = extent[0], extent[1]
    return glass_z + hull_down + margin, ceiling_z - hull_up - margin
