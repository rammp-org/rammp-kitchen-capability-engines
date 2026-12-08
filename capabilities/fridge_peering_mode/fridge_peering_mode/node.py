"""The fridge_peering_mode capability: look inside an open fridge with the wrist camera.

Action `peer` (streaming.PeerSession.run): go to the fridge the scene camera sees (its 2D box and
depth), wait for the plane detector's fridge TF, plan to a standoff in front of the back wall with
go_to_ee_pose, then (unless `teleop` is false) stream
ee_twist as a closed-loop servo: the joystick slides the camera along the wall, which the servo
follows as the detector re-estimates it. Teleop runs until `max_teleop_s` (success) or a cancel.
The joystick only moves the camera: no buttons are read.

Action `take_out` (take_out.TakeOutSession.run): from where the wrist camera sees it, SAM 3 finds
the object `label` names, the arm reaches straight in along its line of sight, grasps it and
backs out straight to where it started (take_out.py has the steps).

No fridge TF to home on (and `search_when_no_fridge`): the same servo runs in a search mode, the
stick moving the camera a little (orientation held) so the detector gets another view. Once a
fridge TF is measured with the arm still (the stick let go), it homes by itself.

SAFETY: the arm moves only if the node runs with `allow_execute:=true` AND the goal sets `execute`.
Otherwise the goal is a dry run: the standoff is planned (nothing moves) and teleop publishes what
it would stream on ~/commanded_twist. There is no deadman and this node never publishes /estop:
someone stands at the e-stop whenever allow_execute is on.

    ros2 launch fridge_peering_mode fridge_peering_mode.launch.py use_orchestrator:=false \
        allow_execute:=true
    make action CAP=fridge_peering_mode ACTION=peer PARAMS='{"execute": false}'
    ros2 service call /fridge_peering_mode/control rammp_orchestrator_interfaces/srv/Control \
        '{command: 2}'  # cancel: ends teleop
"""

from capability_engine import (
    Action,
    ArmError,
    CapabilityEngine,
    ControlTaken,
    EngineError,
    EStopped,
    StreamClosed,
    run,
)
from capability_engine.driver_state import Refused
from capability_ui import RunUI, cancel_own_run, sentence

from . import geometry as geo
from . import obstacles
from .streaming import PeerSession, facing, follow_params
from .base_shared import SharedBase
from .fridge_front import FRONT_NORMALS, FrontTracker
from .sam3_tracking import TrackingSession
from .take_out import TakeOutSession
from .ui_panels import DONE, START, Narrated
from .wrist_feed import WristFeed

ENGINE_ID = "fridge_peering_mode"  # = the package, its image and /<id>/... (make action CAP=)
FOLLOW_MODES = ("off", "idle", "continuous")
SCENE_SOURCES = ("auto", "front", "box_depth")
SCENE_APPROACHES = ("robot_forward", "camera_ray", "from_arm")

# ROS parameter -> default. Frames, topics and what is measured on the fridge are per robot (the
# fragment's params:). /ee_state's frame and the goals' frame are arm.frame, not one of these.
PARAMS = {
    "allow_execute": False,
    # the wheelchair base (base_shared.py): with base_shared, every action that reads the stick
    # (peer with teleop) or moves the arm (execute) puts it in SHARED first -- the joystick is
    # then this node's and the chair stays still -- and releases it after, to IDLE (the user
    # re-enables driving from the joystick). Not SHARED within base_enter_timeout_s (s):
    # base_shared_required refuses the action, else it runs, warned. Losing it mid-action
    # (e-stop, another node's grant, MibStatus older than base_status_timeout_s) ends the action
    # with the arm holding. base_profile: the DriveCommand's profile (0 = LOW; nothing here drives
    # the base)
    "base_shared": True,
    "base_shared_required": True,
    "base_owner_id": "fridge_peering_mode",
    "base_enter_timeout_s": 3.0,
    "base_status_timeout_s": 1.5,
    "base_profile": 0,
    # teleop streams ee_twist at rate_hz; the driver closes the session after stream_timeout_s with
    # no setpoint (> 1 / rate_hz)
    "rate_hz": 50.0,
    "stream_timeout_s": 0.2,
    # the plane detector publishes base_frame -> fridge_frame, +z INTO the back wall. A fridge frame
    # whose +z points toward the arm is refused (verify_fridge_z), never silently flipped
    "base_frame": "arm_mount",
    "fridge_frame": "fridge_frame",
    "verify_fridge_z": True,
    # /ee_state reports driver_ee_frame (the flange, the driver's --ee-frame); ee_link is what is
    # put at the standoff, limited and oriented, rigid to it. arm_tool_frame is 0.120 m past the
    # flange
    "driver_ee_frame": "arm_end_effector_link",
    "ee_link": "arm_tool_frame",
    "static_tf_timeout_s": 5.0,
    # the camera: optical_axis of ee_link looks along fridge +z; with roll_deg 0
    # roll_reference_ee_axis lines up with roll_reference_fridge_axis (+-x or +-y); roll_deg turns
    # it about the optical axis
    "optical_axis": "+z",
    "roll_reference_ee_axis": "+x",
    "roll_reference_fridge_axis": "+x",
    "roll_deg": 180.0,
    # world up (up_axis of up_frame): the stick's u = left / v = up, and the fridge axes rebuilt
    # while following. Must match the plane detector's fixed_frame +z (a mismatch is warned about at
    # homing)
    "up_frame": "arm_mount",
    "up_axis": "+z",
    # the standoff: ee_link standoff_distance back from the wall (m), offset along fridge x / y (m).
    # Homing waits up to fridge_tf_wait_s for a fridge TF measured follow_settle_s after the arm
    # last moved. CHECK: the detector drops depth closer than its min_range (0.20 m) to the CAMERA;
    # closer than that, following holds its plane
    "fridge_tf_wait_s": 5.0,
    "standoff_distance": 0.40,
    "offset_x": 0.0,
    "offset_y": 0.0,
    # no usable fridge TF within fridge_tf_wait_s: with teleop, search -- the stick moves ee_link
    # within +-search_range_m (m) of where it was, its orientation held (u = left, v = up, standoff
    # = forward / back, level), so the detector gets another view. It homes by itself once a
    # fridge TF is measured with the arm still. false: fail with no_fridge (as teleop: false
    # always does)
    "search_when_no_fridge": True,
    "search_range_m": 0.15,
    # the fridge front (fridge_front.py): odom3d's (rammp-perception/odom3d) tracked 3D box of the
    # best front_class object (has_pose, score >= front_min_score) on front_detections_topic,
    # its front plane: level normal front_normal ("robot_forward": scene_forward_axis of
    # base_frame; "box_face": the box's level face axis nearest it; "from_arm"), at the box's near
    # extent along it, moved front_offset_m (m, + = into the fridge). Published as TF front_frame
    # (parent arm.frame, z INTO the fridge, y down) at front_tf_hz while at most front_max_age_s
    # (s) old; scene homing and take_out's corridor use it while it is that fresh
    "front_detections_topic": "/perception/object_detections",
    "front_class": "fridge",
    "front_min_score": 0.3,
    "front_normal": "robot_forward",
    "front_offset_m": 0.0,
    "front_frame": "fridge_front_frame",
    "front_tf_hz": 10.0,
    "front_max_age_s": 5.0,
    # scene homing, first (scene_homing). scene_source: "front" (the fridge front: ee_link
    # scene_front_standoff_m in front of it, at scene_box_point -- fractions across from the left /
    # down from the top as seen from the robot -- on its face), "box_depth" (below) or "auto" (the
    # front when there is one within scene_wait_s, else the box + depth)
    "scene_homing": True,
    "scene_source": "auto",
    "scene_front_standoff_m": 0.05,
    # when cuRobo can't plan that goal (e.g. IK_FAIL: in the seat / person boxes, or out of
    # reach), these are planned, nothing moving, in order -- every height offset (m, + = up) with
    # every standoff (m) -- and the first that plans is used
    "scene_front_height_offsets_m": [0.0, 0.1, 0.2, -0.1],
    "scene_front_standoffs_m": [0.05, 0.1, 0.2],
    "scene_box_point": [0.75, 0.5],
    # box_depth: the scene camera's scene_class box (scene_detections_topic) and depth
    # (scene_depth_topic, ALIGNED TO COLOUR) place a point at scene_box_point (0.75 = 1/4 from the
    # box's right border), its depth the scene_depth_percentile of the fridge's mask pixels within
    # scene_window_frac x the box around it (scene_depth_range_m, at least scene_min_samples; with
    # odom3d there are no masks: the whole window), the median of scene_frames detections within
    # scene_wait_s. ee_link goes scene_standoff_m in front of it, the camera looking along
    # scene_approach (level): "robot_forward" (scene_forward_axis of base_frame), "camera_ray"
    # (from the scene camera through the point) or "from_arm" (from the arm base through it).
    # Skipped, with a warning, when it finds nothing or cannot plan
    "scene_detections_topic": "/perception/object_detections",
    "scene_depth_topic": "/scene_camera/depth/image_rect_raw",
    "scene_camera_info_topic": "/scene_camera/color/camera_info",
    "scene_class": "fridge",
    "scene_min_score": 0.5,
    "scene_window_frac": 0.1,
    "scene_depth_percentile": 50.0,
    "scene_depth_range_m": [0.3, 3.0],
    "scene_min_samples": 30,
    "scene_frames": 5,
    "scene_wait_s": 3.0,
    "scene_standoff_m": 0.40,
    "scene_approach": "robot_forward",
    "scene_forward_axis": "+x",
    # a go_to whose start is inside cuRobo's joint-limit margin (START_IN_LIMIT_MARGIN) is
    # retried once after turning only those joints unwind_extra_rad (rad) past the margin, by a
    # slow direct joint trajectory (not collision-checked; refused if it needs > unwind_max_rad)
    "unwind_limits": True,
    "unwind_extra_rad": 0.05,
    "unwind_max_rad": 0.25,
    # take_out: SAM 3 (sam3_service) on the wrist colour image, its mask on the wrist depth
    # (ALIGNED TO COLOUR) eroded take_mask_erode_px, within take_depth_range_m; take_frames
    # consecutive detections within take_agree_m (m) of each other, within take_timeout_s
    "sam3_service": "/perception/sam3/detect",
    "wrist_color_topic": "/wrist_camera/color/image_raw",
    "wrist_depth_topic": "/wrist_camera/aligned_depth_to_color/image_raw",
    "wrist_camera_info_topic": "/wrist_camera/color/camera_info",
    "take_sam3_threshold": 0.4,
    # peer, once the arm is in front of the fridge: the wrist colour image on the UI's camera feed
    # at ui_overlay_hz (0: no feed), with what SAM 3 tracks boxed on it (track_enabled): one
    # tracking session for track_prompts above track_sam3_threshold, re-detecting every
    # track_redetect_s, up to track_max_objects, lease track_lease_s (renewed while peer runs)
    "ui_overlay_hz": 10.0,
    "track_enabled": True,
    "track_prompts": ["food", "drink"],
    "track_sam3_threshold": 0.5,
    "track_redetect_s": 2.0,
    "track_max_objects": 10,
    "track_lease_s": 10.0,
    "take_mask_erode_px": 2,
    "take_depth_range_m": [0.1, 1.2],
    "take_frames": 3,
    "take_agree_m": 0.02,
    "take_timeout_s": 20.0,
    # the grasp (m): ee_link grasp_depth_m past the object's front surface along the level line of
    # sight and grasp_up_m above its centre; the pre-grasp pregrasp_m back from it; after the close,
    # up lift_m. Lines at take_speed (m/s peak) x the goal's speed. Refused for an object wider than
    # grip_max_width_m across the approach or a grasp further than take_max_reach_m. A start with
    # J4 / J6 within take_guard_margin_deg of move_cartesian's guards is turned back first
    # the corridor (take_out.py, step 3): motions inside the fridge are level; height changes only
    # in front of the shelves, fridge_depth_m (m, back wall to the shelves' front edges) +
    # corridor_clearance_m in front of the back wall. The wall: a fridge_frame seen within
    # take_fridge_tf_wait_s (s), else the last peer's (up to take_fridge_plane_max_age_s old), else
    # (warned) corridor_back_m (m) behind the start pose. MEASURE fridge_depth_m on the fridge
    "fridge_depth_m": 0.45,
    "corridor_clearance_m": 0.05,  # also: the corridor this far in front of the fridge front
    "corridor_back_m": 0.15,
    "take_fridge_tf_wait_s": 1.0,
    "take_fridge_plane_max_age_s": 300.0,
    "grasp_depth_m": 0.03,
    "grasp_up_m": 0.0,
    "pregrasp_m": 0.12,
    "lift_m": 0.02,
    "take_speed": 0.06,
    "take_max_reach_m": 0.6,
    "take_guard_margin_deg": 3.0,
    # the gripper: 0 open .. 1 closed. Opened to grip_open, closed at grip_force; closed past
    # grip_empty_above = nothing in it (it opens and backs out). 2F-85: 0.085 m wide open
    "grip_open": 0.0,
    "grip_force": 0.5,
    "grip_empty_above": 0.97,
    "grip_max_width_m": 0.085,
    # the axes ee_twist setpoints are in (the driver: arm_mount)
    "twist_frame": "arm_mount",
    # the servo: full stick slides the target at max_speed (m/s) over the wall (the stick has no
    # standoff axis); v = v_ff + kp_lin * error, w = w_ff + kp_ang * error (1/s), capped at max_lin
    # (m/s) and max_ang (rad/s)
    "max_speed": 0.08,
    "kp_lin": 2.0,
    "kp_ang": 2.0,
    "max_lin": 0.12,
    "max_ang": 0.4,
    # the target may lead the arm by max_lead_m; past lead_slowdown_m it slows, smoothly, to 0 there
    "max_lead_m": 0.05,
    "lead_slowdown_m": 0.02,
    # the target's limits (m, for the ee_link origin): u (+ = left) and v (+ = up) from the homing
    # plane origin, and the distance from the wall, which must contain standoff_distance
    "u_limits": [-0.35, 0.35],
    "v_limits": [-0.30, 0.30],
    "standoff_limits": [0.08, 0.45],
    # following the detector's re-estimates of the wall: "off" (the plane homing used), "idle" (only
    # with the stick at neutral, estimates ignored until follow_settle_s after it moved) or
    # "continuous" (pair with the detector's max_joint_velocity motion gate). The fridge does not
    # move, so the plane is converged on, never tracked: gated against homing (follow_max_tilt_deg,
    # follow_max_shift_m) and the followed plane (follow_max_step_*), deadbanded, then a critically
    # damped filter (follow_w0, rad/s) capped at follow_max_rate_deg_s and follow_max_shift_rate
    # (m/s)
    "follow_mode": "continuous",
    "follow_settle_s": 0.5,
    "follow_stale_s": 2.0,
    "follow_w0": 2.0,
    "follow_max_rate_deg_s": 4.0,
    "follow_max_shift_rate": 0.02,
    "follow_deadband_deg": 1.0,
    "follow_deadband_m": 0.005,
    "follow_max_tilt_deg": 15.0,
    "follow_max_shift_m": 0.05,
    "follow_max_step_deg": 5.0,
    "follow_max_step_m": 0.03,
    # the joystick: rammp_peripheral_interfaces/XYTwist on joystick_topic (best effort), its x
    # (+ = right) and y (+ = forward) only -- twist and buttons are not read. The camera moves
    # u (+ = left) = stick_signs[0] * x and v (+ = up) = stick_signs[1] * y: stick right moves it
    # right, forward moves it up. The joystick applies its own deadzones; deadzone (radial) adds
    # one, then expo shapes the stick's magnitude (1 = linear)
    "joystick_topic": "/rammp/joystick/xy_twist",
    "stick_signs": [-1.0, 1.0],
    "deadzone": 0.0,
    "expo": 2.0,
    # older than this is not used (s): the joystick holds the target (> its resend period), the
    # fridge TF is not followed (<= 0 disables; a static TF is exempt), /ee_state sends a zero twist
    "joystick_timeout_s": 0.25,
    "fridge_tf_timeout_s": 1.0,
    "ee_state_timeout_s": 0.2,
    # cuRobo plans peer's moves (scene homing, homing) round the fridge (obstacles.py): boxes on
    # odom3d's front for the body's carcass, open at the front, the cabinet round it and the open
    # door with its bins. Sizes (m) from demo-twin ws11-fridge/scene/fridge_cabinet.yaml (ARCTIC
    # CHEF in its cabinet): body depth without the door (taped), wall (estimated), the cabinet's
    # gap to the body (taped: (cavity 0.5112 - door 0.4477) / 2), its wall (taped), its rail this
    # far above the body (estimated), its face frame this far in front of the body (door slab +
    # inset, estimated). The door: hinge on this side as
    # seen from the robot, open this far (deg, 0 = closed), its width (taped), depth with the
    # bins (estimated), slab in front of the body when closed (taped) and the hinge pin this far
    # behind the slab's face (taped).
    "obstacles": True,
    "obstacle_body_depth_m": 0.3683,
    "obstacle_wall_m": 0.04,
    "obstacle_cabinet_gap_m": 0.0318,
    "obstacle_cabinet_wall_m": 0.0476,
    "obstacle_cabinet_top_m": 0.06,
    "obstacle_cabinet_front_m": 0.0545,
    "door_hinge_side": "left",
    "door_open_deg": 95.0,
    "door_width_m": 0.4477,
    "door_depth_m": 0.10668,
    "door_slab_m": 0.0445,
    "door_pin_behind_face_m": 0.019,
}


def _problems(cfg) -> list[str]:
    """Everything wrong with the parameters; the node refuses to start on any."""
    out = []
    for name in ("rate_hz", "joystick_timeout_s", "ee_state_timeout_s", "fridge_tf_wait_s",
                 "static_tf_timeout_s", "max_lin", "max_ang", "max_lead_m", "expo",
                 "follow_stale_s", "standoff_distance", "search_range_m", "scene_wait_s",
                 "scene_standoff_m", "scene_window_frac", "unwind_max_rad", "take_agree_m",
                 "take_timeout_s", "pregrasp_m", "take_speed", "take_max_reach_m",
                 "grip_max_width_m", "fridge_depth_m", "front_tf_hz", "front_max_age_s",
                 "base_enter_timeout_s", "base_status_timeout_s"):
        if not cfg[name] > 0.0:
            out.append(f"{name} must be > 0, got {cfg[name]}")
    for name in ("max_speed", "kp_lin", "kp_ang", "follow_settle_s",
                 "unwind_extra_rad"):
        if cfg[name] < 0.0:
            out.append(f"{name} must be >= 0, got {cfg[name]}")
    if cfg["rate_hz"] > 0.0 and not cfg["stream_timeout_s"] > 1.0 / cfg["rate_hz"]:
        out.append("stream_timeout_s must exceed 1 / rate_hz, or the driver closes the session")
    if not 0.0 <= cfg["deadzone"] < 1.0:
        out.append("deadzone must be in [0, 1)")
    if not 0.0 <= cfg["lead_slowdown_m"] < cfg["max_lead_m"]:
        out.append("need 0 <= lead_slowdown_m < max_lead_m")
    if len(cfg["stick_signs"]) != 2 or any(abs(float(v)) != 1.0 for v in cfg["stick_signs"]):
        out.append("stick_signs must be [+-1.0 for u from x, +-1.0 for v from y]")
    for name in ("u_limits", "v_limits", "standoff_limits"):
        lim = cfg[name]
        if not (len(lim) == 2 and lim[0] < lim[1]):
            out.append(f"{name} must be [min, max]")
    lo, hi = (list(cfg["standoff_limits"]) + [0.0, 0.0])[:2]
    if not lo <= cfg["standoff_distance"] <= hi:
        out.append(
            f"standoff_distance {cfg['standoff_distance']} lies outside standoff_limits "
            f"[{lo}, {hi}]: teleop would start outside its own limits"
        )
    if cfg["base_profile"] not in (0, 1, 2):
        out.append("base_profile must be 0 (LOW), 1 (NORMAL) or 2 (HIGH)")
    if cfg["front_normal"] not in FRONT_NORMALS:
        out.append(f"front_normal must be one of {FRONT_NORMALS}, got {cfg['front_normal']!r}")
    if cfg["scene_source"] not in SCENE_SOURCES:
        out.append(f"scene_source must be one of {SCENE_SOURCES}, got {cfg['scene_source']!r}")
    if not 0.0 <= cfg["front_min_score"] <= 1.0:
        out.append("front_min_score must be in [0, 1]")
    if cfg["scene_approach"] not in SCENE_APPROACHES:
        out.append(
            f"scene_approach must be one of {SCENE_APPROACHES}, got {cfg['scene_approach']!r}"
        )
    bp = list(cfg["scene_box_point"])
    if not (len(bp) == 2 and all(0.0 <= v <= 1.0 for v in bp)):
        out.append("scene_box_point must be [across, down], each in [0, 1]")
    zr = list(cfg["scene_depth_range_m"])
    if not (len(zr) == 2 and 0.0 < zr[0] < zr[1]):
        out.append("scene_depth_range_m must be [min, max], 0 < min < max")
    if not 0.0 <= cfg["scene_depth_percentile"] <= 100.0:
        out.append("scene_depth_percentile must be in [0, 100]")
    if not 0.0 <= cfg["scene_min_score"] <= 1.0:
        out.append("scene_min_score must be in [0, 1]")
    for name in ("lift_m", "take_mask_erode_px", "take_guard_margin_deg", "corridor_clearance_m",
                 "corridor_back_m", "take_fridge_tf_wait_s", "take_fridge_plane_max_age_s"):
        if cfg[name] < 0:
            out.append(f"{name} must be >= 0, got {cfg[name]}")
    for name in ("grip_open", "grip_force", "grip_empty_above", "take_sam3_threshold",
                 "track_sam3_threshold"):
        if not 0.0 <= cfg[name] <= 1.0:
            out.append(f"{name} must be in [0, 1], got {cfg[name]}")
    tz = list(cfg["take_depth_range_m"])
    if not (len(tz) == 2 and 0.0 < tz[0] < tz[1]):
        out.append("take_depth_range_m must be [min, max], 0 < min < max")
    for name in ("scene_frames", "scene_min_samples", "take_frames"):
        if cfg[name] < 1:
            out.append(f"{name} must be >= 1, got {cfg[name]}")
    if cfg["follow_mode"] not in FOLLOW_MODES:
        out.append(f"follow_mode must be one of {FOLLOW_MODES}, got {cfg['follow_mode']!r}")
    out += [f"follow_*: {p}" for p in follow_params(cfg).problems()]
    out += obstacles.problems(cfg)
    try:
        facing(cfg)
        geo.axis_vector(cfg["up_axis"])
        geo.axis_vector(cfg["scene_forward_axis"])
    except ValueError as exc:
        out.append(str(exc))
    return out


# EStopped is a Refused: it comes first.
_ARM_ERROR_CODES = (
    (EStopped, "estopped"),
    (ControlTaken, "control_taken"),
    (StreamClosed, "stream_closed"),
    (Refused, "refused"),
)


def _error_code(exc: ArmError) -> str:
    return next((code for cls, code in _ARM_ERROR_CODES if isinstance(exc, cls)), "arm_error")


class Capability(CapabilityEngine):
    display_name = "Look inside the fridge"
    perception_classes = ["fridge"]
    required_resources = ["arm", "gripper"]  # the gripper: take_out
    actions = [
        Action(
            "peer",
            "Look inside the fridge",
            params_schema={
                "type": "object",
                "properties": {
                    "execute": {"type": "boolean", "default": True},
                    # scales arm.go_to_speed_scale for the move to the standoff
                    "speed": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 1,
                        "default": 1.0,
                    },
                    # false: stop at the standoff (and fail with no_fridge instead of searching)
                    "teleop": {"type": "boolean", "default": True},
                    # end teleop (successfully) after this long in total; null: only on a cancel
                    "max_teleop_s": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0,
                        "default": None,
                    },
                },
            },
        ),
        Action(
            "take_out",
            "Take an object out of the fridge",
            params_schema={
                "type": "object",
                "properties": {
                    # what to take, as SAM 3's prompt ("water bottle", "yogurt cup", ...)
                    "label": {"type": "string", "minLength": 1},
                    "execute": {"type": "boolean", "default": True},
                    # scales take_speed
                    "speed": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 1,
                        "default": 1.0,
                    },
                },
                "required": ["label"],
            },
        ),
    ]

    def __init__(self):
        super().__init__(ENGINE_ID)
        self.fpm_cfg = {
            name: self.declare_parameter(name, default).value for name, default in PARAMS.items()
        }
        bad = _problems(self.fpm_cfg)
        if bad:
            raise ValueError("fridge_peering_mode parameters: " + "; ".join(bad))
        # SAM 3's client lives as long as the node (a client gets no messages; only subscriptions
        # are per action)
        from rammp_perception_interfaces.srv import Detect
        from rclpy.callback_groups import ReentrantCallbackGroup

        self.fpm_sam3 = self.create_client(
            Detect, self.fpm_cfg["sam3_service"], callback_group=ReentrantCallbackGroup()
        )
        # The fridge front from odom3d: node-level (wanted between actions, and in RViz)
        self.fpm_front = None if self.mock else FrontTracker(self, self.fpm_cfg)
        # The base's endpoints are made once, here (the MIB's docs: re-made ones may never match)
        use_base = self.fpm_cfg["base_shared"] and not self.mock
        self.fpm_base = SharedBase(self, self.fpm_cfg) if use_base else None
        self._fpm_base_held = False
        # SAM 3's tracking session for the camera feed (sam3_tracking.py): its clients and timer
        self.fpm_tracking = None
        if self.fpm_cfg["track_enabled"] and not self.mock:
            self.fpm_tracking = TrackingSession(self, self.fpm_cfg)
        moves = self.fpm_cfg["allow_execute"]
        self.get_logger().info(
            f"allow_execute={moves}: "
            + ("the arm WILL move on execute goals" if moves else "every goal is a dry run")
        )

    def destroy_node(self):
        if self.fpm_tracking is not None:
            self.fpm_tracking.shutdown()  # with SAM 3's leases off nothing else would stop it
        return super().destroy_node()

    def execute(self, action_id, params, ctx):
        speed = float(params.get("speed", 1.0))
        if not 0.0 < speed <= 1.0:
            raise EngineError("bad_params", "'speed' must be in (0, 1]", recoverable=True)
        max_teleop_s = params.get("max_teleop_s")
        if max_teleop_s is not None and not float(max_teleop_s) > 0.0:
            raise EngineError("bad_params", "'max_teleop_s' must be > 0 or null", recoverable=True)
        # Chair test build: a goal that does not say (a UI click sends no params) executes, so
        # allow_execute alone decides. "execute": false still asks for a dry run.
        execute = bool(params.get("execute", True)) and self.fpm_cfg["allow_execute"]
        note = ""
        if params.get("execute") and not execute:
            note = "allow_execute is false: ran as a DRY RUN"
        if self.mock:
            ctx.progress(action_id, 100.0, "mock: nothing detected or moved")
            return {"executed": False, "mock": True}

        label = str(params.get("label", "")).strip()
        if action_id == "take_out" and not label:
            raise EngineError("bad_params", "take_out needs a 'label'", recoverable=True)

        # The touchscreen: one panel with Stop from the first moment, following ctx.progress()
        # (ui_panels.py), then how it ended. Stop is the engine's own cancel.
        title = next(a.label for a in self.actions if a.action_id == action_id)
        ui = RunUI(ctx, title, cancel=lambda: cancel_own_run(self), logger=self.get_logger())
        ctx = Narrated(ctx, ui, dry_run=not execute)
        args = (action_id, params, ctx, execute, speed, label, max_teleop_s, note)
        try:
            out = ui.motion(START, lambda: self._fpm_action(*args))
        except EngineError as error:
            if not ui.user_stopped:
                ui.error(sentence(str(error)))
            raise
        ui.done(DONE)
        return out

    def _fpm_action(self, action_id, params, ctx, execute, speed, label, max_teleop_s, note):
        ctx.checkpoint()
        ctx.progress(action_id, 0.0, note or ("executing" if execute else "dry run"))
        teleop = bool(params.get("teleop", True)) and action_id == "peer"
        if self.fpm_base is not None and (execute or teleop):
            ctx.progress(action_id, 0.0, "putting the base in SHARED")
            ok, why = self.fpm_base.enter(ctx, float(self.fpm_cfg["base_enter_timeout_s"]))
            if ok:
                self._fpm_base_held = True
            elif self.fpm_cfg["base_shared_required"]:
                raise EngineError(
                    "base_not_shared", f"{why} -- nothing moved (base_shared_required)",
                    recoverable=True,
                )
            else:
                self.get_logger().warning(
                    f"{why}; running anyway (base_shared_required is false): the joystick may "
                    f"also drive the chair"
                )
        try:
            return self._fpm_run(action_id, params, ctx, execute, speed, label, max_teleop_s, note)
        finally:
            if self._fpm_base_held:
                self._fpm_base_held = False
                self.fpm_base.exit()

    def fpm_base_lost(self) -> str:
        """'' while the base is ours and SHARED (or not ours to hold), else why not."""
        return self.fpm_base.check() if self._fpm_base_held else ""

    def _fpm_run(self, action_id, params, ctx, execute, speed, label, max_teleop_s, note):
        feed = None
        try:
            if action_id == "take_out":
                session = TakeOutSession(self, ctx, self.fpm_cfg, execute=execute, speed=speed)
                out = session.run(label)
            else:
                # Its joystick subscription, tf buffer and debug publishers are this action's.
                feed = WristFeed(self, ctx, self.fpm_cfg, self.fpm_tracking)
                session = PeerSession(
                    self, ctx, self.fpm_cfg, execute=execute, speed=speed, feed=feed
                )
                out = session.run(
                    teleop=bool(params.get("teleop", True)), max_teleop_s=max_teleop_s
                )
        except ArmError as e:  # Cancelled is not one: it propagates, as the engine expects
            raise EngineError(
                _error_code(e), f"{e} -- the arm holds where it is", recoverable=True
            ) from e
        finally:
            if feed is not None:
                feed.stop()
        return {"executed": execute, "note": note, **out}


def main():
    run(Capability)


if __name__ == "__main__":
    main()
