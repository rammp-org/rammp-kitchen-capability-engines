"""The fridge_peering_mode capability: look inside an open fridge with the wrist camera.

Action `peer` (streaming.PeerSession.run): go to the fridge the scene camera sees (its 2D box and
depth), wait for the plane detector's fridge TF, plan to a standoff in front of the back wall with
go_to_ee_pose, then (unless `teleop` is false) stream
ee_twist as a closed-loop servo: the joystick slides the camera along the wall, which the servo
follows as the detector re-estimates it. Teleop runs until `max_teleop_s` (success) or a cancel.
The joystick only moves the camera: no buttons are read.

No fridge TF to home on (and `search_when_no_fridge`): the same servo runs in a search mode, the
stick moving the camera a little (orientation held) so the detector gets another view. Once a
fridge TF is measured with the arm still (the stick let go), it homes by itself.

Tap-to-pick (food_pick.py; the goal's `pick` and pick_enabled): while the arm is still, the wrist
camera's food containers are tappable on the UI; a tap ends teleop, the container is taken out
(microwave_place's take-out, from this pose) and the arm backs out of the fridge holding it.

Without the UI: ~/ui_panel mirrors (JSON, latched) what the UI is sent, ~/simulate_tap takes what
it sends back (the bridge's object_tapped JSON, an instance id, or "" for the best container).

Action `pick`: the same pick from wherever the arm is, of what `label` names: a SAM3 tracked id
("food_2", from ~/in_view), or a class / prompt that must match exactly one object in view (never
a guess among several). Sent WHILE `peer` teleops, it ends peer first (handoff.py): peer leaves
teleop with the arm holding and succeeds with ended "handed_off", then the pick runs. No UI or
orchestrator needed: two `ros2 action send_goal`s.

SAFETY: the arm moves only if the node runs with `allow_execute:=true` AND the goal sets `execute`.
Otherwise the goal is a dry run: the standoff is planned (nothing moves) and teleop publishes what
it would stream on ~/commanded_twist. There is no deadman and this node never publishes /estop:
someone stands at the e-stop whenever allow_execute is on.

    ros2 launch fridge_peering_mode fridge_peering_mode.launch.py use_orchestrator:=false \
        allow_execute:=true
    make action CAP=fridge_peering_mode ACTION=peer PARAMS='{"execute": false}'
    ros2 topic echo --qos-durability transient_local /fridge_peering_mode/ui_panel
    ros2 topic pub --once /fridge_peering_mode/simulate_tap std_msgs/msg/String '{data: food_3_0}'
    make action CAP=fridge_peering_mode ACTION=pick PARAMS='{"execute": false}'
    # while that peer runs, from another terminal: end it and pick food_3 (dry; add execute)
    make action CAP=fridge_peering_mode ACTION=pick PARAMS='{"label": "food_3"}'
    ros2 service call /fridge_peering_mode/control rammp_orchestrator_interfaces/srv/Control \
        '{command: 2}'  # cancel: ends teleop
"""

import threading
import time

import rammp_arm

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

from . import food_pick, ui_flow
from . import geometry as geo
from .food_pick import FoodPicker, PickRefused
from .handoff import hand_off
from .streaming import PeerSession, facing, follow_params

ENGINE_ID = "fridge_peering_mode"  # = the package, its image and /<id>/... (make action CAP=)
FOLLOW_MODES = ("off", "idle", "continuous")

# mock peer: how long (s) the made-up "looking" and "picking" stages hold the panel, so the UI
# flow (overlay, ask-to-look, detect, ask-to-pick, picking, done) can be reviewed with no hardware.
MOCK_LOOK_S = 3.0
MOCK_PICK_S = 2.5
# a heartbeat while waiting for a tap, so the orchestrator's execute_timeout (120 s with no
# progress) does not end the run while the user is still deciding what to tap
MOCK_TAP_HEARTBEAT_S = 20.0

# the mock's two made-up tracked objects (one food, one drink), fixed boxes over the mock wrist
# frame (640x480) so the overlay has something to draw and the panel something to tap
MOCK_OBJECTS = [
    {
        "instance_id": "mock_food_1",
        "perception_class": "food",
        "box": [100.0, 140.0, 290.0, 340.0],
        "source": "overlay",  # box is in the mock frame's own pixel space, not the scene camera's
    },
    {
        "instance_id": "mock_drink_1",
        "perception_class": "drink",
        "box": [360.0, 110.0, 480.0, 380.0],
        "source": "overlay",
    },
]
SCENE_APPROACHES = ("robot_forward", "camera_ray", "from_arm")

# ROS parameter -> default. Frames, topics and what is measured on the fridge are per robot (the
# fragment's params:). /ee_state's frame and the goals' frame are arm.frame, not one of these.
PARAMS = {
    "allow_execute": False,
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
    # scene homing, first: the scene camera's scene_class box (scene_detections_topic) and depth
    # (scene_depth_topic, ALIGNED TO COLOUR) place a point at scene_box_point (fractions across /
    # down the box: 0.75 = 1/4 from its right border), its depth the scene_depth_percentile of the
    # fridge's mask pixels within scene_window_frac x the box around it (scene_depth_range_m, at
    # least scene_min_samples), the median of scene_frames detections within scene_wait_s.
    # ee_link goes scene_standoff_m in front of it, the camera looking along scene_approach (level):
    # "robot_forward" (scene_forward_axis of base_frame), "camera_ray" (from the scene camera
    # through the point) or "from_arm" (from the arm base through it). Skipped, with a warning, when
    # it finds nothing or cannot plan
    "scene_homing": True,
    "scene_detections_topic": "/perception/object_detections",
    "scene_depth_topic": "/scene_camera/depth/image_rect_raw",
    "scene_camera_info_topic": "/scene_camera/color/camera_info",
    "scene_class": "fridge",
    "scene_min_score": 0.5,
    "scene_box_point": [0.75, 0.5],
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
    # the axes ee_twist setpoints are in (the driver: arm_mount)
    "twist_frame": "arm_mount",
    # the servo: full stick slides the target at max_speed on the wall and standoff_speed toward it
    # (m/s); v = v_ff + kp_lin * error, w = w_ff + kp_ang * error (1/s), capped at max_lin (m/s) and
    # max_ang (rad/s)
    "max_speed": 0.08,
    "standoff_speed": 0.05,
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
    # the joystick (an Xbox-style pad on joy_node, xpad layout: check every index with ros2 topic
    # echo /joy). Axes: u + = left, v + = up, standoff + = closer (-1 = off); deadzone, then sign,
    # then expo. No buttons are read
    "joy_topic": "/joy",
    "axis_u": 0,
    "axis_v": 1,
    "axis_standoff": -1,
    "axis_signs": [1.0, 1.0, 1.0],
    "deadzone": 0.1,
    "expo": 2.0,
    # older than this is not used (s): /joy holds the target (> 1 / joy_node's autorepeat_rate), the
    # fridge TF is not followed (<= 0 disables; a static TF is exempt), /ee_state sends a zero twist
    "joy_timeout_s": 0.25,
    "fridge_tf_timeout_s": 1.0,
    "ee_state_timeout_s": 0.2,
    # tap-to-pick (food_pick.py). While the arm is still, SAM3 (pick_prompt, pick_sam3_threshold)
    # runs on the wrist camera every pick_detect_period_s; its containers are tappable on the UI
    # over the wrist colour stream (ui_overlay_hz; 0: not published). false: peer never picks
    "pick_enabled": True,
    "wrist_topics": [
        "/wrist_camera/color/image_raw",
        "/wrist_camera/depth/image_rect_raw",
        "/wrist_camera/color/camera_info",
    ],
    # SAM3 always polling the wrist camera through peer and pick (sam3_tracking.py): one tracking
    # session for track_prompts, re-detecting every track_redetect_s (new items get ids, tracked
    # ones keep theirs), up to track_max_objects, lease track_lease_s (renewed; only used when the
    # SAM3 node has lease_enabled). false: one-shot detections only, as before
    "track_enabled": True,
    "track_prompts": ["food", "drink"],
    "track_redetect_s": 2.0,
    "track_max_objects": 10,
    "track_lease_s": 10.0,
    # wrist colour and depth frames buffered (each): SAM3's frame must still be in it when its
    # answer comes (180 = 6 s at 30 Hz, as microwave_place; ~1.5 MB a pair at 640x480)
    "wrist_buffer_frames": 180,
    "pick_prompt": "food container",
    "pick_sam3_threshold": 0.5,
    "pick_detect_period_s": 1.0,
    "ui_overlay_hz": 10.0,
    # the pick's detection: pick_frames consecutive masks agreeing (IoU >= pick_mask_iou) within
    # pick_timeout_s; the tapped container is the mask overlapping the tapped one by >=
    # pick_select_iou. The grasp point: "top" = the near face's top edge (pick_top_percentile of
    # its heights, the face pick_face_band_m deep), "nearest" = the microwave's nearest depths
    "pick_frames": 3,
    "pick_mask_iou": 0.85,
    "pick_timeout_s": 20.0,
    "pick_select_iou": 0.3,
    "pick_point": "top",
    "pick_face_band_m": 0.02,
    "pick_top_percentile": 95.0,
    # the grasp (microwave_place take_out's, tuned 2026-11-03 on the tupperware): the tool frame
    # pick_grasp_depth (m) past the point along the heading and pick_grasp_up above it; pre-grasp
    # pick_reach_in back along the heading (the straight line in). CHECK on the fridge: the
    # microwave's point was the rim seen from above
    "pick_grasp_depth": 0.0,
    "pick_grasp_up": 0.035,
    "pick_reach_in": 0.30,
    "pick_grip_open": 0.0,
    # cuRobo plans the approach in pick_world (resolved in the planner's container; must hold
    # flatbot's platform, seat, person and floor layers; "" = whatever is loaded) at
    # pick_speed_scale x the goal's speed; the tool must stay within pick_approach_corridor_m of
    # the straight line to pre-grasp (the fridge is not in that world)
    "pick_world": "/config/robot/curobo/world.yaml",
    "pick_speed_scale": float(rammp_arm.GO_TO_SPEED_SCALE),
    "pick_approach_corridor_m": 0.10,
    # the line in at pick_line_speed (m/s peak), its last pick_impedance_in_m in joint impedance at
    # pick_impedance_speed (held pick_settle_s first); close; lift pick_lift_m; back to pre-grasp
    "pick_line_speed": 0.16,
    "pick_impedance_in_m": 0.10,
    "pick_impedance_speed": 0.08,
    "pick_settle_s": 0.2,
    "pick_impedance_kq": [400.0, 400.0, 400.0, 400.0, 200.0, 200.0, 200.0],
    "pick_impedance_zeta": 0.7,
    "pick_impedance_torque_limit": [float(v) for v in rammp_arm.IMPEDANCE["torque_limit"]],
    "pick_lift_m": 0.03,
    # leaving: straight and level pick_leave_back_m (m) further back, then (pick_leave_to_joints)
    # cuRobo to pick_leave_joints (rad, J1..J7; the container's tilt is not held on that move)
    "pick_leave_back_m": 0.20,
    "pick_leave_to_joints": False,
    "pick_leave_joints": [0.0, 0.26, 3.14, -2.27, 0.0, 0.96, 1.57],
}


def _problems(cfg) -> list[str]:
    """Everything wrong with the parameters; the node refuses to start on any."""
    out = []
    for name in (
        "rate_hz",
        "joy_timeout_s",
        "ee_state_timeout_s",
        "fridge_tf_wait_s",
        "static_tf_timeout_s",
        "max_lin",
        "max_ang",
        "max_lead_m",
        "expo",
        "follow_stale_s",
        "standoff_distance",
        "search_range_m",
        "scene_wait_s",
        "scene_standoff_m",
        "scene_window_frac",
        "unwind_max_rad",
    ):
        if not cfg[name] > 0.0:
            out.append(f"{name} must be > 0, got {cfg[name]}")
    for name in (
        "max_speed",
        "standoff_speed",
        "kp_lin",
        "kp_ang",
        "follow_settle_s",
        "unwind_extra_rad",
    ):
        if cfg[name] < 0.0:
            out.append(f"{name} must be >= 0, got {cfg[name]}")
    if cfg["rate_hz"] > 0.0 and not cfg["stream_timeout_s"] > 1.0 / cfg["rate_hz"]:
        out.append("stream_timeout_s must exceed 1 / rate_hz, or the driver closes the session")
    if not 0.0 <= cfg["deadzone"] < 1.0:
        out.append("deadzone must be in [0, 1)")
    if not 0.0 <= cfg["lead_slowdown_m"] < cfg["max_lead_m"]:
        out.append("need 0 <= lead_slowdown_m < max_lead_m")
    if len(cfg["axis_signs"]) != 3:
        out.append("axis_signs must be [u, v, standoff]")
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
    for name in ("scene_frames", "scene_min_samples"):
        if cfg[name] < 1:
            out.append(f"{name} must be >= 1, got {cfg[name]}")
    if cfg["follow_mode"] not in FOLLOW_MODES:
        out.append(f"follow_mode must be one of {FOLLOW_MODES}, got {cfg['follow_mode']!r}")
    out += [f"follow_*: {p}" for p in follow_params(cfg).problems()]
    out += food_pick.check_params(cfg)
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


_EXECUTE = {"type": "boolean", "default": False}
# what to pick: a SAM3 tracked id ("food_2", see ~/in_view), or a class / prompt ("drink",
# "yogurt cup") that must match exactly one object in view; "" = the only food or drink in view
_LABEL = {"type": "string", "maxLength": 120, "default": ""}
# scales arm.go_to_speed_scale for the moves to the standoff, and pick_speed_scale for the pick's
_SPEED = {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": 1.0}


class Capability(CapabilityEngine):
    display_name = "Look inside the fridge"
    perception_classes = ["fridge"]
    required_resources = ["arm", "gripper"]  # the gripper: picking up food
    actions = [
        Action(
            "peer",
            "Look inside the fridge",
            params_schema={
                "type": "object",
                "properties": {
                    "execute": _EXECUTE,
                    "speed": _SPEED,
                    # false: stop at the standoff (and fail with no_fridge instead of searching)
                    "teleop": {"type": "boolean", "default": True},
                    # end teleop (successfully) after this long in total; null: only on a cancel
                    "max_teleop_s": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0,
                        "default": None,
                    },
                    # tap a food container on the UI to pick it up (and pick_enabled)
                    "pick": {"type": "boolean", "default": True},
                    # which tracked class (or one-shot prompt) the overlay boxes are of
                    "label": _LABEL,
                },
            },
        ),
        Action(
            "pick",
            "Take the food container in view out of the fridge",
            params_schema={
                "type": "object",
                "properties": {
                    "execute": _EXECUTE,
                    "speed": _SPEED,
                    "label": _LABEL,
                },
            },
        ),
        # the touchscreen's one-press buttons (ui_flow.py): peer, executing, under capability_ui
        *(
            Action(ui_id, label, perception_classes=list(classes))
            for ui_id, (_, label, _, classes) in ui_flow.UI_ACTIONS.items()
        ),
    ]

    def __init__(self):
        super().__init__(ENGINE_ID)
        self.cfg = {
            name: self.declare_parameter(name, default).value for name, default in PARAMS.items()
        }
        bad = _problems(self.cfg)
        if bad:
            raise ValueError("fridge_peering_mode parameters: " + "; ".join(bad))
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import Image

        # SAM3 debug images (microwave_place's WristCamera publishes on engine.sam3_overlay, and so
        # do the tappable boxes, with their instance ids): advertised while idle, the last latched
        self.sam3_overlay = self.create_publisher(
            Image,
            f"/{ENGINE_ID}/sam3_overlay",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        # a pick goal ending a running peer (handoff.py)
        self._handoff = threading.Event()
        self._session = None  # the running peer's PeerSession
        self._handoff_target = None  # (instance id, container or None, why) peer left for pick
        self._mock_bridge = None  # CvBridge, made on first use (mock peer's overlay frames)
        # SAM3's tracking session, kept across peer's handoff to pick (sam3_tracking.py)
        self._tracking = None
        if self.cfg["track_enabled"] and not self.mock:
            try:
                from .sam3_tracking import TrackingSession

                self._tracking = TrackingSession(self, self.cfg)
            except ImportError as e:  # an interfaces release without the tracking services
                self.get_logger().warning(f"SAM3 tracking off ({e}): one-shot detections only")
        moves = self.cfg["allow_execute"]
        self.get_logger().info(
            f"allow_execute={moves}: "
            + ("the arm WILL move on execute goals" if moves else "every goal is a dry run")
        )

    def execute(self, action_id, params, ctx):
        if action_id in ui_flow.UI_ACTIONS:
            return ui_flow.run(self, action_id, ctx)
        speed = float(params.get("speed", 1.0))
        if not 0.0 < speed <= 1.0:
            raise EngineError("bad_params", "'speed' must be in (0, 1]", recoverable=True)
        max_teleop_s = params.get("max_teleop_s")
        if max_teleop_s is not None and not float(max_teleop_s) > 0.0:
            raise EngineError("bad_params", "'max_teleop_s' must be > 0 or null", recoverable=True)
        label = params.get("label") or ""
        if not isinstance(label, str) or len(label) > 120 or "\n" in label:
            raise EngineError(
                "bad_params", "'label' must be a one-line string (<= 120 chars)", recoverable=True
            )
        execute = bool(params.get("execute", False)) and self.cfg["allow_execute"]
        note = ""
        if params.get("execute") and not execute:
            note = "allow_execute is false: ran as a DRY RUN"
        if self.mock:
            if action_id == "peer":
                return self._mock_peer(ctx)
            ctx.progress(action_id, 100.0, "mock: nothing detected or moved")
            return {"executed": False, "mock": True}

        ctx.checkpoint()
        ctx.progress(action_id, 0.0, note or ("executing" if execute else "dry run"))
        try:
            if action_id == "pick":
                self._want_tracking(ctx)
                try:
                    out = self._pick(ctx, execute, speed, params)
                finally:
                    if self._tracking is not None:
                        self._tracking.release()
            else:
                self._handoff.clear()
                self._handoff_target = None
                self._want_tracking(ctx)
                # Its joystick subscription, tf buffer and debug publishers are this action's.
                session = PeerSession(
                    self,
                    ctx,
                    self.cfg,
                    execute=execute,
                    speed=speed,
                    pick=bool(params.get("pick", True)),
                    handoff=self._handoff,
                    label=label.strip(),
                    tracking=self._tracking,
                )
                self._session = session
                try:
                    out = session.run(
                        teleop=bool(params.get("teleop", True)), max_teleop_s=max_teleop_s
                    )
                finally:
                    self._session = None
                    if session.handoff_target is not None:
                        self._handoff_target = session.handoff_target
                    if self._tracking is not None:
                        if session.handoff_target is not None:
                            self._tracking.hand_over()  # the pick keeps it: same instance ids
                        else:
                            self._tracking.release()
        except ArmError as e:  # Cancelled is not one: it propagates, as the engine expects
            raise EngineError(
                _error_code(e), f"{e} -- the arm holds where it is", recoverable=True
            ) from e
        return {"executed": execute, "note": note, **out}

    def availability(self, instance_id, world_state):
        """The UI is offered only the one-press actions (ui_flow.UI_ACTIONS): `peer` and `pick`
        from the UI would only dry-run (the orchestrator sends no `execute`). Both stay callable
        directly. With arm motion off (not mock) they are offered unavailable, with the reason
        (REVIEW_RULES O1: an action reported available must be runnable).

        rammp-kitchen-capability-engines#86: peering is offered only while the gripper holds
        nothing and the fridge (`instance_id`) is `opened`. `world_state_checking_bypass`
        (rammp-orchestrator#15), true by default, skips only this world-state gating -- it does
        not skip the allow_execute readiness refusal above, which isn't world-state based.
        `gripper.holding` is written by a successful pick (FoodPicker.run, and _mock_peer's
        scripted outcome) -- it stays set until a place/release capability elsewhere clears it."""
        offered = super().availability(instance_id, world_state)
        offered = [a for a in offered if a.action_id in ui_flow.UI_ACTIONS]
        why = ""
        if not world_state.get("world_state_checking_bypass", True):
            holding = (world_state.get("gripper") or {}).get("holding")
            opened = ((world_state.get("objects") or {}).get(instance_id) or {}).get(
                "opened"
            ) is True
            if holding:
                why = f"the gripper holds {holding}: empty it before peering into the fridge"
            elif not opened:
                why = "the fridge door is not open"
        if not why and not (self.mock or self.cfg["allow_execute"]):
            why = ui_flow.DISABLED_REASON
        if why:
            for a in offered:
                a.available = False
                a.reason = why
        return offered

    def _want_tracking(self, ctx) -> None:
        """This action wants SAM3 tracking food and drink (released when it ends)."""
        if self._tracking is None:
            return
        ctx.progress("tracking", 0.0, "starting SAM3 tracking")
        if not self._tracking.want(timeout_s=3.0):
            self.get_logger().warning(
                "SAM3 tracking did not start: one-shot detections for " "now (it keeps retrying)"
            )

    def _mock_peer(self, ctx) -> dict:
        """peer, mocked: no camera, SAM3 or arm, but the same panel/overlay/tap-to-pick flow a
        real run shows (overlay on, ask to look, made-up food+drink detections, ask to pick,
        picking, Done), so the UI can be reviewed and tested with no hardware. Stop still ends it
        at any point: every wait below calls ctx.checkpoint(), which raises Cancelled."""
        ctx.set_overlay_visible(True)
        ctx.publish_overlay_image(self._mock_frame())
        ctx.progress("teleop", 0.0, "mock: move the joystick to look inside the fridge")
        ctx.update_user_panel(
            panel_json={
                "title": "Fridge",
                "message": "Use the joystick to look inside the fridge.",
            },
            objects=[],
        )
        self._mock_wait(ctx, MOCK_LOOK_S)

        ctx.publish_overlay_image(self._mock_frame(MOCK_OBJECTS))
        ctx.progress("teleop", 50.0, "mock: food and drink detected")
        ctx.update_user_panel(
            panel_json={"title": "Fridge", "message": "Tap an object to pick it up."},
            objects=MOCK_OBJECTS,
        )
        target = self._mock_wait_for_tap(ctx, MOCK_OBJECTS)

        kind = "drink" if target["perception_class"] == "drink" else "food"
        ctx.progress("pick", 60.0, f"mock: picking up the {kind}")
        ctx.update_user_panel(
            panel_json={"title": "Fridge", "message": f"The arm is picking up the {kind}."},
            objects=[],
            selected_instance_id=target["instance_id"],
        )
        self._mock_wait(ctx, MOCK_PICK_S)

        ctx.write_world_state(gripper={"holding": target["instance_id"]})
        ctx.update_user_panel(
            panel_json={"title": "Fridge", "message": f"Done: picked up the {kind} (mock)."}
        )
        return {
            "executed": False,
            "mock": True,
            "ended": "picked",
            "pick": {"executed": True, "mock": True, "instance_id": target["instance_id"]},
        }

    @staticmethod
    def _mock_wait(ctx, seconds: float) -> None:
        """Sleep `seconds`, a bit at a time, cancellable throughout (Stop) rather than in one
        uninterruptible block."""
        deadline = time.monotonic() + seconds
        while True:
            ctx.checkpoint()
            left = deadline - time.monotonic()
            if left <= 0.0:
                return
            time.sleep(min(0.2, left))

    @staticmethod
    def _mock_wait_for_tap(ctx, objects: list) -> dict:
        """Poll poll_ui_event() for an object_tapped on one of `objects` until it comes (or Stop
        cancels, through checkpoint()). A heartbeat progress keeps the run from going silent long
        enough for the orchestrator's execute_timeout to end it."""
        by_id = {o["instance_id"]: o for o in objects}
        next_heartbeat = time.monotonic() + MOCK_TAP_HEARTBEAT_S
        while True:
            ctx.checkpoint()
            event = ctx.poll_ui_event()
            if event and event.get("type") == "object_tapped":
                target = by_id.get(event.get("instance_id"))
                if target is not None:
                    return target
            now = time.monotonic()
            if now >= next_heartbeat:
                next_heartbeat = now + MOCK_TAP_HEARTBEAT_S
                ctx.progress("teleop", 50.0, "mock: waiting for an object to be tapped")
            time.sleep(0.1)

    def _mock_frame(self, objects: list | None = None):
        """A placeholder wrist-camera frame (640x480) for the mock's overlay, `objects`' boxes
        drawn on it (food_pick._draw does the same on the real wrist frame). Must never fail the
        action: the mock flow itself carries no image data to go wrong."""
        import cv2
        import numpy as np
        from cv_bridge import CvBridge

        img = np.full((480, 640, 3), 60, dtype=np.uint8)
        cv2.putText(
            img,
            "MOCK: fridge_peering_mode",
            (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )
        for o in objects or []:
            x0, y0, x1, y1 = (int(round(v)) for v in o["box"][:4])
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 200, 255), 2)
            cv2.putText(
                img,
                f"{o['perception_class']} ({o['instance_id']})",
                (x0 + 2, max(12, y0 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )
        if self._mock_bridge is None:
            self._mock_bridge = CvBridge()
        msg = self._mock_bridge.cv2_to_imgmsg(img, encoding="rgb8")
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "wrist_camera_color_optical_frame"
        return msg

    def destroy_node(self):
        if getattr(self, "_tracking", None) is not None:
            self._tracking.shutdown()  # SAM3 sessions outlive their client (no leases by default)
        return super().destroy_node()

    def _on_goal(self, goal):
        """A pick goal while peer runs: end peer first (handoff.py), then the engine's own
        acceptance (only when idle)."""
        if goal.action_id == "pick":
            hand_off(
                self._lifecycle,
                lambda: self._current,
                self._session,
                goal.params_json,
                self._handoff,
                self.get_logger(),
            )
        return super()._on_goal(goal)

    def _pick(self, ctx, execute: bool, speed: float, params: dict) -> dict:
        """The `pick` action, from here, of what `label` names (FoodPicker.plan)."""
        self._handoff_target = None
        self._handoff.clear()
        label = (params.get("label") or "").strip()
        try:
            picker = FoodPicker(self, ctx, self.cfg, execute=execute, speed=speed)
            if self._tracking is not None and self._tracking.active:
                from .sam3_tracking import TrackedView

                picker.view = TrackedView(self, self._tracking.prompts, picker.camera)
            plan = picker.plan(None, label=label or None)
        except PickRefused as e:
            raise EngineError("pick_refused", f"{e} -- nothing moved", recoverable=True) from e
        if not execute:
            self.get_logger().info("dry run: the pick is planned, nothing moved")
            return {"plan": plan["summary"]}
        return picker.run(plan)


def main():
    run(Capability)


if __name__ == "__main__":
    main()
