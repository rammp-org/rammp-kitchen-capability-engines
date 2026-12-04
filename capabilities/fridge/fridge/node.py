"""The fridge capability: open and close the fridge door with the arm.

Action `open` (open_door.run): detect the handle from the wrist camera, grasp it (`grasp`: from the hinge side, one
finger behind the bar -- side_grasp.py, the default -- or from the front), pull the door 60 deg open, let go and
push it on to 90 (or, with `push_open` false, a 90-deg pull and go back round the door to its inner side). Action
`close` (close_door.run): push the door most of the way shut with the hand -- no grasp, the gripper untouched (it may
hold a container) -- against the door the open saved; it swings shut by itself from there. cuRobo plans every motion
(planning.py) against the fridge it is shown (world.py: the cabinet, the door at its angle, the handle, pushed into the
planner with set_world) and the planner's own wheelchair layers, all of it before anything moves; any failed plan or
check stops the run with the arm holding where it is (EngineError "refused"). The planner's world is put back when the
action ends.

SAFETY: the arm moves only if the node runs with `allow_execute:=true` AND the goal sets `execute`. Otherwise the goal
is a dry run (detect, plan and gate every leg; nothing moves) and the result says so. Someone stands at the e-stop
whenever allow_execute is on.

The wheelchair moves the open and the close plan (back ~30 cm before the close; 5-20 cm before the push-open's push,
when it needs one) are made by hand by default: the goal stops and asks, and a goal with `chair_moved` goes on. With
`drive_base` true an executing goal drives the base that fixed distance itself (base_drive, self.base) at `base_speed`
m/s and goes on in the same goal. A dry run with drive_base only checks the base's odometry is there.

    ros2 launch fridge fridge.launch.py use_orchestrator:=false
    make action CAP=fridge ACTION=open PARAMS='{"execute": false}'
    make action CAP=fridge ACTION=close PARAMS='{"execute": false}'

`go_to_start` (rammp-kitchen-capability-engines#86's "Other action items"): internal setup for `open`, not its own
orchestrator-registered action any more -- `open`'s own `execute()` runs it first, same move as before (the arm to
the fridge start pose, the joints `start_joints_deg`, the web app's Fridge pose; cuRobo's collision-free joint-space
plan from where the arm is, against the robot's own planner world -- the wheelchair's layers; on the level mount the
chair stand-in too -- the fridge isn't in it: nothing has detected it yet; the driver runs it,
go_to_joint_config; the gripper is untouched). A refusal or a stop there fails the `open` goal before the handle is
ever touched, the same as when it was its own goal sent first. The UI's own "Go to Fridge" button
(`go_to_start_ui`) still runs it on its own, unchanged, for repositioning the arm without opening the door.
"""

import contextlib
import math
import time
from functools import partial

import numpy as np
import rammp_arm
from capability_engine import Action, BaseError, Cancelled, CapabilityEngine, EngineError, run
from capability_ui import RunUI, cancel_own_run
from door_common import common as dc
from door_common import open_door as shared_open
from rammp_orchestrator_interfaces.msg import ActionAvailability

from . import base_close, base_drive, close_door, constants, motion, open_door, push_open, ui_text
from .kinematics import Chain
from .perception import WristCamera
from .planning import Planner
from .tee_logger import TeeLogger
from .world import PlannerWorld, chair_stand_in

# The arm driver's contact stop (kinova-gen3-ros2, docs/interface.md "Contact stops"): with contact_detection enforce
# it halts a goal (-11, "unexpected contact") once a joint's external torque passes its profile's threshold. Pulling
# the door against its seal and pushing it crossed the default profile (11-12: the swing stopped 3 cm short, the hand
# on the handle). As the driver's docs ask of a client expecting contact, an executed open or close switches to the
# loose profile and back to the default afterwards, whatever happens. Observe / off: the driver refuses the switch
# or stops nothing; either way the action runs as before.
CONTACT_THRESHOLDS_SERVICE = "/set_contact_thresholds"
CONTACT_SERVICE_WAIT_S = 2.0

COMMON = {
    "execute": {"type": "boolean", "default": False},
    "speed": {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": 1.0},
    # the base drives the wheelchair moves the plan needs (fixed distances, base_drive), instead of asking for them
    "drive_base": {"type": "boolean", "default": False},
    # ... at this speed (m/s), at most the node's base_max_speed
    "base_speed": {"type": "number", "exclusiveMinimum": 0, "default": base_drive.SPEED_DEFAULT},
}


def _schema(default):
    """JSON Schema type of a close setting from its default (None: a number or unset)."""
    if isinstance(default, bool):
        return {"type": "boolean", "default": default}
    if default is None:
        return {"type": ["number", "null"], "default": None}
    return {"type": "number", "default": default}


# ROS parameter -> default. Topics, paths and what is measured on the fridge are per robot (the fragment's params:).
PARAMS = {
    "allow_execute": False,
    "data_dir": "/fridge_data",
    # the arm's forward lean in its mount (deg): 0 (dojo) or 30 (flatbot, gen_1_5). Picks constants.MOUNTS
    "mount_tilt_deg": 0,
    # the open's grasp (constants.GRASPS): "side" (side_grasp.py: in along the door from the hinge side, one finger
    # behind the bar, tilted -40..40 deg) or "front" (fingers across the bar, straight in). Picks the placement advice
    "grasp": "side",
    "color_topic": "/wrist_camera/color/image_raw",
    "camera_info_topic": "/wrist_camera/color/camera_info",
    # every wrist camera's depth, aligned to colour on the D405 and the OAK; the D435i needs aligned_depth_to_color
    "depth_topic": "/wrist_camera/depth/image_rect_raw",
    "camera_frame": "",
    # which camera finds the handle and measures the door: "wrist" (color_topic, camera_info_topic, depth_topic: what
    # every executed open has used, and what GRIP_EXT was tuned on) or "scene" (the scene_* topics below, as the side
    # grasp measured the door on 11-06; its handle point is not the wrist camera's: GRIP_EXT is unchecked with it)
    "detect_camera": "wrist",
    # where the handle comes from: "sam3" (SAM 3's mask of sam3_prompts, from sam3_service) or "depth" (the vertical bar
    # sticking out of the door)
    "handle_source": "sam3",
    # how each look measures the door's direction (open_door.DOOR_NORMALS): "handle_model" (the printed handle's model,
    # RAMMP.Fridge.Handle5.STL, fit to SAM 3's handle mask on the depth: door_normal.py, from the side grasp), "handle"
    # (the bar's front and its plate), "plane" (a door-plane fit over the whole image), "square" (TESTING ONLY: the door
    # taken as square to the arm). handle_model and handle need handle_source sam3
    "door_normal": "handle_model",
    "sam3_service": "/perception/sam3/detect",
    "sam3_prompts": ["handle"],
    "sam3_threshold": 0.3,
    **constants.MEASURED,
    # the fridge's collision world for the cuRobo planner (world.py): this node writes it into planner_world_dir, a host
    # directory the planner container mounts too, at planner_world_dir_in_planner ("": the same path), and pushes it
    # with set_world. planner_base_layers: the robot world's layers every pushed scene lists again (as the planner sees
    # them; the chair's own layers are the planner config's and stay in every world). planner_restore_world: the world
    # put back when the action ends, resolved next to the planner's config
    "planner_world_dir": "/rammp_planner_worlds",
    "planner_world_dir_in_planner": "",
    "planner_base_layers": ["/config/robot/curobo/layer_mebot_floor.yaml"],
    "planner_restore_world": "world.yaml",
    "chair_back_dir": list(constants.CHAIR_BACK_DIR),
    # go_to_start's pose: the arm's joints J1..J7 (deg)
    "start_joints_deg": list(constants.START_JOINTS_DEG),
    # every run also records a rosbag into its run folder (bag.RunBag): the wrist camera this many times a second
    # (~75 MB a minute at 1) and TF
    "record_bag": True,
    "bag_frame_hz": 1.0,
    # ... and the scene camera's frames too (any of its topics "": not recorded), and boxer's 3D boxes ("": not)
    "scene_color_topic": "/scene_camera/color/image_raw",
    "scene_camera_info_topic": "/scene_camera/color/camera_info",
    "scene_depth_topic": "/scene_camera/depth/image_rect_raw",
    # ... and the wrist camera's rectified stereo pair (the OAK's infra1 and infra2, each with its camera_info; any ""
    # or no publisher: not recorded), to run a learned stereo matcher on later. The OAK names its left mono infra2: the
    # camera_infos say which is left. ~30 MB a minute at 1 (two 640 x 400 mono images)
    "wrist_infra1_topic": "/wrist_camera/infra1/image_rect_raw",
    "wrist_infra1_info_topic": "/wrist_camera/infra1/camera_info",
    "wrist_infra2_topic": "/wrist_camera/infra2/image_rect_raw",
    "wrist_infra2_info_topic": "/wrist_camera/infra2/camera_info",
    "boxes_topic": "/perception/object_detections_3d",
    # drive_base: its limits and the MIB drive profile (base_drive.PARAMS)
    **base_drive.PARAMS,
    # the mock only: every failure this node can really report for open / close (MOCK_FAILURE_CYCLE), each raised
    # for this many consecutive mock attempts before the next one takes its turn -- so a live UI run's every
    # fail/retry panel gets rehearsed, one press at a time, in the order a real run would meet them (box_opening's
    # own mock_fail_repeat, same convention). Then (every one having had its turn) the mock succeeds
    # unconditionally, as it always has. 0: the cycle is off -- the mock always succeeds immediately, same as
    # before this parameter existed (fridge's mock never runs the real detector/planner, unlike microwave's).
    # Counted per action_id ("open" / "close") independently, kept across separate goals (_mock_outcome)
    "mock_fail_repeat": 1,
}

# The UI's buttons (one press each, no settings): the action each runs, with what. Go to Fridge: the start pose
# (start_joints_deg) at 0.7; the open at 0.7 (faster than TESTING.md's 0.2, 11-12); the close at its
# default 0.7 (slower, the swing doesn't
# carry the door shut). A wheelchair move the open's push or the close
# needs is asked for on the UI (Continue, then the rest with chair_moved), or, on the "wheelchair drives" buttons,
# driven by the base (drive_base) within the goal.
UI_DRIVE = {"drive_base": True, "base_speed": 0.03}
UI_ACTIONS = {
    "go_to_start_ui": ("go_to_start", "Go to Fridge", {"execute": True, "speed": 0.7}),
    "open_door_ui": ("open", "Open Fridge Door", {"execute": True, "speed": 0.7}),
    "open_door_drive_ui": ("open", "Open Fridge Door (wheelchair drives)", {"execute": True, "speed": 0.7, **UI_DRIVE}),
    "close_door_ui": ("close", "Close Fridge Door", {"execute": True}),
    "close_door_drive_ui": ("close", "Close Fridge Door (wheelchair drives)", {"execute": True, **UI_DRIVE}),
}
UI_TITLE = {"go_to_start": "Go to fridge", "open": "Open fridge", "close": "Close fridge"}
UI_MOVING = {
    "go_to_start": "Moving the arm to the fridge.",
    "open": "Opening the fridge door. The arm is moving.",
    "close": "Closing the fridge door. The arm is moving.",
}
UI_DONE = {
    "go_to_start": "The arm is in front of the fridge.",
    "open": "Fridge door opened.",
    "close": "Fridge door closed.",
}
UI_NOT_MOVED = {
    "go_to_start": "Mock: the move to the fridge planned. No arm motion.",
    "open": "Mock: fridge door opened. No arm motion.",
    "close": "Mock: fridge door closed. No arm motion.",
}
UI_WHAT = {"open": "open the fridge", "close": "close the fridge", "go_to_start": "move to the fridge"}

# mock_fail_repeat cycles through these, per action_id, in the order a real run would meet them: (kind, message).
# "refused" entries are real `raise Refused(message)`s this node's own open_door.py / door_common.open_door /
# close_door.py can produce (detection, plausibility/agreement checks, grasp tracking, swing re-check, tilt...) --
# execute() raises EngineError("refused", f"{message} -- the arm holds where it is", ...) for them, the SAME way a
# real Refused is caught and reported (_ui_maybe_holding/_ui_can_retry key off this text, exactly as for a real
# refusal: an entry whose words say "on the handle" / "holding the handle" is treated as maybe-holding, same as a
# real one). "stopped" entries are a motion that halted partway (ok=False: the swing itself, or what follows it) --
# execute() logs the message then raises the SAME generic EngineError("stopped", "the {action_id} stopped short --
# the arm holds where it is", ...) a real halted motion produces (no custom text reaches the UI for these either
# way); _ui_maybe_holding already treats every "stopped" open failure as maybe-holding unconditionally, so no entry
# needs to signal that separately. One real UI path is NOT mocked here: the close's "move the wheelchair, then
# retry with chair_moved" branch (_ui_close_move) keys off close_door.LAST_CHAIR_BACK, a real module global the
# mock never touches -- a close refusal here always just shows as a normal retryable refusal instead.
MOCK_FAILURE_CYCLE = {
    "open": (
        ("refused", "No RGB-D frames"),
        ("refused", "NO DETECTION (color) after 6 retries"),
        ("refused", "No two of 3 detections agreed within 3 cm -- refusing."),
        ("refused", "the two hinge detections differ by more than 5 cm -- refusing."),
        ("refused", "handle x=0.950 outside plausible (0.3, 0.8) -- refusing."),
        ("refused", "hinge radius 60.0 cm is implausible (door ~35 cm) -- refusing."),
        (
            "refused",
            "no grasp + swing passes the sim checks from here -- refusing before any motion. "
            "Start joints [12.0, -45.0, 0.0, -100.0, 0.0, 60.0, 90.0].",
        ),
        ("refused", "Gripper still closed after opening -- refusing to grasp."),
        ("refused", "Did not reach the line-up point -- ABORT before touching the handle, gripper untouched."),
        ("refused", "Tracking 4.0 cm at the grasp -- ABORT, gripper untouched."),
        ("refused", "Gripper is OPEN -- nothing grasped. Refusing to swing."),
        (
            "refused",
            "swing re-check from the real grasp failed (ik unreachable) -- stopping, still holding the " "handle.",
        ),
        ("stopped", "swing did not finish -- stopping (still holding the handle)."),
        (
            "stopped",
            "RELEASE/PUSH-OPEN STOPPED SHORT: the push or back-off halted partway, the hand already off " "the handle.",
        ),
    ),
    "close": (
        ("refused", "/fridge_data/door.json has no opened door: the swing writes it."),
        ("refused", "chair_moved, but no close has planned a wheelchair move: send a dry run first."),
        ("refused", "the close doesn't plan with the wheelchair moved back 25 cm: StartNotClear -- refusing."),
        ("refused", "after the wheelchair move the close no longer plans (StartNotClear) -- the arm holds."),
        ("refused", "the hand would tilt -- refusing, arm untouched."),
        ("stopped", "CLOSE STOPPED SHORT: the push halted partway -- the arm holds where it is."),
    ),
}

# A failed goal on the UI: its own reason in plain words, what state it leaves things in and what to do (ui_text; the
# full message stays in the log)
BASE_CONTROL_STATUS_TOPIC = "/base/control_status"  # the MIB's rt/base/control_status (rammp-rtps control_message.hpp)


def _base_topics():
    """The drive base's topics for the run bag, every message (RunBag's `full`): what the MIB says (MibStatus: state,
    profile, ground speed, error; ControlStatus: arbitration on, owner, commands it rejected), what was sent to it
    (DriveCommand, and TwistSetpoint: this node's own twists, token included), and its odometry. Names from
    capability_engine.base, so they are the ones self.base uses. QoS as their publishers': best-effort, except
    ControlStatus (reliable, latched: transient_local, depth 1)."""
    from capability_engine import base as B
    from nav_msgs.msg import Odometry
    from rammp_base_interfaces.msg import DriveCommand, MibStatus, TwistSetpoint
    from rammp_common_interfaces.msg import ControlStatus
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data

    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    return [
        (B.MIB_STATUS_TOPIC, "rammp_base_interfaces/msg/MibStatus", MibStatus, qos_profile_sensor_data),
        (BASE_CONTROL_STATUS_TOPIC, "rammp_common_interfaces/msg/ControlStatus", ControlStatus, latched),
        (B.DRIVE_COMMAND_TOPIC, "rammp_base_interfaces/msg/DriveCommand", DriveCommand, qos_profile_sensor_data),
        (B.TWIST_TOPIC, "rammp_base_interfaces/msg/TwistSetpoint", TwistSetpoint, qos_profile_sensor_data),
        (B.ODOM_TOPIC, "nav_msgs/msg/Odometry", Odometry, qos_profile_sensor_data),
    ]


def _joint_gap_deg(q_a, q_b):
    """The largest joint difference between `q_a` and `q_b` (rad), deg; the free joints compared the short way."""
    d = np.asarray(q_a, float) - np.asarray(q_b, float)
    d[rammp_arm.CONTINUOUS] = (d[rammp_arm.CONTINUOUS] + np.pi) % (2 * np.pi) - np.pi
    return float(np.degrees(np.max(np.abs(d))))


class Capability(CapabilityEngine):
    display_name = "Fridge"
    perception_classes = ["fridge"]
    required_resources = ["arm", "gripper", "base"]  # the base only with drive_base
    actions = [
        Action(
            "open",
            "Open the door",
            params_schema={
                "type": "object",
                "properties": {
                    **COMMON,
                    "swing_deg": {"type": "integer", "minimum": 30, "maximum": 110},
                    "push_open": {"type": "boolean", "default": True},
                    # full-pull path only (push_open false): False tests the pull alone -- after the swing just let go
                    # and back off the handle, no round-the-door (the plan is gated by the back-off only)
                    "around": {"type": "boolean", "default": True},
                    # grasp this far (m) above the middle of the handle bar, below if negative; refused off the bar
                    # (handle_length_m)
                    "grasp_offset_m": {"type": "number", "default": 0.0},
                    # a run stopped holding the handle: let go, back off, nothing else
                    "release_only": {"type": "boolean", "default": False},
                    # the push-open asked for a wheelchair move after the pull and it was made: push the door on
                    "chair_moved": {"type": "boolean", "default": False},
                    # false: plan the open with no wheelchair move (the push from where the chair is, or refuse)
                    "base_moves": {"type": "boolean", "default": True},
                    # a dry run that plans OK also writes the door file as the planned open would leave it, so the
                    # close can be tested without an executed open (open the door to that angle by hand)
                    "save_door": {"type": "boolean", "default": False},
                },
            },
        ),
        Action(
            "close",
            "Close the door",
            params_schema={
                "type": "object",
                "properties": {
                    **COMMON,
                    # at least this, or the swing doesn't carry the door shut
                    "speed": {**COMMON["speed"], "default": constants.CLOSE_SPEED},
                    **{k: _schema(v) for k, v in close_door.GOAL_SETTINGS.items()},
                },
            },
        ),
        Action(
            "close_base",
            "Close the door with the arm and wheelchair",
            params_schema={
                "type": "object",
                "properties": {
                    "execute": COMMON["execute"],
                    **{k: _schema(v) for k, v in base_close.SETTINGS.items()},
                    "base_speed": {**_schema(base_close.SETTINGS["base_speed"]), "exclusiveMinimum": 0},
                    "base_max_m": {**_schema(base_close.SETTINGS["base_max_m"]), "minimum": 0},
                    "force_stop_n": {**_schema(base_close.SETTINGS["force_stop_n"]), "exclusiveMinimum": 0},
                    "hold_force_n": {**_schema(base_close.SETTINGS["hold_force_n"]), "exclusiveMinimum": 0},
                    "arm_speed": {**_schema(base_close.SETTINGS["arm_speed"]), "exclusiveMinimum": 0, "maximum": 1},
                    "look_back_max_m": {**_schema(base_close.SETTINGS["look_back_max_m"]), "minimum": 0},
                },
            },
        ),
        # the UI's buttons: one press runs the whole action (UI_ACTIONS), panels on the UI bridge
        *(Action(ui_id, label) for ui_id, (_, label, _) in UI_ACTIONS.items()),
    ]

    def get_logger(self):
        return TeeLogger(super().get_logger())

    def __init__(self):
        super().__init__("fridge")
        self.cfg = {name: self.declare_parameter(name, default).value for name, default in PARAMS.items()}
        self._mock_attempts = {}  # mock_fail_repeat's count, per action_id, across separate goals (_mock_outcome)
        # an empty string can arrive as "null" (sheppy's params file, 10-29: camera_frame) -- it means empty
        self.cfg = {
            k: "" if isinstance(v, str) and v.strip().lower() in ("null", "none") else v for k, v in self.cfg.items()
        }
        open_door.configure(
            self.cfg["data_dir"],
            self.cfg["mount_tilt_deg"],
            self.cfg["door_normal"],
            self.cfg["grasp"],
            **{k: self.cfg[k] for k in constants.MEASURED},
        )
        if self.cfg["handle_source"] not in ("depth", "sam3"):
            raise ValueError(f"handle_source must be 'depth' or 'sam3', not {self.cfg['handle_source']!r}")
        if self.cfg["door_normal"] in ("handle_model", "handle") and self.cfg["handle_source"] != "sam3":
            raise ValueError(f"door_normal {self.cfg['door_normal']} needs handle_source sam3 (the handle's mask)")
        if self.cfg["detect_camera"] not in ("scene", "wrist"):
            raise ValueError(f"detect_camera must be 'scene' or 'wrist', not {self.cfg['detect_camera']!r}")
        scene_cam = self.cfg["detect_camera"] == "scene"
        self.detect_topics = tuple(
            self.cfg[k]
            for k in (
                ("scene_color_topic", "scene_camera_info_topic", "scene_depth_topic")
                if scene_cam
                else ("color_topic", "camera_info_topic", "depth_topic")
            )
        )
        if not all(self.detect_topics):
            raise ValueError(
                f"detect_camera {self.cfg['detect_camera']}: its colour, info and depth topics must be set"
            )
        shared_open.configure(HANDLE_SOURCE=self.cfg["handle_source"])
        if len(self.cfg["start_joints_deg"]) != len(constants.START_JOINTS_DEG):
            raise ValueError(f"start_joints_deg must be 7 joint angles (deg), not {self.cfg['start_joints_deg']!r}")
        if self.cfg["record_bag"] and not self.mock:
            from .bag import RunBag  # here, not at import: rosbag2, which the planning tests don't have

            cams = [(self.cfg["color_topic"], self.cfg["camera_info_topic"], self.cfg["depth_topic"])]
            scene = (self.cfg["scene_color_topic"], self.cfg["scene_camera_info_topic"], self.cfg["scene_depth_topic"])
            if all(scene):
                cams.append(scene)
            extra = []
            if self.cfg["boxes_topic"]:
                from rammp_perception_interfaces.msg import ObjectDetections

                extra.append(
                    (self.cfg["boxes_topic"], "rammp_perception_interfaces/msg/ObjectDetections", ObjectDetections)
                )
            stereo = tuple(
                self.cfg[f"wrist_{k}"]
                for k in ("infra1_topic", "infra1_info_topic", "infra2_topic", "infra2_info_topic")
            )
            stereo = [stereo] if all(stereo) else []
            full = _base_topics()
            motion.BAG = lambda run_dir: RunBag(self, run_dir, cams, self.cfg["bag_frame_hz"], extra, stereo, full)
        self._fk = None  # the arm's forward kinematics, from its model (read in the first action)
        # SAM 3's client lives as long as the node (a client gets no messages; only subscriptions are per action)
        self.sam3 = None
        if self.cfg["handle_source"] == "sam3":
            from rammp_perception_interfaces.srv import Detect
            from rclpy.callback_groups import ReentrantCallbackGroup

            self.sam3 = self.create_client(Detect, self.cfg["sam3_service"], callback_group=ReentrantCallbackGroup())
        self.get_logger().info(
            f"allow_execute={self.cfg['allow_execute']}: "
            + ("the arm WILL move on execute goals" if self.cfg["allow_execute"] else "every goal is a dry run")
        )

    def availability(self, instance_id, world_state):
        """The UI is offered only its buttons (UI_ACTIONS); open / close stay callable directly too (their
        settings need choosing: from the UI, with none, they would only dry-run). go_to_start is no longer a
        direct action (rammp-kitchen-capability-engines#86's "Other action items"): it only runs internally,
        as open's own first step, or via its own UI button (go_to_start_ui).

        rammp-kitchen-capability-engines#86: a door button (open*/close*) is offered only while the gripper
        holds nothing, and open* only while the fridge (`instance_id`) is not already `opened`
        (missing/unknown counts as not opened), close* only while it is. go_to_start* is never gated here --
        it only repositions the arm. `world_state_checking_bypass` (rammp-orchestrator#15), true by default,
        skips these checks -- a dev/debug convenience for iterating on world-state criteria one capability at
        a time."""
        actions = [a for a in super().availability(instance_id, world_state) if a.action_id in UI_ACTIONS]
        if world_state.get("world_state_checking_bypass", True):
            return actions
        holding = (world_state.get("gripper") or {}).get("holding")
        opened = ((world_state.get("objects") or {}).get(instance_id) or {}).get("opened") is True
        out = []
        for a in actions:
            op = UI_ACTIONS[a.action_id][0]
            if op == "go_to_start":
                why = ""
            elif holding:
                why = f"the gripper holds {holding}: empty it before the next run"
            elif op == "open" and opened:
                why = "the fridge door is already open"
            elif op == "close" and not opened:
                why = "the fridge door is not open"
            else:
                why = ""
            out.append(ActionAvailability(action_id=a.action_id, available=not why, reason=why))
        return out

    def execute(self, action_id, params, ctx):
        if action_id in UI_ACTIONS:
            try:
                return self._ui_run(action_id, ctx)
            finally:
                self._ui = None  # a direct goal after it shows nothing
        if action_id == "close_base":
            return self._close_base(params, ctx)
        return self._execute(action_id, params, ctx)

    # -- the UI's buttons (UI_ACTIONS): panels through ctx.update_user_panel(), docs/UI_JSON_SCHEMA.md -----------

    def _ui_run(self, ui_id, ctx):
        """One UI press runs the whole action (UI_ACTIONS), with panels (capability_ui.RunUI): what it is doing, with
        Stop (it cancels this run as the orchestrator's cancel does: the arm and base stop, then a "Stopped" notice);
        a wheelchair move it needs (Continue / Stop; the "wheelchair drives" buttons drive it instead); a recoverable
        refusal (its reason, the same button to try again, Stop); and how it ended (Done). A failure that may have left
        the hand on the handle, or any other, is shown with Done only and not retried. Every wait is bounded (Done
        UI_NOTICE_TIMEOUT_S, a question UI_PROMPT_TIMEOUT_S, then no_answer). With no UI session (no token) nothing is
        shown or waited for: a move or retry it would ask for ends the goal as the direct action would."""
        action_id, label, ui_params = UI_ACTIONS[ui_id]
        params = dict(ui_params)
        title = UI_TITLE[action_id]
        log = self.get_logger()
        # the clock is this module's `time`, so a test can run the waits on a fake one
        ui = RunUI(ctx, title, cancel=lambda: cancel_own_run(self), logger=log, clock=time.monotonic, sleep=time.sleep)
        self._ui = ui  # _ui_driving's panel while the base drives the wheelchair (drive_base)
        if not self.mock and not self.cfg["allow_execute"]:
            error = EngineError(
                "execution_disabled", "allow_execute is false: the UI's buttons run only with it true", recoverable=True
            )
            self._ui_failed(ui, action_id, error)
            raise error
        while True:
            ctx.checkpoint()
            self._drove = False  # as _execute sets it: a Stop before _execute runs mustn't read the last goal's
            try:
                result = ui.motion(
                    UI_MOVING[action_id],
                    lambda: self._execute(action_id, dict(params), ctx),
                    stopped_note=lambda: self._ui_stopped_note(action_id),
                )
            except Cancelled:
                raise
            except EngineError as error:
                if ui.user_stopped:  # stopped on the UI (a move that ended as a failure): the Stopped notice said so
                    raise
                move = self._ui_close_move(action_id, error, params)
                if move:  # the close planned, with the wheelchair moved first
                    log.info(f"{ui_id}: the close asks for a wheelchair move of {move * 100:+.0f} cm (+ back)")
                    if not self._ui_ask_move(ui, action_id, move, "close the door"):
                        raise  # no UI session: as the direct close, which says the move
                    params["chair_moved"] = True
                    continue
                log.error(f"{ui_id}: {error}")
                if self._ui_can_retry(action_id, error):
                    if not self._ui_ask_retry(ui, action_id, label, error):
                        raise
                    continue
                self._ui_failed(ui, action_id, error)
                raise
            except Exception:  # a bug: shown, then failed as the engine reports it
                if not ui.user_stopped:
                    self._ui_failed(ui, action_id, None)
                raise
            move = push_open.NEXT_MOVE if action_id == "open" and result.get("executed") else 0.0
            if move and not params.get("chair_moved"):  # the pull is done; the push needs the wheelchair moved first
                log.info(f"{ui_id}: the push-open asks for a wheelchair move of {move * 100:+.0f} cm (+ back)")
                if not self._ui_ask_move(ui, action_id, move, "push the door open"):
                    return result  # no UI session: as the direct open, whose note says the move
                params["chair_moved"] = True
                continue
            # mock: nothing moved (go_to_start dry-runs there). On hardware a go_to_start already at the pose doesn't
            # execute, and is done all the same
            done = UI_NOT_MOVED[action_id] if self.mock else UI_DONE[action_id]
            ui.notice(done, timeout_s=constants.UI_NOTICE_TIMEOUT_S)
            return result

    @staticmethod
    def _ui_close_move(action_id, error, params):
        """The wheelchair move (m, + back) a close refused for before moving anything: it planned with that move,
        and asks for it (close_door.run, without chair_moved or drive_base). 0: not that refusal."""
        if (
            action_id != "close"
            or error.error_code != "refused"
            or params.get("chair_moved")
            or params.get("drive_base")
        ):
            return 0.0
        return float(close_door.LAST_CHAIR_BACK or 0.0)

    def _ui_can_retry(self, action_id, error):
        """A check refused (recoverable) with nothing holding: the same button may try again. Never after an open
        that may have left the hand on the handle, and never once the goal drove the wheelchair (drive_base): a
        retry would drive the picked move again from where it now is."""
        if error.error_code != "refused" or not error.recoverable or getattr(self, "_drove", False):
            return False
        return not Capability._ui_maybe_holding(action_id, error)

    @staticmethod
    def _ui_maybe_holding(action_id, error):
        """Whether a failed open may have left the hand on the handle: a motion that stopped short, a refusal that
        says so, or a bug (None). Not a refusal before or without the grasp, a gate, bad settings or the base."""
        if action_id != "open":
            return False
        if error is None or error.error_code == "stopped":
            return True
        return error.error_code == "refused" and any(t in str(error) for t in ("on the handle", "holding the handle"))

    def _ui_stopped_note(self, action_id):
        """What the Stopped notice adds: the hand may be on the handle (an open; the close pushes with the hand and
        go_to_start never touches the door), and the wheelchair has moved (drive_base)."""
        note = ui_text.STOPPED_OPEN if action_id == "open" else ""
        if getattr(self, "_drove", False):
            note += f" {ui_text.DROVE} {ui_text.DROVE_TODO}"
        return note.strip()

    @contextlib.contextmanager
    def _ui_driving(self, action_id, move):
        """Around a drive_base move of the wheelchair, on a UI button: the moving panel says the wheelchair is driving
        (`move` m, + back), Stop still on it; once the drive ends, the action's own moving text again. Panel text only:
        nothing here changes the drive, and a panel that fails is only logged. A direct goal shows nothing."""
        ui = getattr(self, "_ui", None)

        def show(message):
            try:
                ui.moving(message)
            except Exception as e:
                self.get_logger().warning(f"UI driving panel: couldn't show it: {e!r}")

        if ui is not None:
            show(ui_text.driving(move))
        yield
        if ui is not None:  # not after a drive that raised: the Stopped or failure notice follows
            show(UI_MOVING[action_id])

    def _ui_failed(self, ui, action_id, error):
        """The failure on the UI (Done): its reason in plain words, the state it leaves things in, what to do
        (ui_text, from the error's own message). It never hides the failure it reports: anything it raises is only
        logged."""
        try:
            message = ui_text.failure(
                action_id,
                error,
                maybe_holding=self._ui_maybe_holding(action_id, error),
                drove=bool(getattr(self, "_drove", False)),
            )
            ui.error(message, title=f"Couldn't {UI_WHAT[action_id]}", timeout_s=constants.UI_NOTICE_TIMEOUT_S)
        except Exception as e:
            self.get_logger().warning(f"UI failure panel: couldn't show it: {e!r}")

    def _ui_answer(self, ui, what, pressed, yes):
        """A question's answer: True once `yes` was pressed; False with no UI session to ask on. No answer in
        UI_PROMPT_TIMEOUT_S raises no_answer. (Stop, or a cancel, has already raised Cancelled in ui.ask.)"""
        self.get_logger().info(f"UI prompt {what!r}: {pressed or 'no answer'}")
        if pressed == yes:
            return True
        if not ui.connected:
            return False
        raise EngineError("no_answer", f"no answer on the UI in {constants.UI_PROMPT_TIMEOUT_S:.0f} s", True)

    def _ui_ask_move(self, ui, action_id, move, then):
        """Ask for the wheelchair move `move` (m, + back), then Continue (or Stop)."""
        way = "back, away from the fridge" if move > 0 else "forward, toward the fridge"
        message = (
            f"Move your wheelchair straight {way}, about {abs(move) * 100:.0f} cm, without turning it. "
            f"Then press Continue to {then}."
        )
        buttons = [{"button_id": "continue", "label": "Continue"}]
        pressed = ui.ask(message, buttons, timeout_s=constants.UI_PROMPT_TIMEOUT_S)
        return self._ui_answer(ui, "wheelchair move", pressed, "continue")

    def _ui_ask_retry(self, ui, action_id, label, error):
        """A recoverable refusal: what happened and what to change (ui_text), and the same button to try again (or
        Stop)."""
        message = ui_text.retry_prompt(action_id, error, label)
        buttons = [{"button_id": "retry", "label": label}]
        title = f"Couldn't {UI_WHAT[action_id]}"
        pressed = ui.ask(message, buttons, timeout_s=constants.UI_PROMPT_TIMEOUT_S, title=title, style="warning")
        return self._ui_answer(ui, "try again", pressed, "retry")

    def _set_contact_profile(self, name):
        """The arm driver's contact thresholds to `name` ("loose" / "default"). (accepted, what the driver said)."""
        try:
            from rammp_arm_interfaces.srv import SetContactThresholds
        except ImportError:
            return False, "these interfaces have no SetContactThresholds (rammp_arm_interfaces too old)"
        if getattr(self, "_contact_client", None) is None:
            self._contact_client = self.create_client(SetContactThresholds, CONTACT_THRESHOLDS_SERVICE)
        if not self._contact_client.wait_for_service(timeout_sec=CONTACT_SERVICE_WAIT_S):
            return False, f"{CONTACT_THRESHOLDS_SERVICE} does not answer"
        req = SetContactThresholds.Request()
        req.profile = {
            "loose": SetContactThresholds.Request.PROFILE_LOOSE,
            "default": SetContactThresholds.Request.PROFILE_DEFAULT,
        }[name]
        token = getattr(getattr(self.arm, "_driver", None), "token", None)
        if token is not None:
            req.token = list(token)
        future = self._contact_client.call_async(req)
        deadline = time.monotonic() + CONTACT_SERVICE_WAIT_S
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not future.done():
            return False, f"{CONTACT_THRESHOLDS_SERVICE} did not answer in {CONTACT_SERVICE_WAIT_S:.0f} s"
        got = future.result()
        return bool(got.accepted), (str(got.message or "") or f"thresholds now {list(got.thresholds)} N.m")

    @contextlib.contextmanager
    def _contact_expected(self, execute):
        """An executed open / close: the driver's loose contact profile for its length, the default after."""
        if not execute or self.mock:
            yield
            return
        ok, said = self._set_contact_profile("loose")
        self.get_logger().info(f"contact stop: loose profile {'on' if ok else 'NOT set'} ({said})")
        try:
            yield
        finally:
            if ok:
                back, said = self._set_contact_profile("default")
                log = self.get_logger().info if back else self.get_logger().error
                log(f"contact stop: default profile {'back' if back else 'NOT restored'} ({said})")

    def _mock_outcome(self, action_id):
        """mock_fail_repeat's own cycle (microwave/place_container's convention): this action_id's next
        MOCK_FAILURE_CYCLE entry, each one taken `mock_fail_repeat` attempts in a row before the next takes its
        turn; once every entry has had its turn, None forever after (the mock succeeds unconditionally). 0 (or an
        empty cycle) means always None: the mock always succeeds, as it did before this parameter existed."""
        repeat = int(self.cfg["mock_fail_repeat"])
        cycle = MOCK_FAILURE_CYCLE.get(action_id, ())
        if repeat <= 0 or not cycle:
            return None
        attempt = self._mock_attempts.get(action_id, 0)
        self._mock_attempts[action_id] = attempt + 1
        index = attempt // repeat
        return cycle[index] if index < len(cycle) else None

    def _close_base(self, params, ctx):
        settings = {key: params.get(key, default) for key, default in base_close.SETTINGS.items()}
        if not isinstance(params.get("execute", False), bool) or not isinstance(settings["home"], bool):
            raise EngineError("bad_params", "'execute' and 'home' must be booleans", recoverable=True)
        for key, value in settings.items():
            if key != "home" and (isinstance(value, bool) or not isinstance(value, float | int)):
                raise EngineError("bad_params", f"'{key}' must be a number", recoverable=True)
        if not 0.0 < settings["base_speed"] <= self.cfg["base_max_speed"]:
            raise EngineError(
                "bad_params", f"'base_speed' must be in (0, {self.cfg['base_max_speed']}] m/s", recoverable=True
            )
        for key in ("base_max_m", "look_back_max_m"):
            if not math.isfinite(settings[key]) or settings[key] < 0:
                raise EngineError("bad_params", f"'{key}' must be finite and nonnegative", recoverable=True)
        if not math.isfinite(settings["force_stop_n"]) or settings["force_stop_n"] <= 0:
            raise EngineError("bad_params", "'force_stop_n' must be finite and positive", recoverable=True)
        if not 0.0 < settings["hold_force_n"] <= settings["force_stop_n"]:
            raise EngineError("bad_params", "'hold_force_n' must be in (0, force_stop_n]", recoverable=True)
        if not 0.0 < settings["arm_speed"] <= 1.0:
            raise EngineError("bad_params", "'arm_speed' must be in (0, 1]", recoverable=True)
        if self.mock:
            ctx.progress("close_base", 100.0, "mock: nothing detected or moved")
            return {"executed": False, "mock": True}
        execute = bool(params.get("execute", False)) and self.cfg["allow_execute"]
        note = "allow_execute is false: ran as a DRY RUN" if params.get("execute") and not execute else ""
        ctx.progress("close_base", 0.0, note or ("executing" if execute else "dry run"))
        ctx.checkpoint()
        if self._fk is None:
            self._fk = Chain(self.arm.robot_description())
        camera = WristCamera(
            self,
            self.cfg["scene_color_topic"],
            self.cfg["scene_camera_info_topic"],
            self.cfg["scene_depth_topic"],
            rammp_arm.FRAME,
            "",
        )
        dc.set_output(self.get_logger().info)
        try:
            report = base_close.run(self, ctx, self._fk, camera, execute, **settings)
        except dc.Refused as e:
            raise EngineError("refused", f"{e} -- the arm holds where it is", recoverable=True) from e
        except BaseError as e:
            raise EngineError(
                "base_stopped",
                f"{e} -- the base is stopped and the arm holds where it is; check where the wheelchair is before any "
                "new goal",
                recoverable=True,
            ) from e
        finally:
            dc.set_output(None)
        return {**report, "note": note}

    def _execute(self, action_id, params, ctx):
        self._drove = False  # whether this goal has driven the wheelchair (drive_base)
        speed = float(params.get("speed", constants.CLOSE_SPEED if action_id == "close" else 1.0))
        if not 0.0 < speed <= 1.0:
            raise EngineError("bad_params", "'speed' must be in (0, 1]", recoverable=True)
        execute = bool(params.get("execute", False)) and self.cfg["allow_execute"]
        note = "allow_execute is false: ran as a DRY RUN" if params.get("execute") and not execute else ""
        drive_base = bool(params.get("drive_base", False))
        base_speed = float(params.get("base_speed", base_drive.SPEED_DEFAULT))
        if drive_base and not 0.0 < base_speed <= self.cfg["base_max_speed"]:
            raise EngineError(
                "bad_params", f"'base_speed' must be in (0, {self.cfg['base_max_speed']}] m/s", recoverable=True
            )
        if drive_base and params.get("chair_moved"):
            raise EngineError(
                "bad_params",
                "drive_base drives the wheelchair itself; chair_moved is for after you moved it by hand -- send one",
                recoverable=True,
            )
        if action_id == "go_to_start":  # mock too: self.arm's mock plans and moves the mock joints
            return self._go_to_start(ctx, execute, speed, note)
        if self.mock:
            outcome = self._mock_outcome(action_id)
            if outcome is not None:
                kind, message = outcome
                if kind == "refused":
                    raise EngineError("refused", f"{message} -- the arm holds where it is", recoverable=True)
                self.get_logger().info(f"mock: {message}")
                raise EngineError(
                    "stopped", f"the {action_id} stopped short -- the arm holds where it is", recoverable=True
                )
            ctx.progress(action_id, 100.0, "mock: nothing detected or moved")
            return {"executed": False, "mock": True}

        ctx.checkpoint()
        if action_id == "open":
            # go_to_start isn't its own orchestrator-registered action any more (rammp-kitchen-capability-engines#86's
            # "Other action items"): it's internal setup for open, sent first here, same as it was when a separate
            # goal had to be sent for it. A refusal/stop here raises the same way and leaves the arm holding where it
            # is, before the handle is ever touched.
            self._go_to_start(ctx, execute, speed, note)
        if self._fk is None:  # the arm's own model, as the planner plans on it (/arm/robot_description)
            self._fk = Chain(self.arm.robot_description())
        world = self._planner_world()
        planner = Planner(self.arm, world, self._fk, ctx.checkpoint, budget_s=constants.PLAN_BUDGET_S)
        # the camera's subscriptions and tf buffer are this action's: the engine destroys them when it ends
        dc.set_camera(
            WristCamera(  # the detection camera (detect_camera): the wrist's or the scene's
                self,
                *self.detect_topics,
                rammp_arm.FRAME,
                self.cfg["camera_frame"] if self.cfg["detect_camera"] == "wrist" else "",
                sam3=self.sam3,
                sam3_prompts=self.cfg["sam3_prompts"],
                sam3_threshold=self.cfg["sam3_threshold"],
            )
        )
        dc.set_output(self.get_logger().info)
        shared_open.configure(CHECKPOINT=ctx.checkpoint)  # a cancel stops a long plan, not only a motion
        ctx.progress(action_id, 0.0, note or ("executing" if execute else "dry run"))
        log_args = {**params, "execute": execute}
        # a dry run gets it too, for its messages; it refuses to drive unless the goal executes
        drive_chair = None
        if drive_base:
            base_cfg = {k: self.cfg[k] for k in base_drive.PARAMS}
            move_chair = partial(
                base_drive.move_chair, self.base, self.arm, ctx, speed=base_speed, cfg=base_cfg, execute=execute
            )

            def drive_chair(move):
                self._drove = True  # from its first command on, wherever it ends: the UI then never retries
                with self._ui_driving(action_id, move):  # a UI button's panel says the wheelchair is driving
                    return move_chair(move)

        contact = contextlib.ExitStack()  # the loose contact profile while an executed open / close runs
        try:
            # before the arm moves, if this goal may drive the base: its odometry and the arm's e-stop status are there
            if action_id == "open":
                may_drive = (
                    bool(params.get("push_open", True))
                    and not params.get("release_only")
                    and bool(params.get("base_moves", True))
                )
            else:
                may_drive = params.get("chair_back") is None or float(params["chair_back"]) != 0
            if drive_base and may_drive:
                base_drive.check(self.base, self.arm)
            contact.enter_context(self._contact_expected(execute))
            if action_id == "open":
                ok = open_door.run(
                    self.arm,
                    planner,
                    execute,
                    swing_deg=params.get("swing_deg"),
                    push=bool(params.get("push_open", True)),
                    release_only=bool(params.get("release_only", False)),
                    speed=speed,
                    log_args=log_args,
                    grasp_offset=float(params.get("grasp_offset_m", 0.0)),
                    save_door=bool(params.get("save_door", False)),
                    around=bool(params.get("around", True)),
                    chair_moved=bool(params.get("chair_moved", False)),
                    chair_back_dir=self.cfg["chair_back_dir"],
                    drive_chair=drive_chair,
                    base_moves=bool(params.get("base_moves", True)),
                )
                if ok and push_open.NEXT_STEP:  # the wheelchair move it asks for, where the goal was sent
                    ctx.progress(action_id, 100.0, push_open.NEXT_STEP)
                    note = f"{note}. {push_open.NEXT_STEP}" if note else push_open.NEXT_STEP
            else:
                settings = {k: v for k, v in params.items() if k in close_door.GOAL_SETTINGS}
                ok = close_door.run(
                    self.arm,
                    planner,
                    execute,
                    chair_back_dir=self.cfg["chair_back_dir"],
                    speed=speed,
                    log_args=log_args,
                    drive_chair=drive_chair,
                    **settings,
                )
                chair_back = close_door.LAST_CHAIR_BACK or 0.0  # the move the plan used
                if ok and not execute and chair_back != 0 and drive_base:
                    next_step = (
                        f"Plan OK. With execute true and drive_base true the base drives the wheelchair "
                        f"{close_door.how_moved(chair_back)} at {base_speed:.2f} m/s, then closes."
                    )
                    ctx.progress(action_id, 100.0, next_step)
                    note = f"{note}. {next_step}" if note else next_step
                elif ok and not execute and chair_back != 0 and not settings.get("chair_moved"):
                    # the plan passed: say, where the goal was sent (feedback and the result), what comes next
                    next_step = (
                        f"Plan OK. {close_door.move_chair(chair_back)}, then send the close with execute true and "
                        "chair_moved true."
                    )
                    ctx.progress(action_id, 100.0, next_step)
                    note = f"{note}. {next_step}" if note else next_step
        except dc.Refused as e:
            raise EngineError("refused", f"{e} -- the arm holds where it is", recoverable=True) from e
        except BaseError as e:  # a wheelchair move stopped part way (or the MIB refused it): the base commanded still
            raise EngineError(
                "base_stopped",
                f"{e} -- the base is stopped and the arm holds where it is; check where the wheelchair is before any "
                "new goal",
                recoverable=True,
            ) from e
        finally:
            contact.close()  # the default contact profile back, also after a refusal, a failure or a cancel
            world.restore()  # the robot's own planner world back, also after a refusal or a cancel
            dc.set_output(None)
            dc.set_camera(None)
            shared_open.configure(CHECKPOINT=None)
        if not ok:
            raise EngineError(
                "stopped", f"the {action_id} stopped short -- the arm holds where it is", recoverable=True
            )
        # an open that stopped for a wheelchair move left the door part way, the push still to come: not opened yet (the
        # chair_moved goal that pushes it reports that)
        if execute and not (action_id == "open" and push_open.NEXT_STEP):
            ctx.update_object(self.instance_id, opened=action_id == "open")
        return {"executed": execute, "note": note, "runs_dir": str(dc.RUNS_DIR)}

    def _planner_world(self):
        """This action's PlannerWorld: the scenes it pushes list planner_base_layers, and on the level mount the chair
        stand-in (it has no chair layers in its planner; flatbot's layers, its scene camera included, are the
        planner's own)."""
        return PlannerWorld(
            self.arm,
            self.cfg["planner_world_dir"],
            self.cfg["planner_world_dir_in_planner"] or None,
            [x for x in self.cfg["planner_base_layers"] if x],
            self.cfg["planner_restore_world"],
            extra=[chair_stand_in(self.cfg["chair_keep_out_behind_m"])] if self.cfg["mount_tilt_deg"] == 0 else [],
        )

    def _go_to_start(self, ctx, execute, speed, note):
        """Action go_to_start: the arm to start_joints_deg by cuRobo's joint-space plan from where it is, against the
        robot's world (no fridge: it isn't detected yet). Planned here first, so a dry run says whether it would go
        and a refusal names the obstacle before anything moves; executing, the driver plans it again from the measured
        joints and runs it (go_to_joint_config). A refusal or a stop leaves the arm holding where it is."""
        action_id = "go_to_start"
        target = np.radians(np.asarray(self.cfg["start_joints_deg"], float))
        ctx.checkpoint()
        q_now = np.asarray(self.arm.joint_states().position, float)
        gap = _joint_gap_deg(target, q_now)
        if gap <= constants.START_REACHED_DEG:
            done = f"already at the fridge start pose (every joint within {gap:.1f} deg): nothing moved"
            ctx.progress(action_id, 100.0, done)
            return {"executed": False, "note": f"{note}. {done}" if note else done}
        world = self._planner_world()
        try:
            if not self.mock:  # the mock planner has no world, and the node may not write planner_world_dir
                world.push([], "go_to_start: the robot's world, no fridge (not detected yet)")
            ctx.progress(action_id, 0.0, f"planning to the fridge start pose (furthest joint {gap:.0f} deg away)")
            plan = self.arm.plan_to_joints(list(map(float, target)), list(map(float, q_now)))
            if not plan.success:
                msg = " ".join(str(plan.message).split())
                hint = (
                    " The arm's start is inside an obstacle of the planner's world (the boxes it names): teleop it "
                    "clear first."
                    if "START_STATE" in msg
                    else ""
                )
                raise EngineError(
                    "refused",
                    f"cuRobo found no collision-free path to the fridge start pose: {msg}.{hint} -- the arm holds "
                    "where it is",
                    recoverable=True,
                )
            planned_s = float(plan.t[-1]) if len(plan.t) else 0.0
            if not execute:
                done = f"dry run: the fridge start pose plans ({planned_s:.1f} s at full speed); nothing moved"
                ctx.progress(action_id, 100.0, f"{note}. {done}" if note else done)
                return {"executed": False, "note": f"{note}. {done}" if note else done}
            ctx.progress(action_id, 10.0, "moving to the fridge start pose")
            scale = max(0.01, rammp_arm.GO_TO_SPEED_SCALE * speed)  # `speed` scales it, as in every fridge run
            if not self.arm.go_to_joint_config(target, label="go_to_start", speed_scale=scale):
                raise EngineError(
                    "stopped",
                    f"the move to the fridge start pose stopped short ({self.arm.last_error}) -- the arm holds where "
                    "it is",
                    recoverable=True,
                )
        except dc.Refused as e:  # the planner refused the world
            raise EngineError("refused", f"{e} -- the arm holds where it is", recoverable=True) from e
        finally:
            world.restore()  # the robot's own planner world back (only if this action pushed one)
        ctx.progress(action_id, 100.0, "at the fridge start pose")
        return {"executed": True, "note": note}


def main():
    run(Capability)


if __name__ == "__main__":
    main()
