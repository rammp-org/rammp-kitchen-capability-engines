"""The microwave capability: open and close the microwave door with the arm.

Action `open` (open_door.run): detect the handle from the wrist camera, grasp it, swing the door
open, let go and push it further open (the user's 10-07 push-open demo, replayed relative to the
door). Action `close` (close_door.run): reach over the open door's top to its outer side, the
gripper closed and pointing down, and push the door shut on straight lines streamed under joint
impedance, against the door the open saved. Each is planned and checked before it moves; a failed
check stops the run with the arm holding where it is (EngineError "refused").

SAFETY: the arm moves only if the node runs with `allow_execute:=true` AND the goal sets
`execute`. Otherwise the goal is a dry run (detect, plan and gate every leg; nothing moves) and the
result says so. Someone stands at the e-stop whenever allow_execute is on.

    ros2 launch microwave microwave.launch.py use_orchestrator:=false
    make action CAP=microwave ACTION=open PARAMS='{"execute": false}'
    make action CAP=microwave ACTION=close PARAMS='{"execute": false}'
"""

import json
import math
import sys
import threading
import time

import numpy as np
import rammp_arm
import yaml
from capability_engine import Action, Cancelled, CapabilityEngine, EngineError, run
from capability_ui import RunUI, cancel_own_run
from door_common import common as dc
from door_common import open_door as shared_open
from door_common.contact import ContactThresholds
from door_common.contact import parameter as contact_parameter
from rammp_orchestrator_interfaces.msg import ActionAvailability
from rammp_orchestrator_interfaces.srv import GetWorldState

from . import close_door, close_line_up, handle_model, open_door, recording, scene_door, ui_text, ui_view
from .kinematics import Chain
from .perception import WristCamera
from .tee_logger import TeeLogger

COMMON = {
    "execute": {"type": "boolean", "default": False},
    "speed": {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": 1.0},
}


def _schema(default):
    """JSON Schema type of a close setting from its default (None: a number or unset)."""
    if isinstance(default, bool):
        return {"type": "boolean", "default": default}
    if default is None:
        return {"type": ["number", "null"], "default": None}
    return {"type": "number", "default": default}


# ROS parameter -> default. Topics and paths are per robot (the fragment's params:).
PARAMS = {
    "allow_execute": False,
    "data_dir": "/microwave_data",
    # each run's debug files in data_dir: the run log (runs/<time>_<what>/: run.json, arm.npz, camera frames,
    # console.log, a dry run's plan.json), every detection frame (detections/) and placements.jsonl. Off by default:
    # the demo writes only door.json, which the close reads back
    "debug_files": False,
    # mock (mock:=true) only: force the plan/gate stage's result (the reconfiguration check and whatever the
    # capability chains after it, e.g. push-open plannability -- door_common.open_door.MOCK_AFTER_SWING) instead of
    # asking cuRobo for real against a test URDF that wasn't built to agree with it. Both outcomes land on the same
    # UI panel either way, so this is enough to exercise the UI both ways without needing the real geometry to
    # satisfy every check. "" (default): not forced, runs for real same as without this. "pass" / "fail": forced.
    "mock_plan": "",
    # the mock only: every failure this node can really report (MOCK_FAILURE_CYCLE), each raised for this many
    # consecutive mock attempts before the next one takes its turn -- so a live UI run's every wait/fail/retry
    # panel gets rehearsed, one press at a time, in the order a real run would meet them (box_opening's own
    # mock_fail_repeat, same convention). Then (every one having had its turn) the mock succeeds unconditionally,
    # without asking the real planner (which may never pass given whatever mock_urdf was given). 0: the cycle is
    # off -- the mock runs the real planner (swapped detection only), same as it did before this parameter
    # existed, and can still fail or succeed for real. Counted per action_id ("open" / "close"), kept across
    # separate goals (_mock_outcome)
    "mock_fail_repeat": 1,
    "color_topic": "/wrist_camera/color/image_raw",
    "camera_info_topic": "/wrist_camera/color/camera_info",
    # every wrist camera's depth, aligned to colour on the D405 and the OAK; the D435i needs aligned_depth_to_color
    "depth_topic": "/wrist_camera/depth/image_rect_raw",
    "camera_frame": "",
    # the scene camera (depth aligned to colour): without boxer, its view of the door places the view pose
    "scene_color_topic": "/scene_camera/color/image_raw",
    "scene_camera_info_topic": "/scene_camera/color/camera_info",
    "scene_depth_topic": "/scene_camera/depth/image_rect_raw",
    # the scene segmenter's 2D boxes on the scene camera (RF-DETR): its box_class box is where the door is looked for
    "scene_detections_topic": "/perception/object_detections",
    # boxer's 3D boxes (scene camera), e.g. /perception/object_detections_3d: the open goes to a view pose in front
    # of the microwave's box and the handle detector crops the wrist camera's points to it. "" (default, 10-30: boxer's
    # box wasn't accurate enough on snorlax) = the scene camera places the view pose.
    "box_topic": "",
    "box_class": "microwave",
    # where the handle comes from. "model": the learned detector's mask of it (handle_model: a TensorRT engine from
    # handle_engine_dir, else torch), with the door fitted to the points on its mask of the microwave; a look it
    # finds no handle on is SAM 3's. "sam3": SAM 3's mask of it on the wrist image (sam3_service) -- of its handle
    # instances the one on its mask of the microwave -- with the door fitted to the points on the microwave's mask;
    # a look SAM 3 gives no mask for takes the handle from depth. "depth": the vertical bar standing out of the door
    # plane, alone (12-08 on gen_1_5: it took the cabinet's side panel beside the microwave for the handle)
    "handle_source": "model",
    "sam3_service": "/perception/sam3/detect",
    # handle_source "model": its weights ("": those installed with the package), and where its TensorRT engine is
    # kept (the node builds it the first time it starts on a robot, torch meanwhile; "": torch)
    "handle_model_path": "",
    "handle_engine_dir": handle_model.ENGINE_DIR,
    # the robot's arm presets, the arm driver's own file (ROS params format): its presets.home is where the open's
    # way back from the door ends, in the same blended motion (open_door.HOME_JOINTS). Not there, or with no
    # presets.home of seven angles: the way back ends off the door and the driver's go_to_preset goes home from it
    "arm_presets": "/config/robot/arm_presets.yaml",
    # the view pose in front of the box (open_door.VIEW_*): camera distances out from its front face, offsets along it
    # away from the user (+y) and heights above its middle (m), every combination tried, sides first. Per setup.
    "view_dists": list(open_door.VIEW_DISTS),
    "view_heights": list(open_door.VIEW_HEIGHTS),
    "view_sides": list(open_door.VIEW_SIDES),
    # how far out (m, arm base to the tool point, 12 cm past the flange) any goal and the swing may reach. The Gen3
    # is rated to 902 mm; past ~0.90 the arm nears full stretch (a singularity) -- raise it a little at a time
    "max_reach_m": dc.MAX_REACH_M,
    # ... and the grasp itself (m, arm base to the grasp point): the farthest point of the open, since the handle
    # swings toward the arm as the door opens. Raise it with max_reach_m (the swing's first waypoint is the grasp)
    "grasp_max_reach_m": shared_open.MAX_REACH,
    # record_bag: each run (open and close) records a rosbag into its run folder (bag.RunBag): the wrist and scene
    # cameras' colour, depth and intrinsics bag_frame_hz times a second, TF, the arm's state at 10 Hz and the logs
    # (/rosout: this node's from INFO, the others' from WARN). A 640x400 frame (colour + depth) is ~1.3 MB, so at
    # 0.5 Hz the two cameras are ~75 MB a minute; past bag_max_mb no more frames (TF, arm state and logs still). Off
    # by default: the demo writes no recordings
    # the open's plan search (door_common.open_door.plan_open: grasp tilts x arm configurations x swings, PyBullet IK)
    # in this many forked processes; 1: in the node's own, as before. The plan picked is the same either way.
    # 12-03/04 and 12-07/08 on gen_1_5 with 8: the open's whole planning 14-23 s, ~55 s in one process
    "plan_workers": 8,
    # PoC (12-09): an open from the UI waits at the view pose while the person lines the chair up with the microwave,
    # guided on the UI's camera overlay by the wrist camera with the open's own handle detector (line_up.py), until
    # they press Open the door (or Open anyway). Needs ramms_ui_tools in the image (the Dockerfile installs it). On by
    # default (12-10, the user): the demo always guides the chair
    "ui_line_up": True,
    "ui_line_up_style": "ghost_top",  # line_up.STYLES: ghost_top (both), ghost, top, gauges, arrow
    # how (12-10, try both floor boxes): floor_box_scene -- before the arm moves, the scene camera with a box on the
    # floor to drive into, placed once from odom3d's microwave box (floor_box.py); floor_box_wrist -- the same box,
    # placed once from the wrist camera's looks at the view pose; wrist_guide -- the wrist camera's ghost (line_up.py).
    # The floor boxes move with the chair's odometry alone
    "ui_line_up_mode": "floor_box_wrist",
    # the close's floor box (floor_box.close_target), before the arm moves: the chair driven to where the close plans
    # with this hand, empty or holding the container (config/close_placement.json, close_line_up.py), placed from the
    # microwave as the orchestrator's world state has it (scene_door.py), on the scene camera
    "ui_close_line_up": True,
    # where the close finds the microwave: the orchestrator's world state (its get_world_state), the tapped
    # microwave's last_pose -- odom3d's box, in the scene camera's optical frame (scene_door.py)
    "world_state_service": "/rammp_orchestrator/get_world_state",
    "scene_camera_frame": "scene_camera_color_optical_frame",
    # lined up: the chair within these of the placement the open was tuned at (config/start_placement.json).
    # Provisional, from 12-09's chair runs: opens worked from 2.5 and 3.2 cm further out and 8 cm further right of it;
    # one 3.5 cm closer was refused (hinge fit 23 cm). The envelope itself is not measured
    "line_up_along_m": 0.03,
    "line_up_across_m": 0.08,
    "line_up_yaw_deg": 6.0,
    "line_up_timeout_s": 300.0,
    # an open from the UI shows its steps on the Stop panel, and its looks and cuRobo's plans on the UI's camera
    # overlay until the hand takes the handle (ui_view.py, door_common.ui_view); a close, every candidate its search
    # checks on the scene camera until the arm moves (close_view.py). Off: the panel says only that the arm is moving
    # until then. On by default (12-10, the user)
    "ui_planning_view": True,
    "record_bag": False,
    "bag_frame_hz": 0.5,
    "bag_max_mb": 300.0,
    # ... and the wrist camera's rectified stereo pair, for a learned stereo matcher later (+~15 MB a minute at 0.5):
    # off ("") by default. The camera_infos say which is left (the OAK names its left mono infra2), e.g.
    # /wrist_camera/infra1/image_rect_raw, /wrist_camera/infra1/camera_info and the same for infra2
    "wrist_infra1_topic": "",
    "wrist_infra1_info_topic": "",
    "wrist_infra2_topic": "",
    "wrist_infra2_info_topic": "",
    # the arm driver's contact thresholds (N.m, joints 1..7) while the door loads the arm (door_common.contact): the
    # driver's default, [16, 16, 12, 12, 4, 4, 4], with the wrist's J5 and J6 at its ceiling of 7; the default comes
    # back when the contact ends. The open, from the gripper closing on the handle until it lets go: 11-19, six
    # opens, J6 5.8 at most as the gripper closed (3.4 from then until it let go) and J5 3.3; J1..J4 at most 3.6,
    # 8.6, 6.7, 5.2
    "open_contact_thresholds": [16.0, 16.0, 12.0, 12.0, 7.0, 7.0, 4.0],
    # ... and the close's streamed push, J6 at 8: over the driver's default ceiling, so the arm driver must run with
    # contact_thresholds_ceiling at 8 or more on J6 (the deployment's manifest), or it refuses all seven values and
    # the close runs on the default. 12-08, one close: the driver stopped the seat with J6 at 7, J6 at 7.7 and J4 at
    # 8.6 at the stop, the others under half their thresholds. J6's motor was then at 8.5 of the stream's 9 N.m
    # torque limit (close_door.GAINS), so the seat can load J6 to about 7.8 at most
    "close_contact_thresholds": [16.0, 16.0, 12.0, 12.0, 7.0, 8.0, 4.0],
}


def _checker(ctx):
    """ctx.checkpoint for a wait loop (blocks while paused, raises Cancelled once cancelled), or nothing without an
    action's ctx."""
    return getattr(ctx, "checkpoint", None) or (lambda: None)


def home_joints(path):
    """The driver's `home` preset (rad) from the robot's arm presets file `path` (ROS params format, presets.home), or
    None where the file isn't there or doesn't give seven angles."""
    try:
        with open(path) as f:
            q = [float(v) for v in yaml.safe_load(f)["/**"]["ros__parameters"]["presets.home"]]
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError):
        return None
    return q if len(q) == 7 and all(math.isfinite(v) for v in q) else None


# The UI actions (one press each, no settings): what they run.
UI_ACTIONS = {
    # the push-open on explicitly: off by default on this branch (d7b1b43), and without it the open ends holding the
    # handle, so the close couldn't follow
    "open_door": ("open", "Open", {"execute": True, "push_open": True}),
    "close_door": ("close", "Close", {"execute": True}),
}
UI_TITLE = {"open": "Open microwave", "close": "Close microwave"}
UI_DONE = {"open": "Microwave door opened.", "close": "Microwave door closed."}
UI_NOT_HOME = " The arm didn't return home: it is holding where it stopped."
# a close that found no plan from where the chair stands (close_line_up.plan_refused): its floor box comes again
UI_CLOSE_BOX_NEXT = " Next, the box on the floor shows where to park the chair so the arm can close the door."
ODOM_WAIT_S = 2.0  # the close's floor box: base_link <- arm_mount and odometry's pose, each waited on at most this long
DEPTH_FRAMES, DEPTH_WAIT_S = 3, 2.0  # the scene camera's depth for the close's door: frames, waited on at most
WORLD_WAIT_S = 2.0  # the orchestrator's get_world_state: ready, and each answer, waited on at most this long

# mock_fail_repeat cycles through these, per action_id, in the order a real run would meet them: (holding, message).
# "open"'s own failures are all real `raise Refused(message)`s, so execute() raises dc.Refused(message) for them too
# -- caught the SAME way a real door_common/open_door refusal is (-> EngineError("refused", ...)). "close"'s own
# failures are all a real `say(message); return False`, so execute() calls self._say(message) and ends the action
# False instead (-> EngineError("stopped", ...)), close's own way of failing before any motion. `holding`: True
# only where the real failure happens with the gripper already closed on the handle (after the grasp, before
# push-open lets go) -- on_hold(True) runs first, so the panel says so exactly as it would for the real failure.
# Every message is copied verbatim (or near enough) from an actual door_common/open_door `raise Refused(...)` /
# `say(...)`, so ui_text.py's rules key off the SAME text a real run's failure would produce.
MOCK_FAILURE_CYCLE = {
    "open": (
        (False, "No microwave box from boxer (boxer) in 5.0 s -- is it running?"),
        (False, "No scene camera frames on /scene_camera/color/image_raw in 5.0 s -- is it up?"),
        (False, "No door in the scene camera after 3 tries -- stopping before any motion."),
        (False, "No arm base <- camera transform -- can't place the camera for the view pose."),
        (
            False,
            "No view pose (12 tried: (0.6,) m out x (0.0,) m aside x (0.3,) m up) passes the checks "
            "-- move the microwave or the robot.",
        ),
        (False, "The fixed view pose (VIEW_JOINTS_DEG) puts the arm in the keep-out: the chair"),
        (False, "cuRobo can't plan to the fixed view pose (VIEW_JOINTS_DEG): no collision-free path"),
        (False, "Did not reach the view pose -- stopping before detection."),
        (False, "No RGB-D frames"),
        (False, "NO DETECTION (color) after 6 retries"),
        (False, "No two of 3 detections agreed within 3 cm -- refusing."),
        (False, "the two hinge detections differ by more than 5 cm -- refusing."),
        (False, "handle x=0.950 outside plausible (0.3, 0.8) -- refusing."),
        (False, "Face yaw 85.0 deg > 70.0 deg -- implausible plane fit? Refusing."),
        (False, "GATE FAILED at grasp: range 1.100 (max 0.9), z 0.300 (ok)"),
        (False, "hinge radius 60.0 cm is implausible (door ~35 cm) -- refusing."),
        (
            False,
            "no tilt and arm configuration gives a grasp + swing that passes the sim checks "
            "-- refusing before any motion.",
        ),
        (False, "Did not reach the line-up point -- ABORT before touching the handle, gripper untouched."),
        (False, "cuRobo's line-up + straight-in stopped (ik unreachable) -- ABORT, gripper untouched."),
        (False, "Tracking 4.0 cm at the grasp -- ABORT, gripper untouched."),
        (False, "Gripper is OPEN -- nothing grasped. Refusing to swing."),
        (
            True,
            "swing re-check from the real grasp failed (the trajectory: keep-out) "
            "-- stopping, still holding the handle.",
        ),
        (True, "no safe push-open from where the swing ended -- still holding the handle."),
        (False, "push-open: 'up and back' stopped (ik unreachable) -- the arm holds where it is."),
    ),
    "close": (
        (False, "close: no microwave with a pose in the orchestrator's world state -- refusing; the arm did not move."),
        (False, "no plan passes every gate -- refusing, arm untouched."),
        (False, "the hand would tilt -- refusing, arm untouched."),
    ),
}


class _PanelCtx:
    """A UI run's ctx for execute(): everything passes through to the run's own ctx; a ctx.progress() message the UI
    has words for (ui_text.moving: the open's grasp and release) also updates the Stop panel's text, unless the run
    has been stopped or cancelled. The update runs inside the open (on_hold, between the grasp and the swing), so it
    never raises: a panel that fails to update is logged, and the open goes on."""

    def __init__(self, ctx, ui, label, logger):
        self._ctx, self._ui, self._label, self._log = ctx, ui, label, logger

    def progress(self, phase, pct, message="", pausable=True):
        self._ctx.progress(phase, pct, message, pausable)
        text = ui_text.moving(self._label, message)
        if text and not (self._ui.user_stopped or self._ctx.cancelled()):
            try:
                self._ui.moving(text)
            except Exception as error:  # the panel's text must never stop the arm with the hand on the handle
                self._log.warning(f"UI: panel update failed: {error!r}")

    def __getattr__(self, name):
        return getattr(self._ctx, name)


class Capability(CapabilityEngine):
    display_name = "Microwave"
    perception_classes = ["microwave"]
    required_resources = ["arm", "gripper"]
    actions = [
        Action(
            "open",
            "Open the door",
            params_schema={
                "type": "object",
                "properties": {
                    **COMMON,
                    "swing_deg": {"type": "integer", "minimum": 45, "maximum": 75},
                    # off until the scene camera is in the checks: 11-10 the push-open's 'up and back' hit it
                    "push_open": {"type": "boolean", "default": False},
                    # stop at the view pose (the open always goes there first, to detect the handle from it)
                    "view_only": {"type": "boolean", "default": False},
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
                    # first to the open's view pose, so the close always plans from the same place (11-12); off
                    # by default (12-08, the user: skip it): the close plans from where the open left the arm, home
                    "from_view_pose": {"type": "boolean", "default": False},
                    **{k: _schema(v) for k, v in close_door.CLOSE_DEFAULTS.items()},
                    # holding a container: only true gives the holding close; unset or false, an empty hand
                    "holding": {"type": ["boolean", "null"], "default": None},
                },
            },
        ),
        # the UI's buttons: one press runs the whole open / close (UI_ACTIONS), panels on the UI bridge
        *(Action(ui_id, label) for ui_id, (_, label, _) in UI_ACTIONS.items()),
    ]

    def get_logger(self):
        return TeeLogger(super().get_logger())

    def __init__(self):
        super().__init__("microwave")
        self.cfg = {name: self.declare_parameter(name, default).value for name, default in PARAMS.items()}
        # an empty string can arrive as "null" (sheppy's params file, 10-29: camera_frame) -- it means empty
        self.cfg = {
            k: "" if isinstance(v, str) and v.strip().lower() in ("null", "none") else v for k, v in self.cfg.items()
        }
        for name in ("open_contact_thresholds", "close_contact_thresholds"):
            self.cfg[name] = contact_parameter(name, self.cfg[name])
        self._contact = ContactThresholds(self, self.arm)
        open_door.configure(self.cfg["data_dir"])
        # the close's microwave: the orchestrator's world state, asked fresh (scene_door)
        self._world_client = self.create_client(
            GetWorldState, self.cfg["world_state_service"], callback_group=self._group
        )
        dc.set_debug_files(self.cfg["debug_files"])
        dc.enable_chair_collision()  # the moves PyBullet plans stay out of the chair and user, as cuRobo's do
        open_door.VIEW_DISTS = tuple(float(v) for v in self.cfg["view_dists"])
        open_door.VIEW_HEIGHTS = tuple(float(v) for v in self.cfg["view_heights"])
        open_door.VIEW_SIDES = tuple(float(v) for v in self.cfg["view_sides"])
        dc.MAX_REACH_M = float(self.cfg["max_reach_m"])  # check_curobo_goal reads it at call time
        shared_open.configure(SWING_MAX_REACH=dc.MAX_REACH_M, MAX_REACH=float(self.cfg["grasp_max_reach_m"]))
        shared_open.PLAN_WORKERS = int(self.cfg["plan_workers"])
        open_door.HOME_JOINTS = home_joints(self.cfg["arm_presets"])
        self.get_logger().info(
            f"the open's way back ends at home, {self.cfg['arm_presets']}'s presets.home"
            if open_door.HOME_JOINTS is not None
            else f"no presets.home in {self.cfg['arm_presets']}: the open goes home from off the door (go_to_preset)"
        )
        if self.cfg["handle_source"] not in ("depth", "sam3", "model"):
            raise ValueError(f"handle_source must be 'depth', 'sam3' or 'model', not {self.cfg['handle_source']!r}")
        handle_model.WEIGHTS_PATH = self.cfg["handle_model_path"]
        handle_model.ENGINE_AT = self.cfg["handle_engine_dir"]
        if self.cfg["handle_source"] == "model" and not self.mock:
            threading.Thread(target=self._warm_handle_model, daemon=True).start()
        shared_open.configure(HANDLE_SOURCE=self.cfg["handle_source"], SAM3_ELSE_DEPTH=True)
        # SAM 3's client lives as long as the node (a client gets no messages; only subscriptions are per action)
        self.sam3 = None
        if self.cfg["handle_source"] in ("sam3", "model") and not self.mock:
            from rammp_perception_interfaces.srv import Detect
            from rclpy.callback_groups import ReentrantCallbackGroup

            self.sam3 = self.create_client(Detect, self.cfg["sam3_service"], callback_group=ReentrantCallbackGroup())
        mock_plan = {"": None, "pass": True, "fail": False}.get(self.cfg["mock_plan"])
        if self.cfg["mock_plan"] and mock_plan is None:
            raise ValueError(f"mock_plan: '{self.cfg['mock_plan']}' -- must be '', 'pass' or 'fail'")
        shared_open.MOCK_AFTER_SWING = mock_plan
        if mock_plan is not None:
            self.get_logger().info(f"mock_plan={self.cfg['mock_plan']}: the plan/gate stage is forced, not real")
        self._fk = None  # the arm's forward kinematics, from its model (read in the first close)
        self._view = None  # this open's planning view (ui_view), while one runs: it hears every line said
        self._mock_attempts = {}  # mock_fail_repeat's count, per action_id, across separate goals (_mock_outcome)
        if self.cfg["record_bag"] and not self.mock:
            self._set_up_bag()
        self.get_logger().info(
            f"allow_execute={self.cfg['allow_execute']}: "
            + ("the arm WILL move on execute goals" if self.cfg["allow_execute"] else "every goal is a dry run")
        )

    def _warm_handle_model(self):
        """Load the handle model at start, not on the first open's first look (it waits for this one, LOCK)."""
        log = self.get_logger()
        try:
            handle_model.start(log.info)
        except Exception as e:  # noqa: BLE001 -- the open says so too, and takes the handle from SAM 3
            log.warning(f"handle model: not loaded ({e}): the open takes the handle from SAM 3")

    def _set_up_bag(self):
        from .bag import RunBag  # here, not at import: rosbag2, which the planning tests don't have

        cams = [(self.cfg["color_topic"], self.cfg["camera_info_topic"], self.cfg["depth_topic"])]
        scene = (self.cfg["scene_color_topic"], self.cfg["scene_camera_info_topic"], self.cfg["scene_depth_topic"])
        if all(scene):
            cams.append(scene)
        from rammp_perception_interfaces.msg import ObjectDetections

        # the scene segmenter's 2D boxes (where the view pose comes from without boxer) and boxer's 3D ones, if set
        extra = [
            (topic, "rammp_perception_interfaces/msg/ObjectDetections", ObjectDetections)
            for topic in (self.cfg["scene_detections_topic"], self.cfg["box_topic"])
            if topic
        ]
        stereo = tuple(
            self.cfg[f"wrist_{k}"] for k in ("infra1_topic", "infra1_info_topic", "infra2_topic", "infra2_info_topic")
        )
        stereo = [stereo] if all(stereo) else []
        from .bag import state_topics

        state = state_topics()
        recording.BAG = lambda run_dir: RunBag(
            self, run_dir, cams, self.cfg["bag_frame_hz"], extra, stereo, self.cfg["bag_max_mb"], state
        )

    def _ui_run(self, ui_id, ctx):
        """One UI press runs the whole open or close (UI_ACTIONS) with no intermediate prompts, under a panel with Stop
        (capability_ui.RunUI: Stop cancels this run as the orchestrator's cancel does; the motion stops and a "Stopped"
        notice says whether the hand may be on the handle). A recoverable failure before the hand is on the handle (a
        check refused, nothing past it moved) shows its reason and offers the same button again, with Stop, waiting
        for an explicit tap; one with the hand still on the handle, or any other, is shown with Done only and not
        retried. A success shows its notice and ends at once (no wait for Done). Every wait is bounded: Done at most
        NOTICE_TIMEOUT_S, a retry at most PROMPT_TIMEOUT_S (then the refusal is returned as it is). The Stop panel's
        text follows the open's grasp and release (_PanelCtx); an orchestrator cancel shows nothing more."""
        action_id, label, params = UI_ACTIONS[ui_id]
        title = UI_TITLE[action_id]
        ui = RunUI(ctx, title, cancel=lambda: cancel_own_run(self), logger=self.get_logger())
        if not self.mock and not self.cfg["allow_execute"]:
            message = f"{title} is disabled: launch with allow_execute:=true for an attended run."
            ui.refuse(ui_text.disabled(title))
            raise EngineError("execution_disabled", message, recoverable=True)
        while True:
            ctx.checkpoint()
            self._holding_handle = None  # unknown until execute() says (on_hold)
            self._said = []  # this run's logged lines (execute's say output): what a "stopped short" panel names
            arm_error_before = getattr(getattr(self, "arm", None), "last_error", "")
            line_up = action_id == "open" and self.cfg.get("ui_line_up") and not self.mock
            close_box = action_id == "close" and self.cfg.get("ui_close_line_up") and not self.mock
            mode = self.cfg.get("ui_line_up_mode")  # read only with ui_line_up on
            if line_up and mode != "floor_box_scene":
                open_door.LINE_UP = lambda mode=mode: self._line_up(ctx, ui, label, mode)
            # the line-up runs before the open's looks, the planning view's feed from the first look: one at a time
            view = None
            if self.cfg.get("ui_planning_view"):  # the open's on the wrist camera, the close's on the scene camera
                view = self._planning_view(ui) if action_id == "open" else self._close_planning_view(ui, params)
            try:
                try:
                    if line_up and mode == "floor_box_scene":
                        self._floor_box(ctx, ui)
                    elif close_box:
                        self._floor_box(ctx, ui, close=True, params=params)
                    result = ui.motion(
                        f"{label}: the arm is moving.",
                        lambda: self.execute(action_id, dict(params), _PanelCtx(ctx, ui, label, self.get_logger())),
                        stopped_note=lambda: self._ui_stopped_note(action_id),
                    )
                finally:
                    if line_up:
                        open_door.LINE_UP = None
                    if view is not None:  # a failure keeps its last picture up beside its notice; a Stop does not
                        self._view = None
                        shared_open.configure(LOOK_HOOK=None)
                        error = sys.exc_info()[1]
                        stopped = isinstance(error, Cancelled) or ui.user_stopped or ctx.cancelled()
                        view.end(failed=error is not None and not stopped)
            except EngineError as error:
                # stopped on the UI: the "Stopped" notice has said so; an orchestrator cancel has taken the UI back
                if ui.user_stopped or ctx.cancelled():
                    raise
                holding = "holding the handle" in str(error) or error.error_code == "holding_handle"
                self.get_logger().error(f"{ui_id}: {error}")
                # the panel's words (ui_text): the arm's error only if this run set it (it outlives a run)
                arm_error = getattr(getattr(self, "arm", None), "last_error", "")
                arm_error = arm_error if arm_error and arm_error != arm_error_before else ""
                said = list(getattr(self, "_said", None) or [])
                if holding or not error.recoverable:
                    ui.error(ui_text.failure(action_id, str(error), holding, said, arm_error))
                    raise
                box_next = bool(close_box and close_line_up.plan_refused(error))
                # no UI session (standalone), no answer in time: the recoverable failure as it is
                message = ui_text.retry(action_id, str(error), said, arm_error) + UI_CLOSE_BOX_NEXT * box_next
                if not ui.retry(message, label, title=f"Unable to {title.lower()}"):
                    raise
                if view is not None:
                    ui.hide_overlay()  # the failed try's last picture: not this try's
                continue
            except Cancelled:
                raise  # Stop showed its own notice; an orchestrator cancel has taken the UI back
            except Exception as error:  # an arm error (e-stop, control taken) or a bug: shown, then raised as it is
                self.get_logger().error(f"{ui_id}: {error!r}")
                if not (ui.user_stopped or ctx.cancelled()):
                    ui.error(ui_text.unexpected(action_id, error, bool(getattr(self, "_holding_handle", False))))
                raise
            not_home = UI_NOT_HOME if result.get("returned_home") is False else ""
            message = UI_DONE[action_id] + not_home
            if result.get("mock"):
                message = f"Mock: {message} No arm motion."
            # the task ends on its own (12-09, the user): the final notice is shown, not waited on for Done
            ui.notice(message, timeout_s=0.0)
            return result

    def _say(self, text):
        """The run's say() output: logged, and kept for the UI's failure panel (what a run that ended False said)."""
        said = getattr(self, "_said", None)
        if said is not None:
            said.append(str(text))
            del said[:-200]
        self.get_logger().info(text)
        view = getattr(self, "_view", None)
        if view is not None:
            view.say(text)

    def _planning_view(self, ui):
        """The open's view on the UI (ui_view) while it looks and plans, begun on this thread and hooked to the looks
        and self.arm's plans. The caller ends it."""
        view = ui_view.view(ui, log=self.get_logger().warning)
        fk = None
        try:
            if self._fk is None:  # the arm's own model, as the planner plans on it (/arm/robot_description)
                self._fk = Chain(self.arm.robot_description())
            fk = lambda qs: self._fk.poses(qs)[0]  # noqa: E731
        except Exception as error:  # noqa: BLE001 -- the view draws each plan's goal instead
            self.get_logger().warning(f"UI planning view: no arm model, plans drawn by their goals: {error!r}")
        view.watch_arm(self.arm, fk)
        shared_open.configure(LOOK_HOOK=view.on_look)
        self._view = view
        view.begin(self, dc.camera)
        return view

    def _close_planning_view(self, ui, params):
        """The close's view on the UI (close_view) while it plans, begun on this thread: close_door.run shows it the
        door and every candidate its search checks. Its scene camera and TF are on a scope of its own,
        made at its first frame and closed once the arm starts to move (close_view.CloseView). The caller ends it."""
        from types import SimpleNamespace

        from . import close_view

        holding, _ = close_door.holding_now(params.get("holding"), self.world_state_snapshot, self.arm.get_state())
        view = close_view.view(ui, holding, log=self.get_logger().warning)
        view.scope = scope = self._floor_box_scope()
        engine = SimpleNamespace(create_action_subscription=scope.create_subscription, get_logger=self.get_logger)
        made = {}

        def camera():
            if "cam" not in made:
                topics = (self.cfg["scene_color_topic"], self.cfg["scene_camera_info_topic"])
                made["cam"] = SimpleNamespace(
                    tf_buffer=scope.create_tf_buffer(), base_frame=rammp_arm.FRAME, topics=topics
                )
            return made["cam"]

        self._view = view
        view.begin(engine, camera)
        return view

    def _floor_box(self, ctx, ui, close=False, params=None):
        """Before the arm moves: the chair driven to the microwave on the scene camera, the box placed from odom3d's
        (the open's floor_box_scene) or, `close`, where this hand's close plans (close_line_up.goal: empty, or holding
        the container), placed from the microwave in the orchestrator's world state (scene_door) and where the chair
        stands now (without either the close goes on as it would have; it reads the microwave again before it plans).
        Nothing moves; a timeout is a refusal the UI offers again, Stop a cancel with its notice."""
        from . import close_line_up, floor_box, line_up  # here: ramms_ui_tools is only needed with ui_line_up on

        cfg, log = self.cfg, self.get_logger().info
        tolerance = line_up.Tolerance(cfg["line_up_along_m"], cfg["line_up_across_m"], cfg["line_up_yaw_deg"])
        scope = self._floor_box_scope()
        try:
            tf_buffer = scope.create_tf_buffer()
            target, words = None, {}
            if close:
                # a TF buffer made just now: waited on (gen_1_5's numbers on another chair would put the door
                # centimetres off)
                tf = line_up.tf_fns(tf_buffer)[0]
                T_base_arm = self._tf_within(tf, "base_link", "arm_mount", ODOM_WAIT_S, ctx)
                if T_base_arm is None:
                    log(
                        f"close floor box: no TF base_link <- arm_mount within {ODOM_WAIT_S:g} s -- the close goes on"
                        " without it"
                    )
                    return
                try:
                    door = self._door_now(ctx, tf, scope)
                except scene_door.NoMicrowave as error:
                    log(f"close floor box: {error} -- the close goes on without it")
                    return
                chair = self._tf_within(tf, "odom", "base_link", ODOM_WAIT_S, ctx)
                if chair is None:
                    log(f"close floor box: no odometry within {ODOM_WAIT_S:g} s -- the close goes on without it")
                    return
                # the box in odom: the door (arm_mount, now) and the chair now (close_line_up.goal's CHAIR_KEY)
                door[floor_box.CHAIR_KEY] = [
                    float(chair[0, 3]), float(chair[1, 3]), math.atan2(chair[1, 0], chair[0, 0])
                ]  # fmt: skip
                width = line_up.start_front().door_span()[1]
                target = None
                if door.get("closed_handle") is not None:
                    holding, why = close_door.holding_now(
                        (params or {}).get("holding"), self.world_state_snapshot, self.arm.get_state()
                    )
                    placement = close_line_up.close_placement()
                    tolerance = close_line_up.tolerance(placement, holding)
                    goal = close_line_up.goal(door, holding, T_base_arm, placement)
                    log(
                        f"close floor box: {close_line_up.mode(holding)} ({why});"
                        f" {close_line_up.offset_words(door, holding)}"
                    )
                    target = floor_box.close_target(door, T_base_arm, width, tolerance, goal)
                if target is None:
                    log("close floor box: no door front -- the close goes on without it")
                    return
                words = dict(button=floor_box.BUTTON_CLOSE, anyway=floor_box.BUTTON_CLOSE_ANYWAY, action="close")
            floor_box.run(
                self, ctx, ui, tf_buffer, cfg, tolerance, cfg["line_up_timeout_s"], log, target, scope=scope, **words
            )
        except TimeoutError as error:
            raise EngineError("floor_box_timeout", f"{error} -- nothing moved.", recoverable=True) from None
        except Cancelled:
            if ui.user_stopped:
                ui.notice("Stopped. The arm did not move.", title=f"{ui.title}: stopped", style="warning")
            raise
        finally:
            ui.hide_overlay()
            scope.close()  # the scene camera and TF off before the open or close plans

    def _world_now(self, ctx):
        """The orchestrator's world state now (its get_world_state), as a dict; None when it doesn't answer within
        WORLD_WAIT_S (standalone: the activate's snapshot). Stop is heard while it waits (ctx.checkpoint)."""
        if not self.orchestrated:
            return self.world_state_snapshot or None
        check = _checker(ctx)
        client, t0 = self._world_client, time.monotonic()
        while not client.service_is_ready():
            check()
            if time.monotonic() - t0 > WORLD_WAIT_S:
                return None
            time.sleep(0.05)
        future, t0 = client.call_async(GetWorldState.Request()), time.monotonic()
        while not future.done():
            try:
                check()
            except BaseException:
                future.cancel()
                raise
            if time.monotonic() - t0 > WORLD_WAIT_S:
                future.cancel()
                return None
            time.sleep(0.02)
        try:
            return json.loads(future.result().snapshot_json or "{}")
        except (ValueError, AttributeError):
            return None

    def _door_now(self, ctx, tf, scope):
        """The close's door where the microwave is now: the world state's (scene_door.collect, door_from_box), the
        scene camera's pose moved to arm_mount by `tf` (line_up.tf_fns'), then put on the microwave's side wall in
        the scene camera's depth (scene_door.refine; `scope` subscribes to it). Raises scene_door.NoMicrowave."""
        frame = self.cfg["scene_camera_frame"]
        to_arm = self._tf_within(tf, "arm_mount", frame, ODOM_WAIT_S, ctx)
        if to_arm is None:
            raise scene_door.NoMicrowave(f"no TF arm_mount <- {frame} within {ODOM_WAIT_S:g} s")
        c, R, words = scene_door.collect(
            lambda: self._world_now(ctx), to_arm, self.instance_id, checkpoint=_checker(ctx)
        )
        door = scene_door.door_from_box(c, R, source=f"the world state's microwave ({words})")
        points = self._scene_points(tf, scope, ctx)
        if points is None:
            how = f"no scene camera depth within {DEPTH_WAIT_S:g} s: the box's door"
        else:
            door, how = scene_door.refine(door, points)
        door["source"] += f"; {how}"
        return door

    def _wrist_front(self, ctx, door):
        """`door` set as deep as the wrist camera sees the microwave's front frame (scene_door.front_face), on a
        scope of its own closed again before the plan; `door` as it was when the camera gives nothing."""
        scope = self._floor_box_scope()
        try:
            tf = self._tf_fn(scope.create_tf_buffer())
            points = self._scene_points(
                tf, scope, ctx, topics=(self.cfg["camera_info_topic"], self.cfg["depth_topic"])
            )  # fmt: skip
        finally:
            scope.close()
        out, how = scene_door.front_face(door, points)
        out["source"] = f"{door.get('source', '')}; {how}"
        self._say(f"close: {how}")
        return out

    def _scene_points(self, tf, scope, ctx=None, topics=None):
        """Up to DEPTH_FRAMES of the scene camera's depth (`topics`: (camera_info, depth) of another camera, the
        wrist's) as points in arm_mount (scene_door.cloud), taken within DEPTH_WAIT_S on `scope`; None when none came
        (or no camera_info, or no TF to their frame)."""
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image

        lock, got = threading.Lock(), {"K": None, "frames": []}

        def on_info(msg):
            with lock:
                got["K"] = np.array(msg.k, float).reshape(3, 3)

        def on_depth(msg):
            if msg.encoding not in ("16UC1", "mono16", "32FC1"):
                return
            dtype = np.float32 if msg.encoding == "32FC1" else np.uint16
            image = np.frombuffer(bytes(msg.data), dtype).reshape(msg.height, msg.width)
            with lock:
                if len(got["frames"]) < DEPTH_FRAMES:
                    got["frames"].append((msg.header.frame_id, image.copy()))

        info_topic, depth_topic = topics or (self.cfg["scene_camera_info_topic"], self.cfg["scene_depth_topic"])
        scope.create_subscription(CameraInfo, info_topic, on_info, qos_profile_sensor_data)
        scope.create_subscription(Image, depth_topic, on_depth, qos_profile_sensor_data)
        t0, check = time.monotonic(), _checker(ctx)
        while time.monotonic() - t0 < DEPTH_WAIT_S:
            check()
            with lock:
                if got["K"] is not None and len(got["frames"]) >= DEPTH_FRAMES:
                    break
            time.sleep(0.05)
        with lock:
            K, frames = got["K"], list(got["frames"])
        if K is None or not frames:
            return None
        clouds = []
        for frame, image in frames:
            T = tf("arm_mount", frame)
            if T is not None:
                clouds.append(scene_door.cloud(image, K, T))
        return np.vstack(clouds) if clouds else None

    def _close_door_now(self, ctx):
        """Right before the close plans: its door from the world state (_door_now), TF on a scope of its own closed
        again before the plan; the mock's (scene_door.mock_door) when the mock has none. Raises EngineError."""
        scope = self._floor_box_scope()
        try:
            door = self._door_now(ctx, self._tf_fn(scope.create_tf_buffer()), scope)
        except scene_door.NoMicrowave as error:
            if not self.mock:
                raise EngineError(
                    "no_microwave", f"close: {error} -- refusing; the arm did not move.", recoverable=True
                ) from None
            door = scene_door.mock_door()
            self._say(f"close: {error}; the mock's microwave instead")
        finally:
            scope.close()
        self._say(f"close: the door from {door['source']}: {scene_door.summary(door)}")
        return door

    @staticmethod
    def _tf_fn(buffer):
        """tf(target, source) -> the newest 4x4 or None, on a tf2 buffer (line_up.tf_fns' without ramms_ui_tools)."""
        from rclpy.time import Time
        from scipy.spatial.transform import Rotation

        def tf(target, source):
            try:
                t = buffer.lookup_transform(target, source, Time()).transform
            except Exception:  # noqa: BLE001 -- tf2's exceptions: none yet
                return None
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]).as_matrix()
            T[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
            return T

        return tf

    @staticmethod
    def _tf_within(tf, target, source, wait_s, ctx=None):
        """tf(target, source) (line_up.tf_fns'), waited on for up to `wait_s`: a TF buffer made moments ago has
        nothing in it yet. None when there is still none. Stop is heard while it waits (ctx.checkpoint)."""
        T, t0, check = tf(target, source), time.monotonic(), _checker(ctx)
        while T is None and time.monotonic() - t0 < wait_s:
            check()
            time.sleep(0.05)
            T = tf(target, source)
        return T

    def _floor_box_scope(self):
        """An ActionScope of the floor box's own: the engine's class and callback group, so its subscriptions are
        made and destroyed as safely as the action's, but closed as soon as the floor box ends (the caller's finally)
        instead of with the action. The close's plan search runs about twice as long with camera callbacks sharing
        the interpreter (execute's comment), so nothing of the floor box's may still be subscribed when it plans."""
        from capability_engine.action_scope import ActionScope

        return ActionScope(self, self._group, default_callbacks=self._action_subscription_default_callbacks)

    def _line_up(self, ctx, ui, label, mode):
        """At the view pose, before the open's looks (open_door.LINE_UP): until Open is pressed, the floor box placed
        from the wrist camera's looks (floor_box_wrist) or the wrist guide (wrist_guide, line_up.run). The chair drove
        meanwhile, so the door the scene camera saw before the arm came here (it blocks that camera now) is carried by
        the chair's odometry; then the open goes on as it would have."""
        from . import floor_box, line_up  # here: ramms_ui_tools is only needed with ui_line_up on

        cfg, log = self.cfg, self.get_logger().info
        tolerance = line_up.Tolerance(cfg["line_up_along_m"], cfg["line_up_across_m"], cfg["line_up_yaw_deg"])
        cam = dc.camera()
        tf, odom = line_up.tf_fns(cam.tf_buffer)
        before = tf("odom", cam.base_frame)
        try:
            if mode == "wrist_guide":
                line_up.run(
                    self,
                    ctx,
                    ui,
                    cam,
                    shared_open.MAKE_DETECTOR(),
                    line_up.start_front(),
                    cfg["ui_line_up_style"],
                    tolerance,
                    cfg["line_up_timeout_s"],
                    log,
                )
            else:
                T_base_arm = tf("base_link", cam.base_frame)
                if T_base_arm is None:
                    T_base_arm = line_up._T(*line_up.T_BASE_ARM_GEN15)
                width = line_up.start_front().door_span()[1]
                face = floor_box.wrist_face(cam, shared_open.MAKE_DETECTOR(), odom, T_base_arm, width, log)
                if face is None:
                    raise dc.Refused("floor box: the wrist camera found no handle from the view pose")
                target = floor_box.wrist_target(face, T_base_arm, width, tolerance)
                scope = self._floor_box_scope()  # the scene camera's subscriptions: off before the open plans
                try:
                    floor_box.run(
                        self, ctx, ui, cam.tf_buffer, cfg, tolerance, cfg["line_up_timeout_s"], log, target, scope=scope
                    )
                finally:
                    scope.close()
        except TimeoutError as error:
            raise dc.Refused(f"{error} -- nothing moved since the view pose.") from None
        finally:
            ui.hide_overlay()
        after = tf("odom", cam.base_frame)
        if before is None or after is None:
            log("line-up: no odom TF: the scene camera's door is NOT moved with the chair")
        else:
            M = np.linalg.inv(after) @ before
            drove = np.linalg.norm(M[:2, 3]) * 100
            log(f"line-up: the chair drove {drove:.1f} cm: the scene camera's door is moved with it")
            open_door.chair_moved(M)
        ui.moving(f"{label}: the arm is moving.")

    def _before_grasp(self, tf_buffer):
        """Right after the open wrote the closed door's geometry, before the hand closes on the handle: the grasp's
        contact thresholds."""
        self._contact.raise_to(self.cfg["open_contact_thresholds"])

    def _mock_outcome(self, action_id):
        """mock_fail_repeat's own cycle (box_opening's convention): this action_id's next MOCK_FAILURE_CYCLE entry,
        each one taken `mock_fail_repeat` attempts in a row before the next takes its turn; once every entry has had
        its turn, None forever after (the mock runs -- and succeeds -- for real). 0 (or an empty cycle) means
        always None: the mock always succeeds, as it did before this parameter existed."""
        repeat = int(self.cfg["mock_fail_repeat"])
        cycle = MOCK_FAILURE_CYCLE.get(action_id, ())
        if repeat <= 0 or not cycle:
            return None
        attempt = self._mock_attempts.get(action_id, 0)
        self._mock_attempts[action_id] = attempt + 1
        index = attempt // repeat
        return cycle[index] if index < len(cycle) else None

    def _ui_stopped_note(self, action_id):
        """What the "Stopped" notice adds: whether the hand may be on the handle (only the open grasps it; the close
        pushes with the side of the hand)."""
        if action_id != "open":
            return ""
        holding = getattr(self, "_holding_handle", None)
        if holding is None:
            return "If the hand is on the handle, let go of it before anything else."
        return "The hand is still on the handle: let go of it before anything else." if holding else ""

    def availability(self, instance_id, world_state):
        """The UI is offered only the one-press actions (UI_ACTIONS); `open` / `close` stay callable directly (their
        params need setting: from the UI they would only dry-run). Both are always offered, whatever the world state
        says about the door (12-11, the user: not stateful): a door opened by hand, or an orchestrator restarted
        since the open, must still be closable. The open and the close each look at the microwave themselves."""
        return [
            ActionAvailability(action_id=a.action_id, available=True, reason="")
            for a in super().availability(instance_id, world_state)
            if a.action_id in UI_ACTIONS
        ]

    def execute(self, action_id, params, ctx):
        if action_id in UI_ACTIONS:
            return self._ui_run(action_id, ctx)
        speed = float(params.get("speed", 1.0))
        if not 0.0 < speed <= 1.0:
            raise EngineError("bad_params", "'speed' must be in (0, 1]", recoverable=True)
        execute = bool(params.get("execute", False)) and self.cfg["allow_execute"]
        note = "allow_execute is false: ran as a DRY RUN" if params.get("execute") and not execute else ""

        ctx.checkpoint()
        self._contact.restore()  # asks only if the default did not come back when the last action ended
        if self.mock:  # no real camera/tf subscriptions to make; open_door/close_door run exactly as a real call
            # would (ai.* is itself mock-aware) -- only the wrist/scene cameras' detections are swapped, at the
            # exact point the real ones would be read (open_door.MOCK_DOOR_FACE/door_common's MOCK_HANDLE etc.)
            execute = True
            note = ""
        elif action_id == "open":
            # the camera's subscriptions and tf buffer are this action's: the engine destroys them when it ends.
            # Only the open looks with the wrist camera: the close reads the microwave from the world state, and its
            # plan search runs about twice as long with the camera's callbacks sharing the interpreter (12-08,
            # snorlax), so it has none and its run log no frames
            camera = WristCamera(
                self,
                self.cfg["color_topic"],
                self.cfg["camera_info_topic"],
                self.cfg["depth_topic"],
                rammp_arm.FRAME,
                self.cfg["camera_frame"],
                self.cfg["box_topic"],
                self.cfg["box_class"],
                sam3=self.sam3,
            )
            dc.set_camera(camera)
            if not self.cfg["box_topic"]:
                open_door.set_scene_camera(
                    WristCamera(
                        self,
                        self.cfg["scene_color_topic"],
                        self.cfg["scene_camera_info_topic"],
                        self.cfg["scene_depth_topic"],
                        rammp_arm.FRAME,
                        box_class=self.cfg["box_class"],
                        box2d_topic=self.cfg["scene_detections_topic"],
                    )
                )
        dc.set_output(self._say)
        ctx.progress(action_id, 0.0, note or ("executing" if execute else "dry run"))
        log_args = {**params, "execute": execute}
        holding = self._holding_handle = False
        returned_home = None  # the open's return home: None when the run didn't get as far as going there

        def on_hold(now):
            """From the grasp until the push-open lets go the hand is on the handle: a pause or cancel there would
            leave it holding the door, so the step is not pausable and the result says so (and a UI Stop's notice)."""
            nonlocal holding
            holding = self._holding_handle = now
            if not now:
                self._contact.restore()  # the hand is off the handle: the push-open runs on the driver's default
            ctx.progress(action_id, 50.0, "holding the handle" if now else "let go of the handle", pausable=not now)

        held = " -- still holding the handle" if action_id == "open" else ""
        repeat = int(self.cfg["mock_fail_repeat"]) if self.mock else 0
        try:
            outcome = self._mock_outcome(action_id) if self.mock else None
            if outcome is not None:
                entry_holding, message = outcome
                if action_id == "open":
                    if entry_holding:
                        on_hold(True)
                    raise dc.Refused(message)
                self._say(message)
                ok = False
            elif self.mock and repeat > 0:
                # mock_fail_repeat is on and every MOCK_FAILURE_CYCLE entry has had its turn: the mock succeeds from
                # here on (box_opening's own convention) rather than falling through to the real planner -- which,
                # with whatever mock_urdf was given, may never pass its geometry checks (that's what mock_plan/
                # MOCK_AFTER_SWING is for, but it only covers the one after-swing stage; this covers the whole run,
                # unconditionally, once rehearsed). mock_fail_repeat=0 (the cycle off) still runs the real planner,
                # swapped-detection only, exactly as mock did before this parameter existed.
                if action_id == "open":
                    on_hold(True)
                    on_hold(False)
                ok = True
            elif action_id == "open":
                ok = open_door.run(
                    self.arm,
                    execute,
                    swing_deg=params.get("swing_deg"),
                    push=bool(params.get("push_open", False)),
                    speed=speed,
                    log_args=log_args,
                    view_only=bool(params.get("view_only", False)),
                    on_hold=on_hold,
                    # the door is open before the arm goes home: a stop on the way there must not leave it "closed"
                    on_opened=lambda: ctx.update_object(self.instance_id, opened=True),
                    mock=self.mock,
                    before_grasp=None  # the mock has no driver to ask
                    if self.mock
                    else lambda: self._before_grasp(camera.tf_buffer),
                )
                returned_home = open_door.RETURNED_HOME
            else:
                settings = {k: v for k, v in params.items() if k in close_door.CLOSE_DEFAULTS}
                # holding a container (the goal's `holding`, the world state's gripper, or microwave_grab's level
                # carry): the close keeps it level and plans from where the arm is -- the view pose would turn the
                # container on its side
                settings["holding"], why = close_door.holding_now(
                    settings.get("holding"), self.world_state_snapshot, self.arm.get_state()
                )
                self._say(f"close: {'holding a container' if settings['holding'] else 'an empty hand'} ({why})")
                # where the door is: the microwave in the orchestrator's world state, read now, before anything
                # moves (the mock's own microwave without one)
                door = self._close_door_now(ctx)
                if not self.mock:
                    # how deep the closed door is, from the microwave's front frame in the wrist camera's depth: the
                    # empty hand looks from the driver's home (close_door.to_peer), holding from where it is
                    if execute and not settings["holding"]:
                        close_door.to_peer(self.arm, close_door.door_frame(door))
                    door = self._wrist_front(ctx, door)
                at_view = bool(params.get("from_view_pose", False)) and not settings["holding"]
                stop = open_door.close_view_step(self.arm, execute) if at_view else ""
                if stop:  # a dry run away from the view pose: nothing planned or commanded
                    ok, note = True, stop
                else:
                    if self._fk is None:  # the arm's own model, as the planner plans on it (/arm/robot_description)
                        self._fk = Chain(self.arm.robot_description())
                    ok = close_door.run(
                        self.arm,
                        self._fk,
                        execute,
                        speed=speed,
                        log_args=log_args,
                        mock=self.mock,
                        pushing=lambda: self._contact.during(self.cfg["close_contact_thresholds"]),
                        view=getattr(self, "_view", None),  # the UI's planning view (close_view), if one is up
                        door=door,
                        checkpoint=ctx.checkpoint,  # Stop heard while the plan search runs
                        # planned from the view pose either way (from home the way above the door runs into joint
                        # limits), reached from where the arm is
                        plan_from=None if at_view or open_door.VIEW_JOINTS_DEG is None else open_door.view_joints(),
                        **settings,
                    )
                    returned_home = close_door.RETURNED_HOME
        except dc.Refused as e:
            raise EngineError(
                "refused", f"{e} -- the arm holds where it is{held if holding else ''}", recoverable=True
            ) from e
        except close_door.ArmGoalFailed as e:  # rejected or aborted by the driver: failed, not offered again (C5)
            raise EngineError("arm_goal_failed", f"{e} -- the arm holds where it is", recoverable=False) from e
        except Cancelled:
            if holding:  # a cancelled action can't move the arm: someone has to let go of the handle
                self.get_logger().error(f"{action_id} cancelled{held}; release it with open_door --release")
            raise
        finally:
            self._contact.restore()  # the driver's default thresholds back, also after a refusal, a failure or a cancel
            dc.set_output(None)
            dc.set_camera(None)
            open_door.set_scene_camera(None)
        if not execute:
            ctx.checkpoint()  # a dry run makes no arm call after detecting and planning: a cancel there ends it here
        if not ok:
            raise EngineError(
                "stopped",
                f"the {action_id} stopped short -- the arm holds where it is{held if holding else ''}",
                recoverable=True,
            )
        if execute:
            ctx.update_object(self.instance_id, opened=action_id == "open")
        extra = {"mock": True} if self.mock else {}
        if returned_home is not None:
            extra["returned_home"] = returned_home
        return {**extra, "executed": execute, "note": note, "runs_dir": str(dc.RUNS_DIR), "holding_handle": holding}


def main():
    run(Capability)


if __name__ == "__main__":
    main()
