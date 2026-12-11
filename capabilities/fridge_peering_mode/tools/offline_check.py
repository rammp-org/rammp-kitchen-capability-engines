# ruff: noqa
"""Offline end-to-end check of Look Inside Fridge (shelf view): no ROS, no arm, no planner.

Drives the REAL node.Capability.execute("look_inside_fridge", {}, ctx) with fakes, so integration
bugs show up before the MuJoCo twin. rclpy, tf2_ros, the messages and capability_engine are stubbed
(fake modules registered in sys.modules before the package is imported); the real capability_ui
(RunUI) is used. The messages are strict: a field the real interface lacks is an error. The fakes:

  arm      no kinematics: a plan's last joints are a fresh vector mapped to its tool pose; executing
           it puts the arm there (each move 0.12 s; a cancel stops it). Goals can be refused (the
           scan's 0.1 m standoff always, a row's view in one check), and a start inside the
           joint-limit margin is refused (START_IN_LIMIT_MARGIN) until unwound.
  TF       arm_mount, the flange and the wrist camera from the arm's pose (by stamp), the scene
           camera fixed.
  camera   ray-casts the scene from the wrist camera's pose at 30 Hz: colour, 16UC1 depth (mm),
           camera_info. A fridge (front plane x = 0.60 m in arm_mount) with an opaque shelf,
           2 food containers and a can on it, a cup below it (its top seen cut over the shelf from
           the upper scan view), and a can in the door's bin in front of the front plane.
  SAM 3    Detect on the next wrist frame: a mask per visible item of a prompted class. On the
           scene camera (the run's front): "refrigerator" (the body, its items and the open door,
           0.9), "refrigerator door" (0.8: under the fridge's mask it owns no pixels, as SAM 3's
           label image paints it) and "refrigerator interior" (0.95).
  scene    the scene camera, 30 Hz: colour, registered depth, camera_info, ray-cast with the
           cabinet's face frame 55 mm in front of the body and the door open on the left (both
           only seen by it).
  odom3d   the fridge's 3D box in the scene camera's optical frame and its 2D box, 10 Hz, a
           little noise.
  MIB      MibStatus every 500 ms, DriveCommand SHARED / DISABLE / ENABLE.
  base     the engine's self.base: request_mode, send_twist (all-zero token), stop, and its
           end_action (zero twists, DISABLE while still in the SHARED it asked for) after execute.
  ctx      progress, checkpoint (cancel flag), panels (a notice's Done is tapped at once), UI
           events, the overlay feed. A pilot thread publishes the joystick at 30 Hz.

Checks 1-9 are the brief's; 10 is the spec's re-detect edge case. Check 2 runs the digital pan
(row_views "pan", the default: live, then on the stored scan image) and the arm moves ("move",
with no overview: one scan view per height); 8 and 10 are arm moves only. Scratch check, not a repo test:
one line per check, exit 1 on any failure, about 45 s. Extra arguments pick checks ("2 5");
VERBOSE=1 prints the node's log.

    uv run --no-project --with numpy --with opencv-python-headless python3 \
        capabilities/fridge_peering_mode/tools/offline_check.py capabilities/fridge_peering_mode
"""

import bisect, math, os, re, sys, threading, time, types
from collections import deque
from pathlib import Path

import numpy as np

VERBOSE = bool(os.environ.get("VERBOSE"))
W = None  # the current World: what every stub talks to


def mod(name, **kw):
    m = types.ModuleType(name)
    m.__dict__.update(kw)
    sys.modules[name] = m
    return m


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __repr__(self):
        return f"Obj({self.__dict__})"


class Msg(Obj):
    """A message: _fields' defaults (callables are factories), then the kwargs. Strict like a real
    (slotted) ROS message: a field the interface does not have is an AttributeError. The _fields are
    rammp-interfaces-ros2's (checked 2026-12-08)."""

    _fields = {}

    def __init__(self, **kw):
        for k, v in self._fields.items():
            setattr(self, k, v() if callable(v) else v)
        for k, v in kw.items():
            setattr(self, k, v)

    def __setattr__(self, k, v):
        if k not in self._fields:
            raise AttributeError(f"{type(self).__name__} has no field {k!r}")
        object.__setattr__(self, k, v)


class V3(Msg):
    _fields = {"x": 0.0, "y": 0.0, "z": 0.0}


class Q4(Msg):
    _fields = {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}


class Pose(Msg):
    _fields = {"position": V3, "orientation": Q4}


class Stamp(Msg):
    _fields = {"sec": 0, "nanosec": 0}


class Header(Msg):
    _fields = {"stamp": Stamp, "frame_id": ""}


# ------------------------------------------------------------------ rclpy, tf2_ros, messages


class Time:
    def __init__(self, seconds=0, nanoseconds=0):
        self.nanoseconds = int(seconds * 1e9) + int(nanoseconds)

    @classmethod
    def from_msg(cls, m):
        return cls(nanoseconds=int(m.sec) * 10**9 + int(m.nanosec))

    def to_msg(self):
        return Stamp(sec=self.nanoseconds // 10**9, nanosec=self.nanoseconds % 10**9)


class Clock:
    def now(self):
        return Time(nanoseconds=time.monotonic_ns())


mod("rclpy")
mod("rclpy.time", Time=Time)
mod("rclpy.callback_groups", ReentrantCallbackGroup=lambda: None)
mod(
    "rclpy.qos",
    DurabilityPolicy=Obj(TRANSIENT_LOCAL="transient_local", VOLATILE="volatile"),
    ReliabilityPolicy=Obj(RELIABLE="reliable", BEST_EFFORT="best_effort"),
    HistoryPolicy=Obj(KEEP_LAST="keep_last"),
    QoSProfile=lambda **kw: dict(kw),
    qos_profile_sensor_data="sensor_data",
)


class TransformException(Exception):
    pass


class Buffer:  # FrontTracker's node-level buffer: the current World's TF
    def lookup_transform(self, target, source, t):
        return W.tf.lookup_transform(target, source, t)


class TransformListener:
    def __init__(self, *a, **kw):
        pass


class TransformBroadcaster:
    def __init__(self, node):
        pass

    def sendTransform(self, t):
        W.front_tf_sent += 1


mod(
    "tf2_ros",
    TransformException=TransformException,
    Buffer=Buffer,
    TransformListener=TransformListener,
    TransformBroadcaster=TransformBroadcaster,
)


class TransformStamped(Msg):
    _fields = {"header": Header, "child_frame_id": "", "transform": lambda: Transform()}


class Transform(Msg):
    _fields = {"translation": V3, "rotation": Q4}


mod("geometry_msgs")
mod("geometry_msgs.msg", TransformStamped=TransformStamped)


class Image(Msg):
    _fields = {
        "header": Header,
        "height": 0,
        "width": 0,
        "encoding": "",
        "is_bigendian": 0,
        "step": 0,
        "data": b"",
    }


class CameraInfo(Msg):
    _fields = {
        "header": Header,
        "height": 0,
        "width": 0,
        "distortion_model": "",
        "d": list,
        "k": lambda: [0.0] * 9,
        "r": lambda: [0.0] * 9,
        "p": lambda: [0.0] * 12,
    }


mod("sensor_msgs")
mod("sensor_msgs.msg", Image=Image, CameraInfo=CameraInfo)


class String(Msg):
    _fields = {"data": ""}


mod("std_msgs")
mod("std_msgs.msg", String=String)


class DetectedObject(Msg):
    STATE_VISIBLE = 0
    _fields = {
        "instance_id": "",
        "perception_class": "",
        "score": 0.0,
        "state": 0,
        "mask_id": 0,
        "has_pose": False,
        "box": lambda: [0.0] * 4,
        "pose": Pose,
        "size": V3,
    }


class ObjectDetections(Msg):
    _fields = {"header": Header, "objects": list, "label_image": Image}


class Detect:
    class Request(Msg):
        _fields = {"prompts": list, "image_topic": "", "score_threshold": 0.0}

    class Response(Msg):
        _fields = {"success": False, "message": "", "detections": ObjectDetections}


mod("rammp_perception_interfaces")
mod(
    "rammp_perception_interfaces.msg",
    ObjectDetections=ObjectDetections,
    DetectedObject=DetectedObject,
)
mod("rammp_perception_interfaces.srv", Detect=Detect)


class XYTwist(Msg):
    _fields = {"x": 0.0, "y": 0.0, "twist": 0.0, "buttons": 0}


mod("rammp_peripheral_interfaces")
mod("rammp_peripheral_interfaces.msg", XYTwist=XYTwist)


class DriveCommand(Msg):
    REQUEST_DISABLE, REQUEST_ENABLE, REQUEST_AUTONOMOUS, REQUEST_SHARED = 0, 1, 2, 3
    _fields = {"request": 0, "profile": 0, "push_assist": False}


class MibStatus(Msg):
    (
        SYSTEM_STATE_INITIALIZING,
        SYSTEM_STATE_IDLE,
        SYSTEM_STATE_ENABLED,
        SYSTEM_STATE_ERROR,
        SYSTEM_STATE_AUTONOMOUS,
        SYSTEM_STATE_SHARED,
        SYSTEM_STATE_ESTOP,
        SYSTEM_STATE_PUSH_ASSIST,
    ) = range(8)
    _fields = {
        "system_state": 0,
        "active_profile": 0,
        "error_message": "",
        "seq": 0,
        "status_text": "",
    }


class Twist(Msg):
    _fields = {"linear": V3, "angular": V3}


class TwistSetpoint(Msg):
    _fields = {"twist": Twist, "token": lambda: [0] * 16}


class PoseWithCovariance(Msg):
    _fields = {"pose": Pose, "covariance": lambda: [0.0] * 36}


class TwistWithCovariance(Msg):
    _fields = {"twist": Twist, "covariance": lambda: [0.0] * 36}


class Odometry(Msg):
    _fields = {
        "header": Header,
        "child_frame_id": "",
        "pose": PoseWithCovariance,
        "twist": TwistWithCovariance,
    }


REQUEST_NAMES = {0: "DISABLE", 1: "ENABLE", 2: "AUTONOMOUS", 3: "SHARED"}
mod("rammp_base_interfaces")
mod(
    "rammp_base_interfaces.msg",
    DriveCommand=DriveCommand,
    MibStatus=MibStatus,
    TwistSetpoint=TwistSetpoint,
)
mod("nav_msgs")
mod("nav_msgs.msg", Odometry=Odometry)


class AcquireControl:
    class Request(Msg):
        _fields = {"owner_id": ""}

    class Response(Msg):
        _fields = {"accepted": False, "token": list, "generation": 0, "message": ""}


class ReleaseControl:
    class Request(Msg):
        _fields = {"token": list}

    class Response(Msg):
        _fields = {"released": False, "message": ""}


class ControlStatus(Msg):
    _fields = {
        "header": Header,
        "arbitration_enabled": True,
        "estopped": False,
        "owned": False,
        "owner_id": "",
        "generation": 0,
        "rejected_count": 0,
    }


mod("rammp_common_interfaces")
mod("rammp_common_interfaces.msg", ControlStatus=ControlStatus)
mod("rammp_common_interfaces.srv", AcquireControl=AcquireControl, ReleaseControl=ReleaseControl)


class Control:
    class Request(Msg):
        PAUSE, RESUME, CANCEL = 0, 1, 2
        _fields = {"command": 0}

    class Response(Msg):
        _fields = {"accepted": False, "message": ""}


mod("rammp_orchestrator_interfaces")
mod("rammp_orchestrator_interfaces.srv", Control=Control)

# ------------------------------------------------------------------ capability_engine, rammp_arm


class ArmError(Exception):
    pass


class Refused(ArmError):
    pass


class EStopped(Refused):
    pass


class ControlTaken(ArmError):
    pass


class StreamClosed(ArmError):
    pass


class Cancelled(Exception):
    pass


class EngineError(Exception):
    def __init__(self, error_code, message="", recoverable=False, *, payload=None):
        super().__init__(message or error_code)
        self.error_code, self.recoverable = error_code, recoverable


class Action:
    def __init__(
        self, action_id, label, params_schema=None, sticky_followup=False, perception_classes=None
    ):
        self.action_id, self.label, self.params_schema = action_id, label, params_schema or {}
        self.sticky_followup, self.perception_classes = (
            sticky_followup,
            list(perception_classes or []),
        )


class Log:
    def __init__(self):
        self.lines = []

    def _l(self, lvl, m):
        self.lines.append((time.monotonic(), lvl, m))
        if VERBOSE:
            print(f"    [{lvl}] {m}")

    def info(self, m, **kw):
        self._l("I", m)

    def warning(self, m, **kw):
        self._l("W", m)

    def warn(self, m, **kw):
        self._l("W", m)

    def error(self, m, **kw):
        self._l("E", m)

    def debug(self, m, **kw):
        pass

    def has(self, pattern):
        return any(re.search(pattern, m) for _, _, m in self.lines)


class CapabilityEngine:
    """The engine's surface node.py uses, wired to the current World."""

    actions = []

    def __init__(self, engine_id):
        self.engine_id, self.mock, self._w = engine_id, False, W
        self.arm, self.base = W.arm, W.base
        W.engine = self

    def declare_parameter(self, name, default):
        return Obj(value=self._w.overrides.get(name, default))

    def get_logger(self):
        return self._w.log

    def get_clock(self):
        return Clock()

    def create_client(self, srv_type, name, callback_group=None):
        return self._w.client(srv_type, name)

    def create_subscription(self, msg_type, topic, cb, qos, callback_group=None):
        self._w.sub(topic, cb, qos)

    def create_publisher(self, msg_type, topic, qos):
        return self._w.publisher(topic, qos)

    def create_timer(self, period, cb, callback_group=None):
        self._w.loop(1.0 / period, cb, f"timer {cb.__name__}")

    def create_action_subscription(self, msg_type, topic, cb, qos):
        self._w.sub(topic, cb, qos)

    def create_action_tf_buffer(self):
        return self._w.tf

    def create_action_publisher(self, msg_type, topic, qos):
        return self._w.publisher(topic, qos)

    def availability(self, instance_id, world_state):
        return [Obj(action_id=a.action_id, available=True, reason="") for a in self.actions]

    def _on_control(self, request, response):  # the engine's CANCEL: the run's cancel flag
        if request.command == Control.Request.CANCEL:
            self._w.ctx.cancel.set()
        response.accepted, response.message = True, "ok"
        return response


mod(
    "capability_engine",
    __path__=[],
    ArmError=ArmError,
    EngineError=EngineError,
    Cancelled=Cancelled,
    Action=Action,
    CapabilityEngine=CapabilityEngine,
    ControlTaken=ControlTaken,
    EStopped=EStopped,
    StreamClosed=StreamClosed,
    run=None,
)
mod("capability_engine.driver_state", Refused=Refused)
mod("capability_engine.arm", SETPOINT_QOS=None)


class BaseError(Exception):
    pass


mod("capability_engine.base", BaseError=BaseError)


def fake_clear_of_body(joint_path, sim, margin_m, boxes=None):
    """body_layers.clear_of_body's stand-in (no PyBullet): nothing near the seat or the user."""
    return True, math.inf, "", ""


class FakeSim:
    """capability_engine.sim for the approach's corridor check: no kinematics; IK fails past
    REACH_IK (level distance from the arm's base axis), the clearance is the tool point's
    distance from the fridge's side walls and shelf top in the plane across the line, the
    fridge's boxes moved b toward the arm by the check. Each IK answer's pose is registered with
    the world's fake arm (`arm`), and the joint segment from its seed (FakeArm.pose_of reads a
    point between them as the tool between their poses): the line runs as these joints."""

    MAX_STEP_JUMP_DEG = 20.0
    REACH_IK = 0.75
    calls = []
    arm = None  # the world's FakeArm
    solved = []  # (joints, tool position) of every IK answer, in order
    sims = 0  # make_sim calls (one per corridor check)
    fail_first = False  # the session's first check's IK fails everywhere (a low item's line)
    fail_sim = None  # ... that check's sim (the first to ask for IK; the guard's never does)

    @classmethod
    def make_sim(cls):
        cls.sims += 1
        return Obj(robot_base_pose=Obj(position=(0, 0, 0), orientation=(0, 0, 0, 1))), Obj(
            physics_client_id=0
        )

    @classmethod
    def solve_ik(cls, scene, rb, pos, quat, seed):
        q = np.asarray(seed, float) + 0.001  # near the seed: a continuous path
        if cls.fail_first and cls.fail_sim is None:
            cls.fail_sim = cls.sims
        if cls.fail_first and cls.sims == cls.fail_sim:
            return q, 1.0
        err = 0.0 if math.hypot(pos[0], pos[1]) <= cls.REACH_IK else 1.0
        if err == 0.0 and cls.arm is not None:
            G = geo.make_transform(geo.quat_to_matrix(quat), pos)
            G0 = cls.arm.pose_of(seed)
            cls.arm.poses[cls.arm.key(q)] = G
            if G0 is not None:
                cls.arm.segments.append((np.asarray(seed, float), q.copy(), G0, G))
            cls.solved.append((q.copy(), np.asarray(pos, float)))
        return q, err

    @staticmethod
    def short_delta(a, b):
        return np.asarray(b, float) - np.asarray(a, float)

    @classmethod
    def clearance(cls, rb, q, bodies):
        cls.calls.append(1)
        return 0.05, "the fake fridge"


mod(
    "capability_engine.sim",
    **{
        k: getattr(FakeSim, k)
        for k in ("MAX_STEP_JUMP_DEG", "make_sim", "solve_ik", "short_delta", "clearance")
    },
)
mod(
    "pybullet",
    GEOM_BOX=3,
    createCollisionShape=lambda *a, **k: 1,
    createMultiBody=lambda *a, **k: 1,
    multiplyTransforms=lambda p0, o0, p1, o1, **k: (list(p1), list(o1)),
    resetBasePositionAndOrientation=lambda *a, **k: None,
    removeBody=lambda *a, **k: None,
)
JOINTS = [f"arm_joint_{i}" for i in range(1, 8)]
mod(
    "rammp_arm",
    FRAME="arm_mount",
    TOOL_Z=0.12,
    GO_TO_SPEED_SCALE=0.3,
    JOINTS=JOINTS,
    CONTINUOUS=[0, 2, 4, 6],
)

# ------------------------------------------------------------------ the package (real) + capability_ui (real)

CAP = Path(sys.argv[1] if len(sys.argv) > 1 else "capabilities/fridge_peering_mode").resolve()
sys.path.insert(0, str(CAP))
sys.path.insert(0, str(CAP.parents[1] / "shared" / "capability_ui"))
from capability_ui import STOPPED_MESSAGE
from fridge_peering_mode import geometry as geo
from fridge_peering_mode import node, pan, shelf_io
from fridge_peering_mode import body_layers
from fridge_peering_mode.shelf_view import LET_GO_TEXT, NOTHING

body_layers.clear_of_body = fake_clear_of_body  # the fake sim has no links

P = node.PARAMS
S_FRAME, CAM_FRAME, EE_FRAME = "arm_mount", P["camera_frame"], P["driver_ee_frame"]
SCENE_CAM = "scene_camera_color_optical_frame"
JOY = P["joystick_topic"]
# shrunk so the whole script runs in about a minute (printed at the start)
FAST = {
    "scan_settle_s": 0.1,
    "exit_hold_s": 0.6,
    "progress_period_s": 1.0,
    "front_hold_wait_s": 2.0,
    "fridge_width_m": 0.45,  # the fake fridge's body (FRIDGE_W x FRIDGE_H)
    "fridge_height_m": 0.50,
}
# checks 1-10 are of the multi-view scan and an executed grab; check 11 is the look-at default
# grab_mode "view": checks 1-10 grab by the camera stop (shelf_grab's routines are not here)
VIEWS_SCAN = {"scan_mode": "views", "grab_execute": True, "grab_mode": "view"}
BASE = {"allow_execute": True, **FAST, **VIEWS_SCAN}
MOVE_S = 0.12  # every arm move takes this long
CAMERA_HZ, MIB_HZ = 30, 2  # the RealSense's rate; MibStatus every 500 ms
LIMIT_Q4 = 2.57  # arm_joint_4's limit; cuRobo's margin 0.1 rad


def tf_msg(T, stamp=None):
    q, p = geo.matrix_to_quat(T[:3, :3]), T[:3, 3]
    return TransformStamped(
        header=Header(stamp=stamp or Stamp()),
        transform=Transform(
            translation=V3(x=p[0], y=p[1], z=p[2]), rotation=Q4(x=q[0], y=q[1], z=q[2], w=q[3])
        ),
    )


def rot_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


LEVEL = np.column_stack([[0, -1, 0], [0, 0, -1], [1, 0, 0]]).astype(
    float
)  # optical z = +x, y = down
T_W_G = geo.make_transform(np.eye(3), (0, 0, 0.12))  # flange -> tool frame (rammp_arm.TOOL_Z)
T_W_CAM = geo.make_transform(rot_z(90), (0.0, -0.065, 0.03))  # flange -> wrist camera optical
T_CAM_G = geo.invert_transform(T_W_CAM) @ T_W_G
HOME_G = geo.make_transform(LEVEL, (0.25, 0.0, 0.60)) @ T_CAM_G
HOME_Q = np.array([0.0, 0.3, 0.0, 2.52, 0.0, 0.8, 0.0])  # joint 4 inside cuRobo's limit margin
# the approach's home_joints_rad: 3 deg of J1 from where the fake arm starts, at the same tool pose
# (home's look-at in reverse ends 3 deg from it: on to the guarded home, a plan to these joints)
APPROACH_HOME_Q = HOME_Q + np.radians([3.0, 0, 0, 0, 0, 0, 0])

# ------------------------------------------------------------------ the scene (arm_mount: x forward, y left, z up)

FRONT_X, FRIDGE_W, FRIDGE_Z, FRIDGE_H, FRIDGE_D = 0.60, 0.45, (0.20, 0.70), 0.50, 0.37
BACK_X = FRONT_X + FRIDGE_D


def box(c, size):
    c, s = np.asarray(c, float), np.asarray(size, float) / 2
    return c - s, c + s


# name, class, centre, size (depth x, width y, height z): depth == width, as items.py assumes
ITEMS = [
    ("fc_left", "food container", (0.82, 0.10, 0.55), (0.12, 0.12, 0.10)),
    ("fc_mid", "food container", (0.82, -0.04, 0.55), (0.12, 0.12, 0.10)),
    ("can", "can", (0.783, -0.15, 0.56), (0.066, 0.066, 0.12)),
    # tall enough that scan view 1 (above the shelf) sees its top cut by the image's bottom edge
    ("cup", "cup", (0.80, 0.0, 0.315), (0.08, 0.08, 0.13)),
    ("door_bin_can", "can", (0.56, -0.10, 0.33), (0.05, 0.05, 0.05)),  # in front of the front plane
]
TRUE_CENTRE = {n: np.array(c) for n, _, c, _ in ITEMS}
hw, (z0, z1) = FRIDGE_W / 2, FRIDGE_Z
STRUCTURE = [
    box(((BACK_X - 0.02 + BACK_X) / 2, 0, 0.45), (0.04, FRIDGE_W, FRIDGE_H)),  # back
    ((FRONT_X, hw - 0.04, z0), (BACK_X, hw, z1)),
    ((FRONT_X, -hw, z0), (BACK_X, -hw + 0.04, z1)),
    ((FRONT_X, -hw, z1 - 0.04), (BACK_X, hw, z1)),
    ((FRONT_X, -hw, z0), (BACK_X, hw, z0 + 0.04)),
    ((FRONT_X, -hw + 0.04, 0.48), (BACK_X - 0.04, hw - 0.04, 0.50)),  # the shelf
]
BOXES = [(k + 1, *box(c, s)) for k, (_, _, c, s) in enumerate(ITEMS)] + [
    (0, lo, hi) for lo, hi in STRUCTURE
]
COLOURS = np.array(
    [
        [90, 90, 100],
        [220, 60, 60],
        [60, 200, 60],
        [230, 200, 40],
        [60, 120, 230],
        [200, 80, 200],
        [240, 150, 60],
    ],
    np.uint8,
)
assert len(COLOURS) == len(ITEMS) + 2  # nothing hit, the fridge, each item
CW, CH, FX, CX, CY = 320, 180, 190.0, 160.0, 90.0
K = [FX, 0, CX, 0, FX, CY, 0, 0, 1]
_PIX = np.stack(
    [*np.meshgrid((np.arange(CW) - CX) / FX, (np.arange(CH) - CY) / FX), np.ones((CH, CW))], -1
)


def render(T_S_cam, hidden=()):
    """(rgb, depth mm uint16, item label: index in ITEMS + 1, 0 none) from a camera at T_S_cam."""
    D = _PIX @ T_S_cam[:3, :3].T  # optical z = 1: the ray parameter is the depth
    o = T_S_cam[:3, 3]
    best, label = np.full((CH, CW), np.inf), np.full((CH, CW), -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        for lab, lo, hi in (b for b in BOXES if b[0] not in hidden):
            t1, t2 = (lo - o) / D, (hi - o) / D
            tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
            tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
            hit = (tmax >= tmin) & (tmin > 1e-6) & (tmin < best)
            best[hit], label[hit] = tmin[hit], lab
    depth = np.where(np.isfinite(best), np.round(best * 1000.0), 0).astype(np.uint16)
    rgb = COLOURS[label + 1]
    return rgb, depth, np.maximum(label, 0)


def image_msg(arr, encoding, stamp):
    h, w = arr.shape[:2]
    step = w * (3 if encoding == "rgb8" else 2)
    data = (
        arr.astype("<u2").tobytes() if encoding != "rgb8" else np.ascontiguousarray(arr).tobytes()
    )
    return Image(
        header=Header(stamp=stamp, frame_id=CAM_FRAME),
        height=h,
        width=w,
        encoding=encoding,
        is_bigendian=0,
        step=step,
        data=data,
    )


# ------------------------------------------------------------------ the fakes


class Plan(Obj):
    pass


class FakeArm:
    """cuRobo + the driver without kinematics. Every move takes MOVE_S; a cancel stops it."""

    def __init__(self, world, unreachable):
        self.w, self.unreachable = world, list(unreachable)
        self.lock = threading.Lock()
        self.q, self.hist = HOME_Q.copy(), [(0, HOME_G)]
        self.poses, self.k = {}, 0
        self.events, self.last_error = [], ""
        self.trajs = []  # each executed trajectory's points as tool poses (None: unknown)
        self.chain = None  # (joints, tool pose) the first stream started from: see pose_of
        self.segments = []  # (q_a, q_b, pose a, pose b): FakeSim's IK steps, see pose_of
        self.poses[self.key(APPROACH_HOME_Q)] = HOME_G  # the guarded home's plan

    @staticmethod
    def key(q):
        return tuple(np.round(np.asarray(q, float), 5))

    def tool_at(self, t_ns=0):
        with self.lock:
            if not t_ns:
                return self.hist[-1][1]
            i = bisect.bisect_right([t for t, _ in self.hist], t_ns)
            return self.hist[max(i - 1, 0)][1]

    def camera_at(self, t_ns=0):
        return self.tool_at(t_ns) @ geo.invert_transform(T_CAM_G)

    def camera_now(self):
        """(stamp ns, camera pose) taken together: a frame's stamp and the pose it is rendered at
        must agree with what TF says at that stamp."""
        with self.lock:
            return time.monotonic_ns(), self.hist[-1][1] @ geo.invert_transform(T_CAM_G)

    def raw_joints(self):
        with self.lock:
            return self.q.copy()

    def get_state(self):
        T = self.tool_at()
        return {
            "position": self.raw_joints(),
            "ee_pos": np.r_[T[:3, 3], geo.matrix_to_quat(T[:3, :3])],
        }

    def set_obstacles(self, boxes, *, even_if_cancelled=False, deadline=None):
        self.events.append(("obstacles", list(boxes), even_if_cancelled))
        return True, ""

    def _plan(self, start, T_goal):
        self.k += 1
        q = np.array([0.1 * self.k, 0.3, 0.0, 1.6, 0.0, 0.8, 0.0])
        self.poses[self.key(q)] = T_goal
        start = np.asarray(start, float)
        return Plan(
            success=True,
            message="",
            t=np.array([0.0, 0.5, 1.0]),
            q=np.array([start, (start + q) / 2, q]),
            qd=np.zeros((3, 7)),
            planning_time=0.05,
        )

    def _refusal(self, start, T_goal):
        q4 = abs(float(np.asarray(start)[3]))
        if q4 > LIMIT_Q4 - 0.1:
            return (
                f"PLANNING_FAILED START_IN_LIMIT_MARGIN: start: arm_joint_4 is {LIMIT_Q4 - q4:.3f} rad "
                f"from its position limit [-{LIMIT_Q4:.3f}, {LIMIT_Q4:.3f}], inside "
                f"joint_limit_margin_rad 0.100 -- jog it away from the limit first"
            )
        cam = (T_goal @ geo.invert_transform(T_CAM_G))[:3, 3]
        for rule in self.unreachable:
            if rule(cam):
                return "PLANNING_FAILED MotionGenStatus.IK_FAIL: no collision-free joint solution at the goal"
        return ""

    def plan_to_pose(self, pos, quat, start_joints, hold=0, *, deadline=None):
        T = geo.transform_from_pq(pos, quat)
        why = self._refusal(start_joints, T)
        self.events.append(("plan_pose", (T @ geo.invert_transform(T_CAM_G))[:3, 3].round(3), why))
        return Plan(success=False, message=why) if why else self._plan(start_joints, T)

    def plan_to_joints(self, q_goal, start_joints, *, deadline=None):
        self.events.append(("plan_joints",))
        T = self.poses.get(self.key(q_goal))
        if T is None:
            return Plan(success=False, message="PLANNING_FAILED: unknown goal joints")
        plan = self._plan(start_joints, T)
        plan.q[-1] = np.asarray(q_goal, float)
        return plan

    def _move(self, T, q):
        end = time.monotonic() + MOVE_S
        while time.monotonic() < end:
            if self.w.ctx.cancel.is_set():
                raise Cancelled()
            time.sleep(0.01)
        with self.lock:
            self.hist.append((time.monotonic_ns(), T))
            self.q = np.asarray(q, float).copy()

    def pose_of(self, q):
        """A registered pose, else the fake chain's (J2 / J4 / J6 the tool's x / y / z offset from
        where the grab started, the other joints as there), else, on the joint segment of one of
        FakeSim's IK steps (the latest first), the tool as far between its poses, else None."""
        q = np.asarray(q, float)
        T = self.poses.get(self.key(q))
        if T is None and self.chain is not None:
            q0, G0 = self.chain
            if np.allclose(q[[0, 2, 4, 6]], q0[[0, 2, 4, 6]], atol=1e-6):
                T = G0.copy()
                T[:3, 3] += (q - q0)[[1, 3, 5]]
        if T is None:
            for qa, qb, Ga, Gb in reversed(self.segments):
                d = qb - qa
                lam = float(np.dot(q - qa, d) / max(float(np.dot(d, d)), 1e-18))
                if -1e-6 <= lam <= 1 + 1e-6 and np.allclose(qa + lam * d, q, atol=1e-7):
                    T = Ga.copy()
                    T[:3, 3] = Ga[:3, 3] + lam * (Gb[:3, 3] - Ga[:3, 3])
                    break
        return T

    def homes(self):
        """The trajectories that ended at home (the guarded home: planned to home_joints_rad)."""
        return [
            tr for tr in self.trajs if tr and tr[-1] is not None and np.allclose(tr[-1], HOME_G)
        ]

    def execute_joint_trajectory(self, names, points, *, speed_scale=1.0, feedback=None, **kw):
        assert list(names) == JOINTS, names
        points = list(points)
        start = np.asarray(points[0][1], float)
        assert (
            np.max(np.abs(start - self.raw_joints())) < 0.03
        ), "a trajectory not from the arm's joints"
        self.events.append(("execute", len(points), speed_scale, feedback is not None))
        self.trajs.append([self.pose_of(p[1]) for p in points])  # None: not a pose
        if feedback is not None:
            feedback(Obj(fraction_complete=0.0, actual=self.raw_joints()))
        q = np.asarray(points[-1][1], float)
        T = self.pose_of(q)
        self._move(self.tool_at() if T is None else T, q)
        return Obj(error_code=0, error_string="", final_error=np.zeros(7))

    def go_to_preset(self, name, speed_scale=None, **kw):
        self.events.append(("preset", name, time.monotonic(), kw.get("orientation_hold", 0)))
        self._move(HOME_G, HOME_Q)
        return True

    # the approach's stream (ee_twist): the flange moves by each twist for the time since the last
    def ee_state(self):
        F = self.tool_at() @ geo.invert_transform(T_W_G)
        z = np.zeros(3)
        return Obj(
            position=F[:3, 3].copy(),
            orientation=geo.matrix_to_quat(F[:3, :3]),
            linear=z,
            angular=z,
            force=z,
            torque=z,
            age_s=0.0,
        )

    def stream(self, controller, gains=None, timeout_s=None):
        import contextlib

        @contextlib.contextmanager
        def session():
            self.events.append(("stream", controller, timeout_s))
            self.stream_q0, self.stream_G0 = self.raw_joints(), self.tool_at().copy()
            if self.chain is None:
                self.chain = (self.stream_q0.copy(), self.stream_G0.copy())
            st = FakeStream(self)
            try:
                yield st
            finally:
                st.closed = True
                self.events.append(("stream_closed", controller))

        return session()

    # what happened
    def kinds(self):
        return [e[0] for e in self.events]

    def moved(self):
        return any(k in ("execute", "preset") for k in self.kinds())

    def presets(self):
        return [e for e in self.events if e[0] == "preset"]


class FakeStream:
    def __init__(self, arm):
        self.arm, self.closed, self.last = arm, False, time.monotonic()
        self.sent = []  # (t, twist, tool in the room)

    def send(self, tw):
        from scipy.spatial.transform import Rotation

        if self.closed:
            raise RuntimeError("send() outside the stream's block")
        if self.arm.w.ctx.cancel.is_set():
            raise Cancelled()
        now = time.monotonic()
        dt, self.last = min(now - self.last, 0.05), now
        tw = np.asarray(tw, float)
        F = self.arm.tool_at() @ geo.invert_transform(T_W_G)
        F[:3, 3] += tw[:3] * dt
        F[:3, :3] = Rotation.from_rotvec(tw[3:] * dt).as_matrix() @ F[:3, :3]
        G = F @ T_W_G
        # the joints: the stream's start's, J2 / J4 / J6 moved by the tool's offset (a fake chain
        # that a recorded path replays through: every streamed pose is registered)
        q = self.arm.stream_q0.copy()
        q[[1, 3, 5]] += G[:3, 3] - self.arm.stream_G0[:3, 3]
        with self.arm.lock:
            self.arm.hist.append((time.monotonic_ns(), G))
            self.arm.q = q
        self.arm.poses[self.arm.key(q)] = G
        self.sent.append((now, tw, self.arm.w.chair.room(G[:3, 3])))
        self.arm.w.streams.append(self) if self not in self.arm.w.streams else None


T_BASE_S = geo.make_transform(np.eye(3), (0.6017, 0.2817, 0.502))  # gen_1_5 base_link -> arm_mount


class FakeChair:
    """The MIB driving on TwistSetpoint: its speed follows the command after a 0.3 s start-up lag
    (time constant 0.25 s), zero 0.3 s after the last twist; /base/odom at 50 Hz."""

    def __init__(self, world):
        self.w, self.lock = world, threading.Lock()
        self.x = self.y = self.h = self.v = 0.0
        self.cmd, self.cmd_at, self.since, self.wz = 0.0, -1e9, None, 0.0
        self.twists, self.last_t = [], time.monotonic()

    def command(self, msg):
        with self.lock:
            self.cmd, self.cmd_at = float(msg.twist.linear.x), time.monotonic()
            self.wz = float(msg.twist.angular.z)
            self.twists.append((self.cmd_at, self.cmd, list(msg.token), self.wz))

    def tick(self):
        now = time.monotonic()
        with self.lock:
            dt, self.last_t = now - self.last_t, now
            cmd = self.cmd if now - self.cmd_at < 0.3 else 0.0
            if cmd and self.since is None:
                self.since = now
            if not cmd:
                self.since = None
            want = cmd if self.since is not None and now - self.since > 0.3 else 0.0
            self.v += (want - self.v) * min(1.0, dt / 0.25)
            self.x += self.v * math.cos(self.h) * dt
            self.y += self.v * math.sin(self.h) * dt
            self.h += 0.01 * self.v * dt / 0.1  # a slow drift while it drives
            self.h += (self.wz if now - self.cmd_at < 0.3 else 0.0) * dt
            x, y, h = self.x, self.y, self.h
        m = Odometry(header=Header(stamp=Clock().now().to_msg(), frame_id="odom"))
        m.pose.pose.position.x, m.pose.pose.position.y = x, y
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(h / 2), math.cos(h / 2)
        self.w.publish("/base/odom", m)

    def room(self, p_S):
        with self.lock:
            T = geo.make_transform(rot_z(math.degrees(self.h)), (self.x, self.y, 0.0)) @ T_BASE_S
        return (T[:3, :3] @ np.asarray(p_S) + T[:3, 3]).round(5)


class FakeTF:
    def __init__(self, world):
        self.w = world

    def pose(self, frame, t_ns):
        f = frame.lstrip("/")
        if f == S_FRAME:
            return np.eye(4)
        if f == CAM_FRAME:
            return self.w.arm.camera_at(t_ns)
        if f == EE_FRAME:
            return self.w.arm.tool_at(t_ns) @ geo.invert_transform(T_W_G)
        if f == SCENE_CAM:
            return T_S_SCENE
        if f == "base_link":
            return geo.invert_transform(T_BASE_S)
        raise TransformException(f"no frame {frame!r}")

    def lookup_transform(self, target, source, t=None):
        t_ns = getattr(t, "nanoseconds", 0)
        T = geo.invert_transform(self.pose(target, t_ns)) @ self.pose(source, t_ns)
        return tf_msg(T, Time(nanoseconds=t_ns).to_msg())


# the scene camera: 1.1 m up, 0.2 m right, looking forward and 27 deg down
_z = np.array([1.0, 0.0, -0.5]) / np.linalg.norm([1.0, 0.0, -0.5])
_x = np.array([0.0, -1.0, 0.0])
T_S_SCENE = geo.make_transform(np.column_stack([_x, np.cross(_z, _x), _z]), (-0.1, -0.2, 1.1))
FRIDGE_BOX_C = np.array([FRONT_X + FRIDGE_D / 2, 0.0, sum(FRIDGE_Z) / 2])
SW, SH, SF = 320, 240, 200.0  # the scene camera's image and focal length
SCENE_K = [SF, 0, SW / 2, 0, SF, SH / 2, 0, 0, 1]
FACE_X = FRONT_X - 0.055  # the cabinet's face frame (the depth cross-check's plane)
FACE_FRAME = [
    ((FACE_X, hw + 0.03, z0 - 0.05), (FACE_X + 0.02, hw + 0.08, z1 + 0.11)),
    ((FACE_X, -hw - 0.08, z0 - 0.05), (FACE_X + 0.02, -hw - 0.03, z1 + 0.11)),
    ((FACE_X, -hw - 0.08, z1 + 0.06), (FACE_X + 0.02, hw + 0.08, z1 + 0.11)),
    ((FACE_X, -hw - 0.08, z0 - 0.05), (FACE_X + 0.02, hw + 0.08, z0 - 0.03)),
]
OPEN_DOOR = ((FRONT_X - 0.45, hw + 0.01, z0), (FRONT_X - 0.03, hw + 0.11, z1))  # with its bins


def cast(T_S_cam, boxes, w, h, f):
    """(depth m, index into boxes, -1 for none, points in S) from a camera at T_S_cam."""
    v, u = np.mgrid[0:h, 0:w]
    D = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones((h, w))], -1) @ T_S_cam[:3, :3].T
    o = T_S_cam[:3, 3]
    best, idx = np.full((h, w), np.inf), np.full((h, w), -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, (lo, hi) in enumerate(boxes):
            lo, hi = np.asarray(lo, float), np.asarray(hi, float)
            t1, t2 = (lo - o) / D, (hi - o) / D
            tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
            tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
            hit = (tmax >= tmin) & (tmin > 1e-6) & (tmin < best)
            best[hit], idx[hit] = tmin[hit], k
    depth = np.where(np.isfinite(best), best, 0.0)
    return depth, idx, o + D * depth[..., None]


def scene_box_2d(lo, hi):
    """A 3D box's corners on the scene image: (x0, y0, x1, y1)."""
    c = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    )
    p = (c - T_S_SCENE[:3, 3]) @ T_S_SCENE[:3, :3]
    u, v = SF * p[:, 0] / p[:, 2] + SW / 2, SF * p[:, 1] / p[:, 2] + SH / 2
    return [float(u.min()), float(v.min()), float(u.max()), float(v.max())]


class SceneCam:
    """The scene camera at 30 Hz: colour, registered depth (16UC1 mm), camera_info."""

    def __init__(self, world, face_frame=True, door=True):
        self.w = world
        items = [box(c, sz) for _, _, c, sz in ITEMS]
        extra = (FACE_FRAME if face_frame else []) + ([OPEN_DOOR] if door else [])
        self.boxes = items + STRUCTURE + extra
        self.n_items, self.n_body = len(items), len(items) + len(STRUCTURE)
        self.door_k = len(self.boxes) - 1 if door else None
        depth, self.idx, self.pts = cast(T_S_SCENE, self.boxes, SW, SH, SF)
        self.depth = np.round(depth * 1000.0).astype(np.uint16)
        self.rgb = COLOURS[np.clip(self.idx, -1, len(COLOURS) - 2) + 1]

    def tick(self):
        t_ns = time.monotonic_ns()
        stamp = Time(nanoseconds=t_ns).to_msg()
        hd = Header(stamp=stamp, frame_id=SCENE_CAM)
        self.w.publish(
            P["scene_camera_info_topic"],
            CameraInfo(header=hd, k=list(SCENE_K), width=SW, height=SH),
        )
        self.w.publish(P["scene_depth_topic"], scene_image(self.depth, "16UC1", stamp))
        self.w.publish(P["scene_color_topic"], scene_image(self.rgb, "rgb8", stamp))

    def masks(self, door_found=True):
        """{role: (mask, score)} as SAM 3 would find them."""
        body = (self.idx >= 0) & (self.idx < self.n_body)
        door = self.idx == self.door_k if self.door_k is not None else np.zeros_like(body)
        inside = body & (self.pts[..., 0] > FRONT_X + 0.02)
        out = {"fridge": (body | door, 0.9), "interior": (inside, 0.95)}
        if door_found and door.any():
            out["door"] = (door, 0.8)
        return out


def scene_image(arr, encoding, stamp):
    m = image_msg(arr, encoding, stamp)
    m.header.frame_id = SCENE_CAM
    return m


class Future:
    def __init__(self):
        self._lock, self._done, self._res, self._cbs = threading.Lock(), False, None, []

    def add_done_callback(self, cb):
        with self._lock:
            if not self._done:
                self._cbs.append(cb)
                return
        cb(self)

    def set(self, res):
        with self._lock:
            self._res, self._done, cbs = res, True, self._cbs
        for cb in cbs:
            cb(self)

    def result(self):
        return self._res


class FakeClient:
    def __init__(self, srv_type, name, handler):
        self.srv_type, self.srv_name, self._h = srv_type, name, handler

    def wait_for_service(self, timeout_sec=None):
        return True

    def call_async(self, req):
        fut = Future()
        threading.Thread(target=lambda: fut.set(self._h(req)), daemon=True).start()
        return fut


class Camera:
    """The wrist camera: renders the scene at 10 Hz from the arm's pose and publishes colour, depth
    (aligned) and camera_info with one stamp."""

    def __init__(self, world):
        self.w, self.cond, self.seq, self.latest = world, threading.Condition(), 0, None
        self.raw = deque(maxlen=300)  # (stamp ns, (rgb bytes, item labels))
        self.drop_color = 0  # this many next colour frames not published (a stream gap)

    def tick(self):
        t_ns, T = self.w.arm.camera_now()
        rgb, depth, labels = render(T, self.w.hidden)
        stamp = Time(nanoseconds=t_ns).to_msg()
        info = CameraInfo(
            header=Header(stamp=stamp, frame_id=CAM_FRAME), k=list(K), width=CW, height=CH
        )
        color = image_msg(rgb, "rgb8", stamp)
        self.raw.append((t_ns, (color.data, labels.astype(np.uint8))))
        self.w.publish(P["wrist_camera_info_topic"], info)
        self.w.publish(P["wrist_depth_topic"], image_msg(depth, "16UC1", stamp))
        if self.drop_color > 0:
            self.drop_color -= 1
        else:
            self.w.publish(P["wrist_color_topic"], color)
        with self.cond:
            self.latest, self.seq = (stamp, labels), self.seq + 1
            self.cond.notify_all()

    def next_frame(self, timeout=2.0):
        with self.cond:
            s = self.seq
            self.cond.wait_for(lambda: self.seq > s, timeout)
            return self.latest


class FakeSam:
    def __init__(self, world, empty):
        self.w, self.empty, self.calls = world, empty, 0
        self.delay, self.color_gap = 0.05, False

    def detect(self, req):
        if req.image_topic == P["scene_color_topic"]:  # the run's front: counted apart
            return self._scene(req)
        if self.color_gap:  # the twin's: SAM 3's frame and one either side never reach the node
            self.w.camera.drop_color = 3
            self.w.camera.next_frame()
        stamp, labels = self.w.camera.next_frame()
        time.sleep(self.delay)
        self.calls += 1
        out, objs = np.zeros_like(labels, dtype=np.uint16), []
        for k, (_, cls, _, _) in enumerate(ITEMS, start=1):
            m = labels == k
            if self.empty or cls not in req.prompts or m.sum() < 30:
                continue
            mid = len(objs) + 1
            out[m] = mid
            ys, xs = np.nonzero(m)
            objs.append(
                DetectedObject(
                    mask_id=mid,
                    perception_class=cls,
                    score=0.9,
                    box=[
                        float(xs.min()),
                        float(ys.min()),
                        float(xs.max() + 1),
                        float(ys.max() + 1),
                    ],
                )
            )
        li = image_msg(out, "mono16", stamp)
        dets = ObjectDetections(
            header=Header(stamp=stamp, frame_id=CAM_FRAME), objects=objs, label_image=li
        )
        return Detect.Response(success=True, message="", detections=dets)

    def _scene(self, req):
        sc, pub = self.w.scene, self.w.subs.get(P["scene_color_topic"])
        got = threading.Event()
        frames = []

        def on(msg):  # SAM 3's own subscription: the next frame
            frames.append(msg)
            got.set()

        self.w.sub(P["scene_color_topic"], on, None)
        ok = got.wait(2.0)
        self.w.subs[P["scene_color_topic"]].remove(on)
        if not ok:
            return Detect.Response(success=False, message="no image on the scene camera")
        stamp = frames[0].header.stamp
        time.sleep(self.delay)
        self.scene_calls = getattr(self, "scene_calls", 0) + 1
        roles = {
            P["front_fridge_prompt"]: "fridge",
            P["front_door_prompt"]: "door",
            P["front_interior_prompt"]: "interior",
        }
        found = sc.masks(self.w.sam_door_found)
        asked = [(p, roles[p]) for p in req.prompts if roles.get(p) in found]
        labels, objs = np.zeros((SH, SW), np.uint16), []
        order = sorted(range(len(asked)), key=lambda k: found[asked[k][1]][1])
        for k in order:  # lowest score first: the higher score owns the overlap
            labels[found[asked[k][1]][0]] = k + 1
        for k, (prompt, role) in enumerate(asked):
            m, score = found[role]
            ys, xs = np.nonzero(m)
            objs.append(
                DetectedObject(
                    mask_id=k + 1,
                    perception_class=prompt,
                    score=score,
                    box=[
                        float(xs.min()),
                        float(ys.min()),
                        float(xs.max() + 1),
                        float(ys.max() + 1),
                    ],
                )
            )
        li = scene_image(labels, "mono16", stamp)
        dets = ObjectDetections(
            header=Header(stamp=stamp, frame_id=SCENE_CAM), objects=objs, label_image=li
        )
        return Detect.Response(success=True, message="", detections=dets)


class FakeMib:
    IDLE, ENABLED, SHARED = (
        MibStatus.SYSTEM_STATE_IDLE,
        MibStatus.SYSTEM_STATE_ENABLED,
        MibStatus.SYSTEM_STATE_SHARED,
    )

    def __init__(self, world):
        self.w, self.state, self.log = (
            world,
            self.ENABLED,
            [],
        )  # (t, what, stick, stick last off centre)

    def _rec(self, what):
        x, y, off = self.w.pilot.now()
        self.log.append((time.monotonic(), what, (x, y), off))

    def tick(self):
        self.w.publish("/rammp/mib/status", MibStatus(system_state=self.state, error_message=""))

    def drive(self, cmd):
        self._rec(REQUEST_NAMES[cmd.request])
        if cmd.request == DriveCommand.REQUEST_SHARED and self.state in (self.IDLE, self.ENABLED):
            self.state = self.SHARED
        elif cmd.request == DriveCommand.REQUEST_DISABLE:
            self.state = self.IDLE
        elif cmd.request == DriveCommand.REQUEST_ENABLE and self.state == self.IDLE:
            self.state = self.ENABLED

    def lose(self):
        self._rec("lost (to IDLE)")
        self.state = self.IDLE

    def whats(self):
        out = []
        for _, w, _, _ in self.log:
            if not out or out[-1] != w:
                out.append(w)
        return out

    def enables(self):
        return [e for e in self.log if e[1] == "ENABLE"]


class FakeBase:
    """The engine's self.base (capability_engine/base.py) on the fake MIB and chair."""

    MODES = {
        "shared": (DriveCommand.REQUEST_SHARED, FakeMib.SHARED),
        "manual": (DriveCommand.REQUEST_ENABLE, FakeMib.ENABLED),
    }

    def __init__(self, world):
        self.w, self.mode, self.sent = world, None, False

    def request_mode(self, mode, profile=None):
        from capability_engine.base import BaseError

        self.w.ctx.checkpoint()
        request, target = self.MODES[mode]
        mib = self.w.mib
        if mib.state == FakeMib.SHARED and target != FakeMib.SHARED:
            mib.drive(DriveCommand(request=DriveCommand.REQUEST_DISABLE))
        if mib.state != target:
            mib.drive(DriveCommand(request=request))
        if mib.state != target:
            raise BaseError(f"the MIB did not enter {mode}")
        self.mode = target

    def send_twist(self, linear_x, angular_z, linear_y=0.0):
        from capability_engine.base import BaseError

        self.w.ctx.checkpoint()
        if self.mode is not None and self.w.mib.state != self.mode:
            raise BaseError("the MIB left SHARED")
        self._publish(linear_x, angular_z)

    def stop(self):
        self._publish(0.0, 0.0)

    def _publish(self, vx, wz):
        m = TwistSetpoint()
        m.twist.linear.x, m.twist.angular.z = float(vx), float(wz)
        self.w.chair.command(m)
        self.sent = True

    def end_action(self):
        if self.sent:
            self._publish(0.0, 0.0)
        if self.mode == FakeMib.SHARED and self.w.mib.state == FakeMib.SHARED:
            self.w.mib.drive(DriveCommand(request=DriveCommand.REQUEST_DISABLE))
        self.mode, self.sent = None, False


class Pilot:
    """The HMI joystick at 30 Hz. Remembers when the stick was last off centre."""

    def __init__(self, world):
        self.w, self.lock, self.x, self.y, self.off = world, threading.Lock(), 0.0, 0.0, -1e9

    def set(self, x, y):
        with self.lock:
            if math.hypot(self.x, self.y) > 0.01 or math.hypot(x, y) > 0.01:
                self.off = time.monotonic()
            self.x, self.y = x, y

    def now(self):
        with self.lock:
            return self.x, self.y, self.off

    def tick(self):
        x, y, _ = self.now()
        if math.hypot(x, y) > 0.01:
            with self.lock:
                self.off = time.monotonic()
        self.w.publish(JOY, XYTwist(x=x, y=y))

    def push(self, d, mag=0.9):
        self.set(*{"left": (-mag, 0), "right": (mag, 0), "up": (0, mag), "down": (0, -mag)}[d])

    def flick(self, d):
        self.push(d)
        time.sleep(0.15)
        self.set(0.0, 0.0)
        time.sleep(0.12)  # centred a few samples


class Ctx:
    def __init__(self):
        self.cancel = threading.Event()
        self.progress_log, self.panels, self.events = [], [], deque()
        self.overlays, self.overlay_times, self.visible = [], [], []

    def progress(self, phase, pct, message="", pausable=True):
        self.progress_log.append((time.monotonic(), phase, pct, message))

    def checkpoint(self):
        if self.cancel.is_set():
            raise Cancelled()

    def cancelled(self):
        return self.cancel.is_set()

    def update_user_panel(self, panel_json=None, objects=None, selected_instance_id=None):
        self.panels.append(panel_json)
        if panel_json and any(b.get("button_id") == "done" for b in panel_json.get("buttons", ())):
            self.events.append({"type": "button", "button_id": "done"})  # the pilot taps Done
        return True

    def poll_ui_event(self):
        try:
            return self.events.popleft()
        except IndexError:
            return None

    def publish_overlay_image(self, image):
        self.overlays.append(image)
        self.overlay_times.append(time.monotonic())
        return True

    def set_overlay_visible(self, visible):
        self.visible.append(visible)
        return True

    def button(self, b):
        self.events.append({"type": "button", "button_id": b})

    def panel_texts(self):
        return [
            re.sub(r"\s+", " ", re.sub(r"</?[^>]*>", " ", p.get("message", ""))).strip()
            for p in self.panels
            if p
        ]


class Pub:
    def __init__(self, topic, qos, sink=None):
        self.topic, self.qos, self.sink, self.msgs = topic, qos, sink, []

    def publish(self, msg):
        self.msgs.append(msg)
        if self.sink:
            self.sink(msg)


class World:
    def __init__(
        self, overrides=None, unreachable=(), sam_empty=False, door_found=True, face_frame=True
    ):
        global W
        W = self
        self.overrides = {**BASE, **(overrides or {})}
        self.subs, self.pubs, self.threads = {}, {}, []
        self.stop_ev = threading.Event()
        self.log, self.ctx, self.screens, self.drawn, self.front_tf_sent = Log(), Ctx(), [], [], 0
        self.lives = []  # pan_live: (the still's boxes, the live view) per frame drawn live
        self.arm = FakeArm(self, [scan_near_rule, *unreachable])
        self.tf, self.pilot, self.mib = FakeTF(self), Pilot(self), FakeMib(self)
        self.base = FakeBase(self)
        self.chair, self.streams = FakeChair(self), []
        self.camera, self.sam = Camera(self), FakeSam(self, sam_empty)
        self.scene, self.sam_door_found = SceneCam(self, face_frame), door_found
        self.rng = np.random.default_rng(7)
        self.engine, self.hidden = None, set()  # hidden: labels taken out of the fridge

    # the stubs' side
    def sub(self, topic, cb, qos):
        self.subs.setdefault(topic, []).append(cb)

    def publish(self, topic, msg):
        for cb in list(self.subs.get(topic, ())):
            cb(msg)

    def publisher(self, topic, qos):
        sink = {
            "/rammp/drive_command": self.mib.drive,
            "/base/setpoint/twist": self.chair.command,
        }.get(topic)
        self.pubs[topic] = Pub(topic, qos, sink)
        return self.pubs[topic]

    def client(self, srv_type, name):
        h = {
            P["sam3_service"]: self.sam.detect,
        }[name]
        return FakeClient(srv_type, name, h)

    def loop(self, hz, fn, name):
        def run():
            while not self.stop_ev.wait(1.0 / hz):
                try:
                    fn()
                except Exception as e:
                    LOOP_ERRORS.append(f"{name}: {e!r}")
                    self.log.error(f"fake loop {name}: {e!r}")

        th = threading.Thread(target=run, name=name, daemon=True)
        th.start()
        self.threads.append(th)

    def odom3d(self):
        c = FRIDGE_BOX_C + self.rng.normal(0, 0.004, 3)
        T = geo.invert_transform(T_S_SCENE) @ geo.make_transform(np.eye(3), c)
        o = DetectedObject(
            instance_id="fridge_1", perception_class="fridge", score=0.8, has_pose=True
        )
        o.pose.position.x, o.pose.position.y, o.pose.position.z = T[:3, 3]
        q = geo.matrix_to_quat(T[:3, :3])
        o.pose.orientation.x, o.pose.orientation.y, o.pose.orientation.z, o.pose.orientation.w = q
        o.size.x, o.size.y, o.size.z = FRIDGE_D, FRIDGE_W, FRIDGE_H
        lo, hi = box(c, (FRIDGE_D, FRIDGE_W, FRIDGE_H))
        o.box = scene_box_2d(lo, hi)
        self.publish(
            P["front_detections_topic"],
            ObjectDetections(
                header=Header(stamp=Clock().now().to_msg(), frame_id=SCENE_CAM), objects=[o]
            ),
        )

    def start(self):
        for hz, fn, n in (
            (CAMERA_HZ, self.camera.tick, "camera"),
            (MIB_HZ, self.mib.tick, "mib"),
            (10, self.odom3d, "odom3d"),
            (30, self.scene.tick, "scene"),
            (30, self.pilot.tick, "pilot"),
            (50, self.chair.tick, "chair"),
        ):
            self.loop(hz, fn, n)

    def stop(self):
        self.stop_ev.set()
        for th in self.threads:
            th.join(timeout=1.0)

    # the script's side
    def screen(self):
        return self.screens[-1][1] if self.screens else None

    def wait(self, pred, what, timeout=8.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if pred():
                return
            time.sleep(0.02)
        raise TimeoutError(f"timed out waiting for {what}")

    def choosing(self, pred=lambda s: True, what="a row shown"):
        self.wait(
            lambda: (s := self.screen()) is not None and s.phase == "choosing" and pred(s), what
        )
        return self.screen()

    def step(self, d):
        before = self.screen().selected
        self.pilot.flick(d)
        s = self.choosing(lambda s: s.selected != before, f"the selection to move {d}")
        return name_of(s), s


_orig_set = shelf_io.ShelfFeed.set


def _recording_set(self, screen):
    if not W.screens or W.screens[-1][1] != screen:
        W.screens.append((time.monotonic(), screen))
    _orig_set(self, screen)


shelf_io.ShelfFeed.set = _recording_set
_orig_render = shelf_io.annotate.render


def _recording_render(image, overlay, *, bgr, **kw):  # what the feed drew, by the frame's stamp
    W.drawn.append(overlay)
    return _orig_render(image, overlay, bgr=bgr, **kw)


shelf_io.annotate.render = _recording_render
_orig_frame = shelf_io.ShelfFeed.frame


def _recording_frame(self, image, info, screen, times=None):
    n = len(W.drawn)
    out = _orig_frame(self, image, info, screen, times)
    if len(W.drawn) > n:
        W.drawn[-1] = (Time.from_msg(image.header.stamp).nanoseconds, W.drawn[-1])
    return out


shelf_io.ShelfFeed.frame = _recording_frame
_orig_live = shelf_io.ShelfFeed.live


def _recording_live(self, info, screen):
    got, why = _orig_live(self, info, screen)
    if got is not None:
        W.lives.append(
            (
                pan.boxes_on(screen.still, screen.items, self._front),
                got[3],
                {i.item_id: i.box for i in screen.items},
            )
        )
    return got, why


shelf_io.ShelfFeed.live = _recording_live


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def mask_boxes(labels):
    out = {}
    for k in np.unique(labels):
        if k:
            ys, xs = np.nonzero(labels == k)
            out[int(k)] = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    return out


def scan_near_rule(cam):  # cuRobo can't place the camera 0.1 m from the front: the scan takes 0.2 m
    return abs(cam[0] - (FRONT_X - 0.1)) < 0.004


def name_of_item(item):
    n = min(TRUE_CENTRE, key=lambda k: np.linalg.norm(TRUE_CENTRE[k] - np.asarray(item.center)))
    return n


def name_of(screen):
    return name_of_item(next(i for i in screen.items if i.item_id == screen.selected))


# ------------------------------------------------------------------ running and checking

FAILS, LOOP_ERRORS, T_START = [], [], time.monotonic()


def check(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(label)
    return ok


def session(world, script, timeout=25.0):
    """Construct the capability in `world`, run execute() in a thread while `script(world)` plays
    the pilot. Returns (result or None, exception or None, script exception or None)."""
    cap = node.Capability()
    world.start()
    got = {}

    def run():
        try:
            got["out"] = cap.execute(node.LOOK, {}, world.ctx)
        except BaseException as e:
            got["exc"] = e
        finally:
            world.base.end_action()  # the engine's, after every action

    th = threading.Thread(target=run, name="execute", daemon=True)
    th.start()
    script_exc = None
    try:
        script(world)
    except Exception as e:
        script_exc = e
        world.ctx.cancel.set()  # unstick the run
    th.join(timeout)
    if th.is_alive():
        got["exc"] = TimeoutError("execute() did not return")
        world.ctx.cancel.set()
        th.join(3)
    world.stop()
    if (script_exc or got.get("exc")) and VERBOSE:
        print(f"    script: {script_exc!r}, execute: {got.get('exc')!r}")
    return got.get("out"), got.get("exc"), script_exc


def common(world, label, out, exc, sx, ended=None):
    if sx is not None or (ended and (out is None or out.get("ended") != ended)):
        tail = "; ".join(m for _, lvl, m in world.log.lines[-6:] if lvl in "WE")
        check(
            f"{label}: ran",
            False,
            f"script {sx!r}, execute {exc!r}, out {out and out.get('ended')}; log: {tail}",
        )
        return False
    return True


def progress_gap(world):
    t = [p[0] for p in world.ctx.progress_log]
    return max(np.diff(t)) if len(t) > 1 else 0.0


def shown(world, pattern):
    return any(re.search(pattern, s.message or "") for _, s in world.screens)


def enable_ok(world, label):
    en, presets = world.mib.enables(), world.arm.presets()
    ok = bool(en) and bool(presets) and en[0][0] > presets[-1][2]
    gap = en[0][0] - en[0][3] if en else float("nan")
    centred = en and math.hypot(*en[0][2]) < 0.01
    when = (
        f"ENABLE {gap:.2f} s after the stick was let go" if gap < 1e6 else "the stick never moved"
    )
    check(
        f"{label}: home preset, then ENABLE once the stick was centred {P['centred_s']} s",
        ok and centred and gap >= P["centred_s"] - 0.02,
        f"MIB {' > '.join(world.mib.whats())}; {when}",
    )


# 1 ---------------------------------------------------------------------------------------------


def c1():
    bad = node._problems(dict(P))
    check("1 _problems(PARAMS) == []", bad == [], "; ".join(bad))


# 2 ---------------------------------------------------------------------------------------------


NO_OVERVIEW = {"scan_overview_standoffs_m": [0.1]}  # too close for an overview: a view per height


def c2(mode, live=True):
    pan = mode == "pan"
    w = World({"row_views": mode, "pan_live": live, **({} if pan else NO_OVERVIEW)})
    trail = {}

    def script(w):
        s = w.choosing(what="the first row")
        trail["first"] = ([name_of_item(i) for i in s.items], s.title, name_of(s), w.screens[-1][0])
        trail["moves_at_first"] = len([e for e in w.arm.events if e[0] == "execute"])
        trail["overlays_at_first"] = len(w.ctx.overlay_times)
        seq = [name_of(s)]
        titles = {s.title}
        for d in ("up", "left", "right", "right", "down", "up", "right"):
            n, s = w.step(d)
            seq.append(n)
            titles.add(s.title)
        trail["seq"], trail["titles"] = seq, titles
        trail["found"] = {
            name_of_item(i): float(
                np.linalg.norm(TRUE_CENTRE[name_of_item(i)] - np.asarray(i.center))
            )
            for _, sc in w.screens
            for i in sc.items
        }
        trail["moves_before_grab"] = len([e for e in w.arm.events if e[0] == "execute"])
        trail["overlay_times"] = list(w.ctx.overlay_times[trail["overlays_at_first"] :])
        drawn = [d for d in list(w.drawn) if isinstance(d, tuple)]  # the newest: mid-frame
        trail["crops"] = [(ov.crop, ov.boxes) for _, ov in drawn if ov.crop]
        time.sleep(0.3)
        w.ctx.button("grab")

    out, exc, sx = session(w, script)
    L = f"2 full session ({mode}{'' if live else ', the stored scan image'})"
    if not common(w, L, out, exc, sx, "grab"):
        return
    found = trail["found"]
    check(
        f"{L}: scan found 4 items, the door-bin can filtered",
        w.log.has(r"scan found 4 item")
        and w.log.has(r"door's bins")
        and set(found) == {"fc_left", "fc_mid", "can", "cup"},
    )
    if pan:
        check(
            f"{L}: one overview, one SAM 3 detect for the whole scan, no re-detect",
            w.log.has(r"the overview: \d item") and w.sam.calls == 1,
            f"{w.sam.calls} SAM 3 calls",
        )
    else:
        check(
            f"{L}: no overview fits: one view per height; the cup's top seen cut over the shelf "
            f"from scan view 1 is the cup, not a second one",
            w.log.has("no overview") and w.log.has(r"cup .*, cut by the image's edge, is the cup"),
        )
    check(
        f"{L}: placed within 3 cm",
        max(found.values()) < 0.03,
        ", ".join(f"{k} {v * 100:.1f}" for k, v in found.items()),
    )
    check(
        f"{L}: 2 rows, the first shown is the one closest to the arm (the cup's)",
        trail["first"][0] == ["cup"] and out["rows"] == 2 and out["items"] == 4,
        f"{trail['first'][:2]}",
    )
    check(
        f"{L}: the scan's start unwound out of the limit margin first",
        w.log.has("turning arm_joint_4")
        and any(e[0] == "execute" and e[1] == 26 for e in w.arm.events),
    )
    expect = ["cup", "fc_mid", "fc_left", "fc_mid", "can", "cup", "fc_mid", "can"]
    check(
        f"{L}: flicked through every item and both rows",
        trail["seq"] == expect and len(trail["titles"]) == 2,
        " > ".join(trail["seq"]),
    )
    if pan:
        check(
            f"{L}: no arm move while choosing; a row change is instant (R1)",
            trail["moves_before_grab"] == trail["moves_at_first"]
            and len(out["row_moves"]) == 3
            and max(out["row_moves"]) < 0.1,
            f"row changes {out['row_moves']} s after the flick",
        )
        crops = trail["crops"]
        check(
            f"{L}: the feed pans: the scan image cropped, the crop following the selection",
            len({c for c, _ in crops}) >= 4 and all(any(b.selected for b in bx) for _, bx in crops),
            f"{len({c for c, _ in crops})} different crops",
        )
        lives = list(w.lives)
        off = [
            float(np.max(np.abs(np.subtract(v.boxes[i], b))))
            for still_boxes, v, _ in lives
            for i, b in still_boxes.items()
            if b is not None and v.boxes.get(i) is not None
        ]
        # the detections' own 2D boxes on the scan image (SAM 3's masks): the 3D box's
        # projection also spans the item's depth, so it is a little larger
        det = [
            float(np.max(np.abs(np.subtract(v.boxes[i], b))))
            for _, v, dets in lives
            for i, b in dets.items()
            if v.boxes.get(i) is not None
        ]
        if live:  # the arm still while choosing: the live boxes are the scan image's
            check(
                f"{L}: pan_live: the live frame drawn, its boxes reprojected within 2 px of the "
                f"scan image's (the camera where it was taken)",
                len(lives) > 10 and off and max(off) < 2.0,
                f"{len(lives)} live frames, boxes off by {max(off or [0]):.2f} px at most; "
                f"from the detections' 2D boxes {np.median(det or [0]):.1f} px median, "
                f"{max(det or [0]):.1f} max (of {CW}x{CH})",
            )
        else:
            check(f"{L}: pan_live off: no live frame drawn", not lives, f"{len(lives)} live")
        ot = trail["overlay_times"]
        rate = (len(ot) - 1) / (ot[-1] - ot[0]) if len(ot) > 2 else 0.0
        check(
            f"{L}: the feed at >= 10 Hz while choosing (ui_overlay_hz {P['ui_overlay_hz']:g})",
            rate >= 9.8,
            f"{rate:.1f} Hz over {len(ot)} frames",
        )
    else:
        check(
            f"{L}: every row move ran a plan made right after the scan (R1)",
            len(out["row_moves"]) == 3 and not w.log.has("planned now"),
            f"row moves {out['row_moves']} s after the flick",
        )
    sel = out.get("selected_item", {})
    check(
        f"{L}: Grab ended it with the can",
        out["ended"] == "grab"
        and sel.get("cls") == "can"
        and name_of_item(Obj(center=sel["center"])) == "can",
        f"{sel.get('item_id')} at {sel.get('center')}",
    )
    pub = w.pubs.get("~/selected_item")
    msg = pub.msgs[-1] if pub and pub.msgs else None
    check(
        f"{L}: ~/selected_item latched with that item",
        msg is not None
        and pub.qos.get("durability") == "transient_local"
        and msg.objects[0].perception_class == "can"
        and msg.objects[0].instance_id == sel.get("item_id")
        and msg.header.frame_id == "arm_mount",
    )
    check(
        f"{L}: base released to IDLE, no ENABLE",
        w.mib.whats()[:2] == ["SHARED", "DISABLE"]
        and not w.mib.enables()
        and w.mib.state == FakeMib.IDLE,
        " > ".join(w.mib.whats()),
    )
    kinds = w.arm.kinds()
    obs = [e for e in w.arm.events if e[0] == "obstacles"]
    check(
        f"{L}: fridge boxes set before the first plan, cleared ([]) at the end",
        kinds.index("obstacles") < kinds.index("plan_pose")
        and obs[-1][1] == []
        and obs[-1][2] is True
        and len(obs[0][1]) == 10,
        f"{len(obs)} set_obstacles calls",
    )
    raw = dict(w.camera.raw)
    imgs = w.ctx.overlays
    annotated = sum(
        1
        for m in imgs
        if raw.get(Time.from_msg(m.header.stamp).nanoseconds, (m.data,))[0] != m.data
    )
    fh, fw = shelf_io.annotate.frame_size(
        CH, CW, P["ui_overlay_aspect"], P["ui_overlay_height_px"]
    )  # RammpUI's square panel
    check(
        f"{L}: annotated feed frames (rgb8, {fw}x{fh}, from {CW}x{CH})",
        imgs
        and all(m.encoding == "rgb8" and (m.width, m.height) == (fw, fh) for m in imgs)
        and annotated > 5
        and w.ctx.visible[:1] == [True]
        and w.ctx.visible[-1] is False,
        f"{len(imgs)} frames, {annotated} drawn on",
    )
    ious = []
    for t, ov in [d for d in w.drawn if isinstance(d, tuple)]:
        if t in raw:
            truth = mask_boxes(raw[t][1]).values()
            ious += [
                max((iou(b.xyxy, tb) for tb in truth), default=0.0)
                for b in ov.boxes
                if b.xyxy[0] >= 0 and b.xyxy[1] >= 0 and b.xyxy[2] <= CW and b.xyxy[3] <= CH
            ]
    check(
        f"{L}: the feed's boxes sit on the items (IoU with the true masks)",
        ious and min(ious) > 0.4,
        f"{len(ious)} boxes, IoU min {min(ious or [0]):.2f}, median {np.median(ious or [0]):.2f}",
    )
    cam = w.arm.camera_at()
    c, s = TRUE_CENTRE["can"], ITEMS[2][3]
    want = np.array([c[0] - s[0] / 2 - P["grab_standoff_m"], c[1], c[2]])
    err = float(np.linalg.norm(cam[:3, 3] - want))
    rot = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(LEVEL.T @ cam[:3, :3]) - 1) / 2))))
    wb, can_box = (
        out["grab"]["wrist_box"],
        mask_boxes(render(cam)[2]).get(3),
    )  # the camera may not tick after the move
    check(
        f"{L}: grab pose: camera level, centred on the can, grab_standoff_m from its face; wrist_box on it",
        err < 0.02 and rot < 1.0 and wb and can_box and iou(wb, can_box) > 0.4,
        f"{err * 100:.1f} cm, {rot:.2f} deg off; wrist_box IoU {iou(wb, can_box) if wb and can_box else 0:.2f}",
    )
    bars = [[b["button_id"] for b in p.get("buttons", ())] for p in w.ctx.panels if p]
    check(
        f"{L}: the panel offers Grab, Exit and Stop; Stop on every panel",
        ["grab", "exit", "stop"] in bars and all("stop" in b or b == ["done"] for b in bars),
    )
    if not pan:
        check(
            f"{L}: each row reached re-detected, nothing dropped",
            w.sam.calls >= 2 + 4 and not w.log.has("not seen again"),
            f"{w.sam.calls} SAM 3 calls",
        )
    gap = progress_gap(w)
    check(
        f"{L}: progress at least every progress_period_s ({FAST['progress_period_s']} s) + 0.6 s",
        gap <= FAST["progress_period_s"] + 0.6,
        f"largest gap {gap:.2f} s",
    )
    check(
        f"{L}: first row within R2's 10 s",
        out["first_row_s"] is not None and out["first_row_s"] < 10,
        f"scan {out['scan_s']} s, first row {out['first_row_s']} s, row moves {out['row_moves']} s",
    )


# 3 ---------------------------------------------------------------------------------------------


def c3(edge):
    w = World()

    def script(w):
        w.choosing(what="the first row")
        if edge == "up":
            w.step("up")
        w.pilot.push(edge)
        w.wait(lambda: w.screen().phase in ("exiting", "let_go"), "the exit")
        w.wait(lambda: w.screen().phase == "let_go", "the let-go message")
        time.sleep(0.3)  # still held past the arm getting home
        w.pilot.set(0.0, 0.0)

    out, exc, sx = session(w, script)
    L = f"3 exit by holding {edge}"
    if not common(w, L, out, exc, sx, "exit"):
        return
    cd = [s.countdown for _, s in w.screens if s.countdown]
    check(
        f"{L}: countdown shown, ended=exit why=edge_{edge}",
        out["why"] == f"edge_{edge}" and cd and cd[-1][0] == edge and out["driving"] == "enabled",
        f"countdown to {max(c[1] for c in cd):.2f}" if cd else "no countdown",
    )
    check(f"{L}: 'Let go of the joystick to drive' while held", shown(w, re.escape(LET_GO_TEXT)))
    # the published frames (what the UI shows): the countdown's red fill grows in the info band
    reds = []
    for m in w.ctx.overlays:
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3).astype(int)
        band = a[m.height - max(2, int(m.height * 0.06)) :]  # inside the info band only
        fill = np.array((0xF4, 0xB2, 0x31))  # RammpUI's yellow
        reds.append(int(np.sum(np.all(np.abs(band - fill) < 3, axis=-1))))
    lit = [r for r in reds if r > 0]
    check(
        f"{L}: the exit countdown is seen growing in the published frames' info band",
        len(lit) >= 3 and lit[-1] > lit[0],
        f"{len(lit)} of {len(reds)} frames lit, red px {lit[:1]} -> {lit[-1:]}",
    )
    enable_ok(w, L)


# 4 ---------------------------------------------------------------------------------------------


def c4():
    w = World()

    def script(w):
        w.choosing(what="the first row")
        w.ctx.button("exit")

    out, exc, sx = session(w, script)
    L = "4 Exit button"
    if not common(w, L, out, exc, sx, "exit"):
        return
    check(f"{L}: ended=exit why=exit_button", out["why"] == "exit_button")
    enable_ok(w, L)


# 5 ---------------------------------------------------------------------------------------------


def c5():
    w = World()

    def script(w):
        w.choosing(what="the first row")
        w.step("up")
        w.pilot.flick("left")
        w.ctx.button("stop")

    out, exc, sx = session(w, script)
    L = "5 Stop mid-navigation"
    if sx is not None:
        common(w, L, out, exc, sx)
        return
    check(f"{L}: Cancelled propagates from execute()", isinstance(exc, Cancelled), repr(exc))
    check(
        f"{L}: no home move, base released to IDLE, no ENABLE",
        not w.arm.presets()
        and "DISABLE" in w.mib.whats()
        and not w.mib.enables()
        and w.mib.state == FakeMib.IDLE,
        " > ".join(w.mib.whats()),
    )
    check(
        f"{L}: the Stopped notice",
        any(STOPPED_MESSAGE.split(".")[0] in t for t in w.ctx.panel_texts())
        and w.ctx.progress_log[-1][1] == "stopped",
    )
    check(
        f"{L}: fridge boxes cleared",
        w.arm.events[-1][0] == "obstacles" and w.arm.events[-1][1] == [],
    )


# 6 ---------------------------------------------------------------------------------------------


def c6():
    w = World()

    def script(w):
        w.choosing(what="the first row")
        w.mib.lose()

    out, exc, sx = session(w, script)
    L = "6 base lost mid-run"
    if sx is not None:
        common(w, L, out, exc, sx)
        return
    check(
        f"{L}: EngineError base_not_shared",
        isinstance(exc, EngineError) and exc.error_code == "base_not_shared",
        str(exc),
    )
    check(
        f"{L}: arm holds (no home), no ENABLE",
        not w.arm.presets() and not w.mib.enables(),
        " > ".join(w.mib.whats()),
    )
    check(f"{L}: failure notice", any(p and p.get("style") == "error" for p in w.ctx.panels))


# 7 ---------------------------------------------------------------------------------------------


def c7():
    w = World(sam_empty=True)
    out, exc, sx = session(w, lambda w: None)
    L = "7 nothing found"
    if not common(w, L, out, exc, sx, "exit"):
        return
    check(
        f"{L}: '{NOTHING}' on the feed and the panel, ended=exit why=nothing_found",
        out["why"] == "nothing_found"
        and shown(w, NOTHING)
        and any(NOTHING in t for t in w.ctx.panel_texts()),
    )
    enable_ok(w, L)


# 8 ---------------------------------------------------------------------------------------------


def c8():  # (a) only: a pan plans no row views
    w = World({"row_views": "move"}, unreachable=[lambda cam: cam[2] < 0.42 and cam[0] > 0.45])
    trail = {}

    def script(w):
        s = w.choosing(what="the first row")
        trail["first"] = (s.title, sorted(name_of_item(i) for i in s.items), s.message)
        for d in ("down", "up"):  # no row that way: a countdown, let go before it ends
            w.pilot.push(d)
            w.wait(lambda: (w.screen().countdown or ("",))[0] == d, f"the {d} countdown")
            w.pilot.set(0.0, 0.0)
            w.choosing(lambda s: s.countdown is None, "the countdown cancelled")
        n, s = w.step("left")
        trail["titles"] = {sc.title for _, sc in w.screens if sc.title}
        time.sleep(0.2)
        w.publish("~/ui_button", String(data="grab"))

    out, exc, sx = session(w, script)
    L = "8 one row unreachable"
    if not common(w, L, out, exc, sx, "grab"):
        return
    note = shown(w, "Can't reach the bottom row")
    check(
        f"{L}: the bottom row skipped with a note",
        out["dropped"] == ["bottom"] and out["rows"] == 1 and note,
        f"dropped {out['dropped']}, first row {trail['first']}, note on the feed: {note}",
    )
    check(
        f"{L}: navigation only in the top row",
        trail["titles"] == {"Row 1 of 1"} and trail["first"][1] == ["can", "fc_left", "fc_mid"],
    )
    check(
        f"{L}: ~/ui_button grab",
        out["ended"] == "grab" and out["selected_item"]["cls"] == "food container",
    )


# 9 ---------------------------------------------------------------------------------------------


def c9():
    # also with the demo's defaults: the look-at scan and pan_twitch (on by default): no twitch
    for extra in ({}, {"scan_mode": "lookat", "grab_execute": False}):
        w = World({"allow_execute": False, **extra})
        out, exc, sx = session(w, lambda w: None)
        L = "9 allow_execute false" + (
            f", scan_mode lookat, pan_twitch {w.engine.fpm_cfg['pan_twitch']}" if extra else ""
        )
        check(
            f"{L}: refused with execution_disabled",
            isinstance(exc, EngineError) and exc.error_code == "execution_disabled",
            repr(exc),
        )
        check(
            f"{L}: nothing moved (no scan, no twitch), the base untouched",
            not w.arm.events and not w.mib.log and (not extra or w.engine.fpm_cfg["pan_twitch"]),
        )
    av = w.engine.availability(
        "fridge_1", {"objects": {"fridge_1": {"perception_class": "fridge"}}}
    )
    check(
        f"{L}: availability() unavailable, with the reason",
        av and all(not a.available and a.reason == node.DISABLED_REASON for a in av),
    )


# 13 --------------------------------------------------------------------------------------------


def c13():
    """The twin's first cancel session (12-08): SAM 3 answered late and no colour frame within
    0.1 s of its frame reached the node: both rows had no scan image and the run ended
    "unreachable". Here SAM 3 takes 0.2 s and its frame and one either side are not received."""
    w = World(LOOKAT)
    w.sam.delay, w.sam.color_gap = 0.2, True

    def script(w):
        w.choosing(what="the first row")
        time.sleep(0.3)
        w.ctx.button("exit")

    out, exc, sx = session(w, script)
    L = "13 SAM 3 0.2 s late, its colour frame not received"
    if not common(w, L, out, exc, sx, "exit"):
        return
    check(
        f"{L}: every row shown in the nearest colour frame, the gap logged",
        not w.log.has("no scan image") and w.log.has(r"the scan image is the nearest, [+-]\d+ ms"),
        "; ".join(m[2] for m in w.log.lines if "scan image" in m[2])[:300],
    )
    check(f"{L}: the depth pairing logged", w.log.has(r"depth frame\(s\) paired with SAM 3's"))


# 10 (extra, the spec's edge case) ----------------------------------------------------------------


def c10():  # (a) only: a pan re-detects nothing (the arm has not moved since the scan)
    w = World({"row_views": "move"})
    label = {n: k for k, (n, _, _, _) in enumerate(ITEMS, start=1)}
    trail = {}

    def script(w):
        w.choosing(what="the first row")
        w.hidden.add(label["fc_mid"])  # taken out while the cup row is shown
        w.pilot.flick("up")  # the top row, onto fc_mid (nearest across); its re-detect misses it
        s = w.choosing(lambda s: len(s.items) == 2, "fc_mid dropped")
        trail["top"] = (name_of(s), sorted(name_of_item(i) for i in s.items))
        w.hidden.add(label["cup"])
        w.pilot.flick("down")  # the cup row: its re-detect misses the cup, the row disappears
        s = w.choosing(lambda s: s.title == "Row 1 of 1", "the cup row gone")
        trail["after"] = (name_of(s), s.title)
        time.sleep(0.2)
        w.ctx.button("exit")

    out, exc, sx = session(w, script)
    L = "10 re-detect drops a missing item / an emptied row"
    if not common(w, L, out, exc, sx, "exit"):
        return
    check(
        f"{L}: fc_mid dropped, its right neighbour selected",
        trail["top"] == ("can", ["can", "fc_left"]),
        f"{trail['top']}",
    )
    check(
        f"{L}: the cup's row disappeared, the top row shown again",
        trail["after"][1] == "Row 1 of 1"
        and out["rows"] == 1
        and out["items"] == 2
        and out["why"] == "exit_button",
        f"{trail['after']}",
    )


# 11 --------------------------------------------------------------------------------------------


LOOKAT = {"scan_mode": "lookat", "grab_execute": False, "grab_mode": "view"}


def c11(button):
    """The default scan (scan_mode "lookat", grab_execute false): the camera turns where it is to
    look at the fridge, one SAM 3 detect, no arm move while choosing; Grab plans only; Exit runs
    the look-at back."""
    w = World(LOOKAT)
    speed = 0.3 * P["lookat_speed"]  # rammp_arm.GO_TO_SPEED_SCALE in the fakes x lookat_speed
    seen = {}

    def script(w):
        w.choosing(what="the first row")
        seen["executes"] = [e for e in w.arm.events if e[0] == "execute"]
        seen["cam"] = w.arm.camera_at()
        time.sleep(0.3)
        w.ctx.button(button)

    out, exc, sx = session(w, script)
    L = f"11 look-at scan, {button}"
    if not common(w, L, out, exc, sx, "grab" if button == "grab" else "exit"):
        return
    looks = [e for e in seen["executes"] if abs(e[2] - speed) < 1e-9]
    check(
        f"{L}: one look-at move before choosing (at lookat_speed), one SAM 3 detect",
        len(looks) == 1 and w.sam.calls == 1,
        f"{len(seen['executes'])} executes ({len(looks)} at {speed:g}), {w.sam.calls} SAM 3 calls",
    )
    target = np.asarray(out["front"]["origin"], float)
    cam = seen["cam"]
    d = (target - cam[:3, 3]) / np.linalg.norm(target - cam[:3, 3])
    off = math.degrees(math.acos(min(1.0, float(cam[:3, 2] @ d))))
    check(
        f"{L}: the optical axis on the held front's centre, image upright",
        off < 0.5 and abs(cam[:3, 0][2]) < 1e-6 and cam[:3, 1][2] < 0,
        f"{off:.2f} deg off",
    )
    after = [e for e in w.arm.events if e[0] == "execute"][len(seen["executes"]) :]
    if button == "grab":
        check(
            f"{L}: Grab planned, the arm not moved, the panel says so",
            not after
            and out["grab"]["executed"] is False
            and not w.arm.presets()
            and shown(w, re.escape("Grab planned")),
            f"{len(after)} executes after choosing; executed={out['grab'].get('executed')}",
        )
    else:
        check(
            # the fake arm starts away from presets.home (HOME_Q, unwound): on to the preset
            f"{L}: home is the look-at in reverse, then the home preset (started away from home)",
            len(after) == 1
            and abs(after[0][2] - speed) < 1e-9
            and [p[1] for p in w.arm.presets()] == [P["home_preset"]],
            f"{len(after)} executes after choosing, presets {w.arm.presets()}",
        )


# the grab (shelf_grab: #142 / #146 as libraries, not here) reaches 0.75 m: the cup needs a trim
APPROACH = {
    **LOOKAT,
    "grab_execute": True,
    "approach_enabled": True,
    "approach_chair": True,
    "grab_mode": "grasp",
    "grab_reach_max_m": 0.75,
    "home_joints_rad": [float(v) for v in APPROACH_HOME_Q],
}


def fake_grab_selected(item, *, front, cfg, arm, ctx, log, world, execute, above, base_ok):
    """shelf_grab.grab_selected's stand-in: records what it was given, lifts the tool 3 cm."""
    arm = getattr(arm, "_arm", arm)  # the fake arm under the approach's GuardedArm
    W.grabbed = (item, front)
    W.trajs_at_grab, W.events_at_grab = len(arm.trajs), len(arm.events)
    G = arm.tool_at().copy()
    G[2, 3] += 0.03
    arm._move(G, arm.raw_joints())
    return {"route": "can", "executed": True, "lifted_m": 0.03}


P_APPROACH_START_OUT = 0.15  # approach_start_out_m's default
GRAB_IN, GRAB_PUSH, GRAB_RAISE = 0.12, 0.06, 0.03  # fake_grab_steps' legs (m)


def fake_grab_steps(item, *, front, cfg, arm, ctx, log, world, execute, above, base_ok):
    """shelf_grab.grab_selected's stand-in with #142's shape, in steps a 50 Hz recorder sees: the
    move to the pre-grasp (GRAB_IN along +x, into the fridge), the push (GRAB_PUSH), the close
    (0.5 s still), the raise (GRAB_RAISE up). The joints on the fake chain (FakeStream's)."""
    arm = getattr(arm, "_arm", arm)  # the fake arm under the approach's GuardedArm
    W.grabbed = (item, front)
    W.grab_poses = []
    W.grab_R = arm.tool_at()[:3, :3].copy()
    W.trajs_at_grab, W.events_at_grab = len(arm.trajs), len(arm.events)
    arm.chain = (arm.raw_joints(), arm.tool_at().copy())  # the grab's moves decode from here

    def go(dx, dz, n):
        for _ in range(n):
            if W.ctx.cancel.is_set():
                raise Cancelled()
            G = arm.tool_at().copy()
            G[0, 3] += dx / n
            G[2, 3] += dz / n
            q = arm.raw_joints()
            q[[1, 5]] += [dx / n, dz / n]
            with arm.lock:
                arm.hist.append((time.monotonic_ns(), G))
                arm.q = q
            arm.poses[arm.key(q)] = G
            W.grab_poses.append(G[:3, 3].copy())
            time.sleep(0.03)

    time.sleep(0.1)  # the gripper opening
    go(GRAB_IN, 0.0, 8)
    time.sleep(0.1)
    if W.stop_push:  # grab_container's push force stop, 3 / 4 of the way: GrabFailed, holding
        go(GRAB_PUSH * 0.75, 0.0, 3)
        from fridge_peering_mode import shelf_grab

        raise shelf_grab.GrabFailed("push: a force of 12.2 N -- HOLDING HERE")
    go(GRAB_PUSH, 0.0, 4)
    time.sleep(0.5)  # the close
    go(0.0, GRAB_RAISE, 6)
    time.sleep(0.1)
    return {"route": "can", "executed": True, "lifted_m": GRAB_RAISE}


class FakeLevel:
    """level.Level's local IK and camera poses on the fake arm (it has no chain): goal() makes
    new joints near the seed (J1 0.01 rad further each time) and registers the pose with the
    fake arm; cameras() reads registered poses (home: HOME_G at home_joints_rad), else the tool
    where it is; nothing in the fridge is hit. The guarded look-at, the approach's aim, its
    planned intermediate and the carry use it."""

    def __init__(self, arm, home):
        self.arm, self.home, self.k = arm, np.asarray(home, float), 0

    def goal(self, T_S_cam, q_seed):
        self.k += 1
        q = np.asarray(q_seed, float).copy()
        q[0] += 0.01 * self.k
        self.arm.poses[self.arm.key(q)] = np.asarray(T_S_cam, float) @ T_CAM_G
        return q, ""

    def cameras(self, qs):
        out = []
        for q in np.atleast_2d(np.asarray(qs, float)):
            T = HOME_G if np.allclose(q, self.home) else self.arm.pose_of(q)
            out.append((self.arm.tool_at() if T is None else T) @ geo.invert_transform(T_CAM_G))
        return np.asarray(out)

    def level(self, plan, boxes=(), speed_scale=1.0):
        from fridge_peering_mode import level as lvl

        return lvl.Levelled(plan, (0.0, 0.0), (0.0, 0.0), "the fake arm")

    def blocked(self, qs, boxes):
        return ""


def with_fake_level(init):
    """ApproachViews.__init__ with a FakeLevel on the views (they have no arm chain): the guarded
    session's look-at plans to its local goal from the start."""

    def run(self, views, *a, **k):
        if getattr(views, "_level", None) is None:
            views._level = FakeLevel(views._arm, views.home_joints)
        return init(self, views, *a, **k)

    run.real = init
    return run


def fake_refine(views, item):
    """arm_views' refine_item stand-in (the grab agent's last look): records the item it got."""
    W.refined = item
    return None if W.refuse_refine else item


def c12(how):
    """Approach (approach_enabled): Grab moves the gripper by itself straight from the look-at
    toward the item, to the intermediate in front of the fridge, as one joint trajectory of the
    joints the corridor checked; then the stick drives the chair
    (forward / back) with the arm riding along, its joints held (chair 12-08). Then Grab when ready ("grab": the
    last look, the grab, the retreat), the last look refusing ("refine": the chair home, the arm
    back, choosing again), held sideways ("exit": the chair home by itself, the arm back, shelf
    view's exit), or pulled all the way back ("back": choosing again, then Exit)."""
    from fridge_peering_mode import arm_views, shelf_grab
    from fridge_peering_mode import base_follow as bf

    if not hasattr(bf.ApproachViews.__init__, "real"):
        bf.ApproachViews.__init__ = with_fake_level(bf.ApproachViews.__init__)
    # the grab with the chair: the tool into the fridge and up (the back-out has to bring it out)
    steps = how in ("arm", "stop", "grab")
    shelf_grab.grab_selected = fake_grab_steps if steps else fake_grab_selected
    arm_views._ArmMoves.refine_item = fake_refine
    FakeSim.sims, FakeSim.fail_first, FakeSim.fail_sim = 0, how == "planned", None
    arm_only = {"approach_chair": False, "grab_reach_max_m": 0.90} if how in ("arm", "stop") else {}
    w = World({**APPROACH, **arm_only})
    FakeSim.arm, FakeSim.solved = w.arm, []
    w.grabbed = w.refined = None
    w.refuse_refine = how == "refine"
    w.stop_push = how == "stop"
    seen = {}

    def phase():
        s = w.screen()
        return s.phase if s is not None else ""

    def chair_phase():
        s = w.screen()
        return s is not None and "drive up" in (s.title or "")

    def titled(text):
        s = w.screen()
        return s is not None and text in (s.title or "")

    def back_on_the_stick(until, what):
        """The chair backs only on the stick: still while it is centred, then pulled back."""
        w.wait(lambda: titled("backing out"), "the back-out on the stick", timeout=30.0)
        w.pilot.set(0.0, 0.0)
        x0 = w.chair.x
        time.sleep(0.6)
        seen["still"] = abs(w.chair.x - x0)
        w.pilot.set(0.0, -0.9)
        w.wait(until, what, timeout=30.0)

    def riding(key):
        """Where the tool is (the arm's frame and the room) and the arm's events so far."""
        T = w.arm.tool_at()
        seen[key] = (T.copy(), w.chair.room(T[:3, 3]), len(w.arm.events), w.chair.x)

    def script(w):
        w.choosing(what="the first row")
        seen["look"] = w.chair.room(w.arm.tool_at()[:3, 3])
        seen["look_G"] = w.arm.tool_at().copy()
        seen["ev_grab"], seen["trajs_grab"] = len(w.arm.events), len(w.arm.trajs)
        w.ctx.button("grab")
        if how in ("arm", "stop"):  # no chair: the line, the grab, the way back, then home
            w.wait(lambda: phase() in ("exiting", "let_go"), "home", timeout=30.0)
            return
        w.wait(chair_phase, "the chair phase", timeout=15.0)
        time.sleep(0.3)
        riding("drive0")
        seen["trajs_drive0"] = len(w.arm.trajs)
        seen["push"] = time.monotonic()
        w.pilot.set(0.0, 0.9)
        if how in ("grab", "refine"):
            w.wait(lambda: shown(w, "Grab ready"), "Grab ready", timeout=20.0)
            w.pilot.set(0.0, 0.0)
            time.sleep(0.4)
            seen["chair_in"] = w.chair.x
            riding("drive1")
            w.ctx.button("grab")
            if how == "refine":
                back_on_the_stick(lambda: phase() == "choosing", "choosing again")
                w.pilot.set(0.0, 0.0)
                seen["chair_back"] = w.chair.x
                time.sleep(0.3)
                w.ctx.button("exit")
                return
            # wheels first on the stick, then the carry: driving with a turn, then let go
            back_on_the_stick(lambda: titled("carrying"), "the carry")
            seen["carry_x"] = w.chair.x
            w.pilot.set(0.5, 0.5)  # forward and right, as in ENABLED
            time.sleep(0.8)
            w.pilot.set(0.0, 0.0)
            w.wait(lambda: phase() in ("exiting", "let_go"), "the hand-back", timeout=30.0)
            return
        w.wait(lambda: w.chair.x > 0.02, "the chair to drive", timeout=20.0)
        seen["chair_in"] = w.chair.x
        riding("drive1")
        if how == "exit":  # ("planned": pulled back, as "back")
            w.pilot.set(0.9, 0.0)  # held sideways
            back_on_the_stick(lambda: phase() in ("exiting", "let_go"), "the exit")
            w.pilot.set(0.0, 0.0)
        else:
            w.pilot.set(0.0, -0.9)
            w.wait(lambda: phase() == "choosing", "choosing again", timeout=30.0)
            w.pilot.set(0.0, 0.0)
            seen["chair_back"] = w.chair.x
            time.sleep(0.3)
            w.ctx.button("exit")

    out, exc, sx = session(w, script, timeout=60.0)
    FakeSim.fail_first = False
    L = f"12 approach, {how}"
    if not common(w, L, out, exc, sx, "grab" if how in ("grab", "arm") else "exit"):
        return
    if how == "stop":
        after = [tr for tr in w.arm.trajs[W.trajs_at_grab :] if tr]
        gp = np.array(W.grab_poses)
        first = after[0] if after else []
        end = after[2][-1][:3, 3] if len(after) >= 3 and after[2][-1] is not None else None
        look_off = np.linalg.norm(w.chair.room(end) - seen["look"]) if end is not None else 1.0
        check(
            f"{L}: the push stopped: backed out by the grab's joints reversed (from where it "
            f"stopped), the aim reversed, the line reversed to the look-at; then home, not held",
            len(after) >= 3
            and first[0] is not None
            and np.linalg.norm(first[0][:3, 3] - gp[-1]) < 0.002
            and look_off < 0.01
            and out.get("why") == "grab_failed"
            and bool(w.arm.homes())
            and not w.arm.presets()
            and bool(w.mib.enables()),
            f"{len(after)} trajectories, end {look_off * 1000:.1f} mm from the look-at, out "
            f"{out.get('why')}, homes {len(w.arm.homes())}, presets {len(w.arm.presets())}",
        )
        return
    if how == "arm":
        c12_arm(w, L, out, seen)
        return
    if how == "planned":
        msgs = [m for _, _, m in w.log.lines]
        kinds = [e[0] for e in w.arm.events[seen["ev_grab"] :]]
        check(
            f"{L}: the line refused on the sim, ONE planned move to the intermediate (logged): a "
            f"local IK goal and plan_to_joints, never cuRobo's own IK; body-checked",
            any("ONE PLANNED MOVE" in m for m in msgs)
            and any("can't be followed" in m for m in msgs)
            and "plan_joints" in kinds
            and "plan_pose" not in kinds
            and any(m.startswith("move [plan] approach: to the intermediate") for m in msgs),
            f"arm events after Grab {sorted(set(kinds))}",
        )
        c12_ride(w, L, seen)
        # the last known end: home's look-at reversed after it is a fake plan (no poses)
        ends = [tr[-1] for tr in w.arm.trajs if tr and tr[-1] is not None]
        last = ends[-1] if ends else None
        back = [tr for tr in w.arm.trajs[seen["trajs_grab"] :] if tr and tr[-1] is not None]
        at_look = [tr for tr in back if np.linalg.norm(w.chair.room(tr[-1][:3, 3]) - seen["look"])
                   < 0.01]  # fmt: skip
        check(
            f"{L}: the chair home, the planned move reversed to the look-at, then home by a "
            f"checked plan (no preset)",
            abs(w.chair.x) < 0.02
            and last is not None
            and bool(at_look)
            and bool(w.arm.homes())
            and not w.arm.presets()
            and bool(w.mib.enables()),
            f"chair {w.chair.x * 100:.1f} cm, {len(at_look)} moves back to the look-at, homes "
            f"{len(w.arm.homes())}, presets {len(w.arm.presets())}",
        )
        return

    # 1 the intermediate: one straight line in the room, toward the item, as ONE joint
    # trajectory through the joints the corridor's IK gave (each point on their polyline)
    def reach(tr):
        ends = [g for g in (tr[0], tr[-1]) if g is not None] if tr else []
        return np.linalg.norm(ends[-1][:3, 3] - ends[0][:3, 3]) if len(ends) == 2 else 0.0

    line = max(w.arm.trajs[seen["trajs_grab"] : seen["trajs_drive0"]], key=reach)
    known = all(g is not None for g in line)
    pts = np.array([g[:3, 3] for g in line if g is not None])  # arm_mount (the chair still)
    d = pts - pts[0]
    u = d[-1] / np.linalg.norm(d[-1])
    across = np.linalg.norm(d - np.outer(d @ u, u), axis=1)
    msgs = [m for _, _, m in w.log.lines]
    check(
        f"{L}: the gripper went by itself straight from the look-at toward the item: one joint "
        f"trajectory of the corridor's checked joints (logged as a line), no stream",
        known
        and np.linalg.norm(d[-1]) > 0.02
        and across.max() < 0.005
        and u[0] > 0.3
        and np.linalg.norm(pts[0] - seen["look_G"][:3, 3]) < 0.001
        and any(m.startswith("move [line] approach: to the intermediate") for m in msgs)
        and not w.streams,
        f"{np.linalg.norm(d[-1]) * 100:.1f} cm, worst {across.max() * 1000:.1f} mm off, u {u}, "
        f"{len(line)} points all known {known}, {len(w.streams)} streams",
    )
    # 2 the chair phase: the stick drives the chair at once; the gripper still in the room
    tw = w.chair.twists
    first = next((t[0] for t in tw if t[0] > seen["push"] and t[1] > 0.0), None)
    lag = None if first is None else first - seen["push"]
    check(
        f"{L}: the stick drives the chair in under 0.5 s (R1)",
        lag is not None and lag < 0.5,
        f"{lag if lag is None else round(lag * 1000)} ms",
    )
    c12_ride(w, L, seen)
    check(
        f"{L}: every chair twist carries SharedBase's token; the chair ends commanded still",
        tw
        and all(t[2][:4] == [1, 2, 3, 4] for t in tw)
        and tw[-1][1] == 0.0
        and abs(w.chair.v) < 0.005,
        f"{len(tw)} twists, last {tw[-1][1] if tw else None}",
    )
    closed = [e for e in w.arm.events if e[0] == "stream_closed"]
    check(
        f"{L}: every stream closed",
        len(closed) == len([e for e in w.arm.events if e[0] == "stream"]),
    )
    if how == "grab":
        ap = out["grab"].get("approach", {})
        item, front = w.grabbed or (None, None)
        moved = out["grab"].get("chair_moved_m", 0.0)
        heldf = np.asarray(out["front"]["origin"], float)
        shifted = front is not None and abs(heldf[0] - moved - front["origin"][0]) < 0.002
        check(
            f"{L}: the last look, then the grab, with the fridge and the item where the arm sees "
            f"them",
            ap.get("ended") == "grab"
            and 0.01 < moved <= 0.15
            and shifted
            and w.refined is not None
            and item is not None
            and item.center == w.refined.center,
            f"chair {moved * 100:.1f} cm, front x {front and front['origin'][0]:.3f} vs held "
            f"{heldf[0]:.3f}, refined {w.refined is not None}",
        )
        r = out["grab"].get("retreat", {})
        after = [e[0] for e in w.arm.events[W.events_at_grab :] if e[0] in ("execute", "stream")]
        check(
            f"{L}: wheels first: the arm held still (no stream; one trajectory after the grab, the "
            f"carry's), the chair still while the stick was centred, backed on it until the can "
            f"was out",
            after == ["execute"]
            and seen.get("still", 1.0) < 0.003
            and r.get("wheels_m", 0.0) > 0.05
            and seen["chair_in"] - seen["carry_x"] > 0.05,
            f"arm moves after the grab {after}, {seen.get('still', 1) * 1000:.1f} mm while "
            f"centred, retreat {r}",
        )
        carry = [t for t in w.chair.twists if len(t) > 3 and abs(t[3]) > 0.1]
        lin, ang = (carry[-1][1], carry[-1][3]) if carry else (0.0, 0.0)
        presets = w.arm.presets()
        dropped = [e for e in w.arm.events[W.events_at_grab :] if e[0] == "obstacles" and not e[1]]
        T_end = w.arm.tool_at()
        R1 = W.grab_R  # the tool's orientation through the grab (the aim's, if it turned)
        tilt = np.degrees(np.arccos(np.clip(((R1.T @ T_end[:3, :3]).trace() - 1) / 2, -1, 1)))
        off = np.linalg.norm(T_end[:3, 3] - HOME_G[:3, 3])
        msgs = [m for _, _, m in w.log.lines]
        check(
            f"{L}: the carry: the stick drives as in ENABLED (LOW: 0.35 m/s, 1 rad/s at full), the "
            f"fridge's boxes dropped, the arm to home's tool point with the can's orientation kept "
            f"(a local IK goal, body-checked; no preset, no free IK)",
            abs(lin - 0.5 * 0.35) < 1e-6
            and abs(ang + 0.5 * 1.0) < 1e-6
            and bool(dropped)
            and not presets
            and off < 0.001
            and tilt < 0.1
            and any(m.startswith("move [plan] carry: to home's tool point") for m in msgs)
            and out["grab"].get("carried") is True,
            f"twist {lin:.3f} m/s {ang:.2f} rad/s, {len(dropped)} drops, presets {presets}, the "
            f"tool {off * 1000:.1f} mm from home's, turned {tilt:.2f} deg",
        )
        check(
            f"{L}: driving handed back once let go; the chair ends commanded still",
            bool(w.mib.enables()) and out["ended"] == "grab" and w.chair.twists[-1][1] == 0.0,
            f"ENABLEs {len(w.mib.enables())}, last twist {w.chair.twists[-1][1]}",
        )
    else:
        if how == "refine":
            check(f"{L}: the last look refused: no grab", w.refined is not None and not w.grabbed)
        # the way back: joint trajectories through poses the arm streamed on the way in, never a
        # Cartesian stream back (twin cp3); the last ends at the look-at; the tool stays at least
        # approach_start_out_m - 1 cm out of the front all along it
        out_s = len(
            [st for st in w.streams if any(np.linalg.norm(tw[:3]) > 1e-3 for _, tw, _ in st.sent)]
        )
        rets = [tr for tr in w.arm.trajs if tr and all(g is not None for g in tr)]
        back = [g[:3, 3] for tr in rets[-1:] for g in tr]  # the line reversed (the arm rode)
        front = np.asarray(w.front_origin if hasattr(w, "front_origin") else out["front"]["origin"])
        depth = [float(g[0] - front[0]) for g in back]  # the front's normal is +x in arm_mount
        end = rets[-1][-1][:3, 3] if rets else None
        check(
            f"{L}: back by reversed joint paths through the poses it went by, to the look-at",
            bool(rets)
            and np.linalg.norm(w.chair.room(end) - seen["look"]) < 0.01
            and max(depth) <= -(P_APPROACH_START_OUT - 0.01),
            f"{len(rets)} replays, end {np.linalg.norm(w.chair.room(end) - seen['look']) * 1000:.1f} "
            f"mm from the look-at, deepest {max(depth) * 100:.1f} cm (front), {out_s} streams moved",
        )
        check(
            f"{L}: the chair backed only on the stick (still while it was centred)",
            seen.get("still", 0.0) < 0.003 or how == "back",
            f"{seen.get('still', 0.0) * 1000:.1f} mm while centred",
        )
        check(
            f"{L}: the chair back where it started, then home (a checked plan, no preset) and "
            f"driving handed back",
            abs(w.chair.x) < 0.02
            and abs(seen.get("chair_back", 0.0)) < 0.02
            and bool(w.arm.homes())
            and not w.arm.presets()
            and bool(w.mib.enables()),
            f"chair {w.chair.x * 100:.1f} cm, homes {len(w.arm.homes())}, presets "
            f"{len(w.arm.presets())}, ENABLEs {len(w.mib.enables())}",
        )


def c12_ride(w, L, seen):
    """The drive-in (chair 12-08): the arm held its joints and rode with the chair, no arm move;
    every approach move logged with its kind and body-checked; cuRobo's own IK never asked."""
    T0, room0, ev0, x0 = seen["drive0"]
    T1, room1, ev1, x1 = seen["drive1"]
    moved = [e[0] for e in w.arm.events[ev0:ev1] if e[0] in ("execute", "stream", "preset")]
    still = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
    ride = float(np.linalg.norm(room1 - room0))
    check(
        f"{L}: the chair drove and the arm rode with it: no arm move, the gripper still in the "
        f"chair's frame and carried in the room by the chair's travel",
        x1 - x0 > 0.01 and not moved and still < 1e-9 and abs(ride - (x1 - x0)) < 0.005,
        f"chair {(x1 - x0) * 100:.1f} cm, the gripper {ride * 100:.1f} cm in the room, "
        f"{still * 1000:.2f} mm in the chair's frame, arm moves {moved}",
    )
    msgs = [m for _, _, m in w.log.lines]
    kinds = [e[0] for e in w.arm.events[seen["ev_grab"] :]]
    check(
        f"{L}: every approach move logged with its kind and checked against the person; no free IK",
        any(m.startswith("move [") and "checked at" in m for m in msgs)
        and not any("REFUSED" in m for m in msgs)
        and "plan_pose" not in kinds,
        f"{sum(m.startswith('move [') for m in msgs)} move lines, plan_pose "
        f"{kinds.count('plan_pose')}",
    )


def c12_arm(w, L, out, seen):
    """approach_chair off: the line, the grab straight from its end (no chair phase), then back by
    joint trajectories only: the grab's own path reversed with the can kept 2 cm up inside the
    fridge, the line reversed to the look-at, home."""
    check(
        f"{L}: no chair twist at all; the grab straight from the intermediate after the last look",
        not w.chair.twists and abs(w.chair.x) < 1e-6 and w.refined is not None and bool(w.grabbed),
        f"{len(w.chair.twists)} twists, refined {w.refined is not None}",
    )
    check(f"{L}: no stream: the line in one joint trajectory, nothing streamed", not w.streams)
    r = out["grab"].get("retreat", {})
    after = [tr for tr in w.arm.trajs[W.trajs_at_grab :] if tr]
    aims = [e for e in w.log.lines if "the camera turned" in e[2]]
    # the grab's reversed, the aim's reversed (a fake plan: its middle is no pose), the line's
    rets = [after[0], after[2]] if aims and len(after) >= 3 else after[:2]
    known = all(g is not None for tr in rets for g in tr)
    gp = np.array(W.grab_poses)
    grasp = gp[len(gp) - 7]  # the push's end: where the can was gripped
    front_x = float(np.asarray(out["front"]["origin"], float)[0])
    back = np.array([g[:3, 3] for g in rets[-2]]) if len(rets) >= 2 and known else np.zeros((0, 3))
    inside = back[back[:, 0] > front_x] if len(back) else back
    low = float((inside[:, 2] - grasp[2]).min()) if len(inside) else float("nan")
    end = rets[-1][-1][:3, 3] if rets and known else None
    look_off = np.linalg.norm(w.chair.room(end) - seen["look"]) if end is not None else float("nan")
    check(
        f"{L}: the grab reversed (the can never under grab_raise_m over its grasp inside the "
        f"fridge), "
        f"then the line reversed to the look-at",
        known
        and len(rets) >= 2
        and np.linalg.norm(back[0] - gp[-1]) < 0.002
        and low >= 0.015 - 0.002  # grab_raise_m: the way back keeps the raise
        and np.linalg.norm(back[-1] - gp[0] + [GRAB_IN / 8, 0, 0]) < 0.002
        and look_off < 0.01
        and abs(r.get("kept_m", 0) - 0.02) < 0.006
        and abs(r.get("raise_m", 0) - GRAB_RAISE) < 0.002
        and r.get("close_found"),
        f"{len(rets)} trajectories, all poses known {known}, lowest {low * 100:.1f} cm over the "
        f"grasp inside, end {look_off * 1000:.1f} mm from the look-at, retreat {r}",
    )
    check(
        f"{L}: the camera turned to the item before the last look, the turn reversed after",
        bool(aims) and len(after) >= 3,
        f"{len(aims)} aims, {len(after)} trajectories after the grab",
    )
    check(
        f"{L}: then home (a checked plan, no preset) and driving handed back",
        bool(w.arm.homes())
        and not w.arm.presets()
        and bool(w.mib.enables())
        and out["ended"] == "grab",
        f"homes {len(w.arm.homes())}, presets {len(w.arm.presets())}, ENABLEs "
        f"{len(w.mib.enables())}",
    )


# 14 (extra) the fridge front: measured, cross-checked, refused -----------------------------------


def c14():
    L = "14 front"
    w = World()

    def script(w):
        w.choosing(what="the first row")
        w.ctx.button("exit")

    out, exc, sx = session(w, script)
    if common(w, f"{L} measured", out, exc, sx, "exit"):
        f, m = out["front"], out["front"]["measured"]
        check(
            f"{L}: SAM 3's front, cross-checked, within 15 mm of the true front (odom3d's box "
            f"would be {m.get('odom3d_toward_robot_mm')} mm toward the robot)",
            f["source"] == "sam3_checked"
            and abs(f["origin"][0] - FRONT_X) < 0.015
            and abs(f["origin"][1]) < 0.03
            and m["gap_mm"] < 30
            and m["door"] == "open"
            and m["lateral_from"] == "interior"
            and f["width"] == 0.45,
            f"origin {f['origin']}, {m}",
        )
        check(f"{L}: one SAM 3 Detect on the scene camera", w.sam.scene_calls == 1)
    for label, kw, want in (
        ("the door not found (the open door taken for the front)", {"door_found": False}, "apart"),
        ("no face frame (no depth plane, or 55 mm off)", {"face_frame": False}, "frames|apart"),
    ):
        w = World(**kw)
        out, exc, sx = session(w, lambda w: None)
        check(
            f"{L} refused, {label}: front_unsure, nothing moved, the base IDLE",
            isinstance(exc, EngineError)
            and exc.error_code == "front_unsure"
            and re.search(want, str(exc))
            and not w.arm.moved()
            and w.mib.state == FakeMib.IDLE,
            f"{exc!r}"[:240],
        )
    w = World({"front_source": "odom3d_unsafe"})
    out, exc, sx = session(w, script)
    if common(w, f"{L} odom3d_unsafe", out, exc, sx, "exit"):
        check(
            f"{L}: odom3d_unsafe runs on odom3d's box, warned, no scene Detect",
            out["front"]["source"] == "odom3d_unsafe"
            and w.log.has("odom3d_unsafe")
            and not getattr(w.sam, "scene_calls", 0),
        )


if __name__ == "__main__":
    print(f"offline_check: {CAP}; shrunk params: {FAST}; every arm move {MOVE_S} s")
    for R in (np.eye(3), LEVEL, rot_z(37) @ LEVEL):  # the fakes' own quaternions round-trip
        assert np.allclose(geo.quat_to_matrix(geo.matrix_to_quat(R)), R)
    only = set(sys.argv[2:])  # e.g. "2 3": just those checks
    runs = [("1", c1), ("2", lambda: c2("pan")), ("2", lambda: c2("pan", live=False))]
    runs += [("2", lambda: c2("move"))] + [
        ("3", lambda e=e: c3(e)) for e in ("left", "right", "up", "down")
    ]
    runs += [("4", c4), ("5", c5), ("6", c6), ("7", c7), ("8", c8), ("9", c9), ("10", c10)]
    runs += [("11", lambda b=b: c11(b)) for b in ("grab", "exit")]
    runs += [("13", c13)]
    runs += [
        ("12", lambda h=h: c12(h))
        for h in ("arm", "stop", "grab", "refine", "exit", "back", "planned")
    ]
    runs += [("14", c14)]
    for n, fn in runs:
        if not only or n in only:
            fn()
    check(
        "no exception in any subscription callback or timer (the package's or the fakes')",
        not LOOP_ERRORS,
        "; ".join(sorted(set(LOOP_ERRORS)))[:300],
    )
    print(
        f"{'FAILED ' + str(len(FAILS)) if FAILS else 'all passed'} in {time.monotonic() - T_START:.1f} s"
    )
    sys.exit(1 if FAILS else 0)
