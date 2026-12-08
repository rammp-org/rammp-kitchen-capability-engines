# ruff: noqa
"""Offline check of fridge_peering_mode's search mode: no ROS, no arm.

Stubs rclpy, the msgs and capability_engine, fakes a kinematic arm (it integrates the commanded
twist) and a TF tree whose fridge_frame appears on cue. Scratch check, not a repo test (it prints).

    uv run --no-project --with numpy python3 capabilities/fridge_peering_mode/tools/offline_check.py capabilities/fridge_peering_mode
"""
import sys, time, types
import numpy as np

def mod(name, **kw):
    m = types.ModuleType(name); m.__dict__.update(kw); sys.modules[name] = m; return m

class ArmError(Exception): pass
class StateTimeout(ArmError): pass
class Refused(ArmError): pass
class EStopped(Refused): pass
class ControlTaken(ArmError): pass
class StreamClosed(ArmError): pass
class Cancelled(Exception): pass
class EngineError(Exception):
    def __init__(self, code, msg="", recoverable=False):
        super().__init__(msg or code); self.error_code = code
mod("capability_engine", ArmError=ArmError, EngineError=EngineError, StateTimeout=StateTimeout,
    Action=lambda *a, **k: None, CapabilityEngine=object, ControlTaken=ControlTaken, EStopped=EStopped,
    StreamClosed=StreamClosed, run=None)
mod("capability_engine.driver_state", Refused=Refused)
mod("capability_ui", RunUI=None, cancel_own_run=None, sentence=str)  # node.py's panels: not run here
_KNOTS = {"refuse": None}
def _cartesian_knots(sim, ee_start, q_start, traj, log=None):
    if _KNOTS["refuse"]:
        log(_KNOTS["refuse"]); return None, None
    return [np.asarray(q_start)] * len(traj), [0.1] * len(traj)
mod("rammp_arm", FRAME="arm_mount", TOOL_Z=0.12, GO_TO_SPEED_SCALE=0.3, CART_SPEED=0.16,
    JOINTS=[f"arm_joint_{i}" for i in range(1, 8)], cartesian_knots=_cartesian_knots)
_sim = mod("capability_engine.sim", J4_GUARD_DEG=144.0, J6_GUARD_DEG=115.0, make_sim=lambda: None)
sys.modules["capability_engine"].sim = _sim

class _Obj:
    def __init__(self, **kw): self.__dict__.update(kw)
def _v3(): return _Obj(x=0.0, y=0.0, z=0.0)
class PoseStamped:
    def __init__(self):
        self.header = _Obj(frame_id="", stamp=None)
        self.pose = _Obj(position=_v3(), orientation=_Obj(x=0., y=0., z=0., w=1.))
class TwistStamped:
    def __init__(self):
        self.header = _Obj(frame_id="", stamp=None); self.twist = _Obj(linear=_v3(), angular=_v3())
class TransformStamped:
    def __init__(self):
        self.header = _Obj(frame_id="", stamp=None); self.child_frame_id = ""
        self.transform = _Obj(translation=_v3(), rotation=_Obj(x=0., y=0., z=0., w=1.))
mod("geometry_msgs"); mod("geometry_msgs.msg", PoseStamped=PoseStamped, TwistStamped=TwistStamped,
                          TransformStamped=TransformStamped)
class Joy:
    def __init__(self, axes, buttons): self.axes, self.buttons = axes, buttons
class CameraInfo: pass
class Image: pass
mod("sensor_msgs"); mod("sensor_msgs.msg", Joy=Joy, CameraInfo=CameraInfo, Image=Image)
class XYTwist:
    BUTTONS_NONE, BUTTONS_JOYSTICK = 0, 1
    def __init__(self, x=0.0, y=0.0, twist=0.0, buttons=0):
        self.x, self.y, self.twist, self.buttons = x, y, twist, buttons
mod("rammp_peripheral_interfaces"); mod("rammp_peripheral_interfaces.msg", XYTwist=XYTwist)
class DriveCommand:
    REQUEST_DISABLE, REQUEST_ENABLE, REQUEST_AUTONOMOUS, REQUEST_SHARED = 0, 1, 2, 3
    PROFILE_LOW, PROFILE_NORMAL, PROFILE_HIGH = 0, 1, 2
    def __init__(self, request=0, profile=0, push_assist=False):
        self.request, self.profile, self.push_assist = request, profile, push_assist
class MibStatus:
    (SYSTEM_STATE_INITIALIZING, SYSTEM_STATE_IDLE, SYSTEM_STATE_ENABLED, SYSTEM_STATE_ERROR,
     SYSTEM_STATE_AUTONOMOUS, SYSTEM_STATE_SHARED, SYSTEM_STATE_ESTOP, SYSTEM_STATE_PUSH_ASSIST) = range(8)
mod("rammp_base_interfaces"); mod("rammp_base_interfaces.msg", DriveCommand=DriveCommand, MibStatus=MibStatus)
class _Srv:
    def __init__(self, **kw): self.__dict__.update(kw)
class AcquireControl: Request = _Srv
class ReleaseControl: Request = _Srv
mod("rammp_common_interfaces"); mod("rammp_common_interfaces.msg", ControlStatus=object)
mod("rammp_common_interfaces.srv", AcquireControl=AcquireControl, ReleaseControl=ReleaseControl)
class ObjectDetections: pass
mod("rammp_perception_interfaces"); mod("rammp_perception_interfaces.msg", ObjectDetections=ObjectDetections)
class TransformException(Exception): pass
BUFFER_TF = {"tf": None}   # what every tf2_ros.Buffer() looks up (the test's fake TF tree)
class Buffer:
    def lookup_transform(self, target, source, t): return BUFFER_TF["tf"].lookup_transform(target, source, t)
class TransformListener:
    def __init__(self, *a, **kw): pass
class TransformBroadcaster:
    sent = []
    def __init__(self, node): pass
    def sendTransform(self, t): TransformBroadcaster.sent.append(t)
mod("tf2_ros", TransformException=TransformException, Buffer=Buffer, TransformListener=TransformListener,
    TransformBroadcaster=TransformBroadcaster)
class Time:
    def __init__(self, ns=0): self.nanoseconds = ns
    @staticmethod
    def from_msg(m): return Time(m)
    def to_msg(self): return self.nanoseconds
mod("rclpy"); mod("rclpy.time", Time=Time)
mod("rclpy.callback_groups", ReentrantCallbackGroup=lambda: None)
mod("rclpy.qos", DurabilityPolicy=_Obj(TRANSIENT_LOCAL=1), ReliabilityPolicy=_Obj(RELIABLE=1, BEST_EFFORT=2),
    HistoryPolicy=_Obj(KEEP_LAST=1),
    QoSProfile=lambda **kw: kw, qos_profile_sensor_data=None)

import math, threading
from pathlib import Path
# the capability directory (the one holding the fridge_peering_mode package)
CAP = Path(sys.argv[1] if len(sys.argv) > 1 else "capabilities/fridge_peering_mode").resolve()
sys.path.insert(0, str(CAP))
stubs = sys.modules[__name__]
from fridge_peering_mode import geometry as geo
from fridge_peering_mode.node import PARAMS
from fridge_peering_mode.streaming import PeerSession, search_frame
from fridge_peering_mode import streaming

def now_ns(): return time.monotonic_ns()

class Log:
    def __init__(self): self.lines = []
    def _l(self, lvl, m, **kw): self.lines.append((lvl, m))
    def info(self, m, **kw): self._l("I", m)
    def warning(self, m, **kw): self._l("W", m)
    def error(self, m, **kw): self._l("E", m)

class Clock:
    def now(self): return Time(now_ns())

class EE:
    def __init__(self, p, q, lin, ang): self.position, self.orientation = p, q; self.linear, self.angular = lin, ang; self.age_s = 0.0; self.frame_id = "arm_mount"

class Arm:
    """Kinematic flange: integrates the commanded twist."""
    def __init__(self):
        # flange 0.5 m up, camera (tool z) looking along world +x
        R = np.column_stack([[0, 0, -1], [0, 1, 0], [1, 0, 0]]).astype(float)  # z->+x
        self.T = geo.make_transform(R, [0.3, 0.0, 0.5]); self.v = np.zeros(3); self.w = np.zeros(3)
        self.t = time.monotonic(); self.last_error = ""; self.gotos = []
        self.q = np.zeros(7); self.trajs = []; self.plans = []
    def _integrate(self):
        t = time.monotonic(); dt = t - self.t; self.t = t
        self.T[:3, 3] += self.v * dt
        if np.linalg.norm(self.w) > 0:
            self.T[:3, :3] = geo.axis_angle_matrix(self.w, np.linalg.norm(self.w) * dt) @ self.T[:3, :3]
    def ee_state(self):
        self._integrate()
        return EE(self.T[:3, 3].copy(), geo.matrix_to_quat(self.T[:3, :3]), self.v.copy(), self.w.copy())
    def _margin_msg(self, q):
        if abs(q[3]) > 2.57 - 0.1:
            return (f"  RammpArm: {{}} ended PLANNING_FAILED START_IN_LIMIT_MARGIN: start: arm_joint_4 "
                    f"is {2.57 - abs(q[3]):.3f} rad from its position limit [-2.570, 2.570], inside "
                    f"joint_limit_margin_rad 0.100 \u2014 jog it away from the limit first")
        return ""
    def raw_joints(self): return self.q.copy()
    def set_obstacles(self, boxes, *, even_if_cancelled=False, deadline=None):
        self.obstacles = getattr(self, "obstacles", []); self.obstacles.append(list(boxes))
        return True, ""
    def tool(self):
        return self.T @ geo.make_transform(np.eye(3), [0, 0, 0.12])
    def get_state(self):
        T = self.tool(); return {"ee_pos": np.r_[T[:3, 3], geo.matrix_to_quat(T[:3, :3])]}
    def move_cartesian(self, traj, impedance=None, speed_scale=1.0):
        self.carts = getattr(self, "carts", []); self.carts.append((traj, speed_scale))
        pos, quat = traj[-1]
        self.T = geo.transform_from_pq(pos, quat) @ geo.make_transform(np.eye(3), [0, 0, -0.12])
        return True
    grip = 0.0
    object_at = None    # where the object really is (the grasp closes on it only there)
    def gripper(self, position, timeout_s=4.0, force=None, speed=None):
        if position < 0.5:
            self.grip = 0.0
        else:
            near = self.object_at is not None and np.linalg.norm(self.tool()[:3, 3] - self.object_at) < 0.05
            self.grip = 0.55 if near else 1.0
        return True
    def gripper_state(self): return stubs._Obj(position=self.grip)
    def execute_joint_trajectory(self, names, points, **kw):
        assert list(names) == [f"arm_joint_{i}" for i in range(1, 8)]
        self.trajs.append(points); self.q = np.array(points[-1][1])
        return stubs._Obj(error_code=0, error_string="")
    unreachable = None   # pos -> True where cuRobo finds no collision-free IK (seat / person boxes)
    IK_FAIL = ("  RammpArm: {} ended PLANNING_FAILED MotionGenStatus.IK_FAIL: no collision-free joint "
               "solution AT the goal")
    def _goal_msg(self, pos, q):
        msg = self._margin_msg(q)
        if not msg and self.unreachable is not None and self.unreachable(np.asarray(pos)):
            msg = self.IK_FAIL
        return msg
    def plan_to_pose(self, pos, quat, start):
        self.plans.append(np.array(start)); self.plan_goals = getattr(self, "plan_goals", []) + [np.array(pos)]
        msg = self._goal_msg(pos, start).format("plan")
        return stubs._Obj(success=not msg, message=msg, planning_time=0.1)
    def go_to_ee_pose(self, pos, quat, label, scale):
        msg = self._goal_msg(pos, self.q)
        if msg:
            self.last_error = msg.format(label); return False
        self.gotos.append((np.array(pos), scale))
        T_SG = geo.transform_from_pq(pos, quat)
        self.T = T_SG @ geo.make_transform(np.eye(3), [0, 0, -0.12]); return True
    class _S:
        def __init__(s, arm): s.arm = arm
        def __enter__(s): return s
        def __exit__(s, *a): s.arm._integrate(); s.arm.v[:] = 0; s.arm.w[:] = 0
        def send(s, tw): s.arm._integrate(); s.arm.v = np.array(tw[:3]); s.arm.w = np.array(tw[3:])
    def stream(self, c, timeout_s): return Arm._S(self)

class TF:
    """arm_mount root; tool frame rigid at flange +0.12 z; fridge_frame once `fridge` is set."""
    def __init__(self): self.fridge = None; self.arm = None
    def lookup_transform(self, target, source, t):
        def tf(T, stamp=0):
            q = geo.matrix_to_quat(T[:3, :3]); p = T[:3, 3]
            o = stubs._Obj
            return o(header=o(stamp=stamp), transform=o(translation=o(x=p[0], y=p[1], z=p[2]),
                     rotation=o(x=q[0], y=q[1], z=q[2], w=q[3])))
        if (target, source) == ("arm_end_effector_link", "arm_tool_frame"):
            return tf(geo.make_transform(np.eye(3), [0, 0, 0.12]))
        if (target, source) == ("arm_mount", "wrist_camera_color_optical_frame") and self.arm:
            return tf(self.arm.tool(), now_ns())
        if (target, source) == ("arm_mount", "scene_camera_color_optical_frame"):
            R = np.column_stack([[0, -1, 0], [0, 0, -1], [1, 0, 0]]).astype(float)
            return tf(geo.make_transform(R, [0.0, 0.0, 0.8]))
        if (target, source) == ("arm_mount", "fridge_frame"):
            if self.fridge is None: raise TransformException("no fridge_frame")
            return tf(self.fridge, now_ns())
        raise TransformException(f"{target}->{source}")

class Ctx:
    def __init__(self): self.progresses = []; self.cancel = False
    def progress(self, phase, pct, msg="", pausable=True): self.progresses.append((phase, msg))
    def checkpoint(self):
        if self.cancel: raise stubs.Cancelled()

class Engine:
    def __init__(self): self.arm = Arm(); self._log = Log(); self.tf = TF(); self.tf.arm = self.arm
    def get_logger(self): return self._log
    def get_clock(self): return Clock()
    def create_action_tf_buffer(self): return self.tf
    def create_action_subscription(self, t, topic, cb, q):
        self.subs = getattr(self, "subs", {}); self.subs[topic] = cb
        if topic == "/rammp/joystick/xy_twist": self.joy_cb = cb
    def create_action_publisher(self, t, topic, q): return stubs._Obj(publish=lambda m: None)

def fridge_T():
    # back wall 1.0 m ahead along +x, +z into it; detector axes: y = down
    from fridge_peering_mode.plane_follow import detector_rotation
    R = detector_rotation([1, 0, 0], [0, 0, 1])
    return geo.make_transform(R, [1.3, 0.0, 0.5])

def make(**over):
    cfg = dict(PARAMS); cfg.update(fridge_tf_wait_s=0.4, follow_mode="off",
                                   scene_homing=False, scene_wait_s=1.0); cfg.update(over)
    eng, ctx = Engine(), Ctx()
    s = PeerSession(eng, ctx, cfg, execute=True, speed=1.0)
    return eng, ctx, s

def joy(eng, axes=(0, 0, 0, 0, 0), buttons=None):
    """The stick as XYTwist. `axes` keeps the old (u, ...) order: u + = left = stick x -; the
    joystick's y (forward) is axes[1] (v, up). Buttons: every press sets XYTwist's button bit."""
    if hasattr(eng, "joy_cb"):
        eng.joy_cb(XYTwist(x=-float(axes[0]), y=float(axes[1]), twist=0.7 if buttons else 0.0,
                           buttons=1 if buttons else 0))

W, H, MASK = 640, 400, 7
BOX = [100.0, 50.0, 500.0, 350.0]
def _scene_images():
    depth = np.full((H, W), 1500, dtype="<u2")           # the fridge's inside, 1.5 m away
    labels = np.zeros((H, W), dtype="<u2")
    labels[50:350, 100:500] = MASK
    depth[150:250, 360:400] = 600; labels[150:250, 360:400] = 0   # the arm in front, not fridge
    return depth, labels
_DEPTH, _LABELS = _scene_images()
def _img(a, enc):
    o = stubs._Obj
    return o(header=None, height=a.shape[0], width=a.shape[1], step=a.shape[1] * 2,
             encoding=enc, is_bigendian=0, data=a.tobytes())
def scene(eng):
    o = stubs._Obj
    t = now_ns(); st = o(sec=t // 10**9, nanosec=t % 10**9)
    eng.subs["/scene_camera/color/camera_info"](o(width=W, height=H,
        k=[400.0, 0, 320.0, 0, 400.0, 200.0, 0, 0, 1]))
    d = _img(_DEPTH, "16UC1"); d.header = o(stamp=st, frame_id="scene_camera_color_optical_frame")
    eng.subs["/scene_camera/depth/image_rect_raw"](d)
    li = _img(_LABELS, "mono16")
    fr = o(perception_class="fridge", state=0, score=0.9, box=BOX, mask_id=MASK)
    tb = o(perception_class="table", state=0, score=0.3, box=[386, 203, 639, 250], mask_id=9)
    eng.subs["/perception/object_detections"](o(
        header=o(stamp=st, frame_id="scene_camera_color_optical_frame"), objects=[fr, tb],
        label_image=li))
WW, WH = 640, 480
def _wrist_images(half_w=20, cols=(300, 341), depth_mm=480):
    depth = np.full((WH, WW), 1000, dtype="<u2")                 # the back of the shelf, 1 m
    labels = np.zeros((WH, WW), dtype="<u2")
    # this fake camera is the tool frame: image rows run across (world y), columns down (world -z)
    labels[240 - half_w:241 + half_w, cols[0]:cols[1]] = 3; depth[labels == 3] = depth_mm
    return depth, labels
def wrist(eng):
    o = stubs._Obj
    t = now_ns(); st = o(sec=t // 10**9, nanosec=t % 10**9)
    eng.subs["/wrist_camera/color/camera_info"](o(width=WW, height=WH,
        k=[500.0, 0, 320.0, 0, 500.0, 240.0, 0, 0, 1]))
    d = _img(eng.wrist_depth, "16UC1"); d.header = o(stamp=st, frame_id="wrist_camera_color_optical_frame")
    eng.subs["/wrist_camera/aligned_depth_to_color/image_raw"](d)
class FakeSam3:
    srv_name = "/perception/sam3/detect"
    def __init__(self, eng): self.eng = eng; self.calls = 0
    def wait_for_service(self, timeout_sec): return True
    class srv_type:
        Request = staticmethod(lambda **kw: stubs._Obj(**kw))
    def call_async(self, req):
        self.calls += 1; o = stubs._Obj; t = now_ns()
        st = o(sec=t // 10**9, nanosec=t % 10**9)
        li = _img(self.eng.wrist_labels, "mono16")
        dets = o(header=o(stamp=st, frame_id="wrist_camera_color_optical_frame"),
                 objects=[o(mask_id=3, score=0.8, perception_class=req.prompts[0])], label_image=li)
        resp = o(success=True, message="", detections=dets)
        return o(add_done_callback=lambda cb: cb(None), result=lambda: resp)
def pump(eng, seconds, axes=(0, 0, 0, 0, 0), buttons=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        joy(eng, axes, buttons)
        if getattr(eng, "scene_on", False): scene(eng)
        if getattr(eng, "wrist_on", False): wrist(eng)
        time.sleep(0.02)

def run_bg(s, **kw):
    box = {}
    def go():
        try: box["out"] = s.run(**kw)
        except Exception as e: box["err"] = e
    th = threading.Thread(target=go, daemon=True); th.start(); return th, box

# --- 1. no fridge, teleop false: fails no_fridge
eng, ctx, s = make()
try:
    s.run(teleop=False, max_teleop_s=None); print("FAIL 1: no error")
except EngineError as e:
    assert e.error_code == "no_fridge", e; print("1 ok: teleop false ->", e.error_code)

# --- 2. search_when_no_fridge false: fails no_fridge
eng, ctx, s = make(search_when_no_fridge=False)
try:
    s.run(teleop=True, max_teleop_s=None); print("FAIL 2")
except EngineError as e:
    print("2 ok: search disabled ->", e.error_code)

# --- 3. search: the stick moves the camera (left, level), clamps at search_range_m; a fridge seen
#        while moving is not homed on; let go -> it homes by itself -> wall teleop -> max_teleop_s
eng, ctx, s = make()
start = eng.arm.T[:3, 3].copy()
th, box = run_bg(s, teleop=True, max_teleop_s=9.0)
pump(eng, 0.8)  # wait out fridge_tf_wait_s; neutral arms the stick
assert s._mode == "search", s._mode
pump(eng, 1.5, axes=(1.0, 0, 0, 0, 0))   # full left
moved = eng.arm.T[:3, 3] - start
print(f"3a search moved flange by {np.round(moved, 3)} (expect +y = left of a camera looking +x)")
assert moved[1] > 0.05 and abs(moved[2]) < 0.01 and abs(moved[0]) < 0.01
pump(eng, 3.0, axes=(1.0, 0, 0, 0, 0))   # keep pushing: clamps at search_range_m
moved = eng.arm.T[:3, 3] - start
print(f"3b after clamping, |u| = {moved[1]:.3f} m (search_range_m = 0.15)")
assert moved[1] < 0.15 + 0.01
eng.tf.fridge = fridge_T()               # appears while the stick is still pushed
pump(eng, 0.6, axes=(1.0, 0, 0, 0, 0))
print("3c fridge seen while moving: gotos", len(eng.arm.gotos), "(expect 0)")
pump(eng, 2.0)                           # let go: still -> homes by itself
assert any("fridge detected" in m for _, m in ctx.progresses), ctx.progresses
assert len(eng.arm.gotos) == 1 and s._mode == "wall", (len(eng.arm.gotos), s._mode)
print(f"3d homed by itself: tool goal {np.round(eng.arm.gotos[-1][0], 3)} (expect x=0.9)")
th.join(10)
print("3e result:", box)
assert box["out"]["ended"] == "max_teleop_s" and box["out"]["homes"] == 1
assert box["out"]["searches"] == 1

# --- 4. buttons do nothing: pressing every button changes nothing
eng, ctx, s = make()
eng.tf.fridge = fridge_T()
th, box = run_bg(s, teleop=True, max_teleop_s=1.5)
pump(eng, 1.0, buttons=range(11))
th.join(3)
print("4 buttons ignored:", box)
assert box["out"]["ended"] == "max_teleop_s" and box["out"]["homes"] == 1

# --- 7. scene homing, no fridge TF yet -> search -> TF appears -> fine home -> wall
eng, ctx, s = make(scene_homing=True); eng.scene_on = True
th, box = run_bg(s, teleop=True, max_teleop_s=4.0)
pump(eng, 2.0)
assert eng.arm.gotos, "expected the scene homing move"
g = eng.arm.gotos[0][0]
print(f"7a scene goal {np.round(g, 3)} (expect (1.1, -0.3, 0.8): 1/4 from the box's right, "
      f"middle, 1.5 m deep with the closer 'arm' pixels outside the mask ignored, 0.4 m back)")
assert np.allclose(g, [1.1, -0.3, 0.8], atol=0.01), g
assert s._mode == "search", s._mode
eng.tf.fridge = fridge_T()
pump(eng, 1.5)
assert len(eng.arm.gotos) == 2 and s._mode == "wall", (len(eng.arm.gotos), s._mode)
print(f"7b then fine homing on fridge_frame: {np.round(eng.arm.gotos[1][0], 3)}")
th.join(6); print("7c result:", box)
assert box["out"]["scene_homed"] and box["out"]["homes"] == 1 and box["out"]["searches"] == 1

# --- 8. scene homing with the fridge TF already there: home twice, straight to wall teleop
eng, ctx, s = make(scene_homing=True); eng.scene_on = True; eng.tf.fridge = fridge_T()
th, box = run_bg(s, teleop=True, max_teleop_s=1.0)
pump(eng, 3.0); th.join(3)
print("8 fridge TF present:", len(eng.arm.gotos), "moves,", box)
assert len(eng.arm.gotos) == 2 and box["out"]["searches"] == 0

# --- 9. no fridge in the scene camera: skipped with a warning, then as before (search)
eng, ctx, s = make(scene_homing=True)
th, box = run_bg(s, teleop=True, max_teleop_s=1.0)
pump(eng, 3.5); th.join(3)
warn = [m for l, m in eng._log.lines if "scene homing skipped" in m]
print("9 no scene detections:", warn[0] if warn else None, "|", box)
assert warn and not box["out"]["scene_homed"] and box["out"]["searches"] == 1

# --- 10. teleop false, no fridge TF: success "scene_homed"
eng, ctx, s = make(scene_homing=True); eng.scene_on = True
th, box = run_bg(s, teleop=False, max_teleop_s=None)
pump(eng, 2.5); th.join(3)
print("10 teleop false:", box)
assert box["out"]["ended"] == "scene_homed"

# --- 11. start inside cuRobo's J4 margin: unwind J4 only, then the scene move succeeds
eng, ctx, s = make(scene_homing=True); eng.scene_on = True
eng.arm.q[3] = 2.539                                  # the log: 0.031 rad from 2.570
th, box = run_bg(s, teleop=False, max_teleop_s=None)
pump(eng, 6.0); th.join(3)
tr = eng.arm.trajs[0]
moved = np.abs(tr[-1][1] - tr[0][1])
print(f"11 unwind: J4 {tr[0][1][3]:.3f} -> {tr[-1][1][3]:.3f} rad over {tr[-1][0]:.1f} s, other "
      f"joints moved {moved[[0,1,2,4,5,6]].max():.3f}; ends at rest "
      f"(v {np.abs(tr[-1][2]).max():.3f}); then {len(eng.arm.gotos)} move(s); {box}")
assert abs(tr[-1][1][3] - (2.57 - 0.15)) < 1e-9 and moved[[0,1,2,4,5,6]].max() == 0
assert len(eng.arm.gotos) == 1 and box["out"]["scene_homed"]

# --- 12. dry run, same start: nothing executed, the plan is tried from the unwound joints
eng, ctx, s = make(scene_homing=True); eng.scene_on = True; s.execute = False
eng.arm.q[3] = 2.539
th, box = run_bg(s, teleop=False, max_teleop_s=None)
pump(eng, 3.0); th.join(3)
print("12 dry run: trajectories", len(eng.arm.trajs), "| plan starts J4",
      [round(float(q[3]), 3) for q in eng.arm.plans], "|", box["out"]["ended"])
assert not eng.arm.trajs and abs(eng.arm.plans[-1][3] - 2.42) < 1e-9

# --- 13. a joint too far into its margin for unwind_max_rad: not moved, skipped with the reason
eng, ctx, s = make(scene_homing=True, unwind_max_rad=0.05); eng.scene_on = True
eng.arm.q[3] = 2.539
th, box = run_bg(s, teleop=False, max_teleop_s=None)
pump(eng, 3.0); th.join(3)
w = [m for l, m in eng._log.lines if "not unwound" in m]
print("13 over unwind_max_rad:", w[0][-90:] if w else None)
assert not eng.arm.trajs and w

# --- take_out
from fridge_peering_mode.take_out import TakeOutSession
def make_take(execute=True, half_w=20, images=None, **over):
    cfg = dict(PARAMS); cfg.update(take_timeout_s=3.0); cfg.update(over)
    eng, ctx = Engine(), Ctx()
    eng.wrist_depth, eng.wrist_labels = images or _wrist_images(half_w)
    eng.fpm_sam3 = FakeSam3(eng); eng.wrist_on = True
    eng.arm.q[3] = 2.539           # J4 145.5 deg: past move_cartesian's 144 deg guard
    eng.arm.object_at = np.array([0.93, 0.0, 0.5])
    return eng, ctx, TakeOutSession(eng, ctx, cfg, execute=execute, speed=1.0)
def run_take(s, label="water bottle"):
    box = {}
    def go():
        try: box["out"] = s.run(label)
        except Exception as e: box["err"] = e
    th = threading.Thread(target=go, daemon=True); th.start(); return th, box

# 14. execute: unwind J4, detect, reach in, close on it, lift, back to the start
eng, ctx, s = make_take()
start = eng.arm.tool()[:3, 3].copy()
th, box = run_take(s); pump(eng, 3.0); th.join(3)
assert "out" in box, box
plan = box["out"]["plan"]
print(f"14 take_out: J4 unwound to {np.degrees(eng.arm.q[3]):.1f} deg; object centre "
      f"{plan['object_center']}, {plan['object_width_cm']} cm wide; grasp {plan['grasp_tool']} "
      f"(expect (0.93, 0, 0.5)), pre-grasp {plan['pregrasp_tool']}; gripper "
      f"{box['out']['gripper']}; end {box['out']['end_off_cm']} cm from the start")
assert abs(np.degrees(eng.arm.q[3]) - 141.0) < 1e-6
assert np.allclose(plan["grasp_tool"], [0.93, 0.0, 0.5], atol=0.005)
appr, out = eng.arm.carts[0][0], eng.arm.carts[1][0]
print(f"   no fridge_frame -> {plan['corridor']}; approach {plan['approach']}")
assert "corridor_back_m" in plan["corridor"]
assert np.allclose(appr[0][0], [0.27, 0, 0.5], atol=0.005)   # backed out 15 cm first
assert np.allclose(appr[-2][0], [0.81, 0, 0.5], atol=0.005) and np.allclose(appr[-1][0], [0.93, 0, 0.5], atol=0.005)
assert np.allclose(out[0][0], [0.93, 0, 0.52], atol=0.005) and np.allclose(out[-1][0], start)
assert box["out"]["gripper"] == 0.55 and box["out"]["end_off_cm"] == 0.0

# 15. dry run: plans and returns, nothing moves (not even the J4 unwind)
eng, ctx, s = make_take(execute=False)
th, box = run_take(s); pump(eng, 3.0); th.join(3)
print("15 dry run: moves", len(getattr(eng.arm, "carts", [])), "joint moves", len(eng.arm.trajs),
      "| grasp", box["out"]["plan"]["grasp_tool"])
assert not getattr(eng.arm, "carts", []) and not eng.arm.trajs

# 16. missed: the gripper closes on nothing -> opens, backs out to the start, refused
eng, ctx, s = make_take(); eng.arm.object_at = np.array([0.99, 0.0, 0.5])  # it isn't where it was seen
start = None
th, box = run_take(s); pump(eng, 3.0); th.join(3)
print("16 missed:", box.get("err"), "| gripper", eng.arm.grip, "| last move ends at",
      np.round(eng.arm.carts[-1][0][-1][0], 3))
assert "missed" in str(box["err"]) and eng.arm.grip == 0.0 and len(eng.arm.carts) == 2

# 17. too wide for the gripper: refused before anything moves
eng, ctx, s = make_take(half_w=60)
th, box = run_take(s); pump(eng, 3.0); th.join(3)
print("17 too wide:", box.get("err"))
assert "wide" in str(box["err"]) and not getattr(eng.arm, "carts", [])

# 18. the arm model can't follow the lines: refused before anything moves
_KNOTS["refuse"] = "  RammpArm: waypoint 2/2 step 4/6: IK err 3.1 cm -- nothing sent."
eng, ctx, s = make_take()
th, box = run_take(s); pump(eng, 3.0); th.join(3); _KNOTS["refuse"] = None
print("18 IK refused:", box.get("err"))
assert "straight lines" in str(box["err"]) and not getattr(eng.arm, "carts", [])

# 19. shelves: the camera inside the fridge, the object one shelf (10 cm) lower, 10 cm off the wall.
#     Back out level to the corridor, down there, level in; out the same way
def wall_at(x):
    from fridge_peering_mode.plane_follow import detector_rotation
    return geo.make_transform(detector_rotation([1, 0, 0], [0, 0, 1]), [x, 0.0, 0.5])
def shelf_take(**kw):
    eng, ctx, s = make_take(images=_wrist_images(20, cols=(453, 474), depth_mm=350), **kw)
    eng.arm.T[:3, 3] = [1.03, 0.0, 0.5]                    # tool at x 1.15, inside the fridge
    eng.arm.object_at = np.array([1.53, 0.0, 0.4])
    return eng, ctx, s
eng, ctx, s = shelf_take(); eng.tf.fridge = wall_at(1.6)   # corridor plane: 1.6 - (0.45 + 0.05) = 1.1
th, box = run_take(s); pump(eng, 3.0); th.join(3)
assert "out" in box, box
plan = box["out"]["plan"]; appr, out = eng.arm.carts[0][0], eng.arm.carts[1][0]
fmt = lambda leg: [np.round(p, 2).tolist() for p, _ in leg]
print(f"19 shelves ({plan['corridor']}):\n   approach {fmt(appr)}\n   out      {fmt(out)}")
assert np.allclose([p for p, _ in appr], [[1.1, 0, 0.5], [1.1, 0, 0.4], [1.41, 0, 0.4], [1.53, 0, 0.4]], atol=0.005)
assert np.allclose([p for p, _ in out], [[1.53, 0, 0.42], [1.41, 0, 0.42], [1.1, 0, 0.42], [1.1, 0, 0.5],
                                         [1.15, 0, 0.5]], atol=0.005)
# every move inside the corridor plane (x > 1.1) is level
for first, leg in ((np.r_[1.15, 0, 0.5], appr), (np.r_[1.53, 0, 0.4], out)):
    pts = [first] + [p for p, _ in leg]
    for k, (a, b) in enumerate(zip(pts, pts[1:])):
        is_lift = leg is out and k == 0 and np.allclose(b - a, [0, 0, 0.02], atol=1e-3)
        if max(a[0], b[0]) > 1.1 + 1e-6 and not is_lift:
            assert abs(a[2] - b[2]) < 1e-6, (a, b)
print("   inside the corridor every move is level (but the 2 cm lift off the shelf): ok")

# 20. no live fridge_frame, but the last peer's homing plane: used
eng, ctx, s = shelf_take()
eng.fpm_last_fridge_plane = (np.array([1.0, 0, 0]), np.array([1.6, 0, 0.5]), time.monotonic() - 30)
th, box = run_take(s); pump(eng, 4.0); th.join(3)
print("20 from the last peer:", box["out"]["plan"]["corridor"])
assert "last peer" in box["out"]["plan"]["corridor"]
assert np.allclose(eng.arm.carts[0][0][0][0], [1.1, 0, 0.5], atol=0.005)

# 21. a line of sight 80 deg off the fridge's axis: refused, not backed out along it
eng, ctx, s = shelf_take(); eng.tf.fridge = geo.make_transform(
    __import__("fridge_peering_mode.plane_follow", fromlist=["x"]).detector_rotation(
        [math.cos(math.radians(80)), -math.sin(math.radians(80)), 0], [0, 0, 1]), [1.6, 0.0, 0.5])
th, box = run_take(s); pump(eng, 3.0); th.join(3)
print("21 oblique:", box.get("err"))
assert "oblique" in str(box.get("err")) and not getattr(eng.arm, "carts", [])

# --- the fridge front from odom3d
from fridge_peering_mode import fridge_front as ff
from fridge_peering_mode.plane_follow import detector_rotation
def Rz(deg):
    c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
UP = np.array([0, 0, 1.0])
C_S, R_BOX, SIZE = np.array([1.5, -0.3, 0.6]), Rz(20), np.array([0.5, 0.6, 1.2])  # odom 20 deg off the arm

# 22. the front plane: robot_forward and box_face on a box axis-aligned in an odom 20 deg off the arm
f = ff.front_from_box(C_S, R_BOX, SIZE, np.array([1.0, 0, 0]), UP)
half = (math.cos(math.radians(20)) * 0.5 + math.sin(math.radians(20)) * 0.6) / 2
print(f"22 robot_forward: origin {np.round(f['origin'], 4)} (expect x {1.5 - half:.4f}), width "
      f"{f['width']:.3f}, height {f['height']:.2f}, z axis {np.round(f['R'][:, 2], 3)}, x axis (right) "
      f"{np.round(f['R'][:, 0], 3)}")
assert np.allclose(f["origin"], [1.5 - half, -0.3, 0.6]) and abs(f["height"] - 1.2) < 1e-9
assert np.allclose(f["R"][:, 0], [0, -1, 0]) and np.allclose(f["R"][:, 1], [0, 0, -1])
n = ff.front_normal("box_face", C_S, R_BOX, np.array([1.0, 0, 0]), UP)
f2 = ff.front_from_box(C_S, R_BOX, SIZE, n, UP)
print(f"   box_face: normal {np.round(n, 3)} (the box's x, 20 deg), origin {np.round(f2['origin'], 3)}, "
      f"width {f2['width']:.2f} (expect 0.60)")
assert np.allclose(n, R_BOX[:, 0]) and np.allclose(f2["origin"], C_S - 0.25 * n) and abs(f2["width"] - 0.6) < 1e-9

# 23. FrontTracker on an odom3d message: the box in the scene camera's optical frame -> TF fridge_front_frame
class FakeNode:
    def __init__(self): self._log = Log(); self.subs = {}; self.timers = []
    def get_logger(self): return self._log
    def get_clock(self): return Clock()
    def create_subscription(self, t, topic, cb, qos, callback_group=None): self.subs[topic] = cb
    def create_timer(self, period, cb, callback_group=None): self.timers.append(cb)
def odom3d_msg(c_S, R_S_box, size, score=0.8, cls="fridge", iid="fridge_1", state=0, extra=()):
    o = stubs._Obj
    tf_tree = TF()
    t = tf_tree.lookup_transform("arm_mount", "scene_camera_color_optical_frame", None).transform
    T_SC = geo.transform_from_pq((t.translation.x, t.translation.y, t.translation.z),
                                 (t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w))
    T_CB = geo.invert_transform(T_SC) @ geo.make_transform(R_S_box, c_S)
    q = geo.matrix_to_quat(T_CB[:3, :3]); p = T_CB[:3, 3]
    obj = o(instance_id=iid, perception_class=cls, score=score, state=state, has_pose=True,
            pose=o(position=o(x=p[0], y=p[1], z=p[2]), orientation=o(x=q[0], y=q[1], z=q[2], w=q[3])),
            size=o(x=size[0], y=size[1], z=size[2]), mask_id=0)
    table = o(instance_id="table_2", perception_class="table", score=0.9, state=0, has_pose=True,
              pose=obj.pose, size=obj.size, mask_id=0)
    return o(header=o(frame_id="scene_camera_color_optical_frame", stamp=None),
             objects=[table, obj, *extra])
BUFFER_TF["tf"] = TF()
node = FakeNode()
tracker = ff.FrontTracker(node, dict(PARAMS))
assert tracker.latest() is None
node.subs["/perception/object_detections"](odom3d_msg(C_S, R_BOX, SIZE))
front, age, iid = tracker.latest()
node.timers[0]()
sent = TransformBroadcaster.sent[-1]
print(f"23 tracker: {iid} front {np.round(front['origin'], 4)}; TF {sent.header.frame_id} -> "
      f"{sent.child_frame_id} at ({sent.transform.translation.x:.4f}, {sent.transform.translation.y:.4f}, "
      f"{sent.transform.translation.z:.4f})")
assert iid == "fridge_1" and np.allclose(front["origin"], [1.5 - half, -0.3, 0.6], atol=1e-9)
assert sent.child_frame_id == "fridge_front_frame" and abs(sent.transform.translation.x - (1.5 - half)) < 1e-9
node.subs["/perception/object_detections"](odom3d_msg(C_S, R_BOX, SIZE, score=0.1))  # below front_min_score
assert tracker.latest()[2] == "fridge_1" and np.allclose(tracker.latest()[0]["origin"], front["origin"])
tracker.max_age_s = 0.0; time.sleep(0.01); n_sent = len(TransformBroadcaster.sent); node.timers[0]()
assert tracker.latest() is None and len(TransformBroadcaster.sent) == n_sent   # stale: neither used nor published
print("   below front_min_score ignored; stale: not used, not published")

# 24. scene homing on the front (scene_source auto): ee_link 0.10 m in front, 3/4 across the face
eng, ctx, s = make(scene_homing=True)
tracker.max_age_s = 5.0; node.subs["/perception/object_detections"](odom3d_msg(C_S, R_BOX, SIZE))
eng.fpm_front = tracker
th, box = run_bg(s, teleop=False, max_teleop_s=None)
pump(eng, 2.0); th.join(3)
g = eng.arm.gotos[0][0]
w = f["width"]
expect = np.array([1.5 - half - 0.05, -0.3 - 0.25 * w, 0.6])   # scene_front_standoff_m 0.05
print(f"24 scene homing on the front: goal {np.round(g, 4)} (expect {np.round(expect, 4)}); "
      f"{[m for l, m in eng._log.lines if 'fridge front' in m][0][:70]}...")
assert np.allclose(g, expect, atol=1e-6) and box["out"]["scene_homed"]
sent = eng.arm.obstacles
print(f"   cuRobo's world: {[b['name'] for b in sent[0]]} before planning, {sent[-1]} at the end")
assert len(sent[0]) == 10 and sent[-1] == [] and all(len(x) == 10 for x in sent[:-1])

# 25. take_out's corridor from the front plane: the shelf case of 19 with the front at x 1.15
class FixedFront:
    frame = "fridge_front_frame"
    def __init__(self, front): self.front = front
    def latest(self, max_age_s=None): return (self.front, 0.3, "fridge_1")
    def wait(self, ctx, wait_s): return self.latest()
eng, ctx, s = shelf_take()
eng.fpm_front = FixedFront(ff.front_from_box(np.array([1.4, 0.0, 0.5]), np.eye(3), np.array([0.5, 0.6, 1.2]),
                                         np.array([1.0, 0, 0]), UP))   # front plane x 1.15 -> corridor x 1.10
th, box = run_take(s); pump(eng, 3.0); th.join(3)
plan = box["out"]["plan"]; appr = eng.arm.carts[0][0]
print(f"25 take_out corridor ({plan['corridor']}): approach {[np.round(p, 2).tolist() for p, _ in appr]}")
assert "fridge front" in plan["corridor"]
assert np.allclose([p for p, _ in appr], [[1.1, 0, 0.5], [1.1, 0, 0.4], [1.41, 0, 0.4], [1.53, 0, 0.4]], atol=0.005)

# 26. XYTwist mapping: x right -> u = -x (the camera moves right), y forward -> v up; expo on the
#     magnitude, direction kept; twist and buttons ignored; non-finite -> neutral
eng, ctx, s = make()
cases = [((1.0, 0.0), (-1.0, 0.0)), ((0.0, 1.0), (0.0, 1.0)), ((0.0, -0.5), (0.0, -0.25)),
         ((0.6, 0.8), (-0.6, 0.8)), ((0.3, 0.4), (-0.15, 0.2))]
for (x, y), (u, v) in cases:
    got = s._read_stick(XYTwist(x=x, y=y, twist=1.0, buttons=1))
    assert np.allclose(got, (u, v, 0.0)), ((x, y), got)
assert s._read_stick(XYTwist(x=float("nan"), y=0.5)) == (0.0, 0.0, 0.0)
s2 = make(deadzone=0.2)[2]
assert s2._read_stick(XYTwist(x=0.1, y=0.1)) == (0.0, 0.0, 0.0)
print("26 XYTwist: right -> u -1 (camera right), forward -> v +1 (up), |0.5| -> 0.25 (expo 2), "
      "diagonal keeps direction, twist/buttons ignored, NaN -> neutral, radial deadzone: ok")

# 27. two fridge tracks: an occluded stale one (higher score) and a visible one -> the visible one;
#     the switch is logged with every candidate
node = FakeNode(); tracker = ff.FrontTracker(node, dict(PARAMS)); cb = node.subs["/perception/object_detections"]
cb(odom3d_msg(C_S, R_BOX, SIZE, score=0.9, iid="fridge_8"))                  # first: only fridge_8
stale = odom3d_msg(np.array([0.9, 0.2, 0.3]), np.eye(3), np.array([0.2, 0.2, 0.7]), score=0.95,
                   iid="fridge_8", state=1).objects[1]
cb(odom3d_msg(C_S, R_BOX, SIZE, score=0.6, iid="fridge_3", extra=(stale,)))
front, age, iid = tracker.latest()
sw = [m for l, m in node._log.lines if "now from" in m]
print(f"27 two tracks -> {iid}; {sw[0][:140]}...")
assert iid == "fridge_3" and np.allclose(front["origin"], [1.5 - half, -0.3, 0.6]) and "fridge_8 (occluded" in sw[0]
only_occluded = odom3d_msg(C_S, R_BOX, SIZE, score=0.7, iid="fridge_3", state=1)
cb(only_occluded); assert tracker.latest()[2] == "fridge_3"   # occluded is fine when it is the only one
print("   an occluded track is still used when it is the only fridge (the arm in front of it)")

# 28. the first scene-homing goal can't be planned (IK_FAIL below 0.30 m, like the seat/person
#     boxes): the candidates are planned, nothing moving, and the first that plans is the goal
eng, ctx, s = make(scene_homing=True)
eng.fpm_front = FixedFront(ff.front_from_box(np.array([0.7, 0.1, 0.26]), np.eye(3), np.array([0.2, 0.22, 0.74]),
                                         np.array([1.0, 0, 0]), UP))    # front plane x 0.6, centre z 0.26
eng.arm.unreachable = lambda p: p[2] < 0.30
th, box = run_bg(s, teleop=False, max_teleop_s=None)
pump(eng, 2.0); th.join(3)
g = eng.arm.gotos[0][0]
w = [m for l, m in eng._log.lines if "could not be planned" in m]
print(f"28 IK_FAIL at the first goal: went to {np.round(g, 3)} after {len(eng.arm.plan_goals)} plans; {w[0][:110]}")
assert len(eng.arm.gotos) == 1 and abs(g[2] - 0.36) < 1e-6 and abs(g[0] - 0.55) < 1e-6   # +0.1 m, 0.05 m standoff

# 29. none can be planned: skipped with the reason, nothing moves, then as before (search)
eng, ctx, s = make(scene_homing=True)
eng.fpm_front = FixedFront(ff.front_from_box(np.array([0.7, 0.1, 0.26]), np.eye(3), np.array([0.2, 0.22, 0.74]),
                                         np.array([1.0, 0, 0]), UP))
eng.arm.unreachable = lambda p: True
th, box = run_bg(s, teleop=False, max_teleop_s=None)
pump(eng, 2.5); th.join(3)
w = [m for l, m in eng._log.lines if "could plan none" in m]
print(f"29 none reachable: {len(eng.arm.plan_goals)} plans, 0 moves; {w[0][:120]}...")
assert not eng.arm.gotos and len(eng.arm.plan_goals) == len(s._front_candidates()) and "IK_FAIL" in w[0]

# 30. start inside the J4 margin AND the first goal unreachable: planned from the unwound joints,
#     then J4 is unwound for real and the reachable goal is used
eng, ctx, s = make(scene_homing=True)
eng.fpm_front = FixedFront(ff.front_from_box(np.array([0.7, 0.1, 0.26]), np.eye(3), np.array([0.2, 0.22, 0.74]),
                                         np.array([1.0, 0, 0]), UP))
eng.arm.unreachable = lambda p: p[2] < 0.30; eng.arm.q[3] = 2.539
th, box = run_bg(s, teleop=False, max_teleop_s=None)
pump(eng, 4.0); th.join(3)
print(f"30 J4 margin + IK_FAIL: J4 unwound to {eng.arm.q[3]:.3f}, went to {np.round(eng.arm.gotos[0][0], 3)}")
assert abs(eng.arm.q[3] - 2.42) < 1e-9 and abs(eng.arm.gotos[0][0][2] - 0.36) < 1e-6

# --- the wheelchair base in SHARED (base_shared.py) against a simulated MIB
from fridge_peering_mode.base_shared import SharedBase
MS = MibStatus
class FakeMib:
    """The MIB's state machine as its docs describe it, ticking MibStatus + ControlStatus."""
    def __init__(self, state=MS.SYSTEM_STATE_ENABLED):
        self.state, self.gen, self.owner, self.token, self.estopped = state, 0, "", None, False
        self.drive_cmds, self.releases, self.subs, self.timers, self.alive = [], 0, {}, [], True
    # the node's side
    def get_logger(self): return self.log
    def create_subscription(self, t, topic, cb, qos, callback_group=None): self.subs[topic] = cb
    def create_timer(self, period, cb, callback_group=None): self.timers.append(cb)
    def create_publisher(self, t, topic, qos):
        assert topic == "/rammp/drive_command"
        return stubs._Obj(publish=self.on_drive)
    def create_client(self, t, name, callback_group=None):
        mib = self
        class C:
            srv_name = name
            def wait_for_service(self, timeout_sec): return True
            def call_async(self, req):
                res = mib.on_acquire(req) if name == "/base/acquire_control" else mib.on_release(req)
                return stubs._Obj(add_done_callback=lambda cb: cb(None), result=lambda: res)
        return C()
    # the MIB's side
    def on_acquire(self, req):
        if self.estopped:
            return stubs._Obj(accepted=False, token=[0] * 16, generation=self.gen, message="e-stopped")
        self.gen += 1; self.owner = req.owner_id; self.token = list(range(self.gen, self.gen + 16))
        return stubs._Obj(accepted=True, token=np.array(self.token, dtype=np.uint8), generation=self.gen, message="")
    def on_release(self, req):
        self.releases += 1
        if req.token == self.token:
            self.owner, self.token = "", None
            if self.state in (MS.SYSTEM_STATE_SHARED, MS.SYSTEM_STATE_AUTONOMOUS): self.state = MS.SYSTEM_STATE_IDLE
            return stubs._Obj(released=True, message="")
        return stubs._Obj(released=False, message="not the live token")
    def on_drive(self, cmd):
        self.drive_cmds.append(cmd.request)
        if cmd.request == DriveCommand.REQUEST_SHARED and self.state in (1, 2, 7): self.state = MS.SYSTEM_STATE_SHARED
        elif cmd.request == DriveCommand.REQUEST_DISABLE and self.state in (2, 4, 5):
            self.state = MS.SYSTEM_STATE_IDLE; self.owner, self.token = "", None
    def estop(self):
        self.state, self.estopped, self.owner, self.token = MS.SYSTEM_STATE_ESTOP, True, "", None
    def tick(self):
        if not self.alive: return
        self.subs["/rammp/mib/status"](stubs._Obj(system_state=self.state, error_message="No error"))
        self.subs["/base/control_status"](stubs._Obj(owned=self.token is not None, owner_id=self.owner,
                                                     generation=self.gen, estopped=self.estopped))
        for t in self.timers: t()
def run_mib(mib, stop):
    while not stop.is_set(): mib.tick(); time.sleep(0.05)
def shared(state=MS.SYSTEM_STATE_ENABLED):
    mib = FakeMib(state); mib.log = Log()
    base = SharedBase(mib, dict(PARAMS)); stop = threading.Event()
    threading.Thread(target=run_mib, args=(mib, stop), daemon=True).start(); time.sleep(0.15)
    return mib, base, stop

# 31. ENABLED (the user driving) -> acquire, SHARED: ours, the chair still; exit -> released, IDLE
mib, base, stop = shared()
ok, why = base.enter(Ctx(), 3.0)
print(f"31 enter from ENABLED: {ok} {why!r}; MIB {base.state_name()}, owner {mib.owner!r}, check {base.check()!r}")
assert ok and mib.state == MS.SYSTEM_STATE_SHARED and base.check() == "" and mib.owner == "fridge_peering_mode"
assert DriveCommand.REQUEST_SHARED in mib.drive_cmds and base.token == mib.token   # numpy -> plain ints, same token
n_shared = mib.drive_cmds.count(DriveCommand.REQUEST_SHARED); time.sleep(1.2)
assert mib.drive_cmds.count(DriveCommand.REQUEST_SHARED) == n_shared, "kept asking after the answer"
base.exit(); time.sleep(0.3)
print(f"   exit: released {mib.releases}x, MIB {base.state_name()}; then {base.check()!r}")
assert mib.state == MS.SYSTEM_STATE_IDLE and mib.releases == 1 and base.check() == "the base is not ours"
stop.set()

# 32. already SHARED (another node's): the acquire alone takes it, no SHARED request needed
mib, base, stop = shared(MS.SYSTEM_STATE_SHARED)
ok, _ = base.enter(Ctx(), 3.0)
print(f"32 already SHARED: {ok}, SHARED requests sent {mib.drive_cmds.count(3)}")
assert ok and base.check() == ""; base.exit(); stop.set()

# 33. the e-stop mid-action: lost (and not re-requested)
mib, base, stop = shared(); base.enter(Ctx(), 3.0); mib.estop(); time.sleep(0.3)
why = base.check(); print(f"33 e-stop: {why!r}; SHARED requests after it: "
                          f"{mib.drive_cmds[-3:]}")
assert why and "SHARED" in why or "revoked" in why
n = mib.drive_cmds.count(3); time.sleep(1.0); assert mib.drive_cmds.count(3) == n
base.exit(); stop.set()

# 34. another node acquires: our token is dead
mib, base, stop = shared(); base.enter(Ctx(), 3.0)
mib.on_acquire(_Srv(owner_id="nav")); time.sleep(0.3)
print(f"34 another grant: {base.check()!r}"); assert "another grant" in base.check()
base.exit(); stop.set()

# 35. the MIB goes quiet: lost after base_status_timeout_s
mib, base, stop = shared(); base.enter(Ctx(), 3.0); mib.alive = False; time.sleep(1.7)
print(f"35 MIB quiet: {base.check()!r}"); assert "no /rammp/mib/status" in base.check()
mib.alive = True; base.exit(); stop.set()

# 36. e-stopped at the start: acquire refused -> not entered, nothing asked, no DISABLE
mib, base, stop = shared(); mib.estop()
ok, why = base.enter(Ctx(), 1.0)
print(f"36 e-stopped: {ok} {why!r}; drive commands {mib.drive_cmds}")
assert not ok and "refused" in why and mib.drive_cmds == []
base.exit(); assert mib.drive_cmds == [] ; stop.set()

# 37. teleop ends with the arm holding when the base stops being SHARED mid-teleop
eng, ctx, s = make(); eng.tf.fridge = fridge_T()
lost = {"why": ""}; eng.fpm_base_lost = lambda: lost["why"]
th, box = run_bg(s, teleop=True, max_teleop_s=10.0)
pump(eng, 1.5, axes=(1.0, 0, 0, 0, 0)); assert s._mode == "wall" and th.is_alive()
lost["why"] = "the base left SHARED (ESTOP: e-stop pressed)"
pump(eng, 0.5); th.join(2)
err = box.get("err")
print(f"37 base lost in teleop: {getattr(err, 'error_code', None)}: {err}; stream closed, arm v {np.round(eng.arm.v, 3)}")
assert getattr(err, "error_code", None) == "base_not_shared" and not np.any(eng.arm.v)

# 38. the 5 cm standoff: scene homing on the front puts ee_link 0.05 m in front of the plane
eng, ctx, s = make(scene_homing=True)
eng.fpm_front = FixedFront(ff.front_from_box(np.array([1.2, 0.0, 0.6]), np.eye(3), np.array([0.4, 0.6, 1.2]),
                                         np.array([1.0, 0, 0]), UP))   # front plane x 1.0
th, box = run_bg(s, teleop=False, max_teleop_s=None); pump(eng, 2.0); th.join(3)
print(f"38 standoff: scene goal x {eng.arm.gotos[0][0][0]:.3f} (front plane at 1.000)")
assert abs(eng.arm.gotos[0][0][0] - 0.95) < 1e-9

# --- 6. search frame looking down 45 deg: standoff axis is level
R = geo.axis_angle_matrix([0, 1, 0], math.radians(45)) @ np.column_stack([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
T = search_frame(R, np.zeros(3), [0, 0, 1], [0, 0, 1])
print("6 pitched-down camera: plane z =", np.round(T[:3, 2], 3), "(level)")
assert abs(T[2, 2]) < 1e-9
print("ALL OK")
