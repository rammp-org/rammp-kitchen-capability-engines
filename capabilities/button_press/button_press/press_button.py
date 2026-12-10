"""One press run: find the target button, plan and check every move, then press it and come back.

node.Capability runs press_button() for each press_button action. Nothing moves unless the node's
allow_execute parameter is true (a dry run otherwise), and someone stands at the e-stop for every
run that moves.

Steps:
  1. preflight   the arm may be commanded (not e-stopped), tool frame consistent, gripper
                 closed, camera_info and tf available
  2. first look  a rough button position + panel normal from the first source that works: the
                 fixed scene camera (scene_finder; default, far="scene") or the wrist camera's
                 domes (dome_pattern). This sets the PANEL FRAME: origin = the button, z = out
                 of the panel, y = up
  3. stage       always after a scene-camera estimate, otherwise when the camera is further
                 than CLOSE_VIEW_M: move (cuRobo) to a pose in front of the button and re-detect
                 the domes from ~25 cm. The press is only ever planned from the domes
  3b. choose     only with a chooser (choose_on_screen): the arm holds still while the user picks
                 one of the five measured domes on the screen (dome_choice.py); the panel frame
                 moves to that dome, from the same measurement. No UI: the target, as before
  4. plan        pre-press tool pose: straight in along the normal, fingertips STANDOFF_M in front
                 of the button (prepress_pose), then PREPRESS_IN_M closer (the measured touch depth); the
                 approach and every press stroke are solved and gated in the sim before anything moves
                 (the approach's clearance only down to PREPRESS_IN_M short of the spot)
  5. go          straight line to the pre-press spot, wrist turning to face the panel
  6. press       `presses` times: in along the normal until the wrist torques feel the button,
                 push_mm further (or until stop_nm); between presses PRESS_BACKOFF_M back off the button
  7. return      back to the start JOINTS (Run.go_home), unless no_return

A dry run that needs staging stops after checking the staging goal: the rest can only be planned
from the re-detect. Any failed check raises Abort, and the arm goes back to where it started first
(Run.go_home: straight out from the panel when close to it, then cuRobo to the start joints); a press
its checks stopped goes back to the pre-press spot before that. A motion that was sent and failed
(MotionFailed: the driver's error, an e-stop, control lost), a Stop or cancel, or bad arm state
(ArmError) leaves the arm holding where it is -- except a cuRobo plan refused before anything moved.
A cuRobo move refused because a joint sits at its limit turns that joint off it first and tries once
more. The pre-press offset is stored relative to the button, so one measurement serves every button.
"""

from __future__ import annotations

import json
import multiprocessing
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import rammp_arm
from geometry_msgs.msg import PoseStamped
from scipy.spatial.transform import Rotation

from button_press import Abort, MotionFailed, button_model, dome_choice, dome_pattern, say, scene_finder, set_tee
from button_press.collision import Clearance, PlannerWorld, microwave_boxes
from button_press.collision import describe as describe_boxes
from button_press.geometry import PlaneFitError, max_joint_delta_deg
from button_press.kinematics import MAX_IK_ERR_M
from button_press.panel_frame import (
    describe,
    from_panel,
    panel_frame,
    pose_path,
    rot_angle_deg,
    rot_from_panel,
    to_panel,
)
from button_press.perception import (
    DEPTH_TOPIC,
    DETECTION_FRESH_S,
    DETECTION_MIN_SCORE,
    DETECTIONS_TOPIC,
    FRESH_S,
    SCENE_COLOR_FRAME,
    SCENE_DEPTH_FRAME,
    SCENE_DEPTH_TOPIC,
    SCENE_NS,
    Perception,
    frame_of,
    microwave_box,
    scene_frame_from_msgs,
    to_bgr_depth,
)
from button_press.press_arm import (
    CART_SPEED,
    CONTACT_MAX_TOUCH_M,
    CONTACT_MIN_TOUCH_M,
    CONTACT_PUSH_M,
    CONTACT_STOP_NM,
    GRIPPER_CLOSED_ABOVE,
    MIN_DURATION_S,
    TRACK_ABORT_M,
    PressArm,
    clear_of_limit,
)

# ---- the pre-press spot, in the panel frame (x right, y up, z out of the panel; origin = button)
# COMPUTED, not hand-measured (2026-11-09): the tool straight in along the panel normal, the closed fingertips
# STANDOFF_M in front of the button, aimed at the button's centre + prepress_aim_mm (the node parameter: a
# per-rig sideways correction, x right / y up on the panel, for a wrist camera mount that is off). The
# hand-measured constants this replaces (PREPRESS_EE_OFFSET_M / PREPRESS_EE_QUAT_PANEL, last on the HERL bench
# 2026-10-13; see git history) absorbed each rig's camera bias, and put the fingertip cm INTO the panel on
# another rig. The tool's roll about the normal is the one those measured poses had (170.6 deg, rounded to
# 180): tool x = -panel x, tool y = panel y, tool z = -panel z (into the panel).
STANDOFF_M = 0.02
# Fingertip = tool frame + FINGERTIP_PAST_TOOL_M along the tool z: the closed 2F-85 fingertips, measured on
# flatbot 2026-11-06 (fridge capability, docs/TESTING.md: "the closed fingertips touch 4.1 cm past the tool
# frame"). Was 0.0265, a per-rig fit that absorbed the HERL bench's depth error.
FINGERTIP_PAST_TOOL_M = 0.041
PREPRESS_TOOL_R_PANEL = np.diag([-1.0, 1.0, -1.0])  # the tool's axes (columns) in the panel frame
# Look and press from above. Every motion (staging, lead-in, pre-press, the press stroke, the back-out) is
# built in the panel frame TILTED this far about the panel's x (right) axis, so "out" points out AND up:
# the tool looks down at the buttons and presses along its own axis, diagonally down into the panel, the
# top edge of the closed fingertips leading. The collision boxes and the fingertip's clearance from the
# panel keep the measured panel frame. 0 = the straight-in press. On gen_1_5 2026-12-08 the straight
# press had no IK with the chair parked closer than about 0.90 m from the button; 30 reached from 0.85 m.
PRESS_PITCH_DOWN_DEG = 15.0


def motion_frame(R):
    """The panel frame the motions are built in: R tilted PRESS_PITCH_DOWN_DEG about its x axis."""
    t = np.radians(PRESS_PITCH_DOWN_DEG)
    c, s = float(np.cos(t)), float(np.sin(t))
    return np.asarray(R) @ np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])


MIN_PREPRESS_FINGERTIP_CLEAR_M = 0.01  # pre-press fingertip must be at least this far out of the fitted plane
# The spot the press starts from: the computed pre-press spot (STANDOFF_M, checked against the guard above) moved
# this much further in along the press axis. On gen_1_5 2026-12-08 the touch came 28.7-32.1 mm into the stroke
# on every press (2 cm modelled, plus the wrist torques' 2-4 mm lag): the fitted plane reads the panel ~1 cm
# nearer than the fingertip meets it. 20 mm puts the touch ~10 mm in, the 1 cm/s stroke ~2 s shorter. If the
# wrist camera's depth or hand-eye changes, check it again with a presses: 0 run before pressing.
PREPRESS_IN_M = 0.020
# Pressing again: back this far off the button from where the press stopped, not to the spot, and press from there
# (the early-touch guard is off for that press: the button is all that is in front of it). The user's choice
# 2026-12-08. After the last press the back-out to the start goes straight out from the button.
PRESS_BACKOFF_M = 0.005
PRESS_BACKOFF_S = 0.4  # that leg's duration (MIN_DURATION_S's 1 s is for longer legs)
# ---- refusals before anything moves
# No cap on the start -> staging / pre-press distance (removed 2026-10-12 at the user's request; was
# 0.40 m): every point of the straight line is still gated (reach, z band, joint limits, IK, joint
# step). Nothing checks collisions along it -- watch long moves.
MAX_GOTO_ROT_DEG = 45.0  # wrist turn on the way
# Where a leg may end relative to its target before the run holds. The approach and the press keep
# TRACK_ABORT_M (1 cm). Staging, bail and back-to-start only need to end near their target: the
# re-detect works from wherever staging actually stops. Long moves (50 cm, 2026-10-12) ended
# 0.5-1.05 cm off with the driver reporting success.
LOOSE_TRACK_ABORT_M = 0.05
# ---- far start: stage closer and re-detect before planning the approach
# From ~40 cm the detection is biased: on 2026-10-03 the same, unmoved button came out 1.2 cm
# lower from 39 cm than from 20 cm (normal z 0.154 vs 0.112) -- a button-width miss, and it put
# the goal under the Z floor. 2026-09-27 saw 2-3 cm at 40 cm. 17-22 cm is the validated range.
CLOSE_VIEW_M = 0.25  # camera -> button beyond this: stage first
# (No "jump check" comparing the staging re-detect with the far estimate: removed 2026-10-12. A
# wrong dome assignment shifts the button ~2 cm, but correct far estimates were off by 0.7-4.2 cm
# (front 34 cm .. side 50 cm), so the shift cannot tell them apart; it stopped a correct run on a
# rotated microwave. dome_pattern's blob size check and the frame agreement are the guards.)
STAGE_OUT_M = 0.10  # staging pose = pre-press pose this much further out: camera ~25.5 cm, in
# the 23-26 cm range every good re-detect came from. Was 0.08 (~23.5 cm):
# a far estimate that read the panel deep put the camera at 21.8 cm, under
# dome_pattern's MIN_RANGE_M 0.22, and the re-detect found nothing (2026-10-12)
RETRY_BACKOFF_M = 0.03  # re-detect at staging failed: back straight out this far and try once more
# Leaving the panel: cuRobo's world has no microwave. 2026-10-14 the return to start handed the
# whole move to cuRobo with the fingertips 2 cm from the button, and its path swept the gripper
# into the microwave. So before any cuRobo move that starts at the panel (back to start, bail
# from the approach), back straight out this far along the panel normal first -- the approach
# in reverse, sim-gated and at this package's own speed -- and back to the pre-press spot after an
# aborted stroke in a straight line, never through cuRobo.
RETREAT_OUT_M = 0.12
HOME_TOL_DEG = 1.0  # go_home: the arm is home when every joint is within this of its start
# The wrist camera: box-opening's D405 mount. Was "camera_color_optical_frame" (this package's own hand-eye
# node); 2026-10-15 the restarted arm driver began publishing the Kinova vision module's frames under that
# name, pointing 90 deg sideways, and a run without camera_frame put the button 57 cm off.
CAMERA_FRAME = "wrist_d405_color_optical"
# ... and the same on the way in: cuRobo only takes the arm to a lead-in point this much further out
# than the staging pose (along the panel normal), then a straight sim-checked line goes the rest of the
# way in. With the microwave on the raised counter (top ~0.29 m), cuRobo's own path to the staging
# pose swung the arm into the microwave's top (2026-10-15). lead_in 0 = the old single cuRobo move.
# Off since 2026-11-18: cuRobo now has the microwave and its counter in its world before this move
# (set_obstacles), and the stop 10 cm out cost a second leg (~1.6 s) on every run. Was 0.10, and 0.20
# before 2026-10-15.
STAGE_LEAD_IN_M = 0.0
LEAD_IN_SPEED_MPS = 0.15  # the straight lead-in leg (free air, away from the microwave): 2.5 x CART_SPEED
# Faster (the user, 2026-12-08/09): every cuRobo move (staging, the lead-in point, back to start) asks for this
# speed_scale itself, in place of the deployment's arm.go_to_speed_scale (0.3); its world has the microwave and
# counter (set_obstacles).
CUROBO_SPEED_SCALE = 0.6
APPROACH_SPEED_MPS = 0.12  # the straight leg from staging to the pre-press spot: 2 x CART_SPEED
# (no settle sleep: the re-detect only takes frames captured after the arm stopped -- see `after`)
# ---- scene camera (far/first look; see scene_finder.py): the fixed Orbbec Gemini finds the
# microwave's front wherever it stands; good to a few cm, for staging only.
SCENE_FRAMES = 5  # frames looked at (~0.4-0.7 s each on the Jetson)
SCENE_MIN_FITS = 4  # ... of which this many must find the front
SCENE_MIN_FITS_DETECTED = 3  # ... when the segmenter's box narrowed the search (it already found the microwave)
SCENE_MAX_SPREAD_M = 0.02  # and agree on the button to within this
SCENE_MAX_NORMAL_SPREAD_DEG = 5.0  # and on the normal to within this
SCENE_TIMEOUT_S = 8.0
SCENE_STAGE_OUT_M = 0.05  # staging = pre-press this much further out: the fingertip ~7 cm in front of the
# panel (the pre-press fingertip is ~2 cm out), by the CORRECTED scene estimate
# (SCENE_NORMAL_CORRECTION_M). The wrist camera is then ~25 cm away (domes: >= 22).
# History 2026-10-15: 0.15 / 0.25 / 0.35 / 0.27 against the uncorrected estimate.
# The scene camera's button against the wrist camera's (wrist - scene, base xyz) when the button model found
# the button in the scene frames (button_model.scene_button). Three runs on gen_1_5 2026-12-08, cm:
# 0.8 -7.5 -1.8 / 0.7 -4.1 -1.7 / 1.2 -4.9 -3.3. The pixel is right (the scene finder's and the model's agree
# within 1 px), so this is the two cameras' mounts disagreeing: it goes when the scene camera is calibrated.
# With it the wrist look found the button 2.3-2.6 cm from the scene estimate (about 12 without).
SCENE_TO_WRIST_M = (0.0, -0.055, -0.023)
SCENE_NORMAL_CORRECTION_M = 0.09  # the scene estimate is moved this far toward the arm along its normal: in every
# good run 2026-10-15 the wrist found the button 9-15 cm CLOSER than the scene camera
# (14-15 cm until 15:40, ~9 cm since 16:34). The smallest is used, so what is left
# of the error only ever leaves the fingertip further out than planned, never closer.
SCENE_MIN_BUTTON_Z_M = 0.10  # a scene estimate is raised to at least this before staging. The scene z is off
# by -3..+5 cm (10-14: 0.10-0.13 vs the wrist's ~0.08; 10-15: 0.05), and staging
# at 0.045 was IK_FAIL (flange near the table) while every 10-14 staging at >= 0.10
# reached and the wrist re-detect found the domes. Too high is harmless, too low is not
# The looks' CPU work (scene_finder.find_microwave, ~0.3 s a frame on the Jetson; dome_pattern.panel_plane, 0.07-0.37 s)
# runs in a pool of worker processes forked at the start of each run, a frame per worker as the frames arrive. Threads
# share Python's lock: 5 scene frames took 1.2 s on threads against 1.5 s one after another (snorlax, 2026-12-08).
# The button model stays in the node (a forked worker cannot use its GPU). 0 = everything in the node, one by one.
# OFF for now: forked from the running node (the model loaded, GBs in memory) the workers ran numpy 3-5x slower and
# the fork took ~1 s, so the scene look took 8-9 s against ~1.5 s in the node (snorlax, 2026-12-09). Workers forked
# from a small clean process (forkserver) are the fix to try.
LOOK_WORKERS = 0
LOOK_RESULT_TIMEOUT_S = 10.0  # a frame's result not back after this: the pool stopped answering
DOME_FRAMES = 7  # frames looked at per measurement
DOME_MIN_FITS = 5  # ... of which this many must fit all 5 domes
DOME_MAX_SPREAD_PX = 3.0  # and agree on the target pixel to within this, or within
DOME_SPREAD_FRAC = 0.3  # this x the dome spacing if larger. A dome's highlight can split and
# flicker between two spots ~0.25 spacing apart (rotated microwave,
# 2026-10-12: 12-13 px of a 47 px spacing, still arm); a wrong dome
# assignment is >= 1 spacing away, so it is still refused
# ---- motion
# Panel front face is near-vertical; a fitted normal with |z| above this is a bad fit.
MAX_PANEL_NORMAL_Z = 0.5
# Paths are chunked so no point moves more than RAY_STEP_MAX_M or turns more than
# ROT_STEP_MAX_DEG: how many joint degrees a centimetre costs depends on the posture (~5 deg/cm
# at the 2026-09-21 close standoff), and a merely LONG move must not trip the 10 deg joint gate.
# Press strokes use the finer SMOOTH_PRESS_SPACING_M below instead.
RAY_STEP_MAX_M = 0.01
ROT_STEP_MAX_DEG = 4.0
# Press strokes use finer spacing (was arm.SMOOTH_PRESS_SPACING_M, for Kortex's final-waypoint taper).
# Under RAMMP the driver interpolates linearly in JOINT space between the pre-checked points, so
# denser points keep the 1 cm stroke closer to the straight line along the normal.
SMOOTH_PRESS_SPACING_M = 0.003


@dataclass
class Args:
    """One run's settings: the action's params (target, presses, no_return) and the node's
    parameters. The defaults are what a run uses when nothing overrides them."""

    target: str = "start_30s"
    execute: bool = False  # actually move the arm (the node's allow_execute)
    presses: int = 1  # 0 = go to the spot and come back without pressing
    no_return: bool = False  # stay at the pre-press spot at the end
    log_dir: str = ""  # a folder per action in this directory (run.jsonl, console.log, bag/); "" = none
    # the button model runs the TensorRT engine built into this directory, else its weights on torch; "" = torch
    button_engine_dir: str = button_model.ENGINE_DIR
    record_bag: bool = False  # with log_dir: a rosbag of the run in its folder (bag.py)
    bag_frame_hz: float = 1.0  # camera frames a second in the rosbag (the cameras run at 15)
    mount_rpy_deg: tuple = (0.0, 0.0, 0.0)  # the arm base's orientation in rammp_arm.FRAME (mount.yaml)
    camera_frame: str = CAMERA_FRAME  # the wrist camera's optical frame in tf; "" = the image's own
    camera_ns: str = "/wrist_camera"
    depth_topic: str = DEPTH_TOPIC  # wrist depth aligned to colour, relative to camera_ns
    far: str = "scene"  # first look: "scene" (falls back to the wrist camera) or "wrist"
    scene_ns: str = SCENE_NS
    scene_depth_topic: str = SCENE_DEPTH_TOPIC
    detections: bool = True  # narrow the scene search to the segmenter's microwave box
    push_mm: float = CONTACT_PUSH_M * 1000.0  # contact press: at most this far past the touch
    stop_nm: float = CONTACT_STOP_NM  # contact press: stop when a wrist torque is this far off
    lead_in: float = STAGE_LEAD_IN_M  # cuRobo only to a point this much further out than staging
    stage_out: float | None = None  # scene estimate: stage this far out (None = SCENE_STAGE_OUT_M)
    # the pre-press spot this far off the button's centre, x right / y up in the motions' (pitched) frame, mm.
    # gen_1_5 2026-12-08: the closed 2F-85 has a gap between its fingertips, so a centred press pushes
    # nothing: 7 right puts the left fingertip on the button; 11 down puts the fingertips' top edge, which
    # leads in the pitched press, on its centre line
    prepress_aim_mm: tuple = (7.0, -11.0)
    # the user picks the button on the screen at the staging pose (Run.chooser); `target` is then only where staging
    # aims, and what is pressed when there is no UI to choose on
    choose_on_screen: bool = False


def start_bag(engine, run_dir, args):
    """The run's rosbag (bag.RunBag) in run_dir/bag, or None (said why): too little disk, or rosbag2 missing. A run
    is never refused for its bag."""
    try:
        from button_press import bag  # here, not at import: rosbag2, which the offline tests don't have
    except ImportError as e:
        say(f"  WARNING: no rosbag this run ({e})")
        return None
    gb = bag.free_gb(run_dir)
    if gb < bag.MIN_FREE_GB:
        say(f"  WARNING: no rosbag this run: {gb:.1f} GB free under {run_dir} (< {bag.MIN_FREE_GB:g})")
        return None
    scene = args.scene_ns if args.far == "scene" else None
    cams, extra = bag.topics(args.camera_ns, args.depth_topic, scene, args.scene_depth_topic)
    try:
        rec = bag.RunBag(engine, run_dir, cams, args.bag_frame_hz, extra)
    except Exception as e:  # noqa: BLE001 -- a run is never refused for its bag
        say(f"  WARNING: no rosbag this run ({type(e).__name__}: {e})")
        return None
    say(f"  rosbag: recording into {run_dir / 'bag'} ({len(rec.topics)} topics)")
    return rec


class Run:
    """One press run: the action's camera subscriptions (Perception), the arm (PressArm) and an
    optional run folder in args.log_dir: run.jsonl (every check's record), console.log (every progress line)
    and bag/ (a rosbag of the run, bag.py).

    `engine`: the running CapabilityEngine; `kin`: its Kinematics; `checkpoint`: the action's
    ctx.checkpoint; `step(phase, fraction, pausable)`: reports progress (ctx.progress); `chooser(run, domes, frame)`:
    the user's choice of dome at the staging pose (choose_button), or None for no choice (the target is pressed)."""

    def __init__(self, args, engine, kin, checkpoint, step=lambda *_: None, chooser=None):
        self.args = args
        self.checkpoint, self.step = checkpoint, step
        self.chooser = chooser
        # The latest dome measurement (measure_panel_frame_domes), for the choice: the five domes in the image
        # (dome_choice.Domes), each dome's centre in the arm base frame, the panel normal, and the colour image.
        self.domes = None
        self.domes_base = None
        self.domes_normal = None
        self.domes_frame = None
        self._log_f = None
        self._log_lock = threading.Lock()  # scene frames are searched on worker threads
        self.log_path, self.run_dir, self.bag, self._console = "", None, None, None
        if args.log_dir:
            self.run_dir = Path(args.log_dir) / f"press_{time.strftime('%Y%m%d_%H%M%S')}"
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.log_path = str(self.run_dir / "run.jsonl")
            self._log_f = open(self.log_path, "a")  # noqa: SIM115 -- closed by close()
            self._console = open(self.run_dir / "console.log", "a")  # noqa: SIM115 -- closed by close()
            set_tee(self._console)
            if args.record_bag:
                self.bag = start_bag(engine, self.run_dir, args)
        self.arm = PressArm(engine.arm, kin, args.execute, checkpoint)
        # The microwave and its counter: cuRobo's world for the long moves, and the clearance check of the
        # straight legs (collision.py). Set from each panel estimate by set_obstacles().
        self.world = PlannerWorld(engine.arm)
        self.clear = None
        self.per = Perception(
            engine,
            checkpoint,
            rammp_arm.FRAME,
            args.camera_frame,
            args.camera_ns,
            scene_ns=args.scene_ns if args.far == "scene" else None,
            depth_topic=args.depth_topic,
            scene_depth_topic=args.scene_depth_topic,
        )
        # The IK seed is anchored to a posture to stop the redundant arm sliding along its
        # self-motion manifold (see Arm.solve_translation). Set by preflight, refreshed by
        # reanchor_seed() after a big move.
        self.seed_posture = None
        self.q0 = None  # the start joints (preflight): where go_home returns the arm
        self.panel = None  # (button xyz, panel normal out) of the latest estimate: go_home backs out from it
        self.scene_model = False  # the scene estimate's button is the button model's (measure_panel_frame_scene)
        self.pool = None  # the looks' worker processes (start_pool), from the start of the run to close()
        self._look = None  # the scene look's search, started before preflight (start_scene_look)
        self._look_stop = threading.Event()  # ends that search early: the run is over

    def log(self, rec):
        """Append one record (plus a timestamp) to the run log, if there is one."""
        if self._log_f is None:
            return
        rec = dict(rec, t=time.time())
        with self._log_lock:
            self._log_f.write(json.dumps(rec) + "\n")
            self._log_f.flush()

    def start_pool(self):
        """Fork the looks' LOOK_WORKERS worker processes (see LOOK_WORKERS); without them (0, or the fork failed)
        every frame is searched in the node, one after another."""
        if LOOK_WORKERS <= 0:
            return
        try:
            self.pool = multiprocessing.get_context("fork").Pool(LOOK_WORKERS, _worker_init)
        except OSError as e:
            say(f"  WARNING: no look workers ({e}): searching the frames one by one")

    def submit(self, fn, *args, **kwargs):
        """fn(*args, **kwargs) in a worker (start_pool), else here and now. Returns what has .get(timeout)."""
        if self.pool is None:
            return _Done(fn, args, kwargs)
        return self.pool.apply_async(fn, args, kwargs)

    def start_scene_look(self, target, use_detections):
        """Start the scene look's search (search_scene) on its own thread, so it runs while preflight does.
        measure_panel_frame_scene takes its result; close() ends it."""
        ex = ThreadPoolExecutor(1, thread_name_prefix="scene_look")
        self._look = ex.submit(search_scene, self, target, use_detections, self._look_stop.is_set)
        ex.shutdown(wait=False)

    def scene_search(self, target, use_detections):
        """The scene look's search: the one started before preflight (waited for here, where a cancel is checked),
        else one now."""
        look, self._look = self._look, None
        if look is None:
            return search_scene(self, target, use_detections, None)
        while True:
            self.checkpoint()
            try:
                return look.result(timeout=0.1)
            except FutureTimeout:
                continue

    def close(self):
        """End of the action: end the scene look's search and the look workers, drop the scene camera if still
        subscribed, clear the microwave's boxes from cuRobo's world, close the run log."""
        self._look_stop.set()
        if self._look is not None:  # started and never taken: the run ended before the first look
            try:
                self._look.result(timeout=LOOK_RESULT_TIMEOUT_S)
            except Exception:  # noqa: BLE001 -- the run is over: only that it has stopped matters
                pass
            self._look = None
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None
        self.per.stop_scene()
        self.world.clear()
        if self.clear is not None:
            self.clear.close()
            self.clear = None
        if self.bag is not None:
            try:
                frames = self.bag.close()
                say(f"  rosbag: {frames} wrist camera frames -> {self.run_dir / 'bag'}")
            except Exception as e:  # noqa: BLE001 -- the run is over either way
                say(f"  WARNING: the rosbag did not close cleanly ({type(e).__name__}: {e})")
            self.bag = None
        if self._console is not None:
            set_tee(None)
            self._console.close()
            self._console = None
        if self._log_f is not None:
            self._log_f.close()

    def record_end(self, step, error=None):
        """How the run ended, as the last line of console.log and run.jsonl (the bag has the node's log at WARN and
        above, other nodes' too)."""
        if error is None:
            say(f"  run ended OK (last step: {step})")
            self.log({"stage": "end", "result": "ok", "step": step})
            return
        what = f"{type(error).__name__}: {error}"
        say(f"  RUN FAILED at step {step}: {what}")
        self.log({"stage": "end", "result": "failed", "step": step, "error": what})

    def reanchor_seed(self, why):
        """Re-anchor the IK seed posture to the current joints, after a big move.

        A seed far from the arm gives poor IK: a stale one 10.9 cm away added 2-4 mm of error to
        1-4 mm corrections (2026-09-21)."""
        say(f"  IK seed re-anchored to the current posture ({why})")
        if not self.args.execute:
            return  # nothing moved in a dry run, so the preflight anchor is still current
        self.seed_posture = self.arm.joints()

    def preflight(self):
        """Check the arm, gripper, camera and tf before anything moves; Abort lists every problem.

        On an execute run it also closes an open gripper."""
        say("\n== preflight ==")
        a = self.args
        st = self.arm.state()
        grip = float(st.get("gripper_pos", -1))
        problems, info = self.arm.status()
        present = self.arm.gripper_present()
        for line in info:
            say(f"  {line}")
        say(
            f"  gripper_pos    : {grip:.3f}  ({'closed' if grip > GRIPPER_CLOSED_ABOVE else 'NOT closed'})"
            f"{'' if present else '  -- gripper NOT present'}"
        )
        say(
            f"  tool xyz       : {np.round(st['ee_pos'][:3], 3)}  "
            f"joints (deg) {np.round(np.degrees(st['position']), 1)}"
        )
        if grip <= GRIPPER_CLOSED_ABOVE and not present:
            problems.append("gripper must be CLOSED (this presses with the closed fingertips)")
        say("  waiting for camera_info ...")
        if self.per.wait("info", 5, None) is None:
            problems.append("no camera_info")
        # the subscriptions are this action's: with camera_frame "" the tf check needs a frame's frame_id
        if self.per.wait("color", 5, None) is None:
            problems.append("no wrist colour image -- is the wrist camera up?")
        try:
            R_bc = self.per.cam_rotation_in_base()
            say(f"  tf {rammp_arm.FRAME} <- {a.camera_frame}: ok (camera +z in base = {np.round(R_bc[:, 2], 3)})")
        except Abort as e:
            problems.append(str(e))

        if grip <= GRIPPER_CLOSED_ABOVE and present and not problems:
            if a.execute:
                say("  gripper        : open -- closing it (keep clear of the fingers)")
                grip = self.arm.close_gripper()
                say(f"  gripper_pos    : {grip:.3f}  (closed)")
            else:
                say("  gripper        : open -- an execute run closes it here (dry run: left as it is)")

        start_joints = self.arm.joints()
        self.seed_posture = start_joints
        self.q0 = start_joints
        self.log(
            {
                "stage": "preflight",
                "status": info,
                "gripper": grip,
                "problems": problems,
                "start_joints": start_joints.tolist(),
                "ee_pos": list(map(float, st["ee_pos"])),
            }
        )
        if problems:
            for pr in problems:
                say(f"  PREFLIGHT FAIL: {pr}")
            raise Abort("preflight failed -- nothing commanded: " + "; ".join(problems))
        say("  preflight OK")

    def set_obstacles(self, origin, R, label):
        """The microwave and its counter from this panel estimate: the clearance check's boxes, and (execute runs)
        cuRobo's world. Abort if the driver's model and the gating sim disagree, or the planner refuses the world."""
        boxes = microwave_boxes(origin, R, self.args.target)
        self.panel = (np.asarray(origin, dtype=float), np.asarray(R[:, 2], dtype=float))
        if self.clear is not None:
            self.clear.close()
            self.clear = None
        self.clear = Clearance(boxes)
        self.clear.check_model(self.arm.kin, self.arm.joints())
        self.log({"stage": "obstacles", "label": label, "boxes": boxes, "pushed": self.args.execute})
        if self.args.execute:
            self.world.push(boxes, label)
        else:
            say(f"  collision model: {describe_boxes(boxes)} ({label}; dry run: not pushed to cuRobo)")

    def check_leg(self, name, start_q, knots):
        """The leg through `knots` from joints `start_q` clear of the microwave and counter (Clearance.check_leg).
        Abort if it isn't, or if no panel estimate has set the obstacles yet."""
        if self.clear is None:
            raise Abort(f"{name}: no collision model yet -- arm not commanded")
        d, where = self.clear.check_leg(name, [np.asarray(start_q, dtype=float)] + [np.asarray(k) for k in knots])
        self.log({"stage": "clearance", "leg": name, "clearance_m": d, "closest": where})
        return d, where

    def pose_path(self, p0, R0, p1, R1, spacing=RAY_STEP_MAX_M):
        """Straight-line (xyz, R) points from one tool pose to another, chunked so that no
        point moves more than `spacing` or turns more than ROT_STEP_MAX_DEG."""
        return pose_path(p0, R0, p1, R1, spacing, ROT_STEP_MAX_DEG)

    def move(
        self,
        path,
        name,
        track_abort_m=TRACK_ABORT_M,
        cart_speed=CART_SPEED,
        collide=True,
        min_duration_s=MIN_DURATION_S,
        check_points=None,
    ):
        """Execute one straight leg: re-check `path` in the sim from the arm's actual pose (and, `collide`, its
        clearance from the microwave and counter: its first `check_points` points, default all), then send it
        (PressArm.smooth_poses). Dry run: does nothing (press_button already checked it). collide=False only for
        legs that touch the panel on purpose or move straight away from it."""
        if not self.args.execute:
            return
        p_now, R_now = self.arm.ee_pose()
        start = (self.arm.joints(), p_now, R_now)
        _, _, _, knots = self.arm.precheck_poses(path, name, self.log, posture=self.seed_posture, start=start)
        if collide:
            self.check_leg(name, start[0], knots[:check_points])
        self.arm.smooth_poses(
            path,
            knots,
            start,
            name,
            self.log,
            track_abort_m=track_abort_m,
            cart_speed=cart_speed,
            min_duration_s=min_duration_s,
        )

    def at_home(self):
        """True if the arm is at its start joints (within HOME_TOL_DEG on every joint)."""
        return self.q0 is not None and max_joint_delta_deg(self.arm.joints(), self.q0) <= HOME_TOL_DEG

    def go_home(self, why=None):
        """Back to the start JOINTS (preflight's q0), not merely the start pose: the arm's own start
        configuration, so runs do not drift through the redundant arm's postures. Straight out from the
        panel first when the tool is within RETREAT_OUT_M of it (retreat), then cuRobo in joint space
        (a joint at its limit is turned off it first: limit_retry). Nothing if already there or in a dry
        run. Raises Abort / MotionFailed (the arm holds) if it cannot."""
        if not self.args.execute or self.q0 is None or self.at_home():
            return
        if why:
            say(f"  {why} -- going back to the start")
        if self.panel is not None:
            origin, n_out = self.panel
            p, _ = self.arm.ee_pose()
            if float((p - origin) @ n_out) < RETREAT_OUT_M:
                self.retreat(n_out)
        if self.world.loaded is None:
            raise Abort("back to start: cuRobo's world has no microwave in it -- arm not commanded")
        try:
            self.limit_retry(self.go_to_start, "back to start")
        except MotionFailed as e:
            # The start joints themselves have a joint at its limit (the run started there): go home with
            # that joint just off it instead.
            q, joint = clear_of_limit(self.q0, str(e), "GOAL")
            if q is None:
                raise
            off = float(np.degrees(q - self.q0).sum())
            say(f"  the start has {joint} at its limit -- going back with it {off:+.1f} deg off")
            self.q0 = q
            self.limit_retry(self.go_to_start, "back to start")

    def go_to_start(self):
        self.arm.go_to_joints(self.q0, "back to start", self.log, speed_scale=CUROBO_SPEED_SCALE)

    def limit_retry(self, go, name):
        """go(); if cuRobo refused it because a joint is at its limit (nothing moved), turn that joint
        off the limit and go() once more."""
        try:
            return go()
        except MotionFailed as e:
            if not self.arm.turn_off_limit(str(e), name, self.log):
                raise
        return go()

    def retreat(self, n_out, name="back out from the panel"):
        """Straight out along the panel normal n_out, RETREAT_OUT_M, keeping the wrist as it is:
        the way cuRobo may start from (its world has no microwave). Dry run: nothing."""
        if not self.args.execute:
            return
        p, Rm = self.arm.ee_pose()
        self.move(
            self.pose_path(p, Rm, p + RETREAT_OUT_M * np.asarray(n_out, dtype=float), Rm),
            name,
            track_abort_m=LOOSE_TRACK_ABORT_M,
            collide=False,  # straight out along the normal: only away from the panel
        )

    def back_to_spot(self, p_spot, R_spot, why, name="back to the spot", min_duration_s=MIN_DURATION_S):
        """After a press stroke: straight back to the pre-press spot, or `p_spot` the point just off the button a
        press again starts from (never cuRobo, right at the panel), unless already there or in a dry run. If that
        fails too, the arm holds."""
        p_now, R_now = self.arm.ee_pose()
        if not self.args.execute or (np.linalg.norm(p_now - p_spot) < 0.002 and rot_angle_deg(R_now, R_spot) < 2.0):
            return
        say(f"  {why} -- straight back to the pre-press spot")
        # The contact press runs on the driver's own Cartesian controller, which lets the
        # joints drift along the null space: seeded from the old posture, the first point of this
        # leg was a "17 deg joint jump" and the arm was left holding on the button (2026-10-15).
        self.reanchor_seed("after the press")
        self.move(
            self.pose_path(p_now, R_now, p_spot, R_spot, spacing=SMOOTH_PRESS_SPACING_M),
            name,
            track_abort_m=LOOSE_TRACK_ABORT_M,
            collide=False,  # from the button: the stroke reversed, starts touching the panel
            min_duration_s=min_duration_s,
        )

    def long_move(self, p, Rm, name, speed_scale=None):
        """A move that need not be straight (staging, back to start, bail): the driver's
        go_to_ee_pose (cuRobo plans and the driver executes; speed_scale None = arm.go_to_speed_scale).
        Ends within LOOSE_TRACK_ABORT_M. Refused unless cuRobo's world has the microwave in it (set_obstacles)."""
        if self.args.execute and self.world.loaded is None:
            raise Abort(f"{name}: cuRobo's world has no microwave in it yet -- arm not commanded")
        return self.limit_retry(
            lambda: self.arm.go_to_ee_pose(
                p, Rm, name, self.log, track_abort_m=LOOSE_TRACK_ABORT_M, speed_scale=speed_scale
            ),
            name,
        )

    def press(self, p_spot, R_spot, n_out):
        """Press args.presses times: in until the touch, push_mm past it (PressArm.press_contact). The first press
        starts from the pre-press spot; between presses the arm backs PRESS_BACKOFF_M off the button along the press
        line and presses again from there. After the last, back to the spot only with no_return: otherwise the run's
        back-out goes straight out from the button. If a press stops on its own checks, go back to the spot and
        hold; if the driver failed it, hold where it is."""
        a = self.args
        how = f"in until it touches, then up to {a.push_mm:.0f} mm further (or {a.stop_nm:.0f} N.m)"
        say(f"\n== press x{a.presses}: {how}, {PRESS_BACKOFF_M*1000:.0f} mm back between presses ==")
        p_from = np.asarray(p_spot, dtype=float)
        for i in range(1, a.presses + 1):
            try:
                res = self.arm.press_contact(
                    p_from,
                    n_out,
                    f"press {i} (contact)",
                    self.log,
                    push=a.push_mm / 1000.0,
                    stop_nm=a.stop_nm,
                    min_touch=CONTACT_MIN_TOUCH_M if i == 1 else 0.0,
                )
            except MotionFailed:
                raise
            except Abort as e:
                self.back_to_spot(p_spot, R_spot, f"press aborted ({e})")
                raise
            depth = res["depth_m"] if res else None
            self.log({"stage": "press_normal", "press": i, "depth": depth, "mode": "contact"})
            done = f"press {i} done {depth*1000:.1f} mm in" if res else "press done"
            if i < a.presses:
                # on the press line, PRESS_BACKOFF_M out from where the press stopped (never further out than the spot)
                p_now, _ = self.arm.ee_pose()
                in_m = float((np.asarray(p_spot) - p_now) @ np.asarray(n_out))
                p_from = np.asarray(p_spot) - max(0.0, in_m - PRESS_BACKOFF_M) * np.asarray(n_out)
                self.back_to_spot(p_from, R_spot, done, name="off the button", min_duration_s=PRESS_BACKOFF_S)
            elif a.no_return:
                self.back_to_spot(p_spot, R_spot, done)
            else:
                say(f"  {done} -- straight out from here")
                self.reanchor_seed("after the press")  # the press drifts the joints: the back-out is checked from here


def publish_pose(pub, frame, p, Rm):
    """Publish a tool pose as a PoseStamped (the planned pre-press goal, for viewing in RViz)."""
    msg = PoseStamped()
    msg.header.frame_id = frame
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, p)
    q = Rotation.from_matrix(Rm).as_quat()
    msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = map(float, q)
    pub.publish(msg)


def prepress_offset(aim_mm=(0.0, 0.0)) -> np.ndarray:
    """The pre-press tool position in the panel frame: the button's centre + aim_mm (x right, y up), the tool
    STANDOFF_M + FINGERTIP_PAST_TOOL_M out along the normal."""
    return np.array([aim_mm[0] / 1000.0, aim_mm[1] / 1000.0, STANDOFF_M + FINGERTIP_PAST_TOOL_M])


def prepress_pose(origin, R, out=0.0, aim_mm=(0.0, 0.0)):
    """Tool (xyz, R) for the pre-press spot (prepress_offset), `out` metres further out along the normal."""
    p = from_panel(prepress_offset(aim_mm) + np.array([0.0, 0.0, out]), origin, R)
    return p, rot_from_panel(PREPRESS_TOOL_R_PANEL, R)


def _worker_init():
    """A look worker dies on SIGTERM, which is how the pool ends it (the node's own handler, inherited, would only
    begin the node's stop). Do not touch OpenCV's threads here: cv2.setNumThreads in a forked worker, after the node
    used OpenCV, hung every worker (OpenCV 4.11, snorlax 2026-12-09); left alone, OpenCV works in them."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


class _Done:
    """fn(*args, **kwargs) run now, with a pool result's get(): for a run without look workers."""

    def __init__(self, fn, args, kwargs):
        try:
            self.value, self.error = fn(*args, **kwargs), None
        except Exception as e:  # noqa: BLE001 -- raised again by get(), as a worker's would be
            self.value, self.error = None, e

    def get(self, timeout=None):
        if self.error is not None:
            raise self.error
        return self.value


def wait_result(job, poll, what):
    """A submitted job's result (Run.submit), calling poll() (a cancel check) every 0.1 s while it waits. The job's
    own exception is raised here; Abort if no result within LOOK_RESULT_TIMEOUT_S."""
    asked = time.monotonic()
    while True:
        poll()
        try:
            return job.get(timeout=0.1)
        except multiprocessing.TimeoutError:
            if time.monotonic() - asked > LOOK_RESULT_TIMEOUT_S:
                raise Abort(f"{what} stopped answering ({LOOK_RESULT_TIMEOUT_S:.0f} s without a result)") from None


def stamp_ns(msg) -> int:
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


def measure_panel_frame_domes(run: Run, target: str, after: int | None = None):
    """Precise panel frame from the dome detector: the measurement the press is planned from.

    Runs button_model.detect on DOME_FRAMES frames, drops odd ones, and needs DOME_MIN_FITS to
    agree on the target pixel; then fits the panel plane and moves it into the arm base frame.
    `after` (ns, ROS clock): ignore frames captured before it -- pass the moment the arm stopped.
    Returns (origin = button xyz, R = panel axes), arm base frame. Raises Abort with a hint
    (move closer / back, panel in view?) if the detection fails or is unstable.
    """
    per = run.per
    if target not in dome_pattern.NAMES:
        raise Abort(f"dome detector knows {dome_pattern.NAMES}, not {target!r}")
    fx, fy, cx, cy = per.intrinsics()
    fits, planes, seen, last, t0, reasons = [], [], 0, None, time.monotonic(), []
    while seen < DOME_FRAMES and time.monotonic() - t0 < 6.0:
        run.checkpoint()
        color, depth = per.get("color", FRESH_S), per.get("depth", FRESH_S)
        if (
            color is None
            or depth is None
            or color is last
            or (after is not None and min(stamp_ns(color), stamp_ns(depth)) < after)
        ):
            time.sleep(0.03)  # wait for the next frame
            continue
        last = color
        seen += 1
        bgr, d = to_bgr_depth(per.bridge, color, depth)
        fit, why = button_model.detect(bgr, d, fx, run.args.button_engine_dir)
        if fit is None:
            reasons.append(why)
            continue
        # the plane fit in a worker; the next frame is taken meanwhile (back to back: no pacing between frames)
        planes.append((run.submit(dome_pattern.panel_plane, bgr, d, fit, (fx, fy, cx, cy)), fit, color))
    for job, fit, color in planes:  # in frame order
        try:
            n, dd, _, _ = wait_result(job, run.checkpoint, "the panel plane fit")
        except PlaneFitError as e:
            reasons.append(f"panel plane fit failed: {e}")
            continue
        fits.append((np.array(fit.px[target]), n, dd, fit, color.header.stamp, color))
    pxs = np.array([f[0] for f in fits]) if fits else np.zeros((0, 2))
    px = np.median(pxs, axis=0) if fits else None
    # Drop single odd frames (a highlight flicker, a frame grabbed mid-settle) instead of failing
    # on them; a camera that is actually moving leaves too few frames agreeing and still aborts.
    tol = max(DOME_MAX_SPREAD_PX, DOME_SPREAD_FRAC * float(np.median([f[3].s_px for f in fits]))) if fits else 0.0
    keep = [f for f, p in zip(fits, pxs, strict=False) if np.linalg.norm(p - px) <= tol] if fits else []
    say(f"  dome layout: {len(fits)}/{seen} frames fit all 5 domes, {len(keep)} agree within {tol:.0f} px")
    run.log({"dome_frames": {"target_px": pxs.tolist(), "seen": seen, "agree": len(keep)}})
    if not fits:
        why = max(set(reasons), key=reasons.count) if reasons else "no frames"
        raise Abort(
            f"dome detector: nothing in {seen} frames ({why}) -- "
            + (
                "move the camera back"
                if why.startswith("TOO CLOSE")
                else "move the camera closer"
                if why.startswith("TOO FAR")
                else "is the panel in view?"
            )
        )
    if len(keep) < DOME_MIN_FITS:
        raise Abort(
            f"dome detector: only {len(keep)}/{seen} frames agree on the {target} pixel (need {DOME_MIN_FITS}; "
            f"within {tol:.0f} px; pixels {np.round(pxs).astype(int).tolist()}) -- the camera or arm moving, "
            "or the detection is unstable from this view"
        )
    fits = keep
    pxs = np.array([f[0] for f in fits])
    px = np.median(pxs, axis=0)
    spread = float(np.max(np.linalg.norm(pxs - px, axis=1)))
    n = np.mean([f[1] for f in fits], axis=0)
    n /= np.linalg.norm(n)
    dd = float(np.median([f[2] for f in fits]))
    x_cam = dome_pattern.button_xyz_cam(px, n, dd, (fx, fy, cx, cy))
    t_bc, R_bc = per.cam_pose_at(fits[-1][4])  # the camera where the last kept frame was taken
    button = t_bc + R_bc @ x_cam
    n_base = R_bc @ n
    if abs(float(n_base[2])) > MAX_PANEL_NORMAL_Z:
        raise Abort(f"dome detector: panel normal {np.round(n_base, 3)} is not near-horizontal -- bad plane fit")
    f0 = fits[0][3]
    say(
        f"  {target} pixel {np.round(px, 1)} (spread {spread:.1f} px), dome pitch {f0.s_mm:.1f} mm, "
        f"{np.linalg.norm(x_cam)*100:.1f} cm from the camera"
    )
    say(f"  button xyz (base) {np.round(button, 3)}   panel normal (out) {np.round(n_base, 3)}")
    origin, R = panel_frame(button, n_base)
    # every dome from the same frames, for a choice on the screen (choose_button): its pixel, and its centre in base
    dome_px = {}
    for name in dome_pattern.NAMES:
        dome_px[name] = tuple(float(v) for v in np.median([f[3].px[name] for f in fits], axis=0))
    last = fits[-1][5]
    run.domes = dome_choice.Domes(
        px=dome_px,
        s_px=float(np.median([f[3].s_px for f in fits])),
        s_mm=float(np.median([f[3].s_mm for f in fits])),
        image_size=(int(last.width), int(last.height)),
    )
    run.domes_base = {
        name: t_bc + R_bc @ dome_pattern.button_xyz_cam(np.array(p), n, dd, (fx, fy, cx, cy))
        for name, p in dome_px.items()
    }
    run.domes_normal, run.domes_frame = n_base, last
    run.log(
        {
            "panel_frame_domes": {
                "origin": origin.tolist(),
                "R": R.tolist(),
                "px": px.tolist(),
                "fits": len(fits),
                "seen": seen,
                "spread_px": spread,
                "dome_px": {k: list(v) for k, v in dome_px.items()},
            }
        }
    )
    return origin, R


def combine_scene_fits(fits, seen: int, reasons, min_fits: int = SCENE_MIN_FITS):
    """Combine the scene finder's per-frame fits into (button xyz, unit normal, frames kept).

    Keeps the frames within SCENE_MAX_SPREAD_M (button) and SCENE_MAX_NORMAL_SPREAD_DEG (normal)
    of the others and takes their median. Raises Abort, with the finder's own reason, when fewer
    than min_fits frames found the front or agree."""
    if seen == 0:
        raise Abort(f"scene camera: no frames in {SCENE_TIMEOUT_S:.0f} s -- is sheppy `scene_camera` up?")
    if len(fits) < min_fits:
        why = max(set(reasons), key=reasons.count) if reasons else "no reason given"
        raise Abort(f"scene camera: found the microwave in {len(fits)}/{seen} frames (need {min_fits}): {why}")
    buttons = np.array([f.button for f in fits])
    normals = np.array([f.n for f in fits])
    med = np.median(buttons, axis=0)
    n_mean = normals.mean(axis=0)
    n_mean /= np.linalg.norm(n_mean)
    ang = np.degrees(np.arccos(np.clip(normals @ n_mean, -1.0, 1.0)))
    keep = (np.linalg.norm(buttons - med, axis=1) <= SCENE_MAX_SPREAD_M) & (ang <= SCENE_MAX_NORMAL_SPREAD_DEG)
    if keep.sum() < min_fits:
        raise Abort(
            f"scene camera: unstable -- only {int(keep.sum())}/{seen} frames agree on the button within "
            f"{SCENE_MAX_SPREAD_M*100:.0f} cm and the normal within {SCENE_MAX_NORMAL_SPREAD_DEG:.0f} deg "
            f"(buttons {np.round(buttons, 3).tolist()})"
        )
    n = normals[keep].mean(axis=0)
    return np.median(buttons[keep], axis=0), n / np.linalg.norm(n), int(keep.sum())


def search_scene(run: Run, target: str, use_detections: bool, stopped=None) -> dict:
    """The scene look's frames and searches, without a word said or logged (it runs beside preflight:
    Run.start_scene_look): SCENE_FRAMES frames, each searched (scene_finder) in a look worker as it arrives,
    narrowed to the scene segmenter's microwave box when one is fresh (use_detections; perception.microwave_box), and
    the button model on each fit. `stopped`: a callable, True ends it (Abort); None = run.checkpoint (in the run's
    own thread). Returns {fits, spots, reasons, seen, boxes, T_c} for measure_panel_frame_scene."""

    def poll():
        if stopped is None:
            run.checkpoint()
        elif stopped():
            raise Abort("the run ended before the scene look did")

    per = run.per
    T_c = T_d = None
    tool = run.arm.ee_pos()
    boxes, searches, frames, fit_frames = [], [], [], []
    fits, reasons, seen, last, t0 = [], [], 0, (None, None), time.monotonic()
    while seen < SCENE_FRAMES and time.monotonic() - t0 < SCENE_TIMEOUT_S:
        poll()
        c, d = per.get("scene_color", FRESH_S), per.get("scene_depth", FRESH_S)
        ci, di = per.get("scene_cinfo"), per.get("scene_dinfo")
        if c is None or d is None or ci is None or di is None or c is last[0] or d is last[1]:
            time.sleep(0.03)  # wait for a new colour AND depth frame
            continue
        if T_c is None:
            # each image's own optical frame; the Gemini's names if a message carries none
            T_c = per.transform(frame_of(c, SCENE_COLOR_FRAME))
            T_d = per.transform(frame_of(d, SCENE_DEPTH_FRAME))
        last = (c, d)
        seen += 1
        box = (
            microwave_box(per.get("detections", DETECTION_FRESH_S), frame=frame_of(c, SCENE_COLOR_FRAME))
            if use_detections
            else None
        )
        boxes.append(None if box is None else [round(v, 3) for v in box])
        frames.append(scene_frame_from_msgs(per.bridge, c, d, ci, di, T_c, T_d))
        searches.append(
            run.submit(
                scene_finder.find_microwave,
                **frames[-1],
                target=target,
                tool_xyz=tool,
                arm_base=run.arm.kin.base_pos,
                roi=None if box is None else box[:4],
            )
        )
    for search, frame in zip(searches, frames, strict=False):  # in frame order
        fit, why = wait_result(search, poll, "the scene camera's search")
        if fit is None:
            reasons.append(why)
        else:
            fits.append(fit)
            fit_frames.append(frame)
    # The target's dome from the button model on each scene frame, on the finder's front plane, in place of
    # the stored offset from the front's corner. Every frame or none: the fits must still agree after.
    spots = [
        button_model.scene_button(
            fr["bgr"], fr["color_K"], fr["T_base_color"], f.button, f.n, target, run.args.button_engine_dir
        )
        for f, fr in zip(fits, fit_frames, strict=False)
    ]
    return {"fits": fits, "spots": spots, "reasons": reasons, "seen": seen, "boxes": boxes, "T_c": T_c}


def measure_panel_frame_scene(run: Run, target: str, use_detections: bool = True):
    """Rough panel frame from the fixed scene camera (scene_finder), over SCENE_FRAMES frames: search_scene's
    result (Run.scene_search: started before preflight, or now), combined and reported. Same return as
    measure_panel_frame_domes, but good for staging only. Does not move the arm."""
    found = run.scene_search(target, use_detections)
    fits, spots, reasons, seen, boxes, T_c = (found[k] for k in ("fits", "spots", "reasons", "seen", "boxes", "T_c"))
    run.scene_model = bool(fits) and all(p is not None for p in spots)
    if run.scene_model:
        moved = np.median([p - f.button for p, f in zip(spots, fits, strict=False)], axis=0)
        for f, p in zip(fits, spots, strict=False):
            f.button = p
        say(
            f"  scene camera: button model found {target} in {len(fits)}/{len(fits)} frames, "
            f"{np.round(moved * 100, 1)} cm (base xyz) from the front-corner estimate"
        )
    elif fits:
        say(
            f"  scene camera: button model found {target} in {sum(p is not None for p in spots)}/{len(fits)} "
            "frames: keeping the front-corner estimate"
        )
    n_box = sum(b is not None for b in boxes)
    if not use_detections:
        say("  scene camera: detections off, searching the whole view")
    elif n_box:
        sc = max(b[4] for b in boxes if b is not None)
        say(f"  scene camera: segmenter microwave box (score {sc:.2f}) narrowed the search in {n_box}/{seen} frames")
    else:
        say(
            f"  scene camera: no microwave box on {DETECTIONS_TOPIC} (none fresh, score >= {DETECTION_MIN_SCORE}) -- "
            "searching the whole view"
        )
    run.log({"stage": "scene_detections", "use_detections": use_detections, "boxes": boxes})
    button, n_base, kept = combine_scene_fits(
        fits, seen, reasons, min_fits=SCENE_MIN_FITS_DETECTED if n_box * 2 > seen else SCENE_MIN_FITS
    )
    if abs(float(n_base[2])) > MAX_PANEL_NORMAL_Z:
        raise Abort(f"scene camera: front normal {np.round(n_base, 3)} is not near-horizontal -- bad fit")
    f0 = fits[0]
    front = {
        k: np.median([getattr(f, k) for f in fits], axis=0).tolist() for k in ("centre", "corner_br", "ex", "ey", "n")
    }
    front.update(
        width_m=float(np.median([f.width_m for f in fits])), height_m=float(np.median([f.height_m for f in fits]))
    )
    say(
        f"  scene camera: microwave front in {len(fits)}/{seen} frames, {kept} agree; "
        f"{f0.width_m*100:.0f} x {f0.height_m*100:.0f} cm, window {f0.window_dark:.2f}, "
        f"{np.linalg.norm(button - T_c[:3, 3])*100:.0f} cm from the scene camera"
    )
    say(f"  button xyz (base) {np.round(button, 3)}  (ROUGH: scene camera)   panel normal (out) {np.round(n_base, 3)}")
    origin, R = panel_frame(button, n_base)
    # the front (median over the frames) is what tools/scene_offset_from_logs.py refines FACE_CORNER_TO_START_MM from
    run.log(
        {
            "panel_frame_scene": {
                "target": target,
                "origin": origin.tolist(),
                "R": R.tolist(),
                "fits": len(fits),
                "kept": kept,
                "seen": seen,
                "reasons": reasons,
                "front": front,
            }
        }
    )
    return origin, R


def first_look(run: Run, a):
    """First panel-frame estimate: returns (origin, R, source).

    Tries "scene" (the fixed scene camera; only with far "scene"), then "wrist" (the domes). A
    scene failure is printed and the wrist camera tried; a wrist failure aborts."""
    if a.far == "scene":
        try:
            run.per.start_scene()
            origin, R = measure_panel_frame_scene(run, a.target, use_detections=a.detections)
            if run.scene_model:  # the model's button is not moved toward the arm: staging stands further out
                origin = origin + np.array(SCENE_TO_WRIST_M)
                say(
                    f"  scene estimate (button model) moved {np.round(np.array(SCENE_TO_WRIST_M) * 100, 1)} cm "
                    f"(base xyz), its offset from the wrist camera's -> button xyz (base) {np.round(origin, 3)}"
                )
            else:
                origin = origin + SCENE_NORMAL_CORRECTION_M * R[:, 2]
                say(
                    f"  scene estimate moved {SCENE_NORMAL_CORRECTION_M*100:.0f} cm toward the arm (its known "
                    f"depth error) -> button xyz (base) {np.round(origin, 3)}"
                )
            run.log({"stage": "scene_normal_correction", "m": SCENE_NORMAL_CORRECTION_M, "origin": origin.tolist()})
            if origin[2] < SCENE_MIN_BUTTON_Z_M:
                say(
                    f"  scene estimate z {origin[2]:.3f} is below {SCENE_MIN_BUTTON_Z_M:.2f} m: staging from "
                    f"{SCENE_MIN_BUTTON_Z_M:.2f} (too low for cuRobo; the wrist re-detect fixes the height)"
                )
                run.log({"stage": "scene_min_z", "z_was": float(origin[2]), "z_now": SCENE_MIN_BUTTON_Z_M})
                origin = np.array([origin[0], origin[1], SCENE_MIN_BUTTON_Z_M])
            return origin, R, "scene"
        except Abort as e:
            say(f"  {e}")
            say("  -> falling back to the wrist camera")
            run.log({"stage": "scene_fallback", "why": str(e)})
        finally:
            run.per.stop_scene()  # one look only: its frames would starve the wrist camera's
    origin, R = measure_panel_frame_domes(run, a.target)
    return origin, R, "wrist"


def staging_plan(source: str, cam_d: float):
    """Decide whether to stage before planning the press.

    Returns (how far out from the pre-press spot to stage, or None = plan from here; whether the
    MAX_GOTO_ROT_DEG wrist-turn limit applies to that move). A scene estimate always stages, with
    no turn limit (the arm may start facing anywhere). Wrist estimates stage only from beyond
    CLOSE_VIEW_M."""
    if source == "scene":
        return SCENE_STAGE_OUT_M, False
    if cam_d <= CLOSE_VIEW_M:
        return None, True
    return STAGE_OUT_M, True


def pick_lead_in(run: Run, p_st, R_st, n_out, wanted: float):
    """The longest lead-in of `wanted`, half of it, or none whose point the arm can reach and whose
    straight leg in passes the sim gates (checked before anything moves, from an IK solution at the
    lead-in point; cuRobo's own may differ, and run.move re-checks from it). Returns
    (lead m, lead-in point, straight leg poses or None). 2026-10-15: with the microwave 12 cm
    closer the full 10 cm put the point beside the arm's base, 7 mm short in IK, and the run aborted."""
    arm = run.arm
    q_now = arm.joints()
    p_now, R_now = arm.ee_pose()
    why = []
    for lead in (wanted, wanted / 2.0):
        if lead <= 0.005:
            break
        p_lead = np.asarray(p_st) + lead * np.asarray(n_out, dtype=float)
        leg = run.pose_path(p_lead, R_st, p_st, R_st)
        q_lead, err, _, _, _ = arm.kin.solve_translation(
            q_now, p_lead - p_now, posture=run.seed_posture, rot=R_st @ R_now.T
        )
        if err > MAX_IK_ERR_M:
            why.append(
                f"{lead*100:.0f} cm: lead-in point {np.round(p_lead, 3)} has no IK solution ({err*1000:.0f} mm off)"
            )
            continue
        try:
            _, _, _, knots = arm.precheck_poses(
                leg, "lead-in", run.log, posture=run.seed_posture, start=(q_lead, p_lead, R_st)
            )
            d, where = run.check_leg("lead-in", q_lead, knots)
            say(f"  lead-in clearance {d*100:.1f} cm ({where})")
        except Abort as e:
            why.append(f"{lead*100:.0f} cm: {e}")
            continue
        if why:
            say("  lead-in shortened -- " + "; ".join(why))
        say(
            f"  staging via a lead-in point {lead*100:.0f} cm further out {np.round(p_lead, 3)}: cuRobo to there, "
            "then straight in (checked in the sim)"
        )
        return lead, p_lead, leg
    if why:
        say("  no lead-in: cuRobo goes straight to the staging pose -- " + "; ".join(why))
    run.log({"stage": "lead_in", "wanted_m": wanted, "used_m": 0.0, "why": why})
    return 0.0, np.asarray(p_st), None


def go_to_staging(run: Run, p_st, R_st, n_out, lead: float):
    """Execute the staging move: cuRobo to the lead-in point `lead` m further out along n_out, then
    a straight sim-checked line in (STAGE_LEAD_IN_M); lead 0 = cuRobo all the way."""
    if lead <= 0:
        run.long_move(p_st, R_st, "to staging", speed_scale=CUROBO_SPEED_SCALE)
        return
    p_lead = np.asarray(p_st) + lead * np.asarray(n_out, dtype=float)
    run.long_move(p_lead, R_st, "to the lead-in point", speed_scale=CUROBO_SPEED_SCALE)
    # cuRobo picks its own elbow branch: check the straight leg from where it ended up, not from the
    # run's start posture (a 176 deg "jump" at the first point, 2026-10-15)
    run.reanchor_seed("at the lead-in point")
    p_now, R_now = run.arm.ee_pose()
    run.move(
        run.pose_path(p_now, R_now, p_st, R_st),
        "straight in to staging",
        track_abort_m=LOOSE_TRACK_ABORT_M,
        cart_speed=LEAD_IN_SPEED_MPS,
    )


def fingertip_out_of_panel(p_tool, R_tool, origin, R) -> float:
    """Signed distance (m) of the fingertip in front of the fitted panel plane (negative = inside)."""
    tip = np.asarray(p_tool) + np.asarray(R_tool)[:, 2] * FINGERTIP_PAST_TOOL_M
    return float(to_panel(tip, origin, R)[2])


def check_fingertip(p_tool, R_tool, origin, R, what):
    """Abort if this tool pose puts the fingertip less than MIN_PREPRESS_FINGERTIP_CLEAR_M in front
    of the panel (a guard: the computed pre-press spot puts it STANDOFF_M out)."""
    out = fingertip_out_of_panel(p_tool, R_tool, origin, R)
    say(f"  fingertip at the {what}: {out*100:+.1f} cm out of the fitted panel plane")
    if out < MIN_PREPRESS_FINGERTIP_CLEAR_M:
        raise Abort(
            f"the pre-press spot puts the fingertip {-out*100:.1f} cm INTO the panel at the {what} "
            f"(need >= {MIN_PREPRESS_FINGERTIP_CLEAR_M*100:.0f} cm in front) -- check STANDOFF_M and "
            "FINGERTIP_PAST_TOOL_M"
        )


def check_move(p_from, R_from, p_to, R_to, what):
    """Abort if moving between these poses would turn the wrist more than MAX_GOTO_ROT_DEG."""
    turn = rot_angle_deg(R_from, R_to)
    if turn > MAX_GOTO_ROT_DEG:
        raise Abort(
            f"wrist would turn {turn:.0f} deg to the {what} (> {MAX_GOTO_ROT_DEG:.0f}) -- start facing the panel"
        )


def redetect_at_staging(run: Run, a, origin, R, source: str, stopped: int):
    """Step 3's re-detect: the domes from the staging pose, once more from RETRY_BACKOFF_M further out
    if that fails. `origin`, `R`: the far estimate staging was planned from; `stopped`: when the arm
    stopped (ns). Returns the close (origin, R) the press is planned from."""
    arm = run.arm
    far = origin
    try:
        try:
            origin, R = measure_panel_frame_domes(run, a.target, after=stopped)
        except Abort as e:
            # Once: back straight out along the (far) panel normal and look again -- the far
            # estimate can put staging closer than planned (21.8 cm, 2026-10-12).
            say(f"  re-detect failed ({e}); backing out {RETRY_BACKOFF_M*100:.0f} cm and trying once more")
            p_s, R_s = arm.ee_pose()
            run.move(
                run.pose_path(p_s, R_s, p_s + RETRY_BACKOFF_M * R[:, 2], R_s),
                "back out to re-detect",
                track_abort_m=LOOSE_TRACK_ABORT_M,
                collide=False,  # straight out along the normal
            )
            stopped = run.per.get_clock().now().nanoseconds
            origin, R = measure_panel_frame_domes(run, a.target, after=stopped)
    except MotionFailed:
        raise
    except Abort as e:
        if source != "scene":
            raise
        raise Abort(
            f"{e} -- staged from the scene camera's estimate {np.round(far, 3)}: if the domes are out "
            "of the wrist camera's view, the scene camera's calibration (box-opening's camera_scene.yaml) "
            "or FACE_CORNER_TO_START_MM is off"
        ) from None
    moved = float(np.linalg.norm(origin - far))
    say(f"  button moved {np.round((origin - far) * 100, 1)} cm vs the {source} estimate ({moved*100:.1f} cm)")
    run.log(
        {
            "stage": "staging_redetect",
            "source": source,
            "far_button_xyz": far.tolist(),
            "button_xyz": origin.tolist(),
            "moved_cm": moved * 100,
        }
    )
    return origin, R


def choose_button(run: Run, a, origin, R):
    """Step 3b: the user's choice of button (run.chooser), with the arm holding still at the staging pose. The chosen
    dome's panel frame comes from the same measurement the target's did (measure_panel_frame_domes: its pixel's ray
    on the fitted panel plane), and the collision boxes are set from it. Returns (args, origin, R): the args' target
    the chosen dome. No UI to choose on: the target, unchanged. No choice in time: Abort (back to the start)."""
    run.step("choose", 0.45, pausable=False)  # the arm is still; the wait reads Stop, not a pause
    say("\n== choose the button on the screen ==")
    if run.domes is None:  # no dome measurement: nothing to choose from
        say(f"  no dome measurement to choose from: pressing the target, {a.target}")
        return a, origin, R
    try:
        chosen = run.chooser(run, run.domes, run.domes_frame)
    except TimeoutError as e:
        raise Abort(f"{e}: nothing was pressed") from None
    if chosen is None:
        say(f"  no screen to choose on: pressing the target, {a.target}")
        run.log({"stage": "choose", "chosen": a.target, "how": "no UI"})
        return a, origin, R
    if chosen not in dome_pattern.NAMES:
        raise Abort(f"chose {chosen!r}, which is not one of {dome_pattern.NAMES}")
    was = origin
    if chosen != a.target:
        a = replace(a, target=chosen)
        run.args = a
        origin, R = panel_frame(run.domes_base[chosen], run.domes_normal)
        run.set_obstacles(origin, R, f"chosen {chosen}")
    say(f"  chosen: {chosen}, {np.linalg.norm(origin - was) * 100:.1f} cm from the staging target")
    run.log({"stage": "choose", "chosen": chosen, "button_xyz": origin.tolist()})
    return a, origin, R


def approach_checked_points(go, p_goal) -> int:
    """How many points of the approach `go` (plan_press) get the clearance check: all but its last PREPRESS_IN_M."""
    return sum(np.linalg.norm(p - p_goal) >= PREPRESS_IN_M - 1e-9 for p, _ in go)


def plan_press(run: Run, a, pub, p0, origin, R, presses: int, back: bool):
    """Step 4: the pre-press spot from the (close) panel frame, and every leg -- the approach, `presses`
    strokes in and out, and (back) the way out and back to the start p0 -- solved and gated in the sim
    before anything moves. Returns (approach path, stroke in, stroke out, spot xyz, spot R)."""
    arm = run.arm
    n_out = R[:, 2]
    p_goal, R_goal = prepress_pose(origin, R, aim_mm=a.prepress_aim_mm)
    p_now, R_now = arm.ee_pose()
    say(
        f"  pre-press tool pose: {describe(prepress_offset(a.prepress_aim_mm))} "
        f"(straight in, aim {a.prepress_aim_mm} mm)"
    )
    say(f"  tool xyz now  {np.round(p_now, 3)}")
    say(
        f"  tool xyz goal {np.round(p_goal, 3)}   ({np.linalg.norm(p_goal - p_now)*100:.1f} cm straight line, "
        f"wrist turns {rot_angle_deg(R_now, R_goal):.1f} deg)"
    )
    check_fingertip(p_goal, R_goal, origin, R, "pre-press spot")
    p_goal = p_goal - PREPRESS_IN_M * n_out
    say(
        f"  pre-press spot moved {PREPRESS_IN_M*100:.1f} cm in (PREPRESS_IN_M, the measured touch depth): fingertip "
        f"{fingertip_out_of_panel(p_goal, R_goal, origin, R)*100:+.1f} cm out of the fitted plane by the camera"
    )
    publish_pose(pub, rammp_arm.FRAME, p_goal, R_goal)
    run.log(
        {
            "stage": "press_button_plan",
            "target": a.target,
            "button_xyz": origin.tolist(),
            "panel_R": R.tolist(),
            "ee_start": p0.tolist(),
            "ee_now": p_now.tolist(),
            "ee_goal": p_goal.tolist(),
        }
    )
    check_move(p_now, R_now, p_goal, R_goal, "pre-press spot")

    # Plan every leg back to back in the sim before anything moves.
    say("\n== plan (sim pre-check of every leg) ==")
    # one straight line, split PREPRESS_IN_M short of the spot: the clearance check stops there (the rest is the
    # measured touch depth in, and ends at the fitted plane, ~1 cm short of the real panel)
    p_cut = p_goal + PREPRESS_IN_M * (p_now - p_goal) / max(np.linalg.norm(p_now - p_goal), PREPRESS_IN_M)
    go = run.pose_path(p_now, R_now, p_cut, R_goal) + run.pose_path(p_cut, R_goal, p_goal, R_goal)
    # the press ends wherever the button is, so gate the deepest it may go (a press again starts nearer the button)
    p_in = p_goal - (CONTACT_MAX_TOUCH_M + a.push_mm / 1000.0) * n_out
    stroke_in = run.pose_path(p_goal, R_goal, p_in, R_goal, spacing=SMOOTH_PRESS_SPACING_M)
    stroke_out = run.pose_path(p_in, R_goal, p_goal, R_goal, spacing=SMOOTH_PRESS_SPACING_M)
    legs = [("to pre-press", go)]
    for i in range(presses):
        legs += [(f"press {i + 1} in", stroke_in), (f"press {i + 1} out", stroke_out)]
    if back:
        legs.append(("back out from the panel", run.pose_path(p_goal, R_goal, p_goal + RETREAT_OUT_M * n_out, R_goal)))
    state = None
    q_from = arm.joints()
    for name, path in legs:
        err, jump, state, knots = arm.precheck_poses(path, name, run.log, posture=run.seed_posture, start=state)
        clear = ""
        if name == "to pre-press":  # the strokes touch the panel; backing out only moves away from it
            d, where = run.check_leg(name, q_from, knots[: approach_checked_points(go, p_goal)])
            clear = f"  clearance {d*100:.1f} cm ({where})"
        say(f"  {name:16s} {len(path):3d} pts  IK <= {err*1000:.1f} mm  joint step <= {jump:.1f} deg  ok{clear}")
        q_from = state[0]
    if back:
        # go_to_ee_pose cannot plan without moving, so only the goal is checked here; the driver
        # plans the way back from the real joints when it runs.
        arm.check_goal_pose(p0, "back to start (check)")
        say(
            f"  back to start    go_to_ee_pose  goal ok (from {RETREAT_OUT_M*100:.0f} cm out; path planned by cuRobo "
            "in the driver, not previewed)"
        )
    return go, stroke_in, stroke_out, p_goal, R_goal


def press_button(run: Run, a, pub) -> dict:
    """The run (_press_button), going back to the start when it fails on its own checks (Abort) or
    on a cuRobo plan refused before anything moved. A sent motion that failed, a Stop or cancel
    (Cancelled) or bad arm state (ArmError) is not an Abort and holds. The failure is raised either way."""
    try:
        return _press_button(run, a, pub)
    except MotionFailed as e:
        if "PLANNING_FAILED" in str(e):  # cuRobo refused: nothing was sent
            _go_home_after(run, e)
        raise
    except Abort as e:
        _go_home_after(run, e)
        raise


def _go_home_after(run: Run, e):
    try:
        run.go_home(f"run failed ({e})")
    except Abort as e2:  # MotionFailed too: say why, and keep the run's own failure
        say(f"  could not go back to the start: {e2}")
        run.log({"stage": "go_home_failed", "error": str(e2)})


def _press_button(run: Run, a, pub) -> dict:
    """The whole run, steps 1-7 of the module docstring. Returns what it did ({"dry_run": ...,
    "pressed": n, "returned": ...}); raises Abort on any failed check.

    run.step() reports each step's progress; the steps at the panel are not pausable (a pause
    there would leave the fingertip at, or on, the button)."""
    arm = run.arm
    run.per.start_scene()  # now, so the scene camera's frames are arriving by the first look
    run.start_pool()
    if a.far == "scene":
        run.start_scene_look(a.target, a.detections)  # searched while preflight runs; first_look takes it
    run.step("preflight", 0.0)
    run.preflight()
    p0, R0 = arm.ee_pose()
    done = {"dry_run": not a.execute, "pressed": 0, "returned": False, "target": a.target}

    run.step("detect", 0.1)
    say(f"\n== detect: {a.target} ==")
    origin, R, source = first_look(run, a)
    run.set_obstacles(origin, R, f"{source} estimate")
    Rm = motion_frame(R)  # the tilted frame the motions are built in (PRESS_PITCH_DOWN_DEG)
    run.panel = (run.panel[0], Rm[:, 2])  # go_home backs out along the axis the approach came in on
    say(f"  tool pitched {PRESS_PITCH_DOWN_DEG:.0f} deg down: motions along {np.round(Rm[:, 2], 3)}")
    cam_d = float(np.linalg.norm(origin - run.per.cam_position_in_base()))
    stage_out, limit_turn = staging_plan(source, cam_d)
    if source == "scene" and a.stage_out is not None:
        stage_out = a.stage_out
    if source == "scene" and stage_out is not None and run.scene_model:
        stage_out += SCENE_NORMAL_CORRECTION_M  # the wrist looks from as far as with the moved estimate
    if stage_out is not None:
        # Go to a staging pose in front of the (rough) button, re-detect the domes from there, and
        # plan everything else from that close measurement.
        check_fingertip(
            *prepress_pose(origin, Rm, aim_mm=a.prepress_aim_mm), origin, R, "pre-press spot (far estimate)"
        )
        p_st, R_st = prepress_pose(origin, Rm, out=stage_out, aim_mm=a.prepress_aim_mm)
        if source == "scene":
            say(
                f"  scene camera estimate: staging {stage_out*100:.0f} cm out from the pre-press spot "
                "(cuRobo; wrist turn not limited for this move)"
            )
        else:
            say(f"  camera is {cam_d*100:.0f} cm from the button (> {CLOSE_VIEW_M*100:.0f}): staging closer first")
        if limit_turn:
            check_move(p0, R0, p_st, R_st, "staging pose")
        lead, p_lead, lead_leg = pick_lead_in(run, p_st, R_st, Rm[:, 2], max(0.0, a.lead_in))
        if not a.execute:  # dry run: goal gates only (go_to_ee_pose has no plan-only mode)
            arm.go_to_ee_pose(p_lead, R_st, "to the lead-in point" if lead_leg else "to staging", run.log)
            say(
                "\ndry run -- the staging leg passed the gates. The approach and press are planned only after "
                "re-detecting at the staging pose, so they need allow_execute (or start within "
                f'{CLOSE_VIEW_M*100:.0f} cm with far "wrist" to dry-run the whole thing)'
            )
            return done
        run.step("stage", 0.25)
        say("\n== go to the staging pose ==")
        go_to_staging(run, p_st, R_st, Rm[:, 2], lead)
        stopped = run.per.get_clock().now().nanoseconds  # the leg returned: the arm is still
        run.reanchor_seed("at the staging pose")
        run.step("redetect", 0.4)
        say("\n== re-detect from the staging pose ==")
        origin, R = redetect_at_staging(run, a, origin, Rm, source, stopped)  # Rm: its retry's back-out axis
        run.set_obstacles(origin, R, "wrist re-detect at staging")
        Rm = motion_frame(R)
        run.panel = (run.panel[0], Rm[:, 2])
    if run.chooser is not None:  # the arm is still: the user picks the button the press is planned for
        a, origin, R = choose_button(run, a, origin, R)
        done["target"] = a.target
        Rm = motion_frame(R)
        run.panel = (run.panel[0], Rm[:, 2])
    n_out = Rm[:, 2]
    # the pitched pre-press fingertip against the measured panel plane (plan_press checks the tilted one)
    check_fingertip(*prepress_pose(origin, Rm, aim_mm=a.prepress_aim_mm), origin, R, "pre-press spot (panel plane)")
    run.step("plan", 0.5)
    go, _, _, p_goal, R_goal = plan_press(run, a, pub, p0, origin, Rm, a.presses, not a.no_return)
    if not a.execute:
        say("\ndry run -- every leg passed the gates; set allow_execute to move")
        return done

    run.step("approach", 0.6, pausable=False)
    say("\n== go to the pre-press spot ==")
    run.move(go, "to pre-press", cart_speed=APPROACH_SPEED_MPS, check_points=approach_checked_points(go, p_goal))

    if a.presses:
        run.step("press", 0.7, pausable=False)
        run.press(p_goal, R_goal, n_out)  # backs itself out when its own checks stop a press
        done["pressed"] = a.presses

    if a.no_return:
        say("\ndone (no_return: holding at the pre-press spot).")
        return done
    run.step("return", 0.9, pausable=False)
    say("\n== back to start ==")
    run.go_home()
    done["returned"] = True
    say("\ndone.")
    return done
