"""The box_opening capability: press the food container's button, take its lid off, set the lid
down beside the container, and go home.

One action, open_box: the whole run (tasks/press_demo). It checks the robot is ready (driver,
planner, TF, gripper, cameras: nothing moves if not), brings the arm to its rest pose if it is
not there, then locates the container, looks, presses, grips, lifts, carries, sets the lid
down and goes home.

The action runs box opening's command line as a child process, exactly as it ran on flatbot
until now: its own process and executor, and Ctrl+C's stop path for a cancel (the motion in
flight is cancelled and the driver's answer awaited before it exits, runtime/abort.py). Its
console lines become this node's log lines, and the rows its run log gains become the
action's progress. A run is one motion from the press to the set-down, so
it cannot pause once it starts; a cancel stops it at once.

The run finds the container with sheppy's scene segmenter (/perception/object_detections),
the perception already running on the robot: only the object the orchestrator selected (its
instance_id, passed to the run as --instance-id), and a lid box stacked on it. No detector
runs in this node.

Started from the UI (the orchestrator's token for the execution in hand), the run shows a panel
for as long as it goes: what it is doing, a bar, and one button, Stop, which is the
orchestrator's cancel (Panel). No Pause: a run cannot pause. It ends on a final notice with Done
(capability_ui.RunUI: Done, failed in ui_text's plain words, or Stopped), waited on, bounded.

A box the arm cannot press from where the chair stands does not end the run (owner 2026-11-17: "it
should NOT just fail EVER"): the run asks to be guided, the arm at rest and its wrist turned to look,
and the user is told which way and how far to move the chair until the box is where the arm opens it,
asked, and the run goes on at their yes (Capability._follow, _run_lines_up). With `line_up` on the same
line-up comes before the run's first move. It is said and asked on the UI's panel where the goal has
one; where it has none (a goal sent by hand), on this node's console through the flight view, and
answered y or n on ~/answer (Asking; tasks/open_box_terminal sends the goal, shows the lines and sends
the answer typed).

SAFETY: the arm moves only on a node with allow_execute:=true, set for an attended run (someone
at the e-stop). With it false, open_box is reported unavailable and a goal that comes anyway is
refused before anything runs. The mock moves nothing and is available whatever allow_execute says.
Neither is offered with a setting its goal refuses (bad_config: Capability._config_refused).

    ros2 launch box_opening box_opening.launch.py use_orchestrator:=false
    make action CAP=box_opening ACTION=open_box
"""

import json
import logging
import os
import queue
import re
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

from capability_engine import Action, Cancelled, CapabilityEngine, EngineError, run
from capability_engine.action_scope import ScopeClosed
from capability_ui import RunUI, cancel_own_run, wrap
from rammp_orchestrator_interfaces.msg import ActionAvailability
from rammp_orchestrator_interfaces.srv import Control

from . import LOGGER, guide, line_up, ui_text
from .constants import AIM_MOVING_ENV, AIR_CONTROL_ENV, CAMERA_CHECK_ENV, state_dir
from .flight_view import FAR_SEEN, FlightView, no_press_reason, not_seen_reason
from .runtime import rest
from .runtime.abort import EXIT_HALTED, EXIT_LINE_UP_HOLDS, EXIT_NOT_LINED_UP
from .worlds import PLANNER_TABLE_BOX_ENV

# ROS parameter -> default. Container and world name files in the image's config/ (or are
# absolute paths); the robot's per-run environment comes from its cameras, never from here.
PARAMS = {
    "allow_execute": False,
    "container": "ankou_pink.yaml",
    "world": "world_flatbot.yaml",
    # where runs keep their logs, captures and videos; "" = ~/.ros/box_opening
    "state_dir": "",
    # a video of both cameras from the grip to the set-down: for attended data collection
    "video": False,
    "viz": False,
    # debug: each --execute run keeps its camera frames (~10 MB; the newest 20 kept), and its
    # run record's flight files and room maps
    "mission_frames": False,
    "speed_scale": 1.0,
    # the cuRobo planner config whose layers (the chair and its user) and robot spheres every
    # plan-free line is held out of (runtime/body); unreadable, the run stops before it moves;
    # "" turns the check off (the bench). BOX_OPENING_BODY_LAYERS in the node's environment overrides
    "body_layers": "/config/robot/curobo/planner.yaml",
    # the robot's own rest pose (HOME): a file in the arm driver's presets format, whose `presets.home` is
    # where a run starts and ends (runtime/rest). Not there, or with no presets.home in it: the built-in pose
    # (constants.HOME, flatbot's), said as a warning where a robot's config is mounted; "" the built-in pose
    # too. Whatever pose it is, one inside or within 10 mm of the chair and user's padding, touching itself
    # or near a joint limit ends a run before it moves. BOX_OPENING_REST_POSE in the node's environment
    # BEATS this param (one line there gives every box opening process of a deployment the same file)
    "rest_pose": "/config/robot/arm_presets.yaml",
    # where the scene camera finds no container, look for it with the wrist camera from one or two
    # poses over the arm's side (a chair parked side-on to a counter: tasks/survey). Off, such a run has
    # found none: its chair is guided where nothing that could be the container is in any view, and it
    # stops with NO BOX where that is nothing the chair's move cures (press_demo.no_container_kind; a run
    # by hand always stops, as the owner had it on 2026-10-22). Never with the orchestrator's selection:
    # that is the scene camera's detection
    "wrist_survey": False,
    # the wrist camera finds the container: the wrist turns where the arm rests so its camera sees
    # the table in front (up to four views, first where the scene camera has the box; a lid a view
    # cuts is looked at again), and what it finds there is the box; the scene camera's only where
    # the wrist finds none (a table faced from the front: the scene camera sees no lid whole where
    # the arm presses, tasks/survey). With the orchestrator's selection too: the wrist's box is
    # taken only where it stands in the direction the scene camera has the selected container
    # (press_demo.SelectionTie); the instance marked opened is the selected one either way. For a selected
    # id that is in none of the scene camera's frames the wrist turns too (since 2026-11-19), only to tell
    # whether anything that could be the container stands in front of the arm, and takes nothing
    "wrist_first": False,
    # with wrist_first, for a selection that is NO detection of the scene camera's (the selected id in none of
    # its frames: the UI's object list typed by hand): the wrist looks from its own views, tied to nothing, and
    # what it finds is taken only where it is the ONE container it sees; two or more, NO BOX. Off (the default):
    # nothing the wrist finds is taken for such a selection: where its look shows something that could be the
    # container the run ends NO BOX (the person is told to choose it again), and where it shows nothing the
    # chair is guided. On, the arm opens whichever single container stands in front of it under the selected
    # id: the owner's to turn on (press_demo.wrist_look)
    "wrist_alone": False,
    # a run's full lines ("[press_demo] ...") on this node's console too, between the flight view's, as before
    # 2026-11-17. Off (the default): they are kept in runs/console-<stamp>.log, and the console is the flight view
    "full_console": False,
    # how the arm flies the free air before the press (constants.AIR_CONTROL_ENV): "position" (the default
    # since 2026-12-04, owner: "implement all changes and fixes"), the look and the way in's free-air lines
    # in position control at the free-air lines' own speed, the arm then standing about half a second while
    # the springs come in (constants.AIR_SWITCH_S), and the press on them as ever (owner 2026-11-16: the arm
    # "a little floppy" on its way to the button); "impedance", every leg in the driver's joint impedance,
    # one motion to under the button, as flown on 2026-11-12. In position it follows its path closely and
    # does not give way to what it meets in the air. Not flown
    # "impedance" again as the engine's own default (review of #139, 2026-12-08: position has not flown; a
    # deployment sets it for attended runs, rammp-deployments #283's gen_1_5_full, and it becomes the default
    # once it has flown)
    "air_control": "impedance",
    # the look's aim taken while the arm flies to the look pose (constants.AIM_MOVING_ENV, tasks/reach_press: THE AIM
    # WITHOUT A STOP FOR IT; owner 2026-12-07): "off" (the default), none taken in flight; "shadow", taken and
    # recorded beside the aim from the look pose, which decides as before (the run record's aim_moving rows say how
    # far apart the two are); "on", the one taken in flight decides where it proves itself (3 hits from poses of
    # their own agreeing within 3 mm, the camera slow enough at each), else the aim from the look pose as before,
    # the arm then not standing for it. Anything else reads as "off" (reach_press.aim_moving_mode). Not flown
    # "off" since the safety review of 2026-12-07 (finding 2: while the in-flight aim's hook runs, a look the driver
    # ends early, an e-stop among them, is noticed only at the hook's backstop): shadow and on are the owner's to
    # switch on for attended runs
    "aim_moving": "off",
    # the scene camera checked against the wrist camera (constants.CAMERA_CHECK_ENV, perception/camera_check):
    # "run" (the default), wherever both cameras are known to have the same container the run measures how
    # far apart they have it and turns its own reading of the scene camera by that for the rest of the run;
    # "none", the scene camera as its mount has it, as before 2026-11-20. Nothing is read from or kept in the
    # state folder, and the team's TF and files are never touched. "keep" (the measure carried to the next
    # run) is refused: withdrawn in review, it can confirm itself on the wrong container
    "camera_check": "run",
    # whether the run looks at the knob after the press (press_demo's --check-open, tasks/reach_lid_off.run_full).
    # Off (the default; owner 2026-12-03: "after the press, assume the box opened"): one press, then the grip
    # straight from its hold (#109) — no look from over the lid, no way back to the look pose to look, no "AFTER
    # PRESS" look, no press once more. Where no hold felt the button, or the grip from it missed, the arm is back
    # at the look pose and the grip goes from there with no look, its own regrip its only retry. On: the look
    # after the press, and the press once more where the knob reads flush, as flown to 2026-12-03
    "check_open": False,
    # the run's measured table handed to the planner, a box through its update_scene, while a way HOME is
    # planned, and cleared when the plans are made (worlds.py). Off (the default): box opening sends the
    # planner nothing
    "planner_table_box": False,
    # how long (s) a line-up of a goal that came from the UI waits for the person, the arm at rest with its
    # wrist turned the while. 0 (the default): the orchestrator ends every action 120 s after its goal, and a
    # line-up has what those leave (LINE_UP_S). More than 0 is the DEPLOYMENT's word that its orchestrator
    # restarts its 120 s at every progress item (rammp-orchestrator e17c625 of 2026-11-16 and later: the one
    # in ~/orch_latest_ws): this node then sends its newest progress again every KEEP_ALIVE_S and the run has
    # its whole budget from the person's yes. The package's deployment fragment says 300 (UI_LINE_UP_S: the
    # owner's "5 min", 2026-11-19). The node cannot ask the orchestrator which it is, so nothing here is
    # assumed: it is 0 on a build whose goal brings no token (the protocol before that orchestrator), for a
    # goal that has no UI as it comes, and from the moment a goal is cancelled 120 s after it came although
    # its progress was being sent (Capability._clock_from_goal). At most UI_LINE_UP_MAX_S
    "ui_line_up_s": 0.0,
    # the line-up before a run (line_up, guide): the user is told which way to move until the container is
    # where the arm opens it, then asked, and the arm moves only on their yes. On: every run lines up before
    # its first move. Off (the default): open_box starts its run at once, as it always has, and lines up
    # only where it must: where the run finds no press from where the chair stands (run 2 of 2026-11-17
    # ended there; the owner: "it should NOT just fail EVER"). Either way the arm never flies on from a
    # line-up without that yes: Open on the UI's panel, or, for a goal with no UI (sent by hand, or the UI
    # bridge not there), y on ~/answer to the question on this node's console (Asking).
    # The run itself is the line-up's eyes (--line-up). With wrist_first its wrist turns to look while the user
    # lines up (gently, and only where the arm stands at rest). Without it the run's SCENE camera alone follows
    # the container, which on flatbot does not see a lid whole in front of the arm (one it cannot see is never
    # asked of), and the run makes the plans its yes flies while the person holds still: the reach proven, the
    # lid's spot chosen, the arm moving at once on their Open (press_demo.PlannedLineUp, 2026-12-04)
    "line_up": False,
    # how far from the arm's base (m) the line-up trusts the boundary: a container further out is told to come
    # closer, though the run's proof plans a press for it there. 0 (the default): as far as the proof plans.
    # A deployment's own: on flatbot the proof plans presses to about 0.90 m, and the arm has opened boxes
    # at 0.63 and 0.68 m (2026-11-12)
    "line_up_far_m": 0.0,
    # the mock only: how long each of its phases lasts (s), and each of its run's rows (MOCK_RUN_SCRIPT). 0, the
    # default, and its run is over in about a second (a row each POLL_S: #76); a second or two and the UI can be
    # rehearsed on it (the panel, its bar, Stop) with no arm
    "mock_phase_s": 0.0,
    # the mock only: every failure this node can really report (MOCK_OUTCOME_CYCLE), each raised for this
    # many consecutive mock attempts before the next one takes its turn -- so the UI's every wait/fail/retry
    # state can be rehearsed with no arm, with no params to set. 1 (the default): each shows once, in order,
    # then (every one having had its turn) the mock always succeeds from there. 0 turns the cycle off: the
    # mock always succeeds, as it did before this parameter existed. Counted per action_id, kept across
    # separate goals (a Retry tap is a new goal): only a node restart starts the count over
    "mock_fail_repeat": 1,
}
NOT_ALLOWED = "allow_execute is off: open_box moves the arm only on a node set for an attended run"
# what `air_control` may be. The run reads anything but "position" as impedance (tasks/reach_press), so a
# misspelt value would fly as impedance without a word: the node refuses it instead (Capability._air_control)
AIR_CONTROLS = ("impedance", "position")
# ... and `camera_check` (perception/camera_check.MODES): the run reads anything it does not know as "run"
CAMERA_CHECKS = ("run", "none")
NOTHING_RAN = ". Nothing ran"  # the end of a goal's bad_config refusal, which availability's reason has not


def check_params(params):
    """`params` against open_box's schema (REVIEW_RULES O4: the base class does not enforce
    it): open_box takes none, so anything but an empty JSON object is EngineError("bad_params")
    (the dry run's `execute` included: it is gone)."""
    if not isinstance(params, dict):
        raise EngineError("bad_params", f"params must be a JSON object, not {type(params).__name__}")
    if params:
        raise EngineError("bad_params", f"open_box takes no params, not {', '.join(sorted(map(str, params)))}")


# the command line each action runs: the package's executable, as `ros2 run box_opening <it>`
EXECUTABLES = {"open_box": "press_demo"}
POLL_S = 0.05
# a cancel is Ctrl+C's: one SIGINT, which cancels the motion in flight and waits for the
# driver to confirm. A second, after this long, is its escalation; a kill after that.
CANCEL_ESCALATE_S = 15.0
CANCEL_KILL_S = 10.0
SHUTDOWN_WAIT_S = 3.0  # on SIGTERM: the run's own stop first, inside docker stop's grace period
# REVIEW_RULES O3: the orchestrator cancels any action still running after 120 s (fixed in
# rammp-orchestrator; an engine cannot ask for more), releases the arm and hibernates the engine.
# A run still going at this budget is stopped its own way (one Ctrl+C) and fails with `timeout`,
# so the end is the run's: its stop's worst (a second Ctrl+C after CANCEL_ESCALATE_S, a kill
# CANCEL_KILL_S after that) and the last world-state writes (WORLD_WAIT_S) still end inside the
# 120 s. The longest of 48 logged missions took 45 s, plus ~5 s to start.
ORCHESTRATOR_TIMEOUT_S = 120.0
WORLD_WAIT_S = 3.0
RUN_BUDGET_S = ORCHESTRATOR_TIMEOUT_S - CANCEL_ESCALATE_S - CANCEL_KILL_S - WORLD_WAIT_S - 2.0  # 90 s
# The line-up's share of those 120 s (LINE_UP_S): what the run's budget leaves once a long run has its time,
# so a run started on the line-up's last second still ends before its own stop (which leaves the arm where it
# is, the lid in its fingers if it comes then). A user not in place by then is told to press open again.
# A long run after its go, by the two runs of 2026-11-12 and the pacing since: ~1.5 s for the watch to hear
# the go, the first scene look (2 s where the wrist held the box, else 15 s), ~25 s of flight as flown, ~8 s
# more for the gentler looks and air_control=position (re-timed, not flown), ~10 s where a press or a grip is
# made twice: 37 s clean, 47-50 s with one of the long cases, more with both. 50 s (the longest of 48 logged
# missions with its start, before any of this) left such a run nothing: 55 until a lined-up run is timed
RUN_LONGEST_S = 55.0
LINE_UP_S = RUN_BUDGET_S - RUN_LONGEST_S  # 35 s
# A run the orchestrator does not bind whole (a goal from the UI whose 120 s this node keeps alive, KeptAlive, or
# one sent by hand) has RUN_BUDGET_S at full speed, and that much longer as its motions are slowed (speed_scale):
# 2026-12-04 21:30 (gen_1_5_full, speed_scale 0.5) the run opened the box and set the lid down, and its 90 s ran
# out 4 s into the way home (locate and spot 9 s, look 10, press 18, grip 19, lift 4, carry and set-down 23). The
# slowest speed counted is SLOWEST_BUDGET_SCALE's
SLOWEST_BUDGET_SCALE = 0.25
# ... and as slowed by the arm DRIVER's own speed scale too (its live global_speed_scale: the arm control panel's
# slider, 50 % by default, which anyone may lower at any time; client.driver_speed_scale), which multiplies every
# motion the run flies. 2026-12-04 it stood at 0.5 and the runs flew at 0.25x; one ran out of its 90 s (the brief of
# 2026-12-07, item 19). The run says the scale as it starts, at a line-up's go and before any motion where it changed
# (its 'driver_speed' rows: press_demo.driver_speed), and where it is below 1.0: the budget grows by it, the smallest
# heard in the run counting (Capability._follow, Tracker.driver_scale), and the run's own RunClock with it (the
# "driver" field budget_env hands it: press_demo.budget_follows); the line-up's panel says it (line_up.LineUp,
# ui_text.slow_arm). A timed goal is as before (its 120 s cannot grow). Box opening never SETS the driver's scale: a
# teammate may have lowered it on purpose. Off: the budget follows speed_scale alone and nothing is said on the
# panel, as at 8d470b2 (the run's WARNING and its rows stay). Not flown
DRIVER_SPEED_FOLLOWED = True


def run_budget_s(timed, lined_up_s, speed_scale, driver_scale=None):
    """The run's own time: under the orchestrator's 120 s (`timed`), RUN_BUDGET_S less the line-up's
    `lined_up_s`; else RUN_BUDGET_S at full speed, scaled up as `speed_scale` slows its motions, and as the arm
    driver's own `driver_scale` slows them too (DRIVER_SPEED_FOLLOWED; None: not heard, counted as 1.0), down to
    SLOWEST_BUDGET_SCALE of full speed in all."""
    if timed:
        return RUN_BUDGET_S - float(lined_up_s)
    slow = min(float(speed_scale), 1.0)
    if DRIVER_SPEED_FOLLOWED and driver_scale is not None:
        slow *= min(max(float(driver_scale), 0.0), 1.0)
    return RUN_BUDGET_S / max(slow, SLOWEST_BUDGET_SCALE)


# The run is told the time it has, in its environment as it is started (budget_env). Its stop at the budget
# is a Ctrl+C wherever it is, and a run cut with the lid in its fingers is the arm holding it; a lid that
# feels no table at its spot is taken on to another (owner 2026-11-19: "it should keep trying spots"), and
# each further spot is started only where the time left still holds it and the way back to the box after it
# (tasks/reach_lid_off.RunClock reads this; SPOT_S's note there has the numbers). The same name is written
# there: that module is the run's, not imported by the engine, and test_node holds the two equal
RUN_BUDGET_ENV = "BOX_OPENING_RUN_BUDGET"
# A line-up in the MIDDLE of a run (no press plans from where the chair stands: Capability._follow) has what
# is left of those same 35 s, counted from the goal's start: the run that goes on at its yes finds the box
# again and flies as a lined-up run does (RUN_LONGEST_S), and must still end before its own stop at
# RUN_BUDGET_S. Run 2 of 2026-11-17 said "no press plans" 16 s after its goal (1.5 s to start, the wrist's
# look 4.2 s, the proof of four tilts 7.7 s): about 19 s are left, of which the wrist's turn and the first
# word of the boundary take 3-7. With less than this left nothing is guided: the run ends at once,
# not_lined_up and recoverable, saying why no press planned, and the next open_box lines up FIRST
# (LINE_UP_FIRST_S), with the whole 35 s
GUIDE_MIN_S = 8.0
# After an open_box that ended not_lined_up from a line-up in the middle of its run, the next one within
# this long lines up before its first move, whatever `line_up` says: "press open again" then goes on from
# the line-up, not from another look and another proof (16 s of the 35 on run 2's numbers). Once: a line-up
# that then never sees the container (the scene camera alone, which may not see what the run's own look
# found) does not ask for another
LINE_UP_FIRST_S = 300.0
# A goal that came WITHOUT the orchestrator's token (sent by hand: `ros2 action send_goal`, the terminal
# program) has no orchestrator to cancel it at 120 s, and the owner's word for it is "don't end, just tell
# you how far to move until it's close enough then asking if ready y/n" (2026-11-17). Each of its line-ups
# waits for the person this long, the arm at rest with its wrist turned the while, and then ends as a
# timed one does (the wrist back to rest, not_lined_up, recoverable). Ten minutes: long enough to bring a
# chair round a table, short enough that a goal nobody is answering does not hold the arm's wrist turned
# and the node busy for the afternoon. The time a person takes is no part of such a run's own budget: it
# has RUN_BUDGET_S from its last go (Capability._follow), so no wait can cut a motion short
CONSOLE_LINE_UP_S = 600.0
# A goal from the UI is bound by the orchestrator's 120 s only where the orchestrator counts them from the
# goal. rammp-orchestrator e17c625 (2026-11-16, the commit after the one that put the token in the goal)
# counts them from the newest progress item instead: "only a stretch of total silence trips this"
# (orchestrator_node._drive_remote_execute_action; read in ~/orch_latest_ws, which the owner starts the UI
# from, 2026-11-19). Under such an orchestrator a line-up waits for the person as one sent by hand does, the
# run has RUN_BUDGET_S from its go, and no wait can cut a motion short. How long it waits is the owner's word
# (2026-11-19, asked how long the guidance should wait on the UI: "5 min"), the deployment's to change
# (`ui_line_up_s`; 0 is the 120 s rule above). First run against the real orchestrator and UI bridge with
# the app stood in for on 2026-11-19 (night-1116/ui1119/rig); not yet with the app itself
UI_LINE_UP_S = 300.0
# ... and no deployment's typing slip makes it for ever: a wait longer than a goal sent by hand has
# (CONSOLE_LINE_UP_S, where nobody is there to cancel) is cut to this
UI_LINE_UP_MAX_S = 600.0
# ... and all the line-ups of one such goal wait no longer than this together (Asking.left_s): one before
# the run and up to GUIDES_MAX in the middle of it each waited `ui_line_up_s` whole, 20 minutes at the
# fragment's 300 s, all of it one execution the orchestrator holds the arm and the UI for (review of PR #87,
# 2026-12-03, REVIEW_RULES O3: cap the total line-up time per goal). Ten minutes: two of the owner's five,
# and as long as one line-up may wait. A guidance in the middle of the run with under GUIDE_MIN_S of it
# left is not given: the action ends not_lined_up, recoverable, and the next open_box lines up first with
# its whole time, as under the 120 s rule. A goal sent by hand is not capped (CONSOLE_LINE_UP_S each)
UI_LINE_UPS_MAX_S = 600.0
# The orchestrator that does NOT restart its clock cancels a goal 120 s after it came, whatever progress it
# was sent. A cancel this node did not ask for, this close to that moment, of a goal whose progress was
# being kept alive, is taken for that: `ui_line_up_s` is 0 from then until the node is started again, and
# the log says so. It cannot undo that first cut; it keeps it from happening twice (review of 2026-11-19)
CLOCK_FROM_GOAL_S = (ORCHESTRATOR_TIMEOUT_S - 3.0, ORCHESTRATOR_TIMEOUT_S + 6.0)
# What keeps such a goal alive while nothing new is said (a person holding still while the reach is proved,
# the wait for their answer, a long carry): its newest progress, sent again once this long has passed with
# none (KeptAlive). A quarter of the orchestrator's 120 s: three may be lost before it would cancel
KEEP_ALIVE_S = 30.0
# A line-up that waits minutes for its person must not wait them out on a screen that no longer shows it. On
# the rig (2026-11-19, bridge_restart: the real orchestrator and UI bridge, the bridge stopped and started
# again while the chair was being guided) the new bridge refused this goal's token from then on ("token
# doesn't match the current ui_control grant"), the orchestrator pushed no new one, the app went on showing
# the last "Move closer" with a Cancel that reached nobody, and the node asked "Ready?" of no one until the
# line-up's time was up: 35 s under the 120 s rule, but five minutes now, the wrist turned all the while.
# So: a line-up of a goal with the UI whose panel the bridge has not held for this long ends, not_lined_up
# and recoverable, and its wrist turns back as at any line-up's end. Twenty seconds: a press takes the
# bridge's panel down for under a second (the next send opens it again), and a bridge that restarted does
# not come back for this goal however long it is given
UI_GONE_S = 20.0
# What "held" cannot tell: a bridge that hangs keeps the goal, and so does one whose app has gone (the
# tablet off, its network down). The bridge says once a second whether the app is connected
# (rammp_ui_bridge: ~/ue_connection, std_msgs/Bool). Heard at all in this action, it is part of "shown":
# none for this long, or its newest false, and the screen is not showing the panel
UE_SILENT_S = 5.0
UE_CONNECTION_TOPIC = "/%s/ue_connection"  # the bridge's node name (the base class's ui_bridge_node_name)
UI_GONE = "The screen is not showing this any more"  # the panel's words for it, should anything show them
UI_WENT = "the UI stopped showing the line-up's panel (none on it for %.0f s): nothing was pressed (start again)"


def goal_brings_token():
    """Whether this build's execute_action goal brings the UI's token (rammp-interfaces-ros2 2e02b09). The
    orchestrator that reads such a goal is the one whose 120 s restart at every progress item, bar the one
    commit between the two changes (8635b80, e17c625: the same afternoon). A build without it talks to the
    orchestrator before both, which ends every action 120 s after its goal: `ui_line_up_s` is 0 there."""
    try:
        from rammp_orchestrator_interfaces.action import ExecuteAction

        return "token" in ExecuteAction.Goal.get_fields_and_field_types()
    except Exception:  # noqa: BLE001 - no such interface here: nothing to wait longer under
        return False


def saying(error, says):
    """`error`, with its own words for its end on the UI's final notice (ui_text.SAYS: the key `says`) where its
    code's are not true of it."""
    error.says = says
    return error


class PanelWatch:
    """A line-up's source for a goal with the UI, which also says when the UI has gone: everything is the
    source's own, but `unable`, which the line-up reads on every tick and ends on (line_up.UNABLE), is also
    set once `shown()` (the bridge holds this goal's panel: Capability._shown) has been false for `gone_s`.
    `lost` then tells the engine which of the two it was."""

    def __init__(self, source, shown, gone_s=None, clock=time.monotonic):
        self._source, self._shown, self._clock = source, shown, clock
        self._gone_s = UI_GONE_S if gone_s is None else float(gone_s)
        self._since = clock()  # when the panel was last seen up (from the start: its first send is still to come)
        self.lost = False

    def __getattr__(self, name):
        return getattr(self._source, name)

    @property
    def unable(self):
        why = getattr(self._source, "unable", "")
        if why:
            return why
        if not self.lost:
            now = self._clock()
            if self._shown():
                self._since = now
            elif now - self._since >= self._gone_s:
                self.lost = True
        return UI_GONE if self.lost else ""


class KeptAlive:
    """An action's context under an orchestrator that restarts its 120 s at every progress item: all it is
    asked goes to the context as it is, and its newest progress is sent again wherever KEEP_ALIVE_S have
    passed with none. It rides on what every wait of this node already does every POLL_S, reading the cancel
    and the panel's press (cancelled, poll_ui_event), so no loop has a call to forget; a wait that reads
    neither is one of the run's own stops, seconds long. It proves that this node follows its run, no more:
    how long a run or a line-up may take is this node's own to end (RUN_BUDGET_S, Asking.left_s)."""

    def __init__(self, ctx, period_s=None, clock=time.monotonic):
        self._ctx, self._clock = ctx, clock
        self._period_s = KEEP_ALIVE_S if period_s is None else float(period_s)
        self._said, self._at = ("locate", 0.0, "starting", False), clock()

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def progress(self, phase, pct, message="", pausable=True):
        self._said, self._at = (phase, pct, message, pausable), self._clock()
        return self._ctx.progress(phase, pct, message, pausable=pausable)

    def beat(self):
        if self._clock() - self._at >= self._period_s:
            phase, pct, message, pausable = self._said
            self.progress(phase, pct, message, pausable=pausable)

    def cancelled(self):
        self.beat()
        return self._ctx.cancelled()

    def poll_ui_event(self):
        self.beat()
        return self._ctx.poll_ui_event()


# an instruction whose distance alone changed is said no oftener than this (line_up.LineUp's say_min_s): on
# the console, in the orchestrator's progress and in the node's log. The UI's panel is sent as it always was
SAY_MIN_S = 1.0
# A run told its line-up is over turns its wrist back and ends within this, or is stopped. A stop that comes
# while the wrist is still turning OUT (a reach_probe that ended as the line-up began) has the whole turn out,
# its settle, the turn back (a look each, about 3-4 s) and the run's own end (its threads, its log, its
# mission frames) before it: 11-13 s by the constants, which the 12 s this was until 2026-11-16 cut into, and
# a run stopped then is the arm holding. A cancel is read all through the wait (_turned_back), so a longer
# one costs nothing: out of time the action still ends inside the orchestrator's 120 s
# (LINE_UP_S + line_up.LINGER_S + the source's close + this + CANCEL_ESCALATE_S + WORLD_WAIT_S)
LINE_UP_END_S = 25.0
# "nothing was pressed", not "nothing moved": with the wrist look the wrist turned to look, and back to rest
NOT_LINED_UP = (
    "the container was not where the arm opens it within %.0f s: nothing was pressed (press open again in place)"
)
# ... of a line-up in the middle of a run that was not given at all: what the orchestrator's 120 s left it
NO_TIME_TO_GUIDE = (
    "%s, and this run had no time left to guide the chair (%.0f s of the %.0f s a line-up has were left, under "
    "%.0f): nothing was pressed. Press open again: it lines up first"
)
# ... and where the goal's line-ups had their UI_LINE_UPS_MAX_S between them
LINE_UPS_SPENT = (
    "%s, and this goal's line-ups had waited %.0f s of the %.0f s one goal may wait for its person: nothing was "
    "pressed. Press open again: it lines up first"
)
# the y or n of a person with no panel to press on: std_msgs/String, heard only while an action runs
ANSWER_TOPIC = "~/answer"
CONSOLE_ASK = "y / n"  # after the question on the console
UI_ASK = "(Open on the UI)"  # ... where it is the panel that is asked on
CONSOLE_HOW = "answer in open_box_terminal, or publish y or n on /box_opening/answer (std_msgs/String)"
CONSOLE_AGAIN = "Out of time. Start open_box again when you are in place"
# what the flight view's line-up step says it is: before the run's first move, and in the middle of it
LINE_UP_DOING = "lining the chair up with the box: move it as told"
GUIDE_DOING = "the arm rests and the wrist looks: move the chair as told"
GUIDE_SAYS = ". Move the chair as told"  # after why no press plans, in the progress of a run that is guided
# What a run that found no press from where the chair stands says, on the panel and in the progress, from
# that moment until it asks to be guided: it has not ended, and the arm may still be on its way to rest (the
# aimed button's case homes from the look pose, about 5 s on 2026-11-17's run 1). Nothing in it tells the
# person to move: until 2026-11-17's review these read "no way in from here: the chair is to move" and
# "going to rest: the chair is to move", for the whole home flight, and a person who drives on that word
# moves the chair under an arm still out over the table. The first word about moving is the line-up's own
# (GUIDE_SAYS, then "Move closer, about 15 cm"), which is said only once the run has asked: the arm at rest
NO_WAY_IN_WAIT = "no press plans from here: wait, the arm comes to rest first"
TO_REST = "going to rest"
# ... and what it says from the person's yes to a line-up in the middle of it, until its next row: the run
# has its go and looks for the box again. Nothing of before the yes is said after it (Tracker.went)
LOOKING_AGAIN = "looking for the container again"
# A run may ask to be guided for two more things than a press that does not plan (the "what" of its request
# and of its reach_refused row: press_demo.GUIDE_FAR, GUIDE_UNSEEN): a container its wrist sees out of the
# arm's reach, and (owner 2026-11-19) a container no camera sees at all. Each is said as what it is, from
# that row until the run asks, as NO_WAY_IN_WAIT is said of a press with no way in (Tracker.add); of a
# container that was never placed, "no press plans from here" is not what happened. Until 2026-11-19 the
# far top's row read NO_WAY_IN_WAIT too, and its reason went through the words for a press that does not
# plan ("no press plans from here: the way in does not plan")
FAR, UNSEEN = "far", "unseen"
# (no "wait, the arm comes to rest first" in these two: after a wrist look that found nothing the arm stands
# where it stood, at rest but for its wrist, and under the 120 s rule the run may be about to end: review of
# 2026-11-19. Where a side survey left the arm over its side, its home says TO_REST as it ends)
WAITS = {
    FAR: "out of reach from here",
    UNSEEN: "no container in view",
}
# ... what this node's own log line calls each as the chair is guided for it (_follow)
ASKED_FOR = {
    FAR: "the wrist sees the container out of the arm's reach",
    UNSEEN: "no camera sees the container",
}
# ... and what the not_lined_up of a line-up that ran out of time says the run had asked for (_line_up)
GUIDED_BECAUSE = {
    FAR: " -- the chair was guided because the wrist saw the container out of the arm's reach",
    UNSEEN: " -- the chair was guided because the run's own look had found no container",
}
# A line-up in which NO camera ever saw the container ends as one whose container never came into reach
# does (out of time: not_lined_up, recoverable, the wrist back at rest), with the words for what was
# missing: it was not that the container stood in the wrong place
NOT_SEEN = (
    "no camera saw the container within %.0f s: nothing was pressed (move the chair so that the container is "
    "in front of the arm, then press open again)"
)
CONSOLE_AGAIN_UNSEEN = "Out of time: the container was never seen. Start open_box again in front of it"
# Guidance is for what moving the chair can cure. What it cannot, a find or a line-up's watch says as what it
# is (guide.K_*: press_demo.no_container_kind, line_up.BoxSource), and the action ends on it, recoverable,
# with the code such a find always had (not_found) and a sentence of its own for the panel (review of
# 2026-11-19: each was guided with "The arm cannot see the container. Move the chair in front of it", for a
# wait that is five minutes on the UI). The reason for the log and the result, by kind ...
NO_CURE_WHY = {
    guide.K_NOT_CHOSEN: "a camera sees something that could be the container, and nothing ties it to the selected one",
    guide.K_SEVERAL: "a camera sees two things that could be the container, and nothing says which is meant",
    guide.K_FAULT: "what the line-up watches with delivers nothing",
}
# How often one goal's run may ask to be guided. Each guidance ends on the person's yes to "Ready", which
# the WATCH asks (one frame's find, reach_probe's proof); the run then looks for itself (its own views, the
# planner) and may find no container, or no press, again. Nothing held the two to agreeing, and on the UI's
# five-minute wait nothing ended the round either (review of 2026-11-19). After this many the next request
# ends the action, recoverable, saying that the two did not agree. Three: the integrator's number
GUIDES_MAX = 3
# what is said of an arm that holds where it stopped (error_for's arm_holds)
ARM_HOLDS = "the arm holds where it stopped: clear it, attended, before the next run"
LINE_UP_LATE = (
    "the run did not end within %.0f s of being told its line-up was over and was stopped (Ctrl+C): the wrist "
    "may stand part-turned -- " + ARM_HOLDS
)
# press_demo's last word of a line-up that ended without a go, its wrist turned back (line_up_watch)
LINE_UP_ENDED = "LINE-UP: ended without a go"
# ... its word as its wrist starts to turn to the view, and where the wrist then does not look after all
LINE_UP_TURNS = "LINE-UP: the wrist turns to look"
LINE_UP_NO_LOOK = "LINE-UP: the wrist does not look"
TAIL_LINES = 40
# How many goals' console files (runs/console-<stamp>.log: Capability._lines_to_file) the runs folder keeps: the
# newest, as many as it keeps run records (runtime/runner.RUNS_KEPT; its prune_runs removes only run-*). That
# module is the run's, not imported by the engine: test_node holds the two equal. A goal's file was 5-25 KB on
# 2026-11-20..12-02, so ~2.5 MB at most. Until review round 1 of 2026-12-02 (REVIEW_RULES R6) none was removed
CONSOLES_KEPT = 100

# a leg's row -> (phase, the fraction of the run done it ends, what the run is doing then, for
# the user) (REVIEW_RULES U2: progress runs from 0 to 1, its message a person's words, not a leg's
# name); rows are written as their legs end. First match wins.
LEG_PHASES = (
    ("survey:", "locate", 0.03, "looking for the container with the wrist camera"),
    ("reach:look", "look", 0.1, "looking for the button"),
    ("press:close", "look", 0.12, "reaching for the button"),
    ("reach:", "press", 0.2, "reaching for the button"),
    ("depth:approach", "press", 0.25, "pressing the button"),
    ("depth:", "press", 0.35, "pressing the button"),
    ("grip:", "grip", 0.5, "gripping the lid"),
    # (a set-down that felt no table: the lid is taken up again and on to another spot, or back onto the
    # container. These are 'lid:' legs too, and until 2026-11-19's merge the panel said "lifting the lid
    # off" of each of them, minutes after the lid was off)
    ("lid:back-up", "carry", 0.8, "no table felt there: taking the lid to another spot"),
    ("lid:back-", "carry", 0.85, "taking the lid back to the container"),
    ("lid:release", "release", 0.9, "letting go of the lid on the container"),
    ("lid:", "carry", 0.7, "lifting the lid off"),
    ("place:down", "carry", 0.8, "carrying the lid to the table"),
    ("place:touch", "carry", 0.85, "setting the lid down"),
    ("place:", "release", 0.9, "letting go of the lid"),
    ("home", "home", 1.0, "going home"),
)
# The panel's word that the container is open, as the lid is let go on the table, while the arm goes back to rest
# (the brief of 2026-12-07, item 22): the run's SET-DOWN and RELEASE lines (as the flight view reads them) or its rows
# (Tracker.lid_down) say the lid is down and let go, and the panel says ui_text.OPEN_GOING_HOME at OPEN_SAID_PCT, the
# Stop button still on it (the arm is still moving). The action itself ends as before, when the run ends with the arm
# home: its result and its final notice are the run's real end (a way home that fails after the word is that failure;
# a cancel is a cancel), and nothing releases the arm before that. The run of 2026-12-05 23:42 (console-20261205-234226
# .log): its SET-DOWN CONTACT line at 23:43:19.08, the release at 19.23, its place:open row 3 s later (after the
# retreat), its DONE with the arm home at 30.40: 11 s of a panel saying "letting go of the lid", then "going home", of
# a container already open. Off: the panel as at 8d470b2. Not flown
SAY_OPEN_AT_LID_DOWN = True
OPEN_SAID_PCT = 0.95
# notes that say a run is past its start: it has looked for the container, or given up on it. A home row before
# any of them (and before any leg above but the last) is the run's FIRST motion, to its start pose where the arm
# does not rest there; from one of them on, a home row is the way home (Tracker.add)
PAST_START = ("scene_fix", "wrist_survey", "wrist_first", "counter_edges", "reach_plan", "reach_refused")
# the mock's run: the real run's phases, in its words. "grip" holds the lid, "release" lets it go
# on the table, as the real run's rows say (Tracker)
MOCK_PHASES = {
    "open_box": (
        ("locate", 0.05, "found the container"),
        ("look", 0.1, "looking for the button"),
        ("press", 0.35, "pressing the button"),
        ("grip", 0.5, "holding the lid"),
        ("carry", 0.85, "setting the lid down"),
        ("release", 0.9, "letting go of the lid"),
        ("home", 1.0, "going home"),
    ),
}
MOCK_APPROACH_PHASES = 6  # the mock's line-up: its box comes into reach over this many mock_phase_s
# where the mock says it set the lid down (arm_mount, m): a stand-in, the mock sees nothing.
# flatbot's 2026-10-30 13:28 run set it down here, beside the box
MOCK_LID_XYZ = [0.597, -0.071, 0.209]
# The mock runs through the SAME code the real run does (_execute's line-up, Panel, _follow(), _sync_world(),
# error_for()) behind a MockRun/MockRunLog standing in for Run/RunLog (Run's own interface, the only seam), the
# same "one shared method, a swapped source" pattern _line_up() uses for BoxSource vs. line_up.MockApproach (#76):
# a hand-coded copy of the real run's phases and errors (the _mock() and MOCK_FAILURE_CYCLE #76 left unused, gone
# in the merge of 2026-12-03) drifts from LEG_PHASES/error_for() whenever those change. MOCK_PHASES above names
# the actions and their first phase, nothing more.

# the mock's canned run log, in the real run's own row shapes (leg/kind/ok, exactly RunLog.rows() would
# read from a real run's run-*.jsonl): every row LEG_PHASES/Tracker.add() would see on a full, successful
# run, so the mock's progress/phases/percentages and its held/released/opened world-state come from the
# identical Tracker this capability runs on a real run, not a separate mock-only phase table.
MOCK_RUN_SCRIPT = (
    {"leg": "scene_fix", "kind": "note", "origin_xyz": MOCK_LID_XYZ},
    {"leg": "reach:look", "kind": "motion", "ok": True, "outcome": "arrived"},
    {"leg": "press:close", "kind": "gripper", "ok": True, "outcome": "arrived"},
    {"leg": "reach:slide-in", "kind": "motion", "ok": True, "outcome": "arrived"},
    {"leg": "depth:press", "kind": "motion", "ok": True, "outcome": "arrived"},
    {"leg": "grip:open", "kind": "gripper", "ok": True, "outcome": "arrived"},
    {"leg": "lid_spot", "kind": "note", "xyz": MOCK_LID_XYZ},
    {"leg": "grip:close", "kind": "gripper", "ok": True, "outcome": "arrived"},
    {"leg": "lid:carry", "kind": "motion", "ok": True, "outcome": "arrived"},
    {"leg": "place:touch", "kind": "motion", "ok": True, "outcome": "arrived"},
    {"leg": "reach_grip_result", "kind": "note", "ok": True, "detail": "mock"},
    {"leg": "reach_setdown", "kind": "note"},
    {"leg": "place:retreat", "kind": "motion", "ok": True, "outcome": "arrived"},
    {"leg": "place:open", "kind": "gripper", "ok": True, "outcome": "arrived"},
    {"leg": "home", "kind": "motion", "ok": True, "outcome": "arrived"},
)


class MockOutcome:
    """One MOCK_OUTCOME_CYCLE entry: `kind` "raise" (bad_config, not_allowed, _bug -- none is a run's own failure,
    so none goes through Run/error_for(): the first two are refused before a run would start, as the real gates
    refuse them; _bug is a bare exception, which error_for() never produces) or "run" (every other failure: ends
    MOCK_RUN_SCRIPT after `prefix` of its rows, then the `rows` of its own a real run would write at that point,
    with `exit_code` and `lines`, read by the same Tracker and error_for() a real run's rows, exit code and
    console lines are)."""

    def __init__(self, code, kind, recoverable=None, message=None, prefix=None, exit_code=None, lines=(), rows=()):
        self.code = code
        self.kind = kind
        self.recoverable = recoverable
        self.message = message
        self.prefix = prefix
        self.exit_code = exit_code
        self.lines = lines
        self.rows = tuple(rows)

    def script(self):
        """The run's rows: MOCK_RUN_SCRIPT's first `prefix`, then its own."""
        return tuple(MOCK_RUN_SCRIPT[: self.prefix or 0]) + self.rows


def _refused(what, why):
    """The row a real run writes as its find ends on NO BOX (press_demo: reach_refused, its `what` the kind of
    find that no moving of the chair cures: guide.K_*), for a mock outcome."""
    return {"leg": "reach_refused", "kind": "note", "why": why, "what": what}


# every failure mock_fail_repeat cycles through, in the order the real run would meet them. For "run" entries
# the error_code/recoverable the UI's notice gets come from error_for() itself (code+lines below), exactly as
# a real run's do; only the "raise" entries (bad_config, not_allowed, _bug) name them directly, since none is a
# run's own outcome. prefix: how many of MOCK_RUN_SCRIPT's rows run first (so the failure's progress/world-state,
# held/released/opened, are whatever a real run that far along would have shown), and `rows` what the real run
# writes at that point of its own. The entries marked (box opening's) are the merge of 2026-12-03's: ends this
# branch's run and engine have that dev's had not (bad_config; exit 2's no_button and arm_holds; the line-up's
# wrist turn held part way; a find on what no moving of the chair cures, said in its own words: ui_text.SAYS),
# and the real put-back's own row, without which a put-back read as a lid still in the fingers
MOCK_NO_BOX = "[press_demo] NO BOX — the scene camera: no container (mock) — returning home"
MOCK_OUTCOME_CYCLE = (
    # (box opening's) _air_control/_camera_check: a setting it cannot have, refused before anything runs
    MockOutcome(
        "bad_config",
        "raise",
        recoverable=False,
        message='mock: air_control is not "impedance" or "position"' + NOTHING_RAN,
    ),
    MockOutcome("not_allowed", "raise", recoverable=False, message=NOT_ALLOWED + ": nothing ran (mock)"),
    MockOutcome(
        "not_lined_up",
        "run",
        prefix=0,
        exit_code=EXIT_NOT_LINED_UP,
        lines=("STOP: not lined up before the run would have started",),
    ),
    # (box opening's) the line-up's own wrist turn stopped part way, out or back: the arm holds
    MockOutcome(
        "arm_holds",
        "run",
        prefix=0,
        exit_code=EXIT_LINE_UP_HOLDS,
        lines=(
            "[press_demo] STOP: the line-up's wrist turn: stopped part way (mock) — the arm holds; nothing was pressed",
        ),
    ),
    MockOutcome("not_ready", "run", prefix=0, exit_code=1, lines=("not starting: the robot wasn't ready",)),
    MockOutcome("not_found", "run", prefix=0, exit_code=2, lines=("NO BOX: the container wasn't found",)),
    # (box opening's) a find on what no moving of the chair cures: the run's row says which (guide.K_*), and the
    # notice says that in its own words (Tracker.no_box, saying, ui_text.SAYS)
    *(
        MockOutcome(
            "not_found", "run", prefix=0, exit_code=2, lines=(MOCK_NO_BOX,), rows=(_refused(what, MOCK_NO_BOX),)
        )
        for what in (guide.K_NOT_CHOSEN, guide.K_SEVERAL, guide.K_FAULT)
    ),
    # (box opening's) the arm sent home from a NO BOX, and the way home stopped short of it: it holds out there
    MockOutcome(
        "arm_holds",
        "run",
        prefix=0,
        exit_code=2,
        lines=(MOCK_NO_BOX, "[press_demo] STOP: the way home did not get home (mock) — the arm holds"),
    ),
    # (box opening's) as the real run says it since 2026-11-19: exit 2, its words from the look pose
    MockOutcome(
        "no_button",
        "run",
        prefix=2,
        exit_code=2,
        lines=("[press_demo] STOP: no button from the look pose (mock) — nothing was pressed",),
    ),
    MockOutcome("not_home", "run", prefix=0, exit_code=3, lines=("STOP: the arm did not get home before the press",)),
    # (box opening's) as the real run says it since 2026-12-03: after the find, before the arm reaches out
    MockOutcome(
        "no_spot",
        "run",
        prefix=1,
        exit_code=1,
        lines=(
            "[press_demo] STOP: no spot for the lid on the table the scene camera measured (mock) — the arm has not "
            "reached out, nothing was pressed",
        ),
    ),
    MockOutcome(
        "contact_early", "run", prefix=2, exit_code=1, lines=("STOP: something else is in the way of the press",)
    ),
    MockOutcome("contact_late", "run", prefix=3, exit_code=1, lines=("STOP: the box is not where it was seen",)),
    MockOutcome("watch_failed", "run", prefix=4, exit_code=1, lines=("STOP: contact watch failed",)),
    MockOutcome("box_moved", "run", prefix=4, exit_code=1, lines=("STOP: the press MOVED the box",)),
    MockOutcome("no_press", "run", prefix=4, exit_code=1, lines=("STOP: nothing was pressed",)),
    MockOutcome("not_popped", "run", prefix=4, exit_code=1, lines=("STOP: pressed, but the knob is not up",)),
    MockOutcome("arm_holds", "run", prefix=5, exit_code=1, lines=("STOP: the arm holds where it stopped",)),
    MockOutcome(
        "lid_dropped",
        "run",
        prefix=12,
        exit_code=1,
        lines=("STOP: the lid slipped out of the fingers",),
        # (box opening's) as a real slip ends: the fingers opened and the arm home before its STOP line
        # (reach_lid_off's set-down: reach_setdown, place:open, home), so the lid is no longer held (review round 5)
        rows=(
            {"leg": "place:open", "kind": "gripper", "ok": True, "outcome": "arrived"},
            {"leg": "home", "kind": "motion", "ok": True, "outcome": "arrived"},
        ),
    ),
    MockOutcome(
        "lid_put_back",
        "run",
        prefix=11,
        exit_code=1,
        lines=("STOP: the lid is back on the box",),
        # (box opening's) the real put-back writes its row as the lid is back on the box (Tracker: no longer held)
        rows=({"leg": "lid_put_back", "kind": "note", "ok": True},),
    ),
    MockOutcome("arm_halted", "run", prefix=5, exit_code=EXIT_HALTED, lines=()),
    MockOutcome("stopped", "run", prefix=8, exit_code=-signal.SIGTERM, lines=("mid-grip: contact lost",)),
    MockOutcome("_bug", "raise", message="a bug during open_box (ValueError)"),
)
VIDEO_LINE = re.compile(r"\] VIDEO: .*: (\S+)$")
# ... and the process its MP4 is written by once the run has ended (camera_video.write_apart): the run hands
# it the pictures and ends, its result not held back by the writing (2026-11-30 17:56: 5.9 s, then a Cancel)
VIDEO_WRITER = re.compile(r"\] VIDEO: .*\bprocess (\d+)\b")
WRITER_POLL_S = 1.0  # how often a run's video writer left behind is looked at until it has ended (reap_writer)
# a line the run's own rclpy logger wrote: "[ERROR] [1793385477.635189323] [box_opening_run]: ..."
ROS_LINE = re.compile(r"^\[(DEBUG|INFO|WARN|ERROR|FATAL)\] \[[0-9.]+\] \[([^\]]*)\]: (.*)$")
LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
    "FATAL": logging.CRITICAL,
}


def share(*parts):
    from ament_index_python.packages import get_package_share_directory

    return str(Path(get_package_share_directory("box_opening"), *parts))


def executable(name):
    """The installed executable `name` of this package (what `ros2 run box_opening <name>` runs)."""
    from ament_index_python.packages import get_package_prefix

    return os.path.join(get_package_prefix("box_opening"), "lib", "box_opening", name)


def config_path(name, *where):
    """A config file by its name in the image's config/<where>, or an absolute path as it is."""
    return name if os.path.isabs(name) else share("config", *where, name)


def budget_env(env, budget_s, timed, speed_scale=None):
    """`env` with the run's own time in it (RUN_BUDGET_ENV), for the run started now: JSON, "s" the seconds
    until this node stops it (Capability._follow's budget_s), "from" the time.monotonic() they count from
    (now: the run's start, on the clock Run.started and _follow count by — the node and its run are
    processes on one host, and that clock is the host's, which no step of the wall clock moves; it was
    time.time() until the review of 2026-11-19), and "go" whether they start again, whole, at each go the
    run is given — a goal sent by hand (not `timed`), whose budget _follow counts from its last go; under
    the orchestrator's 120 s it never moves. The run's side of it is tasks/reach_lid_off.RunClock. A copy:
    the line-up's other children (reach_probe, the watch) are started on `env` as it was. `speed_scale`: the run's
    own, where its budget is to follow the driver's speed scale too ("driver": DRIVER_SPEED_FOLLOWED; never timed)."""
    told = {"s": round(float(budget_s), 1), "from": round(time.monotonic(), 3), "go": not timed}
    if speed_scale is not None and not timed and DRIVER_SPEED_FOLLOWED:
        # how the run makes its own count of it follow the driver's speed scale as it hears it (press_demo.
        # budget_follows), as this node's does (run_budget_s): the seconds at full speed, the run's own speed scale,
        # the slowest counted, and the driver's scale counted in "s" so far (1.0: none yet)
        told["driver"] = {
            "full_s": RUN_BUDGET_S,
            "speed": round(min(float(speed_scale), 1.0), 4),
            "floor": SLOWEST_BUDGET_SCALE,
            "scale": 1.0,
        }
    return dict(env, **{RUN_BUDGET_ENV: json.dumps(told)})


def reap_writer(pid, log, poll_s=None):
    """The run's video writer (camera_video.write_apart), still writing as the run ended, waited for on a
    thread of its own. Once the run has exited, the writer is this node's child where this node is its
    container's first process (sheppy's: no init in the container), and one nobody waits for stays a zombie
    until the node restarts; where it is some other process's (a run by hand, a node that is not process 1),
    there is nothing here to wait for. A writer that ends without its video is said. Returns the thread."""
    poll_s = WRITER_POLL_S if poll_s is None else float(poll_s)

    def wait():
        while True:
            try:
                done, status = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                return  # not this node's child: its own parent waits for it
            if done == pid:
                code = os.waitstatus_to_exitcode(status)
                if code != 0:
                    log(logging.WARNING, f"the run's video was not written (its writer, process {pid}, exited {code})")
                return
            time.sleep(poll_s)

    t = threading.Thread(target=wait, name="box-opening-video-writer", daemon=True)
    t.start()
    return t


def prune_consoles(runs, kept=CONSOLES_KEPT):
    """Keep the newest `kept` goals' console files of `runs` (console-<stamp>.log: the names sort as they were
    made), older ones removed. A file that cannot be removed is left. Never raises: pruning must not change how a
    goal goes."""
    try:
        olds = sorted(Path(runs).glob("console-*.log"))
    except OSError:
        return
    for path in olds[: max(0, len(olds) - kept)]:
        try:
            path.unlink()
        except OSError:
            pass


class Run:
    """One command line's run as a child process: its console lines logged (`log(level, text)`)
    and kept (the last TAIL_LINES), the video it announced and the process writing it, its exit code.
    A `log` that has `heard(msg)` is also told each of the line-up's messages, in order with the lines
    (PlanLines). `went_wall`: when the engine last told it to go (time.time(): _run_lines_up)."""

    def __init__(self, argv, env, log, talk=False):
        self.lines = deque(maxlen=TAIL_LINES)
        self.video = None
        self.video_writer = None  # the process writing its video as it ends (VIDEO_WRITER), until finish
        self.started = time.monotonic()
        self.timed_out = False  # stopped by the node at RUN_BUDGET_S
        self._log = log
        # `talk` (a run that may be lined up: --line-up before it starts, --guide in the middle of it): its
        # lines that begin with line_up.MARK are messages for the line-up, kept apart from its log
        # (messages()), and it is answered on its stdin (send())
        self._got, self._lock = [], threading.Lock()
        self._guide = None  # its request to be guided ({"guide": {...}}), until it is taken (take_guide)
        self.went_wall = None  # when it was last told to go (time.time(), the clock its rows carry)
        # its own session: a Ctrl+C at this node's terminal reaches it once, from here. Its
        # lines are decoded whatever they hold: a reader that died would leave the run
        # blocked on a full pipe, mid-motion.
        self.proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE if talk else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )
        self._reader = threading.Thread(target=self._read, name="box-opening-run", daemon=True)
        self._reader.start()

    def _read(self):
        for line in self.proc.stdout:
            line = line.rstrip("\n")
            if line.startswith(line_up.MARK):  # for the line-up, not the log: five a second while it watches
                try:
                    msg = json.loads(line[len(line_up.MARK) :])
                except ValueError:
                    continue
                heard = getattr(self._log, "heard", None)
                if heard is not None and isinstance(msg, dict):
                    heard(msg)  # (in order with its lines: PlanLines holds a plan's from the flight view)
                with self._lock:
                    if isinstance(msg, dict) and "guide" in msg:
                        # no press plans from where the chair stands (press_demo.guide_chair): a new line-up
                        # begins with this line, and what it said of an earlier one (the fixes of the frames
                        # between that one's yes and its go) is no word on where the box is now
                        self._guide = msg["guide"] if isinstance(msg["guide"], dict) else {}
                        self._got = []
                    else:
                        self._got.append((time.monotonic(), msg))
                continue
            ros = ROS_LINE.match(line)
            level, text = (LEVELS[ros.group(1)], f"[{ros.group(2)}] {ros.group(3)}") if ros else (logging.INFO, line)
            self.lines.append(text)
            m = VIDEO_LINE.search(text)
            if m:
                self.video = m.group(1)
                w = VIDEO_WRITER.search(text)
                self.video_writer = int(w.group(1)) if w else None
            self._log(level, text)

    def messages(self):
        """The line-up's lines it has said since the last call: (when read, message), oldest first."""
        with self._lock:
            got, self._got = self._got, []
        return got

    def take_guide(self):
        """Its request to be guided, the once: {"n", "box": where the box stood, "why": why no press plans
        there}; None where it has made none since the last one taken."""
        with self._lock:
            asked, self._guide = self._guide, None
        return asked

    def send(self, msg):
        """A line on its stdin (a run started with `talk`): the line-up's go, or stop."""
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError, AttributeError):  # it has ended, or was never to be talked to
            pass

    def alive(self):
        return self.proc.poll() is None

    def interrupt(self):
        """Ctrl+C, to the run alone (not to the ffmpeg its video may be encoding with)."""
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)

    def stop(self, wait_s, interrupt=True):
        """Its own stop (`interrupt` False: it was sent already, and a second Ctrl+C is its escalation), then
        a kill if it has not ended within `wait_s`."""
        if interrupt:
            self.interrupt()
        try:
            self.proc.wait(wait_s)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()

    def finish(self):
        """Its exit code, once it has exited (None before), its last lines read; the video writer it left
        behind waited for apart (reap_writer), the once."""
        self._reader.join(2.0)
        if self.proc.returncode is not None and self.video_writer is not None:
            pid, self.video_writer = self.video_writer, None
            reap_writer(pid, LOGGER.log)  # (the node's log, not the run's: its flight view has ended)
        return self.proc.returncode


# The run's words at the go that flies the plan it made while its person held still (press_demo.LINE_UP_FLIES:
# test_node holds the two equal), and the beginnings of those that end a line-up's hold on a plan's lines (PlanLines)
LINE_UP_FLIES = "LINE-UP: go — the arm flies what it planned while the person held still"
LINE_UP_OVER = ("LINE-UP: go", "LINE-UP: ended", "STOP:")


class PlanLines:
    """The log of a run that lines up (Run's `log`): each line logged as it comes (`log(level, text)`: the node's,
    and the goal's console file), then read by the goal's flight view (FlightView.feed), as FlightView.relay has
    it -- but for the lines of a plan the run makes while its person holds still (press_demo.PlannedLineUp: its
    find, its reach, its lid's spot), from its {"planning"} on (heard). Those the view reads at the go that flies
    that plan (the run's LINE_UP_FLIES), as if made after the go, as every plan was until 2026-12-04; a plan the
    run refuses or gives up ({"planned"} not ok, a new {"planning"}, a go that finds the box elsewhere, the line-up's
    end, a STOP) is dropped from the view. Read as they came, the view said "FIND ok" and "LOOK ... moving to look
    at the button" while the arm stood at rest and the person held still."""

    def __init__(self, log, view=None):
        self._log, self._view = log, view
        self._held = None  # the lines of the plan in hand, until its go; None: nothing held
        self._lock = threading.Lock()

    def heard(self, msg):
        with self._lock:
            if "planning" in msg:
                self._held = []
            elif "planned" in msg and not (msg.get("planned") or {}).get("ok"):
                self._held = None

    def __call__(self, level, text):
        self._log(level, text)
        if self._view is None:
            return
        with self._lock:  # (the view is fed in the run's own order)
            feed = [text]
            if self._held is not None:
                if not any(word in text for word in LINE_UP_OVER):
                    self._held.append(text)
                    return
                held, self._held = self._held, None
                if LINE_UP_FLIES in text:
                    feed = held + feed
            for line in feed:
                self._view.feed(line)


class RunLog:
    """The rows of the run log a run creates in `runs` (the first run-*.jsonl that was not
    there before it started), as they are written."""

    def __init__(self, runs, before):
        self.runs = Path(runs)
        self.before = before
        self.path = None
        self._at = 0
        self._partial = ""

    @staticmethod
    def existing(runs):
        return set(Path(runs).glob("run-*.jsonl")) if Path(runs).is_dir() else set()

    def rows(self):
        if self.path is None:
            new = sorted(self.existing(self.runs) - self.before)
            if not new:
                return []
            self.path = new[0]
        try:
            with open(self.path) as f:
                f.seek(self._at)
                text = f.read()
                self._at = f.tell()
        except OSError:
            return []
        lines = (self._partial + text).split("\n")
        self._partial = lines.pop()  # a row not yet finished
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out


class MockProc:
    """`Run.proc`'s interface for a MockRun: no child process, so `.poll()` delivers one of its rows'
    worth of "elapsed time" per call -- the same one-row-per-loop-iteration pace `_follow()` drains a
    real run's log file at -- returning None until every row has had its iteration, then the outcome's
    exit code. `.send_signal()`/`.kill()` end it at once (killed by that signal): `_follow()`'s cancel
    and escalation paths call them unconditionally and must never block or raise. `phase_s` (mock_phase_s):
    each row (and the exit itself) is held back until that long has passed since the last one, so the
    panel shows each phase that long; 0 (the default) and a row is delivered on every call, over at once,
    as the mock always was."""

    def __init__(self, nrows, exit_code, phase_s=0.0):
        self._nrows = nrows
        self._exit_code = exit_code
        self._phase_s = phase_s
        self._last = time.monotonic()
        self.ticks = 0
        self.returncode = None

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        now = time.monotonic()
        if self._phase_s > 0.0 and now - self._last < self._phase_s:
            return None
        self._last = now
        if self.ticks < self._nrows:
            self.ticks += 1
            return None
        self.returncode = self._exit_code
        return self.returncode

    def send_signal(self, _sig):
        if self.returncode is None:
            self.returncode = -signal.SIGINT

    def kill(self):
        if self.returncode is None or self.returncode >= 0:
            self.returncode = -signal.SIGKILL

    def wait(self, timeout=None):
        return self.returncode


class MockRun:
    """Run's interface for the mock: MOCK_RUN_SCRIPT's rows (or a failing prefix of them), a MockProc
    standing in for the child process, and `lines` seeded with the console line(s) a real run like
    this would have said last -- so error_for() reads the mock's outcome exactly as a real run's."""

    def __init__(self, rows, exit_code, lines, phase_s=0.0):
        self.lines = deque(lines, maxlen=TAIL_LINES)
        self.video = None
        self.started = time.monotonic()
        self.timed_out = False
        self.proc = MockProc(len(rows), exit_code, phase_s=phase_s)

    def take_guide(self):
        """Run's: the mock's run never asks to be guided (its line-up, where it has one, comes first)."""
        return None

    def messages(self):
        """Run's: nothing for a line-up."""
        return []

    def send(self, msg):
        """Run's: a line on its stdin; the mock's run reads none."""

    def alive(self):
        return self.proc.poll() is None

    def interrupt(self):
        self.proc.send_signal(signal.SIGINT)

    def stop(self, wait_s, interrupt=True):
        if interrupt:
            self.interrupt()
        if self.proc.returncode is None:
            self.proc.kill()  # (its Ctrl+C was sent already) nothing to wait for: the mock's run ends at once
        self.proc.wait(wait_s)

    def finish(self):
        return self.proc.returncode


class MockRunLog:
    """RunLog's interface for a MockRun: its rows, delivered one per `proc` tick (MockProc) instead of
    read from a run-*.jsonl file. `.path` stays None, as the real log before a run's file exists: the
    mock's `run_log` result is None, as it always was, and Tracker.up()'s "looking for the container"
    is never said (the mock's own first row, scene_fix, carries that progress instead)."""

    def __init__(self, proc, rows):
        self.path = None
        self._proc = proc
        self._rows = rows
        self._sent = 0

    def rows(self):
        n = min(self._proc.ticks, len(self._rows))
        out = self._rows[self._sent : n]
        self._sent = n
        return out


class WorldWriter:
    """A run's world-state writes, made in order on a thread of their own (REVIEW_RULES R4): an
    orchestrator call waits up to 10 s for its service and 10 s for the answer, and the poll loop
    that follows the run (its budget, its cancel) must never wait on one. `put` queues a write,
    a callable that returns whether it was taken; `wait` joins what is queued, at most `timeout_s`."""

    def __init__(self, log):
        self._log = log
        self._q = queue.Queue()
        self._thread = threading.Thread(target=self._work, name="box-opening-world-state", daemon=True)
        self._thread.start()

    def put(self, what, write, done=None):
        """Queue `write` (said as `what` where it is refused); `done(ok)` once it is answered."""
        self._q.put((what, write, done))

    def _work(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            what, write, done = item
            try:
                ok = bool(write())
            except Exception as e:  # noqa: BLE001 -- Cancelled included: no write once cancelled
                self._log.error(f"the world state was not told {what}: {type(e).__name__}: {e}")
                ok = False
            else:
                if not ok:
                    self._log.error(f"the world state was not told {what}")
            if done is not None:
                done(ok)

    def wait(self, timeout_s):
        """Every write queued so far answered (True), or `timeout_s` gone (False: said)."""
        self._q.put(None)
        self._thread.join(timeout_s)
        if self._thread.is_alive():
            self._log.error(f"the world-state writes did not finish in {timeout_s:.0f} s: some may be missing")
            return False
        return True


# The run's panel on the UI (Panel). The bar's scale is the UI's, 0 to 100 (docs/UI_JSON_SCHEMA.md, the
# base class's example); ctx.progress keeps REVIEW_RULES U2's fraction from 0 to 1.
PANEL_TITLE = ui_text.TITLE
PANEL_CANCEL = "cancel"  # the Stop button's id (its label is Stop, as on every capability's panel: #60)
# with its style, as the orchestrator's own progress panel sends its Cancel (engine_node._progress_panel:
# "warning") and the bridge's schema asks of every button (rammp-UI-bridge docs/USER_INPUT_JSON_SCHEMA.md 6.3)
PANEL_CANCEL_BUTTON = {"button_id": PANEL_CANCEL, "label": "Stop", "style": "warning"}
PANEL_PCT = 100.0
# an unchanged panel is sent again this often: a goal the bridge ended on its own (its abort, a refusal) is opened
# again by the next send, and Stop is back on the screen (the microwave engine's period)
PANEL_REFRESH_S = 1.0
PANEL_CANCELLED = "Cancelled: the arm is stopping where it is"
PANEL_TIMED_OUT = "Taking too long: the arm is stopping where it is"
# a line-up that ended without its Open: the run turns its wrist back to rest, and Stop stays on the screen
PANEL_TURNING_BACK = "The wrist is turning back to rest"
PANEL_LINE_UP_OVER = "Ending"  # the run told its line-up is over, where its wrist never turned
# the final notice (Done, Stopped, failed) is waited on for its Done at most this long, and never past the
# orchestrator's 120 s less NOTICE_MARGIN_S from the goal's start: a notice must never become its timeout
NOTICE_S = 60.0
NOTICE_MARGIN_S = 10.0


class Panel:
    """open_box's panel on the UI for as long as it runs (REVIEW_RULES U3): what the run is doing (the phase and
    the message its progress reports), a bar, and ONE button, Stop. No Pause, and `pausable` false: a run is one
    motion and cannot pause. Once the run is being stopped (`stopping`: a cancel, its budget) it says so and has
    no button left: there is nothing more to ask of it.

    It asks the user nothing and waits for nothing: `tick()` (the follow loop's, every POLL_S) reads a press and
    sends the panel where it changed or PANEL_REFRESH_S has passed, both calls the base class answers at once.
    Its life is the run's: the base class closes it as execute() ends (at most RUN_BUDGET_S and the run's stop),
    with the token it was shown by. `live()`: whether this execution has the UI at all (Capability._ui_live);
    without it nothing is sent, and a run is as it was."""

    def __init__(self, ctx, live, clock=time.monotonic):
        self._ctx = ctx
        self._live = live
        self._clock = clock
        self._said = ("locate", 0.0, "starting")
        self._sent = None  # the panel as last sent, None where the last send did not go out
        self._tried_at = None  # when a send was last tried
        self.pressed = False  # Stop was pressed on it (it stays said)
        self.stopping = ""  # the run is being stopped, in the user's words: no button is offered

    def say(self, phase, pct, message=""):
        """What the run does now: the progress it just reported."""
        self._said = (str(phase), float(pct), str(message))

    def again(self):
        """The next tick sends the panel whatever was sent last: a line-up in the middle of the run had the
        screen meanwhile, and its last panel is what the bridge shows."""
        self._sent = self._tried_at = None

    def panel(self):
        phase, pct, message = self._said
        text = self.stopping or (message[:1].upper() + message[1:])
        return {
            "title": PANEL_TITLE,
            "message": wrap(text),  # the UI does not wrap: a long line runs off its screen (capability_ui.wrap)
            "progress": {"phase": phase, "pct": round(PANEL_PCT * pct, 1), "message": text, "pausable": False},
            "buttons": [] if self.stopping else [dict(PANEL_CANCEL_BUTTON)],
        }

    def tick(self):
        """Read a press, and send the panel where it is due: at once where it changed (or a press took the
        bridge's panel down), every PANEL_REFRESH_S where it did not, and no oftener than that where the last
        send did not go out. True the once Stop is pressed: the panel says the arm is stopping from then on."""
        event = self._ctx.poll_ui_event()
        pressed = False
        if event is not None and event.get("type") == "button":
            # any press ends the bridge's goal, and its panel with it: the next send opens it again
            self._sent = self._tried_at = None
            pressed = event.get("button_id") == PANEL_CANCEL and not self.pressed and not self.stopping
            if pressed:
                self.pressed, self.stopping = True, PANEL_CANCELLED
        panel, now = self.panel(), self._clock()
        due = self._tried_at is None or now - self._tried_at >= PANEL_REFRESH_S
        if due or (self._sent is not None and panel != self._sent):
            self._tried_at = now
            live = self._live()
            ok = live and self._ctx.update_user_panel(panel_json=panel)
            self._sent = panel if ok else None
        return pressed


class Asking:
    """How one goal's line-ups are said and asked, and how long each may take: decided ONCE, as the goal
    comes (execute), so that nothing later takes another view of it.

    `ui`: the goal has the UI (Capability._ui_live): the panel says and asks, Open is the yes. Without it
    the flight view says each line on this node's console and the question is answered y or n on ~/answer
    (the answers are read either way: a y is Open's press, an n is Stop's).
    `timed`: the orchestrator ends the goal 120 s after it came, so its line-ups must end LINE_UP_S after
    the goal began, whichever of them it is (the orchestrator's goal, where its clock is not kept alive:
    Capability._ui_wait_s). Not timed, each line-up waits for the person: `wait_s`, the UI's wait for the
    orchestrator's goal (UI_LINE_UP_S, the deployment's `ui_line_up_s`), and CONSOLE_LINE_UP_S (None) for a
    goal sent by hand, which nothing cancels.
    `view`: the goal's flight view (None: nothing is written). `find`: whether a find follows a yes on it
    (the mock's does not: it has no flight view of its run). `carried`: this goal lines up first because
    the one before it ended in the middle of a line-up (Capability._lines_up).
    `refused`: every place ((x, y, lid z), the arm's frame) where a run found no press and asked to be
    guided, for as long as the goal lasts and into the goal a line-up is carried to: each line-up's source
    is told them all (line_up.BoxSource). As first written only the place of the request in hand was held,
    for that one line-up: a second guidance forgot the first place, and the carried line-up knew none, so
    either could ask "Ready?" on the very spot a run had refused (review of 2026-11-17).
    `yeses`: how many of the goal's line-ups have ended on the person's yes so far (_line_up).
    `instance_id`: the selection the goal came with, which a line-up carried from it is for (_line_up_again).
    `pct`: how far the goal's run had come (Tracker.pct) as its newest line-up began, which that line-up's
    progress says: progress never goes back (REVIEW_RULES U2). 0 before the run's first move.
    `waited_s`: how long the goal's line-ups have taken so far, each to its yes (_line_up): where they wait
    `wait_s`, together never past UI_LINE_UPS_MAX_S (left_s, in_all_s)."""

    def __init__(
        self, ui, timed, started, view=None, find=True, carried=False, refused=(), wait_s=None, instance_id=""
    ):
        self.ui, self.timed, self.started, self.view, self.find = bool(ui), bool(timed), started, view, find
        self.wait_s = None if wait_s is None else float(wait_s)
        self.carried = bool(carried)
        self.refused = [list(place) for place in refused or ()]
        self.yeses = 0
        self.instance_id = str(instance_id or "")
        self.pct = 0.0
        self.waited_s = 0.0

    def left_s(self, now=None):
        """How long a line-up that begins now may take."""
        if not self.timed:
            if self.wait_s is None:
                return CONSOLE_LINE_UP_S
            return min(self.wait_s, self.in_all_s())
        return LINE_UP_S - ((time.monotonic() if now is None else now) - self.started)

    def in_all_s(self):
        """What is left of UI_LINE_UPS_MAX_S, the time the line-ups of a goal that waits `wait_s` for its person
        have together; None for any other goal (the 120 s rule bounds its line-ups, or it was sent by hand)."""
        if self.timed or self.wait_s is None:
            return None
        return max(0.0, UI_LINE_UPS_MAX_S - self.waited_s)


class Tracker:
    """A run's rows as it goes: the progress each says, and what the result reports.
    `instance_id`: the container the orchestrator selected when the goal came, kept for the
    whole run (a hibernate clears the engine's own mid-run; REVIEW_RULES O3)."""

    def __init__(self, action_id, instance_id=""):
        self.action_id = action_id
        self.instance_id = instance_id
        self.pct = 0.0
        self.looking = False  # said once, as the run's log appears: it is up and looking for the container
        self.past_start = False  # a row past the run's start was read: a home row from here on is the way home
        # the run found no press from where the chair stands and is to be guided (its reach_refused row says
        # so): a home row from here to its request (its "guide" row) is the arm going to rest for the chair's
        # move, not the way home, and no more of the run is done by it
        self.to_rest = False
        # when the run last asked to be guided and was let go on (went): a row it wrote before that is of
        # before the person's yes, whenever it is read
        self.asked_at = None
        self.presses = 0
        self.grips = 0
        self.lid_spot = None
        self.set_down = False
        self.released = False
        self.held = False  # the lid in the fingers: from the grip that held it to its release or put-back
        self.held_said = False  # ... as the world state was last told (Capability._sync_held)
        self.moved = False  # a motion of the run moved the arm (its row read)
        self.home = False  # ... and the last that did was a way home (or to rest) that got there
        self.opened = None  # the object record's `opened`: None not asked, then the orchestrator's answer
        # what the run's NO BOX was, where its row says (guide.K_*: press_demo.no_container_kind), for the
        # final notice's own words on how the action ended (ui_text.SAYS)
        self.no_box = None
        # the arm driver's speed scale, the smallest the run's 'driver_speed' rows said (None: none heard): what
        # its budget counts (Capability._follow, DRIVER_SPEED_FOLLOWED)
        self.driver_scale = None
        # the panel said the container is open, the lid let go on the table, the arm on its way to rest
        # (Capability._said_open, SAY_OPEN_AT_LID_DOWN): the rows of the way home say so too from then on
        self.said_open = False

    def add(self, row):
        """The (phase, %, message) this row says, or None."""
        leg, kind = str(row.get("leg", "")), row.get("kind")
        if kind == "note" and leg == "driver_speed":
            # (whenever written, a line-up's before its yes too: the smallest scale of the run counts)
            scale = row.get("scale")
            if isinstance(scale, int | float) and not isinstance(scale, bool) and 0.0 < scale <= 1.0:
                self.driver_scale = scale if self.driver_scale is None else min(self.driver_scale, scale)
            return None
        if self._of_before_the_yes(row):
            # read late: the chair was guided and the person has said yes since (went). What the row says
            # (that no press plans, that the arm goes to rest) was true before that, and is not said after it
            return None
        if kind == "note":
            self.past_start = self.past_start or leg in PAST_START
            if leg == "reach_refused" and row.get("guided"):
                self.to_rest = True
                # (never that the chair is to move: NO_WAY_IN_WAIT; what the run is guided for, where it
                # says: a container out of reach, or one no camera sees)
                return "locate", self.pct, WAITS.get(row.get("what"), NO_WAY_IN_WAIT)
            if leg == "guide":
                self.to_rest = False
            return self._note(leg, row)
        ok = bool(row.get("ok"))
        if kind == "motion" and (ok or row.get("progress")):
            self.moved, self.home = True, leg == "home" and ok
        if leg == "depth:press" and ok:
            self.presses += 1
        if leg == "grip:close":
            self.grips += 1
        if leg == "place:open" and ok:
            self.released = True
        if leg in ("place:open", "lid:release") and ok:
            self.held = False
        for start, phase, pct, doing in LEG_PHASES:
            if leg.startswith(start):
                if phase == "home" and not self.past_start:
                    # the run's first motion, to its start pose (press_demo.home_first): not the way home, and
                    # no part of the run done (flatbot 2026-11-11 18:06 began so, and reported 100 % at once)
                    phase, pct, doing = "locate", self.pct, "going to the start pose"
                elif phase == "home" and self.to_rest:
                    # the arm goes to rest before the chair is guided (reach_press.no_way_in, press_demo.
                    # guide_chair): the run goes on from the find after it, and its bar must still have room
                    phase, pct, doing = "locate", self.pct, TO_REST
                else:
                    self.past_start = True
                self.pct = max(self.pct, pct)
                if self.said_open and phase == "release":
                    # the panel said the container is open as the lid was let go (Capability._said_open): the
                    # retreat's and the release's rows (written as the retreat ends) are of the way home it said,
                    # not "letting go of the lid" again. A leg that stopped says so, as ever; the home row, written
                    # as the arm arrives, says what it always said
                    return "home", self.pct, ui_text.OPEN_GOING_HOME if ok else f"{doing}: stopped"
                return phase, self.pct, doing if ok else f"{doing}: stopped"
        return None

    def open_said(self, let_go, slipped=False):
        """The (phase, %, message) that tells the panel the container is open and the arm on its way back to rest,
        the once, as the lid is let go on the table: `let_go`, the run's own lines say so (the flight view's reading
        of its SET-DOWN and RELEASE lines), or its rows do (lid_down: a second or more later, after the retreat).
        None before that, after it was said, of an action that is not open_box, and where the run's lines say the lid
        slipped out of the fingers on the way (`slipped`): what was let go then was no lid on the table."""
        if self.said_open or self.action_id != "open_box" or slipped or not (let_go or self.lid_down()):
            return None
        if self.pct >= 1.0:
            # the home's own row is in already (rows read together, a short way home): "going home" has been said,
            # and the early words would come after it
            self.said_open = True
            return None
        self.said_open = True
        self.pct = max(self.pct, OPEN_SAID_PCT)
        return "home", self.pct, ui_text.OPEN_GOING_HOME

    def went(self, asked_at=None):
        """The person's yes to a line-up in the middle of the run (Capability._follow), and the progress
        that says where the run is from here: ("locate", %, LOOKING_AGAIN). The run has its go, so whatever
        was said of the refusal the chair was guided for is over: with the UI, the run's panel came back
        after Open with its last word still on it, "No way in from here: the chair is to move" beside
        Cancel, for as long as the run took to find the box again (the scene look's 2 s and the wrist's
        frames, up to 15 s more), while the arm was about to reach out (review of 2026-11-17). Nothing may
        tell the person to move once they have said yes. `asked_at`: when the run asked to be guided (this
        host's time.time(), which stamps the run's rows too): a row it wrote before that says nothing
        from here on, whenever it is read (add)."""
        self.asked_at = time.time() if asked_at is None else asked_at
        self.to_rest = False
        return "locate", self.pct, LOOKING_AGAIN

    def from_go(self, at):
        """The run's line-up before its first move ended on the person's yes at `at` (time.time(), the clock the run's
        rows carry; None: nothing changes): what it wrote before that (the plans it made while they held still, a
        place it refused then, the line-up's own move to rest) is the line-up's, said as the line-up's, and says
        nothing from here on (as of before a guidance's yes: went)."""
        if at is not None:
            self.asked_at = float(at)

    def _of_before_the_yes(self, row):
        """Whether the run wrote `row` before it last asked to be guided and was let go on (its "t": the run
        stamps every row; one with none is taken as it comes)."""
        t = row.get("t")
        return self.asked_at is not None and isinstance(t, int | float) and t < self.asked_at

    def up(self):
        """("locate", %, message) the once, as the run's log appears: the run is up (its start-up and readiness
        take a second or two) and looks for the container, which with the scene camera can take 15 s in which
        no row is written."""
        if self.looking:
            return None
        self.looking = True
        return "locate", self.pct, "looking for the container"

    def _note(self, leg, row):
        if leg == "line_up" and row.get("stage") == "go" and row.get("planned") is not None:
            # the go of a run that planned while its person held still (press_demo.PlannedLineUp): it flies that
            # plan now, or (the box stood elsewhere) finds it and plans again
            doing = "reaching for the container" if row["planned"] else "looking for the container"
            return "locate", self.pct, doing
        if leg == "scene_fix" and row.get("origin_xyz"):
            x, y = row["origin_xyz"][:2]
            self.pct = max(self.pct, 0.05)
            return "locate", self.pct, f"found the container at [{x:.2f}, {y:.2f}]"
        if leg == "lid_spot" and row.get("xyz"):
            self.lid_spot = [round(float(v), 3) for v in row["xyz"]]
            x, y = self.lid_spot[:2]
            return "grip", self.pct, f"the lid will go to [{x:.2f}, {y:.2f}] on the table"
        if leg == "reach_setdown":
            self.set_down = True
        if leg == "lid_put_back" and row.get("ok"):
            self.held = False
            return "release", self.pct, "put the lid back on the container"
        if leg == "reach_grip_result":
            self.held = self.held or bool(row.get("ok"))
            return "grip", self.pct, "holding the lid" if row.get("ok") else "the grip missed the lid"
        if leg == "reach_refused":
            self.no_box = row.get("what") if row.get("what") in guide.NO_CURE else self.no_box
            return "locate", self.pct, "stopping: the run refused to go on"
        return None

    def lid_down(self):
        """The lid set down on the table and let go (the container is open, whatever follows)."""
        return self.set_down and self.released

    def lid_off(self, code):
        return self.action_id == "open_box" and code == 0 and self.lid_down()


NO_BUTTON = re.compile(r"no button")  # the look found the container and no button on it (error_for)
# a last word that says the arm holds where it stopped ("— the arm holds", "it holds", "The arm holds over
# where it was", "did not get home"): a person clears it. STOP_CODES' arm_holds row, and exit 2's too
ARM_HOLDS_SAID = re.compile(r"\bholds\b|did not get home")
# The run's last STOP line -> (error code, recoverable), first match wins (REVIEW_RULES U4).
# Recoverable only where the run says nothing moved, or that the arm got home with nothing
# held: a retry may then succeed. A STOP no rule names, and an exit with none (a traceback),
# is `failed`, not recoverable: nothing says where the arm is.
STOP_CODES = (
    (re.compile(r"not starting"), "not_ready", True),
    (re.compile(r"NO BOX"), "not_found", True),
    # (box opening's) no spot for the lid on the scene camera's map, chosen before the arm reaches out
    # (tasks/reach_lid_off.choose_spot_before_press): the run ends there, nothing pressed, the box shut
    (re.compile(r"no spot for the lid"), "no_spot", True),
    (ARM_HOLDS_SAID, "arm_holds", False),
    # the press's contact off the band around the cameras' top, none, or its watch failed
    # (tasks/press_contact): stopped there, back up and home
    (re.compile(r"something else is in the way"), "contact_early", True),
    (re.compile(r"the box is not where it was seen"), "contact_late", True),
    (re.compile(r"contact watch failed"), "watch_failed", False),
    (re.compile(r"MOVED the box"), "box_moved", True),
    (re.compile(r"slipped out of the fingers"), "lid_dropped", False),
    (re.compile(r"the lid is back on the box"), "lid_put_back", True),
    (re.compile(r"did not pop|the knob is not up|pressed nothing"), "not_popped", True),
    (NO_BUTTON, "no_button", True),
    (re.compile(r"nothing was pressed|nothing moved"), "no_press", True),
)


# the run's lines that say no press plans from where the chair stands and that the engine is asked to guide
# (reach_press.no_way_in, press_demo's wrist look), or that no camera sees the container (press_demo's main):
# never a run's last word (error_for)
NOT_AN_END = ("NO WAY IN:", "OUT OF REACH:", "NOT SEEN:")


def guide_reason(asked, default="no reason given"):
    """Why a run asked to be guided ({"what", "why"}: its request, press_demo.guide_chair), in a few plain
    words for a person: what its cameras were missing (flight_view.not_seen_reason), that the container
    stands out of reach, or each tilt's reason why no press plans (no_press_reason; `default` where the
    request gives none)."""
    what, why = asked.get("what"), str(asked.get("why") or "")
    if what == UNSEEN:
        return not_seen_reason(why)  # (one thing only, since 2026-11-19: nothing that could be it is in view)
    if what == FAR:
        return FAR_SEEN
    return no_press_reason(why or default)


def guide_rounds(asked):
    """Which of its goal's guidances a run's request is for (its "n": 1 for the first), 0 where it does not
    say."""
    try:
        return int((asked or {}).get("n") or 0)
    except (TypeError, ValueError):
        return 0


# what the run's client says as a Ctrl+C cancels a motion in flight (runtime/client.py PlannerClient.execute)
CUT_MID_MOTION = "Ctrl+C — cancel"


def timeout_recoverable(track, lines):
    """Whether a run stopped at its budget (its Ctrl+C) is recoverable, by STOP_CODES' rule: only where it
    had moved nothing, or stood home, when it was stopped. What tells: its rows (Tracker.moved, .home: the
    motions that moved the arm, the last of them a way home that got there) and its lines (a motion the
    Ctrl+C cut part way says so). Anything else, the arm stood somewhere the run had taken it: not
    recoverable. The lid in the fingers is the caller's (track.held)."""
    cut = any(CUT_MID_MOTION in ln for ln in lines)
    return not cut and (not track.moved or track.home)


def error_for(action_id, code, lines):
    """The EngineError a run that ended with `code` reports, from what it said last. Not from a line that
    said the chair was to be guided (NOT_AN_END): the run went on from it, and its reasons (a planner's
    "IK_FAIL", a camera's "NO BOX") are not how the run ended."""
    said = [ln for ln in lines if "STOP" in ln or "not starting" in ln or "FAIL" in ln or "NO BOX" in ln]
    said = [ln for ln in said if not any(mark in ln for mark in NOT_AN_END)]
    why = (said or list(lines) or [f"exit {code}"])[-1]
    if code == EXIT_HALTED:
        # the e-stop, or control lost: the run sent nothing after it (REVIEW_RULES C5)
        return EngineError("arm_halted", why, recoverable=False)
    if code == 2:
        # two ends share this exit: no container found (NO BOX), and, from the look pose, no button on the
        # one that was found (reach_press: "STOP: no button from the look pose"). The last word says which.
        # Until 2026-11-19 every exit 2 was not_found before the words were read, and no_button could not
        # be reached by a real run at all (the test fed its line with exit 1)
        sent_home = "NO BOX" in why or NO_BUTTON.search(why)  # the line of either end: it sent the arm home
        if said and not sent_home and ARM_HOLDS_SAID.search(why):
            # a later word than the one that sent the arm home, and it says the arm did not get there (the
            # home plan refused, a home leg failed): it stands out where the run left it, never a run to
            # simply ask for again. Only a later word: the sending line's own reason may say "holds" of
            # something else ("no survey pose the arm holds clear of the chair"), from an arm that got home
            return EngineError("arm_holds", f"{why} -- {ARM_HOLDS}", recoverable=False)
        if "NO BOX" not in why and NO_BUTTON.search(why):
            return EngineError("no_button", why, recoverable=True)
        return EngineError("not_found", why, recoverable=True)
    if code == 3:
        return EngineError("not_home", why, recoverable=True)
    if code == EXIT_NOT_LINED_UP:  # its line-up ended with no go (the engine's own stop is said by the engine)
        return EngineError("not_lined_up", why, recoverable=True)
    if code == EXIT_LINE_UP_HOLDS:  # its line-up's own wrist turn stopped part way, out or back: the code says so
        return EngineError("arm_holds", f"{why} -- {ARM_HOLDS}", recoverable=False)
    if code is not None and code < 0:  # killed: whatever it said last, it did not end its own way
        return EngineError("stopped", f"the run was ended by signal {-code}: {why}", recoverable=False)
    if said:
        for pattern, error_code, recoverable in STOP_CODES:
            if pattern.search(why):
                if error_code == "arm_holds":
                    why = f"{why} -- {ARM_HOLDS}"
                return EngineError(error_code, why, recoverable=recoverable)
    return EngineError("failed", why, recoverable=False)


class Capability(CapabilityEngine):
    display_name = "Open the container"
    # "food container" is the class the scene segmenter publishes. "food_container" is the same class without
    # its space, for a selection typed by hand: the orchestrator's interactive_perception_node (the UI's object
    # list on snorlax) reads `add <instance_id> <perception_class>` split on spaces, so the first cannot be typed
    perception_classes = ["food container", "food_container"]
    required_resources = ["arm", "gripper"]
    actions = [
        Action(
            "open_box",
            "Open the container",
            params_schema={"type": "object", "properties": {}, "additionalProperties": False},
        ),
    ]

    def __init__(self, **node_kwargs):
        super().__init__("box_opening", **node_kwargs)
        for name, default in PARAMS.items():
            if name == "ui_line_up_s":
                # a deployment that writes 0 or 300 means 0.0 or 300.0: an integer must not stop the node
                # from starting, least of all the 0 that says "my orchestrator is the older one"
                from rcl_interfaces.msg import ParameterDescriptor

                self.declare_parameter(name, default, ParameterDescriptor(dynamic_typing=True))
                continue
            self.declare_parameter(name, default)
        self._run = None  # the Run under way
        self._kept = None  # this goal's context where its orchestrator's clock is kept alive (_execute)
        self._ue_heard = None  # the bridge's newest word on its app in this action (_hear_bridge)
        self._clock_from_goal = False  # this node's orchestrator was seen not to restart its 120 s (execute)
        self._shutting_down = False
        self._answers = line_up.Answers()  # the y or n heard on ~/answer while an action runs (_hear_answers)
        # (when an open_box ended not_lined_up in the middle of its run, the places its runs refused): _lines_up
        self._line_up_first = None
        # this goal's cancel was the person's own: the panel's Stop, or an n on ~/answer (_cancel_from_ui). Its
        # end is a Stopped notice (execute): the screen is still this goal's
        self._ui_stopped = False
        self._ui_held = False  # this execution's run ended with the lid in the fingers (for its notice)
        self._ui_killed = False  # ... and was killed, not ended by its Ctrl+C: its notice says no arm state
        self._mock_attempts = {}  # mock_fail_repeat's count, per action_id, across separate goals (_mock_outcome)
        self._mock_pubs = self._mock_interface() if self.mock else []
        use_node_logger(self)
        self.context.on_shutdown(self._on_shutdown)
        self.get_logger().info(
            "allow_execute is on: open_box moves the arm"
            if self._allowed()
            else NOT_ALLOWED + " (open_box unavailable)"
        )

    def _mock_interface(self):
        """The mock's share of the real alternative's interface: a publisher, idle, on every topic
        the real run publishes (rammp-alternative.yaml `publishes`), with the run's own types and
        QoS — the gripper commands its run sends the driver, and with viz what its perception
        sees and decides. The real node holds none of them: its run does, and press_demo
        refuses to move an arm another program on the graph publishes gripper commands to. Nothing
        is ever sent on them (scripts/smoke.py checks that every declared topic appears)."""
        from rammp_arm_interfaces.msg import GripperSetpoint
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import String
        from visualization_msgs.msg import MarkerArray

        from box_opening.constants import GRIPPER_SETPOINT_TOPIC
        from box_opening.perception import viz

        best_effort = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        return [
            self.create_publisher(GripperSetpoint, GRIPPER_SETPOINT_TOPIC, best_effort),
            self.create_publisher(CompressedImage, viz.SCENE_TOPIC, 1),
            self.create_publisher(CompressedImage, viz.WRIST_TOPIC, 1),
            self.create_publisher(MarkerArray, viz.MARKER_TOPIC, 1),
            self.create_publisher(String, viz.STATUS_TOPIC, 1),
        ]

    def _param(self, name):
        """A PARAMS value as it is now: each goal reads its own (a deployment, or the sheppy TUI,
        may set one while the node runs), never a copy taken at start-up."""
        return self.get_parameter(name).value

    def _allowed(self):
        """allow_execute as it is now (a deployment may set it while the node runs)."""
        return bool(self._param("allow_execute"))

    def _ui_live(self):
        """Whether this execution may show its panel: the orchestrator pushed its token for it (standalone: never)
        and the bridge's request_user_input is there. Asked before every send, of the base class's own state,
        which has no call for it: as of feat/engine_update 8e7f0ab update_user_panel() logs a warning for every
        send without a token, and a run whose first send finds the bridge's server not there never opens its
        panel again (its ui_opening stays set)."""
        return self._assigned_token != bytes(16) and self._ui_request_client.server_is_ready()

    def _shown(self, ctx):
        """Whether the bridge holds this goal's panel now: the UI is there (_ui_live) and the base class has a
        goal of this run's accepted on it (its run's `ui_goal_handle`: None from a refusal, or a press, until
        the next send is taken). Where the base class cannot be asked (a context that is not its own), the
        UI being there is the answer."""
        if not self._ui_live():
            return False
        heard = self._ue_heard  # the bridge's newest word on its app, in this action: (when, connected)
        if heard is not None and (not heard[1] or time.monotonic() - heard[0] > UE_SILENT_S):
            return False
        run_ = getattr(ctx, "_run", None)
        if run_ is None or not hasattr(run_, "ui_goal_handle"):
            return True
        return run_.ui_goal_handle is not None

    def _hear_bridge(self):
        """From here to this action's end the bridge's word on whether its app is connected is heard
        (UE_CONNECTION_TOPIC), for _shown. The action's own subscription, as the answers' is."""
        self._ue_heard = None
        try:
            from std_msgs.msg import Bool

            bridge = self.get_parameter("ui_bridge_node_name").value
            self.create_action_subscription(Bool, UE_CONNECTION_TOPIC % bridge, self._on_ue_connection, 10)
        except ScopeClosed:
            pass  # no goal is running (a test drives execute() itself)
        except Exception as e:  # noqa: BLE001 - without it "shown" is the goal the bridge holds, as before
            self.get_logger().warning(f"the UI bridge's connection is not heard: {e!r}")

    def _on_ue_connection(self, msg):
        self._ue_heard = (time.monotonic(), bool(getattr(msg, "data", False)))

    def _cancel_from_ui(self, by="Stop pressed on the UI"):
        """The panel's Stop is the orchestrator's cancel: the base class's own Control.CANCEL, so the run ends the
        one way a cancel ends it (its Ctrl+C, the result cancelled, no world-state write after it). `by`:
        who cancelled, for the log (the person's n on ~/answer is the same cancel)."""
        self._ui_stopped = True  # the person's own: the action ends on a Stopped notice (execute)
        self.get_logger().warning(f"{by}: the action is cancelled")
        CapabilityEngine._on_control(self, Control.Request(command=Control.Request.CANCEL), Control.Response())

    def _timed(self, ui=False):
        """Whether this goal is the orchestrator's: it came with its token (`ui`: it has the UI, which is
        shown by that token). The orchestrator cancels it after ORCHESTRATOR_TIMEOUT_S: of the goal, and
        everything it waits for must fit inside that; or of silence, where its clock restarts at every
        progress item (_ui_wait_s). A goal with no token (sent by hand) has nothing to cancel it, and
        waits for the person (CONSOLE_LINE_UP_S)."""
        return bool(ui) or self._assigned_token != bytes(16)

    def _ui_wait_s(self):
        """How long a line-up of the orchestrator's goal waits for the person (`ui_line_up_s`, as it is now,
        at most UI_LINE_UP_MAX_S), its orchestrator's 120 s kept alive the while (KeptAlive). 0: the
        orchestrator counts its 120 s from the goal, and line-ups have what those leave. Always 0 on a build
        whose goal brings no token (the orchestrator it talks to is the one before the restart:
        goal_brings_token), for a value that is no number, and once this node has seen its orchestrator cut
        a goal at 120 s (_clock_from_goal)."""
        if self._clock_from_goal or not goal_brings_token():
            return 0.0
        try:
            wait = float(self._param("ui_line_up_s") or 0.0)
        except (TypeError, ValueError):
            return 0.0
        return min(wait, UI_LINE_UP_MAX_S) if wait > 0.0 else 0.0  # (a NaN is not > 0)

    def _hear_answers(self):
        """From here to this action's end the person's y or n is heard on ~/answer (std_msgs/String): the
        answer to a line-up's question where the goal has no panel to press on, an n the cancel at any
        moment. The subscription is the action's own (REVIEW_RULES: nothing is subscribed while idle), and
        an answer said before it began, to another action, is not kept."""
        self._answers.clear()
        try:
            from std_msgs.msg import String

            self.create_action_subscription(String, ANSWER_TOPIC, self._on_answer, 10)
        except ScopeClosed:
            pass  # no goal is running (a test drives execute() itself): answers are put straight in

    def _on_answer(self, msg):
        """A message on ~/answer. Never blocks, raises or ends the action (it runs on the action's gate)."""
        word = self._answers.put(getattr(msg, "data", ""))
        if word is None:
            self.get_logger().warning("an answer that is neither y nor n is no answer: %r" % str(msg.data)[:40])
        else:
            self.get_logger().info(f"answer heard: {word}")

    def _said_no(self, panel=None):
        """Whether the person's n came (read where no line-up is asking: while the run flies, while a wrist
        turns back): the cancel, as Stop on the panel is, which `panel` then says. A y heard here answers
        nothing: no question is up."""
        while True:
            answer = self._answers.poll()
            if answer is None:
                return False
            if answer == line_up.NO:
                if panel is not None and not panel.pressed:
                    panel.pressed, panel.stopping = True, PANEL_CANCELLED
                self._cancel_from_ui("n answered")
                return True

    def _far_m(self):
        """line_up_far_m as it is now, None where it sets no bound (0 or less)."""
        far = float(self._param("line_up_far_m") or 0.0)
        return far if far > 0.0 else None

    def _air_control(self):
        """air_control as it is now: "position" (unset too: PARAMS' default) or "impedance". Any other value is
        refused, EngineError("bad_config"), before anything runs: whoever set it meant one of the two."""
        value = str(self._param("air_control") or PARAMS["air_control"])
        if value not in AIR_CONTROLS:
            raise EngineError(
                "bad_config",
                f'air_control is {value!r}: it must be "impedance" or "position"' + NOTHING_RAN,
                recoverable=False,
            )
        return value

    def _camera_check(self):
        """camera_check as it is now: "run" (unset too) or "none". Any other value is refused,
        EngineError("bad_config"), before anything runs, as an air_control that is neither of its two is;
        "keep" with why it is not offered (camera_check.NO_KEEP)."""
        from .perception.camera_check import KEEP, NO_KEEP

        value = str(self._param("camera_check") or "run")
        if value not in CAMERA_CHECKS:
            raise EngineError(
                "bad_config",
                f'camera_check is {value!r}: it must be "run" or "none"'
                + (f" ({NO_KEEP})" if value == KEEP else "")
                + NOTHING_RAN,
                recoverable=False,
            )
        return value

    def _config_refused(self):
        """Why a goal would now be refused bad_config (_air_control, _camera_check), in that refusal's words but
        its NOTHING_RAN; "" where neither param is refused. availability() reports open_box unavailable with it:
        an action reported available must be runnable (REVIEW_RULES O1, review round 1 of 2026-12-02: it was
        offered, and every goal then failed bad_config). Never raises."""
        try:
            self._air_control()
            self._camera_check()
        except EngineError as e:
            return str(e).removesuffix(NOTHING_RAN)
        return ""

    def _rest_refused(self):
        """Why a goal would now be refused not_ready for its rest pose (_rest_args: a rest_pose file named that
        cannot be read, or whose pose is malformed), without its ": nothing ran"; "" where the pose reads.
        availability() reports open_box unavailable with it (REVIEW_RULES O1, review round 2 of 2026-12-03: it
        was offered, and every goal then failed not_ready). The mock rests nowhere: never asked. Never raises."""
        try:
            self._rest_args()
        except EngineError as e:
            return str(e).removesuffix(": nothing ran")
        return ""

    def _lines_up(self, instance_id=""):
        """(whether this execution lines up before its first move, whether that is carried over, the places
        carried with it): the `line_up` param as its goal comes; or, carried, the open_box before it ended
        not_lined_up from a line-up in the middle of its run no longer than LINE_UP_FIRST_S ago, so that
        "press open again" goes on from the line-up and not from another look and proof. With it come the
        places that goal's run refused (Asking.refused): the carried line-up does not ask "Ready?" on one of
        them, as the line-up it takes up would not have. Asked ONCE, by execute(), and handed down from
        there. A goal with no UI lines up too (owner 2026-11-17): on the console (Asking). Until then it was
        refused, line_up_unavailable.

        Carried only to a goal for the selection it was made for (`instance_id`, the goal's as it came): the
        orchestrator hibernates this engine after every open_box, so the carry outlives a hibernate by design,
        but another container's goal must not take up a line-up, and refused places, that were not its own
        (REVIEW_RULES O2, review round 1 of 2026-12-02). Such a goal drops it, as any next goal does."""
        first, self._line_up_first = self._line_up_first, None
        recent = first is not None and time.monotonic() - first[0] <= LINE_UP_FIRST_S
        carried = recent and first[2] == instance_id
        if recent and not carried:
            self.get_logger().info(
                "the open_box before this one ended in the middle of a line-up of another selection (%r, not "
                "%r): this one does not take it up" % (first[2], instance_id)
            )
        if carried and not self._param("line_up"):
            self.get_logger().info(
                "the open_box before this one ended in the middle of a line-up: this one lines up first"
            )
        return bool(self._param("line_up")) or carried, carried, (list(first[1]) if carried else [])

    def _line_up_again(self, ask):
        """The next open_box for this goal's selection lines up first (_lines_up), and knows every place this
        goal's runs refused."""
        self._line_up_first = (time.monotonic(), [list(place) for place in ask.refused], ask.instance_id)

    def _logged(self, text, view=None, level=logging.INFO):
        """A line of this node's own about a line-up. Where the goal's flight view says the same thing on
        the console (`view`: it is there), the line is kept in the goal's file alone (NodeLogHandler.keep),
        and nowhere where the goal has no file (the mock, full_console): the console has each thing once.
        Until 2026-11-17's review every instruction stood there twice, "[INFO] ... line-up: Move closer,
        about 25 cm" and under it the flight view's "say   Move closer, about 25 cm". With no view it is
        this node's log line, as it always was."""
        if view is None:
            logger = self.get_logger()
            (logger.warning if level >= logging.WARNING else logger.info)(text)
            return
        lines = getattr(self, "lines", None)
        if lines is not None:
            lines.keep(text, logging.getLevelName(level))

    def _lined_up_run(self, ctx, env, action_id, instance_id, ask):
        """The run started with --line-up and taken through its line-up (_run_lines_up): the Run, told to
        go on the user's yes. Until then it only watches (the wrist turned to look, gently, where the arm
        stands at rest, with wrist_first; else the scene camera, the run making the plans its yes flies while
        the person holds still: press_demo.PlannedLineUp). A run that cannot be started is the line-up's that
        cannot start (line_up_unavailable), nothing moved."""
        argv = self._argv(action_id, instance_id) + ["--line-up", "--guide"]
        # (its time: the whole budget from here, the line-up inside it; by hand, from its go: budget_env. Slowed by
        # speed_scale as _execute's own count of it is: until 2026-12-04 it was told RUN_BUDGET_S whatever the
        # speed, and at 0.5 chose its lid's spots on 90 s of the 180 it had)
        speed = self._param("speed_scale")
        told = budget_env(env, run_budget_s(ask.timed, 0.0, speed), ask.timed, speed_scale=speed)
        try:
            run_ = Run(argv, told, PlanLines(LOGGER.log, ask.view), talk=True)
        except OSError as e:
            if ask.view is not None:
                ask.view.guide_start(LINE_UP_DOING)
                ask.view.guide_end(False, "could not start (%s)" % e)
                ask.view.arm = "at rest (nothing moved)"
                ask.view.finish(None, cancelled=False, timed_out=False, held=False)
            raise EngineError(
                "line_up_unavailable", f"the line-up could not start ({e}): nothing moved", recoverable=False
            ) from e
        self._run = run_  # a shutdown stops it (_on_shutdown)
        self._run_lines_up(ctx, env, run_, action_id, instance_id, ask)
        return run_

    def _run_lines_up(self, ctx, env, run_, action_id, instance_id, ask, asked=None):
        """`run_`, which watches the container, taken through one line-up; returns once it is told to go,
        on the user's yes alone. Before its first move (--line-up), or in the middle of it (`asked`: its
        request to be guided, where no press plans from where the chair stands: press_demo.guide_chair).

        A line-up that ends any other way ends the run before this raises: a cancel is its Ctrl+C, as every
        cancel is (the arm stops where it is); out of time it is told so, turns its wrist back to rest and
        ends, a cancel read all through that turn (_turned_back). Only a run that then ended "nothing
        pressed, the wrist back at rest" (EXIT_NOT_LINED_UP) leaves the line-up's own end as the error. One
        that ended any other way (not ready, its wrist's turn stopped part way: EXIT_LINE_UP_HOLDS, the
        e-stop) raises what it said, and one that had to be stopped is the arm holding (LINE_UP_LATE); where
        that is not recoverable the world state is told the arm is in error, as a run's own stop tells it.
        The flight view's result is written here, with where the arm was left.

        In the middle of a run under the orchestrator's 120 s the line-up has only what the goal's first
        LINE_UP_S leave (Asking.left_s). With less than GUIDE_MIN_S of them nothing is guided: the run is
        told to stop at once and the action ends not_lined_up, recoverable, saying why no press planned,
        and the next open_box lines up first (_lines_up). A goal whose line-ups wait for the person on the UI
        ends so too where its line-ups have had all but GUIDE_MIN_S of UI_LINE_UPS_MAX_S between them."""
        view = ask.view
        stopped = []  # a cancel's Ctrl+C was sent

        def stop_first():
            """A cancel: the run's own stop at once, BEFORE the line-up closes its source. Closing gives
            reach_probe a moment to keep its grid (line_up.PROBE_QUIT_S), and the arm's stop never waits on
            that."""
            self.get_logger().warning("cancelled while lining up: the run's own stop (Ctrl+C) sent")
            run_.interrupt()
            stopped.append(True)

        made = []  # the line-up's source, once made: it knows whether the run's wrist turned (its "view")
        # where the run has just found no press, and wherever a run of this goal (or of the goal this
        # line-up is carried from) found none before: those places do not work for this line-up (BoxSource)
        if asked is not None and asked.get("box"):
            ask.refused.append(list(asked["box"]))
        refused = [list(place) for place in ask.refused]

        # where the run asks because its own look found no container, that look's word on why: the line-up
        # says at once that the arm cannot see it, before its watch has said a word of its own, and what
        # judges the boundary is started only at the first sighting (BoxSource).
        # The word is not said after a yes of this goal (`looked` False): the watch HAD the container a
        # moment ago where the person now stands, and "The arm cannot see the container. Move the chair in
        # front of it" would tell a person who is in place to move. There the watch looks first, as at any
        # line-up's start (review of 2026-11-19)
        unseen = {}
        if asked is not None and asked.get("what") == UNSEEN:
            unseen = {"unseen": str(asked.get("why") or "no camera sees the container")}
            if ask.yeses:
                unseen["looked"] = False

        def source():
            made.append(self._box_source(env, instance_id, watch=run_, refused=refused, **unseen))
            return made[-1]

        try:
            left = ask.left_s()
            rounds = guide_rounds(asked)
            if rounds > GUIDES_MAX:
                # the watch said "Ready" and the person said yes GUIDES_MAX times, and each time the run's
                # own look found no container, or no press, where the watch had one: the two do not agree,
                # and another round would be the same round. The run is told to stop (below: its wrist
                # back to rest), and the next open_box does not line up first: it would ask the same watch
                why = guide_reason(asked, "no press plans from where the chair stands")
                if view is not None:
                    view.guide_end(False, "guided %d times already, and the run cannot go on (%s)" % (GUIDES_MAX, why))
                raise saying(
                    EngineError(
                        "not_lined_up",
                        "the run asked to be guided a %s time in one goal (%s): %d times its watch had the "
                        "container where the arm opens it and the person said yes, and each time the run's own "
                        "look could not go on from there. Nothing was pressed"
                        % ({4: "fourth"}.get(rounds, "%dth" % rounds), why, GUIDES_MAX),
                        recoverable=True,
                    ),
                    ui_text.DISAGREE,
                )
            if asked is not None and ask.timed and left < GUIDE_MIN_S:
                why = guide_reason(asked, "no press plans from where the chair stands")
                self._line_up_again(ask)  # the next open_box lines up first, with its whole time
                if view is not None:
                    view.guide_end(False, "no time left to guide the chair (%.0f s): open again" % max(0.0, left))
                raise EngineError(
                    "not_lined_up",
                    NO_TIME_TO_GUIDE % (why, max(0.0, left), LINE_UP_S, ORCHESTRATOR_TIMEOUT_S),
                    recoverable=True,
                )
            in_all = ask.in_all_s()
            if asked is not None and in_all is not None and in_all < GUIDE_MIN_S:
                # the goal's line-ups have had their time between them (UI_LINE_UPS_MAX_S): ended as one the
                # 120 s rule left no time is, and the next open_box lines up first with its whole time
                why = guide_reason(asked, "no press plans from where the chair stands")
                self._line_up_again(ask)
                if view is not None:
                    view.guide_end(False, "no time left to guide the chair (%.0f s): open again" % in_all)
                raise EngineError(
                    "not_lined_up", LINE_UPS_SPENT % (why, ask.waited_s, UI_LINE_UPS_MAX_S), recoverable=True
                )
            self._line_up(ctx, source, ask, on_cancel=stop_first, asked=asked)
            if self._cancelled_before_go(ctx):
                raise Cancelled()  # ended as any cancel of the line-up is, below: the run is never told to go
        except BaseException as e:
            cancelled, late, turned = isinstance(e, Cancelled), False, False
            try:
                if cancelled:
                    if not stopped:
                        stop_first()
                    run_.stop(CANCEL_ESCALATE_S, interrupt=False)  # the one Ctrl+C is sent: its end, or a kill
                else:
                    run_.send({"stop": True})
                    try:
                        # its wrist turned where it said its view, or said it was turning and has not said
                        # since that it does not look: a line-up that ends in its first seconds (a
                        # reach_probe that died as it started) is stopped while that turn is still in flight
                        said = list(run_.lines)
                        turned = bool(made and getattr(made[-1], "viewed", False)) or (
                            any(LINE_UP_TURNS in ln for ln in said) and not any(LINE_UP_NO_LOOK in ln for ln in said)
                        )
                        # (in the middle of a run the wrist its own look turned is turned back too)
                        turned = turned or (asked is not None and bool(self._param("wrist_first")))
                        cancelled, late = self._turned_back(ctx, run_, turned, ask)
                    except BaseException:
                        # the engine failed while the wrist turned back (the panel, the progress): the run's
                        # own stop before anything else, or it would go on turning with nothing following it
                        run_.stop(CANCEL_ESCALATE_S)
                        raise
                code = run_.finish()
                self._ui_killed = code == -signal.SIGKILL  # for its notice (execute)
                if late and any(LINE_UP_ENDED in line for line in run_.lines):
                    # stopped late, but it had said its line-up was over and the wrist back at rest: only its
                    # own end was slow (its threads, its log), and that is no arm left part-turned
                    late, code = False, EXIT_NOT_LINED_UP
            finally:
                self._run = None  # only now: until it has ended, a shutdown must still be able to stop it
            if view is not None:
                # where the arm was left, for the result: every end of a line-up says it
                if cancelled:
                    view.arm = "stopped where it was (a wrist that looked stands turned)"
                elif late or code == EXIT_LINE_UP_HOLDS:
                    view.arm = "holding where it stopped"
                elif code == EXIT_NOT_LINED_UP:
                    view.arm = "at rest, the wrist turned back" if turned else "at rest"
                view.finish(code, cancelled=cancelled, timed_out=False, held=False)
            if cancelled and not isinstance(e, Cancelled):
                raise Cancelled() from e  # cancelled while its wrist turned back
            if cancelled or (code == EXIT_NOT_LINED_UP and not late):
                raise  # nothing was pressed and the wrist is back at rest: how the line-up itself ended
            if late:
                error = EngineError("arm_holds", LINE_UP_LATE % LINE_UP_END_S, recoverable=False)
            else:
                error = error_for(action_id, code, run_.lines)  # it ended its own way: what it said
            if not error.recoverable and self.orchestrated:  # standalone: no world state to tell
                world = WorldWriter(self.get_logger())
                self._report_arm_error(error, ctx, world)
                world.wait(WORLD_WAIT_S)
            raise error from e
        # _line_up returns on the user's yes alone (line_up.GO): every other end of a line-up raised above.
        # The go is this function's last act: nothing after it can raise with the run flying and unfollowed
        self._logged("line-up: the user's yes: the run goes on", view)
        run_.went_wall = time.time()  # (before the go: every row the run writes from it is of after it)
        run_.send({"go": True})

    def _cancelled_before_go(self, ctx):
        """Whether a cancel came between the line-up's Open and the run's go. The line-up's source is closed
        in between (reach_probe ended at once on an Open, its terminate keeping its grid: a moment, and up to
        line_up.STOP_WAIT_S for one that does not end), the panel already says the container is being opened
        and has its Stop, and
        nothing reads the press or the orchestrator's cancel in that time: read here, once, so a cancel that
        came then is acted on before the arm is told to go and not a moment after."""
        event = ctx.poll_ui_event()
        if event is not None and event.get("type") == "button" and event.get("button_id") == PANEL_CANCEL:
            self._cancel_from_ui()
            return True
        if self._said_no():  # the person's n, where there is no panel
            return True
        return bool(ctx.cancelled())

    def _turned_back(self, ctx, run_, turned=True, ask=None):
        """A run told its line-up is over ({"stop": true}), followed until it has ended. Where its wrist
        turned (`turned`: it said its view) it turns it
        back to rest, beside the user: a motion as any other, so a cancel is read all through it (every
        line_up.POLL_S) and the panel says what the arm does and keeps its Stop, which is the orchestrator's
        cancel as the run's own panel's is. A cancel is the run's Ctrl+C (the arm stops where it is). A run
        still going LINE_UP_END_S after it was told is stopped that way too, and killed if it has not ended
        CANCEL_ESCALATE_S after that. Returns (cancelled, late): a cancel came; it had to be stopped, so its
        wrist may stand part-turned. `ask`: the goal's Asking, whose flight view says the turn too; the
        person's n is the cancel here as the panel's is."""
        says = PANEL_TURNING_BACK if turned else PANEL_LINE_UP_OVER  # never "turning back" of a wrist that did not turn
        pct = 0.0 if ask is None else ask.pct  # (as far as the run had come: progress never goes back, U2)
        panel = Panel(ctx, self._ui_live)
        panel.say(line_up.PHASE, pct, says)
        told = time.monotonic()
        cancelled, late, sent = False, False, None
        if run_.alive():  # one that ended of itself already has nothing to turn back
            ctx.progress(line_up.PHASE, pct, says, pausable=False)
            if turned and ask is not None and ask.view is not None:
                ask.view.guide_say(says)
        while run_.proc.poll() is None:
            if panel.tick():
                self._cancel_from_ui()
            self._said_no(panel)
            now = time.monotonic()
            if sent is None and (ctx.cancelled() or panel.pressed):
                self.get_logger().warning("cancelled while the wrist turned back: the run's own stop (Ctrl+C) sent")
                cancelled, panel.stopping = True, PANEL_CANCELLED
                run_.interrupt()
                sent = now
            elif sent is None and now - told > LINE_UP_END_S:
                self.get_logger().error(f"the run did not end its line-up in {LINE_UP_END_S:.0f} s: its stop")
                late, panel.stopping = True, PANEL_TIMED_OUT
                run_.interrupt()
                sent = now
            elif sent is not None and now - sent > CANCEL_ESCALATE_S:
                self.get_logger().error("the run did not stop: killed (a motion may still be in flight)")
                run_.proc.kill()
            time.sleep(line_up.POLL_S)
        return cancelled, late

    def _box_source(self, env, instance_id, watch, refused=(), unseen="", looked=True):
        """A real run's line-up source (line_up.BoxSource): a watch follows the container and reach_probe judges
        where it stands, for as long as the panel is up. `watch`: the run itself, started with --line-up
        (_lined_up_run: its wrist looks with wrist_first, else its scene camera, and it makes its plans while the
        person holds still); until 2026-12-04 a line-up without the wrist look watched with box_watch, a child of
        its own, and the run was started only at the yes. reach_probe never can move the arm. `refused`: places
        where the run itself has just found no press (a line-up in the middle of it), which do not work for this
        line-up. `unseen`: the run's own word on why its look found no container, where that is why it asked, and
        `looked`, whether the person is told that from the first panel (BoxSource). `instance_id`: the selection,
        which the run's own command line carries."""
        container = config_path(self._param("container"), "containers")
        layers = self._param("body_layers")
        layers = PARAMS["body_layers"] if layers is None else str(layers)
        rest_args = self._rest_args()
        far = self._far_m()

        def probe(urdf, root):
            argv = [executable("reach_probe"), "--serve", "--urdf", urdf, "--container", container]
            # the run's own chair model and rest pose: its proofs start where the run does
            argv += ["--root", root or "arm_mount", "--body-layers", layers, *rest_args]
            # the deployment's bound, for the probe too: its proofs are not spent on cells the line-up will
            # not trust (reach_probe --far-m; none said, it asks as far as the proof plans)
            return argv + (["--far-m", str(far)] if far is not None else [])

        return line_up.BoxSource(
            watch,
            probe,
            env,
            far_m=far,
            log=lambda text: LOGGER.log(logging.INFO, f"line-up: {text}"),
            refused=refused,
            # (said only of a run that saw none: every other as it was)
            **({"unseen": unseen, "looked": looked} if unseen else {}),
        )

    def _line_up(self, ctx, make_source, ask, on_cancel=None, asked=None):
        """One line-up (line_up.LineUp): the user is told which way to move and asked, and this returns only
        on their yes (line_up.GO), with the seconds it took. `ask` (Asking, decided by execute(): neither the
        param nor the UI is asked after again here): where it is said and asked, and how long it may take.
        With the UI, on its panel, and the yes is Open. Without it, on this node's console through the flight
        view, one line each time what it says changes, and the yes is a y on ~/answer; an n there is Stop's
        press, with or without the UI. `asked`: the run's own request, where this is a line-up in the middle
        of it (None: before its first move).

        Cancel on it is the orchestrator's cancel (Cancelled); out of time, EngineError("not_lined_up"),
        recoverable, with the newest instruction the user was given and the watch's newest word on why it
        saw no container where that is why (why_none): nothing was pressed. A UI that goes while lining up
        shows no panel and takes no press, so it ends that way too. A source that cannot start, or cannot go
        on (its reach_probe not there to start, or ended: BoxSource.gone), is
        EngineError("line_up_unavailable"), at once and with why: no run goes on without its yes.
        `make_source()`: what sees the box and judges its place (BoxSource; the mock's MockApproach), made
        only where it is used, and closed before this returns: no run starts while it lives. `on_cancel()`:
        called as the line-up ends cancelled, before the source is closed (closing can take
        line_up.PROBE_QUIT_S): what a cancel must not keep waiting."""
        t0 = time.monotonic()
        budget_s = ask.left_s(t0)
        view = ask.view

        states = []  # what the line-up has said it is in, newest last (for its end's words)

        def said(say):
            if not states or states[-1] != say.state:
                states.append(say.state)
            # (at as far as the run had come, in the middle of it: progress never goes back, REVIEW_RULES U2)
            ctx.progress(line_up.PHASE, ask.pct, say.message, pausable=False)
            # on the console once: the flight view's line where the goal has one (its yes is the step's own
            # end: guide_end), and then this node's line is the goal's file's alone (_logged)
            self._logged(f"line-up: {say.message}", view)
            if view is not None and say.state != guide.GO:
                asks = say.state == guide.READY
                view.guide_say(
                    say.message,
                    ask=(UI_ASK if ask.ui else CONSOLE_ASK) if asks else None,
                    how=None if ask.ui else CONSOLE_HOW,
                )

        def unasked():
            # typed ahead, or as the box rolled out of place: never a yes (guide.Guide.press), and said, so
            # that the person does not wait on an answer that was not taken
            self._logged(
                "a y came with nothing asked (or asked of a box no longer seen): not a yes", view, logging.WARNING
            )
            if view is not None:
                view.guide_say("that y was not to a question: answer once it asks")

        def ended(text):
            """The flight view's word on a line-up that ends without its yes: the run's end."""
            if view is not None:
                view.guide_end(False, text)

        if view is not None:
            view.guide_start(GUIDE_DOING if asked is not None else LINE_UP_DOING)
        try:
            source = make_source()
        except OSError as e:
            ended("could not start (%s)" % e)
            raise EngineError(
                "line_up_unavailable", f"the line-up could not start ({e}): nothing moved", recoverable=False
            ) from e
        if ask.ui and not ask.timed:
            # minutes of waiting are not waited out on a screen that no longer shows them (UI_GONE_S). Under
            # the 120 s rule the line-up's own 35 s are the bound, as they always were
            source = PanelWatch(source, lambda: self._shown(ctx))
        went = False
        try:
            lining = line_up.LineUp(
                ctx,
                self._ui_live,
                source,
                budget_s,
                on_say=said,
                answers=self._answers,
                say_min_s=SAY_MIN_S,
                again=None if ask.ui else CONSOLE_AGAIN,
                on_unasked=unasked,
                again_unseen=None if ask.ui else CONSOLE_AGAIN_UNSEEN,
                say_speed=DRIVER_SPEED_FOLLOWED,  # the arm's speed turned down on its driver: said under the words
            )
            outcome = lining.run()
            went = outcome == line_up.GO
            if outcome == line_up.CANCELLED and on_cancel is not None:
                on_cancel()
        except OSError as e:
            # with the wrist look the probe is started inside the loop, once the run has said which robot this is
            ended("could not go on (%s)" % e)
            raise EngineError(
                "line_up_unavailable", f"the line-up could not go on ({e}): nothing was pressed", recoverable=False
            ) from e
        finally:
            close = getattr(source, "close", None)
            if close is not None and went:
                close(quit_s=0.0)  # the go waits on this: the probe is ended at once (it keeps its grid so too)
            elif close is not None:
                close()
        if outcome == line_up.CANCELLED:
            ended("cancelled: n" if lining.said_no else "cancelled")
            if lining.said_no:
                self._cancel_from_ui("n answered")
            elif lining.cancel_pressed:
                self._cancel_from_ui()
            raise Cancelled()
        if outcome == line_up.GONE:
            why = getattr(source, "why_gone", "")  # the probe, where it was the probe that ended
            ended("what watched the box, or judged its place, ended")
            raise EngineError(
                "line_up_unavailable",
                f"the line-up could not go on: {why}: nothing was pressed"
                if why
                else "what watched the container ended while lining up: nothing ran",
                recoverable=False,
            )
        uncured = ""
        if outcome == line_up.UNABLE and not getattr(source, "lost", False):
            uncured = getattr(source, "uncured", "")
        elif outcome == line_up.TIMED_OUT:
            uncured = getattr(lining.guide, "uncured", "")
        if uncured in guide.NO_CURE:
            # a state that ends a line-up (guide.ENDS) stood for guide.NO_CURE_S (BoxSource), or was what
            # the panel said as the line-up's time ran out (Guide.uncured: a line-up the 120 s rule gave
            # less): what watches delivering nothing (a camera, its pose, the segmenter, or the watch itself
            # fallen silent), or something in view that nothing ties to the selection. Said on the panel as
            # what it is, and ended as the find that meets it ends (not_found, recoverable; the wrist
            # turned back by the caller), with the panel's own sentence for it. Nothing is carried to the
            # next open_box: a line-up first would meet the same. (Two tops in a frame end no line-up)
            why = getattr(source, "why_none", "")
            if outcome == line_up.UNABLE:
                when = "for %.0f s of the line-up" % guide.NO_CURE_S
            else:
                when = "as the line-up's %.0f s ran out" % budget_s
            ended("%s (%s)" % (NO_CURE_WHY[uncured], when))
            raise saying(
                EngineError(
                    "not_found",
                    "%s, %s: nothing was pressed%s" % (NO_CURE_WHY[uncured], when, f" -- {why}" if why else ""),
                    recoverable=True,
                ),
                uncured,  # the notice's own words for it (ui_text.SAYS)
            )
        if outcome == line_up.TIMED_OUT:
            why = getattr(source, "why_none", "")
            told = lining.guide.instruction  # the newest "Move ...", where one was given
            # the 120 s rule cut short the guidance of a run whose own look had found no container: the next
            # open_box lines up first whether or not the watch saw the container in those few seconds, as it
            # does where there was no time to guide at all (_run_lines_up). Its look took most of the
            # line-up's time, and another whole look would leave the next goal as little (review of
            # 2026-11-19: one of the two ends carried and the other did not). Once: a carried line-up that
            # sees nothing does not carry again. A wait that was the person's own (minutes, on the UI or by
            # hand) carries nothing for a container never seen: nothing was cut short
            unseen_cut = asked is not None and asked.get("what") == UNSEEN and ask.timed
            if ((asked is not None or getattr(ask, "carried", False)) and lining.guide.saw_box) or unseen_cut:
                # "press open again" goes on from the line-up, with its whole time (_lines_up)
                self._line_up_again(ask)
            if lining.guide.saw_box:
                ended("not in place within %.0f s%s" % (budget_s, f" (last told: {told})" if told else ""))
                message = NOT_LINED_UP % budget_s + (f" -- last told: {told}" if told else "")
            else:
                # the same end, and what was missing said: no camera had the container at any time
                ended("the container never came into view within %.0f s" % budget_s)
                message = NOT_SEEN % budget_s
            if asked is not None and asked.get("what") in GUIDED_BECAUSE:
                message += GUIDED_BECAUSE[asked["what"]]
            elif asked is not None:
                message += " -- no press planned from where the chair stood: " + no_press_reason(
                    str(asked.get("why") or "no reason given")
                )
            error = EngineError("not_lined_up", message + (f" -- {why}" if why else ""), recoverable=True)
            # the person was in place and asked, and did not answer: not "not in place" (the final notice)
            asked_last = [st for st in states if st != guide.TIMED_OUT][-1:] == [guide.READY]
            if not lining.guide.saw_box:
                raise saying(error, ui_text.NOT_SEEN)  # ... nor one no camera ever saw
            raise saying(error, ui_text.NO_ANSWER) if asked_last else error
        if outcome == line_up.UNABLE and getattr(source, "lost", False):
            # the UI went, not the arm: ended as a line-up out of time is, the wrist turned back (the caller)
            if (asked is not None or getattr(ask, "carried", False)) and lining.guide.saw_box:
                self._line_up_again(ask)  # as a line-up out of time: the next open_box goes on from the line-up
            ended("the UI stopped showing it")
            raise saying(EngineError("not_lined_up", UI_WENT % UI_GONE_S, recoverable=True), ui_text.UI_GONE)
        if outcome == line_up.UNABLE:
            # what no waiting and no driving the chair cures (the arm not at its rest pose, and the run's move
            # there refused with nothing moved). Said on the panel, and ended at once: the user is not
            # left "Looking for the container" for the whole line-up, to be told to press open again
            ended(str(source.unable))
            raise EngineError("not_home", f"{source.unable}: nothing moved", recoverable=True)
        if outcome != line_up.GO:  # nothing but the user's yes lets a run start
            ended(f"ended {outcome!r}")
            raise EngineError("line_up_unavailable", f"the line-up ended {outcome!r}: nothing ran", recoverable=False)
        ask.yeses += 1
        took = time.monotonic() - t0
        ask.waited_s += took  # what the goal's later line-ups then have left between them (UI_LINE_UPS_MAX_S)
        if view is not None:
            view.guide_end(True, "yes" if lining.said_yes else "Open pressed", again=asked is not None, find=ask.find)
        return took

    def availability(self, instance_id, world_state):
        """open_box for a container the world state does not already hold opened (its object
        record's `opened`, which a run writes as it lets the lid go on the table), while the
        gripper holds nothing: a run that stopped with the lid in the fingers says so in
        `gripper.holding`, and a run started from there would start holding it."""
        opened = ((world_state.get("objects") or {}).get(instance_id) or {}).get("opened") is True
        holding = (world_state.get("gripper") or {}).get("holding")
        if holding:
            why = f"the gripper holds {holding}: empty it, attended, before the next run"
        elif opened:
            why = "the container is already opened"
        else:
            # REVIEW_RULES O1: offered only where it will run: not with a param its goal refuses (_execute, the
            # mock's too), and not where allow_execute is off; the mock moves nothing, so it needs no allow_execute
            why = (
                self._config_refused()
                or ("" if self.mock else self._rest_refused())
                or ("" if self.mock or self._allowed() else NOT_ALLOWED)
            )
        return [ActionAvailability(action_id=a.action_id, available=not why, reason=why) for a in self.actions]

    def execute(self, action_id, params, ctx):
        """open_box (_execute), and how it ended on the UI: a final notice through the team's shared panels
        (capability_ui.RunUI, #60) in ui_text's plain words: Done, failed (saying where the arm and the lid
        are), or after the person's own Stop (or n) Stopped. Each waits for its Done, bounded (_notice). An
        orchestrator cancel shows nothing more: the orchestrator has taken the UI back. Standalone (no UI)
        nothing is sent. Nothing here changes how the action ends: the result is the run's."""
        t0 = time.monotonic()
        self._kept = None  # this goal's context where its orchestrator's clock is kept alive (_execute)
        self._ui_stopped = self._ui_held = self._ui_killed = False
        try:
            try:
                result = self._execute(action_id, params, ctx)
            except Cancelled:
                took = time.monotonic() - t0
                if self._kept is not None and not self._ui_stopped and not self._shutting_down:
                    if CLOCK_FROM_GOAL_S[0] <= took <= CLOCK_FROM_GOAL_S[1]:
                        self._clock_from_goal = True
                        self.get_logger().error(
                            "this goal was cancelled %.0f s after it came, its progress sent all the while: the "
                            "orchestrator does not restart its 120 s at each progress item. ui_line_up_s is taken "
                            "as 0 from now until this node is started again (set it 0 in the deployment)" % took
                        )
                elif self._ui_stopped:
                    # the person's own cancel is said: the screen is still this goal's. The orchestrator's is
                    # not: the screen is its own again from that moment, and the bridge refuses this goal's panel
                    words = ui_text.stopped(self._ui_held, self._ui_killed)
                    self._notice(ctx, t0, words, f"{PANEL_TITLE}: stopped", "warning", stopped=True)
                raise
            except EngineError as error:
                if not ctx.cancelled():
                    if error.error_code == "not_allowed":
                        self._notice(ctx, t0, ui_text.NOT_ALLOWED, f"{PANEL_TITLE}: not started", "warning")
                    else:
                        says = getattr(error, "says", None)  # its own words, where its code's are not true of it
                        words = ui_text.failure(error.error_code, str(error), self._ui_killed, says=says)
                        self._notice(ctx, t0, words, f"{PANEL_TITLE}: failed", "error")
                raise
            except Exception as error:
                if not ctx.cancelled():
                    self._notice(ctx, t0, ui_text.unexpected(error), f"{PANEL_TITLE}: failed", "error")
                raise
            done = ui_text.done(result)
            self._notice(ctx, t0, f"Mock: {done} No arm motion." if result.get("mock") else done)
            return result
        finally:
            lines = getattr(self, "lines", None)
            if lines is not None:
                lines.to_console()  # the goal's file closed: this node's lines are the console's again

    def _notice(self, ctx, t0, message, title=None, style=None, stopped=False):
        """A final notice with Done (capability_ui.RunUI.notice), where this execution has the UI, waited on for
        at most NOTICE_S. Under the orchestrator's 120 s rule never past its 120 s (less NOTICE_MARGIN_S) from
        `t0`, the goal's start. Where this goal's clock is kept alive (self._kept: an orchestrator that restarts
        its 120 s at every progress item) the notice is shown on that context, whose reads of the cancel and
        the panel go on keeping it alive, and NOTICE_S is the whole bound: there the goal's start may be
        minutes back (a line-up that waited for its person), and the old bound would show the end to nobody,
        the screen going from "Going home" straight to the orchestrator's own (the rig, 2026-11-19).
        `stopped`: after the person's own Stop, which the notice stays up through, until Done. Nothing is
        shown while the node is being stopped. Never raises."""
        try:
            if self._shutting_down or not self._ui_live():
                return  # the node is being stopped, or there is no UI: nobody to say it to
            kept = self._kept
            if kept is not None:
                wait_s = NOTICE_S
            else:
                wait_s = max(0.0, min(NOTICE_S, ORCHESTRATOR_TIMEOUT_S - NOTICE_MARGIN_S - (time.monotonic() - t0)))
            ui = RunUI(kept or ctx, PANEL_TITLE, cancel=lambda: cancel_own_run(self), logger=self.get_logger())
            ui.user_stopped = stopped  # the notice stays up through the cancel it made, until Done
            ui.notice(message, title=title, timeout_s=wait_s, style=style)
        except Exception as e:  # noqa: BLE001 -- the action's outcome is decided: a notice must not change it
            self.get_logger().warning(f"UI: the final notice was not shown: {type(e).__name__}: {e}")

    def _lines_to_file(self, runs):
        """This goal's full lines go to runs/console-<stamp>.log from here until it ends (NodeLogHandler); the
        file's place as the flight view says it, or None where they stay on the console (full_console on, a
        test's engine with no node log, a file that cannot be opened). The folder keeps the newest CONSOLES_KEPT
        of them, this one made room for now (REVIEW_RULES R6), as the run makes room for its record."""
        lines = getattr(self, "lines", None)
        if lines is None or self._param("full_console"):
            return None
        prune_consoles(runs, CONSOLES_KEPT - 1)
        name = time.strftime("console-%Y%m%d-%H%M%S.log", time.gmtime())
        return "runs/%s" % name if lines.to_file(Path(runs) / name) else None

    def _execute(self, action_id, params, ctx):
        # (a CANCEL that came before this goal is the base class's: such a goal never gets here, CANCEL_AHEAD_S)
        check_params(params)
        ui = self._ui_live()  # asked once for this goal: what the log says is what is decided on
        orchestrated = self._timed(ui)  # ... and whether it is the orchestrator's (its token came with it)
        # ... and, where it is, whether the orchestrator's 120 s bound it whole (`timed`) or its clock is
        # kept alive and its line-ups wait for the person (wait_s > 0: _ui_wait_s)
        # ... and only for a goal that has the UI as it comes: one whose bridge is not there asks on the
        # console of a node nobody sits at, and keeps the 35 s it always had (review of 2026-11-19)
        wait_s = self._ui_wait_s() if (orchestrated and ui) else 0.0
        timed = orchestrated and wait_s <= 0.0
        if orchestrated and not timed:
            ctx = self._kept = KeptAlive(ctx)
            self._hear_bridge()  # whether the screen still shows what is asked on it (_shown)
        # the settings that decide how this goal flies, as they are now: a `ros2 param set` lives only in the
        # running node and a restart puts the deployment's values back, so every goal's are in the log
        self.get_logger().info(
            "open_box goal: line_up=%s check_open=%s ui=%s orchestrated=%s line_up_waits=%s line_up_far_m=%s "
            "air_control=%s wrist_first=%s wrist_alone=%s"
            % (
                str(bool(self._param("line_up"))).lower(),
                str(bool(self._param("check_open"))).lower(),
                "live" if ui else "none",
                str(orchestrated).lower(),
                # how long a line-up of this goal may take: what the orchestrator's 120 s leave, or the wait
                ("%.0fs-of-the-goal" % LINE_UP_S)
                if timed
                else "%.0fs" % (wait_s if orchestrated else CONSOLE_LINE_UP_S),
                float(self._param("line_up_far_m") or 0.0),
                self._param("air_control") or PARAMS["air_control"],
                str(bool(self._param("wrist_first"))).lower(),
                str(bool(self._param("wrist_alone"))).lower(),
            )
        )
        self._air_control()  # a value it cannot be: refused here, before anything runs
        self._camera_check()  # ... and this one
        outcome = None  # the mock's: what this attempt rehearses (mock_fail_repeat), None where it succeeds
        if self.mock:
            # the mock moves nothing: always allowed (availability). mock_fail_repeat's "raise" entries are no
            # run's outcome (error_for() never produces them): raised here, where the real gates above and
            # below raise theirs, before anything is started
            outcome = self._mock_outcome(action_id)
            if outcome is not None and outcome.kind == "raise":
                if outcome.code == "_bug":
                    raise ValueError(outcome.message)
                raise EngineError(outcome.code, outcome.message, recoverable=outcome.recoverable)
        elif not self._allowed():
            raise EngineError("not_allowed", NOT_ALLOWED + ": nothing ran", recoverable=False)
        if not self.mock:
            # a rest pose file that cannot be read: refused here too (not_ready), nothing started; and said, so
            # that the pose this goal's processes are handed stands in the node's own log beside theirs
            self._rest_args()
            self.get_logger().info("this goal's %s" % rest.said(self._rest_param()))
        # whether this goal lines up before its first move, decided once and before anything is started; where
        # it is asked (the UI's panel, or with no UI this node's console and ~/answer) and how long a line-up
        # may take (the orchestrator's goal: what its 120 s leave; one sent by hand: CONSOLE_LINE_UP_S)
        # the selection as the goal came: read once, used for the line-up (and whether one is carried to this
        # goal), every write and the run's argv
        instance_id = self.instance_id
        lines_up, carried, refused = self._lines_up(instance_id)
        t0 = time.monotonic()
        ask = Asking(
            ui,
            timed,
            t0,
            carried=carried,
            refused=refused,
            wait_s=wait_s if orchestrated else None,
            instance_id=instance_id,
        )
        self._hear_answers()  # the person's y or n, from here to the action's end
        ctx.checkpoint()  # cancelled before it started: nothing runs (mock or real)
        # The mock (#76) goes the real run's way from here: the same line-up, panel, world-state writes,
        # _follow, Tracker and error_for, its run a MockRun and its log a MockRunLog (_mock_run) where the real
        # one starts press_demo. Only what it has none of is left out: a rest pose, a run's env and console
        # file, a wrist that looks while lining up (its line-up is line_up.MockApproach's), and a flight view of
        # its run (ask.find: no find follows its yes)
        env = runs = log = None
        phase_s = max(0.0, float(self._param("mock_phase_s")))  # (the mock's pace)
        if not self.mock:
            env = self._env()  # this goal's params, read once (REVIEW_RULES: none is a start-up copy)
            runs = state_dir(env) / "runs"
            log = RunLog(runs, RunLog.existing(runs))
        ask.find = not self.mock
        track = Tracker(action_id, instance_id)
        # the flight view (flight_view): the run's lines read as they are logged, one short line a step
        # on this node's stdout. It only reads, and nothing it meets stops the run or its reader. A line-up's
        # lines are the engine's own on it (Asking.view)
        view = ask.view = FlightView()
        view.log = None if self.mock else self._lines_to_file(runs)  # (the mock has no console of its run)
        lined_up_s, run_, went_at = 0.0, None, None
        if lines_up:
            view.start(action_id, instance_id, find=False)  # the find comes after the line-up's yes
        if lines_up and not self.mock:
            # the run's own process is the line-up's eyes (owner 2026-11-16, for the wrist look: "keep the wrist
            # look"; every line-up since 2026-12-04), started now and held at its line-up until the yes, so that one
            # process alone ever commands the arm: its wrist looks with wrist_first, and with the scene camera alone
            # it makes the plans its yes flies while the person holds still (press_demo.PlannedLineUp). Its budget
            # runs from here, the line-up inside it (for a goal sent by hand, from its go: went_at), and what it
            # wrote before the yes is the line-up's (Tracker.from_go)
            run_ = self._lined_up_run(ctx, env, action_id, instance_id, ask)
            went_at = time.monotonic()
            track.from_go(run_.went_wall)
        elif lines_up:
            # the mock's: nothing moves, and nothing runs but on the line-up's yes. Its box comes into reach over a
            # few of its phases (line_up.MockApproach)
            def source():
                return line_up.MockApproach(MOCK_APPROACH_PHASES * phase_s, far_m=self._far_m())

            try:
                lined_up_s = self._line_up(ctx, source, ask)
                if self._cancelled_before_go(ctx):
                    raise Cancelled()  # nothing ran
            except BaseException as e:
                view.arm = "the mock moves nothing"
                view.finish(None, cancelled=isinstance(e, Cancelled), timed_out=False, held=False)
                raise
        first = MOCK_PHASES[action_id][0][0]  # the first phase's name
        try:
            ctx.progress(first, 0.0, "starting", pausable=False)
            panel = Panel(ctx, self._ui_live)  # on the UI from now until the action ends
            panel.say(first, 0.0, "starting")
            panel.tick()
            world = WorldWriter(self.get_logger())
        except BaseException:
            if run_ is not None:
                # a run that lined up has its go and flies already, and the loop that follows it (its cancel,
                # its budget, its stop where following it raises) has not begun: its own stop here, or
                # nothing would stop it once this goal has ended
                try:
                    run_.stop(CANCEL_ESCALATE_S)
                finally:
                    self._run = None
                view.finish(run_.finish(), cancelled=False, timed_out=False, held=False)
                self.get_logger().error("the run was stopped (Ctrl+C): the engine failed before it could follow it")
            raise
        if run_ is None:
            if self.mock:
                # MOCK_RUN_SCRIPT's rows, or the failing part of them that this attempt rehearses (_mock_run)
                run_, log = self._mock_run(outcome, phase_s=phase_s)
            else:
                if not lines_up:
                    view.start(action_id, track.instance_id)
                # --guide: where it finds no press from where the chair stands it asks to be guided and waits on
                # its stdin, as a run that lines up first does (_follow)
                # (told the time it has, as it is counted below: what a line-up before it left of the budget)
                speed = self._param("speed_scale")
                run_env = budget_env(env, run_budget_s(timed, lined_up_s, speed), timed, speed_scale=speed)
                run_ = Run(
                    self._argv(action_id, track.instance_id) + ["--guide"], run_env, view.relay(LOGGER.log), talk=True
                )
        self._run = run_
        # The run's own time. Under the orchestrator's 120 s: RUN_BUDGET_S from the goal's start, the line-up
        # inside it. A goal sent by hand has no such bound, and the time its person took is none of the run's:
        # RUN_BUDGET_S from the line-up's go, so that a slow line-up never cuts the run it lets go
        budget_s = run_budget_s(timed, lined_up_s, self._param("speed_scale"))
        since = run_.started if (timed or went_at is None) else went_at
        # ... and, for a goal the orchestrator does not bind whole, longer as the arm driver's own speed scale slows
        # it (the run's 'driver_speed' rows: _follow), so that a slowed arm is not cut on its way home
        speed = self._param("speed_scale")
        budget_at = None if timed else (lambda scale: run_budget_s(False, 0.0, speed, scale))
        code = None
        try:
            code = self._follow(
                run_,
                log,
                track,
                ctx,
                world,
                panel,
                budget_s,
                since=since,
                guide=(ask, env, action_id),
                budget_at=budget_at,
                view=None if self.mock else view,
            )
        finally:
            self._run = None
            if run_.proc.poll() is None:
                # _follow raised with the run still going: nothing else would stop it, and it
                # would go on moving the arm after its goal ended. Its own stop first (Ctrl+C:
                # the motion in flight cancelled), a kill if it has not ended in time.
                self.get_logger().error(
                    f"the run outlived its goal: its own stop (Ctrl+C), a kill after {CANCEL_ESCALATE_S:.0f} s"
                )
                run_.stop(CANCEL_ESCALATE_S)
            self._progress(log, track, ctx, panel)  # the last rows, written as it ended
            if not (ctx.cancelled() or panel.pressed):
                self._sync_world(track, ctx, world)  # the last rows' word: a release, a put-back
            if not self.mock:  # the mock has no flight view to close either (it never opened one)
                view.finish(
                    code, cancelled=ctx.cancelled() or panel.pressed, timed_out=run_.timed_out, held=bool(track.held)
                )
            self._ui_held = bool(track.held)  # for its notice (execute)
            self._ui_killed = run_.proc.returncode == -signal.SIGKILL
            if code is None:
                # following it raised (a line-up in the run's middle that ended it; a failure of the engine's):
                # what was queued for the world state is written, and its writer's thread ends with the goal
                world.wait(WORLD_WAIT_S)
        if ctx.cancelled() or panel.pressed:
            world.wait(WORLD_WAIT_S)  # those queued before the cancel
            raise Cancelled()
        result = {
            "executed": True,
            "lid_off": track.lid_off(code),
            "lid_xyz": track.lid_spot if track.lid_off(code) else None,
            "presses": track.presses,
            "grips": track.grips,
            "duration_s": round(time.monotonic() - t0, 1),
            "video": run_.video,
            "run_log": str(log.path) if log.path else None,
        }
        if self.mock:
            result["mock"] = True
        error = None
        if run_.timed_out:
            budget_s = getattr(run_, "budget_s", None) or budget_s  # (as _follow last counted it)
            error = EngineError(
                "timeout",
                f"the run took longer than {budget_s:.0f} s and was stopped its own way (Ctrl+C)",
                recoverable=timeout_recoverable(track, run_.lines),
            )
        elif code != 0:
            error = error_for(action_id, code, run_.lines)
            if error.error_code == "not_found" and track.no_box in guide.NO_CURE:
                # the find ended on what no moving of the chair cures, and its row says which: the final
                # notice says that, not "The container wasn't found" (ui_text.SAYS)
                saying(error, track.no_box)
        if error is not None:
            if track.held:
                # the next run would start holding it (availability): nothing to retry until it is emptied
                error = EngineError(error.error_code, f"{error} -- the lid is still in the fingers", recoverable=False)
            if not error.recoverable and self.orchestrated:  # standalone: no world state to tell
                self._report_arm_error(error, ctx, world)
            world.wait(WORLD_WAIT_S)
            raise error
        world.wait(WORLD_WAIT_S)  # every write answered before the result goes out
        if result["lid_off"] and track.instance_id:
            # `opened` is the object record's own field (the orchestrator refuses any other); where
            # the lid went is the result's lid_xyz. A refused write leaves open_box offered on an
            # open container: said, in the log and in the result (REVIEW_RULES O6)
            result["world_state"] = "opened" if track.opened else "not updated"
            if result["world_state"] != "opened":
                self.get_logger().error(
                    f"the lid is off, but the world state was not updated: {track.instance_id} is not marked opened"
                )
        return result

    def _follow(
        self,
        run_,
        log,
        track,
        ctx,
        world,
        panel,
        budget_s=RUN_BUDGET_S,
        since=None,
        guide=None,
        budget_at=None,
        view=None,
    ):
        """Progress from the run's rows until it ends, on `panel` too; a cancel (the orchestrator's, the
        panel's Stop, which is made the orchestrator's, or the person's n on ~/answer) is its Ctrl+C. Its
        exit code. The world-state writes the rows call for are `world`'s, never this loop's to wait on.
        `budget_s`: the run's own time, counted from `since` (None: from its start): what a line-up before
        it left of RUN_BUDGET_S.

        `guide` ((Asking, the run's env, its action)): where the run asks to be guided (no press plans from
        where the chair stands: press_demo.guide_chair, run 2 of 2026-11-17), it is taken through a line-up
        in the middle of itself (_run_lines_up) and followed on from its go. A line-up that ends any other
        way has ended the run, safely, before it raises out of here. Under the orchestrator's 120 s the
        run's budget is not moved by it (the line-up is given only where a long run still fits after it:
        Asking.left_s); for a goal sent by hand the budget starts again at the go, RUN_BUDGET_S whole: the
        time a person takes to move a chair is none of the run's, and no budget may cut a motion short.

        `budget_at(scale)`: the budget for the arm driver's speed scale `scale` (run_budget_s; None: a timed goal,
        whose budget never moves): where the run's rows say the driver plays it slower than the budget counts
        (Tracker.driver_scale, the smallest the run heard), the budget grows to it, said in this node's log, and
        stands there (run_.budget_s, for the timeout's words). `view`: the goal's flight view, whose reading of
        the run's lines tells the panel the container is open as the lid is let go on the table (_said_open)."""
        sent = escalated = None
        since = run_.started if since is None else since
        counted = None  # the driver's speed scale budget_s counts (None: none, as handed)
        run_.budget_s = budget_s
        while run_.proc.poll() is None:
            self._progress(log, track, ctx, panel)
            if panel.tick():
                self._cancel_from_ui()
            self._said_no(panel)
            cancelled = ctx.cancelled() or panel.pressed  # the press itself, whatever the base class made of it
            if not cancelled:
                self._sync_world(track, ctx, world)
                self._said_open(track, ctx, panel, view)
            scale = track.driver_scale
            if budget_at is not None and sent is None and scale is not None and scale != counted:
                counted, was = scale, budget_s
                budget_s = run_.budget_s = max(budget_s, budget_at(scale))
                if budget_s != was:
                    self.get_logger().warning(
                        f"the arm driver plays this run at {scale:.2f} of its speed (its global_speed_scale): the "
                        f"run's budget is {budget_s:.0f} s, not {was:.0f} (box opening never sets the driver's scale)"
                    )
            asked = run_.take_guide() if guide is not None else None
            if asked is not None and sent is None and not cancelled:
                ask, env, action_id = guide
                asked_at = time.time()  # (the run's rows carry the same clock's time: Tracker.went)
                # every row the run wrote before it asked is read before its line-up begins: it writes them
                # first (its refusal, the home to rest), and one read only after the yes would say on the
                # panel what was true before it
                self._progress(log, track, ctx, panel)
                why = guide_reason(asked)
                # (on the console the flight view says it, from the run's own line: this is the goal's file's)
                self._logged(
                    "%s (%s): the run is not ended, the chair is guided"
                    % (ASKED_FOR.get(asked.get("what"), "no press plans from where the chair stands"), why),
                    ask.view,
                    logging.WARNING,
                )
                # why, to whoever follows the action's progress: a person at the terminal program has no
                # console to read it on. The run asks only once its arm is at rest (press_demo.guide_chair),
                # so this is the first word that the chair is to move. (Not of a request past GUIDES_MAX:
                # that one ends the action, and nothing is to be moved for it). Its line-up's progress stays
                # where the run's was: until review round 1 of 2026-12-02 it said 0 after the run's 0.05-0.12
                # (REVIEW_RULES U2: progress never goes back)
                ask.pct = track.pct
                if guide_rounds(asked) <= GUIDES_MAX:
                    ctx.progress(line_up.PHASE, ask.pct, why[:1].upper() + why[1:] + GUIDE_SAYS, pausable=False)
                self._run_lines_up(ctx, env, run_, action_id, track.instance_id, ask, asked=asked)
                # the person's yes, and the run has its go. The line-up had the screen: the run's panel is
                # sent again at once, and what it and the progress say is where the run is NOW (Tracker.went),
                # never its last word from before the line-up, which was that no press planned
                again = track.went(asked_at)
                ctx.progress(*again, pausable=False)
                panel.say(*again)
                panel.again()
                if not ask.timed:
                    # (RUN_BUDGET_S at full speed: slowed as the run's own budget is, where it follows the driver)
                    heard = budget_at is not None and DRIVER_SPEED_FOLLOWED and track.driver_scale is not None
                    # (the run's own budget is slowed by speed_scale whether or not the driver's is heard: the
                    # same here, or a slowed run is cut at 90 s mid-carry; safety review 2026-12-07, finding 3)
                    whole = budget_at(track.driver_scale if heard else None) if budget_at is not None else None
                    since, budget_s = time.monotonic(), whole or RUN_BUDGET_S
                    run_.budget_s = budget_s
                continue
            now = time.monotonic()
            if cancelled and sent is None:
                self.get_logger().warning("cancelled: the run's own stop (Ctrl+C) sent")
                panel.stopping = PANEL_CANCELLED
                run_.interrupt()
                sent = now
            elif sent is None and now - since > budget_s:
                self.get_logger().error(
                    f"the run is still going after {budget_s:.0f} s: its own stop (Ctrl+C), before the "
                    "orchestrator's 120 s cancel"
                )
                run_.timed_out = True
                panel.stopping = PANEL_TIMED_OUT
                run_.interrupt()
                sent = now
            elif sent is not None and escalated is None and now - sent > CANCEL_ESCALATE_S:
                self.get_logger().error(f"the run did not stop in {CANCEL_ESCALATE_S:.0f} s: a second Ctrl+C")
                run_.interrupt()
                escalated = now
            elif escalated is not None and now - escalated > CANCEL_KILL_S:
                self.get_logger().error("the run did not stop: killed (a motion may still be in flight)")
                run_.proc.kill()
            time.sleep(POLL_S)
        return run_.finish()

    @staticmethod
    def _sync_held(track, ctx, world):
        """The world state's gripper as the run's rows say it (REVIEW_RULES C7): holding the
        selected container's lid from the grip that held it to its release or put-back. A cancel,
        or a run stopped between the two, then leaves it said: the base class takes no world-state
        write once an action is cancelled, so it is written as it happens, never after. Queued on
        `world` (WorldWriter), in order."""
        if not track.instance_id or track.held == track.held_said:
            return
        track.held_said = track.held
        holding = f"{track.instance_id}:lid" if track.held else None
        world.put(f"the gripper holds {holding}", lambda: ctx.write_world_state(gripper={"holding": holding}))

    @staticmethod
    def _report_arm_error(error, ctx, world):
        """A run that ended where a person must clear it (an e-stop, an arm held part way, the lid
        still in the fingers) says so in the world state's system_status, which the orchestrator
        honours: no object or action flow until the arm's domain is normal again."""
        status = {"arm": {"state": "error", "error_code": error.error_code, "message": str(error)}}
        world.put(f"the arm is in error ({error.error_code})", lambda: ctx.write_world_state(system_status=status))

    def _sync_world(self, track, ctx, world):
        """What the run's rows so far tell the world state: the gripper's `holding`, and the
        container `opened` once the lid is down on the table and let go."""
        self._sync_held(track, ctx, world)
        if track.lid_down():
            self._mark_opened(track, ctx, world)

    def _said_open(self, track, ctx, panel, view):
        """The panel and the progress say the container is open and the arm on its way back to rest, the once, as the
        run says the lid is let go on the table (Tracker.open_said; SAY_OPEN_AT_LID_DOWN). `view`: the goal's flight
        view, whose reading of the run's lines says it first (None: the rows alone). Said in this node's log."""
        if not SAY_OPEN_AT_LID_DOWN:
            return
        # by the run's ROWS alone (Tracker.lid_down: the set-down and the fingers' open both done), a second or so
        # after its RELEASE line: that line is printed before the open is sent, and said "open" of a lid still
        # under fingers that then did not open (safety review 2026-12-07, finding 4)
        let_go = False
        said = track.open_said(let_go, slipped=view is not None and bool(view.slipped))
        if said is None:
            return
        ctx.progress(*said, pausable=False)
        panel.say(*said)
        self.get_logger().info(
            "the lid is let go on the table (the run's %s): the panel says the container is open while the arm goes "
            "back to rest; the action ends when the run does" % ("SET-DOWN and RELEASE lines" if let_go else "rows")
        )

    @staticmethod
    def _mark_opened(track, ctx, world):
        """The container's object record `opened`, once, as the lid is let go on the table
        (REVIEW_RULES C6): a run that fails or is cancelled after that, on its way home, leaves
        the container open, and open_box must not be offered on it again. track.opened is the
        orchestrator's answer."""
        if not track.instance_id or track.opened is not None:
            return
        track.opened = False  # asked; True once the orchestrator takes it
        world.put(
            f"{track.instance_id} is opened",
            lambda: ctx.update_object(track.instance_id, opened=True),
            lambda ok: setattr(track, "opened", ok),
        )

    @staticmethod
    def _progress(log, track, ctx, panel):
        """The progress each new row of the run log says (a run cannot pause once started), to the
        orchestrator and on the run's panel."""
        rows = log.rows()  # finds the run's log once it is there
        said = [track.up()] if log.path is not None else []
        said += [track.add(row) for row in rows]
        for progress in said:
            if progress is not None:
                ctx.progress(*progress, pausable=False)
                panel.say(*progress)

    def _argv(self, action_id, instance_id=""):
        argv = [executable(EXECUTABLES[action_id])]
        argv += ["--container", config_path(self._param("container"), "containers")]
        argv += ["--bench-world", config_path(self._param("world"))]
        argv += ["--speed-scale", str(float(self._param("speed_scale")))]
        layers = self._param("body_layers")  # only an explicit "" turns the check off; unset is the default
        argv += ["--body-layers", PARAMS["body_layers"] if layers is None else str(layers)]
        argv += self._rest_args()
        if instance_id:  # the container the orchestrator selected; standalone: any of its class
            argv += ["--instance-id", instance_id]
        if self._param("wrist_survey"):  # the run surveys only without a selection (tasks/survey)
            argv += ["--wrist-survey"]
        if self._param("wrist_first"):
            argv += ["--wrist-first"]
        if self._param("wrist_alone"):  # read by the wrist look alone (--wrist-first), and only with a selection
            argv += ["--wrist-alone"]
        if self._param("check_open"):  # the look after the press (tasks/reach_lid_off.run_full)
            argv += ["--check-open"]
        return argv + ["--execute"]  # only ever run where allow_execute is on (execute())

    def _rest_param(self):
        """rest_pose as it is now: the default file where the param is unset, only an explicit "" the built-in pose."""
        value = self._param("rest_pose")
        return PARAMS["rest_pose"] if value is None else str(value)

    def _rest_args(self):
        """The rest pose as every process this node starts is handed it (the run, the line-up's probe):
        --rest-pose, the file this node itself resolves (rest_pose, the default one where the param is unset,
        only an explicit "" the built-in pose; BOX_OPENING_REST_POSE in the node's environment beats the
        param: runtime/rest.resolve), and --rest-pose-digest, the digest of the seven numbers this node reads
        there NOW. A process that reads other numbers stops before it moves (rest.configure), so one
        deployment's processes cannot rest at two poses unseen. A file named that cannot be read, or whose
        pose is malformed: EngineError not_ready, nothing started."""
        param = self._rest_param()
        try:
            numbers, _source, _why = rest.chosen(param)
        except rest.RestPoseError as e:
            raise EngineError("not_ready", f"{e}: nothing ran", recoverable=True) from e
        return ["--rest-pose", rest.resolve(param), "--rest-pose-digest", rest.digest(numbers)]

    def _env(self):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        env["BOX_OPENING_VIDEO"] = "1" if self._param("video") else "0"
        env["BOX_OPENING_VIZ"] = "1" if self._param("viz") else "0"
        env["BOX_OPENING_MISSION_FRAMES"] = "1" if self._param("mission_frames") else "0"
        if self._param("state_dir"):
            env["BOX_OPENING_STATE"] = self._param("state_dir")
        env[AIR_CONTROL_ENV] = self._air_control()
        env[AIM_MOVING_ENV] = str(self._param("aim_moving") or PARAMS["aim_moving"])
        env[CAMERA_CHECK_ENV] = self._camera_check()
        env[PLANNER_TABLE_BOX_ENV] = "1" if self._param("planner_table_box") else "0"
        return env

    def _mock_outcome(self, action_id):
        """The outcome (if any) this mock attempt at `action_id` simulates: None (it succeeds), or one of
        MOCK_OUTCOME_CYCLE's entries. mock_fail_repeat attempts show each entry before the next one takes
        its turn, in order; every entry having had its turn, every further attempt succeeds. The count is
        kept per action_id (not globally): a Retry tap starts a new goal/action_id, so this is what makes
        the SAME retried action show its next failure (or, finally, succeed) rather than repeating the
        first one forever. 0 (or less) turns the whole cycle off."""
        repeat = int(self._param("mock_fail_repeat"))
        if repeat <= 0:
            return None
        attempt = self._mock_attempts.get(action_id, 0)
        self._mock_attempts[action_id] = attempt + 1
        index = attempt // repeat
        outcome = MOCK_OUTCOME_CYCLE[index] if index < len(MOCK_OUTCOME_CYCLE) else None
        return outcome

    @staticmethod
    def _mock_run(outcome, phase_s=0.0):
        """The mock's Run/RunLog (MockRun/MockRunLog): MOCK_RUN_SCRIPT in full where `outcome` is None (it
        succeeds, exit code 0, as a real run's happy path ends), or cut to `outcome.prefix` of its rows (and the
        outcome's own: MockOutcome.script) and ended with `outcome.exit_code`/`outcome.lines` -- read by
        _follow()/error_for() exactly as a real run's rows/exit code/console lines are, so the UI's notice for a
        rehearsed failure is the one the real failure gets too. `phase_s` (mock_phase_s) paces each row/the final
        exit the same length apart the mock's line-up already rehearses its own phases at."""
        if outcome is None:
            rows, exit_code, lines = MOCK_RUN_SCRIPT, 0, ()
        else:
            rows, exit_code, lines = outcome.script(), outcome.exit_code, outcome.lines
        run_ = MockRun(rows, exit_code, lines, phase_s=phase_s)
        return run_, MockRunLog(run_.proc, rows)

    def _on_shutdown(self):
        """SIGTERM (docker stop) or Ctrl+C: a run under way stops its own way first."""
        self._shutting_down = True  # nothing more is shown or waited for (_notice)
        run_ = self._run
        if run_ is not None:
            run_.stop(SHUTDOWN_WAIT_S)


class NodeLogHandler(logging.Handler):
    """Every box_opening log record as a line of the node's log, at its own level; while a goal's file is open
    (to_file), in that file instead, an error in both.

    Owner 2026-11-17, after three runs watched through `sheppy logs`: "i changed the way my box opening terminal
    outputs, no? why is it still the old outputs?" The flight view was there, on stdout, with every full line
    of the run between its lines on stderr: sheppy shows both streams as one. So a run's full lines are kept
    in a file beside its run log, and the console is the flight view's (and this node's own few lines)."""

    def __init__(self, node):
        super().__init__()
        self.node = node
        self._file = None

    def to_file(self, path):
        """The lines from now on go to `path` (appended); False where it cannot be opened: the console as before."""
        self.to_console()
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._file = open(path, "a", encoding="utf-8", errors="replace")  # noqa: SIM115 -- closed by to_console
        except OSError:
            self._file = None
        return self._file is not None

    def to_console(self):
        """The lines go to the node's log again."""
        f, self._file = self._file, None
        if f is not None:
            try:
                f.close()
            except OSError:
                pass

    def keep(self, text, levelname="INFO"):
        """`text` as a line of the goal's file, and nowhere else: what the console is told another way (the
        flight view's line for it: Capability._logged). False where no file is open, or it failed: the line
        is then not kept."""
        self.acquire()  # the handler's own lock (emit holds it already): the run's reader writes here too
        try:
            f = self._file
            if f is None:
                return False
            now = time.time()
            stamp = time.strftime("%H:%M:%S", time.gmtime(now)) + ".%03d" % (1000 * (now % 1))
            f.write("%s %-7s %s\n" % (stamp, levelname, text))
            f.flush()
        except (OSError, ValueError):
            return False
        finally:
            self.release()
        return True

    def emit(self, record):
        logger = self.node.get_logger()
        msg = record.getMessage()
        if self.keep(msg, record.levelname) and record.levelno < logging.ERROR:
            return  # (a file that fails is not the run's problem: the console)
        if record.levelno >= logging.ERROR:
            logger.error(msg)
        elif record.levelno >= logging.WARNING:
            logger.warning(msg)
        else:
            logger.info(msg)


def use_node_logger(node):
    """The box_opening logger writes to `node`'s log instead of the console."""
    LOGGER.handlers.clear()
    node.lines = NodeLogHandler(node)  # a goal's full lines go to its file through it (Capability._lines_to_file)
    LOGGER.addHandler(node.lines)


def main():
    run(Capability)


if __name__ == "__main__":
    main()
