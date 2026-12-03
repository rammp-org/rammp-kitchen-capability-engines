"""go_to_start in steps (opt-in, node parameter go_to_start_stepped): the arm from where it rests to the open's start
joints, one confirmed step at a time, slowly.

Why it exists: on the Gen1.5 chair cuRobo refuses every plan that starts where the arm rests. Its chair model puts
the upper arm inside the arm-side armrest box there (the 11-16 measured rest by 31 mm, the 11-18 `home` preset by
58 mm; WS11-MAP5, gen_1_5 planner config of rammp-deployments ee3ecc8), so plain go_to_start can only say "teleop it
clear first". The steps:

  lift  only from a pose in RESTS (every joint within MATCH_DEG): joint 2 alone up to LIFT_TO_DEG, away from the
        armrest. No planner can check this one (its start is the refused pose): it was checked offline on that
        config, where the armrest gap grows all the way and the end pose is clear by 40 mm. NO REAL-ARM HISTORY.
  move  cuRobo's joint-space plan to the start joints in the robot's own world, run by the driver
        (go_to_joint_config), as go_to_start always did. The fridge is not in that world (nothing has detected it),
        so a plan whose arm reaches further than MAX_REACH_M ahead of the arm base is refused.

Each step needs its own confirmation: a UI panel (`confirm`), or on a direct goal the step's name in the goal's
`step`. Anywhere else in collision the routine refuses and says how to free the arm by hand. numpy only: no ROS.
"""

import re

import numpy as np

JOINTS = [f"arm_joint_{i}" for i in range(1, 8)]
# The poses the lift may start from (deg), as the driver reports them.
RESTS = {
    "11-16 rest": (3.4, -85.6, 175.4, -118.1, -172.1, 46.2, -104.4),
    "11-18 home preset": (15.71, -95.13, -159.05, -136.90, -39.99, -32.05, 132.38),
}
MATCH_DEG = 3.0
LIFT_JOINT = 1  # joint 2, the shoulder: raising it lifts the upper arm off the armrest
LIFT_TO_DEG = -60.0
LIFT_MEAN_DEG_S = 4.0
LIFT_PATH_TOL_RAD = 0.10
DT = 0.02
MAX_REACH_M = 0.70  # the open's nearest tested park has the door face 0.81 m ahead of the arm base
FREE_BY_HAND = (
    "To free it by hand: stop the arm node, open the Kinova Web App, and raise joint 2 until the upper arm is a "
    "hand's width above the armrest (about -60 deg, shown as 300); then start the arm node and send go_to_start again."
)


class Refused(Exception):
    """Nothing moved (or nothing more will): the message says why and what to do."""


class Stopped(Exception):
    """A step's motion ended early: the arm holds where it stopped."""


def _wrapped(a, b):
    return (np.asarray(a, float) - np.asarray(b, float) + np.pi) % (2 * np.pi) - np.pi


def known_rest(q):
    """The name of the RESTS pose joints `q` (rad) are at, or None."""
    for name, pose in RESTS.items():
        if np.max(np.abs(_wrapped(q, np.radians(pose)))) <= np.radians(MATCH_DEG):
            return name
    return None


def blockers(message):
    """cuRobo's "start collides with seat/scan_05 (31 mm)" as text, or "an obstacle"."""
    found = re.findall(r"([\w/]+) \(([0-9.]+) mm\)", str(message).partition("start collides with ")[2])
    return ", ".join(f"{depth} mm inside {name}" for name, depth in found) or "inside an obstacle"


def lift_points(q):
    """[(t, positions, velocities)] raising joint 2 alone from joints `q` to LIFT_TO_DEG, a smooth start and stop."""
    q = np.asarray(q, float)
    travel = np.radians(LIFT_TO_DEG) - q[LIFT_JOINT]
    if travel <= 0:
        raise Refused(f"joint 2 is already at or above {LIFT_TO_DEG:.0f} deg: the lift has nothing to do")
    duration = max(2.0, np.degrees(travel) / LIFT_MEAN_DEG_S)
    points = []
    for t in np.append(np.arange(0.0, duration, DT), duration):
        s = t / duration
        position, velocity = q.copy(), np.zeros(7)
        position[LIFT_JOINT] += travel * (1 - np.cos(np.pi * s)) / 2
        velocity[LIFT_JOINT] = travel * np.pi * np.sin(np.pi * s) / (2 * duration)
        points.append((float(t), position, velocity))
    return points


def reach(fk, plan_q):
    """The furthest ahead of the arm base (arm_mount x, m) any joint or the tool gets along joint rows `plan_q`."""
    return max(float(fk.joint_points(row)[:, 0].max()) for row in np.asarray(plan_q)[::5])


def _start_state(arm, q):
    """(clear, cuRobo's message) for joints `q` in the planner's current world."""
    check = arm.plan_to_joints(list(map(float, q)), list(map(float, q)))
    return bool(check.success), " ".join(str(check.message).split())


def run(arm, fk, target, *, execute, step, confirm, speed_scale, say=lambda text: None):
    """One go_to_start goal in stepped mode. `arm`: the capability's arm (joint_states, plan_to_joints,
    execute_joint_trajectory, go_to_joint_config, last_error). `fk`: kinematics.Chain. `target`: the start joints
    (rad). `step`: the direct goal's `step` ("", "lift" or "move"). `confirm(step, text)`: the UI's panel, raising
    when it isn't confirmed; None on a direct goal. Returns the result dict; raises Refused or Stopped."""
    q = np.asarray(arm.joint_states().position, float)
    clear, message = _start_state(arm, q)
    if not clear:
        if "START_STATE" not in message:
            raise Refused(f"cuRobo could not check the arm's pose: {message}")
        hit, name = blockers(message), known_rest(q)
        if name is None:
            raise Refused(
                f"the arm is {hit} in the planner's chair model, at a pose this routine has no checked lift for "
                f"(joints {np.degrees(q).round(1).tolist()} deg). {FREE_BY_HAND}"
            )
        points = lift_points(q)
        text = (
            f"The arm is at the {name}: {hit} in the planner's chair model. Step 'lift' raises joint 2 alone from "
            f"{np.degrees(q[LIFT_JOINT]):.0f} to {LIFT_TO_DEG:.0f} deg in {points[-1][0]:.0f} s, upward and away from "
            "the armrest, with no collision check. Look: nothing above or beside the upper arm."
        )
        if not execute:
            return {"executed": False, "next_step": "lift", "note": f"dry run: {text}"}
        if confirm is not None:
            confirm("lift", text)
        elif step != "lift":
            raise Refused(f"{text} Then send go_to_start with step 'lift'.")
        say("go_to_start: lifting joint 2 clear of the armrest")
        result = arm.execute_joint_trajectory(JOINTS, points, path_tolerance=LIFT_PATH_TOL_RAD)
        if result.error_code:
            raise Stopped(f"the lift stopped ({result.error_string}) -- the arm holds where it is")
        q = np.asarray(arm.joint_states().position, float)
        clear, message = _start_state(arm, q)
        if not clear:
            raise Refused(f"after the lift the arm is still {blockers(message)} per the planner. {FREE_BY_HAND}")
        if confirm is None:
            return {
                "executed": True,
                "next_step": "move",
                "note": "lift done: the arm is clear of the planner's chair. Send go_to_start with step 'move'.",
            }
    plan = arm.plan_to_joints(list(map(float, target)), list(map(float, q)))
    if not plan.success:
        raise Refused(f"cuRobo found no collision-free path to the start pose: {' '.join(str(plan.message).split())}")
    far = reach(fk, plan.q)
    if far > MAX_REACH_M:
        raise Refused(
            f"the planned move reaches {far:.2f} m ahead of the arm base, and the fridge is not in this plan's world: "
            f"back the wheelchair away until the fridge is over {far + 0.15:.2f} m ahead, then send it again"
        )
    seconds = float(plan.t[-1]) / speed_scale if len(plan.t) else 0.0
    text = (
        f"Step 'move': cuRobo's plan to the fridge start pose, about {seconds:.0f} s, the arm reaching at most "
        f"{far:.2f} m ahead of its base. The fridge is not in this plan: keep it and everything else out of that space."
    )
    if not execute:
        return {"executed": False, "next_step": "move", "note": f"dry run: {text}"}
    if confirm is not None:
        confirm("move", text)
    elif step != "move":
        raise Refused(f"{text} Then send go_to_start with step 'move'.")
    say("go_to_start: moving to the fridge start pose")
    if not arm.go_to_joint_config(target, label="go_to_start", speed_scale=speed_scale):
        raise Stopped(
            f"the move to the fridge start pose stopped short ({arm.last_error}) -- the arm holds where it is"
        )
    return {"executed": True, "next_step": "", "note": "at the fridge start pose"}
