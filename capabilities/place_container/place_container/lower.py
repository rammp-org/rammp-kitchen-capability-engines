"""The arm side of placing, on self.arm as it is: the impedance lowering with the contact hold, letting
go, the retreat, and leaving impedance. Ported from RAMMP-table's kinova_arm.py (2026-10-26).

1. settle: an IMPEDANCE goal holding the line's start for `settle_s` (execute_joint_trajectory);
   the hand must then be still -- the arm sags a little when it goes compliant. settle_s 0 skips
   it: the arm goes compliant as the descent starts, and contact is ignored until the command has
   gone `contact_ignore_m` down (plan.contact_armed), by when the sag is over. The impedance lag
   used for the hold is then measured there, as the hand's height against the command's.
2. descent: the planned straight line down, self.arm.move_joints in impedance. Its monitor records
   every new /ee_state message (pose, twist, wrench, phase) for plot_descent.py and stops on
   contact: the hand's speed (plan.VzContact) or the wrist force rising (plan.FzContact, from the line's
   start); move_joints CANCELS the goal, and the hold goes out right after.
   move_joints times the whole line minimum-jerk (slow at both ends), so contact only counts while
   the commanded speed is up (plan.contact_gate); the speed is chosen so the hand passes the
   marked table at ~lower_speed (plan.descent_speed_scale).
   RAMMP-table replaced the goal with the hold instead of cancelling it (a cancel made the compliant
   arm spring 2.7 cm up on the HERL chair, 2026-10-08, SOFT gains); whether the flatbot does so is
   the first thing to look at in the recording (z right after "contact").
3. hold `hold_press` below the contact point on the planned line, while the gripper opens.
4. retreat straight back, move_joints in impedance.
Steps 2 and 4 stay on self.arm.move_joints (the legacy API), not the driver's go_to_*: the line down
needs move_joints' `monitor` to stop on contact, and both are short straight lines at the table, in
impedance, with the fingers on the container -- cuRobo neither keeps a path straight nor knows the
table or the container (its world is the chair's volumes only). Their ends are checked against the
chair's volumes with a cuRobo plan first (node.py, plan.contact_zone_checks).
One set of impedance gains (`gains`) for all of it, so the stiffness never changes mid-place. Any
ending before contact leaves impedance with the position setpoint ON the current joints
(exit_impedance), so a failed run never leaves the arm compliant in mid-air.
"""

import csv
import time

import numpy as np
import rammp_arm
from capability_engine import ArmError
from capability_engine.arm import IMPEDANCE, LATEST_WINS, POSITION, SUCCESSFUL, JointTarget
from rammp_arm import JOINTS, _unwrap_from

from . import touch
from .plan import (
    RETURN_BLEND,
    FzContact,
    Refused,
    VzContact,
    arm_distance,
    commanded_z,
    contact_armed,
    contact_gate,
    descent_speed_scale,
    explain_failure,
    hold_point,
    plan_descent,
    plan_retreat,
    return_radii,
)

LOOSE_TOL_RAD = 0.5  # path/goal tolerance of the impedance moves: the compliant arm lags and is held back
# by the table; the monitor watches instead
HOLD_S = 0.5  # s, the settle's and hold's single point
Z_STILL_SPEED = 0.002  # m/s, |vz| under this = still
SETTLE_STILL_S = 0.5  # after the settle the hand must be still this long ...
SETTLE_WAIT_S = 5.0  # ... within this long
EXIT_SETTLE_S = 2.0  # leaving impedance: wait at most this long for the arm to be still ...
EXIT_HOLD_S = 0.5  # ... then a position goal on the current joints, this long
OPEN_STALLED = 0.3  # the gripper must open past this, or the hand would drag the container ...
OPEN_WAIT_S = 3.0  # ... within this long of the open command (sent twice at most)
LOG_COLUMNS = ["t", "phase", "x", "y", "z", "vx", "vy", "vz", "wx", "wy", "wz", "fx", "fy", "fz", "tx", "ty", "tz"]


def points(times, qs):
    """[(t, positions, velocities)] for execute_joint_trajectory; no velocities (the driver
    interpolates), as the RAMMP-table goals ran."""
    return [(float(t), [float(v) for v in q], []) for t, q in zip(times, qs, strict=True)]


def compliant(gains):
    """move_joints' `impedance` dict for `gains` (kq, zeta, torque_limit)."""
    return {**gains, "path_tol": LOOSE_TOL_RAD}


class Recorder:
    """/ee_state rows (poll() from a monitor or a wait), with the phase they were in."""

    def __init__(self):
        self.rows, self.phase, self._last = [], "settle", None

    def poll(self, arm):
        ee = arm.ee_state()
        key = (*ee.position, *ee.linear)
        if key != self._last:
            self._last = key
            self.rows.append([time.time(), self.phase, *ee.position, *ee.linear, *ee.angular, *ee.force, *ee.torque])
            return ee, True
        return ee, False

    def write(self, directory):
        if not self.rows:
            return None
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / time.strftime("descent_%Y%m%d_%H%M%S.csv")
        with open(path, "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(LOG_COLUMNS)
            out.writerows(self.rows)
        return path


def hold_goal(arm, q, gains, hold_s=HOLD_S):
    """An IMPEDANCE goal holding joints q (LATEST_WINS: it replaces whatever holds the arm)."""
    return arm.execute_joint_trajectory(
        JOINTS,
        points([hold_s], [q]),
        path_tolerance=LOOSE_TOL_RAD,
        goal_tolerance=LOOSE_TOL_RAD,
        control_mode=IMPEDANCE,
        preemption=LATEST_WINS,
        gains=gains,
    )


def wait_still(arm, timeout_s, hold_s=0.2, rec=None):
    """Wait until the flange's z velocity has been ~0 for hold_s (at most timeout_s)."""
    t0, since = time.monotonic(), None
    while time.monotonic() - t0 < timeout_s:
        ee = rec.poll(arm)[0] if rec is not None else arm.ee_state()
        still = abs(float(ee.linear[2])) < Z_STILL_SPEED
        since = (since or time.monotonic()) if still else None
        if since is not None and time.monotonic() - since >= hold_s:
            return True
        time.sleep(0.02)
    return False


def exit_impedance(arm, log):
    """Back to POSITION control without a jump: in impedance the arm sits a few cm off its
    setpoint, so switching on that setpoint would pull it there. Wait until still, then a POSITION
    goal whose setpoint IS the current joints."""
    wait_still(arm, EXIT_SETTLE_S)
    q = arm.raw_joints()
    res = arm.execute_joint_trajectory(
        JOINTS, points([EXIT_HOLD_S], [q]), control_mode=POSITION, preemption=LATEST_WINS
    )
    log(
        "impedance off: position setpoint = the current joints"
        + ("" if res.error_code == SUCCESSFUL else f" ({res.error_string})")
    )


def lower(arm, model, descent, cfg, rec, log):
    """Lower along `descent` (plan.plan_descent's (zs, qs)) until contact, then hold. Returns the
    hold's joints (where the retreat starts). Raises Refused (nothing let go) if it didn't settle,
    nothing stopped it, or it stopped well above the table; the arm is then out of impedance."""
    zs, qs = descent
    gains = cfg["gains"]
    line = _unwrap_from(arm.raw_joints(), qs)  # the short way round from the measured joints
    line_z = [float(model.fk(q, "flange")[2, 3]) for q in qs]

    def fail(why):
        exit_impedance(arm, log)
        return Refused(f"STOPPED: {why} -- nothing let go")

    # 1. settle in impedance on the line's start (settle_s 0: none, the lag is measured on the way down)
    lag = None
    if cfg["settle_s"] > 0:
        rec.phase = "settle"
        log(f"impedance on (kq {gains['kq'][0]:g}..), holding the start {cfg['settle_s']:.1f} s ...")
        res = hold_goal(arm, line[0], gains, hold_s=cfg["settle_s"])
        if res.error_code != SUCCESSFUL:
            raise fail(f"the impedance hold at the start ended {res.error_string}")
        if not wait_still(arm, SETTLE_WAIT_S, SETTLE_STILL_S, rec):
            raise fail(
                f"the hand is not still in impedance after {cfg['settle_s'] + SETTLE_WAIT_S:.0f} s -- not lowering"
            )
        lag = float(arm.ee_state().position[2]) - line_z[0]
        log(f"settled, hand {lag * 100:+.1f} cm {'above' if lag >= 0 else 'below'} the planned start")

    # 2. the line down, stopped on contact
    lengths = np.abs(np.diff(zs))
    meet = (zs[0] - (cfg["table_z"] + cfg["bowl_depth"])) / (zs[0] - zs[-1])  # where the table should be, 0..1
    scale = descent_speed_scale(meet, cfg["lower_speed"], rammp_arm.CART_SPEED)
    samples = rammp_arm.joint_trajectory(arm.raw_joints(), line[1:], lengths, scale)
    if samples is None:
        raise fail("the line down is too short to move")
    duration, length = float(samples[0][-1]), float(np.sum(lengths))
    # "moving" scales with lower_speed (0.01 at the tuned 0.02, 0.0125 at 0.025), as the speed gate does
    contact = VzContact(stop=cfg["vz_stop"], moving=0.5 * cfg["lower_speed"])
    pushed = FzContact(rise=cfg["contact_fz_rise"])  # free air taken once the sag is over; no speed needed
    state = dict(t0=None, z=None, lag=lag)
    arm_m = arm_distance(length, cfg["contact_ignore_m"], meet)

    def monitor():
        ee, new = rec.poll(arm)
        state["t0"] = state["t0"] or time.monotonic()  # the goal's clock, from its first poll
        u = (time.monotonic() - state["t0"]) / duration
        armed = contact_armed(u, length, cfg["contact_ignore_m"], meet)
        if armed and state["lag"] is None:
            # No settle: the impedance lag is the hand against the command, here. Only a sag (hand
            # below) counts: a hand trailing above would put the hold deeper, pressing harder.
            state["lag"] = min(float(ee.position[2]) - commanded_z(line_z, u), 0.0)
            log(f"contact armed {arm_m * 100:.1f} cm down; impedance lag {state['lag'] * 100:+.1f} cm")
        hit = new and contact.update(float(ee.linear[2]), armed)
        by_speed = hit and contact_gate(u, length, duration, cfg["lower_speed"])
        by_force = new and pushed.update(float(ee.force[2]), float(ee.linear[2]), time.monotonic() - state["t0"])
        if by_speed or by_force:
            state["z"] = float(ee.position[2])
            rec.phase = "contact"
            how = (
                f"vz {ee.linear[2] * 100:+.2f} cm/s"
                if by_speed
                else f"wrist fz {ee.force[2]:+.1f} N, {ee.force[2] - pushed.baseline:+.1f} N over free air"
            )
            log(
                f"contact at flange z={state['z']:.3f}: {how}, "
                f"{min(u, 1.0) * 100:.0f}% of the move -> stop, hold {cfg['hold_press'] * 1000:.0f} mm below it"
            )
            return True
        return False

    rec.phase = "descend"
    log(
        f"lowering: {length * 100:.0f} cm in {duration:.0f} s (impedance), ~{cfg['lower_speed'] * 100:g} cm/s "
        f"where the table should be ({meet * 100:.0f}% down); "
        f"contact = vz back up to {cfg['vz_stop'] * 100:+g} cm/s, "
        f"not in the first {arm_m * 100:.1f} cm"
        + (
            f"; or the wrist force up {cfg['contact_fz_rise']:.1f} N over free air"
            if cfg["contact_fz_rise"] > 0
            else ""
        )
    )
    ok = arm.move_joints(line[1:], cart_lengths=lengths, speed_scale=scale, impedance=compliant(gains), monitor=monitor)
    if state["z"] is None:
        z_now = float(model.fk(arm.raw_joints())[2, 3])
        raise fail(
            f"went down {length * 100:.0f} cm without stopping on anything (tool now at z={z_now:.3f} m, "
            f"{(z_now - cfg['table_z']) * 100:.0f} cm above the marked table). Next: the table is lower than marked "
            "or the spot is off it -- mark it again"
            if ok
            else "the descent failed: " + explain_failure(arm.last_error, ["lower"])
        )

    # 3. hold a little below the contact point
    lag = state["lag"] or 0.0
    q = hold_point(line, line_z, state["z"] - lag - cfg["hold_press"])
    hold_q = np.asarray(arm.raw_joints() if q is None else q, dtype=float)
    hold_goal(arm, hold_q, gains)
    wait_still(arm, 3.0, rec=rec)
    z_tool = float(model.fk(arm.raw_joints())[2, 3])
    rest = z_tool - cfg["table_z"] - cfg["bowl_depth"]
    if rest > cfg["early_stop"]:
        raise Refused(
            f"STOPPED: the hand stopped at tool z={z_tool:.3f}, {rest * 100:.0f} cm above where the bottom meets "
            "the table -- it hit something else; NOT letting go (holding in impedance). Next: look at what is under "
            "the container; take it out of the hand, then reset"
        )
    log(f"contact at tool z={z_tool:.3f}")
    return hold_q


# -- Place Mug's lowering -----------------------------------------------------------------------

SMOOTH_S = 0.6  # the lowering's start and stop are smoothed over this
TABLE_STOP = -0.05  # m over the table's height: the hand is stopped here, if it hasn't felt the table by then
UNDER_TABLE = 0.055  # m: how much further down than the plan's line the lowering goes for that (mug_path.further_down)
NEAR_TABLE = 0.085  # m: the hand's last this much above where it is stopped is at half speed
BOTTOM_S = 0.7  # the command at the bottom of its line: this long for the hand to come down after it
SETTLED_S = 0.4  # on the table: the hand watched for this long before it lets go ...
SETTLED_M = 0.008  # ... in which it may sink this much: more, and nothing is holding the drink up


def lower_until_touch(arm, model, descent, cfg, hand_below, rec, log):
    """lower(), for a drink of any size and weight: down `descent` in one motion at cfg["mug_lower_speed"] until the
    table holds the drink up (touch.Touch), pressed there to make sure, then a light hold. Returns the hold's joints.
    However low the command goes, the hand itself is stopped 5 cm under the table's height (TABLE_STOP): its lowest part
    is `hand_below` (m) under the tool. Raises Refused, nothing let go and the arm in position control, if it gets there
    or to the end of the line untouched, or if anything else ends the lowering."""
    zs, qs = descent
    gains, fast = cfg["gains"], float(cfg["mug_lower_speed"])
    stop_z = cfg["table_z"] + hand_below + TABLE_STOP
    path = [np.asarray(arm.raw_joints(), dtype=float), *_unwrap_from(arm.raw_joints(), qs)]
    heights = np.array([float(model.fk(q)[2, 3]) for q in path])
    below = heights[1:] < stop_z + NEAR_TABLE
    seconds = np.abs(np.diff(heights)) / np.where(below, 0.5 * fast, fast)
    t, q, qd = touch.run(path, seconds, SMOOTH_S)
    command = np.array([float(model.fk(x)[2, 3]) for x in q])
    feel, state = touch.Touch(), dict(now=0.0, z=heights[0], why="")

    def height():
        return float(model.fk(arm.joint_states().position)[2, 3])  # refused where the driver stopped reporting

    def progress(feedback):
        """How far along its trajectory the driver is, so where its command is: slower than `t` at a speed scale."""
        state["now"] = max(state["now"], min(float(feedback.fraction_complete), 1.0) * t[-1])

    def look():
        rec.poll(arm)
        now, state["z"] = state["now"], height()
        if feel.update(now, state["z"], float(np.interp(now, t, command))):
            state["why"] = "touch"
        elif state["z"] <= stop_z:
            state["why"] = "table height"
        return bool(state["why"])

    def stop_here():
        """Position control on the joints as they are, now: a compliant arm would go on sinking."""
        try:
            here = [float(v) for v in arm.raw_joints()]
            res = arm.execute_joint_trajectory(
                JOINTS, points([EXIT_HOLD_S], [here]), control_mode=POSITION, preemption=LATEST_WINS
            )
            ended = "" if res.error_code == SUCCESSFUL else f"ended {res.error_code} {res.error_string}"
        except ArmError as e:  # e-stopped, say: what stopped the lowering is what is reported
            ended = str(e)
        if ended:
            log(f"the arm could not be held in position control: {ended}")

    def stopped(why, leg):
        """Nothing is let go: the arm held where it is, and the Refused saying so."""
        stop_here()
        return Refused(f"STOPPED {leg}: {why} -- nothing let go")

    def hold(q_hold):
        """Held at joints q_hold for SETTLED_S. Refused if the driver ended it any other way (an e-stop, say)."""
        try:
            held = hold_goal(arm, q_hold, gains, hold_s=SETTLED_S)
            ended = "" if held.error_code == SUCCESSFUL else f"hold ended {held.error_code} {held.error_string}"
        except ArmError as e:
            ended = f"{type(e).__name__}: {e}"
        if ended:
            raise stopped(explain_failure(ended, ["hold"]), "on the table")

    rec.phase = "descend"
    log(
        f"lowering: {(command[0] - command[-1]) * 100:.0f} cm in at most {t[-1]:.1f} s ({fast * 100:g} cm/s) "
        f"until the hand stays while its command goes {feel.behind * 100:g} cm on; never below tool z={stop_z:.3f}, "
        f"where the hand is {-TABLE_STOP * 100:g} cm under the table's height"
    )
    try:
        res = arm.execute_joint_trajectory(
            JOINTS,
            list(zip(t, q, qd, strict=True)),
            path_tolerance=LOOSE_TOL_RAD,
            goal_tolerance=LOOSE_TOL_RAD,
            control_mode=IMPEDANCE,
            gains=gains,
            feedback=progress,
            monitor=look,
        )
        if not state["why"] and res.error_code != SUCCESSFUL:
            raise stopped(explain_failure(f"lower ended {res.error_code} {res.error_string}", ["lower"]), "lowering")
        state["now"] = t[-1] if not state["why"] else state["now"]
        t_end = time.monotonic() + BOTTOM_S
        while not state["why"] and time.monotonic() < t_end:
            look()
            time.sleep(0.01)
    except ArmError as e:  # no result in time, control lost, the arm's state gone: compliant until stopped
        raise stopped(explain_failure(f"{type(e).__name__}: {e}", ["lower"]), "lowering") from e
    if state["why"] != "touch" and not (not state["why"] and feel.at_end()):
        stop_here()
        raise Refused(
            f"STOPPED: the hand came down to tool z={state['z']:.3f} (the table's height is {cfg['table_z']:.3f}) "
            "without feeling the drink touch it -- nothing let go"
        )

    rec.phase = "contact"
    z_touch, (t_last, _, command_last) = state["z"], feel.rows[-1]
    log(
        f"touch at tool z={z_touch:.3f}, {(z_touch - cfg['table_z']) * 100:.1f} cm over the table: the hand stayed as "
        f"its command went {(float(np.interp(feel.t_touch, t, command)) - command_last) * 100:.1f} cm on"
    )

    def at(when):
        return np.array([np.interp(when, t, j) for j in q.T])

    # the command kept down there, where only a table keeps the hand from following it: an arm that stopped for
    # anything else sinks, and nothing is let go
    hold(at(t_last))
    try:
        sank = z_touch - height()
    except ArmError as e:
        raise stopped(explain_failure(f"{type(e).__name__}: {e}", ["hold"]), "on the table") from e
    if sank > SETTLED_M:
        stop_here()
        raise Refused(
            f"STOPPED: the hand sank {sank * 100:.1f} cm after the touch, so the table isn't holding the drink up -- "
            "nothing let go"
        )
    log(f"on the table: the hand sank {sank * 100:.1f} cm in {SETTLED_S:g} s, pressed")
    # then back up to where it was as the hand stopped: the drink stands, hardly pressed, as it is let go
    hold_q = at(feel.t_touch)
    hold(hold_q)
    return hold_q


def let_go(arm, rec, log):
    """Open the gripper; Refused (hand NOT backed out) if it stays closed on the container."""
    rec.phase = "open"
    pos = 1.0
    for attempt in (1, 2):  # the open command once more if the fingers haven't moved
        arm.gripper(0.0)
        t0 = time.monotonic()
        while time.monotonic() - t0 < OPEN_WAIT_S:  # it may start late (flatbot, 2026-10-29: 0.95 right after)
            pos = float(arm.gripper_state().position)
            if pos <= OPEN_STALLED:
                break
            time.sleep(0.05)
        if pos <= OPEN_STALLED:
            break
        log(
            f"gripper still at {pos:.2f} after {OPEN_WAIT_S:.0f} s" + (" -- sending open again" if attempt == 1 else "")
        )
    log(f"gripper open: {pos:.2f} (0 = fully open)")
    if pos > OPEN_STALLED:
        raise Refused(f"STOPPED, hand NOT backed out: the gripper only opened to {pos:.2f}. Open it, then `retreat`")


def sink(arm, model, hold_q, drop, gains, rec, log):
    """After letting go: the hand `drop` (m) straight down from hold_q, in impedance, so the open
    fingers come off the lip downward before the retreat moves them sideways (a retreat that
    started by lifting dragged the container, flatbot 2026-11-10). Returns the joints the retreat
    starts from: hold_q itself if drop is 0 or the arm can't go down there (said in the log)."""
    if drop <= 0:
        return hold_q
    z = float(model.fk(hold_q)[2, 3])
    try:
        _, qs = plan_descent(model, hold_q, z - drop)
    except Refused as e:
        log(f"no drop after letting go ({e}): the retreat starts from the hold")
        return hold_q
    (q,) = _unwrap_from(arm.raw_joints(), [qs[-1]])
    rec.phase = "drop"
    got = z - float(model.fk(q)[2, 3])
    log(f"gripper open: the hand {got * 100:.1f} cm down (impedance) before backing out")
    hold_goal(arm, q, gains)
    wait_still(arm, 3.0, rec=rec)
    return np.asarray(q, dtype=float)


def go_back(arm, model, moves, cfg, log):
    """plan.return_moves' targets as ONE go_to_joint_configs motion in IMPEDANCE (cuRobo plans it
    around the chair's volumes and blends it; executed compliantly with `cfg["gains"]`, so no mode
    switch at the container): `return_speed_scale` by the container, `go_to_speed_scale` from the
    way up on. Then out of impedance on the start's joints. Refused (arm holding in impedance) if
    the driver refuses or it doesn't arrive."""
    qs = _unwrap_from(arm.raw_joints(), [q for _, q, _ in moves])
    radii = return_radii(model, moves, cfg["blend_radius_near"])
    speeds = [cfg["return_speed_scale"] if near else cfg["go_to_speed_scale"] for _, _, near in moves]
    targets = [JointTarget(q, blend_radius=r, speed_scale=s) for q, r, s in zip(qs, radii, speeds, strict=True)]
    names = [n for n, _, _ in moves]
    log(
        f"-> back to the start in one motion: {len(moves)} targets ({names[0]} ... {names[-1]}; "
        f"impedance, go_to_joint_configs, blend {RETURN_BLEND * 1000:.0f} mm by the container)"
    )
    if not arm.go_to_joint_configs(targets, "return", control_mode=IMPEDANCE, gains=cfg["gains"]):
        where = {n: model.fk(q)[:3, 3] for n, q, _ in moves}
        raise Refused("STOPPED on the way back (gripper open): " + explain_failure(arm.last_error, names, where))
    exit_impedance(arm, log)


def back_out(arm, model, q_start, cfg, rec, log, release=0.0):
    """Back the hand out along plan.plan_retreat's waypoints (straight back, or the swing), in
    impedance, the fingertips at most `retreat_speed` (timed minimum-jerk; in a swing they travel
    ~1.5x as far as the tool frame)."""
    line = plan_retreat(model, q_start, release=release, log=log)
    tips = [model.fk(q, "tip")[:3, 3] for q in line]
    lengths = [float(np.linalg.norm(b - a)) for a, b in zip(tips[:-1], tips[1:], strict=True)]
    rec.phase = "retreat"
    log(f"retreat: {sum(lengths) * 100:.0f} cm of hand travel (impedance, up to {cfg['retreat_speed'] * 100:.0f} cm/s)")

    def record_only():
        rec.poll(arm)
        return False  # never stops the retreat

    ok = arm.move_joints(
        line[1:],
        cart_lengths=lengths,
        speed_scale=cfg["retreat_speed"] / rammp_arm.CART_SPEED,
        impedance=compliant(cfg["gains"]),
        monitor=record_only,
    )
    if not ok:
        raise Refused("STOPPED in the retreat (gripper open): " + explain_failure(arm.last_error, ["retreat"]))
    wait_still(arm, 3.0, rec=rec)
    rec.phase = "done"


def joint_moves(arm, model, moves, cfg, log, tol_deg=3.0):
    """Each (name, q) as its own impedance joint move (reset with reset_mode legacy: no collision
    check against the chair), at `reset_speed_scale` of self.arm's joint speed, checked to end
    within tol_deg."""
    for name, q in moves:
        T = model.fk(q)
        log(f"-> {name}: hand to x={T[0, 3]:.3f} y={T[1, 3]:.3f} z={T[2, 3]:.3f} (impedance)")
        ok = arm.move_joints([q], speed_scale=cfg["reset_speed_scale"], impedance=compliant(cfg["gains"]))
        wait_still(arm, 3.0)
        (target,) = _unwrap_from(arm.raw_joints(), [q])
        off = float(np.max(np.abs(np.degrees(np.asarray(arm.raw_joints()) - target))))
        if not ok or off > tol_deg:
            raise Refused(
                f"STOPPED: {name} ended {off:.1f} deg from its target (max {tol_deg:.0f}). "
                + (
                    explain_failure(arm.last_error, [name])
                    if arm.last_error
                    else "Next: check what held it, then reset"
                )
            )
