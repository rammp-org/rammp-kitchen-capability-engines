"""One speed profile for every unguarded motion — the human-motion pass.

What read as "robotic" (measured 2026-09-03): every leg started and ended
at rest (the planner pins terminal velocity), so a run made ~8 dead stops
where a person makes 3; and every leg was a symmetric bell uniformly slowed
to 0.75 — sluggish through the middle, still abrupt at the end.

This module re-times a joint path. POSITIONS ARE NEVER TOUCHED: the path
the planner validated is the path flown (the contract warp.py established
for guarded descents); only the timestamps change, and the velocities and
accelerations annotating them are recomputed from those timestamps.

The profile, along the path's joint-space arc length:
  - ease out of rest at `accel`, cruise at `cruise` x the per-joint velocity
    cap, ease into rest at `decel` — decel < accel, so the arrival is the
    long half (the precision signature of human reaching);
  - corners (direction changes along the path, including the junction
    between two chained legs) are taken at the speed their turning
    acceleration allows — a shallow corner flows, a sharp one slows, a
    reversal (> reversal_deg) is a genuine stop — and a chained junction,
    where one is set, at no more than junction_cruise, whatever its legs'
    own fractions (a compliant run's, runtime/runner.py
    Runner.retime_params);
  - per-joint velocity never exceeds vmax_margin x the joint limit, so the
    gates runtime/driver.py applies before every goal (URDF velocity
    limits, per-interval continuity at 3 x vmax x dt) hold by
    construction — and refuse the goal if not;
  - nor, where one is set (qd_ceiling), an ABSOLUTE per-joint ceiling the
    cruise fraction does not scale: what a compliant arm's wrist follows
    (runtime/runner.py Runner.retime_params).

The operator's slow mode (RetimeParams.time_scale) is a top-speed cap: every
speed bound and every acceleration bound times it, and one profile made under
them (since 2026-12-04; a uniform dilation of the full-speed profile before).

Guarded strokes are NOT re-timed here: their fast-then-slow warp and the
guard's rebaseline/arm fractions are tuned to contact and stay in warp.py.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from box_opening.runtime.stamps import secs, set_stamp


@dataclass(frozen=True)
class RetimeParams:
    accel: float = 6.0  # rad/s^2 along the path: easing OUT of rest / a corner
    decel: float = 3.0  # rad/s^2 easing INTO rest / a corner (longer: precision)
    corner_accel: float = 4.0  # turning acceleration allowed through a corner
    reversal_deg: float = 150.0  # a direction change beyond this is a stop
    corner_window: float = 0.03  # rad of path on each side over which a turn is measured
    vmax_margin: float = 0.9  # per-joint velocity cap, fraction of the limit
    v_floor: float = 0.02  # rad/s: never divide by a smaller average speed
    smooth_pts: int = 4  # the profile's tops are rounded over this many samples
    first_dt: float = 0.02  # point 0 sits one step in the future (planner convention)
    # around a chained junction the planner's samples crowd together (each
    # leg decelerated to rest there); the spline executes the kink's turn
    # inside the two adjacent intervals, so those must be real chords —
    # samples within junction_window of the kink are thinned to at least
    # junction_chord apart (dropped, never moved; the tail of a planned leg
    # is straight to well under a milliradian over such a chord)
    junction_chord: float = 0.015
    junction_window: float = 0.06
    # the robot's own acceleration limit: bounds the LOCAL turn at a kink
    # (two chained legs meet inside one sample interval)
    amax: float = 25.0
    # the JTC's quintic concentrates a turn: its peak acceleration runs
    # ~3x the mean over the interval and lands mostly in the shorter of the
    # two adjacent intervals, so the local bound budgets amax/5
    # (measured on the spline model: 39 rad/s^2 at a 60 deg junction
    # without it, review 2026-09-03)
    spline_peak_factor: float = 5.0
    # samples closer than this along the path are merged into a neighbour:
    # cuRobo's float32 output carries one-ulp near-duplicates (2e-7 rad)
    # that would otherwise become nanosecond intervals on the wire
    min_ds: float = 2e-4
    # the operator's whole-run slow mode (--speed-scale; 1.0 and above: as
    # profiled), not a per-leg speed: a TOP-SPEED CAP, not a time dilation
    # (owner 2026-12-04: implement all speed-ups). Below 1.0 every speed
    # bound the profile is made under — each joint's cap (vmax_margin x its
    # limit, which each leg's cruise fraction scales), qd_ceiling, a leg's
    # step cap, the speed near the user, v_floor — is multiplied by it, and
    # every acceleration bound — accel, decel, corner_accel, amax — by it
    # too, NOT by its square, and ONE profile is made under them
    # (_top_speed_cap): the velocities annotating its samples are its own
    # speeds on its own times, the accelerations differences of those, so
    # the driver's quintic fits through all three (full-speed velocities on
    # stretched intervals made its reference wobble and run backwards, for
    # 20-255 ms of a run at 0.5 and over a third of it at 0.3 and below:
    # review 2026-10-27). It was a uniform dilation of the full-speed
    # profile, which eased at time_scale**2: at 0.5 a compliant run's 3.0 /
    # 1.5 rad/s^2 were 0.75 / 0.375 and every ramp took twice full speed's
    # time; 2026-12-04 21:31 flew at 0.5 (and the driver's own 0.5) and took
    # 83.5 s. A slowed profile is never faster than full speed anywhere, and
    # never slower than that dilation: the dilation's cruise, its ramps no
    # longer than full speed's (speed and acceleration both times time_scale)
    time_scale: float = 1.0
    # ... where `dilate`, the uniform dilation AFTER profiling instead, as
    # before 2026-12-04: positions untouched, the intervals stretched by
    # 1/time_scale, the velocities annotating them times time_scale and the
    # accelerations times its square (driver.dilate's rule). A group a
    # guarded stroke rides at its tail (Runner._run_motion): its guard arms a
    # settle past the junction that is wall time at full speed, stretched by
    # the same 1/time_scale, so it arms at the same point of the path however
    # slowly the run is watched (bench 2026-09-21: slow mode armed the
    # chained press 87 mm above the button, where full speed armed it at 70)
    dilate: bool = False
    # an ABSOLUTE per-joint speed ceiling, rad/s (None: none), no margin
    # applied: it bounds what a leg's cruise fraction of vmax leaves and is
    # never scaled by it, so a slow leg it does not bind keeps its speed.
    # Written as a smaller vmax instead (0.5, which the 0.9 margin makes
    # 0.45 at full speed) it is 0.3 x 0.9 x 0.5 = 0.135 rad/s on a 0.3 line
    # (16:23's way in 7.25 -> 12.4 s, offline 2026-10-28). A compliant run
    # sets it (constants.COMPLIANT_QD_CEILING): in the driver's joint
    # impedance the wrist follows no faster than ~0.54 rad/s
    qd_ceiling: tuple = None
    # a chained junction's cruise fraction ceiling (None: none): neither its
    # sample nor the one on either side of it — the ends of the two
    # intervals the driver's quintic turns the junction in — cruises faster,
    # whatever the legs' speeds. Without it a junction takes the lower of its
    # two legs' fractions, so lines that cruise faster meet faster too, up to
    # what the corner bounds allow, and those budget a kink over both
    # adjacent intervals while the quintic turns it in the shorter one. A
    # compliant run sets it (constants.COMPLIANT_JUNCTION_SPEED): its
    # free-air lines cruise faster and still meet as they did at
    # FREE_LINE_SPEED
    junction_cruise: float = None
    # a chained junction its later leg marks as a fold (retime_group's
    # `folds`, Leg.fold) stops only where the joint path folds back past
    # fold_deg, not reversal_deg — over the fold_samples samples on either
    # side of the junction's own — and its samples are thinned to fold_chord
    # (None: junction_chord). None: a fold is taken as any other junction.
    # A compliant run sets them (constants.COMPLIANT_FOLD_DEG and
    # COMPLIANT_FOLD_CHORD): its way in's slide or turn into the stroke's
    # approach, where the joints fold back 151-174 deg and the hand turns only
    # 36-67 deg
    fold_deg: float = None
    fold_chord: float = None
    fold_samples: int = 3


def _dedup(positions, min_ds):
    """Drop samples closer than min_ds (joint-space) to the last kept one:
    the planner's terminal hold, float32 one-ulp near-duplicates, and the
    shared junction point when legs are chained. The final sample is
    always kept (the goal); a sample is only ever DROPPED, never moved."""
    n = len(positions)
    keep = [0]
    for k in range(1, n):
        if np.linalg.norm(positions[k] - positions[keep[-1]]) >= min_ds:
            keep.append(k)
    if keep[-1] != n - 1:
        if len(keep) > 1 and np.linalg.norm(positions[n - 1] - positions[keep[-1]]) < min_ds:
            keep[-1] = n - 1  # replace the near-duplicate with the true goal
        else:
            keep.append(n - 1)
    return np.asarray(keep)


def _thin_junctions(q, seg, chord, window, chords=None):
    """Keep samples near each chained junction at least `chord` apart (within
    `window` of path on both sides) — or, where `chords` (one per segment)
    names one for the junction into a segment, that one, and that segment's
    last sample kept however near: where the segment after it begins. A
    planner crowds its samples where a leg decelerates to rest; the JTC's
    quintic turns the kink inside the two intervals adjacent to it, and
    1e-3 rad intervals made that a 230-300 rad/s^2 kick (review
    2026-09-03). Segment ends are never dropped."""
    n = len(q)
    if n < 3:
        return np.arange(n)
    ds = np.linalg.norm(np.diff(q, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(ds)])
    keep = np.ones(n, dtype=bool)
    for k in range(1, n):
        if seg[k] == seg[k - 1]:
            continue
        own = chords is not None and chords[seg[k]] is not None
        c = chords[seg[k]] if own else chord
        j = k - 1  # the kink: last sample of the earlier segment
        last = j
        m = j - 1
        while m > 0 and seg[m] == seg[j] and cum[j] - cum[m] <= window:
            if cum[last] - cum[m] < c:
                keep[m] = False
            else:
                last = m
            m -= 1
        last = j
        m = k
        while m < n - 1 and seg[m] == seg[k] and cum[m] - cum[j] <= window:
            if own and seg[m + 1] != seg[k]:
                # a stroke's approach may be shorter than a fold's window: its end dropped, the press's slow
                # start moved that far back up the path (0.18 s more on a way in on flatbot's URDF)
                break
            if cum[m] - cum[last] < c:
                keep[m] = False
            else:
                last = m
            m += 1
    return np.flatnonzero(keep)


def concat_paths(trajs, min_ds=2e-4, junction_chord=0.0, junction_window=0.0, chords=None):
    """Chained trajectories -> (positions (N,dof), segment index per sample).
    Junction duplicates are dropped; the shared sample belongs to the
    EARLIER segment (its speed is the min of both, see cruise_per_sample);
    the samples around each junction are thinned to real chords —
    junction_chord, or the one `chords` (one per trajectory, None for
    junction_chord) names for the junction into a trajectory."""
    parts, seg = [], []
    for i, tr in enumerate(trajs):
        q = np.asarray([[float(v) for v in pt.positions] for pt in tr.points])
        parts.append(q)
        seg.extend([i] * len(q))
    q = np.vstack(parts)
    seg = np.asarray(seg)
    keep = _dedup(q, min_ds)
    q, seg = q[keep], seg[keep]
    if len(trajs) > 1 and (junction_chord > 0 or any(c for c in chords or ())):
        keep = _thin_junctions(q, seg, junction_chord, junction_window, chords)
        q, seg = q[keep], seg[keep]
    return q, seg


def velocity_caps(positions, vmax, margin):
    """Per-sample path-speed cap so that every joint stays under margin x
    its limit: on interval i, v <= vmax_j * ds_i / |dq_ij| for all j."""
    dq = np.diff(positions, axis=0)
    ds = np.linalg.norm(dq, axis=1)
    vmax = np.asarray(vmax, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_joint = np.where(np.abs(dq) > 0, vmax[None, :] * ds[:, None] / np.abs(dq), np.inf)
    cap_int = margin * per_joint.min(axis=1)
    cap = np.empty(len(positions))
    cap[0], cap[-1] = cap_int[0], cap_int[-1]
    cap[1:-1] = np.minimum(cap_int[:-1], cap_int[1:])
    return cap, ds


def joint_caps(positions, vmax, params, steps=None):
    """velocity_caps at params.vmax_margin, lowered where params.qd_ceiling
    binds (rad/s, no margin) and where `steps` (capped_steps') does: the
    per-sample path-speed bound under which every interval keeps every
    joint below all of them. Returns (cap, ds)."""
    cap, ds = velocity_caps(positions, vmax, params.vmax_margin)
    if params.qd_ceiling is not None:
        cap = np.minimum(cap, velocity_caps(positions, params.qd_ceiling, 1.0)[0])
    if steps is not None:
        cap = np.minimum(cap, steps)
    return cap, ds


# Leg.step_cap's other form, (CRUISE_CAP, fraction): the leg cruises at no more than `fraction` x the per-joint
# velocity cap of FULL speed, whatever the run's time_scale (cruise_caps) — an absolute ceiling, where every other
# bound is scaled by it. The press stroke's (depth_press.STROKE_PROVEN_SCALE, 2026-12-07)
CRUISE_CAP = "cruise"


def cruise_caps(positions, seg, step_caps, vmax, margin):
    """Per-sample path-speed cap from each leg's absolute cruise cap (Leg.step_cap (CRUISE_CAP, fraction)): on a
    sample of a leg so capped, fraction x velocity_caps at the FULL-speed `vmax` (never scaled by time_scale); inf on
    every other sample; None where no leg has one."""
    if step_caps is None or not any(c is not None and c[0] == CRUISE_CAP for c in step_caps):
        return None
    full, _ds = velocity_caps(positions, vmax, margin)
    cap = np.full(len(positions), np.inf)
    for i in range(len(positions)):
        c = step_caps[seg[i]]
        if c is not None and c[0] == CRUISE_CAP:
            cap[i] = float(c[1]) * full[i]
    return cap


def capped_steps(positions, seg, step_caps):
    """Per-sample path-speed cap from each leg's step cap (Leg.step_cap, one
    per leg, None: none): on an interval of a leg so capped, (step_rad, qd),
    that moves a joint more than step_rad, no joint runs faster than qd
    rad/s — the near-singular stretch a rise off the hold flies where its
    looser gate let it through (kinematics.EXIT_MAX_STEP_RAD). inf on every
    other interval; None where no leg has one. An interval belongs to the
    leg of the sample it ends at, as concat_paths gives a junction's."""
    if step_caps is None or all(c is None or c[0] == CRUISE_CAP for c in step_caps):
        return None
    dq = np.diff(positions, axis=0)
    ds = np.linalg.norm(dq, axis=1)
    big = np.abs(dq).max(axis=1)
    cap_int = np.full(len(ds), np.inf)
    for i in range(len(ds)):
        c = step_caps[seg[i + 1]]
        if c is not None and c[0] != CRUISE_CAP and big[i] > float(c[0]):
            cap_int[i] = float(c[1]) * ds[i] / big[i]
    cap = np.empty(len(positions))
    cap[0], cap[-1] = cap_int[0], cap_int[-1]
    cap[1:-1] = np.minimum(cap_int[:-1], cap_int[1:])
    return cap


def corner_caps(positions, ds, params, fold=None):
    """Per-sample speed cap from the direction change at that sample, and
    which samples are genuine stops (reversal apexes).

    Two bounds, the lower wins:
      - the turn measured over a fixed PATH window on each side (a
        planner's samples crowd together near a leg's end, so adjacent-
        sample directions there are noise) against the COMFORT turning
        acceleration corner_accel over the window's length;
      - the turn between the two ADJACENT intervals against the robot's
        own amax over their length — at a chained junction the kink is
        executed inside one sample interval, and a window-sized cap there
        commanded ~300 rad/s^2 (review 2026-09-03).
    A reversal (> reversal_deg) stops — only at its apex (the local
    maximum of the turn), never across its whole neighbourhood. At a
    sample `fold` marks (one bool per sample: around a junction marked as a
    fold, retime_group) only one past params.fold_deg does.
    Returns (cap, stop_mask)."""
    n = len(positions)
    cap = np.full(n, np.inf)
    turn = np.zeros(n)
    cum = np.concatenate([[0.0], np.cumsum(ds)])
    w = params.corner_window
    rev = np.full(n, math.radians(params.reversal_deg))
    if fold is not None and params.fold_deg is not None:
        rev[np.asarray(fold, dtype=bool)] = math.radians(params.fold_deg)

    def angle(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return math.acos(float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)))

    def bound(theta, L, a):
        s_ = math.sin(theta / 2.0)
        return np.inf if s_ < 1e-6 else math.sqrt(a * L / (2.0 * s_))

    for k in range(1, n - 1):
        i = int(np.searchsorted(cum, cum[k] - w, side="right")) - 1
        i = max(0, min(i, k - 1))
        j = int(np.searchsorted(cum, cum[k] + w, side="left"))
        j = min(n - 1, max(j, k + 1))
        theta_w = angle(positions[k] - positions[i], positions[j] - positions[k])
        theta_l = angle(positions[k] - positions[k - 1], positions[k + 1] - positions[k])
        turn[k] = theta_l
        cap[k] = min(
            bound(theta_w, cum[j] - cum[i], params.corner_accel),
            bound(theta_l, ds[k - 1] + ds[k], params.amax / params.spline_peak_factor),
        )
    stop = np.zeros(n, dtype=bool)
    k = 1
    while k < n - 1:
        if turn[k] >= rev[k]:
            j = k
            while j + 1 < n - 1 and turn[j + 1] >= rev[j + 1]:
                j += 1
            apex = k + int(np.argmax(turn[k : j + 1]))
            stop[apex] = True
            cap[apex] = 0.0
            k = j + 1
        else:
            k += 1
    return cap, stop


def cruise_per_sample(seg, speeds, junction_cruise=None):
    """Segment speed (the leg's cruise fraction) per sample; the sample a
    junction shares takes the lower of the two. Under `junction_cruise`
    (RetimeParams.junction_cruise) neither that sample nor the one on
    either side of it cruises faster than it."""
    speeds = np.asarray(speeds, dtype=float)
    cr = speeds[seg].astype(float)
    for k in range(1, len(seg)):
        if seg[k] != seg[k - 1]:
            cr[k - 1] = min(cr[k - 1], cr[k])
            if junction_cruise is not None:
                lo, hi = max(0, k - 2), min(len(seg), k + 1)
                cr[lo:hi] = np.minimum(cr[lo:hi], junction_cruise)
    return cr


def speed_profile(positions, cruise, vmax, params, v_start=0.0, v_end=0.0, fold=None, steps=None):
    """Path speed at every sample (rad/s of joint-space arc length); `fold`
    as corner_caps takes it, and under `steps` too where given (capped_steps')."""
    cap, ds = velocity_caps(positions, vmax, params.vmax_margin)
    ccap, _stop = corner_caps(positions, ds, params, fold)
    target = np.minimum(np.minimum(np.asarray(cruise) * cap, ccap), cap)
    # the ceiling after the cruise fraction, never scaled by it; from here
    # on `cap` is the bound both set (the rounding's fill, the ends)
    cap, _ = joint_caps(positions, vmax, params, steps)
    target = np.minimum(target, cap)
    n = len(positions)
    if params.smooth_pts > 0 and n > 2 * params.smooth_pts + 2:
        # round the tops of the TARGET (its lower envelope with a moving
        # average only ever lowers it); the bounded passes below then
        # guarantee the accel/decel envelope on the rounded target
        w = 2 * params.smooth_pts + 1
        finite = np.where(np.isfinite(target), target, cap)
        avg = np.convolve(finite, np.ones(w) / w, mode="same")
        inner = slice(params.smooth_pts, n - params.smooth_pts)
        target[inner] = np.minimum(target[inner], avg[inner])
    v = np.array(target, dtype=float)
    v[0] = min(v_start, cap[0])
    v[-1] = min(v_end, cap[-1])
    for k in range(1, n):  # ease out: bounded acceleration along the path
        v[k] = min(v[k], math.sqrt(v[k - 1] ** 2 + 2.0 * params.accel * ds[k - 1]))
    for k in range(n - 2, -1, -1):  # ease in: bounded (gentler) deceleration
        v[k] = min(v[k], math.sqrt(v[k + 1] ** 2 + 2.0 * params.decel * ds[k]))
    return v, ds


def _time_scale(params):
    """The slow-mode factor with the one clamp both of its uses share: the
    intervals stretch by 1/ts and the wire velocities shrink by ts, and a
    clamp on only one of them would put the two out of step."""
    return max(float(params.time_scale), 1e-3)


def _top_speed_cap(params, vmax, steps):
    """The bounds a slowed profile is made under (RetimeParams.time_scale
    below 1.0, not `dilate`): (params, vmax, steps) with every speed bound
    and every acceleration bound times time_scale, and time_scale itself
    1.0 — nothing stretched after. As given at full speed, and where the
    slowing is a dilation; above 1.0 as profiled (a cap never speeds up)."""
    ts = _time_scale(params)
    if params.dilate or ts == 1.0:
        return params, vmax, steps
    if ts > 1.0:
        return replace(params, time_scale=1.0), vmax, steps
    capped = replace(
        params,
        accel=params.accel * ts,
        decel=params.decel * ts,
        corner_accel=params.corner_accel * ts,
        amax=params.amax * ts,
        v_floor=params.v_floor * ts,
        qd_ceiling=None if params.qd_ceiling is None else tuple(float(c) * ts for c in params.qd_ceiling),
        time_scale=1.0,
    )
    return capped, [float(v) * ts for v in vmax], None if steps is None else np.asarray(steps, dtype=float) * ts


def times_from_profile(v, ds, params, cap=None):
    dt = ds / np.maximum(0.5 * (v[:-1] + v[1:]), params.v_floor)
    # an interval between two rest samples (a 2-point path, the two sides
    # of a reversal apex) is a triangle profile, not a crawl at v_floor —
    # bounded by the interval's per-joint cap (a trapezoid when it binds)
    both_rest = (v[:-1] < 1e-9) & (v[1:] < 1e-9)
    if both_rest.any():
        a, d = params.accel, params.decel
        vpk = np.sqrt(2.0 * ds[both_rest] * a * d / (a + d))
        if cap is not None:
            vcap = np.minimum(cap[:-1], cap[1:])[both_rest]
            over = vpk > vcap
            vpk = np.minimum(vpk, vcap)
            ramp_len = vpk**2 / (2.0 * a) + vpk**2 / (2.0 * d)
            cruise = np.where(over, (ds[both_rest] - ramp_len) / np.maximum(vpk, 1e-9), 0.0)
            dt[both_rest] = vpk / a + vpk / d + np.maximum(cruise, 0.0)
        else:
            dt[both_rest] = vpk / a + vpk / d
    dt = dt / _time_scale(params)
    t = np.empty(len(v))
    t[0] = params.first_dt
    t[1:] = params.first_dt + np.cumsum(dt)
    return t


def to_message(joint_names, positions, t, v=None):
    """Positions as given; velocities from the profile along the local
    tangent (never the central difference of a micro-interval);
    accelerations by central differences of those; rest at both ends."""
    n = len(positions)
    vel = np.zeros_like(positions)
    if n > 2:
        chord = positions[2:] - positions[:-2]
        if v is None:
            vel[1:-1] = chord / (t[2:] - t[:-2])[:, None]
        else:
            norm = np.maximum(np.linalg.norm(chord, axis=1), 1e-12)
            vel[1:-1] = chord / norm[:, None] * np.asarray(v)[1:-1, None]
    acc = np.zeros_like(positions)
    if n > 2:
        acc[1:-1] = (vel[2:] - vel[:-2]) / (t[2:] - t[:-2])[:, None]
    msg = JointTrajectory()
    msg.joint_names = list(joint_names)
    for k in range(n):
        p = JointTrajectoryPoint()
        p.positions = [float(x) for x in positions[k]]
        p.velocities = [float(x) for x in vel[k]]
        p.accelerations = [float(x) for x in acc[k]]
        set_stamp(p.time_from_start, float(t[k]))
        msg.points.append(p)
    return msg


def _segment_start_fracs(seg, t, n_legs):
    """Time fraction at which each input leg's samples begin.

    A leg whose samples all merged away (a zero-length move) inherits the
    previous leg's start, so the list always has one entry per input and
    never points past the end."""
    total = float(t[-1])
    out = []
    for i in range(n_legs):
        if i == 0:
            out.append(0.0)  # the motion starts when the goal does
            continue
        k = next((j for j in range(len(seg)) if seg[j] == i), None)
        if k is None:
            out.append(out[-1])
        else:
            out.append(float(t[k]) / total if total > 0 else 0.0)
    return out


def _fold_mask(seg, folds, m):
    """The samples within `m` of each junction into a segment `folds` marks."""
    fold = np.zeros(len(seg), dtype=bool)
    for k in range(1, len(seg)):
        if seg[k] != seg[k - 1] and folds[seg[k]]:
            fold[max(0, k - 1 - m) : k + m] = True
    return fold


def retime_group(trajs, speeds, vmax, params=RetimeParams(), folds=None, step_caps=None, speed_cap=None):  # noqa: B008 - frozen dataclass
    """Chained unguarded legs -> ONE re-timed JointTrajectory + a report.

    speeds: each leg's cruise fraction (its Leg.speed); folds (None: none):
    whether each leg's junction with the one before it is a fold (its
    Leg.fold), taken as params.fold_deg and fold_chord say; step_caps, Returns
    where given, each leg's Leg.step_cap (capped_steps). speed_cap (None:
    none): a callable of the joined path's positions (n, 7) giving each
    sample's path-speed cap (rad/s, inf: none; or None) — the speed near the
    user (runtime/body Body.near_user_caps), lowered on top of the others as
    step_caps' are, never scaled by a cruise fraction. params.time_scale
    below 1.0 caps every speed and acceleration bound, step_caps' and
    speed_cap's too (RetimeParams.time_scale), or dilates the full-speed
    profile where params.dilate. A leg's absolute cruise cap (step_caps'
    (CRUISE_CAP, fraction): cruise_caps) is never scaled by time_scale.
    (trajectory, info) with info = {duration_s, junction_speeds (rad/s at
    each chained junction), stops (junctions taken at rest), n_points,
    capped_samples (how many samples speed_cap held below the arm's own
    limit)}.
    """
    folds = None if params.fold_deg is None or not folds or not any(folds) else [bool(f) for f in folds]
    chords = None if folds is None else [params.fold_chord if f else None for f in folds]
    positions, seg = concat_paths(trajs, params.min_ds, params.junction_chord, params.junction_window, chords)
    if len(positions) < 2:
        return trajs[0], {"duration_s": 0.0, "junction_speeds": [], "stops": 0, "n_points": len(positions)}
    cruise = cruise_per_sample(seg, speeds, params.junction_cruise)
    fold = None if folds is None else _fold_mask(seg, folds, params.fold_samples)
    steps = capped_steps(positions, seg, step_caps)
    capped = 0
    if speed_cap is not None:
        near = speed_cap(positions)
        if near is not None:
            near = np.asarray(near, dtype=float)
            capped = int((near < velocity_caps(positions, vmax, params.vmax_margin)[0]).sum())
            steps = near if steps is None else np.minimum(steps, near)
    # an absolute cruise cap (CRUISE_CAP), of the full-speed bounds: never scaled by time_scale
    absolute = cruise_caps(positions, seg, step_caps, vmax, params.vmax_margin)
    # slowed, every bound scaled first (a top-speed cap); dilated, as profiled and stretched below
    prof, vmax, steps = _top_speed_cap(params, vmax, steps)
    if absolute is not None:
        if params.dilate:
            # a dilated profile is made at full speed and stretched by 1/time_scale: its cap is scaled up to match
            absolute = absolute / _time_scale(params)
        steps = absolute if steps is None else np.minimum(steps, absolute)
    v, ds = speed_profile(positions, cruise, vmax, prof, fold=fold, steps=steps)
    cap, _ = joint_caps(positions, vmax, prof, steps)
    t = times_from_profile(v, ds, prof, cap)
    junctions = [k for k in range(1, len(seg)) if seg[k] != seg[k - 1]]
    jspeeds = [float(v[k - 1]) for k in junctions]
    info = {
        "duration_s": float(t[-1]),
        "junction_speeds": jspeeds,
        # (under a cap, v_floor came down with every other speed: a slowed run counts as stops the
        # junctions full speed does, its junctions no slower than time_scale x full speed's)
        "stops": int(sum(1 for s in jspeeds if s < prof.v_floor * 2)),
        "n_points": int(len(positions)),
        "capped_samples": capped,
        # where each input leg begins as a TIME fraction of the result. A
        # guarded descent merged behind its approach arms its torque guard
        # here, so it watches its own regime and not the approach's
        # dynamics (runner._run_motion).
        "seg_start_fracs": _segment_start_fracs(seg, t, len(trajs)),
    }
    # Under a top-speed cap v is the profile flown and t its own times (prof's time_scale is 1.0). Dilated,
    # v is the FULL-speed profile and t is stretched by 1/time_scale, so the wire velocities shrink by the
    # same factor; to_message differentiates them over t, so the accelerations shrink by its square. Only
    # this copy is scaled: the report stays on the profile, and slow mode counts the same junctions as stops
    # as full speed does.
    return to_message(trajs[0].joint_names, positions, t, v * _time_scale(prof)), info


def hold_at_start(traj, hold_s):
    """`traj` standing still `hold_s` at its first point before it moves:
    a copy of point 0 at point 0's own time, and every point after it
    `hold_s` later. Point 0 is at rest (retime_group's profiles start
    there): the arm holds it, then flies the profile as it was timed.
    Positions are never touched."""
    hold_s = float(hold_s)
    pts = list(traj.points)
    if hold_s <= 0.0 or not pts:
        return traj
    out = JointTrajectory()
    out.joint_names = list(traj.joint_names)
    t0 = secs(pts[0].time_from_start)
    first = JointTrajectoryPoint()
    first.positions = list(pts[0].positions)
    first.velocities = [0.0] * len(first.positions)
    first.accelerations = [0.0] * len(first.positions)
    set_stamp(first.time_from_start, t0)
    out.points.append(first)
    for p in pts:
        q = JointTrajectoryPoint()
        q.positions = list(p.positions)
        q.velocities = list(p.velocities)
        q.accelerations = list(p.accelerations)
        set_stamp(q.time_from_start, secs(p.time_from_start) + hold_s)
        out.points.append(q)
    return out


def positions_to_traj(joint_names, positions):
    """A bare position path as a JointTrajectory (times are placeholders —
    retime_group reads positions only)."""
    msg = JointTrajectory()
    msg.joint_names = list(joint_names)
    for k, q in enumerate(positions):
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q]
        pt.velocities = [0.0] * len(q)
        pt.accelerations = [0.0] * len(q)
        set_stamp(pt.time_from_start, (k + 1) * 0.02)
        msg.points.append(pt)
    return msg


def reverse_tail(traj, progress, live, arc_rad, min_ds=2e-4):
    """The executed tail of a descent, reversed, starting at `live`.

    A guard trip leaves the arm pressed against what it touched. The way
    out that needs no planner and no new collision check is the path it
    just flew, reversed — it was validated for this world and it leads
    directly away from the contact.

    The walk back starts at the sample NEAREST the live stop, never at
    the deepest planned one: the arm stopped short of that, and stepping
    "back" to it would drive INTO the contact (the 2026-09-02 re-press).
    `live` is then the first point, which is also what the executor's
    start gate wants. Returns None when there is nothing to reverse.
    """
    pts = list(traj.points)
    if len(pts) < 2:
        return None
    total = secs(pts[-1].time_from_start)
    cut = total * max(0.0, min(1.0, float(progress)))
    done = [p for p in pts if secs(p.time_from_start) <= cut]
    # cancel latency carries the arm past the last fully elapsed point
    if len(done) < len(pts):
        done.append(pts[len(done)])
    if len(done) < 2:
        return None
    from box_opening.runtime.branches import on_branch

    q = np.asarray([[float(v) for v in p.positions] for p in done])
    live = np.asarray(on_branch(live, q[-1]), dtype=float)  # (forward_tail)
    i = int(np.argmin(np.linalg.norm(q - live[None, :], axis=1)))
    out, arc = [q[i]], 0.0
    for k in range(i, 0, -1):
        arc += float(np.linalg.norm(q[k] - q[k - 1]))
        out.append(q[k - 1])
        if arc >= arc_rad:
            break
    if len(out) < 2:
        return None
    out = np.asarray(out)
    if np.linalg.norm(out[0] - live) > min_ds:
        out = np.vstack([live, out])  # the stop itself is the first point
    else:
        out[0] = live
    return out


def forward_tail(traj, live, arc_rad, min_ds=2e-4):
    """The UNEXECUTED continuation of a stopped descent: from the sample
    nearest `live` onward, until arc_rad of joint path is covered,
    starting at `live`.

    A guard stopped the arm partway down a planned, collision-checked
    stroke; the rest of that stroke is a validated path straight on
    through the contact. Cutting the push from it needs no planner call
    while the fingers sit on the button. Returns None when less than half
    the asked arc remains (the caller then plans the push instead).
    """
    from box_opening.runtime.branches import on_branch

    pts = list(traj.points)
    if len(pts) < 2:
        return None
    q = np.asarray([[float(v) for v in p.positions] for p in pts])
    # the reading is wrapped into (-pi, pi], the path is on the planner's
    # branch: a continuous joint past +/-pi would read 2*pi from its own path
    live = np.asarray(on_branch(live, q[0]), dtype=float)
    i = int(np.argmin(np.linalg.norm(q - live[None, :], axis=1)))
    out, arc = [q[i]], 0.0
    for k in range(i, len(q) - 1):
        arc += float(np.linalg.norm(q[k + 1] - q[k]))
        out.append(q[k + 1])
        if arc >= arc_rad:
            break
    if arc < 0.5 * arc_rad or len(out) < 2:
        return None
    out = np.asarray(out)
    if np.linalg.norm(out[0] - live) > min_ds:
        out = np.vstack([live, out])
    else:
        out[0] = live
    return out


def check_like_executor(msg, vmax, continuity_slack=3.0):
    """The gates the old planner-side executor applied: velocity limits,
    monotonic time, per-interval continuity. The kinova-gen3-ros2 driver
    applies none of them, so runtime/driver.py runs these in front of every
    goal. Returns a list of problems (empty = go)."""
    pos = np.asarray([[float(x) for x in p.positions] for p in msg.points])
    vel = np.asarray([[float(x) for x in p.velocities] for p in msg.points])
    t = np.asarray([secs(p.time_from_start) for p in msg.points])
    vmax = np.asarray(vmax, dtype=float)
    problems = []
    if (np.abs(vel).max(axis=0) > vmax * 1.01).any():
        problems.append("velocity exceeds limit")
    dts = np.diff(t, prepend=0.0)
    if (dts <= 0).any():
        problems.append("non-monotonic time_from_start")
    else:
        steps = np.abs(np.diff(pos, axis=0))
        if (steps > continuity_slack * vmax[None, :] * dts[1:, None]).any():
            problems.append("discontinuity")
    return problems
