"""Build a lid map (tasks/lid_map): the lid's carry from one holding pose to over every spot of a counter the arm
reaches. Offline: the arm's own model, the chair and its user from the robot's config; no ROS, no planner, no robot.

At each spot of the grid the arm's postures over it are found (the hand straight down; one pose of the seven-joint
arm is a family of them, the elbow swinging round, followed along its whole length), and the carry to the nearest of
them that flies is kept: the tool in a straight line, or round the arm's base, from the holding pose to the carry's
height over the spot, the lid level all the way, the elbow moving from the one posture to the other. A carry flies
where every step is small, every joint keeps off its limits, the arm keeps out of the chair and its user, the runner's
own gate (guards.sanity_violations) passes it, and the set-down's lines solve at its end for a table up to 3 cm
(reach_lid_off.LID_MAP_TABLE_TOL_M, what a run allows) over and under this one.

The carry's height is the hover a run's own carries have over this counter (reach_lid_off.setdown_poses): the lid over
the container's top, the container standing on it.

  lid_map_build --urdf robot.urdf --body-layers robot/curobo/planner.yaml --rest-pose robot/arm_presets.yaml \\
      --table-z 0.183 --hold-deg -47.32 -26.05 -168.79 -76.21 22.65 -102.93 64.19 --out config/lid_maps/<name>
"""

import argparse
import math
import sys
import time
from multiprocessing import Pool

import numpy as np

STEP_M, STEP_RAD = 0.01, 0.04  # a carry's points, no further apart (the tool; any joint)
JUMP_RAD = 0.10  # ... and no joint further than this between two of them: past it, a singularity
ROOM_RAD = 0.05  # every joint off its limits along a carry
END_ROOM_RAD = 0.10  # ... and at its end, where the way home is planned from (the planner's own limit margin)
LEVEL_DEG = 0.6  # the hand no further off straight down along a carry
SEEDS = 40  # postures looked for from this many random joints a spot ...
TRACE_RAD, TRACE_STEPS = 0.14, 60  # ... each followed along its family in steps of this
APART_RAD = 0.25  # two postures tried at a spot differ by this in some joint
POSTURES = 8  # tried at a spot, the nearest the holding pose first

G = {}


def _turn(q):
    return (np.asarray(q, float) + math.pi) % (2 * math.pi) - math.pi


def _init(args):
    from box_opening.models.container import ContainerPose
    from box_opening.runtime import approach
    from box_opening.tasks import cli_common, reach_probe

    container = args["container"] or cli_common.default_container_yaml()
    ctx, _cfg = reach_probe.setup(args["urdf"], args["root"], args["body_layers"], container, args["rest_pose"])
    # the container stands on the counter; where, says nothing here (a run asks every carry of its own)
    ctx.cpose = ContainerPose((-5.0, 0.0, args["table_z"]), 0.0)
    G.update(ctx=ctx, chain=approach._chain(), table_z=args["table_z"], hold=np.radians(args["hold_deg"]))


def _over(x, y):
    """(attitude quat, its matrix, where the lid meets the table, the carry's end over it) at spot (x, y)."""
    from box_opening.models.container import ContainerPose
    from box_opening.perception.d405 import quat_to_mat
    from box_opening.tasks import reach_lid_off as rlo

    quat, contact, hover = rlo.setdown_poses(G["ctx"], ContainerPose((x, y, G["table_z"]), 0.0))
    return quat, np.asarray(quat_to_mat(*quat), float), contact, np.asarray(hover, float)


def _family(chain, q, xyz, R):
    """The postures of posture `q`'s family with the tool at (xyz, R): along the arm's self-motion, both ways."""
    out = []
    for sign in (1.0, -1.0):
        p, last = np.asarray(q, float), None
        for _ in range(TRACE_STEPS):
            n = np.linalg.svd(chain._fk_jac(p)[2])[2][-1]
            n = n * sign if last is None else (n if float(n @ last) > 0 else -n)
            p2 = chain.solve_pose(p + TRACE_RAD * n, xyz, R)
            if p2 is None or not chain.within_limits(p2, 0.03) or float(np.abs(p2 - p).max()) > 0.3:
                break
            p, last = np.asarray(p2, float), n
            out.append(_turn(p))
    return out


def postures(chain, hold, xyz, R, seed):
    """The arm's postures with the tool at (xyz, R), clear of every limit and of the chair and its user, the nearest
    `hold` first, no two alike."""
    lo = np.array([-math.pi if lim[0] is None else lim[0] for lim in chain.limits])
    hi = np.array([math.pi if lim[1] is None else lim[1] for lim in chain.limits])
    rng = np.random.default_rng(seed)
    found = []
    for q in [hold] + [rng.uniform(lo, hi) for _ in range(SEEDS)]:
        q = chain.solve_pose(q, xyz, R)
        if q is None:
            continue
        q = _turn(q)
        if not chain.within_limits(q, 0.03) or any(np.abs(_turn(q - o)).max() < TRACE_RAD for o in found):
            continue
        found += [q, *_family(chain, q, xyz, R)]
    found = [q for q in found if chain.within_limits(q, END_ROOM_RAD)]
    found.sort(key=lambda q: float(np.abs(_turn(q - hold)).max()))
    out = []
    for q in found:
        if any(np.abs(_turn(q - o)).max() < APART_RAD for o in out):
            continue
        if chain.body_refusal([list(q)], start_exempt=False) is None:
            out.append(q)
        if len(out) >= POSTURES:
            break
    return out


def carry_path(chain, q0, q1, around, pull):
    """Joint points from posture `q0` to `q1` (the turn of each joint nearest q0's), the hand's attitude held between
    theirs and the tool in a straight line, or (`around`) its bearing and distance from the arm's base in one; each
    point solved from the joint line between the two, or (`pull`) from the last point moved toward q1. None where
    there is no such path."""
    from box_opening.runtime import kinematics as kin

    q0 = np.asarray(q0, float)
    q1 = q0 + _turn(np.asarray(q1, float) - q0)
    (R0, t0), (R1, t1) = chain.fk(q0), chain.fk(q1)
    R0, t0, t1 = np.asarray(R0, float), np.asarray(t0, float), np.asarray(t1, float)
    w = kin.rotvec(np.asarray(R1, float) @ R0.T)
    angle = float(np.linalg.norm(w))
    axis = w / angle if angle > 1e-6 else np.array([0.0, 0.0, 1.0])
    r0, r1 = math.hypot(*t0[:2]), math.hypot(*t1[:2])
    b0, b1 = math.atan2(t0[1], t0[0]), math.atan2(t1[1], t1[0])
    length = (
        math.hypot(math.hypot(r1 - r0, (b1 - b0) * max(r0, r1)), t1[2] - t0[2]) if around else np.linalg.norm(t1 - t0)
    )
    n = max(2, math.ceil(max(float(length) / STEP_M, float(np.abs(q1 - q0).max()) / STEP_RAD)))
    pts = [q0]
    for k in range(1, n + 1):
        f = k / n
        t = t0 + f * (t1 - t0)
        if around:
            r, b = r0 + f * (r1 - r0), b0 + f * (b1 - b0)
            t = np.array([r * math.cos(b), r * math.sin(b), t[2]])
        seed = pts[-1] + (q1 - pts[-1]) / (n - k + 1) if pull else q0 + f * (q1 - q0)
        q = q1 if k == n else chain.solve_pose(seed, t, kin._axis_rot(axis, angle * f) @ R0)
        if q is None or float(np.abs(q - pts[-1]).max()) > JUMP_RAD or not chain.within_limits(q, ROOM_RAD):
            return None
        pts.append(np.asarray(q, float))
    return pts


def carry_refusal(chain, pts):
    """Why the joint path `pts` is no carry, or None."""
    from box_opening.runtime.guards import sanity_violations
    from box_opening.runtime.retime import positions_to_traj
    from box_opening.tasks import reach_lid_off as rlo
    from box_opening.tasks import reach_probe

    down = math.cos(math.radians(LEVEL_DEG))
    if any(-float(np.asarray(chain.fk(q)[0])[2, 2]) < down for q in pts):
        return "the lid tilts on the way"
    rows = [[float(v) for v in q] for q in pts]
    bad = sanity_violations(positions_to_traj(reach_probe.NAMES, rows), rlo.SANITY_MARGIN_RAD)
    if bad:
        return "it swings wide"
    return None if chain.body_refusal(rows, start_exempt=False) is None else "it enters the chair or its user"


def setdown_solves(chain, q, x, y, contact, quat):
    from box_opening.tasks import depth_press as dp
    from box_opening.tasks import reach_lid_off as rlo

    for off in (-rlo.LID_MAP_TABLE_TOL_M, 0.0, rlo.LID_MAP_TABLE_TOL_M):
        pts, _why = chain.straight_line(list(q), [x, y, contact[2] + off - rlo.SETDOWN_PAST_M], quat)
        if pts is None or dp.line_refusal(chain, pts) is not None:
            return False
    return True


def spot_carry(job):
    """(i, the joint points of spot i's carry, the tool at each) or (i, None, None)."""
    i, x, y = job
    chain, hold = G["chain"], G["hold"]
    quat, R, contact, end = _over(x, y)
    best = None
    for q in postures(chain, hold, end, R, i):
        if not setdown_solves(chain, q, x, y, contact, quat):
            continue
        for around, pull in ((False, False), (True, False), (False, True), (True, True)):
            pts = carry_path(chain, hold, q, around, pull)
            if pts is None or carry_refusal(chain, pts) is not None:
                continue
            turned = float(np.abs(np.diff(np.array(pts), axis=0)).max(axis=1).sum())
            if best is None or turned < best[0]:
                best = (turned, pts)
        if best is not None:
            break
    if best is None:
        return i, None, None
    return i, np.array(best[1]), np.array([chain.fk(q)[1] for q in best[1]], float)


def main(argv=None):
    from box_opening.tasks import lid_map

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urdf", required=True, help="the robot's arm, as /arm/robot_description has it")
    ap.add_argument("--root", default="arm_mount", help="the frame the run plans in")
    ap.add_argument("--body-layers", required=True, help="the planner config with the chair and its user")
    ap.add_argument("--rest-pose", required=True, help="the arm driver's presets (presets.home)")
    ap.add_argument("--container", default=None, help="the container's config (default: the run's)")
    ap.add_argument("--table-z", type=float, required=True, help="the counter's top (m)")
    ap.add_argument("--hold-deg", type=float, nargs=7, required=True, help="the holding pose's joints (deg)")
    ap.add_argument("--x", type=float, nargs=2, default=[0.28, 0.80])
    ap.add_argument("--y", type=float, nargs=2, default=[-0.70, 0.70])
    ap.add_argument("--step", type=float, default=0.02, help="the grid's step (m)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True, help="the map's directory")
    args = vars(ap.parse_args(argv))
    t0 = time.monotonic()
    _init(args)
    chain, hold = G["chain"], G["hold"]
    why = chain.body_refusal([list(hold)], start_exempt=False)
    if why is None and not chain.within_limits(hold, END_ROOM_RAD):
        why = "a joint is on its limit"
    if why is None and -float(np.asarray(chain.fk(hold)[0])[2, 2]) < math.cos(math.radians(LEVEL_DEG)):
        why = "the hand is not straight down"
    if why is not None:
        sys.exit("lid_map_build: no holding pose: %s" % why)
    xs = np.arange(args["x"][0], args["x"][1] + 1e-9, args["step"])
    ys = np.arange(args["y"][0], args["y"][1] + 1e-9, args["step"])
    spots = [(round(float(x), 4), round(float(y), 4)) for x in xs for y in ys]
    paths, tools = [None] * len(spots), [None] * len(spots)
    with Pool(args["workers"], _init, (args,)) as pool:
        for k, (i, pts, tool) in enumerate(
            pool.imap_unordered(spot_carry, [(i, x, y) for i, (x, y) in enumerate(spots)], chunksize=4)
        ):
            paths[i], tools[i] = pts, tool
            if (k + 1) % 200 == 0 or k + 1 == len(spots):
                got = sum(p is not None for p in paths)
                text = "%d/%d spots, %d with a carry, %.0f s\n"
                sys.stdout.write(text % (k + 1, len(spots), got, time.monotonic() - t0))
                sys.stdout.flush()
    if not any(p is not None for p in paths):
        sys.exit("lid_map_build: no spot has a carry")
    quats = [_over(x, y)[0] for x, y in spots]
    xy = np.array(spots)
    lid_map.save(
        args["out"], xy[:, 0], xy[:, 1], hold, args["table_z"], args["step"], np.zeros(len(spots)), quats, paths, tools
    )
    lid_map.load(args["out"])  # what a run will ask of it
    return 0


if __name__ == "__main__":
    sys.exit(main())
