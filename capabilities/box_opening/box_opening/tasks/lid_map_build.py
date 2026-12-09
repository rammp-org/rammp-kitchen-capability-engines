"""Build a lid map (tasks/lid_map): the lid's carry from one holding pose to over every spot of a grid on the counter.

At each spot the carry is planned as a run plans it (reach_lid_off.plan_carry: the planner's path in its own world,
which holds neither the box nor the table; the arm's own walk where the planner refuses its start or goal; held out
of the chair and its user by the body check; its set-down's lines solved at the spot), the hand straight down,
turned by the first of --yaw-deg that plans. Only the carry's joint path is kept: a run makes the set-down's lines
from its hover again, down to the table it measures. No box is on the table here: the box is put out of the arm's
way, and every run asks the stored carry of its own box before it flies (lid_low_over_box). Nothing moves: this
plans with the planner up and the arm driver's state, and never sends a motion (no --execute).

Writes <out>/map.npz (x, y, ok, q0 = the holding pose, table_z, step, yaw, why) and <out>/plans/<i>.json.xz. Copy
<out> to <state_dir>/maps/<name> on the robot, set the engine's lid_map to <name> and lid_hold_deg to the holding
pose. In the box_opening image, on the robot, with the planner running:

  lid_map_build --out /state/maps/lid_counter --table-z 0.183 \\
      --hold-deg 30 -100 -180 -120 0 -60 -15 --x 0.40 1.20 --y -0.70 0.60 --step 0.03
"""

import math
import sys
import time
from pathlib import Path

import numpy as np

from box_opening.models.container import ContainerPose
from box_opening.tasks import cli_common
from box_opening.tasks import lid_map as lm

# where the box is put for the build: far behind the arm, out of every carry's way (the planner's world never holds
# it; it sets only the height the carry's hover clears, the box's top on this table)
BOX_AWAY_XY = (-5.0, 0.0)


def main(argv=None):
    from dataclasses import replace

    from box_opening import LOGGER as log
    from box_opening.runtime import fingers
    from box_opening.tasks import reach_lid_off as rlo
    from box_opening.tasks.press_demo import load_press_demo

    ap = cli_common.make_parser(__doc__)
    ap.add_argument("--out", required=True, help="the map's directory (made; an existing map there is refused)")
    ap.add_argument("--table-z", type=float, required=True, help="the counter's top (m, the arm's frame)")
    ap.add_argument("--hold-deg", type=float, nargs=7, required=True, help="the holding pose's joints (deg)")
    ap.add_argument("--x", type=float, nargs=2, default=[0.40, 1.20], help="the grid's x range (m)")
    ap.add_argument("--y", type=float, nargs=2, default=[-0.70, 0.60], help="the grid's y range (m)")
    ap.add_argument("--step", type=float, default=0.03, help="the grid's step (m)")
    ap.add_argument(
        "--yaw-deg",
        type=float,
        nargs="+",
        default=[0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0],
        help="the set-down's yaws tried at each spot, in order (deg); the first whose carry plans is kept",
    )
    args = ap.parse_args(argv)
    if args.execute:
        sys.exit("lid_map_build moves nothing: no --execute")
    out = Path(args.out)
    if (out / "map.npz").exists():
        sys.exit(f"lid_map_build: {out} holds a map already: give a new --out")
    (out / "plans").mkdir(parents=True, exist_ok=True)

    ctx, _runner = cli_common.build_ctx(args)
    cfg = load_press_demo(args.container or cli_common.default_container_yaml())
    cfg = replace(cfg, grip_band=tuple(round(v, 3) for v in fingers.scaled_band(cfg.grip_band)))
    ctx.cpose = ContainerPose((BOX_AWAY_XY[0], BOX_AWAY_XY[1], float(args.table_z)), 0.0)
    hold = [math.radians(v) for v in args.hold_deg]
    xs = np.round(np.arange(args.x[0], args.x[1] + 1e-9, args.step), 4)
    ys = np.round(np.arange(args.y[0], args.y[1] + 1e-9, args.step), 4)
    spots = [(float(x), float(y)) for x in xs for y in ys]
    ok = np.zeros(len(spots), bool)
    yaw = np.zeros(len(spots))
    why = np.full(len(spots), "", dtype=object)
    t0 = time.monotonic()
    for i, (x, y) in enumerate(spots):
        tried = []
        for yd in args.yaw_deg:
            drop = ContainerPose((x, y, float(args.table_z)), math.radians(yd))
            try:
                carry, refusal = rlo.plan_carry(ctx, cfg, hold, drop)
            except RuntimeError as e:
                carry, refusal = None, str(e)
            if carry is None:
                tried.append(f"{yd:+.0f} deg: {refusal}")
                continue
            leg = carry.legs[0]
            pts = [list(p.positions) for p in leg.traj.points]
            quat, contact, hover = rlo.setdown_poses(ctx, drop)
            lm.save_plan(out, i, leg.traj.joint_names, pts, quat, hover, contact)
            ok[i], yaw[i] = True, math.radians(yd)
            break
        else:
            why[i] = (" | ".join(tried))[:600]
        if (i + 1) % 50 == 0 or i + 1 == len(spots):
            log.info(f"[lid_map_build] {i + 1}/{len(spots)} spots, {int(ok.sum())} plan, {time.monotonic() - t0:.0f} s")
    np.savez(
        out / "map.npz",
        x=np.array([s[0] for s in spots]),
        y=np.array([s[1] for s in spots]),
        ok=ok,
        q0=np.array(hold),
        table_z=float(args.table_z),
        step=float(args.step),
        yaw=yaw,
        why=why.astype(str),
    )
    log.info(f"[lid_map_build] {out}: {int(ok.sum())} of {len(spots)} spots plan, {time.monotonic() - t0:.0f} s")
    return 0 if ok.any() else 1


if __name__ == "__main__":
    sys.exit(main())
