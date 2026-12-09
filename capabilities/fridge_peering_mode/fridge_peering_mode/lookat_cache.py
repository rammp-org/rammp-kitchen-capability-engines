"""The guarded look-at's trajectory, kept on the node for the next run and re-verified against that
run's world before it is sent again (robot log 12-09: each look-at from home spent goal ranking
0.47 s and cuRobo 0.58 s on the same trajectory it planned the run before).

    Entry     what a guarded, levelled look-at went with (arm_views._scan_lookat): its plan as
              executed (t, q, qd; q[0] is its start), the target, the camera's position before it,
              the candidate chosen (index into poses.lookat_candidates), the fridge's boxes it was
              planned among, the tool's clearance to them along the path (Level.clearance), the
              speed it ran at, the goals ranked and the one chosen (base_follow's re-look reads
              them), and how long the full plan took.
    why_not   '' when the entry is still this look-at, else why not, cheapest first:
                start   the arm within min(lookat_home_tol_deg, move_guard.START_TOL_RAD) of the
                        plan's first point on every joint (as a cached plan is sent elsewhere:
                        GuardedArm.go_to_joint_config, routes): the plan is sent as it is, with
                        nothing before it;
                speed   the same speed scale (the levelled J7 speed was checked at it), and no
                        joint turning more than lookat_max_joint_deg;
                view    the target and the camera's start each within lookat_cache_tol_m of the
                        cached ones, and the plan's end camera (Level.cameras, on this run's TF)
                        within lookat_cache_tol_m of this run's candidate k with its optical axis
                        within lookat_cache_tol_deg of the target: the same view;
                boxes   every fridge box (obstacles.fridge_boxes on this run's front) the same, its
                        corners moved at most lookat_cache_tol_m (< cuRobo's world_padding, 2 cm,
                        which the planner grew the old boxes by: the arm's spheres it kept out of
                        an old padded box are out of the new box), so cuRobo's whole-arm check of
                        the plan still holds;
                tool    the tool's cylinder round J7 (Level.clearance, the check level.py and
                        _guarded make on paths cuRobo did not plan) no nearer any of this run's
                        boxes than level.CLEAR_M, or than it was when the plan was made.
    The move guard's whole-path body check is the caller's (the session's guard):
    MoveGuard.measure(q, remember=True), so the check at send is that one, logged.

A failed check: the full look-at (ranking, cuRobo, the guard's preview), as without a cache.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import kin
from . import level as lvl
from .body_layers import densify

TOL_M = 0.01  # lookat_cache_tol_m's default
TOL_DEG = 2.0  # lookat_cache_tol_deg's default
MAX_TOL_M = 0.02  # cuRobo's world_padding: a box moved further is not covered by its old check


@dataclass
class Entry:
    plan: object  # as executed: t, q, qd; q[0] its start
    target: np.ndarray  # the look-at's target (arm_mount)
    p_start: np.ndarray  # the camera's position before it
    k: int  # the candidate it went to (poses.lookat_candidates' index)
    boxes: list  # obstacles.fridge_boxes it was planned among
    clearance_m: float  # the tool's least distance to them along the path (Level.clearance)
    speed_scale: float
    chosen: object = None  # arm_views.lookat_chosen (level.Goal)
    ranked: list = field(default_factory=list)  # arm_views.lookat_ranked
    plan_s: float = 0.0  # what the full plan took (s)
    uses: int = 0  # runs it was sent again


class Cache:
    """The node's one entry (it outlives the action); `entry` None: nothing kept."""

    def __init__(self):
        self.entry = None

    def clear(self) -> None:
        self.entry = None


def _corners(box) -> np.ndarray:
    R = kin.rot_xyz(np.radians(np.asarray(box["rpy_deg"], dtype=float)))
    half = 0.5 * np.asarray(box["dims"], dtype=float)
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    return np.asarray(box["position"], dtype=float) + (signs * half) @ R.T


def boxes_moved(old, new) -> tuple[float, str]:
    """(the furthest any corner of a box moved (m), that box's name); (inf, why) when the boxes are
    not the same set."""
    old, new = list(old), list(new)
    if [b["name"] for b in old] != [b["name"] for b in new]:
        return math.inf, "not the same boxes"
    worst, name = 0.0, ""
    for a, b in zip(old, new, strict=True):
        d = float(np.max(np.linalg.norm(_corners(a) - _corners(b), axis=1)))
        if d > worst:
            worst, name = d, str(b["name"])
    return worst, name


@dataclass
class Verdict:
    why: str  # '' when the entry may be sent
    notes: str = ""  # what was measured (the log line)
    dense: np.ndarray | None = None  # the path as checked (densified)


def why_not_start(e: Entry, q_now, speed_scale, max_joint, joint_tol) -> str:
    """The checks needing no fridge front (start, speed; lookat_early.py sends on them alone, the
    front's SAM 3 still working): '' or why not."""
    q = np.asarray(e.plan.q, dtype=float)
    if q.ndim != 2 or len(q) < 2:
        return "no path kept"
    off = float(np.max(np.abs(np.asarray(q_now, dtype=float) - q[0])))
    if off > joint_tol:
        return (
            f"the arm is {math.degrees(off):.1f} deg from its start on a joint (at most "
            f"{math.degrees(joint_tol):.1f})"
        )
    if abs(float(speed_scale) - e.speed_scale) > 1e-9:
        return f"the speed scale is {speed_scale:.3f}, it ran at {e.speed_scale:.3f}"
    turn = float(np.max(np.abs(q - q[0])))
    if turn > max_joint:
        return f"a joint turns {math.degrees(turn):.0f} deg, more than lookat_max_joint_deg"
    return ""


def run_scale(plan, joint_speed: float, base: float) -> tuple[float, float]:
    """(the speed scale the look-at's move runs at, its largest joint's planned peak (rad/s)): the
    peak at joint_speed (lookat_joint_speed_rad_s; at most the driver's 1.0, the plan's own
    limits), else (0, or one point) `base`, lookat_speed's."""
    q, t = np.asarray(plan.q, dtype=float), np.asarray(plan.t, dtype=float)
    if joint_speed <= 0.0 or len(t) < 2:
        return base, 0.0
    peak = float(np.max(np.abs(np.diff(q, axis=0)) / np.maximum(np.diff(t), 1e-6)[:, None]))
    return min(1.0, joint_speed / max(peak, 1e-6)), peak


def why_not(e: Entry, lv, q_now, target, p_start, cands, boxes, speed_scale, max_joint,
            joint_tol, tol_m, tol_rad) -> Verdict:  # fmt: skip
    """See the module's note. `lv` this run's level.Level; `cands` this run's candidates."""
    q = np.asarray(e.plan.q, dtype=float)
    why = why_not_start(e, q_now, speed_scale, max_joint, joint_tol)
    if why:
        return Verdict(why)
    off = float(np.max(np.abs(np.asarray(q_now, dtype=float) - q[0])))
    d_t = float(np.linalg.norm(np.asarray(target, dtype=float) - e.target))
    if d_t > tol_m:
        return Verdict(f"the target moved {d_t * 100:.1f} cm (at most {tol_m * 100:.1f})")
    d_p = float(np.linalg.norm(np.asarray(p_start, dtype=float) - e.p_start))
    if d_p > tol_m:
        return Verdict(f"the camera starts {d_p * 100:.1f} cm off (at most {tol_m * 100:.1f})")
    if not 0 <= e.k < len(cands):
        return Verdict(f"no candidate {e.k} now ({len(cands)})")
    T_end = lv.cameras(q[-1:])[0]
    p_end, axis = T_end[:3, 3], T_end[:3, 2]
    d_c = float(np.linalg.norm(p_end - np.asarray(cands[e.k], dtype=float)))
    if d_c > tol_m:
        return Verdict(
            f"its end camera is {d_c * 100:.1f} cm from candidate {e.k} (at most "
            f"{tol_m * 100:.1f})"
        )
    look = np.asarray(target, dtype=float) - p_end
    cos = float(axis @ look) / max(float(np.linalg.norm(axis) * np.linalg.norm(look)), 1e-12)
    ang = math.acos(max(-1.0, min(1.0, cos)))
    if ang > tol_rad:
        return Verdict(
            f"its end camera looks {math.degrees(ang):.1f} deg off the target (at most "
            f"{math.degrees(tol_rad):.1f})"
        )
    moved, which = boxes_moved(e.boxes, boxes)
    if moved > tol_m:
        what = which if math.isinf(moved) else f"{which} moved {moved * 100:.1f} cm"
        return Verdict(f"the fridge's boxes changed ({what}; at most {tol_m * 100:.1f})")
    dense = densify(q)
    clear, near = lv.clearance(dense, boxes)
    if clear < min(lvl.CLEAR_M, e.clearance_m):
        return Verdict(
            f"the tool comes {clear * 100:.1f} cm from {near} (needs "
            f"{min(lvl.CLEAR_M, e.clearance_m) * 100:.1f})"
        )
    notes = (
        f"start {math.degrees(off):.2f} deg off, target {d_t * 1000:.0f} mm, camera "
        f"{d_p * 1000:.0f} mm, end camera {d_c * 1000:.0f} mm from candidate {e.k} and "
        f"{math.degrees(ang):.1f} deg off the target, the fridge's boxes within "
        f"{moved * 1000:.0f} mm, the tool {clear * 100:.1f} cm clear of them over {len(dense)} "
        f"points"
    )
    return Verdict("", notes, dense)
