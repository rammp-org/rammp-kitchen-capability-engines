"""The can's pre-grasp search, run in a child Python by shelf_grab.presolve_pres (a GIL of its
own: in the node #142's least_squares IK took 44-47 s, docs/shelf_view.md "Grab"; #160 solves
all seeds in one batch).

For each of #142's pre-grasp stand-offs: every IK solution its nearest_pre would consider (the same
seeds round the arm's joints, J2 at most PRE_J2_MAX_DEG, within PRE_MAX_CHANGE_DEG), nearest first,
kept only when cuRobo would take it as a goal: the arm's and the open gripper's collision spheres
(cuRobo's own, SPHERES) at least `clear_m` (shelf_grab.PRE_CLEAR_M: cuRobo's own goal test, its
world_padding, + 10 mm) off cuRobo's boxes (the fridge, the cabinet, the door and the shelves as
pushed, shelf_grab.shelf_boxes moved grab_curobo_shelf_clear_m). Then #142's push and raise as
joint paths (route_check's local IK, as streamed), their spheres clear of the true-size boxes, and
the wrist and elbow along them. The twin's GRAPH_FAILs on goals #142's IK chose blind: cp2
right_wall 65 mm, cp3 41 mm, cp4 shelf_under 10 mm.

Pure but for its imports of grab_container (PR #142): main() is the child's entry.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from . import kin
from .gripper_hulls import HULLS

# cuRobo's collision spheres (link frame x, y, z, radius; m) for gen3 + Robotiq 2F-85, the gripper
# locked open: RAMMP-CuRobo core/rammp_curobo/configs/robot_gen3_2f85.yaml at 516e814, with its
# collision_sphere_buffer. A copy: regenerate when that file changes
SPHERE_BUFFER_M = 0.005
SPHERES = {
    "arm_base_link": (
        (0, 0, 0.065, 0.075),
        (0, 0, 0.125, 0.065),
    ),
    "arm_shoulder_link": (
        (0, 0, -0.04, 0.07),
        (0, 0, -0.1, 0.072),
        (0, 0, -0.16, 0.062),
    ),
    "arm_half_arm_1_link": (
        (0, 0, 0, 0.062),
        (0, -0.06, 0, 0.062),
        (0, -0.12, 0, 0.062),
        (0, -0.17, 0, 0.06),
    ),
    "arm_half_arm_2_link": (
        (0, 0, 0, 0.058),
        (0, 0, -0.07, 0.056),
        (0, 0, -0.15, 0.056),
        (0, 0, -0.21, 0.056),
    ),
    "arm_forearm_link": (
        (0, 0, 0, 0.06),
        (0, -0.06, 0, 0.058),
        (0, -0.12, 0, 0.058),
        (0, -0.17, 0, 0.055),
    ),
    "arm_spherical_wrist_1_link": (
        (0, 0, 0, 0.06),
        (0, 0, -0.085, 0.06),
    ),
    "arm_spherical_wrist_2_link": (
        (0, 0, 0, 0.055),
        (0, -0.085, 0, 0.055),
    ),
    "arm_bracelet_link": (
        (0, 0, -0.045, 0.045),
        (0, -0.05, -0.045, 0.045),
        (0.045, 0, -0.05, 0.036),
    ),
    "arm_robotiq_85_base_link": (
        (0, 0, 0.04, 0.04),
        (0, 0, 0.055, 0.042),
        (3.2e-05, 0.04, 0.06, 0.032),
        (-3.2e-05, -0.04, 0.06, 0.032),
        (-0.04, 3.2e-05, 0.06, 0.032),
        (0.04, -3.2e-05, 0.06, 0.032),
        (0, 0, 0.078, 0.035),
        (3.6e-05, 0.045, 0.1, 0.026),
        (-3.6e-05, -0.045, 0.1, 0.026),
        (-0.045, 3.6e-05, 0.1, 0.026),
        (0.045, -3.6e-05, 0.1, 0.026),
        (3.6e-05, 0.045, 0.13, 0.022),
        (-3.6e-05, -0.045, 0.13, 0.022),
        (-0.045, 3.6e-05, 0.13, 0.022),
        (0.045, -3.6e-05, 0.13, 0.022),
        (3.6e-05, 0.045, 0.145, 0.018),
        (-3.6e-05, -0.045, 0.145, 0.018),
        (-0.045, 3.6e-05, 0.145, 0.018),
        (0.045, -3.6e-05, 0.145, 0.018),
    ),
    "arm_robotiq_85_left_finger_link": ((-0.010026, -4.3e-05, 0.019663, 0.03),),
    "arm_robotiq_85_left_finger_tip_link": ((-0.021578, -3.8e-05, 0.031998, 0.02),),
    "arm_robotiq_85_right_finger_link": ((0.010026, 4.1e-05, 0.019663, 0.03),),
    "arm_robotiq_85_right_finger_tip_link": ((0.021578, 3.7e-05, 0.031998, 0.02),),
}
# The streamed push and raise at true size: the gripper's links as their collision meshes' hulls
# (gripper_hulls: points, radius 0), the arm's as cuRobo's spheres without their buffer. cuRobo's
# spheres put the base link's ring 45 mm out across the jaw, where the housing ends 37 mm out and
# nothing reaches past z 0.09 but the open fingers along it: 47 mm too low over the shelf for a
# can (twin ip1, 59059b8: 21.3 mm against the twin's 68.0; the hulls 68.1)
TRUE_SIZE = {
    **{link: ss for link, ss in SPHERES.items() if "robotiq" not in link},
    **{link: tuple((*p, 0.0) for p in pts) for link, pts in HULLS.items()},
}
DEDUP_RAD = np.radians(3.0)  # two IK solutions closer than this on every joint are one


class LinkFK:
    """Every link's pose in arm_mount from the URDF, the arm's joints from q (arm_joint_1..7), all
    others (the gripper's) at 0: open."""

    def __init__(self, urdf: str):
        root = ET.fromstring(urdf)
        self.joints = []  # in tree order from arm_mount: (parent, child, xyz, R, axis, index)
        by_parent = {}
        for j in root.findall("joint"):
            by_parent.setdefault(j.find("parent").get("link"), []).append(j)
        todo = ["arm_mount"]
        while todo:
            parent = todo.pop()
            for j in by_parent.get(parent, []):
                child = j.find("child").get("link")
                o = j.find("origin")
                xyz = (
                    np.fromstring(o.get("xyz", "0 0 0"), sep=" ") if o is not None else np.zeros(3)
                )
                rpy = (
                    np.fromstring(o.get("rpy", "0 0 0"), sep=" ") if o is not None else np.zeros(3)
                )
                ax = j.find("axis")
                axis = np.fromstring(ax.get("xyz"), sep=" ") if ax is not None else np.zeros(3)
                name = j.get("name")
                index = None
                if j.get("type") != "fixed" and name.startswith("arm_joint_"):
                    index = int(name.removeprefix("arm_joint_")) - 1
                R = Rotation.from_euler("xyz", rpy).as_matrix()
                self.joints.append((parent, child, xyz, R, axis, index))
                todo.append(child)

    def __call__(self, q) -> dict:
        poses = {"arm_mount": (np.zeros(3), np.eye(3))}
        for parent, child, xyz, R, axis, index in self.joints:
            p, Rp = poses[parent]
            Rc = Rp @ R
            if index is not None:
                Rc = Rc @ Rotation.from_rotvec(axis * float(q[index])).as_matrix()
            poses[child] = (p + Rp @ xyz, Rc)
        return poses


class Spheres:
    """cuRobo's spheres in arm_mount at joints q."""

    def __init__(self, urdf: str, spheres=None, buffer=SPHERE_BUFFER_M):
        self.fk = LinkFK(urdf)
        spheres = SPHERES if spheres is None else spheres
        self.links, local, radii = [], [], []
        for link, ss in spheres.items():
            for x, y, z, r in ss:
                self.links.append(link)
                local.append((x, y, z))
                radii.append(r + buffer)
        self.local, self.radii = np.asarray(local, float), np.asarray(radii, float)
        names = np.asarray(self.links)
        self._groups = [(link, np.nonzero(names == link)[0]) for link in dict.fromkeys(self.links)]

    def centres(self, q) -> np.ndarray:
        poses = self.fk(q)
        out = np.empty_like(self.local)
        for link, idx in self._groups:
            p, R = poses[link]
            out[idx] = p + self.local[idx] @ R.T
        return out


def box_distance(box, pts) -> np.ndarray:
    """Signed distance of each point to a set_obstacles box (dict: position, rpy_deg, dims)."""
    R = Rotation.from_euler("xyz", box["rpy_deg"], degrees=True).as_matrix()
    d = np.abs((np.asarray(pts, float) - np.asarray(box["position"], float)) @ R) - (
        np.asarray(box["dims"], float) / 2.0
    )
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    return outside + np.minimum(d.max(axis=1), 0.0)


def clearance(spheres: Spheres, q, boxes) -> tuple:
    """(the smallest sphere-surface distance to any box, 'link vs box') at joints q."""
    c = spheres.centres(q)
    best = (np.inf, "")
    for b in boxes:
        d = box_distance(b, c) - spheres.radii
        i = int(np.argmin(d))
        if d[i] < best[0]:
            best = (float(d[i]), f"{spheres.links[i]} vs {b['name']}")
    return best


def candidates(grasp, model, pre, quat, q_ref, free_j7=True, rng=None) -> list:
    """Every IK solution (joints, largest change rad) for the tool at (pre, quat) that #142's
    ik_near would consider from `q_ref` (its seeds, PRE_LIMIT_DEG, J2 at most PRE_J2_MAX_DEG),
    nearest first, one per DEDUP_RAD; the short way round on the free joints. All seeds solved
    in one batch (#160's _ik_many: one numpy pass per step for all of them)."""
    rng = np.random.default_rng(0) if rng is None else rng
    hi = np.radians(np.asarray(grasp.PRE_LIMIT_DEG, float))
    lo = -hi
    hi = hi.copy()
    hi[1] = min(hi[1], np.radians(float(grasp.PRE_J2_MAX_DEG)))
    q_ref = np.asarray(q_ref, dtype=float)
    seeds = [q_ref]
    n = int(grasp.PRE_SEEDS)
    for k in range(1, n):
        if k < n * 2 // 3:
            seeds.append(q_ref + rng.normal(0.0, 0.6, 7))
        else:
            seeds.append(
                rng.uniform(
                    np.where(np.isfinite(lo), lo, -np.pi), np.where(np.isfinite(hi), hi, np.pi)
                )
            )
    qs, ok = grasp._ik_many(
        model, np.asarray(pre, float), Rotation.from_quat(quat), np.array(seeds), lo, hi
    )
    found = []
    for q in qs[ok]:
        q = q_ref + grasp._wrap(q - q_ref)
        dq = np.abs(q - q_ref)
        change = float(np.max(dq[:6] if free_j7 else dq))
        if all(np.max(np.abs(grasp._wrap(q - f[0]))) > DEDUP_RAD for f in found):
            found.append((q, change))
    return sorted(found, key=lambda f: f[1])


class Gripper:
    """The gripper at true size (TRUE_SIZE: its meshes' hulls, open; `spheres` SPHERES with
    buffer SPHERE_BUFFER_M: as cuRobo sees it) fixed in the tool frame: where it is depends on
    the tool's pose alone, no IK. `tool_fk(q)` -> (position, scipy Rotation), the tool's pose in
    arm_mount (route_check.ToolModel.fk's first two)."""

    def __init__(self, urdf: str, tool_fk, buffer=0.0, links=("robotiq",), spheres=None):
        sp = Spheres(urdf, TRUE_SIZE if spheres is None else spheres, buffer=buffer)
        q0 = np.zeros(7)
        keep = np.array([any(k in link for k in links) for link in sp.links])
        p, rot = tool_fk(q0)[:2]
        R = rot.as_matrix() if hasattr(rot, "as_matrix") else np.asarray(rot)
        self.local = (sp.centres(q0)[keep] - np.asarray(p)) @ R
        self.radii = sp.radii[keep]
        self.links = [link for link, k in zip(sp.links, keep, strict=True) if k]

    def ahead(self, R_tool, direction) -> float:
        """How far (m) the spheres reach past the tool point along `direction` (unit), the tool
        turned R_tool (3 x 3)."""
        d = np.asarray(direction, float)
        return float(np.max(self.local @ np.asarray(R_tool, float).T @ d + self.radii))

    def clearance(self, p_tool, R_tool, boxes) -> tuple:
        """(the smallest sphere-surface distance to any box, 'link vs box') with the tool at
        (p_tool, R_tool: 3 x 3)."""
        c = np.asarray(p_tool, float) + self.local @ np.asarray(R_tool, float).T
        best = (np.inf, "")
        for b in boxes:
            d = box_distance(b, c) - self.radii
            i = int(np.argmin(d))
            if d[i] < best[0]:
                best = (float(d[i]), f"{self.links[i]} vs {b['name']}")
        return best


def _plan(p):
    return [p.t.tolist(), p.q.tolist(), p.qd.tolist()]


def wrist(grasp, route_check, stream, model, q, pre, quat, p_grasp, raise_m, min_elbow, path_ok):
    """#142's push and raise from the pre-grasp q as joint paths (route_check's local IK, timed as
    streamed): J6 along them (0: the wrist singularity), J5 / J7's swing, the manipulability, the
    highest raise (1 cm steps) that keeps |J4| >= min_elbow (J4 = 0: the arm stretched straight).
    `path_ok(qs)`: '' or why the path's joints are refused. {'error': why} when either fails."""
    R = Rotation.from_quat(quat)
    try:
        base_push = getattr(
            grasp, "STREAM_APPROACH_SPEED_MPS", getattr(stream, "SPEED_MPS", 0.02)
        )
        push_speed = getattr(grasp, "STREAM_SPEED_SCALE", 1.0) * float(base_push)
        push = model.follow(
            np.asarray(q),
            stream.FilletPath(np.asarray(pre), None, p_grasp),
            R,
            lambda: None,
            speed=push_speed,
        )
    except route_check.Rejected as e:
        return {"error": f"the push: {e}"}
    why = path_ok(push.q)
    if why:
        return {"error": f"the push: {why}"}
    h, lift, raise_why = float(raise_m), None, ""
    while h > 0.005:
        try:
            got = model.follow(
                push.q[-1],
                stream.FilletPath(p_grasp, None, p_grasp + np.array([0.0, 0.0, h])),
                R,
                lambda: None,
                speed=grasp.STREAM_SPEED_SCALE * grasp.HYBRID_RAISE_SPEED_MPS,
                rot_speed=stream.ROT_SPEED_RADPS,
            )
            why = path_ok(got.q)
            if why:
                raise_why = raise_why or f"the raise: {why}"
            elif np.degrees(np.abs(got.q[:, 3]).min()) >= min_elbow:
                lift = got
                break
        except route_check.Rejected:
            pass
        h = round(h - 0.01, 3)
    if lift is None:
        return {"error": raise_why or "no raise follows from the grasp with the elbow bent"}
    qs = np.vstack([push.q, lift.q])
    j6 = np.degrees(qs[:, 5])
    swing = np.degrees(np.abs(np.diff(qs, axis=0))).sum(axis=0)

    def manip(x):
        _, _, lin, ang = model.fk(x)
        J = np.vstack((lin, ang))
        return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))

    return {
        "j6": [float(j6.min()), float(j6.max())],
        "min_abs_j6": float(np.abs(j6).min()),
        "swing_j5_j7": [float(swing[4]), float(swing[6])],
        "manip_min": float(min(manip(x) for x in qs)),
        "min_abs_j4": float(np.degrees(np.abs(qs[:, 3]).min())),
        "raise_m": h,
        "push": _plan(push),
        "raise": _plan(lift),
    }


def _none_message(grasp, nearest):
    got = "none solved" if nearest is None else f"the nearest {np.degrees(nearest):.0f} deg away"
    return (
        f"approach: no pre-grasp within {grasp.PRE_MAX_CHANGE_DEG:.0f} deg of the view's joints "
        f"({got}) -- HOLDING HERE"
    )


def solve(urdf, targets, q_now, consts, p_grasp, raise_m, min_elbow, scene=None):
    """Per target (pre, quat): without `scene`, #142's nearest_pre as it is: (joints, change,
    wrist) or its Abort's text. With `scene` {"goal_boxes", "path_boxes", "clear_m", "keep"}: up to
    `keep` candidates in all [(joints, change, wrist, (clearance, where))] nearest first, every one
    clear of cuRobo's boxes by clear_m with a push and raise that follow clear of the true ones; or
    why none is (a str; "not needed" once `keep` are found)."""
    from grab_container import grasp, route_check, stream

    for k, v in consts.items():
        setattr(grasp, k, np.asarray(v, dtype=float) if isinstance(v, list) else v)
    model = route_check.ToolModel(urdf)
    p_grasp = np.asarray(p_grasp, dtype=float)
    q_now = np.asarray(q_now, dtype=float)
    out = []
    if scene is None:
        for pre, quat in targets:
            try:
                q, change = grasp.nearest_pre(
                    model, np.asarray(pre), np.asarray(quat), q_now, free_j7=True
                )
            except grasp.Abort as e:
                out.append(str(e))
                continue
            w = wrist(grasp, route_check, stream, model, q, pre, quat, p_grasp, raise_m, min_elbow,
                      lambda qs: "")  # fmt: skip
            out.append(([float(v) for v in q], float(change), w))
        return out
    spheres = Spheres(urdf)
    clear, keep = float(scene["clear_m"]), int(scene["keep"])
    # the streamed push and raise: the spheres at their true size (no cuRobo buffer) at least
    # path_clear_m off the true boxes ("path_clear_m" absent: cuRobo's spheres, 0 margin)
    path_clear = scene.get("path_clear_m")
    true_size = spheres if path_clear is None else Spheres(urdf, TRUE_SIZE, buffer=0.0)
    path_clear = 0.0 if path_clear is None else float(path_clear)

    def path_ok(qs):
        d = min((clearance(true_size, x, scene["path_boxes"]) for x in qs), key=lambda c: c[0])
        if d[0] >= path_clear:
            return ""
        return f"{d[1]} {d[0] * 1000:.0f} mm (needs {path_clear * 1000:.0f})"

    limit = np.radians(float(grasp.PRE_MAX_CHANGE_DEG))
    total = 0
    for pre, quat in targets:
        if total >= keep:  # enough to try already: #142 takes the first stand-off that has one
            out.append("not needed")
            continue
        cands = candidates(grasp, model, pre, quat, q_now)
        near = [c for c in cands if c[1] <= limit]
        if not near:
            out.append(_none_message(grasp, cands[0][1] if cands else None))
            continue
        kept, worst = [], None
        for q, change in near:
            c = clearance(spheres, q, scene["goal_boxes"])
            if c[0] < clear:
                worst = worst or f"{c[1]} {c[0] * 1000:.0f} mm (needs {clear * 1000:.0f})"
                continue
            w = wrist(grasp, route_check, stream, model, q, pre, quat, p_grasp, raise_m, min_elbow,
                      path_ok)  # fmt: skip
            if "error" in w:
                worst = worst or w["error"]
                continue
            kept.append(([float(v) for v in q], float(change), w, c))
            total += 1
            if total >= keep:
                break
        out.append(kept or f"no pre-grasp of {len(near)} clear: the nearest's {worst}")
    return out


@lru_cache(maxsize=2)
def _cached_spheres(urdf: str, true_size: bool = False) -> Spheres:
    return Spheres(urdf, TRUE_SIZE, buffer=0.0) if true_size else Spheres(urdf)


@lru_cache(maxsize=2)
def _cached_tool_chain(urdf: str):
    """(kin.Chain, T_tip_tool): Chain to arm_tool_frame when present in URDF, else to
    arm_end_effector_link with the standard 0.12 m tool_z offset."""
    try:
        return kin.Chain(urdf, tip="arm_tool_frame"), np.eye(4)
    except ValueError:
        T = np.eye(4)
        T[2, 3] = 0.12
        return kin.Chain(urdf), T


def solve_fast_local(
    urdf, targets, q_now, consts, p_grasp, raise_m, min_elbow, scene=None, libs=None
):
    """Fast (~20-150 ms) in-process local-IK pre-grasp solver seeded directly from the arm's
    current joints (`q_now`, e.g. the close-up picture pose), avoiding the 9 s cold subprocess
    spawn when the continuous local branch already clears all walls and wrist checks.

    Returns the exact same list structure as `solve()` when at least one valid candidate is found
    on a stand-off, else `None` so `presolve_pres` falls back transparently to the full subprocess.
    """
    if libs is None:
        from grab_container import grasp, route_check, stream
    else:
        grasp, route_check, stream = libs

    for k, v in consts.items():
        setattr(grasp, k, np.asarray(v, dtype=float) if isinstance(v, list) else v)

    from . import shelf_grab as sg

    model = sg.tool_model(urdf) if libs is None else route_check.ToolModel(urdf)
    chain, T_tip_tool = _cached_tool_chain(urdf)
    q_now = np.asarray(q_now, dtype=float)
    p_grasp = np.asarray(p_grasp, dtype=float)

    hi = np.radians(np.asarray(grasp.PRE_LIMIT_DEG, float))
    lo = -hi
    hi = hi.copy()
    hi[1] = min(hi[1], np.radians(float(grasp.PRE_J2_MAX_DEG)))
    limit = np.radians(float(grasp.PRE_MAX_CHANGE_DEG))

    if scene is not None:
        spheres = _cached_spheres(urdf, False)
        clear = float(scene["clear_m"])
        path_clear = scene.get("path_clear_m")
        true_size = spheres if path_clear is None else _cached_spheres(urdf, True)
        path_clear_m = 0.0 if path_clear is None else float(path_clear)

        def path_ok(qs):
            d = min((clearance(true_size, x, scene["path_boxes"]) for x in qs), key=lambda c: c[0])
            if d[0] >= path_clear_m:
                return ""
            return f"{d[1]} {d[0] * 1000:.0f} mm (needs {path_clear_m * 1000:.0f})"
    else:
        spheres = None
        clear = 0.0

        def path_ok(_qs):
            return ""

    # Fast local seeds: straight from q_now, stronger pull to q_now, and J1 > 0 bias (Alex's demos)
    q_bias = q_now.copy()
    q_bias[0] = max(float(q_now[0]), 0.20)
    seed_specs = (
        (q_now, q_now, 0.05),
        (q_now, q_now, 0.25),
        (q_now, q_bias, 0.20),
        (q_bias, q_bias, 0.15),
    )

    out = []
    found_any = False
    for pre, quat in targets:
        if found_any:
            out.append("not needed")
            continue
        T_goal = np.eye(4)
        T_goal[:3, :3] = Rotation.from_quat(quat).as_matrix()
        T_goal[:3, 3] = np.asarray(pre, dtype=float)

        cands = []
        for q_init, q_rest, gain in seed_specs:
            got_q, _why = chain.ik(
                T_goal, q_init, T_tip_tool, q_rest=q_rest, rest_gain=gain
            )
            if got_q is None:
                continue
            q = q_now + grasp._wrap(np.asarray(got_q, dtype=float) - q_now)
            if np.any(q < lo) or np.any(q > hi):
                continue
            dq = np.abs(q - q_now)
            change = float(np.max(dq[:6]))
            if change > limit:
                continue
            if all(np.max(np.abs(grasp._wrap(q - c[0]))) > DEDUP_RAD for c in cands):
                cands.append((q, change))
        cands.sort(key=lambda c: c[1])

        if scene is None:
            if not cands:
                out.append("fast local IK: no candidate")
                continue
            q, change = cands[0]
            w = wrist(grasp, route_check, stream, model, q, pre, quat, p_grasp, raise_m,
                      min_elbow, path_ok)  # fmt: skip
            if "error" in w:
                out.append(w["error"])
                continue
            out.append(([float(v) for v in q], float(change), w))
            found_any = True
            continue

        kept = []
        for q, change in cands:
            c = clearance(spheres, q, scene["goal_boxes"])
            if c[0] < clear:
                continue
            w = wrist(grasp, route_check, stream, model, q, pre, quat, p_grasp, raise_m,
                      min_elbow, path_ok)  # fmt: skip
            if "error" in w:
                continue
            kept.append(([float(v) for v in q], float(change), w, c))
        if kept:
            out.append(kept)
            found_any = True
        else:
            out.append("fast local IK: no clear candidate")

    return out if found_any else None


def main():
    """The child: the pickled solve() arguments on stdin, its answer pickled on the stdout it was
    given. Imports may print (PyBullet does, on fd 1): fd 1 goes to stderr meanwhile."""
    import os
    import pickle
    import sys

    answer = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    args = pickle.load(sys.stdin.buffer)
    pickle.dump(solve(*args), answer)
    answer.close()


def _read_exact(stream, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def worker_main():
    """Persistent child process for solve_fast_local(): keeps its own Python GIL (avoiding the
    36 s ROS executor GIL stall) and pre-imports grab_container once at node startup so every
    pre-grasp IK solve runs in ~0.2-0.4 s."""
    import os
    import pickle
    import struct
    import sys

    out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    # Pre-import once at worker startup so the first grab has zero import stall.
    from grab_container import grasp, route_check, stream  # noqa: F401

    out.write(struct.pack(">I", 0))  # ready sentinel
    inp = sys.stdin.buffer
    while True:
        hdr = _read_exact(inp, 4)
        if hdr is None:
            break
        (size,) = struct.unpack(">I", hdr)
        raw = _read_exact(inp, size)
        if raw is None:
            break
        try:
            args = pickle.loads(raw)
            res = solve_fast_local(*args)
            if res is None:
                res = solve(*args)
            reply = pickle.dumps(("ok", res))
        except Exception as exc:  # noqa: BLE001
            reply = pickle.dumps(("err", repr(exc)))
        out.write(struct.pack(">I", len(reply)) + reply)
    out.close()
