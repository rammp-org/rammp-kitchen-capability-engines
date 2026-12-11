# ruff: noqa: T201 -- a command-line tool: it reports on stdout
"""A grasp's float-demo offset: where the user floated the gripper vs where the strategy planned it.

Record /joint_states while the user puts the gripper where the grasp should be (floated in fault
mode on snorlax, then Cartesian-jogged to the exact place: `ros2 bag record /joint_states`), then
compare the arm's pose where it rested longest with the strategy's planned grasp. The difference,
in the item's frame, is printed with the parameter line to set:

    can  the fridge front's axes (in, left, up): grab_can_scene_offset_m
    cup  the handle's frame (drinking's Handle.R: up, left, out of the window toward the arm):
         grab_cup_scene_offset_m

The tool point is the URDF's arm_tool_frame (its tool_z past the flange, 0.134 m on gen_1_5 with
the sensor puck: what cuRobo plans and self.arm reports), by the chain's FK in numpy (kin.Chain).
Only positions count; the approach's and the full rotation's angles are printed for a sanity look.

The floated pose (--floated): a bag directory or .db3 (sqlite3 rosbag2; read here without ROS), an
.npz (T and Q, or js: t and the seven joints), or seven joint angles (rad, comma-separated). From
a recording, the mean of its longest still stretch away from home (every sample within --still-rad
of the stretch's first on every joint; its tool over NEAR_HOME_M from home's, node.py's
home_joints_rad or --home: a recording starts and ends with the arm at home, often for longer than
the demonstration), or of --window a,b (s after its start), or the sample nearest --at. The
stretches of LIST_S or more are listed; a chosen pose near home is warned.

The planned grasp: --planned (seven joint angles, its tool pose by FK), or, for the cup, the
handle (--handle: the grab's out["handle"], drinking's Handle.to_json, as JSON or a file; or
--model with --item: the scan's model, /tmp/fpm_model/<stamp>.json, and the cup's item_id: the
handle where the scan's cup puts it, cup_grab.nominal_handle) and --grasp (drinking's offset on
it: inside_top by default, the grasp where opening the fingers locks them in the window, which is
what Alex jogged to on 12-09; pre, or both). The can's axes come from --model's front, else
--normal, else the planned tool's z levelled (#142's push goes straight into the fridge).

--current: the offset the planned grasp already had (the parameter's value when it was planned);
the printed parameter is it plus what this float measured.

    uv run --no-project --with numpy --with scipy python3 \\
        capabilities/fridge_peering_mode/tools/float_offset.py can \\
        --floated=-0.0684,0.4761,-3.0946,-1.0078,-0.1024,0.2579,1.6276 \\
        --planned=-0.0486,0.4603,3.0551,-0.9849,-0.4361,0.2512,2.0743
    ... float_offset.py cup --floated /tmp/jogw/jog4.npz --handle handle.json
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import struct
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))

from fridge_peering_mode import cup_grab  # noqa: E402
from fridge_peering_mode.items import Item  # noqa: E402
from fridge_peering_mode.kin import JOINTS, Chain  # noqa: E402
from fridge_peering_mode.obstacles import front_axes  # noqa: E402

URDF = PKG / "test" / "gen_1_5_arm.urdf"  # the robot's model (the driver's /arm/robot_description)
TOOL = "arm_tool_frame"
STILL_RAD = 0.002  # a sample within this of its stretch's first (every joint) is the arm at rest
STILL_S = 0.5  # the chosen stretch shorter than this is warned
LIST_S = 5.0  # the stretches at least this long are listed
NEAR_HOME_M = 0.15  # the chosen pose's tool this near home's: warned
# node.py's home_joints_rad (the driver's home preset as the shelf view uses it)
HOME_Q = (0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785)
PARAM = {"can": "grab_can_scene_offset_m", "cup": "grab_cup_scene_offset_m"}
AXES = {"can": (("in", "out"), ("left", "right"), ("up", "down")),
        "cup": (("up", "down"), ("left", "right"), ("out", "in"))}  # fmt: skip
GRASPS = {"pre": "drinking.grasp.pre_m", "inside_top": "drinking.grasp.inside_top_m"}


# ------------------------------------------------------------------ the floated pose


def _cdr_joint_state(buf: bytes):
    """(stamp s, names, positions) of a CDR-serialised sensor_msgs/JointState (little endian)."""
    o = 4  # the encapsulation header; alignment counts from after it

    def take(fmt, size):
        nonlocal o
        o = 4 + ((o - 4 + size - 1) // size) * size
        (v,) = struct.unpack_from("<" + fmt, buf, o)
        o += size
        return v

    def string():
        nonlocal o
        n = take("I", 4)
        s = buf[o : o + n - 1].decode()
        o += n
        return s

    sec, nsec = take("i", 4), take("I", 4)
    string()  # frame_id
    names = [string() for _ in range(take("I", 4))]
    n = take("I", 4)
    o = 4 + ((o - 4 + 7) // 8) * 8
    pos = struct.unpack_from(f"<{n}d", buf, o)
    return sec + nsec * 1e-9, names, pos


def _arm_columns(names):
    out = []
    for k, j in enumerate(JOINTS, start=1):
        for cand in (j, f"joint_{k}"):
            if cand in names:
                out.append(names.index(cand))
                break
        else:
            raise ValueError(f"/joint_states has no {j}: {names}")
    return out


def read_bag(path) -> tuple[np.ndarray, np.ndarray]:
    """(T (N,) s, Q (N, 7) rad) of /joint_states in a rosbag2 sqlite3 bag (its directory or a
    .db3)."""
    path = Path(path)
    dbs = sorted(path.glob("*.db3")) if path.is_dir() else [path]
    if not dbs:
        raise FileNotFoundError(f"no .db3 in {path} (an mcap bag: ros2 bag convert to sqlite3)")
    T, Q = [], []
    for db in dbs:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT id FROM topics WHERE name = '/joint_states'").fetchone()
            if row is None:
                continue
            rows = con.execute(
                "SELECT data FROM messages WHERE topic_id = ? ORDER BY timestamp", (row[0],)
            )
            cols = None
            for (data,) in rows:
                t, names, pos = _cdr_joint_state(bytes(data))
                cols = cols or _arm_columns(names)
                T.append(t)
                Q.append([pos[c] for c in cols])
        finally:
            con.close()
    if not T:
        raise ValueError(f"no /joint_states in {path}")
    return np.asarray(T), np.asarray(Q)


def read_joints(spec) -> tuple[np.ndarray, np.ndarray]:
    """(T, Q) from a bag, an .npz (T, Q) or seven comma-separated angles (one sample at t 0)."""
    p = Path(str(spec))
    if p.suffix == ".npz" and p.exists():
        z = np.load(p)
        if "js" in z.files:  # the jog scripts' later layout: t and the seven joints per row
            js = np.asarray(z["js"], dtype=float)
            return js[:, 0], js[:, 1:8]
        return np.asarray(z["T"], dtype=float), np.asarray(z["Q"], dtype=float)
    if p.exists():
        return read_bag(p)
    q = [float(v) for v in str(spec).replace(" ", "").split(",")]
    if len(q) != 7:
        raise ValueError(f"{spec!r}: not a bag, an .npz or seven joint angles")
    return np.zeros(1), np.asarray([q])


def wrap(d):
    return (np.asarray(d, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi


def stretches(T, Q, still_rad=STILL_RAD) -> list[tuple[int, int]]:
    """[(first, last)] sample indices of the still stretches, in order: each from a sample on while
    every joint stays within still_rad of it."""
    Q = np.asarray(Q, dtype=float)
    out, k = [], 0
    while k < len(Q):
        off = np.max(np.abs(wrap(Q[k:] - Q[k])), axis=1)
        moved = np.nonzero(off > still_rad)[0]
        j = k + (int(moved[0]) if len(moved) else len(Q) - k) - 1
        out.append((k, j))
        k = j + 1
    return out


def rest(T, Q, at=None, still_rad=STILL_RAD, window=None, away=None) -> tuple[np.ndarray, str]:
    """(q, how): the sample nearest `at` s after the start; the mean of the samples in `window`
    (a, b) s after it; or the mean of the longest still stretch (stretches) for which away(q) is
    true (all of them when none is or no `away` is given)."""
    T, Q = np.asarray(T, dtype=float), np.asarray(Q, dtype=float)
    s = T - T[0]
    if at is not None:
        k = int(np.argmin(np.abs(s - float(at))))
        return Q[k], f"the sample at {s[k]:.2f} s"
    if window is not None:
        a, b = (float(v) for v in window)
        m = (s >= a) & (s <= b)
        if not m.any():
            raise ValueError(f"no samples in {a:g}..{b:g} s (the recording is {s[-1]:.1f} s)")
        spread = float(np.max(np.abs(wrap(Q[m] - Q[m][0]))))
        q = Q[m][0] + np.mean(wrap(Q[m] - Q[m][0]), axis=0)
        how = f"the mean of {int(m.sum())} samples in {a:g}..{b:g} s"
        if spread > still_rad:
            how += f" -- WARNING: the arm moved {spread:.4f} rad in it"
        return q, how
    st = stretches(T, Q, still_rad)
    if away is not None:
        st = [ij for ij in st if s[ij[1]] - s[ij[0]] < STILL_S or away(Q[ij[0]])] or st
    i, j = max(st, key=lambda ij: (s[ij[1]] - s[ij[0]], ij[1]))
    q = Q[i] + np.mean(wrap(Q[i : j + 1] - Q[i]), axis=0)
    dur = float(s[j] - s[i])
    how = (f"the mean of the longest still stretch, {s[i]:.1f}-{s[j]:.1f} s ({dur:.1f} s, "
           f"{j - i + 1} samples, {still_rad} rad)")  # fmt: skip
    if len(Q) > 1 and dur < STILL_S:
        how += f" -- WARNING: still for less than {STILL_S} s"
    return q, how


def listed(T, Q, chain, still_rad=STILL_RAD) -> list[str]:
    """One line per still stretch of at least STILL_S: its times and its tool point."""
    s = np.asarray(T, dtype=float) - float(T[0])
    out = []
    for i, j in stretches(T, Q, still_rad):
        if s[j] - s[i] >= LIST_S:
            p = tool_pose(chain, Q[i])[:3, 3]
            out.append(f"  still {s[i]:7.1f}-{s[j]:7.1f} s ({s[j] - s[i]:5.1f} s): tool at "
                       f"{np.round(p, 3).tolist()}")  # fmt: skip
    return out


def home_distance(chain, q, home=HOME_Q) -> float:
    return float(np.linalg.norm(tool_pose(chain, q)[:3, 3] - tool_pose(chain, home)[:3, 3]))


def near_home(chain, q, home=HOME_Q) -> str:
    """'' or a warning: the tool within NEAR_HOME_M of home's."""
    d = home_distance(chain, q, home)
    if d < NEAR_HOME_M:
        return (f"WARNING: this pose's tool is {d * 100:.0f} cm from home's: the arm sent home, "
                f"not the demonstration? (--window a,b picks the stretch)")  # fmt: skip
    return ""


# ------------------------------------------------------------------ poses and frames


def tool_chain(urdf=URDF) -> Chain:
    return Chain(Path(urdf).read_text(), tip=TOOL)


def tool_pose(chain, q) -> np.ndarray:
    return chain.fk(np.asarray(q, dtype=float))[0]


def can_axes(front=None, normal=None, planned_T=None) -> np.ndarray:
    """Columns in, left, up (arm.frame): the front's (obstacles.front_axes), a normal's, or the
    planned tool's z levelled."""
    if front is not None:
        return np.column_stack(front_axes(front))
    n = np.asarray(normal if normal is not None else np.asarray(planned_T)[:3, 2], dtype=float)
    n = np.array([n[0], n[1], 0.0])
    n /= np.linalg.norm(n)
    up = np.array([0.0, 0.0, 1.0])
    return np.column_stack([n, np.cross(up, n), up])


def handle_from(spec):
    """(p, R) of drinking's Handle JSON (a file or the text): {"p": [3], "R": [[3]x3]}."""
    p = Path(str(spec))
    d = json.loads(p.read_text() if p.exists() else str(spec))
    d = d.get("handle", d)
    return np.asarray(d["p"], dtype=float), np.asarray(d["R"], dtype=float)


def model_handle(model, item_id, cfg=None):
    """(p, R) of the handle where the scan's cup puts it (cup_grab.nominal_handle) from the scan's
    model JSON and the cup's item_id."""
    d = json.loads(Path(model).read_text())
    front = {k: np.asarray(v, dtype=float) if isinstance(v, list) else v
             for k, v in d["front"].items()}  # fmt: skip
    found = [i for i in d["items"] if i["item_id"] == item_id]
    if not found:
        raise ValueError(f"no {item_id} in {model}: {[i['item_id'] for i in d['items']]}")
    it = found[0]
    item = Item(**{**it, "center": tuple(it["center"]), "size": tuple(it["size"]),
                   "box": tuple(it["box"])})  # fmt: skip
    return cup_grab.nominal_handle(item, front, cfg={**d.get("cfg", {}), **(cfg or {})})


def offset(p_floated, p_planned, axes) -> np.ndarray:
    """The floated tool point less the planned one, in the columns of `axes`."""
    return np.asarray(axes, dtype=float).T @ (np.asarray(p_floated) - np.asarray(p_planned))


def angle_deg(a, b) -> float:
    return float(np.degrees(np.arccos(np.clip(float(np.dot(a, b)), -1.0, 1.0))))


def words(off, kind) -> str:
    return ", ".join(
        f"{abs(v) * 100:.1f} cm {pos if v >= 0 else neg}"
        for v, (pos, neg) in zip(off, AXES[kind], strict=True)
    )


def report(kind, T_floated, p_planned, axes, current=None, T_planned=None, label="") -> dict:
    """The offset's lines and its parameter, as a dict (lines, offset, param)."""
    off = offset(T_floated[:3, 3], p_planned, axes)
    total = off + (np.zeros(3) if current is None else np.asarray(current, dtype=float))
    lines = [f"{label}the floated tool is {words(off, kind)} of the planned grasp "
             f"({np.round(off * 1000, 1).tolist()} mm)"]  # fmt: skip
    if T_planned is not None:
        R = T_floated[:3, :3].T @ T_planned[:3, :3]
        rot = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))
        z = angle_deg(T_floated[:3, 2], T_planned[:3, 2])
        lines.append(f"{label}the approach (tool z) {z:.1f} deg off the planned, the whole "
                     f"rotation {rot:.1f} deg")  # fmt: skip
    param = f"{PARAM[kind]}: {[round(float(v), 3) + 0.0 for v in total]}"  # (no -0.0)
    if current is not None:
        lines.append(f"{label}plus the current {PARAM[kind]} {list(current)}")
    lines.append(f"{label}{param}")
    return {"lines": lines, "offset": off, "param": param}


# ------------------------------------------------------------------ the command line


def _floats(s):
    return [float(v) for v in str(s).replace(" ", "").split(",")]


def run(argv=None) -> list:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("item", choices=sorted(PARAM))
    ap.add_argument("--floated", required=True, help="bag dir/.db3, .npz, or 7 joint angles")
    ap.add_argument("--at", type=float, help="s after the recording's start")
    ap.add_argument("--window", help="a,b: s after the start (default: the longest rest)")
    ap.add_argument("--still-rad", type=float, default=STILL_RAD)
    ap.add_argument("--home", help="the home pose's 7 joints (default node.py's home_joints_rad)")
    ap.add_argument("--planned", help="the planned grasp's 7 joint angles")
    ap.add_argument("--handle", help="the cup: drinking's Handle JSON (text or file)")
    ap.add_argument("--model", help="the scan's model JSON (/tmp/fpm_model/<stamp>.json)")
    ap.add_argument("--item", help="the cup's item_id in --model")
    ap.add_argument("--grasp", choices=["pre", "inside_top", "both"], default="inside_top")
    ap.add_argument("--normal", help="the can: the fridge's normal (x,y,z, arm frame)")
    ap.add_argument("--current", help="the parameter's value when the grasp was planned")
    ap.add_argument("--urdf", default=str(URDF))
    a = ap.parse_args(argv)

    chain = tool_chain(a.urdf)
    T, Q = read_joints(a.floated)
    home = _floats(a.home) if a.home else HOME_Q
    q, how = rest(T, Q, a.at, a.still_rad, _floats(a.window) if a.window else None,
                  lambda q: home_distance(chain, q, home) >= NEAR_HOME_M)  # fmt: skip
    Tf = tool_pose(chain, q)
    out = listed(T, Q, chain, a.still_rad) if len(Q) > 1 else []
    out += [f"floated: {how}: joints {np.round(q, 4).tolist()}",
            f"         tool ({TOOL}) at {np.round(Tf[:3, 3], 4).tolist()}, approach (z) "
            f"{np.round(Tf[:3, 2], 3).tolist()}"]  # fmt: skip
    warn = near_home(chain, q, home)
    if warn:
        out.append(warn)
    current = _floats(a.current) if a.current else None
    Tp = tool_pose(chain, _floats(a.planned)) if a.planned else None
    if Tp is not None:
        out.append(f"planned: tool at {np.round(Tp[:3, 3], 4).tolist()}")
    if a.item == "can":
        if Tp is None:
            ap.error("the can needs --planned (the planned grasp's joints)")
        front = None
        if a.model:
            d = json.loads(Path(a.model).read_text())["front"]
            front = {k: np.asarray(v, dtype=float) if isinstance(v, list) else v
                     for k, v in d.items()}  # fmt: skip
        axes = can_axes(front, _floats(a.normal) if a.normal else None, Tp)
        src = "the scan's front" if front else ("--normal" if a.normal else "the planned tool's z")
        out.append(f"axes: in, left, up from {src}")
        out += report("can", Tf, Tp[:3, 3], axes, current, Tp)["lines"]
        return out
    if a.handle:
        p, R = handle_from(a.handle)
        out.append(f"handle (measured): {np.round(p, 4).tolist()}")
    elif a.model and a.item:
        p, R = model_handle(a.model, a.item)
        out.append(f"handle (nominal, where the scan's {a.item} puts it): "
                   f"{np.round(p, 4).tolist()}")  # fmt: skip
    else:
        ap.error("the cup needs --handle, or --model and --item (its frame)")
    out.append("axes: the handle's (up, left, out of the window toward the arm)")
    if Tp is not None:
        out += report("cup", Tf, Tp[:3, 3], R, current, Tp)["lines"]
        return out
    for g in ("pre", "inside_top") if a.grasp == "both" else (a.grasp,):
        pg = p + R @ np.asarray(cup_grab.SITE[GRASPS[g]], dtype=float)
        out += report("cup", Tf, pg, R, current, label=f"[{g}] ")["lines"]
    return out


def main(argv=None) -> int:
    for line in run(argv):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
