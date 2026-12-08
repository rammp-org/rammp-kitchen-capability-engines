"""The hook open's plan library: what the planner found, offline, for handles all over the arm's reach.

Each entry is one dry-run hook preflight of the deployed code (the twin-sim bench, the gen 1.5 planner config) for one
handle: where it is in arm_mount and the door's yaw (the heading into the door, deg: 0 = straight ahead along +x), and
what came of it -- the hook planned or not, the hand lag it took, and the arm's joints at the line-up point and on the
handle. The open still plans and checks everything itself; the library only orders and seeds that search:

- `lag_order`: the lags the hook tries, the one that worked for the nearest planned handles first. Every lag is still
  tried: a lag the neighbours failed with only moves to the back.
- `seed`: the joints for the line-up point of the nearest planned handle, for the approach's joint goal (a joint plan is
  faster than cuRobo's pose goal, and lands in the configuration the rest of the open was planned from). The open falls
  back to today's pose goal if the seeded approach finds no hook.
- `feasible`: how many of the nearest planned handles opened -- where guided parking aims the handle.

The library is used only when it was built with the settings the open runs with (`settings`): the planner's robot and
world config, the start joints, the hook's tilt, lags, line-up and grasp offset. Any change and it is ignored, with a
warning: the open then plans as before, at today's speed.

The distance between two handles: their gap in metres, a degree of door yaw counted as YAW_M_PER_DEG.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

YAW_M_PER_DEG = 0.01  # a degree of door yaw weighs as much as a centimetre of handle position
NEAR_M = 0.04  # neighbours within this (metres, yaw weighted) count; nothing within it: the library has no say
SEED_M = 0.03  # an approach is seeded only from an entry this near (it is only IK's start: the plan is checked)
K_NEAR = 8  # the most neighbours read
SETTINGS_KEYS = (
    "mount_tilt_deg",
    "start_joints_deg",
    "open_hook_tilt_deg",
    "open_hook_lags_deg",
    "open_hook_lineup_m",
    "open_hook_firm_deg",
    "open_grasp_offset_m",
    "handle_length_m",
    "open_profile",
    "grasp",
    "hinge_side",
)


def door_yaw_deg(n):
    """The door's yaw (deg) from its outward normal `n`: the heading into the door, 0 straight ahead (+x)."""
    return math.degrees(math.atan2(-float(n[1]), -float(n[0])))


RUNTIME_DIRS = ("task_worlds",)  # written at run time by other engines (feeding, drinking): not the robot's model


def config_digest(planner_config):
    """sha256 over every YAML file of the planner config's directory (the config, the robot file and its spheres, the
    chair layers), RUNTIME_DIRS left out: a library built on another robot model, chair layers or padding plans other
    paths."""
    path = Path(planner_config)
    h = hashlib.sha256()
    files = (
        p
        for p in path.parent.rglob("*")
        if p.is_file() and p.suffix in (".yaml", ".yml") and p.relative_to(path.parent).parts[0] not in RUNTIME_DIRS
    )
    for f in sorted(files):
        h.update(f.relative_to(path.parent).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def settings(cfg, planner_config):
    """The settings a library must have been built with to be used: `cfg` (the node's parameters, open_ prefixed)."""
    out = {k: cfg.get(k) for k in SETTINGS_KEYS}
    out = json.loads(json.dumps(out))  # tuples -> lists, as the file holds them
    out["planner_config_sha256"] = config_digest(planner_config) if planner_config else None
    return out


def dumps(lib):
    """`lib` (build's dict) as the file holds it: JSON Lines, the meta first, then one planned handle a line (compact
    and diffable by line; a single indented JSON document of the full sweep is twice the size)."""
    lines = [json.dumps({"meta": lib["meta"]}, separators=(",", ":"))]
    lines += [json.dumps(e, separators=(",", ":")) for e in lib["entries"]]
    return "\n".join(lines) + "\n"


def read(path):
    """The library file at `path` as build's dict (raises OSError / ValueError)."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or "meta" not in rows[0]:
        raise ValueError("no meta line")
    return dict(meta=rows[0]["meta"], entries=rows[1:])


class PlanLibrary:
    def __init__(self, entries, meta=None):
        self.meta = dict(meta or {})
        self.entries = list(entries)
        self._key = np.array([[*e["h"], YAW_M_PER_DEG * float(e["yaw"])] for e in self.entries], float).reshape(-1, 4)

    @classmethod
    def load(cls, path, expected=None, log=print, warn=None):
        """The library at `path`, or None (missing, unreadable, or built with other `expected` settings: said with
        `warn`, default `log`)."""
        warn = warn or log
        try:
            data = read(path)
        except (OSError, ValueError) as error:
            warn(f"hook plan library {path}: not used ({error})")
            return None
        meta = data.get("meta") or {}
        if expected is not None:
            built = meta.get("settings") or {}
            diff = sorted(k for k in expected if built.get(k) != expected[k])
            if diff:
                warn(f"hook plan library {path}: not used, built with other {', '.join(diff)}")
                return None
        lib = cls(data.get("entries") or [], meta)
        log(f"hook plan library {path}: {len(lib.entries)} planned handles, {lib.ok_count()} hooked")
        return lib

    def ok_count(self):
        return sum(bool(e.get("ok")) for e in self.entries)

    def near(self, h, yaw, radius=NEAR_M, k=K_NEAR):
        """[(distance, entry)] of the up to `k` planned handles within `radius` of handle `h` (arm_mount, m) at door
        yaw `yaw` (deg), nearest first."""
        if not len(self.entries):
            return []
        q = np.array([*np.asarray(h, float)[:3], YAW_M_PER_DEG * float(yaw)])
        d = np.linalg.norm(self._key - q, axis=1)
        idx = np.argsort(d)[:k]
        return [(float(d[i]), self.entries[i]) for i in idx if d[i] <= radius]

    def lag_order(self, h, yaw, lags):
        """`lags`, every one of them, the ones that hooked the nearest planned handles first (most votes, then the
        nearest), the rest in their given order. Unchanged when no planned handle is near."""
        votes = {}
        for d, e in self.near(h, yaw):
            if e.get("ok") and e.get("lag") is not None:
                lag = float(e["lag"])
                n, best = votes.get(lag, (0, math.inf))
                votes[lag] = (n + 1, min(best, d))
        ranked = sorted(
            (lag for lag in lags if float(lag) in votes), key=lambda lag: (-votes[float(lag)][0], votes[float(lag)][1])
        )
        return tuple(ranked + [lag for lag in lags if lag not in ranked])

    def seed(self, h, yaw):
        """The line-up joints (rad, 7) of the nearest planned handle that hooked, within SEED_M, or None."""
        for _, e in self.near(h, yaw, radius=SEED_M):
            if e.get("ok") and e.get("q_lineup") is not None:
                return np.asarray(e["q_lineup"], float)
        return None

    def feasible(self, h, yaw, radius=NEAR_M):
        """(hooked, planned) among the planned handles within `radius`."""
        near = self.near(h, yaw, radius=radius, k=len(self.entries))
        return sum(bool(e.get("ok")) for _, e in near), len(near)

    def best_target(self, yaw=None, radius=NEAR_M):
        """The planned handle (entry) deepest inside the region that hooks: the most hooked neighbours within `radius`,
        all of them hooked first; at door yaw `yaw` (deg) if given, the yaws nearest it. None with nothing hooked."""
        best, score = None, None
        for e in self.entries:
            if not e.get("ok") or (yaw is not None and abs(float(e["yaw"]) - yaw) > 2.0):
                continue
            ok, n = self.feasible(e["h"], e["yaw"], radius)
            s = (ok == n, ok, -abs(float(e["yaw"]) - (yaw or 0.0)))
            if score is None or s > score:
                best, score = e, s
        return best


def build(rows, built_settings, note=""):
    """A library file's content from dry-run hook preflights: `rows`, one dict per planned handle, {x, y, z (arm_mount,
    m), yaw (deg), ok, lag, plan: {q_approach_legs: [line-up joints, grasp joints]}} (the bench's JSON lines, run with
    --record); `built_settings`: settings() of the configuration they were planned with."""
    entries, seen = [], set()
    for r in rows:
        key = (round(float(r["x"]), 4), round(float(r["y"]), 4), round(float(r["z"]), 4), round(float(r["yaw"]), 3))
        if key in seen:
            continue
        seen.add(key)
        legs = ((r.get("plan") or {}).get("q_approach_legs")) or []
        ok = bool(r.get("ok"))
        joints = ok and len(legs) >= 1  # a hook planned without --record: no seed from it
        entries.append(
            dict(
                h=list(key[:3]),
                yaw=key[3],
                ok=ok,
                lag=float(r["lag"]) if ok and r.get("lag") is not None else None,
                q_lineup=[round(float(v), 5) for v in legs[0]] if joints else None,
                q_grasp=[round(float(v), 5) for v in legs[-1]] if joints else None,
            )
        )
    return dict(meta=dict(settings=built_settings, note=note, planned=len(entries)), entries=entries)


def main(argv=None):
    """python3 -m fridge_hook.plan_library OUT.jsonl FRAGMENT.yaml PLANNER_CONFIG RUNS.jsonl...: build a library from
    bench runs (data/hook_speed/bench.py --record) planned with FRAGMENT's parameters and PLANNER_CONFIG."""
    import argparse

    import yaml

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("out")
    ap.add_argument("fragment", help="the rammp-alternative.yaml the runs planned with")
    ap.add_argument("planner_config", help="the planner.yaml the runs planned with")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    frag = yaml.safe_load(Path(a.fragment).read_text())
    params = frag["params"]
    rows = [json.loads(line) for f in a.runs for line in Path(f).read_text().splitlines() if line.strip()]
    lib = build(rows, settings(params, a.planner_config), a.note)
    Path(a.out).write_text(dumps(lib))
    hooked = sum(e["ok"] for e in lib["entries"])
    sys.stdout.write(f"{a.out}: {lib['meta']['planned']} planned handles, {hooked} hooked\n")


if __name__ == "__main__":
    main()
