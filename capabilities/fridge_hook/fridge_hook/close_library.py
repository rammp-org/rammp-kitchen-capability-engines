"""The close's plan library: what the planner found, offline, for the open door all over the chair's reach.

Each entry is one dry-run close of the deployed code (data/close_speed/bench_close.py: the twin's door moved where a
chair parked differently would see it, planned by the real cuRobo on the gen 1.5 planner config) for one door as the
close plans it: where its hinge is in arm_mount, its yaw (the heading into the closed door, deg: 0 straight ahead),
how far it is open, and the strategy (the flick holding the container, the push with an empty hand); and what came of
it -- the push start that planned (its distance from the free edge, its height above the door's bottom, the hand's
turn and tip, the route in front of the free edge or not) and the back-out that planned. The close still plans and
checks everything it tries itself; the library orders that search, and leaves out the wheelchair moves it saw refuse:

- `prefer`: the push start that planned for the nearest planned doors is checked and planned first (close_door's
  plan_close, as a `prefer` pick): when it plans, the search over every other push start is skipped. When it doesn't
  (or nothing near planned), the search runs as before.
- its back-out: the length that planned there is tried first; the others follow, longest first, as before.
- `feasible`: how many recorded doors near one planned. The close's wheelchair-move search tries first the moves whose
  door the library saw plan nearby, then the moves it has no record near, and skips the moves where every door
  recorded nearby refused (close_door.library_moves); with every move skipped it refuses before planning.

The library is used only when it was built with the settings the close runs with (`settings`): the planner's robot and
world config, the mount's tilt, the chair's back direction, and every constant that shapes the close's search. Any
change and it is ignored, with a warning: the close then plans as before.

The distance between two doors: the hinges' gap in metres, a degree of door yaw counted as YAW_M_PER_DEG, a degree of
opening as DEG_M_PER_DEG.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import constants as F
from .plan_library import config_digest, door_yaw_deg, dumps, read

YAW_M_PER_DEG = 0.01  # a degree of door yaw weighs as much as a centimetre of hinge position
DEG_M_PER_DEG = 0.005  # a degree more or less open, half that
NEAR_M = 0.05  # planned doors within this count; nothing within it: the library has no say
K_NEAR = 8  # the most neighbours read
STRATEGIES = ("flick", "push")
SETTINGS_KEYS = ("mount_tilt_deg", "chair_back_dir", "hinge_side")
# the constants that shape the close's search: a library planned with others ordered another search
SEARCH_CONSTANTS = (
    "CLOSE_TO_DEG",
    "CLOSE_Z_MARGIN_M",
    "CLOSE_Z_STEP_M",
    "CLOSE_YAWS_DEG",
    "CLOSE_PITCHES_DEG",
    "CLOSE_RADII_FROM_EDGE_M",
    "CLOSE_START_GAP_M",
    "CLOSE_START_STEP_DEG",
    "CLOSE_START_MAX_DEG",
    "CLOSE_TRIES",
    "CLOSE_TRIES_PER_RADIUS",
    "CLOSE_IK_SEEDS",
    "CLOSE_SEARCH_MAX_IK",
    "CLOSE_ARM_RADIUS_M",
    "CLOSE_ARM_CLEAR_M",
    "CLOSE_POINT_DEG",
    "CLOSE_PUSH_END_RADIUS_M",
    "CLOSE_RETREAT_M",
    "CLOSE_CHAIR_MOVES_M",
    "CONTAINER_M",
    "CONTAINER_CLEARANCE_M",
    "CONTAINER_CENTRE_TOOL_M",
    "HAND_BOX_TOOL_M",
    "CLOSE_SETTINGS",
    "CLOSE_SEARCH_REVISION",
)


def search_digest():
    """sha256 over SEARCH_CONSTANTS' values."""
    values = {k: getattr(F, k, None) for k in SEARCH_CONSTANTS}
    return hashlib.sha256(json.dumps(values, sort_keys=True, default=repr).encode()).hexdigest()


def settings(cfg, planner_config):
    """The settings a library must have been built with to be used: `cfg` (the node's parameters)."""
    out = {k: cfg.get(k) for k in SETTINGS_KEYS}
    out = json.loads(json.dumps(out))  # tuples -> lists, as the file holds them
    out["close_search_sha256"] = search_digest()
    out["planner_config_sha256"] = config_digest(planner_config) if planner_config else None
    return out


def door_key(door, deg):
    """(hinge x, y in arm_mount; door yaw, deg; open, deg) of a door dict as the close plans it (shifted)."""
    return (float(door["hinge"][0]), float(door["hinge"][1]), door_yaw_deg(door["closed_normal"]), float(deg))


class CloseLibrary:
    def __init__(self, entries, meta=None):
        self.meta = dict(meta or {})
        self.entries = list(entries)
        self._key = np.array(
            [[*e["h"], YAW_M_PER_DEG * float(e["yaw"]), DEG_M_PER_DEG * float(e["deg"])] for e in self.entries], float
        ).reshape(-1, 4)
        self._strategy = np.array([e.get("strategy") for e in self.entries], dtype=object)

    @classmethod
    def load(cls, path, expected=None, log=print, warn=None):
        """The library at `path`, or None (missing, unreadable, or built with other `expected` settings: said with
        `warn`, default `log`)."""
        warn = warn or log
        try:
            data = read(path)
        except (OSError, ValueError) as error:
            warn(f"close plan library {path}: not used ({error})")
            return None
        meta = data.get("meta") or {}
        if expected is not None:
            built = meta.get("settings") or {}
            diff = sorted(k for k in expected if built.get(k) != expected[k])
            if diff:
                warn(f"close plan library {path}: not used, built with other {', '.join(diff)}")
                return None
        try:
            lib = cls(data.get("entries") or [], meta)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            warn(f"close plan library {path}: not used, a malformed entry ({error!r})")
            return None
        log(f"close plan library {path}: {len(lib.entries)} planned doors, {lib.ok_count()} planned a close")
        return lib

    def ok_count(self):
        return sum(bool(e.get("ok")) for e in self.entries)

    def near(self, key, strategy, radius=NEAR_M, k=K_NEAR):
        """[(distance, entry)] of the up to `k` planned doors of `strategy` within `radius` of `key` (door_key's),
        nearest first."""
        if not len(self.entries):
            return []
        x, y, yaw, deg = key
        q = np.array([x, y, YAW_M_PER_DEG * yaw, DEG_M_PER_DEG * deg])
        d = np.linalg.norm(self._key - q, axis=1)
        d[self._strategy != strategy] = np.inf
        idx = np.argsort(d)[:k]
        return [(float(d[i]), self.entries[i]) for i in idx if d[i] <= radius]

    def feasible(self, key, strategy, radius=NEAR_M):
        """(planned, recorded): how many of the doors of `strategy` within `radius` of `key` planned a close, of how
        many recorded there. (0, 0): the library has no say."""
        near = self.near(key, strategy, radius=radius)
        return sum(bool(e.get("ok")) for _, e in near), len(near)

    def prefer(self, key, strategy):
        """The push start the nearest planned doors of `strategy` took (most votes, then the nearest), as
        {edge, z_rel, yaw, pitch, via, retreat}; None when none near planned a close."""
        votes = {}
        for d, e in self.near(key, strategy):
            p = e.get("pick") if e.get("ok") else None
            if not p:
                continue
            k = (round(p["edge"], 4), round(p["z_rel"], 4), float(p["yaw"]), float(p["pitch"]), bool(p["via"]))
            n, best, retreat = votes.get(k, (0, math.inf, None))
            votes[k] = (n + 1, min(best, d), retreat if retreat is not None else e.get("retreat"))
        if not votes:
            return None
        k = min(votes, key=lambda v: (-votes[v][0], votes[v][1]))
        edge, z_rel, yaw, pitch, via = k
        return dict(edge=edge, z_rel=z_rel, yaw=yaw, pitch=pitch, via=via, retreat=votes[k][2])


def build(rows, built_settings, note=""):
    """A library file's content from bench runs (bench_close.py's JSON lines): every close plan they record (the dry
    run's, and the chair_moved goal's after a move), keyed on the door as that plan saw it; `built_settings`:
    settings() of the configuration they were planned with."""
    entries, seen = [], set()
    for r in rows:
        strategy = STRATEGIES[0] if int(r["hold"]) else STRATEGIES[1]
        for run in (r.get("dry"), r.get("moved")):
            if not run or "door_key" not in run:
                continue
            x, y, yaw, deg = run["door_key"]
            key = (round(x, 4), round(y, 4), round(yaw, 3), round(deg, 2), strategy)
            if key in seen:
                continue
            seen.add(key)
            pick = run.get("pick") or {}
            ok = bool(run.get("ok")) and "edge" in pick
            entries.append(
                dict(
                    h=[key[0], key[1]],
                    yaw=key[2],
                    deg=key[3],
                    strategy=strategy,
                    ok=ok,
                    pick={k: pick[k] for k in ("edge", "z_rel", "yaw", "pitch", "via")} if ok else None,
                    retreat=run.get("retreat_m") if ok else None,
                )
            )
    return dict(meta=dict(settings=built_settings, note=note, planned=len(entries)), entries=entries)


def main(argv=None):
    """python3 -m fridge_hook.close_library OUT.jsonl FRAGMENT.yaml PLANNER_CONFIG RUNS.jsonl...: build a library from
    bench runs (data/close_speed/bench_close.py) planned with FRAGMENT's parameters and PLANNER_CONFIG."""
    import argparse

    import yaml

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("out")
    ap.add_argument("fragment", help="the rammp-alternative.yaml the runs planned with")
    ap.add_argument("planner_config", help="the planner.yaml the runs planned with")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    params = yaml.safe_load(Path(a.fragment).read_text())["params"]
    rows = [json.loads(line) for f in a.runs for line in Path(f).read_text().splitlines() if line.strip()]
    lib = build(rows, settings(params, a.planner_config), a.note)
    Path(a.out).write_text(dumps(lib))
    planned = sum(e["ok"] for e in lib["entries"])
    sys.stdout.write(f"{a.out}: {lib['meta']['planned']} planned doors, {planned} planned a close\n")


if __name__ == "__main__":
    main()
