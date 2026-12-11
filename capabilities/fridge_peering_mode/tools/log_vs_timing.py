# ruff: noqa: T201 -- a command-line tool: it reports on stdout
"""A robot run's log against flow_timing.json, phase by phase: what the virtual clock predicted
and what the arm took (the first-run checklist's check 1: the x31 CPU scaling and the contention
the harness leaves out).

    log_vs_timing.py <node log> <flow_timing.json> [--scenario can] [--run -1]

The node's log (ros2 launch's console or ~/.ros/log, "[INFO] [<stamp>] [node]: msg" lines) is cut
into shelf-view runs at "shelf view: base SHARED in" (--run picks one, -1 the last). In that run:

    phases   the reviewer's phases (flow_timing.REVIEW_PHASES) from the log's own lines: the base
             and the front ("base SHARED in a s, front held in b s"), the look-at and the scan
             ("scan times (s): ..."), and the boundaries in BOUNDS (the press, the first move
             after it, the grasp's first line, its hold, the carry, the hand-back)
    moves    every "move [kind] label: N points over T s" against the flow's span of the same
             label (main lane): planned T, the time to the next logged event, the flow's
    routes   every "route: <item>: ... (planned and checked in S s)" against the flow's
             route_cache span for that item: the CPU scaling (flow_timing.CPU_SCALE)

A boundary not found is reported, not guessed. Nothing here talks to the robot.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

LINE = re.compile(r"^\[(\w+)\] \[(\d+\.\d+)\] \[[^\]]+\]: (.*)$")
RUN_START = re.compile(r"shelf view: base SHARED in ([\d.]+) s, front held in ([\d.]+) s")
SCAN = re.compile(r"scan times \(s\): total [\d.]+: (.*)")
MOVE = re.compile(r"move \[(\w[\w-]*)\] (.*?): (\d+) points(?: over ([\d.]+) s)?")
ROUTE = re.compile(r"route: (\S+): .*\(planned and checked in ([\d.]+) s\)")
# the flow's boundaries after the scan, in order: (name, the first line matching after the last)
BOUNDS = (
    ("press", r"shelf view: grab (?!\(the panel\))"),
    ("motion", r"move \["),
    ("grasp", r"^grab: |^grab point|^can: |^cup|take-out|^approach: view"),
    (
        "held",
        r"raised \+ holding|grab: holding|the cup is held|lifted .* in the fridge|"
        r"carry_after_failure",
    ),  # fmt: skip
    ("carry", r"^carry|carry: "),
    ("end", r"driving handed back|driving NOT handed back"),
)
PHASE_OF_BOUNDS = (  # (reviewer phase, from bound, to bound)
    ("Grab press -> motion", "press", "motion"),
    ("Guided route || warm", "motion", "grasp"),
    ("Grasp", "grasp", "held"),
    ("Back-out || early carry search", "held", "carry"),
    ("Carry home + release", "carry", "end"),
)


def read(path) -> list:
    """[(stamp s, message)] of the log's node lines."""
    out = []
    for raw in Path(path).read_text(errors="replace").splitlines():
        m = LINE.match(raw.strip())
        if m:
            out.append((float(m.group(2)), m.group(3)))
    return out


def runs(lines) -> list:
    """The shelf-view runs: lists of lines, each from its "base SHARED in" line on."""
    starts = [k for k, (_, msg) in enumerate(lines) if RUN_START.search(msg)]
    return [lines[a:b] for a, b in zip(starts, [*starts[1:], len(lines)], strict=True)]


def robot_phases(run) -> tuple[dict, dict, list]:
    """({reviewer phase: s}, {bound: stamp}, [missing bounds]) for one run's lines."""
    got = {}
    m = RUN_START.search(run[0][1])
    got["Base SHARED + scene capture"] = float(m.group(1)) + float(m.group(2))
    for _, msg in run:
        s = SCAN.search(msg)
        if s:
            parts = dict((k, float(v)) for k, v in re.findall(r"(\w+) ([\d.]+)", s.group(1)))
            got["Look-at move || scene SAM 3"] = sum(
                parts.get(k, 0.0) for k in ("setup", "world", "plan", "move")
            )
            got["Settle + wrist SAM 3 + items"] = sum(
                parts.get(k, 0.0) for k in ("settle", "detect", "capture", "depth", "items")
            )
            break
    at, k, missing = {}, 0, []
    for name, pattern in BOUNDS:
        rx = re.compile(pattern)
        hit = next((j for j in range(k, len(run)) if rx.search(run[j][1])), None)
        if hit is None:
            missing.append(name)
            continue
        at[name], k = run[hit][0], hit + 1
    for phase, a, b in PHASE_OF_BOUNDS:
        if a in at and b in at:
            got[phase] = at[b] - at[a]
    return got, at, missing


def robot_moves(run) -> list:
    """[(label, kind, planned s or None, to the next line s)] of the run's moves."""
    out = []
    for k, (t, msg) in enumerate(run):
        m = MOVE.search(msg)
        if not m:
            continue
        nxt = run[k + 1][0] - t if k + 1 < len(run) else None
        out.append((m.group(2), m.group(1), None if m.group(4) is None else float(m.group(4)), nxt))
    return out


def flow_phases(res) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import flow_timing as ft

    return ft.review_phases(res)


def flow_span(res, label, lane="main"):
    """The flow's seconds for the span named `label` (its first), or None."""
    for s in res["spans"]:
        if s["lane"] == lane and s["name"] == label:
            return s["t1"] - s["t0"]
    return None


def report(log_path, json_path, scenario="can", run_k=-1) -> str:
    data = json.loads(Path(json_path).read_text())
    res = next((r for r in data["runs"] if r["scenario"] == scenario), None)
    if res is None:
        return f"no scenario {scenario!r} in {json_path}"
    all_runs = runs(read(log_path))
    if not all_runs:
        return f"no shelf-view run (no 'base SHARED in' line) in {log_path}"
    run = all_runs[run_k]
    got, at, missing = robot_phases(run)
    flow = flow_phases(res)
    out = [f"run {run_k % len(all_runs) + 1} of {len(all_runs)} vs flow '{scenario}' "
           f"(machine {res['machine_s']:.1f} s)", "",
           f"{'phase':34s} {'robot s':>8s} {'flow s':>8s} {'diff':>7s}"]  # fmt: skip
    for name in [*flow, *(n for n in got if n not in flow)]:
        r, f = got.get(name), flow.get(name)
        diff = "" if r is None or f is None else f"{r - f:+7.2f}"
        out.append(f"{name:34s} {'-' if r is None else f'{r:8.2f}':>8s} "
                   f"{'-' if f is None else f'{f:8.2f}':>8s} {diff:>7s}")  # fmt: skip
    if missing:
        out.append(f"(not in the log: {', '.join(missing)}: their phases are not compared)")
    out += ["", f"{'move':58s} {'kind':>10s} {'planned':>8s} {'to next':>8s} {'flow':>7s}"]
    for label, kind, planned, nxt in robot_moves(run):
        f = flow_span(res, label)
        cells = ("-" if planned is None else f"{planned:8.2f}", "-" if nxt is None else
                 f"{nxt:8.2f}", "-" if f is None else f"{f:7.2f}")  # fmt: skip
        out.append(f"{label[:58]:58s} {kind:>10s} {cells[0]:>8s} {cells[1]:>8s} {cells[2]:>7s}")
    routes = [(m.group(1), float(m.group(2))) for _, msg in run if (m := ROUTE.search(msg))]
    if routes:
        out += ["", f"{'route (CPU)':24s} {'robot s':>8s} {'flow s':>8s} {'ratio':>6s}"]
        for iid, s in routes:
            f = flow_span(res, f"route {iid}", lane="route_cache")
            ratio = "" if not f else f"{s / f:6.2f}"
            out.append(f"{iid:24s} {s:8.2f} {'-' if f is None else f'{f:8.2f}':>8s} {ratio:>6s}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("log")
    ap.add_argument("flow_json")
    ap.add_argument("--scenario", default="can")
    ap.add_argument("--run", type=int, default=-1)
    a = ap.parse_args(argv)
    print(report(a.log, a.flow_json, a.scenario, a.run))
    return 0


if __name__ == "__main__":
    sys.exit(main())
