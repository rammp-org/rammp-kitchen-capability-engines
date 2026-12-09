"""A grab's refusal or failure, made explainable (Alex 12-09: "not knowing how or why things fail,
or if they fail and there was a stupid easy solution"):

    explain   the reason in one plain line for the feed and the panel, with the fix when there is
              one ("the gripper closed on nothing: Retry"), and the structured reason (the step,
              the check that refused, its numbers) for the bundle.
    Bundle    every refusal or failure writes FAIL_DIR/<stamp>_<item>/: reason.txt and
              reason.json, the last wrist image, the scan's model and image (arm_views._dump_model),
              the arm's joints, the chair's odometry, the planned and attempted joint paths, the
              strategy's own data (the can's point, the cup's handle, the container's brim) and the
              grab's log lines. The newest KEEP are kept.

Pure but for the files: numpy, json, cv2 for the images (skipped without it). No ROS.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass, field

import numpy as np

FAIL_DIR = "/tmp/fpm_fail"
KEEP = 50

# the shelf view's choices after a refusal or failure at the pre-look (shelf_view's button ids)
RETRY_WORD, AGAIN_WORD = "Retry", "Grab again"


@dataclass
class Reason:
    """One refusal or failure. `line` the plain sentence the user sees (with the fix), `check`
    which check refused (a short key), `numbers` [(value, unit)] from the reason, `drive_m` the
    chair's suggested drive forward (m) when the fix is a drive, `why` the full reason."""

    line: str
    check: str
    step: str
    why: str
    numbers: list = field(default_factory=list)
    drive_m: float | None = None
    moved: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


_NUM = re.compile(r"(-?\d+(?:\.\d+)?) ?(cm|mm|deg|N|s|m)\b")


def numbers(why: str) -> list:
    return [[float(v), u] for v, u in _NUM.findall(why)]


def _cm(why: str, pattern: str):
    m = re.search(pattern, why)
    return None if m is None else float(m.group(1))


def explain(why: str, cls: str, step: str, held: bool, moved: bool = False) -> Reason:
    """The plain line for `why` (a refusal's or failure's str()). `held`: the arm holds at the
    pre-look and the user chooses Retry / Adjust / Back out (the fix says Retry); otherwise
    nothing moved and the user chooses again (the fix says Grab again)."""
    from .base_follow import refusal_note

    again = RETRY_WORD if held else AGAIN_WORD
    w = str(why)
    low = w.lower()

    def out(line, check, drive_m=None):
        return Reason(line, check, step, w, numbers(w), drive_m, moved)

    past = _cm(w, r"(\d+(?:\.\d+)?) cm past the guided")
    if past is not None or "can't reach" in low or "no ik" in low or "past the guided" in low:
        cm = max(1, round(past)) if past is not None else 5
        return out(f"can't reach the {cls} from here: drive {cm} cm closer, then {again}",
                   "reach", cm / 100.0)  # fmt: skip
    if (
        "nothing between the fingers" in low
        or "missed the handle" in low
        or "closed on nothing" in low
    ):
        return out(f"the gripper closed on nothing: {again}", "empty_grip")
    off = (
        _cm(w, r"(\d+(?:\.\d+)?) cm from the [\w ]+? chosen")
        or _cm(w, r"(\d+(?:\.\d+)?) cm from where the scan")
        or _cm(w, r"(\d+(?:\.\d+)?) cm from where it was expected")
    )
    if off is not None:
        return out(f"the {cls} is {off:.0f} cm from where the scan saw it: {again} looks again",
                   "scan_mismatch")  # fmt: skip
    m = re.search(r"(move|turn) the cup [^:;]*", w)
    if m:
        return out(f"{m.group(0).strip()}, then {again}", "cup_turn")
    if "isn't seen" in low or "no handle" in low or "last look" in low or "no wrist camera" in low:
        what = "'s brim" if "brim" in low else "'s handle" if "handle" in low else ""
        return out(f"the camera didn't find the {cls}{what}: {again} looks again", "not_seen")
    if "force of" in low:
        n = _cm(w, r"force of (\d+(?:\.\d+)?) N")
        return out(f"the gripper met something ({n:.0f} N): {again} or Back out"
                   if n is not None else f"the gripper met something: {again} or Back out",
                   "force")  # fmt: skip
    if "back wall" in low:
        return out(f"the {cls} is too near the fridge's back wall: Back out", "back_wall")
    note = refusal_note(w)
    if note:
        fix = "Adjust or Back out" if held else "move the chair, then Grab again"
        return out(f"{note[0].lower() + note[1:]}: {fix}", "body")
    if (
        re.search(r"\bik\b", low)
        or "pre-grasp" in low
        or "no way" in low
        or "wrist singularity" in low
    ):
        fix = "Adjust, then Retry" if held else "move the chair a little, then Grab again"
        return out(f"no way to grasp the {cls} found from here: {fix}", "plan")
    head = re.split(r"[:(;]", w, maxsplit=1)[0].strip() or w
    return out(f"{head}: {again}" + (" or Back out" if held else ""), "other")


# ------------------------------------------------------------------ the bundle


def _plain(o):
    try:
        return np.asarray(o, dtype=float).tolist()
    except (TypeError, ValueError):
        return str(o)


def _dump(path, data) -> None:
    with open(path, "w") as fh:
        json.dump(data, fh, default=_plain, indent=1)


def _image(path, rgb) -> bool:
    if rgb is None:
        return False
    try:
        import cv2
    except ImportError:
        np.save(path.rsplit(".", 1)[0] + ".npy", np.asarray(rgb))
        return True
    a = np.asarray(rgb)
    cv2.imwrite(path, a[:, :, ::-1] if a.ndim == 3 else a)
    return True


def note(d: str, name: str, data) -> str:
    """`data` written as JSON beside a bundle's files (`d`: write()'s directory): a recovery's
    decisions after the failure it was written for."""
    path = os.path.join(d, name)
    _dump(path, data)
    return path


def prune(root: str | None = None, keep: int = KEEP) -> None:
    """The newest `keep` bundles kept (names start with the stamp: sorted, the oldest first)."""
    root = FAIL_DIR if root is None else root
    try:
        names = sorted(n for n in os.listdir(root) if os.path.isdir(os.path.join(root, n)))
    except OSError:
        return
    for n in names[: max(0, len(names) - keep)]:
        shutil.rmtree(os.path.join(root, n), ignore_errors=True)


def new_dir(item_id: str, root: str | None = None) -> str:
    """A new bundle's directory (made, empty): <root>/<stamp>_<item_id>."""
    root = FAIL_DIR if root is None else root
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    safe = re.sub(r"[^\w.-]", "_", str(item_id)) or "item"
    d = os.path.join(root, f"{stamp}_{safe}")
    os.makedirs(d, exist_ok=True)
    return d


def write(item_id: str, reason: Reason, *, wrist=None, scan=None, state=None, paths=None,
          strategy=None, log_lines=(), root=None, keep: int = KEEP, d=None) -> str:  # fmt: skip
    """The bundle's directory, written. `wrist` a strategies.WristFrame or None; `scan` (stem) ->
    None writes the scan's model and image at <dir>/scan(.json/.png) (arm_views._dump_model);
    `state` the joints and the chair's odometry; `paths` the planned and attempted joint paths;
    `strategy` the strategy's own data; `d` the directory (new_dir's) when made before. Each part
    is written on its own: one failing leaves the rest (and its error in errors.txt)."""
    root = FAIL_DIR if root is None else root
    if d is None:
        d = new_dir(item_id, root)
    errors = []

    def part(name, fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 -- a debug record: never stops the arm's flow
            errors.append(f"{name}: {exc!r}")

    def reason_txt():
        with open(os.path.join(d, "reason.txt"), "w") as fh:
            fh.write(reason.line + "\n\n")
            fh.write(f"step: {reason.step}\ncheck: {reason.check}\nmoved: {reason.moved}\n")
            fh.write(f"numbers: {reason.numbers}\n")
            if reason.drive_m is not None:
                fh.write(f"drive: {reason.drive_m * 100:.0f} cm closer\n")
            fh.write(f"\n{reason.why}\n")

    part("reason.txt", reason_txt)
    part("reason.json", lambda: _dump(os.path.join(d, "reason.json"), reason.to_dict()))

    def wrist_part():
        if wrist is None:
            return
        _image(os.path.join(d, "wrist.png"), wrist.color)
        if wrist.depth is not None:
            np.save(os.path.join(d, "wrist_depth.npy"), np.asarray(wrist.depth, dtype=np.float32))
        _dump(os.path.join(d, "wrist.json"),
              {"K": wrist.K, "K_depth": wrist.K_depth, "T_S_cam": wrist.T_S_cam,
               "stamp_ns": wrist.stamp_ns})  # fmt: skip

    part("wrist", wrist_part)
    if scan is not None:
        part("scan", lambda: scan(os.path.join(d, "scan")))
    if state is not None:
        part("state.json", lambda: _dump(os.path.join(d, "state.json"), state))
    if paths is not None:
        part("paths.json", lambda: _dump(os.path.join(d, "paths.json"), paths))
    if strategy is not None:
        part("strategy.json", lambda: _dump(os.path.join(d, "strategy.json"), strategy))
    if log_lines:
        part("log.txt", lambda: open(os.path.join(d, "log.txt"), "w").write(
            "\n".join(str(s) for s in log_lines) + "\n"))  # fmt: skip
    if errors:
        with open(os.path.join(d, "errors.txt"), "w") as fh:
            fh.write("\n".join(errors) + "\n")
    prune(root, keep)
    return d
