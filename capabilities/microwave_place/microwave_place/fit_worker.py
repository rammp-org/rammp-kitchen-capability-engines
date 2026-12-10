"""microwave_detection.fit_interior in a process of its own.

A running action's node takes in the cameras, the arm's state and /tf in Python threads that share one interpreter
lock: a fit that takes 0.6 s alone took 2-3 s there. start() early (the process takes seconds to come up); fit() then
runs one frame's fit. A process that dies or hangs costs that frame (NotDetected), and is replaced.
"""

import os
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Connection, Pipe

from . import microwave_detection as det

FIT_S = 5.0  # s: a fit that takes longer is dropped with its process
UP_S = 20.0  # s: ... or longer than this the first time, the process coming up
POLL_S = 0.01

_lock = threading.Lock()
_worker = None  # [subprocess, our end of the pipe, whether it has answered]


def start():
    """The process running, or a new one coming up. Returns at once."""
    global _worker
    with _lock:
        if _worker is not None and _worker[0].poll() is None:
            return
        ours, theirs = Pipe()
        proc = subprocess.Popen(
            [sys.executable, "-m", "microwave_place.fit_worker", str(theirs.fileno())],
            pass_fds=[theirs.fileno()],
            stdin=subprocess.DEVNULL,
        )
        theirs.close()
        _worker = [proc, ours, False]


def stop():
    """Kill the process, if any."""
    global _worker
    with _lock:
        worker, _worker = _worker, None
    if worker is not None:
        worker[0].kill()
        worker[0].wait()
        worker[1].close()


def fit(shot, checkpoint=lambda: None):
    """fit_interior of a SceneCamera shot: its result, or NotDetected."""
    start()
    worker = _worker
    proc, conn, up = worker
    deadline = time.monotonic() + (FIT_S if up else UP_S)
    answered = False
    try:
        if not up:  # a frame sent before the process reads fills the pipe and blocks: wait for its "ready"
            _wait(proc, conn, deadline, checkpoint)
            conn.recv()
        conn.send((shot["depth_m"], shot["K"], shot["world_T_cam"], shot["mask"]))
        _wait(proc, conn, deadline, checkpoint)
        kind, value = conn.recv()
        answered = worker[2] = True
    except (EOFError, OSError) as e:
        raise det.NotDetected(f"the fit's process died ({type(e).__name__})") from e
    finally:
        if not answered:  # its late answer must not pass for the next frame's
            stop()
    if kind == "no":
        raise det.NotDetected(value)
    if kind == "error":
        raise RuntimeError(f"fit process: {value}")
    return value


def _wait(proc, conn, deadline, checkpoint):
    """Until the process has something to say. NotDetected when it died or the deadline passed."""
    while not conn.poll(POLL_S):
        checkpoint()
        if proc.poll() is not None:
            raise det.NotDetected("the fit's process died")
        if time.monotonic() > deadline:
            raise det.NotDetected("the fit took too long")


def main():
    import traceback

    import cv2

    cv2.setNumThreads(1)
    conn = Connection(int(sys.argv[1]))
    conn.send("ready")
    while True:
        try:
            depth_m, K, T, mask = conn.recv()
        except EOFError:  # the node is gone
            return
        try:
            answer = ("fit", det.fit_interior(depth_m, K, T, mask))
        except det.NotDetected as e:
            answer = ("no", str(e))
        except Exception:  # noqa: BLE001 -- reported to the node, which raises it
            answer = ("error", traceback.format_exc())
        conn.send(answer)


if __name__ == "__main__":
    os.setpgrp()  # a Ctrl-C at the node's terminal ends the node, whose end ends this
    main()
