"""One computation in a child process forked from the node, its answer pickled back.

The legs the node solves itself (planning.Planner._along: IK at every point of a line or an arc, then the door checks)
and each look's handle fit (_door.open_door._fit: open3d and numpy on the wrist frame) are Python and numpy. In the
node they share the interpreter lock with the node's other threads (the executor's callbacks: cameras, the rosbag
recorder, the UI), and every hand-over of the lock waits on them. Offline, one hook pull's 48 IK points and 45 door
checks took 0.06 s alone, 0.30 s beside 4 threads doing 1 ms of Python every 5 ms, 2.6 s beside 8 (the robot's pulls
took 2.2 to 2.6 s each on 2026-12-08), and 0.09 s in a forked child beside any of them. A forked child has its own
interpreter and lock, and nothing else runs in it.

The child runs only the computation: it logs nothing (a caller collects its say() lines and replays them), makes no
planner request and touches nothing of ROS (a lock another thread held when the process forked is held for ever in the
child). It ends with os._exit, so no exit handler of the node runs in it.
"""

import os
import pickle
import select
import signal
import time

POLL_S = 0.02  # how often the parent runs `poll` (the action's cancel and the planning deadline) while it waits
# A child that has not answered in this long is killed and the caller solves the leg itself (a child stuck on a lock
# held at the fork). A hook pull's leg takes ~0.1 s in a child, and took 2.2-2.6 s in the node's planning thread.
TIMEOUT_S = 10.0


class NoAnswer(Exception):
    """The child gave no answer: the fork failed, the child raised, or it died. The caller runs the work itself."""


def run(work, poll=None, timeout_s=None):
    """`work()` in a forked child; returns what it returned. `poll()` runs here every POLL_S while the child works:
    whatever it raises (a cancel, a deadline) kills the child and is raised here. NoAnswer when the child gave no
    answer (within `timeout_s`, default TIMEOUT_S), with why."""
    timeout_s = TIMEOUT_S if timeout_s is None else float(timeout_s)
    r, w = os.pipe()
    try:
        pid = os.fork()
    except OSError as e:
        os.close(r)
        os.close(w)
        raise NoAnswer(f"fork failed: {e}") from e
    if pid == 0:  # the child
        code = 1
        try:
            # the node's handlers, inherited, would begin the node's stop in here: a signal ends the child
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            os.close(r)
            try:
                out = (True, work())
            except BaseException as e:  # noqa: BLE001 -- reported to the parent, which runs the work itself
                out = (False, f"{type(e).__name__}: {e}")
            data = memoryview(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))
            while data:
                data = data[os.write(w, data) :]
            code = 0
        finally:
            os._exit(code)
    os.close(w)
    chunks, give_up = [], time.monotonic() + timeout_s
    try:
        while True:
            ready, _, _ = select.select([r], [], [], POLL_S)
            if ready:
                chunk = os.read(r, 1 << 20)
                if not chunk:
                    break
                chunks.append(chunk)
            else:
                if poll is not None:
                    poll()
                if time.monotonic() > give_up:
                    os.kill(pid, signal.SIGKILL)
                    raise NoAnswer(f"no answer in {timeout_s:g} s")
    except BaseException:
        os.kill(pid, signal.SIGKILL)
        raise
    finally:
        os.close(r)
        _reap(pid)
    try:
        ok, value = pickle.loads(b"".join(chunks))
    except Exception as e:  # noqa: BLE001 -- the child died before it had written its answer
        raise NoAnswer(f"the child died without an answer ({type(e).__name__})") from e
    if not ok:
        raise NoAnswer(f"the child raised {value}")
    return value


def _reap(pid):
    while True:
        try:
            os.waitpid(pid, 0)
            return
        except InterruptedError:
            continue
        except ChildProcessError:
            return
