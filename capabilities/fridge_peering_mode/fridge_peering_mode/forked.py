"""Run a pure Python/NumPy computation in a forked child process, off the ROS node's GIL.

Modeled on fridge_hook/forked.py (PR #162) and microwave/close_door.py (PR #165): on the loaded
Jetson Orin, pure-NumPy local IK inside the ROS node process contends with 24 Hz camera/UI/odom
callbacks for the GIL (stretching ~0.3 s of IK into 2-3+ s). Forking a child gives the solve its
own GIL and clean 20 ms cancel/preempt latency (parent kills the child on SIGKILL).

The child runs only pure computation: no ROS calls, no PyBullet, no logging (log lines are
returned and replayed in the parent). It resets SIGTERM/SIGINT to SIG_DFL and exits via os._exit.
"""

from __future__ import annotations

import os
import pickle
import select
import signal
import time

POLL_S = 0.02  # parent polls poll() (cancel / preempt) at 50 Hz while waiting on the child
TIMEOUT_S = 10.0  # kill child and fall back in-process if it hangs (e.g. inherited lock)


class NoAnswer(Exception):
    """The forked child produced no answer (fork failed, child raised, died, or timed out)."""


def run(work, poll=None, timeout_s: float | None = None):
    """Run `work()` in a forked child and return its pickled result. Calls `poll()` every POLL_S
    in the parent; anything `poll()` raises kills the child immediately and propagates. Raises
    NoAnswer if fork fails, the child raises/dies, or `timeout_s` elapses."""
    if not hasattr(os, "fork"):
        raise NoAnswer("os.fork unavailable")
    timeout = TIMEOUT_S if timeout_s is None else float(timeout_s)
    r, w = os.pipe()
    try:
        pid = os.fork()
    except OSError as exc:
        os.close(r)
        os.close(w)
        raise NoAnswer(f"fork failed: {exc}") from exc
    if pid == 0:
        code = 1
        try:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            os.close(r)
            try:
                payload = (True, work())
            except BaseException as exc:  # noqa: BLE001 -- reported to parent for in-process retry
                payload = (False, f"{type(exc).__name__}: {exc}")
            data = memoryview(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
            while data:
                data = data[os.write(w, data) :]
            code = 0
        finally:
            os._exit(code)
    os.close(w)
    chunks, deadline = [], time.monotonic() + timeout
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
                if time.monotonic() > deadline:
                    os.kill(pid, signal.SIGKILL)
                    raise NoAnswer(f"no answer in {timeout:g} s")
    except BaseException:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        raise
    finally:
        os.close(r)
        _reap(pid)
    try:
        ok, value = pickle.loads(b"".join(chunks))
    except Exception as exc:  # noqa: BLE001 -- child died before writing answer
        raise NoAnswer(f"child died without an answer ({type(exc).__name__})") from exc
    if not ok:
        raise NoAnswer(f"child raised {value}")
    return value


def _reap(pid: int) -> None:
    while True:
        try:
            os.waitpid(pid, 0)
            return
        except InterruptedError:
            continue
        except ChildProcessError:
            return
