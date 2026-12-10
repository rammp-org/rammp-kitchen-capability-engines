"""Planning searches in forked worker processes, their results taken in order. No rclpy: tests offline.

A forked worker is a copy of the node's process at the fork (the PyBullet sim, the model, the chair boxes), running
only the search: no ROS callbacks compete with it for the interpreter, and several candidates are searched at once.
Only the parent talks to the arm and the planner. The results come back in the jobs' order, so a caller that takes
the first that passes picks what a search in its own process, one job after another, would have picked.
"""

import contextlib
import multiprocessing
import signal
import time

RESULT_TIMEOUT_S = 60.0  # no job's result for this long: one is lost (the pool never says), refused

_FN = None  # the job function, set before the pool forks: the workers inherit it (it is never pickled)


def _worker_init():
    """A forked worker dies on SIGTERM, which is how the pool ends it: the node's own handler, inherited, only begins
    the node's stop."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def _call(i):
    """(True, _FN(i)), or (False, the exception it raised): the parent decides what each means."""
    try:
        return True, _FN(i)
    except Exception as e:  # sent back as the job's result, raised or handled in the parent
        return False, e


def _results(fn, n, checkpoint, refused):
    """In this process, one job after another, each only when the one before has been taken (as a plain loop)."""
    for i in range(n):
        checkpoint()
        try:
            yield True, fn(i)
        except refused as e:
            yield False, e


def _ordered(results, n, checkpoint, refused, timeout_s):
    for _ in range(n):
        asked = time.monotonic()
        while True:  # a cancel raises here, and leaving the caller's block ends the workers
            checkpoint()
            try:
                got = results.next(timeout=0.2)
                break
            except multiprocessing.TimeoutError:
                if time.monotonic() - asked > timeout_s:
                    raise refused(
                        f"the plan search stopped answering ({timeout_s:.0f} s without a result: a worker lost?) "
                        "-- nothing moved"
                    ) from None
        yield got


@contextlib.contextmanager
def in_order(fn, n, workers, checkpoint, refused, timeout_s=RESULT_TIMEOUT_S):
    """An iterator over (ok, value) for fn(0), ..., fn(n - 1) in that order: (True, its result) or (False, the
    exception it raised). workers > 0: computed in min(workers, n) forked processes, all started at once (a worker's
    `refused` and every other exception come back as its value); 0: here, each job run only when the one before has
    been taken, and only `refused` is caught. `checkpoint` is called while waiting (a cancel raised there ends the
    search); no result for timeout_s raises `refused`. Leaving the block ends the workers."""
    global _FN
    if workers <= 0 or n == 0:
        yield _results(fn, n, checkpoint, refused)
        return
    if _FN is not None:
        raise RuntimeError("a forked search is already running in this process")
    _FN = fn
    try:
        with multiprocessing.get_context("fork").Pool(min(workers, n), _worker_init) as pool:
            yield _ordered(pool.imap(_call, range(n)), n, checkpoint, refused, timeout_s)
    finally:
        _FN = None
