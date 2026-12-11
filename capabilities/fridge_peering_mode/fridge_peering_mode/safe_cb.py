"""Safe ROS callback wrapper and thread exception hook for fridge_peering_mode.

CapabilityEngine's run() exits via os._exit(1) in its finally block whenever executor.spin_once()
raises an unhandled exception while an action is running, erasing Python's traceback. Wrapping
every ROS subscription, timer and future callback here ensures any exception is logged with its
full traceback instead of killing the executor.
"""

from __future__ import annotations

import functools
import sys
import threading
import traceback


def safe_callback(cb, log, name: str = ""):
    """Wrap `cb` so any exception is logged with its traceback and swallowed. Idempotent."""
    if cb is None or getattr(cb, "_fpm_safe", False):
        return cb
    label = name or getattr(cb, "__qualname__", None) or getattr(cb, "__name__", repr(cb))

    @functools.wraps(cb)
    def wrapped(*args, **kwargs):
        try:
            return cb(*args, **kwargs)
        except Exception:  # noqa: BLE001 -- never kill the ROS executor
            tb = traceback.format_exc()
            try:
                log.error(f"callback {label} raised (swallowed):\n{tb}")
            except Exception:  # noqa: BLE001 -- logger itself failed
                sys.stderr.write(f"callback {label} raised (swallowed):\n{tb}\n")
            return None

    wrapped._fpm_safe = True
    return wrapped


def install_thread_excepthook(log) -> None:
    """Route unhandled thread exceptions to `log.error` with full tracebacks."""
    prev = threading.excepthook

    def hook(args):
        if issubclass(args.exc_type, SystemExit):
            return
        name = getattr(args.thread, "name", "?")
        tb = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
        try:
            log.error(f"unhandled exception in thread {name}:\n{tb}")
        except Exception:  # noqa: BLE001 -- fall back to previous hook
            prev(args)

    threading.excepthook = hook
