"""The arm driver's contact stop around a task's contact phase.

The driver (kinova-gen3-ros2, docs/interface.md "Contact stops") halts a goal (-11, "unexpected contact") once a
joint's estimated external torque passes its threshold. Its default profile, [16, 16, 12, 12, 4, 4, 4] N.m for joints
1..7, is what stops the arm on a collision, and it stays the default. A door pull or push loads the wrist past it, so
a task raises the thresholds it needs for its contact phase only (PROFILE_CUSTOM, seven values) and puts the default
back when the phase ends, however it ends: the driver holds a setting until the next call, across goals.

A driver that refuses (contact_detection off; a value over its contact_thresholds_ceiling, which it refuses rather
than clamps), doesn't answer, or a call that fails never stops the task: it runs on the thresholds the driver has,
and the log says so. A default that did not come back is asked for again by the next restore(): a node calls it
when each action starts as well as when its contact ends.
"""

import contextlib
import math
import time

SERVICE = "/set_contact_thresholds"
WAIT_S = 2.0  # for the service to be there, and again for its answer


def parameter(name, values):
    """A node parameter's seven thresholds (N.m, joints 1..7) as floats; ValueError naming it otherwise."""
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError):
        out = []
    if len(out) != 7 or not all(math.isfinite(v) and v > 0 for v in out):
        raise ValueError(f"{name} must be 7 contact thresholds (N.m > 0, joints 1..7), not {values!r}")
    return out


class ContactThresholds:
    """One node's calls to the driver's /set_contact_thresholds, with `arm`'s control token."""

    def __init__(self, node, arm):
        self.node, self.arm = node, arm
        self._client = None
        self._raised = False  # a custom request went out and the default has not been confirmed back

    def _set(self, custom):
        """PROFILE_CUSTOM with `custom`, or PROFILE_DEFAULT (None). (accepted, what the driver said); accepted is
        None where the request went out and no answer came in time (the driver may still have applied it)."""
        try:
            from rammp_arm_interfaces.srv import SetContactThresholds
        except ImportError:
            return False, "these interfaces have no SetContactThresholds (rammp_arm_interfaces too old)"
        sent = False
        try:
            if self._client is None:
                self._client = self.node.create_client(SetContactThresholds, SERVICE)
            if not self._client.wait_for_service(timeout_sec=WAIT_S):
                return False, f"{SERVICE} does not answer"
            req = SetContactThresholds.Request()
            req.profile = req.PROFILE_DEFAULT if custom is None else req.PROFILE_CUSTOM
            req.custom = [] if custom is None else [float(v) for v in custom]
            token = getattr(getattr(self.arm, "_driver", None), "token", None)
            if token is not None:
                req.token = list(token)
            future = self._client.call_async(req)
            sent = True
            deadline = time.monotonic() + WAIT_S
            while not future.done() and time.monotonic() < deadline:
                time.sleep(0.02)
            if not future.done():
                self._client.remove_pending_request(future)  # a late answer has nobody waiting for it
                return None, f"{SERVICE} did not answer in {WAIT_S:.0f} s"
            got = future.result()
            return bool(got.accepted), str(got.message or "") or f"thresholds now {list(got.thresholds)} N.m"
        except Exception as error:  # noqa: BLE001 -- the thresholds never stop a task, nor hide how it ended
            return (None if sent else False), f"{SERVICE} failed: {error!r}"

    def raise_to(self, thresholds):
        """The contact phase starts: the driver's thresholds to `thresholds` (N.m, joints 1..7)."""
        accepted, said = self._set(thresholds)
        self._raised = self._raised or accepted is not False
        self.node.get_logger().info(f"contact stop: task thresholds {'on' if accepted else 'NOT set'} ({said})")

    def restore(self):
        """The contact phase is over: the driver's default profile back. Asks nothing where nothing was raised."""
        if not self._raised:
            return
        accepted, said = self._set(None)
        self._raised = not accepted
        # one line per severity: rclpy refuses a second severity from the same line (ValueError), which here replaced
        # how the task ended (12-08 close_base: a refused restore under the e-stop after one that came back)
        if accepted:
            self.node.get_logger().info(f"contact stop: default profile back ({said})")
        else:
            self.node.get_logger().error(f"contact stop: default profile NOT restored ({said})")

    @contextlib.contextmanager
    def during(self, thresholds):
        """`thresholds` for the length of the block, the default after it, also when it raises."""
        self.raise_to(thresholds)
        try:
            yield
        finally:
            self.restore()
