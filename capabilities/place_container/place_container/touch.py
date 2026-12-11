"""Place Mug's motion: one trajectory that doesn't stop on the way, and the touch on the way down. No ROS, no arm.

The touch is read from the hand's height, not the wrist's force. The arm is compliant on the way down: in free air the
hand follows its command, and on the table it stays while the command goes on below it. The force is estimated from the
joints' torques and drifts by several N as the arm moves, as much as a touch gives. The rule doesn't use the drink's
size or weight, or where the table is.
"""

import numpy as np
from rammp_arm import DT

FINE_S = 0.005  # s, run()'s own time step
BOXES = (0.6, 0.4)  # run()'s smoothing window: two averages, of these shares of it


def run(path, seconds, window_s):
    """(t, q, qd) every DT along the joint knots `path`, `seconds` from each to the next, every joint averaged over
    `window_s`: it starts and stops smoothly and rounds the corners instead of stopping at them. It ends exactly on the
    last knot, `window_s` later than it would unsmoothed, and no joint goes faster than between two knots."""
    path = np.asarray(path, dtype=float)
    at = np.concatenate([[0.0], np.cumsum(seconds)])
    sizes = [max(1, int(round(share * window_s / FINE_S))) for share in BOXES]
    kernel = np.ones(1)
    for n in sizes:
        kernel = np.convolve(kernel, np.ones(n) / n)
    steps = int(np.ceil(at[-1] / FINE_S)) + len(kernel)
    fine = (np.arange(steps + len(kernel) - 1) - len(kernel) + 1) * FINE_S  # before the start, the start
    q = np.stack([np.convolve(np.interp(fine, at, j), kernel, "valid") for j in path.T], axis=1)
    end = (len(q) - 1) * FINE_S
    t = np.linspace(0.0, end, max(2, int(np.ceil(end / DT))) + 1)
    q = np.stack([np.interp(t, np.arange(len(q)) * FINE_S, j) for j in q.T], axis=1)
    q[0], q[-1] = path[0], path[-1]
    qd = np.gradient(q, t, axis=0)
    qd[0] = qd[-1] = 0.0
    return t, q, qd


class Touch:
    """The drink on the table: its hand stays within `still` (m) while the command goes `behind` (m) further down.

    Going compliant, the arm first sags a few cm, then hangs there until the command has caught up with it (2 s of it on
    gen_1_5, 2026-11-13). So nothing counts for `sag_s`, and until the hand has been seen to follow its command the
    command must go `unfollowed` (m) on."""

    def __init__(self, behind=0.025, still=0.005, unfollowed=0.05, sag_s=1.2):
        self.behind, self.still, self.unfollowed, self.sag_s = behind, still, unfollowed, sag_s
        self.rows, self.followed, self.t_touch = [], False, None

    def update(self, t, z, command):
        """One reading: `t` (s since the command started down), the hand's height `z` and its command's (m). True once
        it is the touch; `t_touch` is then when the hand stopped."""
        if t < self.sag_s:
            return False
        self.rows.append((t, z, command))
        if (a := self._when_above(command + 0.01)) is not None and a[1] - z >= 0.6 * (a[2] - command):
            self.followed = True
        return self._stayed(self.behind if self.followed else self.unfollowed)

    def at_end(self):
        """update(), once the command has stopped at the bottom of its line: less of it below the hand will do."""
        return self.followed and bool(self.rows) and self._stayed(0.6 * self.behind)

    def _when_above(self, command):
        """The last reading with the command at or above `command`."""
        return next((r for r in reversed(self.rows) if r[2] >= command), None)

    def _stayed(self, behind):
        _, z, command = self.rows[-1]
        since = self._when_above(command + behind)
        if since is None or since[1] - z > self.still:
            return False
        # when it stopped: the first of the readings from which the hand has stayed
        self.t_touch = since[0]
        for t, height, _ in reversed(self.rows):
            if height - z > self.still:
                break
            self.t_touch = t
        return True
