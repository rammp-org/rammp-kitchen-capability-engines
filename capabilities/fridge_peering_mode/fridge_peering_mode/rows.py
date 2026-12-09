"""Shelf view's rows and the selected item.

A row is the items at about the same height, found from the items themselves (not measured
shelves), so there are no empty rows: items are sorted by their bottom height and a new row starts
wherever the next bottom is more than row_gap_m below the last one. Rows are ordered top to bottom;
the items in a row left to right as the user sees them (lateral, + = left, decreasing).

Shelf holds the rows and the selection (exactly one selected item while a row is shown): a step
left / right moves it within the row, up / down to the next row, onto the item there nearest
across to the one selected. Removing items (gone on a re-detect) selects a neighbour, and a row
that empties disappears.

Pure: Items (items.py) in, indices out. No ROS.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LEFT, RIGHT, UP, DOWN = "left", "right", "up", "down"  # as gestures.py


@dataclass
class Row:
    row_id: int  # stable for the run (the planned views are keyed on it)
    items: list = field(default_factory=list)  # left to right as the user sees them

    @property
    def bottom(self) -> float:
        return min(i.bottom for i in self.items)

    def centroid(self) -> np.ndarray:
        return np.mean([np.asarray(i.center) for i in self.items], axis=0)


def left_to_right(items) -> list:
    return sorted(items, key=lambda i: -i.lateral)


def group_rows(items, gap_m: float) -> list:
    """Rows of `items`, top to bottom (row_id 0 at the top)."""
    rows, last = [], None
    for item in sorted(items, key=lambda i: -i.bottom):
        if last is None or last - item.bottom > gap_m:
            rows.append([])
        rows[-1].append(item)
        last = item.bottom
    return [Row(k, left_to_right(r)) for k, r in enumerate(rows)]


def closest_row(rows, point) -> int:
    """The index of the row whose items' centroid is closest to `point` (in S: the arm's base is
    its origin)."""
    p = np.asarray(point, dtype=float)
    return int(np.argmin([np.linalg.norm(r.centroid() - p) for r in rows]))


def row_name(index: int, count: int) -> str:
    """How the user hears row `index` of `count` (top to bottom): "top", "bottom", "middle",
    else "row 3"."""
    if count > 1 and index == 0:
        return "top"
    if count > 1 and index == count - 1:
        return "bottom"
    if count == 3:
        return "middle"
    return f"row {index + 1}"


class Shelf:
    """The rows shown and the one selected item."""

    def __init__(self, rows, row: int = 0, col: int | None = None):
        self.rows = [Row(r.row_id, list(r.items)) for r in rows if r.items]
        if not self.rows:
            raise ValueError("no rows")
        self.row = min(max(row, 0), len(self.rows) - 1)
        n = len(self.rows[self.row].items)
        self.col = (n - 1) // 2 if col is None else min(max(col, 0), n - 1)

    @property
    def current(self) -> Row:
        return self.rows[self.row]

    @property
    def selected(self):
        return self.current.items[self.col]

    def items(self) -> list:
        return [i for r in self.rows for i in r.items]

    def can_step(self, d: str) -> bool:
        if d == LEFT:
            return self.col > 0
        if d == RIGHT:
            return self.col < len(self.current.items) - 1
        if d == UP:
            return self.row > 0
        if d == DOWN:
            return self.row < len(self.rows) - 1
        return False

    def step(self, d: str) -> bool:
        """Move the selection one step `d`; True when the row changed. A step that can't be made
        changes nothing."""
        if not self.can_step(d):
            return False
        if d in (LEFT, RIGHT):
            self.col += -1 if d == LEFT else 1
            return False
        self._go_row(self.row + (-1 if d == UP else 1), self.selected.lateral)
        return True

    def select(self, item_id: str) -> bool | None:
        """Select the item `item_id` (a tap on it): True when the row changed, False when not,
        None when no shown row has it (nothing changes)."""
        for r, row in enumerate(self.rows):
            for c, item in enumerate(row.items):
                if item.item_id == item_id:
                    changed = r != self.row
                    self.row, self.col = r, c
                    return changed
        return None

    def _go_row(self, row: int, lateral: float) -> None:
        self.row = row
        items = self.current.items
        self.col = int(np.argmin([abs(i.lateral - lateral) for i in items]))

    def remove(self, ids) -> bool:
        """Drop the items `ids`. A dropped selection moves to its neighbour in the row (the next one
        to the right, else the left); a row left empty disappears and the selection goes to the
        nearest row, onto the item nearest across. True when the shown row changed (or nothing
        is left: then `empty`)."""
        ids = set(ids)
        if not ids:
            return False
        shown, sel = self.current.row_id, self.selected
        for r in self.rows:
            if r.row_id == shown:
                before = [i.item_id for i in r.items]
            r.items = [i for i in r.items if i.item_id not in ids]
        kept = [k for k, r in enumerate(self.rows) if r.items]
        old_index = self.row
        self.rows = [self.rows[k] for k in kept]
        if not self.rows:
            return True
        if shown in [r.row_id for r in self.rows]:
            self.row = [r.row_id for r in self.rows].index(shown)
            items = self.current.items
            if sel.item_id in [i.item_id for i in items]:
                self.col = [i.item_id for i in items].index(sel.item_id)
            else:  # the next survivor to its right in the old order, else the last
                after = before[before.index(sel.item_id) + 1 :]
                right = [i for i in items if i.item_id in after]
                self.col = items.index(right[0]) if right else len(items) - 1
            return False
        # the shown row emptied: the row that took its place (the one below), else the one above
        below = sum(1 for k in kept if k < old_index)
        self._go_row(min(below, len(self.rows) - 1), sel.lateral)
        return True

    @property
    def empty(self) -> bool:
        return not self.rows

    def index_of(self, row_id: int) -> int:
        return [r.row_id for r in self.rows].index(row_id)
