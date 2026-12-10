"""Two round buttons floating over the app: Home above its magnifier, the gripper above its eye.

They are on the screen whenever the magnifier is. Home: the arm goes home, the gripper as it is;
while it moves the button is Stop. The gripper's says what a tap does, OPEN or CLOSE. Both are
dimmed, and a tap does nothing, while a task runs or link.py is not there. Only the standard
library (Python, Tk, libX11).
"""

import argparse
import ctypes
import itertools
import math
import socket
import tkinter as tk
from pathlib import Path

IMG = Path(__file__).parent / "img"
SIZE = 120
FROM_LEFT, FROM_RIGHT, ABOVE = 36, 51, 144  # 24 px above the app's eye and magnifier
SLATE = "#28324e"
SHAPE_BOUNDING, SHAPE_SET = 0, 0


class XRect(ctypes.Structure):
    _fields_ = [("x", ctypes.c_short), ("y", ctypes.c_short)] + [
        ("w", ctypes.c_ushort),
        ("h", ctypes.c_ushort),
    ]


def cut(window, w, h, radius):
    """Cut the window's corners off to `radius` (X SHAPE), so it is round over the app."""
    rows = (XRect * h)()
    for y in range(h):
        edge = max(radius - y - 0.5, y + 0.5 - (h - radius), 0.0)
        inset = math.ceil(radius - math.sqrt(max(radius * radius - edge * edge, 0.0)))
        rows[y] = XRect(inset, y, max(w - 2 * inset, 0), 1)
    x11, xext = ctypes.CDLL("libX11.so.6"), ctypes.CDLL("libXext.so.6")
    x11.XOpenDisplay.restype = ctypes.c_void_p
    display = ctypes.c_void_p(x11.XOpenDisplay(None))
    window.update_idletasks()
    # Tk's window and the ones it sits in, up to the screen itself: the outermost is the one seen
    wid, ids = ctypes.c_ulong(window.winfo_id()), []
    root, parent, kids, n = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.c_void_p(), ctypes.c_uint()
    while True:
        ids.append(wid.value)
        refs = [ctypes.byref(v) for v in (root, parent, kids, n)]
        if not x11.XQueryTree(display, wid, *refs):
            break
        if kids:
            x11.XFree(kids)
        if parent.value in (0, root.value):
            break
        wid = ctypes.c_ulong(parent.value)
    for wid in ids:
        xext.XShapeCombineRectangles(
            display, ctypes.c_ulong(wid), SHAPE_BOUNDING, 0, 0, rows, h, SHAPE_SET, 0
        )
    x11.XFlush(display)
    x11.XCloseDisplay(display)


class Magnifier:
    """Finds the app's magnifier on the screen, by its icon's white and dark pixels."""

    X, USUAL_Y, W, H, ENOUGH = 909, 1356, 120, 116, 0.9
    ALL_PLANES, Z_PIXMAP = ctypes.c_ulong(-1), 2

    def __init__(self):
        # white where the icon is, black where it is not, grey where it is not looked at
        look = tk.PhotoImage(file=str(IMG / "magnifier.png"))
        at = {0: [], 255: []}
        for p in itertools.product(range(self.W), range(self.H)):
            at.get(look.get(*p)[0], []).append(p)
        self.dark, self.white, self.y = at[0], at[255], self.USUAL_Y
        x = self.x11 = ctypes.CDLL("libX11.so.6")
        x.XOpenDisplay.restype = x.XGetImage.restype = ctypes.c_void_p
        x.XDefaultRootWindow.restype = x.XGetPixel.restype = ctypes.c_ulong
        self.display = ctypes.c_void_p(x.XOpenDisplay(None))
        self.screen = ctypes.c_ulong(x.XDefaultRootWindow(self.display))
        self.tall = x.XDisplayHeight(self.display, x.XDefaultScreen(self.display))

    def find(self, everywhere):
        """Its top, or None. Where it last was, else (`everywhere`) anywhere up and down."""
        if self._match(self.y, self.H):
            return self.y
        tops = self._match(0, self.tall) if everywhere else []
        if tops:
            self.y = tops[len(tops) // 2]
            return self.y
        return None

    def _match(self, top, tall):
        """The tops at which the icon is found in `tall` rows of the screen from `top`."""
        grab = self.x11.XGetImage
        size = (ctypes.c_uint(self.W), ctypes.c_uint(tall), self.ALL_PLANES, self.Z_PIXMAP)
        image = ctypes.c_void_p(grab(self.display, self.screen, self.X, top, *size))
        if not image:
            return []
        try:
            return [top + y for y in range(tall - self.H + 1) if self._is_it(image, y)]
        finally:
            self.x11.XDestroyImage(image)

    def _is_it(self, image, y):
        def rgb(point):
            v = self.x11.XGetPixel(image, point[0], y + point[1])
            return v >> 16 & 255, v >> 8 & 255, v & 255

        for points, right in (
            (self.white, lambda p: min(p) >= 200),
            (self.dark, lambda p: max(p) <= 160),
        ):
            misses, allowed = 0, (1 - self.ENOUGH) * len(points)
            for point in points:
                misses += not right(rgb(point))
                if misses > allowed:
                    return False
        return True


class Round:
    """One round button. `tap(state)` at the lift of a tap; Stop ("moving") at the touch."""

    def __init__(self, root, x, pics, off, tap):
        self.state, self.frame, self.down, self.shown = "off", 0, False, False
        self.pics, self.off, self.tap = pics, off, tap
        self.turning = sorted(n for n in pics if n.startswith("moving"))
        self.window = tk.Toplevel(root)
        self.window.withdraw()
        self.window.overrideredirect(True)
        self.x, self.y = x, None
        self.label = tk.Label(self.window, image=pics[off], bd=0, bg=SLATE)
        self.label.pack()
        self.label.bind("<ButtonPress-1>", self._press)
        self.label.bind("<ButtonRelease-1>", self._release)

    def show(self, state, y):
        """At height `y`, None: the magnifier is not on the screen. Stop stays up regardless."""
        if state != self.state:
            self.state, self.down = state, False
            self._picture()
        if y not in (None, self.y):
            self.y = y
            self.window.geometry(f"{SIZE}x{SIZE}+{self.x}+{y}")
        there = self.y is not None and (y is not None or state == "moving")
        if there != self.shown:
            self.shown = there
            if not there:
                self.window.withdraw()
                return
            self.window.deiconify()
            cut(self.window, SIZE, SIZE, SIZE / 2)

    def turn(self):
        if self.state == "moving":
            self.frame += 1
            self._picture()

    def lift(self):
        if self.shown:
            self.window.lift()

    def _picture(self):
        if self.state == "moving":
            name = self.turning[self.frame % len(self.turning)]
        elif self.state == "off":
            name = self.off
        else:
            name = self.state + ("_down" if self.down else "")
        self.label.config(image=self.pics[name])

    def _press(self, _):
        if self.state == "moving":
            self.tap("moving")
        elif self.state not in ("busy", "off"):
            self.down = True
            self._picture()

    def _release(self, event):
        if not self.down:
            return
        self.down = False
        self._picture()
        if 0 <= event.x < SIZE and 0 <= event.y < SIZE:
            self.tap(self.state)


class Buttons:
    def __init__(self, path):
        self.path, self.sock, self.buffer = path, None, b""
        self.root = tk.Tk()
        self.root.withdraw()
        pics = {p.stem: tk.PhotoImage(file=str(p)) for p in IMG.glob("[!.]*.png")}
        right = self.root.winfo_screenwidth() - SIZE - FROM_RIGHT
        says = {"ready": b"go\n", "moving": b"stop\n", "open": b"open\n", "close": b"close\n"}
        self.magnifier, self.looks, self.y = Magnifier(), 0, None
        self.states = ("off", "off")
        self.home = Round(
            self.root, right, pics, "ready_off", lambda state: self._send(says[state])
        )
        self.grip = Round(
            self.root, FROM_LEFT, pics, "grip_off", lambda state: self._send(says[state])
        )
        self._talk()
        self._animate()
        self._look()
        self._stay_on_top()
        self.root.mainloop()

    def _show(self, home, grip):
        self.states = home, grip
        self.home.show(home, self.y)
        self.grip.show(grip, self.y)

    def _look(self):
        self.looks += 1
        top = self.magnifier.find(everywhere=self.looks % 4 == 0)
        self.y = None if top is None else top - ABOVE
        self._show(*self.states)
        self.root.after(250, self._look)

    # -- link.py --

    def _send(self, cmd):
        try:
            self.sock.sendall(cmd)
        except (OSError, AttributeError):
            self._lost()

    def _lost(self):
        self.sock, self.buffer = None, b""
        self._show("off", "off")

    def _talk(self):
        wait = 50
        try:
            if self.sock is None:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(self.path)
                s.setblocking(False)
                self.sock = s
            data = self.sock.recv(4096)
            if not data:
                raise ConnectionError
            self.buffer += data
            *lines, self.buffer = self.buffer.split(b"\n")
            if lines:
                self._show(*lines[-1].decode().split())
        except BlockingIOError:
            pass
        except OSError:
            self._lost()
            wait = 1000
        self.root.after(wait, self._talk)

    def _animate(self):
        self.home.turn()
        self.root.after(50, self._animate)

    def _stay_on_top(self):
        self.home.lift()
        self.grip.lift()
        self.root.after(1000, self._stay_on_top)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--socket", default="/tmp/home_button/sock")
    Buttons(p.parse_args().socket)
