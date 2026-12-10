"""The lid by grab_container's segmentation net (its `lid` class), for the look pose's own frame.

The geometry finder (wrist_finder) takes 0.4 s a frame and is only trusted within half a lid of where the
scene camera put the box, which it missed by 60-93 mm on 2026-12-07 and 12-08/09. This net found the lid in
every saved box_opening wrist frame with a lid on the box (108 frames, 2026-11-02..12-09), in ~50 ms on the
Jetson's GPU, and the top it measures through the frame's depth is within 1-2 mm of the circle aim's
(~/atdev/box-lid-net-eval on muk). On the Jetson's CPU it takes 7-8 s: without a GPU it is not used.

The node loads the model once, as it starts (serve, from Capability.__init__: 9-20 s of torch and CUDA
start-up that a run's own process could not hide behind a quick line-up, 2026-12-09), and answers each run's
process on a local socket: the run sends the colour frame, the node sends back the lids' masks, and the run
lifts them through its own depth (lid_tops). Where the node has no net (still loading, no GPU), `ready()`
says why and the caller uses the geometry finder.
"""

import os
import threading
from multiprocessing.connection import Client, Listener

import numpy as np

# grab_container's model, copied into this image (Dockerfile)
MODEL_PATH = "/module_ws/models/food_container_brim_seg.pt"
LID_CLASS = "lid"
CONF = 0.5  # grab_container's own cutoff (grasp.CONF)
TOP_PERCENTILE = 80  # the lid top: the mask's depth points at this percentile of base z (its side wall is lower)

SOCKET = "/tmp/box_opening_lid_net.sock"  # the node's and its runs' (one container)
_KEY = b"box_opening lid net"
_started = threading.Lock()


def serve(log, path=MODEL_PATH, address=SOCKET):
    """Load the model and answer runs on `address`, on a daemon thread (once per process). `log`: a callable
    taking a line (the node's logger)."""
    if _started.acquire(blocking=False):
        threading.Thread(target=_serve, args=(log, path, address), name="lid-net", daemon=True).start()


def _serve(log, path, address):
    try:
        import torch

        if not torch.cuda.is_available():
            log("lid net: not served: no GPU in this container (the node needs runtime: nvidia)")
            return
        from ultralytics import YOLO

        model = YOLO(path)
        model.predict(np.zeros((400, 640, 3), np.uint8), conf=CONF, retina_masks=True, verbose=False)  # CUDA up
        if os.path.exists(address):
            os.unlink(address)  # a socket left by an earlier node
        listener = Listener(address, authkey=_KEY)
    except Exception as e:  # noqa: BLE001 - no net: the runs use the geometry finder, as before it
        log("lid net: not served: %s" % e)
        return
    log("lid net: loaded, served on %s" % address)
    while True:
        try:
            with listener.accept() as conn:  # one frame a connection
                conn.send(lid_masks(model, conn.recv()))
        except (EOFError, OSError):
            continue  # the run went before its answer
        except Exception as e:  # noqa: BLE001 - one bad frame must not end the service
            log("lid net: a request failed: %s" % e)


def lid_masks(model, color):
    """The lids `model` finds in the BGR image `color`: [(confidence, mask: bool)]."""
    res = model.predict(color, conf=CONF, retina_masks=True, verbose=False)[0]
    return [
        (float(s), res.masks.data[i].cpu().numpy() > 0.5)
        for i, (c, s) in enumerate(zip(res.boxes.cls, res.boxes.conf, strict=True))
        if res.names[int(c)] == LID_CLASS
    ]


class _Remote:
    """The node's net, asked over its socket: lid_masks for one frame."""

    def __init__(self, address):
        self.address = address

    def masks(self, color):
        with Client(self.address, authkey=_KEY) as conn:
            conn.send(np.ascontiguousarray(color))
            return conn.recv()


def ready(address=SOCKET):
    """(the node's net, None) where it serves one, else (None, why not)."""
    if not os.path.exists(address):
        return None, "the node serves no lid net (still loading, or no GPU: its log says)"
    return _Remote(address), None


def lid_tops(net, frame):
    """The lids the net finds in a wrist frame (wrist_finder.WristFrame: BGR colour, depth in metres aligned to
    it, its intrinsics, the camera's pose in the base frame), each (confidence, top z in the base frame, (x, y) of
    the mask's top points' centroid), best first. A lid whose mask has no depth is left out."""
    out = []
    for s, mask in net.masks(frame.color):
        pts = _lifted(mask, frame)
        if len(pts) < 50:
            continue
        top_z = float(np.percentile(pts[:, 2], TOP_PERCENTILE))
        xy = pts[pts[:, 2] > top_z - 0.010, :2].mean(0)
        out.append((s, top_z, (float(xy[0]), float(xy[1]))))
    return sorted(out, key=lambda t: -t[0])


def _lifted(mask, frame):
    """The mask's pixels with depth, in the base frame: (N, 3)."""
    depth = np.asarray(frame.depth, float)
    v, u = np.nonzero(mask[: depth.shape[0], : depth.shape[1]])
    z = depth[v, u]
    ok = np.isfinite(z) & (z > 0.05) & (z < 1.5)
    u, v, z = u[ok], v[ok], z[ok]
    k = np.asarray(frame.k, float)
    pc = np.stack([(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z], 1)
    return pc @ np.asarray(frame.rot_cam, float).T + np.asarray(frame.trans_cam, float)
