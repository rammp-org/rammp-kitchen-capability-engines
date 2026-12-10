"""The place's search in a process of its own.

A running action's node also takes in the cameras, the arm's state and /tf (its bag, the locate, self.arm), in Python
threads that share one interpreter lock with the search: the same candidates took 3 times as long there as alone
(gen_1_5, 2026-12-09). So the geometry (IK, straight lines, clearance checks: place_motion.search_here) runs in a
process with no ROS in it; the node keeps the log and a pressed Stop.

start() once, early (the process takes seconds to come up); search() for a place. A process that died, was cancelled or
overran is killed and the search refused; the next start() makes a new one.
"""

import os
import subprocess
import sys
import threading
import time
import traceback
from multiprocessing.connection import Connection, Pipe

from . import place_motion

OVERRUN_S = 1.0  # the process ends its search at the deadline by itself; this much later it is killed
UP_S = 20.0  # s, to come up
POLL_S = 0.02

_lock = threading.Lock()
_worker = None  # (subprocess, our end of the pipe, the arm model's URDF text)


def start(tip_past_tool):
    """The process running, or a new one coming up, with this node's arm model. Returns at once."""
    from capability_engine import sim

    global _worker
    with _lock:
        if _worker is not None and _worker[0].poll() is None:
            return
        ours, theirs = Pipe()
        proc = subprocess.Popen(
            [sys.executable, "-m", "microwave_place.plan_worker", str(theirs.fileno())],
            pass_fds=[theirs.fileno()],
            stdin=subprocess.DEVNULL,
        )
        theirs.close()
        urdf = sim._MODEL_PROVIDER()  # the text this process's own copy of the arm is made from
        ours.send(dict(warm=True, urdf=urdf, tip_past_tool=float(tip_past_tool)))
        _worker = (proc, ours, urdf)


def running():
    """Whether start() was called and its process lives."""
    return _worker is not None and _worker[0].poll() is None


def stop():
    """Kill the process, if any."""
    global _worker
    with _lock:
        worker, _worker = _worker, None
    if worker is not None:
        worker[0].kill()
        worker[0].wait()
        worker[1].close()


def _bodies(model, checker):
    """The checker's boxes as (name, full extents, position, orientation) in the sim's world."""
    import pybullet as p

    cid = model.rb.physics_client_id
    out = []
    for body, name in checker.bodies:
        shapes = p.getCollisionShapeData(body, -1, physicsClientId=cid)
        if len(shapes) != 1 or shapes[0][2] != p.GEOM_BOX:
            raise place_motion.Refused(f"planning: obstacle {name} is not one box")
        pos, orn = p.getBasePositionAndOrientation(body, physicsClientId=cid)
        out.append((name, tuple(shapes[0][3]), pos, orn))
    return out


def search(model, checker, q0, oven, cfg, log, held, seconds):
    """place_motion.search_here in the process: its result, or Refused. `seconds`: the planning deadline."""
    deadline = time.monotonic() + seconds
    proc, conn, urdf = _worker
    job = dict(
        urdf=urdf,
        tip_past_tool=model.tip_past_tool,
        bodies=_bodies(model, checker),
        grasp_pitch=held.grasp_pitch,
        q0=q0,
        oven=oven,
        cfg={k: v for k, v in cfg.items() if not callable(v)},
        seconds=seconds,
    )
    checkpoint = cfg.get("checkpoint", lambda: None)
    up_by = time.monotonic() + UP_S
    finished = False
    try:
        conn.send(job)
        while True:
            checkpoint()
            if not conn.poll(POLL_S):
                if proc.poll() is not None:
                    raise place_motion.Refused(f"the planning process died (exit {proc.returncode}): try again")
                if time.monotonic() > max(deadline + OVERRUN_S, up_by if not finished else 0.0):
                    raise place_motion.Refused("the planning process did not answer in time: try again")
                continue
            kind, *rest = conn.recv()
            if kind == "log":
                log(rest[0])
            elif kind == "started":  # the search's time runs from here, not while the process came up
                up_by, deadline = 0.0, time.monotonic() + seconds
            elif kind == "done":
                finished = True
                return rest[0]
            elif kind == "refused":
                finished = True
                raise place_motion.Refused(rest[0])
            else:
                raise RuntimeError(f"planning process: {rest[0]}")
    except (EOFError, OSError) as e:
        raise place_motion.Refused(f"the planning process died ({type(e).__name__}): try again") from e
    finally:
        if not finished:  # cancelled, dead or late: nothing of this search may answer the next one
            stop()


# --- the process --------------------------------------------------------------------------------------------------


def _model(job, models):
    from capability_engine import sim

    key = (job["urdf"], job["tip_past_tool"])
    if key not in models:
        models.clear()
        sim.reset_for_tests()  # drops the sim copy of any earlier model
        sim.set_model_provider(lambda: job["urdf"])
        models[key] = place_motion.Model(job["tip_past_tool"])
        models[key].kinematics([0.0] * 7)
    return models[key]


def _run(conn, job, models):
    import pybullet as p

    model = _model(job, models)
    cid = model.rb.physics_client_id
    checker, held = place_motion.Checker(model, []), None
    try:
        for name, dims, pos, orn in job["bodies"]:
            shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[d / 2 for d in dims], physicsClientId=cid)
            body = p.createMultiBody(0, shape, basePosition=pos, baseOrientation=orn, physicsClientId=cid)
            checker.bodies.append((body, name))
        held = place_motion.Held(model)
        held.grasp_pitch = job["grasp_pitch"]
        return place_motion.search_here(
            model,
            checker,
            job["q0"],
            job["oven"],
            dict(job["cfg"]),
            lambda text: conn.send(("log", text)),
            held,
            deadline=time.monotonic() + job["seconds"],
            seconds=job["seconds"],
        )
    finally:
        checker.close()
        if held is not None:
            held.close()


def main():
    conn, models = Connection(int(sys.argv[1])), {}
    while True:
        try:
            job = conn.recv()
        except EOFError:  # the node is gone
            return
        try:
            if job.get("warm"):
                _model(job, models)
                continue
            conn.send(("started",))
            answer = ("done", _run(conn, job, models))
        except place_motion.Refused as e:
            answer = ("refused", str(e))
        except Exception:  # noqa: BLE001 -- reported to the node, which raises it
            answer = ("error", traceback.format_exc())
            if job.get("warm"):  # the next job fails the same way, and answers
                models.clear()
                continue
        conn.send(answer)


if __name__ == "__main__":
    os.setpgrp()  # a Ctrl-C at the node's terminal ends the node, whose end ends this
    main()
