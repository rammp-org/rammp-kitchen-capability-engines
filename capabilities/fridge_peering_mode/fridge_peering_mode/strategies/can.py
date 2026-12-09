"""The can (docs/grab-pipeline-spec.md, step 3): #142's grab_can from its own pre-grasp.

pre_look  #142's pre-grasp (shelf_grab.can_pre_pose): its first, longest stand-off from the
          grasp point grab_can_height_frac up the can, the scene moved by
          grab_can_scene_offset_m (Alex's float demonstration, snorlax 12-09 run 16: the can
          and the fridge's model together, so the wall checks see the can where the gripper
          will). The move out ends on it.
warm      #142's and #146's code imported, the arm's tool model (#142's IK and FK) and the
          gripper's hulls (the push's wall check) built, the pre-grasp pose solved, and the
          push and raise followed from the move out's end joints and body-checked
          (shelf_grab.presolve_ahead): what the grab's first seconds did, done while the arm
          moves. No settle after the move out (`settle`): nothing here reads the camera.
grasp     shelf_grab.grab_selected (#142's push to the palm's touch, close, raise). Standing
          on the pre-grasp (within routes.AT_POSE_M / AT_POSE_DEG), #142's pre-grasp IK search
          is skipped (shelf_grab.presolve_here: snorlax 12-09, 2 s idle, over 10 s at load 20);
          elsewhere (the route had no leg to it) #142's own search runs, as before. Right after
          #142 closes (its `held` hook, before the raise) the gripper closed to
          grab_container_empty_grip or more is a miss, as the container's: it reopens to #142's
          own opening (GRIP_OPEN, the one it pushed in with) and the grab fails with
          shelf_grab.MISSED, nothing lifted (the pipeline reverses its path, looks again and
          grasps once more: recovery.py).
"""

from __future__ import annotations

import numpy as np

from .. import routes
from .. import shelf_grab as sg
from . import pose


class CanStrategy:
    route = sg.CAN
    # no settle after the move out: the can's grasp reads no camera, and #142 streams its push
    # right after its own move to the pre-grasp with none (reviewer 12-09: 0.32 s of waiting)
    settle = False
    # pre-open the fingers in parallel with the move-out trajectory (self.arm gripper=, PR #126)
    move_out_gripper = 0.0

    def __init__(self, *, world=None, base_ok=None, execute=True, robot_description=None, **_):
        self.world, self.execute = world, bool(execute)
        self.base_ok = base_ok or (lambda: None)
        self.robot_description = robot_description
        self.warmed = {}  # (item_id, its centre) -> what warm found (the pre-grasp pose)

    def pre_look(self, item, front, cfg, env=None) -> np.ndarray:
        p, R = sg.can_pre_pose(item, front, cfg)
        return pose(p, R)

    def warm(self, item, front, cfg, env=None) -> None:
        if _key(item) in self.warmed:
            return
        sg._libs()  # #142's and #146's modules: their first import is the slow part
        if self.robot_description is not None:
            urdf = self.robot_description()
            sg.tool_model(urdf)
            sg._gripper(urdf)
        self.warmed[_key(item)] = self.pre_look(item, front, cfg)
        if self.robot_description is not None and getattr(env, "q_pre", None) is not None:
            sg.presolve_ahead(item, front, cfg, env.q_pre, self.robot_description(), env.above,
                              measure=getattr(env, "measure", None))  # fmt: skip

    def grasp(self, item, front, cfg, arm, ctx, log, env=None) -> dict:
        T_pre = self.warmed.get(_key(item))
        if T_pre is None:
            T_pre = self.pre_look(item, front, cfg)
        T_now = routes.tool_pose(arm)
        there, mm, deg = routes.at_pose(T_now, T_pre)
        presolve = None
        if there:
            presolve = sg.presolve_here()
            log(f"grab: at #142's pre-grasp ({mm:.0f} mm, {deg:.1f} deg): its IK search skipped")
        else:
            log(f"grab: {mm:.0f} mm, {deg:.1f} deg from #142's pre-grasp: its own search")
        above = None if env is None else env.above
        log(f"grab: {sg.above_note(item, front, cfg, above)}")
        return sg.grab_selected(
            item, front=front, cfg=cfg, arm=arm, ctx=ctx, log=log, world=self.world,
            execute=self.execute, above=above, base_ok=self.base_ok, presolve=presolve,
            held=miss_check(arm, cfg, log, on_held=getattr(ctx, "gripper_closed", None)),
        )  # fmt: skip


def miss_check(arm, cfg, log, on_held=None):
    """#142's `held` (called right after its close): the gripper closed to
    grab_container_empty_grip or more is nothing between the fingers: reopened to #142's GRIP_OPEN
    and grasp.Abort with shelf_grab.MISSED (the module's docstring). When holding, calls `on_held()`
    immediately so the pipeline can hand back reverse joystick right away."""
    empty = float({**sg.PARAMS, **cfg}["grab_container_empty_grip"])

    def held():
        from grab_container import grasp

        pos = float(arm.gripper_state().position)
        if pos < empty:
            log(f"grab: the gripper closed on the can at {pos:.3f}")
            if on_held is not None:
                on_held()
            return
        arm.gripper(grasp.GRIP_OPEN, timeout_s=grasp.GRIP_SETTLE_S, force=grasp.GRIP_FORCE,
                    speed=grasp.GRIP_SPEED)  # fmt: skip
        raise grasp.Abort(
            f"{sg.MISSED}: the gripper closed to {pos:.3f} on the can (grab_container_empty_grip "
            f"{empty:g}), reopened; nothing lifted"
        )

    return held


def _key(item):
    """An item as warmed: its id where it is (the chair's drive-in moves it)."""
    return item.item_id, tuple(round(float(v), 4) for v in item.center)


def make(**deps) -> CanStrategy:
    return CanStrategy(**deps)
