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

from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from .. import items as itm
from .. import routes
from .. import shelf_grab as sg
from . import NoWrist, pose
from ._backoff import BACKOFF_MAX_STEPS, BACKOFF_STEP_M, mask_clipped, step_back_ee

# Alex 2026-12-09 Demo #1: stop 19 cm behind #142's 8 cm pre-grasp (= 27 cm from grasp point,
# camera ~35 cm from can) so the full can + shelf fit cleanly inside the wrist frame for close-up
# segmentation before moving in to grasp.
CAN_LOOK_BACK_M = 0.19
CAN_REFINE_MAX_SHIFT_M = 0.15


def _save_can_closeup(wrist, seg, front, item, matched, log, step: int) -> None:
    """Save the close-up wrist RGB frame with detected masks/boxes to /tmp/fpm_refine for review."""
    try:
        import cv2

        out_dir = Path("/tmp/fpm_refine")
        out_dir.mkdir(parents=True, exist_ok=True)
        wf = wrist.latest() if hasattr(wrist, "latest") else None
        if wf is None or wf.color is None:
            return
        bgr = np.ascontiguousarray(wf.color[:, :, ::-1]).copy()
        for _mid, cls, score, box in seg.dets or ():
            x0, y0, x1, y1 = (int(round(float(v))) for v in box)
            cv2.rectangle(bgr, (x0, y0), (x1, y1), (0, 220, 255), 2)
            cv2.putText(
                bgr,
                f"{cls} {float(score):.2f}",
                (x0, max(16, y0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 255),
                2,
            )
        tag = f"{time.strftime('%Y%m%d-%H%M%S')}_{item.item_id}_step{step}.png"
        p = out_dir / tag
        cv2.imwrite(str(p), bgr)
        log(f"grab: saved close-up can frame -> {p}")
    except Exception:  # noqa: BLE001 -- debug save must never interrupt a grab
        pass


class CanStrategy:
    route = sg.CAN
    # Wait for the first still frame (settle_s=0.0) before running the close-up wrist segmentation
    settle = True
    settle_s = 0.0
    # pre-open the fingers in parallel with the move-out trajectory (self.arm gripper=, PR #126)
    move_out_gripper = 0.0

    def __init__(self, *, world=None, base_ok=None, execute=True, robot_description=None, **_):
        self.world, self.execute = world, bool(execute)
        self.base_ok = base_ok or (lambda: None)
        self.robot_description = robot_description
        self.warmed = {}  # (item_id, its centre) -> what warm found (the pre-look pose)

    def pre_look(self, item, front, cfg, env=None) -> np.ndarray:
        p_pre, R = sg.can_pre_pose(item, front, cfg)
        # Pull back CAN_LOOK_BACK_M along -approach so the wrist camera frames the entire can
        p_look = np.asarray(p_pre, dtype=float) - CAN_LOOK_BACK_M * np.asarray(R, dtype=float)[:, 2]
        return pose(p_look, R)

    def warm(self, item, front, cfg, env=None) -> None:
        if _key(item) in self.warmed:
            return
        sg._libs()  # #142's and #146's modules: their first import is the slow part
        if self.robot_description is not None:
            urdf = self.robot_description()
            sg.tool_model(urdf)
            sg._gripper(urdf)
        self.warmed[_key(item)] = self.pre_look(item, front, cfg)

    def _refine_closeup(self, item, front, cfg, arm, ctx, log, env):
        """Take a close-up wrist picture of the can at pre_look; if its mask is cut off at any
        image edge, back EE 8 cm straight out and re-take until the full can is inside the frame.
        Returns the refined Item (or the original item if no wrist camera is available)."""
        wrist = None if env is None else getattr(env, "wrist", None)
        if wrist is None or isinstance(wrist, NoWrist) or not hasattr(wrist, "segment"):
            return item
        urdf = self.robot_description() if self.robot_description is not None else None
        prompts = [str(item.cls)]
        if str(item.cls).lower() != "can":
            prompts.append("can")
        thr = float(cfg.get("scan_sam3_threshold", 0.4))
        erode_px = int(cfg.get("scan_mask_erode_px", 2))
        z_range = tuple(float(v) for v in cfg.get("scan_depth_range_m", (0.1, 1.2)))
        c_est = np.asarray(item.center, dtype=float)

        best_item = None
        for step in range(BACKOFF_MAX_STEPS + 1):
            ctx.checkpoint()
            ctx.progress("detect", 0.0, f"Looking closely at the {item.cls}")
            seg, why = wrist.segment(prompts, thr)
            if seg is None:
                log(f"grab: close-up can look failed ({why}); keeping scan estimate")
                break
            labels = np.asarray(seg.labels)
            found, _notes = itm.items_from_masks(
                labels,
                seg.dets,
                np.asarray(seg.depth_m, dtype=float),
                np.asarray(seg.K_depth, dtype=float),
                np.asarray(seg.T_S_cam, dtype=float),
                front,
                erode_px=erode_px,
                z_range=z_range,
                stamp_ns=0,
            )
            # Match detection nearest our expected can center (within CAN_REFINE_MAX_SHIFT_M)
            matched_det = None
            matched_it = None
            best_d = CAN_REFINE_MAX_SHIFT_M
            for cand in found:
                d = float(np.linalg.norm(np.asarray(cand.center, dtype=float) - c_est))
                if d <= best_d:
                    best_d = d
                    matched_it = cand
            # Find corresponding raw mask for edge-clip check
            if matched_it is not None:
                for mid, _cls, _sc, box in seg.dets or ():
                    if list(box) == list(matched_it.box):
                        matched_det = (mid, box)
                        break
            elif seg.dets:
                top_det = max(seg.dets, key=lambda x: float(x[2]))
                matched_det = (top_det[0], top_det[3])

            _save_can_closeup(wrist, seg, front, item, matched_it, log, step)

            clipped = (
                mask_clipped(labels == int(matched_det[0]))
                if matched_det is not None
                else ["not_seen"]
            )
            if clipped and self.execute and step < BACKOFF_MAX_STEPS:
                log(
                    f"grab: can mask clipped ({', '.join(clipped)}) -- backing EE "
                    f"{BACKOFF_STEP_M * 100:.0f} cm ({step + 1}/{BACKOFF_MAX_STEPS})"
                )
                if step_back_ee(arm, front, BACKOFF_STEP_M, ctx=ctx, log=log, urdf=urdf):
                    continue
            if matched_it is not None:
                best_item = matched_it
            break

        if best_item is None:
            log("grab: close-up can look did not match a refined can; keeping scan estimate")
            return item
        shift = np.asarray(best_item.center, dtype=float) - c_est
        refined = replace(best_item, item_id=item.item_id, cls=item.cls)
        log(
            f"grab: can close-up refined to {np.round(refined.center, 3).tolist()} "
            f"(shift [{shift[0] * 100:+.1f}, {shift[1] * 100:+.1f}, {shift[2] * 100:+.1f}] cm "
            f"from scan, h={refined.size[2] * 100:.1f} cm)"
        )
        return refined

    def grasp(self, item, front, cfg, arm, ctx, log, env=None) -> dict:
        item = self._refine_closeup(item, front, cfg, arm, ctx, log, env)
        T_pre = pose(*sg.can_pre_pose(item, front, cfg))
        T_now = routes.tool_pose(arm)
        there, mm, deg = routes.at_pose(T_now, T_pre)
        presolve = None
        if there:
            presolve = sg.presolve_here()
            log(f"grab: at #142's pre-grasp ({mm:.0f} mm, {deg:.1f} deg): its IK search skipped")
        else:
            log(f"grab: {mm:.0f} mm, {deg:.1f} deg from #142's pre-grasp: moving in from picture pose")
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
