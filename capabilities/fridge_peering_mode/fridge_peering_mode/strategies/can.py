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

import math
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import items as itm
from .. import routes
from .. import shelf_grab as sg
from . import NoWrist, pose
from ._backoff import BACKOFF_MAX_STEPS, BACKOFF_STEP_M, mask_clipped, step_back_ee, step_in_ee
from .container import WristCameraAdapter

# Demo-twin 2026-12-10 framing + live creep-in YOLO: pull pre_look slightly back (24 cm behind
# #142's 8 cm pre-grasp) so continuous YOLOE latches while gliding in, or creeps forward 5 cm
# smoothly if not yet latched, without sitting still.
CAN_LOOK_BACK_M = 0.24
CAN_LOOK_DOWN_M = 0.020
CAN_LOOK_PITCH_DOWN_DEG = 4.0
CAN_CREEP_IN_M = 0.05
CAN_REFINE_MAX_SHIFT_M = 0.15
CAN_YOLOE_WEIGHTS = "yoloe-26m-seg.pt"
CAN_YOLOE_PE = "yoloe_can_pe.pt"
CAN_WATCH_DIST_M = 0.80
CAN_MIN_MASK_FRAC = 0.014  # ~1.4% at ~45 cm lets YOLOE latch smoothly during approach/creep-in
CAN_WATCH_CONF = 0.30
CAN_STATIONARY_CONF = 0.25
CAN_YOLOE_CLASSES = ("bottle", "can")


def _resolve_model_file(name: str) -> Path | None:
    cands = [
        Path("/module_ws/share/fridge_peering_mode/models") / name,
        Path("/tmp/fpm_models") / name,
        Path(__file__).resolve().parents[2] / "models" / name,
    ]
    try:
        from ament_index_python.packages import get_package_share_directory

        cands.insert(0, Path(get_package_share_directory("fridge_peering_mode")) / "models" / name)
    except Exception:  # noqa: BLE001
        pass
    for p in cands:
        if p.is_file():
            return p
    return None


def load_can_yoloe(log=lambda s: None):
    """Load pre-prompted YOLOE-26m-seg (using precomputed 8 KB text embeddings so no CLIP or
    MobileCLIP download is needed on the robot) and warm it on one dummy frame."""
    wpath = _resolve_model_file(CAN_YOLOE_WEIGHTS)
    pepath = _resolve_model_file(CAN_YOLOE_PE)
    if wpath is None or pepath is None:
        raise FileNotFoundError(f"missing {CAN_YOLOE_WEIGHTS} or {CAN_YOLOE_PE}")
    t0 = time.monotonic()
    import torch
    from ultralytics import YOLOE

    model = YOLOE(str(wpath))
    saved = torch.load(str(pepath), map_location="cpu", weights_only=False)
    model.set_classes(list(saved["prompts"]), saved["pe"])
    dummy = np.zeros((400, 640, 3), dtype=np.uint8)
    model.predict(dummy, conf=0.25, retina_masks=True, verbose=False)
    log(f"can YOLOE: loaded and warmed {wpath.name} in {time.monotonic() - t0:.2f} s")
    return model


class CanYoloLoader:
    """Loads and warms YOLOE-26m-seg once in a background daemon thread at node startup."""

    def __init__(self, load_fn=None, log=lambda s: None):
        self._load_fn = load_can_yoloe if load_fn is None else load_fn
        self._log = log
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._started = False
        self._model = None
        self._error = ""

    def start(self) -> CanYoloLoader:
        with self._lock:
            if self._started:
                return self
            self._started = True
        threading.Thread(target=self._run, name="can_yoloe_warm", daemon=True).start()
        return self

    def _run(self) -> None:
        try:
            self._model = self._load_fn(log=self._log)
        except Exception as exc:  # noqa: BLE001 -- falls back cleanly to SAM 3
            self._error = f"can YOLOE unavailable: {exc}"
            self._log(self._error)
        finally:
            self._ready.set()

    def get(self, timeout_s: float = 0.0):
        """Return loaded model if ready (within timeout_s), else None (never raises)."""
        if not self._started:
            return None
        if not self._ready.wait(max(float(timeout_s), 0.0)):
            return None
        return self._model


def start_can_yoloe_preload(log=lambda s: None) -> CanYoloLoader:
    return CanYoloLoader(log=log).start()


def _save_bgr_overlay(bgr, boxes_labels, item, log, tag_suffix: str, debug_dir: str = "") -> None:
    if not debug_dir:
        return
    try:
        import cv2

        out_dir = Path(debug_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        vis = np.ascontiguousarray(bgr).copy()
        for box, lbl, col in boxes_labels:
            x0, y0, x1, y1 = (int(round(float(v))) for v in box)
            cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
            cv2.putText(
                vis,
                lbl,
                (x0, max(18, y0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                col,
                2,
            )
        p = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{item.item_id}_{tag_suffix}.png"
        cv2.imwrite(str(p), vis)
        log(f"grab: saved close-up can frame -> {p}")
    except Exception:  # noqa: BLE001 -- debug save must never interrupt a grab
        pass


def _save_can_closeup(
    wrist, seg, front, item, matched, log, step: int, debug_dir: str = ""
) -> None:
    """Save the close-up wrist RGB frame with detected masks/boxes when debug_dir is set."""
    if not debug_dir:
        return
    try:
        wf = wrist.latest() if hasattr(wrist, "latest") else None
        if wf is None or wf.color is None:
            return
        bgr = np.ascontiguousarray(wf.color[:, :, ::-1])
        overlays = [
            (box, f"{cls} {float(score):.2f}", (0, 220, 255))
            for _mid, cls, score, box in (seg.dets or ())
        ]
        _save_bgr_overlay(bgr, overlays, item, log, f"sam3_step{step}", debug_dir=debug_dir)
    except Exception:  # noqa: BLE001
        pass


def _can_nominal(cfg) -> dict:
    diam = float(cfg.get("item_can_diameter_m", 0.066))
    h_min = float(cfg.get("item_can_min_height_m", 0.115))
    return {"can": (diam, h_min)}


def _yoloe_find_can(
    model, bgr, dm, intr, R_cam, t_cam, front, item, cfg, conf_min: float, lock=None
):
    """Run one YOLOE-26m-seg frame and lift the best matching can mask to 3D.
    Returns (matched_item_or_None, clipped_edges, conf, mask_frac, overlays, best_mask_or_None)."""
    H, W = bgr.shape[:2]
    if lock is not None:
        with lock:
            res = model.predict(bgr, conf=conf_min, retina_masks=True, verbose=False)[0]
    else:
        res = model.predict(bgr, conf=conf_min, retina_masks=True, verbose=False)[0]
    if res.masks is None or res.boxes is None or len(res.boxes) == 0:
        return None, ["not_seen"], 0.0, 0.0, [], None

    cls_low = str(item.cls).lower()
    want = CAN_YOLOE_CLASSES if cls_low == "can" else (cls_low, *CAN_YOLOE_CLASSES)
    labels_img = np.zeros((H, W), dtype=np.int32)
    dets = []
    overlays = []
    masks_by_mid = {}
    confs_by_mid = {}
    # Write masks ascending by confidence so higher-confidence detections win overlapping pixels
    order = sorted(range(len(res.boxes)), key=lambda i: float(res.boxes.conf[i].item()))
    for i in order:
        cname = str(res.names[int(res.boxes.cls[i].item())]).lower()
        if cname not in want:
            continue
        conf = float(res.boxes.conf[i].item())
        m = res.masks.data[i].cpu().numpy() > 0.5
        mid = i + 1
        labels_img[m] = mid
        box = res.boxes.xyxy[i].cpu().numpy().tolist()
        dets.append((mid, str(item.cls), conf, box))
        masks_by_mid[mid] = m
        confs_by_mid[mid] = conf
        pct = 100.0 * float(m.sum()) / max(float(H * W), 1.0)
        overlays.append((box, f"yoloe:{cname} {conf:.2f} ({pct:.1f}%)", (0, 230, 255)))

    if not dets:
        return None, ["not_seen"], 0.0, 0.0, overlays, None

    fx, fy, cx, cy = intr
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)
    T_S_cam = np.eye(4)
    T_S_cam[:3, :3] = R_cam
    T_S_cam[:3, 3] = t_cam
    erode_px = int(cfg.get("item_mask_erode_px", cfg.get("scan_mask_erode_px", 2)))
    z_range = tuple(
        float(v) for v in cfg.get("item_depth_range_m", cfg.get("scan_depth_range_m", (0.1, 2.2)))
    )
    found, _notes = itm.items_from_masks(
        labels_img,
        dets,
        dm,
        K,
        T_S_cam,
        front,
        erode_px=erode_px,
        z_range=z_range,
        stamp_ns=0,
        nominal=_can_nominal(cfg),
    )
    c_est = np.asarray(item.center, dtype=float)
    best_it, best_mid, best_d = None, None, CAN_REFINE_MAX_SHIFT_M
    for cand in found:
        d = float(np.linalg.norm(np.asarray(cand.center, dtype=float) - c_est))
        if d <= best_d:
            best_d = d
            best_it = cand
            for mid, _cls, _sc, box in dets:
                if list(box) == list(cand.box):
                    best_mid = mid
                    break
    if best_mid is None:
        return None, ["not_seen"], 0.0, 0.0, overlays, None
    m_best = masks_by_mid[best_mid]
    edges = mask_clipped(m_best)
    frac = float(m_best.sum()) / max(float(H * W), 1.0)
    return best_it, edges, confs_by_mid[best_mid], frac, overlays, m_best


class CanStrategy:
    route = sg.CAN
    settle_s = 0.0
    # pre-open the fingers in parallel with the move-out trajectory (self.arm gripper=, PR #126)
    move_out_gripper = 0.0

    def __init__(
        self,
        *,
        world=None,
        base_ok=None,
        execute=True,
        robot_description=None,
        can_loader: CanYoloLoader | None = None,
        **_,
    ):
        self.world, self.execute = world, bool(execute)
        self.base_ok = base_ok or (lambda: None)
        self.robot_description = robot_description
        self._can_loader = can_loader
        self.warmed = {}  # (item_id, its centre) -> what warm found (the pre-look pose)
        self._watch_lock = threading.Lock()
        self._predict_lock = threading.Lock()
        self._watch_stop: threading.Event | None = None
        self._watch_thread: threading.Thread | None = None
        self._latched: tuple | None = None  # (refined_item, meta_dict)

    @property
    def settle(self) -> bool:
        """Skip stationary settle when continuous YOLOE already latched an unclipped can."""
        with self._watch_lock:
            return self._latched is None

    def stop_watch(self) -> None:
        with self._watch_lock:
            ev, th = self._watch_stop, self._watch_thread
            self._watch_stop, self._watch_thread = None, None
        if ev is not None:
            ev.set()
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(0.5)

    def _peek_latched(self):
        with self._watch_lock:
            return self._latched

    def _watch_alive(self) -> bool:
        with self._watch_lock:
            return self._watch_thread is not None and self._watch_thread.is_alive()

    def _take_latched(self):
        self.stop_watch()
        with self._watch_lock:
            got, self._latched = self._latched, None
        return got

    def pre_look(self, item, front, cfg, env=None) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        p_pre, R = sg.can_pre_pose(item, front, cfg)
        R = np.asarray(R, dtype=float)
        # Pull back level, drop CAN_LOOK_DOWN_M, and pitch nose-down about the tool's horizontal
        # left axis (R[:, 0]) so the can sits centered with ceiling and shelf clearance.
        a_h = np.array([R[0, 2], R[1, 2], 0.0], dtype=float)
        a_h /= max(float(np.linalg.norm(a_h)), 1e-6)
        p_look = (
            np.asarray(p_pre, dtype=float)
            - CAN_LOOK_BACK_M * a_h
            - np.array([0.0, 0.0, CAN_LOOK_DOWN_M], dtype=float)
        )
        R_pitch = Rotation.from_rotvec(
            math.radians(CAN_LOOK_PITCH_DOWN_DEG) * R[:, 0]
        ).as_matrix()
        return pose(p_look, R_pitch @ R)

    def warm(self, item, front, cfg, env=None) -> None:
        if _key(item) not in self.warmed:
            sg._libs()  # #142's and #146's modules: their first import is the slow part
            if self.robot_description is not None:
                urdf = self.robot_description()
                sg.tool_model(urdf)
                sg._gripper(urdf)
            self.warmed[_key(item)] = self.pre_look(item, front, cfg)
        # Start continuous YOLOE-26m-seg watching during the final approach (cans/bottles only;
        # plain cups use stationary SAM 3 close-up directly without YOLOE creep-in).
        wrist = None if env is None else getattr(env, "wrist", None)
        if (
            str(item.cls).lower() != "cup"
            and self._can_loader is not None
            and wrist is not None
            and not isinstance(wrist, NoWrist)
        ):
            self._start_watch(item, front, cfg, wrist)

    def _start_watch(self, item, front, cfg, wrist) -> None:
        self.stop_watch()
        with self._watch_lock:
            self._latched = None
        stop_ev = threading.Event()
        th = threading.Thread(
            target=self._watch_loop,
            args=(item, front, dict(cfg), wrist, stop_ev),
            name="can_yoloe_watch",
            daemon=True,
        )
        with self._watch_lock:
            self._watch_stop = stop_ev
            self._watch_thread = th
        th.start()

    def _watch_loop(self, item, front, cfg, wrist, stop_ev: threading.Event) -> None:
        model = self._can_loader.get(timeout_s=2.0)
        if model is None:
            return
        cam = WristCameraAdapter(wrist, exact_tf=True)
        c_est = np.asarray(item.center, dtype=float)
        last_stamp = None
        t0 = time.monotonic()
        debug_dir = str(cfg.get("grab_refine_debug_dir", "") or "")
        while not stop_ev.is_set():
            got = cam.frame(timeout=0.06, after=last_stamp)
            if got is None:
                continue
            bgr, dm = got
            last_stamp = cam.stamp
            try:
                R_cam, t_cam = cam.pose_in_base(last_stamp)
                intr = cam.intrinsics()
            except Exception:  # noqa: BLE001
                continue
            if float(np.linalg.norm(t_cam - c_est)) > CAN_WATCH_DIST_M:
                continue
            try:
                cand, edges, conf, frac, overlays, m_best = _yoloe_find_can(
                    model,
                    bgr,
                    dm,
                    intr,
                    R_cam,
                    t_cam,
                    front,
                    item,
                    cfg,
                    CAN_WATCH_CONF,
                    lock=self._predict_lock,
                )
            except Exception:  # noqa: BLE001
                continue
            if m_best is not None and hasattr(wrist, "show_mask"):
                wrist.show_mask(
                    cam.unrotate_mask(m_best),
                    label=f"YOLOE {item.cls} {conf:.2f} ({frac * 100:.1f}%)",
                    clipped=bool(edges),
                    hold_s=4.0,
                )
            if cand is None or edges or frac < CAN_MIN_MASK_FRAC:
                continue
            if stop_ev.is_set():
                return
            refined = replace(cand, item_id=item.item_id, cls=item.cls)
            meta = {
                "conf": round(conf, 2),
                "mask_pct": round(frac * 100.0, 1),
                "s": round(time.monotonic() - t0, 2),
                "dist_cm": round(float(np.linalg.norm(t_cam - c_est)) * 100.0, 1),
            }
            _save_bgr_overlay(
                bgr, overlays, item, lambda _s: None, "yoloe_approach", debug_dir=debug_dir
            )
            with self._watch_lock:
                self._latched = (refined, meta)
            return

    def _refine_with_yoloe(self, item, front, cfg, arm, ctx, log, wrist, urdf):
        """Stationary YOLOE-26m-seg fallback with 8 cm clipped-mask backoff. Returns refined Item
        or None (caller then falls back to SAM 3)."""
        if self._can_loader is None:
            return None
        model = self._can_loader.get(timeout_s=0.5)
        if model is None:
            return None
        cam = WristCameraAdapter(wrist, fresh=True)
        c_est = np.asarray(item.center, dtype=float)
        debug_dir = str(cfg.get("grab_refine_debug_dir", "") or "")
        after_stamp = None
        for step in range(BACKOFF_MAX_STEPS + 1):
            ctx.checkpoint()
            got = cam.frame(timeout=1.0, after=after_stamp)
            if got is None:
                return None
            after_stamp = cam.stamp
            bgr, dm = got
            try:
                R_cam, t_cam = cam.pose_in_base(cam.stamp)
                intr = cam.intrinsics()
            except Exception:  # noqa: BLE001
                return None
            t0 = time.monotonic()
            cand, edges, conf, frac, overlays, m_best = _yoloe_find_can(
                model,
                bgr,
                dm,
                intr,
                R_cam,
                t_cam,
                front,
                item,
                cfg,
                CAN_STATIONARY_CONF,
                lock=self._predict_lock,
            )
            ms = (time.monotonic() - t0) * 1000.0
            if m_best is not None and hasattr(wrist, "show_mask"):
                wrist.show_mask(
                    cam.unrotate_mask(m_best),
                    label=f"YOLOE {item.cls} {conf:.2f} ({frac * 100:.1f}%)",
                    clipped=bool(edges),
                    hold_s=6.0,
                )
            _save_bgr_overlay(
                bgr, overlays, item, log, f"yoloe_step{step}", debug_dir=debug_dir
            )
            if edges and self.execute and step < BACKOFF_MAX_STEPS:
                log(
                    f"grab: can YOLOE mask clipped ({', '.join(edges)}, {ms:.0f} ms) -- backing EE "
                    f"{BACKOFF_STEP_M * 100:.0f} cm ({step + 1}/{BACKOFF_MAX_STEPS})"
                )
                if step_back_ee(arm, front, BACKOFF_STEP_M, ctx=ctx, log=log, urdf=urdf):
                    continue
            if cand is not None and not edges:
                shift = np.asarray(cand.center, dtype=float) - c_est
                refined = replace(cand, item_id=item.item_id, cls=item.cls)
                log(
                    f"grab: can YOLOE refined in {ms:.0f} ms "
                    f"(conf {conf:.2f}, mask {frac * 100:.1f}%) "
                    f"to {np.round(refined.center, 3).tolist()} "
                    f"(shift [{shift[0] * 100:+.1f}, {shift[1] * 100:+.1f}, "
                    f"{shift[2] * 100:+.1f}] cm)"
                )
                return refined
            break
        log("grab: can YOLOE did not latch cleanly; falling back to SAM 3")
        return None

    def _refine_closeup(self, item, front, cfg, arm, ctx, log, env):
        """Use continuous YOLOE-26m-seg latch from approach (0.0 s wait); if not yet latched,
        slowly creep forward 5 cm while YOLOE keeps predicting, else stationary YOLOE / SAM 3."""
        c_est = np.asarray(item.center, dtype=float)
        urdf = self.robot_description() if self.robot_description is not None else None
        if self._peek_latched() is None and self.execute and self._watch_alive():
            ctx.progress("detect", 0.0, f"Moving in while spotting the {item.cls}")
            log(f"grab: can YOLOE creeping in {CAN_CREEP_IN_M * 100:.0f} cm while watching live")
            step_in_ee(arm, front, CAN_CREEP_IN_M, duration_s=1.2, ctx=ctx, log=log, urdf=urdf)
        latched = self._take_latched()
        if latched is not None:
            refined, meta = latched
            shift = np.asarray(refined.center, dtype=float) - c_est
            log(
                f"grab: can YOLOE latched on approach (0.0 s wait, conf {meta['conf']:.2f}, "
                f"mask {meta['mask_pct']:.1f}%, cam {meta['dist_cm']:.0f} cm) -> "
                f"{np.round(refined.center, 3).tolist()} "
                f"(shift [{shift[0] * 100:+.1f}, {shift[1] * 100:+.1f}, {shift[2] * 100:+.1f}] cm)"
            )
            return refined, True

        wrist = None if env is None else getattr(env, "wrist", None)
        if wrist is None or isinstance(wrist, NoWrist):
            return item, False
        if str(item.cls).lower() != "cup":
            got_y = self._refine_with_yoloe(item, front, cfg, arm, ctx, log, wrist, urdf)
            if got_y is not None:
                return got_y, True

        if not hasattr(wrist, "segment"):
            return item, False
        prompts = [str(item.cls)]
        if str(item.cls).lower() != "can":
            prompts.append("can")
        thr = float(cfg.get("item_sam3_threshold", cfg.get("scan_sam3_threshold", 0.4)))
        erode_px = int(cfg.get("item_mask_erode_px", cfg.get("scan_mask_erode_px", 2)))
        z_range = tuple(
            float(v)
            for v in cfg.get("item_depth_range_m", cfg.get("scan_depth_range_m", (0.1, 2.2)))
        )
        debug_dir = str(cfg.get("grab_refine_debug_dir", "") or "")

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
                nominal=_can_nominal(cfg),
            )
            matched_det = None
            matched_it = None
            best_d = CAN_REFINE_MAX_SHIFT_M
            for cand in found:
                d = float(np.linalg.norm(np.asarray(cand.center, dtype=float) - c_est))
                if d <= best_d:
                    best_d = d
                    matched_it = cand
            if matched_it is not None:
                for mid, _cls, _sc, box in seg.dets or ():
                    if list(box) == list(matched_it.box):
                        matched_det = (mid, box)
                        break

            _save_can_closeup(
                wrist, seg, front, item, matched_it, log, step, debug_dir=debug_dir
            )

            sam_mask = labels == int(matched_det[0]) if matched_det is not None else None
            clipped = mask_clipped(sam_mask) if sam_mask is not None else ["not_seen"]
            if sam_mask is not None and hasattr(wrist, "show_mask"):
                wrist.show_mask(
                    sam_mask,
                    label=f"SAM3 {item.cls}",
                    clipped=bool(clipped),
                    hold_s=6.0,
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
            return item, False
        shift = np.asarray(best_item.center, dtype=float) - c_est
        refined = replace(best_item, item_id=item.item_id, cls=item.cls)
        log(
            f"grab: can close-up refined to {np.round(refined.center, 3).tolist()} "
            f"(shift [{shift[0] * 100:+.1f}, {shift[1] * 100:+.1f}, {shift[2] * 100:+.1f}] cm "
            f"from scan, h={refined.size[2] * 100:.1f} cm)"
        )
        return refined, True

    def grasp(self, item, front, cfg, arm, ctx, log, env=None) -> dict:
        item, was_refined = self._refine_closeup(item, front, cfg, arm, ctx, log, env)
        if was_refined and any(float(v) for v in cfg.get("grab_can_scene_offset_m", ()) or ()):
            cfg = {**cfg, "grab_can_scene_offset_m": [0.0, 0.0, 0.0]}
            log("grab: close-up refined -- skipping far-scan grab_can_scene_offset_m")
        T_pre = pose(*sg.can_pre_pose(item, front, cfg))
        T_now = routes.tool_pose(arm)
        there, mm, deg = routes.at_pose(T_now, T_pre)
        presolve = None
        if there:
            presolve = sg.presolve_here()
            log(f"grab: at #142's pre-grasp ({mm:.0f} mm, {deg:.1f} deg): its IK search skipped")
        else:
            log(
                f"grab: {mm:.0f} mm, {deg:.1f} deg from #142's pre-grasp: "
                "moving in from picture pose"
            )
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


def make(*, engine=None, **deps) -> CanStrategy:
    return CanStrategy(can_loader=getattr(engine, "fpm_can_loader", None), **deps)
