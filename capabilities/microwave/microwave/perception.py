"""The microwave's handle detector: door_common's, with a box saying where the microwave is.

1. Where the microwave is: a 3D box -- boxer's, or (open, without boxer) the door the scene camera found inside the
   scene segmenter's 2D microwave box -- keeping the wrist-camera points inside it; or a 2D box from another detector
   (`region_2d`: the scene segmenter's, for the scene camera's own look at the door). No box: no detection, unless
   `whole_image` (detection_debug's replay of saved frames, which keep no box).
2. The rest is door_common.perception.HandleDetector: door plane, handle, hinge.
3. handle_source "sam3": the handle is SAM 3's mask of it -- of its handle instances, the one on its mask of the
   microwave (`pick_handle_mask`) -- and the door plane is fitted to the points on the microwave's mask alone.
4. handle_source "model": the same two masks from the learned detector (handle_model, `model_handle_mask`), in one
   pass on the frame itself; a look it finds no handle on is SAM 3's (door_common.open_door.detect_handle).
"""

import door_common.perception
import numpy as np
from door_common import common as dc
from door_common.common import say
from door_common.perception import WristCamera  # noqa: F401 -- re-exported for node.py and detection_debug
from scipy.ndimage import binary_fill_holes

from . import handle_model

# boxer crop: keep wrist-camera points inside the microwave's 3D box grown by this much along its (x, y, z) axes --
# sideways for the handle in front of the door (boxer's box may not include it), a little upward --
BOX_MARGIN_M = np.array([0.10, 0.10, 0.02])
# -- and from this far ABOVE the box's floor: the table it stands on is in no fit (its points in front of the door
# fall inside the door plane's tolerance and drag the door's edge, i.e. the hinge, out sideways and down)
BOX_FLOOR_CLEAR_M = 0.06
# -- but never higher than this (arm base z, m): the box's floor wanders (11-11: 0.281, then 0.327), and 6 cm
# above a high one cut the door's lower third and the handle bar to 5 cm. Between the table top (~0.19) and the
# door's bottom (~0.344)
BOX_FLOOR_MAX_Z = 0.30
BOX_MIN_POINTS = 500
# handle_source "sam3": what SAM 3 is asked to mask besides the handle, and how much of a handle instance's pixels
# must lie on that mask for it to be this microwave's handle
SAM3_BODY_PROMPT = "microwave"
HANDLE_ON_BODY = 0.5


class HandleDetector(door_common.perception.HandleDetector):
    def __init__(self, whole_image=False):
        self.region_2d = None  # (x1, y1, x2, y2) from another detector (the scene segmenter)
        self.whole_image = whole_image  # no box: fit the whole image (the replay tool) instead of refusing
        self.body_mask = None  # the microwave's mask with its handle (pick_handle_mask, model_handle_mask), for
        #   that detect()

    def model_handle_mask(self, frame):
        """handle_source "model": the learned detector's mask of the handle on `frame`'s image, its own mask of the
        microwave kept for the `detect` it goes to as pick_handle_mask keeps SAM 3's. None (says why) without a handle
        on a microwave, or without the model (no Ultralytics in this image, no weights)."""
        self.body_mask = None
        try:
            handle, body, said = handle_model.masks(frame["rgb"], say)
        except (ImportError, OSError) as e:
            say(f"  handle model: not available ({e})")
            return None
        say(f"  handle model: {said}")
        if handle is None:
            return None
        self.body_mask = binary_fill_holes(body) | handle
        return handle

    def pick_handle_mask(self, instances, frame=None):
        """handle_source "sam3": of SAM 3's handle instances [(score, mask, class)], best score first, the first lying
        on SAM 3's mask of the microwave -- never simply the best-scoring: it also calls a spoon in a cup beside the
        microwave and a door's handle across the room a handle (12-08). The microwave's mask is a call of its own
        (the camera's `sam3_detect`: one reply holds one mask per pixel, and the microwave's covers its handle's),
        so of a frame a moment later; the arm is still for a look. None (says why) without such an instance.

        That mask is kept for the `detect` this handle goes to: the door is fitted to the points on it and no others
        (`door_region`). 12-08 on gen_1_5: the microwave sat behind the front edge of the cabinet's side panel, 2 cm
        beside it, and the panel was taken for the handle (it stood 5 cm out of the door plane, the biggest vertical
        cluster) while parts of it joined the plane and moved the door's edge, the hinge, 10 cm."""
        self.body_mask = None
        if not instances:
            return None
        bodies, _ = dc.camera().sam3_detect(prompts=[SAM3_BODY_PROMPT])
        if not bodies:
            say(f"  no SAM 3 mask of the {SAM3_BODY_PROMPT} to tell its handle by")
            return None
        body_score, body, _ = bodies[0]
        body = binary_fill_holes(body)  # whether or not its mask of the microwave leaves the handle out
        for score, mask, label in instances:
            px = int(np.count_nonzero(mask))
            if (
                px >= door_common.perception.HANDLE_MASK_MIN_PIXELS
                and np.count_nonzero(mask & body) >= HANDLE_ON_BODY * px
            ):
                say(
                    f"  SAM 3: '{label}' {score:.2f}, {px} px, on the {SAM3_BODY_PROMPT} ({body_score:.2f}); "
                    f"{len(instances)} handle instance(s)"
                )
                self.body_mask = body | mask
                return mask
        say(f"  none of SAM 3's {len(instances)} handle instance(s) lies on the {SAM3_BODY_PROMPT}")
        return None

    def detect(self, rgb, K, depth, base_T_cam, box=None, handle_mask=None, debug=None):
        if handle_mask is None:  # the handle from depth: the door from the box alone, as without SAM 3
            self.body_mask = None
        return super().detect(rgb, K, depth, base_T_cam, box=box, handle_mask=handle_mask, debug=debug)

    def door_region(self, rgb, box, debug):
        """The microwave's mask when SAM 3 gave one (pick_handle_mask); else the whole image when cropping to a 3D
        box, else `region_2d` when set, else (whole_image) the whole image; otherwise None: nothing says where the
        microwave is."""
        if self.body_mask is not None:
            return self.body_mask
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        if box is not None or (self.region_2d is None and self.whole_image):
            mask[:] = True
            return mask
        if self.region_2d is None:
            say("  no microwave box (no boxer box, no scene-camera door) -- nothing to look for the handle in")
            return None
        x1, y1, x2, y2 = self.region_2d
        if debug is not None:
            debug["box2d"] = (int(x1), int(y1), int(x2), int(y2))
        mask[y1:y2, x1:x2] = True
        return mask

    def crop_points(self, pts, box, base_R, base_t):
        """With `box`: the points inside it, grown by BOX_MARGIN_M."""
        if box is None:
            return pts
        local = (pts @ base_R.T + base_t - box["center"]) @ box["R"]  # base -> the box's own axes
        lo, hi = -box["size"] / 2 - BOX_MARGIN_M, box["size"] / 2 + BOX_MARGIN_M
        # box z is up (boxer's boxes are gravity-aligned), so base z = local z + the box centre's z
        lo[2] = min(-box["size"][2] / 2 + BOX_FLOOR_CLEAR_M, BOX_FLOOR_MAX_Z - float(box["center"][2]))
        pts = pts[np.all((local >= lo) & (local <= hi), axis=1)]
        say(
            f"  {box.get('source', 'boxer')} {float(box['score']):.2f}: box {np.round(box['center'], 3)} "
            f"size {np.round(box['size'], 3)} -> {len(pts)} wrist-camera points inside"
        )
        if len(pts) < BOX_MIN_POINTS:
            say(f"  fewer than {BOX_MIN_POINTS} points in the box -- is the microwave in the wrist camera's view?")
            return None
        return pts
