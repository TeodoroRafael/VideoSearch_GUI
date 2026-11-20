"""
Whole-image instance segmentation for the GUI's "segments" annotation
mode. A frame is segmented on demand -- the first time its annotate modal
opens in Segments mode (server.py's GET /api/segments) -- and the result
is cached, so only frames a user actually annotates are ever segmented.

Two backends, picked by the SEGMENTATION_MODEL env var:

  "fastsam" (default) -- FastSAM-x (ultralytics; a YOLOv8-seg model that
      segments everything in a single pass). ~0.3 s per frame on MPS.
      Weights: checkpoints/FastSAM-x.pt, downloaded on first use if missing.
  "sam" -- SAM ViT-B (transformers' SamModel) in "everything" mode, run
      here rather than through transformers' mask-generation pipeline (that
      needs torchvision for its NMS and casts to float64, which MPS doesn't
      support): one image embedding, a 32x32 point grid through the mask
      decoder, IoU/stability filtering, box NMS. Somewhat finer masks, but
      ~10-15 s per frame on MPS.

Either way the candidate masks become one label map -- one int per pixel,
1..N = segment ids:
  - masks are painted largest first, so smaller objects stay on top
    (clickable) instead of being swallowed by the larger mask they sit in;
  - _finalize_label_map() drops thin leftover fragments, turns uncovered
    areas into segments of their own and gives any remaining pixel to its
    nearest segment, so the whole frame is clickable.

The map is saved as a PNG under database/<video name>/segments/ (named per
backend, so switching backends never mixes their ids) with id = R + 256 * G,
so the browser can decode it from the PNG's pixels (app.js loads it into a
canvas). It's stored at MAP_LONG_SIDE resolution, not the frame's own: the
models' masks aren't finer than that to begin with, so a larger map adds
file size without adding detail. Callers that need it at the frame's size
(masked_segments_image) resize it with nearest-neighbor.
"""

import os
import threading
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SEGMENTATION_MODEL = os.environ.get("SEGMENTATION_MODEL", "fastsam").lower()
SEGMENTATION_MODELS = ("fastsam", "sam")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FASTSAM_WEIGHTS = os.path.join(_REPO_ROOT, "checkpoints", "FastSAM-x.pt")
FASTSAM_IMGSZ = 1024
FASTSAM_CONF = 0.4
FASTSAM_IOU = 0.9

SAM_MODEL_ID = "facebook/sam-vit-base"
MAP_LONG_SIDE = 640
POINTS_PER_SIDE = 32
POINTS_PER_BATCH = 64
PRED_IOU_THRESH = 0.86
STABILITY_SCORE_THRESH = 0.90
STABILITY_SCORE_OFFSET = 1.0
BOX_NMS_THRESH = 0.7
# Segments smaller than this fraction of the map (after painting) are
# dropped -- slivers left between overlapping masks aren't meaningful
# click targets.
MIN_SEGMENT_AREA_FRACTION = 0.0005

_SAM_CACHE = {}
_SAM_LOCK = threading.Lock()
# Model inference isn't re-entrant-safe across the threaded server's request
# threads (and running two at once would just thrash the device anyway).
_SEGMENT_LOCK = threading.Lock()


def _get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_fastsam(weights: str = FASTSAM_WEIGHTS):
    # Imported lazily: ultralytics is only needed for this backend.
    from ultralytics.utils import SETTINGS
    SETTINGS.update({"sync": False})  # no ultralytics usage analytics
    from ultralytics import FastSAM

    with _SAM_LOCK:
        if weights not in _SAM_CACHE:
            if not os.path.isfile(weights):
                from ultralytics.utils.downloads import attempt_download_asset
                os.makedirs(os.path.dirname(weights), exist_ok=True)
                attempt_download_asset(weights)
            _SAM_CACHE[weights] = FastSAM(weights)
        return _SAM_CACHE[weights]


def load_sam(model_id: str = SAM_MODEL_ID, device: Optional[str] = None):
    from transformers import SamModel, SamProcessor

    device = device or _get_device()
    with _SAM_LOCK:
        key = (model_id, device)
        if key not in _SAM_CACHE:
            processor = SamProcessor.from_pretrained(model_id)
            model = SamModel.from_pretrained(model_id).to(device)
            model.eval()
            _SAM_CACHE[key] = (model, processor, device)
        return _SAM_CACHE[key]


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def segments_dir_for_video(video_path: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(video_path)), "segments")


def _label_stem(label: str) -> str:
    # Labels come from the client -- basename() keeps them inside segments/.
    return os.path.splitext(os.path.basename(label))[0]


def segment_map_path(video_path: str, label: str, model: Optional[str] = None) -> str:
    model = model or SEGMENTATION_MODEL
    return os.path.join(segments_dir_for_video(video_path), f"{_label_stem(label)}_{model}.png")


def selected_segments_path(video_path: str, label: str) -> str:
    return os.path.join(segments_dir_for_video(video_path), f"{_label_stem(label)}_selected.png")


# ---------------------------------------------------------------------------
# Label map <-> PNG
# ---------------------------------------------------------------------------

def encode_label_map(label_map: np.ndarray) -> Image.Image:
    rgb = np.zeros((*label_map.shape, 3), dtype=np.uint8)
    rgb[..., 0] = label_map % 256
    rgb[..., 1] = label_map // 256
    return Image.fromarray(rgb, mode="RGB")


def load_segment_map(path: str) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.int32)
    return rgb[..., 0] + 256 * rgb[..., 1]


# ---------------------------------------------------------------------------
# SAM "everything" mode
# ---------------------------------------------------------------------------

def _point_grid(points_per_side: int) -> np.ndarray:
    offset = 1.0 / (2 * points_per_side)
    side = np.linspace(offset, 1 - offset, points_per_side)
    xs, ys = np.meshgrid(side, side)
    return np.stack([xs.ravel(), ys.ravel()], axis=-1)  # (N, 2), fractions 0-1


def _stability_scores(logits: torch.Tensor, offset: float) -> torch.Tensor:
    high = (logits > offset).flatten(1).sum(-1).float()
    low = (logits > -offset).flatten(1).sum(-1).float()
    return high / low.clamp(min=1)


def _mask_boxes(masks: torch.Tensor) -> torch.Tensor:
    """(N, H, W) bool -> (N, 4) xyxy boxes (empty masks get a zero box)."""
    n, h, w = masks.shape
    rows = masks.any(dim=2)
    cols = masks.any(dim=1)
    ar_h = torch.arange(h, device=masks.device).expand(n, h)
    ar_w = torch.arange(w, device=masks.device).expand(n, w)
    y0 = torch.where(rows, ar_h, h).min(dim=1).values
    y1 = torch.where(rows, ar_h, -1).max(dim=1).values
    x0 = torch.where(cols, ar_w, w).min(dim=1).values
    x1 = torch.where(cols, ar_w, -1).max(dim=1).values
    boxes = torch.stack([x0, y0, x1, y1], dim=1).float()
    empty = ~rows.any(dim=1)
    boxes[empty] = 0
    return boxes


def _box_nms(boxes: torch.Tensor, scores: torch.Tensor, thresh: float) -> List[int]:
    order = scores.argsort(descending=True)
    boxes = boxes[order]
    areas = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    suppressed = torch.zeros(len(order), dtype=torch.bool)
    keep = []
    for i in range(len(order)):
        if suppressed[i]:
            continue
        keep.append(int(order[i]))
        xx0 = torch.maximum(boxes[i, 0], boxes[i + 1:, 0])
        yy0 = torch.maximum(boxes[i, 1], boxes[i + 1:, 1])
        xx1 = torch.minimum(boxes[i, 2], boxes[i + 1:, 2])
        yy1 = torch.minimum(boxes[i, 3], boxes[i + 1:, 3])
        inter = (xx1 - xx0 + 1).clamp(min=0) * (yy1 - yy0 + 1).clamp(min=0)
        iou = inter / (areas[i] + areas[i + 1:] - inter)
        suppressed[i + 1:] |= iou > thresh
    return keep


def _map_size(image: Image.Image) -> Tuple[int, int]:
    w, h = image.size
    scale = MAP_LONG_SIDE / max(w, h)
    return max(1, round(w * scale)), max(1, round(h * scale))


@torch.no_grad()
def _fastsam_masks(image: Image.Image) -> np.ndarray:
    """(N, map_h, map_w) bool candidate masks from FastSAM."""
    model = load_fastsam()
    map_w, map_h = _map_size(image)
    result = model(
        image,
        device=_get_device(),
        retina_masks=True,
        imgsz=FASTSAM_IMGSZ,
        conf=FASTSAM_CONF,
        iou=FASTSAM_IOU,
        verbose=False,
    )[0]
    if result.masks is None:
        return np.zeros((0, map_h, map_w), dtype=bool)
    masks = result.masks.data.float()[:, None]
    masks = F.interpolate(masks, size=(map_h, map_w), mode="bilinear", align_corners=False)[:, 0]
    return (masks > 0.5).cpu().numpy()


@torch.no_grad()
def _sam_masks(image: Image.Image, model_id: str = SAM_MODEL_ID) -> np.ndarray:
    """(N, map_h, map_w) bool candidate masks from SAM's everything mode."""
    model, processor, device = load_sam(model_id)
    orig_w, orig_h = image.size

    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)
    image_embeddings = model.get_image_embeddings(pixel_values)

    # The processor resizes the longest side to 1024 and pads to 1024x1024;
    # (resized_h, resized_w) is the part of that square the image fills.
    resized_h, resized_w = (int(v) for v in inputs["reshaped_input_sizes"][0])
    scale = 1024.0 / max(orig_w, orig_h)

    map_w, map_h = _map_size(image)

    grid = _point_grid(POINTS_PER_SIDE) * np.array([orig_w, orig_h]) * scale  # input-space coords

    kept_masks, kept_scores = [], []
    for start in range(0, len(grid), POINTS_PER_BATCH):
        batch = torch.tensor(grid[start:start + POINTS_PER_BATCH], dtype=torch.float32, device=device)
        input_points = batch[None, :, None, :]  # (1, B, 1, 2)
        input_labels = torch.ones(input_points.shape[:3], dtype=torch.long, device=device)
        outputs = model(
            image_embeddings=image_embeddings,
            input_points=input_points,
            input_labels=input_labels,
            multimask_output=True,
        )
        logits = outputs.pred_masks[0].flatten(0, 1).float()  # (B*3, 256, 256)
        iou = outputs.iou_scores[0].flatten().float()          # (B*3,)

        keep = iou > PRED_IOU_THRESH
        if keep.any():
            stability = _stability_scores(logits[keep], STABILITY_SCORE_OFFSET)
            keep_idx = keep.nonzero().squeeze(1)[stability > STABILITY_SCORE_THRESH]
        else:
            keep_idx = keep.nonzero().squeeze(1)
        if len(keep_idx) == 0:
            continue

        # 256x256 low-res logits cover the padded 1024x1024 input: upscale,
        # crop away the padding, then resize to the label map's size.
        sel = logits[keep_idx][:, None]
        sel = F.interpolate(sel, size=(1024, 1024), mode="bilinear", align_corners=False)
        sel = sel[..., :resized_h, :resized_w]
        sel = F.interpolate(sel, size=(map_h, map_w), mode="bilinear", align_corners=False)
        kept_masks.append((sel[:, 0] > 0).cpu())
        kept_scores.append(iou[keep_idx].cpu())

    if not kept_masks:
        return np.zeros((0, map_h, map_w), dtype=bool)
    masks = torch.cat(kept_masks)
    scores = torch.cat(kept_scores)
    nonempty = masks.flatten(1).any(dim=1)
    masks, scores = masks[nonempty], scores[nonempty]
    keep = _box_nms(_mask_boxes(masks), scores, BOX_NMS_THRESH)
    return masks[keep].numpy()


def segment_frame(image: Image.Image, model: Optional[str] = None) -> np.ndarray:
    """Returns an (h, w) int32 label map of `image` at MAP_LONG_SIDE
    resolution: 1..N = one id per instance (0 only if nothing was found)."""
    model = model or SEGMENTATION_MODEL
    if model not in SEGMENTATION_MODELS:
        raise ValueError(f"Unknown SEGMENTATION_MODEL {model!r}; use one of {SEGMENTATION_MODELS}")
    image = image.convert("RGB")
    masks = _fastsam_masks(image) if model == "fastsam" else _sam_masks(image)

    map_w, map_h = _map_size(image)
    label_map = np.zeros((map_h, map_w), dtype=np.int32)
    # Largest first -> smaller masks painted later end up on top.
    areas = masks.reshape(len(masks), -1).sum(axis=1)
    for seg_id, idx in enumerate(np.argsort(-areas), start=1):
        label_map[masks[idx]] = seg_id
    return _finalize_label_map(label_map)




def _finalize_label_map(label_map: np.ndarray) -> np.ndarray:
    """
    Cleans the painted map into a full partition of the frame:
      - every segment keeps only its connected pieces of at least
        min_area -- a large mask painted early is mostly covered by the
        smaller ones on top, and what's left of it is often just thin
        slivers along their edges, which would make a confusing click
        target scattered across the frame;
      - uncovered areas of at least min_area become segments of their own;
      - any pixel still unassigned joins its nearest segment;
      - ids are renumbered consecutively from 1.
    """
    from scipy.ndimage import distance_transform_edt

    min_area = max(1, int(MIN_SEGMENT_AREA_FRACTION * label_map.size))

    for seg_id in np.unique(label_map):
        if seg_id == 0:
            continue
        region = (label_map == seg_id).astype(np.uint8)
        n_components, components, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=4)
        for comp in range(1, n_components):
            if stats[comp, cv2.CC_STAT_AREA] < min_area:
                label_map[components == comp] = 0

    uncovered = (label_map == 0).astype(np.uint8)
    n_components, components, stats, _ = cv2.connectedComponentsWithStats(uncovered, connectivity=4)
    next_id = int(label_map.max()) + 1
    for comp in range(1, n_components):
        if stats[comp, cv2.CC_STAT_AREA] >= min_area:
            label_map[components == comp] = next_id
            next_id += 1

    unassigned = label_map == 0
    if unassigned.any() and not unassigned.all():
        _, (rows, cols) = distance_transform_edt(unassigned, return_indices=True)
        label_map = label_map[rows, cols]

    # Renumber 1..N (keeps 0 as 0).
    unique_ids = np.unique(label_map)
    remap = np.zeros(int(unique_ids.max()) + 1, dtype=np.int32)
    nonzero = unique_ids[unique_ids != 0]
    remap[nonzero] = np.arange(1, len(nonzero) + 1, dtype=np.int32)
    return remap[label_map]


def ensure_segment_map(video_path: str, label: str, frame_path: str) -> Tuple[str, int]:
    """Returns (path to this frame's label-map PNG, number of segments),
    running the segmentation model only the first time the frame is segmented."""
    path = segment_map_path(video_path, label)
    with _SEGMENT_LOCK:
        if not os.path.isfile(path):
            label_map = segment_frame(Image.open(frame_path))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            encode_label_map(label_map).save(path)
        else:
            label_map = load_segment_map(path)
    return path, int(label_map.max())


# ---------------------------------------------------------------------------
# Applying a selection
# ---------------------------------------------------------------------------

def masked_segments_image(
    frame: Image.Image, label_map: np.ndarray, segment_ids: Iterable[int]
) -> Tuple[Optional[Image.Image], Optional[dict]]:
    """
    Keeps only the selected segments' pixels of `frame` (everything else is
    erased to black) and returns (that full-size image, the selection's
    bounding box as {x, y, width, height} fractions of the frame) -- or
    (None, None) when the selection is empty.
    """
    frame = frame.convert("RGB")
    width, height = frame.size
    ids = np.array(sorted({int(i) for i in segment_ids}), dtype=np.int32)
    if ids.size == 0:
        return None, None

    selected = np.isin(label_map, ids).astype(np.uint8)
    if label_map.shape != (height, width):
        selected = cv2.resize(selected, (width, height), interpolation=cv2.INTER_NEAREST)
    selected = selected.astype(bool)
    if not selected.any():
        return None, None

    pixels = np.asarray(frame).copy()
    pixels[~selected] = 0

    rows = np.where(selected.any(axis=1))[0]
    cols = np.where(selected.any(axis=0))[0]
    bbox = {
        "x": cols[0] / width,
        "y": rows[0] / height,
        "width": (cols[-1] + 1 - cols[0]) / width,
        "height": (rows[-1] + 1 - rows[0]) / height,
    }
    return Image.fromarray(pixels), bbox


def build_selected_segments_image(
    video_path: str, label: str, frame_path: str, segment_ids: Iterable[int]
) -> Tuple[Optional[str], Optional[dict]]:
    """Writes the frame with only `segment_ids` kept to
    segments/<frame>_selected.png and returns (its path, the selection's
    bounding box as fractions) -- (None, None) if nothing usable was
    selected or the frame was never segmented."""
    map_path = segment_map_path(video_path, label)
    if not os.path.isfile(map_path):
        return None, None
    image, bbox = masked_segments_image(Image.open(frame_path), load_segment_map(map_path), segment_ids)
    if image is None:
        return None, None
    out_path = selected_segments_path(video_path, label)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    image.save(out_path)
    return out_path, bbox
