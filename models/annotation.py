import json
import os
from typing import Any, Dict, List, Optional

# A frame is annotated with exactly one method at a time:
#   "segments" -- SAM segments the user clicked (models/segmentation.py),
#                 stored as the ids of those segments in the frame's label map;
#   "boxes"    -- bounding boxes drawn by hand.
ANNOTATION_MODES = ("segments", "boxes")


def annotations_path(video_path: str, video_name: str) -> str:
    video_dir = os.path.dirname(os.path.abspath(video_path))
    return os.path.join(video_dir, f"{video_name}_annotations.json")


def load_annotations(video_path: str, video_name: str) -> Dict[str, Any]:
    """
    Reads `<video_name>_annotations.json` next to the video -- the feedback
    annotation "memory" file, keyed by frame label. Creates it, empty, the
    first time a video is loaded. Entries are raw (see normalize_annotation
    for the shapes they can take); use get_annotation() / load_all_annotations()
    for the normalized form.
    """
    path = annotations_path(video_path, video_name)
    if not os.path.isfile(path):
        save_annotations(video_path, video_name, {})
        return {}
    with open(path, "r") as f:
        return json.load(f)


def save_annotations(video_path: str, video_name: str, annotations: Dict[str, Any]) -> None:
    with open(annotations_path(video_path, video_name), "w") as f:
        json.dump(annotations, f, indent=2)


def normalize_annotation(entry: Any) -> Optional[Dict[str, Any]]:
    """
    Returns {mode, boxes, segment_ids} for one stored entry, or None if it
    holds nothing. Accepts both the current shape
    ({"mode": "boxes", "boxes": [...]} / {"mode": "segments", "segment_ids": [...]})
    and the older bare list of boxes, written before segments existed.
    """
    if isinstance(entry, list):
        entry = {"mode": "boxes", "boxes": entry}
    if not isinstance(entry, dict):
        return None

    mode = entry.get("mode")
    if mode == "boxes":
        boxes = entry.get("boxes") or []
        return {"mode": "boxes", "boxes": boxes, "segment_ids": []} if boxes else None
    if mode == "segments":
        ids = [int(i) for i in entry.get("segment_ids") or []]
        return {"mode": "segments", "boxes": [], "segment_ids": ids} if ids else None
    return None


def load_all_annotations(video_path: str, video_name: str) -> Dict[str, Dict[str, Any]]:
    """Every non-empty annotation in the memory file, normalized."""
    return {
        label: normalized
        for label, entry in load_annotations(video_path, video_name).items()
        for normalized in [normalize_annotation(entry)]
        if normalized
    }


def get_annotation(video_path: str, video_name: str, label: str) -> Optional[Dict[str, Any]]:
    return normalize_annotation(load_annotations(video_path, video_name).get(label))


def get_boxes(video_path: str, video_name: str, label: str) -> List[Dict[str, Any]]:
    annotation = get_annotation(video_path, video_name, label)
    return annotation["boxes"] if annotation else []


def clear_annotations(video_path: str, video_name: str) -> None:
    """
    Drops the whole annotations memory file for this video. Annotations are
    only meant to inform the *next* search/feedback round they were made
    against -- server.py calls this once that round has run (a fresh
    GET /api/search, or a POST /api/feedback that already folded them
    into the query), so the file never outlives the round it was for.
    (The SAM label maps under segments/ are kept: they describe the frame
    itself, not a round, and are expensive to recompute.)
    """
    path = annotations_path(video_path, video_name)
    if os.path.isfile(path):
        os.remove(path)


def save_annotation(
    video_path: str,
    video_name: str,
    label: str,
    mode: str,
    boxes: Optional[List[Dict[str, Any]]] = None,
    segment_ids: Optional[List[int]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Replaces whatever is stored for `label` with one annotation in `mode`
    -- only one method per frame, so saving segments discards any boxes
    and vice versa. The annotate modal always resends its whole current
    selection on Save. An empty selection drops the entry entirely rather
    than keeping a dangling one.

    boxes: [{id, x, y, width, height}], x/y/width/height fractions of the
    frame's own width/height (0-1), so they stay valid regardless of how
    large the frame is displayed.
    segment_ids: ids into the frame's SAM label map (models/segmentation.py).
    """
    if mode not in ANNOTATION_MODES:
        raise ValueError(f"Unknown annotation mode: {mode!r}")

    if mode == "boxes":
        entry = {"mode": "boxes", "boxes": boxes or []}
    else:
        entry = {"mode": "segments", "segment_ids": sorted({int(i) for i in segment_ids or []})}
    normalized = normalize_annotation(entry)

    annotations = load_annotations(video_path, video_name)
    if normalized:
        annotations[label] = entry
    else:
        annotations.pop(label, None)
    save_annotations(video_path, video_name, annotations)
    return normalized
