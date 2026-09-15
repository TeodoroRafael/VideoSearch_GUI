import json
import os
from typing import Any, Dict, List


def annotations_path(video_path: str, video_name: str) -> str:
    video_dir = os.path.dirname(os.path.abspath(video_path))
    return os.path.join(video_dir, f"{video_name}_annotations.json")


def load_annotations(video_path: str, video_name: str) -> Dict[str, List[Dict[str, Any]]]:
    """
    Reads `<video_name>_annotations.json` next to the video — the bounding-box
    feedback "memory" file, keyed by frame label. Creates it, empty, the
    first time a video is loaded.
    """
    path = annotations_path(video_path, video_name)
    if not os.path.isfile(path):
        save_annotations(video_path, video_name, {})
        return {}
    with open(path, "r") as f:
        return json.load(f)


def save_annotations(video_path: str, video_name: str, annotations: Dict[str, List[Dict[str, Any]]]) -> None:
    with open(annotations_path(video_path, video_name), "w") as f:
        json.dump(annotations, f, indent=2)


def get_boxes(video_path: str, video_name: str, label: str) -> List[Dict[str, Any]]:
    return load_annotations(video_path, video_name).get(label, [])


def clear_annotations(video_path: str, video_name: str) -> None:
    """
    Drops the whole annotations memory file for this video. Boxes are only
    meant to inform the *next* search/feedback round they were drawn
    against — server.py calls this once that round has run (a fresh
    GET /api/search, or a POST /api/feedback that already folded the boxes
    into the query), so the file never outlives the round it was for.
    """
    path = annotations_path(video_path, video_name)
    if os.path.isfile(path):
        os.remove(path)


def save_boxes(
    video_path: str, video_name: str, label: str, boxes: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Replaces the full box list stored for `label` with `boxes` — the
    annotate modal always resends its whole current set on Save. An empty
    list drops the entry entirely rather than keeping a dangling `[]`.
    Each box is {id, x, y, width, height}, all of x/y/width/height fractions
    of the frame's own width/height (0-1), so they stay valid regardless of
    how large the frame is displayed.
    """
    annotations = load_annotations(video_path, video_name)
    if boxes:
        annotations[label] = boxes
    else:
        annotations.pop(label, None)
    save_annotations(video_path, video_name, annotations)
    return boxes
