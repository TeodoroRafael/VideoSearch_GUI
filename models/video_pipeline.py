"""
Processing a newly loaded video so it can be searched, run as a background
job per video (server.py starts it via POST /api/process and the GUI polls
GET /api/process until it's done, keeping the interface locked meanwhile):

  1. frames -- extract one .jpg per shot-boundary keyframe
               (models/frame_extractor.py; needs the video's
               *_shot_boundaries_datamodel.json -- see
               find_shot_boundaries_json for where it's looked up);
  2. index  -- encode those frames with CLIP and write <video name>.faiss
               (models/write_faiss_index.py).

A video is "ready" once its .faiss file exists (it's written last and
atomically). Both steps resume where they stopped if the server dies
mid-way: extraction skips frames already on disk, and the index is simply
rebuilt. Segment masks are NOT part of this: they're computed on demand,
per frame, when the user opens that frame's annotate modal
(models/segmentation.py).

Status is a plain dict, safe to send as JSON:
  {"state": "ready"}
  {"state": "processing", "stage": "frames" | "index", "done": n, "total": m}
  {"state": "error", "message": "..."}
  {"state": "idle"}            -- not ready and no job has run in this process
"""

import threading
import traceback
from typing import Any, Dict

from models.frame_extractor import extract_frames_from_video, find_shot_boundaries_json, frames_dir_for_video
from models.write_faiss_index import build_index_for_frames, has_faiss_index

_jobs: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()


def get_status(video_path: str, video_name: str) -> Dict[str, Any]:
    with _lock:
        job = _jobs.get(video_name)
        if job and job["state"] in ("processing", "error"):
            return dict(job)
    if has_faiss_index(video_path, video_name):
        return {"state": "ready"}
    return {"state": "idle"}


def start(video_path: str, video_name: str) -> Dict[str, Any]:
    """Starts processing `video_name` unless it's already ready or already
    being processed (a retry after an error starts over). Returns the
    resulting status."""
    with _lock:
        job = _jobs.get(video_name)
        if job and job["state"] == "processing":
            return dict(job)
        if has_faiss_index(video_path, video_name):
            _jobs.pop(video_name, None)
            return {"state": "ready"}
        _jobs[video_name] = {"state": "processing", "stage": "frames", "done": 0, "total": 0}

    threading.Thread(
        target=_run, args=(video_path, video_name), name=f"process-{video_name}", daemon=True
    ).start()
    return get_status(video_path, video_name)


def _update(video_name: str, **fields: Any) -> None:
    with _lock:
        _jobs[video_name].update(fields)


def _progress(video_name: str, stage: str):
    def report(done: int, total: int) -> None:
        _update(video_name, stage=stage, done=done, total=total)
    return report


def _run(video_path: str, video_name: str) -> None:
    try:
        try:
            find_shot_boundaries_json(video_path)
        except FileNotFoundError:
            _update(
                video_name,
                state="error",
                message=(
                    "No shot_boundaries file found for this video (looked in its "
                    "database folder and in RTL Data/), so it can't be indexed."
                ),
            )
            return

        extract_frames_from_video(video_path, progress=_progress(video_name, "frames"))

        _update(video_name, stage="index", done=0, total=0)
        build_index_for_frames(
            video_path,
            frames_dir_for_video(video_path),
            video_name,
            progress=_progress(video_name, "index"),
        )
        with _lock:
            _jobs.pop(video_name, None)  # get_status now reports "ready" from disk
    except Exception as err:  # report it to the GUI instead of dying silently
        traceback.print_exc()
        _update(video_name, state="error", message=f"Processing failed: {err}")
