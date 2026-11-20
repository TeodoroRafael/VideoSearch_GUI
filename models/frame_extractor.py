import argparse
import glob
import json
import os
import re
import shutil
from typing import Any, Callable, Dict, List, Optional

import cv2
from tqdm import tqdm


SHOT_BOUNDARIES_SUFFIX = "_shot_boundaries_datamodel.json"

# Where the source datamodel jsons live when they haven't been copied next
# to the video yet -- the "RTL Data" folder at the repo root by default.
# Override with SHOT_BOUNDARIES_DIRS (os.pathsep-separated list of folders).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SHOT_BOUNDARIES_DIRS = [os.path.join(_REPO_ROOT, "RTL Data")]


def shot_boundaries_search_dirs() -> List[str]:
    env = os.environ.get("SHOT_BOUNDARIES_DIRS")
    if env:
        return [d for d in env.split(os.pathsep) if d]
    return DEFAULT_SHOT_BOUNDARIES_DIRS


def _normalize_name(name: str) -> str:
    # "112899801BR Kopen Zonder kijken S9 E4_high" and
    # "112899801BR_Kopen_Zonder_kijken_S9_E4_high" -> same key.
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def find_shot_boundaries_json(video_path: str) -> str:
    """
    Returns the shot-boundaries json for `video_path`:
      1. any *_shot_boundaries_datamodel.json in the video's own folder
         (the json filename doesn't always match the video's stem exactly
         -- spaces vs. underscores -- so match on the suffix only);
      2. otherwise, a json in shot_boundaries_search_dirs() whose name
         matches the video's (file stem or folder name, ignoring case and
         spaces/underscores). It's copied next to the video so later
         lookups (and the folder itself) are self-contained.
    Raises FileNotFoundError if neither finds one.
    """
    video_dir = os.path.dirname(os.path.abspath(video_path))
    matches = glob.glob(os.path.join(video_dir, f"*{SHOT_BOUNDARIES_SUFFIX}"))
    if matches:
        return matches[0]

    wanted = {
        _normalize_name(os.path.splitext(os.path.basename(video_path))[0]),
        _normalize_name(os.path.basename(video_dir)),
    }
    searched = [video_dir]
    for search_dir in shot_boundaries_search_dirs():
        searched.append(search_dir)
        for candidate in glob.glob(os.path.join(search_dir, f"*{SHOT_BOUNDARIES_SUFFIX}")):
            stem = os.path.basename(candidate)[: -len(SHOT_BOUNDARIES_SUFFIX)]
            if _normalize_name(stem) in wanted:
                target = os.path.join(video_dir, os.path.basename(candidate))
                shutil.copy2(candidate, target)
                return target

    raise FileNotFoundError(
        f"No *{SHOT_BOUNDARIES_SUFFIX} for this video in: " + ", ".join(searched)
    )


def load_dimension_indices(json_path: str) -> List[int]:
    with open(json_path, "r") as f:
        shot_data = json.load(f)
    return [entry["dimension_idx"] for entry in shot_data["data"]]


def load_shot_boundaries(json_path: str) -> Dict[str, Any]:
    """Returns the shot segmentation as {fps, shots: [{start_frame,
    end_frame}]}, where each shot spans frames dimension_idx through
    dimension_idx + duration (inclusive)."""
    with open(json_path, "r") as f:
        shot_data = json.load(f)
    shots = [
        {
            "start_frame": entry["dimension_idx"],
            "end_frame": entry["dimension_idx"] + entry["duration"],
        }
        for entry in shot_data["data"]
    ]
    return {"fps": shot_data.get("video_fps"), "shots": shots}


def frames_dir_for_video(video_path: str) -> str:
    video_dir = os.path.dirname(os.path.abspath(video_path))
    return os.path.join(video_dir, "frames")


def has_extracted_frames(video_path: str) -> bool:
    frames_dir = frames_dir_for_video(video_path)
    return os.path.isdir(frames_dir) and bool(glob.glob(os.path.join(frames_dir, "*.jpg")))


def get_video_fps(video_path: str) -> float:
    cap = cv2.VideoCapture(video_path)
    try:
        return cap.get(cv2.CAP_PROP_FPS) or 0.0
    finally:
        cap.release()


ProgressCallback = Optional[Callable[[int, int], None]]


def extract_frames(
    video_path: str,
    frame_indices: List[int],
    output_dir: str,
    progress: ProgressCallback = None,
) -> None:
    """
    Saves frame_<idx>.jpg for every index into output_dir. Frames already
    on disk are skipped, so an extraction interrupted halfway (e.g. the
    server stopped) resumes where it left off instead of starting over.
    progress(done, total) is called after each frame.
    """
    os.makedirs(output_dir, exist_ok=True)
    total = len(frame_indices)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    try:
        for done, frame_idx in enumerate(tqdm(frame_indices, desc="Extracting frames"), start=1):
            out_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
            if not os.path.isfile(out_path):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                success, frame = cap.read()
                if success:
                    # Write under a temp name (not *.jpg, so nothing globbing
                    # frames/ picks it up), then rename: a half-written jpg
                    # from an interrupted run must never look complete.
                    ok, encoded = cv2.imencode(".jpg", frame)
                    if ok:
                        tmp_path = out_path + ".part"
                        with open(tmp_path, "wb") as f:
                            f.write(encoded.tobytes())
                        os.replace(tmp_path, out_path)
                else:
                    print(f"Warning: could not read frame {frame_idx}")
            if progress:
                progress(done, total)
    finally:
        cap.release()


def extract_frames_from_video(video_path: str, progress: ProgressCallback = None) -> str:
    """
    Reads the `<video_name>_shot_boundaries_datamodel.json` for `video_path`
    (see find_shot_boundaries_json) and saves one .jpg per `dimension_idx`
    into a `frames/` folder alongside the video. Returns the output folder
    path.
    """
    json_path = find_shot_boundaries_json(video_path)
    frame_indices = load_dimension_indices(json_path)

    output_dir = frames_dir_for_video(video_path)
    extract_frames(video_path, frame_indices, output_dir, progress=progress)
    return output_dir


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract shot-boundary frames from a video as .jpg images"
    )
    parser.add_argument("video_path", type=str, help="Path to the video file")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = extract_frames_from_video(args.video_path)
    print(f"Frames saved to {output_dir}")


if __name__ == "__main__":
    main()