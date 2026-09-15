"""
VideoSearch GUI - proof of concept backend.

Serves the static front-end (index.html/style.css/app.js) from this same
folder and exposes:

  GET  /api/search?q=<query>&video_name=<name>&k=<k>
                                - embeds <query> with CLIP and searches that
                                  video's <video name>.faiss (models/search.py)
                                  for the k most similar shot-boundary frames
                                  (k defaults to 5, clamped to [1, 50]),
                                  returned as
                                  { query, results: [{ label, time, score, url }] }.
                                  Empty results carry a "message" when there's
                                  no video / no FAISS dataset built yet. Also
                                  clears that video's annotations memory file
                                  (see /api/annotations) -- boxes only apply
                                  to the result set they were drawn against,
                                  and this search replaces it with a new one.
  POST /api/feedback           - relevance feedback on a previous search's
                                  result set. Given {video_name, query, k,
                                  positive_labels, negative_labels} (labels
                                  the "Select frames" UI ruled out go in
                                  negative_labels, the rest of that result
                                  set in positive_labels), folds their average
                                  image embeddings into the query via
                                  Rocchio's algorithm (models/search.py's
                                  compute_feedback_query_vector) and
                                  re-searches the FAISS index with the
                                  updated query. Response is the same shape
                                  as GET /api/search plus query_vector (the
                                  updated query embedding, as a plain float
                                  list). Requires at least one
                                  negative_labels entry OR a bounding box
                                  saved (POST /api/annotations) on some
                                  frame in positive_labels / negative_labels
                                  -- otherwise 400s. Also returns boxes (the
                                  {label: [boxes...]} used, for any label
                                  that had one) and clears the annotations
                                  memory file once those boxes have been
                                  folded into the updated query, same as
                                  GET /api/search -- so resizing k on this
                                  same round (the GUI's k-slider) sends
                                  {..., query_vector} instead of re-sending
                                  positive_labels/negative_labels: that
                                  resends the vector this call returned and
                                  just re-searches at the new k
                                  (models/search.py's search_with_vector),
                                  which doesn't need the boxes to still
                                  exist. The GUI's "Explain" likewise resends
                                  this call's boxes rather than re-reading
                                  them, for the same reason.
  POST /api/explain             - explains a previous feedback round: given
                                  {video_name, query, positive_labels,
                                  negative_labels, boxes} (boxes is the
                                  {label: [boxes...]} POST /api/feedback's
                                  response carried for that round -- the
                                  memory file itself is typically already
                                  empty by now), captions frames
                                  (models/search.py's explain_feedback) and
                                  returns { query, positive: [...],
                                  negative: [...] } for the "Explain"
                                  gallery, each entry
                                  { label, url, caption, boxes }. A frame
                                  with boxes is captioned from ONLY its box
                                  crop(s) -- what the user specifically
                                  circled -- instead of the whole frame; the
                                  GUI draws those boxes over the frame in
                                  the gallery. positive only includes
                                  labels that have boxes (a positive frame
                                  with none isn't a specific enough signal
                                  to explain); negative includes every
                                  label regardless, falling back to the
                                  whole frame when it has no box. Purely
                                  explanatory: the actual query update (see
                                  /api/feedback)
                                  uses raw image embeddings, not these
                                  captions.
  POST /api/videos             - receives an opened video, stores it under
                                  database/<video name>/ and reports back
                                  the path to use as the reference copy.
  POST /api/extract-frames     - given {"video_name": ...}, builds
                                  database/<video name>/<video name>.faiss
                                  (next to the video and its shot-boundaries
                                  json, not inside frames/):
                                  1. if that .faiss file already exists, does
                                     nothing (reports it as skipped);
                                  2. elif database/<video name>/frames/ already
                                     has frames, builds the index from them;
                                  3. else looks for that video's
                                     *_shot_boundaries_datamodel.json,
                                     errors if missing, otherwise extracts
                                     the frames and then builds the index.
  GET    /api/pins?video_name=<name>
                                - reads (creating if missing)
                                  database/<video name>/<video name>_pins.json,
                                  the pins "memory" file, and returns
                                  { pins: [{ id, frame_number, time, label,
                                  time_seconds }] }.
  POST   /api/pins             - given {video_name, id, time, label}, adds
                                  (or updates, if id already exists) a pin
                                  in that video's memory file.
  DELETE /api/pins?video_name=<name>&id=<id>
                                - removes that pin from the memory file.
  GET    /api/annotations?video_name=<name>&label=<label>
                                - reads (creating if missing)
                                  database/<video name>/<video name>_annotations.json,
                                  the bounding-box "memory" file, and returns
                                  { label, boxes: [{ id, x, y, width, height }] }
                                  for that one frame (x/y/width/height are
                                  fractions of the frame's own size, 0-1).
  GET    /api/annotations?video_name=<name>
                                - (label omitted) returns the whole memory
                                  file instead of one frame:
                                  { annotations: { <label>: [boxes...] } } --
                                  used to mark which of the current search
                                  results already have boxes saved, so the
                                  Feedback button can enable itself without
                                  requiring a negative selection.
  POST   /api/annotations      - given {video_name, label, boxes}, replaces
                                  the stored box list for that frame in the
                                  memory file (an empty list drops the entry).

Run:
    python3 server.py
Then open:
    http://localhost:8000
"""

import os

# Must be set before torch/faiss are imported (by the models.* imports
# below) — OpenMP reads them at library-load time. Without this, faiss's
# IndexFlatIP.search() (used by /api/search, unlike the add()-only path
# /api/extract-frames uses) segfaults the whole server the first time it
# runs in a ThreadingHTTPServer request thread that already ran a torch
# forward pass in this process. Neither the torch-before-faiss import order
# nor faiss.omp_set_num_threads(1) alone was enough to prevent it here.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import functools
import json
import re
import socket
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from models.frame_extractor import (
    extract_frames_from_video,
    find_shot_boundaries_json,
    frames_dir_for_video,
    get_video_fps,
    has_extracted_frames,
)
from models.annotation import clear_annotations, get_boxes, load_annotations, save_boxes
from models.pins import build_pin_record, delete_pin, load_pins, pin_time_seconds, upsert_pin
from models.search import (
    compute_feedback_query_vector,
    explain_feedback,
    frame_path_for_label,
    search_frames,
    search_with_vector,
)
from models.write_faiss_index import build_index_for_frames, has_faiss_index

PORT = 8000
STATIC_DIR = Path(__file__).resolve().parent
DATABASE_DIR = STATIC_DIR / "database"
NO_SHOT_BOUNDARIES_ERROR = "Error: no shot_boudaries_file found."
EXISTING_DATASET_MESSAGE = "Dataset already available for this video."
NO_DATASET_MESSAGE = "No FAISS dataset for this video yet — click Create FAISS first."
DEFAULT_SEARCH_RESULT_COUNT = 5
MIN_SEARCH_RESULT_COUNT = 1
MAX_SEARCH_RESULT_COUNT = 50


def sanitize_name(name: str) -> str:
    name = Path(name).stem.strip()
    name = re.sub(r"[^A-Za-z0-9 _-]", "_", name)
    return name or "video"


VIDEO_EXTENSIONS = {
    ".mp4", ".m4v", ".mov", ".mkv", ".avi", ".webm",
    ".wmv", ".flv", ".mpg", ".mpeg", ".ts", ".3gp",
}


def find_existing_video(video_dir: Path) -> Path | None:
    # Only look at files with a video extension — a folder can also hold
    # subtitles, .nfo/poster files, etc. dropped in manually, and those
    # must never be picked as "the video" just for sorting first.
    candidates = sorted(
        p for p in video_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    return candidates[0] if candidates else None


def find_video_by_name(raw_video_name: str) -> tuple[str, Path | None]:
    video_name = sanitize_name(raw_video_name)
    video_dir = DATABASE_DIR / video_name
    video_path = find_existing_video(video_dir) if video_dir.is_dir() else None
    return video_name, video_path


RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/search":
            self.handle_search(parsed)
        elif parsed.path == "/api/pins":
            self.handle_get_pins(parsed)
        elif parsed.path == "/api/annotations":
            self.handle_get_annotations(parsed)
        elif self.headers.get("Range") and self.handle_range_request():
            pass
        else:
            super().do_GET()

    def handle_range_request(self) -> bool:
        # <video> seeking needs HTTP Range/206 support: without it the
        # browser can only treat what it has already buffered as seekable,
        # so scrubbing/clicking the timeline silently does nothing.
        # SimpleHTTPRequestHandler doesn't implement this, so we do it here
        # for any static file (falls back to a normal full-file GET for
        # everything else, including requests with no Range header).
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            return False

        match = RANGE_RE.match(self.headers["Range"])
        if not match:
            return False

        file_size = os.path.getsize(path)
        start_str, end_str = match.groups()
        if start_str:
            start = int(start_str)
            end = int(end_str) if end_str else file_size - 1
        else:
            # suffix range, e.g. "bytes=-500" -> last 500 bytes
            start = max(file_size - int(end_str), 0)
            end = file_size - 1
        end = min(end, file_size - 1)

        if start > end or start >= file_size:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{file_size}")
            self.end_headers()
            return True

        length = end - start + 1
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read(length)

        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            # The browser aborts in-flight range requests whenever the user
            # seeks again before the previous chunk finished sending — that's
            # normal <video> scrubbing behavior, not a server error.
            pass
        return True

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/videos":
            self.handle_upload_video()
        elif parsed.path == "/api/extract-frames":
            self.handle_extract_frames()
        elif parsed.path == "/api/pins":
            self.handle_upsert_pin()
        elif parsed.path == "/api/feedback":
            self.handle_feedback()
        elif parsed.path == "/api/explain":
            self.handle_explain()
        elif parsed.path == "/api/annotations":
            self.handle_save_annotations()
        else:
            self.send_error(404)

    def do_DELETE(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/pins":
            self.handle_delete_pin(parsed)
        else:
            self.send_error(404)

    def handle_search(self, parsed):
        params = parse_qs(parsed.query)
        query = params.get("q", [""])[0].strip()
        video_name = sanitize_name(params.get("video_name", [""])[0])

        try:
            k = int(params.get("k", [""])[0])
        except ValueError:
            k = DEFAULT_SEARCH_RESULT_COUNT
        k = max(MIN_SEARCH_RESULT_COUNT, min(k, MAX_SEARCH_RESULT_COUNT))

        if not query:
            self.respond_json({"query": query, "results": []})
            return

        video_dir = DATABASE_DIR / video_name
        video_path = find_existing_video(video_dir) if video_dir.is_dir() else None
        if not video_path or not has_faiss_index(str(video_path), video_name):
            self.respond_json({"query": query, "results": [], "message": NO_DATASET_MESSAGE})
            return

        matches = search_frames(str(video_path), video_name, query, k=k)
        # A fresh search starts a new round -- boxes drawn against whatever
        # was on screen before no longer refer to anything the user can
        # still act on, so the annotations memory file resets with it.
        clear_annotations(str(video_path), video_name)
        self.respond_json({"query": query, "results": self.matches_to_results(matches)})

    def matches_to_results(self, matches):
        return [
            {
                "label": match["label"],
                "time": match["time"],
                "score": match["score"],
                "url": "/" + str(Path(match["path"]).relative_to(STATIC_DIR)).replace("\\", "/"),
            }
            for match in matches
        ]

    def handle_feedback(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(body) if body else {}
        except json.JSONDecodeError:
            payload = {}

        query = str(payload.get("query", "")).strip()
        video_name = sanitize_name(payload.get("video_name", ""))
        positive_labels = payload.get("positive_labels") or []
        negative_labels = payload.get("negative_labels") or []
        query_vector = payload.get("query_vector")

        try:
            k = int(payload.get("k"))
        except (TypeError, ValueError):
            k = DEFAULT_SEARCH_RESULT_COUNT
        k = max(MIN_SEARCH_RESULT_COUNT, min(k, MAX_SEARCH_RESULT_COUNT))

        if not query:
            self.respond_json({"error": "Missing query."}, status=400)
            return

        video_dir = DATABASE_DIR / video_name
        video_path = find_existing_video(video_dir) if video_dir.is_dir() else None
        if not video_path or not has_faiss_index(str(video_path), video_name):
            self.respond_json({"query": query, "results": [], "message": NO_DATASET_MESSAGE})
            return

        # Resizing an already-computed feedback round (the k-slider): the
        # GUI resends the query_vector that round's initial /api/feedback
        # call returned, so this just re-searches at the new k -- no need
        # to recompute from positive_labels/negative_labels, whose boxes
        # (if any) clear_annotations may have already deleted below.
        if query_vector is not None:
            matches = search_with_vector(str(video_path), video_name, query_vector, k=k)
            self.respond_json({
                "query": query,
                "results": self.matches_to_results(matches),
                "query_vector": query_vector,
            })
            return

        # A negative selection isn't the only way to give feedback anymore --
        # a bounding box on any frame in the current result set (drawn via
        # the annotate tool) is its own positive signal, so it's enough on
        # its own even with nothing marked negative.
        boxes_by_label = {
            label: boxes
            for label in positive_labels + negative_labels
            for boxes in [get_boxes(str(video_path), video_name, label)]
            if boxes
        }
        if not negative_labels and not boxes_by_label:
            self.respond_json(
                {"error": "Select at least one frame, or draw a bounding box, to give feedback on."},
                status=400,
            )
            return

        updated_query_vector = compute_feedback_query_vector(
            str(video_path),
            video_name,
            query,
            positive_labels=positive_labels,
            negative_labels=negative_labels,
        )
        matches = search_with_vector(str(video_path), video_name, updated_query_vector[0].tolist(), k=k)
        # The boxes (if any) have already been folded into this round's
        # query above -- clear them so they don't also apply to whatever
        # search or feedback round comes next. boxes_by_label (gathered
        # above, before the clear) still reaches the GUI in this response
        # so a later "Explain" click can caption from them even though the
        # memory file itself is now empty.
        clear_annotations(str(video_path), video_name)
        self.respond_json({
            "query": query,
            "results": self.matches_to_results(matches),
            "query_vector": updated_query_vector[0].tolist(),
            "boxes": boxes_by_label,
        })

    def handle_explain(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(body) if body else {}
        except json.JSONDecodeError:
            payload = {}

        query = str(payload.get("query", "")).strip()
        video_name = sanitize_name(payload.get("video_name", ""))
        positive_labels = payload.get("positive_labels") or []
        negative_labels = payload.get("negative_labels") or []
        boxes_by_label = payload.get("boxes") or {}

        if not query:
            self.respond_json({"error": "Missing query."}, status=400)
            return
        if not positive_labels and not negative_labels:
            self.respond_json({"error": "No feedback to explain."}, status=400)
            return

        video_dir = DATABASE_DIR / video_name
        video_path = find_existing_video(video_dir) if video_dir.is_dir() else None
        if not video_path:
            self.respond_json({"error": "No video loaded for this name."}, status=404)
            return

        explained = explain_feedback(
            str(video_path),
            query,
            positive_labels=positive_labels,
            negative_labels=negative_labels,
            boxes_by_label=boxes_by_label,
        )

        def to_gallery(entries):
            return [
                {
                    "label": entry["label"],
                    "caption": entry["caption"],
                    "boxes": entry.get("boxes"),
                    "url": "/" + str(Path(frame_path_for_label(str(video_path), entry["label"])).relative_to(STATIC_DIR)).replace("\\", "/"),
                }
                for entry in entries
            ]

        self.respond_json({
            "query": query,
            "positive": to_gallery(explained["positive"]),
            "negative": to_gallery(explained["negative"]),
        })

    def handle_upload_video(self):
        raw_filename = unquote(self.headers.get("X-Filename", "video"))
        length = int(self.headers.get("Content-Length", 0))
        video_name = sanitize_name(raw_filename)
        video_dir = DATABASE_DIR / video_name

        # A folder for this video name already holds a video file -> reuse
        # it as the reference copy instead of writing a duplicate.
        existing = find_existing_video(video_dir) if video_dir.is_dir() else None

        if existing:
            self.rfile.read(length)  # drain the upload body, it's unused
            target = existing
            reused = True
        else:
            video_dir.mkdir(parents=True, exist_ok=True)
            target = video_dir / Path(raw_filename).name
            self.save_body_to_file(target, length)
            reused = False

        rel_path = "/" + str(target.relative_to(STATIC_DIR)).replace("\\", "/")
        self.respond_json({"name": video_name, "path": rel_path, "reused": reused})

    def handle_extract_frames(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(body) if body else {}
        except json.JSONDecodeError:
            payload = {}

        video_name = sanitize_name(payload.get("video_name", ""))
        video_dir = DATABASE_DIR / video_name
        video_path = find_existing_video(video_dir) if video_dir.is_dir() else None
        if not video_path:
            self.respond_json({"error": NO_SHOT_BOUNDARIES_ERROR}, status=404)
            return

        # 1. A FAISS index already exists for this video -> nothing to do.
        if has_faiss_index(str(video_path), video_name):
            self.respond_json({"skipped": True, "message": EXISTING_DATASET_MESSAGE})
            return

        frames_dir = frames_dir_for_video(str(video_path))

        # 2. Frames were already extracted -> build the index straight from
        #    them, no need to touch the shot-boundaries json again.
        if not has_extracted_frames(str(video_path)):
            # 3. Nothing exists yet -> need the shot-boundaries json to
            #    extract frames before an index can be built at all.
            try:
                find_shot_boundaries_json(str(video_path))
            except FileNotFoundError:
                self.respond_json({"error": NO_SHOT_BOUNDARIES_ERROR}, status=404)
                return
            extract_frames_from_video(str(video_path))

        index_path = build_index_for_frames(str(video_path), frames_dir, video_name)

        rel_output = "/" + str(Path(frames_dir).relative_to(STATIC_DIR)).replace("\\", "/")
        rel_index = "/" + str(Path(index_path).relative_to(STATIC_DIR)).replace("\\", "/")
        self.respond_json({"output_dir": rel_output, "faiss_path": rel_index})

    def handle_get_pins(self, parsed):
        params = parse_qs(parsed.query)
        video_name, video_path = find_video_by_name(params.get("video_name", [""])[0])
        if not video_path:
            self.respond_json({"pins": []})
            return

        pins = load_pins(str(video_path), video_name)
        fps = get_video_fps(str(video_path))
        payload = [
            {**pin, "time_seconds": pin_time_seconds(pin, fps)}
            for pin in pins
        ]
        self.respond_json({"pins": payload})

    def handle_upsert_pin(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(body) if body else {}
        except json.JSONDecodeError:
            payload = {}

        video_name, video_path = find_video_by_name(payload.get("video_name", ""))
        if not video_path:
            self.respond_json({"error": "No video loaded for this name."}, status=404)
            return

        try:
            pin_id = int(payload["id"])
            time_seconds = float(payload["time"])
        except (KeyError, TypeError, ValueError):
            self.respond_json({"error": "Expected numeric 'id' and 'time'."}, status=400)
            return
        label = str(payload.get("label") or f"Marker {pin_id}")

        pin = build_pin_record(str(video_path), pin_id, time_seconds, label)
        pins = upsert_pin(str(video_path), video_name, pin)
        self.respond_json({"pin": pin, "pins": pins})

    def handle_delete_pin(self, parsed):
        params = parse_qs(parsed.query)
        video_name, video_path = find_video_by_name(params.get("video_name", [""])[0])
        try:
            pin_id = int(params.get("id", [""])[0])
        except ValueError:
            self.respond_json({"error": "Expected numeric 'id'."}, status=400)
            return
        if not video_path:
            self.respond_json({"error": "No video loaded for this name."}, status=404)
            return

        pins = delete_pin(str(video_path), video_name, pin_id)
        self.respond_json({"pins": pins})

    def handle_get_annotations(self, parsed):
        params = parse_qs(parsed.query)
        label = params.get("label", [""])[0]
        video_name, video_path = find_video_by_name(params.get("video_name", [""])[0])

        if not label:
            annotations = load_annotations(str(video_path), video_name) if video_path else {}
            self.respond_json({"annotations": annotations})
            return

        if not video_path:
            self.respond_json({"label": label, "boxes": []})
            return

        boxes = get_boxes(str(video_path), video_name, label)
        self.respond_json({"label": label, "boxes": boxes})

    def handle_save_annotations(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(body) if body else {}
        except json.JSONDecodeError:
            payload = {}

        label = str(payload.get("label") or "")
        video_name, video_path = find_video_by_name(payload.get("video_name", ""))
        if not video_path:
            self.respond_json({"error": "No video loaded for this name."}, status=404)
            return
        if not label:
            self.respond_json({"error": "Missing frame label."}, status=400)
            return

        boxes = payload.get("boxes") or []
        boxes = save_boxes(str(video_path), video_name, label, boxes)
        self.respond_json({"label": label, "boxes": boxes})

    def save_body_to_file(self, target: Path, length: int):
        with open(target, "wb") as f:
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                f.write(chunk)
                remaining -= len(chunk)

    def respond_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        # keep the console readable during the POC
        if urlparse(self.path).path in ("/api/search", "/api/videos", "/api/extract-frames", "/api/pins", "/api/feedback", "/api/explain", "/api/annotations"):
            super().log_message(format, *args)

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            # Client (e.g. the <video> element) closed the connection
            # mid-transfer, which happens routinely during seeking.
            self.close_connection = True


if __name__ == "__main__":
    DATABASE_DIR.mkdir(exist_ok=True)
    handler = functools.partial(Handler, directory=str(STATIC_DIR))
    server = ThreadingHTTPServer(("localhost", PORT), handler)
    print(f"Serving VideoSearch GUI on http://localhost:{PORT}")
    server.serve_forever()
