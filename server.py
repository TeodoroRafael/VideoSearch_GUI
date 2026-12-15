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
                                  { query, results: [{ label, time, frame_idx,
                                  score, url }] }.
                                  Empty results carry a "message" when there's
                                  no video / no FAISS dataset built yet. Also
                                  clears that video's annotations memory file
                                  (see /api/annotations) -- annotations only
                                  apply to the result set they were made against,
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
                                  negative_labels entry OR an annotation
                                  (segments or bounding boxes, saved via
                                  POST /api/annotations) on some frame in
                                  positive_labels / negative_labels --
                                  otherwise 400s. Selected segments are
                                  applied by erasing every unselected pixel
                                  (segments/<frame>_selected.png). Also
                                  returns annotations ({label: {mode, boxes,
                                  segment_ids, selected_url}} for every
                                  label that had one) and clears the
                                  annotations memory file once they have
                                  been folded into the updated query, same as
                                  GET /api/search -- so resizing k on this
                                  same round (the GUI's k-slider) sends
                                  {..., query_vector} instead of re-sending
                                  positive_labels/negative_labels: that
                                  resends the vector this call returned and
                                  just re-searches at the new k
                                  (models/search.py's search_with_vector),
                                  which doesn't need the annotations to
                                  still exist. The GUI's "Explain" likewise
                                  resends this call's annotations rather
                                  than re-reading them, for the same reason.
  POST /api/explain             - explains a previous feedback round: given
                                  {video_name, query, positive_labels,
                                  negative_labels, annotations} (annotations
                                  is what POST /api/feedback's response
                                  carried for that round -- the memory file
                                  itself is typically already empty by
                                  now; the older {label: [boxes]} "boxes"
                                  key is still accepted), captions frames
                                  (models/search.py's explain_feedback) and
                                  returns { query, positive: [...],
                                  negative: [...] } for the "Explain"
                                  gallery, each entry
                                  { label, url, caption, mode, boxes }. An
                                  annotated frame is captioned from ONLY
                                  what the user marked -- its box crop(s),
                                  or its selected segments with everything
                                  else erased (url then points at that
                                  image) -- instead of the whole frame; the
                                  GUI draws boxes over the frame in the
                                  gallery. positive only includes labels
                                  that have an annotation (a positive frame
                                  with none isn't a specific enough signal
                                  to explain); negative includes every
                                  label regardless, falling back to the
                                  whole frame when it has none. Purely
                                  explanatory: the actual query update (see
                                  /api/feedback)
                                  uses raw image embeddings, not these
                                  captions.
  GET  /api/videos?filename=<file name>
                                - whether that video is already in
                                  database/ (by its sanitized name), so the
                                  GUI can skip re-uploading it:
                                  { exists, name, path, status } (path and
                                  status only when it exists; status as in
                                  GET /api/process).
  POST /api/videos             - receives an opened video, stores it under
                                  database/<video name>/ (written to a .part
                                  file and renamed once complete, so an
                                  interrupted upload never looks like a
                                  stored video) and reports back
                                  { name, path, reused, status }. An already
                                  stored video is reused, not duplicated.
  POST /api/process            - given {"video_name": ...}, starts making
                                  that video searchable in the background
                                  (models/video_pipeline.py): extract one
                                  frame per shot-boundary keyframe (the
                                  *_shot_boundaries_datamodel.json is looked
                                  up in its database folder, else in
                                  RTL Data/ by matching name and copied in
                                  -- see frame_extractor's
                                  find_shot_boundaries_json), then build
                                  database/<video name>/<video name>.faiss.
                                  No-op if it's already ready or running.
                                  Returns the status (see below).
  GET  /api/process?video_name=<name>
                                - that video's processing status:
                                  { state: "ready" } |
                                  { state: "processing", stage: "frames" |
                                    "index", done, total } |
                                  { state: "error", message } |
                                  { state: "idle" } (not processed, no job
                                  running). The GUI polls this and keeps
                                  the interface locked until "ready".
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
  GET    /api/shots?video_name=<name>
                                - reads that video's
                                  *_shot_boundaries_datamodel.json and returns
                                  { fps, shots: [{ start_frame, end_frame }] },
                                  each shot spanning frames dimension_idx
                                  through dimension_idx + duration. Used to
                                  highlight, on the timeline, the shot a
                                  clicked search result belongs to. Empty
                                  shots when there's no such json.
  GET    /api/segments?video_name=<name>&label=<label>
                                - segments that frame with SAM
                                  (models/segmentation.py) the first time
                                  it's asked for, caching the label map as
                                  database/<video name>/segments/<frame>.png
                                  (segment id = R + 256 * G, 0 = none), and
                                  returns { label, url, count }. Used by the
                                  annotate modal's Segments mode.
  GET    /api/annotations?video_name=<name>&label=<label>
                                - reads (creating if missing)
                                  database/<video name>/<video name>_annotations.json,
                                  the annotation "memory" file, and returns
                                  { label, annotation } for that one frame:
                                  annotation is null or { mode, boxes,
                                  segment_ids } -- mode "segments" (ids into
                                  the frame's SAM label map) or "boxes"
                                  ([{ id, x, y, width, height }], fractions
                                  of the frame's own size, 0-1).
  GET    /api/annotations?video_name=<name>
                                - (label omitted) returns the whole memory
                                  file instead of one frame:
                                  { annotations: { <label>: annotation } } --
                                  used to mark which of the current search
                                  results already have an annotation saved,
                                  so the Feedback button can enable itself
                                  without requiring a negative selection.
  POST   /api/annotations      - given {video_name, label, mode, boxes |
                                  segment_ids}, replaces whatever that frame
                                  had stored (one method per frame -- saving
                                  segments discards its boxes and vice
                                  versa; an empty selection drops the entry).
                                  mode defaults to "boxes" when omitted.

Run:
    python3 server.py
Then open:
    http://localhost:8000
"""

import os

# Must be set before torch/faiss are imported (by the models.* imports
# below) — OpenMP reads them at library-load time. Without this, faiss's
# IndexFlatIP.search() (used by /api/search, unlike the add()-only path
# index-building path uses) segfaults the whole server the first time it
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
    find_shot_boundaries_json,
    frames_dir_for_video,
    get_video_fps,
    load_shot_boundaries,
)
from models.annotation import (
    ANNOTATION_MODES,
    clear_annotations,
    get_annotation,
    load_all_annotations,
    normalize_annotation,
    save_annotation,
)
from models.segmentation import ensure_segment_map
from models.query_expansion import caption_highlights, caption_lexicon
from models.pins import build_pin_record, delete_pin, load_pins, pin_time_seconds, upsert_pin
from models.search import (
    compute_feedback_query_vector,
    explain_feedback,
    frame_path_for_label,
    prepare_annotation,
    search_frames,
    search_with_vector,
)
from models.write_faiss_index import has_faiss_index
from models import video_pipeline

PORT = 8000
STATIC_DIR = Path(__file__).resolve().parent
DATABASE_DIR = STATIC_DIR / "database"
NO_DATASET_MESSAGE = "This video hasn't been processed yet — load it again to process it."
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
    # The GUI files (index.html, app.js, style.css) must always be
    # revalidated: without this the browser may reuse a cached app.js that
    # doesn't match the current index.html / API, and the page silently
    # breaks (no upload processing, search stays disabled).
    NO_CACHE_SUFFIXES = (".html", ".js", ".css")

    def end_headers(self):
        path = urlparse(self.path).path
        if path == "/" or path.endswith(self.NO_CACHE_SUFFIXES) or path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/search":
            self.handle_search(parsed)
        elif parsed.path == "/api/videos":
            self.handle_check_video(parsed)
        elif parsed.path == "/api/process":
            self.handle_get_process(parsed)
        elif parsed.path == "/api/pins":
            self.handle_get_pins(parsed)
        elif parsed.path == "/api/annotations":
            self.handle_get_annotations(parsed)
        elif parsed.path == "/api/shots":
            self.handle_get_shots(parsed)
        elif parsed.path == "/api/segments":
            self.handle_get_segments(parsed)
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
        elif parsed.path == "/api/process":
            self.handle_start_process()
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

    @staticmethod
    def static_url(path) -> str:
        return "/" + str(Path(path).resolve().relative_to(STATIC_DIR)).replace("\\", "/")

    def matches_to_results(self, matches):
        return [
            {
                "label": match["label"],
                "time": match["time"],
                "frame_idx": match["frame_idx"],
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
        # an annotation (SAM segments or bounding boxes, via the annotate
        # tool) on any frame in the current result set is its own positive
        # signal, so it's enough on its own even with nothing marked
        # negative. prepare_annotation() is where selected segments get
        # their unselected pixels erased (segments/<frame>_selected.png).
        annotations_by_label = {
            label: prepared
            for label in positive_labels + negative_labels
            for prepared in [prepare_annotation(
                str(video_path), label, get_annotation(str(video_path), video_name, label)
            )]
            if prepared
        }
        if not negative_labels and not annotations_by_label:
            self.respond_json(
                {"error": "Select at least one frame, or annotate one, to give feedback on."},
                status=400,
            )
            return

        updated_query_vector, expanded_terms = compute_feedback_query_vector(
            str(video_path),
            video_name,
            query,
            positive_labels=positive_labels,
            negative_labels=negative_labels,
            annotations_by_label=annotations_by_label,
            return_expansion=True,
        )
        matches = search_with_vector(str(video_path), video_name, updated_query_vector[0].tolist(), k=k)
        # The annotations (if any) have already been folded into this
        # round's query above -- clear them so they don't also apply to
        # whatever search or feedback round comes next. annotations_by_label
        # (gathered above, before the clear) still reaches the GUI in this
        # response so a later "Explain" click can caption from them even
        # though the memory file itself is now empty.
        clear_annotations(str(video_path), video_name)
        self.respond_json({
            "query": query,
            "results": self.matches_to_results(matches),
            "query_vector": updated_query_vector[0].tolist(),
            "annotations": self.annotations_payload(annotations_by_label),
            # WordNet terms folded into this round's query (shown by Explain).
            "expanded_terms": expanded_terms,
        })

    def annotations_payload(self, annotations_by_label):
        """Prepared annotations -> JSON for the GUI: {label: {mode, boxes,
        segment_ids, selected_url}} (selected_url -- the frame with only
        the selected segments kept -- only for segments)."""
        payload = {}
        for label, annotation in annotations_by_label.items():
            entry = {
                "mode": annotation["mode"],
                "boxes": annotation["boxes"],
                "segment_ids": annotation["segment_ids"],
            }
            if annotation.get("selected_path"):
                entry["selected_url"] = self.static_url(annotation["selected_path"])
            payload[label] = entry
        return payload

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
        raw_annotations = payload.get("annotations")
        if raw_annotations is None:
            raw_annotations = payload.get("boxes") or {}  # older {label: [boxes]} shape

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

        # Rebuilt from what the feedback response carried (the memory file
        # is already cleared by now); segments are re-resolved against
        # their label map on disk, so the client can't point this at an
        # arbitrary image.
        annotations_by_label = {
            label: prepared
            for label, raw in raw_annotations.items()
            for prepared in [prepare_annotation(str(video_path), label, normalize_annotation(raw))]
            if prepared
        }

        explained = explain_feedback(
            str(video_path),
            query,
            positive_labels=positive_labels,
            negative_labels=negative_labels,
            annotations_by_label=annotations_by_label,
        )

        # Words in the captions that belong to the query's WordNet
        # neighbourhood (query words, their relatives, and the terms the
        # feedback round actually folded in), for the GUI to highlight.
        expanded_terms = payload.get("expanded_terms") or []
        if not isinstance(expanded_terms, list):
            expanded_terms = []
        lexicon = caption_lexicon(query, [t for t in expanded_terms if isinstance(t, dict)])

        def to_gallery(entries):
            return [
                {
                    "label": entry["label"],
                    "caption": entry["caption"],
                    "highlights": caption_highlights(entry["caption"], lexicon),
                    "mode": entry.get("mode"),
                    "boxes": entry.get("boxes"),
                    "url": self.static_url(entry.get("image_path") or frame_path_for_label(str(video_path), entry["label"])),
                }
                for entry in entries
            ]

        self.respond_json({
            "query": query,
            "positive": to_gallery(explained["positive"]),
            "negative": to_gallery(explained["negative"]),
        })

    def video_status(self, video_path, video_name):
        return video_pipeline.get_status(str(video_path), video_name)

    def handle_check_video(self, parsed):
        params = parse_qs(parsed.query)
        video_name, video_path = find_video_by_name(params.get("filename", [""])[0])
        if not video_path:
            self.respond_json({"exists": False, "name": video_name})
            return
        self.respond_json({
            "exists": True,
            "name": video_name,
            "path": self.static_url(video_path),
            "status": self.video_status(video_path, video_name),
        })

    def handle_upload_video(self):
        raw_filename = unquote(self.headers.get("X-Filename", "video"))
        length = int(self.headers.get("Content-Length", 0))
        video_name = sanitize_name(raw_filename)
        video_dir = DATABASE_DIR / video_name

        # A folder for this video name already holds a video file -> reuse
        # it as the reference copy instead of writing a duplicate. (The GUI
        # checks GET /api/videos first and doesn't send the body at all in
        # that case; this is the fallback for any other client.)
        existing = find_existing_video(video_dir) if video_dir.is_dir() else None

        if existing:
            self.rfile.read(length)  # drain the upload body, it's unused
            target = existing
            reused = True
        else:
            video_dir.mkdir(parents=True, exist_ok=True)
            target = video_dir / Path(raw_filename).name
            partial = target.with_name(target.name + ".part")
            written = self.save_body_to_file(partial, length)
            if written != length:
                partial.unlink(missing_ok=True)
                self.respond_json({"error": "Upload was interrupted."}, status=400)
                return
            partial.replace(target)
            reused = False

        self.respond_json({
            "name": video_name,
            "path": self.static_url(target),
            "reused": reused,
            "status": self.video_status(target, video_name),
        })

    def read_json_body(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length else b""
        try:
            return json.loads(body) if body else {}
        except json.JSONDecodeError:
            return {}

    def handle_start_process(self):
        video_name, video_path = find_video_by_name(self.read_json_body().get("video_name", ""))
        if not video_path:
            self.respond_json({"error": "No video loaded for this name."}, status=404)
            return
        self.respond_json(video_pipeline.start(str(video_path), video_name))

    def handle_get_process(self, parsed):
        params = parse_qs(parsed.query)
        video_name, video_path = find_video_by_name(params.get("video_name", [""])[0])
        if not video_path:
            self.respond_json({"error": "No video loaded for this name."}, status=404)
            return
        self.respond_json(self.video_status(video_path, video_name))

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

    def handle_get_shots(self, parsed):
        params = parse_qs(parsed.query)
        video_name, video_path = find_video_by_name(params.get("video_name", [""])[0])
        if not video_path:
            self.respond_json({"fps": None, "shots": []})
            return

        try:
            json_path = find_shot_boundaries_json(str(video_path))
        except FileNotFoundError:
            self.respond_json({"fps": None, "shots": []})
            return

        shot_data = load_shot_boundaries(json_path)
        if not shot_data["fps"]:
            shot_data["fps"] = get_video_fps(str(video_path)) or None
        self.respond_json(shot_data)

    def handle_get_segments(self, parsed):
        params = parse_qs(parsed.query)
        label = params.get("label", [""])[0]
        video_name, video_path = find_video_by_name(params.get("video_name", [""])[0])
        if not video_path:
            self.respond_json({"error": "No video loaded for this name."}, status=404)
            return

        frame_path = Path(frame_path_for_label(str(video_path), label)).resolve()
        frames_dir = Path(frames_dir_for_video(str(video_path))).resolve()
        if not label or frame_path.parent != frames_dir or not frame_path.is_file():
            self.respond_json({"error": "Unknown frame."}, status=404)
            return

        try:
            map_path, count = ensure_segment_map(str(video_path), label, str(frame_path))
        except Exception as err:  # SAM download/inference failure -- report it, don't kill the request thread
            self.respond_json({"error": f"Segmentation failed: {err}"}, status=500)
            return
        self.respond_json({"label": label, "url": self.static_url(map_path), "count": count})

    def handle_get_annotations(self, parsed):
        params = parse_qs(parsed.query)
        label = params.get("label", [""])[0]
        video_name, video_path = find_video_by_name(params.get("video_name", [""])[0])

        if not label:
            annotations = load_all_annotations(str(video_path), video_name) if video_path else {}
            self.respond_json({"annotations": annotations})
            return

        annotation = get_annotation(str(video_path), video_name, label) if video_path else None
        self.respond_json({"label": label, "annotation": annotation})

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

        mode = payload.get("mode") or "boxes"
        if mode not in ANNOTATION_MODES:
            self.respond_json({"error": f"Unknown annotation mode: {mode}."}, status=400)
            return

        try:
            annotation = save_annotation(
                str(video_path),
                video_name,
                label,
                mode,
                boxes=payload.get("boxes") or [],
                segment_ids=payload.get("segment_ids") or [],
            )
        except (TypeError, ValueError):
            self.respond_json({"error": "Invalid annotation."}, status=400)
            return
        self.respond_json({"label": label, "annotation": annotation})

    def save_body_to_file(self, target: Path, length: int) -> int:
        """Streams the request body into `target`; returns the bytes written
        (less than `length` if the client disconnected mid-upload)."""
        written = 0
        with open(target, "wb") as f:
            while written < length:
                chunk = self.rfile.read(min(1024 * 1024, length - written))
                if not chunk:
                    break
                f.write(chunk)
                written += len(chunk)
        return written

    def respond_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        # keep the console readable during the POC
        if urlparse(self.path).path in ("/api/search", "/api/videos", "/api/pins", "/api/feedback", "/api/explain", "/api/annotations", "/api/segments"):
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
