# VideoSearch — Architecture

A minimal video editor / search UI: static front-end + a single-file Python
backend (`server.py`), plus a small `models/` package it calls into for
frame extraction, FAISS index building, and relevance feedback. See
[requirements.txt](requirements.txt) for the Python dependencies — the
backend is no longer standard-library-only now that it builds CLIP-based
FAISS datasets and, for Explain, runs a captioning VLM.

## Files

| File | Role |
|---|---|
| [index.html](index.html) | Page structure: player, controls, timeline, search panel, result actions, annotate modal, Explain modal |
| [style.css](style.css) | Dark theme, layout (player top half, search strip below), result-action buttons, result-card highlight states (green = has boxes, red = marked negative), annotate modal, Explain modal |
| [app.js](app.js) | All front-end behavior — player, timeline/hover-preview, pins, keyboard shortcuts, search wiring (incl. the locked/"New search" box state), Create FAISS button, Select frames/Feedback/Explain wiring, the bounding-box annotate modal and drag-to-draw canvas |
| [server.py](server.py) | Serves the static files, stores/reuses uploaded videos under `database/`, exposes `/api/search`, `/api/feedback`, `/api/explain`, `/api/videos`, `/api/extract-frames`, `/api/pins`, `/api/annotations` |
| [models/frame_extractor.py](models/frame_extractor.py) | Reads a video's `*_shot_boundaries_datamodel.json` and saves one `.jpg` per shot-boundary `dimension_idx` into `frames/` next to the video |
| [models/write_faiss_index.py](models/write_faiss_index.py) | Encodes a folder of frames with a VLM (CLIP by default) and writes/loads the resulting FAISS index; also the standalone `write_faiss_index.py` CLI for building an index over an arbitrary image folder |
| [models/annotation.py](models/annotation.py) | Reads/writes `<video name>_annotations.json`, the bounding-box "memory" file: `load_annotations()`/`save_annotations()`, `get_boxes()`/`save_boxes()` for one frame, `clear_annotations()` to drop the whole file once a round has consumed it |
| [models/search.py](models/search.py) | `search_frames()` embeds a text query and searches a video's FAISS index for the `k` most similar frames (cosine similarity); `compute_feedback_query_vector()` folds relevance feedback (whole frames and/or bounding-box crops) into the query, weighted per the formula below; `search_with_vector()` re-searches the index with an already-computed vector (what resizing `k` reuses); `explain_feedback()` captions a feedback round's frames — every negative one, and only the positive ones with a saved box — for the Explain modal |
| [models/relevance_feedback.py](models/relevance_feedback.py) | `RocchioUpdate` (the original `alpha*query + beta*positive - gamma*negative` query-update math — still used by `checkpoints/relevance_feedback_checkpoint.py`; the live app's `compute_feedback_query_vector` extends this formula and applies it directly rather than through this class, see below); `ImageEmbeddingRelevanceFeedback` (embeds and averages retrieval-space image embeddings — `embed_average()` computes one group's average, e.g. "box crops from positive frames", so the live query update can combine several differently-weighted groups); `CaptionVLMRelevanceFeedback` (captions images with a VLM and embeds the captions — used by `explain_feedback` and the checkpoint, not by the live query update); `crop_annotation_boxes()` crops+resizes a frame's saved boxes to the model's input size; `whole_image_box()` helper for treating a whole image as one fragment; `ImageBasedVLMRelevanceFeedback` (extracts annotated image fragments — defined but not currently wired into any flow) |
| [models/configs.py](models/configs.py), [models/clip.py](models/clip.py), [models/siglip.py](models/siglip.py), [models/llava.py](models/llava.py), [models/vlm_wrapper.py](models/vlm_wrapper.py), [models/utils.py](models/utils.py) | VLM model/processor wrappers (CLIP, SigLIP, LLaVA) that `write_faiss_index.py` and `search.py` pick between via `model_family` |
| [checkpoints/vlm_checkpoint.py](checkpoints/vlm_checkpoint.py), [checkpoints/relevance_feedback_checkpoint.py](checkpoints/relevance_feedback_checkpoint.py) | Standalone, offline-image scripts proving the embedding/captioning/Rocchio pipeline actually works (cosine similarity between matching text/images; relevance feedback closing the gap between images marked Relevant vs Irrelevant) — not part of the running app, and unaffected by the live app's extended query-update formula |
| `requirements.txt` | pip dependencies for `server.py` and the `models/` package (torch, transformers, faiss-cpu, opencv-python-headless, ...) |
| `database/<video name>/<file>` | On-disk reference copy of each opened video (created on first open, reused after) |
| `database/<video name>/<video name>.faiss`, `..._id_map.json` | FAISS dataset built by the Create FAISS button — index + id→path lookup, saved next to the video |
| `database/<video name>/frames/` | Shot-boundary frames extracted from the video, named `frame_<dimension_idx>.jpg` |
| `database/<video name>/<video name>_annotations.json` | Bounding boxes saved by the annotate modal, keyed by frame label — deliberately short-lived (see "Flow: annotating a frame" below), so this file is usually empty or absent |

## Component overview

```mermaid
graph TD
    subgraph Browser
        HTML[index.html] --> CSS[style.css]
        HTML --> JS[app.js]
    end

    subgraph "Python process (server.py)"
        STATIC["Static file handler\n(index.html / style.css / app.js)"]
        RANGE["Range/206 handler\n(video seeking)"]
        SEARCH["GET /api/search\nhandle_search()"]
        FEEDBACK["POST /api/feedback\nhandle_feedback()"]
        EXPLAIN["POST /api/explain\nhandle_explain()"]
        UPLOAD["POST /api/videos\nfind_existing_video() / save"]
        EXTRACT["POST /api/extract-frames\nhandle_extract_frames()"]
        ANNOT_GET["GET /api/annotations\nhandle_get_annotations()"]
        ANNOT_POST["POST /api/annotations\nhandle_save_annotations()"]
    end

    subgraph "models/"
        FE["frame_extractor.py\nextract_frames_from_video()"]
        WFI["write_faiss_index.py\nbuild_index_for_frames()"]
        SRCH["search.py\nsearch_frames()\ncompute_feedback_query_vector()\nsearch_with_vector()\nexplain_feedback()"]
        RFB["relevance_feedback.py\nRocchioUpdate\nImageEmbeddingRelevanceFeedback\nCaptionVLMRelevanceFeedback\ncrop_annotation_boxes()"]
        ANNOT["annotation.py\nload/save/get/clear_annotations()"]
    end

    DB[("database/<video name>/\nvideo, json, frames/, .faiss, _annotations.json")]

    JS -- "GET /" --> STATIC
    JS -- "GET video src (Range)" --> RANGE
    JS -- "GET /api/search?q=&video_name=" --> SEARCH
    JS -- "POST /api/feedback\n(Feedback click)" --> FEEDBACK
    JS -- "POST /api/explain\n(Explain click)" --> EXPLAIN
    JS -- "POST /api/videos" --> UPLOAD
    JS -- "POST /api/extract-frames\n(Create FAISS click)" --> EXTRACT
    JS -- "GET /api/annotations\n(annotate modal open)" --> ANNOT_GET
    JS -- "POST /api/annotations\n(annotate modal Save)" --> ANNOT_POST
    RANGE --> DB
    UPLOAD --> DB
    EXTRACT --> FE
    EXTRACT --> WFI
    SEARCH --> SRCH
    SEARCH --> ANNOT
    FEEDBACK --> SRCH
    FEEDBACK --> ANNOT
    EXPLAIN --> SRCH
    ANNOT_GET --> ANNOT
    ANNOT_POST --> ANNOT
    SRCH --> RFB
    SRCH --> ANNOT
    FE --> DB
    WFI --> DB
    SRCH --> DB
    ANNOT --> DB
```

## Flow: opening a video

`videoInput` change handler in [app.js](app.js) → `uploadVideo()` → `POST /api/videos` in [server.py](server.py).

```mermaid
sequenceDiagram
    participant U as User
    participant FE as app.js
    participant BE as server.py
    participant FS as database/ (disk)

    U->>FE: picks a file ("Open video")
    FE->>BE: POST /api/videos (header X-Filename, body = file bytes)
    BE->>BE: sanitize_name(filename) -> folder name
    BE->>FS: look for a video file already in database/<name>/
    alt a video file already exists there
        BE-->>FE: { path, reused: true } (existing file kept as-is)
    else nothing there yet
        BE->>FS: mkdir database/<name>/ and write the uploaded bytes
        BE-->>FE: { path, reused: false }
    end
    FE->>FE: video.src = path, captureVideo.src = path
    FE->>BE: GET <path> with Range headers (as the player seeks)
    BE-->>FE: 206 Partial Content
```

`find_existing_video()` only considers files whose extension is a known
video type — this matters because a folder can also hold `.DS_Store`,
subtitles, or files a separate pipeline dropped in (`.h5`, `.json`, etc.);
those must never be picked as "the video".

## Flow: building a FAISS dataset (Create FAISS button)

`createFaissBtn` click handler in [app.js](app.js) → `createFaissIndex()` →
`POST /api/extract-frames` → `handle_extract_frames()` in [server.py](server.py),
which walks through three cases in order — each one short-circuits the rest:

```mermaid
sequenceDiagram
    participant U as User
    participant FE as app.js
    participant BE as server.py
    participant M as models/
    participant FS as database/<video name>/ (disk)

    U->>FE: clicks "Create FAISS"
    FE->>FE: disable button + "Load video", show animated "Building FAISS index..." toast
    FE->>BE: POST /api/extract-frames { video_name }

    alt <video name>.faiss already exists
        BE->>FS: has_faiss_index()
        BE-->>FE: { skipped: true, message: "Dataset already available for this video." }
    else frames/ already has frames
        BE->>FS: has_extracted_frames()
        BE->>M: write_faiss_index.build_index_for_frames(video_path, frames_dir, video_name)
        M->>FS: write <video name>.faiss + <video name>_id_map.json
        BE-->>FE: { output_dir, faiss_path }
    else nothing extracted yet
        BE->>FS: find_shot_boundaries_json() (*_shot_boundaries_datamodel.json)
        alt json missing
            BE-->>FE: 404 { error: "Error: no shot_boudaries_file found." }
        else json found
            BE->>M: frame_extractor.extract_frames_from_video(video_path)
            M->>FS: write frames/frame_<dimension_idx>.jpg
            BE->>M: write_faiss_index.build_index_for_frames(...)
            M->>FS: write <video name>.faiss + <video name>_id_map.json
            BE-->>FE: { output_dir, faiss_path }
        end
    end

    FE->>FE: stop the toast animation, show final message for 2-3s,\nre-enable button + "Load video"
```

Notes:

- The `.faiss` file and its `_id_map.json` are saved **next to the video and
  its shot-boundaries json** (`database/<video name>/`), not inside
  `frames/` — `frames/` only ever holds the extracted `.jpg` images.
- `build_index_for_frames()` loads CLIP (`openai/clip-vit-base-patch32` by
  default, via [models/configs.py](models/configs.py)) and encodes every
  frame; this is the slow step (tens of seconds for ~1,000 frames on CPU),
  which is why the button is disabled and the toast animates until the
  request resolves.
- **Import-order gotcha**: [models/write_faiss_index.py](models/write_faiss_index.py)
  imports `torch` before `faiss`. On macOS, the reverse order corrupts
  torch's thread-pool initialization and segfaults on the first model
  forward pass — this isn't optional style, don't reorder those imports.

## Flow: searching

`searchForm` submit handler in [app.js](app.js) → `performSearch()` →
`GET /api/search` → `handle_search()` in [server.py](server.py) →
`search.search_frames()`, which embeds the query with CLIP and does a
cosine-similarity search over the video's FAISS index:

```mermaid
sequenceDiagram
    participant U as User
    participant FE as app.js
    participant BE as server.py
    participant M as models/search.py
    participant FS as database/<video name>/ (disk)

    U->>FE: types a query, clicks Search (or presses Enter)

    alt query is empty
        FE->>FE: no-op — searchForm submit handler returns early
    else query is non-empty
        FE->>BE: GET /api/search?q=<query>&video_name=<name>&k=<kSlider value>
        alt no video / no <video name>.faiss yet
            BE-->>FE: { results: [], message: "No FAISS dataset..." }
        else dataset exists
            BE->>M: search_frames(video_path, video_name, query, k)
            M->>FS: faiss.read_index(<video name>.faiss) + load <video name>_id_map.json
            M->>M: embed_query() — CLIP text embedding, L2-normalized
            M->>FS: index.search() — top-k by cosine similarity (inner product on normalized vectors)
            M-->>BE: [{ label, path, frame_idx, time, score }, ...]
            BE-->>FE: { results: [{ label, time, score, url }, ...] }
        end
        FE->>FE: renderFrameResults() — one card per match (frame image, time, similarity score)
        FE->>FE: lockSearchBox() — box shows the query read-only,\nbutton becomes "New search"
    end

    U->>FE: clicks a result card
    FE->>FE: seeks the player to that frame's time (unless "Select frames" mode is on — see the feedback flow)

    U->>FE: drags the "Results" slider (1-50, default 5)
    alt a Feedback round is active for this query
        FE->>FE: resize that round's result set at the new k (see the feedback flow) instead of the plain search
    else
        FE->>FE: reruns the last non-empty search with the new k
    end

    U->>FE: clicks "New search"
    FE->>FE: resetSearchResults() — box clears and re-enables, button reverts to "🔍 Search",\nresults/action row hidden, lastFeedback and explainCache cleared
```

Notes:

- The search box, its button, and the k slider are all disabled until a
  video is loaded, and the slider resets to its default (5) every time a
  new video loads (`resetSearchResults()` in [app.js](app.js)).
- Once a search succeeds, the box locks (`searchLocked = true`) to show
  exactly what was searched; the submit handler branches on that flag, so
  clicking the (now relabeled) button resets instead of searching again.
  This is also what "a completely new search never reuses feedback" means
  in practice: a fresh, unlocked search always hits plain `/api/search` and
  clears any relevance-feedback state.
- `search_frames()` reuses the exact same FAISS index and CLIP model the
  Create FAISS button built — both index and query vectors are L2-normalized,
  so `IndexFlatIP`'s inner product *is* cosine similarity.
- The loaded (model, processor) pair is cached process-wide by
  `models.configs.load_vlm_wrapper()`, keyed by
  `(model_family, model_id, device)`, and shared between `search.py` and
  `write_faiss_index.build_index_for_frames()` — so `from_pretrained()`
  (several seconds) only runs once per process, not on every search. A lock
  around the cache serializes concurrent first-time loads of the same entry
  instead of racing to build it twice; once cached, lookups are effectively
  free and don't block each other.
- A frame's playback time is derived from its filename
  (`frame_<dimension_idx>.jpg`) divided by the video's fps
  (`frame_extractor.get_video_fps()`, read straight from the video file via
  OpenCV) — not from the shot-boundaries json, so search still works even if
  that json is later removed.
- **Threading gotcha**: unlike `write_faiss_index.py` (which only ever calls
  `index.add()`), `search.py` calls `index.search()` — and doing that from a
  `ThreadingHTTPServer` request thread that already ran a torch forward pass
  in the same process segfaults, even with the torch-before-faiss import
  order and `faiss.omp_set_num_threads(1)`. [server.py](server.py) works
  around it by setting `OMP_NUM_THREADS=1` and `KMP_DUPLICATE_LIB_OK=TRUE`
  as environment variables *before* importing anything that pulls in
  torch/faiss — that has to happen at the very top of the file, since OpenMP
  reads them at library-load time.
- `handle_search()` also calls `clear_annotations()` on every successful
  search — see "Flow: annotating a frame" below for why bounding boxes are
  scoped to one round rather than persisted indefinitely.

## Flow: annotating a frame (bounding boxes)

`.annotate-btn` (🖍️) click handler in [app.js](app.js) → `openAnnotateTool()`
→ `GET /api/annotations` to preload existing boxes → drag-to-draw on the
modal's canvas → `annotateSaveBtn` click → `POST /api/annotations` →
`handle_save_annotations()` in [server.py](server.py) → `models/annotation.py`:

```mermaid
sequenceDiagram
    participant U as User
    participant FE as app.js
    participant BE as server.py
    participant M as models/annotation.py
    participant FS as database/<video name>/ (disk)

    Note over FE: Only visible while "Select frames" mode is on,\nand hidden on a card once it's marked negative
    U->>FE: clicks 🖍️ on a result card
    FE->>FE: openAnnotateTool() — shows the frame at a larger scale in a modal
    FE->>BE: GET /api/annotations?video_name=&label=<frame label>
    BE->>M: get_boxes(video_path, video_name, label)
    M->>FS: read <video name>_annotations.json (create empty if missing)
    M-->>BE: [{ id, x, y, width, height }, ...] (fractions of the frame's own size)
    BE-->>FE: { label, boxes }
    FE->>FE: render any existing boxes over the frame

    U->>FE: drags on the frame to draw a box (drops it if too small — an accidental click)
    U->>FE: clicks "Save"
    FE->>BE: POST /api/annotations { video_name, label, boxes }
    BE->>M: save_boxes(video_path, video_name, label, boxes) — replaces the full list for that label
    M->>FS: write <video name>_annotations.json
    BE-->>FE: { label, boxes }
    FE->>FE: burn the boxes into that card's thumbnail (canvas), highlight its border green,\nclose the modal
```

Notes:

- Boxes are stored as **fractions** of the frame's own width/height (`x`,
  `y`, `width`, `height`, all 0-1), not pixels — resolution-independent, so
  they stay correct whether read back for the small result-card thumbnail
  or the larger annotate-modal image.
- A card's green highlight and its baked-in thumbnail both come from the
  same client-side `renderBoxesOntoImage()` (draws the clean frame to an
  offscreen canvas, strokes each box, exports a data URL) — the server
  never renders an annotated image file, it only ever stores/returns box
  coordinates.
- **Boxes are temporary, on purpose**: `handle_search()` and
  `handle_feedback()` both call `clear_annotations()` once they've run —
  see the next two sections — so `<video name>_annotations.json` only ever
  holds boxes drawn against whatever result set is *currently* on screen.
  Reopening the annotate modal on a frame from a stale round finds nothing
  saved for it.
- `POST /api/feedback`'s response carries back whichever boxes it used
  (`boxes: {label: [...]}`) before clearing them, and the front end caches
  that in `lastFeedback.boxesByLabel` — so a later Explain click (or a
  k-slider resize) still has what it needs even though the file itself is
  empty by then.

## Flow: relevance feedback (Select frames + Feedback buttons)

`selectFramesBtn`/`feedbackBtn` click handlers in [app.js](app.js) →
`runFeedback()` → `performFeedbackSearch()` → `POST /api/feedback` →
`handle_feedback()` in [server.py](server.py) →
`search.compute_feedback_query_vector()` + `search.search_with_vector()`:

```mermaid
sequenceDiagram
    participant U as User
    participant FE as app.js
    participant BE as server.py
    participant M as models/search.py + relevance_feedback.py
    participant FS as database/<video name>/ (disk)

    U->>FE: clicks "Select frames"
    FE->>FE: selectFramesMode = true — clicking a result card now toggles its selection\ninstead of seeking the player, and reveals each card's 🖍️ button
    U->>FE: clicks one or more result cards, and/or draws boxes on some via 🖍️
    FE->>FE: "Feedback" enables once selectedFrames.size > 0 OR any card has .has-boxes

    U->>FE: clicks "Feedback"
    FE->>FE: split the currently displayed labels: selected -> negative_labels,\nthe rest of that same result set -> positive_labels
    FE->>BE: POST /api/feedback { video_name, query, k, positive_labels, negative_labels }
    BE->>FS: gather boxes_by_label = {label: boxes} for every label that has one (get_boxes)
    BE->>BE: 400 if negative_labels is empty AND boxes_by_label is empty\n(a lone positive frame with no box is never enough on its own)
    BE->>M: compute_feedback_query_vector(video_path, video_name, query, positive_labels, negative_labels)
    M->>M: embed_query() — CLIP text embedding, L2-normalized
    M->>FS: for each label, get_boxes() decides whole frame vs. crops (see below)
    M->>M: ImageEmbeddingRelevanceFeedback.embed_average() — one average each for\npositive_specific, positive_generalist, and negative
    M->>M: updated = alpha*query + beta_specific*positive_specific\n+ beta_generalist*positive_generalist - gamma*negative, re-normalized
    M-->>BE: updated query vector
    BE->>M: search_with_vector(video_path, video_name, updated_vector, k)
    M->>FS: faiss index.search() — same index, no rebuild
    M-->>BE: [{ label, path, frame_idx, time, score }, ...]
    BE->>FS: clear_annotations() — the boxes above have now been consumed
    BE-->>FE: { query, results: [...], query_vector, boxes: boxes_by_label }
    FE->>FE: renderFrameResults() — replaces the grid, resets selection
    FE->>FE: lastFeedback = { positiveLabels, negativeLabels, queryVector, boxesByLabel }\n(kept for the k slider and Explain) — explainCache = null (stale)
```

### How a label becomes "whole frame" vs. "box crops"

For every `positive_labels`/`negative_labels` entry, `compute_feedback_query_vector`
asks `get_boxes()` whether that frame has saved boxes:

- **No boxes** → the whole frame image is used, same as before boxes existed.
- **Has boxes** → the whole frame is dropped entirely. Each box is cropped
  out of the *original* image and resized to the model's input size
  (`crop_annotation_boxes()`), and each crop counts as its own sample —
  multiple boxes on one frame contribute multiple samples, not one pooled
  one. A box keeps the polarity of the label it was drawn on: a box on a
  positive frame is a positive sample, a box on a negative frame a
  negative one.

On the **positive** side, those two cases are kept as two *separate*
averages — `positive_specific` (box crops) and `positive_generalist` (whole
frames) — because a box is a much more specific signal than "somewhere in
this frame" and is weighted accordingly (see below). The **negative** side
stays a single pooled average of whatever whole frames + box crops it has,
weighted by one `gamma` — it isn't split by specificity.

### Query-update formula: original vs. adopted

`RocchioUpdate` in [models/relevance_feedback.py](models/relevance_feedback.py)
still implements the textbook, one-term-per-side formula (unchanged, and
still what `checkpoints/relevance_feedback_checkpoint.py` uses):

```
updated_query = alpha·query + beta·avg(positive) − gamma·avg(negative)
```

The live app's `compute_feedback_query_vector` computes an extended version
of that same formula directly (not through `RocchioUpdate`, since it now
needs two positive terms instead of one), splitting `beta` into two weights
by how specific the positive signal is:

```
updated_query = alpha·query
              + beta_specific·avg(positive_specific)      (box crops)
              + beta_generalist·avg(positive_generalist)  (whole frames)
              − gamma·avg(negative)
```

Defaults: `alpha=0.8`, `beta_specific=0.4`, `beta_generalist=0.15`,
`gamma=0.3` — `alpha` and `gamma` unchanged from the original formula;
`beta_specific > beta_generalist` so a region the user explicitly boxed
pulls the query harder than a frame merely left unselected. Whichever
positive term has nothing to average (no boxed frames, or no unboxed ones)
is simply omitted rather than treated as zero.

Notes:

- Feedback is stateless per click: each round recomputes the update from
  the *original* (locked) query text plus whichever frames/boxes are
  currently marked — it doesn't compound across successive rounds.
- The search box itself never changes: it keeps showing the original
  locked query throughout, since feedback only changes which frames come
  back, not what's displayed as "the query".
- `/api/feedback` returns 400 if `query` is empty, or if `negative_labels`
  is empty **and** no label has a saved box — the front end already guards
  this (`feedbackBtn` stays disabled until one of those is true), so this
  is mostly a safety net for direct API use.
- Resizing `k` (the Results slider) on an active feedback round does *not*
  replay this whole computation — [app.js](app.js) resends the
  `query_vector` this round's response carried, and `handle_feedback()`
  routes straight to `search_with_vector()`, skipping labels/boxes
  entirely. This matters because the boxes behind that round may already
  be gone (`clear_annotations()` above) by the time the slider moves.

## Flow: explaining a feedback round (Explain button)

`explainBtn` click handler in [app.js](app.js) → `openExplainModal()` →
`POST /api/explain` → `handle_explain()` in [server.py](server.py) →
`search.explain_feedback()`:

```mermaid
sequenceDiagram
    participant U as User
    participant FE as app.js
    participant BE as server.py
    participant M as models/search.py + relevance_feedback.py

    U->>FE: clicks "Explain"
    alt captions already cached for this feedback round
        FE->>FE: renderExplainGallery(explainCache) — reopens instantly, no request
    else first Explain click since the last Feedback round
        FE->>FE: show modal with a "Generating captions..." placeholder
        FE->>BE: POST /api/explain { video_name, query, positive_labels, negative_labels,\nboxes: lastFeedback.boxesByLabel }
        BE->>M: explain_feedback(video_path, query, positive_labels, negative_labels, boxes_by_label)
        M->>M: positive_labels filtered down to only those WITH boxes\n(a positive frame with none isn't specific enough to caption)
        M->>M: CaptionVLMRelevanceFeedback, once per side — a label with boxes captions\nONLY its box crop(s); a label with none (negative side only) captions the whole frame.\nSmall LLaVA variant (llava-hf/llava-interleave-qwen-0.5b-hf), not the app's default 7B model
        M->>M: truncate each caption to 25 words (the prompt asks for it,\nbut this small model doesn't reliably honor it on its own)
        M-->>BE: { positive: [{label, caption, boxes}, ...], negative: [...] }
        BE-->>FE: { query, positive: [{ label, url, caption, boxes }, ...], negative: [...] }
        FE->>FE: explainCache = { positive, negative } — reused by any Explain click\nuntil the next Feedback round
        FE->>FE: renderExplainGallery() — a "Kept (bounding boxes)" section and a "Ruled out" section;\nany entry with boxes gets them burned into its image (renderBoxesOntoImage) before display
    end
```

Notes:

- **Positive vs. negative aren't explained symmetrically.** Negative always
  explains every frame in `negative_labels` (falling back to the whole
  frame when a label has no box), because a negative selection is itself a
  deliberate, specific-enough signal on its own. Positive only explains
  labels that have a saved box — a frame merely left unselected isn't a
  specific enough signal to caption meaningfully, so it's dropped from the
  gallery rather than captioned as a whole frame.
- `boxes_by_label` here comes from the request body (`lastFeedback.boxesByLabel`
  on the front end), not a fresh disk read — by the time Explain runs, the
  Feedback round that produced these labels has typically already cleared
  `<video name>_annotations.json` (see "Flow: relevance feedback"), so
  Explain reuses the boxes that round's own response already carried
  instead of finding nothing on disk.
- Purely explanatory: these captions are never fed back into the query —
  the actual update (previous section) is computed from raw CLIP image
  embeddings, not text.
- `explainCache` is invalidated at exactly the points `lastFeedback`
  changes: a new Feedback round, a fresh search, or "New search" — so it
  always reflects exactly one feedback round, and reopening Explain without
  a new Feedback round costs nothing.
- The lightweight captioning model is a deliberate choice, not the
  default: loading and running `models/configs.py`'s default 7B LLaVA for
  this took multiple minutes end-to-end on this project's dev hardware
  (CPU/MPS, no CUDA) — the 0.5B interleave variant returns in roughly
  10-15 seconds including a cold model load, which is what makes an
  interactive "click Explain, see captions" flow viable at all.
- `get_device()` in [models/search.py](models/search.py) checks CUDA then
  MPS then falls back to CPU — the MPS check matters on Apple Silicon,
  where omitting it silently forces every VLM call (search, feedback, and
  especially captioning) onto the CPU path instead.

## In-page state (app.js)

- `pins`: `{ id, time, label, thumb }[]` — markers placed on the timeline,
  captured as JPEG thumbnails via a hidden `<video>`/`<canvas>` pair so
  capturing a thumbnail never interrupts the main player.
- `committedTime`: the actual playhead position, kept separate from the
  live hover-preview (`isHovering`) that temporarily scrubs the paused
  player while the mouse moves over the timeline.
- `lastSearchQuery` / `lastSearchK`: the query and k actually sent to the
  backend for the current result set — what the k slider replays on
  change, and what locks into the search box until "New search".
- `searchLocked`: whether the search box is currently showing a submitted
  query read-only (button reads "New search") versus editable (button
  reads "🔍 Search") — toggled by `lockSearchBox()` / `resetSearchResults()`.
- `selectFramesMode` / `selectedFrames`: whether clicking a result card
  toggles its selection (vs. seeking the player), and the set of currently
  selected cards — cleared by `resetSelection()` on every new result set.
  Selecting/unselecting also toggles each card's `.selected` (red) CSS
  class, independent of its `.has-boxes` (green) class below.
- `annotateState`: `{ card, label, url, boxes, nextId }` for whichever
  frame is currently open in the annotate modal, or `null` while it's
  closed — `url`/`boxes` seed the modal from `GET /api/annotations`, and
  `nextId` is a local counter for newly-drawn boxes before they're saved.
- `lastFeedback`: `{ positiveLabels, negativeLabels, queryVector, boxesByLabel }`
  from the last applied Feedback round, or `null` if none is active for the
  current query. Also what gates the Explain button; `queryVector` is what
  the k slider resends to resize the round without recomputing it, and
  `boxesByLabel` is what Explain sends so it doesn't need the (likely
  already-cleared) annotations file.
- `explainCache`: `{ positive, negative }` — the last `/api/explain`
  response, reused so reopening Explain without a new Feedback round
  doesn't re-run the captioning model. Invalidated everywhere `lastFeedback`
  is reassigned.

## Keyboard shortcuts

| Key | Action |
|---|---|
| `Space` | Play / pause |
| `A` | Add a pin at the current time |

Both are ignored while focus is on a text input (e.g. the search box).

## Known POC boundaries

- Search results aren't tied back to pins/markers — clicking a result seeks
  the player to that frame's time, but no marker is dropped on the timeline
  for it.
- The shot-boundaries json (`*_shot_boundaries_datamodel.json`) is expected
  to already exist next to the video, produced by a separate upstream
  pipeline — `server.py`/`frame_extractor.py` only read it, they don't
  generate it.
- Relevance feedback doesn't compound or persist: each Feedback click
  recomputes the update from the original query text plus whatever's
  currently marked, and nothing survives a fresh search or page reload.
- Bounding boxes are intentionally single-round, not a permanent per-video
  annotation store: `clear_annotations()` drops them once the search or
  feedback round they were drawn for has consumed them, so there's no way
  to keep a library of annotated frames across rounds or sessions.
- Explain's positive side only covers frames that have a bounding box —
  there's no whole-frame explanation for a positive frame with none, and no
  standalone way to caption an image outside the Feedback/Explain flow.
- No authentication, no HTTPS — intended for local use only.
