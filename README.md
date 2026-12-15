# VideoSearch

A video search tool built around **VisualReF**, designed to speed up video
editing: instead of scrubbing through raw footage by hand, you search for a
moment and jump straight to the matching frames, each tied to a marker on
the timeline. A relevance-feedback loop lets you refine a search by pointing
out which of its results missed the mark — down to a specific region of a
frame, by clicking FastSAM segments or drawing bounding boxes — and an Explain view shows what the
model saw in those results.

This repository currently holds the interface — player, timeline, markers,
the search panel, and the relevance-feedback loop — with clearly marked
hooks for wiring in the real VisualReF-based search backend.

## Interface

![VideoSearch overview](docs/gui-overview.svg)

*(diagram of the interface layout — not a live screenshot. Top: the main window with a search run and "Select frames" on — one card annotated with segments (green), one marked negative (red, black and white), one whose shot is highlighted on the timeline (teal). Bottom: the **Processing video…** overlay shown while a new video is loaded, and the annotate modal in Segments mode.)*

| # | Element | What it does |
|---|---|---|
| 1 | **Load video** | Picks a local video file. It's uploaded to the Python backend, which stores a reference copy under `database/<video name>/` (or reuses it if that video was opened before) — see [ARCHITECTURE.md](ARCHITECTURE.md). |
| 2 | **Player** | Shows the loaded video. Fills the top half of the window (`object-fit: contain`, so the aspect ratio is preserved). |
| 3 | **Play / Pause** | Toggles playback. Also bound to the `Space` key. |
| 4 | **Stop** | Pauses and resets playback to `00:00`. |
| 5 | **Time display** | Current position / total duration. |
| 6 | **Mark** | Drops a pin at the current playback time. Also bound to the `A` key. |
| 7 | **Fullscreen** | Expands the player to fill the screen. |
| 8 | **Timeline / track** | Hovering scrubs a live preview directly in the player (frame at that point, without affecting playback); clicking seeks to that position. |
| 9 | **Pins (markers)** | One per marked moment. Click to jump to it, double-click to rename, right-click to remove. Persisted to `database/<video name>/<video name>_pins.json` as you go, so they're still there next time you load that video. |
| 10 | **Search box** | Query field + search button, disabled until a video is loaded. Submitting an empty query does nothing; a non-empty one runs a real CLIP-based similarity search over the video's FAISS dataset (built when the video is loaded) and returns its k closest frames — see the Results slider. Once a search runs, the box shows that query read-only and the button becomes **New search**; clicking it clears the box back to editable and drops the current results, starting fresh. |
| 11 | **Search results** | The matching frames, laid out as a horizontally scrolling strip below the player, each showing its timestamp and similarity score. Clicking a result seeks the player to that frame's time. Having results also reveals the action row (14) below. |
| 12 | **Load video → processing** | "Load video" is the only step needed. A video already in `database/` isn't uploaded again — its stored data is just loaded. A new one is uploaded and processed (shot keyframes extracted from its `*_shot_boundaries_datamodel.json`, found next to the video or in `RTL Data/`, then encoded with CLIP into a FAISS index) while a **Processing video…** overlay with progress blocks the interface; the platform unlocks once it's ready (~1–2 min for a ~1 GB episode). See [ARCHITECTURE.md](ARCHITECTURE.md#flow-opening-a-video-upload--processing). |
| 13 | **Results slider** | Sets k, how many frames a search returns — 1 to 50, default 5. Disabled until a video is loaded, and reset to 5 every time a new one is. If a search was already made, releasing the slider on a different value reruns it with the new k — resizing the last Feedback round's result set at that k instead of the plain search, if one is active. |
| 14 | **Select frames / Feedback / Explain** | The relevance-feedback loop. **Select frames** toggles a mode where clicking result cards marks them *negative* — shown with a red border and the frame in black and white — (the rest of that result set stands in as *positive*), and reveals each card's annotate button (15). **Feedback** enables once at least one frame is marked negative **or** has a saved annotation (segments or bounding boxes), folds an updated positive/negative signal into the query (see below), and replaces the results with a fresh search on it. **Explain** (enabled once a Feedback round has run) opens a modal captioning that round's frames — every negative frame, and only the positive frames that were annotated — so you can see what the model read in the regions that moved the query. Above them it lists the WordNet terms (synonyms/kinds of the query's own words, confirmed against the annotated regions) that this round folded into the query, with their weights. Captioned once per Feedback round and cached, not regenerated on every open. See [ARCHITECTURE.md](ARCHITECTURE.md) for the full request flow. |
| 15 | **Annotate (🖍️)** | Shown on each result card while in "Select frames" mode (hidden once that card is marked negative). Opens a modal with the frame at a larger scale and two methods (one at a time, chosen by the toggle at the top): **Segments** (default) — the frame is segmented by FastSAM into objects (on demand, only for frames you open), each outlined; hover highlights one, a click turns it green, a second click deselects it — or **Bounding box** — drag out one or more boxes. Save stores only the active method. Saved annotations highlight that card's border green, are burned into its thumbnail, and become a *more specific* feedback signal than the whole frame the next time Feedback runs; with segments, every unselected pixel is erased so only the selected segments are used — see [ARCHITECTURE.md](ARCHITECTURE.md#flow-annotating-a-frame-segments-or-bounding-boxes). Segmenting a frame takes ~0.3 s (~2 s the very first time, while the model loads; the FastSAM-x weights are downloaded to `checkpoints/` if missing); after that it's cached. Annotations are temporary: they're cleared once the round that used them (a new search, or a Feedback click) has consumed them. |

## Getting started

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 server.py
```

Then open `http://localhost:8000`. The backend needs the packages in
[requirements.txt](requirements.txt) (torch, transformers, faiss-cpu,
opencv-python-headless, ultralytics, ...) — loading a video and the search
box both use them (extracting frames, encoding them with CLIP, and, for
search, embedding the query and running a similarity search over the
resulting index). The first time either runs, it downloads the CLIP model
from Hugging Face unless already cached locally. Clicking **Explain** additionally downloads a
small captioning model (`llava-hf/llava-interleave-qwen-0.5b-hf`) the first
time it's used.

## Architecture

File-by-file breakdown, request/response flow for opening a video, building
a video's FAISS dataset, searching it, annotating a frame with bounding
boxes, running relevance feedback, and explaining a feedback round, in-page
state, and what's still left as a POC
placeholder: see [ARCHITECTURE.md](ARCHITECTURE.md).
