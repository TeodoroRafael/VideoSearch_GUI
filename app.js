// ============================================================================
// VideoSearch GUI — front-end / layout layer.
//
// This file handles: the player, the timeline with hover-preview, pins
// (markers), Create FAISS, and the search box.
//
// performSearch(query) calls GET /api/search?q=...&video_name=...&k=... (
// server.py -> models/search.py), which embeds the query with CLIP and
// searches the loaded video's FAISS dataset for the closest shot-boundary
// frames — see ARCHITECTURE.md. Submitting an empty query is a no-op.
// ============================================================================

(() => {
  const video        = document.getElementById('videoPlayer');
  const videoInput    = document.getElementById('videoFileInput');
  const videoWrapper    = document.getElementById('videoWrapper');
  const emptyState     = document.getElementById('emptyState');
  const createFaissBtn  = document.getElementById('createFaissBtn');

  const playBtn        = document.getElementById('playBtn');
  const stopBtn         = document.getElementById('stopBtn');
  const addPinBtn        = document.getElementById('addPinBtn');
  const fullscreenBtn      = document.getElementById('fullscreenBtn');
  const currentTimeEl     = document.getElementById('currentTime');
  const durationEl         = document.getElementById('duration');

  const timelineTrack       = document.getElementById('timelineTrack');
  const timelineProgress     = document.getElementById('timelineProgress');
  const timelineHover         = document.getElementById('timelineHover');
  const hoverTimeTooltip       = document.getElementById('hoverTimeTooltip');
  const pinsLayer                = document.getElementById('pinsLayer');

  const searchForm       = document.getElementById('searchForm');
  const searchInput        = document.getElementById('searchInput');
  const searchBtn           = document.getElementById('searchBtn');
  const searchResults        = document.getElementById('searchResults');
  const kSlider           = document.getElementById('kSlider');
  const kValueEl            = document.getElementById('kValue');

  const resultActions        = document.getElementById('resultActions');
  const selectFramesBtn        = document.getElementById('selectFramesBtn');
  const feedbackBtn         = document.getElementById('feedbackBtn');
  const explainBtn          = document.getElementById('explainBtn');
  const explainModal         = document.getElementById('explainModal');
  const explainModalClose      = document.getElementById('explainModalClose');
  const explainModalBody        = document.getElementById('explainModalBody');

  const annotateModal        = document.getElementById('annotateModal');
  const annotateModalTitle     = document.getElementById('annotateModalTitle');
  const annotateModalClose      = document.getElementById('annotateModalClose');
  const annotateCanvasWrap       = document.getElementById('annotateCanvasWrap');
  const annotateImage             = document.getElementById('annotateImage');
  const annotateClearBtn           = document.getElementById('annotateClearBtn');
  const annotateSaveBtn             = document.getElementById('annotateSaveBtn');

  const DEFAULT_K = 5;

  let selectFramesMode = false;
  let selectedFrames = new Set(); // result-card elements currently selected

  const captureVideo       = document.getElementById('captureVideo');
  const captureCanvas        = document.getElementById('captureCanvas');

  let pins = [];          // { id, time, label, thumb }
  let pinIdCounter = 1;
  let committedTime = 0;  // actual playhead position (outside of hover-preview)
  let isHovering = false;
  let currentVideoName = null; // database/<currentVideoName>/ for the loaded video
  let lastSearchQuery = null;  // last non-empty query actually sent to the backend
  let lastSearchK = null;      // k used for that last search
  let lastFeedback = null;     // { positiveLabels, negativeLabels, queryVector, boxesByLabel }
                                // from the last applied feedback round, or null if none is
                                // active for this query
  let explainCache = null;     // { positive, negative } captioned once per feedback round by
                                // /api/explain — reused on repeat Explain clicks so LLaVA
                                // doesn't re-run until the next Feedback round
  let searchLocked = false;    // true once a search has been submitted — the search box then
                                // shows that query read-only until "New search" resets it
  let annotateState = null;    // { card, label, url, boxes, nextId } for the frame currently open
                                // in the annotate modal, or null while it's closed

  const clamp = (v, min, max) => Math.min(max, Math.max(min, v));

  function formatTime(seconds) {
    if (!isFinite(seconds)) return '00:00';
    const m = Math.floor(seconds / 60);
    const s = Math.floor(seconds % 60);
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  }

  function setControlsEnabled(enabled) {
    playBtn.disabled = !enabled;
    stopBtn.disabled = !enabled;
    addPinBtn.disabled = !enabled;
    fullscreenBtn.disabled = !enabled;
    createFaissBtn.disabled = !enabled;
    searchInput.disabled = !enabled;
    searchBtn.disabled = !enabled;
    kSlider.disabled = !enabled;
  }

  // ---------------------------------------------------------------------
  // Load local video
  // ---------------------------------------------------------------------

  videoInput.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const originalText = emptyState.innerHTML;
    emptyState.textContent = 'Copying video to database...';
    emptyState.hidden = false;

    let reference;
    try {
      reference = await uploadVideo(file);
    } catch (err) {
      emptyState.innerHTML = originalText;
      alert('Could not reach the Python backend (is server.py running on http://localhost:8000 ?)');
      return;
    }

    // BACKEND: reference.path points at database/<video name>/<file>,
    // created (or reused, if it already existed) by POST /api/videos in
    // server.py — this is the on-disk copy future processing should use.
    video.src = reference.path;
    captureVideo.src = reference.path;
    currentVideoName = reference.name;

    emptyState.hidden = true;
    setControlsEnabled(true);

    resetSearchResults();
    await loadPinsMemory();

    committedTime = 0;
    playBtn.textContent = '▶';
  });

  async function uploadVideo(file) {
    const res = await fetch('/api/videos', {
      method: 'POST',
      headers: { 'X-Filename': encodeURIComponent(file.name) },
      body: file,
    });
    if (!res.ok) throw new Error(`Upload failed: ${res.status}`);
    return res.json(); // { name, path, reused }
  }

  video.addEventListener('error', () => {
    setControlsEnabled(false);
    emptyState.hidden = false;
    emptyState.textContent = `Could not load "${video.src}" as a video. The reference file in database/ may be wrong or unsupported — open the video again.`;
  });

  video.addEventListener('loadedmetadata', () => {
    durationEl.textContent = formatTime(video.duration);
    updateProgressUI();
    // Pins may have finished loading (from the memory file) before duration
    // was known, in which case renderPins() was a no-op until now.
    renderPins();
  });

  video.addEventListener('timeupdate', () => {
    if (!isHovering) {
      committedTime = video.currentTime;
    }
    updateProgressUI();
  });

  video.addEventListener('play', () => { playBtn.textContent = '⏸'; });
  video.addEventListener('pause', () => { playBtn.textContent = '▶'; });

  function updateProgressUI() {
    currentTimeEl.textContent = formatTime(video.currentTime);
    if (video.duration) {
      const ratio = video.currentTime / video.duration;
      timelineProgress.style.width = `${ratio * 100}%`;
    }
  }

  // ---------------------------------------------------------------------
  // Play / Stop
  // ---------------------------------------------------------------------

  playBtn.addEventListener('click', () => {
    if (video.paused) video.play();
    else video.pause();
  });

  stopBtn.addEventListener('click', () => {
    video.pause();
    video.currentTime = 0;
    committedTime = 0;
    updateProgressUI();
  });

  // ---------------------------------------------------------------------
  // Create FAISS — enabled once a video is loaded
  // ---------------------------------------------------------------------

  createFaissBtn.addEventListener('click', () => {
    createFaissIndex();
  });

  async function createFaissIndex() {
    if (!currentVideoName) return;

    // Block further clicks and video changes until the backend responds —
    // extraction runs synchronously server-side and can take a while.
    createFaissBtn.disabled = true;
    videoInput.disabled = true;
    const processing = showProcessingToast('Building FAISS index');

    try {
      const res = await fetch('/api/extract-frames', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video_name: currentVideoName }),
      });
      const data = await res.json();

      if (!res.ok) {
        processing.finish(data.error || 'Error: no shot_boudaries_file found.', 3000);
        return;
      }

      if (data.skipped) {
        processing.finish(data.message || 'Dataset already available for this video.', 3000);
        return;
      }

      processing.finish('FAISS index created.');
    } catch (err) {
      processing.finish('Could not reach the Python backend.', 3000);
    } finally {
      createFaissBtn.disabled = false;
      videoInput.disabled = false;
    }
  }

  function showToast(message, duration = 2000) {
    const toast = document.createElement('div');
    toast.className = 'toast';
    toast.textContent = message;
    videoWrapper.appendChild(toast);
    if (duration != null) setTimeout(() => toast.remove(), duration);
    return toast;
  }

  // A toast with a spinner and animated "..." that stays until finish() is
  // called — used while an async backend call is in flight.
  function showProcessingToast(message) {
    const toast = showToast(message, null);
    toast.classList.add('processing');

    let dots = 0;
    const interval = setInterval(() => {
      dots = (dots + 1) % 4;
      toast.textContent = message + '.'.repeat(dots);
    }, 400);

    return {
      finish(finalMessage, duration = 2000) {
        clearInterval(interval);
        toast.classList.remove('processing');
        toast.textContent = finalMessage;
        setTimeout(() => toast.remove(), duration);
      },
    };
  }

  // ---------------------------------------------------------------------
  // Keyboard shortcuts — Space: play/pause, A: add pin at current time
  // ---------------------------------------------------------------------

  document.addEventListener('keydown', (e) => {
    const tag = (e.target.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea' || e.target.isContentEditable) return;

    if (e.code === 'Space') {
      e.preventDefault();
      playBtn.click(); // no-op while disabled (no video loaded)
    } else if (e.key === 'a' || e.key === 'A') {
      e.preventDefault();
      addPinBtn.click(); // no-op while disabled (no video loaded)
    }
  });

  // ---------------------------------------------------------------------
  // Fullscreen
  // ---------------------------------------------------------------------

  fullscreenBtn.addEventListener('click', () => {
    if (!document.fullscreenElement) {
      videoWrapper.requestFullscreen?.();
    } else {
      document.exitFullscreen?.();
    }
  });

  document.addEventListener('fullscreenchange', () => {
    const isFullscreen = document.fullscreenElement === videoWrapper;
    fullscreenBtn.textContent = isFullscreen ? '⤡' : '⛶';
    fullscreenBtn.title = isFullscreen ? 'Exit fullscreen' : 'Fullscreen';
  });

  // ---------------------------------------------------------------------
  // Timeline: hover-preview (shows the frame directly in the player) + seek
  // ---------------------------------------------------------------------

  timelineTrack.addEventListener('mousemove', (e) => {
    if (!video.duration) return;

    isHovering = true;
    const rect = timelineTrack.getBoundingClientRect();
    const ratio = clamp((e.clientX - rect.left) / rect.width, 0, 1);
    const hoverTime = ratio * video.duration;

    timelineHover.hidden = false;
    timelineHover.style.left = `${ratio * 100}%`;

    hoverTimeTooltip.hidden = false;
    hoverTimeTooltip.style.left = `${e.clientX - rect.left}px`;
    hoverTimeTooltip.textContent = formatTime(hoverTime);

    // Preview the frame directly in the player, without affecting playback.
    if (video.paused) {
      video.currentTime = hoverTime;
    }
  });

  timelineTrack.addEventListener('mouseleave', () => {
    isHovering = false;
    timelineHover.hidden = true;
    hoverTimeTooltip.hidden = true;

    if (video.paused) {
      video.currentTime = committedTime;
    }
  });

  timelineTrack.addEventListener('click', (e) => {
    if (!video.duration) return;
    const rect = timelineTrack.getBoundingClientRect();
    const ratio = clamp((e.clientX - rect.left) / rect.width, 0, 1);
    const t = ratio * video.duration;

    committedTime = t;
    video.currentTime = t;
  });

  // ---------------------------------------------------------------------
  // Pins (markers)
  // ---------------------------------------------------------------------

  addPinBtn.addEventListener('click', async () => {
    if (!video.duration) return;

    const time = committedTime;
    const thumb = await captureThumbnail(time);

    const pin = {
      id: pinIdCounter++,
      time,
      label: `Marker ${pins.length + 1}`,
      thumb,
    };

    pins.push(pin);
    pins.sort((a, b) => a.time - b.time);
    renderPins();

    savePinToMemory(pin);
  });

  function renderPins() {
    pinsLayer.innerHTML = '';
    if (!video.duration) return;

    for (const pin of pins) {
      const el = document.createElement('div');
      el.className = 'pin';
      el.style.left = `${(pin.time / video.duration) * 100}%`;
      el.title = `${pin.label} — ${formatTime(pin.time)} (double-click to rename, right-click to remove)`;
      el.dataset.pinId = pin.id;

      el.addEventListener('click', (e) => {
        e.stopPropagation();
        committedTime = pin.time;
        video.currentTime = pin.time;
      });

      el.addEventListener('dblclick', (e) => {
        e.stopPropagation();
        const newLabel = prompt('Marker name:', pin.label);
        if (newLabel && newLabel.trim()) {
          pin.label = newLabel.trim();
          renderPins();
          savePinToMemory(pin);
        }
      });

      el.addEventListener('contextmenu', (e) => {
        e.preventDefault();
        e.stopPropagation();
        pins = pins.filter((p) => p.id !== pin.id);
        renderPins();
        deletePinFromMemory(pin.id);
      });

      pinsLayer.appendChild(el);
    }
  }

  // ---------------------------------------------------------------------
  // Pins memory — database/<video name>/<video name>_pins.json (server.py
  // -> models/pins.py). Loaded when a video opens, kept in sync on every
  // create / rename / delete so markers survive across sessions.
  // ---------------------------------------------------------------------

  async function loadPinsMemory() {
    pins = [];
    pinIdCounter = 1;

    try {
      const res = await fetch(`/api/pins?video_name=${encodeURIComponent(currentVideoName)}`);
      const data = await res.json();
      const stored = data.pins || [];

      // captureVideo.src was just set (in the caller) — wait for it to be
      // seekable before capturing thumbnails, or restored pins would come
      // back blank.
      await waitForCaptureVideoReady();

      pins = await Promise.all(stored.map(async (p) => ({
        id: p.id,
        time: p.time_seconds,
        label: p.label,
        thumb: await captureThumbnail(p.time_seconds),
      })));
      pins.sort((a, b) => a.time - b.time);
      pinIdCounter = pins.reduce((max, p) => Math.max(max, p.id), 0) + 1;
    } catch (err) {
      // server.py isn't running / not reachable — start with no pins restored
    }

    renderPins();
  }

  async function savePinToMemory(pin) {
    if (!currentVideoName) return;
    try {
      await fetch('/api/pins', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          video_name: currentVideoName,
          id: pin.id,
          time: pin.time,
          label: pin.label,
        }),
      });
    } catch (err) {
      // server.py isn't running / not reachable — pin stays local-only for this session
    }
  }

  async function deletePinFromMemory(pinId) {
    if (!currentVideoName) return;
    try {
      await fetch(`/api/pins?video_name=${encodeURIComponent(currentVideoName)}&id=${pinId}`, {
        method: 'DELETE',
      });
    } catch (err) {
      // server.py isn't running / not reachable — deletion stays local-only for this session
    }
  }

  function highlightPin(pinId) {
    const el = pinsLayer.querySelector(`[data-pin-id="${pinId}"]`);
    if (!el) return;
    el.classList.remove('highlight');
    // force reflow so the animation restarts even if already highlighted
    void el.offsetWidth;
    el.classList.add('highlight');
  }

  // Captures a video frame at a given time using a hidden <video>/<canvas>
  // pair, so the main player's playback is never interrupted.
  function captureThumbnail(time) {
    return new Promise((resolve) => {
      const cv = captureVideo;

      const finish = () => {
        cv.removeEventListener('seeked', finish);
        clearTimeout(fallback);
        captureCanvas.width = 160;
        captureCanvas.height = 90;
        const ctx = captureCanvas.getContext('2d');
        try {
          ctx.drawImage(cv, 0, 0, 160, 90);
          resolve(captureCanvas.toDataURL('image/jpeg', 0.7));
        } catch (err) {
          resolve(null);
        }
      };

      // fallback in case 'seeked' never fires (e.g. time equals current time)
      const fallback = setTimeout(finish, 300);

      cv.addEventListener('seeked', finish);
      cv.currentTime = time;
    });
  }

  // Resolves once captureVideo has loaded enough to be seekable.
  function waitForCaptureVideoReady() {
    return new Promise((resolve) => {
      if (captureVideo.readyState >= 1) { // HAVE_METADATA
        resolve();
        return;
      }
      captureVideo.addEventListener('loadedmetadata', () => resolve(), { once: true });
    });
  }

  // ---------------------------------------------------------------------
  // Search (layout) — results grid linked to the pins
  // ---------------------------------------------------------------------

  searchForm.addEventListener('submit', (e) => {
    e.preventDefault();

    // Locked (a search is already showing) -> the submit button is now
    // "New search": clear it back to an editable, empty box instead of
    // searching again.
    if (searchLocked) {
      resetSearchResults();
      searchInput.focus();
      return;
    }

    const query = searchInput.value.trim();
    if (!query) return; // nothing written -> don't search
    performSearch(query);
  });

  // k (number of results to retrieve) — update the live label while
  // dragging, but only rerun the last search once the user lets go
  // ('change', not 'input') and only if k actually moved since that search.
  // If a feedback round is active for the current query, resize *that*
  // (same updated query vector, new k) instead of the plain text search, so
  // resizing the result set doesn't throw away the feedback. This resends
  // lastFeedback.queryVector rather than the original positive/negative
  // labels — the boxes (if any) behind that round are cleared server-side
  // right after the round runs (see server.py's handle_feedback), so
  // re-deriving the vector from labels here would fail once they're gone.
  kSlider.addEventListener('input', () => {
    kValueEl.textContent = kSlider.value;
  });

  kSlider.addEventListener('change', () => {
    if (!lastSearchQuery || Number(kSlider.value) === lastSearchK) return;

    if (lastFeedback) {
      resizeFeedbackSearch(lastFeedback.queryVector, Number(kSlider.value));
    } else {
      performSearch(lastSearchQuery);
    }
  });

  async function performSearch(query) {
    if (!currentVideoName) {
      renderSearchMessage('Load a video first.');
      return;
    }

    renderSearchMessage('Searching...');

    let data;
    try {
      const res = await fetch(
        `/api/search?q=${encodeURIComponent(query)}&video_name=${encodeURIComponent(currentVideoName)}&k=${encodeURIComponent(kSlider.value)}`
      );
      data = await res.json();
    } catch (err) {
      renderSearchMessage('Could not reach the Python backend.');
      return;
    }

    if (data.message) {
      renderSearchMessage(data.message);
      return;
    }

    lastSearchQuery = query;
    lastSearchK = Number(kSlider.value);
    lastFeedback = null; // a fresh text search drops any prior feedback context
    explainCache = null;
    updateExplainAvailability();
    lockSearchBox(query);
    renderFrameResults(data.results || [], query);
  }

  // Shows the submitted query read-only and turns the submit button into
  // "New search" — a real search happened, so editing the box in place no
  // longer does anything until it's reset.
  function lockSearchBox(query) {
    searchLocked = true;
    searchInput.value = query;
    searchInput.disabled = true;
    searchBtn.textContent = 'New search';
  }

  function renderSearchMessage(message) {
    searchResults.innerHTML = '';
    const p = document.createElement('p');
    p.className = 'results-placeholder';
    p.textContent = message;
    searchResults.appendChild(p);
    setResultActionsVisible(false);
  }

  // results: [{ label, time, score, url }], as returned by
  // GET /api/search?q=...&video_name=... (models/search.py's FAISS
  // cosine-similarity search over the video's shot-boundary frames).
  function renderFrameResults(results, query) {
    searchResults.innerHTML = '';

    if (!results.length) {
      renderSearchMessage(`No results for "${query}".`);
      return;
    }

    for (const result of results) {
      const card = buildResultCard({
        thumb: result.url,
        label: result.time != null ? formatTime(result.time) : result.label,
        caption: `similarity ${result.score.toFixed(3)}`,
      });
      card.dataset.frameLabel = result.label;
      card.addEventListener('click', () => {
        if (selectFramesMode) {
          toggleFrameSelection(card);
          return;
        }
        if (result.time == null) return;
        committedTime = result.time;
        video.currentTime = result.time;
      });
      searchResults.appendChild(card);
    }

    setResultActionsVisible(true);
    markAnnotatedCards();
  }

  // Marks every current result card that already has saved bounding boxes
  // (from a prior annotate round, possibly a past session) with
  // 'has-boxes', so Feedback can enable itself purely off that -- without
  // this, a video re-opened after boxes were saved earlier would show
  // Feedback disabled until the user reselected frames.
  async function markAnnotatedCards() {
    if (!currentVideoName) return;

    let data;
    try {
      const res = await fetch(`/api/annotations?video_name=${encodeURIComponent(currentVideoName)}`);
      data = await res.json();
    } catch (err) {
      return; // server.py isn't running / not reachable -- leave it selection-gated only
    }

    const annotations = data.annotations || {};
    for (const card of searchResults.querySelectorAll('.result-card')) {
      const boxes = annotations[card.dataset.frameLabel] || [];
      card.classList.toggle('has-boxes', boxes.length > 0);
      if (boxes.length > 0) {
        const img = card.querySelector('img');
        if (img) await updateCardThumbnail(card, img.dataset.originalSrc || img.src, boxes);
      }
    }
    updateFeedbackAvailability();
  }

  function buildResultCard({ thumb, label, caption }) {
    const card = document.createElement('div');
    card.className = 'result-card';

    const thumbWrap = document.createElement('div');
    thumbWrap.className = 'result-thumb';

    const img = document.createElement('img');
    img.src = thumb;
    img.alt = label;
    img.dataset.originalSrc = thumb; // the clean frame — annotate() draws on top of this, never a
                                      // previously-annotated thumbnail

    const annotateBtn = document.createElement('button');
    annotateBtn.type = 'button';
    annotateBtn.className = 'annotate-btn';
    annotateBtn.textContent = '🖍️';
    annotateBtn.title = 'Annotate frame (bounding box feedback)';
    annotateBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      openAnnotateTool(card);
    });

    thumbWrap.appendChild(img);
    thumbWrap.appendChild(annotateBtn);

    const meta = document.createElement('div');
    meta.className = 'result-meta';

    const labelEl = document.createElement('div');
    labelEl.className = 'result-label';
    labelEl.textContent = label;

    const captionEl = document.createElement('div');
    captionEl.className = 'result-time';
    captionEl.textContent = caption;

    meta.appendChild(labelEl);
    meta.appendChild(captionEl);
    card.appendChild(thumbWrap);
    card.appendChild(meta);

    return card;
  }

  // ---------------------------------------------------------------------
  // Annotate modal — draws bounding boxes on one retrieved frame, shown at
  // a larger scale. Boxes are stored as fractions of the frame's own
  // width/height (0-1) so they stay valid regardless of display size.
  // GET/POST /api/annotations (server.py -> models/annotation.py) persist
  // them to database/<video name>/<video name>_annotations.json, keyed by
  // frame label.
  // ---------------------------------------------------------------------

  function openAnnotateTool(card) {
    if (!currentVideoName) return;
    const label = card.dataset.frameLabel;
    const img = card.querySelector('img');
    if (!label || !img) return;

    // Always annotate on top of the clean frame — if a previous round of
    // boxes is already baked into the thumbnail, img.src would be that
    // rendered version, not the original.
    const cleanUrl = img.dataset.originalSrc || img.src;

    annotateState = { card, label, url: cleanUrl, boxes: [], nextId: 1 };
    annotateModalTitle.textContent = card.querySelector('.result-label')?.textContent || 'Annotate frame';
    annotateImage.src = cleanUrl;
    renderAnnotateBoxes();
    annotateModal.hidden = false;

    loadAnnotations(label);
  }

  async function loadAnnotations(label) {
    try {
      const res = await fetch(
        `/api/annotations?video_name=${encodeURIComponent(currentVideoName)}&label=${encodeURIComponent(label)}`
      );
      const data = await res.json();
      // The modal may have been closed / reopened on a different frame
      // before this resolved — don't clobber whatever is showing now.
      if (!annotateState || annotateState.label !== label) return;

      const boxes = data.boxes || [];
      annotateState.boxes = boxes;
      annotateState.nextId = boxes.reduce((max, b) => Math.max(max, b.id), 0) + 1;
      renderAnnotateBoxes();
    } catch (err) {
      // server.py isn't running / not reachable — start with no boxes restored
    }
  }

  function renderAnnotateBoxes() {
    annotateCanvasWrap.querySelectorAll('.annotate-box').forEach((el) => el.remove());
    if (!annotateState) return;

    for (const box of annotateState.boxes) {
      annotateCanvasWrap.appendChild(buildAnnotateBoxEl(box));
    }
  }

  function buildAnnotateBoxEl(box) {
    const el = document.createElement('div');
    el.className = 'annotate-box';
    positionAnnotateBoxEl(el, box);

    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'box-delete';
    del.textContent = '✕';
    del.title = 'Remove this box';
    del.addEventListener('click', (e) => {
      e.stopPropagation();
      annotateState.boxes = annotateState.boxes.filter((b) => b.id !== box.id);
      el.remove();
    });

    el.appendChild(del);
    return el;
  }

  function positionAnnotateBoxEl(el, box) {
    el.style.left = `${box.x * 100}%`;
    el.style.top = `${box.y * 100}%`;
    el.style.width = `${box.width * 100}%`;
    el.style.height = `${box.height * 100}%`;
  }

  // Drag-to-draw: mousedown starts a box at the pointer, mousemove resizes
  // it, mouseup commits it (dropped if it never grew past a tiny threshold,
  // so a stray click doesn't leave a zero-size box behind).
  let drawing = null; // { startX, startY, el }

  annotateCanvasWrap.addEventListener('mousedown', (e) => {
    if (!annotateState || (e.target !== annotateCanvasWrap && e.target !== annotateImage)) return;
    e.preventDefault();

    const rect = annotateCanvasWrap.getBoundingClientRect();
    const startX = clamp((e.clientX - rect.left) / rect.width, 0, 1);
    const startY = clamp((e.clientY - rect.top) / rect.height, 0, 1);

    const el = document.createElement('div');
    el.className = 'annotate-box drawing';
    el.style.left = `${startX * 100}%`;
    el.style.top = `${startY * 100}%`;
    el.style.width = '0%';
    el.style.height = '0%';
    annotateCanvasWrap.appendChild(el);

    drawing = { startX, startY, el };
  });

  document.addEventListener('mousemove', (e) => {
    if (!drawing) return;
    const rect = annotateCanvasWrap.getBoundingClientRect();
    const x = clamp((e.clientX - rect.left) / rect.width, 0, 1);
    const y = clamp((e.clientY - rect.top) / rect.height, 0, 1);

    const left = Math.min(x, drawing.startX);
    const top = Math.min(y, drawing.startY);
    const width = Math.abs(x - drawing.startX);
    const height = Math.abs(y - drawing.startY);

    drawing.el.style.left = `${left * 100}%`;
    drawing.el.style.top = `${top * 100}%`;
    drawing.el.style.width = `${width * 100}%`;
    drawing.el.style.height = `${height * 100}%`;
    drawing.rect = { left, top, width, height };
  });

  document.addEventListener('mouseup', () => {
    if (!drawing) return;
    const rect = drawing.rect;

    // Too small to be an intentional box (e.g. a plain click) -> discard.
    if (!rect || rect.width < 0.02 || rect.height < 0.02) {
      drawing.el.remove();
      drawing = null;
      return;
    }

    const box = { id: annotateState.nextId++, x: rect.left, y: rect.top, width: rect.width, height: rect.height };
    annotateState.boxes.push(box);
    drawing.el.remove();
    annotateCanvasWrap.appendChild(buildAnnotateBoxEl(box));
    drawing = null;
  });

  annotateClearBtn.addEventListener('click', () => {
    if (!annotateState) return;
    annotateState.boxes = [];
    renderAnnotateBoxes();
  });

  annotateSaveBtn.addEventListener('click', () => {
    saveAnnotations();
  });

  async function saveAnnotations() {
    if (!annotateState || !currentVideoName) return;
    const { card, label, url, boxes } = annotateState;

    annotateSaveBtn.disabled = true;
    try {
      const res = await fetch('/api/annotations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video_name: currentVideoName, label, boxes }),
      });
      if (!res.ok) throw new Error(`Save failed: ${res.status}`);

      showToast('Bounding boxes saved.');
      await updateCardThumbnail(card, url, boxes);
      card.classList.toggle('has-boxes', boxes.length > 0);
      updateFeedbackAvailability();
      closeAnnotateModal();
    } catch (err) {
      showToast('Could not reach the Python backend.');
    } finally {
      annotateSaveBtn.disabled = false;
    }
  }

  // Replaces a result card's thumbnail with the frame re-rendered with its
  // boxes burned into the pixels (so object-fit: cover crops box and frame
  // together, consistently), or restores the clean frame if boxes is empty.
  // img.dataset.originalSrc keeps pointing at the clean frame either way,
  // so re-opening the annotate tool always starts from unmarked pixels.
  async function updateCardThumbnail(card, cleanUrl, boxes) {
    const img = card.querySelector('img');
    if (!img) return;

    if (!boxes.length) {
      img.src = cleanUrl;
      return;
    }

    try {
      img.src = await renderBoxesOntoImage(cleanUrl, boxes);
    } catch (err) {
      // Rendering failed (e.g. image failed to (re)load) — leave the
      // thumbnail as it was rather than break the card.
    }
  }

  function renderBoxesOntoImage(url, boxes) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => {
        const canvas = document.createElement('canvas');
        canvas.width = image.naturalWidth;
        canvas.height = image.naturalHeight;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(image, 0, 0);

        ctx.strokeStyle = '#3ecf5e';
        ctx.fillStyle = 'rgba(62, 207, 94, 0.15)';
        ctx.lineWidth = Math.max(2, Math.round(canvas.width * 0.006));
        for (const box of boxes) {
          const x = box.x * canvas.width;
          const y = box.y * canvas.height;
          const w = box.width * canvas.width;
          const h = box.height * canvas.height;
          ctx.fillRect(x, y, w, h);
          ctx.strokeRect(x, y, w, h);
        }

        resolve(canvas.toDataURL('image/jpeg', 0.85));
      };
      image.onerror = reject;
      image.src = url;
    });
  }

  annotateModalClose.addEventListener('click', closeAnnotateModal);

  annotateModal.addEventListener('click', (e) => {
    if (e.target === annotateModal) closeAnnotateModal(); // click on the overlay, not the panel
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !annotateModal.hidden) closeAnnotateModal();
  });

  function closeAnnotateModal() {
    annotateModal.hidden = true;
    annotateState = null;
    annotateCanvasWrap.querySelectorAll('.annotate-box').forEach((el) => el.remove());
  }

  function resetSearchResults() {
    searchLocked = false;
    searchInput.value = '';
    searchInput.disabled = false;
    searchBtn.textContent = '🔍 Search';
    lastSearchQuery = null;
    lastSearchK = null;
    lastFeedback = null;
    explainCache = null;
    updateExplainAvailability();
    kSlider.value = DEFAULT_K;
    kValueEl.textContent = DEFAULT_K;
    searchResults.innerHTML = '';
    const p = document.createElement('p');
    p.className = 'results-placeholder';
    p.textContent = "Search results will appear here as frames linked to the video's markers.";
    searchResults.appendChild(p);
    setResultActionsVisible(false);
  }

  // ---------------------------------------------------------------------
  // Select frames + Feedback buttons — both shown only while there are
  // retrieved search results. Feedback stays disabled until there's at
  // least one negative selection or one saved bounding box (see
  // updateFeedbackAvailability). Selected frames are the ones the user is
  // ruling out (negative signal); the rest of that same result set — left
  // unselected — stands in as the positive signal, and any bounding boxes
  // saved on frames in either group add their own, more specific positive
  // signal on top. POST /api/feedback (server.py -> models/search.py's
  // feedback_search_frames) folds their average image embeddings into the
  // query via Rocchio's algorithm and re-searches the FAISS index with the
  // updated query.
  // ---------------------------------------------------------------------

  function setResultActionsVisible(visible) {
    resultActions.hidden = !visible;
    resetSelection();
  }

  function resetSelection() {
    selectedFrames.clear();
    selectFramesMode = false;
    selectFramesBtn.classList.remove('active');
    selectFramesBtn.textContent = 'Select frames';
    searchResults.classList.remove('selecting-frames');
    updateFeedbackAvailability();
  }

  function toggleFrameSelection(card) {
    if (selectedFrames.has(card)) {
      selectedFrames.delete(card);
      card.classList.remove('selected');
    } else {
      selectedFrames.add(card);
      card.classList.add('selected');
    }
    updateFeedbackAvailability();
  }

  // Feedback needs at least one negative selection ("Select frames") or at
  // least one bounding box saved on some frame in the current result set
  // (its own, more specific positive signal) -- either is enough on its own.
  function updateFeedbackAvailability() {
    const hasNegativeSelection = selectedFrames.size > 0;
    const hasBoundingBoxes = !!searchResults.querySelector('.result-card.has-boxes');
    feedbackBtn.disabled = !hasNegativeSelection && !hasBoundingBoxes;
  }

  // Explain only makes sense once feedback has actually reshaped the current
  // search's results, so it stays disabled until lastFeedback is set (by a
  // successful Feedback round) and gets disabled again by anything that
  // clears lastFeedback (a fresh text search, or resetting the results).
  function updateExplainAvailability() {
    explainBtn.disabled = !lastFeedback;
  }

  selectFramesBtn.addEventListener('click', () => {
    selectFramesMode = !selectFramesMode;
    selectFramesBtn.classList.toggle('active', selectFramesMode);
    selectFramesBtn.textContent = selectFramesMode ? 'Selecting…' : 'Select frames';
    searchResults.classList.toggle('selecting-frames', selectFramesMode);
  });

  feedbackBtn.addEventListener('click', () => {
    runFeedback();
  });

  async function runFeedback() {
    if (!currentVideoName || !lastSearchQuery || feedbackBtn.disabled) return;

    const allCards = Array.from(searchResults.querySelectorAll('.result-card'));
    const negativeLabels = []; // selected -> ruled out
    const positiveLabels = []; // unselected -> what the user wanted
    for (const card of allCards) {
      (selectedFrames.has(card) ? negativeLabels : positiveLabels).push(card.dataset.frameLabel);
    }

    feedbackBtn.disabled = true;
    try {
      await performFeedbackSearch(positiveLabels, negativeLabels, lastSearchK);
    } finally {
      updateFeedbackAvailability();
    }
  }

  // Runs (or re-runs) relevance feedback with a given positive/negative
  // label split and k, and remembers that split as lastFeedback so the k
  // slider can later resize the result set without losing the feedback.
  async function performFeedbackSearch(positiveLabels, negativeLabels, k) {
    if (!currentVideoName || !lastSearchQuery) return;

    const processing = showProcessingToast('Updating search with feedback');

    try {
      const res = await fetch('/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          video_name: currentVideoName,
          query: lastSearchQuery,
          k,
          positive_labels: positiveLabels,
          negative_labels: negativeLabels,
        }),
      });
      const data = await res.json();

      if (!res.ok || data.error) {
        processing.finish(data.error || 'Feedback failed.', 3000);
        return;
      }
      if (data.message) {
        processing.finish(data.message, 3000);
        return;
      }

      lastSearchK = k;
      lastFeedback = {
        positiveLabels,
        negativeLabels,
        queryVector: data.query_vector || null,
        boxesByLabel: data.boxes || {}, // needed by Explain -- the memory file itself gets cleared
      };
      explainCache = null; // this feedback round is new -- any cached captions are stale
      updateExplainAvailability();
      processing.finish('Search updated.');
      renderFrameResults(data.results || [], lastSearchQuery); // also resets selection
    } catch (err) {
      processing.finish('Could not reach the Python backend.', 3000);
    }
  }

  // Resizes an already-computed feedback round's result set to a new k by
  // resending the query vector that round's /api/feedback call returned,
  // instead of the original positive/negative labels — server.py just
  // re-searches with it (models/search.py's search_with_vector), so this
  // still works even after the boxes (if any) behind that round have been
  // cleared server-side. Keeps lastFeedback.positiveLabels/negativeLabels
  // as-is: Explain still needs those frame labels, and they don't change
  // just because k did.
  async function resizeFeedbackSearch(queryVector, k) {
    if (!currentVideoName || !lastSearchQuery || !queryVector) return;

    const processing = showProcessingToast('Updating search with feedback');

    try {
      const res = await fetch('/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          video_name: currentVideoName,
          query: lastSearchQuery,
          k,
          query_vector: queryVector,
        }),
      });
      const data = await res.json();

      if (!res.ok || data.error) {
        processing.finish(data.error || 'Feedback failed.', 3000);
        return;
      }
      if (data.message) {
        processing.finish(data.message, 3000);
        return;
      }

      lastSearchK = k;
      processing.finish('Search updated.');
      renderFrameResults(data.results || [], lastSearchQuery); // also resets selection
    } catch (err) {
      processing.finish('Could not reach the Python backend.', 3000);
    }
  }

  // ---------------------------------------------------------------------
  // Explain modal — a gallery from the last feedback round, captioned
  // (POST /api/explain -> server.py -> models/search.py's explain_feedback,
  // the same CaptionVLMRelevanceFeedback pipeline as
  // checkpoints/relevance_feedback_checkpoint.py):
  //   - "Kept" (positive) only shows frames that had a bounding box drawn
  //     on them, captioned from ONLY that box's crop -- a positive frame
  //     with no box was just left unselected, not a specific enough
  //     signal to explain.
  //   - "Ruled out" (negative) shows every negative frame regardless,
  //     falling back to the whole frame when it has no box -- a negative
  //     selection is itself a deliberate, specific-enough signal.
  // Either way, a frame with boxes is shown here with them drawn over it
  // (renderBoxesOntoImage, same as the result-card thumbnails).
  // ---------------------------------------------------------------------

  explainBtn.addEventListener('click', () => {
    openExplainModal();
  });

  explainModalClose.addEventListener('click', closeExplainModal);

  explainModal.addEventListener('click', (e) => {
    if (e.target === explainModal) closeExplainModal(); // click on the overlay, not the panel
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !explainModal.hidden) closeExplainModal();
  });

  async function openExplainModal() {
    if (!currentVideoName || !lastSearchQuery || !lastFeedback) return;

    // Already captioned this feedback round -- reopen instantly from
    // memory instead of re-running LLaVA for the same images.
    if (explainCache) {
      renderExplainGallery(explainCache);
      explainModal.hidden = false;
      return;
    }

    explainModalBody.innerHTML = '';
    const loading = document.createElement('p');
    loading.className = 'modal-placeholder';
    loading.textContent = 'Generating captions...';
    explainModalBody.appendChild(loading);
    explainModal.hidden = false;

    let data;
    try {
      const res = await fetch('/api/explain', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          video_name: currentVideoName,
          query: lastSearchQuery,
          positive_labels: lastFeedback.positiveLabels,
          negative_labels: lastFeedback.negativeLabels,
          boxes: lastFeedback.boxesByLabel,
        }),
      });
      data = await res.json();

      if (!res.ok || data.error) {
        renderExplainMessage(data.error || 'Explain failed.');
        return;
      }
    } catch (err) {
      renderExplainMessage('Could not reach the Python backend.');
      return;
    }

    explainCache = { positive: data.positive || [], negative: data.negative || [] };
    renderExplainGallery(explainCache);
  }

  function renderExplainMessage(message) {
    explainModalBody.innerHTML = '';
    const p = document.createElement('p');
    p.className = 'modal-placeholder';
    p.textContent = message;
    explainModalBody.appendChild(p);
  }

  function renderExplainGallery({ positive, negative }) {
    explainModalBody.innerHTML = '';

    if (!positive.length && !negative.length) {
      renderExplainMessage('No feedback to explain.');
      return;
    }

    if (positive.length) {
      explainModalBody.appendChild(buildExplainSection('Kept (bounding boxes)', 'positive', positive));
    }
    if (negative.length) {
      explainModalBody.appendChild(buildExplainSection('Ruled out', 'negative', negative));
    }
  }

  function buildExplainSection(title, kind, items) {
    const section = document.createElement('div');
    section.className = `explain-section explain-section-${kind}`;

    const heading = document.createElement('h3');
    heading.className = 'explain-section-title';
    heading.textContent = title;
    section.appendChild(heading);

    const gallery = document.createElement('div');
    gallery.className = 'explain-gallery';
    for (const item of items) {
      gallery.appendChild(buildExplainCard(item));
    }
    section.appendChild(gallery);

    return section;
  }

  function buildExplainCard(item) {
    const card = document.createElement('div');
    card.className = 'explain-card';

    const img = document.createElement('img');
    img.alt = item.label;
    img.src = item.url;
    card.appendChild(img);

    if (item.boxes && item.boxes.length) {
      renderBoxesOntoImage(item.url, item.boxes).then((dataUrl) => { img.src = dataUrl; }).catch(() => {});
    }

    const caption = document.createElement('div');
    caption.className = 'explain-caption';
    caption.textContent = item.caption;

    card.appendChild(caption);
    return card;
  }

  function closeExplainModal() {
    explainModal.hidden = true;
  }
})();
