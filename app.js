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
  const processingOverlay   = document.getElementById('processingOverlay');
  const processingCard       = processingOverlay.querySelector('.processing-card');
  const processingSpinner     = document.getElementById('processingSpinner');
  const processingTitle        = document.getElementById('processingTitle');
  const processingStage         = document.getElementById('processingStage');
  const processingBarTrack       = document.getElementById('processingBarTrack');
  const processingBar             = document.getElementById('processingBar');
  const processingDetail           = document.getElementById('processingDetail');
  const processingActions           = document.getElementById('processingActions');
  const processingCloseBtn           = document.getElementById('processingCloseBtn');
  const processingRetryBtn            = document.getElementById('processingRetryBtn');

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
  const shotHighlight            = document.getElementById('shotHighlight');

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
  const annotateHint                 = document.getElementById('annotateHint');
  const annotateModeBtns              = Array.from(document.querySelectorAll('.annotate-mode-btn'));
  const segmentCanvas                  = document.getElementById('segmentCanvas');
  const segmentStatus                   = document.getElementById('segmentStatus');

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
  let lastFeedback = null;     // { positiveLabels, negativeLabels, queryVector, annotationsByLabel }
                                // from the last applied feedback round, or null if none is
                                // active for this query
  let explainCache = null;     // { positive, negative } captioned once per feedback round by
                                // /api/explain — reused on repeat Explain clicks so LLaVA
                                // doesn't re-run until the next Feedback round
  let searchLocked = false;    // true once a search has been submitted — the search box then
                                // shows that query read-only until "New search" resets it
  let shotData = { fps: null, shots: [] }; // { fps, shots: [{ start_frame, end_frame }] } from
                                            // /api/shots for the loaded video
  let activeShot = null;       // the shot currently highlighted on the timeline, or null
  let annotateState = null;    // { card, label, url, mode, boxes, nextId, segmentIds, segMap,
                                // hoverId } for the frame currently open in the annotate modal,
                                // or null while it's closed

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
    searchInput.disabled = !enabled;
    searchBtn.disabled = !enabled;
    kSlider.disabled = !enabled;
  }

  // ---------------------------------------------------------------------
  // Load video — the only entry point ("Load video"). A video goes through:
  //   1. GET /api/videos?filename= — already in database/? then it isn't
  //      uploaded again, only its stored info is loaded;
  //   2. otherwise POST /api/videos uploads it (with upload progress);
  //   3. POST /api/process makes it searchable if it isn't yet (shot
  //      keyframes + FAISS index, server.py -> models/video_pipeline.py),
  //      polled via GET /api/process.
  // The processing overlay blocks the whole interface until it's ready.
  // Segment masks aren't computed here — only on demand, per frame, when
  // the annotate modal opens.
  // ---------------------------------------------------------------------

  const PROCESS_POLL_MS = 1000;
  const PROCESS_STAGE_LABELS = {
    frames: 'Extracting shot keyframes',
    index: 'Building the search index (CLIP)',
  };

  let pendingVideoFile = null; // the file being loaded — kept for "Retry"

  videoInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    e.target.value = ''; // so picking the same file again still fires 'change'
    if (file) openVideo(file);
  });

  processingRetryBtn.addEventListener('click', () => {
    if (pendingVideoFile) openVideo(pendingVideoFile);
  });

  processingCloseBtn.addEventListener('click', () => {
    pendingVideoFile = null;
    hideProcessingOverlay();
  });

  async function openVideo(file) {
    pendingVideoFile = file;
    showProcessingOverlay('Loading video…', 'Checking the database…');

    let reference;
    try {
      const check = await fetchJson(`/api/videos?filename=${encodeURIComponent(file.name)}`);
      reference = check.exists ? check : await uploadVideo(file);

      const status = await processVideo(reference.name, reference.status);
      if (status.state !== 'ready') {
        showProcessingError(status.message || 'Processing did not finish.');
        return;
      }
    } catch (err) {
      showProcessingError(err.message || 'Could not reach the Python backend (is server.py running on http://localhost:8000 ?)');
      return;
    }

    pendingVideoFile = null;
    hideProcessingOverlay();
    await loadVideoIntoUI(reference);
  }

  async function loadVideoIntoUI(reference) {
    // reference.path points at database/<video name>/<file>, the stored
    // copy everything else (frames, index, pins, annotations) hangs off.
    video.src = reference.path;
    captureVideo.src = reference.path;
    currentVideoName = reference.name;

    emptyState.hidden = true;
    setControlsEnabled(true);

    resetSearchResults();
    loadShotBoundaries();
    await loadPinsMemory();

    committedTime = 0;
    playBtn.textContent = '▶';
  }

  async function fetchJson(url, options) {
    let res;
    try {
      res = await fetch(url, options);
    } catch (err) {
      throw new Error('Could not reach the Python backend (is server.py running on http://localhost:8000 ?)');
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.error) throw new Error(data.error || `Request failed (${res.status}).`);
    return data;
  }

  // XMLHttpRequest rather than fetch(): fetch can't report upload progress,
  // and these files are ~1 GB.
  function uploadVideo(file) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/videos');
      xhr.setRequestHeader('X-Filename', encodeURIComponent(file.name));
      xhr.responseType = 'json';
      xhr.upload.onprogress = (e) => {
        if (!e.lengthComputable) return;
        setProcessingProgress('Uploading video to the database', e.loaded, e.total, formatBytes);
      };
      xhr.onload = () => {
        const data = xhr.response || {};
        if (xhr.status >= 200 && xhr.status < 300 && !data.error) resolve(data); // { name, path, reused, status }
        else reject(new Error(data.error || `Upload failed (${xhr.status}).`));
      };
      xhr.onerror = () => reject(new Error('Upload failed — could not reach the Python backend.'));
      setProcessingProgress('Uploading video to the database', 0, file.size, formatBytes);
      xhr.send(file);
    });
  }

  // Starts processing if needed and polls until it's ready or fails.
  async function processVideo(videoName, knownStatus) {
    if (knownStatus && knownStatus.state === 'ready') return knownStatus;

    processingTitle.textContent = 'Processing video…';
    let status = await fetchJson('/api/process', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ video_name: videoName }),
    });
    while (status.state === 'processing') {
      setProcessingProgress(PROCESS_STAGE_LABELS[status.stage] || 'Processing', status.done, status.total);
      await new Promise((resolve) => setTimeout(resolve, PROCESS_POLL_MS));
      status = await fetchJson(`/api/process?video_name=${encodeURIComponent(videoName)}`);
    }
    return status;
  }

  function showProcessingOverlay(title, stage) {
    processingCard.classList.remove('error');
    processingSpinner.hidden = false;
    processingActions.hidden = true;
    processingTitle.textContent = title;
    processingStage.textContent = stage || '';
    processingDetail.textContent = '';
    processingBarTrack.classList.add('indeterminate');
    processingBar.style.width = '';
    lockInterface(true);
  }

  // Modal lock: everything except the overlay becomes `inert` (no clicks,
  // no Tab focus, no screen-reader access), keyboard shortcuts are
  // swallowed, and a video that was already playing is paused.
  function lockInterface(locked) {
    for (const el of document.body.children) {
      if (el !== processingOverlay && el.tagName !== 'SCRIPT') el.inert = locked;
    }
    videoInput.disabled = locked;
    processingOverlay.hidden = !locked;
    if (locked) {
      if (!video.paused) video.pause();
      if (document.activeElement) document.activeElement.blur();
    }
  }

  // Capture phase so it runs before (and stops) every other shortcut handler.
  document.addEventListener('keydown', (e) => {
    if (processingOverlay.hidden) return;
    const inOverlay = processingOverlay.contains(e.target);
    if (inOverlay && (e.key === 'Enter' || e.key === ' ' || e.key === 'Tab')) return; // Close / Retry buttons
    e.preventDefault();
    e.stopImmediatePropagation();
  }, true);

  function setProcessingProgress(stage, done, total, format = String) {
    processingStage.textContent = stage;
    if (total > 0) {
      processingBarTrack.classList.remove('indeterminate');
      const ratio = Math.min(1, done / total);
      processingBar.style.width = `${ratio * 100}%`;
      processingDetail.textContent = `${format(done)} / ${format(total)} · ${Math.floor(ratio * 100)}%`;
    } else {
      processingBarTrack.classList.add('indeterminate');
      processingBar.style.width = '';
      processingDetail.textContent = '';
    }
  }

  function showProcessingError(message) {
    processingCard.classList.add('error');
    processingSpinner.hidden = true;
    processingTitle.textContent = 'Could not load this video';
    processingStage.textContent = message;
    processingDetail.textContent = '';
    processingActions.hidden = false;
    lockInterface(true);
    processingRetryBtn.focus();
  }

  function hideProcessingOverlay() {
    lockInterface(false);
  }

  function formatBytes(bytes) {
    if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
    if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(0)} MB`;
    return `${Math.round(bytes / 1e3)} KB`;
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
    renderShotHighlight();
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
  // Shot segmentation — clicking a search result highlights, on the
  // timeline, the shot its frame belongs to. Shots come from the video's
  // *_shot_boundaries_datamodel.json via GET /api/shots; each one spans
  // frames dimension_idx through dimension_idx + duration.
  // ---------------------------------------------------------------------

  async function loadShotBoundaries() {
    shotData = { fps: null, shots: [] };
    clearShotHighlight();
    try {
      const res = await fetch(`/api/shots?video_name=${encodeURIComponent(currentVideoName)}`);
      shotData = await res.json();
    } catch (err) {
      // server.py isn't running / not reachable — no shot highlighting
    }
  }

  function findShotForFrame(frameIdx) {
    if (frameIdx == null) return null;
    return shotData.shots.find(
      (shot) => frameIdx >= shot.start_frame && frameIdx <= shot.end_frame
    ) || null;
  }

  function highlightShotForFrame(frameIdx, card) {
    searchResults.querySelectorAll('.result-card.shot-active')
      .forEach((el) => el.classList.remove('shot-active'));

    activeShot = findShotForFrame(frameIdx);
    if (activeShot) card.classList.add('shot-active');
    renderShotHighlight();
  }

  function clearShotHighlight() {
    activeShot = null;
    renderShotHighlight();
  }

  function renderShotHighlight() {
    if (!activeShot || !shotData.fps || !video.duration) {
      shotHighlight.hidden = true;
      return;
    }
    // end_frame is inclusive, so the shot lasts until that frame ends.
    const start = activeShot.start_frame / shotData.fps;
    const end = Math.min((activeShot.end_frame + 1) / shotData.fps, video.duration);
    shotHighlight.style.left = `${(start / video.duration) * 100}%`;
    shotHighlight.style.width = `${((end - start) / video.duration) * 100}%`;
    shotHighlight.title = `Shot ${formatTime(start)} – ${formatTime(end)} (frames ${activeShot.start_frame}–${activeShot.end_frame})`;
    shotHighlight.hidden = false;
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
    clearShotHighlight();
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
    clearShotHighlight();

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
        highlightShotForFrame(result.frame_idx, card);
        if (result.time == null) return;
        committedTime = result.time;
        video.currentTime = result.time;
      });
      searchResults.appendChild(card);
    }

    setResultActionsVisible(true);
    markAnnotatedCards();
  }

  // Marks every current result card that already has a saved annotation
  // (SAM segments or bounding boxes, from a prior annotate round, possibly
  // a past session) with 'has-annotation', so Feedback can enable itself
  // purely off that -- without this, a video re-opened after annotations
  // were saved earlier would show Feedback disabled until the user
  // reselected frames.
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
      const annotation = annotations[card.dataset.frameLabel] || null;
      card.classList.toggle('has-annotation', annotationIsEmpty(annotation) === false);
      if (!annotationIsEmpty(annotation)) {
        const img = card.querySelector('img');
        if (img) await updateCardThumbnail(card, img.dataset.originalSrc || img.src, annotation);
      }
    }
    updateFeedbackAvailability();
  }

  function annotationIsEmpty(annotation) {
    if (!annotation) return true;
    if (annotation.mode === 'segments') return !(annotation.segment_ids || []).length;
    return !(annotation.boxes || []).length;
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
    annotateBtn.title = 'Annotate frame (segments or bounding boxes)';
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
  // Annotate modal — marks what is relevant in one retrieved frame, shown
  // at a larger scale, with ONE of two methods at a time (the toggle at
  // the top; saving one replaces whatever the other had saved):
  //   - "segments" (default): the frame is segmented once by SAM
  //     (GET /api/segments -> models/segmentation.py) into instances;
  //     each is outlined, highlights on hover, and turns green when
  //     clicked (click again to deselect). Saved as the clicked segment
  //     ids. On Feedback, every unselected pixel is erased and only the
  //     selected segments feed the query update.
  //   - "boxes": drag to draw bounding boxes, stored as fractions of the
  //     frame's own width/height (0-1) so they stay valid regardless of
  //     display size.
  // GET/POST /api/annotations (server.py -> models/annotation.py) persist
  // them to database/<video name>/<video name>_annotations.json, keyed by
  // frame label.
  // ---------------------------------------------------------------------

  const DEFAULT_ANNOTATE_MODE = 'segments';
  const ANNOTATE_HINTS = {
    segments: 'Hover to preview a segment, click to select it (green), click again to deselect. On Feedback, only the selected segments are kept — every other pixel is erased.',
    boxes: "Click and drag on the image to draw a bounding box. Click a box's ✕ to remove it.",
  };
  const SEGMENT_SELECTED_FILL = [62, 207, 94, 105];     // same green as the bounding boxes
  const SEGMENT_SELECTED_EDGE = [62, 207, 94, 255];
  const SEGMENT_HOVER_FILL = [255, 255, 255, 110];
  const SEGMENT_HOVER_EDGE = [255, 255, 255, 255];
  const SEGMENT_EDGE = [255, 255, 255, 120];

  // `${video}|${label}` -> decoded SAM label map ({ width, height, ids,
  // edges, count }) or the in-flight Promise for it. A frame's map never
  // changes once computed, so it's fetched at most once per page load.
  const segmentMapCache = new Map();

  function openAnnotateTool(card) {
    if (!currentVideoName) return;
    const label = card.dataset.frameLabel;
    const img = card.querySelector('img');
    if (!label || !img) return;

    // Always annotate on top of the clean frame — if a previous round of
    // annotations is already baked into the thumbnail, img.src would be
    // that rendered version, not the original.
    const cleanUrl = img.dataset.originalSrc || img.src;

    annotateState = {
      card,
      label,
      url: cleanUrl,
      mode: DEFAULT_ANNOTATE_MODE,
      boxes: [],
      nextId: 1,
      segmentIds: new Set(),
      segMap: null,
      hoverId: 0,
    };
    annotateModalTitle.textContent = card.querySelector('.result-label')?.textContent || 'Annotate frame';
    annotateImage.src = cleanUrl;
    renderAnnotateBoxes();
    clearSegmentCanvas();
    setAnnotateMode(DEFAULT_ANNOTATE_MODE);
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

      const annotation = data.annotation;
      if (!annotation) return;
      if (annotation.mode === 'boxes') {
        const boxes = annotation.boxes || [];
        annotateState.boxes = boxes;
        annotateState.nextId = boxes.reduce((max, b) => Math.max(max, b.id || 0), 0) + 1;
        renderAnnotateBoxes();
        setAnnotateMode('boxes');
      } else if (annotation.mode === 'segments') {
        annotateState.segmentIds = new Set(annotation.segment_ids || []);
        renderSegmentOverlay();
      }
    } catch (err) {
      // server.py isn't running / not reachable — start with nothing restored
    }
  }

  // ---- method toggle ----------------------------------------------------

  for (const btn of annotateModeBtns) {
    btn.addEventListener('click', () => {
      if (annotateState) setAnnotateMode(btn.dataset.mode);
    });
  }

  function setAnnotateMode(mode) {
    if (!annotateState) return;
    annotateState.mode = mode;
    for (const btn of annotateModeBtns) {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-checked', String(active));
    }
    annotateCanvasWrap.classList.toggle('mode-segments', mode === 'segments');
    annotateCanvasWrap.classList.toggle('mode-boxes', mode === 'boxes');
    annotateCanvasWrap.classList.remove('over-segment');
    annotateHint.textContent = ANNOTATE_HINTS[mode];

    if (mode === 'segments') {
      ensureSegmentsLoaded();
    } else {
      setSegmentStatus(null);
    }
  }

  // ---- SAM segments -----------------------------------------------------

  async function ensureSegmentsLoaded() {
    const state = annotateState;
    if (!state || state.segMap) {
      if (state) setSegmentStatus(null);
      return;
    }

    // Already decoded earlier (this frame was opened before) -- apply it
    // synchronously so the "Segmenting…" notice doesn't flash.
    const cached = segmentMapCache.get(`${currentVideoName}|${state.label}`);
    if (cached && !(cached instanceof Promise)) {
      applySegmentMap(state, cached);
      setSegmentStatus(null);
      return;
    }

    setSegmentStatus('Segmenting frame with SAM…<br><small>The first time for each frame can take a few seconds.</small>');
    try {
      const segMap = await getSegmentMap(state.label);
      if (annotateState !== state) return; // modal closed / moved on meanwhile
      applySegmentMap(state, segMap);
      if (state.mode === 'segments') setSegmentStatus(null);
    } catch (err) {
      if (annotateState !== state) return;
      if (state.mode === 'segments') {
        setSegmentStatus(`${err.message || 'Segmentation failed.'}<br><small>You can still use the Bounding box method.</small>`, true);
      }
    }
  }

  function applySegmentMap(state, segMap) {
    state.segMap = segMap;
    // Drop any stored ids that don't exist in this map (e.g. it was
    // regenerated since they were saved).
    state.segmentIds = new Set([...state.segmentIds].filter((id) => id >= 1 && id <= segMap.count));
    resizeSegmentCanvas(segMap);
    renderSegmentOverlay();
  }

  function setSegmentStatus(html, isError = false) {
    if (!html) {
      segmentStatus.hidden = true;
      return;
    }
    segmentStatus.innerHTML = html;
    segmentStatus.classList.toggle('error', isError);
    segmentStatus.hidden = false;
  }

  function getSegmentMap(label) {
    const key = `${currentVideoName}|${label}`;
    if (!segmentMapCache.has(key)) {
      const pending = fetchSegmentMap(label)
        .then((segMap) => {
          segmentMapCache.set(key, segMap);
          return segMap;
        })
        .catch((err) => {
          segmentMapCache.delete(key); // let a later attempt retry
          throw err;
        });
      segmentMapCache.set(key, pending);
    }
    return Promise.resolve(segmentMapCache.get(key));
  }

  async function fetchSegmentMap(label) {
    let data;
    try {
      const res = await fetch(
        `/api/segments?video_name=${encodeURIComponent(currentVideoName)}&label=${encodeURIComponent(label)}`
      );
      data = await res.json();
      if (!res.ok || data.error) throw new Error(data.error || 'Segmentation failed.');
    } catch (err) {
      if (err instanceof TypeError) throw new Error('Could not reach the Python backend.');
      throw err;
    }
    return decodeSegmentMap(await loadImage(data.url), data.count);
  }

  function loadImage(url) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error('Could not load the segment map.'));
      image.src = url;
    });
  }

  // The map PNG encodes each pixel's segment id as R + 256 * G (see
  // models/segmentation.py). `edges` flags pixels on a segment boundary
  // (their id differs from a 4-neighbor's), precomputed once so hover
  // redraws only have to look things up.
  function decodeSegmentMap(image, count) {
    const width = image.naturalWidth;
    const height = image.naturalHeight;
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(image, 0, 0);
    const rgba = ctx.getImageData(0, 0, width, height).data;

    const ids = new Uint16Array(width * height);
    for (let i = 0; i < ids.length; i++) {
      ids[i] = rgba[i * 4] + 256 * rgba[i * 4 + 1];
    }

    const edges = new Uint8Array(width * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = y * width + x;
        const id = ids[i];
        if ((x > 0 && ids[i - 1] !== id) ||
            (x < width - 1 && ids[i + 1] !== id) ||
            (y > 0 && ids[i - width] !== id) ||
            (y < height - 1 && ids[i + width] !== id)) {
          edges[i] = 1;
        }
      }
    }

    let maxId = 0;
    for (let i = 0; i < ids.length; i++) if (ids[i] > maxId) maxId = ids[i];
    return { width, height, ids, edges, count: Math.max(count || 0, maxId) };
  }

  function resizeSegmentCanvas(segMap) {
    segmentCanvas.width = segMap.width;
    segmentCanvas.height = segMap.height;
  }

  function clearSegmentCanvas() {
    const ctx = segmentCanvas.getContext('2d');
    ctx.clearRect(0, 0, segmentCanvas.width, segmentCanvas.height);
  }

  // Paints the overlay for a label map: every segment outlined, `hoverId`
  // highlighted, `selected` segments filled + outlined in green. Shared by
  // the modal (live) and thumbnails/Explain (hoverId 0).
  function paintSegmentOverlay(imageData, segMap, selected, hoverId) {
    const { ids, edges } = segMap;
    const out = imageData.data;
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      const isSelected = id !== 0 && selected.has(id);
      let color = null;
      if (edges[i]) {
        color = isSelected ? SEGMENT_SELECTED_EDGE
          : id === hoverId && id !== 0 ? SEGMENT_HOVER_EDGE
          : SEGMENT_EDGE;
      } else if (isSelected) {
        color = SEGMENT_SELECTED_FILL;
      } else if (id === hoverId && id !== 0) {
        color = SEGMENT_HOVER_FILL;
      }
      const o = i * 4;
      if (color) {
        out[o] = color[0];
        out[o + 1] = color[1];
        out[o + 2] = color[2];
        out[o + 3] = color[3];
      } else {
        out[o + 3] = 0;
      }
    }
  }

  function renderSegmentOverlay() {
    const state = annotateState;
    if (!state || !state.segMap) return;
    const ctx = segmentCanvas.getContext('2d');
    const imageData = ctx.createImageData(state.segMap.width, state.segMap.height);
    paintSegmentOverlay(imageData, state.segMap, state.segmentIds, state.hoverId);
    ctx.putImageData(imageData, 0, 0);
  }

  function segmentIdAt(e) {
    const segMap = annotateState?.segMap;
    if (!segMap) return 0;
    const rect = segmentCanvas.getBoundingClientRect();
    const x = Math.floor(((e.clientX - rect.left) / rect.width) * segMap.width);
    const y = Math.floor(((e.clientY - rect.top) / rect.height) * segMap.height);
    if (x < 0 || y < 0 || x >= segMap.width || y >= segMap.height) return 0;
    return segMap.ids[y * segMap.width + x];
  }

  segmentCanvas.addEventListener('mousemove', (e) => {
    if (!annotateState || annotateState.mode !== 'segments') return;
    const id = segmentIdAt(e);
    annotateCanvasWrap.classList.toggle('over-segment', id !== 0);
    if (id === annotateState.hoverId) return;
    annotateState.hoverId = id;
    renderSegmentOverlay();
  });

  segmentCanvas.addEventListener('mouseleave', () => {
    if (!annotateState) return;
    annotateCanvasWrap.classList.remove('over-segment');
    if (annotateState.hoverId === 0) return;
    annotateState.hoverId = 0;
    renderSegmentOverlay();
  });

  segmentCanvas.addEventListener('click', (e) => {
    if (!annotateState || annotateState.mode !== 'segments') return;
    const id = segmentIdAt(e);
    if (!id) return;
    const selected = annotateState.segmentIds;
    if (selected.has(id)) selected.delete(id);
    else selected.add(id);
    renderSegmentOverlay();
  });

  // ---- bounding boxes ---------------------------------------------------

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

  // Drag-to-draw (boxes mode only): mousedown starts a box at the pointer,
  // mousemove resizes it, mouseup commits it (dropped if it never grew past
  // a tiny threshold, so a stray click doesn't leave a zero-size box behind).
  let drawing = null; // { startX, startY, el }

  annotateCanvasWrap.addEventListener('mousedown', (e) => {
    if (!annotateState || annotateState.mode !== 'boxes') return;
    if (e.target !== annotateCanvasWrap && e.target !== annotateImage) return;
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
    if (!annotateState || !rect || rect.width < 0.02 || rect.height < 0.02) {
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

  // ---- clear / save -----------------------------------------------------

  annotateClearBtn.addEventListener('click', () => {
    if (!annotateState) return;
    if (annotateState.mode === 'segments') {
      annotateState.segmentIds = new Set();
      renderSegmentOverlay();
    } else {
      annotateState.boxes = [];
      renderAnnotateBoxes();
    }
  });

  annotateSaveBtn.addEventListener('click', () => {
    saveAnnotations();
  });

  // Saves ONLY the active method's selection — one method per frame, so
  // this replaces whatever the other method had stored for it.
  async function saveAnnotations() {
    if (!annotateState || !currentVideoName) return;
    const { card, label, url, mode } = annotateState;
    const annotation = mode === 'segments'
      ? { mode, boxes: [], segment_ids: [...annotateState.segmentIds].sort((a, b) => a - b) }
      : { mode, boxes: annotateState.boxes, segment_ids: [] };

    annotateSaveBtn.disabled = true;
    try {
      const res = await fetch('/api/annotations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video_name: currentVideoName, label, ...annotation }),
      });
      if (!res.ok) throw new Error(`Save failed: ${res.status}`);

      const empty = annotationIsEmpty(annotation);
      showToast(empty ? 'Annotation cleared.' : mode === 'segments' ? 'Segments saved.' : 'Bounding boxes saved.');
      await updateCardThumbnail(card, url, empty ? null : annotation);
      card.classList.toggle('has-annotation', !empty);
      updateFeedbackAvailability();
      closeAnnotateModal();
    } catch (err) {
      showToast('Could not reach the Python backend.');
    } finally {
      annotateSaveBtn.disabled = false;
    }
  }

  // Replaces a result card's thumbnail with the frame re-rendered with its
  // annotation burned into the pixels (so object-fit: cover crops it and
  // the frame together, consistently), or restores the clean frame if
  // there is none. img.dataset.originalSrc keeps pointing at the clean
  // frame either way, so re-opening the annotate tool always starts from
  // unmarked pixels.
  async function updateCardThumbnail(card, cleanUrl, annotation) {
    const img = card.querySelector('img');
    if (!img) return;

    if (annotationIsEmpty(annotation)) {
      img.src = cleanUrl;
      return;
    }

    try {
      img.src = annotation.mode === 'segments'
        ? await renderSegmentsOntoImage(cleanUrl, card.dataset.frameLabel, annotation.segment_ids)
        : await renderBoxesOntoImage(cleanUrl, annotation.boxes);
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

  // Same idea as renderBoxesOntoImage, for selected segments: the frame
  // with only the selected segments filled + outlined in green (other
  // segments' outlines are left out — on a thumbnail they're just noise).
  async function renderSegmentsOntoImage(url, label, segmentIds) {
    const [image, segMap] = await Promise.all([loadImage(url), getSegmentMap(label)]);
    const selected = new Set(segmentIds);

    const overlay = document.createElement('canvas');
    overlay.width = segMap.width;
    overlay.height = segMap.height;
    const overlayCtx = overlay.getContext('2d');
    const imageData = overlayCtx.createImageData(segMap.width, segMap.height);
    const selectedOnly = { ...segMap, edges: segMap.edges.map((edge, i) => (edge && selected.has(segMap.ids[i]) ? 1 : 0)) };
    paintSegmentOverlay(imageData, selectedOnly, selected, 0);
    overlayCtx.putImageData(imageData, 0, 0);

    const canvas = document.createElement('canvas');
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(image, 0, 0);
    ctx.drawImage(overlay, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.85);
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
    annotateCanvasWrap.classList.remove('over-segment');
    clearSegmentCanvas();
    setSegmentStatus(null);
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
    clearShotHighlight();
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
  // least one annotation (segments or bounding boxes) saved on some frame in
  // the current result set (its own, more specific positive signal) --
  // either is enough on its own.
  function updateFeedbackAvailability() {
    const hasNegativeSelection = selectedFrames.size > 0;
    const hasAnnotation = !!searchResults.querySelector('.result-card.has-annotation');
    feedbackBtn.disabled = !hasNegativeSelection && !hasAnnotation;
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
        annotationsByLabel: data.annotations || {}, // needed by Explain -- the memory file itself gets cleared
        expandedTerms: data.expanded_terms || [],   // WordNet terms folded into this round's query, shown by Explain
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
  //   - "Kept" (positive) only shows frames that were annotated, captioned
  //     from ONLY what was marked (box crops, or the selected segments
  //     with every other pixel erased) -- a positive frame with no
  //     annotation was just left unselected, not a specific enough
  //     signal to explain.
  //   - "Ruled out" (negative) shows every negative frame regardless,
  //     falling back to the whole frame when it has no annotation -- a
  //     negative selection is itself a deliberate, specific-enough signal.
  // A frame with boxes is shown with them drawn over it
  // (renderBoxesOntoImage, same as the result-card thumbnails); a frame
  // with segments is shown as the erased-background image the query
  // update actually used.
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
          annotations: lastFeedback.annotationsByLabel,
          expanded_terms: lastFeedback.expandedTerms, // marked as "kept" in the caption highlights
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
    const expandedTerms = (lastFeedback && lastFeedback.expandedTerms) || [];

    if (!positive.length && !negative.length && !expandedTerms.length) {
      renderExplainMessage('No feedback to explain.');
      return;
    }

    if (expandedTerms.length) {
      const counts = countTermMentions(positive, negative);
      explainModalBody.appendChild(buildExpansionSection(expandedTerms, counts));
    }

    if ([...positive, ...negative].some((item) => item.highlights && item.highlights.length)) {
      explainModalBody.appendChild(buildHighlightLegend());
    }

    if (positive.length) {
      explainModalBody.appendChild(buildExplainSection('Kept (annotated)', 'positive', positive));
    }
    if (negative.length) {
      explainModalBody.appendChild(buildExplainSection('Ruled out', 'negative', negative));
    }
  }

  // ---------------------------------------------------------------------
  // Caption highlighting. /api/explain returns, per caption, the spans
  // that belong to the query's WordNet neighbourhood
  // (models/query_expansion.py's caption_highlights, lemmatized so
  // "cars"/"rides" match): the query's own words, their WordNet relatives
  // (synonym / hyponym / hypernym / similar), and -- strongest -- the terms
  // this feedback round actually folded into the query ("kept").
  // ---------------------------------------------------------------------

  const RELATION_LABELS = {
    query: 'query word',
    kept: 'reinforced the query',
    synonym: 'synonym',
    hyponym: 'more specific kind',
    hypernym: 'more general kind',
    similar: 'similar adjective',
  };

  // Splits `text` into [{ text, hl? }] segments from the server's spans.
  function splitByHighlights(text, highlights) {
    text = text || '';
    const spans = (highlights || []).slice().sort((a, b) => a.start - b.start);
    const parts = [];
    let last = 0;
    for (const h of spans) {
      if (h.start < last || h.end > text.length) continue;
      if (h.start > last) parts.push({ text: text.slice(last, h.start) });
      parts.push({ text: text.slice(h.start, h.end), hl: h });
      last = h.end;
    }
    if (last < text.length) parts.push({ text: text.slice(last) });
    return parts;
  }

  function highlightTitle(h) {
    if (h.relation === 'query') return `Query word "${h.source}"`;
    if (h.kept) {
      const rel = h.wordnet_relation ? `${h.wordnet_relation} of "${h.source}", ` : '';
      return `"${h.term}" (${rel}${Math.round((h.weight || 0) * 100)}% of the reinforcement)`;
    }
    return `"${h.term}": ${RELATION_LABELS[h.relation] || h.relation} of "${h.source}" (not used to reinforce)`;
  }

  // kept term (lowercased) -> { positive, negative }: in how many captions
  // of each side it appears.
  function countTermMentions(positive, negative) {
    const counts = new Map();
    for (const [side, items] of [['positive', positive], ['negative', negative]]) {
      for (const item of items) {
        const seen = new Set((item.highlights || []).filter((h) => h.kept).map((h) => h.term.toLowerCase()));
        for (const key of seen) {
          const c = counts.get(key) || { positive: 0, negative: 0 };
          c[side] += 1;
          counts.set(key, c);
        }
      }
    }
    return counts;
  }

  function buildHighlightLegend() {
    const legend = document.createElement('div');
    legend.className = 'highlight-legend';
    for (const [cls, text] of [
      ['caption-term-kept', 'reinforced the query'],
      ['caption-term-related', 'WordNet synonym / related'],
      ['caption-term-query', 'query word'],
    ]) {
      const item = document.createElement('span');
      const sample = document.createElement('mark');
      sample.className = `caption-term ${cls}`;
      sample.textContent = 'abc';
      item.append(sample, ` ${text}`);
      legend.appendChild(item);
    }
    return legend;
  }

  // Hovering a chip dims every other highlight, so it's easy to see where
  // that one term shows up.
  function setActiveTerm(key) {
    explainModalBody.classList.toggle('has-active-term', !!key);
    for (const mark of explainModalBody.querySelectorAll('.caption-term')) {
      mark.classList.toggle('is-active', !!key && mark.dataset.term === key);
    }
  }

  // The WordNet query expansion (models/query_expansion.py) this feedback
  // round folded into the query: each kept term, the query word it
  // replaced, and its weight within the expansion vector. Comes with the
  // /api/feedback response itself, so it needs no /api/explain call.
  function buildExpansionSection(terms, counts) {
    const section = document.createElement('div');
    section.className = 'explain-section explain-section-expansion';

    const heading = document.createElement('h3');
    heading.className = 'explain-section-title';
    heading.textContent = 'Query reinforced with';
    section.appendChild(heading);

    const list = document.createElement('div');
    list.className = 'expansion-terms';
    for (const term of terms) {
      const chip = document.createElement('span');
      const key = term.term.toLowerCase();
      const mentions = counts.get(key) || { positive: 0, negative: 0 };
      const total = mentions.positive + mentions.negative;

      chip.className = 'expansion-term' + (total ? ' is-mentioned' : '');
      chip.title = `"${term.text}" (${term.relation} of "${term.source}") — gain ${term.gain.toFixed(3)}, ` +
        `similarity to query ${term.query_similarity.toFixed(3)}\n` +
        (total
          ? `Mentioned in ${mentions.positive} kept / ${mentions.negative} ruled-out caption(s)`
          : 'Not mentioned in any caption');

      const word = document.createElement('span');
      word.textContent = term.term;
      const weight = document.createElement('span');
      weight.className = 'expansion-weight';
      weight.textContent = `${Math.round(term.weight * 100)}%`;
      chip.append(word, weight);

      if (total) {
        const badge = document.createElement('span');
        badge.className = 'expansion-mentions';
        badge.textContent = `${mentions.positive}✓ ${mentions.negative}✕`;
        chip.appendChild(badge);
        chip.addEventListener('mouseenter', () => setActiveTerm(key));
        chip.addEventListener('mouseleave', () => setActiveTerm(null));
      }

      list.appendChild(chip);
    }
    section.appendChild(list);
    return section;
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
    for (const part of splitByHighlights(item.caption, item.highlights)) {
      if (!part.hl) {
        caption.appendChild(document.createTextNode(part.text));
        continue;
      }
      const h = part.hl;
      const kind = h.kept ? 'kept' : (h.relation === 'query' ? 'query' : 'related');
      const mark = document.createElement('mark');
      mark.className = `caption-term caption-term-${kind}`;
      mark.dataset.term = (h.term || '').toLowerCase();
      mark.title = highlightTitle(h);
      mark.textContent = part.text;
      caption.appendChild(mark);
    }

    card.appendChild(caption);
    return card;
  }

  function closeExplainModal() {
    explainModal.hidden = true;
  }
})();
