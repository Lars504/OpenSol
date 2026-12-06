/* Animation player of the model canvas's field view (the Qt "View in browser" field viewer's Play / Record, here on
   the canvas, so a movie is exactly what the canvas draws: the canvas_plot_style Figure style, scale bar or axes,
   colour bar, outlines, the title naming each frame). The frames are the server's (open_sol/web/animation_api.py):
   GET /api/animation/choices (what the shown field offers: 'replay' its stored snapshots, 'phase' one period of a
   harmonic phasor; `auto` the kind a finished run plays by itself), POST /api/animation {kind} (prepares it: key,
   count, labels), the canvas reads each frame through OS.canvasAnimationFrame (GET /api/animation/frame_image), and a
   recorded movie is written by POST /api/animation/movie in chunks. canvas.js hooks used (its header):
   canvasAnimationSlot, canvasAnimationFrame, canvasPrefetchFrames, canvasRecording, canvasElement, canvasFieldName;
   events 'canvas_mounted', 'canvas_animation_ended'.
   Play: one frame after the other at fps, the next asked only once the previous is drawn (a slow frame slows the
   playback, never skips: results.js advance); without Loop it ends on the last frame and returns the canvas to the
   shown field (a phase period ends seamlessly: the shown field is frame 0). Pause keeps the frame shown; the slider
   shows any frame. A finished run (SSE study_finished) with the setting canvas_play_after_run plays the `auto` kind
   once, after the next scene_field (the Results panel's new state, at most AUTO_WAIT_MS later), only while the canvas
   is on screen; a click / key in the bar or a new run cancels it.
   Record…: one play-once as a movie. With WebCodecs H.264 (OSVideo.videoConfig: /static/video.js, viz/page_common.js
   wrapped by the server) frame by frame on the movie's own clock (OSVideo.record: an MP4, every frame, whatever the
   read time); else MediaRecorder on the canvas stream during a real-time play-once (MP4 or WebM, what the browser
   records; the file dialog's suffix follows). The canvas leaves out overlays and the hover highlight meanwhile
   (OS.canvasRecording). Texts: the frame labels and refusals are the server's; only small UI words here. */
(function () {
  'use strict';

  const KINDS = [['replay', 'Snapshots'], ['phase', 'Phase']];   // animation_api kinds and their menu words
  const DEFAULT_FPS = 15, MAX_FPS = 60;
  const PREFETCH_AHEAD = 4;           // frames read ahead of the shown one (canvas.js keeps at most 6)
  const CHOICES_DELAY_MS = 150;       // choices refetch throttle (a live run's scene_field events come per frame)
  const AUTO_WAIT_MS = 15000;         // a finished run's auto-play waits this long for the Results panel's field
  const UPLOAD_CHUNK = 16 * 1024 * 1024;   // raw bytes per POST /api/animation/movie (the server's limit)
  const REALTIME_CAPTURE_FPS = 60;    // MediaRecorder canvas stream rate (field_viewer.html recordRealtime)
  const REALTIME_BITRATE = 16e6;
  const REALTIME_TYPES = ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'];

  const A = {
    bar: null, ui: {},
    choices: null,         // the last applied GET /api/animation/choices reply
    choicesSeq: 0, choicesApplied: 0, choicesTimer: 0,
    prepared: null,        // the POST /api/animation reply in use ({key, scene_key, kind, count, labels, timed})
    preparing: null,       // {kind, sceneKey, promise} of a POST in flight
    playing: null,         // the running play (identity: a Pause or another play replaces it)
    recording: null,       // {active, control?, run?, userStop, interrupted, saving} while Record… works (active:
                           // its frames are being recorded)
    playAfterRun: null,    // the setting canvas_play_after_run (null until read)
    auto: null,            // {timer, checking, again}: a finished run's auto-play waiting for its field
  };

  // ---------------------------------------------------------------- bar
  function mountBar() {
    const slot = OS.canvasAnimationSlot();
    if (!slot || A.bar) return;
    slot.innerHTML = `
      <div data-role="animation" hidden style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:2px 8px">
        <select data-act="kind" title="What to animate: the stored snapshots of the shown field, or its phase over one period"></select>
        <button type="button" data-act="play" data-icon="resume" style="min-width:6.5em" title="Play the animation on the canvas (Loop: again and again)">Play</button>
        <input type="range" data-act="frame" min="0" max="0" value="0" step="1" style="flex:1 1 8em;min-width:6em" title="Show one frame">
        <span class="num" data-role="label" style="flex:0 1 14em;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--ink-2)"></span>
        <label title="Frames per second"><input type="number" data-act="fps" min="1" max="${MAX_FPS}" value="${DEFAULT_FPS}" style="width:4em"> fps</label>
        <label title="Play again from the first frame after the last"><input type="checkbox" data-act="loop"> Loop</label>
        <button type="button" data-act="record" style="min-width:7.5em" title="Save one play of the animation as a movie, as the canvas draws it">Record…</button>
        <label title="Play the animation once on the canvas when a run finishes"><input type="checkbox" data-act="auto"> Play after a run</label>
      </div>`;
    const q = (selector) => slot.querySelector(selector);
    A.bar = q('[data-role="animation"]');
    A.ui = { kind: q('[data-act="kind"]'), play: q('[data-act="play"]'), frame: q('[data-act="frame"]'),
             label: q('[data-role="label"]'), fps: q('[data-act="fps"]'), loop: q('[data-act="loop"]'),
             record: q('[data-act="record"]'), auto: q('[data-act="auto"]') };
    // any use of the bar cancels a finished run's pending auto-play
    for (const type of ['pointerdown', 'keydown']) A.bar.addEventListener(type, cancelAuto, true);
    A.ui.kind.addEventListener('change', () => {
      A.playing = null;
      OS.canvasAnimationFrame(null);   // the shown field until the other kind plays
      resetFrame();
      syncSlider();
      syncBar();
    });
    A.ui.play.addEventListener('click', () => {
      if (A.playing) { A.playing = null; syncBar(); return; }   // Pause: the frame stays shown
      startPlay(null, false).catch(failed);
    });
    A.ui.frame.addEventListener('input', () => {
      if (A.recording) return;
      A.playing = null;
      syncBar();
      seek(Number(A.ui.frame.value)).catch(failed);
    });
    A.ui.record.addEventListener('click', () => {
      const rec = A.recording;
      if (!rec) { record().catch(failed); return; }
      rec.userStop = true;   // what was recorded is kept
      if (rec.control) rec.control.stop = true;
      if (rec.run && A.playing === rec.run) A.playing = null;
    });
    A.ui.auto.addEventListener('change', () => {
      const value = A.ui.auto.checked;
      OS.post('/api/settings', { key: 'canvas_play_after_run', value }).then((reply) => {
        if (typeof reply.value !== 'boolean') throw new Error(`canvas_play_after_run stored as ${JSON.stringify(reply.value)}`);
        A.playAfterRun = reply.value;
        A.ui.auto.checked = reply.value;
      }).catch((error) => {
        A.ui.auto.checked = A.playAfterRun === true;
        failed(error);
      });
    });
    loadSetting();
    fetchChoices();
  }

  function failed(error) { OS.showError(`Animation: ${error && error.message ? error.message : error}`); }

  async function loadSetting() {
    try {
      const reply = await OS.api('/api/settings');
      const value = reply.settings ? reply.settings.canvas_play_after_run : undefined;
      if (typeof value !== 'boolean') throw new Error(`setting canvas_play_after_run is ${JSON.stringify(value)}, not true / false`);
      A.playAfterRun = value;
      A.ui.auto.checked = value;
    } catch (error) { failed(error); }
  }

  function kinds() { return A.choices ? KINDS.filter(([kind]) => A.choices[kind]).map(([kind]) => kind) : []; }
  function kind() { return A.ui.kind.value; }
  function fps() {
    const value = Number(A.ui.fps.value);
    return Number.isFinite(value) && value > 0 ? Math.min(MAX_FPS, Math.max(1, value)) : DEFAULT_FPS;
  }

  function syncBar() {
    if (!A.bar) return;
    const ui = A.ui, rec = A.recording;
    A.bar.hidden = !kinds().length && !rec;
    ui.play.textContent = A.playing ? 'Pause' : 'Play';
    ui.play.dataset.icon = A.playing ? 'pause' : 'resume';
    ui.play.disabled = !!rec;
    ui.kind.disabled = ui.frame.disabled = ui.fps.disabled = !!rec;
    ui.record.disabled = !!(rec && rec.saving);
    if (!rec) ui.record.textContent = 'Record…';
  }

  function syncSlider() {
    // the frames of the chosen kind: the prepared animation's, else the choices' count (prepared at the first use)
    if (!A.bar) return;
    const k = kind(), prepared = A.prepared && A.prepared.kind === k ? A.prepared : null;
    const count = prepared ? prepared.count : A.choices && A.choices[k] ? A.choices[k].count : 1;
    A.ui.frame.max = String(Math.max(0, count - 1));
  }

  function showIndex(prepared, index) {
    A.ui.frame.value = String(index);
    A.ui.label.textContent = A.ui.label.title = prepared.labels[index];
  }

  function resetFrame() {   // the canvas shows the shown field: no frame label
    if (!A.bar) return;
    A.ui.frame.value = '0';
    A.ui.label.textContent = A.ui.label.title = '';
  }

  // ---------------------------------------------------------------- choices, prepare
  function scheduleChoices() {
    if (A.choicesTimer || !A.bar) return;   // throttled, not debounced: a stream of events still refetches
    A.choicesTimer = setTimeout(() => { A.choicesTimer = 0; fetchChoices(); }, CHOICES_DELAY_MS);
  }

  async function fetchChoices() {
    // GET /api/animation/choices; the newest reply asked is applied (an older one landing later is not)
    const seq = ++A.choicesSeq;
    let reply;
    try {
      reply = await OS.api('/api/animation/choices');
      checkChoices(reply);
    } catch (error) { failed(error); return null; }
    if (seq > A.choicesApplied) { A.choicesApplied = seq; applyChoices(reply); }
    return reply;
  }

  function checkChoices(reply) {
    const bad = (what) => { throw new Error(`GET /api/animation/choices: ${what}: ${JSON.stringify(reply)}`); };
    if (!reply || typeof reply !== 'object') bad('not an object');
    for (const name of ['scene_key', 'replay', 'phase', 'auto']) if (!(name in reply)) bad(`no '${name}'`);
    for (const [k] of KINDS) {
      if (reply[k] !== null && !(reply[k] && Number.isInteger(reply[k].count) && reply[k].count >= 1)) bad(`bad '${k}'`);
    }
    if (reply.auto !== null && !reply[reply.auto]) bad(`auto '${reply.auto}' is not offered`);
  }

  function applyChoices(reply) {
    A.choices = reply;
    const offered = kinds();
    const select = A.ui.kind, listed = offered.join(',');
    if (select.dataset.kinds !== listed) {   // the offered kinds changed: the auto one first, else the one chosen
      const before = select.value;
      select.innerHTML = KINDS.filter(([k]) => offered.includes(k))
        .map(([k, label]) => `<option value="${k}">${label}</option>`).join('');
      select.dataset.kinds = listed;
      select.value = offered.includes(before) ? before : reply.auto || offered[0] || '';
    }
    if (A.prepared && A.prepared.scene_key !== reply.scene_key) A.prepared = null;   // another shown field
    A.bar.title = offered.length ? '' : reply.message || '';
    syncSlider();
    syncBar();
  }

  function prepare(k) {
    // Promise of the prepared animation of kind k for the shown field: POST /api/animation once per kind and shown
    // field (scene key; replay reads every frame there); null when refused (said in the status bar)
    const choices = A.choices;
    if (!choices || !choices[k]) return Promise.resolve(null);
    if (A.prepared && A.prepared.kind === k && A.prepared.scene_key === choices.scene_key) return Promise.resolve(A.prepared);
    if (A.preparing && A.preparing.kind === k && A.preparing.sceneKey === choices.scene_key) return A.preparing.promise;
    const job = { kind: k, sceneKey: choices.scene_key };
    job.promise = (async () => {
      try {
        const reply = await OS.post('/api/animation', { kind: k });
        if (!reply.available) { OS.notice(`Animation: ${reply.message}`, true); return null; }
        if (reply.kind !== k || !(Number.isInteger(reply.key) || (typeof reply.key === 'string' && reply.key))
            || !Number.isInteger(reply.count)
            || reply.count < 1 || !Array.isArray(reply.labels) || reply.labels.length !== reply.count) {
          throw new Error(`POST /api/animation {kind: ${k}}: malformed reply ${JSON.stringify(reply).slice(0, 300)}`);
        }
        if (A.preparing !== job) return null;   // another kind or shown field meanwhile
        A.prepared = reply;
        syncSlider();
        return reply;
      } finally {
        if (A.preparing === job) A.preparing = null;
      }
    })();
    A.preparing = job;
    return job.promise;
  }

  // ---------------------------------------------------------------- play
  function sleep(ms) { return new Promise((resolve) => setTimeout(resolve, ms)); }

  function ahead(prepared, index, wrap) {
    // the shown frame and the next ones (canvas.js reads them in this order, one at a time)
    const indices = [];
    for (let k = 0; k <= PREFETCH_AHEAD; k++) {
      let at = index + k;
      if (at >= prepared.count) { if (!wrap) break; at %= prepared.count; }
      if (!indices.includes(at)) indices.push(at);
    }
    return indices;
  }

  async function startPlay(from, auto, deadline) {
    // Play (from the slider's frame, from the first at its end) or a finished run's auto-play (once, from 0; deadline:
    // its wait's end, so a shown field posted again meanwhile waits once more)
    if (A.recording) return 'stopped';
    const run = A.playing = { auto, deadline };
    syncBar();
    const prepared = await prepare(kind());
    if (A.playing !== run) return 'stopped';
    if (!prepared) { stopPlay(run); return 'failed'; }
    let index = from != null ? from : Number(A.ui.frame.value);
    if (!(index >= 0 && index < prepared.count - 1)) index = 0;
    return runFrames(run, prepared, index);
  }

  function stopPlay(run) {
    if (A.playing !== run) return;
    A.playing = null;
    syncBar();
  }

  async function runFrames(run, prepared, index) {
    // frame after frame, each shown at least 1 / fps, the next asked only once the previous is drawn; -> 'done'
    // (played once, the canvas back on the shown field), 'stopped' (Pause, another play, a reset) or 'failed' (the
    // canvas refused a frame: its 'canvas_animation_ended' says why). run.onFrame(index) after each drawn frame,
    // run.atEnd() after the last frame's time (the real-time recorder stops there, before the shown field returns)
    const once = () => run.auto || run.realtime || !A.ui.loop.checked;
    for (;;) {
      const started = performance.now();
      OS.canvasPrefetchFrames(prepared.key, ahead(prepared, index, !once()));
      const drawn = await OS.canvasAnimationFrame({ key: prepared.key, index });
      if (A.playing !== run) return 'stopped';
      if (!drawn) { stopPlay(run); return 'failed'; }
      showIndex(prepared, index);
      if (run.onFrame) run.onFrame(index);
      await sleep(Math.max(0, 1000 / fps() - (performance.now() - started)));
      if (A.playing !== run) return 'stopped';
      if (++index < prepared.count) continue;
      if (!once()) { index = 0; continue; }
      if (run.atEnd) await run.atEnd();
      stopPlay(run);
      // back to the shown field (a phase period: frame 0's picture, so a play-once loops without a seam)
      if (A.playing === null && !A.recording) { await OS.canvasAnimationFrame(null); resetFrame(); }
      return 'done';
    }
  }

  async function seek(index) {
    // the slider's frame on the canvas (paused); a later slider position supersedes this one
    const prepared = await prepare(kind());
    if (!prepared || A.playing || A.recording || !(index >= 0 && index < prepared.count)) return;
    if (Number(A.ui.frame.value) !== index) return;   // the slider moved on while preparing
    A.ui.label.textContent = A.ui.label.title = prepared.labels[index];
    OS.canvasPrefetchFrames(prepared.key, [index]);
    OS.canvasAnimationFrame({ key: prepared.key, index });   // false when superseded: nothing to do
  }

  // ---------------------------------------------------------------- auto-play after a run
  function cancelAuto() {
    if (!A.auto) return;
    clearTimeout(A.auto.timer);
    A.auto = null;
  }

  function canvasOnScreen() {
    // the model panel is the front tab of a shown area and the browser tab is visible
    const canvas = OS.canvasElement();
    return !!canvas && document.visibilityState === 'visible' && canvas.clientWidth > 0 && canvas.clientHeight > 0
      && canvas.getClientRects().length > 0;
  }

  async function tryAuto(auto) {
    // a scene_field after the run finished: play the `auto` kind once when the choices offer one; a field without
    // (a live frame's post landing late) keeps waiting for the next scene_field until the wait ends
    auto.checking = true;
    const reply = await fetchChoices();
    auto.checking = false;
    if (A.auto !== auto) return;
    if (auto.again) { auto.again = false; tryAuto(auto); return; }   // a newer shown field came meanwhile
    const choices = A.choices;   // this reply, or a newer one applied meanwhile
    if (!reply || !choices || !choices.auto) return;
    cancelAuto();
    if (A.playing || A.recording || !A.bar || !canvasOnScreen()) return;
    A.ui.kind.value = choices.auto;
    syncSlider();
    startPlay(0, true, auto.deadline).catch(failed);
  }

  function waitAuto(deadline) {
    // a finished run's auto-play waits for the Results panel's field (scene_field) until deadline (performance.now)
    cancelAuto();
    const auto = A.auto = { timer: 0, checking: false, again: false, deadline };
    auto.timer = setTimeout(() => { if (A.auto === auto) A.auto = null; }, Math.max(0, deadline - performance.now()));
  }

  // ---------------------------------------------------------------- Record…
  async function record() {
    const OSVideo = window.OSVideo;
    if (!OSVideo || typeof OSVideo.record !== 'function') throw new Error('/static/video.js did not load (no OSVideo)');
    const canvas = OS.canvasElement(), k = kind();
    if (!canvas || !A.choices || !A.choices[k]) throw new Error(`Record: the canvas offers no '${k}' animation`);
    cancelAuto();
    A.playing = null;
    if (!canvas.clientWidth || !canvas.clientHeight) throw new Error('Record: the canvas is not shown');
    const rec = A.recording = { active: false, userStop: false, interrupted: false, saving: false };
    syncBar();
    let path = null, blob = null;
    try {
      // the encoder decides the format before the file name is asked (the dialog's suffix follows)
      const config = await OSVideo.videoConfig(...OSVideo.videoSize(canvas.width, canvas.height));
      let type = 'video/mp4';
      if (!config) {
        if (!HTMLCanvasElement.prototype.captureStream || !window.MediaRecorder) {
          throw new Error('this browser can record the canvas neither as H.264 (WebCodecs) nor with MediaRecorder');
        }
        type = REALTIME_TYPES.find((t) => MediaRecorder.isTypeSupported(t));
        if (!type) throw new Error('MediaRecorder records neither MP4 nor WebM in this browser');
      }
      const suffix = type.startsWith('video/mp4') ? '.mp4' : '.webm';
      const stem = (OS.canvasFieldName() || 'field').replace(/[^\w.-]+/g, '_');
      path = await OS.fileDialog({ mode: 'save', title: 'Record movie', kind: 'export', initialName: stem + suffix,
                                   filter: [suffix] });
      if (!path || rec.userStop) return;
      if (!path.toLowerCase().endsWith(suffix)) { OS.notice(`Record movie: the file name must end in ${suffix}`, true); return; }
      const prepared = await prepare(k);
      if (!prepared || rec.userStop) return;
      OS.canvasRecording(true);
      rec.active = true;
      blob = config ? await recordFrames(rec, prepared, config) : await recordRealtime(rec, prepared, type, canvas);
    } finally {
      rec.active = false;
      OS.canvasRecording(false);
      A.recording = null;
      syncBar();
      if (!A.playing) { await OS.canvasAnimationFrame(null); resetFrame(); }   // the shown field again
    }
    if (rec.interrupted) { OS.notice('Record movie: the canvas left the animation; nothing was saved', true); return; }
    if (!blob) { if (path && !rec.userStop) OS.notice('Record movie: no frame was recorded', true); return; }
    rec.saving = true;
    A.recording = rec;
    A.ui.record.textContent = 'Saving…';
    syncBar();
    try {
      const reply = await upload(blob, path);
      OS.notice(`Saved ${reply.path}`);
    } finally {
      A.recording = null;
      syncBar();
    }
  }

  async function recordFrames(rec, prepared, config) {
    // WebCodecs H.264 on the movie's own clock (OSVideo.record = page_common.js recordVideo): count / rate seconds,
    // step(dt) draws the frame at that time and resolves once the canvas holds it, so every frame is in the movie
    // however slow its read. rate <= VIDEO_FPS: above it frames would fall between the movie's frames
    const rate = Math.min(fps(), OSVideo.VIDEO_FPS);
    const control = rec.control = { stop: false };
    A.ui.record.textContent = 'Stop';   // recordVideo writes 'Stop NN %' from the first frame on
    let clock = 0, shown = -1;
    const step = async (dt) => {
      clock += dt;
      const index = Math.min(prepared.count - 1, Math.floor(clock * rate + 1e-6));   // 1e-6: i * dt sums round low
      if (index === shown) return;
      OS.canvasPrefetchFrames(prepared.key, ahead(prepared, index, false));
      if (!(await OS.canvasAnimationFrame({ key: prepared.key, index }))) {   // canvas_animation_ended said why
        rec.interrupted = true;
        control.stop = true;
        return;
      }
      shown = index;
      showIndex(prepared, index);
    };
    return OSVideo.record(config, prepared.count / rate, step, () => OS.canvasElement(), A.ui.record, control);
  }

  async function recordRealtime(rec, prepared, type, canvas) {
    // MediaRecorder fallback (field_viewer.html recordRealtime): the canvas stream during a real-time play-once,
    // started once frame 0 is drawn, stopped after the last frame's time; Stop keeps what was recorded
    const chunks = [];
    let recorder = null;
    const stopRecorder = () => new Promise((resolve) => {
      if (!recorder || recorder.state === 'inactive') { resolve(); return; }
      recorder.addEventListener('stop', () => resolve(), { once: true });
      recorder.stop();
    });
    const run = rec.run = A.playing = { realtime: true };
    run.onFrame = () => {
      if (recorder) return;
      recorder = new MediaRecorder(canvas.captureStream(REALTIME_CAPTURE_FPS), { mimeType: type, videoBitsPerSecond: REALTIME_BITRATE });
      recorder.addEventListener('dataavailable', (event) => { if (event.data.size) chunks.push(event.data); });
      recorder.start();
    };
    run.atEnd = stopRecorder;
    A.ui.record.textContent = 'Stop';
    syncBar();
    try {
      const result = await runFrames(run, prepared, 0);
      if (result === 'failed') rec.interrupted = true;
      else if (result === 'stopped' && !rec.userStop) rec.interrupted = true;   // ended by the canvas / a new run
    } finally {
      await stopRecorder();
      if (A.playing === run) A.playing = null;
    }
    if (!chunks.length) return null;
    const blob = new Blob(chunks, { type: recorder.mimeType || type });
    if (!blob.type.startsWith(type.split(';')[0])) {
      throw new Error(`MediaRecorder gave ${blob.type}, not the ${type} the file name was chosen for`);
    }
    return blob;
  }

  async function upload(blob, path) {
    // POST /api/animation/movie in UPLOAD_CHUNK pieces (base64; offset = bytes sent before; the final one checks the
    // file's signature and renames it into place)
    let reply = null;
    for (let offset = 0; offset < blob.size;) {
      const end = Math.min(blob.size, offset + UPLOAD_CHUNK);
      const data = await base64Of(blob.slice(offset, end));
      reply = await OS.post('/api/animation/movie', { path, offset, data, final: end === blob.size });
      offset = end;
    }
    if (!reply || reply.ok !== true) throw new Error(`the movie was not confirmed written: ${JSON.stringify(reply)}`);
    return reply;
  }

  function base64Of(blob) {
    // the browser's own encoder (a data URL), not a JS loop over 16 MiB
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const url = String(reader.result), comma = url.indexOf(',');
        if (comma < 0) reject(new Error('the recording could not be read as base64')); else resolve(url.slice(comma + 1));
      };
      reader.onerror = () => reject(reader.error || new Error('the recording could not be read'));
      reader.readAsDataURL(blob);
    });
  }

  // ---------------------------------------------------------------- events
  function start() {
    if (!window.OS) throw new Error('animation.js: window.OS is missing (app.js must load first)');
    if (typeof OS.canvasAnimationSlot !== 'function') throw new Error('animation.js: canvas.js must load first');
    OS.on('canvas_mounted', mountBar);
    mountBar();   // the canvas may be mounted already
    OS.on('scene_field', () => {
      A.prepared = null;   // the server's animation was the old shown field's (canvas.js ended its frames)
      scheduleChoices();
      if (A.auto) { if (A.auto.checking) A.auto.again = true; else tryAuto(A.auto); }
    });
    for (const type of ['built', 'document']) OS.on(type, scheduleChoices);
    OS.on('study_started', () => {
      // a new run: no auto-play of the last one, no frames of a session being replaced
      cancelAuto();
      if (A.playing && !A.recording) { A.playing = null; OS.canvasAnimationFrame(null); resetFrame(); }
      scheduleChoices();
    });
    OS.on('study_finished', (data) => {
      if (data && data.current === false) return;   // a replaced document's run
      cancelAuto();
      scheduleChoices();
      if (A.playAfterRun !== true) return;
      waitAuto(performance.now() + AUTO_WAIT_MS);
    });
    OS.on('canvas_animation_ended', (data) => {
      // the canvas left the animation by itself: the player resets (a recording in progress is marked interrupted:
      // its frame request answered false)
      const reason = data && data.reason;
      const run = A.playing;
      A.playing = null;
      // the Results panel posted its field again right after the run (canvas.js ends the frames first, then this
      // file's scene_field handler runs): an auto-play still inside its wait waits for that field and starts again
      if (reason === 'scene_field' && run && run.auto && performance.now() < run.deadline) waitAuto(run.deadline);
      if (reason !== 'mode' && reason !== 'field') A.prepared = null;   // stale, refused, another field or model
      const rec = A.recording;
      if (rec && rec.active) { rec.interrupted = true; if (rec.control) rec.control.stop = true; }
      resetFrame();
      syncSlider();
      syncBar();
      if (data && data.message) OS.notice(`Animation: ${data.message}`, true);
    });
  }

  start();   // index.html loads app.js (window.OS), canvas.js and video.js first
})();
