/* Photonic circuit view: a drawing of components joined port to port, the settings of what is selected, the problems
   found, and the results of a spectrum or a data link. A document of its own beside the model; it lives on the server
   (open_sol/web/circuit_api.py, one per server process), so undo, names, checks and box sizes are Python and a reload or
   a second tab shows the same circuit.
   Reading: GET /api/circuit after every edit and `circuit` event, one request at a time (refetch), only while visible.
   A finished move is drawn at once and posted; V.moved keeps nudged places until they are posted.
   Drawing: SVG in drawing units (circuit_drawing.py) under one zoom transform, rebuilt whole (tens of parts). Optical:
   round ports, solid lines; electrical: square ports, dashed lines. Names come from files: textContent only.
   Mouse: drag a palette entry or click it; drag components, port to port, the empty drawing (pan); Shift+drag selects
   an area, Shift / Ctrl+click adds; the wheel zooms; right click: a menu. Every connection can also be made in the
   Ports list below the settings, without the mouse. Keys (while the view has the focus): onKey.
   Forms: OS.forms.create over /api/circuit/form. Plots: OSPlot; a long signal comes thinned and is read again for the
   range zoomed into (circuit_results.py); the eye diagram is one image.
   Panel id 'circuit' (right area); 'Focus' gives it the window; ?view=circuit is the view alone in a tab. */
(function () {
  'use strict';

  const SVG = 'http://www.w3.org/2000/svg';
  const SOLO = new URLSearchParams(location.search).get('view') === 'circuit';
  const DRAG_PX = 4, SNAP_PX = 18;                 // a press becomes a drag; a line catches a port this near
  const LEAST_SCALE = 0.15, MOST_SCALE = 4, WHEEL_ZOOM_BASE = 1.0015;
  const NUDGE_DELAY_MS = 500, ZOOM_DELAY_MS = 200, RUN_POLL_MS = 3000;
  const PLOT_SUFFIXES = ['.pdf', '.svg', '.eps', '.png'];
  const LEVEL_WORDS = { error: 'Error', warning: 'Warning', info: 'Note' };
  const DTYPES = { float64: Float64Array, uint8: Uint8Array };

  // line drawings in the box, 36 x 24 about its centre; a component without one shows its ports only
  const GLYPHS = {
    laser: 'M-12 -7 H4 V7 H-12 Z M4 0 H17 M12 -4 L17 0 L12 4',
    pattern: 'M-16 7 H-10 V-7 H-2 V7 H4 V-7 H9 V7 H16',
    phase_modulator: 'M-18 0 H18 M-9 -6 H9 M-9 6 H9',
    mach_zehnder_modulator: 'M-18 0 H-13 C-8 0 -9 -8 -4 -8 H4 C9 -8 8 0 13 0 H18 M-13 0 C-8 0 -9 8 -4 8 H4 C9 8 8 0 13 0 M-4 -11 H4',
    ring_modulator: 'M-18 10 H18 M8 -1 A8 8 0 1 1 -8 -1 A8 8 0 1 1 8 -1 M-3 -1 H3',
    ring_modulator_add_drop: 'M-18 11 H18 M-18 -11 H18 M8 0 A8 8 0 1 1 -8 0 A8 8 0 1 1 8 0 M-3 0 H3',
    waveguide: 'M-18 -3 H18 M-18 3 H18',
    fibre: 'M-18 9 H18 M4 9 A8 8 0 1 0 -4 9 M9 9 A8 8 0 1 0 1 9',
    directional_coupler: 'M-18 -9 C-10 -9 -10 -2 -4 -2 H4 C10 -2 10 -9 18 -9 M-18 9 C-10 9 -10 2 -4 2 H4 C10 2 10 9 18 9',
    splitter: 'M-18 0 H-8 C0 0 0 -8 8 -8 H18 M-8 0 C0 0 0 8 8 8 H18',
    phase_shifter: 'M-18 0 H-8 M8 0 H18 M8 0 A8 8 0 1 1 -8 0 A8 8 0 1 1 8 0 M-4 10 L4 -10',
    attenuator: 'M-18 0 H-10 M10 0 H18 M-10 -7 H10 V7 H-10 Z M-6 10 L6 -10',
    isolator: 'M-18 0 H18 M-8 -8 L8 0 L-8 8 Z M9 -8 V8',
    reflector: 'M-18 0 H18 M-2 -10 V10 M2 -10 V10',
    ring_filter: 'M-18 10 H18 M8 -1 A8 8 0 1 1 -8 -1 A8 8 0 1 1 8 -1',
    ring_filter_add_drop: 'M-18 11 H18 M-18 -11 H18 M8 0 A8 8 0 1 1 -8 0 A8 8 0 1 1 8 0',
    receiver: 'M-18 0 H-7 M-7 -8 L7 0 L-7 8 Z M8 -8 V8 M8 0 H16',
    termination: 'M-18 0 H2 M2 -9 V9 M7 -6 V6 M12 -3 V3',
    s_parameter_file: 'M-9 -12 H4 L9 -7 V12 H-9 Z M4 -12 V-7 H9 M-5 0 H5 M-5 5 H5',
  };

  const V = {
    host: null, root: null, overlay: null, focus: false, stale: true, catalogue: null,
    view: null,                 // the last GET /api/circuit
    parts: new Map(),           // key -> {kind, item} of everything drawn; a key is keyOf(its form path)
    ports: new Map(),           // '<component>.<port>' -> {x, y, side, port, owner} with the drag in progress
    selected: new Set(),        // keys
    gone: new Set(),            // keys the last reads dropped from the selection, until the next selection
    problemsAt: new Map(),      // key -> {level, text}: the worst level, every message
    scale: 1, tx: 40, ty: 40, fit: true, frame: 0,
    gesture: null,              // the drag in progress: {kind: 'pan' | 'move' | 'area' | 'wire', ...}
    wire: null,                 // the line being drawn: {from, x, y, target}; stays after a click on a port
    moved: null, movedTimer: 0, // {instances, external_ports} of arrow key moves not posted yet
    reading: null, queued: null, pollTimer: 0,
    tab: 'problems', result: null, resultId: null, showPower: false, powers: new Map(),
    plot: null, plotKey: '', plotReply: null, plotArrays: null, plotToken: 0, zoomTimer: 0, eye: null,
    form: null, wasRunning: false,
  };

  const keyOf = (path) => JSON.stringify(path);
  const pathOf = (key) => JSON.parse(key);
  const visible = () => !!V.root && V.root.offsetParent !== null;
  const say = (text, bad) => { V.message.textContent = text || ''; V.message.classList.toggle('bad', !!bad); };
  const fail = (what, e) => OS.showError(`Photonic circuit: ${what}: ${e && e.message ? e.message : String(e)}`, e && e.traceback);
  const guarded = (fn, what) => (...args) => Promise.resolve(fn(...args)).catch((e) => fail(what, e));

  /* a request; what the server refuses (400, 404: the user's doing) throws Refused with its text alone */
  class Refused extends Error {}
  async function ask(path, body) {
    const res = await fetch(path, body === undefined ? { cache: 'no-store' }
      : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const text = await res.text();
    let reply = null;
    try { reply = JSON.parse(text); } catch (_) { /* no JSON: the text is the message */ }
    if (res.ok && reply) return reply;
    const message = (reply && reply.error) || text || res.statusText;
    throw res.status === 400 || res.status === 404 ? new Refused(message) : new Error(`HTTP ${res.status}: ${message}`);
  }
  /* show a refusal; anything else is a failure of the program and goes on */
  function refused(e) {
    if (!(e instanceof Refused)) throw e;
    say(e.message, true);
  }

  function build(node, attrs, children) {
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === 'text') node.textContent = value;
      else if (key === 'dataset') Object.assign(node.dataset, value);
      else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? '' : value);
    }
    for (const child of children.flat()) if (child !== null && child !== undefined && child !== false) node.append(child);
    return node;
  }
  const h = (tag, attrs, ...children) => build(document.createElement(tag), attrs, children);
  const s = (tag, attrs, ...children) => build(document.createElementNS(SVG, tag), attrs, children);
  const tip = (text) => (text ? s('title', { text }) : null);

  const STYLE = `
.pc-panel { display: flex; flex-direction: column; height: 100%; min-height: 0; background: var(--panel); color: var(--ink); }
.pc-overlay { position: fixed; inset: 0; z-index: 30; background: var(--bg); display: flex; flex-direction: column; }
.pc-overlay > .pc-panel { flex: 1; min-height: 0; }
.pc-bar { display: flex; gap: 6px; align-items: center; padding: 4px 6px; flex-wrap: wrap; border-bottom: 1px solid var(--rule); }
.pc-bar .grow { flex: 1; }
.pc-bar .file { font-weight: 600; padding: 0 4px; max-width: 260px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pc-message { font-size: 12px; color: var(--ink-2); padding: 0 8px; }
.pc-message:not(:empty) { padding: 3px 8px; border-bottom: 1px solid var(--rule); }
.pc-message.bad { color: var(--error); }
.pc-main { flex: 1; min-height: 0; display: flex; }
.pc-palette { flex: none; width: 158px; overflow: auto; border-right: 1px solid var(--rule); padding: 4px 6px 12px; }
.pc-palette h4 { margin: 9px 0 3px; font-size: 11px; color: var(--ink-3); font-weight: 650; }
.pc-palette button { display: block; width: 100%; text-align: left; padding: 3px 7px; margin-bottom: 2px; font-size: 12px;
  border-color: transparent; touch-action: none; }
.pc-ghost { position: fixed; z-index: 60; pointer-events: none; padding: 6px 10px; border: 1.5px dashed var(--accent); border-radius: 6px;
  background: var(--panel); color: var(--ink); font-size: 12px; opacity: 0.9; }
.pc-center { flex: 1; min-width: 0; display: flex; flex-direction: column; }
.pc-drawing { flex: 1; min-height: 60px; position: relative; overflow: hidden; background-color: var(--bg);
  background-image: radial-gradient(color-mix(in srgb, var(--ink) 16%, transparent) 1px, transparent 1.2px); }
.pc-drawing > svg { position: absolute; inset: 0; width: 100%; height: 100%; touch-action: none; user-select: none; outline: none; cursor: grab; }
.pc-drawing > svg:focus-visible { box-shadow: inset 0 0 0 1.5px color-mix(in srgb, var(--accent) 45%, transparent); }
.pc-drawing > svg.panning { cursor: grabbing; }
.pc-empty { position: absolute; left: 50%; top: 45%; transform: translate(-50%, -50%); width: min(420px, 90%); padding: 14px 18px;
  border: 1px dashed var(--rule); border-radius: 8px; background: var(--panel); color: var(--ink-2); line-height: 1.45; }
.pc-empty button { display: block; margin-top: 6px; width: 100%; text-align: left; }
.pc-settings { flex: none; width: 320px; overflow: auto; border-left: 1px solid var(--rule); padding: 8px 10px 24px; }
.pc-panel.narrow .pc-palette { width: 118px; }
.pc-panel.narrow .pc-settings { width: 236px; }
.pc-settings h4 { margin: 14px 0 4px; font-size: 0.95em; font-weight: 600; }
.pc-port { display: grid; grid-template-columns: 38% 1fr; gap: 6px; align-items: center; margin-bottom: 4px; font-size: 12px; }
.pc-port select { min-width: 0; width: 100%; font-size: 12px; }
.pc-split { flex: none; height: 5px; cursor: row-resize; background: var(--rule); touch-action: none; }
.pc-split:hover { background: var(--accent); }
.pc-bottom { flex: none; min-height: 34px; display: flex; flex-direction: column; background: var(--panel); }
.pc-tabs { display: flex; gap: 4px; align-items: center; padding: 3px 6px; border-bottom: 1px solid var(--rule); }
.pc-tabs button { padding: 2px 10px; font-size: 12px; }
.pc-tabs .state { font-size: 12px; color: var(--ink-2); padding: 0 6px; }
.pc-tabs .state.old { color: var(--warning); }
.pc-pane { flex: 1; min-height: 0; overflow: auto; }
.pc-problem { display: grid; grid-template-columns: 62px minmax(90px, 26%) 1fr; gap: 8px; width: 100%; text-align: left; border: 0;
  border-bottom: 1px solid var(--rule); border-radius: 0; background: none; padding: 4px 10px; font-size: 12px; }
.pc-problem .word { font-weight: 600; }
.pc-problem.error .word { color: var(--error); }
.pc-problem.warning .word { color: var(--warning); }
.pc-problem.info .word { color: var(--info); }
.pc-problem .place { color: var(--ink-2); overflow-wrap: anywhere; }
.pc-none { color: var(--ink-3); font-size: 12px; padding: 10px; }
.pc-results { display: flex; height: 100%; min-height: 0; }
.pc-numbers { flex: none; width: 250px; overflow: auto; padding: 4px 10px 10px; border-right: 1px solid var(--rule); font-size: 12px; }
.pc-numbers h4 { margin: 8px 0 2px; font-size: 12px; }
.pc-numbers dl { margin: 0; display: grid; grid-template-columns: 1fr auto; gap: 1px 8px; }
.pc-numbers dt { color: var(--ink-2); }
.pc-numbers dt[title] { cursor: help; }
.pc-numbers dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; }
.pc-plotside { flex: 1; min-width: 0; display: flex; flex-direction: column; }
.pc-choices { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; padding: 4px 8px; font-size: 12px; }
.pc-choices select { padding: 2px 6px; font-size: 12px; max-width: 230px; }
.pc-plot { flex: 1; min-height: 90px; position: relative; overflow: hidden; }
.pc-plot > canvas.eye { position: absolute; inset: 0; width: 100%; height: 100%; }
.pc-note { font-size: 12px; color: var(--ink-2); padding: 2px 8px 4px; }
.pc-table { max-height: 34%; overflow: auto; flex: none; }
.pc-table table { border-collapse: collapse; font-size: 12px; margin: 0 8px 6px; }
.pc-table th, .pc-table td { border-bottom: 1px solid var(--rule); padding: 2px 8px; text-align: left; font-variant-numeric: tabular-nums; }
.pc-drawing text { font: 11px ui-sans-serif, system-ui, "Segoe UI", Roboto, Arial, sans-serif; fill: var(--ink-2); }
.pc-box rect.body { fill: var(--panel); stroke: var(--ink-3); stroke-width: 1.3; }
.pc-box { cursor: move; }
.pc-box .glyph { fill: none; stroke: var(--ink-2); stroke-width: 1.5; stroke-linejoin: round; stroke-linecap: round; }
.pc-box text.name { font-size: 12px; font-weight: 600; fill: var(--ink); text-anchor: middle; }
.pc-box text.type { font-size: 10.5px; text-anchor: middle; }
.pc-box text.portname { font-size: 9.5px; }
.pc-box.warning rect.body { stroke: var(--warning); }
.pc-box.error rect.body { stroke: var(--error); }
.pc-box.selected rect.body { stroke: var(--accent); stroke-width: 2.4; fill: color-mix(in srgb, var(--accent) 9%, var(--panel)); }
.pc-port-mark { fill: var(--panel); stroke: var(--ink-2); stroke-width: 1.5; }
.pc-port-mark.used { fill: var(--ink-2); }
.pc-port-mark.missing { stroke: var(--error); }
.pc-port-mark.target { stroke: var(--accent); stroke-width: 3; }
.pc-porthit { fill: transparent; cursor: crosshair; }
.pc-porthit:hover + .pc-port-mark { stroke: var(--accent); stroke-width: 3; }
.pc-wire { cursor: pointer; }
.pc-wire .line { fill: none; stroke: var(--ink-2); stroke-width: 2.4; }
.pc-wire.electrical .line { stroke-width: 1.6; stroke-dasharray: 6 4; }
.pc-wire .hit { fill: none; stroke: transparent; stroke-width: 13; }
.pc-wire:hover .line { stroke: var(--accent); }
.pc-wire.error .line { stroke: var(--error); }
.pc-wire.selected .line { stroke: var(--accent); stroke-width: 3.6; }
.pc-wire.drawn { pointer-events: none; }
.pc-wire.drawn .line { stroke: var(--accent); }
.pc-tag { cursor: move; }
.pc-tag path.line { fill: none; stroke: var(--ink-3); stroke-width: 1.6; }
.pc-tag rect { fill: var(--panel-2); stroke: var(--ink-3); stroke-width: 1.3; }
.pc-tag text { text-anchor: middle; fill: var(--ink); }
.pc-tag.error rect { stroke: var(--error); }
.pc-tag.selected rect { stroke: var(--accent); stroke-width: 2.4; }
.pc-mark circle { fill: var(--warning); }
.pc-mark.error circle { fill: var(--error); }
.pc-mark text { font-size: 11px; font-weight: 700; fill: #fff; text-anchor: middle; }
.pc-power rect { fill: var(--panel); opacity: 0.88; }
.pc-power text { font-size: 10.5px; text-anchor: middle; fill: var(--ink); }
.pc-area { fill: color-mix(in srgb, var(--accent) 12%, transparent); stroke: var(--accent); stroke-dasharray: 4 3; pointer-events: none; }`;

  /* ================================================================================================ mount */
  const button = (text, title, run, attrs) => h('button', { type: 'button', text, title, onclick: guarded(run, text), ...attrs });

  function mount(host) {
    if (!OS.forms || !OS.forms.create) throw new Error('circuit.js: OS.forms.create is missing (forms.js must load first)');
    if (!window.OSPlot) throw new Error('circuit.js: OSPlot is missing (plot.js must load first)');
    V.host = host;
    if (!document.getElementById('circuit-css')) document.head.append(h('style', { id: 'circuit-css', text: STYLE }));
    V.form = OS.forms.create({ api: '/api/circuit/form', committed: (reply, path) => {
      const old = keyOf(path);                          // a read may have come between and dropped the old name
      if (reply.selected && (V.selected.delete(old) || V.gone.delete(old))) V.selected.add(keyOf(reply.selected));
      refetch();
    } });
    V.style = OSPlot.styleStore('curve_plot_style', (text) => say(text, true));
    V.style.on((style) => { if (V.plot) V.plot.setOptions({ style }); });

    buildBar();
    V.message = h('div', { class: 'pc-message', role: 'status' });
    V.palette = h('div', { class: 'pc-palette', 'aria-label': 'Components' });
    V.world = s('g');
    V.svg = s('svg', { tabindex: '0', role: 'group', 'aria-label': 'Drawing of the circuit' }, V.world);
    V.empty = h('div', { class: 'pc-empty', hidden: true });
    V.drawing = h('div', { class: 'pc-drawing' }, V.svg, V.empty);
    V.formHost = h('div');
    V.portsHost = h('div');
    V.manyHost = h('div', { class: 'pc-none', hidden: true });
    V.settings = h('div', { class: 'pc-settings', 'aria-label': 'Settings' }, V.manyHost, V.formHost, V.portsHost);
    buildBottom();
    V.main = h('div', { class: 'pc-main' }, V.palette, h('div', { class: 'pc-center' }, V.drawing, V.split, V.bottom), V.settings);
    V.root = h('div', { class: 'pc-panel' }, V.bar, V.message, V.main);
    host.append(V.root);

    wireDrawing();
    document.addEventListener('keydown', onKey, { capture: true });
    document.addEventListener('keydown', (event) => {   // as Compare runs: what nothing inside used leaves Focus
      if (event.key === 'Escape' && V.focus && !SOLO && !event.defaultPrevented && !event.target.closest('input, textarea, select')) setFocus(false);
    });
    new ResizeObserver(() => {
      if (!visible()) return;
      V.root.classList.toggle('narrow', V.root.clientWidth < 900);
      if (V.stale) refetch(); else schedule();
      drawEye();
    }).observe(V.root);
    window.addEventListener('beforeunload', (event) => {
      if (SOLO) { event.stopImmediatePropagation(); return; }   // the circuit and the model stay on the server
      if (V.view && V.view.dirty && !OS.leaving) { event.preventDefault(); event.returnValue = ''; }
    }, { capture: true });
    if (SOLO) { setFocus(true); document.title = 'Photonic circuit'; }
  }

  function buildBar() {
    V.fileLabel = h('span', { class: 'file' });
    V.buttons = {
      undo: button('Undo', '', () => edit('undo'), { 'data-icon': 'undo', class: 'icon-only', 'aria-label': 'Undo' }),
      redo: button('Redo', '', () => edit('redo'), { 'data-icon': 'redo', class: 'icon-only', 'aria-label': 'Redo' }),
      duplicate: button('Duplicate', 'Copy the selected components with their connections (Ctrl+D)', duplicate, { 'data-icon': 'e-duplicate' }),
      remove: button('Delete', 'Delete what is selected (Del)', removeSelected, { 'data-icon': 'clear' }),
      run: button('Calculate', 'Calculate the circuit (F8)', run, { 'data-icon': 'compute', class: 'primary' }),
      stop: button('Stop', 'Drop this calculation. It cannot be interrupted: it still runs to its end in the background, and '
                   + 'only then can a new one start.', stop, { 'data-icon': 'stop', class: 'stop', hidden: true }),
      power: button('Show power', '', () => { V.showPower = !V.showPower; draw(); toolbar(); }, { 'aria-pressed': 'false' }),
    };
    V.examplesButton = menuButton('Examples ▾', 'Open a copy of an example circuit', () => V.catalogue.examples.map((example) => (
      { label: example.title, reason: example.summary, enabled: true, run: guarded(() => openExample(example.file), 'example') })));
    V.focusButton = button('Focus', 'Give the whole window to the circuit (Esc returns).', () => setFocus(!V.focus));
    V.bar = h('div', { class: 'pc-bar' },
      h('span', { class: 'group' },
        button('New', 'New empty circuit', newCircuit, { 'data-icon': 'new' }),
        button('Open…', 'Open a circuit file (Ctrl+O)', openCircuit, { 'data-icon': 'open' }),
        button('Save', 'Save the circuit (Ctrl+S). Shift+click: save under another name (Ctrl+Shift+S)', (event) => save(event.shiftKey), { 'data-icon': 'save' })),
      V.examplesButton,
      h('span', { class: 'group' }, V.buttons.undo, V.buttons.redo),
      V.buttons.duplicate, V.buttons.remove,
      button('Arrange', 'Place all components automatically, from left to right along the light', () => arrange()),
      button('Fit', 'Show the whole drawing (the wheel zooms, dragging the empty drawing moves it)', fit),
      V.buttons.run, V.buttons.stop, V.buttons.power, V.fileLabel, h('span', { class: 'grow' }),
      SOLO ? null : V.focusButton,
      SOLO ? null : button('Open in its own tab', 'Open the circuit alone in a new browser tab (the same circuit).',
                           () => { window.open(`${location.pathname}?view=circuit`, '_blank'); }));
  }

  function menuButton(text, title, entries) {   // as results.js: a second press closes the menu
    let shown = false;
    const node = h('button', { type: 'button', text, title });
    node.addEventListener('pointerdown', () => { shown = OS.menuShownBy(node); });
    node.addEventListener('click', () => {
      if (shown) { shown = false; return; }
      if (!V.catalogue) return;
      const rect = node.getBoundingClientRect();
      OS.menu(entries(), rect.left, rect.bottom + 2, node);
    });
    return node;
  }

  function buildBottom() {
    V.tabs = { problems: button('Problems', 'What keeps the circuit from being calculated, and what looks unusual', () => showTab('problems')),
               results: button('Results', 'Numbers and plots of the last calculation', () => showTab('results')) };
    V.state = h('span', { class: 'state' });
    V.saveResult = button('Save result…', 'Write numbers, data arrays and, for a spectrum, a Touchstone file into a new folder', saveResult);
    V.problems = h('div', { class: 'pc-pane' });
    V.numbers = h('div', { class: 'pc-numbers' });
    V.plotChoice = h('select', { 'aria-label': 'Plot', title: 'What to plot', onchange: () => loadPlot() });
    V.source = h('select', { title: 'Port where the light enters', onchange: () => loadPlot() });
    V.output = h('select', { title: 'Port where the light leaves', onchange: () => loadPlot() });
    V.portChoices = h('span', {}, 'From ', V.source, ' to ', V.output);
    V.exportPlot = button('Export plot…', '', exportPlot);
    V.plotHost = h('div', { class: 'pc-plot' });
    V.plotNote = h('div', { class: 'pc-note' });
    V.plotTable = h('div', { class: 'pc-table' });
    V.results = h('div', { class: 'pc-pane', hidden: true }, h('div', { class: 'pc-results' }, V.numbers,
      h('div', { class: 'pc-plotside' }, h('div', { class: 'pc-choices' }, V.plotChoice, V.portChoices, V.exportPlot),
        V.plotHost, V.plotNote, V.plotTable)));
    V.noResults = h('div', { class: 'pc-none', hidden: true });
    V.bottom = h('div', { class: 'pc-bottom', style: 'height: 42%' },
      h('div', { class: 'pc-tabs' }, V.tabs.problems, V.tabs.results, V.state, h('span', { style: 'flex: 1' }), V.saveResult),
      V.problems, V.noResults, V.results);
    V.split = h('div', { class: 'pc-split', title: 'Drag to resize' });
    V.split.addEventListener('pointerdown', (event) => { V.split.setPointerCapture(event.pointerId); event.preventDefault(); });
    V.split.addEventListener('pointermove', (event) => {
      if (!V.split.hasPointerCapture(event.pointerId)) return;
      const rect = V.bottom.parentElement.getBoundingClientRect();
      V.bottom.style.height = `${Math.max(34, Math.min(rect.height - 80, rect.bottom - event.clientY))}px`;
      schedule();
      drawEye();
    });
  }

  function setFocus(on) {
    V.focus = on;
    if (on) {
      V.overlay = V.overlay || h('div', { class: 'pc-overlay' });
      V.overlay.append(V.root);
      document.body.append(V.overlay);
    } else if (V.overlay) {
      V.host.append(V.root);
      V.overlay.remove();
    }
    V.focusButton.textContent = on ? 'Back to the window' : 'Focus';
    V.svg.focus({ preventScroll: true });
  }

  /* ============================================================================================== reading */
  async function readCatalogue() {
    V.catalogue = await ask('/api/circuit/catalogue');
    V.palette.replaceChildren(...V.catalogue.groups.flatMap((group) => [
      h('h4', { text: group.label }), ...group.components.map(paletteEntry)]));
    V.empty.replaceChildren(
      h('div', { text: 'Click a component on the left, or drag it here. Then drag from port to port to connect. Or start from an example:' }),
      ...V.catalogue.examples.map((example) => button(example.title, example.summary, () => openExample(example.file))));
  }

  /* a promise of the view drawn by a read that starts after this call; requests in between share one read */
  function refetch() {
    if (V.queued) return V.queued;
    if (!V.reading) return startRead();
    V.queued = V.reading.then(() => { V.queued = null; return startRead(); });
    return V.queued;
  }
  function startRead() {
    V.reading = readView().catch((e) => { if (!OS.leaving) fail('the circuit could not be shown', e); })
      .finally(() => { V.reading = null; });
    return V.reading;
  }

  async function readView() {
    if (!V.catalogue) await readCatalogue();            // at the first look at the panel
    V.stale = false;
    const view = await ask('/api/circuit');
    V.view = view;
    if (V.moved) place(V.moved);
    V.parts = new Map();
    for (const item of view.instances) V.parts.set(keyOf(['instance', item.name]), { kind: 'instance', item });
    for (const item of view.connections) V.parts.set(keyOf(['connection', item.first, item.second]), { kind: 'connection', item });
    for (const item of view.external_ports) V.parts.set(keyOf(['external', item.name]), { kind: 'external', item });
    V.problemsAt = new Map();
    for (const issue of view.issues) {
      const key = keyOf(issue.form), known = V.problemsAt.get(key);
      if (known) known.text += `\n${issue.message}`;    // the issues come worst first
      else V.problemsAt.set(key, { level: issue.level, text: issue.message });
    }
    for (const key of [...V.selected]) if (!V.parts.has(key)) { V.selected.delete(key); V.gone.add(key); }
    if (V.wire && !view.instances.some((item) => item.ports.some((port) => port.reference === V.wire.from))) V.wire = null;
    V.empty.hidden = view.instances.length > 0 || view.issues.length > 0;
    clearTimeout(V.pollTimer);                          // beside the event, for a page that lost its connection
    if (view.run.state !== 'idle') V.pollTimer = setTimeout(() => { if (visible()) refetch(); }, RUN_POLL_MS);
    if (V.fit) { V.fit = false; fit(); } else draw();
    toolbar();
    renderProblems();
    showSettings();
    await showRun();
  }

  function toolbar() {
    const view = V.view;
    if (!view) return;
    const { undo, redo, duplicate: copy, remove, run: start, stop: end, power } = V.buttons;
    undo.disabled = !view.can_undo;
    undo.title = view.can_undo ? `Undo: ${view.undo_text} (Ctrl+Z)` : 'Nothing to undo';
    redo.disabled = !view.can_redo;
    redo.title = view.can_redo ? `Redo: ${view.redo_text} (Ctrl+Y)` : 'Nothing to redo';
    copy.disabled = !selectedNames('instance').length;
    remove.disabled = !V.selected.size;
    const busy = view.run.state !== 'idle';
    start.hidden = busy;
    end.hidden = !busy;
    end.disabled = view.run.state === 'stopping';
    start.disabled = !view.instances.length;
    start.textContent = `Calculate ${view.analysis_label.toLowerCase()}`;
    const shown = V.powers.size > 0 && view.result && view.result.current;
    power.disabled = !shown;
    power.title = shown ? 'Write the mean light in both directions on every connection'
      : 'Calculate the data link first: its light can then be written on the connections.';
    power.setAttribute('aria-pressed', String(V.showPower && !!shown));
    V.fileLabel.textContent = `${view.file_name}${view.dirty ? ' *' : ''}`;
    V.fileLabel.title = [view.title, view.path || 'Not saved yet', view.dirty ? 'Changed since the last save' : ''].filter(Boolean).join('\n');
  }

  /* ================================================================================================ edits */
  /* one edit of the drawing: its result, null when refused (the reason is shown). args may be a function: it is called
     once the settings being typed are committed, which can rename what it names */
  async function edit(op, args = {}) {
    await settle();
    let reply;
    try { reply = await ask('/api/circuit/edit', { op, args: typeof args === 'function' ? args() : args }); }
    catch (e) {
      refused(e);
      refetch();                                        // a move already drawn goes back
      return null;
    }
    say('');
    await refetch();
    return reply.result;
  }

  /* commit what is still open: the setting being typed, arrow key moves */
  async function settle() {
    await V.form.flush();
    await postMoved();
  }

  async function add(type, x, y) {
    const name = await edit('add', { type, x, y });
    if (name) select([keyOf(['instance', name])]);
  }

  const selectedNames = (kind) => [...V.selected].map(pathOf).filter((path) => path[0] === kind).map((path) => path[1]);

  async function duplicate() {
    if (!selectedNames('instance').length) return;
    const names = await edit('duplicate', () => ({ names: selectedNames('instance') }));
    if (Array.isArray(names)) select(names.map((name) => keyOf(['instance', name])));
  }

  async function removeSelected() {
    if (!V.selected.size) return;
    await edit('remove', () => ({ instances: selectedNames('instance'), external_ports: selectedNames('external'),
                                  connections: [...V.selected].map(pathOf).filter((path) => path[0] === 'connection').map((path) => path.slice(1)) }));
  }

  async function arrange() { if (await edit('arrange') !== null) fit(); }
  const connect = (first, second) => edit('connect', { first, second });

  async function expose(port) {
    const name = await edit('expose', { port });
    if (name) select([keyOf(['external', name])]);
  }

  /* what a move by (dx, dy) of the selection gives: the parts and the external ports hanging on them */
  function movedPlaces(dx, dy) {
    const grid = V.catalogue.grid, snap = (value) => grid * Math.round(value / grid);
    const names = new Set(selectedNames('instance')), tags = new Set(selectedNames('external'));
    const places = { instances: {}, external_ports: {} };
    for (const item of V.view.instances) if (names.has(item.name)) places.instances[item.name] = [snap(item.x + dx), snap(item.y + dy)];
    for (const item of V.view.external_ports) {
      if (tags.has(item.name) || names.has(item.port.split('.')[0])) places.external_ports[item.name] = [snap(item.x + dx), snap(item.y + dy)];
    }
    return places;
  }
  function place(places) {
    for (const [group, items] of [[places.instances, V.view.instances], [places.external_ports, V.view.external_ports]]) {
      for (const item of items) if (Object.hasOwn(group, item.name)) [item.x, item.y] = group[item.name];
    }
  }

  function nudge(dx, dy) {
    const places = movedPlaces(dx, dy);
    place(places);
    V.moved = { instances: { ...(V.moved || {}).instances, ...places.instances },
                external_ports: { ...(V.moved || {}).external_ports, ...places.external_ports } };
    draw();
    clearTimeout(V.movedTimer);
    V.movedTimer = setTimeout(guarded(async () => { await postMoved(); refetch(); }, 'move'), NUDGE_DELAY_MS);
  }
  async function postMoved() {
    clearTimeout(V.movedTimer);
    const args = V.moved;
    if (!args) return;
    V.moved = null;
    try { await ask('/api/circuit/edit', { op: 'move', args }); }
    catch (e) { refused(e); }
  }

  /* ================================================================================================ files */
  async function mayDiscard() {
    await settle();
    if (!(await ask('/api/circuit/unsaved')).dirty) return true;
    const answer = await OS.choose('Unsaved changes', 'The photonic circuit has unsaved changes. Save them first?',
                                   [['save', 'Save', true], ['discard', 'Discard'], ['cancel', 'Cancel']]);
    return answer === 'save' ? save(false) : answer === 'discard';
  }

  async function file(op, path, failure) {
    let reply;
    try { reply = await ask('/api/circuit/file', { op, path }); }
    catch (e) {
      if (!(e instanceof Refused)) throw e;
      await OS.alert(failure, e.message);
      return false;
    }
    say(reply.note);
    if (op !== 'save') { V.selected.clear(); V.gone.clear(); V.wire = null; V.fit = true; }
    await refetch();
    return true;
  }

  async function newCircuit() { if (await mayDiscard()) await file('new', null, 'New circuit failed'); }
  async function openExample(name) { if (await mayDiscard()) await file('example', name, 'Open failed'); }

  const folderOf = (path) => (path ? path.replace(/[\\/][^\\/]*$/, '') || '/' : null);

  async function openCircuit() {
    if (!await mayDiscard()) return;
    const path = await OS.fileDialog({ mode: 'open', title: 'Open circuit', kind: 'model', filter: ['.json'],
                                       startDir: folderOf(V.view && V.view.path) });
    if (path !== null) await file('open', path, 'Open failed');
  }

  async function save(asNew) {
    await settle();
    const view = await ask('/api/circuit');
    let path = null;
    if (asNew || !view.path) {
      path = await OS.fileDialog({ mode: 'save', title: 'Save circuit', kind: 'model', filter: ['.json'],
                                   initialName: view.path ? view.file_name : 'circuit.json', startDir: folderOf(view.path) });
      if (path === null) return false;
    }
    return file('save', path, 'Save failed');
  }

  /* ============================================================================================== drawing */
  const toWorld = (event) => {
    const rect = V.svg.getBoundingClientRect();
    return { x: (event.clientX - rect.left - V.tx) / V.scale, y: (event.clientY - rect.top - V.ty) / V.scale };
  };

  function schedule() {
    if (!V.frame) V.frame = requestAnimationFrame(() => { V.frame = 0; draw(); });
  }

  function fit() {
    if (!V.view) return;
    const rect = V.svg.getBoundingClientRect();
    const xs = [], ys = [];
    for (const item of V.view.instances) { xs.push(item.x, item.x + item.w); ys.push(item.y, item.y + item.h + 30); }
    for (const item of V.view.external_ports) {
      const [ox, oy] = V.catalogue.sides[item.side];
      xs.push(item.x, item.x + 80 * ox); ys.push(item.y - 12, item.y + 12 + 20 * oy);
    }
    if (rect.width < 10 || rect.height < 10) { V.fit = true; return; }   // hidden: at the next read
    if (!xs.length) { V.scale = 1; V.tx = V.ty = 40; draw(); return; }
    const x0 = Math.min(...xs), y0 = Math.min(...ys), w = Math.max(...xs) - x0, hgt = Math.max(...ys) - y0;
    V.scale = Math.max(LEAST_SCALE, Math.min(1.4, (rect.width - 50) / w, (rect.height - 50) / hgt));
    V.tx = (rect.width - w * V.scale) / 2 - x0 * V.scale;
    V.ty = (rect.height - hgt * V.scale) / 2 - y0 * V.scale;
    draw();
  }

  const curve = (a, outA, b, outB) => {   // leaves each end along its side
    const reach = Math.max(24, Math.min(160, 0.45 * Math.hypot(b.x - a.x, b.y - a.y)));
    const c = { x: a.x + reach * outA[0], y: a.y + reach * outA[1] }, d = { x: b.x + reach * outB[0], y: b.y + reach * outB[1] };
    return { path: `M${a.x} ${a.y} C${c.x} ${c.y} ${d.x} ${d.y} ${b.x} ${b.y}`,
             middle: { x: (a.x + 3 * c.x + 3 * d.x + b.x) / 8, y: (a.y + 3 * c.y + 3 * d.y + b.y) / 8 } };
  };

  function problemMark(problem, x, y) {
    if (!problem || problem.level === 'info') return null;
    return s('g', { class: `pc-mark ${problem.level}`, transform: `translate(${x} ${y})` }, tip(problem.text),
             s('circle', { r: 8 }), s('text', { y: 4, text: '!' }));
  }

  function draw() {
    if (!V.view || !V.catalogue) return;
    const pitch = 2 * V.catalogue.grid * V.scale;
    V.drawing.style.backgroundSize = `${pitch}px ${pitch}px`;
    V.drawing.style.backgroundPosition = `${V.tx - pitch / 2}px ${V.ty - pitch / 2}px`;
    V.world.setAttribute('transform', `translate(${V.tx} ${V.ty}) scale(${V.scale})`);
    const drag = V.gesture && V.gesture.kind === 'move' ? V.gesture.places : { instances: {}, external_ports: {} };
    const at = (item, group) => (Object.hasOwn(group, item.name) ? group[item.name] : [item.x, item.y]);
    V.ports = new Map();
    const boxes = V.view.instances.map((item) => drawBox(item, at(item, drag.instances)));
    const wires = V.view.connections.map(drawWire);
    const tags = V.view.external_ports.map((item) => drawTag(item, at(item, drag.external_ports)));
    const over = [];
    if (V.wire) {
      const from = V.ports.get(V.wire.from), to = V.wire.target ? V.ports.get(V.wire.target) : V.wire;
      const out = V.catalogue.sides[from.side];
      const line = curve(from, out, to, V.wire.target ? V.catalogue.sides[to.side] : [-out[0], -out[1]]);
      over.push(s('g', { class: `pc-wire drawn ${from.port.kind}` }, s('path', { class: 'line', d: line.path })));
    }
    if (V.gesture && V.gesture.kind === 'area' && V.gesture.to) {
      const { from, to } = V.gesture;
      over.push(s('rect', { class: 'pc-area', x: Math.min(from.x, to.x), y: Math.min(from.y, to.y),
                            width: Math.abs(to.x - from.x), height: Math.abs(to.y - from.y) }));
    }
    const powers = V.showPower && V.view.result && V.view.result.current ? V.view.connections.map(drawPower) : [];
    V.world.replaceChildren(...[...wires, ...tags, ...boxes, ...powers, ...over].filter(Boolean));
  }

  const classes = (base, key) => {
    const problem = V.problemsAt.get(key);
    return `${base}${problem ? ` ${problem.level}` : ''}${V.selected.has(key) ? ' selected' : ''}`;
  };

  function drawBox(item, [x, y]) {
    const key = keyOf(['instance', item.name]);
    const inside = { left: ['start', 9, 3], right: ['end', -9, 3], top: ['middle', 0, 15], bottom: ['middle', 0, -8] };
    const ports = item.ports.flatMap((port) => {
      const [anchor, dx, dy] = inside[port.side];
      V.ports.set(port.reference, { x: x + port.dx, y: y + port.dy, side: port.side, port, owner: item });
      const kind = `pc-port-mark${port.used ? ' used' : ''}${port.missing ? ' missing' : ''}${V.wire && V.wire.target === port.reference ? ' target' : ''}`;
      const help = [`${port.label} (${port.kind === 'electrical' ? 'voltage' : 'light'})`, port.tip,
                    port.used ? '' : 'Drag to another port to connect. Right-click for more.'].filter(Boolean).join('\n');
      return [s('text', { class: 'portname', x: port.dx + dx, y: port.dy + dy, 'text-anchor': anchor, text: port.label }),
              s('circle', { class: 'pc-porthit', cx: port.dx, cy: port.dy, r: 11, dataset: { port: port.reference } }, tip(help)),
              port.kind === 'electrical'
                ? s('rect', { class: kind, x: port.dx - 4.5, y: port.dy - 4.5, width: 9, height: 9, 'pointer-events': 'none' })
                : s('circle', { class: kind, cx: port.dx, cy: port.dy, r: 5, 'pointer-events': 'none' })];
    });
    const on = (side) => item.ports.some((port) => port.side === side);
    const long = !on('left') && item.ports.some((port) => port.side === 'right' && port.label.length > 8);   // room for its label
    const middle = `translate(${long ? 28 : item.w / 2} ${item.h / 2 + (on('top') ? 6 : 0)})`;
    return s('g', { class: classes('pc-box', key), transform: `translate(${x} ${y})`, dataset: { key } },
      s('rect', { class: 'body', width: item.w, height: item.h, rx: 7 }, tip(`${item.name}: ${item.label}`)),
      GLYPHS[item.type] ? s('path', { class: 'glyph', d: GLYPHS[item.type], transform: middle, 'pointer-events': 'none' }) : null,
      s('text', { class: 'name', x: item.w / 2, y: item.h + 14, text: item.name }),
      item.label.toLowerCase() === item.name.replace(/_\d+$/, '').replaceAll('_', ' ') ? null
        : s('text', { class: 'type', x: item.w / 2, y: item.h + 27, text: item.label }),
      ...ports, problemMark(V.problemsAt.get(key), item.w - 2, 2));
  }

  function wireCurve(item) {
    const a = V.ports.get(item.first), b = V.ports.get(item.second);
    return a && b ? curve(a, V.catalogue.sides[a.side], b, V.catalogue.sides[b.side]) : null;
  }

  function drawWire(item) {   // an end that does not exist: only the problem list and Delete there reach it
    const line = wireCurve(item);
    if (!line) return null;
    const key = keyOf(['connection', item.first, item.second]);
    return s('g', { class: classes(`pc-wire ${item.kind}`, key), dataset: { key } }, tip(`${item.first} to ${item.second}`),
             s('path', { class: 'hit', d: line.path }), s('path', { class: 'line', d: line.path }),
             problemMark(V.problemsAt.get(key), line.middle.x, line.middle.y));
  }

  function drawPower(item) {
    const power = V.powers.get(`${item.first} ${item.second}`), line = wireCurve(item);
    if (!power || !line) return null;
    const a = V.ports.get(item.first), b = V.ports.get(item.second), { x, y } = line.middle;
    const level = Math.abs(b.x - a.x) >= Math.abs(b.y - a.y), along = level ? b.x >= a.x : b.y >= a.y;
    const arrows = level ? ['→', '←'] : ['↓', '↑'];
    if (!along) arrows.reverse();
    return s('g', { class: 'pc-power', transform: `translate(${x} ${y})` }, tip(power.tip),
             s('rect', { x: -38, y: -16, width: 76, height: 31, rx: 4 }),
             s('text', { y: -4, text: `${arrows[0]} ${power.forward}` }), s('text', { y: 10, text: `${arrows[1]} ${power.backward}` }));
  }

  function drawTag(item, [x, y]) {
    const key = keyOf(['external', item.name]), port = V.ports.get(item.port), [ox, oy] = V.catalogue.sides[item.side];
    const width = Math.max(34, 7 * item.name.length + 14), left = x + (ox - 1) * width / 2, top = y + (oy - 1) * 10;
    const line = port ? curve(port, V.catalogue.sides[port.side], { x, y }, [-ox, -oy]) : null;
    return s('g', { class: classes('pc-tag', key), dataset: { key } }, tip(`External port ${item.name}`),
             line ? s('path', { class: 'line', d: line.path }) : null,
             s('rect', { x: left, y: top, width, height: 20, rx: 10 }),
             s('text', { x: left + width / 2, y: top + 14, text: item.name }),
             problemMark(V.problemsAt.get(key), left + width - 2, top));
  }

  /* ============================================================================================ selection */
  function select(keys) {
    V.selected = new Set(keys);
    V.gone.clear();
    draw();
    toolbar();
    showSettings();
  }

  function showSettings() {
    const many = V.selected.size > 1, [key] = V.selected;
    V.manyHost.hidden = !many;
    V.formHost.hidden = many;
    V.portsHost.hidden = many;
    if (many) { V.manyHost.textContent = `${V.selected.size} parts selected. Drag to move them together, or duplicate or delete them.`; return; }
    V.form.render(V.formHost, key ? pathOf(key) : ['circuit'], { version: V.view.revision });
    const part = key ? V.parts.get(key) : null;
    const text = part && part.kind === 'instance' ? JSON.stringify([
      part.item.ports, V.view.connections, V.view.external_ports.map((port) => [port.name, port.port]),
      V.view.instances.map((item) => [item.name, item.ports.length])]) : '';
    if (V.portsHost.dataset.shown === `${key}${text}`) return;   // a list in use is not replaced under the user
    V.portsHost.dataset.shown = `${key}${text}`;
    V.portsHost.replaceChildren(...(text && part.item.ports.length ? [h('h4', { text: 'Ports' }), ...part.item.ports.map(portRow)] : []));
  }

  /* one port as a list: what it is joined to, or what it can be joined to (the way to connect without a mouse) */
  function portRow(port) {
    const voltage = port.kind === 'electrical', source = voltage && port.direction === 'output';
    const joined = V.view.connections.filter((item) => item.first === port.reference || item.second === port.reference);
    const external = V.view.external_ports.find((item) => item.port === port.reference);
    const choices = new Map();   // option value -> what it does
    const option = (text, act) => { const value = String(choices.size); choices.set(value, act); return h('option', { value, text }); };
    const options = [option(joined.length ? joined.map((item) => portWords(item.first === port.reference ? item.second : item.first)).join('; ')
                                          : external ? `External port ${external.name}` : 'Not connected', () => {})];
    for (const item of joined) {
      options.push(option(`Disconnect ${portWords(item.first === port.reference ? item.second : item.first)}`,
                          () => edit('remove', { instances: [], connections: [[item.first, item.second]], external_ports: [] })));
    }
    if (external) options.push(option('Remove the external port', () => edit('remove', { instances: [], connections: [], external_ports: [external.name] })));
    if (!port.missing && ((!joined.length && !external) || source)) {
      if (!voltage) options.push(option('Make it an external port', () => expose(port.reference)));
      for (const item of V.view.instances) {
        for (const other of item.ports) {
          const fits = other.reference !== port.reference && !other.missing && other.kind === port.kind
            && (voltage ? other.direction !== port.direction && (!other.used || other.direction === 'output') : !other.used);
          if (fits) options.push(option(`Connect to ${portWords(other.reference)}`, () => connect(port.reference, other.reference)));
        }
      }
    }
    const list = h('select', { disabled: choices.size < 2, 'aria-label': `Port ${port.label}`,
                               onchange: guarded(async () => { const act = choices.get(list.value); list.value = '0'; await act(); }, 'connection') },
                   ...options);
    return h('div', { class: 'pc-port' }, h('span', { text: port.label, title: port.tip }), list);
  }

  const portWords = (reference) => {
    const known = V.ports.get(reference);
    return known ? `${known.owner.name}, ${known.port.label}` : reference;
  };

  /* ================================================================================================ mouse */
  function paletteEntry(component) {
    let from = null, ghost = null, dragged = false;
    const clear = () => { if (ghost) ghost.remove(); from = ghost = null; };
    const node = h('button', { type: 'button', text: component.label, title: `${component.summary}\n\nClick, or drag into the drawing.`,
                               onclick: guarded(async () => {
      if (dragged) { dragged = false; return; }
      const rect = V.svg.getBoundingClientRect();
      const middle = toWorld({ clientX: rect.left + rect.width / 2, clientY: rect.top + rect.height / 2 });
      await add(component.name, middle.x - 60, middle.y - 30);
    }, 'component not added') });
    node.addEventListener('pointerdown', (event) => {
      dragged = false;
      if (event.button === 0) { from = [event.clientX, event.clientY]; node.setPointerCapture(event.pointerId); }
    });
    node.addEventListener('pointermove', (event) => {
      if (!from) return;
      if (!ghost && Math.hypot(event.clientX - from[0], event.clientY - from[1]) < DRAG_PX) return;
      if (!ghost) { ghost = h('div', { class: 'pc-ghost', text: component.label }); document.body.append(ghost); dragged = true; }
      ghost.style.left = `${event.clientX - 40}px`;
      ghost.style.top = `${event.clientY - 16}px`;
    });
    node.addEventListener('pointerup', guarded(async (event) => {
      const drop = ghost !== null, rect = V.svg.getBoundingClientRect(), at = toWorld(event);
      clear();
      if (drop && event.clientX > rect.left && event.clientX < rect.right && event.clientY > rect.top && event.clientY < rect.bottom) {
        await add(component.name, at.x - 60, at.y - 30);
      }
    }, 'component not added'));
    node.addEventListener('pointercancel', clear);
    return node;
  }

  function nearestPort(point, except) {
    let best = null, distance = SNAP_PX / Math.max(V.scale, 0.4);
    for (const [reference, port] of V.ports) {
      const d = Math.hypot(port.x - point.x, port.y - point.y);
      if (reference !== except && d < distance) { best = reference; distance = d; }
    }
    return best;
  }

  function wireDrawing() {
    const svg = V.svg;
    svg.addEventListener('wheel', (event) => {
      event.preventDefault();
      const rect = svg.getBoundingClientRect(), px = event.clientX - rect.left, py = event.clientY - rect.top;
      const lines = event.deltaMode === 1 ? 16 : 1;
      const next = Math.max(LEAST_SCALE, Math.min(MOST_SCALE, V.scale * WHEEL_ZOOM_BASE ** (-event.deltaY * lines)));
      V.tx = px - (px - V.tx) * next / V.scale;
      V.ty = py - (py - V.ty) * next / V.scale;
      V.scale = next;
      schedule();
    }, { passive: false });

    svg.addEventListener('pointerdown', (event) => {
      if (!V.view || V.gesture) return;
      svg.focus({ preventScroll: true });               // first: it commits a setting being typed under its old path
      const at = toWorld(event), port = event.target.closest('[data-port]'), part = event.target.closest('[data-key]');
      const start = { x: event.clientX, y: event.clientY, id: event.pointerId };
      if (V.wire && event.button === 0) {               // the second click of a line begun with a click
        const target = nearestPort(at, V.wire.from), from = V.wire.from;
        V.wire = null;
        draw();
        if (target) guarded(connect, 'connection')(from, target);
        return;
      }
      if (event.button === 1 || (event.button === 0 && !port && !part && !event.shiftKey)) {
        if (event.button === 1) event.preventDefault();
        V.gesture = { kind: 'pan', start, tx: V.tx, ty: V.ty, still: true, empty: event.button === 0 };
      } else if (event.button !== 0) {
        return;
      } else if (port) {
        V.wire = { from: port.dataset.port, ...at, target: null };
        V.gesture = { kind: 'wire', start, still: true };
      } else if (part) {
        const key = part.dataset.key, more = event.shiftKey || event.ctrlKey || event.metaKey;
        if (more) {
          const keys = new Set(V.selected);
          if (!keys.delete(key)) keys.add(key);
          select(keys);
          return;
        }
        const alone = V.selected.has(key);              // on several: a plain click without a drag keeps this one
        if (!alone) select([key]);
        V.gesture = { kind: 'move', start, still: true, places: { instances: {}, external_ports: {} }, key: alone ? key : null };
      } else {
        V.gesture = { kind: 'area', start, still: true, from: at, to: null, keys: [...V.selected] };
      }
      svg.setPointerCapture(event.pointerId);
    });

    svg.addEventListener('pointermove', (event) => {
      const gesture = V.gesture, at = toWorld(event);
      if (V.wire) Object.assign(V.wire, at, { target: nearestPort(at, V.wire.from) });
      if (!gesture) { if (V.wire) schedule(); return; }
      if (event.pointerId !== gesture.start.id) return;
      const dx = event.clientX - gesture.start.x, dy = event.clientY - gesture.start.y;
      if (gesture.still && Math.hypot(dx, dy) < DRAG_PX) return;
      gesture.still = false;
      if (gesture.kind === 'pan') { V.tx = gesture.tx + dx; V.ty = gesture.ty + dy; svg.classList.add('panning'); }
      if (gesture.kind === 'move') gesture.places = movedPlaces(dx / V.scale, dy / V.scale);
      if (gesture.kind === 'area') gesture.to = at;
      schedule();
    });

    svg.addEventListener('pointerup', (event) => {
      const gesture = V.gesture;
      if (!gesture || event.pointerId !== gesture.start.id) return;
      V.gesture = null;
      svg.classList.remove('panning');
      if (gesture.kind === 'pan' && gesture.still && gesture.empty) {
        select([]);
      } else if (gesture.kind === 'move') {
        if (gesture.still) { if (gesture.key && V.selected.size > 1) select([gesture.key]); return; }
        const places = gesture.places;
        place(places);
        draw();
        if (Object.keys(places.instances).length + Object.keys(places.external_ports).length) guarded(edit, 'move')('move', places);
      } else if (gesture.kind === 'area') {
        if (gesture.to) select([...gesture.keys, ...within(gesture.from, gesture.to)]); else draw();
      } else if (gesture.kind === 'wire' && !gesture.still) {
        const { from, target } = V.wire || {};
        V.wire = null;
        draw();
        if (target) guarded(connect, 'connection')(from, target);
      }                                                 // a click on a port: the line follows the pointer until the next
    });

    svg.addEventListener('pointercancel', () => { V.gesture = null; V.wire = null; svg.classList.remove('panning'); draw(); });
    svg.addEventListener('dblclick', (event) => {
      const under = document.elementFromPoint(event.clientX, event.clientY);   // the event's target was drawn anew
      const part = under && under.closest('[data-key]');
      if (part && !under.closest('[data-port]') && pathOf(part.dataset.key)[0] !== 'connection') V.form.focusField('name');
    });
    svg.addEventListener('contextmenu', (event) => {
      event.preventDefault();
      if (!V.view) return;
      const port = event.target.closest('[data-port]'), part = event.target.closest('[data-key]');
      V.wire = null;
      if (part && !V.selected.has(part.dataset.key)) select([part.dataset.key]); else draw();
      OS.menu(menuEntries(port ? port.dataset.port : null, part), event.clientX, event.clientY);
    });
  }

  function menuEntries(reference, part) {
    const entry = (label, act, enabled = true, key = '') => ({ label, enabled, key, run: guarded(act, label) });
    const entries = [];
    if (reference) {
      const { port } = V.ports.get(reference), external = V.view.external_ports.find((item) => item.port === reference);
      if (external) entries.push(entry('Remove the external port', () => edit('remove', { instances: [], connections: [], external_ports: [external.name] })));
      else if (port.kind === 'optical') entries.push(entry('Make it an external port', () => expose(reference), !port.used && !port.missing));
      entries.push({ separator: true });
    }
    if (part) {
      entries.push(entry('Rename', () => V.form.focusField('name'), V.selected.size === 1 && pathOf(part.dataset.key)[0] !== 'connection'),
                   entry('Duplicate', duplicate, selectedNames('instance').length > 0, 'Ctrl+D'),
                   entry('Delete', removeSelected, true, 'Del'));
    } else {
      entries.push(entry('Select all', selectAll, V.parts.size > 0, 'Ctrl+A'), entry('Arrange', arrange, V.view.instances.length > 0), entry('Fit', fit));
    }
    return entries;
  }

  const selectAll = () => select(V.parts.keys());

  function within(a, b) {   // components and external ports with their middle in the area
    const inside = (x, y) => x >= Math.min(a.x, b.x) && x <= Math.max(a.x, b.x) && y >= Math.min(a.y, b.y) && y <= Math.max(a.y, b.y);
    return [...V.view.instances.filter((item) => inside(item.x + item.w / 2, item.y + item.h / 2)).map((item) => keyOf(['instance', item.name])),
            ...V.view.external_ports.filter((item) => inside(item.x, item.y)).map((item) => keyOf(['external', item.name]))];
  }

  /* ================================================================================================= keys */
  /* The page's own shortcuts mean the model; while this view has the focus they mean the circuit, so its keys are taken
     before they reach the page. In a text field only the file and Calculate keys. */
  function onKey(event) {
    if (!V.view || !visible() || !(V.focus || V.root.contains(document.activeElement))) return;
    if (!document.getElementById('modal').hidden || document.querySelector('.menu-root')) return;
    const mod = event.ctrlKey || event.metaKey, letter = event.key.length === 1 ? event.key.toLowerCase() : event.key;
    const typing = event.target.closest && event.target.closest('input, textarea, select, [contenteditable]');
    const act = (fn, what) => { event.preventDefault(); event.stopPropagation(); if (fn) guarded(fn, what)(); };
    if (event.altKey) return;
    if (mod && letter === 's') return act(() => save(event.shiftKey), 'Save');
    if (mod && letter === 'o') return act(openCircuit, 'Open');
    if (!mod && event.key === 'F8') return act(() => { if (V.view.run.state === 'idle') return run(); return null; }, 'Calculate');
    if (!mod && event.key === 'F7') return act(null);   // Build belongs to the model
    if (typing) return;
    if (mod) {
      if (letter === 'z' && !event.shiftKey) return act(() => (V.view.can_undo || V.moved ? edit('undo') : null), 'Undo');
      if (letter === 'y' || letter === 'z') return act(() => (V.view.can_redo ? edit('redo') : null), 'Redo');
      if (letter === 'd') return act(duplicate, 'Duplicate');
      if (letter === 'a') return act(selectAll, 'Select all');
      return;
    }
    if (event.key === 'Escape' && (V.wire || V.selected.size)) { V.wire = null; return act(() => select([]), 'Select'); }
    if (event.key === 'Delete' || event.key === 'Backspace') return act(removeSelected, 'Delete');
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (step && document.activeElement === V.svg && V.selected.size) {
      const size = V.catalogue.grid * (event.shiftKey ? 5 : 1);
      act(() => nudge(size * step[0], size * step[1]), 'Move');
    }
  }

  /* ============================================================================================= problems */
  function showTab(tab) {
    V.tab = tab;
    for (const [name, node] of Object.entries(V.tabs)) node.setAttribute('aria-pressed', String(name === tab));
    const has = V.result !== null;
    V.problems.hidden = tab !== 'problems';
    V.results.hidden = tab !== 'results' || !has;
    V.noResults.hidden = tab !== 'results' || has;
    V.saveResult.hidden = tab !== 'results' || !has;
    drawEye();
  }

  function renderProblems() {
    const issues = V.view.issues, serious = issues.filter((issue) => issue.level !== 'info').length;
    V.tabs.problems.textContent = serious ? `Problems (${serious})` : 'Problems';
    V.problems.replaceChildren(...(issues.length ? issues.map((issue) => h('button', {
      type: 'button', class: `pc-problem ${issue.level}`, title: 'Show it', onclick: guarded(() => showProblem(issue), 'problem') },
      h('span', { class: 'word', text: LEVEL_WORDS[issue.level] }), h('span', { class: 'place', text: issue.place }), h('span', { text: issue.message })))
      : [h('div', { class: 'pc-none', text: V.view.instances.length ? 'No problems. The circuit can be calculated.' : 'The circuit is empty.' })]));
  }

  async function showProblem(issue) {
    const key = keyOf(issue.form);
    select(V.parts.has(key) ? [key] : []);
    if (V.parts.has(key)) bringIntoView(key);
    if (issue.key) await V.form.focusField(issue.key);
  }

  function bringIntoView(key) {
    const { kind, item } = V.parts.get(key), rect = V.svg.getBoundingClientRect();
    const line = kind === 'connection' ? wireCurve(item) : null;
    if (kind === 'connection' && !line) return;
    const x = (line ? line.middle.x : item.x + (item.w || 0) / 2) * V.scale + V.tx;
    const y = (line ? line.middle.y : item.y + (item.h || 0) / 2) * V.scale + V.ty;
    if (x > 30 && x < rect.width - 30 && y > 30 && y < rect.height - 30) return;
    V.tx += rect.width / 2 - x;
    V.ty += rect.height / 2 - y;
    draw();
  }

  /* ======================================================================================= runs, results */
  async function run() {
    await settle();
    try { await ask('/api/circuit/run', {}); }
    catch (e) {
      refused(e);
      showTab('problems');
      return;
    }
    say('');
    V.wasRunning = true;                                // it may end before the next read
    await refetch();
  }

  async function stop() {
    try { await ask('/api/circuit/stop', {}); }
    catch (e) { refused(e); }   // it had just ended
    await refetch();
  }

  /* the run line, and the result when it is another one than shown */
  async function showRun() {
    const { run: state, result } = V.view, busy = state.state === 'running';
    const failed = V.wasRunning && state.state === 'idle' && !(result && result.current);   // the reason is in the list
    V.wasRunning = busy;
    const old = result && !result.current;
    V.state.textContent = state.text || (result ? old ? `${result.title}: the circuit has changed since. Calculate again.`
      : `${result.title}, calculated in ${result.seconds}` : '');
    V.state.classList.toggle('old', !state.text && !!old);
    V.noResults.textContent = busy ? 'Calculating…' : 'Nothing calculated yet. Press Calculate.';
    const id = result ? result.id : null;
    if (id !== V.resultId) {
      V.resultId = id;
      V.result = null;
      V.powers = new Map();
      dropPlot();
      if (id !== null) {
        let summary;
        try { summary = await ask(`/api/circuit/result?id=${id}`); }
        catch (e) {
          if (!(e instanceof Refused)) throw e;
          V.resultId = null;                            // another one replaced it meanwhile
          refetch();
          return;
        }
        V.result = summary;
        V.powers = new Map(summary.powers.map((power) => [`${power.first} ${power.second}`, power]));
        toolbar();
        if (V.showPower) draw();
        showTab('results');
        fillResults();
        return;
      }
    }
    showTab(failed ? 'problems' : V.tab);
  }

  function fillResults() {
    const { groups, views, ports } = V.result, kept = V.plotChoice.value;
    V.numbers.hidden = !groups.length;
    V.numbers.replaceChildren(...groups.flatMap((group) => [h('h4', { text: group.title }), h('dl', {}, ...group.rows.flatMap((row) => [
      h('dt', { text: row.label, title: row.tip }), h('dd', { text: row.value })]))]));
    const byGroup = new Map();
    for (const view of views) byGroup.set(view.group, [...(byGroup.get(view.group) || []), h('option', { value: view.key, text: view.label })]);
    V.plotChoice.replaceChildren(...[...byGroup].map(([group, options]) => (group ? h('optgroup', { label: group }, ...options) : options)).flat());
    if (views.some((view) => view.key === kept)) V.plotChoice.value = kept;
    V.plotChoice.hidden = views.length < 2;
    V.portChoices.hidden = !ports.length;
    for (const [list, all] of [[V.source, 'every port'], [V.output, 'every port']]) {
      const before = list.value, first = list === V.source && ports.length > 1;
      list.replaceChildren(h('option', { value: '', text: all }), ...ports.map((name) => h('option', { value: name, text: name })));
      list.value = ports.includes(before) ? before : first ? ports[0] : '';
    }
    if (views.length) loadPlot();
    else V.plotNote.textContent = 'This circuit has no receiver, external port or bit pattern to plot.';
  }

  /* ================================================================================================ plots */
  class ArrayEvicted extends Error {}
  async function fetchArray(ref) {
    const res = await fetch(`/array/${ref.$array}`, { cache: 'no-store' });
    if (res.status === 404) throw new ArrayEvicted('evicted');
    if (!res.ok) throw new Error(`array ${ref.$array}: HTTP ${res.status} ${res.statusText}`);
    const type = DTYPES[ref.dtype];
    if (!type) throw new Error(`circuit.js: array of ${ref.dtype}`);
    return new type(await res.arrayBuffer());
  }

  async function readPlot(request) {   // arrays dropped before they were read: the reply is asked for once more
    for (let attempt = 0; ; attempt++) {
      const reply = await ask('/api/circuit/plot', request);
      try {
        if (reply.image) reply.image.pixels = await fetchArray(reply.image.data);
        else {
          reply.series = await Promise.all(reply.series.map(async (item) => {
            const [x, y] = await Promise.all([fetchArray(item.x), fetchArray(item.y)]);
            return { ...item, x, y };
          }));
        }
        return reply;
      } catch (e) { if (!(e instanceof ArrayEvicted) || attempt > 0) throw e; }
    }
  }

  function dropPlot() {
    clearTimeout(V.zoomTimer);
    V.plotToken += 1;
    if (V.plot) V.plot.destroy();
    V.plot = V.plotReply = V.eye = null;
    V.plotHost.replaceChildren();
    V.plotNote.textContent = '';
    V.plotTable.replaceChildren();
  }

  /* the chosen plot; range: [lowest, highest] x now shown, only for the same plot read again */
  async function loadPlot(range = null) {
    const request = { id: V.resultId, key: V.plotChoice.value, source: V.source.value, output: V.output.value, window: range };
    if (!range) dropPlot();
    const token = ++V.plotToken;
    let reply;
    try {
      [reply] = await Promise.all([readPlot(request), V.style.load()]);
    } catch (e) {
      if (token !== V.plotToken) return;
      if (e instanceof Refused) V.plotNote.textContent = e.message; else fail('plot not read', e);
      return;
    }
    if (token !== V.plotToken) return;
    V.plotReply = reply;
    V.exportPlot.disabled = !!reply.image;
    V.exportPlot.title = reply.image ? 'Right-click the diagram to save it as a picture. Save result… keeps its data.'
      : 'Save this plot as it looks here';
    if (reply.image) { showEye(reply); return; }
    const series = reply.series.map(({ name, label, x, y, color }) => ({ name, label: label || reply.ylabel, x, y, color }));
    if (V.plot) { V.plot.setSeries(series); return; }
    V.plotNote.textContent = reply.note;
    V.plotTable.replaceChildren(...(reply.table && reply.table.rows.length ? [tableOf(reply.table)] : []));
    const plot = V.plot = OSPlot.create(V.plotHost, {
      xlabel: reply.xlabel, xunit: reply.xunit, ylabel: reply.ylabel, yunit: reply.yunit, ylog: reply.ylog,
      legend: series.length > 1, style: V.style.style });
    plot.setSeries(series);
    if (reply.start) plot.setXRange(reply.start);
    plot.on('xrange', (shown) => {
      if (!V.plotReply.thinned) return;
      clearTimeout(V.zoomTimer);
      const x = V.plotReply.series[0].x;                // null: the whole curve again (its ends are always sent)
      V.zoomTimer = setTimeout(() => { if (V.plot === plot) loadPlot(shown || [x[0], x[x.length - 1]]); }, ZOOM_DELAY_MS);
    });
  }

  const tableOf = (table) => h('table', {}, h('tr', {}, table.columns.map((text) => h('th', { text }))),
                               ...table.rows.map((row) => h('tr', {}, row.map((text) => h('td', { text })))));

  function showEye(reply) {
    V.plotNote.textContent = reply.note;
    const { pixels, data } = reply.image, [nx, ny] = data.shape;
    const probe = h('canvas', { width: 1, height: 1 }).getContext('2d');
    probe.fillStyle = getComputedStyle(V.root).getPropertyValue('--accent').trim();
    probe.fillRect(0, 0, 1, 1);
    const [r, g, b] = probe.getImageData(0, 0, 1, 1).data;
    const picture = new ImageData(nx, ny);
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const value = pixels[i * ny + j], at = 4 * ((ny - 1 - j) * nx + i);
        picture.data.set([r, g, b, value ? 40 + Math.round(215 * value / 255) : 0], at);
      }
    }
    const tile = h('canvas', { width: nx, height: ny });
    tile.getContext('2d').putImageData(picture, 0, 0);
    V.eye = { image: reply.image, tile, canvas: h('canvas', { class: 'eye', role: 'img', 'aria-label': 'Eye diagram' }) };
    V.plotHost.replaceChildren(V.eye.canvas);
    drawEye();
  }

  function drawEye() {
    if (!V.eye || !V.eye.canvas.clientWidth) return;
    const { image, tile, canvas } = V.eye, dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, hgt = canvas.clientHeight;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(hgt * dpr);
    const ctx = canvas.getContext('2d'), theme = getComputedStyle(V.root), box = { x: 66, y: 10, w: w - 80, h: hgt - 50 };
    if (box.w < 20 || box.h < 20) return;
    ctx.scale(dpr, dpr);
    const [x0, x1] = image.x, [y0, y1] = image.y;
    const px = (x) => box.x + (x - x0) / (x1 - x0) * box.w, py = (y) => box.y + (y1 - y) / (y1 - y0) * box.h;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(tile, box.x, box.y, box.w, box.h);
    const size = Math.max(Math.abs(y0), Math.abs(y1)), step = Math.max(-5, Math.min(0, Math.floor(Math.log10(size || 1) / 3)));
    const unit = `${['', 'm', 'µ', 'n', 'p', 'f'][-step]}${image.yunit}`, factor = 10 ** (-3 * step);
    ctx.font = `11px ${theme.fontFamily}`;
    ctx.strokeStyle = ctx.fillStyle = theme.color;
    ctx.strokeRect(box.x, box.y, box.w, box.h);
    const text = (vertical) => ({ width: (t) => ctx.measureText(t).width, line: 13, vertical });
    const across = OSPlot.computeTicks(x0, x1, box.w, false, 1, text(false), false, 0);
    const up = OSPlot.computeTicks(y0, y1, box.h, false, factor, text(true), false, 0);
    ctx.textAlign = 'center';
    across.major.forEach((x, i) => { ctx.fillRect(px(x) - 0.5, box.y + box.h, 1, 4); ctx.fillText(across.majorLabels[i], px(x), box.y + box.h + 16); });
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    up.major.forEach((y, i) => { ctx.fillRect(box.x - 4, py(y) - 0.5, 4, 1); ctx.fillText(up.majorLabels[i], box.x - 7, py(y)); });
    ctx.textAlign = 'center';
    ctx.fillText(image.xlabel, box.x + box.w / 2, hgt - 8);
    ctx.save();
    ctx.translate(11, box.y + box.h / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(`${image.ylabel} (${unit})`, 0, 0);
    ctx.restore();
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    for (const y of image.thresholds) if (y > y0 && y < y1) { ctx.moveTo(box.x, py(y)); ctx.lineTo(box.x + box.w, py(y)); }
    if (image.thresholds.length) { ctx.moveTo(px(0), box.y); ctx.lineTo(px(0), box.y + box.h); }
    ctx.stroke();
  }

  async function exportPlot() {
    if (!V.plot || !V.plotReply) return;
    const reply = V.plotReply, plot = V.plot;
    const path = await OS.fileDialog({ mode: 'save', title: 'Export plot', kind: 'export', initialName: `${reply.stem}.pdf`, filter: PLOT_SUFFIXES });
    if (path === null || V.plot !== plot) return;
    const series = V.plotReply.series.map(({ name, x, y }) => ({ name, x: OSPlot.encodeArray(x), y: OSPlot.encodeArray(y) }));
    try { say(`Saved ${(await ask('/api/plot/export', { view_state: plot.viewState(), series, path })).path}`); }
    catch (e) { refused(e); }
  }

  async function saveResult() {
    const folder = await OS.fileDialog({ mode: 'folder', title: 'Folder for the result (a new folder is made in it)', kind: 'export' });
    if (folder === null) return;
    try {
      const reply = await ask('/api/circuit/save_result', { id: V.resultId, folder });
      say(`Saved ${reply.files.join(', ')} in ${reply.folder}`);
    } catch (e) { refused(e); }
  }

  /* ================================================================================================ start */
  function start() {
    if (!window.OS) throw new Error('circuit.js: window.OS is missing (app.js must load first)');
    OS.registerPanel('circuit', { title: 'Photonic circuit', area: 'right', order: 10, mount,
                                  shown: () => { if (V.stale || !V.view) refetch(); else if (V.fit) { V.fit = false; fit(); } } });
    OS.on('circuit', () => { if (visible()) refetch(); else V.stale = true; });
    OS.on('theme', () => { if (V.eye) showEye(V.plotReply); });
    OS.beforeQuit(mayDiscard);
  }

  start();
})();
