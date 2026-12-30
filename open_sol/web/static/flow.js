/* Solve flow panel (gui.solve_flow_view's window, as a look into the solver): the reading path of the run as numbered
   cards (app_state.flow_story: the equation of each step as MathML, what its symbols mean, a small picture of the
   method on this model's mesh, the method's name and what it costs in memory and time, estimated and measured), the
   totals as its last section, beside the chart of boxes and arrows drawn by the server (open_sol/web/flow_api.py:
   app_state.flow_view layout, texts, details HTML; SVG with each box a <g class="flow-box" data-key>, its colours CSS
   variables so it follows the theme) and the clicked box's details. Every text comes from the server: this file only
   places the server's HTML, links cards and boxes (a click on either shows the other; j / k or the arrow keys walk
   the cards), pans / zooms the chart (drag pans, the wheel zooms about the cursor, Fit / 100 %), saves the picture
   (.svg: the server's; .png: picture.svg rendered here at twice its size, written by the server), starts a run timed in
   detail, saves the measured times, asks the server to measure this computer for the estimates, opens the comparison
   of methods (window.openMethodCompare(step key) of method_compare.js; its button stays hidden without it) and marks the
   boxes and cards at work during a run, with a 'Now running' bar (memory gauge and elapsed time of the run status;
   a click jumps to the card).
   Layout: wide, the chart and details on the left, the cards on the right; narrow (NARROW_PX), the cards alone, the chart behind
   'Show chart'. Focus gives the whole window to the panel (Esc returns); 'Open in its own tab' opens this page with
   ?view=flow, the same app in focus for good (same server, events and theme). Redrawn after document edits, estimate
   changes and every build / run end, only while visible (debounced as the Qt window). Panel id 'flow' (right area);
   the solver form's 'Show solve flow…' button shows it (OS.showPanel('flow')).
   Running step: story.running maps each run status flow_stage (phase, progress stage) to its boxes, cards and text
   (app_state.flow_story.running_view), so every progress event marks at once; a stage made at run time asks
   /api/flow/running. The last step stays marked until the next arrives (after the job: until
   its times are shown, at most RUN_HOLD_MS). */
(function () {
  'use strict';

  const REFRESH_DELAY_MS = 400;      // gui.solve_flow_view._REFRESH_DELAY_MS
  const WHEEL_ZOOM_BASE = 1.0015;    // gui.solve_flow_view._WHEEL_ZOOM_BASE (per wheel delta unit)
  const PICTURE_SCALE = 2;           // gui.solve_flow_view._PICTURE_SCALE
  const MIN_DRAG_PX = 3;
  const NARROW_PX = 900;             // below: the cards alone, the chart behind 'Show chart', no details
  const RUN_HOLD_MS = 2500;          // the last running step stays marked this long after the job's status clears
  const MEASUREMENTS = [['Every step apart (waits for the graphics card after each one)', 'split'],
                        ['With a table of the functions of the program', 'functions']];
  const REFRESH_EVENTS = ['issues', 'built', 'build_failed', 'study_finished', 'study_failed'];
  const SOLO = new URLSearchParams(location.search).get('view') === 'flow';   // 'Open in its own tab'

  const F = {
    host: null, root: null, chart: null, details: null, style: null, svg: null, story: null, live: null, bar: null,
    selected: null, dirty: true, timer: 0, loading: false, again: false, version: null,
    scale: 1, tx: 0, ty: 0, opened: false, detailsToken: 0, chartWidth: 0,
    storyData: null, boxCards: {}, run: null, runKey: '', memory: null, elapsed: '', runToken: 0, holdTimer: 0,
    focus: false, overlay: null, chartWide: true, chartNarrow: false, cursor: null,
    offer: null, measuring: false, hasTimes: false, running: false, measureButton: null, timesButton: null, menuShown: false,
  };

  function h(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === 'class') node.className = value;
      else if (key === 'text') node.textContent = value;
      else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value);
    }
    for (const child of children.flat()) if (child !== null && child !== undefined) node.append(child);
    return node;
  }

  const STYLE = `
.flow-panel { display: flex; flex-direction: column; height: 100%; min-height: 0; background: var(--panel); }
.flow-overlay { position: fixed; inset: 0; z-index: 30; background: var(--bg); display: flex; flex-direction: column; }
.flow-overlay > .flow-panel { flex: 1; min-height: 0; }
.flow-panel .flow-bar { display: flex; gap: 6px; align-items: center; padding: 4px 6px; flex-wrap: wrap; }
.flow-panel .flow-bar .sep { flex: 1; }
.flow-panel .flow-bar .title { font-weight: 600; padding: 0 6px; color: var(--ink); }
.flow-panel .flow-live { display: flex; flex-wrap: wrap; gap: 4px 10px; align-items: center; padding: 6px 12px; font-size: 12.5px;
  background: color-mix(in srgb, var(--accent) 14%, var(--panel)); border-top: 1px solid var(--rule); cursor: pointer; }
.flow-panel .flow-live .dot { width: 8px; height: 8px; border-radius: 4px; background: var(--accent);
  animation: flow-pulse 1s ease-in-out infinite; }
@keyframes flow-pulse { 50% { opacity: 0.25; } }
.flow-panel .flow-live .text { flex: 1 1 260px; font-weight: 600; color: var(--ink); min-width: 0; overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; }
.flow-panel .flow-live .gauge { flex: none; width: 110px; height: 6px; border-radius: 3px; background: var(--rule); overflow: hidden; }
.flow-panel .flow-live .gauge > span { display: block; height: 100%; background: var(--accent); }
.flow-panel .flow-live .gauge.warn > span { background: var(--error); }
.flow-panel .flow-live .mem, .flow-panel .flow-live .time { flex: none; color: var(--ink-2); font-variant-numeric: tabular-nums; }
.flow-panel .flow-live.done .dot { animation: none; background: var(--ink-3); }
.flow-panel .flow-body { display: flex; flex: 1; min-height: 0; border-top: 1px solid var(--rule); }
.flow-panel .flow-story { flex: 3; min-width: 0; overflow: auto; padding: 10px 16px 40px; background: var(--panel);
  scroll-behavior: smooth; outline: none; }
.flow-panel .flow-story > .inner { max-width: 880px; margin: 0 auto; }
.flow-panel .flow-side { flex: 2; min-width: 300px; max-width: 760px; display: flex; flex-direction: column;
  border-right: 1px solid var(--rule); }
.flow-panel .flow-chart { flex: 3; min-height: 160px; overflow: hidden; position: relative; background: var(--fc-background);
  cursor: grab; touch-action: none; }
.flow-panel .flow-chart.dragging { cursor: grabbing; }
.flow-panel .flow-chart > svg { position: absolute; left: 0; top: 0; transform-origin: 0 0; user-select: none; }
.flow-panel .flow-details { flex: 2; min-height: 0; overflow: auto; padding: 6px 10px; border-top: 1px solid var(--rule);
  font-size: 12.5px; }
.flow-panel .flow-details.hint { flex: 0 0 auto; }

/* the colours of the page over those of DETAILS_CSS (.flow-body twice: they win over its scoped rules) */
.flow-panel .flow-body.flow-body .measured { color: var(--dg-3); font-variant-numeric: tabular-nums; }
.flow-panel .flow-body.flow-body .warn, .flow-panel .flow-body.flow-body tr.warn td, .flow-panel .flow-body.flow-body .off { color: var(--error); }
.flow-panel .flow-body.flow-body tr.heading td { background: var(--panel-2); }
.flow-panel .flow-body.flow-body p.warn { border: 1px solid currentColor; border-radius: 8px; padding: 6px 10px; margin: 6px 0;
  overflow-wrap: anywhere; }
.flow-panel .flow-body.flow-body p.warn b { color: inherit; }
.flow-panel tr[data-key] { cursor: pointer; }
.flow-panel tr[data-key]:hover td { background: var(--panel-2); }
.flow-panel .flow-body.flow-body td.bars { vertical-align: middle; min-width: 40px; }
.flow-panel .track { display: block; height: 6px; border-radius: 3px; background: var(--rule); overflow: hidden; }
.flow-panel .track .bar { display: block; height: 100%; min-width: 1px; border-radius: 3px; background: var(--dg-3); }
.flow-panel .track .bar.time { background: var(--dg-2); }
.flow-panel tr.warn .track .bar { background: var(--error); }
.flow-panel .flow-actions { display: flex; gap: 6px; margin: 2px 0 4px; }
.flow-panel .flow-offer { display: flex; flex-wrap: wrap; gap: 6px 10px; align-items: center; font-size: 12.5px; margin: 6px 0;
  padding: 6px 10px; border: 1px solid var(--rule); border-radius: 8px; background: var(--panel-2); color: var(--ink-2); }
.flow-panel .flow-offer .text { flex: 1 1 240px; }
.flow-story .where { font-size: 12.5px; margin: 8px 0; }
.flow-story .where table { width: 100%; }
.flow-panel .flow-body.flow-body code { overflow-wrap: anywhere; }
.flow-panel table { border-collapse: collapse; }
.flow-panel .flow-body.flow-body table.items th { background: var(--panel-2); color: var(--ink); }
.flow-panel .flow-body.flow-body table.items td, .flow-panel .flow-body.flow-body td.grid { border-color: var(--rule); }
.flow-panel.narrow .flow-body { flex-direction: column; }
.flow-panel.narrow .flow-side { flex: none; height: 42%; min-height: 150px; min-width: 0; max-width: none; border-right: none;
  border-bottom: 1px solid var(--rule); }
.flow-panel.narrow .flow-details { display: none; }
.flow-panel.chart-off .flow-side, .flow-panel.chart-off .chart-only { display: none; }
.flow-panel .flow-error { color: var(--error); white-space: pre-wrap; }
.flow-box.running > .frame { stroke: var(--accent); stroke-width: 3.5; stroke-dasharray: 7 4;
  animation: flow-run 0.9s linear infinite; }
@keyframes flow-run { to { stroke-dashoffset: -22; } }
/* the reading path (app_state.flow_story HTML) */
.flow-story { color: var(--ink); line-height: 1.5; }
.flow-story math { font-family: 'STIX Two Math', 'Latin Modern Math', 'Cambria Math', 'Libertinus Math', math; }
.flow-story .intro { color: var(--ink-2); font-size: 12.5px; margin: 0 0 10px; }
.flow-story .intro summary { cursor: pointer; color: var(--ink-3); }
.flow-story .tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 8px; margin: 4px 0 6px; }
.flow-story .tile { border: 1px solid var(--rule); border-radius: 8px; padding: 7px 10px; background: var(--panel-2); }
.flow-story .tile .name { font-size: 11px; color: var(--ink-3); line-height: 1.3; }
.flow-story .tile .value { font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums; }
.flow-story .measured { color: var(--dg-3); font-variant-numeric: tabular-nums; }
.flow-story .reported { color: var(--ink-3); font-size: 11.5px; }
.flow-story .tile .measured, .flow-story .tile .reported { font-size: 12px; }
.flow-story p.note, .flow-story details.notes { font-size: 12px; color: var(--ink-3); margin: 4px 0; }
.flow-story details.notes summary { cursor: pointer; }
.flow-story section { margin-top: 18px; }
.flow-story section > h2 { font-size: 14px; color: var(--ink-2);
  font-weight: 600; margin: 0 0 2px; padding-bottom: 4px; border-bottom: 1px solid var(--rule); }
.flow-story section > p.stage-text { font-size: 12.5px; color: var(--ink-2); margin: 6px 0 8px; }
.flow-story .card { border: 1px solid var(--rule); border-radius: 10px; padding: 10px 14px 10px; margin: 10px 0;
  background: var(--panel); box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04); transition: border-color 0.2s, box-shadow 0.2s;
  scroll-margin-top: 12px; }
.flow-story .card:hover { border-color: color-mix(in srgb, var(--accent) 40%, var(--rule)); }
.flow-story .card.linked { border-color: var(--accent); box-shadow: 0 0 0 2px color-mix(in srgb, var(--accent) 25%, transparent); }
.flow-story .card.running { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 7%, var(--panel)); }
.flow-story .card > header { display: flex; align-items: flex-start; gap: 10px; cursor: pointer; }
.flow-story .card .no { flex: none; width: 24px; height: 24px; border-radius: 12px; background: var(--panel-2);
  border: 1px solid var(--rule); display: grid; place-items: center; font-size: 12px; font-weight: 600; color: var(--ink-2); }
.flow-story .card.running .no { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); }
.flow-story .card.kind-solver .no { background: color-mix(in srgb, var(--dg-2) 22%, var(--panel)); }
.flow-story .card.kind-physics_work .no, .flow-story .card.kind-setup .no { background: color-mix(in srgb, var(--dg-3) 22%, var(--panel)); }
.flow-story .card.kind-mesh .no, .flow-story .card.kind-materials .no, .flow-story .card.kind-model .no { background: color-mix(in srgb, var(--dg-1) 18%, var(--panel)); }
.flow-story .card .titles { flex: 1; min-width: 0; }
.flow-story .card h3 { font-size: 14px; margin: 1px 0 0; line-height: 1.3; }
.flow-story .card .where { font-size: 11.5px; color: var(--ink-3); }
.flow-story .card .aside { flex: none; max-width: 40%; font-size: 11px; color: var(--ink-2); border: 1px solid var(--rule);
  background: var(--panel-2); border-radius: 10px; padding: 1px 8px; margin-top: 2px; cursor: help; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.flow-story .card p { margin: 6px 0; font-size: 13px; }
.flow-story .card.kind-totals { font-size: 12.5px; overflow-x: auto; }
.flow-story .card.kind-totals h3 { font-size: 13px; }
.flow-story .eq { margin: 8px 0; padding: 8px 10px; background: var(--panel-2); border-radius: 8px; overflow-x: auto;
  font-size: 17px; text-align: center; }
.flow-story .eq.small { font-size: 15px; padding: 4px 8px; }
.flow-story .eq math { font-size: inherit; }
.flow-story .symbols { display: flex; gap: 8px; font-size: 12.5px; margin: 4px 0 6px; }
.flow-story .symbols .where { color: var(--ink-3); font-style: italic; padding-top: 1px; }
.flow-story .symbols dl { margin: 0; display: grid; grid-template-columns: max-content 1fr; column-gap: 10px; row-gap: 2px; }
.flow-story .symbols dt { text-align: right; font-size: 15px; }
.flow-story .symbols dd { margin: 0; color: var(--ink-2); }
.flow-story figure.diagram { margin: 6px 0; padding: 6px; border: 1px solid var(--rule); border-radius: 8px;
  background: var(--panel); max-width: 400px; }
.flow-story figure.diagram svg { width: 100%; height: auto; display: block; }
.flow-story .terms details { font-size: 12.5px; margin: 3px 0; }
.flow-story .terms summary { cursor: pointer; color: var(--accent); }
.flow-story .terms details.again summary { color: var(--ink-3); }
.flow-story .terms details p { color: var(--ink-2); margin: 4px 0 4px 14px; }
.flow-story .terms details .eq { margin-left: 14px; }
.flow-story ol.actions { font-size: 12.5px; color: var(--ink-2); margin: 6px 0; padding-left: 20px; }
.flow-story footer.cost { margin-top: 8px; padding-top: 6px; border-top: 1px dashed var(--rule); font-size: 12px;
  display: grid; gap: 2px; }
.flow-story .cost-row { display: grid; grid-template-columns: 92px 1fr; gap: 8px; }
.flow-story .cost-row .label { color: var(--ink-3); }
.flow-story .cost-row.mem .label { color: var(--dg-1); }
.flow-story .cost-row.time .label { color: var(--dg-2); }
.flow-story .cost-row .value { font-variant-numeric: tabular-nums; }
.flow-story .cost-row .part { color: var(--ink-3); }
.flow-story .cost-row .peak { font-size: 11px; color: var(--dg-4); border: 1px solid currentColor; border-radius: 8px;
  padding: 0 6px; margin-left: 4px; }
.flow-story .pair { display: inline-grid; gap: 2px; width: 90px; margin-left: 8px; vertical-align: middle; }
.flow-story .pair .bar { display: block; height: 4px; border-radius: 2px; min-width: 2px; }
.flow-story .pair .est { background: var(--ink-3); }
.flow-story .pair .mea { background: var(--dg-3); }
.flow-story .card .live { display: none; }
.flow-story .card.running .live { display: block; color: var(--accent); font-weight: 600; }`;

  function mount(host) {
    F.host = host;
    if (!document.getElementById('flow-css')) document.head.append(h('style', { id: 'flow-css' }, STYLE));
    F.style = h('style');
    F.chart = h('div', { class: 'flow-chart' });
    F.details = h('div', { class: 'flow-details' });
    F.story = h('div', { class: 'flow-story', tabindex: '0' });
    F.live = h('div', { class: 'flow-live', hidden: '', title: 'Show the step at work', onclick: jumpToRunning });
    F.chartButton = h('button', { title: 'Hide or show the chart of boxes beside the steps.', onclick: toggleChart });
    F.focusButton = h('button', { text: 'Focus', title: 'Give the whole window to the solve flow (Esc returns).', onclick: () => setFocus(!F.focus) });
    F.measureButton = h('button', { text: 'Measure in detail…', 'aria-haspopup': 'menu', onclick: measureMenu,
      onpointerdown: () => { F.menuShown = OS.menuShownBy(F.measureButton); },
      title: 'Compute this model once more with a closer look at the time. The results are the same, the run is slower.' });
    F.timesButton = h('button', { text: 'Save times…', onclick: saveTimes });
    F.bar = h('div', { class: 'flow-bar' },
      SOLO ? h('span', { class: 'title', text: 'Solve flow' }) : null,
      F.chartButton,
      h('button', { class: 'chart-only', text: 'Fit to window', title: 'Show the whole chart (the mouse wheel zooms, drag to pan).', onclick: fit }),
      h('button', { class: 'chart-only', text: '100 %', onclick: () => zoomTo(1) }),
      h('button', { text: 'Totals', title: 'Jump to the estimate totals and the largest memory items.', onclick: showTotals }),
      F.measureButton,
      h('button', { text: 'Save picture…', onclick: savePicture }),
      F.timesButton,
      h('span', { class: 'sep' }),
      SOLO ? null : F.focusButton,
      SOLO ? null : h('button', { text: 'Open in its own tab', title: 'Open the solve flow alone in a new browser tab (it follows this model and its runs).',
                                  onclick: () => window.open(`${location.pathname}?view=flow`, '_blank') }));
    F.root = h('div', { class: 'flow-panel' }, F.style, F.bar, F.live,
               h('div', { class: 'flow-body' }, h('div', { class: 'flow-side' }, F.chart, F.details), F.story));
    host.append(F.root);
    wireChart();
    wireStory();
    wireActions();
    showButtons();
    new ResizeObserver(() => {
      F.root.classList.toggle('narrow', F.root.clientWidth > 0 && F.root.clientWidth < NARROW_PX);
      showChartState();
      if (visible() && F.dirty) refresh();
    }).observe(F.root);
    new ResizeObserver(keepCentre).observe(F.chart);
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && F.focus && !SOLO && !event.defaultPrevented) setFocus(false);
    });
    showChartState();
    if (SOLO) {
      setFocus(true);
      document.title = 'Solve flow';
      // a viewer tab: closing it loses nothing (the main window keeps asking about unsaved edits)
      window.addEventListener('beforeunload', (event) => event.stopImmediatePropagation(), { capture: true });
    }
  }

  // ---- focus / own tab / chart toggle ----
  function setFocus(on) {
    F.focus = on;
    if (on) {
      F.overlay = F.overlay || h('div', { class: 'flow-overlay' });
      F.overlay.append(F.root);
      document.body.append(F.overlay);
    } else if (F.overlay) {
      F.host.append(F.root);
      F.overlay.remove();
    }
    F.focusButton.textContent = on ? 'Back to the window' : 'Focus';
    if (on) F.story.focus({ preventScroll: true });
    if (F.dirty) refresh();
  }

  const narrow = () => F.root.classList.contains('narrow');

  function showChartState() {
    const shown = narrow() ? F.chartNarrow : F.chartWide;
    F.root.classList.toggle('chart-off', !shown);
    F.chartButton.textContent = shown ? 'Hide chart' : 'Show chart';
  }

  function toggleChart() {
    if (narrow()) F.chartNarrow = !F.chartNarrow; else F.chartWide = !F.chartWide;
    showChartState();
  }

  function showTotals() {
    select(null);
    const node = document.getElementById('card-totals');
    if (node) node.scrollIntoView({ block: 'start', behavior: 'smooth' });
  }

  function keepCentre() {
    // the chart's centre stays put when the window (or the split) is resized, as the Qt view keeps the chart in
    // view; widths of 0 (panel or chart hidden) are skipped so a resize while hidden is made up when shown again
    const width = F.chart.clientWidth;
    if (!width) return;
    if (!F.opened && F.svg) { F.opened = true; F.chartWidth = width; zoomWidth(); return; }   // first time shown
    if (F.chartWidth && F.svg) { F.tx += (width - F.chartWidth) / 2; applyTransform(); }
    F.chartWidth = width;
  }

  const visible = () => !!(F.root && F.root.offsetWidth && F.root.offsetHeight);

  function schedule() {
    F.dirty = true;
    clearTimeout(F.timer);
    if (visible()) F.timer = setTimeout(refresh, REFRESH_DELAY_MS);
  }

  async function refresh() {
    if (!visible()) { F.dirty = true; return; }
    if (F.loading) { F.again = true; return; }
    F.loading = true;
    F.dirty = false;
    try {
      const query = F.selected ? `?key=${encodeURIComponent(F.selected)}` : '';
      const reply = await OS.api(`/api/flow${query}`);
      F.style.textContent = reply.css;
      F.offer = reply.offer;
      F.hasTimes = reply.times;
      if (reply.times && F.run && F.run.done) { clearTimeout(F.holdTimer); F.run = null; }   // its times are here: no 'Now running'
      showButtons();
      F.chart.innerHTML = reply.svg;   // server SVG: every text escaped there
      F.svg = F.chart.querySelector('svg');
      F.svg.style.width = `${F.svg.getAttribute('width')}px`;
      F.svg.style.height = `${F.svg.getAttribute('height')}px`;
      showStory(reply.story);
      showDetails(reply.details, reply.selected);
      markRunning();
      if (!F.opened && F.chart.clientWidth) { F.opened = true; zoomWidth(); } else applyTransform();
      if (F.reveal && F.reveal === reply.selected) { revealBox(F.reveal); linkCards(F.reveal, true); }
      F.reveal = null;
    } catch (error) {
      F.chart.replaceChildren();
      F.details.replaceChildren(h('div', { class: 'flow-error', text: `The solve flow could not be drawn: ${error.message || error}` }));
      F.story.replaceChildren(h('div', { class: 'flow-error', text: `The solve flow could not be drawn: ${error.message || error}` }));
      OS.showError(`Solve flow: ${error.message || error}`, error.traceback);
    } finally {
      F.loading = false;
      if (F.again) { F.again = false; refresh(); }
    }
  }

  // ---- the reading path (server HTML: every model text escaped in app_state.flow_story) ----
  function showStory(story) {
    const top = F.story.scrollTop;
    const open = new Set([...F.story.querySelectorAll('details[open]')].map((node) => node.dataset.path));
    const parts = [`<details class="intro"><summary>About this page</summary>${escapeText(story.intro)}</details>`,
                   story.summary];
    for (const section of story.sections) {
      if (!section.cards.length && !section.text) continue;
      parts.push(`<section${section.id ? ` id="flow-section-${escapeText(section.id)}"` : ''}><h2>${escapeText(section.title)}</h2>`
                 + (section.text ? `<p class="stage-text">${escapeText(section.text)}</p>` : '')
                 + section.cards.map((card) => card.html).join('') + '</section>');
    }
    F.story.innerHTML = `<div class="inner">${parts.join('')}</div>`;
    showOffer();
    F.storyData = story;
    F.boxCards = story.box_cards;
    // keep the reader's place and open expanders across a redraw (an edit recomputes the chart)
    F.story.querySelectorAll('details').forEach((node, index) => {
      node.dataset.path = `${node.closest('.card') ? node.closest('.card').id : 'top'}:${index}`;
      if (open.has(node.dataset.path)) node.open = true;
    });
    F.story.scrollTop = top;
  }

  function escapeText(text) {
    const span = document.createElement('span');
    span.textContent = text || '';
    return span.innerHTML;
  }

  function cardBox(card) {
    return (card.dataset.boxes || '').split(' ').filter(Boolean)[0];
  }

  function wireStory() {
    F.story.addEventListener('click', (event) => {
      const header = event.target.closest && event.target.closest('.card > header');
      if (!header) return;
      const card = header.parentElement;
      F.cursor = card.id;
      const key = cardBox(card);
      if (key) { select(key, { from: 'card' }); revealBox(key); }
    });
    F.story.addEventListener('keydown', (event) => {
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      const step = { j: 1, ArrowDown: 1, k: -1, ArrowUp: -1 }[event.key];
      if (!step) return;
      event.preventDefault();
      moveCard(step);
    });
  }

  function moveCard(step) {
    // j / k (arrows): the next / previous card, its box selected and shown in the chart
    const cards = [...F.story.querySelectorAll('.card')];
    if (!cards.length) return;
    let index = cards.findIndex((node) => node.id === F.cursor);
    if (index < 0) {   // from the first card at least partly in view
      const top = F.story.getBoundingClientRect().top;
      index = cards.findIndex((node) => node.getBoundingClientRect().bottom > top + 8) - (step > 0 ? 1 : 0);
    }
    const next = cards[Math.max(0, Math.min(cards.length - 1, index + step))];
    F.cursor = next.id;
    next.scrollIntoView({ block: 'start', behavior: 'smooth' });
    const key = cardBox(next);
    if (key) { select(key, { from: 'card' }); revealBox(key); } else markLinked([next.id]);
  }

  function markLinked(ids) {
    F.story.querySelectorAll('.card.linked').forEach((node) => node.classList.remove('linked'));
    ids.forEach((id) => { const node = document.getElementById(id); if (node) node.classList.add('linked'); });
  }

  function linkCards(key, scroll) {
    const ids = (key && F.boxCards[key]) || [];
    markLinked(F.cursor && ids.includes(F.cursor) ? [F.cursor] : ids);
    if (scroll && ids.length) {
      const first = document.getElementById(ids[0]);
      if (first) first.scrollIntoView({ block: 'start', behavior: 'smooth' });
    }
  }

  function showDetails(html, selected) {
    F.selected = selected;
    F.details.innerHTML = html;   // app_state.flow_view / flow_story HTML: every model text escaped there
    if (typeof window.openMethodCompare === 'function') {
      F.details.querySelectorAll('[data-flow-action="compare"]').forEach((node) => { node.hidden = false; });
    }
    F.details.classList.toggle('hint', !selected);   // no box: a one-line hint, the chart takes the height
    for (const box of F.chart.querySelectorAll('.flow-box')) box.classList.toggle('sel', box.dataset.key === selected);
    linkCards(selected, false);
  }

  async function select(key, options = {}) {
    const token = ++F.detailsToken;
    if (options.from === 'chart') F.cursor = null;
    try {
      const reply = await OS.api(`/api/flow/details${key ? `?key=${encodeURIComponent(key)}` : ''}`);
      if (token !== F.detailsToken) return;
      showDetails(reply.details, reply.selected);
      if (options.from === 'chart') linkCards(reply.selected, true);
    } catch (error) {
      OS.showError(`Solve flow details: ${error.message || error}`, error.traceback);
    }
  }

  // ---- the running job (story.running: app_state.flow_story.running_view of each progress stage) ----
  function onRunStatus(data) {
    F.memory = data.memory || null;
    const elapsed = (data.fields || []).find((field) => field[0] === 'elapsed');
    F.elapsed = elapsed && elapsed[2] ? `${elapsed[1]}: ${elapsed[2]}` : '';
    const stage = data.flow_stage || { phase: '', stage: '' };
    const key = `${stage.phase}|${stage.stage}`;
    if (key === F.runKey) { showLive(); return; }
    F.runKey = key;
    clearTimeout(F.holdTimer);
    if (!stage.phase) {   // the job ended (or none): keep the last step a moment, so a short one is seen
      F.holdTimer = setTimeout(() => { F.run = null; markRunning(); }, RUN_HOLD_MS);
      if (F.run) F.run = { ...F.run, done: true };
      showLive();
      return;
    }
    const map = F.storyData && F.storyData.running;
    const known = map && (stage.phase === 'build' ? map.build
      : !stage.stage ? map.study : map.stages[stage.stage]);
    if (known) { ++F.runToken; F.run = known; markRunning(); } else fetchRunning();
  }

  async function fetchRunning() {
    // a stage the story does not map (made at run time, or the story not loaded yet): the server maps it
    const token = ++F.runToken;
    try {
      const reply = await OS.api('/api/flow/running');
      if (token !== F.runToken) return;
      if (reply.keys.length) F.run = reply;   // nothing (the job just ended): keep the last step
    } catch (error) {
      F.run = null;
      OS.showError(`Solve flow, running step: ${error.message || error}`, error.traceback);
    }
    markRunning();
  }

  function markRunning() {
    const keys = new Set(F.run ? F.run.keys : []);
    for (const box of F.chart.querySelectorAll('.flow-box')) box.classList.toggle('running', keys.has(box.dataset.key));
    const cards = new Set(F.run ? F.run.cards : []);
    F.story.querySelectorAll('.card').forEach((node) => node.classList.toggle('running', cards.has(node.id)));
    showLive();
  }

  function showLive() {
    const run = F.run;
    F.live.hidden = !run;
    if (!run) return;
    const memory = F.memory;
    const gauge = memory ? h('span', { class: `gauge${memory.warning ? ' warn' : ''}` },
      h('span', { style: `width:${Math.round(100 * memory.fraction)}%` })) : null;
    F.live.classList.toggle('done', !!run.done);
    F.live.replaceChildren(h('span', { class: 'dot' }), h('span', { class: 'text', text: run.text }), gauge,
      memory ? h('span', { class: 'mem', text: memory.text }) : null,
      F.elapsed ? h('span', { class: 'time', text: F.elapsed }) : null);
    const text = [memory ? memory.text : '', F.elapsed].filter(Boolean).join(' · ');
    F.story.querySelectorAll('.card.running .live').forEach((node) => { node.textContent = text; });
  }

  function jumpToRunning() {
    const id = F.run && F.run.cards[0];
    const node = id && document.getElementById(id);
    if (node) { F.cursor = id; node.scrollIntoView({ block: 'start', behavior: 'smooth' }); }
    if (F.run && F.run.keys[0]) revealBox(F.run.keys[0]);
  }

  // ---- pan / zoom (gui.solve_flow_view._FlowView, _fit, _zoom_to) ----
  function applyTransform() {
    if (F.svg) F.svg.style.transform = `translate(${F.tx}px, ${F.ty}px) scale(${F.scale})`;
  }

  function chartSize() {
    return { w: Number(F.svg.getAttribute('width')), h: Number(F.svg.getAttribute('height')) };
  }

  function zoomTo(scale) {
    // centred across, showing the top of the chart
    if (!F.svg) return;
    const { w } = chartSize();
    F.scale = scale;
    F.tx = (F.chart.clientWidth - w * scale) / 2;
    F.ty = 0;
    applyTransform();
  }

  function zoomWidth() {
    // first view: the chart's width in the window (not enlarged), from its top
    if (!F.svg) return;
    const { w } = chartSize();
    const cw = F.chart.clientWidth;
    zoomTo(cw > 10 && w ? Math.min(1, (cw - 16) / w) : 1);
  }

  function fit() {
    if (!F.svg) return;
    const { w, h: height } = chartSize();
    const cw = F.chart.clientWidth, ch = F.chart.clientHeight;
    if (cw < 10 || ch < 10 || !w || !height) return;
    zoomTo(Math.min(cw / w, ch / height));
  }

  function revealBox(key) {
    // pan the chart so the box is in view (its centre in the chart's centre when it is outside); not while hidden
    if (!F.svg || !F.chart.clientWidth) return;
    const box = F.chart.querySelector(`.flow-box[data-key="${CSS.escape(key)}"]`);
    if (!box) return;
    const r = box.getBoundingClientRect(), c = F.chart.getBoundingClientRect();
    if (r.left >= c.left && r.right <= c.right && r.top >= c.top && r.bottom <= c.bottom) return;
    F.tx += (c.left + c.width / 2) - (r.left + r.width / 2);
    F.ty += (c.top + c.height / 2) - (r.top + r.height / 2);
    applyTransform();
  }

  function wireChart() {
    const chart = F.chart;
    chart.addEventListener('wheel', (event) => {
      event.preventDefault();
      if (!F.svg) return;
      const delta = -(event.deltaY || event.deltaX) * (event.deltaMode === 1 ? 40 : 1);
      const factor = WHEEL_ZOOM_BASE ** delta;
      const r = chart.getBoundingClientRect();
      const px = event.clientX - r.left, py = event.clientY - r.top;
      F.tx = px - (px - F.tx) * factor;
      F.ty = py - (py - F.ty) * factor;
      F.scale *= factor;
      applyTransform();
    }, { passive: false });
    let drag = null;
    chart.addEventListener('pointerdown', (event) => {
      if (event.button !== 0) return;
      drag = { x: event.clientX, y: event.clientY, tx: F.tx, ty: F.ty, moved: false, id: event.pointerId };
    });
    chart.addEventListener('pointermove', (event) => {
      if (!drag || event.pointerId !== drag.id) return;
      const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) < MIN_DRAG_PX) return;
      if (!drag.moved) { drag.moved = true; chart.setPointerCapture(drag.id); chart.classList.add('dragging'); }
      F.tx = drag.tx + dx; F.ty = drag.ty + dy;
      applyTransform();
    });
    const end = (event) => {
      if (!drag || event.pointerId !== drag.id) return;
      const click = !drag.moved;
      drag = null;
      chart.classList.remove('dragging');
      if (!click || event.type !== 'pointerup') return;
      const box = event.target.closest && event.target.closest('.flow-box');
      select(box ? box.dataset.key : null, { from: 'chart' });
    };
    chart.addEventListener('pointerup', end);
    chart.addEventListener('pointercancel', end);
  }

  // ---- Save picture… (.png as the Qt window; .svg also) ----
  async function savePicture() {
    const path = await OS.fileDialog({ mode: 'save', title: 'Save solve flow picture', kind: 'export',
                                       initialName: 'solve_flow.png', filter: ['.png', '.svg'] });
    if (path === null) return;
    try {
      const body = { path };
      if (/\.png$/i.test(path)) body.png = await renderPng();
      const reply = await OS.post('/api/flow/picture', body);
      OS.notice(`Saved the solve flow picture to ${reply.path}`);
    } catch (error) {
      OS.alert('Save picture', `Could not write ${path}:\n${error.message || error}`);   // Qt: a warning box
    }
  }

  // ---- closer looks at the time ----
  /* the server's own words of a refused request (OS.post puts the HTTP status before them) */
  const refusal = (error) => String(error.message || error).replace(/^HTTP \d+ [^:]*: /, '');

  function showButtons() {
    if (!F.root) return;
    F.measureButton.disabled = F.running || F.measuring;
    F.timesButton.disabled = !F.hasTimes;
    F.timesButton.title = F.hasTimes ? 'Save the measured times of every box and phase (.json: everything, .csv: a table).'
      : 'There are no measured times of this model yet: Compute it first.';
  }

  function measureMenu() {
    if (F.menuShown) return;   // the press that closed it
    const place = F.measureButton.getBoundingClientRect();
    OS.menu(measureEntries(), place.left, place.bottom + 2, F.measureButton);
  }

  const measureEntries = () => MEASUREMENTS.map(([label, timing]) => ({ label, enabled: true, run: () => computeTimed(timing) }));

  function show(key) {   // from another panel: the box `key` ('': none), once the chart of the open model is drawn
    F.selected = key || null;
    F.reveal = key || null;
    F.dirty = true;
    OS.showPanel('flow');
    refresh();
  }

  async function computeTimed(timing) {
    if (typeof OS.flushEdits === 'function') await OS.flushEdits();   // what the settings form still holds
    try {
      await OS.command('compute', { timing });
    } catch (error) {   // OS.command tells it in the status bar, which the whole-page view covers
      if (F.overlay) OS.alert('Measure in detail', refusal(error));
    }
  }

  function showOffer() {
    const inner = F.story.firstElementChild;
    if (!F.offer || !inner) return;
    const button = h('button', { text: F.measuring ? 'Measuring…' : F.offer.button, disabled: F.measuring ? '' : null,
                                 onclick: measureComputer });
    inner.prepend(h('div', { class: 'flow-offer' }, h('span', { class: 'text', text: F.offer.text }), button));
  }

  async function measureComputer(event) {
    const button = event.currentTarget;
    F.measuring = true;
    button.disabled = true;
    button.textContent = 'Measuring…';
    showButtons();
    try {
      await OS.post('/api/flow/measure', {});
      OS.notice('This computer is measured: times are estimated from now on.');
    } catch (error) {
      OS.alert('Measure this computer', refusal(error));
    } finally {
      F.measuring = false;
      showButtons();
      schedule();
    }
  }

  async function saveTimes() {
    const path = await OS.fileDialog({ mode: 'save', title: 'Save the measured times', kind: 'export',
                                       initialName: 'run_times.csv', filter: ['.csv', '.json'] });
    if (path === null) return;
    try {
      const reply = await OS.post('/api/flow/times', { path });
      OS.notice(`Saved the measured times to ${reply.path}`);
    } catch (error) {
      OS.alert('Save times', `Could not write ${path}:\n${refusal(error)}`);
    }
  }

  function wireActions() {
    F.root.addEventListener('click', (event) => {
      const button = event.target.closest('[data-flow-action="compare"]');
      if (button) { window.openMethodCompare(button.dataset.key); return; }
      const row = event.target.closest('tr[data-key]');   // a box in 'Where the time went'
      if (row) { select(row.dataset.key); revealBox(row.dataset.key); }
    });
  }

  function renderPng() {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => {
        const canvas = document.createElement('canvas');
        canvas.width = Math.round(image.naturalWidth * PICTURE_SCALE);
        canvas.height = Math.round(image.naturalHeight * PICTURE_SCALE);
        const ctx = canvas.getContext('2d');
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
        resolve(canvas.toDataURL('image/png'));
      };
      image.onerror = () => reject(new Error('the chart picture could not be rendered'));
      image.src = `/api/flow/picture.svg?t=${Date.now()}`;
    });
  }

  function start() {
    if (!window.OS) throw new Error('flow.js: window.OS is missing (app.js must load first)');
    OS.registerPanel('flow', { title: 'Solve flow', area: 'right', order: 8, mount,
      update: (state) => {
        F.running = !!(state.run && state.run.running);
        showButtons();
        if (state.version !== F.version) { F.version = state.version; schedule(); }
      } });
    for (const type of REFRESH_EVENTS) OS.on(type, schedule);
    OS.on('run_status', onRunStatus);
    window.solveFlow = { show, measureEntries };   // performance.js: a box of the chart, the runs timed in detail
  }

  start();
})();
