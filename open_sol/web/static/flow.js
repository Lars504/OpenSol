/* Solve flow panel (gui.solve_flow_view's window, as a look into the solver): the reading path of the run as numbered
   cards (app_state.flow_story: the equation of each step as MathML, what its symbols mean, a small picture of the
   method on this model's mesh, the method's name and what it costs in memory and time), beside the chart of boxes
   and arrows drawn by the server (open_sol/web/flow_api.py: app_state.flow_view layout, texts, details HTML; SVG
   with each box a <g class="flow-box" data-key>) and the clicked box's details (or the totals). Every text comes
   from the server: this file only places the server's HTML, links cards and boxes (a click on either shows the
   other), pans / zooms the chart (drag pans, the wheel zooms about the cursor, Fit / 100 %), saves the picture
   (.svg: the server's; .png: picture.svg rendered here at twice its size, written by the server) and marks the
   boxes and cards at work during a run (/api/flow/running on each change of the run status' flow_stage), with the
   memory gauge text of the run status. Redrawn after document edits, estimate changes and every build / run end,
   only while the panel is visible (debounced as the Qt window). Panel id 'flow' (right area); the solver form's
   'Show solve flow…' button shows it (OS.showPanel('flow')). */
(function () {
  'use strict';

  const REFRESH_DELAY_MS = 400;      // gui.solve_flow_view._REFRESH_DELAY_MS
  const WHEEL_ZOOM_BASE = 1.0015;    // gui.solve_flow_view._WHEEL_ZOOM_BASE (per wheel delta unit)
  const PICTURE_SCALE = 2;           // gui.solve_flow_view._PICTURE_SCALE
  const MIN_DRAG_PX = 3;
  const NARROW_PX = 900;             // below: the chart above the cards, the box details hidden
  const REFRESH_EVENTS = ['issues', 'built', 'build_failed', 'study_finished', 'study_failed'];

  const F = {
    host: null, chart: null, details: null, style: null, svg: null, story: null, live: null,
    selected: null, dirty: true, timer: 0, loading: false, again: false, version: null,
    scale: 1, tx: 0, ty: 0, opened: false, detailsToken: 0, chartWidth: 0,
    boxCards: {}, running: [], runKey: '', runText: '', memory: null, runToken: 0,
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
.flow-panel { display: flex; flex-direction: column; height: 100%; min-height: 0; }
.flow-panel .flow-bar { display: flex; gap: 6px; align-items: center; padding: 4px 6px; flex-wrap: wrap; }
.flow-panel .flow-live { display: flex; gap: 10px; align-items: center; padding: 5px 10px; font-size: 12px;
  background: color-mix(in srgb, var(--accent) 12%, var(--panel)); border-top: 1px solid var(--rule); }
.flow-panel .flow-live .text { font-weight: 600; color: var(--ink); }
.flow-panel .flow-live .gauge { width: 120px; height: 6px; border-radius: 3px; background: var(--rule); overflow: hidden; }
.flow-panel .flow-live .gauge > span { display: block; height: 100%; background: var(--accent); }
.flow-panel .flow-live .gauge.warn > span { background: var(--error); }
.flow-panel .flow-live .mem { color: var(--ink-2); font-variant-numeric: tabular-nums; }
.flow-panel .flow-body { display: flex; flex: 1; min-height: 0; border-top: 1px solid var(--rule); }
.flow-panel .flow-story { flex: 3; min-width: 0; overflow: auto; padding: 10px 16px 40px; background: var(--panel);
  scroll-behavior: smooth; }
.flow-panel .flow-side { flex: 2; min-width: 300px; display: flex; flex-direction: column; border-left: 1px solid var(--rule); }
.flow-panel .flow-chart { flex: 3; min-height: 160px; overflow: hidden; position: relative; background: #fff;
  cursor: grab; touch-action: none; }
.flow-panel .flow-chart.dragging { cursor: grabbing; }
.flow-panel .flow-chart > svg { position: absolute; left: 0; top: 0; transform-origin: 0 0; user-select: none; }
.flow-panel .flow-details { flex: 2; min-height: 0; overflow: auto; padding: 6px 10px; border-top: 1px solid var(--rule);
  font-size: 12.5px; }
.flow-panel .flow-details table { border-collapse: collapse; }
.flow-panel.narrow .flow-body { flex-direction: column; }
.flow-panel.narrow .flow-side { flex: none; height: 38%; min-height: 150px; min-width: 0; border-left: none;
  border-bottom: 1px solid var(--rule); order: -1; }
.flow-panel.no-chart .flow-side { display: none; }
.flow-panel.narrow .flow-details { display: none; }
.flow-panel .flow-error { color: var(--error); white-space: pre-wrap; }
.flow-box.running > .frame { stroke: var(--accent); stroke-width: 3.5; stroke-dasharray: 7 4;
  animation: flow-run 0.9s linear infinite; }
@keyframes flow-run { to { stroke-dashoffset: -22; } }
/* the reading path (app_state.flow_story HTML) */
.flow-story { max-width: 100%; color: var(--ink); line-height: 1.5; }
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
.flow-story .card.running { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 6%, var(--panel)); }
.flow-story .card > header { display: flex; align-items: flex-start; gap: 10px; cursor: pointer; }
.flow-story .card .no { flex: none; width: 24px; height: 24px; border-radius: 12px; background: var(--panel-2);
  border: 1px solid var(--rule); display: grid; place-items: center; font-size: 12px; font-weight: 600; color: var(--ink-2); }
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
.flow-story .eq { margin: 8px 0; padding: 8px 10px; background: var(--panel-2); border-radius: 8px; overflow-x: auto;
  font-size: 16px; text-align: center; }
.flow-story .eq.small { font-size: 14px; padding: 4px 8px; }
.flow-story .eq math { font-size: inherit; }
.flow-story .symbols { display: flex; gap: 8px; font-size: 12.5px; margin: 4px 0 6px; }
.flow-story .symbols .where { color: var(--ink-3); font-style: italic; padding-top: 1px; }
.flow-story .symbols dl { margin: 0; display: grid; grid-template-columns: max-content 1fr; column-gap: 10px; row-gap: 2px; }
.flow-story .symbols dt { text-align: right; font-size: 14px; }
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
.flow-story .card .live { display: none; }
.flow-story .card.running .live { display: block; color: var(--accent); font-weight: 600; }`;

  function mount(host) {
    F.host = host;
    host.classList.add('flow-panel');
    if (!document.getElementById('flow-css')) document.head.append(h('style', { id: 'flow-css' }, STYLE));
    F.style = h('style');
    F.chart = h('div', { class: 'flow-chart' });
    F.details = h('div', { class: 'flow-details' });
    F.story = h('div', { class: 'flow-story' });
    F.live = h('div', { class: 'flow-live', hidden: '' });
    host.append(F.style,
      h('div', { class: 'flow-bar' },
        h('button', { text: 'Fit to window', title: 'Show the whole chart (the mouse wheel zooms, drag to pan).', onclick: fit }),
        h('button', { text: '100 %', onclick: () => zoomTo(1) }),
        h('button', { text: 'Save picture…', onclick: savePicture }),
        h('button', { text: 'Totals', title: 'Show the estimate totals and notes instead of a box.', onclick: () => select(null) }),
        h('button', { text: 'Hide chart', title: 'Hide or show the chart of boxes beside the steps.', onclick: toggleChart })),
      F.live, h('div', { class: 'flow-body' }, F.story, h('div', { class: 'flow-side' }, F.chart, F.details)));
    wireChart();
    wireStory();
    new ResizeObserver(() => {
      host.classList.toggle('narrow', host.clientWidth > 0 && host.clientWidth < NARROW_PX);
      if (visible() && F.dirty) refresh();
    }).observe(host);
    new ResizeObserver(keepCentre).observe(F.chart);
  }

  function toggleChart(event) {
    const hidden = F.host.classList.toggle('no-chart');
    event.currentTarget.textContent = hidden ? 'Show chart' : 'Hide chart';
  }

  function keepCentre() {
    // the chart's centre stays put when the window (or the split) is resized, as the Qt view keeps the chart in
    // view; widths of 0 (panel hidden) are skipped so a resize while hidden is made up when shown again
    const width = F.chart.clientWidth;
    if (!width) return;
    if (F.chartWidth && F.svg) { F.tx += (width - F.chartWidth) / 2; applyTransform(); }
    F.chartWidth = width;
  }

  const visible = () => !!(F.host && F.host.offsetWidth && F.host.offsetHeight);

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
      F.chart.innerHTML = reply.svg;   // server SVG: every text escaped there
      F.svg = F.chart.querySelector('svg');
      F.svg.style.width = `${F.svg.getAttribute('width')}px`;
      F.svg.style.height = `${F.svg.getAttribute('height')}px`;
      showStory(reply.story);
      showDetails(reply.details, reply.selected);
      markRunning();
      if (!F.opened) { F.opened = true; zoomWidth(); } else applyTransform();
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
      parts.push(`<section><h2>${escapeText(section.title)}</h2>`
                 + (section.text ? `<p class="stage-text">${escapeText(section.text)}</p>` : '')
                 + section.cards.map((card) => card.html).join('') + '</section>');
    }
    F.story.innerHTML = parts.join('');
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

  function wireStory() {
    F.story.addEventListener('click', (event) => {
      const header = event.target.closest && event.target.closest('.card > header');
      if (!header) return;
      const card = header.parentElement;
      const key = (card.dataset.boxes || '').split(' ').filter(Boolean)[0];
      if (key) { select(key, { from: 'card' }); revealBox(key); }
    });
  }

  function linkCards(key, scroll) {
    F.story.querySelectorAll('.card.linked').forEach((node) => node.classList.remove('linked'));
    const ids = (key && F.boxCards[key]) || [];
    ids.forEach((id) => { const node = document.getElementById(id); if (node) node.classList.add('linked'); });
    if (scroll && ids.length) {
      const first = document.getElementById(ids[0]);
      if (first) first.scrollIntoView({ block: 'start', behavior: 'smooth' });
    }
  }

  function showDetails(html, selected) {
    F.selected = selected;
    F.details.innerHTML = html;   // app_state.flow_view HTML: every model text escaped there
    for (const box of F.chart.querySelectorAll('.flow-box')) box.classList.toggle('sel', box.dataset.key === selected);
    linkCards(selected, false);
  }

  async function select(key, options = {}) {
    const token = ++F.detailsToken;
    try {
      const reply = await OS.api(`/api/flow/details${key ? `?key=${encodeURIComponent(key)}` : ''}`);
      if (token !== F.detailsToken) return;
      showDetails(reply.details, reply.selected);
      if (options.from === 'chart') linkCards(reply.selected, true);
    } catch (error) {
      OS.showError(`Solve flow details: ${error.message || error}`, error.traceback);
    }
  }

  // ---- the running job (app_state.flow_story.running_boxes) ----
  function onRunStatus(data) {
    F.memory = data.memory || null;
    const stage = data.flow_stage || { phase: '', stage: '' };
    const key = `${stage.phase}|${stage.stage}`;
    if (key !== F.runKey) { F.runKey = key; fetchRunning(); } else showLive();
  }

  async function fetchRunning() {
    const token = ++F.runToken;
    try {
      const reply = await OS.api('/api/flow/running');
      if (token !== F.runToken) return;
      F.running = reply.keys;
      F.runText = reply.text;
    } catch (error) {
      F.running = [];
      F.runText = '';
      OS.showError(`Solve flow, running step: ${error.message || error}`, error.traceback);
    }
    markRunning();
  }

  function markRunning() {
    const keys = new Set(F.running);
    for (const box of F.chart.querySelectorAll('.flow-box')) box.classList.toggle('running', keys.has(box.dataset.key));
    const cards = new Set(F.running.flatMap((key) => F.boxCards[key] || []));
    F.story.querySelectorAll('.card').forEach((node) => node.classList.toggle('running', cards.has(node.id)));
    showLive();
  }

  function showLive() {
    const on = F.running.length > 0;
    F.live.hidden = !on;
    if (!on) return;
    const memory = F.memory;
    const gauge = memory ? h('span', { class: `gauge${memory.warning ? ' warn' : ''}` },
      h('span', { style: `width:${Math.round(100 * memory.fraction)}%` })) : null;
    F.live.replaceChildren(h('span', { class: 'text', text: F.runText }), gauge,
      memory ? h('span', { class: 'mem', text: memory.text }) : null);
    const text = memory ? memory.text : '';
    F.story.querySelectorAll('.card.running .live').forEach((node) => { node.textContent = text; });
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
      update: (state) => { if (state.version !== F.version) { F.version = state.version; schedule(); } } });
    for (const type of REFRESH_EVENTS) OS.on(type, schedule);
    OS.on('run_status', onRunStatus);
  }

  start();
})();
