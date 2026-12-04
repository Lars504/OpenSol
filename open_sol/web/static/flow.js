/* Solve flow panel (gui.solve_flow_view's window): the chart of the model's run as boxes and arrows, drawn by the
   server (open_sol/web/flow_api.py: app_state.flow_view layout, texts, details HTML; SVG with each box a
   <g class="flow-box" data-key>), and the clicked step's details (or the totals). This file only pans / zooms (drag
   pans, the wheel zooms about the cursor, Fit / 100 %), marks the selected box and saves the picture (.svg: the
   server's; .png: picture.svg rendered here at twice its size, written by the server). Redrawn after document edits,
   estimate changes and every build / run end, only while the panel is visible (debounced as the Qt window).
   Panel id 'flow' (right area); the solver form's 'Show solve flow…' button shows it (OS.showPanel('flow')). */
(function () {
  'use strict';

  const REFRESH_DELAY_MS = 400;      // gui.solve_flow_view._REFRESH_DELAY_MS
  const WHEEL_ZOOM_BASE = 1.0015;    // gui.solve_flow_view._WHEEL_ZOOM_BASE (per wheel delta unit)
  const PICTURE_SCALE = 2;           // gui.solve_flow_view._PICTURE_SCALE
  const MIN_DRAG_PX = 3;
  const REFRESH_EVENTS = ['issues', 'built', 'build_failed', 'study_finished', 'study_failed'];

  const F = {
    host: null, chart: null, details: null, style: null, svg: null,
    selected: null, dirty: true, timer: 0, loading: false, again: false, version: null,
    scale: 1, tx: 0, ty: 0, opened: false, detailsToken: 0, chartWidth: 0,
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

  const CSS = `
.flow-panel { display: flex; flex-direction: column; height: 100%; min-height: 0; }
.flow-panel .flow-bar { display: flex; gap: 6px; align-items: center; padding: 4px 6px; flex-wrap: wrap; }
.flow-panel .flow-intro { font-size: 11.5px; color: var(--ink-2); padding: 0 8px 4px; }
.flow-panel .flow-intro summary { cursor: pointer; }
.flow-panel .flow-split { display: flex; flex: 1; min-height: 0; border-top: 1px solid var(--rule); }
.flow-panel .flow-chart { flex: 3; min-width: 200px; overflow: hidden; position: relative; background: #fff;
  cursor: grab; touch-action: none; }
.flow-panel .flow-chart.dragging { cursor: grabbing; }
.flow-panel .flow-chart > svg { position: absolute; left: 0; top: 0; transform-origin: 0 0; user-select: none; }
.flow-panel .flow-details { flex: 2; min-width: 220px; overflow: auto; padding: 6px 10px; border-left: 1px solid var(--rule);
  font-size: 12.5px; }
.flow-panel .flow-details table { border-collapse: collapse; }
.flow-panel .flow-error { color: var(--error); white-space: pre-wrap; }`;

  function mount(host) {
    F.host = host;
    host.classList.add('flow-panel');
    if (!document.getElementById('flow-css')) document.head.append(h('style', { id: 'flow-css' }, CSS));
    F.style = h('style');
    F.chart = h('div', { class: 'flow-chart' });
    F.details = h('div', { class: 'flow-details' });
    const intro = h('details', { class: 'flow-intro' }, h('summary', { text: 'About this chart' }), h('span', { class: 'text' }));
    host.append(F.style,
      h('div', { class: 'flow-bar' },
        h('button', { text: 'Fit to window', title: 'Show the whole chart (the mouse wheel zooms, drag to pan).', onclick: fit }),
        h('button', { text: '100 %', onclick: () => zoomTo(1) }),
        h('button', { text: 'Save picture…', onclick: savePicture }),
        h('button', { text: 'Totals', title: 'Show the estimate totals and notes instead of a step.', onclick: () => select(null) })),
      intro, h('div', { class: 'flow-split' }, F.chart, F.details));
    F.intro = intro.querySelector('.text');
    wireChart();
    new ResizeObserver(() => { if (visible() && F.dirty) refresh(); }).observe(host);
    new ResizeObserver(keepCentre).observe(F.chart);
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
      F.intro.textContent = reply.intro;
      F.chart.innerHTML = reply.svg;   // server SVG: every text escaped there
      F.svg = F.chart.querySelector('svg');
      F.svg.style.width = `${F.svg.getAttribute('width')}px`;
      F.svg.style.height = `${F.svg.getAttribute('height')}px`;
      showDetails(reply.details, reply.selected);
      if (!F.opened) { F.opened = true; zoomTo(1); } else applyTransform();
    } catch (error) {
      F.chart.replaceChildren();
      F.details.replaceChildren(h('div', { class: 'flow-error', text: `The solve flow could not be drawn: ${error.message || error}` }));
      OS.showError(`Solve flow: ${error.message || error}`, error.traceback);
    } finally {
      F.loading = false;
      if (F.again) { F.again = false; refresh(); }
    }
  }

  function showDetails(html, selected) {
    F.selected = selected;
    F.details.innerHTML = html;   // app_state.flow_view HTML: every model text escaped there
    for (const box of F.chart.querySelectorAll('.flow-box')) box.classList.toggle('sel', box.dataset.key === selected);
  }

  async function select(key) {
    const token = ++F.detailsToken;
    try {
      const reply = await OS.api(`/api/flow/details${key ? `?key=${encodeURIComponent(key)}` : ''}`);
      if (token === F.detailsToken) showDetails(reply.details, reply.selected);
    } catch (error) {
      OS.showError(`Solve flow details: ${error.message || error}`, error.traceback);
    }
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

  function fit() {
    if (!F.svg) return;
    const { w, h: height } = chartSize();
    const cw = F.chart.clientWidth, ch = F.chart.clientHeight;
    if (cw < 10 || ch < 10 || !w || !height) return;
    zoomTo(Math.min(cw / w, ch / height));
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
      select(box ? box.dataset.key : null);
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
  }

  start();
})();
