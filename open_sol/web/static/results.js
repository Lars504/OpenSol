/* open_sol web GUI: Results panel (port of the data side of gui/results*.py). Every number comes from the server's
   /api/results routes (open_sol/web/results_api.py); big arrays arrive as binary through /array/<id>. Sub-tabs: Field
   (session field / snapshot maps on a canvas with colour bar), Curves (feature results: probes, spectra, far field, xy,
   tables), Sweep, Derived. Reloads on 'built' / 'study_finished'; View in browser opens /page/<id> in a new tab. */
'use strict';

(() => {
  const OS = window.OS;
  if (!OS || typeof OS.registerPanel !== 'function') throw new Error('results.js needs window.OS (load app.js first)');

  /* ------------------------------------------------------------------------------------------------ helpers */
  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === 'class') node.className = value;
      else if (key === 'text') node.textContent = value;
      else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? '' : value);
    }
    for (const child of children.flat()) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }
  const qs = (params) => Object.entries(params).filter(([, v]) => v !== null && v !== undefined && v !== '')
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`).join('&');
  function fmt(v) {
    if (v === null || v === undefined || !Number.isFinite(v)) return v === null || v === undefined ? '' : String(v);
    const a = Math.abs(v);
    if (a !== 0 && (a < 1e-3 || a >= 1e4)) return v.toExponential(3);
    return String(Number(v.toPrecision(5)));
  }
  // SI prefix for an axis of unit m / s / Hz: [scale, shown unit]
  const PREFIXES = [[1e-15, 'f'], [1e-12, 'p'], [1e-9, 'n'], [1e-6, 'µ'], [1e-3, 'm'], [1, ''], [1e3, 'k'],
                    [1e6, 'M'], [1e9, 'G'], [1e12, 'T']];
  function siScale(unit, values) {
    if (!['m', 's', 'Hz'].includes(unit)) return [1, unit];
    let big = 0;
    for (const v of values) if (Number.isFinite(v)) big = Math.max(big, Math.abs(v));
    if (!big) return [1, unit];
    let best = PREFIXES[0];
    for (const p of PREFIXES) if (big >= p[0] * 0.999) best = p;
    if (unit === 'm' && best[0] > 1) best = [1, ''];   // no km
    return [best[0], best[1] + unit];
  }
  const axisText = (label, unit) => (unit && unit !== '1' ? `${label} [${unit}]` : label);

  // typed array of a stored array id (apiBinary may hand an ArrayBuffer or a typed array)
  async function fetchArray(id, dtype) {
    const Kind = { float32: Float32Array, float64: Float64Array }[dtype];
    if (!Kind) throw new Error(`array ${id}: unsupported dtype ${dtype}`);
    const data = await OS.apiBinary(`/array/${id}`);
    if (data instanceof Kind) return data;
    if (data instanceof ArrayBuffer) return new Kind(data);
    if (ArrayBuffer.isView(data)) return new Kind(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength));
    throw new Error(`array ${id}: apiBinary returned ${Object.prototype.toString.call(data)}`);
  }

  // OSPlot series of a server xy plot ({x_label, x_unit, y_label, series: [{name, unit, x, y}]}), x scaled to SI prefix
  async function plotSeries(plot) {
    await loadPlotStyle();   // drawPlot (sync) reads the cached style
    const xs = await Promise.all(plot.series.map((s) => fetchArray(s.x, 'float64')));
    const ys = await Promise.all(plot.series.map((s) => fetchArray(s.y, 'float64')));
    const [scale, unit] = siScale(plot.x_unit, xs.length ? xs[0] : []);
    const series = plot.series.map((s, i) => ({
      name: s.unit && s.unit !== '1' ? `${s.name} [${s.unit}]` : s.name,
      x: scale === 1 ? xs[i] : Float64Array.from(xs[i], (v) => v / scale), y: ys[i] }));
    const units = [...new Set(plot.series.map((s) => s.unit).filter((u) => u && u !== '1'))];
    const ylabel = plot.y_label + (units.length === 1 && !plot.y_label.includes('[') ? ` [${units[0]}]` : '');
    return { series, options: { xlabel: axisText(plot.x_label, unit), ylabel, xlog: plot.log_x, ylog: plot.log_y,
                                title: plot.name } };
  }

  // the shared curve PlotStyle (app_settings 'curve_plot_style', as the Qt _SharedPlotStyle): read once, given to
  // every OSPlot so the screen and Export plot follow it; null entries are reset fields (PlotStyle default)
  let plotStyle = null, plotStylePromise = null;
  function loadPlotStyle() {
    if (!plotStylePromise) {
      plotStylePromise = OS.api('/api/settings').then((reply) => {
        const stored = reply.settings.curve_plot_style;
        if (!stored || typeof stored !== 'object') throw new Error('settings: curve_plot_style is not an object');
        plotStyle = Object.fromEntries(Object.entries(stored).filter(([, v]) => v !== null));
      }).catch((e) => { plotStylePromise = null; throw e; });   // retried by the next plot
    }
    return plotStylePromise;
  }

  // a holder's OSPlot destroyed (it observes the document root and the colour scheme) -> an empty holder
  function dropPlot(holder) {
    if (holder && holder.plot) holder.plot.destroy();
    return {};
  }

  // one OSPlot per host element, recreated only when its axes change (labels, log modes): data and title changes go
  // through setOptions / setSeries so the user's zoom survives a redraw (the Qt rule)
  function drawPlot(host, holder, data) {
    const { xlabel, ylabel, xlog, ylog } = data.options;
    const key = JSON.stringify({ xlabel, ylabel, xlog, ylog });
    if (!holder.plot || holder.key !== key) {
      if (holder.plot) holder.plot.destroy();
      host.replaceChildren();
      holder.plot = OSPlot.create(host, { ...data.options, style: plotStyle || {} });
      holder.key = key;
      host.append(el('button', { class: 'res-export', text: 'Export plot…', title: 'Write this plot as shown '
        + '(PDF, SVG, EPS or PNG)', onclick: () => exportPlot(holder) }));
    } else {
      holder.plot.setOptions(data.options);
    }
    holder.series = data.series;
    holder.title = data.options.title || '';
    holder.plot.setSeries(data.series);
  }

  // Export plot: WYSIWYG through POST /api/plot/export (plot_export.py); the path from a prompt (no file dialog
  // in OS) starting in the remembered export folder
  async function exportPlot(holder) {
    const plot = holder.plot;
    if (!plot || !holder.series) return;
    let start;
    try { start = await OS.api('/api/start_dir?kind=export'); } catch (e) { failed('Export plot: no start folder', e); return; }
    const stem = (holder.title || 'plot').replace(/[^\w.-]+/g, '_');
    const sep = start.directory.includes('\\') && !start.directory.includes('/') ? '\\' : '/';
    const path = window.prompt('Export plot to (.pdf, .svg, .eps or .png):',
      `${start.directory.replace(/[\\/]+$/, '')}${sep}${stem}.pdf`);
    if (path === null || !path.trim()) return;
    const series = holder.series.map((s) => ({ name: String(s.name ?? ''), x: Array.from(s.x), y: Array.from(s.y) }));
    let reply;
    try { reply = await OS.post('/api/plot/export', { view_state: plot.viewState(), series, path: path.trim() }); }
    catch (e) { failed('Export plot failed', e); return; }
    if (reply && reply.ok === false) { OS.notice(`Export plot failed: ${reply.error}`, true); return; }
    OS.notice(`Plot written to ${reply.path}`);
    OS.post('/api/start_dir', { path: reply.path, kind: 'export' }).catch((e) => failed('Export folder not remembered', e));
  }

  /* --------------------------------------------------------------------------------------------- colour maps */
  const STOPS = {
    viridis: ['#440154', '#472d7b', '#3b528b', '#2c728e', '#21918c', '#28ae80', '#5ec962', '#addc30', '#fde725'],
    inferno: ['#000004', '#1f0c48', '#550f6d', '#88226a', '#ba3655', '#e35933', '#f98e09', '#f5db4b', '#fcffa4'],
    RdBu_r: ['#053061', '#2166ac', '#4393c3', '#92c5de', '#f7f7f7', '#f4a582', '#d6604d', '#b2182b', '#67001f'],
    gray: ['#000000', '#ffffff'],
  };
  const LUTS = {};
  function lut(name) {
    if (!STOPS[name]) name = 'viridis';
    if (LUTS[name]) return LUTS[name];
    const stops = STOPS[name].map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));
    const table = new Uint8ClampedArray(256 * 3);
    for (let k = 0; k < 256; k++) {
      const t = (k / 255) * (stops.length - 1), i = Math.min(Math.floor(t), stops.length - 2), f = t - i;
      for (let c = 0; c < 3; c++) table[k * 3 + c] = stops[i][c] + (stops[i + 1][c] - stops[i][c]) * f;
    }
    return (LUTS[name] = table);
  }

  /* ------------------------------------------------------------------------------------------------ styles */
  document.head.append(el('style', { text: `
    .res { display: flex; flex-direction: column; height: 100%; min-height: 0; gap: 6px; }
    .res-tabs { display: flex; gap: 2px; flex-wrap: wrap; border-bottom: 1px solid var(--rule); }
    .res-tabs button { border: none; background: none; padding: 4px 10px; cursor: pointer; color: inherit; }
    .res-tabs button[aria-selected="true"] { border-bottom: 2px solid var(--accent); font-weight: 600; }
    .res-msg { font-size: 12px; opacity: 0.85; user-select: text; white-space: pre-wrap; }
    .res-msg.bad { color: var(--error); opacity: 1; }
    .res-body { flex: 1; min-height: 0; display: flex; flex-direction: column; }
    .res-page { flex: 1; min-height: 0; display: flex; flex-direction: column; gap: 6px; overflow: auto; }
    .res [hidden] { display: none !important; }
    .res-row { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
    .res-row select { max-width: 100%; }
    .res-plot { flex: 1; min-height: 220px; position: relative; }
    .res-export { position: absolute; left: 4px; top: 2px; z-index: 1; font-size: 11px; padding: 1px 6px; opacity: 0.8; }
    .res-map { display: flex; gap: 6px; flex: 1; min-height: 220px; }
    .res-map canvas.img { flex: 1; min-width: 0; width: 100%; height: 100%; image-rendering: pixelated; }
    .res-map canvas.bar { width: 64px; height: 100%; }
    .res-table { border-collapse: collapse; font-size: 12px; user-select: text; }
    .res-table th, .res-table td { border: 1px solid var(--rule); padding: 2px 6px; text-align: right; }
    .res-table th { position: sticky; top: 0; background: var(--panel); }
    .res-readout { font-size: 12px; min-height: 1.2em; font-variant-numeric: tabular-nums; }
  ` }));

  /* ------------------------------------------------------------------------------------------------- state */
  const R = {
    views: null,            // last GET /api/results
    tab: 'field',
    root: null, msg: null, tabs: {}, pages: {},
    loading: 0,             // token of the last views load (a later one wins)
    field: { data: null, values: null, holder: null },
    curves: { holder: {}, key: null },
    sweep: { holder: {} },
    derived: { holder: {}, seriesHolder: {} },
  };
  const TABS = [['field', 'Field'], ['curves', 'Curves & tables'], ['sweep', 'Sweep'], ['derived', 'Derived']];

  function setMessage(text, bad) {
    R.msg.textContent = text || '';
    R.msg.classList.toggle('bad', !!bad);
  }
  function failed(what, e) { OS.showError(what, e && e.message ? e.message : String(e), e && e.traceback); }

  /* ------------------------------------------------------------------------------------------------- mount */
  function mount(root) {
    R.root = root;
    R.msg = el('div', { class: 'res-msg' });
    const bar = el('div', { class: 'res-tabs', role: 'tablist' });
    const body = el('div', { class: 'res-body' });
    for (const [id, title] of TABS) {
      R.tabs[id] = el('button', { role: 'tab', text: title, onclick: () => selectTab(id) });
      R.pages[id] = el('div', { class: 'res-page', hidden: true });
      bar.append(R.tabs[id]);
      body.append(R.pages[id]);
    }
    root.replaceChildren(el('div', { class: 'res' }, bar, R.msg, body));
    buildField(R.pages.field);
    buildCurves(R.pages.curves);
    buildSweep(R.pages.sweep);
    buildDerived(R.pages.derived);
    selectTab(R.tab);
    loadViews();
  }

  function selectTab(id) {
    R.tab = id;
    for (const [tab] of TABS) {
      R.tabs[tab].setAttribute('aria-selected', String(tab === id));
      R.pages[tab].hidden = tab !== id;
    }
    showTab();
  }

  // content of the shown tab from the current views (each fetches only what it shows)
  function showTab() {
    if (!R.views) return;
    if (R.tab === 'field') showField();
    else if (R.tab === 'curves') showCurves();
    else if (R.tab === 'sweep') showSweep();
    else if (R.tab === 'derived' && !D.data && R.views.available && !R.views.busy) evaluateDerived(true);
  }

  async function loadViews() {
    const token = ++R.loading;
    let views;
    try { views = await OS.api('/api/results'); } catch (e) { failed('Results: could not list the result views', e); return; }
    if (token !== R.loading) return;
    R.views = views;
    const parts = [views.message || ''];
    if (views.out_of_date) parts.push('The model changed since these results: they are out of date.');
    if (views.busy) parts.push('A job is running: results update when it finishes.');
    setMessage(parts.filter(Boolean).join('\n'), !!views.out_of_date);
    R.tabs.sweep.hidden = !(views.sweep && views.sweep.length);
    R.tabs.curves.hidden = !(views.results && views.results.length);
    R.tabs.derived.hidden = !(views.derived_values.length || views.derived_curves.length || views.derived_series);
    if (R.tabs[R.tab].hidden) R.tab = 'field';
    D.data = null;   // derived values are evaluated again for the new results (on the Derived tab)
    fillFieldChoices();
    fillCurveChoices();
    fillSweepChoices();
    selectTab(R.tab);
  }

  /* ================================================================================================= Field */
  const F = {};
  function buildField(page) {
    F.physics = el('select', { title: 'Physics', onchange: () => { fillComponents(); showField(); } });
    F.component = el('select', { title: 'Field component', onchange: showField });
    F.axis = el('select', { title: 'Cut plane (3D)', onchange: () => { fillPositions(); showField(); } });
    F.position = el('select', { title: 'Cut position', onchange: showField });
    F.planeRow = el('span', { class: 'res-row' }, 'Cut', F.axis, F.position);
    F.snapshot = el('input', { type: 'range', min: '-1', max: '-1', value: '-1', step: '1',
                               title: 'Snapshot (leftmost: the current results state)',
                               oninput: () => { snapshotLabel(); }, onchange: showField });
    F.snapshotText = el('span', { class: 'res-msg' });
    F.unfold = el('input', { type: 'checkbox', onchange: showField });
    F.cmap = el('select', { title: 'Colour map', onchange: () => drawField() },
      ...['auto', 'viridis', 'inferno', 'RdBu_r', 'gray'].map((n) => el('option', { value: n, text: n })));
    F.browser = el('button', { text: 'View in browser', title: 'Write the interactive page of this field (a mode ' +
      'animation when its physics has one) and open it in a new tab', onclick: () => viewInBrowser() });
    F.image = el('canvas', { class: 'img' });
    F.bar = el('canvas', { class: 'bar' });
    F.readout = el('div', { class: 'res-readout' });
    F.image.addEventListener('mousemove', hover);
    F.image.addEventListener('mouseleave', () => { F.readout.textContent = ''; });
    new ResizeObserver(() => drawField()).observe(F.image);
    page.append(
      el('div', { class: 'res-row' }, F.physics, F.component),
      F.planeRow,
      el('div', { class: 'res-row' }, 'Snapshot', F.snapshot, F.snapshotText),
      el('div', { class: 'res-row' }, el('label', {}, F.unfold, ' Unfold mirror planes'), F.cmap, F.browser),
      el('div', { class: 'res-map' }, F.image, F.bar),
      F.readout);
  }

  function fillSelect(select, items, keep) {
    const previous = keep ? select.value : null;
    select.replaceChildren(...items.map(([value, text]) => el('option', { value, text })));
    if (previous !== null && items.some(([value]) => value === previous)) select.value = previous;
  }

  function fillFieldChoices() {
    const v = R.views;
    const fields = (v && v.fields) || [];
    const physics = [...new Set(fields.map((f) => f.physics))];
    const labels = Object.fromEntries(((v && v.physics) || []).map((p) => [p.name, `${p.name} (${p.label})`]));
    const had = F.physics.value;
    fillSelect(F.physics, physics.map((p) => [p, labels[p] || p]), true);
    if (!had) {   // first fill: the physics of the first primary field
      const primary = fields.find((f) => f.primary);
      if (primary) F.physics.value = primary.physics;
    }
    fillComponents(true);
    const planes = v && v.planes;
    F.planeRow.hidden = !planes;
    if (planes) {
      fillSelect(F.axis, [['z', 'Horizontal (xy at z)'], ['y', 'Front (xz at y)'], ['x', 'Side (yz at x)']]
        .filter(([axis]) => planes[axis] && planes[axis].length), true);
      fillPositions(true);
    }
    const snaps = v && v.snapshots;
    const count = snaps ? snaps.times.length : 0;
    F.snapshot.max = String(count - 1);
    F.snapshot.disabled = !count;
    if (Number(F.snapshot.value) > count - 1) F.snapshot.value = '-1';
    snapshotLabel();
  }

  function fillComponents(keep) {
    const fields = ((R.views && R.views.fields) || []).filter((f) => f.physics === F.physics.value);
    const before = F.component.value;
    fillSelect(F.component, fields.map((f) => [f.name, axisText(f.label, f.unit)]), keep);
    if (!keep || !fields.some((f) => f.name === before)) {
      const primary = fields.find((f) => f.primary);
      if (primary) F.component.value = primary.name;
    }
  }

  function fillPositions(keep) {
    const centres = (R.views && R.views.planes && R.views.planes[F.axis.value]) || [];
    const [scale, unit] = siScale('m', centres);
    const before = F.position.value;
    fillSelect(F.position, centres.map((c) => [String(c), `${F.axis.value} = ${fmt(c / scale)} ${unit}`]), keep);
    if (!keep || F.position.value !== before) F.position.selectedIndex = Math.floor(centres.length / 2);
  }

  function snapshotLabel() {
    const snaps = R.views && R.views.snapshots;
    const index = Number(F.snapshot.value);
    if (!snaps || !snaps.times.length) { F.snapshotText.textContent = 'No snapshots'; return; }
    if (index < 0) { F.snapshotText.textContent = `current state (${snaps.times.length} snapshots)`; return; }
    const label = snaps.labels[index];
    const key = `${F.physics.value}.${F.component.value}`;
    const kept = (snaps.solutions[index] || []).includes(F.physics.value) || snaps.stored_fields.includes(key);
    F.snapshotText.textContent = `${index + 1}/${snaps.times.length}: ${label || `t = ${fmt(snaps.times[index])} s`}`
      + (kept ? '' : ' (field not stored)');
  }

  function fieldQuery() {
    const query = { physics: F.physics.value, component: F.component.value };
    if (R.views && R.views.planes && F.axis.value) query.plane = `${F.axis.value}:${F.position.value}`;
    if (Number(F.snapshot.value) >= 0) query.snapshot = F.snapshot.value;
    if (F.unfold.checked) query.unfold = '1';
    return query;
  }

  let fieldToken = 0;
  async function showField() {
    snapshotLabel();
    const v = R.views;
    if (!v || !v.available || !F.physics.value || !F.component.value) {
      F.data = null; drawField(); return;
    }
    if (v.busy) return;
    const token = ++fieldToken;
    let reply;
    try { reply = await OS.api(`/api/results/field?${qs(fieldQuery())}`); }
    catch (e) { failed('Results: field not fetched', e); return; }
    if (token !== fieldToken) return;
    if (!reply.available) { setMessage(reply.message, true); return; }
    if (reply.note) OS.notice(reply.note, true);
    let values;
    try { values = await fetchArray(reply.array_id, reply.dtype); }
    catch (e) { failed('Results: field values not fetched', e); return; }
    if (token !== fieldToken) return;
    F.data = reply;
    F.values = values;
    drawField();
    // the canvas field view shows the same field (canvas.js posts it to /api/scene/field)
    window.dispatchEvent(new CustomEvent('os:field-shown', { detail: { physics: reply.physics,
      component: reply.component, plane: reply.plane ? `${reply.plane[0]}:${reply.plane[1]}` : null,
      snapshot: reply.snapshot, unfold: F.unfold.checked, colormap: F.cmap.value === 'auto' ? null : F.cmap.value } }));
  }

  function fieldCmap() {
    const chosen = F.cmap.value;
    if (chosen !== 'auto') return chosen;
    return F.data && F.data.signed ? 'RdBu_r' : (F.data && STOPS[F.data.cmap] ? F.data.cmap : 'viridis');
  }

  // layout of the image in the canvas: physical aspect kept, centred
  function imageBox(canvas, data) {
    const [u0, u1, v0, v1] = data.extent;
    const w = canvas.width, h = canvas.height, aspect = Math.abs((u1 - u0) / (v1 - v0)) || 1;
    let bw = w, bh = w / aspect;
    if (bh > h) { bh = h; bw = h * aspect; }
    return { x: (w - bw) / 2, y: (h - bh) / 2, w: bw, h: bh };
  }

  function drawField() {
    const canvas = F.image, bar = F.bar, dpr = window.devicePixelRatio || 1;
    for (const c of [canvas, bar]) {
      c.width = Math.max(1, Math.round(c.clientWidth * dpr));
      c.height = Math.max(1, Math.round(c.clientHeight * dpr));
    }
    const ctx = canvas.getContext('2d'), bctx = bar.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    bctx.clearRect(0, 0, bar.width, bar.height);
    const data = F.data;
    if (!data || !F.values) return;
    const [nu, nv] = data.shape, values = F.values, table = lut(fieldCmap());
    const [low, high] = data.levels || [0, 1];
    const span = high - low || 1;
    const image = new ImageData(nu, nv);
    const pixels = image.data;
    for (let iu = 0; iu < nu; iu++) {
      for (let iv = 0; iv < nv; iv++) {
        const value = values[iu * nv + iv], p = ((nv - 1 - iv) * nu + iu) * 4;   // v up
        if (!Number.isFinite(value)) { pixels[p + 3] = 0; continue; }
        const k = Math.max(0, Math.min(255, Math.round(((value - low) / span) * 255))) * 3;
        pixels[p] = table[k]; pixels[p + 1] = table[k + 1]; pixels[p + 2] = table[k + 2]; pixels[p + 3] = 255;
      }
    }
    const tile = document.createElement('canvas');
    tile.width = nu; tile.height = nv;
    tile.getContext('2d').putImageData(image, 0, 0);
    const box = imageBox(canvas, data);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tile, box.x, box.y, box.w, box.h);
    // colour bar: gradient + low / mid / high labels
    const ink = getComputedStyle(R.root).color || '#000';
    const top = 8 * dpr, bottom = bar.height - 8 * dpr, gw = 14 * dpr;
    for (let y = top; y < bottom; y++) {
      const k = Math.round(((bottom - y) / (bottom - top)) * 255) * 3;
      bctx.fillStyle = `rgb(${table[k]},${table[k + 1]},${table[k + 2]})`;
      bctx.fillRect(2 * dpr, y, gw, 1);
    }
    bctx.fillStyle = ink;
    bctx.font = `${10 * dpr}px sans-serif`;
    bctx.textBaseline = 'middle';
    for (const [f, value] of [[0, high], [0.5, (low + high) / 2], [1, low]]) {
      bctx.fillText(fmt(value), gw + 5 * dpr, top + f * (bottom - top));
    }
    bctx.save();
    bctx.translate(bar.width - 4 * dpr, (top + bottom) / 2);
    bctx.rotate(-Math.PI / 2);
    bctx.textAlign = 'center';
    bctx.fillText(axisText(data.label, data.unit), 0, 0);
    bctx.restore();
    const when = data.time_label || (data.time ? `t = ${fmt(data.time)} s` : '');
    F.readout.textContent = `${data.physics}.${data.component}${when ? ' at ' + when : ''}`
      + (data.plane ? `, ${data.plane[0]} = ${fmt(data.plane[1])} m` : '') + (data.mesh ? `, mesh '${data.mesh}'` : '');
  }

  function hover(event) {
    const data = F.data;
    if (!data || !F.values) return;
    const dpr = window.devicePixelRatio || 1, rect = F.image.getBoundingClientRect();
    const box = imageBox(F.image, data);
    const px = (event.clientX - rect.left) * dpr - box.x, py = (event.clientY - rect.top) * dpr - box.y;
    if (px < 0 || py < 0 || px >= box.w || py >= box.h) { F.readout.textContent = ''; return; }
    const [nu, nv] = data.shape, [u0, u1, v0, v1] = data.extent;
    const iu = Math.min(nu - 1, Math.floor((px / box.w) * nu)), iv = Math.min(nv - 1, Math.floor((1 - py / box.h) * nv));
    const u = u0 + ((iu + 0.5) / nu) * (u1 - u0), v = v0 + ((iv + 0.5) / nv) * (v1 - v0);
    const [scale, unit] = siScale('m', [u0, u1, v0, v1]);
    F.readout.textContent = `${data.axes[0]} = ${fmt(u / scale)} ${unit}, ${data.axes[1]} = ${fmt(v / scale)} ${unit}: `
      + `${fmt(F.values[iu * nv + iv])}${data.unit && data.unit !== '1' ? ' ' + data.unit : ''}`;
  }

  async function viewInBrowser(fields) {
    if (!F.physics.value || !F.component.value) { OS.notice('Nothing to view in the browser: show a field first', true); return; }
    // open the tab now (inside the click): browsers block window.open after an await
    const tab = window.open('', '_blank');
    const body = { field: `${F.physics.value}.${F.component.value}` };
    if (fields) body.fields = fields;
    let reply;
    try { reply = await OS.post('/api/results/export_html', body); }
    catch (e) { if (tab) tab.close(); failed('View in browser failed', e); return; }
    if (!reply.available) { if (tab) tab.close(); OS.notice(reply.message, true); return; }
    if (reply.too_large) {   // a mode animation past the size cap: choose the groups to keep
      if (tab) tab.close();
      const names = Object.keys(reply.sizes);
      const text = names.map((n) => `${n}: ${(reply.sizes[n] / 1e6).toFixed(0)} MB`).join('\n');
      const answer = window.prompt(`The mode page would be large (limit ${(reply.max_bytes / 1e6).toFixed(0)} MB):\n`
        + `${text}\nGroups to keep (comma separated):`, names.slice(0, 1).join(', '));
      if (answer === null) { OS.notice('View in browser cancelled'); return; }
      viewInBrowser(answer.split(',').map((s) => s.trim()).filter(Boolean));
      return;
    }
    if (tab) tab.location.href = reply.url; else window.open(reply.url, '_blank');
    OS.notice(`Opened ${reply.what} in a new tab (written to ${reply.path})`);
  }

  /* ================================================================================================ Curves */
  const C = {};
  function buildCurves(page) {
    C.result = el('select', { title: 'Feature result', onchange: showCurves });
    C.plotChoice = el('select', { title: 'Plot (far field: one per wavelength)', onchange: () => drawCurves() });
    C.plot = el('div', { class: 'res-plot' });
    C.table = el('div', { style: 'overflow:auto; max-height: 40%' });
    page.append(el('div', { class: 'res-row' }, C.result, C.plotChoice), C.plot, C.table);
  }

  function fillCurveChoices() {
    const results = (R.views && R.views.results) || [];
    const before = C.result.value;
    const groups = {};
    for (const r of results) (groups[r.group] = groups[r.group] || []).push(r);
    C.result.replaceChildren(...Object.entries(groups).map(([group, items]) =>
      el('optgroup', { label: group }, ...items.map((r) => el('option', { value: r.key, text: r.key,
        disabled: !r.curves, title: r.curves ? r.kind : `${r.kind}: shown in View in browser` })))));
    if (results.some((r) => r.key === before && r.curves)) C.result.value = before;
    else { const first = results.find((r) => r.curves); if (first) C.result.value = first.key; }
    C.data = null;
  }

  let curveToken = 0;
  async function showCurves() {
    const v = R.views;
    if (!v || !v.available || v.busy || !C.result.value) return;
    const token = ++curveToken;
    let reply;
    try { reply = await OS.api(`/api/results/curves?${qs({ key: C.result.value })}`); }
    catch (e) { failed(`Results: ${C.result.value} not fetched`, e); return; }
    if (token !== curveToken) return;
    if (!reply.available) { setMessage(reply.message, true); return; }
    C.data = reply;
    const before = C.plotChoice.value;
    fillSelect(C.plotChoice, reply.plots.map((p, i) => [String(i), p.name]), false);
    if (reply.plots[Number(before)] && reply.plots.length > 1) C.plotChoice.value = before;
    C.plotChoice.hidden = reply.plots.length < 2;
    C.table.replaceChildren();
    if (reply.table) C.table.append(tableElement(reply.table.columns, reply.table.rows));
    drawCurves();
  }

  async function drawCurves() {
    const plot = C.data && C.data.plots[Number(C.plotChoice.value) || 0];
    if (!plot) { C.plot.replaceChildren(el('div', { class: 'res-msg', text: 'Nothing to draw.' })); R.curves.holder = dropPlot(R.curves.holder); return; }
    try { drawPlot(C.plot, R.curves.holder, await plotSeries(plot)); }
    catch (e) { failed('Results: curve not drawn', e); }
  }

  function tableElement(columns, rows) {
    return el('table', { class: 'res-table' },
      el('thead', {}, el('tr', {}, ...columns.map((c) => el('th', { text: c })))),
      el('tbody', {}, ...rows.map((row) => el('tr', {}, ...row.map((cell) =>
        el('td', { text: typeof cell === 'number' ? fmt(cell) : cell === null ? 'NaN' : String(cell) }))))));
  }

  /* ================================================================================================= Sweep */
  const W = {};
  function buildSweep(page) {
    W.choice = el('select', { title: 'Quantity plotted against the swept parameter', onchange: showSweep });
    W.plot = el('div', { class: 'res-plot' });
    page.append(el('div', { class: 'res-row' }, W.choice), W.plot);
  }

  function fillSweepChoices() {
    const entries = (R.views && R.views.sweep) || [];
    fillSelect(W.choice, entries.map((e, i) => [String(i), e.label]), true);
  }

  let sweepToken = 0;
  async function showSweep() {
    if (!R.views || !(R.views.sweep || []).length || W.choice.value === '') return;
    const token = ++sweepToken;
    let reply;
    try { reply = await OS.api(`/api/results/sweep?${qs({ index: W.choice.value })}`); }
    catch (e) { failed('Results: sweep plot not fetched', e); return; }
    if (token !== sweepToken) return;
    if (!reply.available) { W.plot.replaceChildren(el('div', { class: 'res-msg', text: reply.message })); R.sweep.holder = dropPlot(R.sweep.holder); return; }
    try { drawPlot(W.plot, R.sweep.holder, await plotSeries(reply.plot)); }
    catch (e) { failed('Results: sweep plot not drawn', e); }
  }

  /* =============================================================================================== Derived */
  const D = {};
  function buildDerived(page) {
    D.evaluate = el('button', { text: 'Evaluate', title: "Evaluate the model's derived values and curves on the "
      + 'current results (their current definitions)', onclick: () => evaluateDerived(false) });
    D.table = el('div', { style: 'overflow:auto' });
    D.curveChoice = el('select', { title: 'Derived curve plot', onchange: drawDerivedCurve });
    D.curveNotes = el('div', { class: 'res-msg' });
    D.curvePlot = el('div', { class: 'res-plot' });
    D.seriesPlot = el('div', { class: 'res-plot' });
    page.append(el('div', { class: 'res-row' }, D.evaluate), D.table,
      el('div', { class: 'res-row' }, D.curveChoice), D.curveNotes, D.curvePlot, D.seriesPlot);
  }

  let derivedToken = 0;
  async function evaluateDerived(quiet) {
    const token = ++derivedToken;
    let reply;
    try { reply = await OS.api('/api/results/derived'); }
    catch (e) { failed('Results: derived values not evaluated', e); return; }
    if (token !== derivedToken) return;
    if (!reply.available && !quiet) OS.notice(reply.message, true);
    D.data = reply;
    const columns = ['name', 'expression', 'operation', 'value', 'reference', 'relative error', 'tolerance'];
    D.table.replaceChildren(tableElement(columns, reply.rows.map((r) => [
      r.name, r.expression, r.operation, r.value === null ? (r.error ? 'failed' : '') : r.value,
      r.reference === null ? (r.reference_error ? 'failed' : '') : r.reference,
      r.relative_error === null ? '' : r.relative_error,
      r.tolerance === null ? '' : `${fmt(r.tolerance)}${r.verdict ? ': ' + r.verdict : ''}`])));
    // failures as row tooltips (selectable text stays in the cells)
    D.table.querySelectorAll('tbody tr').forEach((tr, i) => {
      const r = reply.rows[i];
      const tip = [r.error, r.reference_error].filter(Boolean).join('\n');
      if (tip) tr.title = tip;
    });
    fillSelect(D.curveChoice, reply.curves.map((c, i) => [String(i), c.plot]), true);
    D.curveChoice.hidden = !reply.curves.length;
    drawDerivedCurve();
    if (reply.series_plot) {
      D.seriesPlot.hidden = false;
      try { drawPlot(D.seriesPlot, R.derived.seriesHolder, await plotSeries(reply.series_plot)); }
      catch (e) { failed('Results: derived series not drawn', e); }
    } else { D.seriesPlot.hidden = true; D.seriesPlot.replaceChildren(); R.derived.seriesHolder = dropPlot(R.derived.seriesHolder); }
  }

  async function drawDerivedCurve() {
    const entry = D.data && D.data.curves[Number(D.curveChoice.value) || 0];
    D.curvePlot.hidden = !entry;
    if (!entry) { D.curveNotes.textContent = ''; return; }
    const errors = Object.entries(entry.errors).map(([name, text]) => `${name}: ${text}`);
    D.curveNotes.textContent = [...entry.notes, ...(errors.length ? ['Not drawn: ' + errors.join('; ')] : [])].join('\n');
    D.curveNotes.classList.toggle('bad', errors.length > 0);
    if (!entry.xy) { D.curvePlot.replaceChildren(); R.derived.holder = dropPlot(R.derived.holder); return; }
    try { drawPlot(D.curvePlot, R.derived.holder, await plotSeries(entry.xy)); }
    catch (e) { failed('Results: derived curve not drawn', e); }
  }

  /* ================================================================================================ events */
  let reloadPending = false;
  function scheduleReload() {   // several events in one burst (built + study_finished): one reload
    if (reloadPending) return;
    reloadPending = true;
    setTimeout(() => { reloadPending = false; if (R.root) loadViews(); }, 0);
  }
  for (const type of ['built', 'study_finished', 'study_failed', 'build_failed', 'study_started']) {
    OS.on(type, scheduleReload);
  }

  OS.registerPanel('results', {
    title: 'Results', area: 'right', order: 50, mount,
    update(state) {   // the out-of-date note follows document edits; the data follows the events above
      if (!R.root || !R.views) return;
      const run = state && (state.run_state || state.run);
      if (run && typeof run.running === 'boolean' && run.running !== R.views.busy) scheduleReload();
    },
  });
})();
