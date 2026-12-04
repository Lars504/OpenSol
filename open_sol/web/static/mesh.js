/* open_sol web GUI: mesh preview and model estimates (ports gui/mesh_preview.py and the mesh form's estimate texts).
   Server side: open_sol/web/mesh_api.py (GET /api/estimates, POST /api/mesh/preview | built_counts |
   memory_override). Panels:
     'estimates' (middle, order 50): memory bars against the budgets (red over budget), the memory verdict and the
                 'Override memory warning' tick box, tables of the meshes, memory by mesh / physics / owner, run times.
     'mesh'      (right, order 10): Preview draws the selected mesh's edges (element meshes: segments meshed on the
                 worker; 3D: a plane cut; tensor meshes: grid lines) on a HiDPI canvas; drag pans, wheel zooms about
                 the cursor, double-click fits; equal aspect. One Path2D per data set, built once in normalised
                 coordinates (canvas transforms are float32 in some browsers: metre-sized coordinates times a large
                 scale lose precision), stroked once per frame.
   Uses only window.OS (contract at the top of app.js). */
'use strict';
(() => {
  const OS = window.OS;
  if (!OS) throw new Error('mesh.js: window.OS missing (load app.js first)');

  // as gui.helpers.MESH_COLORS (by index in spec.meshes)
  const MESH_COLORS = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e', '#17becf', '#8c564b', '#e377c2'];
  const meshColor = (index) => (index >= 0 ? MESH_COLORS[index % MESH_COLORS.length] : '#808080');
  const REFRESH_DELAY_MS = 120;

  /* ---------------------------------------------------------------------------------------------- helpers */
  function h(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === 'text') node.textContent = value;
      else if (key === 'class') node.className = value;
      else if (key === 'style') node.style.cssText = value;
      else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
      else if (key in node && typeof value !== 'string') node[key] = value;
      else node.setAttribute(key, value === true ? '' : value);
    }
    for (const child of children.flat()) {
      if (child === undefined || child === null || child === false || child === '') continue;
      node.append(child instanceof Node ? child : String(child));
    }
    return node;
  }
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#888';
  const SI = [[1e3, 'k'], [1, ''], [1e-3, 'm'], [1e-6, 'µ'], [1e-9, 'n'], [1e-12, 'p'], [1e-15, 'f']];
  function fmtSI(value, unit) {
    if (value === null || value === undefined) return '';
    if (!Number.isFinite(value)) return String(value);
    if (value === 0) return `0 ${unit}`;
    const a = Math.abs(value);
    const [scale, prefix] = SI.find(([s]) => a >= s * 0.9995) || SI[SI.length - 1];
    return `${Number((value / scale).toPrecision(3))} ${prefix}${unit}`;
  }
  const fmtInt = (n) => (n === null || n === undefined ? '' : Number(n).toLocaleString('en-US'));
  function fmtBytes(n) {   // as core.gpu_memory.format_bytes
    if (n === null || n === undefined) return 'n/a';
    const a = Math.abs(n);
    if (a < 1024) return `${n} B`;
    if (a < 1024 ** 2) return `${(n / 1024).toFixed(1)} KiB`;
    if (a < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MiB`;
    return `${(n / 1024 ** 3).toFixed(2)} GiB`;
  }
  function table(columns, rows) {
    return h('table', { class: 'mesh-table' },
      h('thead', {}, h('tr', {}, columns.map((c) => h('th', { text: c })))),
      h('tbody', {}, rows.map((cells) => h('tr', {}, cells.map((c) => (c instanceof Node && c.tagName === 'TD' ? c
        : h('td', {}, c)))))));
  }
  const swatch = (index) => h('span', { class: 'mesh-swatch', style: `background:${meshColor(index)}` });

  document.head.append(h('style', { text: `
    .mesh-est { padding: 8px 12px; overflow: auto; height: 100%; box-sizing: border-box; }
    .mesh-est h3 { font-size: 12px; font-weight: 600; color: var(--ink-2); margin: 14px 0 6px;
                   text-transform: uppercase; letter-spacing: .04em; }
    .mesh-est h3:first-child { margin-top: 2px; }
    .mesh-table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 12px; }
    .mesh-table th { text-align: left; color: var(--ink-3); font-weight: 500; border-bottom: 1px solid var(--rule);
                     padding: 3px 8px 3px 0; white-space: nowrap; }
    .mesh-table td { border-bottom: 1px solid var(--rule); padding: 3px 8px 3px 0; vertical-align: top; }
    .mesh-swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px;
                   vertical-align: -1px; }
    .mesh-bar { margin: 6px 0 10px; }
    .mesh-bar .label { display: flex; justify-content: space-between; gap: 12px; font-size: 12px; }
    .mesh-bar .track { position: relative; height: 10px; border-radius: 5px; background: var(--panel-2);
                       border: 1px solid var(--rule); overflow: hidden; margin-top: 3px; }
    .mesh-bar .fill { position: absolute; inset: 0 auto 0 0; background: var(--accent); }
    .mesh-bar.over .fill { background: var(--error); }
    .mesh-bar.over .label { color: var(--error); font-weight: 600; }
    .mesh-bad { color: var(--error); }
    .mesh-warn { color: var(--warning); }
    .mesh-dim { color: var(--ink-3); }
    .mesh-pane { display: flex; flex-direction: column; height: 100%; min-height: 0; }
    .mesh-bar-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; padding: 6px 8px;
                    border-bottom: 1px solid var(--rule); font-size: 12px; }
    .mesh-bar-row .grow { flex: 1; }
    .mesh-host { position: relative; flex: 1; min-height: 0; overflow: hidden; }
    .mesh-host canvas { position: absolute; inset: 0; width: 100%; height: 100%; touch-action: none; cursor: grab; }
    .mesh-host canvas.dragging { cursor: grabbing; }
    .mesh-host .mesh-empty { position: absolute; inset: 0; display: flex; align-items: center;
                             justify-content: center; color: var(--ink-3); padding: 16px; text-align: center; }
    .mesh-status { padding: 4px 8px; font-size: 12px; color: var(--ink-2); border-top: 1px solid var(--rule);
                   font-variant-numeric: tabular-nums; min-height: 1.4em; }
  ` }));

  /* ------------------------------------------------------------------------------- shared estimates fetch */
  let estimates = null;        // last GET /api/estimates
  let fetchTimer = 0, fetching = false, fetchAgain = false;
  const estimateListeners = [];
  function scheduleEstimates() {
    clearTimeout(fetchTimer);
    fetchTimer = setTimeout(fetchEstimates, REFRESH_DELAY_MS);
  }
  async function fetchEstimates() {
    if (fetching) { fetchAgain = true; return; }
    fetching = true;
    try {
      estimates = await OS.api('/api/estimates');
      for (const fn of estimateListeners) fn(estimates);
    } catch (err) {
      OS.showError(`Estimates: ${err.message}`, err.traceback);
    } finally {
      fetching = false;
      if (fetchAgain) { fetchAgain = false; scheduleEstimates(); }
    }
  }
  OS.on('issues', scheduleEstimates);   // set_element_counts, budget moves: issues_invalidated

  // built element meshes (and those a failed build kept) -> set_element_counts (mesh_preview._on_built)
  async function fetchBuiltCounts(data) {
    if (data && data.current === false) return;
    try { await OS.post('/api/mesh/built_counts', {}); }
    catch (err) { OS.showError(`Built mesh counts: ${err.message}`, err.traceback); }
  }
  OS.on('built', fetchBuiltCounts);
  OS.on('build_failed', fetchBuiltCounts);
  OS.on('study_finished', fetchBuiltCounts);

  /* -------------------------------------------------------------------------------------- Estimates panel */
  const estHost = h('div', { class: 'mesh-est' }, h('div', { class: 'mesh-dim', text: 'Estimating…' }));

  function memoryBar(bar) {
    const fraction = bar.fraction === null ? 0 : Math.min(1, bar.fraction);
    return h('div', { class: `mesh-bar${bar.over ? ' over' : ''}` },
      h('div', { class: 'label' }, h('span', { text: bar.label }), h('span', { class: 'num', text: bar.text })),
      h('div', { class: 'track', title: bar.budget === null ? 'budget not known yet (the worker reports it)' : '' },
        h('div', { class: 'fill', style: `width:${(100 * fraction).toFixed(2)}%` })));
  }

  function renderEstimates(est) {
    const parts = [];
    // memory
    parts.push(h('h3', { text: est.several_meshes ? 'Memory (whole model)' : 'Memory' }));
    if (est.memory) {
      for (const bar of est.memory.bars) parts.push(memoryBar(bar));
      if (est.backend !== 'cpu' && est.memory.external_peak) {
        parts.push(h('div', { class: 'mesh-dim', text:
          `of which ${fmtBytes(est.memory.external_peak)} for the direct solver (outside the memory pool)` }));
      }
      if (est.backend !== 'cpu') {
        parts.push(h('div', { class: 'mesh-dim', text: est.memory.peak_in_build ? 'Peak reached while building.'
          : `Peak reached while running${est.memory.run_peak_phase ? ` (${est.memory.run_peak_phase})` : ''}.` }));
      } else {
        parts.push(h('div', { class: 'mesh-dim', text: 'The model runs on the processor.' }));
      }
    } else {
      parts.push(h('div', { class: 'mesh-bad', text:
        `Memory not estimated${est.memory_error ? `: ${est.memory_error}` : ' (see the Validation tab)'}` }));
    }
    if (est.fit_error) parts.push(h('div', { class: 'mesh-bad', text: `Fitting the solvers to the budget failed: ${est.fit_error}` }));
    const verdict = est.verdict;
    if (verdict && verdict.over) {
      const which = [verdict.gpu_over ? 'graphics card' : '', verdict.host_over ? 'processor' : ''].filter(Boolean).join(' and ');
      parts.push(h('div', { class: 'mesh-bad', text:
        `Over the ${which} memory budget (largest part: mesh '${verdict.mesh}').` +
        (est.override.on ? ' Overridden: the model is built and run anyway.' : ' Compute is refused until it fits or the warning is overridden.') }));
    }
    if (verdict && verdict.pending.length) {
      parts.push(h('div', { class: 'mesh-warn', text:
        `Element counts of ${verdict.pending.map((n) => `'${n}'`).join(', ')} are estimated from the sizes; ` +
        'Preview (Mesh panel) or Build makes the memory estimate that of the real mesh.' }));
    }
    if (est.override.offered) {
      const box = h('input', { type: 'checkbox', checked: est.override.on, onchange: async () => {
        box.disabled = true;
        try { await OS.post('/api/mesh/memory_override', { on: box.checked }); }
        catch (err) { OS.showError(`Override memory warning: ${err.message}`, err.traceback); box.checked = !box.checked; }
        finally { box.disabled = false; }
      } });
      parts.push(h('label', { style: 'display:block;margin:6px 0',
        title: 'Ticked, the model is built and run anyway and the memory error becomes a warning: for a model whose ' +
               'estimate is known to be too high. The solvers still stop cleanly when the memory really runs out.' },
      box, ` Override memory warning (mesh '${est.override.mesh}')`));
    }
    // meshes
    parts.push(h('h3', { text: 'Meshes' }));
    parts.push(table(['Mesh', 'Kind', 'Size', 'Nodes', 'Smallest', 'Largest', 'Time step', 'Counts'],
      est.meshes.map((m) => {
        const name = h('td', {}, swatch(m.index), m.name, m.used ? '' : h('span', { class: 'mesh-dim', text: ' (unused)' }));
        if (m.error) return [name, h('td', { class: 'mesh-bad', colspan: 7, text: m.error })];
        const free = m.element;
        return [name, m.kind_text, m.size_text, free ? fmtInt(m.n_nodes) : '',
          fmtSI(free ? m.h_min : m.dx_min, 'm'), fmtSI(free ? m.h_max : m.dx_max, 'm'),
          m.dt === null ? '' : fmtSI(m.dt, 's'),
          free ? h('td', { class: m.counts_built ? '' : 'mesh-warn',
            text: m.counts_built ? 'built mesh' : 'from the sizes' }) : (m.uniform ? 'uniform' : 'graded')];
      })));
    for (const m of est.meshes) if (m.note) parts.push(h('div', { class: 'mesh-dim', text: `${m.name}: ${m.note}` }));
    // memory parts
    const partRows = (rows, key) => rows.map((p) => [p[key], est.backend !== 'cpu' ? p.device_text : '', p.host_text]);
    const partColumns = (first) => [first, est.backend !== 'cpu' ? 'Graphics card' : '', 'Processor'];
    if (est.memory_by_mesh.length) {
      parts.push(h('h3', { text: 'Memory by mesh' }));
      parts.push(table(partColumns('Mesh'), partRows(est.memory_by_mesh, 'mesh')));
    }
    if (est.memory_by_physics.length) {
      parts.push(h('h3', { text: 'Memory by physics' }));
      parts.push(table(partColumns('Physics'), partRows(est.memory_by_physics, 'physics')));
    }
    if (est.memory) {
      const ownerTable = (title, owners) => {
        if (!owners.length) return;
        parts.push(h('h3', { text: title }));
        parts.push(table(['Held by', 'Memory', 'Largest items'], owners.map((o) => [o.owner, o.text,
          h('td', { class: 'mesh-dim', text: o.items.slice(0, 3).map((i) => `${i.label} ${fmtBytes(i.bytes)}`).join('; ') })])));
      };
      ownerTable('Graphics card memory at the peak', est.memory.device_owners);
      ownerTable('Processor memory', est.memory.host_owners);
    }
    if (est.plain_roles.length) {
      parts.push(h('div', { class: 'mesh-warn', text:
        `To fit the budget, these solver jobs use their plain default solver: ${est.plain_roles.join(', ')}.` }));
    }
    // run time
    parts.push(h('h3', { text: 'Run time on this computer' }));
    const t = est.time;
    const timeRow = (label, item) => [label, h('td', { class: item.failed ? 'mesh-bad' : item.available ? '' : 'mesh-dim', text: item.text })];
    const rows = [timeRow('Whole study', t.study), timeRow('One run', t.run)];
    for (const [stage, item] of Object.entries(t.overheads)) rows.push(timeRow(stage === 'build' ? 'Building' : stage === 'output' ? 'Writing output' : stage, item));
    parts.push(table(['', 'Estimate'], rows));
    if (t.study.available && t.study.largest.length) {
      parts.push(h('h3', { text: 'Largest run-time items (whole study)' }));
      parts.push(table(['Work', 'Time', 'Detail'], t.study.largest.map((i) => [i.label, i.seconds_text,
        h('td', { class: 'mesh-dim', text: i.text })])));
    }
    estHost.replaceChildren(...parts);
  }
  estimateListeners.push((est) => {
    try { renderEstimates(est); } catch (err) { OS.showError(`Estimates panel: ${err.message}`, err.stack); }
  });

  let lastVersion = null;
  OS.registerPanel('estimates', { title: 'Estimates', area: 'middle', order: 50,
    mount: (host) => { host.append(estHost); },
    update: (state) => {
      if (!state || state.version === lastVersion) return;
      lastVersion = state.version;
      scheduleEstimates();
    } });

  /* ------------------------------------------------------------------------------------------- Mesh panel */
  const meshSelect = h('select', { title: 'Mesh to preview' });
  const axisSelect = h('select', { title: 'Plane of a 3D mesh: normal axis', hidden: true },
    ['z', 'y', 'x'].map((a) => h('option', { value: a, text: `cut ⟂ ${a}` })));
  const positionInput = h('input', { type: 'number', step: 'any', hidden: true, style: 'width:8em',
    title: 'Position of the cut plane [m] (empty: the middle of the window)', placeholder: 'middle' });
  const previewButton = h('button', { text: 'Preview', title: 'Mesh the selected mesh (on the worker) and draw it; ' +
    'its element counts then make the memory estimate exact (Build mesh)' });
  const fitButton = h('button', { text: 'Fit', title: 'Fit the mesh into the view (double-click)' });
  const canvas = h('canvas');
  const emptyNote = h('div', { class: 'mesh-empty', text: 'Preview draws the selected mesh.' });
  const status = h('div', { class: 'mesh-status' });
  const host = h('div', { class: 'mesh-host' }, canvas, emptyNote);
  const pane = h('div', { class: 'mesh-pane' },
    h('div', { class: 'mesh-bar-row' }, meshSelect, axisSelect, positionInput, previewButton, fitButton,
      h('span', { class: 'grow' })),
    host, status);

  // drawing state: normalised coordinates n = (x - origin) / length
  let drawing = null;     // {reply, version, origin:[x, y], length, paths: {lines, ring, window}, bounds}
  const view = { cx: 0, cy: 0, scale: 1 };   // centre (normalised) and CSS px per normalised unit
  let frame = 0, statusText = '', cursorText = '';

  function setStatus(text) { statusText = text; status.textContent = [statusText, cursorText].filter(Boolean).join('   ·   '); }

  function selectedMesh() {
    return meshSelect.value || (estimates && estimates.meshes.length ? estimates.meshes[0].name : '');
  }
  function meshEntry(name) { return estimates ? estimates.meshes.find((m) => m.name === name) : undefined; }

  function fillMeshSelect(est) {
    const current = meshSelect.value;
    meshSelect.replaceChildren(...est.meshes.map((m) => h('option', { value: m.name, text: `${m.name} — ${m.kind_text || 'not estimated'}${m.size_text ? `, ${m.size_text}` : ''}`, style: `color:${meshColor(m.index)}` })));
    if (est.meshes.some((m) => m.name === current)) meshSelect.value = current;
    syncControls();
    if (drawing && drawing.reply.mesh === selectedMesh() && drawing.version !== lastVersion) {
      if (!drawing.reply.element) preview();   // cheap (the estimate's grid lines): follow the model
      else setStatus(`${drawing.reply.text} (the model changed since this preview: Preview again)`);
    }
  }
  function syncControls() {
    const m = meshEntry(selectedMesh());
    const threeD = !!(m && m.three_d);
    axisSelect.hidden = !threeD;
    positionInput.hidden = !(threeD && m.element);
  }
  estimateListeners.push((est) => {
    try { fillMeshSelect(est); } catch (err) { OS.showError(`Mesh panel: ${err.message}`, err.stack); }
  });
  meshSelect.addEventListener('change', syncControls);
  OS.on('select', (path) => {
    if (Array.isArray(path) && path[0] === 'mesh' && [...meshSelect.options].some((o) => o.value === path[1])) {
      meshSelect.value = path[1];
      syncControls();
    }
  });

  async function fetchFloats(id) {
    const buffer = await OS.apiBinary(`/array/${id}`);
    return new Float32Array(buffer);
  }

  let previewing = false;
  async function preview() {
    if (previewing) return;
    const mesh = selectedMesh();
    if (!mesh) { setStatus('The model has no mesh.'); return; }
    previewing = true;
    previewButton.disabled = true;
    const version = lastVersion;
    setStatus(`Meshing '${mesh}'…`);
    try {
      const body = { mesh, axis: axisSelect.hidden ? 'z' : axisSelect.value };
      if (!positionInput.hidden && positionInput.value !== '') body.position = Number(positionInput.value);
      const reply = await OS.post('/api/mesh/preview', body);
      let lines, ring;
      if (!reply.element) {
        const [xs, ys] = await Promise.all([fetchFloats(reply.x_lines_id), fetchFloats(reply.y_lines_id)]);
        lines = { xs, ys };
      } else {
        [lines, ring] = await Promise.all([fetchFloats(reply.segments_id), fetchFloats(reply.ring_segments_id)]);
      }
      const keepView = drawing && drawing.reply.mesh === reply.mesh && drawing.reply.kind === reply.kind
        && String(drawing.reply.plane_axes) === String(reply.plane_axes);
      drawing = makeDrawing(reply, lines, ring, version, keepView ? drawing : null);
      if (!keepView) fit();
      emptyNote.hidden = true;
      const extra = !reply.element ? ` (${reply.n_x_lines - 1} × ${reply.n_y_lines - 1} in the ${reply.plane_axes.join('-')} plane)`
        : `${reply.axis ? `, cut at ${reply.axis} = ${fmtSI(reply.position, 'm')}` : ''}${reply.thinned ? ', thinned: only region, outer and curved edges drawn' : ''}` +
          `${reply.seconds !== undefined ? ` (${fmtSI(reply.seconds, 's')}${reply.reused ? ', reused' : ''})` : ''}`;
      setStatus(`${reply.text}${extra}`);
      if (reply.element && reply.counts_applied === false) {
        OS.notice(`Mesh '${reply.mesh}': the model changed while meshing; its counts were kept for those inputs.`);
      }
    } catch (err) {
      setStatus(`Mesh '${mesh}' failed: ${err.message}`);
      OS.showError(`Mesh preview: ${err.message}`, err.traceback);
    } finally {
      previewing = false;
      previewButton.disabled = false;
    }
  }

  function makeDrawing(reply, lines, ring, version, previous) {
    const [ex0, ex1, ey0, ey1] = reply.extent;
    const origin = previous ? previous.origin : [(ex0 + ex1) / 2, (ey0 + ey1) / 2];
    const length = previous ? previous.length : (Math.max(ex1 - ex0, ey1 - ey0) || 1);
    const nx = (x) => (x - origin[0]) / length, ny = (y) => (y - origin[1]) / length;
    const paths = { lines: new Path2D(), ring: new Path2D(), window: new Path2D() };
    if (!reply.element) {
      const [y0, y1, x0, x1] = [ny(ey0), ny(ey1), nx(ex0), nx(ex1)];
      for (const x of lines.xs) { paths.lines.moveTo(nx(x), y0); paths.lines.lineTo(nx(x), y1); }
      for (const y of lines.ys) { paths.lines.moveTo(x0, ny(y)); paths.lines.lineTo(x1, ny(y)); }
    } else {
      const add = (path, a) => {
        for (let i = 0; i + 3 < a.length; i += 4) { path.moveTo(nx(a[i]), ny(a[i + 1])); path.lineTo(nx(a[i + 2]), ny(a[i + 3])); }
      };
      add(paths.lines, lines);
      add(paths.ring, ring);
    }
    const [w0, v0, w1, v1] = reply.window;
    paths.window.rect(nx(w0), ny(v0), nx(w1) - nx(w0), ny(v1) - ny(v0));
    return { reply, version, origin, length, paths, bounds: [nx(ex0), nx(ex1), ny(ey0), ny(ey1)] };
  }

  function canvasSize() {
    const rect = canvas.getBoundingClientRect();
    return [Math.max(1, rect.width), Math.max(1, rect.height)];
  }
  let needsFit = false;   // fit asked while the panel was hidden (no size): fit on the next resize
  function fit() {
    if (!drawing) return;
    const [w, hgt] = canvasSize();
    needsFit = w < 2 || hgt < 2;
    const [x0, x1, y0, y1] = drawing.bounds;
    view.cx = (x0 + x1) / 2;
    view.cy = (y0 + y1) / 2;
    view.scale = 0.92 * Math.min(w / Math.max(x1 - x0, 1e-12), hgt / Math.max(y1 - y0, 1e-12));
    redraw();
  }
  function redraw() { if (!frame) frame = requestAnimationFrame(draw); }

  function draw() {
    frame = 0;
    const dpr = window.devicePixelRatio || 1;
    const [w, hgt] = canvasSize();
    const width = Math.round(w * dpr), height = Math.round(hgt * dpr);
    if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, width, height);
    if (!drawing) return;
    const s = view.scale * dpr;   // device px per normalised unit; y up
    ctx.setTransform(s, 0, 0, -s, width / 2 - s * view.cx, height / 2 + s * view.cy);
    ctx.lineWidth = 1 / view.scale;      // 1 CSS px
    ctx.lineJoin = 'miter';
    const color = meshColor(meshEntry(drawing.reply.mesh) ? meshEntry(drawing.reply.mesh).index : -1);
    ctx.globalAlpha = 0.45;
    ctx.strokeStyle = css('--ink-3');
    ctx.stroke(drawing.paths.ring);
    ctx.globalAlpha = 0.9;
    ctx.strokeStyle = drawing.reply.element ? color : css('--ink-2');
    ctx.stroke(drawing.paths.lines);
    ctx.globalAlpha = 1;
    ctx.lineWidth = 2 / view.scale;
    ctx.strokeStyle = css('--accent');
    ctx.stroke(drawing.paths.window);
  }

  // pan / zoom
  let drag = null;
  canvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || !drawing) return;
    drag = { x: e.clientX, y: e.clientY, cx: view.cx, cy: view.cy };
    canvas.setPointerCapture(e.pointerId);
    canvas.classList.add('dragging');
  });
  canvas.addEventListener('pointermove', (e) => {
    if (drag) {
      view.cx = drag.cx - (e.clientX - drag.x) / view.scale;
      view.cy = drag.cy + (e.clientY - drag.y) / view.scale;
      redraw();
    }
    if (drawing) {
      const [x, y] = worldAt(e);
      const [u, v] = drawing.reply.plane_axes || ['x', 'y'];
      cursorText = `${u} = ${fmtSI(x, 'm')}, ${v} = ${fmtSI(y, 'm')}`;
      setStatus(statusText);
    }
  });
  const endDrag = () => { drag = null; canvas.classList.remove('dragging'); };
  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', endDrag);
  canvas.addEventListener('pointerleave', () => { cursorText = ''; setStatus(statusText); });
  canvas.addEventListener('dblclick', fit);
  canvas.addEventListener('wheel', (e) => {
    if (!drawing) return;
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left - rect.width / 2, py = e.clientY - rect.top - rect.height / 2;
    const before = [view.cx + px / view.scale, view.cy - py / view.scale];
    const factor = Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015));
    view.scale = Math.min(Math.max(view.scale * factor, 1e-3), 1e9);
    view.cx = before[0] - px / view.scale;
    view.cy = before[1] + py / view.scale;
    redraw();
  }, { passive: false });
  function worldAt(e) {
    const rect = canvas.getBoundingClientRect();
    const nxv = view.cx + (e.clientX - rect.left - rect.width / 2) / view.scale;
    const nyv = view.cy - (e.clientY - rect.top - rect.height / 2) / view.scale;
    return [drawing.origin[0] + nxv * drawing.length, drawing.origin[1] + nyv * drawing.length];
  }

  previewButton.addEventListener('click', preview);
  fitButton.addEventListener('click', fit);
  axisSelect.addEventListener('change', () => { positionInput.value = ''; if (drawing) preview(); });
  positionInput.addEventListener('change', () => { if (drawing) preview(); });
  OS.on('theme', redraw);
  new ResizeObserver(() => {
    if (needsFit) fit(); else redraw();
    if (!estimates) scheduleEstimates();
  }).observe(host);

  OS.registerPanel('mesh', { title: 'Mesh', area: 'right', order: 10,
    mount: (el) => { el.append(pane); },
    update: (state) => {
      if (state && state.version !== lastVersion) {   // the Estimates panel's update may not have run (hidden)
        lastVersion = state.version;
        scheduleEstimates();
      }
    } });
})();
