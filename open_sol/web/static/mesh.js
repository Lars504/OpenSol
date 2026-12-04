/* open_sol web GUI: model estimates (the mesh form's estimate texts). Server side: open_sol/web/mesh_api.py (GET
   /api/estimates, POST /api/mesh/memory_override). Panel 'estimates' (middle, order 50): memory bars against the
   budgets (red over budget), the memory verdict and the 'Override memory warning' tick box, tables of the meshes (in
   their colours, mesh_texts.mesh_color from the server), memory by mesh / physics / owner, run times. Meshes are
   drawn by the Model panel's mesh view (canvas.js, scene_api), built meshes and previews by mesh_api's store.
   Uses only window.OS (contract at the top of app.js). */
'use strict';
(() => {
  const OS = window.OS;
  if (!OS) throw new Error('mesh.js: window.OS missing (load app.js first)');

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
  const swatch = (color) => h('span', { class: 'mesh-swatch', style: `background:${color}` });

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

  // built element counts reach the document server-side (mesh_api: app.on_event hook), then an 'issues' event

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
        'the mesh view of the Model panel (Build mesh) or Build makes the memory estimate that of the real mesh.' }));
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
        const name = h('td', {}, swatch(m.color), m.name, m.used ? '' : h('span', { class: 'mesh-dim', text: ' (unused)' }));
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

})();
