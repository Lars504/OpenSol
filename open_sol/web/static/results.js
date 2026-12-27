/* open_sol web GUI: Results panel (the browser's gui/results*.py). Every rule, text and number comes from the server's
   /api/results routes (open_sol/web/results_api.py, results_views.py: app_state rules); big arrays arrive as binary
   through /array/<id>. This file only lays out the controls, draws (OSPlot curves, the far-field polar plot) and
   keeps the choices. The Field tab has no map of its own: the chosen field is drawn by the model canvas (the
   'os:field-shown' / 'os:field-style' events below). This file also registers the Viewer panel (View column, right
   of the Model tab): its 'Result page' is the chosen field's self-contained page (POST export_html, viz field_viewer /
   mode_player) in an iframe of /page/<id>, its '3D model' the 3D preview (canvas.js OS.preview3d). Show in viewer
   (Field tab, and the canvas button through the OS event 'viewer_requested') writes the page, a finished study too
   (and brings the panel to the front); the app theme reaches it by postMessage; OS.showViewer(mode) raises it.
   Tabs (hidden without content, Field and Line profile always): Field, Probes, Spectra,
   Far field, DFT, Curves & tables, Derived values, Derived curves, Sweep, Parity sectors, Convergence, Estimation,
   Parameter study, Iterations (a tab plugin: iterations.js), Line profile. Each curve plot is a PlotView (gui.plot_view.ResultPlotView:
   plot / unit / series choice, Export curve data, Compare data, Export plot, the settings box OSPlot.createControls over
   the shared 'curve_plot_style'; All units (stacked): one plot per unit group; Link x axes: zoom / pan / hover tied
   across plots of one x quantity).
   OS events: listens to 'field_cut_requested' {axis, position} (a cut chosen in another view, gui
   ResultsPanel._on_canvas_cut_requested) and 'profile_line' {p0: [u, v], p1: [u, v], z?} (the canvas profile line,
   metres in the shown field's axes: a drawn-line profile of the shown field); emits 'profile_line_set' {p0: null,
   p1: null} (Draw profile line: start the canvas profile tool with its default line) and 'results_meshes' {level,
   text, meshes: [names]} after every views load that changes it (the meshes of the last refinement level the results
   live on, level 0 / [] = the model's: gui canvas.set_results_meshes; the server-side rule is
   app_state.results_study.adapted_mesh_estimates). */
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
  const qs = (params) => Object.entries(params).filter(([, v]) => v !== null && v !== undefined && v !== '' && v !== false)
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v === true ? '1' : v)}`).join('&');
  const DTYPES = { float32: Float32Array, float64: Float64Array, uint8: Uint8Array };
  // an array id the server's ArrayStore evicted before it was read (404): the reply holding it is asked again once
  // (readField, replay frameAt, PlotView.draw, drawPolar), never an error banner
  class ArrayEvicted extends Error {}
  async function fetchArray(id, dtype = 'float64') {
    const Kind = DTYPES[dtype];
    if (!Kind) throw new Error(`array ${id}: unsupported dtype ${dtype}`);
    const res = await fetch(`/array/${id}`, { cache: 'no-store' });
    if (res.status === 404) throw new ArrayEvicted(`array ${id} is no longer stored`);
    if (!res.ok) throw new Error(`array ${id}: HTTP ${res.status} ${res.statusText}: ${await res.text()}`);
    return new Kind(await res.arrayBuffer());
  }
  function failed(what, e) {
    OS.showError(`${what}: ${e && e.message ? e.message : String(e)}`, e && e.traceback);
  }
  function fillSelect(select, items, keep) {   // items [[value, text, title?]]; keep: value to keep when listed
    select.replaceChildren(...items.map(([value, text, title]) => el('option', { value, text, title })));
    if (keep !== undefined && keep !== null && items.some(([value]) => value === keep)) select.value = keep;
  }
  const selectedValues = (select) => [...select.selectedOptions].map((o) => o.value);

  // the shared curve PlotStyle (app_settings 'curve_plot_style', as the Qt _SharedPlotStyle): ONE object edited by
  // every plot's settings box (OSPlot.styleStore; its load also brings the plot definitions)
  const styleStore = OSPlot.styleStore('curve_plot_style', (text) => setMessage(text, true));
  const loadPlotStyle = () => styleStore.load();

  /* dropdown menu of a button: items() -> [{label, action, disabled} | {label, items: [...]} (a submenu, Qt's 'Add
     plot of this run') | 'sep'], shown as the page's menus (OS.menu: keys, submenus, focus); a second click closes it */
  function menuEntries(items) {
    return items.map((item) => {
      if (item === 'sep') return { separator: true };
      if (item.items) return { label: item.label, enabled: item.items.length > 0, children: menuEntries(item.items) };
      return { label: item.label, enabled: !item.disabled, run: item.action };
    });
  }
  function menuButton(text, title, items) {
    const button = el('button', { text: `${text} ▾`, title });
    let shown = false;   // this button's menu was open at the press (the press itself closes it)
    button.addEventListener('pointerdown', () => { shown = OS.menuShownBy(button); });
    button.addEventListener('click', () => {
      if (shown) { shown = false; return; }
      const rect = button.getBoundingClientRect();
      OS.menu(menuEntries(items()), rect.left, rect.bottom + 2, button);
    });
    return button;
  }

  /* modal dialog: body nodes + buttons [[text, value]] -> Promise<value> (Escape: null) */
  function modal(title, body, buttons) {
    return new Promise((resolve) => {
      const dialog = el('dialog', { class: 'res-dialog' }, el('h3', { text: title }), ...body,
        el('div', { class: 'res-row res-buttons' }, ...buttons.map(([text, value]) =>
          el('button', { text, onclick: () => { dialog.close(); resolve(value); } }))));
      dialog.addEventListener('cancel', () => resolve(null));
      dialog.addEventListener('close', () => dialog.remove());
      document.body.append(dialog);
      dialog.showModal();
    });
  }

  async function saveDialog(title, initialName, suffixes) {
    return OS.fileDialog({ mode: 'save', title, kind: 'export', initialName, filter: suffixes });
  }
  const TABLE_SUFFIXES = ['.npz', '.csv'], PLOT_SUFFIXES = ['.pdf', '.svg', '.eps', '.png'];

  /* POST an export; its {available, message} goes to the message line */
  async function postExport(route, body, api = '/api/results', say = setMessage) {
    let reply;
    try { reply = await OS.post(`${api}/${route}`, body); }
    catch (e) { say(e.message, true); return null; }
    say(reply.message, !reply.available);
    return reply;
  }

  /* ------------------------------------------------------------------------------------------------ styles */
  document.head.append(el('style', { text: `
    .res { display: flex; flex-direction: column; height: 100%; min-height: 0; gap: 6px; padding: 0 10px 8px; }
    .res-empty { margin: auto; max-width: 340px; text-align: center; color: var(--ink-2); padding: 24px 12px; }
    .res-empty b { display: block; color: var(--ink); font-size: 15px; margin-bottom: 6px; }
    .res-empty p { margin: 0 0 14px; white-space: pre-wrap; }
    .res-tabs { display: flex; gap: 2px; flex-wrap: wrap; border-bottom: 1px solid var(--rule); }
    .res-tabs { margin: 0 -10px; padding: 2px 6px 0; }
    .res-tabs button { border: none; border-bottom: 2px solid transparent; border-radius: 0; background: none;
                       padding: 4px 8px; cursor: pointer; color: var(--ink-2); margin-bottom: -1px; }
    .res-tabs button:hover { color: var(--ink); background: none; }
    .res-tabs button[aria-selected="true"] { border-bottom-color: var(--accent); color: var(--ink); font-weight: 600; }
    .res-msg { font-size: 12px; opacity: 0.9; user-select: text; white-space: pre-wrap; }
    .res-msg.bad, .res-error { color: var(--error, #c62828); opacity: 1; }
    .res > .res-msg.ok { color: #30a46c; opacity: 1; }
    .res-error { font-size: 12px; user-select: text; white-space: pre-wrap; }
    .res-banner { background: color-mix(in srgb, var(--warning) 16%, var(--panel)); color: var(--ink);
                  border-left: 3px solid var(--warning); border-radius: 4px; padding: 4px 8px; font-size: 12px; margin-top: 6px; }
    .res-progress { background: color-mix(in srgb, var(--info) 12%, var(--panel)); color: var(--ink);
                    border-left: 3px solid var(--info); border-radius: 4px; padding: 4px 8px; font-size: 12px; margin-top: 6px; }
    .res-note { font-size: 12px; opacity: 0.85; white-space: pre-wrap; }
    .res-body { flex: 1; min-height: 0; display: flex; flex-direction: column; }
    .res-page { flex: 1; min-height: 0; display: flex; flex-direction: column; gap: 6px; overflow: auto; }
    .res [hidden] { display: none !important; }
    .res-row { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
    .res-row select { max-width: 100%; }
    .res-grow { flex: 1; }
    /* never shrunk below its content (two views on one page overlapped): the page scrolls instead */
    .res-view { display: flex; flex-direction: column; gap: 3px; flex: 1 0 auto; min-height: 240px; }
    .res-tablebox { flex: 0 0 auto; overflow: auto; }   /* a table above a view keeps its rows (up to max-height) */
    .res-plot { flex: 1; min-height: 200px; position: relative; }
    .res-polar { min-height: 260px; height: 300px; position: relative; }
    .res-list { min-height: 3.2em; max-height: 90px; }
    /* All units (stacked): one plot per unit group, one above the other */
    .res-stack { display: flex; flex-direction: column; gap: 4px; flex: 1; }
    .res-stack > .res-plot { flex: 0 0 auto; height: 230px; min-height: 0; }
    .res-table { border-collapse: collapse; font-size: 12px; user-select: text; }
    .res-table th, .res-table td { border: 1px solid var(--rule); padding: 2px 6px; text-align: right; }
    .res-table th { position: sticky; top: 0; background: var(--panel); }
    .res-form { display: grid; grid-template-columns: max-content 1fr; gap: 4px 8px; align-items: center; }
    /* a long choice (physics and mesh names) elides inside the pane instead of pushing the page wider */
    .res-form > * { min-width: 0; }
    .res-form select { max-width: 100%; }
    .res-dialog { max-width: 560px; }
    /* the Viewer panel: the mode switch, then the result page (its bar over the iframe) or the 3D model */
    .res-viewer-modes { padding: 4px 6px 2px; }
    .res-viewer-page, .res-viewer-model { flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; }
    .res-viewer-bar { padding: 2px 6px 4px; }
    .res-viewer { flex: 1 1 auto; min-height: 0; width: 100%; border: 0; border-top: 1px solid var(--rule);
                  background: var(--panel); }
    .res-viewer-sweep { display: flex; gap: 8px; align-items: center; padding: 4px 6px; margin-top: auto; }
    .res-viewer-sweep input { flex: 1 1 auto; min-width: 0; }
    .res-viewer-sweep .num { min-width: 10em; color: var(--ink-2); }
    .res-dialog label { display: block; margin: 3px 0; }
    .res-buttons { justify-content: flex-end; margin-top: 8px; }
  ` }));

  /* ------------------------------------------------------------------------------------------------- state */
  const R = { views: null, tab: 'field', root: null, msg: null, tabs: {}, pages: {}, loading: 0, texts: {} };
  const TABS = [['field', 'Field'], ['probes', 'Probes'], ['spectra', 'Spectra'], ['far_field', 'Far field'],
                ['dft', 'DFT'], ['xy', 'Curves & tables'], ['derived_values', 'Derived values'],
                ['derived_curves', 'Derived curves'], ['sweep', 'Sweep'], ['sectors', 'Parity sectors'],
                ['convergence', 'Convergence'], ['estimation', 'Estimation'],
                ['parameter_study', 'Parameter study'], ['iterations', 'Iterations'], ['profile', 'Line profile']];
  const ALWAYS_SHOWN = new Set(['field', 'profile']);
  const views = [];   // every PlotView (redrawn when shown / when the results change)

  function setMessage(text, bad) {
    if (!R.msg) return;
    R.msg.textContent = text || '';
    R.msg.classList.toggle('bad', !!bad);
    R.msg.classList.toggle('ok', !bad && !!text);   // the Qt message line: red errors, green reports
  }

  /* ============================================================================================== PlotView */
  class PlotView {
    /* request(): the view request ({view, ...choices}) or null; onPayload(reply): the owner's extra data;
       onPlotCreated(plot): each OSPlot this view creates (e.g. its 'hover' events); api: the route prefix of its
       view / export_curves (OS.ResultsPlotView users: '/api/compare'), say(text, bad): its message line */
    constructor(host, { request, leading = [], onPayload = null, onPlotCreated = null, plotTip = '', seriesTip = '',
                        api = '/api/results', say = null }) {
      this.request = request;
      this.onPayload = onPayload;
      this.onPlotCreated = onPlotCreated;
      this.api = api;
      this.say = say || setMessage;
      this.stacked = false;         // All units (stacked): one plot per unit group in this.stack [{host, holder}]
      this.stack = [];
      this.compared = [];           // [{kind: 'file' | 'run', tag, path?, plot}]
      this.payload = null;
      this.arrays = new Map();      // array id -> Promise<Float64Array> of this payload
      this.holder = {};             // {plot: OSPlot, key, series}
      this.token = 0;               // the latest view request
      this.drawToken = 0;           // the latest draw (series / unit / log choices draw again without a request)
      this.dirty = true;
      this.plotSel = el('select', { title: plotTip || 'Plot shown', onchange: () => this.onPlot() });
      this.unitSel = el('select', { title: 'Curves of one unit are plotted together', onchange: () => this.onUnit() });
      this.seriesSel = el('select', { title: seriesTip || 'Plot every curve of the chosen unit, or one of them alone',
                                      onchange: () => this.draw() });
      const exportData = menuButton('Export curve data', R.texts.export_data_tip, () => this.exportItems());
      const compare = menuButton('Compare data', R.texts.compare_tip, () => this.compareItems());
      const exportPlot = el('button', { text: 'Export plot…', title: 'Write the plot as shown (PDF, SVG, EPS or PNG)',
                                        onclick: () => this.exportPlot() });
      this.plotHost = el('div', { class: 'res-plot' });
      this.note = el('div', { class: 'res-note' });
      this.error = el('div', { class: 'res-error' });
      this.controlsHost = el('div');
      this.root = el('div', { class: 'res-view' },
        el('div', { class: 'res-row' }, ...leading, this.plotSel, this.unitSel, this.seriesSel,
          el('span', { class: 'res-grow' }), linkXBox(), exportData, compare, exportPlot),
        this.plotHost, this.note, this.error, this.controlsHost);
      host.append(this.root);
      this.logModesKey = null;      // [plot name, log_x, log_y] last put on the Log boxes (the plot's own choice)
      this.inflight = false;        // one view request at a time; a request during it asks again once after
      this.again = false;
      this.controls = OSPlot.createControls(this.controlsHost, {
        store: styleStore, logAxes: true,
        onLog: () => this.draw(), onCurves: () => this.draw(),
        onExport: () => this.exportPlot(),
        chooseExport: () => saveDialog('Export plot file', `${this.shownPlot() ? this.shownPlot().export_stem : 'plot'}.pdf`, PLOT_SUFFIXES),
      });
      views.push(this);
    }

    visible() { return this.root.offsetParent !== null; }

    requestRedraw() {   // now when shown, else when its tab is shown
      this.dirty = true;
      if (this.visible()) this.refresh();
    }

    async refresh() {
      this.dirty = false;
      if (this.inflight) { this.again = true; return; }   // e.g. a dragged profile line: the latest request next
      const request = this.request();
      const token = ++this.token;
      if (!request) { this.payload = null; this.fill(); return; }
      this.inflight = true;
      try {   // the reply in hand is drawn first, then (finally) the latest request is asked
        let reply;
        try { reply = await OS.post(`${this.api}/view`, { ...request, compared: this.compared }); }
        catch (e) { if (token === this.token) { this.error.textContent = e.message; } return; }
        if (token !== this.token) return;
        if (!reply.available) { this.payload = null; this.fill(); this.error.textContent = reply.message || ''; return; }
        this.payload = reply;
        this.arrays = new Map();
        if (this.onPayload) this.onPayload(reply);
        this.fill();
      } finally {
        this.inflight = false;
        if (this.again) { this.again = false; this.refresh(); }
      }
    }

    fill() {   // plot choices (kept by name), then units and series
      const plots = this.payload ? this.payload.plots : [];
      fillSelect(this.plotSel, plots.map((p, i) => [String(i), p.name]), undefined);
      const keep = plots.findIndex((p) => p.name === this.shownName);
      this.plotSel.value = String(keep >= 0 ? keep : 0);
      this.plotSel.hidden = plots.length < 2;
      this.onPlot();
    }

    shownPlot() { return this.payload ? this.payload.plots[Number(this.plotSel.value) || 0] || null : null; }

    onPlot() {
      const plot = this.shownPlot();
      if (plot) this.shownName = plot.name;
      const groups = plot ? plot.groups : [];
      const unit = this.unitSel.value !== '' ? this.shownUnit : null;
      const stack = groups.length > 1 ? [[STACKED, 'All units (stacked)', STACKED_TIP]] : [];
      fillSelect(this.unitSel, [...groups.map((g, i) => [String(i), g.text]), ...stack], undefined);
      const index = groups.findIndex((g) => g.unit === unit);
      this.unitSel.value = this.stacked && stack.length ? STACKED : String(index >= 0 ? index : 0);
      this.unitSel.hidden = groups.length < 2;
      this.onUnit();
    }

    onUnit() {
      const plot = this.shownPlot();
      if (plot && plot.groups.length > 1) this.stacked = this.unitSel.value === STACKED;
      const stacked = this.stacked && plot && plot.groups.length > 1;
      const group = plot && !stacked ? plot.groups[Number(this.unitSel.value) || 0] : null;
      if (group) this.shownUnit = group.unit;
      const names = group ? group.series : [];
      const chosen = this.seriesSel.value;
      fillSelect(this.seriesSel, [['', 'All series'], ...names.map((n) => [n, n])], chosen);
      this.seriesSel.hidden = names.length < 2;
      this.draw();
    }

    array(id) {
      if (!this.arrays.has(id)) this.arrays.set(id, fetchArray(id, 'float64'));
      return this.arrays.get(id);
    }

    async draw() {
      const payload = this.payload, plot = this.shownPlot();
      const errors = payload ? [...payload.errors] : [];
      this.note.textContent = plot ? plot.note || '' : '';
      if (!plot || plot.empty) {
        this.clearStack();
        if (this.holder.plot) { unlinkPlot(this.holder.plot); this.holder.plot.destroy(); }
        this.holder = {};
        const empty = payload ? `No plot yet: ${payload.empty_text}.` : '';
        this.plotHost.replaceChildren(el('div', { class: 'res-msg', text: empty }));
        this.error.textContent = errors.join('; ');
        return;
      }
      if (this.stacked && plot.groups.length > 1) { this.drawStacked(plot, errors); return; }
      this.clearStack();
      const groupIndex = Number(this.unitSel.value) || 0, group = plot.groups[groupIndex];
      const entries = this.groupEntries(plot, groupIndex, this.seriesSel.value || null, errors);
      this.error.textContent = errors.join('; ');
      const token = ++this.drawToken;
      let series;
      try {
        await loadPlotStyle();
        series = await this.fetched(entries);
      } catch (e) {
        if (token !== this.drawToken) return;
        if (e instanceof ArrayEvicted && !this.evictedRetry) { this.evictedRetry = true; this.refresh(); return; }   // new ids
        failed('Results: curves not fetched', e);
        return;
      }
      this.evictedRetry = false;
      if (token !== this.drawToken || plot !== this.shownPlot()) return;   // a newer draw / payload
      if (plot.has_log) {   // the plot's own log axes; a user toggle stays until they change (Qt rule)
        const key = JSON.stringify([plot.name, plot.log_x, plot.log_y]);
        if (key !== this.logModesKey) { this.logModesKey = key; this.controls.setLogModes(plot.log_x, plot.log_y); }
      }
      const logs = this.controls.logModes();
      const options = { xlabel: plot.x_label, xunit: plot.x_units || '', ylabel: group.y_label,
                        yunit: group.y_units || '', xlog: logs.x, ylog: logs.y, title: '' };
      const before = this.holder.plot;
      drawPlot(this.plotHost, this.holder, options, series, this.controls, plot.name);
      if (this.onPlotCreated && this.holder.plot !== before) this.onPlotCreated(this.holder.plot);
    }

    // the series entries (array ids) of one unit group: its series (one when chosen), the overlays they show, the
    // compared data; their errors join `errors`
    groupEntries(plot, groupIndex, chosen, errors) {
      const drawn = plot.series.filter((s) => s.group === groupIndex && (!chosen || s.name === chosen) && !s.empty);
      const names = new Set(drawn.map((s) => s.name));
      const shows = (o) => (o.series !== null ? names.has(o.series) : o.group !== null ? o.group === groupIndex : true);
      const overlays = plot.overlays.filter(shows);
      for (const e of plot.overlay_errors) if (shows(e) && !errors.includes(e.text)) errors.push(e.text);
      const compared = plot.compared.filter((c) => c.group === groupIndex);
      const comparedError = plot.compared_errors[groupIndex];
      if (comparedError && !errors.includes(comparedError)) errors.push(comparedError);
      return [
        ...drawn.map((s) => ({ name: s.name, x: s.x, y: s.y, color: s.color, width: s.width, dash: s.dash,
                               marker: s.marker || undefined, markerSize: s.markerSize })),
        ...overlays.map((o) => ({ name: o.name || '', x: o.x, y: o.y, color: o.color, width: o.width, dash: o.dash })),
        ...compared.map((c) => ({ name: c.name, x: c.x, y: c.y, color: c.color, width: 1.5, dash: c.dash }))];
    }

    fetched(entries) {   // the entries with their x / y arrays fetched (this payload's)
      return Promise.all(entries.map(async (e) => ({ ...e, x: await this.array(e.x), y: await this.array(e.y) })));
    }

    /* ---- All units (stacked): one plot per unit group (all its series), one above the other; the settings box
       applies to the first; Link x axes ties their zoom and hover. Export plot writes one plot: refused here. ---- */
    async drawStacked(plot, errors) {
      const groups = plot.groups;
      const entries = groups.map((g, k) => this.groupEntries(plot, k, null, errors));
      this.error.textContent = errors.join('; ');
      const token = ++this.drawToken;
      let series;
      try {
        await loadPlotStyle();
        series = await Promise.all(entries.map((e) => this.fetched(e)));
      } catch (e) {
        if (token !== this.drawToken) return;
        if (e instanceof ArrayEvicted && !this.evictedRetry) { this.evictedRetry = true; this.refresh(); return; }
        failed('Results: curves not fetched', e);
        return;
      }
      this.evictedRetry = false;
      if (token !== this.drawToken || plot !== this.shownPlot()) return;
      if (this.holder.plot) { unlinkPlot(this.holder.plot); this.holder.plot.destroy(); }
      this.holder = {};
      if (this.stack.length !== groups.length) {
        this.clearStack();
        this.stack = groups.map(() => ({ host: el('div', { class: 'res-plot' }), holder: {} }));
        this.plotHost.replaceChildren(el('div', { class: 'res-stack' }, ...this.stack.map((entry) => entry.host)));
      }
      const logs = this.controls.logModes();
      groups.forEach((group, k) => {
        const entry = this.stack[k], before = entry.holder.plot;
        const options = { xlabel: plot.x_label, xunit: plot.x_units || '', ylabel: group.y_label,
                          yunit: group.y_units || '', xlog: logs.x, ylog: logs.y, title: '' };
        drawPlot(entry.host, entry.holder, options, series[k], k === 0 ? this.controls : null, plot.name);
        if (this.onPlotCreated && entry.holder.plot !== before) this.onPlotCreated(entry.holder.plot);
      });
    }

    clearStack() {   // back to one plot (or none): the stacked plots go
      if (!this.stack.length) return;
      for (const entry of this.stack) if (entry.holder.plot) { unlinkPlot(entry.holder.plot); entry.holder.plot.destroy(); }
      this.stack = [];
      this.plotHost.replaceChildren();
    }

    exportItems() {
      const payload = this.payload, plot = this.shownPlot();
      const plots = payload ? payload.plots.filter((p) => !p.empty) : [];
      return [{ label: 'Shown plot', action: () => this.exportCurves(false) },
              { label: 'All plots', disabled: plots.length < 2, action: () => this.exportCurves(true) },
              ...(payload && payload.raw.length ? ['sep', ...payload.raw.map((r) => ({
                label: r.label, action: () => this.exportRaw(r) }))] : [])];
    }

    async exportCurves(all) {
      const request = this.request(), plot = this.shownPlot();
      if (!request) { this.say('No curve data to export yet: compute first.', true); return; }
      const stem = all ? this.payload.all_stem : plot ? plot.export_stem : 'curves';
      const path = await saveDialog('Export curve data', `${stem}.npz`, all ? ['.npz'] : TABLE_SUFFIXES);
      if (!path) return;
      await postExport('export_curves', { request, all, plot: plot ? plot.name : null, path }, this.api, this.say);
    }

    async exportRaw(raw) {   // Raw result… (export_result {key}) / Raw profile… (export_profile of the same request)
      const path = await saveDialog('Export result', raw.name, raw.name.endsWith('.csv') ? ['.csv', '.npz'] : TABLE_SUFFIXES);
      if (!path) return;
      const body = raw.route === 'export_profile' ? { request: this.request() } : raw.body;
      await postExport(raw.route, { ...body, path }, this.api, this.say);
    }

    compareItems() {
      const shown = this.shownPlot();
      const others = this.payload ? this.payload.plots.filter((p) => !p.empty && (!shown || p.name !== shown.name)) : [];
      return [{ label: 'Add curve data file', action: () => this.addFile() },
              { label: 'Add plot of this run', items: others.map((p) => ({
                label: p.name, action: () => { this.compared.push({ kind: 'run', tag: p.name, plot: p.name }); this.refresh(); } })) },
              { label: 'Clear compared data', disabled: !this.compared.length,
                action: () => { this.compared = []; this.refresh(); } }];
    }

    async addFile() {   // several files at once (Qt getOpenFileNames); failures are one message after the loop
      const paths = await OS.fileDialog({ mode: 'open_many', title: 'Compare curve data', kind: 'import',
                                          filter: ['.npz', '.csv'] });
      if (!paths) return;
      const failures = [];
      for (const path of paths) {
        let reply;
        try { reply = await OS.post('/api/results/compare_file', { path, tags: this.compared.map((c) => c.tag) }); }
        catch (e) { failures.push(e.message); continue; }
        if (!reply.available) { failures.push(reply.message.replace(/^Compare data: /, '')); continue; }   // one prefix
        let choice = reply.choices[0];
        if (reply.choices.length > 1) {
          const select = el('select', {}, ...reply.choices.map((c, i) => el('option', { value: String(i), text: c.label })));
          const ok = await modal('Compare data', [el('p', { text: `${reply.stem} holds ${reply.choices.length - 1} plots. Compare:` }), select],
                                 [['Cancel', false], ['OK', true]]);
          if (!ok) continue;
          choice = reply.choices[Number(select.value)];
        }
        this.compared.push({ kind: 'file', path, plot: choice.plot, tag: choice.tag });
      }
      if (failures.length) this.say(`Compare data: ${failures.join('; ')}`, true);
      else if (!this.shownPlot() || this.shownPlot().empty) this.say(`Compared data is drawn over a plot: ${this.payload ? this.payload.empty_text : 'compute first'}.`);
      this.refresh();
    }

    async exportPlot() {   // the Exports tab's file when set (overwritten without asking), else a dialog
      const holder = this.holder, plot = this.shownPlot();
      if (this.stack.length) {
        this.say('Export plot writes one plot: choose one unit instead of All units (stacked).', true);
        return;
      }
      if (!holder.plot || !holder.series) { this.say(`No plot to export yet: ${this.payload ? this.payload.empty_text : 'compute first'}.`, true); return; }
      const path = this.controls.exportPath()
        || await saveDialog('Export plot', `${plot ? plot.export_stem : 'plot'}.pdf`, PLOT_SUFFIXES);
      if (path) exportOSPlot(holder, path, this.say);
    }
  }

  // one OSPlot per host, recreated only when its axes change (labels, units, log modes): data changes go through
  // setSeries so the user's zoom survives a redraw (the Qt rule)
  // controls (OSPlot.createControls) apply the Curves tab settings of `context`, the style and the axis limits
  function drawPlot(host, holder, options, series, controls, context) {
    const { xlabel, ylabel, xunit, yunit, xlog, ylog } = options;
    const key = JSON.stringify({ xlabel, ylabel, xunit, yunit, xlog, ylog });
    if (!holder.plot || holder.key !== key) {
      if (holder.plot) { unlinkPlot(holder.plot); holder.plot.destroy(); }
      host.replaceChildren();
      holder.plot = OSPlot.create(host, { ...options, style: styleStore.style || {} });
      holder.key = key;
      linkPlot(holder.plot, options);
    } else {
      holder.plot.setOptions(options);
    }
    holder.series = series;
    if (controls) controls.apply(holder.plot, context, series);
    else holder.plot.setSeries(series);
  }

  async function exportOSPlot(holder, path, say = setMessage) {
    // the data of the view_state series in their order (plot_export matches them by position), binary
    const series = holder.series.map((s) => ({ name: String(s.name ?? ''), x: OSPlot.encodeArray(s.x),
                                               y: OSPlot.encodeArray(s.y) }));
    let reply;
    try { reply = await OS.post('/api/plot/export', { view_state: holder.plot.viewState(), series, path }); }
    catch (e) { say(`Export failed: ${e.message}`, true); return; }
    say(`Plot written to ${reply.path}`);
  }

  /* ========================================================================================= linked x axes
     "Link x axes" (one box in every PlotView row, all in step): a user zoom / pan / reset of x on one curve plot
     sets every other plot with the same x quantity (x label, unit and log mode: plot.js setXRange, which never echoes)
     and hovering one marks the same x on the others (setCursor). A plot created while linked takes its group's last
     linked range (another tab, unit or All units (stacked)). */
  const STACKED = 'stacked';   // the unit choice drawing every unit group, one plot each
  const STACKED_TIP = 'Every unit in its own plot, one above the other (tick Link x axes to zoom them together)';
  const LINK = { on: false, plots: new Map(), ranges: new Map(), boxes: [] };   // plot -> x key; x key -> range

  const linkKey = (options) => JSON.stringify([options.xlabel, options.xunit || '', !!options.xlog]);

  function linkXBox() {
    const box = el('input', { type: 'checkbox', checked: LINK.on, onchange: () => setLinkX(box.checked) });
    LINK.boxes.push(box);
    return el('label', { title: 'Zoom, pan and hover every curve plot with the same x quantity together (other '
      + 'tabs, units and All units (stacked) included)' }, box, ' Link x axes');
  }

  function setLinkX(on) {
    LINK.on = on;
    for (const box of LINK.boxes) box.checked = on;
    LINK.ranges.clear();
    if (!on) for (const plot of LINK.plots.keys()) plot.setCursor(null);
  }

  function linkPlot(plot, options) {
    const key = linkKey(options);
    LINK.plots.set(plot, key);
    plot.on('xrange', (range) => {
      if (!LINK.on) return;
      LINK.ranges.set(key, range);
      for (const [other, otherKey] of LINK.plots) if (other !== plot && otherKey === key) other.setXRange(range);
    });
    plot.on('hover', (point) => {
      if (!LINK.on) return;
      for (const [other, otherKey] of LINK.plots) if (other !== plot && otherKey === key) other.setCursor(point ? point.x : null);
    });
    if (LINK.on && LINK.ranges.get(key)) plot.setXRange(LINK.ranges.get(key));
  }

  function unlinkPlot(plot) { LINK.plots.delete(plot); }

  /* ------------------------------------------------------------------------------------------------- mount */
  function mount(root) {
    R.root = root;
    R.banner = el('div', { class: 'res-banner', hidden: true });
    R.progress = el('div', { class: 'res-progress', hidden: true });
    R.level = el('div', { class: 'res-progress', hidden: true });
    R.msg = el('div', { class: 'res-msg' });
    const bar = el('div', { class: 'res-tabs', role: 'tablist' });
    const body = el('div', { class: 'res-body' });
    for (const [id, title] of TABS) {
      R.tabs[id] = el('button', { role: 'tab', text: title, onclick: () => selectTab(id) });
      R.pages[id] = el('div', { class: 'res-page', hidden: true });
      bar.append(R.tabs[id]);
      body.append(R.pages[id]);
    }
    // no results yet (no run, or New / Open): one line saying so and how to get them, instead of empty pages
    R.empty = el('div', { class: 'res-empty', hidden: true }, el('b', { text: 'No results yet' }), el('p'),
                 el('button', { class: 'primary', 'data-icon': 'compute', text: 'Compute',
                                title: 'Validate, build and run the study (F8)',
                                onclick: () => document.getElementById('btnCompute').click() }));
    R.bar = bar;
    R.body = body;
    root.replaceChildren(el('div', { class: 'res' }, R.banner, R.progress, R.level, bar, body, R.empty, R.msg));
    loadViews(true, true);
  }

  let built = false;
  function buildTabs() {   // after the first views (tips come with them)
    if (built) return;
    built = true;
    buildField(R.pages.field);
    buildProbes(R.pages.probes);
    buildSpectra(R.pages.spectra);
    buildFarField(R.pages.far_field);
    buildDft(R.pages.dft);
    buildXy(R.pages.xy);
    buildDerived(R.pages.derived_values);
    buildDerivedCurves(R.pages.derived_curves);
    buildSweep(R.pages.sweep);
    buildSectors(R.pages.sectors);
    buildConvergence(R.pages.convergence);
    buildEstimation(R.pages.estimation);
    buildParameterStudy(R.pages.parameter_study);
    buildProfile(R.pages.profile);
    for (const [id, plugin] of Object.entries(plugins)) plugin.build(R.pages[id]);
  }

  function selectTab(id) {
    R.tab = id;
    for (const [tab] of TABS) {
      R.tabs[tab].setAttribute('aria-selected', String(tab === id));
      R.pages[tab].hidden = tab !== id;
    }
    for (const view of views) if (view.dirty && view.visible()) view.refresh();
    if (id === 'far_field') drawPolar();
    if (plugins[id]) plugins[id].shown();
  }

  async function loadViews(first, newResults) {   // newResults: a run / build event (the field is shown again)
    const token = ++R.loading;
    let v;
    try { v = await OS.api('/api/results'); await OSPlot.load(); }   // the settings boxes need the plot definitions
    catch (e) { failed('Results: could not list the result views', e); return; }
    if (token !== R.loading) return;
    if (R.views && v.generation !== R.views.generation) forgetResults();
    R.views = v;
    R.texts = v.texts;
    buildTabs();
    applyViewerTexts();
    R.banner.textContent = v.banner;
    R.banner.hidden = !v.banner;
    R.progress.textContent = v.progress;
    R.progress.hidden = !v.progress;
    R.level.textContent = v.level_label;
    R.level.hidden = !v.level_label;
    for (const plugin of Object.values(plugins)) plugin.update(v);
    showTabs();
    const why = (v.message || '').replace(/^No results yet:\s*/, '');   // the heading already says it
    R.empty.querySelector('p').textContent = why ? why[0].toUpperCase() + why.slice(1)
      : 'Run the study to see fields, curves and derived values here.';
    // an edit reload keeps the last export / error message; failed results replace the report, in red
    if (first || newResults) setMessage(v.message, v.message_error);
    fillField(newResults);
    fillViewerFields(newResults);
    if (newResults) viewerResultsChanged(v);
    refreshViewer();
    fillLists();
    fillStudyTabs(v);
    fillProfileChoices(v);
    const meshes = JSON.stringify(v.results_meshes);
    if (meshes !== R.resultsMeshes) { R.resultsMeshes = meshes; OS.emit('results_meshes', v.results_meshes); }
    for (const view of views) view.dirty = true;
    loadDerived();
    selectTab(R.tab);
  }

  /* New / Open (a new document generation): every shown result was the old model's (gui ResultsPanel
     _on_document_replaced) */
  function forgetResults() {
    stopReplay();
    F.shown = null;
    F.frames = null;
    F.dft = null;
    F.cutCentres = null;
    ++cutToken;          // a cut_centres reply of the old model is dropped
    F.sliderKey = null;  // the slider is set up again
    PR.line = null;
    PR.field = null;
    clearViewer();
    setMessage('');
  }

  /* ================================================================================================= Field */
  const F = { shown: null, symmetric: null, frames: null, playing: null, follow: true, pausedByView: false,
              cutCentres: null, dft: null, liveSent: null };   // liveSent: 'physics.component' of set_live_field
  // the model canvas draws the chosen field: a user's field choice brings it to the front and selects the tree's Results
  // node, which is what switches the canvas to the field view (canvas.js 'canvas_show'; automatic reads never do)
  const showCanvas = () => OS.emit('canvas_show', { mode: 'field' });
  function buildField(page) {
    const T = R.texts;
    F.physics = el('select', { title: 'Physics whose fields the Field list shows', onchange: () => onPhysics() });
    F.component = el('select', { onchange: () => onFieldChosen() });
    F.axis = el('select', { title: T.plane_axis_tip, onchange: () => { fillPositions(); onPlaneChosen(); } });
    F.position = el('select', { title: T.plane_position_tip, onchange: () => onPlaneChosen() });
    F.planeLabel = el('span', { text: 'Cut plane' });
    F.planeRow = el('span', { class: 'res-row' }, F.axis, F.position);
    F.followBox = el('input', { type: 'checkbox', checked: true, onchange: () => { F.pausedByView = false; } });
    F.cmap = el('select', { title: 'Colormap', onchange: () => styleChanged() });
    F.symmetricBox = el('input', { type: 'checkbox', onchange: () => { F.symmetric = F.symmetricBox.checked; styleChanged(); } });
    F.unfold = el('input', { type: 'checkbox', title: T.unfold_tip, onchange: () => reshow() });
    F.mesh = el('input', { type: 'checkbox', title: T.show_mesh_tip, onchange: () => {
      // the canvas field view's mesh (gui: canvas.set_show_field_mesh)
      if (typeof OS.canvasShowFieldMesh === 'function') OS.canvasShowFieldMesh(F.mesh.checked);
    } });
    F.keptSel = el('select', { title: T.sweep_value_tip, onchange: () => onKeptValue() });
    F.keptLabel = el('span', { text: 'Sweep value' });
    F.slider = el('input', { type: 'range', min: '0', max: '0', value: '0', step: '1', disabled: true,
                             oninput: () => { snapshotLabel(); if (F.frames && framesMatch()) showFrame(Number(F.slider.value)); },
                             onchange: () => { showCanvas(); if (!(F.frames && framesMatch())) scheduleSnapshot(); } });
    F.snapshotText = el('span', { class: 'res-msg', text: T.no_snapshots });
    F.play = el('button', { text: 'Play', title: T.play_tip, onclick: () => { if (!F.playing) showCanvas(); togglePlay(); } });
    F.fps = el('input', { type: 'number', min: '1', max: '60', value: '10', style: 'width: 4em',
                          onchange: () => { rateLabel(); if (F.playing) startTimer(); } });
    F.loop = el('input', { type: 'checkbox' });
    F.fixed = el('input', { type: 'checkbox', checked: true, title: T.fixed_limits_tip,
                            onchange: () => { if (F.shown && F.shown.kind === 'frame') styleChanged(); } });
    F.rate = el('span', { class: 'res-msg' });
    F.exportVolume = el('button', { text: 'Export volume…', title: T.export_volume_tip, onclick: () => exportVolume() });
    const label = (text, ...nodes) => [el('span', { text }), el('span', { class: 'res-row' }, ...nodes)];
    page.append(
      el('div', { class: 'res-form' },
        ...label('Physics', F.physics), ...label('Field', F.component), F.planeLabel, F.planeRow,
        el('span'), el('span', { class: 'res-row' }, el('label', {}, F.followBox, ' Follow live updates'),
          el('button', { text: 'Show', title: 'Show the selected field of the current results on the Model tab',
                         onclick: () => { showCanvas(); showChosen(); } })),
        ...label('Colormap', F.cmap), el('span'), el('label', {}, F.symmetricBox, ' Symmetric limits about 0'),
        el('span'), el('span', { class: 'res-row' }, el('label', {}, F.unfold, ' Unfold mirror planes'),
          el('label', {}, F.mesh, ' Show mesh')),
        F.keptLabel, F.keptSel,
        ...label('Snapshot', F.slider), el('span'), F.snapshotText,
        ...label('Replay', F.play, F.fps, 'fps', el('label', {}, F.loop, ' Loop')),
        el('span'), el('span', { class: 'res-row' }, el('label', {}, F.fixed, ' Fixed colour limits'), F.rate)),
      el('div', { class: 'res-row' },
        el('button', { text: 'Export data…', title: 'Save the shown field (.npz / .csv)', onclick: () => exportField() }),
        F.exportVolume,
        el('button', { text: 'Show in viewer', title: T.viewer_tip, onclick: () => showInViewer() }),
        el('button', { text: 'Export figure…', title: 'Write the shown field as a figure (PDF, SVG, EPS or PNG)',
                       onclick: () => exportFigure() })));
    // the canvas Figure box (Axes / Labels / Exports of 'canvas_plot_style'; its Export plot writes the canvas), as
    // the Qt Field tab embeds the canvas PlotPanel
    if (typeof OS.canvasFigureBox === 'function') OS.canvasFigureBox(page);
  }

  const selection = () => (F.physics && F.physics.value && F.component.value
    ? { physics: F.physics.value, component: F.component.value } : null);
  const currentPlane = () => (R.views && R.views.planes && F.axis.value && F.position.value !== ''
    ? `${F.axis.value}:${F.position.value}` : null);
  const keptIndex = () => (F.keptSel.value === '' ? null : Number(F.keptSel.value));
  const keptItems = () => R.views.kept_values.map((k) => [k.index === null ? '' : String(k.index), k.label]);

  function fillField(newResults) {
    const v = R.views;
    const had = F.physics.value;
    fillSelect(F.physics, v.physics.map((p) => [p.name, p.text, p.tip]), had);
    if (!had && v.primary_physics) F.physics.value = v.primary_physics;
    fillComponents(true);
    // the physics' own cut positions again for new results (a rebuild can change its mesh: gui _on_built) or another
    // physics (the first one included); a document edit keeps them
    if (newResults || F.physics.value !== had) fetchCutCentres();
    fillSelect(F.cmap, v.colormaps.map((name, i) => [i ? name : '', name]), F.cmap.value);
    const planes = planeChoices();
    F.planeLabel.hidden = F.planeRow.hidden = F.exportVolume.hidden = !planes;
    if (planes) {
      fillSelect(F.axis, planes.axes.map((a) => [a.axis, a.text]), F.axis.value || 'z');
      fillPositions(true);
    }
    fillSelect(F.keptSel, keptItems(), newResults ? '' : F.keptSel.value);   // new results: their current state
    F.keptLabel.hidden = F.keptSel.hidden = v.kept_values.length < 2;
    // only when the snapshots it addresses changed: a reload after an edit keeps the slider, the replay and its frames
    if (newResults || sliderKey() !== F.sliderKey) setupSlider();
    if (selection()) sendLiveField(selection());
    if (v.available && !v.busy && selection() && (!F.shown || (newResults && (F.shown.kind === 'state'
        || F.shown.kind === 'live' || (F.shown.query.kept ?? null) !== null)))) {   // a sweep value of the earlier run
      showState(true);
    }
  }

  function planeChoices() { return F.cutCentres || (R.views && R.views.planes); }

  function fillComponents(keep) {
    const fields = R.views.fields.filter((f) => f.physics === F.physics.value);
    const before = F.component.value;
    fillSelect(F.component, fields.map((f) => [f.name, f.text]), keep ? before : undefined);
    if (!keep || !fields.some((f) => f.name === before)) {
      const primary = fields.find((f) => f.primary);
      if (primary) F.component.value = primary.name;
    }
    const physics = R.views.physics.find((p) => p.name === F.physics.value);
    F.component.title = physics ? physics.tip : '';
  }

  function fillPositions(keep) {
    const planes = planeChoices();
    const positions = (planes && planes.positions[F.axis.value]) || [];
    const before = F.position.value;
    fillSelect(F.position, positions.map((p) => [String(p.position), p.text]), keep ? before : undefined);
    if (!keep || F.position.value !== before) F.position.selectedIndex = Math.floor(positions.length / 2);
  }

  async function onPhysics() {
    fillComponents(false);
    const physics = F.physics.value;
    await fetchCutCentres();
    if (F.physics.value === physics) onFieldChosen();   // else the newer choice shows its own field
  }

  // 3D, several meshes (a physics tip names its mesh): the shown physics' own cut positions (gui
  // _fetch_mesh_cut_centres); until they land, and when refused, the views' planes. The latest request wins.
  let cutToken = 0;
  async function fetchCutCentres() {
    const token = ++cutToken, physics = F.physics.value;
    F.cutCentres = null;
    if (!R.views.planes || !physics || !R.views.physics.some((p) => p.tip)) return;
    let reply;
    try { reply = await OS.api(`/api/results/cut_centres?${qs({ physics })}`); }
    catch (e) { if (token === cutToken) failed('Results: cut positions not fetched', e); return; }
    if (token !== cutToken || !reply.available) return;
    F.cutCentres = reply.planes;
    fillPositions(true);
  }

  function onFieldChosen() {   // gui _apply_field_choice: symmetric default, live field; then show
    const s = selection();
    if (!s) return;
    F.symmetric = null;
    showCanvas();
    sendLiveField(s);
    snapshotLabel();
    showChosen();
  }

  // the worker's live field follows the chosen field, also when a views load refills the lists (gui _fill_field_list
  // -> _apply_field_choice): else a new model's run keeps the old model's choice (a 'not available' warning per frame)
  function sendLiveField(s) {
    const key = `${s.physics}.${s.component}`;
    if (key === F.liveSent) return;
    F.liveSent = key;
    OS.command('set_live_field', s).catch(() => { F.liveSent = null; });   // a refusal is shown by OS.command
  }

  function onPlaneChosen() {
    snapshotLabel();
    if (F.shown && (F.shown.kind === 'snapshot' || F.shown.kind === 'frame')) { stopReplay(); fetchSnapshot(); }
    else showState();
  }

  // a cut chosen elsewhere (another view): pick the nearest cell centre on that axis (gui _on_canvas_cut_requested);
  // the field is read once the cuts settle (a dragged cut line sends a burst)
  const CUT_DELAY_MS = 120;
  OS.on('field_cut_requested', ({ axis, position }) => {
    const planes = planeChoices();
    if (!planes || !planes.positions[axis] || !planes.positions[axis].length) return;
    const before = currentPlane();
    if ((position === null || position === undefined) && F.axis.value === axis) return;
    F.axis.value = axis;
    fillPositions(false);
    if (position !== null && position !== undefined) {
      const values = planes.positions[axis].map((p) => p.position);
      let best = 0;
      values.forEach((value, i) => { if (Math.abs(value - position) < Math.abs(values[best] - position)) best = i; });
      F.position.selectedIndex = best;
    }
    if (currentPlane() !== before) { clearTimeout(F.cutTimer); F.cutTimer = setTimeout(onPlaneChosen, CUT_DELAY_MS); }
  });
  // the canvas' Show in viewer button: one handler for both buttons (the Qt GUI's View in browser: canvas
  // view_in_browser_requested -> MainWindow._view_in_browser)
  OS.on('viewer_requested', () => showInViewer());

  function fieldQuery(extra) {
    return { ...selection(), plane: currentPlane(), unfold: F.unfold.checked, ...extra };
  }

  let fieldToken = 0;
  async function readField(query, kind) {   // GET /api/results/field -> shown (the canvas draws it)
    const token = ++fieldToken;
    // another view replaces the replay: a frame still in flight is dropped (else it would land over this read)
    stopReplay();
    ++frameToken;
    let reply;
    try { reply = await OS.api(`/api/results/field?${qs(query)}`); }
    catch (e) { setMessage(`Field not read: ${e.message}`, true); return null; }
    if (token !== fieldToken) return null;
    if (!reply.available) {
      if (kind === 'live') return null;   // an evicted live frame (a newer one is on its way): not an error
      if (reply.snapshot_problem && F.shown) restoreShownPlane();
      setMessage(reply.message, true);
      return null;
    }
    const shown = { reply };
    showField({ ...shown, kind, query });
    return shown;
  }

  function restoreShownPlane() {   // an unstored vertical cut: the combos go back to the shown field's cut
    const plane = F.shown && F.shown.reply.plane;
    if (!plane || plane[0] === F.axis.value) return;
    F.axis.value = plane[0];
    fillPositions(false);
    const index = [...F.position.options].findIndex((o) => Number(o.value) === plane[1]);
    if (index >= 0) F.position.selectedIndex = index;
    snapshotLabel();
  }

  function showField(shown) {
    F.shown = shown;
    if (PR.line && PR.choice && !PR.choice.value) { PR.field = shownFieldQuery(); PR.view.requestRedraw(); }
    if (shown.reply.note) setMessage(shown.reply.note, true);
    if (F.symmetric === null) F.symmetricBox.checked = shown.reply.levels.default_symmetric;
    // the canvas field view shows the same field (canvas.js posts it to /api/scene/field)
    const reply = shown.reply;
    window.dispatchEvent(new CustomEvent('os:field-shown', { detail: { physics: reply.physics,
      component: reply.component, plane: reply.plane ? `${reply.plane[0]}:${reply.plane[1]}` : null,
      snapshot: shown.query.snapshot ?? null, kept: shown.query.kept ?? null, live: shown.query.live ?? null,
      dft: shown.query.dft ?? null, frequency: shown.query.frequency ?? null, intensity: shown.query.intensity ?? null,
      unfold: F.unfold.checked, sweep_value: reply.sweep_value, ...fieldStyle() } }));
  }

  function fieldStyle() {   // the colours the canvas field view and 3D preview planes follow (gui canvas set_colormap /
    // set_symmetric, show_field's color_range: the fixed replay limits); canvas.js listens to 'os:field-style' too
    const reply = F.shown && F.shown.reply;
    const fixed = F.shown && F.shown.kind === 'frame' && F.fixed.checked && reply && reply.fixed_levels;
    return { colormap: F.cmap.value || null, symmetric: F.symmetricBox.checked,   // '': the field's own
             color_range: fixed ? reply.fixed_levels.plain : null };
  }

  function styleChanged() {
    if (F.shown) window.dispatchEvent(new CustomEvent('os:field-style', { detail: fieldStyle() }));
  }

  function showState(quiet) {   // gui show_selected_field: the session state
    stopReplay();
    if (!selection()) { if (!quiet) setMessage('No fields yet: build the model first.', true); return; }
    if (!R.views.available || R.views.busy) return;
    F.dft = null;
    readField(fieldQuery({}), 'state');
  }

  // the chosen field at the chosen sweep value (its kept snapshot), else the session state
  function showChosen() { return keptIndex() === null ? showState() : fetchSnapshot(); }

  function reshow() {   // unfold toggled: the same view again
    if (!F.shown) return;
    if (F.shown.kind === 'frame') { F.frames = null; showFrame(Number(F.slider.value)); fetchSnapshot(); return; }
    readField({ ...F.shown.query, unfold: F.unfold.checked }, F.shown.kind);
  }

  function pauseFollow() {   // a snapshot / DFT view unticks Follow live; the next run ticks it again
    if (F.followBox.checked) { F.followBox.checked = false; F.pausedByView = true; }
  }

  // Follow live: a live frame of the selected field is shown (newest wins while one is read)
  let liveBusy = false, livePending = null;
  function followLive(d) {
    const s = selection();
    if (!F.followBox || !F.followBox.checked || !s || !d.meta || d.meta.physics !== s.physics || d.meta.component !== s.component) return;
    if (liveBusy) { livePending = d; return; }
    liveBusy = true;
    readField({ live: d.id, unfold: F.unfold.checked }, 'live').finally(() => {
      liveBusy = false;
      if (livePending) { const next = livePending; livePending = null; followLive(next); }
    });
  }
  OS.on('live_frame', followLive);

  /* ---- snapshots ---- */
  function snapshotInfo() {
    const kept = keptIndex();
    if (kept === null) return R.views && R.views.snapshots;
    const entry = R.views.kept_values.find((k) => k.index === kept);
    return entry ? entry.snapshots : null;
  }

  // what the slider addresses: the kept sweep value and its snapshots (count, start)
  const sliderKey = () => JSON.stringify([keptIndex(), snapshotInfo() || null]);
  function setupSlider() {
    stopReplay();
    F.frames = null;
    F.sliderKey = sliderKey();
    const info = snapshotInfo();
    const count = info ? info.count : 0;
    F.slider.max = String(Math.max(0, count - 1));
    F.slider.value = String(info ? info.start : 0);
    F.slider.disabled = !count;
    snapshotLabel();
  }

  // the slider's label and the replay rate text (server texts): one request in flight, the latest state next (a
  // dragged slider or a fast replay asks once per answer, not per frame)
  let labelToken = 0, labelBusy = false, labelAgain = false;
  async function snapshotLabel() {
    const info = snapshotInfo(), s = selection();
    const token = ++labelToken;
    if (!info || !info.count || !s) { F.snapshotText.textContent = R.texts.no_snapshots || ''; F.rate.textContent = ''; return; }
    if (labelBusy) { labelAgain = true; return; }
    labelBusy = true;
    try {
      const reply = await OS.api(`/api/results/snapshot_label?${qs({ ...s, plane: currentPlane(), kept: keptIndex(),
                                                                       index: F.slider.value, fps: F.fps.value })}`);
      if (token === labelToken && !labelAgain) { F.snapshotText.textContent = reply.text; F.rate.textContent = reply.rate; }
    } catch (e) { failed('Results: snapshot label', e); }
    finally { labelBusy = false; }
    if (labelAgain) { labelAgain = false; snapshotLabel(); }
  }
  const rateLabel = () => snapshotLabel();

  function onKeptValue() {   // the chosen sweep value's kept snapshots (or the session's), shown on the canvas
    setupSlider();
    showCanvas();
    showChosen();
  }

  // the canvas sweep slider in the field view: the Sweep value choice follows it (matched by value: the document's
  // sweep may have been edited since the run); a value that cannot be shown puts the slider back
  OS.on('results_sweep_requested', async ({ parameter, value }) => {
    if (!R.views || !F.keptSel) { OS.emit('results_sweep_refused'); return; }
    const entry = R.views.kept_values.find((k) => k.parameter === parameter && k.value === value);
    if (!entry) {
      OS.notice(`The results hold no fields at ${parameter} = ${value}: run the sweep with the fields of every value kept.`, true);
      OS.emit('results_sweep_refused');
      return;
    }
    const before = F.keptSel.value, wanted = String(entry.index);
    F.keptSel.value = wanted;
    setupSlider();
    const shown = await fetchSnapshot();
    if (shown || F.keptSel.value !== wanted) return;   // shown, or a newer choice is on its way
    F.keptSel.value = before;
    setupSlider();
    OS.emit('results_sweep_refused');
  });

  let snapshotTimer = null;
  function scheduleSnapshot() { clearTimeout(snapshotTimer); snapshotTimer = setTimeout(fetchSnapshot, 150); }

  async function fetchSnapshot() {   // the shown field, null when not read
    const info = snapshotInfo();
    if (!info || !info.count || !selection()) return null;
    pauseFollow();
    F.dft = null;
    return readField(fieldQuery({ snapshot: F.slider.value, kept: keptIndex() }), 'snapshot');
  }

  /* ---- replay ---- */
  const framesKey = () => JSON.stringify([selection(), currentPlane(), keptIndex(), F.unfold.checked]);
  function framesMatch() { return F.frames && F.frames.key === framesKey(); }

  // the frames are prepared (and held) by the server: GET frames answers their count, GET frame one frame's reply
  // (title, fixed colour limits; the canvas draws it); the browser asks a window of frames from the shown one on
  // (REPLAY_WINDOW_BYTES, 2..16 frames) ahead, so a frame's reply is there when its turn comes
  const REPLAY_WINDOW_BYTES = 64e6;
  async function togglePlay() {
    if (F.playing) { stopReplay(); return; }
    if (!snapshotInfo() || !snapshotInfo().count) { setMessage('No snapshots to replay: run a study with an output interval first.', true); return; }
    F.play.textContent = 'Pause';
    const playing = F.playing = {};   // this replay: a Pause / another Play while frames load ends it
    if (!framesMatch()) {
      setMessage('Loading replay frames…');
      const key = framesKey();
      F.frames = null;
      let reply;
      try { reply = await OS.api(`/api/results/frames?${qs(fieldQuery({ kept: keptIndex() }))}`); }
      catch (e) { if (F.playing === playing) { stopReplay(); setMessage(`Replay failed: ${e.message}`, true); } return; }
      if (F.playing !== playing) return;
      if (!reply.available) { stopReplay(); setMessage(reply.message, true); return; }
      if (reply.count !== Number(F.slider.max) + 1) {   // the run changed under the slider: its views reload
        stopReplay(); setMessage('The snapshots changed: press Play again.', true); return;
      }
      const span = Math.max(2, Math.min(16, Math.floor(REPLAY_WINDOW_BYTES / Math.max(1, reply.frame_bytes))));
      F.frames = { key, count: reply.count, window: span, cache: new Map(), wanted: [], reading: false };
      setMessage(reply.message);
    }
    let index = Number(F.slider.value);
    if (index > 0 && index >= Number(F.slider.max)) index = 0;
    F.slider.value = String(index);
    snapshotLabel();
    await showFrame(index);
    // paused, failed or replaced by another view meanwhile: F.playing changed; a false return with this replay still
    // playing is a newer frame on its way (a dragged slider): the replay goes on from it (advance waits for it)
    if (F.playing !== playing) return;
    startTimer();
  }

  function startTimer() {
    clearInterval(F.timer);
    F.timer = setInterval(advance, Math.round(1000 / Math.max(1, Math.min(60, Number(F.fps.value) || 10))));
  }

  function advance() {   // the next frame once the shown one is drawn: a slow read slows the replay, never skips
    if (!framesMatch()) { stopReplay(); return; }
    if (F.frameLoading) return;
    let next = Number(F.slider.value) + 1;
    if (next > Number(F.slider.max)) {
      if (!F.loop.checked) { stopReplay(); return; }
      next = 0;
    }
    F.slider.value = String(next);
    snapshotLabel();
    showFrame(next);
  }

  function frameAt(frames, index) {   // Promise of replay frame `index` {reply}: read once
    let frame = frames.cache.get(index);
    if (!frame) {
      const query = qs(fieldQuery({ kept: keptIndex(), index }));
      frame = (async () => {
        const reply = await OS.api(`/api/results/frame?${query}`);
        if (!reply.available) throw new Error(reply.message);
        if (reply.index !== index) throw new Error(`replay frame ${index} answered as frame ${reply.index}`);
        return { reply };
      })();
      frame.catch(() => {});   // a prefetched frame's failure is reported when it is shown
      frames.cache.set(index, frame);
    }
    return frame;
  }

  // the window from `index` on (wrapping when looping), read one frame at a time in order (a burst of reads would
  // also make the ArrayStore evict arrays before they are fetched); frames behind are released
  function prefetch(frames, index) {
    const wanted = [];
    for (let k = 0; k < frames.window; k++) {
      let at = index + k;
      if (at >= frames.count) { if (!F.loop.checked) break; at %= frames.count; }
      if (!wanted.includes(at)) wanted.push(at);
    }
    for (const at of frames.cache.keys()) if (!wanted.includes(at)) frames.cache.delete(at);
    frames.wanted = wanted;
    prefetchNext(frames);
  }
  function prefetchNext(frames) {
    if (frames.reading || F.frames !== frames) return;
    const next = frames.wanted.find((at) => !frames.cache.has(at));
    if (next === undefined) return;
    frames.reading = true;
    frameAt(frames, next).catch(() => {}).finally(() => { frames.reading = false; prefetchNext(frames); });
  }

  let frameToken = 0;
  async function showFrame(index) {   // true once shown; the newest request wins (a dragged slider)
    const frames = F.frames;
    if (!frames || !(index >= 0 && index < frames.count)) return false;
    const token = ++frameToken;
    ++fieldToken;   // a field read still in flight would replace the frame
    const query = fieldQuery({ snapshot: index, kept: keptIndex() });   // the frame's own (exports, line profile)
    prefetch(frames, index);
    F.frameLoading = true;
    let frame;
    try { frame = await frameAt(frames, index); }
    catch (e) {
      if (token !== frameToken) return false;
      F.frameLoading = false;
      stopReplay();
      if (F.frames === frames) F.frames = null;
      setMessage(`Replay failed: ${e.message}`, true);
      return false;
    }
    if (token !== frameToken) return false;   // a newer frame is on its way
    F.frameLoading = false;
    if (F.frames !== frames) return false;
    pauseFollow();
    showField({ ...frame, kind: 'frame', query });
    return true;
  }

  function stopReplay() {
    clearInterval(F.timer);
    F.playing = null;
    F.frameLoading = false;
    if (F.play) F.play.textContent = 'Play';
  }

  /* ---- colour limits of the shown field (Export figure; the canvas draws the field) ---- */
  function shownLevels(reply) {   // {limits, ticks}: the fixed replay limits when ticked, symmetric or plain by the box
    const symmetric = F.symmetricBox.checked ? 'symmetric' : 'plain';
    const levels = F.shown && F.shown.kind === 'frame' && F.fixed.checked && reply.fixed_levels ? reply.fixed_levels : reply.levels;
    return { limits: levels[symmetric], ticks: levels.ticks[symmetric] };
  }

  /* ---- exports ---- */
  function shownBody(path) {   // the drawn field's own query (a replay frame's names its snapshot, not the slider's)
    return { ...F.shown.query, unfold: F.unfold.checked, path };
  }

  async function exportField() {
    if (!F.shown) { setMessage('No field shown: show a field first.', true); return; }
    const path = await saveDialog('Export field data', `${F.shown.reply.export_stem}.npz`, TABLE_SUFFIXES);
    if (path) postExport('export_field', shownBody(path));
  }

  async function exportVolume() {
    const s = selection();
    if (!s) { setMessage('Volume export needs a built 3D model: build it and select a field first.', true); return; }
    const stem = F.shown ? F.shown.reply.export_stem : `${s.physics}_${s.component}`;
    const path = await saveDialog('Export volume data', `${stem}_volume.npz`, ['.npz']);
    if (path) postExport('export_volume', { ...s, path });
  }

  async function exportFigure() {
    if (!F.shown) { setMessage('No field shown: show a field first.', true); return; }
    const path = await saveDialog('Export figure', 'field.pdf', PLOT_SUFFIXES);
    if (!path) return;
    const body = shownBody(path);
    body.cmap = F.cmap.value || F.shown.reply.cmap;
    body.levels = shownLevels(F.shown.reply).limits;   // the whole field at the default figure size (no view)
    body.limits = OS.canvasColorLimits();   // the canvas' own colour limits and log scale on top
    postExport('export_figure', body);
  }

  /* ================================================================================================ Viewer */
  /* The Viewer panel (View column, right of the Model tab; the 3D preview's tab before). 'Result page': the chosen
     field's self-contained page (the Qt GUI's View in browser page: viz field_viewer / mode_player) in an iframe of
     /page/<id>; '3D model': canvas.js's 3D preview (3D models only: else the page alone, no switch). The Viewer has
     its own Field list (the film views of helium films, then every physics' fields; a choice there writes that page); Show in viewer (Field tab, canvas)
     sets it to the Field tab's shown field and writes the page (one write in flight: the latest wins); failures show
     in red on the Viewer's line. A new run marks the page stale; a finished study writes the Viewer's field and
     lands on it (VW.land: set by 'study_finished', used by the reload that follows); New / Open clears it.
     VW.body: the export_html request of the shown page (null: none), VW.version busts the browser cache of a page
     rewritten under the same id. The sweep slider under the page: VW.stops, one per sweep value with kept fields
     (viewerStops); VW.kept: the chosen stop's export_html `kept` (null: the session).
     A missing or stale page is written by itself when it is looked at (refreshViewer). VW.writing: a write is in
     flight; VW.held: the last one was refused, cancelled or too large to write unasked, so it waits for the Show /
     Update button, which is on screen only when the page is missing, stale or held (syncViewerButton). */
  const VIEWER_SWEEP_DELAY_MS = 200;   // slider moves settle before the value's page is written
  const VW = { frame: null, note: null, field: null, sweepRow: null, slider: null, sweepName: null, sweepText: null,
               stops: [], kept: null, sweepTimer: 0, write: null, page: null, model: null, switch: null, modes: {},
               mode: 'model', wanted: 'model', body: null, stale: false, writing: false, held: false,
               chosen: false,   // the user picked the field (else a helium film shows its film view)
               loading: 0, version: 0, land: false };

  function mountViewer(root) {
    VW.note = el('span', { class: 'res-note' });
    // the Viewer's own field choice (every physics' fields): choosing one shows its page
    VW.field = el('select', { title: 'Field whose page the Viewer shows', disabled: true,
                              onchange: () => { VW.chosen = true; showViewerChoice(); } });
    // a sweep that kept its fields: the value whose page the Viewer shows
    VW.sweepName = el('span', { style: 'white-space: nowrap' });
    VW.slider = el('input', { type: 'range', min: '0', step: '1', title: 'Sweep value whose results the Viewer shows',
                              oninput: () => {
                                setViewerKept(VW.stops[Number(VW.slider.value)].kept);
                                clearTimeout(VW.sweepTimer);
                                VW.sweepTimer = setTimeout(showViewerChoice, VIEWER_SWEEP_DELAY_MS);
                              } });
    VW.sweepText = el('span', { class: 'num' });
    VW.sweepRow = el('div', { class: 'res-viewer-sweep', hidden: true }, VW.sweepName, VW.slider, VW.sweepText);
    VW.write = el('button', { type: 'button', text: 'Show', hidden: true, onclick: () => showViewerChoice() });
    VW.frame = el('iframe', { class: 'res-viewer', title: 'Field viewer', allowfullscreen: true, hidden: true });
    VW.frame.addEventListener('load', () => sendViewerTheme());
    VW.page = el('div', { class: 'res-viewer-page' },
                 el('div', { class: 'res-row res-viewer-bar' }, el('span', { text: 'Field' }), VW.field, VW.write,
                    VW.note),
                 VW.frame, VW.sweepRow);
    // the preview sets its own element's display: it mounts inside a wrapper that the mode switch hides
    const preview = el('div', { class: 'res-viewer-model' });
    VW.model = el('div', { class: 'res-viewer-model' }, preview);
    for (const [mode, text] of [['page', 'Result page'], ['model', '3D model']]) {
      VW.modes[mode] = el('button', { type: 'button', text, onclick: () => viewerModeChosen(mode) });
    }
    VW.switch = el('div', { class: 'res-viewer-modes' },
                   el('span', { class: 'group', role: 'group', 'aria-label': 'Viewer' }, VW.modes.page, VW.modes.model));
    root.append(VW.switch, VW.page, VW.model);
    if (!OS.preview3d) throw new Error('results.js: OS.preview3d is missing (canvas.js must load first)');
    OS.preview3d.mount(preview);
    applyViewerTexts();
    fillViewerFields();
    setViewerMode(VW.body ? 'page' : 'model');
  }

  function applyViewerTexts() {   // the server's texts arrive with the first views
    if (!VW.note || !R.texts.viewer_tip) return;
    VW.write.title = VW.modes.page.title = R.texts.viewer_tip;
    VW.modes.model.title = 'Perspective picture of the model (drag to turn it)';
    if (!VW.note.textContent) VW.note.textContent = R.texts.viewer_empty;
  }

  const viewerHas3d = () => OS.preview3d && OS.preview3d.dimensions() === 3;

  // VW.wanted: the chosen view; a model that is not 3D has no 3D model view: the result page alone, no switch
  function setViewerMode(mode) {
    VW.wanted = mode;
    const model3d = viewerHas3d();
    if (!model3d) mode = 'page';
    VW.mode = mode;
    if (!VW.page) return;
    VW.switch.hidden = !model3d;
    VW.page.hidden = mode !== 'page';
    VW.model.hidden = mode !== 'model';
    for (const [name, button] of Object.entries(VW.modes)) button.setAttribute('aria-pressed', String(name === mode));
  }
  OS.on('model_dimensions', () => { setViewerMode(VW.wanted); refreshViewer(); });

  function viewerModeChosen(mode) {   // the switch: the result page written when there is none, a stale one again
    setViewerMode(mode);
    refreshViewer();
  }

  const viewerCanWrite = () => !!R.views && R.views.available && R.views.finished && !R.views.busy && !VW.writing;
  const viewerOutdated = () => !VW.body || VW.stale;

  // the result page on screen (panel raised, its view chosen, results loaded) but missing or stale: written now
  function refreshViewer() {
    if (!VW.page) return;
    syncViewerButton();
    if (VW.mode !== 'page' || !VW.page.offsetParent || OS.preview3d.dimensions() === null) return;   // null: not known yet
    if (!viewerCanWrite() || !viewerOutdated() || VW.held) return;
    // a stale page as it was asked for (its mode groups), unless another field was chosen since
    const body = VW.body && VW.body.field === VW.field.value ? VW.body : viewerChoice();
    if (body) writeViewer(body, true);
  }

  function syncViewerButton() {   // Show (no page yet) / Update (an old one), only when there is something to write
    VW.write.hidden = !(viewerCanWrite() && (viewerOutdated() || VW.held));
    VW.write.textContent = VW.frame.hidden ? 'Show' : 'Update';
  }

  OS.showViewer = (mode) => {   // the View menu's 3D preview ('model'), any panel: the Viewer to the front in `mode`
    if (mode) setViewerMode(mode);
    OS.showPanel('viewer');
  };

  function viewerNote(text, bad) {   // the Viewer's own line: its state, or why a page was not written (in red)
    VW.note.textContent = text || '';
    VW.note.classList.toggle('res-error', !!bad);
  }

  // the sweep slider's stops, in sweep order: the session's own value reads the session (every field, not only the
  // stored ones); a session of no kept value (a cancelled last value) is a stop of its own at the end
  function viewerStops() {
    const values = R.views.kept_values.filter((k) => k.index !== null);
    if (!values.length) return [];
    const stops = values.map((k) => ({ index: k.index, kept: k.session ? null : k.index, parameter: k.parameter,
                                       text: `${k.label} (${k.index + 1})` }));
    if (!values.some((k) => k.session)) {
      stops.push({ index: null, kept: null, parameter: values[0].parameter,
                   text: R.views.kept_values.find((k) => k.index === null).label });
    }
    return stops;
  }

  function setViewerKept(kept) {   // the slider and its text to sweep value `kept` (an index; null: the session)
    if (!VW.stops.length) { VW.kept = null; return; }
    const at = VW.stops.findIndex((stop) => stop.kept === kept || (kept !== null && stop.index === kept));
    if (at < 0) throw new Error(`results.js: the Viewer has no sweep value ${kept}`);
    VW.kept = VW.stops[at].kept;
    VW.slider.value = String(at);
    VW.sweepText.textContent = VW.stops[at].text;
  }

  // the film views, then every physics' fields grouped by physics; the choice kept, else the first film view, else the
  // Field tab's shown field
  function fillViewerFields(newResults) {
    if (!VW.field || !R.views) return;
    if (newResults) clearTimeout(VW.sweepTimer);   // a move over the earlier run's values
    VW.stops = viewerStops();
    VW.sweepRow.hidden = VW.stops.length < 2;
    VW.slider.max = String(Math.max(0, VW.stops.length - 1));
    VW.sweepName.textContent = VW.stops.length ? `Sweep ${VW.stops[0].parameter}:` : '';
    setViewerKept(!newResults && VW.stops.some((stop) => stop.kept === VW.kept) ? VW.kept : null);
    const v = R.views, before = VW.field.value, key = (f) => `${f.physics}.${f.name}`;
    const films = v.film_views.map((f) => el('option', { value: f.key, text: f.text }));
    VW.field.replaceChildren(...films, ...v.physics.map((p) => el('optgroup', { label: p.text },
      ...v.fields.filter((f) => f.physics === p.name).map((f) => el('option', { value: key(f), text: f.text })))));
    const keys = [...v.film_views.map((f) => f.key), ...v.fields.map(key)], shown = viewerBody();
    VW.field.value = keys.includes(before) && (VW.chosen || !films.length) ? before : films.length ? films[0].value : shown && keys.includes(shown.field) ? shown.field : keys[0] || '';
    VW.field.disabled = !keys.length;
  }

  function viewerChoice() {   // export_html request of the Viewer's field (the Field tab's DFT map when it shows that field)
    const field = VW.field && VW.field.value;
    if (!field) return viewerBody();
    const body = { field };
    if (VW.kept !== null) body.kept = VW.kept;
    const shown = viewerBody();
    if (shown && shown.field === field && shown.dft) body.dft = shown.dft;
    return body;
  }

  function showViewerChoice() {   // the Viewer's field list, sweep slider and Show / Update button
    const body = viewerChoice();
    if (!body) { viewerNote(R.texts.viewer_empty, true); return; }
    setViewerMode('page');
    writeViewer(body);
  }

  function viewerBody() {   // export_html request of the Field tab's shown (else chosen) field
    const s = F.shown ? { physics: F.shown.reply.physics, component: F.shown.reply.component } : selection();
    if (!s) return null;
    const body = { field: `${s.physics}.${s.component}` };
    if (F.shown && F.shown.kind === 'dft' && F.dft) body.dft = F.dft;
    const kept = F.shown ? F.shown.query.kept ?? null : null;   // the shown field's sweep value
    if (kept !== null) body.kept = kept;
    return body;
  }

  // Show in viewer (Field tab, canvas): the Field tab's shown field becomes the Viewer's choice, its page written there
  function showInViewer() {
    const body = viewerBody();
    if (!body) { setMessage('Nothing to show in the viewer: show a field first.', true); return; }
    if (VW.field && [...VW.field.options].some((o) => o.value === body.field)) { VW.field.value = body.field; VW.chosen = true; }
    if (VW.slider) { clearTimeout(VW.sweepTimer); setViewerKept(body.kept ?? null); }
    writeViewer(body);         // before the panel is raised: that would write a missing page itself
    OS.showViewer('page');
  }

  // auto (not asked for by the user): a mode animation past the size cap is not asked about, the note says what to press
  async function writeViewer(body, auto = false) {
    const token = ++VW.loading;
    VW.writing = true;
    syncViewerButton();
    viewerNote(R.texts.viewer_writing);
    const written = (held) => { VW.writing = false; VW.held = held; syncViewerButton(); };
    const failedNote = (text) => {
      if (token !== VW.loading) return;
      viewerNote(text, true);
      // a sweep value that was refused: the slider back to the page still shown
      const samePage = !!VW.body && !VW.stale && VW.body.field === body.field;
      if (samePage) setViewerKept(VW.body.kept ?? null);
      written(!samePage);
    };
    let reply;
    try { reply = await OS.post('/api/results/export_html', body); }
    catch (e) { failedNote(`Viewer page not written: ${e.message}`); return; }
    if (token !== VW.loading) return;
    if (!reply.available) { failedNote(reply.message); return; }
    if (reply.too_large && auto) {
      VW.body = body;
      VW.stale = true;
      viewerNote(R.texts.viewer_large);
      written(true);
      return;
    }
    if (reply.too_large) {   // a mode animation past the size cap: the mode page ask
      const boxes = reply.groups.map((g) => el('input', { type: 'checkbox', checked: g.checked }));
      const total = el('p');
      const update = () => { total.textContent = reply.totals[reply.groups.filter((g, i) => boxes[i].checked).map((g) => g.group).join(',')]; };
      boxes.forEach((b) => b.addEventListener('change', update));
      update();
      const ok = await modal(reply.title, [el('p', { text: reply.intro, style: 'white-space: pre-wrap' }),
        ...reply.groups.map((g, i) => el('label', {}, boxes[i], ` ${g.text}`)), total], [['Cancel', false], ['OK', true]]);
      if (token !== VW.loading) return;
      if (!ok) {   // the page already shown keeps its line
        viewerNote(VW.body ? (VW.stale ? R.texts.viewer_stale : VW.note.dataset.shown || '') : R.texts.viewer_empty);
        written(true);
        return;
      }
      writeViewer({ ...body, fields: reply.groups.filter((g, i) => boxes[i].checked).map((g) => g.group) });
      return;
    }
    VW.body = body;
    VW.stale = false;
    VW.frame.src = `${reply.url}?v=${++VW.version}`;
    VW.frame.hidden = false;
    VW.note.dataset.shown = `${reply.what} (page written to ${reply.path})`;
    viewerNote(VW.note.dataset.shown);
    setViewerMode('page');
    written(false);
  }

  function viewerResultsChanged(v) {   // a run / build event: the page is the earlier run's; a finished study lands
    const done = v.available && v.finished && !v.busy;
    ++VW.loading;          // a write in flight is the earlier results'
    VW.writing = false;
    VW.held = false;
    if (VW.land && done) {   // the Viewer's field (the Field tab's shown one unless chosen in the Viewer)
      VW.land = false;
      const body = viewerChoice() || VW.body;
      if (body) { writeViewer(body, true); OS.showViewer('page'); return; }
    }
    if (VW.body) {
      VW.body = { ...VW.body };
      delete VW.body.kept;   // a sweep value of the earlier run: the new results' page shows their current state
      VW.stale = true;
    }
    if (VW.note) viewerNote(VW.body ? R.texts.viewer_stale : R.texts.viewer_empty);
  }

  function clearViewer() {   // New / Open: the page was the old model's; the Viewer shows the 3D model
    ++VW.loading;
    clearTimeout(VW.sweepTimer);
    VW.body = null;
    VW.chosen = false;
    VW.stale = false;
    VW.writing = false;
    VW.held = false;
    VW.land = false;
    setViewerMode('model');
    if (!VW.frame) return;
    VW.frame.src = 'about:blank';
    VW.frame.hidden = true;
    viewerNote(R.texts.viewer_empty || '');
  }

  // the app's light / dark theme into the page (its 'message' listener; the page's own Theme button still toggles)
  function sendViewerTheme() {
    const page = VW.frame && !VW.frame.hidden && VW.frame.contentWindow;
    if (page && VW.body && typeof OS.theme === 'function') page.postMessage({ open_sol_theme: OS.theme() }, location.origin);
  }
  OS.on('theme', () => sendViewerTheme());

  /* ================================================================================== Probes / Spectra / FF */
  const P = {}, S = {}, FF = {}, D = {}, X = {}, W = {}, DV = {}, DC = {};
  function resultList(onchange) {
    return el('select', { multiple: true, class: 'res-list', title: R.texts.result_list_tip, onchange });
  }

  function buildProbes(page) {
    P.list = resultList(() => { P.view.requestRedraw(); P.fft.requestRedraw(); });
    P.removeMean = el('input', { type: 'checkbox', checked: true, onchange: () => P.fft.requestRedraw() });
    page.append(P.list);
    P.view = new PlotView(page, { request: () => (R.views.keys.probes.length ? { view: 'probes', keys: selectedValues(P.list) } : null) });
    P.fft = new PlotView(page, {
      request: () => (R.views.keys.probes.length ? { view: 'fft', keys: selectedValues(P.list), remove_mean: P.removeMean.checked } : null),
      leading: [el('label', {}, P.removeMean, ' Remove mean before FFT')] });
  }

  function buildSpectra(page) {
    S.list = resultList(() => S.view.requestRedraw());
    S.show = el('select', { title: R.texts.spectrum_show_tip, onchange: () => onSpectrumShow() },
      ...R.texts.spectrum_show_choices.map((text, i) => el('option', { value: String(i), text })));
    S.reference = el('select', { title: 'Result the ratios divide by', onchange: () => S.view.requestRedraw() });
    S.referenceLabel = el('span', { text: 'Reference' });
    page.append(S.list, el('div', { class: 'res-row' }, 'Show', S.show, S.referenceLabel, S.reference));
    S.view = new PlotView(page, { plotTip: R.texts.spectrum_plot_tip, request: () => (R.views.keys.spectra.length ? {
      view: 'spectra', keys: selectedValues(S.list), ratios: S.show.value === '1', reference: S.reference.value || null } : null) });
    onSpectrumShow(true);
  }
  function onSpectrumShow(quiet) {
    const ratios = S.show.value === '1';
    S.reference.hidden = S.referenceLabel.hidden = !ratios;
    if (!quiet) S.view.requestRedraw();
  }

  function buildFarField(page) {
    FF.key = el('select', { onchange: () => { FF.index = 0; FF.view.requestRedraw(); } });
    FF.wavelength = el('select', { onchange: () => { FF.index = Number(FF.wavelength.value); FF.view.requestRedraw(); } });
    FF.polarHost = el('div', { class: 'res-polar' });
    FF.holder = {};
    FF.index = 0;
    page.append(el('div', { class: 'res-row' }, FF.key, FF.wavelength), FF.polarHost);
    FF.view = new PlotView(page, {
      request: () => (FF.key.value ? { view: 'far_field', key: FF.key.value, frequency_index: FF.index } : null),
      onPayload: (reply) => {
        fillSelect(FF.wavelength, reply.wavelengths.map((w, i) => [String(i), w]), String(reply.frequency_index));
        FF.polar = reply.polar;
        FF.polarArrays = null;
        drawPolar();
      } });
  }

  async function drawPolar() {
    if (!FF.polarHost || FF.polarHost.offsetParent === null) return;
    const lines = FF.polar;
    if (!lines) { if (FF.holder.plot) FF.holder.plot.destroy(); FF.holder = {}; FF.polarHost.replaceChildren(); return; }
    let series;
    try {
      await loadPlotStyle();
      series = await Promise.all(lines.map(async (l) => ({ name: l.name || '', x: await fetchArray(l.x), y: await fetchArray(l.y),
                                                          color: l.color, width: l.width, dash: l.dash })));
    } catch (e) {
      if (lines !== FF.polar) return;
      if (e instanceof ArrayEvicted && !FF.evictedRetry) { FF.evictedRetry = true; FF.view.refresh(); return; }   // new ids
      failed('Results: polar pattern not fetched', e);
      return;
    }
    if (lines !== FF.polar) return;
    FF.evictedRetry = false;
    if (!FF.holder.plot) {
      FF.polarHost.replaceChildren();
      FF.holder.plot = OSPlot.create(FF.polarHost, { polar: true, title: R.texts.polar_title, style: styleStore.style || {} });
    }
    FF.holder.plot.setSeries(series);
  }

  function buildDft(page) {
    D.key = el('select', { onchange: () => fillDft() });
    D.wavelength = el('select');
    D.quantity = el('select');
    D.show = el('button', { text: 'Show on canvas', onclick: () => showDft() });
    page.append(el('div', { class: 'res-form' }, 'Monitor', D.key, 'Wavelength', D.wavelength, 'Quantity', D.quantity,
      el('span'), D.show), el('div', { class: 'res-note', text: R.texts.dft_note, title: R.texts.dft_tip }));
  }
  function fillDft() {
    const choice = R.views.dft[D.key.value] || { wavelengths: [], quantities: [] };
    fillSelect(D.wavelength, choice.wavelengths.map((w, i) => [String(i), w]), D.wavelength.value);
    fillSelect(D.quantity, choice.quantities.map(([label, key]) => [key, label]), D.quantity.value);
    D.show.disabled = !choice.wavelengths.length;
  }
  async function showDft() {
    if (!D.key.value || D.wavelength.value === '') { setMessage('No DFT result yet: compute first.', true); return; }
    showCanvas();
    stopReplay();
    pauseFollow();
    const dft = D.key.value;
    const shown = await readField({ dft, frequency: D.wavelength.value, intensity: D.quantity.value,
                                    unfold: F.unfold.checked }, 'dft');
    if (shown) F.dft = dft;   // the canvas shows it (os:field-shown)
  }

  /* ================================================================================= Curves & tables (xy) */
  function buildXy(page) {
    X.key = el('select', { onchange: () => X.view.requestRedraw() });
    X.column = el('select', { title: R.texts.table_x_tip, onchange: () => X.view.requestRedraw() });
    X.choices = [];
    X.table = el('div', { class: 'res-tablebox', style: 'max-height: 40%' });
    X.view = new PlotView(page, {
      leading: [X.key, X.column], seriesTip: R.texts.xy_series_tip,
      request: () => (X.key.value ? { view: 'xy', key: X.key.value, x_column: X.column.value, x_columns: X.choices } : null),
      onPayload: (reply) => {
        X.choices = reply.x_columns;
        fillSelect(X.column, reply.x_columns.map((c) => [c, c || '(row)']), reply.x_column);
        X.column.hidden = !reply.table;
        X.view.plotHost.hidden = !reply.plot_visible;
        fillTable(X.table, reply.table && reply.table.headers, reply.table && reply.table.rows);
      } });
    page.append(X.table);
  }

  // fillTable(box, headers, rows, tips?): box shows the table (headers null: none). The same table again keeps the
  // shown one (Qt _fill_result_table: a refresh during a run does not rebuild it); rows are added TABLE_CHUNK at a
  // time as the end comes into view, so a long table result costs its visible rows, not one DOM row per value
  const TABLE_CHUNK = 500;
  function fillTable(box, headers, rows, tips) {
    const signature = JSON.stringify([headers, rows, tips || null]);
    if (box.shownTable === signature) return;
    box.shownTable = signature;
    if (box.tableObserver) { box.tableObserver.disconnect(); box.tableObserver = null; }
    if (!headers) { box.replaceChildren(); return; }
    const body = el('tbody');
    const sentinel = el('tr', {}, el('td', { colspan: String(Math.max(1, headers.length)) }));
    let next = 0;
    const more = () => {
      const end = Math.min(rows.length, next + TABLE_CHUNK);
      for (let r = next; r < end; r++) {
        body.append(el('tr', {}, ...rows[r].map((cell, c) =>
          el('td', { text: cell, title: tips && tips[r] ? tips[r][String(c)] : undefined }))));
      }
      next = end;
      sentinel.firstChild.textContent = `${rows.length - next} more rows…`;
      if (next < rows.length) body.append(sentinel);
      else { sentinel.remove(); if (box.tableObserver) { box.tableObserver.disconnect(); box.tableObserver = null; } }
    };
    more();
    box.replaceChildren(el('table', { class: 'res-table' },
      el('thead', {}, el('tr', {}, ...headers.map((c) => el('th', { text: c })))), body));
    if (next < rows.length) {
      box.tableObserver = new IntersectionObserver((entries) => { if (entries.some((e) => e.isIntersecting)) more(); });
      box.tableObserver.observe(sentinel);
    }
  }

  /* ========================================================================================= Derived values */
  function buildDerived(page) {
    DV.table = el('div', { class: 'res-tablebox' });
    page.append(DV.table, el('div', { class: 'res-row' },
      el('button', { text: 'Evaluate', title: "Evaluate the model's derived values on the current results (their current definitions)",
                     onclick: () => evaluateDerived() }),
      el('button', { text: 'Export table…', title: R.texts.export_table_tip, onclick: async () => {
        const path = await saveDialog('Export derived values', 'derived_values.csv', ['.csv', '.npz']);
        if (path) postExport('export_derived', { path });
      } })));
    DV.series = new PlotView(page, { request: () => (R.views.derived_series ? { view: 'derived_series' } : null) });
  }

  function showDerivedRows(reply) {
    fillTable(DV.table, R.texts.derived_headers, reply.rows.map((r) => r.texts), reply.rows.map((r) => r.tips));
    DV.series.root.hidden = !R.views.derived_series;
  }
  let derivedToken = 0;
  async function loadDerived() {
    const token = ++derivedToken;
    try { const reply = await OS.api('/api/results/derived'); if (token === derivedToken) showDerivedRows(reply); }
    catch (e) { failed('Results: derived values', e); }
  }
  async function evaluateDerived() {
    const token = ++derivedToken;
    let reply;
    try { reply = await OS.post('/api/results/evaluate', {}); } catch (e) { setMessage(e.message, true); return; }
    if (token !== derivedToken) return;
    if (!reply.available) { setMessage(reply.message, true); return; }
    showDerivedRows(reply);
  }

  function buildDerivedCurves(page) {
    DC.view = new PlotView(page, { plotTip: 'Plot shown: derived curves naming the same plot are drawn together',
                                   request: () => (R.views.tabs.derived_curves ? { view: 'derived_curves' } : null) });
  }

  function buildSweep(page) {
    W.info = el('div', { class: 'res-msg' });
    page.append(W.info);
    W.view = new PlotView(page, { plotTip: 'Quantity plotted against the swept parameter',
                                  request: () => (R.views.tabs.sweep ? { view: 'sweep' } : null),
                                  onPayload: (reply) => { W.info.textContent = reply.info; } });
  }

  /* ============================================================ Parity sectors / Convergence / Estimation */
  const SC = {}, CV = {}, ES = {}, PS = {}, PR = { line: null, field: null, curves: [] };
  function buildSectors(page) {
    SC.info = el('div', { class: 'res-msg' });
    SC.table = el('div', { class: 'res-tablebox', title: R.texts.sectors_tip });
    page.append(SC.info, SC.table);
  }

  function buildConvergence(page) {
    CV.info = el('div', { class: 'res-msg' });
    CV.table = el('div', { class: 'res-tablebox', style: 'max-height: 40%', title: R.texts.convergence_table_tip });
    CV.richardson = el('div', { class: 'res-msg' });
    CV.keep = el('button', { text: 'Keep adapted mesh', title: R.texts.keep_mesh_tip, disabled: true,
                             onclick: () => studyAction('keep_adapted_mesh') });
    page.append(CV.info, CV.table);
    CV.view = new PlotView(page, { plotTip: R.texts.convergence_plot_tip,
                                   request: () => (R.views.tabs.convergence ? { view: 'convergence' } : null) });
    page.append(CV.richardson, el('div', { class: 'res-row' }, CV.keep));
  }

  function buildEstimation(page) {
    ES.info = el('div', { class: 'res-msg' });
    ES.parameters = el('div', { class: 'res-tablebox', title: R.texts.parameters_table_tip });
    ES.data = el('div', { class: 'res-tablebox', title: R.texts.data_table_tip });
    ES.statistics = el('div', { class: 'res-msg' });
    ES.use = el('button', { text: 'Use fitted values', title: R.texts.use_fitted_tip, disabled: true,
                            onclick: () => studyAction('use_fitted') });
    page.append(ES.info, ES.parameters, ES.data);
    ES.view = new PlotView(page, { request: () => (R.views.tabs.estimation ? { view: 'estimation' } : null) });
    page.append(ES.statistics, el('div', { class: 'res-row' }, ES.use));
  }

  function buildParameterStudy(page) {
    PS.info = el('div', { class: 'res-msg' });
    PS.statistics = el('div', { class: 'res-tablebox', title: R.texts.statistics_tip });
    PS.sensitivity = el('div', { class: 'res-tablebox', title: R.texts.sensitivity_tip });
    PS.unused = el('div', { class: 'res-tablebox', title: R.texts.unused_tip });
    page.append(PS.info, PS.statistics);
    PS.view = new PlotView(page, {
      request: () => (R.views.tabs.parameter_study ? { view: 'parameter_study' } : null) });
    page.append(PS.sensitivity, PS.unused);
  }

  function infoLine(node, text, color) {
    node.textContent = text || '';
    node.style.color = color || '';
  }

  function fillStudyTabs(v) {   // contents of the study summary tabs (app_state results_text / results_study)
    infoLine(SC.info, v.sectors.info);
    fillTable(SC.table, v.sectors.headers.length ? v.sectors.headers : null, v.sectors.rows);
    const c = v.convergence;
    infoLine(CV.info, c.info, c.color);
    fillTable(CV.table, c.headers.length ? c.headers : null, c.rows);
    CV.richardson.textContent = c.richardson;
    CV.keep.disabled = !c.can_keep;
    const e = v.estimation;
    infoLine(ES.info, e.info, e.color);
    fillTable(ES.parameters, R.texts.parameter_columns, e.parameters);
    fillTable(ES.data, R.texts.data_columns, e.data);
    ES.statistics.textContent = e.statistics;
    ES.use.disabled = !e.can_use;
    const p = v.parameter_study;
    infoLine(PS.info, p.info, p.color);
    fillTable(PS.statistics, p.statistics.length ? R.texts.statistics_columns : null, p.statistics);
    fillTable(PS.sensitivity, p.sensitivity.length ? R.texts.sensitivity_columns : null, p.sensitivity);
    fillTable(PS.unused, p.unused.length ? R.texts.unused_columns : null, p.unused);
  }

  async function studyAction(route) {   // Keep adapted mesh / Use fitted values: one document edit on the server
    let reply;
    try { reply = await OS.post(`/api/results/${route}`, {}); }
    catch (e) { setMessage(e.message, true); return; }
    setMessage(reply.message, !reply.available);
    if (reply.available) OS.refresh();
  }

  /* ====================================================================================== Line profile */
  function buildProfile(page) {
    PR.info = el('div', { class: 'res-msg' });
    PR.choice = el('select', { title: R.texts.profile_choice_tip, onchange: () => PR.view.requestRedraw() });
    const draw = el('button', { text: 'Draw profile line', title: 'Draw a line over the field view (the canvas '
      + 'profile tool); its profile is plotted here', onclick: () => {
      if (!F.shown) { setMessage('The line profile needs a field: show a result first.', true); return; }
      OS.emit('profile_line_set', { p0: null, p1: null });
    } });
    page.append(PR.info);
    PR.view = new PlotView(page, {
      leading: [PR.choice, draw],
      request: () => {
        if (PR.choice.value) return { view: 'profile', curve: PR.choice.value, plane: currentPlane() };
        return PR.line ? { view: 'profile', line: PR.line, field: PR.field } : { view: 'profile' };
      },
      onPayload: (reply) => { PR.info.textContent = reply.info; } });
  }

  // the drawn line, then the line curves (kept by name; when the curve list changes while no line is drawn, the
  // first curve: gui _update_profile_choices)
  function fillProfileChoices(v) {
    const current = PR.choice.value;
    const names = v.profile_choices.filter((c) => c.curve).map((c) => c.curve);
    let chosen = '';
    if (current && names.includes(current)) chosen = current;
    else if (!PR.line && names.length && JSON.stringify(names) !== JSON.stringify(PR.curves)) chosen = names[0];
    PR.curves = names;
    fillSelect(PR.choice, v.profile_choices.map((c) => [c.curve || '', c.label]), chosen);
    PR.choice.value = chosen;
  }

  function shownFieldQuery() {   // the query of the shown field (the one the canvas draws the profile line on)
    if (!F.shown) return null;
    return { ...F.shown.query, unfold: F.unfold.checked };
  }

  // the canvas profile line (metres in the shown field's axes): a drawn-line profile of the shown field
  OS.on('profile_line', (d) => {
    if (!PR.view || !d || !Array.isArray(d.p0) || !Array.isArray(d.p1)) return;
    const field = shownFieldQuery();
    if (!field) { setMessage('The line profile needs a field: show a result first.', true); return; }
    PR.line = { p0: d.p0.map(Number), p1: d.p1.map(Number) };
    PR.field = field;
    PR.choice.value = '';   // a drawn line replaces the chosen curve's line
    PR.view.requestRedraw();
  });

  /* lists / choices of the result tabs after a views load (selections kept by key) */
  function fillLists() {
    const keys = R.views.keys;
    for (const [list, entries] of [[P.list, keys.probes], [S.list, keys.spectra]]) {
      const before = new Set(selectedValues(list));
      fillSelect(list, entries.map((k) => [k, k]));
      for (const option of list.options) option.selected = before.has(option.value);
    }
    fillSelect(S.reference, [['', '(none)'], ...keys.spectra.map((k) => [k, k])], S.reference.value);
    fillSelect(FF.key, keys.far_field.map((k) => [k, k]), FF.key.value);
    fillSelect(D.key, keys.dft.map((k) => [k, k]), D.key.value);
    fillDft();
    fillSelect(X.key, keys.xy.map((k) => [k, k]), X.key.value);
  }

  /* =========================================================================================== tab plugins */
  /* A tab another script fills (iterations.js), its id listed in TABS: OS.resultsTab(id, {build(page): once, with
     the other tabs; update(views): every /api/results load (the plugin may fetch); visible() -> bool from its own
     data; shown(): its tab was selected}). The plugin calls OS.resultsTabsChanged() when visible() may have changed.
     A visible plugin tab also shows without results (a failed run: its iterations tell why; it is then selected). */
  const plugins = {};
  OS.resultsTab = (id, plugin) => {
    if (!TABS.some(([tab]) => tab === id)) throw new Error(`results tab plugin '${id}': not in TABS`);
    if (plugins[id]) throw new Error(`results tab plugin '${id}' registered twice`);
    for (const key of ['build', 'update', 'visible', 'shown']) {
      if (typeof plugin[key] !== 'function') throw new Error(`results tab plugin '${id}' misses ${key}()`);
    }
    plugins[id] = plugin;
    if (built) plugin.build(R.pages[id]);
    if (R.views) { plugin.update(R.views); OS.resultsTabsChanged(); }
  };
  OS.resultsTabsChanged = () => { if (R.views && showTabs() && built) selectTab(R.tab); };

  function showTabs() {   // the empty state, the tab bar and the tab choice of R.views and the plugins
    const v = R.views;
    const pluginShown = Object.keys(plugins).find((id) => plugins[id].visible());
    // the Field / Line profile pages have nothing to choose from either
    const none = !v.available && !v.busy && !pluginShown;
    R.empty.hidden = !none;
    R.bar.hidden = R.body.hidden = R.msg.hidden = none;
    for (const [id] of TABS) {
      R.tabs[id].hidden = plugins[id] ? !plugins[id].visible()
        : !ALWAYS_SHOWN.has(id) && !v.tabs[id] && !(id === 'derived_values' && v.derived_series);
    }
    const was = R.tab;
    R.tab = !v.available && !v.busy && pluginShown ? pluginShown : (R.tabs[R.tab].hidden ? 'field' : R.tab);
    return R.tab !== was;   // the caller selects it (loadViews does at its end)
  }

  /* ================================================================================================ events */
  let reloadTimer = null;
  let reloadNew = false;
  function scheduleReload(delay, newResults) {   // a burst of events (built + study_finished, edits): one reload
    reloadNew = reloadNew || newResults;
    clearTimeout(reloadTimer);
    reloadTimer = setTimeout(() => {
      const fresh = reloadNew;
      reloadNew = false;
      if (R.root) loadViews(false, fresh);
    }, delay);
  }
  for (const type of ['built', 'study_finished', 'study_failed', 'build_failed', 'sweep_step', 'sweep_value_done']) {
    OS.on(type, () => scheduleReload(50, true));
  }
  // a finished study lands on its result page in the Viewer (viewerResultsChanged, in the reload this event starts)
  OS.on('study_finished', () => { VW.land = true; });
  OS.on('study_started', () => {
    VW.land = false;
    stopReplay();
    if (F.pausedByView && F.followBox) { F.followBox.checked = true; F.pausedByView = false; }
    setMessage('Study running…');
    scheduleReload(50, true);
  });
  let liveTimer = null;
  OS.on('live_results', () => {   // probe previews: at most every 200 ms, only while shown
    if (liveTimer || !P.view) return;
    liveTimer = setTimeout(() => { liveTimer = null; P.view.requestRedraw(); P.fft.requestRedraw(); }, 200);
  });

  OS.registerPanel('results', {
    title: 'Results', area: 'right', order: 50, mount,
    // document edits: banner, analytic curves, derived rows and tab visibility follow (debounced); only when the
    // document revision or the run state changed (a bare selection, an issues refresh: nothing to reload)
    update(state) {
      const key = JSON.stringify([state.version, state.run]);
      if (!R.root || !R.views || key === R.stateKey) return;
      R.stateKey = key;
      scheduleReload(300, false);
    },
  });

  // the Viewer: right of the Model tab (order 0), which is the View column's first tab and the one a page opens on
  OS.registerPanel('viewer', {
    title: 'Viewer', area: 'right', order: 5, mount: mountViewer,
    shown: () => refreshViewer(),   // a page missing or gone stale while another tab was in front
    update(state) { if (OS.preview3d) OS.preview3d.update(state); },   // the 3D model follows edits and the selection
  });

  /* ---- shared with other panels (compare.js): the curve view over another route prefix ({api, say} options) ---- */
  OS.ResultsPlotView = PlotView;
})();
