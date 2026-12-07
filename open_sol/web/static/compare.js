/* Compare runs panel: saved runs (and 'This run', the worker's last finished run) side by side, the first run the
   reference. Every rule and text is the server's (open_sol/web/compare_api.py over app_state.run_compare): this file
   keeps the run set, lays out the sections and draws.
   Run set: [{kind: 'folder', path} | {kind: 'session'}] in the browser's localStorage (STORE_KEY {instance, runs}; not
   in the model, shared by this window and an own tab of it; a set of another server instance reads as empty, so every
   start begins with none), sent with every request. 'Add run folder…' (OS.fileDialog, kind 'run')
   adds the folder, or every run folder in it (POST /api/compare/runs); 'Add this run' while GET /api/compare says a
   finished run is held. Runs are moved up / down (the first is the reference) and removed; colours follow the order
   (overview runs[].color: results_plots.SERIES_COLORS, the curve colours).
   Sections (POST /api/compare/overview, summaries and models only): What differs (model settings that differ, then
   the solvers as run, differing cells marked), What it cost (time, memory, mesh, solver work with the ratio to the
   reference and a bar per row), What it gave: derived values (difference to the reference), Curves (one curve choice
   of every run: OS.ResultsPlotView of results.js over /api/compare, so its unit / series / export / Compare data /
   plot style work as in Results) and Fields (POST /api/compare/field: each run's field on ONE colour scale, the
   difference to the reference below on one symmetric scale; arrays as /array/<id> bytes, OS.colormap tables, tick
   texts from the server: no number is formatted here). Arrays are read only when their section is drawn.
   Redrawn when the run set changes and, with 'This run' in the set, after each run end, only while visible. Panel id
   'compare' (right area); View > Compare runs shows it; 'Open in its own tab' opens ?view=compare (focus for good). */
(function () {
  'use strict';

  const SOLO = new URLSearchParams(location.search).get('view') === 'compare';
  const STORE_KEY = 'open_sol.compare_runs';
  const RUN_EVENTS = ['built', 'build_failed', 'study_finished', 'study_failed'];
  const REFRESH_DELAY_MS = 400;
  const DTYPES = { float32: Float32Array, float64: Float64Array };
  const IMAGE_MAX_PX = 340;   // the tallest field picture (CSS px)
  const BAR_PX = 70;          // colour bar canvas width (CSS px)

  const C = {
    instance: null,   // /api/state instance of this server process (the run set is kept per instance)
    host: null, root: null, list: null, body: null, msg: null, empty: null, sessionButton: null, focusButton: null,
    runs: [], texts: null, session: { available: false, message: '' }, overview: null, token: 0, dirty: true,
    timer: 0, focus: false, overlay: null, sections: {}, plot: null, curveSel: null, fieldSel: null, symBox: null,
    fieldGrid: null, fieldNote: null, fieldToken: 0, field: null, retried: false,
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
    for (const child of children.flat()) if (child !== null && child !== undefined && child !== false) node.append(child);
    return node;
  }

  const STYLE = `
.cmp-panel { display: flex; flex-direction: column; height: 100%; min-height: 0; background: var(--panel); color: var(--ink); }
.cmp-overlay { position: fixed; inset: 0; z-index: 30; background: var(--bg); display: flex; flex-direction: column; }
.cmp-overlay > .cmp-panel { flex: 1; min-height: 0; }
.cmp-panel .cmp-bar { display: flex; gap: 6px; align-items: center; padding: 4px 6px; flex-wrap: wrap; border-bottom: 1px solid var(--rule); }
.cmp-panel .cmp-bar .sep { flex: 1; }
.cmp-panel .cmp-bar .title { font-weight: 600; padding: 0 6px; }
.cmp-panel .cmp-msg { font-size: 12px; color: var(--ink-2); padding: 0 8px; min-height: 0; }
.cmp-panel .cmp-msg.bad { color: var(--error); }
.cmp-panel .cmp-scroll { flex: 1; min-height: 0; overflow: auto; padding: 8px 14px 40px; }
.cmp-panel .cmp-empty { max-width: 640px; margin: 24px auto; padding: 16px 20px; border: 1px dashed var(--rule);
  border-radius: 6px; color: var(--ink-2); white-space: pre-line; line-height: 1.45; }
.cmp-runs { display: flex; flex-direction: column; gap: 3px; margin-bottom: 10px; }
.cmp-run { display: flex; align-items: center; gap: 8px; padding: 4px 8px; border: 1px solid var(--rule); border-radius: 5px;
  background: var(--panel-2); min-width: 0; }
.cmp-run .sw { flex: none; width: 12px; height: 12px; border-radius: 3px; }
.cmp-run .name { font-weight: 600; white-space: nowrap; }
.cmp-run .ref { flex: none; font-size: 11px; padding: 0 6px; border-radius: 8px; background: var(--accent); color: var(--panel); }
.cmp-run .info { flex: 1; min-width: 0; color: var(--ink-2); font-size: 12px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.cmp-run .info.bad { color: var(--error); white-space: normal; }
.cmp-run button { flex: none; min-width: 26px; padding: 1px 6px; }
.cmp-sec { margin: 14px 0 6px; }
.cmp-sec > h3 { margin: 0 0 2px; font-size: 14px; }
.cmp-sec > .tip { margin: 0 0 6px; font-size: 12px; color: var(--ink-2); max-width: 900px; }
.cmp-sec h4 { margin: 10px 0 4px; font-size: 12.5px; color: var(--ink-2); }
.cmp-sec .none { color: var(--ink-3); font-size: 12px; font-style: italic; }
.cmp-table { border-collapse: collapse; font-size: 12px; margin-bottom: 4px; }
.cmp-table th, .cmp-table td { border-bottom: 1px solid var(--rule); padding: 3px 8px; text-align: left; vertical-align: top; }
.cmp-table thead th { position: sticky; top: -8px; background: var(--panel); z-index: 1; white-space: nowrap; }
.cmp-table thead th .sw { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 5px; }
.cmp-table th.cmp-group { background: var(--panel-2); color: var(--ink-2); font-weight: 600; }
.cmp-table td.what { color: var(--ink-2); max-width: 280px; }
.cmp-table td.what b { color: var(--ink); font-weight: 600; }
.cmp-table td.chg { background: color-mix(in srgb, var(--warning) 18%, transparent); }
.cmp-table td.miss { color: var(--ink-3); font-style: italic; }
.cmp-table tr.differs td.what b { color: var(--warning); }
.cmp-table td.num { font-variant-numeric: tabular-nums; white-space: nowrap; min-width: 110px; }
.cmp-table td.num .ratio { color: var(--ink-2); margin-left: 6px; font-size: 11px; }
.cmp-table td.num .ratio.ref { color: var(--ink-3); }
.cmp-table td.num .track { height: 4px; border-radius: 2px; background: var(--rule); margin-top: 2px; overflow: hidden; }
.cmp-table td.num .track > span { display: block; height: 100%; border-radius: 2px; }
.cmp-table td.num .sub { color: var(--ink-2); font-size: 11px; }
.cmp-table td.num .err { color: var(--ink-3); font-size: 11px; white-space: normal; }
.cmp-curves { display: flex; flex-direction: column; height: 420px; min-height: 260px; resize: vertical; overflow: hidden; }
.cmp-row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 6px; font-size: 12px; }
.cmp-fields { display: grid; gap: 10px 12px; align-items: start; }
.cmp-fields .cell { min-width: 0; }
.cmp-fields .cell .head { font-size: 12px; font-weight: 600; display: flex; gap: 5px; align-items: center; margin-bottom: 2px; }
.cmp-fields .cell .head .sw { width: 9px; height: 9px; border-radius: 2px; }
.cmp-fields .cell canvas.map { display: block; width: 100%; max-height: ${IMAGE_MAX_PX}px; background: var(--panel-2); }
.cmp-fields .cell .text { font-size: 11.5px; color: var(--ink-2); margin-top: 3px; }
.cmp-fields .cell .text.main { color: var(--ink); }
.cmp-fields .cell .msg { font-size: 12px; color: var(--ink-3); font-style: italic; padding: 12px 0; }
.cmp-fields canvas.cbar { display: block; width: ${BAR_PX}px; }
.cmp-fields .rowlabel { grid-column: 1 / -1; font-size: 12.5px; color: var(--ink-2); font-weight: 600; margin-top: 4px; }
.cmp-fieldnote { font-size: 12px; color: var(--ink-2); margin-top: 4px; }`;

  // ---- the run set (localStorage, per server instance) ----
  function loadRuns() {
    const text = C.instance ? localStorage.getItem(STORE_KEY) : null;
    if (!text) return [];
    let stored;
    try { stored = JSON.parse(text); } catch (e) { stored = null; }
    if (stored && stored.instance !== undefined && stored.instance !== C.instance) return [];   // an earlier start's
    const runs = stored ? stored.runs : null;
    const good = Array.isArray(runs) && runs.every((r) => r && (r.kind === 'session' ||
                                                             (r.kind === 'folder' && typeof r.path === 'string')));
    if (!good) {
      localStorage.removeItem(STORE_KEY);
      if (!Array.isArray(stored)) OS.notice('Compare runs: the stored run list was not readable and is cleared.', true);
      return [];
    }
    return runs;
  }

  function setRuns(runs) {
    if (!C.instance) throw new Error('compare.js: the run set changed before the server instance was known');
    C.runs = runs;
    localStorage.setItem(STORE_KEY, JSON.stringify({ instance: C.instance, runs }));
    schedule(0);
  }

  const say = (text, bad) => { C.msg.textContent = text || ''; C.msg.classList.toggle('bad', !!bad); };
  const fail = (what, e) => OS.showError(`Compare runs: ${what}: ${e && e.message ? e.message : String(e)}`, e && e.traceback);

  async function addFolder() {
    const path = await OS.fileDialog({ mode: 'folder', kind: 'run', title: 'Add run folder (or a folder of run folders)' });
    if (path === null) return;
    let reply;
    const known = C.runs.filter((r) => r.kind === 'folder').map((r) => r.path);
    try { reply = await OS.post('/api/compare/runs', { path, known }); }
    catch (e) { say(e.message, true); return; }
    if (reply.problem) { say(reply.problem, true); return; }
    say(reply.message);
    if (reply.added.length) setRuns([...C.runs, ...reply.added.map((path) => ({ kind: 'folder', path }))]);
  }

  function addSession() {
    if (C.runs.some((r) => r.kind === 'session')) { say('This run is already in the list.'); return; }
    setRuns([...C.runs, { kind: 'session' }]);
  }

  function moveRun(index, step) {
    const runs = [...C.runs], other = index + step;
    if (other < 0 || other >= runs.length) return;
    [runs[index], runs[other]] = [runs[other], runs[index]];
    setRuns(runs);
  }

  // ---- mount ----
  function mount(host) {
    if (!OS.ResultsPlotView) throw new Error('compare.js: OS.ResultsPlotView is missing (results.js must load first)');
    C.host = host;
    if (!document.getElementById('compare-css')) document.head.append(h('style', { id: 'compare-css' }, STYLE));
    C.instance = OS.state ? OS.state.instance : null;
    C.runs = loadRuns();
    OS.on('state', (state) => {   // the first state names the instance (another instance reloads the page)
      if (C.instance || !state.instance) return;
      C.instance = state.instance;
      C.runs = loadRuns();
      schedule(0);
    });
    C.sessionButton = h('button', { text: 'Add this run', onclick: addSession });
    C.focusButton = h('button', { text: 'Focus', title: 'Give the whole window to Compare runs (Esc returns).',
                                  onclick: () => setFocus(!C.focus) });
    const bar = h('div', { class: 'cmp-bar' },
      SOLO ? h('span', { class: 'title', text: 'Compare runs' }) : null,
      h('button', { text: 'Add run folder…', title: 'Add a saved run folder, or every run folder inside the folder you pick.',
                    onclick: () => addFolder().catch((e) => fail('folder not added', e)) }),
      C.sessionButton,
      h('button', { text: 'Clear', title: 'Remove every run from the list.', onclick: () => { say(''); setRuns([]); } }),
      h('button', { text: 'Refresh', title: 'Read the runs again (a run folder written again is read anew).', onclick: () => schedule(0) }),
      h('span', { class: 'sep' }),
      SOLO ? null : C.focusButton,
      SOLO ? null : h('button', { text: 'Open in its own tab', title: 'Open Compare runs alone in a new browser tab (the same run list).',
                                  onclick: () => window.open(`${location.pathname}?view=compare`, '_blank') }));
    C.msg = h('div', { class: 'cmp-msg' });
    C.list = h('div', { class: 'cmp-runs' });
    C.empty = h('div', { class: 'cmp-empty' });
    C.body = h('div', { class: 'cmp-body' }, buildSections());
    C.root = h('div', { class: 'cmp-panel' }, bar, C.msg, h('div', { class: 'cmp-scroll' }, C.list, C.empty, C.body));
    host.append(C.root);
    new ResizeObserver(() => { if (visible() && C.dirty) refresh(); else if (C.field) drawFields(); }).observe(C.root);
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && C.focus && !SOLO && !event.defaultPrevented) setFocus(false);
    });
    window.addEventListener('storage', (event) => {   // the other tab changed the run list
      if (event.key === STORE_KEY) { C.runs = loadRuns(); schedule(0); }
    });
    if (SOLO) {
      setFocus(true);
      document.title = 'Compare runs';
      window.addEventListener('beforeunload', (event) => event.stopImmediatePropagation(), { capture: true });
    }
    readTexts().then(() => schedule(0));
  }

  function setFocus(on) {
    C.focus = on;
    if (on) {
      C.overlay = C.overlay || h('div', { class: 'cmp-overlay' });
      C.overlay.append(C.root);
      document.body.append(C.overlay);
    } else if (C.overlay) {
      C.host.append(C.root);
      C.overlay.remove();
    }
    C.focusButton.textContent = on ? 'Back to the window' : 'Focus';
    if (C.dirty) refresh();
  }

  const visible = () => !!C.root && C.root.offsetParent !== null;

  function section(key, ...content) {   // title and tip: the server's texts (readTexts)
    const tip = h('p', { class: 'tip' }), title = h('h3');
    const node = h('section', { class: 'cmp-sec' }, title, tip, ...content);
    C.sections[key] = { node, tip, title };
    return node;
  }

  function buildSections() {
    C.diffHost = h('div');
    C.solverHost = h('div');
    C.solverHead = h('h4');
    C.costHost = h('div');
    C.derivedHost = h('div');
    C.curveSel = h('select', { title: 'The result drawn for every run', onchange: () => C.plot.requestRedraw() });
    C.curveNone = h('div', { class: 'none' });
    C.curveBox = h('div', { class: 'cmp-curves' });
    C.fieldSel = h('select', { title: 'The field shown for every run', onchange: () => { C.symBox.dataset.set = ''; loadField(); } });
    C.symBox = h('input', { type: 'checkbox', onchange: () => { C.symBox.dataset.set = '1'; drawFields(); } });
    C.fieldNone = h('div', { class: 'none' });
    C.fieldNote = h('div', { class: 'cmp-fieldnote' });
    C.fieldGrid = h('div', { class: 'cmp-fields' });
    C.fieldControls = h('div', { class: 'cmp-row' }, h('span', { text: 'Field' }), C.fieldSel,
      h('label', { title: 'Colour limits symmetric about zero' }, C.symBox, ' Symmetric colours'));
    return [
      section('differs', C.diffHost, C.solverHead, C.solverHost),
      section('cost', C.costHost),
      section('derived', C.derivedHost),
      section('curves', C.curveNone, C.curveBox),
      section('fields', C.fieldNone, C.fieldControls, C.fieldGrid, C.fieldNote),
    ];
  }

  function makePlot() {
    C.plot = new OS.ResultsPlotView(C.curveBox, {
      api: '/api/compare', say, leading: [C.curveSel],
      plotTip: 'Plot of the chosen result', seriesTip: 'Plot every run, or one run alone',
      request: () => (C.runs.length && C.curveSel.value ? { runs: C.runs, plot: C.curveSel.value } : null),
    });
  }

  // ---- reading ----
  async function readTexts() {
    let reply;
    try { reply = await OS.api('/api/compare'); }
    catch (e) { fail('texts not read', e); return; }
    C.texts = reply.texts;
    C.session = reply.session;
    C.empty.textContent = C.texts.empty;
    for (const [key, { tip, title }] of Object.entries(C.sections)) {
      tip.textContent = C.texts.tips[key] || '';
      title.textContent = C.texts.titles[key];
    }
    C.solverHead.textContent = C.texts.titles.solvers;
    C.solverHead.title = C.texts.tips.solvers;
    showSessionButton();
  }

  function showSessionButton() {
    const held = C.runs.some((r) => r.kind === 'session');
    C.sessionButton.disabled = held || !C.session.available;
    C.sessionButton.title = held ? 'This run is in the list.' : C.session.available
      ? 'Add the run shown in the Results panel (the last run of this window).' : C.session.message;
  }

  function schedule(delay = REFRESH_DELAY_MS) {
    C.dirty = true;
    clearTimeout(C.timer);
    C.timer = setTimeout(() => { if (visible()) refresh(); }, delay);
  }

  async function refresh() {
    if (!C.texts) return;   // readTexts schedules once read
    C.dirty = false;
    const token = ++C.token;
    showSessionButton();
    const empty = C.runs.length === 0;
    C.empty.hidden = !empty;
    C.body.hidden = empty;
    if (empty) { C.overview = null; C.list.replaceChildren(); return; }
    renderList(null);
    let overview;
    try { overview = await OS.post('/api/compare/overview', { runs: C.runs }); }
    catch (e) { if (token === C.token) say(e.message, true); return; }
    if (token !== C.token) return;
    C.overview = overview;
    renderList(overview);
    renderDiffers(overview);
    renderCost(overview);
    renderDerived(overview);
    renderCurves(overview);
    renderFieldChoices(overview);
  }

  // ---- run list ----
  function renderList(overview) {
    const rows = C.runs.map((run, index) => {
      const shown = overview ? overview.runs[index] : null;
      const label = shown ? shown.label : run.kind === 'session' ? C.texts.session_label : run.path.split(/[\\/]/).filter(Boolean).pop();
      const info = shown ? shown.info : 'reading…';
      return h('div', { class: 'cmp-run', title: run.kind === 'folder' ? run.path : 'The last run of this window' },
        h('span', { class: 'sw', style: `background: ${shown ? shown.color : 'var(--rule)'}` }),
        h('span', { class: 'name', text: label }),
        index === 0 ? h('span', { class: 'ref', text: C.texts.reference, title: 'The other runs are compared with this one.' }) : null,
        h('span', { class: `info${shown && shown.problem ? ' bad' : ''}`, text: info }),
        h('button', { text: '↑', title: index === 1 ? 'Move up: make this the reference run' : 'Move up',
                      disabled: index === 0 ? '' : null, onclick: () => moveRun(index, -1) }),
        h('button', { text: '↓', title: 'Move down', disabled: index === C.runs.length - 1 ? '' : null,
                      onclick: () => moveRun(index, 1) }),
        h('button', { text: 'Remove', title: 'Remove this run from the list', onclick: () => setRuns(C.runs.filter((_, k) => k !== index)) }));
    });
    if (C.runs.length === 1) rows.push(h('div', { class: 'none', text: C.texts.none.one_run }));
    C.list.replaceChildren(...rows);
  }

  // a cell that differs from the reference run's (not marked when either run could not be read)
  const changed = (overview, texts, k) => k > 0 && texts[k] !== texts[0] && overview.runs[k].kind !== 'problem'
                                          && overview.runs[0].kind !== 'problem';

  function headRow(overview, first) {
    return h('thead', null, h('tr', null, h('th', { text: first }),
      ...overview.runs.map((run) => h('th', null, h('span', { class: 'sw', style: `background: ${run.color}` }), run.label))));
  }

  // ---- what differs ----
  function renderDiffers(overview) {
    const runs = overview.runs.length;
    if (!overview.differences.length) C.diffHost.replaceChildren(h('div', { class: 'none', text: C.texts.differences_empty }));
    else {
      const body = h('tbody');
      for (const group of overview.differences) {
        body.append(h('tr', null, h('th', { class: 'cmp-group', colspan: String(runs + 1), text: group.section })));
        for (const row of group.rows) {
          body.append(h('tr', null, h('td', { class: 'what' }, h('b', { text: row.item }), ` › ${row.setting}`),
            ...row.texts.map((text, k) => h('td', { text, class: row.missing[k] ? 'miss' : changed(overview, row.texts, k) ? 'chg' : null }))));
        }
      }
      C.diffHost.replaceChildren(h('table', { class: 'cmp-table' }, headRow(overview, 'Setting'), body));
    }
    if (!overview.solvers.length) { C.solverHost.replaceChildren(h('div', { class: 'none', text: C.texts.none.solvers })); return; }
    const body = h('tbody', null, overview.solvers.map((row) => h('tr', { class: row.differs ? 'differs' : null },
      h('td', { class: 'what' }, h('b', { text: row.item }), ` › ${row.setting}`),
      ...row.texts.map((text, k) => h('td', { text, class: changed(overview, row.texts, k) ? 'chg' : null })))));
    C.solverHost.replaceChildren(h('table', { class: 'cmp-table' }, headRow(overview, 'Solver'), body));
  }

  // ---- what it cost ----
  function renderCost(overview) {
    const rows = overview.cost;
    if (!rows.length) { C.costHost.replaceChildren(h('div', { class: 'none', text: C.texts.none.cost })); return; }
    const body = h('tbody');
    let group = null;
    for (const row of rows) {
      if (row.group !== group) {
        group = row.group;
        body.append(h('tr', null, h('th', { class: 'cmp-group', colspan: String(overview.runs.length + 1), text: group })));
      }
      body.append(h('tr', { title: row.tip || null }, h('td', { class: 'what', text: row.label }),
        ...row.texts.map((text, k) => {
          if (row.kind === 'text') return h('td', { text, class: changed(overview, row.texts, k) ? 'chg' : null });
          const fraction = row.fractions[k];
          return h('td', { class: 'num' }, text,
            row.ratios[k] ? h('span', { class: `ratio${k === 0 ? ' ref' : ''}`, text: row.ratios[k] }) : null,
            fraction === null ? null : h('div', { class: 'track' },
              h('span', { style: `width: ${(100 * fraction).toFixed(1)}%; background: ${overview.runs[k].color}` })));
        })));
    }
    C.costHost.replaceChildren(h('table', { class: 'cmp-table' }, headRow(overview, ''), body));
  }

  // ---- what it gave: derived values ----
  function renderDerived(overview) {
    if (!overview.derived.length) { C.derivedHost.replaceChildren(h('div', { class: 'none', text: C.texts.none.derived })); return; }
    const body = h('tbody', null, overview.derived.map((row) => h('tr', null, h('td', { class: 'what' }, h('b', { text: row.name })),
      ...row.cells.map((cell) => h('td', { class: 'num' }, cell.value,
        cell.sub ? h('div', { class: 'sub', text: cell.sub }) : null,
        cell.error ? h('div', { class: 'err', text: cell.error }) : null)))));
    C.derivedHost.replaceChildren(h('table', { class: 'cmp-table' }, headRow(overview, 'Value'), body));
  }

  // ---- what it gave: curves ----
  function renderCurves(overview) {
    const choices = overview.curves, keep = C.curveSel.value;
    C.curveSel.replaceChildren(...choices.map((c) => h('option', { value: c.id, text: c.label })));
    if (choices.some((c) => c.id === keep)) C.curveSel.value = keep;
    C.curveNone.textContent = choices.length ? '' : C.texts.none.curves;
    C.curveNone.hidden = !!choices.length;
    C.curveBox.hidden = !choices.length;
    if (!choices.length) return;
    if (!C.plot) makePlot();
    C.plot.requestRedraw();
  }

  // ---- what it gave: fields ----
  function renderFieldChoices(overview) {
    const choices = overview.fields, keep = C.fieldSel.value;
    C.fieldSel.replaceChildren(...choices.map((f) => h('option', { value: f.key, text: f.text })));
    if (choices.some((f) => f.key === keep)) C.fieldSel.value = keep;
    C.fieldNone.textContent = choices.length ? '' : C.texts.none.fields;
    C.fieldNone.hidden = !!choices.length;
    C.fieldControls.hidden = C.fieldGrid.hidden = C.fieldNote.hidden = !choices.length;
    if (!choices.length) { C.field = null; return; }
    C.retried = false;
    loadField();
  }

  async function fetchValues(image) {
    const Kind = DTYPES[image.dtype];
    if (!Kind) throw new Error(`array ${image.array_id}: unsupported dtype ${image.dtype}`);
    const res = await fetch(`/array/${image.array_id}`, { cache: 'no-store' });
    if (res.status === 404) return null;   // evicted: the field is asked again once
    if (!res.ok) throw new Error(`array ${image.array_id}: HTTP ${res.status} ${res.statusText}`);
    const values = new Kind(await res.arrayBuffer());
    if (values.length !== image.shape[0] * image.shape[1]) throw new Error(`array ${image.array_id}: ${values.length} values, shape ${image.shape}`);
    return values;
  }

  async function loadField() {
    const key = C.fieldSel.value, token = ++C.fieldToken;
    if (!key) return;
    let reply;
    try { reply = await OS.post('/api/compare/field', { runs: C.runs, field: key }); }
    catch (e) { if (token === C.fieldToken) say(e.message, true); return; }
    if (token !== C.fieldToken) return;
    if (!reply.available) { C.field = null; C.fieldGrid.replaceChildren(h('div', { class: 'none', text: reply.message })); return; }
    const images = [...reply.images, ...reply.differences].filter((image) => image && image.available);
    let values, tables;
    try {
      values = await Promise.all(images.map(fetchValues));
      tables = await Promise.all([...new Set(images.map((image) => image.cmap))].map(async (name) => [name, await OS.colormap(name)]));
    } catch (e) { if (token === C.fieldToken) fail('field not read', e); return; }
    if (token !== C.fieldToken) return;
    if (values.some((v) => v === null)) {
      if (C.retried) { say('The field arrays were dropped before they were read; press Refresh.', true); return; }
      C.retried = true;
      loadField();
      return;
    }
    C.retried = false;
    images.forEach((image, k) => { image.values = values[k]; });
    C.field = { reply, tables: new Map(tables), tiles: new Map() };
    if (!C.symBox.dataset.set) C.symBox.checked = reply.levels.default_symmetric;
    buildFieldGrid();
  }

  function buildFieldGrid() {
    const { reply } = C.field, runs = C.overview.runs, n = reply.images.length;
    C.fieldGrid.style.gridTemplateColumns = `repeat(${n}, minmax(160px, 1fr)) ${BAR_PX}px`;
    const cell = (image, k, difference) => {
      if (k === 0 && difference) return h('div', { class: 'cell' }, h('div', { class: 'head', text: runs[0].label }),
                                           h('div', { class: 'msg', text: C.texts.reference }));
      const head = h('div', { class: 'head' }, h('span', { class: 'sw', style: `background: ${runs[k].color}` }),
                     difference ? image.heading : runs[k].label);
      if (!image.available) return h('div', { class: 'cell' }, head, h('div', { class: 'msg', text: image.message }));
      const canvas = h('canvas', { class: 'map', title: image.title });
      const [u0, u1, v0, v1] = image.extent;
      canvas.style.aspectRatio = `${Math.max(u1 - u0, 1e-30)} / ${Math.max(v1 - v0, 1e-30)}`;
      image.canvas = canvas;
      return h('div', { class: 'cell' }, head, canvas,
        difference ? h('div', { class: 'text main', text: image.text }) : null,
        difference ? h('div', { class: 'text', text: image.note }) : null);
    };
    C.fieldBar = h('canvas', { class: 'cbar' });
    C.diffBar = h('canvas', { class: 'cbar' });
    const nodes = [h('div', { class: 'rowlabel', text: reply.caption }),
                   ...reply.images.map((image, k) => cell(image, k, false)), C.fieldBar];
    if (n > 1) {
      nodes.push(h('div', { class: 'rowlabel', text: reply.difference_caption }),
                 ...reply.differences.map((image, k) => cell(image, k, true)), C.diffBar);
    }
    C.fieldGrid.replaceChildren(...nodes);
    C.fieldNote.textContent = reply.note;
    drawFields();
  }

  function drawFields() {
    if (!C.field || !visible()) return;
    const { reply } = C.field;
    const kind = C.symBox.checked ? 'symmetric' : 'plain';
    const images = reply.images.filter((image) => image.available);
    const differences = reply.differences.filter((image) => image && image.available);
    for (const image of images) drawImage(image, reply.levels[kind]);
    for (const image of differences) drawImage(image, reply.diff_levels.symmetric);
    const tall = (list) => Math.max(80, ...list.map((image) => image.canvas.clientHeight));
    if (images.length) drawBar(C.fieldBar, C.field.tables.get(images[0].cmap), reply.levels[kind], reply.levels.ticks[kind], tall(images));
    if (differences.length) drawBar(C.diffBar, C.field.tables.get(differences[0].cmap), reply.diff_levels.symmetric,
                                    reply.diff_levels.ticks.symmetric, tall(differences));
  }

  function tile(image, low, high) {   // one pixel per display cell (v up), kept per limits
    const key = `${image.array_id}|${low}|${high}`;
    if (C.field.tiles.has(key)) return C.field.tiles.get(key);
    const table = C.field.tables.get(image.cmap);
    const [nu, nv] = image.shape, values = image.values, span = high - low || 1;
    const data = new ImageData(nu, nv), pixels = data.data;
    for (let iu = 0; iu < nu; iu++) {
      for (let iv = 0; iv < nv; iv++) {
        const value = values[iu * nv + iv], p = ((nv - 1 - iv) * nu + iu) * 4;
        if (!Number.isFinite(value)) continue;
        const k = Math.max(0, Math.min(255, Math.round(((value - low) / span) * 255))) * 3;
        pixels[p] = table[k]; pixels[p + 1] = table[k + 1]; pixels[p + 2] = table[k + 2]; pixels[p + 3] = 255;
      }
    }
    const canvas = document.createElement('canvas');
    canvas.width = nu; canvas.height = nv;
    canvas.getContext('2d').putImageData(data, 0, 0);
    C.field.tiles.set(key, canvas);
    return canvas;
  }

  function drawImage(image, [low, high]) {
    const canvas = image.canvas, dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.round(canvas.clientWidth * dpr));
    canvas.height = Math.max(1, Math.round(canvas.clientHeight * dpr));
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const [u0, u1, v0, v1] = image.extent;
    const scale = Math.min(canvas.width / (u1 - u0), canvas.height / (v1 - v0));
    const w = (u1 - u0) * scale, hgt = (v1 - v0) * scale;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tile(image, low, high), (canvas.width - w) / 2, (canvas.height - hgt) / 2, w, hgt);
  }

  function drawBar(canvas, table, [low, high], ticks, height) {
    const dpr = window.devicePixelRatio || 1;
    canvas.style.height = `${height}px`;
    canvas.width = Math.round(BAR_PX * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const top = 6 * dpr, bottom = canvas.height - 6 * dpr, gw = 12 * dpr;
    for (let y = top; y < bottom; y++) {
      const k = Math.round(((bottom - y) / (bottom - top)) * 255) * 3;
      ctx.fillStyle = `rgb(${table[k]},${table[k + 1]},${table[k + 2]})`;
      ctx.fillRect(2 * dpr, y, gw, 1);
    }
    const ink = getComputedStyle(C.root).color || '#000';
    ctx.fillStyle = ink;
    ctx.font = `${10 * dpr}px sans-serif`;
    ctx.textBaseline = 'middle';
    for (const [value, text] of ticks) {   // server tick texts (canvas_field.colorbar_ticks)
      const y = bottom - ((value - low) / ((high - low) || 1)) * (bottom - top);
      ctx.fillRect(2 * dpr + gw, Math.round(y), 3 * dpr, Math.max(1, dpr));
      ctx.fillText(text, gw + 7 * dpr, y);
    }
  }

  function onRunEnd() {   // 'This run' changes: its button, and the sections when it is in the set
    readTexts().then(() => { if (C.runs.some((r) => r.kind === 'session')) schedule(); else showSessionButton(); });
  }

  function start() {
    if (!window.OS) throw new Error('compare.js: window.OS is missing (app.js must load first)');
    OS.registerPanel('compare', { title: 'Compare runs', area: 'right', order: 9, mount,
                                  shown: () => { if (C.dirty) refresh(); else drawFields(); } });
    for (const type of RUN_EVENTS) OS.on(type, onRunEnd);
    OS.on('theme', () => drawFields());
  }

  start();
})();
