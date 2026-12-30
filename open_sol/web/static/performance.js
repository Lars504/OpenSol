/* Performance panel: the run history of this computer as first, previous and current run of one model, of one module and
   of all modules. Every rule, text, number, colour and drawing is the server's (open_sol/web/performance_api.py over
   app_state.run_history_view / run_history_charts): this file keeps the choices, places the server's HTML and SVG, shows
   the tips of what is under the pointer and follows clicks. Parts carry data-scope / data-name (go there), data-show (one
   verdict), data-pick (a solver of the model) and data-box (a box of the solve flow: a menu to look into it).
   It opens on the open model when that has runs and follows it until another model or module is chosen; it is read again
   after every recorded run ('run_history'), while visible. A box of a model that is not open opens the model first.
   Panel id 'performance' (right area); 'Open in its own tab' opens ?view=performance. */
(function () {
  'use strict';

  const SOLO = new URLSearchParams(location.search).get('view') === 'performance';
  const ROUTE = '/api/performance';
  const REFRESH_DELAY_MS = 300;
  const PICTURE_SCALE = 2;
  const FIRST_CHOICES = { scope: '', name: '', solver: '', problem: '', page: 0, listed: '0', show: '', text: '' };

  const P = {
    host: null, root: null, css: null, crumbs: null, filters: null, search: null, body: null, tip: null, buttons: {},
    choices: { ...FIRST_CHOICES }, follow: true, reply: null, token: 0, dirty: true, timer: 0, width: 0, table: false,
    focus: false, overlay: null, shown: null, typing: 0, scroller: null, menuShown: false,
  };

  function h(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === 'class') node.className = value;
      else if (key === 'text') node.textContent = value;
      else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? '' : value);
    }
    for (const child of children.flat()) if (child !== null && child !== undefined && child !== false) node.append(child);
    return node;
  }

  const STYLE = `
.perf-panel { display: flex; flex-direction: column; height: 100%; min-height: 0; background: var(--panel); color: var(--ink); }
.perf-overlay { position: fixed; inset: 0; z-index: 30; background: var(--bg); }
.perf-bar, .perf-filters { display: flex; gap: 6px 10px; align-items: center; padding: 4px 8px; flex-wrap: wrap; }
.perf-bar { border-bottom: 1px solid var(--rule); }
.perf-bar .sep { flex: 1; }
.perf-crumbs { display: flex; gap: 4px; align-items: center; flex-wrap: wrap; min-width: 0; }
.perf-crumbs button { border-color: transparent; background: none; color: var(--accent); padding: 2px 4px; }
.perf-crumbs button:disabled { color: var(--ink); font-weight: 650; opacity: 1; }
.perf-crumbs .to { color: var(--ink-3); }
.perf-filters { font-size: 12px; color: var(--ink-2); padding-top: 6px; }
.perf-filters:empty { display: none; }
.perf-filters label { display: inline-flex; gap: 5px; align-items: center; }
.perf-filters input { width: 170px; }
.perf-scrolled { flex: 1; min-height: 0; overflow: auto; padding: 8px 14px 40px; }
.perf-body { max-width: 1500px; }
.perf-body h3 { margin: 4px 0 0; font-size: 15px; }
.perf-body h4 { margin: 0 0 4px; font-size: 13px; }
.perf-body p { margin: 4px 0; line-height: 1.45; max-width: 900px; }
.perf-where, .perf-note, .perf-sum, .perf-differs { font-size: 12px; color: var(--ink-2); }
.perf-sum b { color: var(--ink); }
.perf-verdict { font-size: 13px; }
.perf-warn { border-left: 3px solid var(--warning); padding: 2px 8px; background: var(--panel-2); font-size: 12px; }
.perf-forms { font-size: 12px; color: var(--ink-2); }
.perf-actions { display: flex; gap: 6px; flex-wrap: wrap; margin: 8px 0; }
.perf-tiles { display: flex; gap: 6px; flex-wrap: wrap; margin: 4px 0 8px; }
.perf-tile { display: flex; flex-direction: column; align-items: flex-start; gap: 1px; min-width: 84px; padding: 5px 10px;
  border: 1px solid var(--rule); border-radius: 6px; background: var(--panel-2); font: inherit; color: var(--ink); text-align: left; }
.perf-tile b { font-size: 18px; font-weight: 600; line-height: 1.2; }
.perf-tile span { font-size: 11.5px; color: var(--ink-2); }
.perf-tile i { font-style: normal; color: var(--ink); }
.perf-tile .v-slower { color: var(--pf-slower); }
.perf-tile .v-faster { color: var(--pf-faster); }
button.perf-tile { cursor: pointer; }
button.perf-tile:disabled { opacity: 0.55; cursor: default; }
button.perf-tile[aria-pressed="true"] { border-color: var(--ink); box-shadow: inset 0 0 0 1px var(--ink); }
.perf-chart { margin-top: 6px; }
.perf-chart svg { display: block; max-width: 100%; }
.perf-chart svg text { pointer-events: none; }
.perf-chart .hit { fill: transparent; }
.perf-row, .perf-mark { cursor: pointer; outline: none; }
.perf-row:hover > .hit, .perf-row:focus-visible > .hit { fill: color-mix(in srgb, var(--accent) 10%, transparent); }
.perf-row:focus-visible > .hit { stroke: var(--accent); stroke-width: 1.5; }
.perf-mark:hover path { stroke: var(--ink); stroke-width: 1.5; }
.perf-scroll { overflow-x: auto; }
.perf-table { border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
.perf-table th, .perf-table td { border-bottom: 1px solid var(--rule); padding: 3px 10px 3px 0; text-align: left; vertical-align: top; }
.perf-table thead th { color: var(--ink-2); white-space: nowrap; }
.perf-table th small { display: block; font-weight: 400; color: var(--ink-3); }
.perf-table td.num, .perf-runs td { white-space: nowrap; }
.perf-table td.wide { min-width: 220px; color: var(--ink-2); }
.perf-table tr[tabindex] { cursor: pointer; }
.perf-table tr[tabindex]:hover, .perf-table tr[tabindex]:focus-visible { background: color-mix(in srgb, var(--accent) 10%, transparent); outline: none; }
.perf-table .perf-heading { padding-top: 10px; }
.perf-runs { margin: 8px 0; font-size: 13px; }
.perf-runs th, .perf-runs td { padding-right: 22px; }
.perf-runs tbody th { font-weight: 400; color: var(--ink-2); }
.perf-runs td:nth-child(4) { font-weight: 650; }
.perf-lists { display: flex; flex-wrap: wrap; gap: 14px 36px; margin: 16px 0 8px; }
.perf-lists section { min-width: 0; max-width: 100%; overflow-x: auto; }
.perf-lists button { margin-top: 4px; }
.perf-pages { display: flex; gap: 8px; align-items: center; margin: 8px 0; font-size: 12px; }
.perf-empty { max-width: 620px; margin: 24px auto; padding: 16px 20px; border: 1px dashed var(--rule); border-radius: 6px; color: var(--ink-2); }
.perf-empty h3 { color: var(--ink); }
.perf-empty dt { margin-top: 8px; color: var(--ink); }
.perf-empty dd { margin: 0; }
.perf-tip { position: fixed; z-index: 35; pointer-events: none; max-width: min(460px, calc(100vw - 24px)); white-space: pre-line;
  background: var(--panel); color: var(--ink); border: 1px solid var(--rule); border-radius: 6px; padding: 6px 10px;
  font-size: 12px; line-height: 1.45; box-shadow: var(--shadow); overflow-wrap: anywhere; }
.perf-tip::first-line { font-weight: 650; }`;

  const visible = () => !!P.root && P.root.offsetParent !== null;
  const refusal = (error) => String(error.message || error).replace(/^HTTP \d+ [^:]*: /, '');
  const query = (extra) => {   // the choices that say something
    const said = Object.entries({ ...P.choices, ...extra }).filter(([, value]) => value !== '' && value !== undefined);
    return new URLSearchParams(said.map(([key, value]) => [key, String(value)])).toString();
  };

  // ---- mount ----
  function mount(host) {
    P.host = host;
    document.head.append(h('style', { text: STYLE }));
    P.css = h('style');
    P.crumbs = h('nav', { class: 'perf-crumbs', 'aria-label': 'Where you are' });
    P.filters = h('div', { class: 'perf-filters' });
    P.body = h('div', { class: 'perf-body' });
    P.buttons.open = h('button', { text: 'Open model', title: 'Show the runs of the model that is open.', onclick: followModel });
    P.buttons.table = h('button', { text: 'Table', 'aria-pressed': 'false', title: 'The same numbers as a table.', onclick: () => {
      P.table = !P.table;
      place();
    } });
    P.buttons.save = h('button', { text: 'Save…', title: 'Save a picture (.png, .svg) or the numbers (.csv, .json).', onclick: save });
    P.buttons.focus = h('button', { text: 'Focus', title: 'Give the whole window to this page (Esc returns).', onclick: () => setFocus(!P.focus) });
    P.root = h('div', { class: 'perf-panel' }, P.css,
      h('div', { class: 'perf-bar' }, P.crumbs, h('span', { class: 'sep' }), P.buttons.open, P.buttons.table, P.buttons.save,
        h('button', { text: 'Refresh', title: 'Read the runs again.', onclick: () => refresh() }),
        SOLO ? null : P.buttons.focus,
        SOLO ? null : h('button', { text: 'Open in its own tab', title: 'Open this page alone in a new browser tab.',
                                    onclick: () => window.open(`${location.pathname}?view=performance`, '_blank') })),
      P.filters, h('div', { class: 'perf-scrolled' }, P.body));
    P.scroller = P.root.lastElementChild;
    P.tip = h('div', { class: 'perf-tip', hidden: true });
    document.body.append(P.tip);
    host.append(P.root);
    wire();
    new ResizeObserver(() => { if (visible() && (P.dirty || Math.abs(chartWidth() - P.width) > 8)) schedule(P.dirty ? 0 : 120); }).observe(P.root);
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && P.focus && !SOLO && !event.defaultPrevented) setFocus(false);
    });
    if (SOLO) {
      setFocus(true);
      document.title = 'Performance';
      window.addEventListener('beforeunload', (event) => event.stopImmediatePropagation(), { capture: true });
    }
  }

  function setFocus(on) {
    P.focus = on;
    hideTip();
    if (on) {
      P.overlay = P.overlay || h('div', { class: 'perf-overlay' });
      P.overlay.append(P.root);
      document.body.append(P.overlay);
    } else if (P.overlay) {
      P.host.append(P.root);
      P.overlay.remove();
    }
    P.buttons.focus.textContent = on ? 'Back to the window' : 'Focus';
  }

  const chartWidth = () => Math.max(0, P.scroller.clientWidth - 30);

  // ---- reading ----
  function schedule(delay = REFRESH_DELAY_MS) {
    P.dirty = true;
    clearTimeout(P.timer);
    P.timer = setTimeout(() => { if (visible()) refresh(); }, delay);
  }

  async function refresh(top) {
    clearTimeout(P.timer);
    P.dirty = false;
    const token = ++P.token;
    P.width = chartWidth();
    if (P.follow) { P.choices.scope = ''; P.choices.name = ''; }
    let reply;
    try {
      reply = await OS.api(`${ROUTE}?${query({ width: P.width })}`);
    } catch (error) {
      if (token !== P.token) return;
      P.body.replaceChildren(h('p', { class: 'perf-warn', text: refusal(error) }));
      if (!/^HTTP 400 /.test(error.message)) OS.showError(`Performance: ${error.message || error}`, error.traceback);
      return;
    }
    if (token !== P.token) return;
    if (P.follow && !reply.model) P.follow = false;   // the open model has no runs: all modules
    P.choices.scope = reply.scope;
    P.choices.name = reply.name;
    P.reply = reply;
    P.css.textContent = reply.css;
    showCrumbs();
    showFilters();
    place();
    if (top) P.scroller.scrollTop = 0;
  }

  function go(choices, options = {}) {
    P.follow = !!options.follow;
    Object.assign(P.choices, choices);
    hideTip();
    refresh(!options.stay);
  }

  function goTo({ scope, name = '', listed = '0', solver = '' }) {
    go({ scope, name, listed, solver, problem: '', page: 0, show: '', text: '' });
  }

  function followModel() {
    P.follow = true;
    go({ ...FIRST_CHOICES }, { follow: true });
  }

  // ---- the page ----
  function showCrumbs() {
    const last = P.reply.crumbs.length - 1;
    P.crumbs.replaceChildren(...P.reply.crumbs.flatMap((crumb, k) => [
      k ? h('span', { class: 'to', text: '›' }) : null,
      h('button', { text: crumb.text, disabled: k === last, 'aria-current': k === last ? 'page' : null,
                    onclick: () => goTo({ ...crumb, listed: crumb.listed ? '1' : '0' }) })]).filter(Boolean));
    P.buttons.open.hidden = !P.reply.open_model || P.reply.open_model === P.reply.name;
    P.buttons.table.disabled = !P.reply.table;
    P.buttons.save.disabled = !P.reply.chart;
  }

  function showFilters() {
    const names = P.reply.controls.map((control) => control.name).join() + P.reply.search;
    if (P.filters.dataset.names !== names) {   // kept while it is the same row: the typed words and the focus stay
      P.filters.dataset.names = names;
      P.search = P.reply.search ? h('input', { type: 'search', placeholder: 'heat -tetra', title: P.reply.filter_tip,
                                               'aria-label': 'Filter', oninput: typed }) : null;
      P.filters.replaceChildren(...[P.search, ...P.reply.controls.map((control) => h('label', null, control.label,
        h('select', { 'data-choice': control.name }, control.options.map(([value, text]) => h('option', { value, text })))))].filter(Boolean));
    }
    for (const control of P.reply.controls) P.filters.querySelector(`[data-choice="${control.name}"]`).value = control.value;
    if (P.search && document.activeElement !== P.search) P.search.value = P.choices.text;
  }

  function typed() {
    clearTimeout(P.typing);
    P.typing = setTimeout(() => go({ text: P.search.value, page: 0 }, { stay: true }), 250);
  }

  function place() {   // server HTML: every text of a model escaped there
    const { reply } = P, as_table = P.table && reply.table;
    P.buttons.table.setAttribute('aria-pressed', String(!!as_table));
    P.buttons.table.textContent = as_table ? 'Drawing' : 'Table';
    const part = (name, html) => { const node = h('div', { class: name }); node.innerHTML = html || ''; return node; };
    P.body.replaceChildren(...[part('perf-head', reply.html), reply.model ? actions() : null,
      as_table ? part('perf-chart', reply.table) : part('perf-chart', reply.chart), reply.page ? pages() : null,
      part('perf-after', reply.after), reply.chart ? h('p', { class: 'perf-note', text: reply.tip }) : null].filter(Boolean));
  }

  function pages() {
    const { page } = P.reply;
    const button = (text, to) => h('button', { text, disabled: to < 0 || to >= page.pages, onclick: () => go({ page: to }) });
    return h('div', { class: 'perf-pages' }, button('Previous rows', page.page - 1), h('span', { text: page.text }), button('Next rows', page.page + 1));
  }

  // ---- from a model to the solve flow ----
  const reachable = () => P.reply.model.open || !!P.reply.model.file;
  const NO_FILE = 'This run has no model file that could be opened.';

  function actions() {
    const { model } = P.reply, blocked = !reachable();
    const button = (text, title, run) => h('button', { text, title: blocked ? NO_FILE : title, disabled: blocked, onclick: run });
    const opens = model.open ? '' : ' Opens this model first.';
    return h('div', { class: 'perf-actions' },
      model.open ? null : button('Open this model', 'Open it in this window.', () => withModel(() => {})),
      button('Solve flow', `The steps of a run, box by box.${opens}`, () => withModel(() => inFlow((flow) => flow.show('')))),
      model.solver_box ? button('Compare methods…', `Run the solver box that takes the most time with other methods.${opens}`,
                                () => withModel(() => window.openMethodCompare(model.solver_box))) : null,
      button('Measure in detail…', `Compute the model once more with a closer look at the time.${opens}`, (event) => {
        const box = event.currentTarget.getBoundingClientRect();
        OS.menu(measureEntries(), box.left, box.bottom + 2, event.currentTarget);
      }));
  }

  const measureEntries = () => window.solveFlow.measureEntries().map((entry) => ({ ...entry, run: () => withModel(entry.run) }));

  function boxMenu(key, x, y) {
    const enabled = reachable(), reason = enabled ? undefined : NO_FILE;
    const entries = [{ label: 'Show in the solve flow', enabled, reason, run: () => withModel(() => inFlow((flow) => flow.show(key))) }];
    if (key.startsWith('solver:')) {
      entries.push({ label: 'Compare methods…', enabled, reason, run: () => withModel(() => window.openMethodCompare(key)) });
    }
    entries.push({ label: 'Measure in detail', enabled, reason, children: enabled ? measureEntries() : undefined, run: () => {} });
    OS.menu(entries, x, y);
  }

  async function withModel(run) {   // the model of the page is the open one before `run`
    const { model } = P.reply;
    if (!model.open) {
      if (!await OS.openModel(model.file)) return;
      model.open = true;
      place();
    }
    await run();
  }

  function inFlow(run) {
    if (P.focus) setFocus(false);
    run(window.solveFlow);
  }

  // ---- clicks, keys, tips ----
  function wire() {
    P.body.addEventListener('click', (event) => follow(event, event.clientX, event.clientY));
    P.body.addEventListener('keydown', (event) => {
      if ((event.key !== 'Enter' && event.key !== ' ') || !event.target.matches('[tabindex]')) return;
      const box = event.target.getBoundingClientRect();
      if (follow(event, box.left + 40, box.bottom)) event.preventDefault();
    });
    P.root.addEventListener('change', (event) => {
      const name = event.target.dataset && event.target.dataset.choice;
      if (name) go({ [name]: event.target.value, page: 0, ...(name === 'problem' ? { solver: '' } : {}) }, { stay: true, follow: P.follow });
    });
    P.body.addEventListener('pointermove', (event) => {
      const part = event.target.closest('[data-tip]');
      if (part) showTip(part.dataset.tip, event.clientX, event.clientY); else hideTip();
    });
    P.body.addEventListener('pointerleave', hideTip);
    P.body.addEventListener('focusin', (event) => {
      if (!event.target.matches('[data-tip]:focus-visible')) return;
      const box = event.target.getBoundingClientRect();
      showTip(event.target.dataset.tip, box.left + 60, box.bottom);
    });
    P.body.addEventListener('focusout', hideTip);
    P.scroller.addEventListener('scroll', hideTip, { passive: true });
  }

  function follow(event, x, y) {
    const part = event.target.closest('[data-show], [data-pick], [data-box], [data-scope]');
    if (!part || part.disabled) return false;
    const { show, pick, box, scope, name, solver, solvers } = part.dataset;
    hideTip();
    if (show !== undefined) go({ show: P.choices.show === show ? '' : show, page: 0, ...(solvers ? { solvers } : {}) });
    else if (pick !== undefined) go({ solver: pick }, { stay: true, follow: P.follow });
    else if (box !== undefined) boxMenu(box, x, y);
    else goTo({ scope, name, solver });
    return true;
  }

  function showTip(text, x, y) {
    if (P.tip.textContent !== text) P.tip.textContent = text;
    P.tip.hidden = false;
    const { offsetWidth: width, offsetHeight: height } = P.tip;
    P.tip.style.left = `${Math.max(8, Math.min(x + 14, window.innerWidth - width - 8))}px`;
    P.tip.style.top = `${y + 18 + height > window.innerHeight ? Math.max(8, y - height - 12) : y + 18}px`;
  }

  function hideTip() { P.tip.hidden = true; }

  // ---- save ----
  async function save() {
    const path = await OS.fileDialog({ mode: 'save', title: 'Save this view', kind: 'export', initialName: `${P.reply.picture}.png`,
                                       filter: ['.png', '.svg', '.csv', '.json'] });
    if (path === null) return;
    try {
      const said = Object.fromEntries(new URLSearchParams(query()));
      const body = { path, choices: said };
      if (/\.png$/i.test(path)) body.png = await renderPng();
      const reply = await OS.post(`${ROUTE}/save`, body);
      OS.notice(`Saved ${reply.path}`);
      if (P.overlay && P.focus) OS.alert('Saved', reply.path);
    } catch (error) {
      OS.alert('Save', `Could not write ${path}:\n${refusal(error)}`);
    }
  }

  function renderPng() {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => {
        const canvas = h('canvas');
        canvas.width = Math.round(image.naturalWidth * PICTURE_SCALE);
        canvas.height = Math.round(image.naturalHeight * PICTURE_SCALE);
        canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
        resolve(canvas.toDataURL('image/png'));
      };
      image.onerror = () => reject(new Error('the picture could not be rendered'));
      image.src = `${ROUTE}/picture.svg?${query()}`;
    });
  }

  function start() {
    if (!window.OS) throw new Error('performance.js: window.OS is missing (app.js must load first)');
    OS.registerPanel('performance', { title: 'Performance', area: 'right', order: 10, mount,
      shown: () => { if (P.dirty) refresh(); },
      update: (state) => {
        const shown = `${state.path}|${state.spec.title}`;   // an example is an untitled copy: no path
        if (shown === P.shown) return;
        P.shown = shown;
        if (P.root) schedule();
      } });
    OS.on('run_history', () => schedule());
  }

  start();
})();
