/* open_sol web GUI core: a thin view over the Python server (open_sol/web). Every decision (validation, expressions,
   estimates, undo, every text of the run status, the menus' rules) is the server's: the page sends commands (POST
   /api/command) and redraws from GET /api/state whenever an /events message says the document changed.
   Self-contained: no external scripts, fonts or CDNs.

   PLUGIN CONTRACT (window.OS). index.html loads app.js first, then plot.js, forms.js, canvas.js, draw_tools.js,
   edit_tools.js, video.js (served: viz/page_common.js's recorder), animation.js, mesh.js, results.js, iterations.js,
   flow.js, compare.js, performance.js, circuit.js (each guarded: a missing file shows in the error banner), then calls OS.start() on
   DOMContentLoaded.
   Plugins use only these members:
     OS.api(path)            -> Promise<json>         GET; rejects on HTTP errors (message + server traceback)
     OS.apiBinary(path)      -> Promise<ArrayBuffer>  GET of binary data (e.g. '/array/<id>')
     OS.post(path, obj)      -> Promise<json>         POST of a JSON body; rejects on HTTP errors
     OS.command(op, args)    -> Promise<result>       POST /api/command; resolves reply.result, rejects with the
                                                      refusal message after showing it (status bar + log)
     OS.on(type, fn)         every SSE event type (fn(data); events with current === false, of a job of a replaced
                             document, are dropped before the bus), plus the local events (OS.emit only, never SSE):
                             'state' (fn(state) after each /api/state refetch), 'select' (fn(path) when the selected
                             node changes), 'theme' (fn(theme)), 'field_cut_requested', 'canvas_show' ({mode:
                             'geometry' | 'mesh' | 'field'}: Study > Show geometry / mesh / results asks the model
                             canvas for that view)
     OS.state                latest /api/state;  OS.selected: the selected node path
     OS.registerPanel(id, {title, area: 'middle' | 'right' | 'bottom', mount(el), update(state), shown(el), order})
                             panels of one area show as tabs (lower order first); mount(el) runs once (at OS.start, or
                             at once when registered later), update(state) after every state refetch, shown(el) each
                             time the panel comes to the front of its area. The area is the
                             panel's default: the layout puts some elsewhere (PANEL_AREAS: Results beside the canvas,
                             as the Qt Results dock) and the user moves a tab with its right-click menu (kept while
                             this server process runs).
                             Built-in panels: 'settings' (middle), 'log' / 'issues' / 'progress' (bottom).
     OS.formRenderer         set by forms.js: fn(el, node_path, state) -> true when it drew the form of that node
     OS.showError(message, traceback)   red banner, stays until dismissed (never swallow errors)
     OS.notice(text, bad)    status-bar notice (also logged; bad: shown in red, logged as a warning)
     OS.modal(nodes, onCancel)  a dialog of these nodes over the page (header / .form / footer, as app.js' own)
                             -> {close(), open}; Esc / backdrop close it as cancelled (onCancel runs)
     OS.showPanel(id)        brings panel `id` to the front of its area (e.g. 'results'; a hidden area is shown)
     OS.flushEdits()         -> Promise: set by forms.js; commits the focused settings editor and waits for every
                             form commit in flight (menus / toolbar / shortcuts await it before an operation that
                             reads or replaces the model)
     OS.theme()              -> 'dark' | 'light' (resolved; redraw canvases on the 'theme' event of OS.on)
     OS.refresh()            coalesced GET /api/state refetch + redraw (then the 'state' event)
     OS.nodeMenu(x, y, path) the context menu of node `path` at client (x, y) (the tree's right-click menu: entries
                             and rules from GET /api/tree/actions)
     OS.menu(entries, x, y, owner)  the app's popup menu at client (x, y) (entries: {label, run, enabled, children,
                             separator}; keyboard navigation included); OS.menuShownBy(owner) -> true while the menu
                             opened for `owner` (e.g. a dropdown button, to close it on a second click) is open
     OS.fileDialog({mode: 'open' | 'open_many' | 'save' | 'folder', title, kind, initialName, filter, startDir})
                             -> Promise<path | null>: the server-side file browser (paths on the server machine; null
                             = cancelled); start folder and the folder this process last used per kind ('model' |
                             'run' | 'export' | 'import')
     OS.openModel(file)      -> Promise<bool>: opens a model file (an example: as an untitled copy) after asking about
                             unsaved changes; false: not opened
     OS.colormap(name)       -> Promise<Uint8Array(768)> a matplotlib colormap table
     OS.choose(title, text, buttons)  -> Promise<key>: a question (buttons [[key, label, primary]]; Esc answers the last)
     OS.beforeQuit(fn)       fn() -> Promise<bool>, asked before Quit stops the server: false keeps it (a document of
                             the plugin with unsaved changes); OS.leaving: the page is going (no unload question)
     OS.start()              called once by index.html
   Menus (gui.main_window._create_menus): File, Edit, Geometry, Study, View, Examples, Help, built when opened from
   the server's lists (templates, recent files, examples, windows, canvas tools). Shortcuts as Qt, except the keys a
   browser keeps for itself: New Alt+N (Ctrl+N), New window Alt+Shift+N (Ctrl+Shift+N), Duplicate in new window
   Alt+Shift+D, Quit Alt+Q (Ctrl+Q); Open Ctrl+O, Save Ctrl+S, Save As Ctrl+Shift+S, Undo Ctrl+Z, Redo Ctrl+Y /
   Ctrl+Shift+Z, Delete node Del (model tree or canvas focused), Build F7, Compute F8, What's this Shift+F1.
   Sections below: helpers, state, errors, HTTP, events bus, panels and layout, files / windows / run, menus,
   shortcuts, tree, settings, issues / status, messages / progress, server events, colormaps, modals (file browser,
   questions), theme, OS, start. */

'use strict';

/* ====================================================================================================== helpers */
const $ = (id) => document.getElementById(id);

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === 'class') node.className = value;
    else if (key === 'text') node.textContent = value;
    else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key === 'dataset') Object.assign(node.dataset, value);
    else node.setAttribute(key, value === true ? '' : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

// tree / issue paths are JSON lists from the server; compare them through their JSON text
const pathKey = (path) => JSON.stringify(path ?? null);
const SEVERITY_ORDER = ['error', 'warning', 'info'];
const worse = (a, b) => (!a ? b : !b ? a : SEVERITY_ORDER.indexOf(a) <= SEVERITY_ORDER.indexOf(b) ? a : b);
const isPlainObject = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);
const timeStamp = () => new Date().toTimeString().slice(0, 8);
const baseName = (p) => (p ? String(p).split(/[\\/]/).pop() : '');
const dirName = (p) => {
  const s = String(p || ''), k = Math.max(s.lastIndexOf('/'), s.lastIndexOf('\\'));
  return k > 0 ? s.slice(0, k) : k === 0 ? s.slice(0, 1) : '';
};
function joinPath(dir, name) {
  if (!dir) return name;
  const sep = dir.includes('\\') && !dir.includes('/') ? '\\' : '/';
  return dir.endsWith(sep) ? dir + name : dir + sep + name;
}

/* ======================================================================================== app state (view only) */
const S = {
  state: null,            // last GET /api/state
  selectedKey: undefined, // pathKey of the last 'select' emitted
  treeToggled: new Set(), // pathKeys whose open state the user flipped (default: the model root open, the rest closed)
  undo: { can_undo: false, can_redo: false, undo_text: '', redo_text: '' },
  startupShown: false,    // state.startup_errors / startup_notices shown once
  dirty: { dirty: false, path: '' },
  run: null,              // last run_status payload (app_state.run_status texts, web/run_api.py)
  layout: {},             // app_settings 'layout' (this server process): pane sizes, hidden panes, moved panels
  frontTabs: {},          // app_settings 'front_tabs' (this server process): {area: panel id last brought to the front}
  theme: 'system',        // app_settings 'theme' (saved: kept between starts, shared by every window): one of THEMES
  quitting: false,        // Quit asked: no reconnects, no unload question
  instance: null,         // /api/state instance of the server process this page shows (another one: reload)
  reloading: false,       // reloading for another server process: no unload question
  treeActive: false,      // the last click / focus was in the model tree (its focus survives redraws)
  started: false,
};
const AREAS = ['middle', 'right', 'bottom'];
const panels = new Map();          // id -> {id, title, area, order, mount, update, el, badge, tab, mounted}

/* ============================================================================ loud errors: banner, never swallowed */
function showError(title, message, traceback) {
  const banner = $('banner');
  console.error(title, message || '', traceback || '');
  if (S.quitting) {   // the server is going or gone: failed requests of the panels are expected, Messages only
    logLine('warning', `${title}${message ? ': ' + message : ''}`);
    return;
  }
  if (!banner) return;
  const item = el('div', { class: 'item' });
  const close = el('button', { text: 'Dismiss', onclick: () => { item.remove(); if (!banner.children.length) banner.hidden = true; } });
  item.append(el('div', {}, el('b', { text: title }), message ? ` ${message}` : ''), close,
              traceback ? el('pre', { text: traceback }) : '');
  banner.prepend(item);
  banner.hidden = false;
  logLine('error', `${title}${message ? ': ' + message : ''}`);
}
window.addEventListener('error', (e) => showError('Page error', e.message, e.error && e.error.stack));
window.addEventListener('unhandledrejection', (e) => {
  const r = e.reason;
  showError('Page error', r && r.message ? r.message : String(r), r && (r.traceback || r.stack));
});

/* ========================================================================================================== HTTP */
async function httpError(res) {
  let body = '';
  try { body = await res.text(); } catch (_) { /* unreadable body: the status alone */ }
  let message = body, traceback = '';
  try { const j = JSON.parse(body); message = j.error || j.message || body; traceback = j.traceback || ''; } catch (_) { /* plain text */ }
  const err = new Error(`HTTP ${res.status} ${res.statusText}${message ? ': ' + message : ''}`);
  err.traceback = traceback;
  return err;
}
/* a server path for a query string: encodeURIComponent, except a lone U+DC80..U+DCFF (Python's surrogateescape of a
   non-UTF-8 byte in a file name, as JSON brings it) goes as that byte (%XX); encodeURIComponent would throw */
function pathQuery(text) {
  const s = String(text ?? '');
  let out = '', run = '';
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    const previous = i > 0 ? s.charCodeAt(i - 1) : 0;
    if (c >= 0xDC80 && c <= 0xDCFF && !(previous >= 0xD800 && previous <= 0xDBFF)) {
      out += encodeURIComponent(run) + '%' + (c - 0xDC00).toString(16).toUpperCase();
      run = '';
    } else run += s[i];
  }
  return out + encodeURIComponent(run);
}
async function getJSON(path) {
  const res = await fetch(path, { cache: 'no-store' });
  if (!res.ok) throw await httpError(res);
  return res.json();
}
async function getBinary(path) {
  const res = await fetch(path, { cache: 'no-store' });
  if (!res.ok) throw await httpError(res);
  return res.arrayBuffer();
}
async function postJSON(path, obj) {
  const res = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(obj) });
  if (!res.ok) throw await httpError(res);
  return res.json();
}

/* POST to a route whose refusals are 400 {error} (server USER_ERRORS): {ok: true, value} | {ok: false, error};
   other failures throw (as postJSON) */
async function postRefusable(path, obj) {
  const res = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(obj) });
  if (res.status === 400) {
    let error = res.statusText;
    try { error = (await res.json()).error || error; } catch (_) { /* no JSON body */ }
    return { ok: false, error };
  }
  if (!res.ok) throw await httpError(res);
  return { ok: true, value: await res.json() };
}

/* POST a command. Returns the reply ({ok, result} | {ok:false, error}); transport / HTTP failures go to the banner and
   return null, so callers only handle refusals. */
async function commandReply(op, args = {}) {
  let reply;
  try { reply = await postJSON('/api/command', { op, args }); }
  catch (e) { showError(`Command ${op} failed`, e.message, e.traceback); return null; }
  if (!isPlainObject(reply) || !('ok' in reply)) { showError(`Command ${op}: malformed reply`, JSON.stringify(reply)); return null; }
  return reply;
}
function refused(op, error) { notice(`${op}: ${error}`, true); logLine('warning', `${op} refused: ${error}`); }

/* A command from the toolbar / a menu: a refusal goes to the status bar and the log; success refetches the state. */
async function run(op, args = {}) {
  const sent = stateRequests;
  const reply = await commandReply(op, args);
  if (!reply) return null;
  if (!reply.ok) refused(op, reply.error); else refreshAfter(sent);
  return reply;
}

/* ===================================================================================== event bus (OS.on) */
const listeners = new Map();      // type -> [fn]
const LOCAL_EVENTS = new Set(['state', 'select', 'theme', 'field_cut_requested', 'canvas_show', 'canvas_mode']);   // OS.emit only, no SSE
function emit(type, data) {
  for (const fn of listeners.get(type) || []) {
    try { fn(data); } catch (err) { showError(`'${type}' listener failed`, err.message, err.stack); }
  }
}
function on(type, fn) {
  if (typeof fn !== 'function') throw new TypeError(`OS.on('${type}'): not a function`);
  if (!listeners.has(type)) listeners.set(type, []);
  listeners.get(type).push(fn);
  if (!LOCAL_EVENTS.has(type) && !sseTypes.has(type)) { sseTypes.add(type); if (source) listenSSE(source, type); }
}

/* ============================================================================================ state refetch (coalesced) */
let fetching = false, fetchAgain = false;
let stateRequests = 0;   // GET /api/state requests sent so far (refreshAfter)
/* the refetch after a successful request that changed the server's state (`sent`: stateRequests when it was sent):
   skipped when a refetch was sent since, i.e. the SSE event the change caused (document, issues, built...) arrived
   first and refetched already; with the SSE connection down no event comes, so this one refetches */
function refreshAfter(sent) { if (stateRequests === sent) refresh(); }
async function refresh() {
  if (fetching) { fetchAgain = true; return; }
  fetching = true;
  try {
    do {
      fetchAgain = false;
      stateRequests += 1;
      const state = await getJSON('/api/state');
      if (S.instance && state.instance !== S.instance) { serverReplaced(); return; }
      S.instance = state.instance;
      S.state = state;
      S.undo = { can_undo: !!S.state.can_undo, can_redo: !!S.state.can_redo,
                 undo_text: S.state.undo_text || '', redo_text: S.state.redo_text || '' };
      S.dirty = { dirty: !!S.state.dirty, path: S.state.path || '' };
      if (!S.startupShown && S.started) {
        S.startupShown = true;
        for (const e of S.state.startup_errors || []) {   // gui.app: the error line, then the 'Open failed' dialog
          const text = typeof e === 'string' ? e : e.message || JSON.stringify(e);
          logLine('error', text);
          alertDialog('Open failed', text);
        }
        for (const text of S.state.startup_notices || []) notice(text);
      }
      render();
    } while (fetchAgain);
  } catch (e) {
    showError('Could not read /api/state', e.message, e.traceback);
  } finally {
    fetching = false;
  }
}

/* The page reconnected to another server process (restarted on the same port): every panel's data (views, array
   ids, caches) belongs to the old one, so the page reloads; the old Messages lines are carried over (sessionStorage). */
const RESTART_LOG_KEY = 'open_sol.previous_server_log';
function serverReplaced() {
  if (S.reloading) return;
  S.reloading = true;
  const lines = [...logEl.children].slice(-LOG_MAX).map((line) => [line.className, line.textContent]);
  try { sessionStorage.setItem(RESTART_LOG_KEY, JSON.stringify(lines)); }
  catch (e) { console.error('previous server log not kept', e); }
  location.reload();
}
function restorePreviousLog() {
  const text = sessionStorage.getItem(RESTART_LOG_KEY);
  if (text === null) return;
  sessionStorage.removeItem(RESTART_LOG_KEY);
  for (const [level, line] of JSON.parse(text)) logEl.append(el('div', { class: level, text: line }));
  logRestored = true;
  logLine('warning', 'The server was restarted: this page was reloaded (the lines above are the previous server\'s; '
                     + 'its unsaved changes and results are gone)');
}

function render() {
  if (!S.state || !S.started) return;
  const key = pathKey(S.state.selected);
  const selectionChanged = key !== S.selectedKey;
  if (selectionChanged) {
    S.selectedKey = key;
    for (const panel of panels.values()) panel.raised = false;   // a tab raised by an action lasts until a new node
    applyPanelRelevance();
  }
  renderToolbar();
  renderTree();
  renderStatus();
  for (const panel of panels.values()) {
    if (!panel.update) continue;
    try { panel.update(S.state); } catch (err) { showError(`Panel ${panel.id} update failed`, err.message, err.stack); }
  }
  if (selectionChanged) emit('select', S.state.selected);
  emit('state', S.state);
}

/* ======================================================================== panels (tabbed areas) and the layout */
/* Where a panel shows by default when that is not its registered area: Results beside the model canvas, tabbed with
   Settings, as Qt's Results dock beside the central canvas (both visible: a profile line drawn on the canvas shows in
   the Results profile plot at once). A tab's right-click menu moves it; the choice is layout 'area_<id>'. */
const PANEL_AREAS = { results: 'middle' };
const AREA_TITLES = { middle: 'Settings column', right: 'View column', bottom: 'Output (bottom)' };
// pane sizes [px] in app_settings 'layout' (CSS variable -> layout key; this process only) and the panes View can hide
const LAYOUT_SIZES = { '--tree-w': 'tree_width', '--settings-w': 'settings_width', '--bottom-h': 'bottom_height' };
const PANES = [['tree', 'Model tree'], ['middle', 'Settings column'], ['right', 'View column'], ['bottom', 'Output'],
               ['toolbar', 'Toolbar']];

const paneHidden = (pane) => S.layout[`${pane}_hidden`] === 1;
const bottomCollapsed = () => S.layout.bottom_collapsed === 1;   // the output area shows its tab strip only

function panelArea(id, registered) {
  const moved = S.layout[`area_${id}`];
  if (Number.isInteger(moved) && AREAS[moved]) return AREAS[moved];
  return PANEL_AREAS[id] || registered;
}

function registerPanel(id, spec) {
  if (panels.has(id)) throw new Error(`panel '${id}' registered twice`);
  if (!spec || !AREAS.includes(spec.area)) throw new Error(`panel '${id}': area must be one of ${AREAS.join(', ')}`);
  const panel = { id, title: spec.title || id, home: spec.area, area: panelArea(id, spec.area), order: spec.order ?? 100,
                  mount: spec.mount, update: spec.update, shown: spec.shown,
                  el: el('div', { class: 'panel', dataset: { panel: id } }),
                  tab: null, badge: el('span', { class: 'count' }), mounted: false };
  panel.tab = el('button', { role: 'tab', onclick: () => showPanel(id),
                             oncontextmenu: (e) => { e.preventDefault(); tabMenu(panel, e.clientX, e.clientY); } },
                 panel.title, panel.badge);
  panels.set(id, panel);
  if (S.started) { placePanel(panel); if (S.state && panel.update) panel.update(S.state); }
}

/* tab and body of `panel` into its area, in order; mount() once */
function placePanel(panel) {
  const area = $(`area-${panel.area}`);
  const tabs = area.querySelector('.tabs'), body = area.querySelector('.areabody');
  const siblings = [...panels.values()].filter((p) => p.area === panel.area && p.mounted && p !== panel)
    .sort((a, b) => a.order - b.order);
  const next = siblings.find((p) => p.order > panel.order);
  tabs.insertBefore(panel.tab, next ? next.tab : tabs.querySelector('.tabs-end'));
  body.append(panel.el);
  if (!panel.mounted) {
    panel.mounted = true;
    try { if (panel.mount) panel.mount(panel.el); }
    catch (err) { showError(`Panel ${panel.id} mount failed`, err.message, err.stack); }
  }
  const wanted = S.frontTabs[panel.area];
  const shown = siblings.some((p) => !p.el.hidden);
  if (wanted === panel.id || !shown) showPanel(panel.id, false); else panel.el.hidden = true;
  applyPanelRelevance();
}

/* Tabs only where the selected tree node uses them: Estimates beside the nodes that size a run, Results beside the
   result nodes. A tab raised by an action (Show results, a run) stays until another node is selected. An area left
   with one tab shows no strip (not the bottom one: its strip holds Collapse). */
const PANEL_NODES = {
  estimates: new Set(['model', 'meshes', 'mesh', 'physics', 'solvers', 'solver', 'study', 'estimation']),
  results: new Set(['computed_results', 'results', 'derived_values', 'derived', 'analytic_curves', 'curve',
                    'derived_curves', 'derived_plot', 'derived_curve']),
};
function panelRelevant(panel) {
  const nodes = PANEL_NODES[panel.id];
  if (!nodes || panel.raised) return true;
  const selected = S.state && S.state.selected;
  return Array.isArray(selected) && nodes.has(selected[0]);
}
function applyPanelRelevance() {
  for (const area of AREAS) {
    const placed = [...panels.values()].filter((p) => p.area === area && p.mounted).sort((a, b) => a.order - b.order);
    for (const panel of placed) panel.tab.hidden = !panelRelevant(panel);
    const front = placed.find((p) => !p.el.hidden);
    const first = placed.find((p) => !p.tab.hidden);
    if (front && front.tab.hidden && first) showPanel(first.id, false);
    const single = area !== 'bottom' && placed.filter((p) => !p.tab.hidden).length < 2;
    $(`area-${area}`).querySelector('.tabs').hidden = single;
  }
}

function showPanel(id, remember = true) {
  const panel = panels.get(id);
  for (const p of panels.values()) {
    if (p.area !== panel.area || !p.mounted) continue;
    p.el.hidden = p !== panel;
    p.tab.setAttribute('aria-selected', p === panel ? 'true' : 'false');
  }
  if (panel.shown) panel.shown(panel.el);   // e.g. the Messages view back at its newest line
  if (remember) {
    if (panel.tab.hidden) { panel.raised = true; applyPanelRelevance(); }   // asked for: its tab comes back
    // app_settings of this server process: a reload or the window's own tabs keep it, a new start begins at the default
    if (S.frontTabs[panel.area] !== id) {
      S.frontTabs[panel.area] = id;
      postJSON('/api/settings', { key: 'front_tabs', value: { [panel.area]: id } })
        .catch((e) => showError('Front tab not saved', e.message, e.traceback));
    }
    if (paneHidden(panel.area)) setLayout({ [`${panel.area}_hidden`]: 0 });   // as raising a hidden Qt dock
    if (panel.area === 'bottom' && bottomCollapsed()) setLayout({ bottom_collapsed: null });   // a raised tab opens
  }
}

/* move a panel to another area (its tab's right-click menu); the area left shows its next tab */
function movePanel(panel, area) {
  const old = panel.area;
  panel.area = area;
  panel.tab.remove();
  panel.el.remove();
  placePanel(panel);
  showPanel(panel.id);
  const rest = [...panels.values()].filter((p) => p.area === old && p.mounted).sort((a, b) => a.order - b.order);
  if (rest.length && rest.every((p) => p.el.hidden)) showPanel(rest[0].id, false);
  // the default place is no entry (null removes it from app_settings)
  setLayout({ [`area_${panel.id}`]: area === panelAreaDefault(panel) ? null : AREAS.indexOf(area) });
}

function tabMenu(panel, x, y) {
  const entries = AREAS.filter((area) => area !== panel.area).map((area) => item(`Move to the ${AREA_TITLES[area]}`,
    () => movePanel(panel, area), { tip: 'Show this panel in another part of the window (until the window is closed)' }));
  if (panel.area !== panelAreaDefault(panel)) {
    entries.push(SEP, item('Back to its default place', () => movePanel(panel, panelAreaDefault(panel))));
  }
  openMenu(entries, x, y);
}
const panelAreaDefault = (panel) => PANEL_AREAS[panel.id] || panel.home;

const setBadge = (id, text) => { const p = panels.get(id); if (p) p.badge.textContent = text ? ` ${text}` : ''; };

/* ---- layout: pane sizes, visibility and front tabs (app_settings 'layout' / 'front_tabs' of this server process: a
   page reload keeps them, every start begins at the defaults) and the theme (app_settings 'theme': saved, shared by
   every window, each its own origin) ---- */
async function loadLayout() {
  try {
    const settings = (await getJSON('/api/settings')).settings;
    S.layout = settings.layout || {};
    S.frontTabs = settings.front_tabs || {};
    delete S.frontTabs.right;   // a (re)opened page starts on the View column's first tab: Model (start selects Geometry)
    applyTheme(settings.theme, false);
  } catch (e) { showError('Window layout not read (defaults used)', e.message, e.traceback); }
  applyLayout();
}

function setLayout(change) {
  Object.assign(S.layout, change);
  applyLayout();
  postJSON('/api/settings', { key: 'layout', value: change })
    .catch((e) => showError('Window layout not saved', e.message, e.traceback));
}

function applyLayout() {
  const L = S.layout, root = document.documentElement.style;
  for (const [cssVar, key] of Object.entries(LAYOUT_SIZES)) {
    if (typeof L[key] === 'number') root.setProperty(cssVar, `${L[key]}px`);
  }
  const tree = !paneHidden('tree'), middle = !paneHidden('middle'), right = !paneHidden('right');
  const bottom = !paneHidden('bottom'), collapsed = bottom && bottomCollapsed();
  $('treePane').hidden = !tree;
  $('area-middle').hidden = !middle;
  $('area-right').hidden = !right;
  $('area-bottom').hidden = !bottom;
  $('splitBottom').hidden = !bottom || collapsed;
  $('area-bottom').classList.toggle('collapsed', collapsed);
  const toggle = $('btnBottomCollapse');
  toggle.textContent = collapsed ? '▴' : '▾';
  toggle.title = collapsed ? 'Expand the output' : 'Collapse the output to its tabs';
  toggle.setAttribute('aria-label', toggle.title);
  toggle.setAttribute('aria-expanded', String(!collapsed));
  $('toolbar').hidden = paneHidden('toolbar');
  $('splitTree').hidden = !tree || !(middle || right);
  $('splitSettings').hidden = !(middle && right);
  // hidden panes take no width; the last shown column takes the rest
  const columns = [tree ? (middle || right ? 'var(--tree-w)' : 'minmax(0, 1fr)') : '0px', $('splitTree').hidden ? '0px' : '5px',
                   middle ? (right ? 'var(--settings-w)' : 'minmax(0, 1fr)') : '0px',
                   $('splitSettings').hidden ? '0px' : '5px', right ? 'minmax(0, 1fr)' : '0px'];
  $('app').style.gridTemplateColumns = columns.join(' ');
  const bottomRows = !bottom ? '0px 0px' : collapsed ? '0px auto' : '5px var(--bottom-h)';
  $('app').style.gridTemplateRows = `auto auto minmax(0, 1fr) ${bottomRows} auto`;
  // the output sits under the Settings column (else under the View column, else the tree); that column's pane stops
  // above it, the others run down to the status bar
  const column = middle ? 3 : right ? 5 : 1;
  for (const [id, at] of [['treePane', 1], ['area-middle', 3], ['area-right', 5]]) {
    $(id).style.gridRow = bottom && at === column ? '3' : '3 / 6';
  }
  $('area-bottom').style.gridColumn = $('splitBottom').style.gridColumn = String(column);
}

function wireSplitters() {
  $('btnBottomCollapse').addEventListener('click', () => setLayout({ bottom_collapsed: bottomCollapsed() ? null : 1 }));
  for (const split of document.querySelectorAll('.split')) {
    const name = split.dataset.var;
    const horizontal = split.classList.contains('h');
    split.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      split.setPointerCapture(e.pointerId);
      split.classList.add('dragging');
      const pane = split.previousElementSibling;   // the pane left of a vertical splitter
      let size = null;
      const move = (ev) => {
        size = horizontal ? $('area-bottom').getBoundingClientRect().bottom - ev.clientY
                          : ev.clientX - pane.getBoundingClientRect().left;
        size = Math.round(Math.max(80, Math.min(size, horizontal ? innerHeight - 200 : innerWidth - 300)));
        document.documentElement.style.setProperty(name, `${size}px`);
      };
      const up = () => {
        split.classList.remove('dragging');
        split.removeEventListener('pointermove', move);
        if (size !== null) setLayout({ [LAYOUT_SIZES[name]]: size });
      };
      split.addEventListener('pointermove', move);
      split.addEventListener('pointerup', up, { once: true });
    });
  }
}

/* ======================================================================================================= toolbar */
function renderToolbar() {
  const r = (S.state && S.state.run) || {};
  const controllable = !!r.running && r.job === 'run';   // a build can be neither paused nor cancelled
  $('btnUndo').disabled = !S.undo.can_undo;
  $('btnRedo').disabled = !S.undo.can_redo;
  $('btnUndo').title = `${S.undo.undo_text ? `Undo ${S.undo.undo_text}` : 'Undo the last model change'} (Ctrl+Z)`;
  $('btnRedo').title = `${S.undo.redo_text ? `Redo ${S.undo.redo_text}` : 'Redo the undone change'} (Ctrl+Y)`;
  $('btnBuild').disabled = !!r.running;
  $('btnCompute').disabled = !!r.running;
  $('btnPause').disabled = !controllable;
  $('btnStop').disabled = !controllable;
  $('btnPause').setAttribute('aria-pressed', r.paused ? 'true' : 'false');
  $('btnPause').textContent = r.paused ? 'Resume' : 'Pause';
  $('btnPause').dataset.icon = r.paused ? 'resume' : 'pause';
}

/* commit what the settings form holds before an operation that reads or replaces the model */
async function flushEdits() {
  const active = document.activeElement;
  if (active && settingsHost.contains(active) && inTextField(active)) active.blur();
  if (typeof OS.flushEdits === 'function') await OS.flushEdits();
}

async function flushed(op, args) {
  await flushEdits();
  return run(op, args);
}

const inTextField = (t) => t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable);

function wireToolbar() {
  $('btnNew').onclick = () => newModel(null);
  $('btnOpen').onclick = () => openDialog();
  $('btnSave').onclick = (e) => save(e.shiftKey);
  $('btnUndo').onclick = () => flushed('undo');
  $('btnRedo').onclick = () => flushed('redo');
  $('btnBuild').onclick = () => flushed('build');
  $('btnCompute').onclick = compute;
  $('btnPause').onclick = togglePause;
  $('btnStop').onclick = () => run('stop');
}

/* MainWindow._compute: validation errors refuse it (the Validation tab in front, the status text; no log line) */
const VALIDATION_REFUSAL = /^\d+ validation errors?: /;   // server._cmd_compute's text
async function compute() {
  await flushEdits();
  const sent = stateRequests;
  const reply = await commandReply('compute');
  if (!reply) return;
  if (reply.ok) { refreshAfter(sent); return; }
  if (!VALIDATION_REFUSAL.test(reply.error)) { refused('compute', reply.error); return; }
  notice(reply.error, true);
  refresh();
  if (panels.has('issues')) showPanel('issues');
}

/* a canvas tool offered now: the shown view's (a draw tool in the geometry view, the profile in the field view) */
const toolInView = (t) => t.view === null || t.view === OS.canvasMode();

/* Geometry's draw tools (Select and every tool of view 'geometry') as a drawing-program palette on the right edge of
   the Settings column (glyph buttons, the name in the tooltip), shown while the Geometry node or a geometry object is
   selected and the canvas shows the geometry view; a click picks the tool, the user draws on the canvas (the top
   toolbar has no canvas tools) */
const drawToolsPalette = el('div', { class: 'palette', role: 'toolbar', 'aria-label': 'Draw tools',
                                     'aria-orientation': 'vertical' });
const drawToolsBar = el('div', { class: 'drawtools', hidden: true }, drawToolsPalette);
function renderDrawTools() {
  if (!canvasReady()) { drawToolsBar.hidden = true; return; }
  const offered = OS.canvasTools().filter((t) => t.name === 'select' || t.view === 'geometry');
  const key = offered.map((t) => t.name).join(',');   // rebuilt when the tools change (a 3D model adds the solids)
  if (drawToolsPalette.dataset.key !== key) {
    drawToolsPalette.dataset.key = key;
    const pick = (name) => { try { OS.canvasTool(name); } catch (e) { notice(e.message, true); } };
    // draw_tools.js groups the shape tools (one glyph per group, variants on right click) and adds the snap toggles
    drawToolsPalette.replaceChildren(...(OS.drawTools ? OS.drawTools.paletteButtons(offered, pick) : offered
      .map((t) => el('button', {   // a glyph per tool: app.css [data-icon="<tool>"]
        class: 'icon-only', text: t.label, 'aria-label': t.label, title: t.label, dataset: { tool: t.name, icon: t.name },
        onclick: () => pick(t.name) }))));
  }
  // edit_tools.js: the Edit palette under the draw tools (shown while objects are selected)
  if (OS.editTools && OS.editTools.palette.parentNode !== drawToolsBar) drawToolsBar.append(OS.editTools.palette);
  const selected = S.state && S.state.selected;
  drawToolsBar.hidden = !(Array.isArray(selected) && selected[0] === 'geometry' && OS.canvasMode() === 'geometry');
  const current = OS.canvasTool();
  for (const b of drawToolsPalette.children) {
    if (OS.drawTools) OS.drawTools.syncButton(b, current);
    else b.setAttribute('aria-pressed', b.dataset.tool === current ? 'true' : 'false');
  }
}

const togglePause = () => run(S.state && S.state.run && S.state.run.paused ? 'resume' : 'pause');

/* ================================================================================== files (gui.main_window) */
/* MainWindow._confirm_discard_changes: true when the model may be replaced (clean, saved, or discarded) */
async function confirmDiscard() {
  await flushEdits();
  const state = await getJSON('/api/state');   // the dirty flag after the flushed edits
  if (!state.dirty) return true;
  const answer = await choose('Unsaved changes', 'The model has unsaved changes. Save them first?',
                              [['save', 'Save', true], ['discard', 'Discard'], ['cancel', 'Cancel']]);
  if (answer === 'save') return save(false);
  return answer === 'discard';
}

/* Save (asNew: Save As…); true when saved (refused or cancelled: false) */
async function save(asNew) {
  await flushEdits();
  let file = null;
  if (asNew || !S.dirty.path) {
    // the dialog adds '.json' to a name typed without a suffix (its default suffix) before asking about replacing
    file = await fileDialog({ mode: 'save', title: 'Save model', kind: 'model',
                              initialName: baseName(S.dirty.path) || 'model.json', filter: ['.json'] });
    if (file === null) return false;
  }
  return fileOp('save', file ? { file } : {}, 'Save failed');
}

/* a failed new / open / save / window start (Qt _report_file_failure): an error line in Messages, then the dialog */
function reportFileFailure(title, text) {
  logLine('error', `${title}: ${String(text).replace(/\n/g, ' ')}`);
  return alertDialog(title, text);
}

/* a file operation: its status text on success; a refusal goes to reportFileFailure (the server composes Qt's texts:
   'Could not open <path>:\n<reason>') */
async function fileOp(op, args, failure) {
  const sent = stateRequests;
  const reply = await commandReply(op, args);
  if (!reply) return false;
  if (!reply.ok) {
    await reportFileFailure(failure, reply.error);
    return false;
  }
  if (reply.result) notice(reply.result);
  refreshAfter(sent);
  return true;
}

async function newModel(template) {
  if (await confirmDiscard()) fileOp('new', template ? { template } : {}, 'New model failed');
}

async function openDialog() {
  if (!await confirmDiscard()) return;
  const file = await fileDialog({ mode: 'open', title: 'Open model', kind: 'model', filter: ['.json'] });
  if (file !== null) fileOp('open', { file }, 'Open failed');
}

async function openRecent(path) {   // server open_recent: an example reopens as an untitled copy
  if (await confirmDiscard()) fileOp('open_recent', { file: path }, 'Open failed');
}

async function openExample(file) {
  if (await confirmDiscard()) fileOp('open_example', { file }, 'Open example failed');
}

async function deleteNode() {
  // app_state.canvas_edit.delete_target (scene_edit: a refusal is broadcast as a notice)
  await flushEdits();
  try { await postJSON('/api/scene/delete', {}); } catch (e) { showError('Delete failed', e.message, e.traceback); }
}

/* ---- other windows (web/windows_api.py: each its own server process, GPU session and memory budget) ---- */
async function startWindow(mode, path, title, status) {
  // the tab is opened now, while the click still counts as a user action (a later window.open is a blocked popup)
  const tab = window.open('', '_blank');
  if (tab) tab.document.write('<p style="font:14px sans-serif">Starting open_sol…</p>');
  notice(status);
  let reply;
  try { reply = await postRefusable('/api/windows/new', { mode, path }); }
  catch (e) { if (tab) tab.close(); showError(title, e.message, e.traceback); return; }
  if (!reply.ok) { if (tab) tab.close(); reportFileFailure(title, reply.error); return; }
  if (tab) tab.location.href = reply.value.url;
  else notice(`The new window is at ${reply.value.url} (the browser blocked the tab: open it by hand)`, true);
  logLine('info', `${status}: ${reply.value.url}`);
}
const newWindow = () => startWindow('new', null, 'New window failed', 'Opening a new window');
async function openInNewWindow() {
  const file = await fileDialog({ mode: 'open', title: 'Open model in new window', kind: 'model', filter: ['.json'] });
  if (file !== null) startWindow('open', file, 'Open in new window failed', `Opening ${file} in a new window`);
}
async function duplicateWindow() {
  await flushEdits();
  startWindow('duplicate', null, 'Duplicate failed', `Opening a copy of ${baseName(S.dirty.path) || 'Untitled'} in a new window`);
}

/* ---- Quit: stop the job and the worker, then the server (closeEvent; Force quit while a solve finishes) ---- */
const quitGuards = [];   // OS.beforeQuit: the plugins' own questions about unsaved work
async function quit() {
  if (!await confirmDiscard()) return;
  for (const guard of quitGuards) if (!await guard()) return;
  S.quitting = true;
  try { await postJSON('/api/shutdown', {}); }
  catch (e) { S.quitting = false; showError('Quit failed', e.message, e.traceback); return; }
  showShutdown({ state: 'closing', text: 'Closing open_sol…' });
}

let shutdownDialog = null;   // the 'Closing open_sol' dialog: each shutdown state replaces it
function showShutdown(d) {
  S.quitting = true;
  const force = el('button', { text: 'Force quit', class: 'danger', onclick: async () => {
    try { await postJSON('/api/shutdown', { force: true }); } catch (_) { /* the process may be gone already */ }
    showShutdown({ state: 'stopped', text: 'open_sol was ended: close this tab.' });
  } });
  if (shutdownDialog) shutdownDialog.close();
  shutdownDialog = openModal([el('header', {}, el('span', { text: 'Closing open_sol' })), el('div', { class: 'msg', text: d.text }),
                              d.state === 'stopped' ? null : el('footer', {}, el('span', { class: 'grow' }), force)], null);
  if (d.state === 'stopped') { setConn(false, 'stopped'); window.close(); }
}

/* ---- Save run (MainWindow._save_run; folder rules: app_state.file_rules via web/run_api.py) ---- */
async function saveRun() {
  let info;
  try { info = await getJSON('/api/run/save_info'); } catch (e) { showError('Save run failed', e.message, e.traceback); return; }
  if (!info.enabled) { notice(info.reason, true); return; }
  const folder = el('input', { type: 'text' }), name = el('input', { type: 'text' });
  folder.value = info.folder; name.value = info.name;
  const target = el('div', { class: 'hint' }), err = el('div', { class: 'err', hidden: true });
  let token = 0;
  // the target line and the red name problem follow every keystroke (gui.helpers.ask_run_directory validates live)
  const update = async () => {
    const mine = ++token;
    try {
      const [reply, checked] = await Promise.all([
        getJSON(`/api/run/folder?folder=${pathQuery(folder.value)}&name=${pathQuery(name.value)}`),
        postJSON('/api/run/check', { folder: folder.value, name: name.value })]);
      if (mine !== token) return;
      target.textContent = reply.text;
      err.textContent = checked.problem || '';
      err.hidden = !checked.problem;
    } catch (e) { if (mine === token) { target.textContent = ''; err.textContent = e.message; err.hidden = false; } }
  };
  folder.addEventListener('input', update);
  name.addEventListener('input', update);
  const browse = el('button', { text: 'Browse…', onclick: async () => {
    // the browser stacks over this dialog, which shows again when it closes
    const picked = await fileDialog({ mode: 'folder', title: 'Save the run folder in', kind: 'run', startDir: folder.value });
    if (picked !== null) { folder.value = picked; update(); }
  } });
  const submit = async () => {
    err.hidden = true;
    let checked;
    try { checked = await postJSON('/api/run/check', { folder: folder.value, name: name.value }); }
    catch (e) { err.textContent = e.message; err.hidden = false; return; }
    if (checked.problem) { err.textContent = checked.problem; err.hidden = false; return; }
    let directory = checked.target;
    if (checked.occupied) {
      const answer = await choose(checked.title, checked.question, [['overwrite', 'Overwrite', false, 'danger'],
        ['free', `Save as '${checked.free_name}'`, true], ['cancel', 'Cancel']], checked.info);
      if (answer === 'cancel') return;   // the question was stacked over this dialog: it shows again
      directory = answer === 'overwrite' ? checked.target : checked.free_target;
    }
    if (!dialog.open) return;   // closed while checking
    dialog.close();
    try { await postJSON('/api/run/save', { directory }); }   // the end comes as log + status events
    catch (e) { logLine('error', `Save run failed: ${e.message}`); notice(`Save run failed: ${e.message}`, true); }
  };
  name.addEventListener('keydown', (e) => { if (e.key === 'Enter') submit(); });
  const nodes = [el('header', {}, el('span', { text: 'Save run' }), el('span', { class: 'grow' }),
                    el('button', { text: 'Close', onclick: closeModal })),
                 el('div', { class: 'form' }, el('div', { class: 'grid' },
                   el('label', { text: 'Save in' }), el('div', { class: 'field row' }, folder, browse),
                   el('label', { text: 'Folder name' }), el('div', { class: 'field' }, name)), target, err),
                 el('footer', {}, el('span', { class: 'grow' }), el('button', { text: 'Cancel', onclick: closeModal }),
                    el('button', { class: 'primary', text: 'Save', onclick: submit }))];
  const dialog = openModal(nodes, null);
  name.focus();
  name.select();
  update();
}

/* ---- Export layout… (fabrication files of the geometry: api.export_layout via web/layout_api.py). Every field, text
   and rule (which field applies to which file ending and layer choice) is app_state.layout_export's, sent by GET
   /api/layout/info; a refusal stays in the dialog's red line, the written files and notes go to Messages. ---- */
async function exportLayout() {
  await flushEdits();
  let info;
  try { info = await getJSON('/api/layout/info'); }
  catch (e) { showError('Export layout failed', e.message, e.traceback); return; }
  if (!info.available) { notice(info.reason, true); return; }
  const file = el('input', { type: 'text', title: info.file_tip });
  file.value = info.path;
  const format = el('div', { class: 'full format' }), err = el('div', { class: 'err', hidden: true });
  const exportButton = el('button', { class: 'primary', text: 'Export' });
  const inputs = {}, rows = [];
  for (const f of info.fields) {
    let input;
    if (f.kind === 'choice') {
      input = el('select', { title: f.tip }, f.choices.map(([key, label]) => el('option', { value: key, text: label })));
      input.value = f.value;
    } else if (f.kind === 'text') {
      input = el('input', { type: 'text', title: f.tip });
      input.value = f.value;
      input.addEventListener('keydown', (e) => { if (e.key === 'Enter') submit(); });
    } else if (f.kind === 'check') {
      input = el('input', { type: 'checkbox', checked: f.value });
    } else if (f.kind === 'fixed') {
      input = el('span', { text: f.text });
    } else throw new Error(`Export layout: unknown field kind '${f.kind}' of '${f.key}'`);
    inputs[f.key] = input;
    rows.push([f, f.kind === 'check'
      ? [el('label', { class: 'full check', title: f.tip }, input, el('span', { text: f.label }))]
      : [el('label', { text: f.label, title: f.tip }), el('div', { class: 'field', title: f.tip }, input)]]);
  }
  if (!inputs.layers) throw new Error("Export layout: the server sent no 'layers' field");
  // a field shows while the file's ending is one of its formats and the layer choice one of its layers (null: any)
  const update = () => {
    const match = /\.[^.]*$/.exec(baseName(file.value.trim()));
    const suffix = match ? match[0].toLowerCase() : '';
    const known = info.suffixes.includes(suffix);
    format.textContent = known ? info.formats[suffix] : info.no_format;
    format.classList.toggle('bad', !known);
    for (const [f, nodes] of rows) {
      const shown = known && f.formats.includes(suffix) && (!f.layers || f.layers.includes(inputs.layers.value));
      for (const node of nodes) node.hidden = !shown;
    }
    exportButton.disabled = !known;
  };
  const answers = () => {
    const body = { path: file.value };
    for (const f of info.fields) {
      if (f.kind === 'check') body[f.key] = inputs[f.key].checked;
      else if (f.kind !== 'fixed') body[f.key] = inputs[f.key].value;
    }
    return body;
  };
  let busy = false;
  const submit = async () => {
    if (busy || exportButton.disabled) return;
    busy = true;
    err.hidden = true;
    exportButton.disabled = true;
    exportButton.textContent = 'Exporting…';
    let reply;
    try { reply = await postRefusable('/api/layout/export', answers()); }
    catch (e) { closeModal(); showError('Export layout failed', e.message, e.traceback); return; }
    finally { busy = false; exportButton.textContent = 'Export'; update(); }
    if (!reply.ok) { err.textContent = reply.error; err.hidden = false; return; }   // the dialog stays: fix and retry
    closeModal();
    for (const [level, text] of reply.value.lines) logLine(level, text);
    notice(reply.value.status);
  };
  exportButton.addEventListener('click', submit);
  file.addEventListener('input', update);
  file.addEventListener('keydown', (e) => { if (e.key === 'Enter') submit(); });
  inputs.layers.addEventListener('change', update);
  const browse = el('button', { text: 'Browse…', onclick: async () => {
    const picked = await fileDialog({ mode: 'save', title: info.title, kind: 'export', startDir: dirName(file.value.trim()) || null,
                                      initialName: baseName(file.value.trim()), filter: info.suffixes });
    show();
    if (picked !== null) { file.value = picked; update(); }
  } });
  const nodes = [el('header', {}, el('span', { text: info.title }), el('span', { class: 'grow' }),
                    el('button', { text: 'Close', onclick: closeModal })),
                 el('div', { class: 'form' }, el('p', { class: 'intro', text: info.intro }), el('div', { class: 'grid' },
                   el('label', { text: info.file_label, title: info.file_tip }), el('div', { class: 'field row' }, file, browse),
                   format, rows.flatMap(([, row]) => row))),
                 err,
                 el('footer', {}, el('span', { class: 'grow' }), el('button', { text: 'Cancel', onclick: closeModal }),
                    exportButton)];
  // open once only: it stays in the modal stack under the file picker (a second copy would outlive closeModal)
  let dialog = null;
  const show = () => { if (!dialog || !dialog.open) dialog = openModal(nodes, null); file.focus(); };
  show();
  update();
}

/* ---- Import layout… (model geometry from fabrication files: api.import_layout via web/layout_api.py). Every field,
   text and rule is app_state.layout_import's (GET /api/layout/import_info): a file field shows while a chosen file
   ends in one of its suffixes, a target field for its targets (solid ones only while a solid layer is imported), the
   height and wall angle columns when the target model is 3D or new. A process stack file (info.stack: model.process_stack)
   takes the place of the layer table: its own read-only table comes with Read layers; without one the table's answers
   can be saved as one (POST /api/layout/save_stack). Read layers (POST /api/layout/import_layers) lists the files'
   layers; changing the files, the unit or the GDS cell drops the list and reads it again by itself (the cell after a
   pause in typing; only the newest read is shown). Replacing the model asks about
   unsaved changes first (confirmDiscard, as File > New / Open); a refusal stays in the dialog's red line, the
   imported layers and notes go to Messages. ---- */
async function importLayout() {
  await flushEdits();
  let info;
  try { info = await getJSON('/api/layout/import_info'); }
  catch (e) { showError('Import layout failed', e.message, e.traceback); return; }
  // busy: an import runs; reading: reads in flight (an outdated one finishes unseen while the newest runs)
  // stackFile: the chosen process stack file (null: none), stackTable: its table read against the layers
  let files = [], layers = null, stackFile = null, stackTable = null, layerInputs = [], readStatus = '', readToken = 0, busy = false, reading = 0, readTimer = null;
  const CELL_READ_DELAY_MS = 600;   // the pause in typing the GDS cell before it is read
  const suffixOf = (path) => { const match = /\.[^.]*$/.exec(baseName(path)); return match ? match[0].toLowerCase() : ''; };
  const fileList = el('div', { class: 'files', title: info.files_tip });
  const status = el('div', { class: 'full hint' }), err = el('div', { class: 'err', hidden: true });
  const readButton = el('button', { text: info.read_label, title: info.read_tip });
  const importButton = el('button', { class: 'primary', text: 'Import' });
  const table = el('table', { class: 'layertable', hidden: true }), zHint = el('div', { class: 'hint', hidden: true });
  const stackName = el('span', { class: 'grow', title: info.stack.tip });
  const stackChoose = el('button', { text: info.stack.choose, title: info.stack.tip });
  const stackClear = el('button', { text: info.stack.clear, title: info.stack.none });
  const saveStackButton = el('button', { text: info.stack.save, title: info.stack.save_tip, hidden: true });
  const fileInputs = {}, fileRows = [], targetInputs = {}, fieldInputs = {}, fieldRows = [];
  const fieldRow = (f, input) => [el('label', { text: f.label, title: f.tip }), el('div', { class: 'field', title: f.tip }, input)];
  for (const f of info.file_fields) {
    let input;
    if (f.kind === 'choice') {
      input = el('select', { title: f.tip }, f.choices.map(([key, label]) => el('option', { value: key, text: label })));
      input.value = f.value;
      input.addEventListener('change', () => { stale(); autoRead(0); });   // another unit gives other shapes
    } else if (f.kind === 'text') {
      input = el('input', { type: 'text', title: f.tip });
      input.value = f.value;
      input.addEventListener('input', () => { stale(); autoRead(CELL_READ_DELAY_MS); });   // another cell holds other layers
    } else throw new Error(`Import layout: unknown field kind '${f.kind}' of '${f.key}'`);
    fileInputs[f.key] = input;
    fileRows.push([f, fieldRow(f, input)]);
  }
  const targetRows = info.targets.map(([key, label, tip, problem]) => {
    const input = el('input', { type: 'radio', name: 'importLayoutTarget', value: key, disabled: !!problem });
    input.checked = key === info.target;
    input.addEventListener('change', () => update());
    targetInputs[key] = input;
    return el('label', { class: 'full check', title: problem || tip }, input, el('span', { text: label }));
  });
  if (!Object.values(targetInputs).some((input) => input.checked)) throw new Error(`Import layout: no target '${info.target}'`);
  const target = () => Object.keys(targetInputs).find((key) => targetInputs[key].checked);
  for (const f of info.target_fields) {
    if (f.kind !== 'text') throw new Error(`Import layout: unknown field kind '${f.kind}' of '${f.key}'`);
    const input = el('input', { type: 'text', title: f.tip });
    input.value = f.value;
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') submit(); });
    fieldInputs[f.key] = input;
    fieldRows.push([f, fieldRow(f, input)]);
  }

  const update = () => {
    const suffixes = files.map(suffixOf), t = target();
    for (const [f, nodes] of fileRows) {
      const shown = suffixes.some((suffix) => f.suffixes.includes(suffix));
      for (const node of nodes) node.hidden = !shown;
    }
    const zShown = t === 'replace' || info.three_d;
    for (const cell of table.querySelectorAll('[data-col="z0"], [data-col="z1"], [data-col="angle"]')) cell.hidden = !zShown;
    zHint.textContent = stackTable ? stackTable.hint : info.z_hints[t];
    zHint.hidden = layers === null || !(zShown || stackTable);
    stackName.textContent = stackFile === null ? info.stack.none : baseName(stackFile);
    stackName.title = stackFile === null ? info.stack.tip : stackFile;
    stackChoose.disabled = busy;
    stackClear.disabled = busy || stackFile === null;
    saveStackButton.hidden = layers === null || !!stackTable || !zShown;
    saveStackButton.disabled = busy || reading > 0;
    const solid = layerInputs.some(({ row, include }) => row.solid && include.checked);
    for (const [f, nodes] of fieldRows) {
      const shown = f.targets.includes(t) && (!f.solid || solid);
      for (const node of nodes) node.hidden = !shown;
    }
    status.textContent = !files.length ? info.no_files : layers === null ? info.stale : readStatus;
    readButton.disabled = busy || !files.length;
    importButton.disabled = busy || reading > 0 || layers === null;
  };
  const drawLayers = () => {
    layerInputs = [];
    table.hidden = layers === null;
    if (layers === null) { table.replaceChildren(); return; }
    if (stackTable) {   // the stack decides: its entries, read-only
      table.replaceChildren(
        el('thead', {}, el('tr', {}, stackTable.columns.map(([label, tip]) => el('th', { text: label, title: tip })))),
        el('tbody', {}, stackTable.rows.map((row) => el('tr', {}, row.map((text) => el('td', { text }))))));
      return;
    }
    const keys = ['include', 'layer', 'kind', 'file', 'material', 'z0', 'z1', 'angle'];
    const head = el('tr', {}, keys.map((key) => el('th', { text: info.columns[key], title: info.column_tips[key], dataset: { col: key } })));
    const rows = layers.map((row) => {
      const include = el('input', { type: 'checkbox', checked: true, title: info.column_tips.include });
      const text = (key, value) => {
        const input = el('input', { type: 'text', title: info.column_tips[key] });
        input.value = value;
        input.addEventListener('keydown', (e) => { if (e.key === 'Enter') submit(); });
        return input;
      };
      const material = text('material', row.material);
      const z0 = row.solid ? null : text('z0', ''), z1 = row.solid ? null : text('z1', '');   // solids have their own z
      const angle = row.solid ? null : text('angle', '0');
      include.addEventListener('change', () => {
        for (const input of [material, z0, z1, angle]) if (input) input.disabled = !include.checked;
        update();
      });
      layerInputs.push({ row, include, material, z0, z1, angle });
      return el('tr', {}, el('td', {}, include), el('td', { text: row.name }), el('td', { text: row.kind }),
                el('td', { text: row.file_text, title: row.file }), el('td', {}, material),
                el('td', { dataset: { col: 'z0' } }, z0), el('td', { dataset: { col: 'z1' } }, z1),
                el('td', { dataset: { col: 'angle' } }, angle));
    });
    table.replaceChildren(el('thead', {}, head), el('tbody', {}, rows));
  };
  // the files or the GDS cell changed: the layers read no longer belong to the answers
  const stale = () => { readToken++; layers = null; stackTable = null; readStatus = ''; drawLayers(); update(); };
  // read the layers by itself after delayMs (a later call restarts the wait); no files: nothing to read
  const autoRead = (delayMs) => {
    clearTimeout(readTimer);
    readTimer = files.length ? setTimeout(read, delayMs) : null;
  };
  const drawFiles = () => {
    fileList.replaceChildren(...files.map((path) => el('div', { class: 'entry' },
      el('span', { class: 'grow', text: path, title: path }),
      el('button', { text: info.remove_file, onclick: () => { files = files.filter((p) => p !== path); drawFiles(); stale(); autoRead(0); } }))));
  };
  const addFiles = el('button', { text: info.add_files, title: info.files_tip, onclick: async () => {
    const picked = await fileDialog({ mode: 'open_many', title: info.title, kind: 'import', filter: info.suffixes,
                                      startDir: files.length ? dirName(files[files.length - 1]) : info.folder });
    show();
    if (picked === null) return;
    for (const path of picked) if (!files.includes(path)) files.push(path);
    drawFiles();
    stale();
    autoRead(0);
  } });

  const readAnswers = () => {
    const body = { files: [...files], stack_file: stackFile === null ? '' : stackFile };
    for (const f of info.file_fields) body[f.key] = fileInputs[f.key].value;
    return body;
  };
  const answers = () => {
    const body = readAnswers();
    body.target = target();
    body.layers = layerInputs.map(({ row, include, material, z0, z1, angle }) => ({ name: row.name, solid: row.solid,
      include: include.checked, material: material.value, z0: z0 ? z0.value : '', z1: z1 ? z1.value : '',
      angle: angle ? angle.value : '' }));
    for (const f of info.target_fields) body[f.key] = fieldInputs[f.key].value;
    return body;
  };
  const read = async () => {
    clearTimeout(readTimer);
    readTimer = null;
    if (busy || !files.length) return;
    const mine = ++readToken;
    reading++;
    err.hidden = true;
    readButton.textContent = 'Reading…';
    update();
    let reply;
    try { reply = await postRefusable('/api/layout/import_layers', readAnswers()); }
    catch (e) {
      if (mine !== readToken) return;   // an outdated read's failure: the newest read decides
      closeModal(); showError('Import layout failed', e.message, e.traceback); return;
    }
    finally { reading--; if (!reading) readButton.textContent = info.read_label; update(); }
    if (mine !== readToken) return;   // the answers changed while reading: the newer read shows its layers
    if (!reply.ok) { err.textContent = reply.error; err.hidden = false; return; }
    for (const [level, text] of reply.value.lines) logLine(level, text);
    layers = reply.value.layers;
    stackTable = reply.value.stack;
    readStatus = reply.value.status;
    drawLayers();
    update();
  };
  const submit = async () => {
    if (busy || importButton.disabled) return;
    const body = answers();
    if (body.target === 'replace') {   // File > New / Open's question about unsaved changes
      const replace = await confirmDiscard();
      show();
      if (!replace) return;
    }
    busy = true;
    err.hidden = true;
    importButton.textContent = 'Importing…';
    update();
    let reply;
    try { reply = await postRefusable('/api/layout/import', body); }
    catch (e) { closeModal(); showError('Import layout failed', e.message, e.traceback); return; }
    finally { busy = false; importButton.textContent = 'Import'; update(); }
    if (!reply.ok) { err.textContent = reply.error; err.hidden = false; return; }   // the dialog stays: fix and retry
    closeModal();
    for (const [level, text] of reply.value.lines) logLine(level, text);
    notice(reply.value.status);
    refresh();
  };
  const chooseStack = async () => {
    const picked = await fileDialog({ mode: 'open', title: info.stack.label, kind: 'import', filter: info.stack.suffixes,
                                      startDir: dirName(stackFile || files[files.length - 1] || '') || info.folder });
    show();
    if (picked === null) return;
    stackFile = picked;
    stale();
    autoRead(0);
  };
  const saveStack = async () => {
    const first = files[files.length - 1];
    const picked = await fileDialog({ mode: 'save', title: info.stack.save_title, kind: 'import', filter: info.stack.suffixes,
                                      startDir: dirName(first) || info.folder,
                                      initialName: `${baseName(first).replace(/\.[^.]*$/, '')}_stack${info.stack.suffixes[0]}` });
    show();
    if (picked === null || busy || layers === null) return;
    err.hidden = true;
    let reply;
    try { reply = await postRefusable('/api/layout/save_stack', { ...answers(), path: picked }); }
    catch (e) { closeModal(); showError(`${info.stack.save_title} failed`, e.message, e.traceback); return; }
    if (!reply.ok) { err.textContent = reply.error; err.hidden = false; return; }   // the dialog stays: fix and retry
    for (const [level, text] of reply.value.lines) logLine(level, text);
    notice(reply.value.status);
  };
  stackChoose.addEventListener('click', chooseStack);
  stackClear.addEventListener('click', () => { stackFile = null; stale(); autoRead(0); });
  saveStackButton.addEventListener('click', saveStack);
  readButton.addEventListener('click', read);
  importButton.addEventListener('click', submit);
  const nodes = [el('header', {}, el('span', { text: info.title }), el('span', { class: 'grow' }),
                    el('button', { text: 'Close', onclick: closeModal })),
                 el('div', { class: 'form import' }, el('p', { class: 'intro', text: info.intro }),
                   el('div', { class: 'grid' },
                     el('label', { text: info.files_label, title: info.files_tip }),
                     el('div', { class: 'field' }, fileList, el('div', { class: 'row' }, addFiles, readButton)),
                     fileRows.flatMap(([, row]) => row),
                     el('label', { text: info.stack.label, title: info.stack.tip }),
                     el('div', { class: 'field row', title: info.stack.tip }, stackName, stackChoose, stackClear), status),
                   table, zHint, el('div', { class: 'row' }, saveStackButton),
                   el('div', { class: 'grid' }, el('label', { class: 'full', text: info.target_label }), targetRows,
                      fieldRows.flatMap(([, row]) => row))),
                 err,
                 el('footer', {}, el('span', { class: 'grow' }), el('button', { text: 'Cancel', onclick: closeModal }),
                    importButton)];
  // the dialog stays in the modal stack under the file picker / unsaved-changes question: open it once only, or a
  // success's closeModal would uncover a second copy of it
  let dialog = null;
  const show = () => { if (!dialog || !dialog.open) dialog = openModal(nodes, null); };
  show();
  drawFiles();
  update();
  addFiles.focus();
}

/* ========================================================================================== menu bar (Qt menus) */
const SEP = { separator: true };
const item = (label, runFn, opts = {}) => ({ label, run: runFn, enabled: opts.enabled ?? !!runFn, reason: opts.tip || '',
                                             key: opts.key || '', checked: opts.checked ?? null });
let templatesCache = null;
async function templateList() {
  if (!templatesCache) {
    const reply = await commandReply('list_templates');
    if (!reply || !reply.ok) throw new Error(reply ? reply.error : 'list_templates failed');
    templatesCache = reply.result;
  }
  return templatesCache;
}

async function fileMenu() {
  const [templates, recent, windows] = await Promise.all([templateList(), getJSON('/api/recent'), getJSON('/api/windows')]);
  const tpl = (t) => item(t.label, () => newModel(t.key), { tip: t.summary });
  const builtin = templates.filter((t) => t.builtin).map(tpl), registered = templates.filter((t) => !t.builtin).map(tpl);
  const files = recent.files || [];
  const recentEntries = files.length
    ? [...files.map((path, i) => item(i < 9 ? `${i + 1} ${path}` : path, () => openRecent(path))), SEP,
       item('Clear list', () => postJSON('/api/recent', { clear: true }).catch((e) => showError('Clear list failed', e.message)))]
    : [item('(no recent files)', null)];
  const others = windows.windows.filter((w) => !w.current).map((w) => item(
    `${w.model ? baseName(w.model) : 'Untitled'}  (port ${w.port})`, () => window.open(w.url, '_blank'),
    { tip: `${w.model || 'untitled model'}: ${w.url}` }));
  const saveRunState = (S.run && S.run.save_run) || { enabled: false, reason: '' };
  const tip = windows.window_tip;
  return [
    item('New', () => newModel(null), { key: 'Alt+N', tip: 'Start a blank model' }),
    { label: 'New from template', children: [...builtin, ...(builtin.length && registered.length ? [SEP] : []), ...registered] },
    item('Open…', openDialog, { key: 'Ctrl+O', tip: 'Open a model file' }),
    { label: 'Open recent', children: recentEntries },
    SEP,
    item('New window', newWindow, { key: 'Alt+Shift+N', tip: `Open another open_sol window on the default template${tip}` }),
    item('Open in new window…', openInNewWindow, { tip: `Open a model file in another window${tip}` }),
    item('Duplicate in new window', duplicateWindow, { key: 'Alt+Shift+D',
      tip: `Open a copy of this model, unsaved edits included, as an untitled model in another window${tip}` }),
    { label: 'Windows', reason: windows.note,
      children: others.length ? others : [item('(no other windows)', null, { tip: windows.note })] },
    SEP,
    item('Save', () => save(false), { key: 'Ctrl+S', tip: 'Save the model' }),
    item('Save As…', () => save(true), { key: 'Ctrl+Shift+S', tip: 'Save the model under a new name' }),
    item('Save run…', saveRun, { enabled: saveRunState.enabled, tip: saveRunState.enabled
      ? 'Save the last computed run (summary.json, log, model, result arrays) into a folder, as the command-line run does'
      : saveRunState.reason }),
    item('Export layout…', exportLayout, { tip: 'Write the shapes of the model as fabrication files: a chip layout '
      + '(GDSII), a drawing for CAD programs (DXF), a picture (SVG), circuit-board files (Gerber) or solids (STL)' }),
    item('Import layout…', importLayout, { tip: 'Read the layers of fabrication files (GDSII, DXF, SVG, Gerber, STL) '
      + 'into the model as objects painted by one material per layer, or into a new model' }),
    SEP,
    item('Quit', quit, { key: 'Alt+Q', tip: 'Close open_sol: stops the running study and this window\'s server' }),
  ];
}

function editMenu() {
  return [
    item(S.undo.undo_text ? `Undo ${S.undo.undo_text}` : 'Undo', () => flushed('undo'),
         { enabled: S.undo.can_undo, key: 'Ctrl+Z', tip: S.undo.undo_text ? `Undo ${S.undo.undo_text}` : 'Undo the last model change' }),
    item(S.undo.redo_text ? `Redo ${S.undo.redo_text}` : 'Redo', () => flushed('redo'),
         { enabled: S.undo.can_redo, key: 'Ctrl+Y', tip: S.undo.redo_text ? `Redo ${S.undo.redo_text}` : 'Redo the undone change' }),
    SEP,
    item('Delete node', deleteNode, { key: 'Del', tip: 'Delete the selected model node' }),
  ];
}

const canvasReady = () => typeof OS.canvasTools === 'function' && OS.canvasTools().length > 0;
function toolEntry(t) {
  return item(t.label, () => { try { OS.canvasTool(t.name); OS.showPanel('model'); } catch (e) { notice(e.message, true); } },
              { checked: OS.canvasTool() === t.name, tip: `Canvas tool: ${t.label.toLowerCase()}` });
}

function geometryMenu() {
  if (!canvasReady()) return [item('(the model canvas is not loaded)', null)];
  const kinds = OS.canvasAddObjectKinds();
  const add = [];
  kinds.forEach((kind, index) => {
    if (kind.composite && index > 0 && !kinds[index - 1].composite) add.push(SEP);
    add.push(item(kind.label, () => OS.canvasAddObject(kind.kind).catch(() => {}), { tip: kind.summary }));
  });
  // the shown view's tools only: the draw tools while the geometry view is shown (select Geometry in the tree); the
  // shape tools of one palette group share a submenu (draw_tools.js groups)
  const tools = [], groups = new Map();
  for (const t of OS.canvasTools().filter((t) => t.name !== 'profile' && toolInView(t))) {
    if (!t.group) { tools.push(toolEntry(t)); continue; }
    if (!groups.has(t.group)) { groups.set(t.group, []); tools.push({ label: t.group_label, children: groups.get(t.group) }); }
    groups.get(t.group).push(toolEntry(t));
  }
  return [...tools.map((entry) => (entry.children && entry.children.length === 1 ? entry.children[0] : entry)), SEP,
          { label: 'Add object', children: add }];
}

function studyMenu() {
  const r = (S.state && S.state.run) || {};
  const controllable = !!r.running && r.job === 'run';
  const profile = canvasReady() ? OS.canvasTools().filter((t) => t.name === 'profile' && toolInView(t)).map(toolEntry) : [];
  return [
    item('Build', () => flushed('build'), { enabled: !r.running, key: 'F7',
      tip: 'Set up the model on the graphics card without running the study, and report any setup errors' }),
    item('Compute', compute, { enabled: !r.running, key: 'F8', tip: 'Validate, build and run the study' }),
    item(r.paused ? 'Resume' : 'Pause', togglePause, { enabled: controllable, tip: 'Pause or resume the running study' }),
    item('Stop', () => run('stop'), { enabled: controllable, tip: 'Stop the running study' }),
    SEP,
    item('Show geometry', () => canvasShow('geometry'), { tip: 'Show the geometry on the canvas' }),
    item('Show mesh', () => canvasShow('mesh'), { tip: 'Show the mesh cells on the canvas' }),
    item('Show results', showResults, { tip: 'Show the last result field on the canvas' }),
    SEP,
    ...profile,
  ];
}

/* Show geometry / mesh / results: the model canvas selects that view's tree node on the local event 'canvas_show'
   (the view follows the tree) */
function canvasShow(mode) {
  if (panels.has('model')) showPanel('model');
  emit('canvas_show', { mode });
}

/* MainWindow._show_results: the tree's Results node selected (the field view), the Results panel in front */
function showResults() {
  canvasShow('field');
  if (panels.has('results')) showPanel('results');
}

function viewMenu() {
  return [
    ...PANES.map(([pane, label]) => item(label, () => setLayout({ [`${pane}_hidden`]: paneHidden(pane) ? 0 : 1 }),
                                         { checked: !paneHidden(pane), tip: `Show or hide the ${label.toLowerCase()}` })),
    SEP,
    // the Viewer panel (results.js): its 3D model view
    item('3D preview', () => OS.showViewer('model'), { enabled: panels.has('viewer') && typeof OS.showViewer === 'function',
      tip: 'Perspective picture of a 3D model in the Viewer tab (drag to turn it)' }),
    item('Solve flow', () => showPanel('flow'), { enabled: panels.has('flow'),
      tip: 'The steps of a run of this model with their estimated memory and time' }),
    // Compare runs (compare.js)
    item('Compare runs', () => showPanel('compare'), { enabled: panels.has('compare'),
      tip: 'Saved runs side by side: what differs, what each cost and what each gave' }),
    // Performance (performance.js)
    item('Performance', () => showPanel('performance'), { enabled: panels.has('performance'),
      tip: 'The first, previous and current run of this model, of a module or of all models: what got slower or faster' }),
    // Photonic circuit (circuit.js): its own document beside the model
    item('Photonic circuit', () => showPanel('circuit'), { enabled: panels.has('circuit'),
      tip: 'Draw lasers, modulators, waveguides and receivers, and calculate a spectrum or a data link' }),
  ];
}

async function examplesMenu() {
  const tree = await getJSON('/api/examples');
  for (const bad of tree.unreadable || []) logLine('info', `Example ${bad.file} is not listed in the Examples menu: ${bad.reason}`);
  const convert = (nodes) => (nodes || []).map((node) => {
    if (node.kind === 'separator') return SEP;
    if (node.kind === 'menu') return { label: node.label, reason: node.tooltip || '', children: convert(node.children) };
    if (node.kind === 'example') return item(node.title, () => openExample(node.file), { tip: node.summary || node.status_tip });
    return item(node.label, null, { tip: node.tooltip });   // placeholder
  });
  const listed = [];   // every example once, with the menus it sits in
  const collect = (nodes, trail) => {
    for (const node of nodes || []) {
      if (node.kind === 'menu') collect(node.children, [...trail, node.label]);
      else if (node.kind === 'example') {
        listed.push({ title: node.title.toLowerCase(), text: [node.title, node.file, ...trail].join(' ').toLowerCase(),
                      entry: item(node.title, () => openExample(node.file),
                                  { tip: node.summary || node.status_tip, key: trail.slice(0, 2).join(' › ') }) });
      }
    }
  };
  collect(tree.children, []);
  // every typed word is in the title, file name or menu names; examples with all of them in the title first
  const find = (query) => {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean);
    const hits = listed.filter(({ text }) => words.every((word) => text.includes(word)));
    const inTitle = ({ title }) => words.every((word) => title.includes(word));
    const found = [...hits.filter(inTitle), ...hits.filter((hit) => !inTitle(hit))].map(({ entry }) => entry);
    return found.length ? found : [item('(no matching examples)', null)];
  };
  return [{ search: find, label: 'Search examples…' }, ...convert(tree.children)];
}

async function helpMenu() {
  const about = await aboutTexts();
  return [item("What's this?", startWhatsThis, { key: 'Shift+F1', tip: about.whats_this_tip }), SEP,
          item('About open_sol', showAbout)];
}

const MENUS = [['File', fileMenu], ['Edit', editMenu], ['Geometry', geometryMenu], ['Study', studyMenu],
               ['View', viewMenu], ['Examples', examplesMenu], ['Help', helpMenu]];
let menubarOpen = null;   // index of the menubar menu shown

function wireMenubar() {
  const bar = $('menubar');
  MENUS.forEach(([label], index) => {
    const button = el('button', { text: label, dataset: { index: String(index) } });
    button.addEventListener('click', () => (menubarOpen === index ? closeMenu() : openMenubarMenu(index)));
    button.addEventListener('pointerenter', () => { if (menubarOpen !== null && menubarOpen !== index) openMenubarMenu(index); });
    button.addEventListener('keydown', (e) => {   // a focused menubar title (QMenuBar keys)
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (step) { e.preventDefault(); bar.children[(index + step + MENUS.length) % MENUS.length].focus(); }
      else if (e.key === 'ArrowDown') { e.preventDefault(); openMenubarMenu(index); }
    });
    bar.append(button);
  });
}

async function openMenubarMenu(index) {
  const button = $('menubar').children[index];
  let entries;
  closeMenu();
  const token = menuToken;
  menubarOpen = index;
  button.classList.add('open');
  try { entries = await MENUS[index][1](); }
  catch (e) { closeMenu(); showError(`${MENUS[index][0]} menu failed`, e.message, e.traceback); return; }
  if (token !== menuToken) return;
  const r = button.getBoundingClientRect();
  openMenu(entries, r.left, r.bottom + 1);
  menubarOpen = index;
  button.classList.add('open');
}

/* ================================================================================== what's this / about */
/* GET /api/about once: the About title / text and the What's this tip (app_state.defaults, Qt's wording) */
let aboutReply = null;
function aboutTexts() {
  if (!aboutReply) {
    aboutReply = getJSON('/api/about');
    aboutReply.catch(() => { aboutReply = null; });   // retried next time
  }
  return aboutReply;
}
let whatsThis = false, whatsThisPopup = null;
async function startWhatsThis() {
  whatsThis = true;
  document.body.classList.add('whats-this');
  try { notice((await aboutTexts()).whats_this_tip); } catch (e) { showError("What's this text unavailable", e.message, e.traceback); }
}
function endWhatsThis() { whatsThis = false; document.body.classList.remove('whats-this'); }
function whatsThisClick(e) {
  if (whatsThisPopup && !whatsThisPopup.contains(e.target)) { whatsThisPopup.remove(); whatsThisPopup = null; }
  if (!whatsThis) return;
  e.preventDefault();
  e.stopPropagation();
  endWhatsThis();
  const described = e.target.closest('[data-whatsthis]');   // forms.js: a setting's help text (Qt setWhatsThis)
  const target = described || e.target.closest('[title]');
  const text = described ? described.dataset.whatsthis : target ? target.getAttribute('title') : '';
  whatsThisPopup = el('div', { class: 'whatsthis', text: text || 'No description here.' });
  document.body.append(whatsThisPopup);
  whatsThisPopup.style.left = `${Math.min(e.clientX, innerWidth - whatsThisPopup.offsetWidth - 8)}px`;
  whatsThisPopup.style.top = `${Math.min(e.clientY + 12, innerHeight - whatsThisPopup.offsetHeight - 8)}px`;
}

async function showAbout() {
  let about;
  try { about = await aboutTexts(); } catch (e) { showError('About failed', e.message, e.traceback); return; }
  const text = el('div', { class: 'msg' });
  text.innerHTML = about.html;   // app_state.defaults.about_html: fixed rich text of the server
  openModal([el('header', {}, el('span', { text: about.title })), text,
             el('footer', {}, el('span', { class: 'grow' }), el('button', { class: 'primary', text: 'OK', onclick: closeModal }))], () => {});
}

/* ========================================================================== keyboard shortcuts (Qt actions) */
const deleteScope = (target) => $('treePane').contains(target);   // the canvas handles Del itself (canvas.js)
/* An Escape used here (closing a dialog, What's this or a menu) is defaultPrevented: flow.js / compare.js leave Focus
   only on an Escape nobody used. This listener is added before any panel mounts (start), so it runs before theirs. */
function onKeyDown(e) {
  if (!$('modal').hidden) {   // a dialog: its Escape never reaches the page behind it
    if (e.key === 'Escape') { e.preventDefault(); if (!S.quitting) closeModal(); }
    return;
  }
  if (whatsThis && e.key === 'Escape') { e.preventDefault(); endWhatsThis(); return; }
  const mod = e.ctrlKey || e.metaKey, code = e.code, text = inTextField(e.target);
  const act = (fn) => { e.preventDefault(); fn(); };
  if (!mod && !e.altKey) {
    if (e.key === 'F7') return act(() => { if (!(S.state && S.state.run && S.state.run.running)) flushed('build'); });
    if (e.key === 'F8') return act(() => { if (!(S.state && S.state.run && S.state.run.running)) compute(); });
    if (e.key === 'F1' && e.shiftKey) return act(startWhatsThis);
    if (e.key === 'F10' && !e.shiftKey) return act(() => openMenubarMenu(0));   // the menu bar by key (Qt: F10 / Alt)
    if (e.key === 'Escape') { if (menuEl || menubarOpen !== null) e.preventDefault(); closeMenu(); }   // also a menu still loading
    if (e.key === 'Delete' && !text && deleteScope(e.target)) act(deleteNode);
    return;
  }
  if (e.altKey && !mod) {
    if (code === 'KeyN' && e.shiftKey) return act(newWindow);
    if (code === 'KeyD' && e.shiftKey) return act(duplicateWindow);
    if (code === 'KeyN') return act(() => newModel(null));
    if (code === 'KeyQ') return act(quit);
    return;
  }
  if (e.altKey) return;
  // Ctrl / Cmd keys by the letter typed (Qt: Ctrl+Z is the key labelled Z on QWERTZ / AZERTY too); a layout typing no
  // Latin letter (Cyrillic, Greek...) falls back to the key's QWERTY position
  const letter = /^[a-z]$/i.test(e.key) ? e.key.toLowerCase() : /^Key[A-Z]$/.test(code) ? code.slice(3).toLowerCase() : '';
  if (letter === 's') return act(() => save(e.shiftKey));
  if (letter === 'o') return act(openDialog);
  if (text) return;    // text undo stays the browser's inside a field
  if (letter === 'z' && !e.shiftKey) return act(() => { if (S.undo.can_undo) flushed('undo'); });
  if ((letter === 'z' && e.shiftKey) || letter === 'y') act(() => { if (S.undo.can_redo) flushed('redo'); });
}

/* ==================================================================================================== model tree */
let rangeAnchor = null;   // geometry object a Shift+click range starts from (gui.model_tree's _range_anchor)
const isObjectPath = (path) => Array.isArray(path) && path.length === 2 && path[0] === 'geometry';

/* Ctrl+click on an object toggles it in the selected objects, Shift+click selects the objects from the anchor to it
   (Ctrl+Shift: adds them; app_state.tree.select_geometry_range); a right click on a selected object keeps the group
   (its menu acts on all); a plain click selects one node alone (on the current object it drops the group) */
async function treeClick(e, path) {
  // Geometry / an object, Meshes / a mesh, Results: the canvas shows that view, so the Model panel comes to the front
  // (also over Viewer / Solve flow after a run); other nodes leave the panels as they are
  if (S.state && S.state.node_views && S.state.node_views[path[0]] && panels.has('model')) showPanel('model');
  const object = isObjectPath(path);
  const group = (S.state && S.state.geometry_group) || [];
  if (object && e.shiftKey) {
    const sent = stateRequests;
    const reply = await commandReply('select_geometry_range', { name: path[1], anchor: rangeAnchor, add: e.ctrlKey || e.metaKey });
    if (!reply) return;
    if (!reply.ok) { refused('select', reply.error); return; }
    rangeAnchor = reply.result;
    refreshAfter(sent);
    return;
  }
  if (object && (e.ctrlKey || e.metaKey)) {
    rangeAnchor = path[1];
    await run('toggle_geometry_group', { name: path[1] });
    return;
  }
  if (object) rangeAnchor = path[1];
  if (pathKey(path) !== pathKey(S.state.selected) || group.length) select(path);
}

/* tree glyph per node kind (the first part of its path: app_state.tree); kinds not listed get none */
const TREE_ICONS = {
  model: 't-model', parameters: 't-parameters', geometry: 't-geometry', selections: 't-selection',
  selection: 't-selection', materials: 't-material', material: 't-material', physics_list: 't-physics', physics: 't-physics',
  feature: 't-feature', couplings: 't-coupling', coupling: 't-coupling', meshes: 't-mesh', mesh: 't-mesh',
  solvers: 't-solver', solver: 't-solver', study: 't-study', results: 't-results', computed_results: 't-results',
  derived_values: 't-derived', derived: 't-derived', analytic_curves: 't-curve', curve: 't-curve',
  derived_curves: 't-curve', derived_curve: 't-curve', derived_plot: 't-curve',
};
let treeScrolledKey;   // pathKey of the selection the tree last scrolled to
function renderTree() {
  const selectedKey = pathKey(S.state.selected);
  // a new selection (a canvas pick, an issue, the server) opens the groups above it, so its row shows
  if (selectedKey !== treeScrolledKey && Array.isArray(S.state.selected)) revealTreePath(S.state.selected);
  const grouped = new Set(((S.state && S.state.geometry_group) || []).map((name) => pathKey(['geometry', name])));
  let selectedRow = null;
  const build = (node) => {
    const key = pathKey(node.path);
    const kids = node.children || [];
    const open = kids.length && treeOpen(key);
    let severity = node.level || null;   // issues shown at this node (app_state.tree.issues_by_node)
    if (kids.length && !open) {   // a collapsed node shows the worst issue below it
      const walk = (n) => { for (const c of n.children || []) { severity = worse(severity, c.level || null); walk(c); } };
      walk(node);
    }
    const row = el('div', { class: 'row' + (key === selectedKey || grouped.has(key) ? ' selected' : '')
                                   + (node.disabled ? ' disabled' : ''),
                            title: node.tooltip || null, tabindex: '-1', dataset: { path: key } },
      el('span', { class: 'twist', text: kids.length ? (open ? '▾' : '▸') : '' }),
      TREE_ICONS[node.path[0]] ? el('span', { class: 'ticon', dataset: { icon: TREE_ICONS[node.path[0]] } }) : null,
      node.color ? el('span', { class: 'swatch', style: `background:${node.color}` }) : null,
      severity ? el('span', { class: `dot ${severity}`, title: severity }) : null,
      el('span', { class: 'label', text: node.label ?? String(node.path) }));
    row.addEventListener('click', (e) => {
      if (row.querySelector('input.rename')) return;
      if (e.target.classList.contains('twist') && kids.length) { toggle(key); return; }
      treeClick(e, node.path);
      showNodeView(key);
    });
    row.addEventListener('dblclick', () => { if (kids.length) toggle(key); });
    row.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      if (key !== pathKey(S.state.selected) && !grouped.has(key)) select(node.path);
      const r = row.getBoundingClientRect();   // the Menu key / Shift+F10: under the row's label
      if (keyboardInput) openNodeMenu(r.left + 24, r.bottom, node.path);
      else openNodeMenu(e.clientX, e.clientY, node.path);
    });
    // gui.model_tree.node_hovered: the canvas highlights the hovered node's entities (canvas.js OS.highlight)
    row.addEventListener('pointerenter', () => { if (OS.highlight) OS.highlight({ node: node.path }); });
    if (key === selectedKey) selectedRow = row;
    const li = el('li', { class: open || !kids.length ? '' : 'collapsed' }, row);
    if (kids.length) li.append(el('ul', {}, kids.map(build)));
    return li;
  };
  const previous = $('tree').querySelector('input.rename');
  if (previous) previous._leave();
  // keyboard navigation and Del go on after the redraw: the tree had the focus, or the user's last click / key was
  // in it (a redraw that removed the focused row left the focus on the body)
  const hadFocus = $('tree').contains(document.activeElement) || (S.treeActive && document.activeElement === document.body);
  $('tree').replaceChildren(...(S.state.tree || []).map(build));
  $('tree').onpointerleave = () => { if (OS.highlight) OS.highlight(null); };
  if (renaming) {
    const row = $('tree').querySelector(`.row[data-path="${CSS.escape(renaming.key)}"]`);
    if (row) attachRenameInput(row);
    else renaming.finish(null);   // the node is gone
  }
  // a new selection is scrolled to (by click, key, issue or the server), never on a redraw alone (a toggle, a state
  // refetch): the user's scroll position stays; vertically only (QTreeWidget.scrollToItem), a long label never
  // scrolls the tree sideways
  if (selectedRow && selectedKey !== treeScrolledKey) {
    treeScrolledKey = selectedKey;
    const scroller = $('tree').parentElement, left = scroller.scrollLeft;
    selectedRow.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    scroller.scrollLeft = left;
  }
  if (hadFocus && !renaming) (selectedRow || $('tree')).focus({ preventScroll: true });
}

const RESULTS_KEY = pathKey(['computed_results']);   // app_state COMPUTED_RESULTS_NODE
/* the view of a node the user picked in the tree (click or keys): the Results node shows the results, others the
   settings (MainWindow._on_tree_item_clicked; Qt's Settings dock is always visible beside the Results dock) */
function showNodeView(key) {
  if (key === RESULTS_KEY) showResults();
  else if (panels.has('settings')) showPanel('settings');
}

/* tree keys (QTreeWidget): Up / Down / Home / End move the selection over the shown rows, Left collapses or goes to
   the parent, Right expands or goes to the first child, F2 renames (the node menu's Rename entry) */
function treeKey(e) {
  if (e.target.closest('input.rename') || !S.state) return;
  const rows = [...$('tree').querySelectorAll('.row')].filter((r) => r.offsetParent !== null);
  const at = rows.findIndex((r) => r.dataset.path === pathKey(S.state.selected));
  const node = at >= 0 ? findTreeNode(S.state.selected) : null;
  // a key selection shows that node's view as a click does (Qt shows the Settings and Results docks side by side)
  const go = (row) => { if (row) { select(JSON.parse(row.dataset.path)); row.focus(); showNodeView(row.dataset.path); } };
  const kids = node && node.children && node.children.length;
  const keys = {
    ArrowDown: () => go(rows[at < 0 ? 0 : Math.min(at + 1, rows.length - 1)]),
    ArrowUp: () => go(rows[at < 0 ? 0 : Math.max(at - 1, 0)]),
    Home: () => go(rows[0]),
    End: () => go(rows[rows.length - 1]),
    ArrowLeft: () => {
      if (!node) return;
      if (kids && treeOpen(pathKey(node.path))) toggle(pathKey(node.path));
      else {
        const parentItem = rows[at].parentElement.parentElement.closest('li');   // row < li < ul < parent li
        if (parentItem) go(parentItem.querySelector(':scope > .row'));
      }
    },
    ArrowRight: () => {
      if (!kids) return;
      if (!treeOpen(pathKey(node.path))) toggle(pathKey(node.path));
      else go(rows[at + 1]);
    },
    F2: () => { if (node) renameFromKey(node.path); },
  };
  if (!keys[e.key] || e.ctrlKey || e.metaKey || e.altKey) return;
  e.preventDefault();
  keys[e.key]();
}

/* F2 on a tree node: the Rename entry of its menu when that is enabled (the server's rules) */
async function renameFromKey(path) {
  let reply;
  try { reply = await getJSON(`/api/tree/actions?path=${encodeURIComponent(JSON.stringify(path))}`); }
  catch (e) { showError('Could not read the node menu', e.message, e.traceback); return; }
  const find = (entries) => {
    for (const entry of entries || []) {
      if (entry.op === RENAME_OP) return entry;
      const hit = find(entry.children);
      if (hit) return hit;
    }
    return null;
  };
  const entry = find(reply.actions);
  if (entry && entry.enabled) runMenuEntry(entry);
}

/* right click on the tree's empty area: the model node's menu (gui.model_tree: no item -> ('model',)) */
function treeBackgroundMenu(e) {
  if (e.target.closest('.row')) return;
  e.preventDefault();
  openNodeMenu(e.clientX, e.clientY, ['model']);
}

/* tree groups start collapsed except the model root (its groups stay listed); a user's toggle flips one key */
const treeRoot = (key) => ((S.state && S.state.tree) || []).some((node) => pathKey(node.path) === key);
const treeOpen = (key) => treeRoot(key) !== S.treeToggled.has(key);
function setTreeOpen(key, open) {
  if (treeOpen(key) === open) return;
  if (S.treeToggled.has(key)) S.treeToggled.delete(key); else S.treeToggled.add(key);
}
function revealTreePath(path) {   // open every group above path's row
  for (let i = 1; i < path.length; i++) setTreeOpen(pathKey(path.slice(0, i)), true);
}

function toggle(key) {
  setTreeOpen(key, !treeOpen(key));
  renderTree();
}

async function select(path) {
  const sent = stateRequests;
  const reply = await commandReply('select', { path });
  if (!reply) return;
  if (!reply.ok) { refused('select', reply.error); return; }
  refreshAfter(sent);
}

function findTreeNode(path) {
  const key = pathKey(path);
  const walk = (nodes) => {
    for (const n of nodes || []) {
      if (pathKey(n.path) === key) return n;
      const hit = walk(n.children);
      if (hit) return hit;
    }
    return null;
  };
  return walk(S.state && S.state.tree);
}

/* ---- node context menus (tree right click, the settings header's Actions button) ----
   GET /api/tree/actions?path=<JSON> -> {actions}: app_state.tree.node_actions, the Qt tree's menus as data; entries
   {label, op, args, enabled, reason (tooltip), prefix (of a refusal), checked (null: no check mark), color (mesh
   swatch), children (non-empty: a submenu)} or {separator: true}. An entry runs through POST /api/tree/action {op,
   args}; 'rename_node' asks for args.new_name first. Every rule (what fits, why not) is the server's. */
const RENAME_OP = 'rename_node';
let menuEl = null;   // the open menu: its layers (the menu and its open submenus) are children of this element
let menuToken = 0;   // bumped by closeMenu: a menu reply arriving after a close / newer request is dropped
let menuOwner = null;   // the element an OS.menu belongs to (its button)
function closeMenu() {
  menuToken += 1;
  menuOwner = null;
  if (menuEl) { menuEl.remove(); menuEl = null; }
  if (menubarOpen !== null) { menubarOpen = null; for (const b of $('menubar').children) b.classList.remove('open'); }
}

/* a menu of `entries` at client (x, y): node menus, the menubar menus, a tab's menu. Entries as the node menus' (an
   entry may carry run: a function of the page instead of op, and key: its shortcut text). A first entry {search, label}
   is a search box: while it holds text, the entries search(text) returns replace the menu's own */
function openMenu(entries, x, y) {
  entries = visibleEntries(entries);
  if (!entries.length) return;             // no menu (as an empty QMenu is not shown)
  if (menuEl) menuEl.remove();
  // the focused element outside any menu (another menubar menu opened from a menu keeps the first one's)
  const opener = menuReturnTarget(document.activeElement);
  if (opener && !opener.el.closest('.menu-root')) menuOpener = opener;
  menuEl = el('div', { class: 'menu-root' });
  menuEl.addEventListener('keydown', menuKey);
  document.body.append(menuEl);
  const layer = menuLayer(entries, x, y, 0);
  const search = menuSearch(layer);
  if (search) search.focus();   // typing searches at once
  else if (keyboardInput) focusMenuEntry(layer, 0, 1);   // opened by a key: the keys walk it (QMenu)
}

/* ---- menu keys (QMenu / QMenuBar): Up / Down / Home / End walk the enabled entries, Right / Enter open a submenu,
   Left closes it (on a menubar menu: the next menubar menu), Escape closes and gives the focus back; F10 opens the
   File menu, Left / Right / Down on a focused menubar title */
let keyboardInput = false;   // the last input was a key (a menu it opens takes the focus)
let menuOpener = null;       // {el, path}: where the focus returns after a menu closed by a key
function menuReturnTarget(active) {
  if (!active || active === document.body) return null;
  return { el: active, path: active.classList && active.classList.contains('row') ? active.dataset.path : null };
}
function restoreMenuFocus() {   // after a menu closed by a key
  const opener = menuOpener;
  menuOpener = null;
  if (!opener) return;
  // a tree redraw replaced the row the menu was opened on: its row now
  const target = opener.el.isConnected ? opener.el
    : opener.path ? [...$('tree').querySelectorAll('.row')].find((r) => r.dataset.path === opener.path) : null;
  if (target) target.focus({ preventScroll: true });
}
const menuButtons = (layer) => [...layer.querySelectorAll(':scope > button')].filter((b) => !b.classList.contains('off'));
const menuSearch = (layer) => layer.querySelector(':scope > .search > input');
function focusMenuEntry(layer, from, step) {   // the enabled entry from index `from` on, in direction `step`
  const buttons = menuButtons(layer);
  if (!buttons.length) { layer.tabIndex = -1; layer.focus(); return; }
  buttons[((from % buttons.length) + buttons.length) % buttons.length].focus();
}
function menuKey(e) {
  const button = e.target.closest('.menu > button');
  const layer = e.target.closest('.menu');
  if (!layer || e.ctrlKey || e.metaKey || e.altKey) return;
  const depth = Number(layer.dataset.depth);
  const buttons = menuButtons(layer);
  const at = buttons.indexOf(button);
  const act = (fn) => { e.preventDefault(); e.stopPropagation(); fn(); };
  const search = menuSearch(layer);
  if (search && e.target === search) {   // the box edits its text; Enter opens the first match, Up / Down walk on
    if (e.isComposing) return;
    if (e.key === 'Enter') return act(() => { if (search.value.trim() && buttons.length) buttons[0].click(); });
    if (e.key === 'Home' || e.key === 'End') return;
    if (search.value && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) return;
  }
  switch (e.key) {
    case 'ArrowDown': return act(() => focusMenuEntry(layer, at + 1, 1));
    case 'ArrowUp':
      if (search && at === 0) return act(() => search.focus());   // back to the search box
      return act(() => focusMenuEntry(layer, at < 0 ? -1 : at - 1, -1));
    case 'Home': return act(() => focusMenuEntry(layer, 0, 1));
    case 'End': return act(() => focusMenuEntry(layer, -1, -1));
    case 'ArrowRight':
      if (button && button.dataset.sub) return act(() => button.click());
      if (menubarOpen !== null) return act(() => openMenubarMenu((menubarOpen + 1) % MENUS.length));
      return;
    case 'ArrowLeft':
      if (depth > 0) {
        return act(() => {
          const parent = menuEl.querySelector(`.menu[data-depth="${depth - 1}"] > button[data-open="1"]`);
          closeLayersFrom(depth);
          if (parent) parent.focus();
        });
      }
      if (menubarOpen !== null) return act(() => openMenubarMenu((menubarOpen + MENUS.length - 1) % MENUS.length));
      return;
    case 'Escape': return act(() => { closeMenu(); restoreMenuFocus(); });
    case 'Tab': return act(() => { closeMenu(); restoreMenuFocus(); });   // QMenu keeps no Tab focus chain
    default: return;
  }
}

async function openNodeMenu(x, y, path) {
  closeMenu();
  const token = menuToken;
  let reply;
  try { reply = await getJSON(`/api/tree/actions?path=${encodeURIComponent(JSON.stringify(path))}`); }
  catch (e) { showError('Could not read the node menu', e.message, e.traceback); return; }
  if (token !== menuToken) return;
  openMenu(reply && reply.actions, x, y);
}

/* leading, trailing and repeated separators dropped (QMenu collapses them) */
function visibleEntries(entries) {
  const out = [];
  for (const entry of entries || []) {
    if (!entry.separator) out.push(entry);
    else if (out.length && !out[out.length - 1].separator) out.push(entry);
  }
  while (out.length && out[out.length - 1].separator) out.pop();
  return out;
}

function closeLayersFrom(depth) {
  if (!menuEl) return;
  for (const layer of [...menuEl.children]) if (Number(layer.dataset.depth) >= depth) layer.remove();
}

/* one menu layer at (x, y); a submenu opens on hover / click to the right of its entry (left when no room) */
function menuLayer(entries, x, y, depth, leftEdge) {
  closeLayersFrom(depth);
  const layer = el('div', { class: 'menu', dataset: { depth: String(depth) } });
  let searchBox = null;
  if (entries.length && entries[0].search) {
    const { search, label } = entries[0];
    entries = entries.slice(1);
    const input = el('input', { type: 'text', placeholder: label, 'aria-label': label, autocomplete: 'off', spellcheck: 'false' });
    searchBox = el('div', { class: 'search' }, input);
    searchBox.addEventListener('pointerenter', () => closeLayersFrom(depth + 1));
    input.addEventListener('input', () => {
      closeLayersFrom(depth + 1);
      while (layer.lastChild !== searchBox) layer.lastChild.remove();   // the box is never detached: it keeps the focus
      fillMenuLayer(layer, input.value.trim() ? search(input.value) : entries, depth);
      layer.scrollTop = 0;
      place();
    });
    layer.append(searchBox);
  }
  fillMenuLayer(layer, entries, depth);
  menuEl.append(layer);
  const place = () => {
    layer.style.left = '0px';   // measured unsqueezed
    const r = layer.getBoundingClientRect();
    let left = x;
    if (left + r.width > innerWidth - 4) left = leftEdge !== undefined ? leftEdge - r.width : innerWidth - r.width - 4;
    layer.style.left = `${Math.max(4, left)}px`;
    if (searchBox) {   // the box stays put while the matches change: a long list scrolls below it
      layer.style.top = `${y}px`;
      layer.style.maxHeight = `${innerHeight - y - 4}px`;
      return;
    }
    const height = layer.getBoundingClientRect().height;   // after left: a layer squeezed by the window wraps its labels
    layer.style.top = `${Math.max(4, Math.min(y, innerHeight - height - 4))}px`;
  };
  place();
  return layer;
}

/* the entries of a menu layer appended to it as buttons / rules */
function fillMenuLayer(layer, entries, depth) {
  for (const entry of visibleEntries(entries)) {
    if (entry.separator) { layer.append(el('hr')); continue; }
    const sub = Array.isArray(entry.children) && entry.children.length > 0;
    const off = !sub && !entry.enabled;
    const btn = el('button', { class: off ? 'off' : null, title: entry.reason || null, 'aria-disabled': off ? 'true' : null },
      el('span', { class: 'check', text: entry.checked === true ? '✓' : '' }),
      entry.color ? el('span', { class: 'swatch', style: `background:${entry.color}` }) : null,
      el('span', { class: 'label', text: entry.label }),
      entry.key ? el('span', { class: 'key', text: entry.key }) : null,
      sub ? el('span', { class: 'sub', text: '▸' }) : null);
    if (sub) {
      btn.dataset.sub = '1';
      const open = () => {
        for (const b of layer.children) delete b.dataset.open;
        btn.dataset.open = '1';   // the entry Left returns to
        const r = btn.getBoundingClientRect();
        return menuLayer(entry.children, r.right - 2, r.top - 5, depth + 1, r.left + 2);
      };
      btn.addEventListener('pointerenter', open);
      btn.addEventListener('click', (e) => { const child = open(); if (e.detail === 0) focusMenuEntry(child, 0, 1); });
    } else {
      btn.addEventListener('pointerenter', () => closeLayersFrom(depth + 1));
      btn.addEventListener('click', (e) => {
        if (off) return;
        closeMenu();
        if (e.detail === 0) restoreMenuFocus(); else menuOpener = null;   // Enter / Space: the focus goes back first
        runMenuEntry(entry);
      });
    }
    layer.append(btn);
  }
}

async function runMenuEntry(entry) {
  if (entry.run) {
    try { await entry.run(); } catch (e) { showError(`${entry.label} failed`, e.message, e.traceback || e.stack); }
    return;
  }
  if (!entry.op) return;
  const args = { ...(entry.args || {}) };
  if (entry.op === RENAME_OP) {
    const name = await renameInPlace(args.path);
    if (name === null) return;
    args.new_name = name;
  }
  await flushEdits();
  const what = entry.prefix || entry.label;
  const sent = stateRequests;
  let res;
  try {
    res = await fetch('/api/tree/action', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                             body: JSON.stringify({ op: entry.op, args }) });
  } catch (e) { showError(`${what} failed`, e.message); return; }
  if (res.status === 400) {                // a refused edit (server USER_ERRORS)
    let error = res.statusText;
    try { error = (await res.json()).error || error; } catch (_) { /* no JSON body */ }
    refused(what, error);
    return;
  }
  if (!res.ok) { const err = await httpError(res); showError(`${what} failed`, err.message, err.traceback); return; }
  refreshAfter(sent);
}

/* the tree row of `path` turns into a name editor (as the Qt tree's in-place edit): Enter / leaving it gives the new
   name, Escape or an unchanged name null */
let renaming = null;   // {key, old, value, start, end, finish} of the tree row being renamed in place

function renameInPlace(path) {
  if (renaming) renaming.finish(null);
  const key = pathKey(path);
  revealTreePath(path);   // show the row
  const old = path[path.length - 1];
  return new Promise((resolve) => {
    renaming = { key, old, value: old, start: 0, end: old.length, focused: true,
                 finish: (name) => {
                   if (!renaming || renaming.key !== key) return;
                   renaming = null;
                   renderTree();
                   resolve(name === null || !name.trim() || name.trim() === old ? null : name.trim());
                 } };
    renderTree();
    if (!$('tree').querySelector('input.rename')) { renaming = null; throw new Error(`rename: no tree row for ${key}`); }
  });
}

/* the name editor of `renaming` in its (re)drawn row: a state refetch redraws the tree, the edit goes on */
function attachRenameInput(row) {
  const r = renaming;
  const label = row.querySelector('.label');
  const input = el('input', { type: 'text', class: 'rename', spellcheck: 'false', autocomplete: 'off' });
  input.value = r.value;
  label.hidden = true;
  label.after(input);
  let leaving = false;   // the tree is being redrawn: the old input's blur is no commit
  input.addEventListener('input', () => { r.value = input.value; });
  input.addEventListener('keydown', (e) => {
    e.stopPropagation();   // Delete / Ctrl+Z stay the field's
    if (e.key === 'Enter') { e.preventDefault(); r.finish(input.value); }
    else if (e.key === 'Escape') { e.preventDefault(); r.finish(null); }
  });
  input.addEventListener('blur', () => { if (!leaving && renaming === r) r.finish(input.value); });
  input.addEventListener('click', (e) => e.stopPropagation());
  input._leave = () => { leaving = true; r.start = input.selectionStart; r.end = input.selectionEnd; };
  requestAnimationFrame(() => {
    if (!input.isConnected) return;
    input.focus();
    input.setSelectionRange(r.start, r.end);
  });
}

/* ================================================================================================= settings form */
/* forms.js draws every node's form from the server's description (web/forms_schema.py); nothing is edited here */
const settingsHost = el('div', { class: 'settings-host' });

function renderSettings(state) {
  renderDrawTools();
  const path = state.selected;
  if (path === null || path === undefined) {
    settingsHost.replaceChildren(el('div', { class: 'empty', text: 'Select a node in the model tree.' }));
    return;
  }
  if (typeof OS.formRenderer !== 'function') {
    settingsHost.replaceChildren(el('div', { class: 'empty', text: 'The settings forms (forms.js) did not load.' }));
    return;
  }
  try { OS.formRenderer(settingsHost, path, state); }
  catch (err) { showError('Form renderer failed', err.message, err.stack); }
}

/* ============================================================================================ validation issues */
const issuesHost = el('div', { class: 'issuelist' });
/* MainWindow._refresh_validation: Level / Node / Message (the issue's own path); a double click selects its node and
   shows its settings; the tab title counts errors and warnings */
function renderIssues(state) {
  const issues = state.issues || [];
  const counts = { error: 0, warning: 0 };
  for (const i of issues) if (i.severity in counts) counts[i.severity] += 1;
  setBadge('issues', ['error', 'warning'].filter((level) => counts[level])
    .map((level) => `${counts[level]} ${level}${counts[level] !== 1 ? 's' : ''}`).join(', ').replace(/^(.+)$/, '($1)'));
  if (!issues.length) { issuesHost.replaceChildren(el('div', { class: 'empty', text: 'No validation issues.' })); return; }
  const rows = issues.map((i) => {
    const row = el('tr', {}, el('td', {}, el('span', { class: `dot ${i.severity}` }), ` ${i.severity}`),
      el('td', { text: i.node_text }), el('td', { text: i.message, title: i.message }));
    row.onclick = () => { issuesHost.querySelectorAll('tr.sel').forEach((r) => r.classList.remove('sel')); row.classList.add('sel'); };
    row.ondblclick = () => {
      if (!findTreeNode(i.path)) { notice(`Node ${i.node_text} no longer exists`); return; }
      select(i.path);
      showPanel('settings');
    };
    return row;
  });
  issuesHost.replaceChildren(el('table', { class: 'issuetable' },
    el('thead', {}, el('tr', {}, ['Level', 'Node', 'Message'].map((h) => el('th', { text: h })))), el('tbody', {}, rows)));
}

/* ================================================================================== status bar */
function renderStatus() {
  const r = (S.state && S.state.run) || {};
  $('dirty').textContent = S.dirty.dirty ? 'modified' : '';
  $('filePath').textContent = S.dirty.path || '(unsaved)';
  $('filePath').title = S.dirty.path ? `Model file: ${S.dirty.path}` : 'The model has no file yet: Save As names one';
  $('runState').textContent = r.running ? (r.paused ? 'paused' : r.job === 'build' ? 'building' : 'running')
    : r.built ? (r.results_current === false ? 'built (out of date)' : 'built') : '';
  // MainWindow._update_title: '<name>[*] - open_sol' (the mark while modified)
  document.title = `${baseName(S.dirty.path) || 'Untitled'}${S.dirty.dirty ? '*' : ''} - open_sol`;
}

let noticeTimer = 0;
function notice(text, bad) {
  const n = $('notice');
  if (!n) return;
  n.textContent = text;
  n.title = text;
  n.style.color = bad ? 'var(--error)' : '';
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { n.textContent = ''; n.title = ''; }, bad ? 15000 : 6000);
}

/* ============================================================================ messages / progress (bottom) */
const LOG_MAX = 5000;      // lines kept (the Qt Messages view's maximum block count)
const logEl = el('pre', { class: 'log' });
let logCount = 0;
// the view follows new lines while it was at its end when last seen (Qt's text view): judged only while it is
// shown, so lines added behind another tab or a hidden pane still bring it to the end when it shows again
let logFollows = true;
function logToEnd() { const scroller = logEl.parentElement; if (scroller) scroller.scrollTop = scroller.scrollHeight; }
/* 'HH:MM:SS [level] message', coloured by level (MainWindow.log_message); a multi-line message stays one block */
function logEntry(level, message, clock) {
  level = String(level || 'info').toLowerCase();
  return el('div', { class: level }, el('span', { class: 'time', text: `${clock || timeStamp()} [${level}] ` }),
            String(message).trimEnd());
}
let pageLogStart = null, logRestored = false;   // the first line this page logged; the previous server's lines shown
function logLine(level, message) {
  const entry = logEntry(level, message);
  if (!pageLogStart) pageLogStart = entry;
  logEl.append(entry);
  while (logEl.childElementCount > LOG_MAX) logEl.firstChild.remove();
  logCount++;
  setBadge('log', logCount);
  if (logFollows) logToEnd();
}
/* The server's job lines this page received (job_log lines, log and error events), as app.job_log keeps them (level,
   message right-stripped), the last LOG_MAX: a reconnect's job_log is matched against them. */
const heardLines = [];
const heardKey = (level, message) => `${String(level || 'info').toLowerCase()}\n${String(message ?? '').trimEnd()}`;
function heard(keys) {
  for (const key of keys) heardLines.push(key);
  if (heardLines.length > LOG_MAX) heardLines.splice(0, heardLines.length - LOG_MAX);
}
/* how many leading lines of a replay (keys) this page received already: the longest start of the replay that is the
   end of the lines heard (events arrive in app.job_log's order; 0 when the job log was restarted meanwhile). A run
   of identical lines at the seam can still be matched one way only (the longest). */
function replayHeard(keys) {
  const n0 = heardLines.length;
  for (let n = Math.min(keys.length, n0); n > 0; n--) {
    if (keys[n - 1] !== heardLines[n0 - 1]) continue;
    let i = 0;
    while (i < n && keys[i] === heardLines[n0 - n + i]) i++;
    if (i === n) return n;
  }
  return 0;
}
/* SSE job_log, first on every connection: the running / last job's messages with their server clocks (the server's
   replay is the authoritative list of the job's lines). The first one is shown before the page's own lines (a reloaded
   page keeps the job's log), after a restarted server's carried-over lines and notice (its job is newer); a
   reconnect's adds the lines logged while disconnected (those after the ones heard) at the end. */
let jobLogShown = false;
function showJobLog(lines) {
  const keys = lines.map(([, level, message]) => heardKey(level, message));
  const reconnect = jobLogShown;
  const known = reconnect ? replayHeard(keys) : 0;
  jobLogShown = true;
  heard(keys.slice(known));
  if (known === lines.length) return;
  const entries = lines.slice(known).map(([clock, level, message]) => logEntry(level, message, clock));
  if (reconnect || logRestored || !pageLogStart || !pageLogStart.isConnected) logEl.append(...entries);
  else pageLogStart.before(...entries);
  while (logEl.childElementCount > LOG_MAX) logEl.firstChild.remove();
  logCount += entries.length;
  setBadge('log', logCount);
  if (logFollows) logToEnd();
}
function clearLog() { logEl.replaceChildren(); logCount = 0; setBadge('log', ''); }
// the Qt Messages view's context menu: its standard Copy / Select all, then Clear messages
function selectedLogText() {
  const sel = getSelection();
  return sel && !sel.isCollapsed && logEl.contains(sel.anchorNode) ? sel.toString() : '';
}
logEl.addEventListener('contextmenu', (e) => {
  e.preventDefault();
  const text = selectedLogText();
  openMenu([
    item('Copy', () => navigator.clipboard.writeText(text), { enabled: !!text, key: 'Ctrl+C' }),
    item('Select all', () => { const range = document.createRange(); range.selectNodeContents(logEl);
                                getSelection().removeAllRanges(); getSelection().addRange(range); },
         { enabled: logEl.childElementCount > 0, key: 'Ctrl+A' }),
    SEP,
    item('Clear messages', clearLog),
  ], e.clientX, e.clientY);
});

/* run_status (app_state.run_status.RunStatus via web/run_api.py): toolbar bar and text, Progress tab, memory gauge */
const progressHost = el('div', { class: 'progress-tab' });
function showRunStatus(d) {
  S.run = d;
  const bar = $('progBar');
  bar.value = d.overall;
  bar.title = d.bar_tip;
  $('progPct').textContent = d.bar_text;
  // the bar and percent show once a job has started (before: only the 'Idle' text)
  bar.parentElement.classList.toggle('idle', !d.overall && !(S.state && S.state.run && S.state.run.running));
  $('progText').textContent = d.label;
  $('progText').title = d.label_tip;
  const gauge = $('memGauge'), memory = $('memory');
  if (d.memory) {
    gauge.querySelector('.fill').style.width = `${(100 * d.memory.fraction).toFixed(1)}%`;
    gauge.querySelector('.pct').textContent = d.memory.percent;
    gauge.classList.toggle('warn', !!d.memory.warning);
    memory.textContent = d.memory.text;
  } else {
    memory.textContent = d.memory_starting;
  }
  const tip = [d.memory_tip, d.memory_legend].filter(Boolean).join('\n\n');
  gauge.title = memory.title = tip;
  renderProgressPanel();
}

function renderProgressPanel() {
  const d = S.run;
  if (!d) { progressHost.replaceChildren(el('div', { class: 'empty', text: 'No run status yet.' })); return; }
  const rows = el('dl', { class: 'kv' });
  for (const [key, label, text] of d.fields) {
    rows.append(el('dt', { text: `${label}:` }),
                el('dd', { class: 'num' }, key === 'stage' ? el('progress', { class: 'stagebar', max: '1', value: String(d.stage_fraction) }) : null,
                   text));
  }
  const table = el('table', { class: 'memtable', title: d.build_memory_tip },
    el('thead', {}, el('tr', {}, d.build_memory_headers.map((h) => el('th', { text: h })))),
    el('tbody', {}, d.build_memory.map(([stage, size]) => el('tr', {}, el('td', { text: stage }), el('td', { class: 'num', text: size })))));
  progressHost.replaceChildren(rows, table);
}

/* ================================================================================================ server events */
/* built-in reactions; every event is then emitted to OS.on listeners. Build / study texts and their log lines come
   from the server (run_status, log, status events) */
const EVENT_HANDLERS = {
  // a selection change comes as section 'selection' (carrying selected) without a new version
  document: (d) => { if (!S.state || d.section === 'selection' || d.version !== S.state.version) refresh(); },
  notice: (d) => { notice(d.text); logLine('info', d.text); },     // a document notice / refused canvas edit
  issues: () => refresh(),
  undo_state: (d) => {
    S.undo = { can_undo: !!d.can_undo, can_redo: !!d.can_redo, undo_text: d.undo_text || '', redo_text: d.redo_text || '' };
    renderToolbar();
  },
  run_state: (d) => {
    if (S.state) { S.state.run = { ...(S.state.run || {}), ...d }; renderToolbar(); renderStatus(); }
  },
  dirty: (d) => { S.dirty = { dirty: !!d.dirty, path: d.path || '' }; renderStatus(); },
  built: () => refresh(),
  build_failed: () => refresh(),
  study_started: () => refresh(),
  study_finished: () => refresh(),
  study_failed: () => refresh(),
  log: (d) => { heard([heardKey(d.level, d.message)]); logLine(d.level, d.message); },
  job_log: (d) => showJobLog(d.lines),
  run_status: (d) => showRunStatus(d),
  status: (d) => { if (d.text != null) notice(d.text); if (d.tab && panels.has(d.tab)) showPanel(d.tab); },   // MainWindow.show_status
  alert: (d) => alertDialog(d.title, d.text),   // run_api: a failure Qt shows in a message box
  shutdown: (d) => showShutdown(d),
  error: (d) => { heard([heardKey('error', d.message)]); showError('Server error', d.message, d.traceback); },
};
const sseTypes = new Set(Object.keys(EVENT_HANDLERS));
let source = null, backoff = 500, everConnected = false;

function setConn(up, text) {
  const c = $('conn');
  c.className = 'conn ' + (up ? 'up' : 'down');
  c.textContent = text;
}

function listenSSE(src, type) {
  src.addEventListener(type, (e) => {
    if (!(e instanceof MessageEvent)) return;   // the connection's own 'error' (onerror reconnects), no server event
    let data;
    try { data = e.data ? JSON.parse(e.data) : {}; }
    catch (err) { showError(`Bad '${type}' event`, `${err.message}: ${String(e.data).slice(0, 300)}`); return; }
    if (isPlainObject(data) && data.current === false) return;   // a job of a replaced document: never shown
    if (EVENT_HANDLERS[type]) {
      try { EVENT_HANDLERS[type](data); } catch (err) { showError(`Handling '${type}' event failed`, err.message, err.stack); }
    }
    emit(type, data);
  });
}

function connect() {
  setConn(false, everConnected ? 'reconnecting' : 'connecting');
  const src = new EventSource('/events');
  source = src;
  src.onopen = () => {
    backoff = 500;
    everConnected = true;
    setConn(true, 'connected');
    refresh();           // events may have been missed while disconnected
    getJSON('/api/run/status').then(showRunStatus).catch((e) => showError('Run status unavailable', e.message, e.traceback));
  };
  src.onerror = () => {
    // EventSource's own retry gives up after some errors: close and retry ourselves with backoff
    src.close();
    if (source !== src) return;
    source = null;
    if (S.quitting) { setConn(false, 'stopped'); return; }
    setConn(false, `disconnected, retry in ${(backoff / 1000).toFixed(1)} s`);
    setTimeout(connect, backoff);
    backoff = Math.min(backoff * 2, 10000);
  };
  for (const type of sseTypes) listenSSE(src, type);
}

/* ==================================================================================================== colormaps */
/* OS.colormap(name) -> Promise<Uint8Array(256 * 3)>: a matplotlib colormap table (GET /api/results/colormap, the
   names pyqtgraph takes, so both GUIs colour alike), fetched once per name */
const COLORMAPS = new Map();
function colormapTable(name) {
  if (!name) throw new Error('colormap: no name');
  if (!COLORMAPS.has(name)) {
    const table = getBinary(`/api/results/colormap?name=${encodeURIComponent(name)}`).then((buffer) => {
      const lut = new Uint8Array(buffer);
      if (lut.length !== 256 * 3) throw new Error(`colormap ${name}: ${lut.length} bytes, expected 768`);
      return lut;
    });
    table.catch(() => COLORMAPS.delete(name));   // retried by the next request
    COLORMAPS.set(name, table);
  }
  return COLORMAPS.get(name);
}

/* ============================================================================ modals: questions, file browser */
/* Dialogs stack: one opened over another (a question over the file browser, the browser over Save run, an SSE alert
   or shutdown over anything) covers it, and the covered one shows again, with its focus, when the top one closes;
   no dialog is dropped unanswered (its promise would never settle). */
const modals = [];   // open dialogs, the last one shown: {nodes, cancel, focus (its focused element while covered)}
function showTopModal() {
  const top = modals[modals.length - 1];
  if (!top) { $('modal').hidden = true; $('dialog').replaceChildren(); return; }
  $('dialog').replaceChildren(...top.nodes);
  $('modal').hidden = false;
  if (top.focus && top.focus.isConnected) top.focus.focus();
}
function dropModal(entry, cancelled) {
  const at = modals.indexOf(entry);
  if (at < 0) return;                       // closed already
  modals.splice(at, 1);
  if (at === modals.length) showTopModal(); // it was the one shown
  if (cancelled && entry.cancel) entry.cancel();
}
/* closes the dialog shown, as cancelled (Esc, backdrop, Close / Cancel / OK buttons): its onCancel runs */
function closeModal() { if (modals.length) dropModal(modals[modals.length - 1], true); }

/* the modal shell with these children over any open dialog; onCancel runs when it is closed without a choice.
   Returns {close() (closes this dialog, wherever in the stack, without onCancel: a choice was made), open} */
function openModal(children, onCancel) {
  const covered = modals[modals.length - 1];
  if (covered) covered.focus = $('dialog').contains(document.activeElement) ? document.activeElement : null;
  const entry = { nodes: children.filter(Boolean), cancel: onCancel || null, focus: null };
  modals.push(entry);
  showTopModal();
  return { close: () => dropModal(entry, false), get open() { return modals.includes(entry); } };
}

/* a question: buttons [[key, label, primary, class]] -> Promise<key>; Esc / backdrop answer the last button */
function choose(title, text, buttons, info = '') {
  return new Promise((resolve) => {
    let done = false, dialog = null;
    const finish = (key) => { if (done) return; done = true; dialog.close(); resolve(key); };
    const row = buttons.map(([key, label, primary, cls]) =>
      el('button', { class: [primary ? 'primary' : '', cls || ''].join(' ').trim() || null, text: label, onclick: () => finish(key) }));
    dialog = openModal([el('header', {}, el('span', { text: title })),
                        el('div', { class: 'msg' }, el('p', { text }), info ? el('p', { class: 'hint', text: info }) : null),
                        el('footer', {}, el('span', { class: 'grow' }), row)],
                       () => { if (!done) { done = true; resolve(buttons[buttons.length - 1][0]); } });
    (row.find((b) => b.classList.contains('primary')) || row[0]).focus();
  });
}

/* a message with OK (QMessageBox.critical / warning): Promise resolved when closed; the text keeps its line breaks */
function alertDialog(title, text) {
  return new Promise((resolve) => {
    const ok = el('button', { class: 'primary', text: 'OK', onclick: () => closeModal() });
    openModal([el('header', {}, el('span', { text: title })), el('div', { class: 'msg alert', text: String(text) }),
               el('footer', {}, el('span', { class: 'grow' }), ok)], () => resolve());
    ok.focus();
  });
}

/* the server-side file browser; mode 'folder' lists folders only and picks the folder shown */
function openFileDialog({ mode, title, initialName = '', onPick, onCancel = null, startDir = null, filter = null }) {
  const saving = mode === 'save', folders = mode === 'folder', many = mode === 'open_many';
  const suffixes = Array.isArray(filter) && filter.length ? filter.map((x) => String(x).toLowerCase()) : null;
  let listing = null, chosen = null;
  let picked = [], anchor = null;   // open_many: the selected file paths (list order) and the Shift+click anchor
  const dirInput = el('input', { type: 'text' });
  const list = el('div', { class: 'list' });
  const err = el('div', { class: 'err', hidden: true });
  const nameInput = el('input', { type: 'text', placeholder: 'file name' });
  nameInput.value = initialName;
  const fail = (text) => { err.textContent = text; err.hidden = false; };
  // save: a name typed without a suffix gets the first filter suffix before the existence check (Qt setDefaultSuffix,
  // gui.helpers.ask_save_path), so the Replace question asks about the file really written
  const defaultSuffix = saving && suffixes ? String(filter[0]) : '';
  let goToken = 0;          // the latest folder asked for: a slower listing landing after it is dropped
  let checking = false;     // save: the target's existence check is in flight (a second Enter / click waits)
  let dialog = null;        // openModal's handle

  const go = async (dir) => {
    const mine = ++goToken;
    err.hidden = true;
    let reply;
    try { reply = await getJSON(`/api/files?dir=${pathQuery(dir)}`); }
    catch (e) {
      if (mine !== goToken) return;
      // the listed folder stays the one Save / Open / Choose use: the path field shows it again, the error says why
      dirInput.value = listing ? listing.dir : dir || '';   // none listed yet: the folder asked for, to correct it
      fail(e.message);
      return;
    }
    if (mine !== goToken) return;
    listing = reply;
    dirInput.value = listing.dir;
    chosen = null; picked = []; anchor = null;
    // the server sorts: folders first, then by name
    const entries = listing.entries.filter((e) => e.is_dir || (!folders && (!suffixes
                                              || suffixes.some((x) => e.name.toLowerCase().endsWith(x)))));
    list.replaceChildren(...(entries.length ? entries.map((e) => {
      const full = joinPath(listing.dir, e.name);
      const row = el('div', { class: 'entry' }, el('span', { text: (e.is_dir ? '\u{1F4C1} ' : '') + e.name }),
        el('span', { class: 'meta num', text: e.size_text }));
      row.dataset.path = full;
      row.onclick = (ev) => {
        if (e.is_dir) { go(full); return; }
        if (many) { pickRows(row, ev); return; }
        list.querySelectorAll('.sel').forEach((n) => n.classList.remove('sel'));
        row.classList.add('sel'); chosen = full; nameInput.value = e.name;
      };
      row.ondblclick = () => {
        if (e.is_dir) return;
        if (many) { picked = [full]; nameInput.value = pickedText(); }
        else chosen = full;
        finish();
      };
      if (!e.is_dir) row.classList.add('file');
      return row;
    }) : [el('div', { class: 'empty', text: folders ? '(no folders here)' : '(empty folder)' })]));
  };
  // open_many (Qt getOpenFileNames): click picks one file, Ctrl/Cmd+click toggles, Shift+click picks a range
  const pickedText = () => picked.length === 1 ? baseName(picked[0])
    : picked.map((path) => `"${baseName(path)}"`).join(' ');
  const pickRows = (row, ev) => {
    const rows = [...list.querySelectorAll('.entry.file')];
    const path = row.dataset.path;
    if (ev.shiftKey && anchor !== null && rows.some((r) => r.dataset.path === anchor)) {
      const [a, b] = [rows.findIndex((r) => r.dataset.path === anchor), rows.indexOf(row)].sort((x, y) => x - y);
      picked = rows.slice(a, b + 1).map((r) => r.dataset.path);
    } else if (ev.ctrlKey || ev.metaKey) {
      picked = picked.includes(path) ? picked.filter((p) => p !== path) : [...picked, path];
      anchor = path;
    } else {
      picked = [path]; anchor = path;
    }
    picked = rows.map((r) => r.dataset.path).filter((p) => picked.includes(p));   // list order
    rows.forEach((r) => r.classList.toggle('sel', picked.includes(r.dataset.path)));
    nameInput.value = pickedText();
  };
  // a typed name: a full path as it is, else relative to the listed folder (null: no folder listed, never a path
  // relative to the server's working folder)
  const isFullPath = (name) => /^([a-zA-Z]:)?[\\/]/.test(name);
  const typedPath = (name) => isFullPath(name) ? name : listing ? joinPath(listing.dir, name) : null;
  const NO_FOLDER = 'No folder is shown: open a folder or type the full path.';
  // typed names of open_many: "a.csv" "b.csv" (Qt's form) or one bare name
  const typedPaths = (typed) => {
    const quoted = [...typed.matchAll(/"([^"]+)"/g)].map((m) => m[1]);
    return (quoted.length ? quoted : [typed]).map(typedPath);
  };
  // whether `file` exists, read from its own folder (a typed sub/name or full path is not in the listed one). A folder
  // that cannot be listed (400: missing, not a folder, not readable) holds no file to replace: the operation itself
  // then reports why it cannot write there. Names starting with '.' are not listed (GET /api/files), so not checked.
  const targetExists = async (file) => {
    const k = Math.max(file.lastIndexOf('/'), file.lastIndexOf('\\'));
    if (k < 0) throw new Error(`file dialog: no folder in ${file}`);
    const res = await fetch(`/api/files?dir=${pathQuery(file.slice(0, k + 1))}`, { cache: 'no-store' });
    if (res.status === 400) return false;
    if (!res.ok) throw await httpError(res);
    const name = file.slice(k + 1);
    return (await res.json()).entries.some((e) => !e.is_dir && e.name === name);
  };
  const pick = (path) => { if (!dialog.open) return; dialog.close(); onPick(path); };   // a pick, not a cancel
  const finish = async () => {
    if (checking) return;
    if (folders) { if (listing) pick(listing.dir); else fail('No folder shown.'); return; }
    if (many) {
      const typed = nameInput.value.trim();
      const paths = typed && typed !== pickedText() ? typedPaths(typed) : picked;
      if (paths.includes(null)) { fail(NO_FOLDER); return; }
      if (!paths.length) { fail('Choose a file.'); return; }
      pick(paths);
      return;
    }
    let file = chosen;
    const typed = nameInput.value.trim();
    if (saving || (typed && (!chosen || baseName(chosen) !== typed))) {
      if (!typed) { fail('Give a file name.'); return; }
      file = typedPath(typed);
      if (file === null) { fail(NO_FOLDER); return; }
    }
    if (!file) { fail('Choose a file.'); return; }
    if (!saving) { pick(file); return; }
    if (defaultSuffix && !/\.[^\\/.]+$/.test(baseName(file))) file += defaultSuffix;
    err.hidden = true;
    checking = true;
    let exists;
    try { exists = await targetExists(file); }
    catch (e) { fail(e.message); return; }
    finally { checking = false; }
    if (!dialog.open) return;   // closed while asking
    if (exists) {
      const answer = await choose('Replace file', `${baseName(file)} exists. Replace it?`,
                                  [['replace', 'Replace', false, 'danger'], ['cancel', 'Cancel', true]]);
      if (answer !== 'replace') return;   // the browser shows again (the question was stacked over it)
    }
    pick(file);
  };
  nameInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') finish(); });
  dirInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') go(dirInput.value); });
  const up = el('button', { text: 'Up', onclick: () => go(listing && listing.parent !== null ? listing.parent : dirName(dirInput.value)) });

  dialog = openModal([
    el('header', {}, el('span', { text: title }), el('span', { class: 'grow' }), el('button', { text: 'Close', onclick: closeModal })),
    el('div', { class: 'path' }, up, dirInput),
    list, err,
    el('footer', {}, folders ? el('span', { class: 'grow hint', text: 'Open a folder, then choose it.' }) : el('span', { text: 'File' }),
       folders ? null : nameInput, el('button', { text: 'Cancel', onclick: closeModal }),
       el('button', { class: 'primary', text: folders ? 'Choose this folder' : saving ? 'Save' : 'Open', onclick: finish }))], onCancel);
  go(startDir);
  (saving ? nameInput : dirInput).focus();
}

/* OS.fileDialog({mode: 'open' | 'open_many' | 'save' | 'folder', title, kind, initialName, filter, startDir}) ->
   Promise<path | null> (open_many: Promise<[path, ...] | null>, Ctrl/Shift+click picks several files, as Qt
   getOpenFileNames): the server-side file browser (paths are the server's). The start folder is startDir, else GET
   /api/start_dir?kind= (app_settings.start_directory: the model's folder, else the last folder of this kind this
   process used, else the newest recent model's folder); a picked
   file is remembered for `kind` (POST /api/start_dir; a picked folder is remembered by the operation that uses it,
   e.g. Save run). kind: an app_settings DIRECTORY_KINDS entry ('model', 'run', 'export', 'import'). filter: file
   suffixes shown (['.csv', '.txt']; folders always). null when cancelled. Save mode adds the first filter suffix to a
   name typed without one (Qt setDefaultSuffix) and asks before replacing the file it resolves to. */
const FILE_DIALOG_MODES = ['open', 'open_many', 'save', 'folder'];
async function fileDialog({ mode = 'open', title = '', kind = 'model', initialName = '', filter = null,
                            startDir = null } = {}) {
  if (!FILE_DIALOG_MODES.includes(mode)) throw new Error(`OS.fileDialog: mode must be one of ${FILE_DIALOG_MODES.join(', ')}, got ${mode}`);
  if (!startDir) startDir = (await getJSON(`/api/start_dir?kind=${encodeURIComponent(kind)}`)).directory;
  const path = await new Promise((resolve) => {
    openFileDialog({ mode, title: title || (mode === 'save' ? 'Save file' : mode === 'folder' ? 'Choose folder' : 'Open file'),
                     initialName, filter, startDir, onPick: resolve, onCancel: () => resolve(null) });
  });
  if (path !== null && mode !== 'folder') {
    postJSON('/api/start_dir', { path: mode === 'open_many' ? path[0] : path, kind }).catch((e) => showError('File dialog folder not remembered', e.message, e.traceback));
  }
  return path;
}

/* =========================================================================================================== theme */
const THEMES = ['system', 'light', 'dark'];   // app_settings.THEMES; localStorage only keeps it for the first paint
const darkQuery = matchMedia('(prefers-color-scheme: dark)');
function resolvedTheme() {
  const set = document.documentElement.dataset.theme;
  return set === 'light' || set === 'dark' ? set : darkQuery.matches ? 'dark' : 'light';
}
function applyTheme(theme, save = true) {
  if (!THEMES.includes(theme)) throw new Error(`unknown theme ${theme}`);
  if (theme === 'system') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  $('btnTheme').textContent = theme[0].toUpperCase() + theme.slice(1);
  $('btnTheme').dataset.icon = theme;
  S.theme = theme;
  try { localStorage.setItem('open_sol.theme', theme); } catch (e) { /* no storage: the first paint is 'system' */ }
  if (save) postJSON('/api/settings', { key: 'theme', value: theme }).catch((e) => showError('Theme not saved', e.message, e.traceback));
  emit('theme', resolvedTheme());
}

/* ===================================================================================================== window.OS */
const OS = window.OS = {
  api: getJSON,
  apiBinary: getBinary,
  post: postJSON,
  async command(op, args = {}) {
    const sent = stateRequests;
    const reply = await commandReply(op, args);
    if (!reply) throw new Error(`command ${op} failed (see the error banner)`);
    if (!reply.ok) { refused(op, reply.error); throw new Error(String(reply.error)); }
    refreshAfter(sent);
    return reply.result;
  },
  on,
  emit,          // OS.emit(type, data): a local event to the OS.on listeners (never sent to the server)
  get state() { return S.state; },
  get selected() { return S.state ? S.state.selected : null; },
  registerPanel,
  formRenderer: null,
  showError: (message, traceback) => showError('Error', message, traceback),
  alert: alertDialog,   // OS.alert(title, text) -> Promise: a message box with OK (Qt QMessageBox.warning)
  modal: openModal,     // OS.modal(children, onCancel) -> {close, open}: a dialog of these nodes (edit_tools.js)
  choose,               // OS.choose(title, text, buttons) -> Promise<key>
  beforeQuit: (fn) => { quitGuards.push(fn); },
  get leaving() { return S.quitting || S.reloading; },
  notice: (text, bad) => { notice(text, bad); logLine(bad ? 'warning' : 'info', text); },
  showPanel: (id) => {
    if (!panels.has(id)) throw new Error(`OS.showPanel: no panel '${id}'`);
    showPanel(id);
  },
  flushEdits: null,
  theme: resolvedTheme,
  refresh,
  nodeMenu: openNodeMenu,
  // OS.menu(entries, x, y, owner): a menu of node-menu-shaped entries ({label, run, enabled, children, separator,
  // reason, key}) at client (x, y); OS.menuShownBy(owner): that menu is open (a second press on its button closes it)
  menu: (entries, x, y, owner = null) => { closeMenu(); openMenu(entries, x, y); menuOwner = menuEl ? owner : null; },
  menuShownBy: (owner) => !!menuEl && owner !== null && menuOwner === owner,
  fileDialog,
  // OS.openModel(file) -> Promise<bool>: opens a model file or an example (as File > Open recent), unsaved edits first
  openModel: async (file) => await confirmDiscard() && fileOp('open_recent', { file }, 'Open failed'),
  colormap: colormapTable,
  start,
};

/* built-in panels: registered like plugin panels */
registerPanel('settings', { title: 'Settings', area: 'middle', order: 0,
  mount: (host) => { host.classList.add('scroll'); host.append(drawToolsBar, settingsHost); if (S.state) renderSettings(S.state); },
  update: renderSettings });
registerPanel('log', { title: 'Messages', area: 'bottom', order: 0,
  mount: (host) => {
    host.classList.add('scroll');
    host.append(el('div', { class: 'floatbar' }, el('button', { text: 'Clear', title: 'Clear the messages', dataset: { icon: 'clear' }, onclick: clearLog })), logEl);
    host.addEventListener('scroll', () => {   // a user scroll (only while shown: a hidden view has no height)
      if (host.clientHeight > 0) logFollows = host.scrollTop + host.clientHeight >= host.scrollHeight - 4;
    });
  },
  shown: () => { if (logFollows) logToEnd(); } });
registerPanel('issues', { title: 'Validation', area: 'bottom', order: 10,
  mount: (host) => { host.classList.add('scroll'); host.append(issuesHost); }, update: renderIssues });
registerPanel('progress', { title: 'Progress', area: 'bottom', order: 20,
  mount: (host) => { host.classList.add('scroll'); host.append(progressHost); renderProgressPanel(); } });

/* ========================================================================================================= start */
let startCalled = false;
async function start() {
  if (startCalled) throw new Error('OS.start() called twice');
  startCalled = true;
  let cached = null;
  try { cached = localStorage.getItem('open_sol.theme'); } catch (e) { /* no storage */ }
  applyTheme(THEMES.includes(cached) ? cached : 'system', false);   // first paint; loadLayout reads app_settings
  await loadLayout();   // before placing: moved panels and pane sizes come from app_settings 'layout'
  S.started = true;     // panels registered from now on are placed at once
  // before any panel mounts: listeners of one target run in the order added, and the plugins' Escape (leave Focus)
  // checks defaultPrevented, which onKeyDown sets for an Escape it used
  document.addEventListener('keydown', onKeyDown);
  for (const panel of [...panels.values()]) panel.area = panelArea(panel.id, panel.home);
  // mount every panel registered so far, in order per area
  for (const panel of [...panels.values()].sort((a, b) => a.order - b.order)) placePanel(panel);
  wireMenubar();
  wireToolbar();
  on('canvas_tool', renderDrawTools);
  on('canvas_mode', renderDrawTools);   // the Settings draw tools show in the geometry view only
  $('tree').addEventListener('keydown', treeKey);
  // S.treeActive: the user's last click / focus was in the tree (renderTree gives the focus back after a redraw)
  document.addEventListener('pointerdown', (e) => { S.treeActive = $('tree').contains(e.target); }, true);
  document.addEventListener('focusin', (e) => { S.treeActive = $('tree').contains(e.target); });
  $('treePane').querySelector('.body').addEventListener('contextmenu', treeBackgroundMenu);
  wireSplitters();
  document.addEventListener('keydown', () => { keyboardInput = true; }, true);
  document.addEventListener('pointerdown', () => { keyboardInput = false; }, true);
  document.addEventListener('click', whatsThisClick, true);
  $('modal').addEventListener('pointerdown', (e) => { if (e.target === $('modal') && !S.quitting) closeModal(); });
  document.addEventListener('pointerdown', (e) => {
    if (menuEl && !menuEl.contains(e.target) && !$('menubar').contains(e.target)) { closeMenu(); menuOpener = null; }
  });
  // a tab / window closed with unsaved changes asks first (the browser's own question: Qt's closeEvent)
  window.addEventListener('beforeunload', (e) => { if (S.dirty.dirty && !S.quitting && !S.reloading) { e.preventDefault(); e.returnValue = ''; } });
  $('btnTheme').onclick = () => applyTheme(THEMES[(THEMES.indexOf(S.theme) + 1) % THEMES.length]);
  darkQuery.addEventListener('change', () => emit('theme', resolvedTheme()));
  renderProgressPanel();
  restorePreviousLog();
  connect();          // onopen refetches the state and the run status
  select(['geometry']);   // a (re)opened page starts on Geometry, as an opened model (document.set_spec)
}
