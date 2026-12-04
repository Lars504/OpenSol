/* open_sol web GUI core: a thin view over the Python server (open_sol/web). Every decision (validation, expressions,
   estimates, undo) is the server's: the page sends commands (POST /api/command) and redraws from GET /api/state
   whenever an /events message says the document changed. Self-contained: no external scripts, fonts or CDNs.

   PLUGIN CONTRACT (window.OS). index.html loads app.js first, then plot.js, forms.js, canvas.js, mesh.js, results.js
   (each guarded: a missing file shows in the error banner), then calls OS.start() on DOMContentLoaded. Plugins use
   only these members:
     OS.api(path)            -> Promise<json>         GET; rejects on HTTP errors (message + server traceback)
     OS.apiBinary(path)      -> Promise<ArrayBuffer>  GET of binary data (e.g. '/array/<id>')
     OS.post(path, obj)      -> Promise<json>         POST of a JSON body; rejects on HTTP errors
     OS.command(op, args)    -> Promise<result>       POST /api/command; resolves reply.result, rejects with the
                                                      refusal message after showing it (status bar + log)
     OS.on(type, fn)         every SSE event type (fn(data); events with current === false, of a job of a replaced
                             document, are dropped before the bus), plus 'state' (fn(state) after each /api/state
                             refetch), 'select' (fn(path) when the selected node changes) and 'theme' (fn(theme))
     OS.state                latest /api/state;  OS.selected: the selected node path
     OS.registerPanel(id, {title, area: 'middle' | 'right' | 'bottom', mount(el), update(state), order})
                             panels of one area show as tabs (lower order first); mount(el) runs once (at OS.start, or
                             at once when registered later), update(state) after every state refetch. The built-in
                             settings form ('settings', middle), live-frame heatmap ('live', right) and log /
                             validation / progress ('log', 'issues', 'progress', bottom) are panels like any other.
     OS.formRenderer         set by forms.js: fn(el, node_path, state) -> true when it drew the form of that node;
                             the settings panel falls back to its generic editor otherwise
     OS.showError(message, traceback)   red banner, stays until dismissed (never swallow errors)
     OS.notice(text, bad)    status-bar notice (also logged; bad: shown in red, logged as a warning)
     OS.showPanel(id)        brings panel `id` to the front of its area (e.g. 'results')
     OS.flushEdits()         -> Promise: set by forms.js; commits the focused settings editor and waits for every
                             form commit in flight (the toolbar awaits it before Build / Compute / Save / Undo /
                             New / Open, which would otherwise race the edit)
     OS.theme()              -> 'dark' | 'light' (resolved; redraw canvases on the 'theme' event of OS.on)
     OS.refresh()            coalesced GET /api/state refetch + redraw (then the 'state' event)
     OS.genericForm(el, path, state)    the built-in generic editor of node `path` drawn into el (forms.js calls it on
                             a {fallback: true} answer); repeated calls with unchanged data are no-ops (keeps focus)
     OS.nodeMenu(x, y, path) the context menu of node `path` at client (x, y) (the tree's right-click menu: entries
                             and rules from GET /api/tree/actions)
     OS.fileDialog({mode: 'open' | 'save', title, kind, initialName, filter, startDir}) -> Promise<path | null>
                             the server-side file browser (paths on the server machine; null = cancelled); start
                             folder and remembered folder per kind ('model' | 'run' | 'export' | 'import')
     OS.start()              called once by index.html
   Sections below: helpers, state, errors, HTTP, events bus, panels, toolbar, tree, settings form, issues / status,
   log / progress, server events, live-frame heatmap, modals (file browser, template picker), layout, OS, start. */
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
const isScalar = (v) => v === null || ['number', 'string', 'boolean'].includes(typeof v);
const isPlainObject = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);
const NUMBER_RE = /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/;
const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : '');

function fmtNumber(v) {
  if (!Number.isFinite(v)) return String(v);
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e4)) return v.toExponential(2);
  return String(Number(v.toPrecision(4)));
}
function fmtBytes(n) {
  if (typeof n !== 'number') return String(n);
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  while (Math.abs(n) >= 1024 && i < units.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(i ? 1 : 0)} ${units[i]}`;
}
function fmtDuration(s) {
  if (s < 60) return `${s.toFixed(0)} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
  return `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`;
}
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
  describe: null,         // GET /api/describe (optional: tips / choices only)
  collapsed: new Set(),   // pathKeys the user collapsed in the tree (default: expanded)
  fieldErrors: {},        // key -> refusal message of the selected node's last failed set
  rebuilding: false,      // true while the form is rebuilt (blur of removed inputs must not commit)
  undo: { can_undo: false, can_redo: false, undo_text: '', redo_text: '' },
  startupShown: false,    // state.startup_errors go to the banner once
  dirty: { dirty: false, path: '' },
  progress: null,         // last progress payload
  memory: null,           // last memory payload
  started: false,
};
const AREAS = ['middle', 'right', 'bottom'];
const panels = new Map();          // id -> {id, title, area, order, mount, update, el, badge, tab, mounted}

/* ============================================================================ loud errors: banner, never swallowed */
function showError(title, message, traceback) {
  const banner = $('banner');
  console.error(title, message || '', traceback || '');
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
  const reply = await commandReply(op, args);
  if (!reply) return null;
  if (!reply.ok) refused(op, reply.error); else refresh();
  return reply;
}

/* ===================================================================================== event bus (OS.on) */
const listeners = new Map();      // type -> [fn]
const LOCAL_EVENTS = new Set(['state', 'select', 'theme', 'field_cut_requested']);   // OS.emit only, no SSE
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
async function refresh() {
  if (fetching) { fetchAgain = true; return; }
  fetching = true;
  try {
    do {
      fetchAgain = false;
      S.state = await getJSON('/api/state');
      S.undo = { can_undo: !!S.state.can_undo, can_redo: !!S.state.can_redo,
                 undo_text: S.state.undo_text || '', redo_text: S.state.redo_text || '' };
      S.dirty = { dirty: !!S.state.dirty, path: S.state.path || '' };
      if (S.state.memory) showMemory(S.state.memory);
      if (S.state.device) showDevice(S.state.device);
      if (!S.startupShown && S.started) {
        S.startupShown = true;
        for (const e of S.state.startup_errors || []) {
          showError('Start-up error', typeof e === 'string' ? e : e.message || JSON.stringify(e), e && e.traceback);
        }
      }
      render();
    } while (fetchAgain);
  } catch (e) {
    showError('Could not read /api/state', e.message, e.traceback);
  } finally {
    fetching = false;
  }
}

function render() {
  if (!S.state || !S.started) return;
  const key = pathKey(S.state.selected);
  const selectionChanged = key !== S.selectedKey;
  if (selectionChanged) { S.selectedKey = key; S.fieldErrors = {}; formSigs = new WeakMap(); }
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

async function loadDescribe() {
  try { S.describe = await getJSON('/api/describe'); formSigs = new WeakMap(); render(); }
  catch (e) { logLine('warning', `describe unavailable (forms show no tips / choices): ${e.message}`); }
}

/* ======================================================================================= panels (tabbed areas) */

function registerPanel(id, spec) {
  if (panels.has(id)) throw new Error(`panel '${id}' registered twice`);
  if (!spec || !AREAS.includes(spec.area)) throw new Error(`panel '${id}': area must be one of ${AREAS.join(', ')}`);
  const panel = { id, title: spec.title || id, area: spec.area, order: spec.order ?? 100,
                  mount: spec.mount, update: spec.update, el: el('div', { class: 'panel', dataset: { panel: id } }),
                  tab: null, badge: el('span', { class: 'count' }), mounted: false };
  panel.tab = el('button', { role: 'tab', onclick: () => showPanel(id) }, panel.title, panel.badge);
  panels.set(id, panel);
  if (S.started) { placePanel(panel); if (S.state && panel.update) panel.update(S.state); }
}

function placePanel(panel) {
  const area = $(`area-${panel.area}`);
  const tabs = area.querySelector('.tabs'), body = area.querySelector('.areabody');
  const siblings = [...panels.values()].filter((p) => p.area === panel.area && p.mounted)
    .sort((a, b) => a.order - b.order);
  const next = siblings.find((p) => p.order > panel.order);
  tabs.insertBefore(panel.tab, next ? next.tab : tabs.querySelector('.tabs-end'));
  body.append(panel.el);
  panel.mounted = true;
  try { if (panel.mount) panel.mount(panel.el); }
  catch (err) { showError(`Panel ${panel.id} mount failed`, err.message, err.stack); }
  const wanted = localStorage.getItem(`open_sol.tab.${panel.area}`);
  const shown = [...panels.values()].some((p) => p.area === panel.area && p !== panel && p.mounted && !p.el.hidden);
  if (wanted === panel.id || !shown) showPanel(panel.id, false); else panel.el.hidden = true;
}

function showPanel(id, remember = true) {
  const panel = panels.get(id);
  for (const p of panels.values()) {
    if (p.area !== panel.area || !p.mounted) continue;
    p.el.hidden = p !== panel;
    p.tab.setAttribute('aria-selected', p === panel ? 'true' : 'false');
  }
  if (remember) localStorage.setItem(`open_sol.tab.${panel.area}`, id);
}
const setBadge = (id, text) => { const p = panels.get(id); if (p) p.badge.textContent = text ? ` ${text}` : ''; };

/* ======================================================================================================= toolbar */
function renderToolbar() {
  const r = (S.state && S.state.run) || {};
  $('btnUndo').disabled = !S.undo.can_undo;
  $('btnRedo').disabled = !S.undo.can_redo;
  $('btnUndo').title = `Undo${S.undo.undo_text ? ' ' + S.undo.undo_text : ''} (Ctrl+Z)`;
  $('btnRedo').title = `Redo${S.undo.redo_text ? ' ' + S.undo.redo_text : ''} (Ctrl+Shift+Z / Ctrl+Y)`;
  $('btnBuild').disabled = !!r.running;
  $('btnCompute').disabled = !!r.running;
  $('btnPause').disabled = !r.running;
  $('btnStop').disabled = !r.running;
  $('btnPause').setAttribute('aria-pressed', r.paused ? 'true' : 'false');
  $('btnPause').textContent = r.paused ? 'Resume' : 'Pause';
}

async function save(asNew) {
  await flushEdits();
  if (!asNew && S.dirty.path) return run('save', {});
  openFileDialog({ mode: 'save', title: 'Save model as', initialName: baseName(S.dirty.path) || 'model.json',
                   onPick: (file) => run('save', { file }) });
}

/* commit what the settings form holds before an operation that reads or replaces the model */
async function flushEdits() {
  const active = document.activeElement;
  if (active && settingsHost.contains(active) && inTextField(active)) active.blur();   // the generic editor commits on blur
  if (typeof OS.flushEdits === 'function') await OS.flushEdits();
}

async function flushed(op, args) {
  await flushEdits();
  return run(op, args);
}

const inTextField = (t) => t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable);

function wireToolbar() {
  $('btnNew').onclick = () => openTemplatePicker();
  $('btnOpen').onclick = () => openFileDialog({ mode: 'open', title: 'Open model', onPick: (file) => flushed('open', { file }) });
  $('btnSave').onclick = (e) => save(e.shiftKey);
  $('btnUndo').onclick = () => flushed('undo');
  $('btnRedo').onclick = () => flushed('redo');
  $('btnBuild').onclick = () => flushed('build');
  $('btnCompute').onclick = () => flushed('compute');
  $('btnPause').onclick = () => run(S.state && S.state.run && S.state.run.paused ? 'resume' : 'pause');
  $('btnStop').onclick = () => run('stop');
  document.addEventListener('keydown', (e) => {
    if (!$('modal').hidden) { if (e.key === 'Escape') closeModal(); return; }
    const mod = e.ctrlKey || e.metaKey;
    if (!mod) {
      if (e.key === 'Escape') closeMenu();
      if (e.key === 'Delete' && !inTextField(e.target) && $('treePane').contains(e.target) && S.state && S.state.selected) {
        run('delete', { path: S.state.selected });
      }
      return;
    }
    const k = e.key.toLowerCase();
    if (k === 's') { e.preventDefault(); save(e.shiftKey); }
    else if (k === 'o') { e.preventDefault(); $('btnOpen').click(); }
    else if (k === 'n') { e.preventDefault(); openTemplatePicker(); }
    else if (inTextField(e.target)) return;    // text undo stays the browser's inside a field
    else if (k === 'z' && !e.shiftKey) { e.preventDefault(); if (S.undo.can_undo) flushed('undo'); }
    else if ((k === 'z' && e.shiftKey) || k === 'y') { e.preventDefault(); if (S.undo.can_redo) flushed('redo'); }
  });
}

/* ==================================================================================================== model tree */
let rangeAnchor = null;   // geometry object a Shift+click range starts from (gui.model_tree's _range_anchor)
const isObjectPath = (path) => Array.isArray(path) && path.length === 2 && path[0] === 'geometry';

/* Ctrl+click on an object toggles it in the selected objects, Shift+click selects the objects from the anchor to it
   (Ctrl+Shift: adds them; app_state.tree.select_geometry_range); a right click on a selected object keeps the group
   (its menu acts on all); a plain click selects one node alone (on the current object it drops the group) */
async function treeClick(e, path) {
  const object = isObjectPath(path);
  const group = (S.state && S.state.geometry_group) || [];
  if (object && e.shiftKey) {
    const reply = await commandReply('select_geometry_range', { name: path[1], anchor: rangeAnchor, add: e.ctrlKey || e.metaKey });
    if (!reply) return;
    if (!reply.ok) { refused('select', reply.error); return; }
    rangeAnchor = reply.result;
    refresh();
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

function renderTree() {
  const selectedKey = pathKey(S.state.selected);
  const grouped = new Set(((S.state && S.state.geometry_group) || []).map((name) => pathKey(['geometry', name])));
  let selectedRow = null;
  const build = (node) => {
    const key = pathKey(node.path);
    const kids = node.children || [];
    const open = kids.length && !S.collapsed.has(key);
    let severity = node.level || null;   // issues shown at this node (app_state.tree.issues_by_node)
    if (kids.length && !open) {   // a collapsed node shows the worst issue below it
      const walk = (n) => { for (const c of n.children || []) { severity = worse(severity, c.level || null); walk(c); } };
      walk(node);
    }
    const row = el('div', { class: 'row' + (key === selectedKey || grouped.has(key) ? ' selected' : '')
                                   + (node.disabled ? ' disabled' : ''),
                            title: node.tooltip || null, tabindex: '-1', dataset: { path: key } },
      el('span', { class: 'twist', text: kids.length ? (open ? '▾' : '▸') : '' }),
      node.color ? el('span', { class: 'swatch', style: `background:${node.color}` }) : null,
      severity ? el('span', { class: `dot ${severity}`, title: severity }) : null,
      el('span', { class: 'label', text: node.label ?? String(node.path) }));
    row.addEventListener('click', (e) => {
      if (row.querySelector('input.rename')) return;
      if (e.target.classList.contains('twist') && kids.length) { toggle(key); return; }
      treeClick(e, node.path);
    });
    row.addEventListener('dblclick', () => { if (kids.length) toggle(key); });
    row.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      if (key !== pathKey(S.state.selected) && !grouped.has(key)) select(node.path);
      openNodeMenu(e.clientX, e.clientY, node.path);
    });
    if (key === selectedKey) selectedRow = row;
    const li = el('li', { class: open || !kids.length ? '' : 'collapsed' }, row);
    if (kids.length) li.append(el('ul', {}, kids.map(build)));
    return li;
  };
  const previous = $('tree').querySelector('input.rename');
  if (previous) previous._leave();
  $('tree').replaceChildren(...(S.state.tree || []).map(build));
  if (renaming) {
    const row = $('tree').querySelector(`.row[data-path="${CSS.escape(renaming.key)}"]`);
    if (row) attachRenameInput(row);
    else renaming.finish(null);   // the node is gone
  }
  if (selectedRow) selectedRow.scrollIntoView({ block: 'nearest' });
}

function toggle(key) {
  if (S.collapsed.has(key)) S.collapsed.delete(key); else S.collapsed.add(key);
  renderTree();
}

async function select(path) {
  const reply = await commandReply('select', { path });
  if (!reply) return;
  if (!reply.ok) { refused('select', reply.error); return; }
  refresh();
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
function closeMenu() { menuToken += 1; if (menuEl) { menuEl.remove(); menuEl = null; } }

async function openNodeMenu(x, y, path) {
  closeMenu();
  const token = menuToken;
  let reply;
  try { reply = await getJSON(`/api/tree/actions?path=${encodeURIComponent(JSON.stringify(path))}`); }
  catch (e) { showError('Could not read the node menu', e.message, e.traceback); return; }
  if (token !== menuToken) return;
  const entries = visibleEntries(reply && reply.actions);
  if (!entries.length) return;             // no menu for this node (as an empty QMenu is not shown)
  menuEl = el('div', { class: 'menu-root' });
  document.body.append(menuEl);
  menuLayer(entries, x, y, 0);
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
  for (const entry of visibleEntries(entries)) {
    if (entry.separator) { layer.append(el('hr')); continue; }
    const sub = Array.isArray(entry.children) && entry.children.length > 0;
    const off = !sub && !entry.enabled;
    const btn = el('button', { class: off ? 'off' : null, title: entry.reason || null, 'aria-disabled': off ? 'true' : null },
      el('span', { class: 'check', text: entry.checked === true ? '✓' : '' }),
      entry.color ? el('span', { class: 'swatch', style: `background:${entry.color}` }) : null,
      el('span', { class: 'label', text: entry.label }),
      sub ? el('span', { class: 'sub', text: '▸' }) : null);
    if (sub) {
      const open = () => {
        const r = btn.getBoundingClientRect();
        menuLayer(entry.children, r.right - 2, r.top - 5, depth + 1, r.left + 2);
      };
      btn.addEventListener('pointerenter', open);
      btn.addEventListener('click', open);
    } else {
      btn.addEventListener('pointerenter', () => closeLayersFrom(depth + 1));
      btn.addEventListener('click', () => { if (off) return; closeMenu(); runMenuEntry(entry); });
    }
    layer.append(btn);
  }
  menuEl.append(layer);
  const r = layer.getBoundingClientRect();
  let left = x;
  if (left + r.width > innerWidth - 4) left = leftEdge !== undefined ? leftEdge - r.width : innerWidth - r.width - 4;
  layer.style.left = `${Math.max(4, left)}px`;
  layer.style.top = `${Math.max(4, Math.min(y, innerHeight - r.height - 4))}px`;
}

async function runMenuEntry(entry) {
  if (!entry.op) return;
  const args = { ...(entry.args || {}) };
  if (entry.op === RENAME_OP) {
    const name = await renameInPlace(args.path);
    if (name === null) return;
    args.new_name = name;
  }
  await flushEdits();
  const what = entry.prefix || entry.label;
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
  refresh();
}

/* the tree row of `path` turns into a name editor (as the Qt tree's in-place edit): Enter / leaving it gives the new
   name, Escape or an unchanged name null */
let renaming = null;   // {key, old, value, start, end, finish} of the tree row being renamed in place

function renameInPlace(path) {
  if (renaming) renaming.finish(null);
  const key = pathKey(path);
  for (let i = 1; i < path.length; i++) S.collapsed.delete(pathKey(path.slice(0, i)));   // show the row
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
/* The selected node's dict: state.node when the server sends it (preferred: path resolution is the server's), else
   resolved here from the spec by the GUI's node paths (gui/document.py: ('physics', name), ('feature', physics,
   name), ...). */
const LIST_OF = { selection: 'selections', material: 'materials', physics: 'physics', coupling: 'couplings',
                  mesh: 'meshes', solver: 'solvers', derived: 'derived_values', curve: 'analytic_curves',
                  derived_curve: 'derived_curves', parameter: 'parameters', geometry: 'geometry' };
const ROOT_OF = { study: 'study', parameters: 'parameters' };

function nodeOf(st, path) {
  if ('node' in st && pathKey(path) === pathKey(st.selected)) return st.node;
  const spec = st.spec;
  if (!spec || !Array.isArray(path) || !path.length) return undefined;
  const byName = (list, name) => (Array.isArray(list) ? list.find((x) => x && x.name === name) : undefined);
  const [head, a, b] = path;
  if (head === 'model') {   // title, description and the domain ('domain.size_x'); the sections have their own nodes
    return Object.fromEntries(Object.entries(spec).filter(([k, v]) => (isScalar(v) && k !== 'version') || k === 'domain'));
  }
  if (head === 'estimation') return spec.study ? spec.study.estimation ?? undefined : undefined;
  if (head === 'feature') return byName((byName(spec.physics, a) || {}).features, b);
  if (path.length === 1 && head in ROOT_OF) return spec[ROOT_OF[head]];
  if (path.length === 2 && head in LIST_OF) return byName(spec[LIST_OF[head]], a);
  // group nodes (Geometry, Materials, Meshes, ...): their items are edited at their own nodes
  return undefined;
}

/* Tip / choices / unit of one key from /api/describe when it says anything recognisable (its structure is not fixed:
   STUB trying a few likely shapes; {} otherwise). */
function paramInfo(node, key) {
  const D = S.describe;
  if (!D || !isPlainObject(node) || !node.type) return {};
  for (const table of [D.types, D.physics, D.features, D.couplings, D.studies, D]) {
    const entry = isPlainObject(table) ? table[node.type] : null;
    if (!isPlainObject(entry)) continue;
    const params = entry.params || entry.settings || entry.parameters;
    let p = null;
    if (Array.isArray(params)) p = params.find((x) => x && (x.name === key || x.key === key));
    else if (isPlainObject(params)) p = params[key];
    if (isPlainObject(p)) return { tip: p.tip || p.help || p.description || '', choices: p.choices || null, unit: p.unit || '' };
  }
  return {};
}

const settingsHost = el('div', { class: 'settings-host' });

let formSigs = new WeakMap();   // host -> signature of the generic form drawn there (identical redraws skipped: focus)
let genericDrew = false;       // set by genericForm while OS.formRenderer runs

/* the settings panel: OS.formRenderer first (it may call OS.genericForm itself), the generic editor otherwise; the
   generic form is drawn at most once per update (the signature makes a repeat call a no-op) */
function renderSettings(state) {
  const host = settingsHost;
  const path = state.selected;
  if (typeof OS.formRenderer === 'function') {
    let handled = false;
    genericDrew = false;
    try { handled = OS.formRenderer(host, path, state); }
    catch (err) { showError('Form renderer failed', err.message, err.stack); }
    if (handled) {
      if (!genericDrew) formSigs.delete(host);   // the renderer drew its own form: a later generic one must rebuild
      return;
    }
  }
  genericForm(host, path, state);
}

/* OS.genericForm(el, path, state): the generic editor of node `path` drawn into el */
function genericForm(host, path, state) {
  genericDrew = true;
  const node = nodeOf(state, path);
  const nodeIssues = (state.issues || []).filter((i) => pathKey(i.path) === pathKey(path));
  const sig = JSON.stringify([path, node, nodeIssues, S.fieldErrors, !!S.describe, findTreeNode(path)?.label]);
  if (sig === formSigs.get(host) && host.firstChild) return;
  formSigs.set(host, sig);

  // keep the field being typed in across the rebuild
  const active = document.activeElement;
  let keep = null;
  if (active && host.contains(active) && active.dataset.key) {
    keep = { key: active.dataset.key, value: active.value, edited: active.classList.contains('edited'),
             start: active.selectionStart, end: active.selectionEnd };
  }
  S.rebuilding = true;
  try { host.replaceChildren(buildForm(path, node, nodeIssues)); }
  finally { S.rebuilding = false; }
  if (keep) {
    const input = host.querySelector(`[data-key="${CSS.escape(keep.key)}"]`);
    if (input) {
      if (keep.edited) { input.value = keep.value; input.classList.add('edited'); }
      input.focus();
      try { input.setSelectionRange(keep.start, keep.end); } catch (_) { /* not a text input */ }
    }
  }
}

function buildForm(path, node, nodeIssues) {
  if (path === null || path === undefined) return el('div', { class: 'empty', text: 'Select a node in the model tree.' });
  const treeNode = findTreeNode(path) || { path, label: String(path), kind: '' };
  const form = el('div', { class: 'form' },
    el('div', { class: 'title' }, el('span', { text: treeNode.label }), el('span', { class: 'grow' }),
       el('span', { class: 'hint', text: treeNode.kind || '' })),
    el('div', { class: 'actions' }, el('button', {
      text: 'Actions ▾', title: 'The context menu of this node (as a right click in the model tree)',
      onclick: (e) => { const r = e.currentTarget.getBoundingClientRect(); openNodeMenu(r.left, r.bottom + 2, path); } })));
  if (nodeIssues.length) {
    form.append(el('div', { class: 'issues' }, nodeIssues.map((i) =>
      el('div', { class: i.severity }, el('b', { text: `${cap(i.severity)}: ` }), i.message))));
  }
  if (node === undefined) form.append(el('div', { class: 'hint', text: 'No editable settings for this node.' }));
  else if (Array.isArray(node) && Array.isArray(path) && path[0] === 'parameters') {
    for (const p of node) {
      form.append(el('fieldset', {}, el('legend', { text: String(p.name) }), dictGrid(['parameter', p.name], p, '', p)));
    }
    if (!node.length) form.append(el('div', { class: 'hint', text: 'No parameters.' }));
  }
  else if (Array.isArray(node)) form.append(listEditor(path, node, '', node));
  else if (isPlainObject(node)) form.append(dictGrid(path, node, '', node));
  else form.append(el('div', { class: 'grid' }, fieldRow(path, 'value', node, node, 'value')));
  if (isPlainObject(node) && node.type && !S.describe) {
    form.append(el('p', { class: 'hint', text: 'Only stored values are shown (no describe info).' }));
  }
  return form;
}

/* A dict's keys: scalars and scalar lists as rows, nested dicts as fieldsets, lists of named objects at the node's top
   level are tree children (counted, not edited), other lists of dicts as item fieldsets. Keys sent to `set` are
   dotted from the node: 'params.width', 'bands.0.size'. */
function dictGrid(path, dict, prefix, node) {
  const grid = el('div', { class: 'grid' });
  const entries = Object.entries(dict);
  if (!entries.length) grid.append(el('div', { class: 'hint full', text: '(empty)' }));
  for (const [key, value] of entries) {
    const full = prefix ? `${prefix}.${key}` : key;
    if (key.includes('.')) {   // dotted keys are the set protocol's separator: refuse loudly, never send a wrong key
      grid.append(el('label', { text: key }), el('div', { class: 'field msg', text: 'key holds a dot: not editable here' }));
    } else if (isPlainObject(value) && '$array' in value) {   // jsonify array reference: bytes at /array/<id>
      grid.append(el('label', { text: key }),
                  el('div', { class: 'hint field', text: `array [${value.shape}] ${value.dtype}` }));
    } else if (isPlainObject(value)) {
      grid.append(el('fieldset', { class: 'full' }, el('legend', { text: key }), dictGrid(path, value, full, node)));
    } else if (Array.isArray(value) && value.some((v) => !isScalar(v))) {
      if (!prefix && value.every((v) => isPlainObject(v) && 'name' in v)) {
        grid.append(el('label', { text: key }),
                    el('div', { class: 'hint field', text: `${value.length} item${value.length === 1 ? '' : 's'} (model tree)` }));
      } else {
        grid.append(el('fieldset', { class: 'full' }, el('legend', { text: key }), listEditor(path, value, full, node)));
      }
    } else {
      grid.append(...fieldRow(path, full, value, node, key));
    }
  }
  return grid;
}

function listEditor(path, list, prefix, node) {
  const box = el('div');
  if (!list.length) box.append(el('div', { class: 'hint', text: '(empty)' }));
  list.forEach((item, index) => {
    const full = prefix ? `${prefix}.${index}` : String(index);
    if (isPlainObject(item)) {
      box.append(el('fieldset', {}, el('legend', { text: item.name !== undefined ? String(item.name) : `#${index}` }),
                    dictGrid(path, item, full, node)));
    } else {
      box.append(el('div', { class: 'grid' }, fieldRow(path, full, item, node, `#${index}`)));
    }
  });
  return box;
}

/* One editable value -> [label, field]. Commit on Enter / blur through `set` (`rename` for the node's own name). */
function fieldRow(path, key, value, node, labelText) {
  const info = key.includes('.') ? {} : paramInfo(node, key);
  const label = el('label', { text: labelText + (info.unit ? ` [${info.unit}]` : ''), title: info.tip || key });
  const field = el('div', { class: 'field' });
  const error = S.fieldErrors[key];
  let input;
  if (typeof value === 'boolean') {
    input = el('input', { type: 'checkbox', dataset: { key } });
    input.checked = value;
    input.addEventListener('change', () => commit(path, key, input.checked, input, field));
  } else if (Array.isArray(info.choices) && info.choices.length && isScalar(value)) {
    input = el('select', { dataset: { key } });
    const choices = info.choices.map((c) => (Array.isArray(c) ? c : isPlainObject(c) ? [c.value, c.label ?? c.value] : [c, c]));
    if (!choices.some(([v]) => v === value)) choices.unshift([value, `${value} (not a choice)`]);
    for (const [v, text] of choices) {
      const option = el('option', { text: String(text) });
      option.value = JSON.stringify(v);
      option.selected = v === value;
      input.append(option);
    }
    input.addEventListener('change', () => commit(path, key, JSON.parse(input.value), input, field));
  } else {
    const multiline = typeof value === 'string' && (value.includes('\n') || key === 'description');
    const text = Array.isArray(value) ? JSON.stringify(value) : value === null ? '' : String(value);
    input = el(multiline ? 'textarea' : 'input', { dataset: { key, orig: text },
                                                   placeholder: value === null ? 'none' : null, rows: multiline ? 3 : null });
    if (!multiline) input.type = 'text';
    input.value = text;
    input.addEventListener('input', () => input.classList.toggle('edited', input.value !== input.dataset.orig));
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && (!multiline || e.ctrlKey || e.metaKey)) { e.preventDefault(); input.blur(); }
      else if (e.key === 'Escape') {
        input.value = input.dataset.orig;
        input.classList.remove('edited', 'bad');
        delete S.fieldErrors[key];
        const msg = field.querySelector('.msg'); if (msg) msg.remove();
      }
    });
    input.addEventListener('blur', () => {
      if (S.rebuilding || !input.classList.contains('edited')) return;
      commit(path, key, parseValue(input.value, value), input, field);
    });
  }
  if (error) input.classList.add('bad');
  if (info.tip) input.title = info.tip;
  field.append(input);
  if (error) field.append(el('div', { class: 'msg', text: error }));
  return [label, field];
}

/* Text -> JSON value for `set`. Typing is light on purpose: the server parses expressions and refuses bad values. */
function parseValue(text, original) {
  const t = text.trim();
  if (typeof original === 'string') return text;
  if (Array.isArray(original)) { try { return JSON.parse(t); } catch (_) { return text; } }
  if (t === '' && original === null) return null;
  if (NUMBER_RE.test(t)) return Number(t);
  if (t === 'true' || t === 'false') return t === 'true';
  return text;    // an expression or a word: the server decides
}

async function commit(path, key, value, input, field) {
  const rename = key === 'name' && pathKey(path) !== pathKey(['model']);   // set refuses 'name' (references follow)
  const reply = rename ? await commandReply('rename', { path, name: value }) : await commandReply('set', { path, key, value });
  if (!reply) return;
  const old = field.querySelector('.msg');
  if (old) old.remove();
  if (!reply.ok) {
    S.fieldErrors[key] = String(reply.error);
    input.classList.add('bad');
    field.append(el('div', { class: 'msg', text: String(reply.error) }));
    notice(`${key}: ${reply.error}`, true);
    return;
  }
  delete S.fieldErrors[key];
  input.classList.remove('edited', 'bad');
  if ('orig' in input.dataset) input.dataset.orig = input.value;
  refresh();
}

/* ============================================================================================ issues / status bar */
const issuesHost = el('div', { class: 'issuelist' });
function renderIssues(state) {
  const issues = state.issues || [];
  setBadge('issues', issues.length || '');
  issuesHost.replaceChildren(...(issues.length ? issues.map((i) => {
    const node = findTreeNode(i.path);
    return el('div', { onclick: () => select(i.path) },
      el('span', { class: `dot ${i.severity}` }),
      el('span', { class: 'where', text: node ? node.label : (Array.isArray(i.path) ? i.path.join(' / ') : String(i.path)) }),
      el('span', { text: i.message }));
  }) : [el('div', { class: 'empty', text: 'No validation issues.' })]));
}

function renderStatus() {
  $('dirty').textContent = S.dirty.dirty ? 'modified' : '';
  $('filePath').textContent = S.dirty.path || '(unsaved)';
  const r = (S.state && S.state.run) || {};
  $('runState').textContent = r.running ? (r.paused ? 'paused' : 'running') : r.built ? 'built' : '';
  document.title = `${S.dirty.dirty ? '* ' : ''}${baseName(S.dirty.path) || 'untitled'} – open_sol`;
}

let noticeTimer = 0;
function notice(text, bad) {
  const n = $('notice');
  if (!n) return;
  n.textContent = text;
  n.style.color = bad ? 'var(--error)' : '';
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { n.textContent = ''; }, bad ? 15000 : 6000);
}

/* ===================================================================================== log / progress (bottom) */
const LOG_MAX = 2000;
const logEl = el('pre', { class: 'log' });
let logCount = 0;
function logLine(level, message) {
  const scroller = logEl.parentElement;
  const atBottom = !scroller || scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 4;
  logEl.append(el('div', { class: String(level || 'info').toLowerCase() },
    el('span', { class: 'time', text: timeStamp() + ' ' }), String(message)));
  while (logEl.childElementCount > LOG_MAX) logEl.firstChild.remove();
  logCount++;
  setBadge('log', logCount);
  if (scroller && atBottom) scroller.scrollTop = scroller.scrollHeight;
}

/* progress payloads are not fixed yet: a fraction from fraction / progress / value+total, a text from text / message /
   stage, everything listed in the Progress panel */
const progressInfo = el('dl', { class: 'kv' });
function showProgress(p) {
  S.progress = p;
  let fraction = p.fraction ?? p.progress;
  if (fraction === undefined && typeof p.value === 'number' && typeof p.total === 'number' && p.total > 0) fraction = p.value / p.total;
  const bar = $('progBar');
  bar.hidden = typeof fraction !== 'number';
  if (typeof fraction === 'number') bar.value = Math.max(0, Math.min(1, fraction));
  const stage = Array.isArray(p.stages) && p.stages.length > 1 ? p.stages[p.stage_index ?? 0] : '';
  const parts = [stage, p.text ?? p.message ?? ''];
  if (typeof fraction === 'number') parts.push(`${(fraction * 100).toFixed(0)}%`);
  let eta = p.eta;
  if (eta === undefined && typeof fraction === 'number' && fraction > 0.01 && typeof p.wall_elapsed === 'number') {
    eta = p.wall_elapsed * (1 - fraction) / fraction;
  }
  if (eta !== undefined && eta !== null) parts.push(`ETA ${typeof eta === 'number' ? fmtDuration(eta) : eta}`);
  $('progText').textContent = parts.filter(Boolean).join('  ');
  renderProgressInfo();
}
function renderProgressInfo() {
  const rows = [];
  for (const [title, obj] of [['progress', S.progress], ['memory', S.memory]]) {
    for (const [k, v] of Object.entries(obj || {})) {
      rows.push(el('dt', { text: `${title}.${k}` }), el('dd', { class: 'num', text: isScalar(v) ? String(v) : JSON.stringify(v) }));
    }
  }
  progressInfo.replaceChildren(...(rows.length ? rows : [el('dt', { text: 'No progress yet.' })]));
}
function showMemory(m) {
  S.memory = m;
  let text = m.text || '';
  if (!text && typeof m.device_total === 'number' && typeof m.device_free === 'number') {
    text = `${m.kind === 'cpu' ? 'RAM' : 'GPU'} ${fmtBytes(m.device_total - m.device_free)} / ${fmtBytes(m.device_total)}`;
    if (m.pool_used) text += ` (pool ${fmtBytes(m.pool_used)})`;
  }
  $('memory').textContent = text;
  renderProgressInfo();
}
function showDevice(d) {
  $('device').textContent = d.name ? `${d.kind === 'cpu' ? 'CPU' : 'GPU'}: ${d.name}` : '';
}

/* ================================================================================================ server events */
/* built-in reactions; every event is then emitted to OS.on listeners */
const EVENT_HANDLERS = {
  // a selection change comes as section 'selection' (carrying selected) without a new version
  document: (d) => { if (!S.state || d.section === 'selection' || d.version !== S.state.version) refresh(); },
  notice: (d) => { notice(d.text); logLine('info', d.text); },
  issues: () => refresh(),
  undo_state: (d) => {
    S.undo = { can_undo: !!d.can_undo, can_redo: !!d.can_redo, undo_text: d.undo_text || '', redo_text: d.redo_text || '' };
    renderToolbar();
  },
  run_state: (d) => {
    if (S.state) { S.state.run = { ...(S.state.run || {}), ...d }; renderToolbar(); renderStatus(); }
  },
  device: (d) => showDevice(d || {}),
  live_results: () => {},           // results.js draws them (OS.on('live_results'))
  sweep_step: () => {},
  sweep_value_done: (d) => logLine('info', `Sweep value done${d.value !== undefined ? ': ' + JSON.stringify(d.value) : ''}.`),
  dirty: (d) => { S.dirty = { dirty: !!d.dirty, path: d.path || '' }; renderStatus(); },
  built: () => { logLine('info', 'Build finished.'); refresh(); },
  build_failed: (d) => {
    showError(d.out_of_memory ? 'Build failed: out of memory' : 'Build failed', d.error, d.traceback);
    refresh();
  },
  progress: (d) => showProgress(d || {}),
  log: (d) => logLine(d.level, d.message),
  study_started: () => { logLine('info', 'Study started.'); refresh(); },
  study_finished: () => { logLine('info', 'Study finished.'); $('progBar').hidden = true; refresh(); },
  study_failed: (d) => {
    showError(d.out_of_memory ? 'Study failed: out of memory' : 'Study failed', d.error, d.traceback);
    $('progBar').hidden = true;
    refresh();
  },
  live_frame: (d) => liveFrame(d),
  memory: (d) => showMemory(d || {}),
  error: (d) => showError('Server error', d.message, d.traceback),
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
  };
  src.onerror = () => {
    // EventSource's own retry gives up after some errors: close and retry ourselves with backoff
    src.close();
    if (source !== src) return;
    source = null;
    setConn(false, `disconnected, retry in ${(backoff / 1000).toFixed(1)} s`);
    setTimeout(connect, backoff);
    backoff = Math.min(backoff * 2, 10000);
  };
  for (const type of sseTypes) listenSSE(src, type);
}

/* ============================================================================ live frame: heatmap panel */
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
    table.catch(() => COLORMAPS.delete(name));   // retried by the next frame
    COLORMAPS.set(name, table);
  }
  return COLORMAPS.get(name);
}
const DTYPES = { float32: Float32Array, f4: Float32Array, float64: Float64Array, f8: Float64Array };

const heatCanvas = el('canvas', { class: 'heat' });
const heatEmpty = el('div', { class: 'empty', text: 'No live frame yet: pick a live field above, then compute.' });
const heatTitle = el('div', { class: 'viewtitle' });
const heatReadout = el('div', { class: 'readout num' });
let frame = null;                 // {values, nx, ny, meta, vmin, vmax, image}
let frameBusy = false, framePending = null;
let plotRect = null;              // CSS px rectangle of the drawn map (readout)

/* newest frame wins: while one is fetched, later ones replace the pending one */
function liveFrame(d) {
  if (frameBusy) { framePending = d; return; }
  frameBusy = true;
  fetchFrame(d).catch((e) => showError('Live frame failed', e.message, e.traceback)).finally(() => {
    frameBusy = false;
    if (framePending) { const next = framePending; framePending = null; liveFrame(next); }
  });
}

async function fetchFrame(d) {
  const dtype = String(d.dtype || '').replace(/^[<=|]/, '');
  const Typed = DTYPES[dtype];
  if (!Typed) throw new Error(`unsupported dtype ${d.dtype} (float32 / float64 little-endian only)`);
  const shape = (d.shape || []).map(Number);
  if (shape.length < 1 || shape.length > 2) throw new Error(`unsupported shape [${shape}] (1D or 2D (nx, ny) only)`);
  const buffer = await getBinary(`/array/${encodeURIComponent(d.id)}`);
  const count = shape.reduce((a, b) => a * b, 1);
  if (buffer.byteLength !== count * Typed.BYTES_PER_ELEMENT) {
    throw new Error(`array ${d.id}: ${buffer.byteLength} bytes for shape [${shape}] ${dtype}`);
  }
  const values = new Typed(buffer);
  const nx = shape[0], ny = shape.length > 1 ? shape[1] : 1;
  const meta = d.meta || {};
  const cmap = meta.info && meta.info.cmap;   // the field's own colormap (FieldInfo.cmap), as the Qt canvas
  if (!cmap) throw new Error('live frame without meta.info.cmap');
  const lut = await colormapTable(cmap);
  let vmin = meta.vmin, vmax = meta.vmax;
  if (typeof vmin !== 'number' || typeof vmax !== 'number') {
    let lo = Infinity, hi = -Infinity;
    for (let k = 0; k < values.length; k++) { const v = values[k]; if (v < lo) lo = v; if (v > hi) hi = v; }  // NaN fails both
    if (meta.symmetric) { const m = Math.max(Math.abs(lo), Math.abs(hi)); lo = -m; hi = m; }
    if (typeof vmin !== 'number') vmin = lo;
    if (typeof vmax !== 'number') vmax = hi;
  }
  if (!Number.isFinite(vmin) || !Number.isFinite(vmax)) { vmin = 0; vmax = 1; }  // all NaN / inf
  if (vmax === vmin) vmax = vmin + (Math.abs(vmin) || 1) * 1e-6;
  frame = { values, nx, ny, meta, vmin, vmax, lut, image: frameImage(values, nx, ny, vmin, vmax, lut) };
  heatEmpty.hidden = true;
  heatTitle.textContent = [meta.label ?? meta.name ?? meta.quantity ?? '', meta.unit ? `[${meta.unit}]` : '',
                           meta.time !== undefined ? `t = ${fmtNumber(meta.time)}` : '',
                           meta.step !== undefined ? `step ${meta.step}` : ''].filter(Boolean).join('  ');
  drawFrame();
}

/* (nx, ny) array, i along x, C order (index i * ny + j) -> nx x ny image with y up; NaN transparent */
function frameImage(values, nx, ny, vmin, vmax, LUT) {
  const canvas = document.createElement('canvas');
  canvas.width = nx; canvas.height = ny;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(nx, ny);
  const px = img.data, scale = 255 / (vmax - vmin);
  for (let row = 0; row < ny; row++) {
    const j = ny - 1 - row;
    for (let i = 0; i < nx; i++) {
      const v = values[i * ny + j];
      const o = 4 * (row * nx + i);
      if (v !== v) { px[o + 3] = 0; continue; }
      const k = Math.max(0, Math.min(255, Math.round((v - vmin) * scale))) * 3;
      px[o] = LUT[k]; px[o + 1] = LUT[k + 1]; px[o + 2] = LUT[k + 2]; px[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

function drawFrame() {
  const canvas = heatCanvas;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;     // hidden tab: redrawn by the ResizeObserver when shown
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  plotRect = null;
  if (!frame) return;
  const css = getComputedStyle(document.documentElement);
  const ink = css.getPropertyValue('--ink-2').trim() || '#888';
  const rule = css.getPropertyValue('--rule').trim() || '#888';
  const pad = 14, top = 26, barW = 14, barGap = 12, tickW = 64;
  const availW = w - 2 * pad - barGap - barW - tickW, availH = h - top - pad;
  if (availW < 20 || availH < 20) return;
  // aspect from meta.extent [x0, x1, y0, y1] when given, else square cells
  const ext = frame.meta.extent;
  const aspect = Array.isArray(ext) && ext.length === 4 && ext[3] !== ext[2] && ext[1] !== ext[0]
    ? Math.abs((ext[1] - ext[0]) / (ext[3] - ext[2])) : frame.nx / frame.ny;
  let pw = availW, ph = pw / aspect;
  if (ph > availH) { ph = availH; pw = ph * aspect; }
  if (frame.ny === 1) ph = Math.min(availH, 40);
  const x0 = pad + (availW - pw) / 2, y0 = top + (availH - ph) / 2;
  plotRect = { x: x0, y: y0, w: pw, h: ph };
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(frame.image, x0, y0, pw, ph);
  ctx.strokeStyle = rule; ctx.lineWidth = 1;
  ctx.strokeRect(x0 - 0.5, y0 - 0.5, pw + 1, ph + 1);
  // colour bar with 5 ticks
  const bx = x0 + pw + barGap, by = y0, bh = Math.max(ph, 60);
  const LUT = frame.lut;
  for (let k = 0; k < 256; k++) {
    ctx.fillStyle = `rgb(${LUT[3 * k]},${LUT[3 * k + 1]},${LUT[3 * k + 2]})`;
    ctx.fillRect(bx, by + bh * (1 - (k + 1) / 256), barW, bh / 256 + 0.6);
  }
  ctx.strokeRect(bx - 0.5, by - 0.5, barW + 1, bh + 1);
  ctx.fillStyle = ink;
  ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  for (let t = 0; t <= 4; t++) {
    const v = frame.vmin + (frame.vmax - frame.vmin) * t / 4, y = by + bh * (1 - t / 4);
    ctx.fillRect(bx + barW, y - 0.5, 4, 1);
    ctx.fillText(fmtNumber(v), bx + barW + 6, y);
  }
}

/* the worker streams live frames only after set_live_field {physics, component}: the panel bar picks them
   (component as free text: STUB until the server lists each physics' live components) */
const livePhysics = el('select', { title: 'Physics streamed while a study runs' });
const liveComponent = el('input', { type: 'text', placeholder: 'component (e.g. Ez)', title: 'Field component streamed' });
function setLiveField() {
  const physics = livePhysics.value, component = liveComponent.value.trim();
  if (!physics || !component) { notice('Live field: choose a physics and a component.', true); return; }
  localStorage.setItem(`open_sol.live.${physics}`, component);
  run('set_live_field', { physics, component });
}
function updateLiveChoices(state) {
  const names = ((state.spec && state.spec.physics) || []).map((p) => p.name);
  const now = [...livePhysics.options].map((o) => o.value);
  if (JSON.stringify(names) === JSON.stringify(now)) return;
  const keep = livePhysics.value;
  livePhysics.replaceChildren(...names.map((n) => el('option', { text: n })));
  if (names.includes(keep)) livePhysics.value = keep;
  liveComponent.value = localStorage.getItem(`open_sol.live.${livePhysics.value}`) || '';
}

function mountHeatmap(host) {
  host.classList.add('live');
  livePhysics.addEventListener('change', () => { liveComponent.value = localStorage.getItem(`open_sol.live.${livePhysics.value}`) || ''; });
  liveComponent.addEventListener('keydown', (e) => { if (e.key === 'Enter') setLiveField(); });
  const view = el('div', { class: 'view' }, heatCanvas, heatEmpty, heatTitle, heatReadout);
  host.append(el('div', { class: 'panelbar' }, el('span', { class: 'hint', text: 'Live field' }), livePhysics, liveComponent,
                 el('button', { text: 'Stream', onclick: setLiveField })), view);
  host = view;
  heatCanvas.addEventListener('mousemove', (e) => {
    if (!frame || !plotRect) { heatReadout.textContent = ''; return; }
    const r = heatCanvas.getBoundingClientRect();
    const fx = (e.clientX - r.left - plotRect.x) / plotRect.w, fy = (e.clientY - r.top - plotRect.y) / plotRect.h;
    if (fx < 0 || fx >= 1 || fy < 0 || fy >= 1) { heatReadout.textContent = ''; return; }
    const i = Math.floor(fx * frame.nx), j = frame.ny - 1 - Math.floor(fy * frame.ny);
    heatReadout.textContent = `i ${i}  j ${j}  value ${fmtNumber(frame.values[i * frame.ny + j])}`;
  });
  heatCanvas.addEventListener('mouseleave', () => { heatReadout.textContent = ''; });
  new ResizeObserver(() => drawFrame()).observe(host);
  on('theme', drawFrame);
}

/* ======================================================================================= modal: file browser */
let modalCancel = null;   // the open dialog's cancel callback (OS.fileDialog resolves null), run once by closeModal
function closeModal() {
  $('modal').hidden = true; $('dialog').replaceChildren();
  const cancel = modalCancel;
  modalCancel = null;
  if (cancel) cancel();
}

/* listing shapes tolerated until the server fixes one: {dir, parent, entries: [{name, is_dir | kind, path, size}]} */
function normListing(r, asked) {
  const raw = r.entries || r.files || r.items || [];
  return {
    dir: r.dir ?? r.path ?? asked,
    parent: r.parent ?? null,
    entries: raw.map((e) => (typeof e === 'string'
      ? { name: e.replace(/\/$/, ''), isDir: e.endsWith('/'), path: null }
      : { name: e.name, isDir: !!(e.is_dir ?? e.dir ?? ['dir', 'directory', 'folder'].includes(e.kind ?? e.type)),
          path: e.path ?? null, size: e.size })),
  };
}

function openFileDialog({ mode, title, initialName = '', onPick, onCancel = null, startDir = null, filter = null }) {
  const saving = mode === 'save';
  const suffixes = Array.isArray(filter) && filter.length ? filter.map((x) => String(x).toLowerCase()) : null;
  let listing = null, chosen = null;
  const dirInput = el('input', { type: 'text' });
  const list = el('div', { class: 'list' });
  const err = el('div', { class: 'err', hidden: true });
  const nameInput = el('input', { type: 'text', placeholder: 'file name' });
  nameInput.value = initialName;
  const fail = (text) => { err.textContent = text; err.hidden = false; };

  const go = async (dir) => {
    err.hidden = true;
    try { listing = normListing(await getJSON(`/api/files?dir=${encodeURIComponent(dir ?? '')}`), dir); }
    catch (e) { fail(e.message); return; }
    localStorage.setItem('open_sol.lastDir', listing.dir || '');
    dirInput.value = listing.dir || '';
    chosen = null;
    const entries = [...listing.entries].filter((e) => e.isDir || !suffixes
                                                || suffixes.some((x) => e.name.toLowerCase().endsWith(x)))
      .sort((a, b) => (b.isDir - a.isDir) || a.name.localeCompare(b.name));
    list.replaceChildren(...(entries.length ? entries.map((e) => {
      const full = e.path ?? joinPath(listing.dir, e.name);
      const row = el('div', { class: 'entry' }, el('span', { text: (e.isDir ? '\u{1F4C1} ' : '') + e.name }),
        el('span', { class: 'meta num', text: !e.isDir && e.size !== undefined ? fmtBytes(e.size) : '' }));
      row.onclick = () => {
        if (e.isDir) { go(full); return; }
        list.querySelectorAll('.sel').forEach((n) => n.classList.remove('sel'));
        row.classList.add('sel'); chosen = full; nameInput.value = e.name;
      };
      row.ondblclick = () => { if (!e.isDir) { chosen = full; finish(); } };
      return row;
    }) : [el('div', { class: 'empty', text: '(empty folder)' })]));
  };
  const finish = () => {
    let file = chosen;
    const typed = nameInput.value.trim();
    if (saving || (typed && (!chosen || baseName(chosen) !== typed))) {
      if (!typed) { fail('Give a file name.'); return; }
      file = /^([a-zA-Z]:)?[\\/]/.test(typed) ? typed : joinPath(listing ? listing.dir : '', typed);
    }
    if (!file) { fail('Choose a file.'); return; }
    if (saving && listing && listing.entries.some((e) => !e.isDir && e.name === baseName(file))
        && !confirm(`${baseName(file)} exists. Replace it?`)) return;
    modalCancel = null;   // a pick, not a cancel
    closeModal();
    onPick(file);
  };
  nameInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') finish(); });
  dirInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') go(dirInput.value); });
  const up = el('button', { text: 'Up', onclick: () => go(listing && listing.parent !== null ? listing.parent : dirName(dirInput.value)) });

  $('dialog').replaceChildren(
    el('header', {}, el('span', { text: title }), el('span', { class: 'grow' }), el('button', { text: 'Close', onclick: closeModal })),
    el('div', { class: 'path' }, up, dirInput),
    list, err,
    el('footer', {}, el('span', { text: 'File' }), nameInput, el('button', { text: 'Cancel', onclick: closeModal }),
       el('button', { class: 'primary', text: saving ? 'Save' : 'Open', onclick: finish })));
  $('modal').hidden = false;
  modalCancel = onCancel;
  go(startDir ?? (S.dirty.path ? dirName(S.dirty.path) : (localStorage.getItem('open_sol.lastDir') || '')));
  (saving ? nameInput : dirInput).focus();
}

/* OS.fileDialog({mode: 'open' | 'save', title, kind, initialName, filter, startDir}) -> Promise<path | null>: the
   server-side file browser (paths are the server's). The start folder is startDir, else GET /api/start_dir?kind=
   (app_settings.start_directory: the model's folder, else the last folder of this kind); a pick is remembered for
   `kind` (POST /api/start_dir). kind: an app_settings DIRECTORY_KINDS entry ('model', 'run', 'export', 'import').
   filter: file suffixes shown (['.csv', '.txt']; folders always). null when cancelled. Save mode asks before
   replacing an existing file. */
async function fileDialog({ mode = 'open', title = '', kind = 'model', initialName = '', filter = null,
                            startDir = null } = {}) {
  if (mode !== 'open' && mode !== 'save') throw new Error(`OS.fileDialog: mode must be 'open' or 'save', got ${mode}`);
  if (startDir === null) startDir = (await getJSON(`/api/start_dir?kind=${encodeURIComponent(kind)}`)).directory;
  const path = await new Promise((resolve) => {
    if (!$('modal').hidden) closeModal();   // one modal at a time: an open one is cancelled
    openFileDialog({ mode, title: title || (mode === 'save' ? 'Save file' : 'Open file'), initialName, filter,
                     startDir, onPick: resolve, onCancel: () => resolve(null) });
  });
  if (path !== null) {
    postJSON('/api/start_dir', { path, kind }).catch((e) => showError('File dialog folder not remembered', e.message, e.traceback));
  }
  return path;
}

/* ==================================================================================== modal: template picker */
/* list_templates: [{key, label, summary, builtin}]; list_examples: [{file (below examples/), folder, title, summary,
   physics, dimensions, error}] (model_view.templates / examples) */
/* Examples come as the menu tree of GET /api/examples ({children: menu / example / separator nodes}): flattened to
   its example entries, group = the menu labels above them. */
function flattenExampleTree(nodes, labels = [], out = []) {
  for (const node of nodes || []) {
    if (node.kind === 'menu') flattenExampleTree(node.children, [...labels, node.label], out);
    else if (node.kind === 'example') out.push({ ...node, group: labels.join(' / ') });
  }
  return out;
}

function normItems(result) {
  const raw = Array.isArray(result) ? result
    : result && Array.isArray(result.children) ? flattenExampleTree(result.children)
      : (result && (result.templates || result.examples || result.items)) || [];
  return raw.map((x) => (typeof x === 'string' ? { name: x, label: x, description: '', group: '' } : {
    name: x.key ?? x.name ?? x.id, label: x.label ?? x.title ?? x.name ?? x.key,
    description: x.error ? `unreadable: ${x.error}` : (x.summary ?? x.description ?? ''),
    group: x.group ?? x.folder ?? x.category ?? '', file: x.file ?? x.path ?? null,
  }));
}

async function openTemplatePicker() {
  const [templates, examples] = await Promise.all([commandReply('list_templates'), commandReply('list_examples')]);
  const sections = [];
  for (const [title, reply, pick] of [
    ['Templates', templates, (it) => flushed('new', { template: it.name })],
    ['Examples', examples, (it) => flushed('open_example', { file: it.file })],   // an untitled copy of the example
  ]) {
    if (!reply) continue;
    sections.push(reply.ok ? { title, items: normItems(reply.result), pick } : { title, error: reply.error });
  }
  const search = el('input', { type: 'text', placeholder: 'Filter' });
  const list = el('div', { class: 'list' });
  const draw = () => {
    const q = search.value.trim().toLowerCase();
    const rows = [];
    for (const s of sections) {
      rows.push(el('div', { class: 'group', text: s.title }));
      if (s.error) { rows.push(el('div', { class: 'err', text: s.error })); continue; }
      let group = null;
      for (const it of s.items) {
        if (q && !`${it.label} ${it.description} ${it.group}`.toLowerCase().includes(q)) continue;
        if (it.group && it.group !== group) { group = it.group; rows.push(el('div', { class: 'group', text: `${s.title} / ${group}` })); }
        rows.push(el('div', { class: 'entry', onclick: () => { closeModal(); s.pick(it); } },
          el('div', {}, el('div', { text: it.label }), it.description ? el('div', { class: 'desc', text: it.description }) : null)));
      }
    }
    list.replaceChildren(...rows);
  };
  search.addEventListener('input', draw);
  $('dialog').replaceChildren(
    el('header', {}, el('span', { text: 'New model' }), el('span', { class: 'grow' }), el('button', { text: 'Close', onclick: closeModal })),
    el('div', { class: 'path' }, search), list);
  draw();
  $('modal').hidden = false;
  search.focus();
}

/* =============================================================================== layout: splitters, theme */
function wireSplitters() {
  for (const split of document.querySelectorAll('.split')) {
    const name = split.dataset.var;
    const saved = localStorage.getItem(`open_sol.${name}`);
    if (saved) document.documentElement.style.setProperty(name, saved);
    const horizontal = split.classList.contains('h');
    split.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      split.setPointerCapture(e.pointerId);
      split.classList.add('dragging');
      const pane = split.previousElementSibling;   // the pane left of a vertical splitter
      const move = (ev) => {
        let size = horizontal ? $('area-bottom').getBoundingClientRect().bottom - ev.clientY
                              : ev.clientX - pane.getBoundingClientRect().left;
        size = Math.max(80, Math.min(size, horizontal ? innerHeight - 200 : innerWidth - 300));
        document.documentElement.style.setProperty(name, `${size}px`);
      };
      const up = () => {
        split.classList.remove('dragging');
        split.removeEventListener('pointermove', move);
        localStorage.setItem(`open_sol.${name}`, getComputedStyle(document.documentElement).getPropertyValue(name).trim());
      };
      split.addEventListener('pointermove', move);
      split.addEventListener('pointerup', up, { once: true });
    });
  }
}

const THEMES = ['auto', 'light', 'dark'];
const darkQuery = matchMedia('(prefers-color-scheme: dark)');
function resolvedTheme() {
  const set = document.documentElement.dataset.theme;
  return set === 'light' || set === 'dark' ? set : darkQuery.matches ? 'dark' : 'light';
}
function applyTheme(theme) {
  if (theme === 'auto') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  $('btnTheme').textContent = `Theme: ${theme}`;
  localStorage.setItem('open_sol.theme', theme);
  emit('theme', resolvedTheme());
}

/* ===================================================================================================== window.OS */
const OS = window.OS = {
  api: getJSON,
  apiBinary: getBinary,
  post: postJSON,
  async command(op, args = {}) {
    const reply = await commandReply(op, args);
    if (!reply) throw new Error(`command ${op} failed (see the error banner)`);
    if (!reply.ok) { refused(op, reply.error); throw new Error(String(reply.error)); }
    refresh();
    return reply.result;
  },
  on,
  emit,   // local events between panels (OS.on listeners; never sent to the server)
  get state() { return S.state; },
  get selected() { return S.state ? S.state.selected : null; },
  registerPanel,
  formRenderer: null,
  showError: (message, traceback) => showError('Error', message, traceback),
  notice: (text, bad) => { notice(text, bad); logLine(bad ? 'warning' : 'info', text); },
  showPanel: (id) => {
    if (!panels.has(id)) throw new Error(`OS.showPanel: no panel '${id}'`);
    showPanel(id);
  },
  flushEdits: null,
  theme: resolvedTheme,
  refresh,
  genericForm,
  nodeMenu: openNodeMenu,
  fileDialog,
  emit,          // OS.emit(type, data): a front-end event to the OS.on listeners (e.g. 'field_cut_requested')
  colormap: colormapTable,
  start,
};

/* built-in panels: registered like plugin panels */
registerPanel('settings', { title: 'Settings', area: 'middle', order: 0,
  mount: (host) => { host.classList.add('scroll'); host.append(settingsHost); if (S.state) renderSettings(S.state); },
  update: renderSettings });
registerPanel('live', { title: 'Live', area: 'right', order: 0, mount: mountHeatmap, update: updateLiveChoices });
registerPanel('log', { title: 'Messages', area: 'bottom', order: 0,
  mount: (host) => {
    host.classList.add('scroll');
    host.append(el('div', { class: 'panelbar' }, el('button', { text: 'Clear', onclick: () => {
      logEl.replaceChildren(); logCount = 0; setBadge('log', '');
    } })), logEl);
  } });
registerPanel('issues', { title: 'Validation', area: 'bottom', order: 10,
  mount: (host) => { host.classList.add('scroll'); host.append(issuesHost); }, update: renderIssues });
registerPanel('progress', { title: 'Progress', area: 'bottom', order: 20,
  mount: (host) => { host.classList.add('scroll'); host.append(progressInfo); renderProgressInfo(); } });

/* ========================================================================================================= start */
function start() {
  if (S.started) throw new Error('OS.start() called twice');
  S.started = true;
  // mount every panel registered so far, in order per area
  for (const panel of [...panels.values()].sort((a, b) => a.order - b.order)) placePanel(panel);
  wireToolbar();
  wireSplitters();
  $('modal').addEventListener('pointerdown', (e) => { if (e.target === $('modal')) closeModal(); });
  document.addEventListener('pointerdown', (e) => { if (menuEl && !menuEl.contains(e.target)) closeMenu(); });
  $('btnTheme').onclick = () => {
    const now = localStorage.getItem('open_sol.theme') || 'auto';
    applyTheme(THEMES[(THEMES.indexOf(now) + 1) % THEMES.length]);
  };
  darkQuery.addEventListener('change', () => emit('theme', resolvedTheme()));
  applyTheme(localStorage.getItem('open_sol.theme') || 'auto');
  connect();          // onopen refetches the state
  loadDescribe();
}
