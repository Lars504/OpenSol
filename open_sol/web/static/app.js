/* open_sol web GUI: a thin view over the Python server (open_sol/web). Every decision (validation, expressions,
   estimates, undo) is the server's: this page sends commands (POST /api/command) and redraws from GET /api/state
   whenever an /events message says the document changed. Self-contained: no external scripts, fonts or CDNs. */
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
const timeStamp = () => new Date().toTimeString().slice(0, 8);

/* ======================================================================================== app state (view only) */
const S = {
  state: null,            // last GET /api/state
  describe: null,         // GET /api/describe (optional: tips / choices only)
  expanded: new Set(),    // pathKeys of expanded tree nodes
  collapsed: new Set(),   // pathKeys the user collapsed (default: expanded)
  fieldErrors: {},        // key -> refusal message of the selected node's last failed set
  formSig: '',            // signature of the rendered settings form (skip identical rebuilds: keeps focus)
  rebuilding: false,      // true while the form is rebuilt (blur of removed inputs must not commit)
  undo: { can_undo: false, can_redo: false },
  dirty: { dirty: false, path: '' },
  progress: null,         // last progress payload
  memory: null,           // last memory payload
};

/* ============================================================================ loud errors: banner, never swallowed */
function showError(title, message, traceback) {
  const banner = $('banner');
  const close = el('button', { text: 'Dismiss', onclick: () => { item.remove(); if (!banner.children.length) banner.hidden = true; } });
  const item = el('div', { class: 'item' },
    el('div', {}, el('b', { text: title }), message ? ` ${message}` : ''), close,
    traceback ? el('pre', { text: traceback }) : null);
  banner.prepend(item);
  banner.hidden = false;
  logLine('error', `${title}${message ? ': ' + message : ''}`);
  console.error(title, message, traceback || '');
}
window.addEventListener('error', (e) => showError('Page error', e.message, e.error && e.error.stack));
window.addEventListener('unhandledrejection', (e) => showError('Page error', String(e.reason), e.reason && e.reason.stack));

/* ========================================================================================================== HTTP */
async function httpError(res) {
  let body = '';
  try { body = await res.text(); } catch (_) { /* body unreadable: status alone */ }
  let message = body, traceback = '';
  try { const j = JSON.parse(body); message = j.error || j.message || body; traceback = j.traceback || ''; } catch (_) { /* plain text */ }
  return { message: `HTTP ${res.status} ${res.statusText}${message ? ': ' + message : ''}`, traceback };
}

async function getJSON(url) {
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) { const e = await httpError(res); const err = new Error(e.message); err.traceback = e.traceback; throw err; }
  return res.json();
}

/* POST a command. Returns the reply ({ok, result} | {ok:false, error}); transport / HTTP failures go to the banner and
   return null, so callers only handle refusals. */
async function command(op, args = {}) {
  let res;
  try {
    res = await fetch('/api/command', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                        body: JSON.stringify({ op, args }) });
  } catch (e) { showError(`Command ${op} failed`, String(e)); return null; }
  if (!res.ok) { const e = await httpError(res); showError(`Command ${op} failed`, e.message, e.traceback); return null; }
  const reply = await res.json();
  if (typeof reply !== 'object' || reply === null || !('ok' in reply)) {
    showError(`Command ${op}: malformed reply`, JSON.stringify(reply));
    return null;
  }
  return reply;
}

/* A command from a toolbar / menu: a refusal is shown in the status bar and the log (not silent). */
async function run(op, args = {}) {
  const reply = await command(op, args);
  if (!reply) return null;
  if (!reply.ok) { notice(`${op}: ${reply.error}`, true); logLine('warning', `${op} refused: ${reply.error}`); return reply; }
  refresh();
  return reply;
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
      S.undo = { can_undo: !!S.state.can_undo, can_redo: !!S.state.can_redo };
      S.dirty = { dirty: !!S.state.dirty, path: S.state.path || '' };
      render();
    } while (fetchAgain);
  } catch (e) {
    showError('Could not read /api/state', e.message, e.traceback);
  } finally {
    fetching = false;
  }
}

async function loadDescribe() {
  try { S.describe = await getJSON('/api/describe'); S.formSig = ''; render(); }
  catch (e) { logLine('warning', `describe unavailable (forms show no tips / choices): ${e.message}`); }
}

function render() {
  if (!S.state) return;
  renderToolbar();
  renderTree();
  renderSettings();
  renderIssues();
  renderStatus();
}

/* ======================================================================================================= toolbar */
function renderToolbar() {
  const run_ = (S.state && S.state.run) || {};
  $('btnUndo').disabled = !S.undo.can_undo;
  $('btnRedo').disabled = !S.undo.can_redo;
  $('btnBuild').disabled = !!run_.running;
  $('btnCompute').disabled = !!run_.running;
  $('btnPause').disabled = !run_.running;
  $('btnStop').disabled = !run_.running;
  $('btnPause').setAttribute('aria-pressed', run_.paused ? 'true' : 'false');
  $('btnPause').textContent = run_.paused ? 'Resume' : 'Pause';
}

function save(asNew) {
  if (!asNew && S.dirty.path) return run('save', {});
  openFileDialog({ mode: 'save', title: 'Save model as', initialName: baseName(S.dirty.path) || 'model.json',
                   onPick: (file) => run('save', { file }) });
}

$('btnNew').onclick = () => openTemplatePicker();
$('btnOpen').onclick = () => openFileDialog({ mode: 'open', title: 'Open model', onPick: (file) => run('open', { file }) });
$('btnSave').onclick = (e) => save(e.shiftKey);
$('btnUndo').onclick = () => run('undo');
$('btnRedo').onclick = () => run('redo');
$('btnBuild').onclick = () => run('build');
$('btnCompute').onclick = () => run('compute');
$('btnPause').onclick = () => run('pause');
$('btnStop').onclick = () => run('stop');

const inTextField = (t) => t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable);
document.addEventListener('keydown', (e) => {
  if (!$('modal').hidden) { if (e.key === 'Escape') closeModal(); return; }
  const mod = e.ctrlKey || e.metaKey;
  if (!mod) {
    if (e.key === 'Escape') closeMenu();
    if ((e.key === 'Delete') && !inTextField(e.target) && S.state && S.state.selected) run('delete', { path: S.state.selected });
    return;
  }
  const k = e.key.toLowerCase();
  if (k === 's') { e.preventDefault(); save(e.shiftKey); }
  else if (k === 'o') { e.preventDefault(); $('btnOpen').click(); }
  else if (k === 'n') { e.preventDefault(); openTemplatePicker(); }
  else if (inTextField(e.target)) return;    // text undo stays the browser's inside a field
  else if (k === 'z' && !e.shiftKey) { e.preventDefault(); if (S.undo.can_undo) run('undo'); }
  else if ((k === 'z' && e.shiftKey) || k === 'y') { e.preventDefault(); if (S.undo.can_redo) run('redo'); }
});

/* ==================================================================================================== model tree */
function issuesByPath() {
  const map = new Map();
  for (const issue of (S.state.issues || [])) {
    const key = pathKey(issue.path);
    map.set(key, worse(map.get(key), issue.severity));
  }
  return map;
}

function renderTree() {
  const root = $('tree');
  const severities = issuesByPath();
  const selectedKey = pathKey(S.state.selected);
  const build = (node, depth) => {
    const key = pathKey(node.path);
    const kids = node.children || [];
    const open = kids.length && !S.collapsed.has(key);
    // a collapsed node shows the worst issue below it
    let severity = severities.get(key);
    if (kids.length && !open) {
      const walk = (n) => { for (const c of n.children || []) { severity = worse(severity, severities.get(pathKey(c.path))); walk(c); } };
      walk(node);
    }
    const row = el('div', { class: 'row' + (key === selectedKey ? ' selected' : ''), title: node.kind || '' },
      el('span', { class: 'twist', text: kids.length ? (open ? '▾' : '▸') : '' }),
      severity ? el('span', { class: `dot ${severity}`, title: severity }) : null,
      el('span', { text: node.label ?? String(node.path) }));
    row.addEventListener('click', (e) => {
      if (e.target.classList.contains('twist') && kids.length) { toggle(key); return; }
      if (key !== selectedKey) select(node.path);
    });
    row.addEventListener('dblclick', () => { if (kids.length) toggle(key); });
    row.addEventListener('contextmenu', (e) => { e.preventDefault(); if (key !== selectedKey) select(node.path); nodeMenu(e.clientX, e.clientY, node); });
    const li = el('li', { class: open || !kids.length ? '' : 'collapsed' }, row);
    if (kids.length) li.append(el('ul', {}, kids.map((c) => build(c, depth + 1))));
    if (key === selectedKey) requestAnimationFrame(() => row.scrollIntoView({ block: 'nearest' }));
    return li;
  };
  root.replaceChildren(...(S.state.tree || []).map((n) => build(n, 0)));
}

function toggle(key) {
  if (S.collapsed.has(key)) S.collapsed.delete(key); else S.collapsed.add(key);
  renderTree();
}

async function select(path) {
  const reply = await command('select', { path });
  if (!reply) return;
  if (!reply.ok) { notice(`select: ${reply.error}`, true); return; }
  S.fieldErrors = {};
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

/* ---- node operations (tree context menu and the settings header) ---- */
function nodeActions(node) {
  const path = node.path;
  return [
    ['Add…', async () => {
      // STUB: the server decides what can be added under a node; the type is asked as free text until describe
      // (or an 'add_choices' command) tells the page the choices
      const type = prompt(`Add under ${node.label}: type (leave empty for the default)`, '');
      if (type === null) return;
      run('add', type ? { path, type } : { path });
    }],
    ['Rename…', () => {
      const name = prompt('New name', node.label || '');
      if (name !== null && name !== node.label) run('rename', { path, name });
    }],
    ['Duplicate', () => run('duplicate', { path })],
    ['Delete', () => run('delete', { path })],
  ];
}

let menuEl = null;
function closeMenu() { if (menuEl) { menuEl.remove(); menuEl = null; } }
function nodeMenu(x, y, node) {
  closeMenu();
  menuEl = el('div', { class: 'menu' }, nodeActions(node).map(([label, action]) =>
    el('button', { text: label, onclick: () => { closeMenu(); action(); } })));
  document.body.append(menuEl);
  const r = menuEl.getBoundingClientRect();
  menuEl.style.left = `${Math.min(x, innerWidth - r.width - 4)}px`;
  menuEl.style.top = `${Math.min(y, innerHeight - r.height - 4)}px`;
}
document.addEventListener('pointerdown', (e) => { if (menuEl && !menuEl.contains(e.target)) closeMenu(); });

/* ================================================================================================= settings form */
/* The selected node's dict: state.node when the server sends it (preferred: path resolution is the server's), else
   resolved here from the spec by the GUI's node paths (gui/document.py: ('physics', name), ('feature', physics,
   name), ...). */
const LIST_OF = { selection: 'selections', material: 'materials', physics: 'physics', coupling: 'couplings',
                  mesh: 'meshes', solver: 'solvers', derived: 'derived_values', curve: 'analytic_curves',
                  derived_curve: 'derived_curves', parameter: 'parameters', geometry: 'geometry' };
const ROOT_OF = { geometry: 'domain', study: 'study', parameters: 'parameters', solvers: 'solver_defaults' };

function selectedNode() {
  const st = S.state;
  if ('node' in st) return st.node;
  const spec = st.spec, path = st.selected;
  if (!spec || !Array.isArray(path) || !path.length) return undefined;
  const byName = (list, name) => (Array.isArray(list) ? list.find((x) => x && x.name === name) : undefined);
  const [head, a, b] = path;
  if (head === 'model') {
    // top-level scalars only: the sections have their own tree nodes
    return Object.fromEntries(Object.entries(spec).filter(([k, v]) => isScalar(v) && k !== 'version'));
  }
  if (head === 'feature') return byName((byName(spec.physics, a) || {}).features, b);
  if (path.length === 1 && head in ROOT_OF) return spec[ROOT_OF[head]];
  if (path.length === 2 && head in LIST_OF) return byName(spec[LIST_OF[head]], a);
  if (path.length === 1 && head in spec) return spec[head];
  return undefined;
}

/* Tip / choices of one key from /api/describe, if it says anything recognisable (structure not fixed yet).
   STUB: tries a few likely shapes; returns {} otherwise. */
function paramInfo(node, key) {
  const D = S.describe;
  if (!D || !isPlainObject(node)) return {};
  const type = node.type;
  const candidates = [];
  for (const table of [D.types, D.physics, D.features, D.couplings, D.studies, D]) {
    if (isPlainObject(table) && type && isPlainObject(table[type])) candidates.push(table[type]);
  }
  for (const entry of candidates) {
    const params = entry.params || entry.settings || entry.parameters;
    let p = null;
    if (Array.isArray(params)) p = params.find((x) => x && (x.name === key || x.key === key));
    else if (isPlainObject(params)) p = params[key];
    if (isPlainObject(p)) return { tip: p.tip || p.help || p.description || '', choices: p.choices || null, unit: p.unit || '' };
  }
  return {};
}

function renderSettings() {
  const host = $('settings');
  const st = S.state;
  const path = st.selected;
  const node = selectedNode();
  const nodeIssues = (st.issues || []).filter((i) => pathKey(i.path) === pathKey(path));
  const sig = JSON.stringify([path, node, nodeIssues, S.fieldErrors, !!S.describe]);
  if (sig === S.formSig) return;
  S.formSig = sig;

  // keep the field being typed in across the rebuild
  const active = document.activeElement;
  let keep = null;
  if (active && host.contains(active) && active.dataset.key) {
    keep = { key: active.dataset.key, value: active.value, edited: active.classList.contains('edited'),
             start: active.selectionStart, end: active.selectionEnd };
  }
  S.rebuilding = true;
  try {
    host.replaceChildren(buildForm(path, node, nodeIssues));
  } finally {
    S.rebuilding = false;
  }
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
  const form = el('div', { class: 'form' });
  form.append(el('div', { class: 'title' }, el('span', { text: treeNode.label }),
                 el('span', { class: 'grow' }), el('span', { class: 'hint', text: treeNode.kind || '' })));
  form.append(el('div', { class: 'actions' }, nodeActions(treeNode).map(([label, action]) =>
    el('button', { text: label, onclick: action }))));
  if (nodeIssues.length) {
    form.append(el('div', { class: 'issues' }, nodeIssues.map((i) =>
      el('div', { class: i.severity }, el('b', { text: `${cap(i.severity)}: ` }), i.message))));
  }
  if (node === undefined) {
    form.append(el('div', { class: 'hint', text: 'No editable settings for this node.' }));
    return form;
  }
  if (Array.isArray(node)) {
    form.append(listEditor(path, node, '', node));
  } else if (isPlainObject(node)) {
    form.append(dictGrid(path, node, '', node));
  } else {
    form.append(el('div', { class: 'grid' }, fieldRow(path, 'value', node, node, 'value')));
  }
  if (node && node.type && isPlainObject(node) && !Object.keys(paramInfo(node, Object.keys(node)[0] || '')).length && !S.describe) {
    form.append(el('p', { class: 'hint', text: 'Only stored values are shown (no describe info).' }));
  }
  return form;
}
const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : '');

/* A dict's keys: scalars and scalar lists as rows, nested dicts as fieldsets, lists of named objects are tree
   children (skipped), other lists of dicts as nested item fieldsets. Keys are dotted from the node ('params.width',
   'bands.0.size'). */
function dictGrid(path, dict, prefix, node) {
  const grid = el('div', { class: 'grid' });
  const entries = Object.entries(dict);
  if (!entries.length) grid.append(el('div', { class: 'hint full', text: '(empty)' }));
  for (const [key, value] of entries) {
    const full = prefix ? `${prefix}.${key}` : key;
    if (isPlainObject(value)) {
      grid.append(el('fieldset', { class: 'full' }, el('legend', { text: key }), dictGrid(path, value, full, node)));
    } else if (Array.isArray(value) && value.some((v) => !isScalar(v))) {
      if (value.every((v) => isPlainObject(v) && 'name' in v) && !prefix) {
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

/* One editable value: [label, field]. Commit on Enter / blur through `set` (or `rename` for a node's own name). */
function fieldRow(path, key, value, node, labelText) {
  const info = !key.includes('.') ? paramInfo(node, key) : {};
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
    input = el(multiline ? 'textarea' : 'input', { dataset: { key }, placeholder: value === null ? 'none' : null,
                                                   rows: multiline ? 3 : null });
    if (!multiline) input.type = 'text';
    input.value = text;
    input.dataset.orig = text;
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
  if (error) { input.classList.add('bad'); }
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
  const ownName = key === 'name';
  const reply = ownName ? await command('rename', { path, name: value })
                        : await command('set', { path, key, value });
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
function renderIssues() {
  const issues = S.state.issues || [];
  $('issueCount').textContent = issues.length ? ` ${issues.length}` : '';
  $('tabIssues').replaceChildren(...(issues.length ? issues.map((i) => {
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
  n.textContent = text;
  n.style.color = bad ? 'var(--error)' : '';
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { n.textContent = ''; }, bad ? 15000 : 6000);
}

/* ===================================================================================== log / progress (bottom) */
const LOG_MAX = 2000;
let logCount = 0;
function logLine(level, message) {
  const log = $('log');
  const atBottom = log.parentElement.scrollTop + log.parentElement.clientHeight >= log.parentElement.scrollHeight - 4;
  log.append(el('div', { class: String(level || 'info').toLowerCase() },
    el('span', { class: 'time', text: timeStamp() + ' ' }), String(message)));
  while (log.childElementCount > LOG_MAX) log.firstChild.remove();
  logCount++;
  $('logCount').textContent = ` ${logCount}`;
  if (atBottom) log.parentElement.scrollTop = log.parentElement.scrollHeight;
}
$('btnClearLog').onclick = () => { $('log').replaceChildren(); logCount = 0; $('logCount').textContent = ''; };

/* progress payloads are not fixed yet: a fraction from fraction / progress / value+total, a text from text / message /
   stage, the rest listed in the Progress tab */
function showProgress(p) {
  S.progress = p;
  let fraction = p.fraction ?? p.progress;
  if (fraction === undefined && typeof p.value === 'number' && typeof p.total === 'number' && p.total > 0) fraction = p.value / p.total;
  const bar = $('progBar');
  bar.hidden = typeof fraction !== 'number';
  if (typeof fraction === 'number') bar.value = Math.max(0, Math.min(1, fraction));
  const parts = [p.text ?? p.message ?? p.stage ?? ''];
  if (typeof fraction === 'number') parts.push(`${(fraction * 100).toFixed(0)}%`);
  if (p.eta !== undefined && p.eta !== null) parts.push(`ETA ${typeof p.eta === 'number' ? fmtDuration(p.eta) : p.eta}`);
  $('progText').textContent = parts.filter(Boolean).join('  ');
  renderProgressInfo();
}
function fmtDuration(s) {
  if (s < 60) return `${s.toFixed(0)} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
  return `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`;
}
function renderProgressInfo() {
  const dl = $('progressInfo');
  const rows = [];
  for (const [title, obj] of [['progress', S.progress], ['memory', S.memory]]) {
    if (!obj) continue;
    for (const [k, v] of Object.entries(obj)) {
      rows.push(el('dt', { text: `${title}.${k}` }), el('dd', { class: 'num', text: isScalar(v) ? String(v) : JSON.stringify(v) }));
    }
  }
  dl.replaceChildren(...rows);
}
function showMemory(m) {
  S.memory = m;
  let text = m.text || '';
  if (!text && m.used !== undefined) text = `${fmtBytes(m.used)}${m.total !== undefined ? ' / ' + fmtBytes(m.total) : ''}`;
  $('memory').textContent = text;
  renderProgressInfo();
}

/* ================================================================================================ server events */
let source = null, backoff = 500, everConnected = false;
function setConn(up, text) {
  const c = $('conn');
  c.className = 'conn ' + (up ? 'up' : 'down');
  c.textContent = text;
}

const EVENT_HANDLERS = {
  document: (d) => { if (!S.state || d.version !== S.state.version) refresh(); },
  notice: (d) => { notice(d.text); logLine('info', d.text); },
  issues: () => refresh(),
  undo_state: (d) => { S.undo = { can_undo: !!d.can_undo, can_redo: !!d.can_redo }; renderToolbar(); },
  dirty: (d) => { S.dirty = { dirty: !!d.dirty, path: d.path || '' }; renderStatus(); },
  built: () => { logLine('info', 'Build finished.'); refresh(); },
  build_failed: (d) => { showError('Build failed', d.error, d.traceback); refresh(); },
  progress: (d) => showProgress(d || {}),
  log: (d) => logLine(d.level, d.message),
  study_started: () => { logLine('info', 'Study started.'); refresh(); },
  study_finished: () => { logLine('info', 'Study finished.'); $('progBar').hidden = true; refresh(); },
  study_failed: (d) => { showError('Study failed', d.error, d.traceback); $('progBar').hidden = true; refresh(); },
  live_frame: (d) => liveFrame(d),
  memory: (d) => showMemory(d || {}),
  error: (d) => showError('Server error', d.message, d.traceback),
};

function connect() {
  setConn(false, everConnected ? 'reconnecting' : 'connecting');
  source = new EventSource('/events');
  source.onopen = () => {
    backoff = 500;
    everConnected = true;
    setConn(true, 'connected');
    refresh();           // events may have been missed while disconnected
  };
  source.onerror = () => {
    // EventSource's own retry gives up after some errors: close and retry ourselves with backoff
    source.close();
    setConn(false, `disconnected, retry in ${(backoff / 1000).toFixed(1)} s`);
    setTimeout(connect, backoff);
    backoff = Math.min(backoff * 2, 10000);
  };
  for (const [name, handler] of Object.entries(EVENT_HANDLERS)) {
    source.addEventListener(name, (e) => {
      let data;
      try { data = e.data ? JSON.parse(e.data) : {}; }
      catch (err) { showError(`Bad '${name}' event`, `${err.message}: ${String(e.data).slice(0, 300)}`); return; }
      try { handler(data); }
      catch (err) { showError(`Handling '${name}' event failed`, err.message, err.stack); }
    });
  }
}

/* ============================================================================== live frame: viridis heatmap view */
const VIRIDIS = ['#440154', '#472d7b', '#3b528b', '#2c728e', '#21918c', '#28ae80', '#5ec962', '#addc30', '#fde725'];
const LUT = (() => {   // 256 x rgb, linear between the stops (same stops as viz/page_common.js CMAPS.viridis)
  const stops = VIRIDIS.map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));
  const lut = new Uint8ClampedArray(256 * 3);
  for (let k = 0; k < 256; k++) {
    const t = (k / 255) * (stops.length - 1), i = Math.min(Math.floor(t), stops.length - 2), f = t - i;
    for (let c = 0; c < 3; c++) lut[3 * k + c] = Math.round(stops[i][c] * (1 - f) + stops[i + 1][c] * f);
  }
  return lut;
})();

const DTYPES = { float32: Float32Array, f4: Float32Array, float64: Float64Array, f8: Float64Array };
let frame = null;                 // {values, nx, ny, meta, vmin, vmax, image}
let frameBusy = false, framePending = null;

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
  const res = await fetch(`/array/${encodeURIComponent(d.id)}`, { cache: 'no-store' });
  if (!res.ok) { const e = await httpError(res); const err = new Error(e.message); err.traceback = e.traceback; throw err; }
  const buffer = await res.arrayBuffer();
  const count = shape.reduce((a, b) => a * b, 1);
  if (buffer.byteLength !== count * Typed.BYTES_PER_ELEMENT) {
    throw new Error(`array ${d.id}: ${buffer.byteLength} bytes for shape [${shape}] ${dtype}`);
  }
  const values = new Typed(buffer);
  const nx = shape[0], ny = shape.length > 1 ? shape[1] : 1;
  const meta = d.meta || {};
  let vmin = meta.vmin, vmax = meta.vmax;
  if (typeof vmin !== 'number' || typeof vmax !== 'number') {
    let lo = Infinity, hi = -Infinity;
    for (let k = 0; k < values.length; k++) { const v = values[k]; if (v < lo) lo = v; if (v > hi) hi = v; }  // NaN skipped by the comparisons
    if (meta.symmetric) { const m = Math.max(Math.abs(lo), Math.abs(hi)); lo = -m; hi = m; }
    if (typeof vmin !== 'number') vmin = lo;
    if (typeof vmax !== 'number') vmax = hi;
  }
  if (!Number.isFinite(vmin) || !Number.isFinite(vmax)) { vmin = 0; vmax = 1; }  // all NaN / inf
  if (vmax === vmin) { vmax = vmin + (Math.abs(vmin) || 1) * 1e-6; }
  frame = { values, nx, ny, meta, vmin, vmax, image: frameImage(values, nx, ny, vmin, vmax) };
  $('viewEmpty').hidden = true;
  const title = [meta.label ?? meta.name ?? meta.quantity ?? '', meta.unit ? `[${meta.unit}]` : '',
                 meta.time !== undefined ? `t = ${fmtNumber(meta.time)}` : '', meta.step !== undefined ? `step ${meta.step}` : '']
    .filter(Boolean).join('  ');
  $('viewTitle').textContent = title;
  drawFrame();
}

/* (nx, ny) array, i along x, C order (index i * ny + j) -> nx x ny image with y up; NaN transparent */
function frameImage(values, nx, ny, vmin, vmax) {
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

let plotRect = null;   // CSS px rectangle of the drawn map (readout)
function drawFrame() {
  const canvas = $('heat');
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (!frame) return;
  const css = getComputedStyle(document.documentElement);
  const ink = css.getPropertyValue('--ink-2').trim() || '#888';
  const rule = css.getPropertyValue('--rule').trim() || '#888';
  const pad = 14, barW = 14, barGap = 12, tickW = 64;
  const availW = w - 2 * pad - barGap - barW - tickW, availH = h - 2 * pad - 14;
  if (availW < 20 || availH < 20) return;
  // aspect from meta.extent [x0, x1, y0, y1] when given, else square cells
  const ext = frame.meta.extent;
  const aspect = Array.isArray(ext) && ext.length === 4 && ext[3] !== ext[2]
    ? Math.abs((ext[1] - ext[0]) / (ext[3] - ext[2])) : frame.nx / frame.ny;
  let pw = availW, ph = pw / aspect;
  if (ph > availH) { ph = availH; pw = ph * aspect; }
  if (frame.ny === 1) ph = Math.min(availH, 40);
  const x0 = pad + (availW - pw) / 2, y0 = pad + (availH - ph) / 2;
  plotRect = { x: x0, y: y0, w: pw, h: ph };
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(frame.image, x0, y0, pw, ph);
  ctx.strokeStyle = rule; ctx.lineWidth = 1;
  ctx.strokeRect(x0 - 0.5, y0 - 0.5, pw + 1, ph + 1);
  // colour bar with 5 ticks
  const bx = x0 + pw + barGap, by = y0, bh = Math.max(ph, 60);
  for (let k = 0; k < 256; k++) {
    ctx.fillStyle = `rgb(${LUT[3 * k]},${LUT[3 * k + 1]},${LUT[3 * k + 2]})`;
    const yTop = by + bh * (1 - (k + 1) / 256);
    ctx.fillRect(bx, yTop, barW, bh / 256 + 0.6);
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
  if (frame.meta.unit) { ctx.textBaseline = 'bottom'; ctx.fillText(frame.meta.unit, bx, by - 3); }
}

$('heat').addEventListener('mousemove', (e) => {
  const out = $('readout');
  if (!frame || !plotRect) { out.textContent = ''; return; }
  const r = e.currentTarget.getBoundingClientRect();
  const fx = (e.clientX - r.left - plotRect.x) / plotRect.w, fy = (e.clientY - r.top - plotRect.y) / plotRect.h;
  if (fx < 0 || fx >= 1 || fy < 0 || fy >= 1) { out.textContent = ''; return; }
  const i = Math.floor(fx * frame.nx), j = frame.ny - 1 - Math.floor(fy * frame.ny);
  out.textContent = `i ${i}  j ${j}  value ${fmtNumber(frame.values[i * frame.ny + j])}`;
});
$('heat').addEventListener('mouseleave', () => { $('readout').textContent = ''; });
new ResizeObserver(() => drawFrame()).observe($('view'));

/* ======================================================================================= modal: file browser */
function closeModal() { $('modal').hidden = true; $('dialog').replaceChildren(); }
$('modal').addEventListener('pointerdown', (e) => { if (e.target === $('modal')) closeModal(); });

const baseName = (p) => (p ? String(p).split(/[\\/]/).pop() : '');
const dirName = (p) => { const s = String(p || ''); const k = Math.max(s.lastIndexOf('/'), s.lastIndexOf('\\')); return k > 0 ? s.slice(0, k) : k === 0 ? s.slice(0, 1) : ''; };
function joinPath(dir, name) {
  if (!dir) return name;
  const sep = dir.includes('\\') && !dir.includes('/') ? '\\' : '/';
  return dir.endsWith(sep) ? dir + name : dir + sep + name;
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
          path: e.path ?? null, size: e.size, mtime: e.mtime ?? e.modified })),
  };
}

function openFileDialog({ mode, title, initialName = '', onPick }) {
  const saving = mode === 'save';
  let listing = null, chosen = null;
  const dirInput = el('input', { type: 'text' });
  const list = el('div', { class: 'list' });
  const err = el('div', { class: 'err', hidden: true });
  const nameInput = el('input', { type: 'text', placeholder: 'file name' });
  nameInput.value = initialName;
  const ok = el('button', { class: 'primary', text: saving ? 'Save' : 'Open' });

  const go = async (dir) => {
    err.hidden = true;
    try {
      listing = normListing(await getJSON(`/api/files?dir=${encodeURIComponent(dir ?? '')}`), dir);
    } catch (e) { err.textContent = e.message; err.hidden = false; return; }
    localStorage.setItem('open_sol.lastDir', listing.dir || '');
    dirInput.value = listing.dir || '';
    chosen = null;
    const entries = [...listing.entries].sort((a, b) => (b.isDir - a.isDir) || a.name.localeCompare(b.name));
    list.replaceChildren(...(entries.length ? entries.map((e) => {
      const full = e.path ?? joinPath(listing.dir, e.name);
      const row = el('div', { class: 'entry' }, el('span', { text: (e.isDir ? '\u{1F4C1} ' : '') + e.name }),
        el('span', { class: 'meta num', text: e.isDir ? '' : (e.size !== undefined ? fmtBytes(e.size) : '') }));
      row.onclick = () => {
        if (e.isDir) return go(full);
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
      if (!typed) { err.textContent = 'Give a file name.'; err.hidden = false; return; }
      file = /^([a-zA-Z]:)?[\\/]/.test(typed) ? typed : joinPath(listing ? listing.dir : '', typed);
    }
    if (!file) { err.textContent = 'Choose a file.'; err.hidden = false; return; }
    if (saving && listing && listing.entries.some((e) => !e.isDir && e.name === baseName(file))
        && !confirm(`${baseName(file)} exists. Replace it?`)) return;
    closeModal();
    onPick(file);
  };
  ok.onclick = finish;
  nameInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') finish(); });
  dirInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') go(dirInput.value); });
  const up = el('button', { text: 'Up', onclick: () => go(listing && listing.parent !== null ? listing.parent : dirName(dirInput.value)) });

  $('dialog').replaceChildren(
    el('header', {}, el('span', { text: title }), el('span', { class: 'grow' }), el('button', { text: 'Close', onclick: closeModal })),
    el('div', { class: 'path' }, up, dirInput),
    list, err,
    el('footer', {}, el('span', { text: 'File' }), nameInput, el('button', { text: 'Cancel', onclick: closeModal }), ok));
  $('modal').hidden = false;
  const start = S.dirty.path ? dirName(S.dirty.path) : (localStorage.getItem('open_sol.lastDir') || '');
  go(start);
  (saving ? nameInput : dirInput).focus();
}

/* ==================================================================================== modal: template picker */
/* list_templates / list_examples results tolerated as strings or {name | id, label | title, description, group |
   folder, file | path} */
function normItems(result) {
  const raw = Array.isArray(result) ? result : (result && (result.templates || result.examples || result.items)) || [];
  return raw.map((x) => (typeof x === 'string' ? { name: x, label: x } : {
    name: x.name ?? x.id ?? x.key, label: x.label ?? x.title ?? x.name ?? x.id,
    description: x.description ?? x.summary ?? '', group: x.group ?? x.folder ?? x.category ?? '',
    file: x.file ?? x.path ?? null,
  }));
}

async function openTemplatePicker() {
  const [templates, examples] = await Promise.all([command('list_templates'), command('list_examples')]);
  const sections = [];
  for (const [title, reply, pick] of [
    ['Templates', templates, (it) => run('new', { template: it.name })],
    ['Examples', examples, (it) => run('open', { file: it.file ?? it.name })],
  ]) {
    if (!reply) continue;
    if (!reply.ok) { sections.push({ title, error: reply.error }); continue; }
    sections.push({ title, items: normItems(reply.result), pick });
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

/* =============================================================================== layout: tabs, splitters, theme */
for (const tab of document.querySelectorAll('[role="tab"]')) {
  tab.addEventListener('click', () => {
    for (const t of document.querySelectorAll('[role="tab"]')) {
      t.setAttribute('aria-selected', t === tab ? 'true' : 'false');
      $(t.dataset.tab).hidden = t !== tab;
    }
  });
}

for (const split of document.querySelectorAll('.split')) {
  const name = split.dataset.var;
  const saved = localStorage.getItem(`open_sol.${name}`);
  if (saved) document.documentElement.style.setProperty(name, saved);
  split.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    split.setPointerCapture(e.pointerId);
    split.classList.add('dragging');
    const pane = split.previousElementSibling;   // tree / settings pane; for the bottom splitter: the bottom pane below
    const move = (ev) => {
      let size;
      if (split.classList.contains('h')) size = $('bottomPane').getBoundingClientRect().bottom - ev.clientY;
      else size = ev.clientX - pane.getBoundingClientRect().left;
      size = Math.max(80, Math.min(size, split.classList.contains('h') ? innerHeight - 200 : innerWidth - 300));
      document.documentElement.style.setProperty(name, `${size}px`);
    };
    const up = () => {
      split.classList.remove('dragging');
      split.removeEventListener('pointermove', move);
      localStorage.setItem(`open_sol.${name}`, getComputedStyle(document.documentElement).getPropertyValue(name).trim());
      drawFrame();
    };
    split.addEventListener('pointermove', move);
    split.addEventListener('pointerup', up, { once: true });
  });
}

const THEMES = ['auto', 'light', 'dark'];
function applyTheme(theme) {
  if (theme === 'auto') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  $('btnTheme').textContent = `Theme: ${theme}`;
  localStorage.setItem('open_sol.theme', theme);
  drawFrame();
}
$('btnTheme').onclick = () => {
  const now = localStorage.getItem('open_sol.theme') || 'auto';
  applyTheme(THEMES[(THEMES.indexOf(now) + 1) % THEMES.length]);
};
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => drawFrame());

/* ========================================================================================================= start */
applyTheme(localStorage.getItem('open_sol.theme') || 'auto');
connect();          // onopen refetches the state
loadDescribe();
