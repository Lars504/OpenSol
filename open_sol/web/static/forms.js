/* Schema-driven settings forms (server: open_sol/web/forms_schema.py, protocol in web/forms_core.py). Sets
   OS.formRenderer(el, nodePath, state) (always true: the server answers {fallback: true, reason} for nodes it does
   not describe, shown as a line saying so) and OS.flushEdits() (commits the focused editor and waits for every
   pending commit: app.js calls it before Build / Compute / Save / discarding the model).

   - GET /api/forms/node?path=<json> describes the form; it is refetched when the document version changes (and on
     the 'issues' event, the open mesh form's 'mesh_store'; a button's commit holds every button until then) and the DOM
     is touched only when the description changed: same structure (keys, kinds, choices, sections) -> values patched
     in place, else rebuilt. A focused or edited-but-uncommitted input keeps its text, caret and focus across both.
   - Text-like fields commit their text on Enter / blur (textareas: Ctrl+Enter / blur) when it differs from the last
     committed text; the server parses it. While typing, POST /api/forms/check (debounced) gives the red mark and the
     value read-back of the uncommitted text. Choices, check boxes, check lists and buttons commit JSON values. POST
     /api/forms/edit {path, edit: 'field', args: {key, text|value}}; a refusal shows in red under the field (the text
     stays) and in the status bar.
   - Every text, rule, enabled flag and reason is the server's; Markdown arrives as server-made safe HTML
     (field.html). Section and field options: web/forms_core.py docstring.
   - OS.forms.create({api, committed(reply, path)}) -> {render, flush, refresh, focusField(key)}: another form with its own
     state over another server source (circuit.js: api '/api/circuit/form', the same three routes); committed runs
     after every accepted edit. The model's form below is the instance with api '/api/forms'. */
(function () {
  'use strict';

/* one form: everything down to `return` is its state and functions (kept at the file's indentation) */
function createForm(source) {
  const TEXT_KINDS = new Set(['number', 'expression', 'list', 'table', 'text', 'markdown']);
  const CHECK_DELAY_MS = 250;

  const S = {                // the one mounted form
    root: null, path: null, key: '', version: null, descText: '', structure: '', desc: null,
    committed: new Map(),    // field key -> last committed / server text
    errors: new Map(),       // field key -> refusal message of the last commit
    live: new Map(),         // field key -> {issue, readback} of the uncommitted text (POST /api/forms/check)
    pending: new Set(),      // commit promises in flight (OS.flushEdits waits for them)
    collapsed: new Map(),    // section key -> collapsed (the user's choice, per page session)
    fetching: null, refetch: false, host: null, swapping: false, detailsOpen: false,
    hovered: null,           // JSON [entity, fill] of the selection entry highlighted in the model view
    meshChanged: false,      // the open mesh form's ElementMeshStore state changed: refetch on the next 'state'
    buttonHold: false,       // a button's commit waits for its refetched description: every button is held
    nextWaiters: [],         // resolve functions of nextFetch(): called when the next fetch to start has finished
  };

  const pathKey = (path) => JSON.stringify(path ?? null);

  function h(tag, attrs, ...children) {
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

  function os() {
    if (!window.OS) throw new Error('forms.js: window.OS is missing (app.js must define it before forms.js runs)');
    return window.OS;
  }

  function reportError(title, message, traceback) {
    const OS = window.OS;
    if (OS && typeof OS.showError === 'function') OS.showError(`${title}: ${message}`, traceback);
    else console.error(title, message, traceback || '');
  }

  function notify(text, bad) {
    const OS = window.OS;
    if (OS && typeof OS.notice === 'function') OS.notice(text, bad);
  }

  async function readError(res) {
    let body = '';
    try { body = await res.text(); } catch (_) { /* status alone */ }
    try { const j = JSON.parse(body); return { message: j.error || j.message || body, traceback: j.traceback || '' }; }
    catch (_) { return { message: body || `HTTP ${res.status}`, traceback: '' }; }
  }

  /* ---------------------------------------------------------------------------------------------- styles (once) */
  function injectStyles() {
    if (document.getElementById('formsSchemaStyles')) return;
    document.head.append(h('style', { id: 'formsSchemaStyles', text: `
.fs-form { display: flex; flex-direction: column; gap: 10px; }
.fs-summary, .fs-note { color: var(--ink-2); font-size: 0.92em; line-height: 1.5; }
.fs-summary p, .fs-note p { margin: 0 0 6px; }
.fs-summary p:last-child, .fs-note p:last-child { margin-bottom: 0; }
.fs-summary ul, .fs-note ul { margin: 0 0 6px; padding-left: 18px; }
.fs-counts { display: flex; flex-wrap: wrap; gap: 5px; }
.fs-count { display: inline-flex; align-items: baseline; gap: 4px; padding: 1px 9px; border-radius: 999px;
  border: 1px solid var(--rule); background: var(--panel-2); color: var(--ink-2); font-size: 0.88em; white-space: nowrap; }
.fs-count b { color: var(--ink); font-weight: 650; }
.fs-count.zero { color: var(--ink-3); background: none; border-style: dashed; }
.fs-count.zero b { color: var(--ink-3); font-weight: 500; }
.fs-details > summary { cursor: pointer; color: var(--ink-3); font-size: 0.9em; }
.fs-issues { display: flex; flex-direction: column; gap: 3px; }
.fs-issue-row { font-size: 0.9em; padding: 3px 6px; border-radius: 4px; background: var(--panel-2); user-select: text; }
.fs-issue-row.error { color: var(--error); background: var(--error-bg); }
.fs-issue-row.warning { color: var(--warning); }
.fs-issue-row.info { color: var(--info); }
.fs-section { border: 1px solid var(--rule); border-radius: 8px; padding: 8px 10px 10px; background: var(--panel); display: flex; flex-direction: column;
  gap: 6px; }
.fs-section.untitled { border: none; padding: 0; }
.fs-section.disabled > .fs-body { opacity: 0.55; }
.fs-section-head { display: flex; gap: 6px; align-items: center; font-weight: 600; font-size: 0.95em; }
.fs-section-head.collapsible { cursor: pointer; user-select: none; }
.fs-section-head .fs-twisty { width: 1em; color: var(--ink-3); }
.fs-body { display: flex; flex-direction: column; gap: 6px; }
.fs-row { display: grid; grid-template-columns: minmax(90px, 38%) 1fr; gap: 2px 8px; align-items: start; }
.fs-row.wide { grid-template-columns: 1fr; }
.fs-row.stacked { grid-template-columns: 1fr; gap: 3px; }
.fs-row.stacked > .fs-label { padding-top: 0; font-size: 0.92em; font-weight: 600; }
.fs-row.stacked + .fs-row.stacked { margin-top: 4px; }
.fs-label { padding-top: 4px; color: var(--ink-2); overflow-wrap: anywhere; display: flex; gap: 5px; align-items: center; }
.fs-label[title] { cursor: help; }
.fs-label[title]:hover { text-decoration: underline dotted var(--ink-3); }
.fs-cell { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.fs-inputwrap { position: relative; display: flex; align-items: center; gap: 5px; }
.fs-inputwrap input, .fs-inputwrap select { flex: 1; min-width: 0; }
.fs-readback { position: absolute; right: 6px; top: 50%; transform: translateY(-50%); color: var(--ink-3);
  pointer-events: none; font-size: 0.85em; white-space: nowrap; background: inherit; max-width: 50%;
  overflow: hidden; text-overflow: ellipsis; }
.fs-inputwrap input:focus { padding-right: 6px !important; }
.fs-inputwrap input:focus ~ .fs-readback { display: none; }
.fs-cell input[type=text], .fs-cell select, .fs-cell textarea { width: 100%; box-sizing: border-box; font: inherit; }
.fs-cell textarea { min-height: 5em; resize: vertical; font-family: ui-monospace, monospace; }
.fs-cell .invalid { outline: 1.5px solid var(--error); outline-offset: -1px; }
.fs-cell .dirty { font-style: italic; }
.fs-error { color: var(--error); font-size: 0.88em; user-select: text; overflow-wrap: anywhere; }
.fs-readonly { padding-top: 4px; user-select: text; overflow-wrap: anywhere; }
.fs-readonly.invalid { color: var(--error); }
.fs-checks { display: flex; flex-direction: column; max-height: 13em; overflow: auto; border: 1px solid var(--rule);
  border-radius: 4px; padding: 3px 6px; }
.fs-checks label { display: flex; gap: 6px; align-items: center; }
.fs-checks .missing, .fs-cell option.missing { color: var(--error); }
.fs-checks .empty { color: var(--ink-3); }
.fs-swatch { display: inline-block; width: 0.9em; height: 0.9em; border-radius: 2px; flex: none;
  border: 1px solid rgba(127,127,127,0.6); }
.fs-notefield { display: flex; gap: 6px; align-items: flex-start; font-size: 0.92em; color: var(--ink-2);
  white-space: pre-wrap; user-select: text; overflow-wrap: anywhere; }
.fs-notefield .fs-swatch { margin-top: 0.2em; }
.fs-notefield.info { color: var(--ink); }
.fs-notefield.warning { color: var(--warning); }
.fs-notefield.error { color: var(--error); }
.fs-notefield.title { color: var(--ink); font-weight: 600; margin-top: 4px; }
.fs-buttons { display: flex; flex-wrap: wrap; gap: 6px; }
.fs-buttons button[disabled] { cursor: not-allowed; }
.fs-md { border: 1px solid var(--rule); border-radius: 8px; padding: 10px 14px; min-height: 2.75em; cursor: text;
  background: var(--panel-2); line-height: 1.55; overflow-wrap: break-word; transition: border-color 0.12s; }
.fs-md:hover { border-color: color-mix(in srgb, var(--ink-3) 60%, var(--rule)); }
.fs-md:focus-visible { outline: none; border-color: var(--accent); }
.fs-md > * { max-width: 75ch; }
.fs-md > :first-child { margin-top: 0; }
.fs-md > :last-child { margin-bottom: 0; }
.fs-md.placeholder { color: var(--ink-3); font-style: italic; }
.fs-md p { margin: 0 0 0.65em; }
.fs-md h2, .fs-md h3, .fs-md h4 { line-height: 1.3; color: var(--ink); }
.fs-md h2 { font-size: 1.22em; font-weight: 650; margin: 1.1em 0 0.45em; padding-bottom: 0.25em;
  border-bottom: 1px solid var(--rule); }
.fs-md h3 { font-size: 1.08em; font-weight: 650; margin: 1em 0 0.35em; }
.fs-md h4 { font-size: 0.92em; font-weight: 650; margin: 0.9em 0 0.3em; text-transform: uppercase;
  letter-spacing: 0.04em; color: var(--ink-2); }
.fs-md ul, .fs-md ol { margin: 0 0 0.65em; padding-left: 1.35em; }
.fs-md li { margin: 0.2em 0; padding-left: 0.15em; }
.fs-md li::marker { color: var(--ink-3); }
.fs-md strong { font-weight: 650; color: var(--ink); }
.fs-md a { color: var(--accent); text-decoration: underline; text-underline-offset: 2px; }
.fs-md code { font-family: ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace; font-size: 0.88em;
  background: color-mix(in srgb, var(--ink) 7%, transparent); padding: 0.1em 0.35em; border-radius: 4px;
  overflow-wrap: anywhere; box-decoration-break: clone; -webkit-box-decoration-break: clone; }
.fs-md pre { background: color-mix(in srgb, var(--ink) 6%, transparent); border: 1px solid var(--rule);
  border-radius: 6px; padding: 8px 10px; margin: 0 0 0.65em; overflow: auto; line-height: 1.45; }
.fs-md pre code { background: none; padding: 0; overflow-wrap: normal; }
.fs-md table { display: block; overflow-x: auto; border-collapse: collapse; margin: 0 0 0.65em; font-size: 0.94em; }
.fs-md th, .fs-md td { border: 1px solid var(--rule); padding: 3px 8px; text-align: left; vertical-align: top; }
.fs-md th { background: color-mix(in srgb, var(--ink) 5%, transparent); font-weight: 600; }
.fs-mdwrap textarea { min-height: 8em; line-height: 1.5; padding: 10px 14px; border-radius: 8px; }
.fs-grid { width: 100%; display: grid; align-items: start; }   /* the column widths: gridTracks */
.fs-grid thead, .fs-grid tbody, .fs-grid tr { display: contents; }
.fs-grid th, .fs-grid td { min-width: 0; }
.fs-grid th { text-align: left; font-weight: normal; color: var(--ink-2); font-size: 0.9em; padding: 2px 3px; }
.fs-grid th[title] { cursor: help; }
.fs-grid th[title]:hover { text-decoration: underline dotted var(--ink-3); }
.fs-grid td { padding: 1px 3px; }
.fs-grid td.fs-pick { padding-top: 4px; }
.fs-grid .fs-row { display: block; }
.fs-fallback { color: var(--ink-3); font-size: 0.9em; }
` }));
  }

  /* ---------------------------------------------------------------------------------------------- plain texts */
  // GUI texts (tips, summaries, notes): '\n\n' paragraphs, '- ' list lines (gui.forms.rich_tooltip's reading)
  function plainBlocks(text) {
    const out = [];
    for (const paragraph of String(text || '').split('\n\n')) {
      const lines = paragraph.split('\n').map((l) => l.trim()).filter(Boolean);
      const plain = lines.filter((l) => !l.startsWith('- '));
      const items = lines.filter((l) => l.startsWith('- ')).map((l) => l.slice(2));
      if (plain.length) out.push(h('p', null, ...plain.flatMap((l, i) => (i ? [h('br'), l] : [l]))));
      if (items.length) out.push(h('ul', null, items.map((item) => h('li', { text: item }))));
    }
    return out;
  }

  const swatch = (color) => (color ? h('span', { class: 'fs-swatch', style: `background:${color}` }) : null);

  /* ---------------------------------------------------------------------------------------------- server calls */
  async function fetchDescription(path) {
    const res = await fetch(`${source.api}/node?path=${encodeURIComponent(JSON.stringify(path))}`, { cache: 'no-store' });
    if (!res.ok) { const e = await readError(res); const err = new Error(e.message); err.traceback = e.traceback; throw err; }
    return res.text();
  }

  function commit(field, payload) {
    const promise = sendCommit(field, payload);
    S.pending.add(promise);
    promise.finally(() => S.pending.delete(promise));
    return promise;
  }

  async function sendCommit(field, payload) {
    const path = S.path;
    const name = field.label || field.text || field.key;
    let res;
    try {
      res = await fetch(`${source.api}/edit`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                             body: JSON.stringify({ path, edit: 'field', args: { key: field.key, ...payload } }) });
    } catch (e) { reportError(`Edit ${name} failed`, String(e)); return false; }
    const moved = pathKey(path) !== S.key;   // the form moved on meanwhile: a refusal still reaches the status bar
    if (res.status === 400) {
      const e = await readError(res);
      notify(`${name}: ${e.message}`, true);
      if (!moved) { S.errors.set(field.key, e.message); showFieldError(field.key); }
      return false;
    }
    if (!res.ok) { const e = await readError(res); reportError(`Edit ${name} failed`, e.message, e.traceback); return false; }
    let reply;   // {ok, changed, note?}: a note is an edit's side effect
    try { reply = await res.json(); }
    catch (e) { reportError(`Edit ${name}: unreadable reply`, String(e)); return false; }
    if (reply.note) notify(reply.note, false);
    source.committed(reply, path);
    if (moved) return false;
    S.errors.delete(field.key);
    S.live.delete(field.key);
    if ('text' in payload) S.committed.set(field.key, payload.text);
    showFieldError(field.key);
    scheduleFetch();
    return true;
  }

  /* live check of uncommitted text: the red mark and read-back while typing */
  const checkTimers = new Map();
  function scheduleCheck(field, input) {
    clearTimeout(checkTimers.get(field.key));
    checkTimers.set(field.key, setTimeout(async () => {
      checkTimers.delete(field.key);
      const path = S.path;
      const text = input.value;
      if (text === (S.committed.get(field.key) ?? '')) { S.live.delete(field.key); showFieldError(field.key); return; }
      let reply;
      try { reply = await (os().post(`${source.api}/check`, { path, key: field.key, text })); }
      catch (e) { if (pathKey(path) === S.key) reportError(`Check ${field.label || field.key} failed`, e.message, e.traceback); return; }
      if (pathKey(path) !== S.key || input.value !== text) return;   // moved on / typed further
      S.live.set(field.key, { issue: reply.issue || '', readback: reply.readback || '' });
      showFieldError(field.key);
    }, CHECK_DELAY_MS));
  }

  /* ---------------------------------------------------------------------------------------------- field editors */
  function rowOf(key) {
    return S.root ? S.root.querySelector(`[data-key="${CSS.escape(key)}"]`) : null;
  }

  function showFieldError(key) {
    const row = rowOf(key);
    if (!row || !row._field) return;
    const field = row._field;
    const live = S.live.get(key);
    const message = S.errors.get(key) || (live ? live.issue : field.issue) || '';
    const slot = row.querySelector('.fs-error');
    if (slot) { slot.textContent = message; slot.hidden = !message; }
    const input = row.querySelector('input[type=text], select, textarea, .fs-readonly');
    if (input) input.classList.toggle('invalid', Boolean(message));
    const readback = row.querySelector('.fs-readback');
    if (readback) {
      readback.textContent = live ? live.readback : (field.readback || '');
      const text = readback.parentElement.querySelector('input');   // the read-back never covers the typed text
      if (text) text.style.paddingRight = readback.textContent ? `${readback.offsetWidth + 10}px` : '';
    }
    if (input && input.tagName !== 'SELECT') input.title = editorTip(field, input, message);
  }

  /* an editor's tooltip: the problem, the text of a box that cuts it off (a read-only field: its `hover`) and the
     setting's tip; a filled grid cell shows its text alone (its column header has the tip) */
  function editorTip(field, input, message) {
    const inGrid = input.closest('.fs-grid') !== null;
    let text = field.hover || '';
    if (input.tagName === 'INPUT') text = inGrid || input.scrollWidth > input.clientWidth ? input.value : '';
    return [message, text, inGrid && text ? '' : field.tip].filter(Boolean).join('\n\n');
  }

  function labelText(field) {
    return field.unit ? `${field.label} [${field.unit}]` : field.label;
  }

  const fieldDisabled = (field) => field.enabled === false;

  function textEditor(field) {
    const multiline = field.kind === 'table';
    const input = multiline ? h('textarea', { rows: 4, spellcheck: 'false' })
                            : h('input', { type: 'text', spellcheck: 'false', autocomplete: 'off' });
    input.value = field.text ?? '';
    if (field.placeholder) input.placeholder = field.placeholder;
    if (fieldDisabled(field)) input.disabled = true;
    input.dataset.input = field.key;
    const send = () => {
      if (input.disabled) return;
      if (input.value === (S.committed.get(field.key) ?? '')) { input.classList.remove('dirty'); return; }
      input.classList.remove('dirty');
      commit(currentField(field.key) || field, { text: input.value });
    };
    input.addEventListener('input', () => {
      input.classList.toggle('dirty', input.value !== (S.committed.get(field.key) ?? ''));
      scheduleCheck(field, input);
    });
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && (!multiline || e.ctrlKey || e.metaKey)) { e.preventDefault(); send(); }
      else if (e.key === 'Escape') {
        input.value = S.committed.get(field.key) ?? '';
        input.classList.remove('dirty');
        S.live.delete(field.key);
        showFieldError(field.key);
      }
    });
    input.addEventListener('blur', () => {
      showFieldError(field.key);   // the read-back, hidden while typing (the whole width is the text's), is measured again
      if (!S.swapping) send();
    });
    if (multiline) return input;
    input.addEventListener('mouseenter', () => showFieldError(field.key));   // the tip follows the typed text and box width
    const parts = [swatch(field.swatch), input, h('span', { class: 'fs-readback', text: field.readback || '' })];
    if (field.suggestions && field.suggestions.length) {
      const id = `fs-list-${`${source.api}-${field.key}`.replace(/[^\w-]/g, '_')}`;
      input.setAttribute('list', id);
      parts.push(h('datalist', { id }, field.suggestions.map((s) => h('option', { value: s.value, label: s.label }))));
    }
    return h('div', { class: 'fs-inputwrap' }, parts);
  }

  function markdownEditor(field) {
    const view = h('div', { class: 'fs-md', title: 'Double-click to edit' });
    const area = h('textarea', { rows: 8, spellcheck: 'true', hidden: true });
    area.dataset.input = field.key;
    const setView = (html, text) => {
      view.classList.toggle('placeholder', !text);
      if (text) view.innerHTML = html || '';   // server-made safe HTML (app_state.markdown_html: escaped first)
      else view.textContent = field.placeholder || 'Double-click to edit';
    };
    setView(field.html, field.text || '');
    area.value = field.text || '';
    if (field.placeholder) area.placeholder = field.placeholder;
    const open = () => {
      if (fieldDisabled(field)) return;
      const height = view.offsetHeight;   // the editor opens at the text's height: the form below does not jump
      view.hidden = true; area.hidden = false;
      area.style.height = `${Math.max(height, area.scrollHeight)}px`;
      area.focus();
    };
    const close = async () => {
      if (S.swapping) return;
      if (area.value !== (S.committed.get(field.key) ?? '')) await commit(field, { text: area.value });
      area.hidden = true; view.hidden = false;
    };
    view.addEventListener('dblclick', open);
    view.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === 'F2') { e.preventDefault(); open(); } });
    view.tabIndex = 0;
    view.addEventListener('click', (e) => { if (e.target.tagName === 'A') e.stopPropagation(); });
    area.addEventListener('blur', close);
    area.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); area.blur(); }
      else if (e.key === 'Escape') { area.value = S.committed.get(field.key) ?? ''; area.blur(); }
    });
    const wrap = h('div', { class: 'fs-mdwrap' }, view, area);
    wrap._setField = (next) => { if (area.hidden) { area.value = next.text || ''; setView(next.html, next.text || ''); } };
    return wrap;
  }

  function choiceEditor(field) {
    const select = h('select');
    select.dataset.input = field.key;
    fillChoices(select, field);
    if (fieldDisabled(field)) select.disabled = true;
    select.addEventListener('change', () => {
      const current = currentField(field.key) || field;
      const choice = current.choices[Number(select.value)];
      if (choice) commit(current, { value: choice.value }).then((ok) => { if (!ok) revert(select); });
    });
    if (field.search) searchableChoice(select, field.key);
    if (!field.swatch) return select;
    return h('div', { class: 'fs-inputwrap' }, swatch(field.swatch), select);
  }

  /* a choice with `search` (the box's hint): pressing the drop-down opens an OS.menu of its choices under a search box
     in place of the browser's own list; the words are looked up in the labels and tips, label matches first */
  function searchableChoice(select, key) {
    const open = () => {
      const field = currentField(key);
      if (!field || select.disabled) return;
      const entryOf = (choice) => ({
        label: choice.label, reason: choice.disabled || choice.tip || '', enabled: !choice.disabled,
        checked: sameValue(choice.value, field.value) ? true : null,
        run: async () => {
          if (sameValue(choice.value, field.value)) return;
          if (!(await commit(field, { value: choice.value })) && select.isConnected) revert(select);
        },
      });
      const listed = field.choices.filter((choice) => !choice.prompt).map((choice) => ({
        label: choice.label.toLowerCase(), text: `${choice.label} ${choice.tip || ''}`.toLowerCase(),
        entry: entryOf(choice),
      }));
      const find = (query) => {
        const words = query.toLowerCase().split(/\s+/).filter(Boolean);
        const hits = listed.filter(({ text }) => words.every((word) => text.includes(word)));
        const inLabel = ({ label }) => words.every((word) => label.includes(word));
        const found = [...hits.filter(inLabel), ...hits.filter((hit) => !inLabel(hit))].map(({ entry }) => entry);
        return found.length ? found : [{ label: '(no match)', enabled: false }];
      };
      const box = select.getBoundingClientRect();
      select.focus();   // where the focus returns after the menu
      os().menu([{ search: find, label: field.search }, ...listed.map(({ entry }) => entry)], box.left, box.bottom, select);
    };
    let shown = false;   // the menu was open before this press (app.js closes it on the press): do not open it again
    select.addEventListener('pointerdown', () => { shown = os().menuShownBy(select); });
    select.addEventListener('mousedown', (e) => {
      if (e.button !== 0) return;
      e.preventDefault();   // no native list
      if (!shown) open();
    });
    select.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.metaKey || (e.key.length > 1 && !/^(Enter|Arrow(Up|Down)|Home|End|Page(Up|Down)|F4)$/.test(e.key))) return;
      e.preventDefault();   // the closed native drop-down would pick a choice per key
      open();
    });
  }

  function fillChoices(select, field) {
    select.replaceChildren(...field.choices.map((choice, index) => h('option', {
      value: String(index), text: choice.label, title: choice.disabled || choice.tip || null,
      disabled: Boolean(choice.disabled) && !sameValue(choice.value, field.value),
      class: choice.missing ? 'missing' : null,
    })));
    const current = field.choices.findIndex((c) => sameValue(c.value, field.value));
    select.value = String(Math.max(current, 0));
    select.title = [field.issue, field.tip].filter(Boolean).join('\n\n');
  }

  const sameValue = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);

  function boolEditor(field) {
    const box = h('input', { type: 'checkbox' });
    box.checked = field.value === true;
    if (fieldDisabled(field)) box.disabled = true;
    box.addEventListener('change', () => commit(field, { value: box.checked }).then((ok) => { if (!ok) revert(box); }));
    return box;
  }

  function checkListEditor(field) {
    const list = h('div', { class: 'fs-checks' });
    fillChecks(list, field);
    return list;
  }

  /* the model view's hover highlight of a selection entry (gui.forms.SelectionPicker.entities_hovered) */
  function hoverEntity(entity, fill) {
    const want = entity == null ? null : JSON.stringify([entity, !!fill]);
    if (want === S.hovered) return;
    S.hovered = want;
    if (entity == null) os().highlight(null);
    else os().highlight([entity], !!fill);
  }

  function fillChecks(list, field) {
    const checked = new Set(field.value || []);
    if (field.kind === 'selection' && !list._hover) {
      list._hover = true;
      list.addEventListener('mouseleave', () => hoverEntity(null));
    }
    // the list's own checked keys (gui.forms.CheckList._checked: earlier order kept, new keys appended): a toggle
    // commits these, never the description's value, which is stale until the refetch after the last commit lands
    list._checked = (field.value || []).slice();
    if (!field.choices.length) {   // a selection's hint from Python (form_text.EMPTY_SELECTION_HINTS)
      list.replaceChildren(h('span', { class: 'empty', text: field.empty_text || '(nothing to select)' }));
      return;
    }
    list.replaceChildren(...field.choices.map((choice) => {
      const box = h('input', { type: 'checkbox' });
      box.checked = checked.has(choice.value);
      if (fieldDisabled(field)) box.disabled = true;
      box.addEventListener('change', () => {
        const current = currentField(field.key) || field;
        if (box.checked && current.single) {
          list._checked = [choice.value];
          for (const other of list.querySelectorAll('input[type=checkbox]')) if (other !== box) other.checked = false;
        } else if (box.checked) {
          if (!list._checked.includes(choice.value)) list._checked.push(choice.value);
        } else {
          list._checked = list._checked.filter((v) => v !== choice.value);
        }
        const formKey = S.key;
        list._inflight = (list._inflight || 0) + 1;   // patch() leaves the boxes alone meanwhile (list._stale)
        commit(current, { value: list._checked.slice() }).then((ok) => {
          list._inflight -= 1;
          if (list._inflight) { if (!ok) list._stale = true; return; }
          if (!ok) revert(list);
          if (list._stale && formKey === S.key) {   // a description skipped meanwhile: apply the next one whatever
            list._stale = false;
            S.descText = '';
            scheduleFetch();
          }
        });
      });
      const label = h('label', { class: choice.missing ? 'missing' : null, title: choice.tip || null }, box, choice.label);
      if (field.kind === 'selection' && !choice.missing) {
        label.addEventListener('mouseenter', () => hoverEntity(choice.value, (currentField(field.key) || field).hover_fill));
      }
      return label;
    }));
  }

  // show the stored value again after a refused value edit (the row's current field description)
  function revert(node) {
    const row = node.closest('[data-key]');
    const field = row && row._field;
    if (!field) return;
    if (field.kind === 'choice') fillChoices(row.querySelector('select'), field);
    else if (field.kind === 'bool') row.querySelector('input[type=checkbox]').checked = field.value === true;
    else fillChecks(row.querySelector('.fs-checks'), field);
  }

  function currentField(key) {
    const row = rowOf(key);
    return row ? row._field : null;
  }

  /* buttons: plain (commit `value`), 'file' (server file dialog, commits the path), 'selection' (commits the ticked
     row ids of grid `grid`), 'show_results' (shows the Results panel; nothing is committed), 'show_panel' (shows panel
     `panel`, e.g. 'flow'), 'node_menu' (opens the tree context menu of node `path` under the button) */
  function buttonEditor(field) {
    const reason = field.reason || '';
    const button = h('button', { type: 'button', text: field.text || field.label,
                                 title: [reason, field.tip].filter(Boolean).join('\n\n') || null });
    if (fieldDisabled(field) || reason) button.disabled = true;
    button.addEventListener('click', async () => {
      if (button.disabled || S.buttonHold) return;
      // Button setters are often index-keyed (Remove pole, estimation items, axis bands): until the description
      // refetched after the commit lands, every button of the form is held (a second click would act on the item
      // now at that index). Text and value edits are not held: fast typing across fields keeps working.
      S.buttonHold = true;
      setButtonsDisabled(true);
      try {
        if (await pressButton(currentField(field.key) || field, button)) await nextFetch();
      } finally {
        S.buttonHold = false;
        setButtonsDisabled(false);
      }
    });
    return button;
  }

  // every button of the mounted form: disabled (hold), else enabled as its current description says
  function setButtonsDisabled(hold) {
    if (!S.root) return;
    for (const wrap of S.root.querySelectorAll('.fs-buttons > span[data-key]')) {
      const button = wrap.querySelector('button');
      const field = wrap._field;
      if (button && field) button.disabled = hold || fieldDisabled(field) || Boolean(field.reason);
    }
  }

  // -> true when a commit was accepted (the form changes), false when nothing was committed or it was refused
  async function pressButton(field, button) {
    const OS = os();
    if (field.action === 'node_menu') {
      const box = button.getBoundingClientRect();
      await OS.nodeMenu(box.left, box.bottom, field.path);
      return false;
    }
    if (field.action === 'show_results') { OS.showPanel('results'); return false; }
    if (field.action === 'show_panel') { OS.showPanel(field.panel); return false; }
    if (field.action === 'file') {
      const file = field.file || {};
      const path = await OS.fileDialog({ mode: 'open', title: file.title || field.text, kind: file.kind || 'import',
                                        filter: file.filter });
      return path ? commit(field, { value: path }) : false;
    }
    if (field.action === 'selection') {
      const grid = S.root.querySelector(`table[data-grid="${CSS.escape(field.grid)}"]`);
      if (!grid) throw new Error(`forms.js: button ${field.key} names no grid ${field.grid}`);
      const ids = [...grid.querySelectorAll('input.fs-pick:checked')].map((box) => box.closest('tr').dataset.row);
      return commit(field, { value: ids });
    }
    if (field.action) throw new Error(`forms.js: unknown button action '${field.action}' (${field.key})`);
    return commit(field, { value: field.value ?? true });
  }

  function gridEditor(field) {
    const pick = Boolean(field.selectable);
    const head = h('tr', null, pick ? h('th', { class: 'fs-pick' }) : null,
                   field.columns.map((column) => h('th', { text: column.label, title: column.tip || null })));
    const rows = field.rows.map((row) => h('tr', { dataset: { row: row.id } },
      pick ? h('td', { class: 'fs-pick' }, h('input', { type: 'checkbox', class: 'fs-pick' })) : null,
      row.cells.map((cell) => h('td', null, cellRow(cell)))));
    const table = h('table', { class: 'fs-grid', dataset: { grid: field.key } }, h('thead', null, head),
                    h('tbody', null, rows));
    table.style.gridTemplateColumns = gridTracks(field);
    return table;
  }

  /* a grid's column widths: each column as wide as its longest text (at most its max_chars), shrinking evenly in a
     narrow panel; the columns without max_chars share the remaining width */
  function gridTracks(field) {
    const tracks = field.columns.map((column, index) => {
      if (column.max_chars == null) return 'minmax(16ch, 1fr)';
      const longest = Math.max(column.label.length, ...field.rows.map((row) => (row.cells[index].text ?? '').length));
      return `minmax(7ch, calc(${Math.min(longest, column.max_chars) + 1}ch + 24px))`;   // px: box and cell padding
    });
    return [...(field.selectable ? ['1.8em'] : []), ...tracks].join(' ');
  }

  function cellRow(cell) {
    const node = h('div', { class: 'fs-row', dataset: { key: cell.key, ...(cell.tip ? { whatsthis: cell.tip } : {}) } },
                   h('div', { class: 'fs-cell' }, editorOf(cell), h('div', { class: 'fs-error', hidden: true })));
    node._field = cell;
    return node;
  }

  function editorOf(field) {
    if (field.kind === 'markdown') return markdownEditor(field);
    if (TEXT_KINDS.has(field.kind)) return textEditor(field);
    if (field.kind === 'choice') return choiceEditor(field);
    if (field.kind === 'bool') return boolEditor(field);
    if (field.kind === 'names' || field.kind === 'selection') return checkListEditor(field);
    if (field.kind === 'readonly') return h('div', { class: 'fs-readonly', text: field.text ?? '' });
    if (field.kind === 'grid') return gridEditor(field);
    throw new Error(`forms.js: no editor for field kind '${field.kind}' (${field.key})`);
  }

  function noteNode(field) {
    const node = h('div', { class: `fs-notefield ${field.level || 'hint'}`, dataset: { key: field.key },
                            title: field.tip || null }, swatch(field.swatch), h('span', { text: field.text || '' }));
    node._field = field;
    return node;
  }

  function fieldRow(field) {
    if (field.kind === 'note') return noteNode(field);
    const editor = editorOf(field);
    const wide = field.kind === 'grid' || !field.label;
    // long texts get the whole row under their label, never the value column (forms_core: `stacked`)
    const stacked = !wide && (field.stacked || field.kind === 'markdown' || field.kind === 'table');
    const label = wide ? null : h('div', { class: 'fs-label', title: field.tip || null,
                                           dataset: field.help ? { whatsthis: field.help } : null },
                                  field.kind === 'choice' ? null : swatch(field.swatch), labelText(field));
    const rowClass = wide ? ' wide' : (stacked ? ' stacked' : '');
    const row = h('div', { class: `fs-row${rowClass}`, dataset: { key: field.key } },
                  label, h('div', { class: 'fs-cell' }, editor, h('div', { class: 'fs-error', hidden: true })));
    row._field = field;
    return row;
  }

  /* consecutive buttons share one row */
  function fieldNodes(fields) {
    const out = [];
    let buttons = null;
    for (const field of fields) {
      if (field.kind === 'button') {
        if (!buttons) { buttons = h('div', { class: 'fs-buttons' }); out.push(buttons); }
        const wrap = h('span', { dataset: { key: field.key } }, buttonEditor(field));
        wrap._field = field;
        buttons.append(wrap);
        continue;
      }
      buttons = null;
      out.push(fieldRow(field));
    }
    return out;
  }

  /* ---------------------------------------------------------------------------------------------- whole form */
  // every field of a description: section checks, fields, grid cells
  function* allFields(desc) {
    for (const section of desc.sections || []) {
      if (section.check) yield section.check;
      for (const field of section.fields) {
        yield field;
        for (const row of field.rows || []) yield* row.cells;
      }
    }
  }

  // fields' identity and shape: equal -> the DOM can be patched in place
  function structureOf(desc) {
    const fieldShape = (f) => [f.key, f.kind, f.label, f.unit, f.enabled, f.tip, f.placeholder, f.swatch, f.reason,
      f.text && f.kind === 'button' ? f.text : null, f.action, f.level, Boolean(f.stacked),
      (f.choices || []).map((c) => [c.value, c.label, c.disabled, c.missing, c.tip]),
      (f.rows || []).map((r) => [r.id, r.cells.map(fieldShape)]), (f.suggestions || []).map((s) => s.value)];
    return JSON.stringify([desc.title, desc.summary, desc.counts || [], desc.details, (desc.sections || []).map((s) => [s.key, s.title,
      s.note, s.level, s.collapsible, s.disabled, s.check ? fieldShape(s.check) : null, s.fields.map(fieldShape)])]);
  }

  function sectionNode(section) {
    const collapsed = section.collapsible && (S.collapsed.has(section.key) ? S.collapsed.get(section.key)
                                                                            : Boolean(section.collapsed));
    const body = h('div', { class: 'fs-body', hidden: collapsed || null },
      section.note ? h('div', { class: 'fs-note' }, plainBlocks(section.note)) : null, fieldNodes(section.fields));
    let head = null;
    if (section.title || section.check) {
      const twisty = section.collapsible ? h('span', { class: 'fs-twisty', text: collapsed ? '▸' : '▾' }) : null;
      let check = null;
      if (section.check) {
        check = h('span', { dataset: { key: section.check.key } }, boolEditor(section.check));
        check._field = section.check;
        check.title = [section.check.enabled === false ? section.disabled : '', section.check.tip].filter(Boolean)
          .join('\n\n');
      }
      head = h('div', { class: `fs-section-head${section.collapsible ? ' collapsible' : ''}`,
                        title: section.disabled || null },
               twisty, check, h('span', { text: section.title || (section.check && section.check.label) || '' }));
      if (section.collapsible) {
        head.addEventListener('click', (e) => {
          if (e.target.tagName === 'INPUT') return;
          const hide = !body.hidden;
          body.hidden = hide;
          twisty.textContent = hide ? '▸' : '▾';
          S.collapsed.set(section.key, hide);
        });
      }
    }
    const classes = ['fs-section'];
    if (!section.title && !section.check) classes.push('untitled');
    if (section.disabled) classes.push('disabled');
    const node = h('div', { class: classes.join(' '), dataset: { section: section.key },
                            style: section.level ? `margin-left:${14 * section.level}px` : null }, head, body);
    return node;
  }

  function build(desc) {
    const parts = [];
    if (desc.counts && desc.counts.length) {
      parts.push(h('div', { class: 'fs-counts' }, desc.counts.map((c) =>
        h('span', { class: `fs-count${c.count ? '' : ' zero'}` }, h('b', { class: 'num', text: String(c.count) }),
          ` ${c.noun}`))));
    }
    if (desc.summary) parts.push(h('div', { class: 'fs-summary' }, plainBlocks(desc.summary)));
    parts.push(h('div', { class: 'fs-issues' }));
    for (const section of desc.sections || []) {
      if (!section.title && !section.note && !section.check && !section.fields.length) continue;
      parts.push(sectionNode(section));
    }
    if (desc.details) {
      parts.push(h('details', { class: 'fs-details', open: S.detailsOpen || null },
        h('summary', { text: 'Technical details' }), h('div', { class: 'fs-summary' }, plainBlocks(desc.details))));
    }
    return h('div', { class: 'fs-form' }, parts);
  }

  function fillIssues(desc) {
    const box = S.root.querySelector('.fs-issues');
    box.replaceChildren(...(desc.issues || []).map((issue) =>
      h('div', { class: `fs-issue-row ${issue.severity}`, text: issue.message })));
  }

  // what the user has typed but not committed, and where the focus is
  function captureInputs() {
    const kept = new Map();
    if (!S.root) return kept;
    for (const input of S.root.querySelectorAll('input[type=text], textarea')) {
      const key = input.dataset.input;
      if (!key) continue;
      const focused = document.activeElement === input;
      const dirty = input.value !== (S.committed.get(key) ?? '');
      if (focused || dirty) {
        kept.set(key, { value: input.value, dirty, focused, start: input.selectionStart, end: input.selectionEnd,
                        open: input.tagName === 'TEXTAREA' && !input.hidden });
      }
    }
    return kept;
  }

  function restoreInputs(kept) {
    for (const [key, state] of kept) {
      const row = rowOf(key);
      const input = row && row.querySelector('input[type=text], textarea');
      if (!input) continue;
      if (state.dirty) { input.value = state.value; input.classList.add('dirty'); }
      if (state.open && input.hidden) {   // an open markdown editor stays open
        input.hidden = false;
        const view = row.querySelector('.fs-md');
        if (view) view.hidden = true;
      }
      if (state.focused) {
        input.focus();
        try { input.setSelectionRange(state.start, state.end); } catch (_) { /* not a text input */ }
      }
    }
  }

  function patch(desc) {
    const kept = captureInputs();
    for (const field of allFields(desc)) {
      const row = rowOf(field.key);
      if (!row) continue;
      row._field = field;
      const keep = kept.get(field.key);
      if (TEXT_KINDS.has(field.kind)) {
        const text = field.text ?? '';
        S.committed.set(field.key, text);
        if (field.kind === 'markdown') {
          const wrap = row.querySelector('.fs-mdwrap');
          if (!keep && wrap._setField) wrap._setField(field);
        } else {
          const input = row.querySelector('input[type=text], textarea');
          if (!keep || !keep.dirty) {
            if (input.value !== text) input.value = text;
            input.classList.remove('dirty');
            S.live.delete(field.key);
          }
        }
      } else if (field.kind === 'choice') {
        fillChoices(row.querySelector('select'), field);
      } else if (field.kind === 'bool') {
        row.querySelector('input[type=checkbox]').checked = field.value === true;
      } else if (field.kind === 'names' || field.kind === 'selection') {
        const list = row.querySelector('.fs-checks');
        if (list._inflight) list._stale = true;   // may predate the toggles in flight: refilled after the last
        else fillChecks(list, field);
      } else if (field.kind === 'readonly') {
        row.querySelector('.fs-readonly').textContent = field.text ?? '';
      } else if (field.kind === 'grid') {
        row.querySelector('.fs-grid').style.gridTemplateColumns = gridTracks(field);
      } else if (field.kind === 'note') {
        row.className = `fs-notefield ${field.level || 'hint'}`;
        row.lastChild.textContent = field.text || '';
      }
      // a committed value supersedes the refusal of an earlier attempt
      if (!(keep && keep.dirty)) S.errors.delete(field.key);
      showFieldError(field.key);
    }
    fillIssues(desc);
  }

  function rebuild(host, desc) {
    hoverEntity(null);
    const kept = captureInputs();
    const details = S.root && S.root.querySelector('.fs-details');
    if (details) S.detailsOpen = details.open;
    S.committed.clear();
    for (const field of allFields(desc)) if (TEXT_KINDS.has(field.kind)) S.committed.set(field.key, field.text ?? '');
    const root = build(desc);
    S.swapping = true;   // a focused input removed with the old DOM must not commit on its blur
    try {
      if (S.root && S.root.parentNode === host) S.root.replaceWith(root);
      else host.replaceChildren(root);
      S.root = root;
      fillIssues(desc);
      for (const field of allFields(desc)) showFieldError(field.key);
      if (S.buttonHold) setButtonsDisabled(true);   // a refetch other than the held one rebuilt the form
      restoreInputs(kept);
    } finally {
      S.swapping = false;
    }
  }

  function show(host, text) {
    const desc = JSON.parse(text);
    if (desc.fallback) {
      S.desc = desc; S.descText = text; S.structure = '';
      hoverEntity(null);
      S.root = h('div', { class: 'fs-fallback' });
      host.replaceChildren(S.root);
      S.root.textContent = `No form for this node in the browser yet (${desc.reason}).`;
      return;
    }
    const structure = structureOf(desc);
    if (S.root && S.root.isConnected && S.desc && !S.desc.fallback && structure === S.structure) patch(desc);
    else rebuild(host, desc);
    S.desc = desc; S.descText = text; S.structure = structure;
  }

  /* one fetch at a time; a request during a fetch refetches once after it */
  function scheduleFetch() {
    if (!S.path || !S.host) return;
    if (S.fetching) { S.refetch = true; return; }
    const key = S.key;
    const host = S.host;
    const waiters = S.nextWaiters;   // this fetch starts after their request: it answers them
    S.nextWaiters = [];
    S.fetching = fetchDescription(S.path).then((text) => {
      if (key !== S.key || host !== S.host) return;
      if (text !== S.descText || !S.root || !S.root.isConnected) show(host, text);
    }).catch((e) => {
      if (key !== S.key) return;
      if (e.message.includes('no node')) return;   // the node was deleted: the tree selects another one
      reportError('Settings form failed', e.message, e.traceback);
    }).finally(() => {
      S.fetching = null;
      for (const resolve of waiters) resolve();
      if (S.refetch) { S.refetch = false; scheduleFetch(); }
    });
  }

  /* a promise settled once a description fetch that starts after this call has finished (shown or not) */
  function nextFetch() {
    return new Promise((resolve) => { S.nextWaiters.push(resolve); scheduleFetch(); });
  }

  /* OS.formRenderer: (el, nodePath, state) -> true (the server's fallback answer shows its reason) */
  function formRenderer(el, nodePath, state) {
    if (!Array.isArray(nodePath) || !nodePath.length) return false;
    injectStyles();
    const key = pathKey(nodePath);
    const version = state ? state.version : null;
    if (key !== S.key || el !== S.host) {
      S.key = key; S.path = nodePath.slice(); S.host = el; S.version = version;
      S.desc = null; S.descText = ''; S.structure = ''; S.errors.clear(); S.committed.clear(); S.live.clear();
      S.root = null; S.meshChanged = false;
      hoverEntity(null);
      el.replaceChildren(h('div', { class: 'fs-fallback', text: 'Loading…' }));
      scheduleFetch();
      return true;
    }
    if (S.root && !S.root.isConnected) el.replaceChildren(S.root);   // the host was cleared: put the form back
    if (version !== S.version) { S.version = version; scheduleFetch(); }
    return true;
  }

  function onState(state) {
    if (!S.root || !S.root.isConnected || !state) return;
    if (state.version !== S.version || S.meshChanged) { S.version = state.version; S.meshChanged = false; scheduleFetch(); }
  }

  /* 'mesh_store' {mesh}: Build mesh status of the open mesh form. It can arrive before the state of a replaced
     document (whose selection is another node): refetch after a state refresh, which brings the current selection. */
  function onMeshStore(data) {
    if (!S.root || !S.root.isConnected || !S.path || S.path[0] !== 'mesh' || !data || data.mesh !== S.path[1]) return;
    S.meshChanged = true;
    os().refresh();
  }

  /* 'issues': element counts / memory budgets changed the issues and estimates without a revision (no state.version
     change); the refetch touches the DOM only when the description changed */
  function onIssues() {
    if (!S.root || !S.root.isConnected) return;
    scheduleFetch();
  }

  /* OS.flushEdits(): commit the focused editor's text (as its blur would) and wait for every commit in flight */
  async function flushEdits() {
    const active = document.activeElement;
    if (S.root && active && S.root.contains(active) && (active.tagName === 'INPUT' || active.tagName === 'TEXTAREA')) {
      active.blur();
    }
    while (S.pending.size) await Promise.allSettled([...S.pending]);
  }

  /* the field `key` of the form shown (once its description is read) in view and focused, e.g. from a problem list */
  async function focusField(key) {
    await nextFetch();
    const row = rowOf(key);
    if (!row) return;
    row.scrollIntoView({ block: 'center' });
    const input = row.querySelector('input:not([disabled]), select:not([disabled]), textarea:not([hidden]):not([disabled])');
    if (input) input.focus();
  }

  return { render: formRenderer, flush: flushEdits, refresh: scheduleFetch, focusField, onState, onMeshStore, onIssues };
}

  function install() {
    const OS = window.OS;
    if (!OS) throw new Error('forms.js: window.OS is missing (app.js must define it before forms.js runs)');
    const model = createForm({ api: '/api/forms', committed: () => OS.refresh() });
    OS.formRenderer = model.render;
    OS.flushEdits = model.flush;
    OS.on('state', model.onState);
    OS.on('mesh_store', model.onMeshStore);   // Build mesh status (meshing, done, failed): no state.version change
    OS.on('issues', model.onIssues);          // set_element_counts / set_memory_budget: no state.version change
    OS.forms = { refresh: model.refresh, create: createForm };
  }

  if (window.OS) install();
  else window.addEventListener('DOMContentLoaded', install);   // os() throws there when app.js defined no OS
})();
