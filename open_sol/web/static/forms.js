/* Schema-driven settings forms (server: open_sol/web/forms_schema.py). Sets OS.formRenderer(el, nodePath, state):
   true when this module renders the node's form (the generic editor is the fallback otherwise).

   - GET /api/forms/node?path=<json> describes the form; it is refetched when the document version changes and the DOM
     is touched only when the description changed: same structure (keys, kinds, choices) -> values patched in place,
     else rebuilt. A focused or edited-but-uncommitted input keeps its text, caret and focus across both.
   - Text-like fields commit their text on Enter / blur (textareas: Ctrl+Enter / blur) when it differs from the last
     committed text; the server parses it by the Param kind (expressions stay strings, evaluated there). Choices,
     check boxes and check lists commit JSON values. POST /api/forms/edit {path, edit: 'field', args: {key, text|value}};
     a refusal shows in red under the field (the text stays).
   - Markdown is rendered from escaped text (no raw HTML); a lone '~' stays a tilde ('~0.3 %' = about), as
     gui.forms.set_markdown; single newlines are line breaks. */
(function () {
  'use strict';

  // node kinds forms_schema describes; ('solvers',), ('meshes',) roots and result settings fall back
  const DESCRIBED = new Set(['model', 'parameters', 'geometry', 'selections', 'selection', 'materials', 'material',
                             'physics', 'feature', 'coupling', 'solver', 'study', 'mesh']);
  const ROOT_FALLBACK = new Set(['solver', 'mesh']);   // these kinds are described only below their root
  const TEXT_KINDS = new Set(['number', 'expression', 'list', 'table', 'text', 'markdown']);

  const S = {                // the one mounted form
    root: null, path: null, key: '', version: null, descText: '', structure: '', desc: null,
    committed: new Map(),    // field key -> last committed / server text
    errors: new Map(),       // field key -> refusal message of the last commit
    fetching: null, refetch: false, host: null, swapping: false, detailsOpen: false,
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
    if (OS && typeof OS.showError === 'function') OS.showError(title, message, traceback);
    else console.error(title, message, traceback || '');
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
.fs-title { font-weight: 600; }
.fs-summary, .fs-note { color: var(--ink-2); font-size: 0.92em; }
.fs-summary p, .fs-note p, .fs-md p { margin: 0 0 6px; }
.fs-summary ul, .fs-md ul, .fs-md ol { margin: 0 0 6px; padding-left: 18px; }
.fs-details > summary { cursor: pointer; color: var(--ink-3); font-size: 0.9em; }
.fs-issues { display: flex; flex-direction: column; gap: 3px; }
.fs-issue-row { font-size: 0.9em; padding: 3px 6px; border-radius: 4px; background: var(--panel-2); user-select: text; }
.fs-issue-row.error { color: var(--error); background: var(--error-bg); }
.fs-issue-row.warning { color: var(--warning); }
.fs-issue-row.info { color: var(--info); }
.fs-section { border: 1px solid var(--rule); border-radius: 6px; padding: 8px; display: flex; flex-direction: column;
  gap: 6px; }
.fs-section.untitled { border: none; padding: 0; }
.fs-section > .fs-section-title { font-weight: 600; font-size: 0.95em; }
.fs-row { display: grid; grid-template-columns: minmax(90px, 38%) 1fr; gap: 2px 8px; align-items: start; }
.fs-row.secondary { opacity: 0.85; }
.fs-row.hidden { display: none; }
.fs-label { padding-top: 4px; color: var(--ink-2); overflow-wrap: anywhere; }
.fs-label[title] { text-decoration: underline dotted var(--ink-3); cursor: help; }
.fs-cell { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.fs-inputwrap { position: relative; display: flex; }
.fs-inputwrap input { flex: 1; min-width: 0; }
.fs-readback { position: absolute; right: 6px; top: 50%; transform: translateY(-50%); color: var(--ink-3);
  pointer-events: none; font-size: 0.85em; white-space: nowrap; background: inherit; }
.fs-cell input[type=text], .fs-cell select, .fs-cell textarea { width: 100%; box-sizing: border-box; font: inherit; }
.fs-cell textarea { min-height: 5em; resize: vertical; font-family: ui-monospace, monospace; }
.fs-cell .invalid { outline: 1.5px solid var(--error); outline-offset: -1px; }
.fs-cell .dirty { font-style: italic; }
.fs-error { color: var(--error); font-size: 0.88em; user-select: text; overflow-wrap: anywhere; }
.fs-readonly { padding-top: 4px; user-select: text; overflow-wrap: anywhere; }
.fs-checks { display: flex; flex-direction: column; max-height: 13em; overflow: auto; border: 1px solid var(--rule);
  border-radius: 4px; padding: 3px 6px; }
.fs-checks label { display: flex; gap: 6px; align-items: center; }
.fs-checks .missing, .fs-cell option.missing { color: var(--error); }
.fs-checks .empty { color: var(--ink-3); }
.fs-md { border: 1px solid var(--rule); border-radius: 4px; padding: 6px 8px; min-height: 2.5em; cursor: text;
  overflow-wrap: anywhere; }
.fs-md.placeholder { color: var(--ink-3); }
.fs-md code { background: rgba(127,127,127,0.18); padding: 0 3px; border-radius: 3px; }
.fs-md pre { background: rgba(127,127,127,0.18); padding: 6px; overflow: auto; }
.fs-md table { border-collapse: collapse; margin: 4px 0; }
.fs-md th, .fs-md td { border: 1px solid rgba(127,127,127,0.45); padding: 2px 6px; }
.fs-md th { background: rgba(127,127,127,0.15); }
.fs-md h1, .fs-md h2, .fs-md h3, .fs-md h4 { margin: 6px 0 4px; font-size: 1.05em; }
.fs-fallback { color: var(--ink-3); font-size: 0.9em; }
` }));
  }

  /* ---------------------------------------------------------------------------------------------- plain / markdown */
  // GUI texts (tips, summaries): '\n\n' paragraphs, '- ' list lines (gui.forms.rich_tooltip's reading)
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

  const escapeHtml = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');

  // inline Markdown over ESCAPED text: code spans first (kept verbatim), then links (http/https/mailto only),
  // **bold**, *italic* / _italic_, ~~strike~~; a lone '~' is left as is (never a strike-through)
  function inlineMd(escaped) {
    const codes = [];
    let s = escaped.replace(/(`+)([\s\S]*?)\1/g, (_, _ticks, code) => { codes.push(code); return `\u0000${codes.length - 1}\u0000`; });
    s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (m, label, url) => {
      const raw = url.replace(/&amp;/g, '&');
      return /^(https?:|mailto:)/i.test(raw)
        ? `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>` : m;
    });
    s = s.replace(/\*\*([^*]+?)\*\*/g, '<strong>$1</strong>').replace(/__([^_]+?)__/g, '<strong>$1</strong>');
    s = s.replace(/(^|[^*\w])\*([^*\s][^*]*?)\*(?!\w)/g, '$1<em>$2</em>')
      .replace(/(^|[^_\w])_([^_\s][^_]*?)_(?!\w)/g, '$1<em>$2</em>');
    s = s.replace(/~~([^~]+?)~~/g, '<del>$1</del>');
    return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[Number(i)]}</code>`);
  }

  const tableCells = (line) => line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());

  /* Markdown -> safe HTML string: the source is escaped before any tag is added, so model text cannot inject HTML. */
  function markdownHtml(text) {
    const lines = escapeHtml(String(text || '')).split('\n');
    const out = [];
    let paragraph = [];
    const flush = () => { if (paragraph.length) out.push(`<p>${paragraph.map(inlineMd).join('<br>')}</p>`); paragraph = []; };
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const trimmed = line.trim();
      if (!trimmed) { flush(); continue; }
      if (trimmed.startsWith('```')) {
        flush();
        const code = [];
        for (i++; i < lines.length && !lines[i].trim().startsWith('```'); i++) code.push(lines[i]);
        out.push(`<pre><code>${code.join('\n')}</code></pre>`);
        continue;
      }
      const heading = /^(#{1,6})\s+(.*)$/.exec(trimmed);
      if (heading) { flush(); const n = Math.min(heading[1].length + 1, 4); out.push(`<h${n}>${inlineMd(heading[2])}</h${n}>`); continue; }
      if (trimmed.startsWith('|') && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
        flush();
        const head = tableCells(trimmed);
        const rows = [];
        for (i += 2; i < lines.length && lines[i].trim().startsWith('|'); i++) rows.push(tableCells(lines[i]));
        i--;
        out.push('<table><thead><tr>' + head.map((c) => `<th>${inlineMd(c)}</th>`).join('') + '</tr></thead><tbody>'
                 + rows.map((r) => '<tr>' + r.map((c) => `<td>${inlineMd(c)}</td>`).join('') + '</tr>').join('')
                 + '</tbody></table>');
        continue;
      }
      const bullet = /^\s*[-*+]\s+(.*)$/.exec(line);
      const numbered = /^\s*\d+[.)]\s+(.*)$/.exec(line);
      if (bullet || numbered) {
        flush();
        const tag = bullet ? 'ul' : 'ol';
        const pattern = bullet ? /^\s*[-*+]\s+(.*)$/ : /^\s*\d+[.)]\s+(.*)$/;
        const items = [];
        for (; i < lines.length; i++) {
          const m = pattern.exec(lines[i]);
          if (m) items.push(m[1]);
          else if (lines[i].trim() && items.length && /^\s{2,}/.test(lines[i])) items[items.length - 1] += ' ' + lines[i].trim();
          else break;
        }
        i--;
        out.push(`<${tag}>` + items.map((it) => `<li>${inlineMd(it)}</li>`).join('') + `</${tag}>`);
        continue;
      }
      paragraph.push(trimmed);
    }
    flush();
    return out.join('');
  }

  /* ---------------------------------------------------------------------------------------------- server calls */
  async function fetchDescription(path) {
    const res = await fetch(`/api/forms/node?path=${encodeURIComponent(JSON.stringify(path))}`, { cache: 'no-store' });
    if (!res.ok) { const e = await readError(res); const err = new Error(e.message); err.traceback = e.traceback; throw err; }
    return res.text();
  }

  async function commit(field, payload) {
    const path = S.path;
    let res;
    try {
      res = await fetch('/api/forms/edit', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                             body: JSON.stringify({ path, edit: 'field', args: { key: field.key, ...payload } }) });
    } catch (e) { reportError(`Edit ${field.label} failed`, String(e)); return false; }
    if (pathKey(path) !== S.key) return false;   // the form moved on meanwhile
    if (res.status === 400) {
      const e = await readError(res);
      S.errors.set(field.key, e.message);
      showFieldError(field.key);
      const OS = window.OS;
      if (OS && typeof OS.notice === 'function') OS.notice(`${field.label}: ${e.message}`, true);
      return false;
    }
    if (!res.ok) { const e = await readError(res); reportError(`Edit ${field.label} failed`, e.message, e.traceback); return false; }
    S.errors.delete(field.key);
    if ('text' in payload) S.committed.set(field.key, payload.text);
    showFieldError(field.key);
    const OS = window.OS;
    const reply = await res.json().catch(() => ({}));   // {ok, changed, note?}: a note is an edit's side effect
    if (reply.note && OS && typeof OS.notice === 'function') OS.notice(reply.note, true);
    if (OS && typeof OS.refresh === 'function') OS.refresh();
    scheduleFetch();
    return true;
  }

  /* ---------------------------------------------------------------------------------------------- field editors */
  function rowOf(key) {
    return S.root ? S.root.querySelector(`.fs-row[data-key="${CSS.escape(key)}"]`) : null;
  }

  function showFieldError(key) {
    const row = rowOf(key);
    if (!row) return;
    const field = row._field;
    const message = S.errors.get(key) || (field && field.issue) || '';
    const slot = row.querySelector('.fs-error');
    slot.textContent = message;
    slot.hidden = !message;
    const input = row.querySelector('input[type=text], select, textarea');
    if (input) input.classList.toggle('invalid', Boolean(message));
  }

  function labelText(field) {
    return field.unit ? `${field.label} [${field.unit}]` : field.label;
  }

  function textEditor(field) {
    const multiline = field.kind === 'table';
    const input = multiline ? h('textarea', { rows: 4, spellcheck: 'false' })
                            : h('input', { type: 'text', spellcheck: 'false', autocomplete: 'off' });
    input.value = field.text ?? '';
    if (field.placeholder) input.placeholder = field.placeholder;
    if (field.enabled === false) input.disabled = true;
    input.dataset.key = field.key;
    const send = () => {
      if (input.disabled) return;
      if (input.value === (S.committed.get(field.key) ?? '')) { input.classList.remove('dirty'); return; }
      input.classList.remove('dirty');
      commit(field, { text: input.value });
    };
    input.addEventListener('input', () => input.classList.toggle('dirty', input.value !== (S.committed.get(field.key) ?? '')));
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && (!multiline || e.ctrlKey || e.metaKey)) { e.preventDefault(); send(); }
      else if (e.key === 'Escape') { input.value = S.committed.get(field.key) ?? ''; input.classList.remove('dirty'); }
    });
    input.addEventListener('blur', () => { if (!S.swapping) send(); });
    if (multiline) return input;
    const readback = h('span', { class: 'fs-readback', text: field.readback || '' });
    return h('div', { class: 'fs-inputwrap' }, input, readback);
  }

  function markdownEditor(field) {
    const view = h('div', { class: 'fs-md', title: 'Double-click to edit' });
    const area = h('textarea', { rows: 8, spellcheck: 'true', hidden: true });
    area.dataset.key = field.key;
    const setView = (text) => {
      view.classList.toggle('placeholder', !text);
      view.innerHTML = text ? markdownHtml(text) : '';
      if (!text) view.textContent = field.placeholder || 'Double-click to edit';
    };
    setView(field.text || '');
    area.value = field.text || '';
    if (field.placeholder) area.placeholder = field.placeholder;
    const open = () => { if (field.enabled === false) return; view.hidden = true; area.hidden = false; area.focus(); };
    const close = async () => {
      if (S.swapping) return;
      if (area.value !== (S.committed.get(field.key) ?? '')) await commit(field, { text: area.value });
      area.hidden = true; view.hidden = false;
      setView(area.value);
    };
    view.addEventListener('dblclick', open);
    view.addEventListener('keydown', (e) => { if (e.key === 'Enter') open(); });
    view.tabIndex = 0;
    view.addEventListener('click', (e) => { if (e.target.tagName === 'A') e.stopPropagation(); });
    area.addEventListener('blur', close);
    area.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); area.blur(); }
      else if (e.key === 'Escape') { area.value = S.committed.get(field.key) ?? ''; area.blur(); }
    });
    const wrap = h('div', null, view, area);
    wrap._setText = (text) => { if (area.hidden) { area.value = text; setView(text); } };
    return wrap;
  }

  function choiceEditor(field) {
    const select = h('select');
    select.dataset.key = field.key;
    fillChoices(select, field);
    if (field.enabled === false) select.disabled = true;
    select.addEventListener('change', () => {
      const choice = field.choices[Number(select.value)];
      if (choice) commit(field, { value: choice.value }).then((ok) => { if (!ok) revert(select); });
    });
    return select;
  }

  function fillChoices(select, field) {
    select.replaceChildren(...field.choices.map((choice, index) => h('option', {
      value: String(index), text: choice.label, title: choice.disabled || choice.tip || null,
      disabled: Boolean(choice.disabled) && !sameValue(choice.value, field.value),
      class: choice.missing ? 'missing' : null,
    })));
    const current = field.choices.findIndex((c) => sameValue(c.value, field.value));
    select.value = String(Math.max(current, 0));
  }

  const sameValue = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);

  function boolEditor(field) {
    const box = h('input', { type: 'checkbox' });
    box.checked = field.value === true;
    if (field.enabled === false) box.disabled = true;
    box.addEventListener('change', () => commit(field, { value: box.checked }).then((ok) => { if (!ok) revert(box); }));
    return box;
  }

  function checkListEditor(field) {
    const list = h('div', { class: 'fs-checks' });
    fillChecks(list, field);
    return list;
  }

  function fillChecks(list, field) {
    const checked = new Set(field.value || []);
    if (!field.choices.length) { list.replaceChildren(h('span', { class: 'empty', text: '(nothing to select)' })); return; }
    list.replaceChildren(...field.choices.map((choice) => {
      const box = h('input', { type: 'checkbox' });
      box.checked = checked.has(choice.value);
      if (field.enabled === false) box.disabled = true;
      box.addEventListener('change', () => {
        let value = (field.value || []).slice();
        if (box.checked) value = field.single ? [choice.value] : value.concat([choice.value]);
        else value = value.filter((v) => v !== choice.value);
        commit(field, { value }).then((ok) => { if (!ok) revert(list); });
      });
      return h('label', { class: choice.missing ? 'missing' : null, title: choice.tip || null }, box, choice.label);
    }));
  }

  // show the stored value again after a refused value edit (the row's current field description)
  function revert(node) {
    const row = node.closest('.fs-row');
    const field = row && row._field;
    if (!field) return;
    if (field.kind === 'choice') fillChoices(row.querySelector('select'), field);
    else if (field.kind === 'bool') row.querySelector('input[type=checkbox]').checked = field.value === true;
    else fillChecks(row.querySelector('.fs-checks'), field);
  }

  function editorOf(field) {
    if (field.kind === 'markdown') return markdownEditor(field);
    if (TEXT_KINDS.has(field.kind)) return textEditor(field);
    if (field.kind === 'choice') return choiceEditor(field);
    if (field.kind === 'bool') return boolEditor(field);
    if (field.kind === 'names' || field.kind === 'selection') return checkListEditor(field);
    if (field.kind === 'readonly') return h('div', { class: 'fs-readonly', text: field.text ?? '' });
    throw new Error(`forms.js: no editor for field kind '${field.kind}' (${field.key})`);
  }

  function fieldRow(field) {
    const label = h('div', { class: 'fs-label', text: labelText(field), title: field.tip || null });
    const editor = editorOf(field);
    if (field.tip && editor.setAttribute && !editor.title) editor.title = field.tip;
    const row = h('div', { class: `fs-row${field.secondary ? ' secondary' : ''}`, dataset: { key: field.key } },
                  label, h('div', { class: 'fs-cell' }, editor, h('div', { class: 'fs-error', hidden: true })));
    row._field = field;
    return row;
  }

  /* ---------------------------------------------------------------------------------------------- whole form */
  // fields' identity and shape: equal -> the DOM can be patched in place
  function structureOf(desc) {
    return JSON.stringify([desc.title, desc.summary, desc.details, (desc.sections || []).map((s) => [s.title, s.note,
      s.fields.map((f) => [f.key, f.kind, f.label, f.unit, f.enabled, f.tip, f.secondary,
                          (f.choices || []).map((c) => [c.value, c.label, c.disabled, c.missing])])])]);
  }

  function build(desc) {
    const parts = [];
    if (desc.summary) parts.push(h('div', { class: 'fs-summary' }, plainBlocks(desc.summary)));
    parts.push(h('div', { class: 'fs-issues' }));
    for (const section of desc.sections || []) {
      if (!section.title && !section.note && !section.fields.length) continue;
      parts.push(h('div', { class: `fs-section${section.title ? '' : ' untitled'}` },
        section.title ? h('div', { class: 'fs-section-title', text: section.title }) : null,
        section.note ? h('div', { class: 'fs-note' }, plainBlocks(section.note)) : null,
        section.fields.map(fieldRow)));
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
      const key = input.dataset.key;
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
    for (const section of desc.sections || []) {
      for (const field of section.fields) {
        const row = rowOf(field.key);
        if (!row) continue;
        row._field = field;
        const keep = kept.get(field.key);
        if (TEXT_KINDS.has(field.kind)) {
          const text = field.text ?? '';
          S.committed.set(field.key, text);
          if (field.kind === 'markdown') {
            const wrap = row.querySelector('.fs-cell > div');
            if (!keep && wrap._setText) wrap._setText(text);
          } else {
            const input = row.querySelector('input[type=text], textarea');
            if (!keep || !keep.dirty) { if (input.value !== text) input.value = text; input.classList.remove('dirty'); }
            const readback = row.querySelector('.fs-readback');
            if (readback) readback.textContent = field.readback || '';
          }
        } else if (field.kind === 'choice') {
          fillChoices(row.querySelector('select'), field);
        } else if (field.kind === 'bool') {
          row.querySelector('input[type=checkbox]').checked = field.value === true;
        } else if (field.kind === 'names' || field.kind === 'selection') {
          fillChecks(row.querySelector('.fs-checks'), field);
        } else if (field.kind === 'readonly') {
          row.querySelector('.fs-readonly').textContent = field.text ?? '';
        }
        // a committed value supersedes the refusal of an earlier attempt
        if (!(keep && keep.dirty)) S.errors.delete(field.key);
        showFieldError(field.key);
      }
    }
    fillIssues(desc);
  }

  function rebuild(host, desc) {
    const kept = captureInputs();
    const details = S.root && S.root.querySelector('.fs-details');
    if (details) S.detailsOpen = details.open;
    S.committed.clear();
    for (const section of desc.sections || []) {
      for (const field of section.fields) if (TEXT_KINDS.has(field.kind)) S.committed.set(field.key, field.text ?? '');
    }
    const root = build(desc);
    S.swapping = true;   // a focused input removed with the old DOM must not commit on its blur
    try {
      if (S.root && S.root.parentNode === host) S.root.replaceWith(root);
      else host.replaceChildren(root);
      S.root = root;
      fillIssues(desc);
      for (const section of desc.sections || []) for (const field of section.fields) showFieldError(field.key);
      restoreInputs(kept);
    } finally {
      S.swapping = false;
    }
  }

  function show(host, text) {
    const desc = JSON.parse(text);
    if (desc.fallback) {
      S.desc = desc; S.descText = text; S.structure = '';
      S.root = h('div', { class: 'fs-fallback' });
      host.replaceChildren(S.root);
      const OS = window.OS;
      if (OS && typeof OS.genericForm === 'function') OS.genericForm(S.root, S.path, OS.state);
      else S.root.textContent = `No form for this node in the browser yet (${desc.reason}).`;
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
    S.fetching = fetchDescription(S.path).then((text) => {
      if (key !== S.key || host !== S.host) return;
      if (text !== S.descText || !S.root || !S.root.isConnected) show(host, text);
    }).catch((e) => {
      if (key !== S.key) return;
      if (e.message.includes('no node')) return;   // the node was deleted: the tree selects another one
      reportError('Settings form failed', e.message, e.traceback);
    }).finally(() => {
      S.fetching = null;
      if (S.refetch) { S.refetch = false; scheduleFetch(); }
    });
  }

  function described(path) {
    if (!Array.isArray(path) || !path.length) return false;
    if (!DESCRIBED.has(path[0])) return false;
    return !(path.length === 1 && ROOT_FALLBACK.has(path[0]));
  }

  /* OS.formRenderer: (el, nodePath, state) -> true when this module shows the form */
  function formRenderer(el, nodePath, state) {
    if (!described(nodePath)) return false;
    injectStyles();
    const key = pathKey(nodePath);
    const version = state ? state.version : null;
    if (key !== S.key || el !== S.host) {
      S.key = key; S.path = nodePath.slice(); S.host = el; S.version = version;
      S.desc = null; S.descText = ''; S.structure = ''; S.errors.clear(); S.committed.clear(); S.root = null;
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
    if (state.version !== S.version) { S.version = state.version; scheduleFetch(); }
  }

  function install() {
    const OS = os();
    OS.formRenderer = formRenderer;
    if (typeof OS.on === 'function') OS.on('state', onState);
    OS.forms = { markdownHtml, refresh: scheduleFetch };   // shared: other panels render model Markdown the same way
  }

  if (window.OS) install();
  else window.addEventListener('DOMContentLoaded', install);   // os() throws there when app.js defined no OS
})();
