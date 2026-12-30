/* Compare methods dialog: the solver choices of one step of the solve flow, run one after the other by the server, with
   their times, memory and results. The solve flow opens it: window.openMethodCompare(stepKey). Every rule, text and
   number is the server's (open_sol/web/method_compare_api.py): this file ticks, sends and lays out.
   Closing the dialog leaves a comparison running; opening it again, for any step, shows the running or the last one of
   that step. The state is read again after every 'method_compare' event while the dialog is open. */
(function () {
  'use strict';

  const ROUTE = '/api/method_compare';
  const M = { dialog: null, step: '', info: null, boxes: [], inputs: {}, nodes: {}, drawn: null, reading: false, again: false };

  const STYLE = `
.dialog:has(.mc-body) { width: min(1160px, 94vw); }
.mc-body summary { cursor: pointer; }
.mc-body { overflow: auto; min-height: 0; padding: 10px 14px; font-size: 13px; }
.mc-body p { margin: 0 0 8px; }
.mc-body .intro, .mc-body .hint { color: var(--ink-2); }
.mc-body h4 { margin: 10px 0 4px; font-size: 12.5px; color: var(--ink-2); }
.mc-choice { display: flex; gap: 7px; align-items: baseline; padding: 1px 0; }
.mc-choice.off { color: var(--ink-3); }
.mc-choice .note { font-size: 11.5px; color: var(--ink-3); }
.mc-fields { display: flex; gap: 14px; flex-wrap: wrap; margin: 10px 0; }
.mc-fields label { display: flex; gap: 6px; align-items: center; }
.mc-fields input { width: 80px; }
.mc-message { white-space: pre-line; margin: 0 0 8px; }
.mc-message:empty { margin: 0; }
.mc-message.bad { color: var(--error); }
.mc-tables { overflow-x: auto; }
.mc-table { border-collapse: collapse; font-size: 12px; margin-bottom: 8px; min-width: 100%; }
.mc-table th, .mc-table td { border-bottom: 1px solid var(--rule); padding: 3px 8px; text-align: left; vertical-align: top;
  white-space: nowrap; font-variant-numeric: tabular-nums; }
.mc-table tr.best td:first-child { font-weight: 650; box-shadow: inset 3px 0 0 var(--accent); }
.mc-table td.name { white-space: normal; min-width: 210px; }
.mc-table .label { font-size: 11px; font-weight: 400; color: var(--ink-3); }
.mc-fields .hint { font-size: 11.5px; color: var(--ink-3); }
.mc-table td.note { white-space: normal; color: var(--ink-2); font-size: 11.5px; border-bottom: 1px solid var(--rule); }
.mc-table tr.noted > td { border-bottom: none; }
.mc-table td.warning { color: var(--error); }
.mc-table td:last-child { position: sticky; right: 0; background: var(--panel); }
.mc-table button { font-size: 11.5px; padding: 1px 7px; }
.mc-body details:not(.setup) { margin-top: 6px; color: var(--ink-3); font-size: 11.5px; }`;

  function h(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === 'class') node.className = value;
      else if (key === 'text') node.textContent = value;
      else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? '' : value);
    }
    for (const child of children.flat(Infinity)) if (child !== null && child !== undefined && child !== false) node.append(child);
    return node;
  }

  const isOpen = () => !!(M.dialog && M.dialog.open);
  const refused = (e) => { if (isOpen()) { say(e.message || String(e), true); } else OS.notice(e.message || String(e), true); };

  async function post(name, values) {
    const reply = await OS.post(`${ROUTE}/${name}`, values);
    if (reply.refused) throw new Error(reply.refused);
    return reply;
  }

  function say(text, bad) {
    M.nodes.message.textContent = text || '';
    M.nodes.message.classList.toggle('bad', !!bad);
  }

  // ---- the choices ----
  function choiceRow(choice) {
    const box = h('input', { type: 'checkbox', checked: choice.checked, disabled: !choice.enabled });
    if (choice.enabled) M.boxes.push([box, choice.row]);
    return h('label', { class: `mc-choice${choice.enabled || choice.checked ? '' : ' off'}`, title: choice.tip }, box,
             h('span', { text: choice.text }), choice.note ? h('span', { class: 'note', text: choice.note }) : null);
  }

  function field(entry) {
    M.inputs[entry.key] = h('input', { type: 'text', value: entry.value });
    return h('label', { title: entry.tip }, h('span', { text: entry.label }), M.inputs[entry.key],
             entry.hint ? h('span', { class: 'hint', text: entry.hint }) : null);
  }

  function build(info) {
    M.boxes = []; M.inputs = {};
    const texts = info.texts, n = M.nodes = {};
    const button = (name, run, primary) => (n[name] = h('button', { text: texts[name], class: primary ? 'primary' : null,
                                                                     onclick: () => run().catch(refused) }));
    n.setup = h('details', { open: true, class: 'setup' }, h('summary', { text: texts.setup }), h('p', { class: 'intro', text: info.intro }), h('p', { text: info.in_use }),
                info.groups.map((group) => [h('h4', { text: group.label }), group.choices.map(choiceRow)]),
                info.unfit.texts.length ? h('details', {}, h('summary', { text: info.unfit.label }),
                                            info.unfit.texts.map((text) => h('div', { text }))) : null,
                h('div', { class: 'mc-fields' }, info.fields.map(field)));
    n.message = h('div', { class: 'mc-message' });
    n.tables = h('div', { class: 'mc-tables' });
    n.conclusion = h('div', {});
    const close = h('button', { text: texts.close, onclick: () => M.dialog.close() });
    return [h('header', {}, h('span', { text: info.title })),
            h('div', { class: 'mc-body' }, n.message, n.tables, n.conclusion, n.setup),
            h('footer', {}, button('save', save), button('page', openPage), h('span', { class: 'grow' }), close,
              button('cancel', () => post('cancel', {})), button('confirm', () => start(true), true),
              button('start', () => start(false), true))];
  }

  // ---- what the server does ----
  async function start(confirmed) {
    const fields = Object.fromEntries(Object.entries(M.inputs).map(([key, input]) => [key, input.value]));
    say('');
    if (OS.flushEdits) await OS.flushEdits();
    await post('start', { step: M.step, confirmed, fields,
                                      rows: M.boxes.filter(([box]) => box.checked).map(([, row]) => row) });
  }

  async function openPage() {
    if (!window.open(`${ROUTE}/page`, '_blank')) OS.notice(M.info.texts.page, true);
  }

  async function save() {
    const folder = await OS.fileDialog({ mode: 'folder', kind: 'export', title: M.info.title });
    if (folder !== null) OS.notice((await post('save', { folder })).text);
  }

  async function use(row) {
    if (OS.flushEdits) await OS.flushEdits();
    OS.notice((await post('use', { row })).text);
    M.dialog.close();
    OS.refresh();
  }

  function table(section, columns) {
    const body = section.rows.flatMap((row) => {
      const last = row.cells.length - 1;
      const name = h('td', { class: 'name' }, h('div', { text: row.name }),
                     h('div', { class: 'label', text: row.label }));
      const cells = row.cells.map((text, i) => h('td', {
        text, class: i === last && row.level === 'warning' ? 'warning' : null,
      }));
      const action = h('td', { title: row.use_tip },
                       row.use ? h('button', { text: M.info.texts.use, onclick: () => use(row.use).catch(refused) }) : null);
      const classes = [row.best ? 'best' : '', row.note ? 'noted' : ''].join(' ').trim();
      return [h('tr', { class: classes || null }, name, cells, action),
              row.note ? h('tr', {}, h('td', { class: 'note', colspan: row.cells.length + 2, text: row.note })) : null];
    });
    return [section.title ? h('h4', { text: section.title }) : null,
            h('table', { class: 'mc-table' }, h('thead', {}, h('tr', {}, columns.map((text) => h('th', { text })), h('th'))),
              h('tbody', {}, body))];
  }

  function draw(state) {
    const n = M.nodes, mine = state.step === M.step || state.busy;   // the last one of another step is not shown
    const shown = mine ? state : { state: '', message: '', progress: '', columns: [], sections: [], conclusion: [] };
    n.setup.hidden = !!shown.busy || shown.state === 'confirm';
    if (shown.state !== M.drawn) n.setup.open = !shown.page;   // folded away under a result, until it is opened
    M.drawn = shown.state;
    if (shown.message || shown.progress || shown.busy || !n.message.classList.contains('bad')) {
      say([shown.message, shown.progress].filter(Boolean).join('\n'), shown.bad);
    }
    n.tables.replaceChildren(...shown.sections.flatMap((section) => table(section, shown.columns)).filter(Boolean));
    n.conclusion.replaceChildren(...shown.conclusion.map((text) => h('p', { text })));
    n.start.hidden = !!shown.busy || shown.state === 'confirm';
    n.confirm.hidden = shown.state !== 'confirm';
    n.cancel.hidden = !shown.busy && shown.state !== 'confirm';
    n.page.hidden = n.save.hidden = !shown.page;
  }

  async function refresh() {   // one read at a time; an event during it asks for another
    if (M.reading) { M.again = true; return; }
    M.reading = true;
    try {
      do {
        M.again = false;
        const state = await OS.api(`${ROUTE}/state`);
        if (isOpen()) draw(state);
      } while (M.again);
    } finally { M.reading = false; }
  }

  async function openDialog(step) {
    if (OS.flushEdits) await OS.flushEdits();
    const info = await OS.api(`${ROUTE}?step=${encodeURIComponent(step)}`);
    if (isOpen()) M.dialog.close();
    M.step = step; M.info = info; M.drawn = null;
    M.dialog = OS.modal(build(info), null);
    draw({ step, state: '', sections: [], conclusion: [], columns: [] });
    await refresh();
  }

  window.openMethodCompare = (step) => {
    openDialog(step).catch((e) => OS.showError(e.message || String(e), e.traceback));
  };

  document.head.append(h('style', { text: STYLE }));
  OS.on('method_compare', () => { if (isOpen()) refresh().catch(refused); });
}());
