"""Self-contained HTML app page (api.app_page; `python -m open_sol app --html`): one control per app input (slider,
menu or check box) over a precomputed grid of runs, showing each run's value outputs and images (PNG embedded as
base64), flat or laid out by the app layout (groups, collapsible sections, tabs, rows, columns, output grids, text
and Markdown blocks). No canvas, WebGL or page_common.js: the template is inline here (no package-data file). The
layout skeleton is HTML written here with every text escaped (Markdown blocks arrive as safe HTML from the caller);
the script fills its slots, setting every text through textContent, never innerHTML. viz never imports model: the
caller hands a plain dict (write_app_page; model.app.app_page_data builds it)."""
import html
import json
import math

from .page_common import write_page

_DATA_MARKER = '/*__APP_DATA__*/'
_BODY_MARKER = '<!--__APP_BODY__-->'
_FLAT_BODY = """<div id="inputs"></div>
<div id="status"></div>
<table id="values"><thead><tr><th>Output</th><th>Value</th><th>Unit</th><th>Reference</th></tr></thead>
<tbody></tbody></table>
<div class="images" id="images"></div>"""
_LAYOUT_KINDS = ('input', 'output', 'text', 'markdown', 'group', 'section', 'tabs', 'row', 'column', 'grid')

_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>open_sol app</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 1.5em auto; max-width: 70em; padding: 0 1em; color: #222; }
  h1 { font-size: 1.4em; margin-bottom: 0.2em; }
  #description { color: #555; white-space: pre-wrap; }
  .input { display: grid; grid-template-columns: 16em 1fr 10em; gap: 1em; align-items: center; margin: 0.4em 0; }
  .input input { width: 100%; }
  .value { font-variant-numeric: tabular-nums; text-align: right; }
  #status { margin: 0.8em 0; color: #a00; white-space: pre-wrap; }
  table { border-collapse: collapse; margin: 1em 0; }
  td, th { border-bottom: 1px solid #ddd; padding: 0.3em 0.8em; text-align: left; }
  td.number { text-align: right; font-variant-numeric: tabular-nums; }
  .images { display: flex; flex-wrap: wrap; gap: 1em; }
  figure { margin: 0; max-width: 100%; }
  figure img { max-width: 100%; border: 1px solid #ddd; }
  figcaption { color: #555; font-size: 0.9em; }
  .error { color: #a00; }
  .group { border: 1px solid #ccc; border-radius: 4px; margin: 0.6em 0; padding: 0.4em 0.8em; min-width: 0; }
  .group > legend { font-weight: 600; padding: 0 0.3em; }
  .section { border: 1px solid #ddd; border-radius: 4px; margin: 0.6em 0; padding: 0.3em 0.8em; }
  .section > summary { cursor: pointer; font-weight: 600; }
  .tab-bar { display: flex; flex-wrap: wrap; gap: 0.2em; border-bottom: 1px solid #ccc; margin-top: 0.6em; }
  .tab-button { border: 1px solid #ccc; border-bottom: none; background: #f4f4f4; padding: 0.3em 0.9em;
                cursor: pointer; border-radius: 4px 4px 0 0; font: inherit; }
  .tab-button.active { background: #fff; font-weight: 600; }
  .tab-panel { padding: 0.4em 0; }
  .row { display: flex; flex-wrap: wrap; gap: 1em; align-items: flex-start; }
  .row > * { flex: 1 1 0; min-width: 14em; }
  .column { display: flex; flex-direction: column; gap: 0.4em; }
  .grid { display: grid; gap: 1em; margin: 0.6em 0; }
  .text { white-space: pre-wrap; margin: 0.4em 0; }
  .markdown { margin: 0.4em 0; }
  #layout .input { grid-template-columns: minmax(8em, 1fr) 2fr minmax(5em, auto); }
  .value-card { display: flex; flex-wrap: wrap; gap: 0.6em; align-items: baseline; margin: 0.3em 0; }
  .value-card .number { font-variant-numeric: tabular-nums; font-weight: 600; }
  .value-card .unit, .value-card .reference { color: #555; }
</style>
</head>
<body>
<h1 id="title"></h1>
<div id="description"></div>
<!--__APP_BODY__-->
<script>
"use strict";
const DATA = /*__APP_DATA__*/;
function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function formatNumber(value) {
  if (value === null || value === undefined) return 'n/a';
  return Number(value).toPrecision(6).replace(/(\\.\\d*?)0+(e|$)/, '$1$2').replace(/\\.(e|$)/, '$1');
}
document.title = DATA.title;
document.getElementById('title').textContent = DATA.title;
document.getElementById('description').textContent = DATA.description;
const positions = DATA.inputs.map(input => input.start);
const valueLabels = [];
function discrete(input) { return input.widget === 'combo' || input.widget === 'checkbox'; }
function inputControl(input, k) {
  if (input.widget === 'combo') {
    const select = element('select');
    input.values.forEach((value, index) => {
      const option = element('option', '', (input.labels && input.labels[index]) || formatNumber(value));
      option.value = String(index);
      select.append(option);
    });
    select.value = String(input.start);
    select.addEventListener('change', () => { positions[k] = Number(select.value); show(); });
    return select;
  }
  if (input.widget === 'checkbox') {   // values [0, 1]
    const box = element('input');
    box.type = 'checkbox';
    box.checked = input.start === 1;
    box.addEventListener('change', () => { positions[k] = box.checked ? 1 : 0; show(); });
    return box;
  }
  const slider = element('input');   // 'slider' and 'number': a slider over the grid values
  slider.type = 'range';
  slider.min = 0;
  slider.max = input.values.length - 1;
  slider.step = 1;
  slider.value = input.start;
  slider.addEventListener('input', () => { positions[k] = Number(slider.value); show(); });
  return slider;
}
DATA.inputs.forEach((input, k) => {
  const row = element('div', 'input');
  const label = element('label', '', input.label + (input.unit ? ' [' + input.unit + ']' : ''));
  label.title = input.description || input.parameter;
  const value = element('span', 'value');
  valueLabels.push(value);
  row.append(label, inputControl(input, k), value);
  (document.getElementById('app-input-' + input.parameter) || document.getElementById('inputs')).append(row);
});
const valueRows = {};
const figures = {};
DATA.outputs.forEach(output => {
  const slot = document.getElementById('app-output-' + output.name);
  if (output.kind === 'value' && slot) {
    const card = element('div', 'value-card');
    const value = element('span', 'number');
    const reference = element('span', 'reference');
    card.append(element('span', 'value-label', output.label), value, element('span', 'unit', output.unit),
                reference);
    slot.append(card);
    valueRows[output.name] = {value, reference, prefix: '(reference '};
  } else if (output.kind === 'value') {
    const row = element('tr');
    const cells = [element('td', '', output.label), element('td', 'number'), element('td', '', output.unit),
                   element('td', 'number')];
    row.append(...cells);
    document.querySelector('#values tbody').append(row);
    valueRows[output.name] = {value: cells[1], reference: cells[3], prefix: ''};
  } else {
    const figure = element('figure');
    const image = element('img');
    image.alt = output.label;
    const caption = element('figcaption', '', output.label);
    figure.append(image, caption);
    (slot || document.getElementById('images')).append(figure);
    figures[output.name] = {image, caption, label: output.label};
  }
});
const valuesTable = document.getElementById('values');
if (valuesTable && !valuesTable.querySelector('tbody tr')) valuesTable.hidden = true;
document.querySelectorAll('.tabs').forEach(tabs => {
  const buttons = Array.from(tabs.querySelectorAll(':scope > .tab-bar > .tab-button'));
  const panels = Array.from(tabs.querySelectorAll(':scope > .tab-panel'));
  function select(index) {
    buttons.forEach((button, k) => button.classList.toggle('active', k === index));
    panels.forEach((panel, k) => { panel.hidden = k !== index; });
  }
  buttons.forEach((button, k) => button.addEventListener('click', () => select(k)));
  select(0);
});
function runIndex() {
  return DATA.inputs.reduce((index, input, k) => index * input.values.length + positions[k], 0);
}
function show() {
  DATA.inputs.forEach((input, k) => {
    valueLabels[k].textContent = discrete(input) ? '' : formatNumber(input.values[positions[k]]);
  });
  const run = DATA.runs[runIndex()];
  const notes = [];
  if (run.status !== 'completed') notes.push('Run ' + run.status + (run.message ? ': ' + run.message : ''));
  Object.entries(run.errors || {}).forEach(([name, message]) => notes.push(name + ': ' + message));
  document.getElementById('status').textContent = notes.join('\\n');
  Object.entries(valueRows).forEach(([name, row]) => {
    const entry = (run.values || {})[name];
    row.value.textContent = entry ? formatNumber(entry.value) : 'n/a';
    const reference = entry && entry.reference !== null ? formatNumber(entry.reference) : '';
    row.reference.textContent = reference && row.prefix ? row.prefix + reference + ')' : reference;
  });
  Object.entries(figures).forEach(([name, figure]) => {
    const png = (run.images || {})[name];
    figure.image.hidden = !png;
    if (png) figure.image.src = 'data:image/png;base64,' + png;
    figure.caption.textContent = png ? figure.label : figure.label + ': not available for this run';
    figure.caption.className = png ? '' : 'error';
  });
}
show();
</script>
</body>
</html>
"""


def _finite(value):
    """JSON-ready copy: non-finite floats -> None (allow_nan=False refuses them)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _node_html(node) -> str:
    """HTML of one plain layout node (model.app_layout.layout_plain): input / output slots the script fills, escaped
    text, the caller's safe Markdown HTML, containers around their children."""
    kind = node['kind']
    if kind not in _LAYOUT_KINDS:
        raise ValueError(f'unknown layout node kind {kind!r}')
    if kind in ('input', 'output'):
        return f'<div class="slot" id="app-{kind}-{html.escape(node["name"], quote=True)}"></div>'
    if kind == 'text':
        return f'<p class="text">{html.escape(node["text"])}</p>'
    if kind == 'markdown':
        return f'<div class="markdown">{node["html"]}</div>'
    if kind == 'tabs':
        buttons = ''.join(f'<button type="button" class="tab-button" role="tab">{html.escape(tab["title"])}</button>'
                          for tab in node['children'])
        panels = ''.join(f'<div class="tab-panel" role="tabpanel"{"" if index == 0 else " hidden"}>\n'
                         f'{_layout_html(tab["children"])}\n</div>' for index, tab in enumerate(node['children']))
        return f'<div class="tabs"><div class="tab-bar" role="tablist">{buttons}</div>\n{panels}</div>'
    if kind == 'grid':
        cells = ''.join(f'<div class="cell" style="grid-column: span {int(child["span"])}">{_node_html(child)}</div>'
                        for child in node['children'])
        return (f'<div class="grid" style="grid-template-columns: repeat({int(node["columns"])}, minmax(0, 1fr))">'
                f'{cells}</div>')
    children = _layout_html(node['children'])
    title = html.escape(node['title'])
    if kind == 'group':
        legend = f'<legend>{title}</legend>' if title else ''
        return f'<fieldset class="group">{legend}\n{children}\n</fieldset>'
    if kind == 'section':
        return (f'<details class="section"{"" if node["collapsed"] else " open"}><summary>{title}</summary>\n'
                f'<div class="section-body">\n{children}\n</div></details>')
    return f'<div class="{kind}">\n{children}\n</div>'   # row / column


def _layout_html(nodes) -> str:
    return '\n'.join(_node_html(node) for node in nodes)


def write_app_page(path, page) -> str:
    """Write the app page; page = {'title', 'description', 'inputs': [{'parameter', 'label', 'unit', 'description',
    'widget': 'slider' | 'number' | 'combo' | 'checkbox', 'labels': combo texts per value or None, 'values': grid
    values, 'start': index of the shown value}], 'outputs': [{'name', 'kind', 'label', 'unit'}], 'layout': None (the
    flat page) or the plain layout nodes (model.app_layout.layout_plain: every input and output placed once, markdown
    nodes with their safe 'html'), 'runs': [{'status', 'message', 'values': {name: {'value', 'reference'}}, 'images':
    {name: base64 PNG text}, 'errors': {name: text}}] in grid order (the last input varies fastest)}. ValueError when
    the run count is not the grid size or the layout does not hold exactly one slot per input and output. Returns the
    path written (page_common.write_page)."""
    expected = math.prod(len(item['values']) for item in page['inputs'])
    if len(page['runs']) != expected:
        raise ValueError(f"{len(page['runs'])} runs for a grid of {expected}")
    for item in page['inputs']:
        if not 0 <= item['start'] < len(item['values']):
            raise ValueError(f"input {item['parameter']}: start {item['start']} outside its {len(item['values'])} "
                             'values')
    layout = page.get('layout')
    if layout is None:
        body = _FLAT_BODY
    else:
        body = '<div id="status"></div>\n<div id="layout">\n' + _layout_html(layout) + '\n</div>'
        for kind, names in (('input', [item['parameter'] for item in page['inputs']]),
                            ('output', [item['name'] for item in page['outputs']])):
            counts = {name: body.count(f'id="app-{kind}-{html.escape(name, quote=True)}"') for name in names}
            wrong = {name: count for name, count in counts.items() if count != 1}
            if wrong:
                raise ValueError(f'the page layout must hold one slot per {kind}; slots found: {wrong}')
    data = {key: value for key, value in page.items() if key != 'layout'}   # the layout is the body's skeleton
    # every '<' as \\u003c: no '</script' or '<!--' can end the data's script element (nor spell the body marker)
    text = json.dumps(_finite(data), separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    for marker in (_DATA_MARKER, _BODY_MARKER):
        if _TEMPLATE.count(marker) != 1:
            raise RuntimeError(f'the app page template holds {marker} {_TEMPLATE.count(marker)} times')
    # data first: model text in the body may spell the data marker, the escaped data never the body marker
    return write_page(path, _TEMPLATE.replace(_DATA_MARKER, text, 1).replace(_BODY_MARKER, body, 1))
