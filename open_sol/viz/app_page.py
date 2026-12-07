"""Self-contained HTML app page (api.app_page; `python -m open_sol app --html`): one slider per app input over a
precomputed grid of runs, showing each run's value outputs and images (PNG embedded as base64). No canvas, WebGL or
page_common.js: the template is inline here (no package-data file) and every text reaches the page through
textContent, never innerHTML. viz never imports model: the caller hands a plain dict (write_app_page)."""
import json
import math

from .page_common import write_page

_DATA_MARKER = '/*__APP_DATA__*/'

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
</style>
</head>
<body>
<h1 id="title"></h1>
<div id="description"></div>
<div id="inputs"></div>
<div id="status"></div>
<table id="values"><thead><tr><th>Output</th><th>Value</th><th>Unit</th><th>Reference</th></tr></thead>
<tbody></tbody></table>
<div class="images" id="images"></div>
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
DATA.inputs.forEach((input, k) => {
  const row = element('div', 'input');
  const label = element('label', '', input.label + (input.unit ? ' [' + input.unit + ']' : ''));
  label.title = input.description || input.parameter;
  const slider = element('input');
  slider.type = 'range';
  slider.min = 0;
  slider.max = input.values.length - 1;
  slider.step = 1;
  slider.value = input.start;
  slider.addEventListener('input', () => { positions[k] = Number(slider.value); show(); });
  const value = element('span', 'value');
  valueLabels.push(value);
  row.append(label, slider, value);
  document.getElementById('inputs').append(row);
});
const valueRows = {};
const figures = {};
DATA.outputs.forEach(output => {
  if (output.kind === 'value') {
    const row = element('tr');
    const cells = [element('td', '', output.label), element('td', 'number'), element('td', '', output.unit),
                   element('td', 'number')];
    row.append(...cells);
    document.querySelector('#values tbody').append(row);
    valueRows[output.name] = cells;
  } else {
    const figure = element('figure');
    const image = element('img');
    image.alt = output.label;
    const caption = element('figcaption', '', output.label);
    figure.append(image, caption);
    document.getElementById('images').append(figure);
    figures[output.name] = {image, caption, label: output.label};
  }
});
if (!Object.keys(valueRows).length) document.getElementById('values').hidden = true;
function runIndex() {
  return DATA.inputs.reduce((index, input, k) => index * input.values.length + positions[k], 0);
}
function show() {
  DATA.inputs.forEach((input, k) => { valueLabels[k].textContent = formatNumber(input.values[positions[k]]); });
  const run = DATA.runs[runIndex()];
  const notes = [];
  if (run.status !== 'completed') notes.push('Run ' + run.status + (run.message ? ': ' + run.message : ''));
  Object.entries(run.errors || {}).forEach(([name, message]) => notes.push(name + ': ' + message));
  document.getElementById('status').textContent = notes.join('\\n');
  Object.entries(valueRows).forEach(([name, cells]) => {
    const entry = (run.values || {})[name];
    cells[1].textContent = entry ? formatNumber(entry.value) : 'n/a';
    cells[3].textContent = entry && entry.reference !== null ? formatNumber(entry.reference) : '';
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


def write_app_page(path, page) -> str:
    """Write the app page; page = {'title', 'description', 'inputs': [{'parameter', 'label', 'unit', 'description',
    'values': grid values, 'start': index of the shown value}], 'outputs': [{'name', 'kind', 'label', 'unit'}],
    'runs': [{'status', 'message', 'values': {name: {'value', 'reference'}}, 'images': {name: base64 PNG text},
    'errors': {name: text}}] in grid order (the last input varies fastest)}. ValueError when the run count is not
    the grid size. Returns the path written (page_common.write_page)."""
    expected = math.prod(len(item['values']) for item in page['inputs'])
    if len(page['runs']) != expected:
        raise ValueError(f"{len(page['runs'])} runs for a grid of {expected}")
    for item in page['inputs']:
        if not 0 <= item['start'] < len(item['values']):
            raise ValueError(f"input {item['parameter']}: start {item['start']} outside its {len(item['values'])} "
                             'values')
    # every '<' as \\u003c: no '</script' or '<!--' can end the data's script element
    text = json.dumps(_finite(page), separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    if _TEMPLATE.count(_DATA_MARKER) != 1:
        raise RuntimeError(f'the app page template holds {_DATA_MARKER} {_TEMPLATE.count(_DATA_MARKER)} times')
    return write_page(path, _TEMPLATE.replace(_DATA_MARKER, text, 1))
