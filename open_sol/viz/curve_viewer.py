"""Self-contained HTML page of curves and tables (curve_viewer.html): the plots of a result with values at the pointer,
switchable series, linear / logarithmic axes and zoom, below them the table of values (sorting, CSV) and the notes.

`write_curve_viewer` packs CurvePlots, one per entry of the page's Show list: an 'xy' result is drawn as its figure is
(result_plots.xy_layout), of a 'table' result the page draws the columns the reader chooses. The plot widget is the one
of the web GUI (web/static/plot.js, OSPlot), embedded: the page needs no network. Numbers stay in the units of the
result (float64); the page divides them by the scale of an axis for the eye and exports them undivided."""
import base64
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .curve_figure import _CHOICES as STYLE_CHOICES
from .curve_figure import PlotStyle
from .page_common import figure_rules, figure_settings, write_data_page
from .result_plots import _axis_scale, in_shown_units, real_series, xy_layout

TEMPLATE_FILE = 'curve_viewer.html'
DATA_MARKER = '/*__CURVE_DATA__*/null'
PLOT_MARKER = '/*__OS_PLOT__*/'
PLOT_FILE = Path(__file__).resolve().parent.parent / 'web' / 'static' / 'plot.js'
FORMAT = 'open_sol.curve_viewer'
FORMAT_VERSION = 1
# Plot settings of page_common this page offers (axis limits in the units of the result, y on the first panel)
CURVE_FIGURE_KEYS = ('font_size', 'title_size', 'title', 'x_min', 'x_max', 'y_min', 'y_max', 'background',
                     'export_scale', 'temperature_unit')
MAX_ROWS = 20_000              # rows of a table on the page; of a longer one every k-th, with a note
MAX_TABLE_NUMBERS = 2_000_000  # rows x columns of the tables of a page, shared by its plots
MAX_CURVE_POINTS = 20_000      # of a curve with more samples: the extremes of as many stretches as fit
MAX_POINTS = 1_000_000         # of all curves of a page that are thinned, shared by its plots
_MOST_PANELS, _MOST_COLUMNS = 3, 8   # a table with more units or columns opens on the columns of its first unit
SERIES_COLORS = ('#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22',
                 '#17becf')    # matplotlib's cycle, as in the figures


@dataclass
class CurvePlot:
    """One entry of the page's Show list: an 'xy' or 'table' result dict; curves: analytic curves [(label, abscissa,
    values, series)] in the result's units, dashed over an 'xy' result; notes / warnings: texts shown beside it. A
    'table' result may name the columns it opens on ('opens_on', drawn over the row): its rows are things, not samples of a curve, and are
    not joined over the row."""
    label: str
    result: dict
    curves: tuple = ()
    notes: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


# ---- packing ----
def _b64(values):
    return base64.b64encode(np.ascontiguousarray(values, dtype='<f8').tobytes()).decode('ascii')


def _kept_rows(n_rows, n_columns, n_plots):
    """(step, note) of the table rows on the page: every step-th, the note '' for all of them."""
    limit = max(2, min(MAX_ROWS, MAX_TABLE_NUMBERS // max(n_columns * n_plots, 1)))
    step = max(1, math.ceil(n_rows / limit))
    if step == 1:
        return 1, ''
    return step, (f'The table and its CSV hold one of every {step} of the {n_rows:,} rows, from the first one on. '
                  'open_sol.export_result writes them all.')


def _thinned(x, y, limit):
    """Indices of at most about `limit` samples that keep the picture of a curve: of each stretch its first sample, its
    lowest, its highest and, as a gap, one that is not finite."""
    if y.size <= limit:
        return None
    size = math.ceil(4 * y.size / limit)
    n_stretches = math.ceil(y.size / size)
    padded = np.full(n_stretches * size, np.nan)
    padded[:y.size] = np.where(np.isfinite(x) & np.isfinite(y), y, np.nan)
    stretches = padded.reshape(n_stretches, size)
    gaps = np.isnan(stretches)
    starts = np.arange(n_stretches) * size
    lowest = np.argmin(np.where(gaps, np.inf, stretches), axis=1)
    highest = np.argmax(np.where(gaps, -np.inf, stretches), axis=1)
    with_gap = gaps.any(axis=1)
    kept = np.concatenate([starts, starts + lowest, starts + highest, (starts + np.argmax(gaps, axis=1))[with_gap],
                           [y.size - 1]])
    return np.unique(kept[kept < y.size])


def _number_column(name, unit, values, step, scale=1.0, shown_unit=None):
    values = np.asarray(values, dtype=np.float64)
    return {'name': name, 'unit': unit, 'kind': 'number', 'scale': float(scale),
            'shown_unit': unit if shown_unit is None else shown_unit, 'data': _b64(values[::step])}


def _xy_entry(plot, n_plots):
    """Page entry of an 'xy' result: the panels of its figure over the columns x and series."""
    result = real_series(plot.result)
    layout, notes = xy_layout(result), []
    x = np.asarray(result['x'], dtype=np.float64)
    own_x = result.get('series_x') or {}
    n_series = sum(len(panel['series']) for panel in layout['panels'])
    n_rows = max([x.size] + [len(values) for values in own_x.values()])
    n_columns = 1 + n_series + len(own_x)
    step, note = _kept_rows(n_rows, n_columns, n_plots)
    if note:
        notes.append(note)
    limit = max(400, min(MAX_CURVE_POINTS, MAX_POINTS // max(n_series * n_plots, 1)))
    x_unit = str(result.get('x_unit', ''))
    columns, panels, places, thinned = [], [], {}, 0

    def x_column(name, values):
        columns.append(_number_column(name, x_unit, values, step, layout['x_scale'], layout['x_unit']))
        return len(columns) - 1

    shared = x_column(layout['x_label'], x)
    units = result.get('series_units') or {}
    for panel in layout['panels']:
        entries, temperature = [], bool(result.get('temperature')) and units.get(panel['series'][0][0]) == 'K'
        for position, (name, words, abscissa, values, dashes) in enumerate(panel['series']):
            if abscissa.shape != values.shape:
                raise ValueError(f'series {name!r} has {values.size} values over {abscissa.size} abscissae')
            entry = {'name': name, 'label': str(words), 'color': SERIES_COLORS[position % len(SERIES_COLORS)],
                     'dash': 'solid' if dashes == '-' else 'opendash' if dashes[1][0] > 1 else 'opendot',
                     'x': x_column(f"{layout['x_label']} of {name}", abscissa) if name in own_x else shared}
            columns.append(_number_column(name, str(units.get(name, '')), values, step, panel['scale'],
                                          panel['unit']))
            columns[-1].update({'temperature': True} if temperature else {})
            entry['y'] = len(columns) - 1
            kept = _thinned(abscissa, values, limit)
            if kept is None and step > 1:
                kept = np.arange(values.size)
            if kept is not None:
                entry['data'] = [_b64(abscissa[kept]), _b64(values[kept])]
                thinned += kept.size < values.size
            entries.append(entry)
            places[name] = (entries, entry)
        panels.append({'label': panel['label'], 'unit': panel['unit'], 'scale': panel['scale'], 'series': entries,
                       'temperature': temperature})
    if thinned:
        notes.append(f"{'The curve is' if n_series == 1 else f'{thinned} of {n_series} curves are'} drawn through the "
                     f'lowest and highest of neighbouring samples (about {limit:,} points at most), so every peak '
                     'stays.')
    first = next(iter(places.values()), None)
    for label, abscissa, values, series in plot.curves if first else ():
        entries, own = places.get(series, first)
        entries.append({'name': f'{label} (analytic)', 'label': f'{label} (analytic)', 'color': own['color'],
                        'dash': 'dash', 'analytic': True, 'data': [_b64(np.asarray(abscissa, dtype=np.float64)),
                                                                   _b64(np.asarray(values, dtype=np.float64))]})
    if plot.curves and first:
        notes.append('Dashed: analytic curves, which are not in the table of values.')
    return {'kind': 'xy', 'x_text': layout['x_text'], 'x_unit': layout['x_unit'], 'x_scale': layout['x_scale'],
            'x_label': layout['x_label'], 'log_x': layout['log_x'], 'log_y': layout['log_y'],
            'points': bool(layout['points']), 'panels': panels, 'columns': columns, 'n_rows': int(n_rows),
            'step': step, 'notes': notes}


def _plain(value):
    return value.item() if isinstance(value, np.generic) else value


def _table_columns(result):
    """[(name, unit, cells)] of a 'table' result, short rows filled up; a column with complex numbers as two."""
    names, rows = [str(name) for name in result['columns']], result['rows']
    units = [str(unit) for unit in result.get('units') or [''] * len(names)]
    for index, row in enumerate(rows):
        if len(row) > len(names):
            raise ValueError(f'table row {index} has {len(row)} values for {len(names)} columns')
    columns = []
    for index, (name, unit) in enumerate(zip(names, units)):
        cells = [_plain(row[index]) if index < len(row) else None for row in rows]
        if any(isinstance(cell, complex) for cell in cells) \
                and all(cell is None or isinstance(cell, (int, float, complex)) for cell in cells):
            columns += [(f'{name} (real part)', unit, [None if cell is None else cell.real for cell in cells]),
                        (f'{name} (imaginary part)', unit, [None if cell is None else cell.imag for cell in cells])]
        else:
            columns.append((name, unit, cells))
    return columns


def _table_entry(plot, n_plots):
    """Page entry of a 'table' result: its columns, and the ones it opens on."""
    given = _table_columns(plot.result)
    names, units = [name for name, _, _ in given], [unit for _, unit, _ in given]
    rows = [list(row) for row in zip(*(cells for _, _, cells in given))]
    numeric = {'columns': names, 'units': units, 'rows': [
        [None if isinstance(cell, str) else cell for cell in row] for row in rows]}
    shown_units = in_shown_units(numeric)['units'] if rows else units      # the lengths in um, nm, as in the figure
    step, note = _kept_rows(len(rows), len(names), n_plots)
    bounds, columns = plot.result.get('lower_bounds') or {}, []
    for (name, unit, cells), shown in zip(given, shown_units):
        kept = cells[::step]
        if not all(cell is None or isinstance(cell, (bool, int, float)) for cell in cells) \
                or all(cell is None for cell in cells):
            columns.append({'name': name, 'unit': unit, 'shown_unit': unit, 'scale': 1.0, 'kind': 'text',
                            'cells': [cell if cell is None else str(cell) for cell in kept]})
            continue
        values = np.array([math.nan if cell is None else float(cell) for cell in cells], dtype=np.float64)
        axis_scale, axis_unit = _axis_scale(values, unit, name)
        column = {**_number_column(name, unit, values, step, axis_scale if shown != unit else 1.0, shown),
                  'axis_scale': float(axis_scale), 'axis_unit': axis_unit}
        if any(isinstance(cell, bool) for cell in cells):
            column['kind'] = 'bool'
        elif all(cell is None or isinstance(cell, int) for cell in cells):
            column['kind'] = 'integer'
        column['missing'] = [row for row, cell in enumerate(kept) if cell is None]
        column['bounds'] = [row // step for row in bounds.get(name, ()) if row % step == 0]
        columns.append(column)
    x, y = _opening_columns(columns, rows)
    if plot.result.get('opens_on'):   # the columns its author wants drawn first, over the row
        x, y = -1, [names.index(name) for name in plot.result['opens_on'] if columns[names.index(name)]['kind'] != 'text']
    return {'kind': 'table', 'columns': columns, 'n_rows': len(rows), 'step': step, 'notes': [note] if note else [],
            'x_column': x, 'y_columns': y, 'bare': bool(plot.result.get('opens_on')), 'points': len(rows) <= 60, 'log_x': False, 'log_y': False}


def _opening_columns(columns, rows):
    """(x column, [y columns]) a table opens on: all number columns (yes / no aside) over the first one (over the row, -1, where it is
    the only one); of many columns or units those of the first unit."""
    numbers = [index for index, column in enumerate(columns) if column['kind'] != 'text']
    if not numbers or not rows:
        return -1, []
    x = numbers[0] if len(numbers) > 1 else -1
    drawn = [index for index in numbers if index != x and columns[index]['kind'] != 'bool']
    if drawn and (len(drawn) > _MOST_COLUMNS or len({columns[index]['unit'] for index in drawn}) > _MOST_PANELS):
        drawn = [index for index in drawn if columns[index]['unit'] == columns[drawn[0]]['unit']][:_MOST_COLUMNS]
    return x, drawn


# ---- the page ----
def curve_page_data(plots, title='', subtitle='', figure=None) -> dict:
    """The JSON-able data of the page (module docstring) of CurvePlots; figure: Plot settings CURVE_FIGURE_KEYS."""
    figure = figure_settings(figure, CURVE_FIGURE_KEYS)
    if not plots:
        raise ValueError('no curves and no table to show')
    entries = []
    for plot in plots:
        kind = plot.result.get('kind')
        if kind not in ('xy', 'table'):
            raise ValueError(f"the curve page takes 'xy' and 'table' results, not {kind!r}")
        entry = (_xy_entry if kind == 'xy' else _table_entry)(plot, len(plots))
        entry.update(label=plot.label, warnings=[str(text) for text in plot.warnings],
                     notes=[str(text) for text in plot.notes] + entry['notes'])
        entries.append(entry)
    return {'format': FORMAT, 'version': FORMAT_VERSION, 'title': title or 'Curves', 'subtitle': subtitle,
            'plots': entries, 'series_colors': list(SERIES_COLORS),
            'widget': {'defaults': PlotStyle().to_dict(), 'max_fixed_ticks': 50, 'series_colors': list(SERIES_COLORS),
                       'choices': {name: [[value, value] for value in values]
                                   for name, values in STYLE_CHOICES.items()}},
            'figure_rules': figure_rules(CURVE_FIGURE_KEYS), 'figure': figure}


def write_curve_viewer(path, plots, title='', subtitle='', figure=None) -> str:
    """Write the page of CurvePlots; returns the path (.html added when missing)."""
    data = curve_page_data(plots, title, subtitle, figure)
    widget = PLOT_FILE.read_text(encoding='utf-8')
    return write_data_page(path, TEMPLATE_FILE, DATA_MARKER, data, scripts={PLOT_MARKER: widget})
