"""Result curve plot rules both GUIs share (Qt gui.plot_view.ResultPlotView, browser web.results_api + static/plot.js):
axis texts and the nm wavelength axis, curve axis tick texts, unit-group texts, the Export curve data table (series on other abscissae on
one x, the preview / metadata refusals), the Compare data reading and the analytic-curve overlays of a fetched 1D
result (which AnalyticCurveSpecs a drawn series takes and their evaluated lines). numpy only."""
import math
import os

import numpy as np

from ..model.analytic import FFT_SERIES, RATIO_SERIES, feature_curve, is_wavelength_xy
from ..model.expressions import ExpressionError, error_message

METRES_PER_NM = 1e-9   # every wavelength axis and label of the results views is in nm
WAVELENGTH_AXIS_LABEL = 'Wavelength (nm)'
NO_AXIS_UNITS = frozenset({'', '1', 'a.u.', 'dB', 'deg'})   # shown in the label instead of SI-prefixed axis units
TABLE_FILE_TYPES = (('NumPy archive', '.npz'), ('CSV table', '.csv'))   # (dialog label, suffix); first = default
PLOT_FILE_TYPES = (('PDF document', '.pdf'), ('SVG drawing', '.svg'), ('EPS figure', '.eps'), ('PNG image', '.png'))
EXPORT_ERRORS = (OSError, ValueError, RuntimeError, TypeError, KeyError)   # RuntimeError: e.g. a font matplotlib lacks
ALL_COMPARED_PLOTS = 'All plots (each over the plot of the same name)'   # Compare data choice of a multi-plot file
# series colour = position in the plotted xy (a skipped series keeps the later colours); the browser's plot.js too
SERIES_COLORS = ('#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2', '#17becf', '#7f7f7f',
                 '#bcbd22')
REFERENCE_COLOR = '#9a9a9a'   # derived references (Sweep, Derived curves): grey dotted, off the SERIES_COLORS palette
POINT_MARKER = ('o', 5)       # (symbol, size px) of point data (tables, spectra, sweep values)
COMPARED_DASHES = ('dash', 'dot', 'dashdot', 'dashdotdot')   # line style per compared set, cycled
# a failing analytic curve: reported in the view's error line, not drawn (gui.helpers.USER_ERRORS + TypeError)
CURVE_ERRORS = (ValueError, KeyError, ExpressionError, TypeError)
COMPARE_TIP = ('Draw other curves over this plot, to compare runs with other parameters or other plots of this '
               'run.\n\n'
               '- Add curve data file: a file saved with Export curve data (pick one of its plots, or all of them: '
               'then each plot is drawn over the plot of the same name here), a raw result saved with Export curve '
               'data (probe, spectrum, far field or table), or any CSV file with the horizontal axis values in its '
               'first column\n'
               '- Add plot of this run: another plot of this view, updated with every run\n'
               '- Same colour = same curve position, one line style per compared set\n'
               '- Only curves of the shown unit are drawn; a set with another horizontal axis is skipped\n'
               '- Not saved with the model')
EXPORT_DATA_TIP = ('Save the curves with the model title and the parameter values of the run, for Compare data.\n\n'
                   '- Shown plot: every curve of the chosen plot (all units), NPZ or CSV (x and one column per '
                   'curve)\n'
                   '- All plots: every plot of this view in one NPZ file')




TICK_EXTRA_PLACES = 3   # decimals a tick step may need beyond pyqtgraph's ceil(-log10(step)) (plot.js mirrors it)


def tick_places(step):
    """Decimals of the tick labels at a shown step: those the step itself needs (pyqtgraph's ceil(-log10(step)) for its
    1-2-5 steps; a user step 2.5 or 0.25 keeps the digit pyqtgraph drops, so a tick at 2.5 reads '2.5', never a tie
    rounded to '2'), at most TICK_EXTRA_PLACES more. plot.js `tickPlaces` mirrors it."""
    if not step > 0.0:
        return 0
    places = max(0, math.ceil(-math.log10(step) - 1e-9))
    for _extra in range(TICK_EXTRA_PLACES):
        scaled = step * 10.0 ** places
        if abs(scaled - round(scaled)) <= 1e-6 * scaled:
            break
        places += 1
    return places


def axis_tick_strings(values, scale, spacing, log=False):
    """Tick texts of a curve axis (pyqtgraph AxisItem.tickStrings with the decimals of `tick_places`; plot.js draws
    the same and plot_export writes these): linear values (data units) x scale (the SI prefix factor) with the
    decimals of the spacing, '%g' below 1e-3 or from 1e4; a float-noise zero reads '0'. log: values are log10 view
    coordinates, texts 10ⁿ / m·10ⁿ (canvas_field.log_tick_strings)."""
    if log:
        from .canvas_field import log_tick_strings
        return log_tick_strings(values, scale)
    step = abs(float(spacing) * float(scale))
    places = tick_places(step)
    texts = []
    for value in values:
        shown = float(value) * float(scale)
        if abs(shown) < 1e-6 * step:
            shown = 0.0
        texts.append('%g' % shown if shown == 0.0 or abs(shown) < 1e-3 or abs(shown) >= 1e4 else f'{shown:.{places}f}')
    return texts

def axis_label(label, unit):
    """(label text, axis units or None): units without SI prefixes ('1', 'a.u.', dB, deg) go into the text."""
    if unit in NO_AXIS_UNITS:
        return (label if unit in ('', '1') else f'{label} ({unit})'), None
    return label, unit


def xy_axis(xy):
    """(displayed x, label, axis units or None) of an xy dict: wavelengths in nm, other axes through axis_label."""
    x = np.asarray(xy['x'], dtype=np.float64)
    if is_wavelength_xy(xy):
        return x / METRES_PER_NM, WAVELENGTH_AXIS_LABEL, None
    x_label, x_units = axis_label(xy.get('x_label') or 'x', xy.get('x_unit', ''))
    return x, x_label, x_units


def x_scale_of(xy):
    """SI x per displayed x unit of an xy dict (METRES_PER_NM on a wavelength axis, else 1)."""
    return METRES_PER_NM if is_wavelength_xy(xy) else 1.0


def series_display_x(xy, name):
    """Displayed x of one series: its own series_x entry (divided by the x scale), else the plot's x."""
    own_x = (xy.get('series_x') or {}).get(name)
    return xy_axis(xy)[0] if own_x is None else np.asarray(own_x, dtype=np.float64) / x_scale_of(xy)


def unit_group_text(unit, names):
    """Unit-choice text of one xy unit group: 'unit: series, ...'."""
    unit_text = {'': 'no unit', '1': 'dimensionless'}.get(unit, unit)
    return f"{unit_text}: {', '.join(names)}"


def exportable_xy(xy):
    """xy without series_x: a series on other abscissae goes onto the sorted union of every x, NaN off its own
    samples (exact values in one table); an x repeated within a series is repeated in the union, so no sample is lost."""
    series_x = xy.get('series_x')
    if not series_x:
        return xy
    own_x = {name: np.asarray(series_x.get(name, xy['x']), dtype=np.float64) for name in xy['series']}
    distinct = np.unique(np.concatenate(list(own_x.values())))
    repeats = np.zeros(distinct.size, dtype=np.int64)   # most samples any series has at each distinct x
    for x in own_x.values():
        repeats = np.maximum(repeats, np.bincount(np.searchsorted(distinct, x), minlength=distinct.size))
    union = np.repeat(distinct, repeats)
    series = {}
    for name, values in xy['series'].items():
        order = np.argsort(own_x[name], kind='stable')
        sorted_x = own_x[name][order]
        rank = np.arange(sorted_x.size) - np.searchsorted(sorted_x, sorted_x, side='left')   # k-th sample at that x
        column = np.full(union.size, np.nan)
        column[np.searchsorted(union, sorted_x, side='left') + rank] = np.asarray(values)[order]
        series[name] = column
    return dict({key: value for key, value in xy.items() if key != 'series_x'}, x=union, series=series)


def curve_data_export(plots, metadata, empty_text):
    """Export curve data of plots {name: xy}: ({name: exportable xy with its parameters}, model title); ValueError
    with the user's message when there is nothing, a live preview, or (metadata None) no held results. metadata:
    (model title, parameters) of the results, ('', {}) when the view has none to stamp."""
    if not plots:
        raise ValueError(f'No curve data to export yet: {empty_text}.')
    if any(xy.get('preview') for xy in plots.values()):
        raise ValueError('A live preview (min / max per display bin) is not the result: export after the run.')
    if metadata is None:
        raise ValueError('These results are no longer held: build or compute again to export them with their '
                         'parameters.')
    title, parameters = metadata
    return ({name: dict(exportable_xy(xy), parameters=xy.get('parameters') or dict(parameters))
             for name, xy in plots.items()}, title)


def compared_file_plots(path):
    """(file name stem, {plot name: xy}) of a curve data file (io.model_io.read_curve_data); OSError / ValueError
    as read_curve_data raises them."""
    from ..io.model_io import read_curve_data
    plots = read_curve_data(path)
    return os.path.splitext(os.path.basename(path))[0], plots


def unique_tag(tag, tags):
    """tag, or 'tag 2', 'tag 3', ... not among tags (compared-set legend names stay unique)."""
    unique, copy_number = tag, 1
    while unique in tags:
        copy_number += 1
        unique = f'{tag} {copy_number}'
    return unique


def compared_sets(compared, shown, run_plots):
    """[(set index, legend tag, xy)] drawn over plot `shown`; compared: [(kind, tag, payload)]: a fixed plot ('plot':
    xy), a file's plot of the shown plot's name ('match': {name: xy}) or another plot of this view ('run': its name,
    never over itself; run_plots {name: xy})."""
    drawn = []
    for index, (kind, tag, payload) in enumerate(compared):
        if kind == 'plot':
            xy = payload
        elif kind == 'match':
            xy = payload.get(shown)
        elif kind == 'run':
            xy = None if payload == shown else run_plots.get(payload)
        else:
            raise ValueError(f"compared set kind must be 'plot' | 'match' | 'run', got {kind!r}")
        if xy is not None:
            drawn.append((index, tag, xy))
    return drawn


def compared_lines(compared, shown, run_plots, unit, x_label, x_units):
    """([(set index, series position, legend name, displayed x, y)], error text or ''): the compared curves of unit
    `unit` (or of no recorded unit) over plot `shown` whose x axis is (x_label, x_units); a set with recorded units
    on another abscissa is named in the error. Colour = series position, line style = COMPARED_DASHES[set index]."""
    lines, skipped = [], []
    for set_index, tag, xy in compared_sets(compared, shown, run_plots):
        _x, set_x_label, set_x_units = xy_axis(xy)
        recorded_units = xy.get('series_units') or {}
        if recorded_units and (set_x_label, set_x_units) != (x_label, x_units):
            skipped.append(f'{tag} ({set_x_label})')
            continue
        for position, (name, values) in enumerate(xy['series'].items()):
            if name in recorded_units and recorded_units[name] != unit:
                continue
            lines.append((set_index, position, f'{name} ({tag})', series_display_x(xy, name),
                          np.asarray(values, dtype=np.float64)))
    error = (f"Compared data on another horizontal axis than {x_label}, not drawn: {', '.join(skipped)}"
             if skipped else '')
    return lines, error


def compared_file_choices(path, tags):
    """(file name stem, [(choice label, plot name or None = all, legend tag)]) of a curve data file for Compare data:
    one choice for a one-plot file, else 'All plots' (each over the plot of the same name) then each plot; tags are
    made unique against `tags` (the compared sets already shown). OSError / ValueError as read_curve_data."""
    stem, plots = compared_file_plots(path)
    if len(plots) == 1:
        return stem, [(next(iter(plots)), next(iter(plots)), unique_tag(stem, tags))]
    choices = [(ALL_COMPARED_PLOTS, None, unique_tag(stem, tags))]
    choices += [(name, name, unique_tag(f'{stem}: {name}', tags)) for name in plots]
    return stem, choices


def unmatched_file_text(stem, file_plots, view_plots):
    """Compare data 'All plots' of a file none of whose plots is named like a plot of the view: its error text, else
    ''."""
    if view_plots and not set(view_plots) & set(file_plots):
        return f'{stem}: none of its plots is named like a plot here'
    return ''


# ---- analytic curves over a fetched 1D result ----
def matching_curves(curves, series='', any_series=True, x_column=None):
    """The AnalyticCurveSpecs of curves (one target) drawn over a series: series equal, or (any_series) series ''
    except on the ratio / FFT plot; and, unless x_column is None, of that table x_column."""
    return [curve for curve in curves
            if (curve.series == series or (any_series and curve.series == '' and series not in (RATIO_SERIES,
                                                                                                FFT_SERIES)))
            and (x_column is None or curve.x_column == x_column)]


def feature_curve_lines(curves, result, parameters, series='', x_scale=1.0, wavelength=None, transform=None,
                        any_series=True, frequency=None, x_column=None, legend=True):
    """([(legend name or None, x, y)], [error texts]) of the analytic curves of a fetched result dict over one drawn
    series (matching_curves; feature_curve at parameters), x divided by x_scale after transform(x, y); a failing curve
    is an error text, not a line. Nothing for a result that is not a dict."""
    if not isinstance(result, dict):
        return [], []
    lines, errors = [], []
    for curve in matching_curves(curves, series, any_series, x_column):
        try:
            x, y = feature_curve(curve, result, parameters, wavelength, frequency)
        except CURVE_ERRORS as exc:
            errors.append(f"Analytic curve '{curve.name}': {error_message(exc)}")
            continue
        if transform is not None:
            x, y = transform(x, y)
        lines.append((f'{curve.name} (analytic)' if legend else None,
                      np.asarray(x, dtype=np.float64) / x_scale, np.asarray(y, dtype=np.float64)))
    return lines, errors
