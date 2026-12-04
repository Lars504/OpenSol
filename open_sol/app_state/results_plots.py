"""Result curve plot rules both GUIs share (Qt gui.plot_view.ResultPlotView, browser web.results_api + static/plot.js):
axis texts and the nm wavelength axis, unit-group texts, the Export curve data table (series on other abscissae on
one x, the preview / metadata refusals), the Compare data reading and the analytic-curve overlays of a fetched 1D
result (which AnalyticCurveSpecs a drawn series takes and their evaluated lines). numpy only."""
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
