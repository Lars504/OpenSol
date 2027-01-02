"""The curves and tables of a run as web pages: `curve_page_names` lists them, `write_curve_page` writes one
(viz.curve_viewer), `page_plots` gives them together for the page of the whole run (run_page). Used by ResultsPages.export_html; every function takes the Results and works on a live, a closed and a
loaded one."""
import numpy as np

from ..core.sparameters import has_sparameters, sparameters_from_result
from ..model.analytic import (FAR_FIELD_DB_FLOOR, FAR_FIELD_SERIES, feature_curve, numeric_table_columns,
                              result_curves, sweep_derived_xy, sweep_overlay_xy, sweep_series_choices,
                              sweep_table_xy, sweep_value_curve, table_xy)
from ..model.derived_units import derived_temperatures, derived_units
from ..model.expressions import error_message
from ..model.parameter_study import table_rows
from ..viz.common import normalised_db
from ..viz.curve_viewer import CurvePlot, write_curve_viewer
from ..viz.result_plots import far_field_wavelengths, real_series

CURVE_KINDS = ('timeseries', 'flux_spectrum', 'far_field', 'line_profile', 'xy', 'table')   # result kinds
_PLOT_KINDS = tuple(kind for kind in CURVE_KINDS if kind != 'table')
_MAX_OVERLAYS = 20         # quantities of a sweep result drawn for all swept values on one page
_MAX_BANDS = 40            # rows of a table drawn as one curve each over the swept parameter (longer: its columns over
#                            the first one, per swept value)
_MAX_STATES = 24           # stored states of a 1D field drawn as curves


def curve_page_names(results) -> dict:
    """{name: what it shows} of the curve and table pages of a run, the default page first: the 'physics.feature'
    results of CURVE_KINDS and, named as their figures, parameter_study, sweep_derived, derived_series,
    sweep_series_<name>, derived_<plot>, study_<name>_vs_<parameter> and spread_<name>."""
    summary, kinds = results._data.summary, results._result_kinds()
    for value_results in results._data.sweep_results:       # a result of earlier values that the last one lacks
        for key, result in value_results.items():
            kinds.setdefault(key, result.get('kind'))
    names, sweep = {}, summary.get('sweep') or {}
    if summary.get('parameter_study'):
        names['parameter_study'] = 'runs of the parameter study'
    if sweep.get('derived'):
        names['sweep_derived'] = 'derived values over the sweep'
    names.update((key, kind) for wanted in (_PLOT_KINDS, ('table',)) for key, kind in kinds.items() if kind in wanted)
    if summary.get('derived_series'):
        names['derived_series'] = 'derived values along the study'
    names.update((f'sweep_series_{name}', 'derived value along the study, per swept value')
                 for xy in sweep.get('derived_series') or [] if xy for name in xy['series'])
    names.update((f'derived_{plot}', 'derived curves') for plot, xy, _errors in results.derived_curves()
                 if xy is not None)
    names.update((name, 'values of the runs of the parameter study') for name in study_plots(results))
    names.update((f'spread_{name}', 'histogram') for name, _xy in results._spread_plots())
    return names


def write_curve_page(results, path, what, title='', figure=None, sweep_index=None) -> str:
    """Write the page of one curve_page_names entry; sweep_index: only that swept value of a 'physics.feature' result
    of a sweep (all of them together without)."""
    if sweep_index is None:
        plots, source = _plots(results, what), what
    else:
        sweep, result = results._sweep_summary(), results.sweep_result(what)[sweep_index]
        source = f"{what}, {sweep['parameter']} = {float(sweep['values'][sweep_index]):.6g}"
        if result is None:
            raise ValueError(f'no {what!r} at sweep value index {sweep_index}{results._outcome_text()}')
        plots = _result_plots(source, result)
    if not plots:
        raise ValueError(f'{what!r} holds no curve and no table{results._outcome_text()}')
    return write_curve_viewer(path, plots, title=title or results._page_title('') or source, subtitle=f'{source} (open_sol)', figure=figure)


def page_plots(results) -> tuple:
    """(CurvePlots of everything curve_page_names lists but sweep_derived, the table of a parameter study and its
    study_plots, [text of what failed]): derived curves first, tables last."""
    names, apart = curve_page_names(results), {'sweep_derived', 'parameter_study', *study_plots(results)}
    names = {name: kind for name, kind in names.items() if name not in apart}
    derived = [name for name in names if name.startswith('derived_')]
    last = [name for name, kind in names.items() if kind == 'table']
    plots, failed = [], []
    for name in dict.fromkeys([*derived, *(name for name in names if name not in last), *last]):
        try:
            plots += _plots(results, name)
        except Exception as exc:       # one result must not cost the page
            failed.append(f'{name}: {error_message(exc)}')
    return [plot for plot in plots if not _is_one_sample(plot)], failed


def study_plots(results) -> dict:
    """{page name: CurvePlot} of the derived values of a parameter study over its grid or over the sweep in every run."""
    plots, temperatures = {}, derived_temperatures(results.spec, results._data.summary)
    for name, parameter, xy in results._study_plots():
        plots[f'study_{name}_vs_{parameter}'] = CurvePlot(f'{name} vs {parameter}', {**xy, 'temperature': name in temperatures})
    return plots


def _is_one_sample(plot) -> bool:
    """True for a curve of a single sample (a probe of a stationary run): a number, no curve."""
    return plot.result['kind'] == 'xy' and not plot.curves and np.size(plot.result['x']) < 2 and all(
        np.size(x) < 2 for x in (plot.result.get('series_x') or {}).values())


def _by_unit(derived, units, temperatures) -> list:
    """[(unit, are temperatures, {name: values})] of derived values that share a plot: those of a unit ({name: unit}),
    the absolute temperatures apart from other values in K, and each value of unknown unit alone."""
    found = {}
    for name, values in derived.items():
        unit = units.get(name, '')
        found.setdefault((unit, name in temperatures, '' if unit else name), {})[name] = values
    return [(unit, temperature, group) for (unit, temperature, _name), group in found.items()]


def derived_series_plots(xy, units, temperatures) -> list:
    """The derived values along a study (summary 'derived_series'), a plot for each unit."""
    found = _by_unit(xy['series'], units, temperatures)
    return [CurvePlot(f"{'Derived values' if len(found) == 1 and len(series) > 1 else ', '.join(series)} along the study",
                      {**xy, 'series': series, 'series_units': dict.fromkeys(series, unit), 'temperature': temperature,
                       'y_label': next(iter(series)) if len(series) == 1 else xy['y_label']})
            for unit, temperature, series in found]


def sweep_derived_plots(sweep, units, temperatures) -> list:
    """The derived values of a sweep table over the swept parameter, a plot for each unit."""
    found, plots = _by_unit(sweep['derived'], units, temperatures), []
    for unit, temperature, derived in found:
        xy = {**sweep_derived_xy(sweep['parameter'], sweep['values'], derived, in_order=bool(sweep.get('continued'))),
              'y_label': next(iter(derived)) if len(derived) == 1 else 'Derived value',
              'series_units': dict.fromkeys(derived, unit), 'temperature': temperature}
        words = 'Derived values' if len(found) == 1 and len(derived) > 1 else ', '.join(derived)
        plots.append(CurvePlot(f"{words} vs {sweep['parameter']}", xy, warnings=_failures(sweep)))
    return plots


def write_line_field_page(results, path, key, title='', figure=None) -> str:
    """Write the page of a field of a 1D model: its values over the line, one curve per stored state."""
    stored = [snapshot for snapshot in results._stored_snapshots() if key in snapshot.fields]
    states = [(snapshot.label or snapshot.fields[key].time_label, snapshot.fields[key]) for snapshot in stored]
    if len(states) < 2:
        states = [('', results.field(key))]
    kept = sorted({round(index) for index in np.linspace(0, len(states) - 1, min(len(states), _MAX_STATES))})
    notes = [f'{len(kept)} of {len(states)} stored states, evenly chosen.'] if len(kept) < len(states) else []
    info, series, series_x, x = states[0][1].info, {}, {}, None
    for index in kept:
        label, field_data = states[index]
        name = label or info.label
        if name in series:
            name = f'{name} ({len(series) + 1})'
        centres = _line_centres(field_data)
        if x is None:
            x = centres
        elif not np.array_equal(x, centres):
            series_x[name] = centres
        series[name] = np.asarray(field_data.values)[:, 0]
    axes = getattr(states[0][1], 'axes', ('x', 'y'))
    xy = {'kind': 'xy', 'x': x, 'x_label': axes[0], 'x_unit': 'm', 'y_label': info.label, 'series': series,
          'series_units': dict.fromkeys(series, info.shown_unit), 'series_x': series_x,
          'temperature': info.temperature}
    return write_curve_viewer(path, [CurvePlot(info.label, xy, notes=notes)], title=title or results._page_title('') or info.label,
                              subtitle=f'{key} (open_sol)', figure=figure)


def _line_centres(field_data):
    if field_data.x_centers is not None:
        return np.asarray(field_data.x_centers, dtype=np.float64).reshape(-1)
    low, high = (float(edge) for edge in field_data.extent[:2])
    count = len(field_data.values)
    return low + (np.arange(count) + 0.5) * (high - low) / count


# ---- the plots of one page ----
def _texts(value) -> list:
    return [str(value)] if isinstance(value, str) else [str(text) for text in value or ()]


def _plots(results, what) -> list:
    summary = results._data.summary
    if what in results._result_kinds() or any(what in values for values in results._data.sweep_results):
        overlays = _sweep_plots(results, what) if summary.get('sweep') else []
        if what not in results._result_kinds():
            return overlays
        result, key_title = results._cached_result(what), results._titled(what)
        last = f'{key_title}, last value of the sweep' if overlays else key_title
        plots = overlays + _result_plots(last, result, results._analytic_overlays(what, result))
        if result.get('kind') == 'table' and results.spec is not None:
            plots += _table_curve_plots(results, what, result, key_title)
        return plots
    if what == 'parameter_study':
        report = summary['parameter_study']
        columns, rows = table_rows(report)
        units = derived_units(results.spec, summary)
        table = {'kind': 'table', 'columns': columns, 'units': [units.get(name, '') for name in columns], 'rows': rows}
        return [CurvePlot('Runs of the parameter study', table, warnings=_texts(report.get('warnings')))] + [
            CurvePlot(f'Spread of {name}', xy) for name, xy in results._spread_plots()] + list(study_plots(results).values())
    if what == 'sweep_derived':
        return sweep_derived_plots(summary['sweep'], derived_units(results.spec, summary),
                                   derived_temperatures(results.spec, summary))
    if what == 'derived_series':
        return derived_series_plots(summary['derived_series'], derived_units(results.spec, summary),
                                    derived_temperatures(results.spec, summary))
    if what.startswith('sweep_series_') and summary.get('sweep'):
        sweep, name = summary['sweep'], what.removeprefix('sweep_series_')
        xy, _indices = sweep_overlay_xy(sweep['parameter'], sweep['values'], sweep.get('derived_series') or [], name)
        if xy is not None:
            xy = {**xy, 'series_units': dict.fromkeys(xy['series'], derived_units(results.spec, summary).get(name, '')),
                  'temperature': name in derived_temperatures(results.spec, summary)}
            return [CurvePlot(f"{name} along the study, per {sweep['parameter']}", xy, warnings=_failures(sweep))]
    named = {**{f'derived_{plot}': CurvePlot(f"{plot} vs {xy['across']}" if 'across' in xy else plot, xy)
                for plot, xy, _errors in results.derived_curves() if xy is not None},
             **study_plots(results),
             **{f'spread_{name}': CurvePlot(f'Spread of {name}', xy) for name, xy in results._spread_plots()}}
    return [named[what]]


def _failures(sweep) -> list:
    return [f"{sweep['parameter']} = {float(entry['value']):.6g} failed: {entry['message']}"
            for entry in sweep.get('failed') or ()]


def _result_plots(label, result, curves=()) -> list:
    """CurvePlots of one feature result: S-parameters in dB and degrees before their table; analytic curves dashed."""
    notes, warnings, kind = _texts(result.get('notes')), _texts(result.get('warnings')), result['kind']
    if kind == 'table':
        plots = [CurvePlot(f'{label}: S-parameters', _sparameter_xy(result), notes=notes, warnings=warnings)] \
            if has_sparameters(result) else []
        return plots + [CurvePlot(label, result, notes=notes, warnings=warnings)]
    if kind == 'xy':
        xy = result
    elif kind == 'far_field':
        xy = _far_field_xy(result)
        curves = _far_field_curves(result, curves)
        notes.append('Every wavelength relative to its own peak; angles counter-clockwise from +x. The figure of this '
                     'result is a polar plot.')
    else:
        found = result_curves(result)
        if not found:
            return []
        (xy,) = found.values()
        if kind == 'flux_spectrum':
            order = np.argsort(xy['x'], kind='stable')
            xy = {**xy, 'x': xy['x'][order], 'series': {name: values[order] for name, values in xy['series'].items()},
                  'y_label': 'Flux, > 0 toward +x / +y'}
        else:
            xy = {**xy, 'y_label': str(result.get('component') or 'Value')}
    if not xy['series']:
        return []
    return [CurvePlot(label, xy, tuple(curves), notes, warnings)]


def _far_field_xy(result):
    """'xy' of a far field: per wavelength the power in dB below its peak over the angle in degrees."""
    plots = result_curves(result)
    first = next(iter(plots.values()), {'x': np.empty(0)})
    return {**first, 'kind': 'xy', 'series': {name: xy['series'][FAR_FIELD_SERIES] for name, xy in plots.items()},
            'series_units': dict.fromkeys(plots, 'dB')}


def _far_field_curves(result, curves) -> list:
    """Results._analytic_overlays of a far field (radians, power; curve k of drawn wavelength k % n) as _far_field_xy
    draws."""
    drawn = list(far_field_wavelengths(result))
    names = {xy['wavelength']: name for name, xy in result_curves(result).items()}
    return [(label, np.degrees(np.asarray(angles, dtype=np.float64)), normalised_db(values, FAR_FIELD_DB_FLOOR)[1],
             names[float(drawn[position % len(drawn)])])
            for position, (label, angles, values, _series) in enumerate(curves)]


def _sparameter_xy(result):
    """'xy' of an S-parameter result: |S_ij| in dB and the phase in degrees of every measured entry over the frequency,
    in the order and words of viz.network_figures.s_parameter_figure."""
    network = sparameters_from_result(result)
    count, labels = network.n_ports, [str(name) for name in network.ports]
    first = sorted({(i, 0) for i in range(count)} | {(i, i) for i in range(count)})
    entries = first + [(i, j) for i in range(count) for j in range(count) if (i, j) not in first]
    series, units, words = {}, {}, {}
    with np.errstate(divide='ignore'):
        decibels, degrees = 20.0 * np.log10(np.abs(network.s)), np.degrees(np.angle(network.s))
    for part, values, unit in (('', decibels, 'dB'), (' phase', degrees, 'deg')):
        for i, j in entries:
            if np.isfinite(network.s[:, i, j]).any():      # a column that was not measured is all NaN
                name = f'S{i + 1}{j + 1}' if count < 10 else f'S{i + 1},{j + 1}'
                series[name + part], units[name + part] = values[:, i, j], unit
                words[name + part] = f'{name} ({labels[i]} <- {labels[j]})'
    return {'kind': 'xy', 'x': network.frequency, 'x_label': 'Frequency', 'x_unit': 'Hz', 'y_label': '|S|',
            'y_labels': {'dB': '|S|', 'deg': 'Phase'}, 'series': series, 'series_units': units, 'series_labels': words}


def _table_curve_plots(results, key, result, key_title) -> list:
    """One plot per abscissa column the analytic curves of a table are drawn over, as the figures <key>_vs_<column>."""
    curves = [curve for curve in results.spec.analytic_curves if curve.target == key]
    parameters = results._built_parameters() if curves else {}
    return [CurvePlot(f"{key_title} vs {column or 'row'}", table_xy(result, column), tuple(
        (curve.name, *feature_curve(curve, result, parameters), curve.series)
        for curve in results._available_curves(curves, parameters) if curve.x_column == column))
        for column in dict.fromkeys(curve.x_column for curve in curves)]


def _sweep_plots(results, key) -> list:
    """Every swept value of a 'physics.feature' result on one plot each: curves per value, a table's rows over the
    swept parameter (a long table: its columns over the first one, per value)."""
    sweep = results._data.summary['sweep']
    parameter, values, failures = sweep['parameter'], sweep['values'], _failures(sweep)
    if not any(key in value_results for value_results in results._data.sweep_results):
        return []
    per_value = [real_series(result) if result is not None and result.get('kind') == 'xy' else result
                 for result in results.sweep_result(key)]
    held = [result for result in per_value if result is not None]
    if held[0].get('kind') == 'table':
        if all(has_sparameters(result) for result in held):
            plots = _overlays(key, parameter, values, [None if result is None else _sparameter_xy(result)
                                                       for result in per_value])
        elif max(len(result['rows']) for result in held) > _MAX_BANDS:
            curves = [None if result is None else next(iter(result_curves(result).values()), None)
                      for result in per_value]
            plots = _overlays(key, parameter, values, curves)
        else:
            columns = dict.fromkeys(name for result in held for name in numeric_table_columns(result)
                                    if not _is_numbering(name, held))
            plots = [CurvePlot(f'{key} {column} vs {parameter}',
                               sweep_table_xy(parameter, values, per_value, column),
                               notes=[f'Curve {column}_k: band k where the table numbers its bands, else the k-th '
                                      f'smallest {column}, at each swept value.'])
                     for column in list(columns)[:_MAX_OVERLAYS]]
            _note_left_out(plots, len(columns))
    elif sweep_value_curve(held[0]) is None:
        return []
    else:
        plots = _overlays(key, parameter, values, per_value)
    for plot in plots:
        plot.warnings.extend(failures)
    return plots


def _is_numbering(name, tables) -> bool:
    """True for a column of whole numbers that every table of a sweep has alike (the mode number, a row name)."""
    columns = [[row[list(table['columns']).index(name)] for row in table['rows']]
               for table in tables if name in table['columns']]
    return len(columns) > 1 and all(column == columns[0] for column in columns[1:]) \
        and all(isinstance(cell, (int, np.integer)) for cell in columns[0])


def _overlays(key, parameter, values, per_value) -> list:
    choices = dict.fromkeys(series for result in per_value if result is not None
                            for series in sweep_series_choices(result))
    drawn = [(series, sweep_overlay_xy(parameter, values, per_value, series)[0])
             for series in list(choices)[:_MAX_OVERLAYS]]
    plots = [CurvePlot(f"{key}{f' {series}' if series else ''} per {parameter}", xy)
             for series, xy in drawn if xy is not None]
    _note_left_out(plots, len(choices))
    return plots


def _note_left_out(plots, count):
    if count > _MAX_OVERLAYS:
        for plot in plots:
            plot.notes.append(f'The page shows the first {_MAX_OVERLAYS} of {count} quantities for all swept values; '
                              'sweep_index= gives a page of one value with all of them.')
