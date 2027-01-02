"""Data side of the result views (web.results_api, web.results_views): sorted curve xy dicts, the Sweep tab's plots
(labels and xy per analytic.sweep_quantities entry) and the Derived values / Derived curves texts and checks (operation
text, reference verdict, curve error notes, worker-side evaluation). numpy only, no session import (a `session` argument
is a model.session.Session on the worker thread)."""
import math

import numpy as np

from ..core.solver_base import ResultNotSolved
from .analytic import (DEGREE_FIT_OPERATIONS, PASSAGES, ROW_DERIVED_OPERATIONS, derived_curve_plots, misses_tolerance,
                       reference_problem, relative_error, split_key, sweep_derived_xy, sweep_overlay_xy,
                       sweep_quantities, sweep_table_xy)
from .expressions import SWEEP_SOURCE, ExpressionError, evaluate_scalar

_REFERENCE_ERRORS = (ValueError, KeyError, ExpressionError)   # a failing reference: shown as its error text


# ---- plain values ----
def plain_scalars(value):
    """value with every numpy scalar (also a 0-d array) in its dicts, lists and tuples as the plain bool / int / float /
    complex / str; arrays are passed on, not copied, and a container without such a scalar is passed on too."""
    if isinstance(value, np.generic) or (isinstance(value, np.ndarray) and value.ndim == 0):
        return value.item()
    if isinstance(value, dict):
        plain = {key: plain_scalars(item) for key, item in value.items()}
        return plain if any(plain[key] is not item for key, item in value.items()) else value
    if isinstance(value, (list, tuple)):
        plain = [plain_scalars(item) for item in value]
        if all(new is old for new, old in zip(plain, value)):
            return value
        if isinstance(value, list):
            return plain
        return type(value)(*plain) if hasattr(value, '_fields') else tuple(plain)
    return value


# ---- texts ----
def count_text(count, noun) -> str:
    """'1 frame', '36 frequencies', '2 boxes': count and the English plural of noun (singular for exactly 1)."""
    if count == 1:
        return f'{count} {noun}'
    if noun.endswith('y') and noun[-2:-1] not in ('', 'a', 'e', 'i', 'o', 'u'):
        plural = noun[:-1] + 'ies'
    elif noun.endswith(('s', 'x', 'z', 'ch', 'sh')):
        plural = noun + 'es'
    else:
        plural = noun + 's'
    return f'{count} {plural}'


def rate_text(per_second, unit) -> str:
    """'1234 steps/s', '1.5 steps/s', and below one per second the time of one: '2.4 s per step', '3.5 min per step'
    (from 2 minutes); '' without a rate yet (none done, or not finite)."""
    if not math.isfinite(per_second) or per_second <= 0.0:
        return ''
    if per_second >= 1.0:
        return f"{per_second:{'.0f' if per_second >= 10.0 else '.2g'}} {unit}s/s"
    seconds = 1.0 / per_second
    return f'{seconds:.3g} s per {unit}' if seconds < 120.0 else f'{seconds / 60.0:.3g} min per {unit}'


# ---- curve xy ----
def curve_xy(curves, x_label, x_unit, y_label='', in_order=False, **extra):
    """xy dict of curves [(series name, x, y, unit)], each sorted by x (in_order: as given, a path or a continued
    sweep): x of the first curve; a curve on other abscissae keeps its own in series_x {name: x}. extra: further keys
    (log_x, log_y, preview, ...)."""
    xy = {'kind': 'xy', 'x': np.empty(0), 'x_label': x_label, 'x_unit': x_unit, 'y_label': y_label, 'series': {},
          'series_units': {}, **({'ordered': True} if in_order else {}), **extra}
    series_x = {}
    for index, (name, x, y, unit) in enumerate(curves):
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if not in_order:
            order = np.argsort(x, kind='stable')
            x, y = x[order], y[order]
        if index == 0:
            xy['x'] = x
        elif not np.array_equal(x, xy['x']):
            series_x[name] = x
        xy['series'][name] = y
        xy['series_units'][name] = unit
    if series_x:
        xy['series_x'] = series_x
    return xy


def series_x(xy, series):
    """SI x of one series of an xy dict (its series_x entry, else the plot's x)."""
    return (xy.get('series_x') or {}).get(series, xy['x'])


def sorted_xy(xy, **extra):
    """curve_xy of an analytic xy (every series sorted by its x unless it is 'ordered', series_x kept), extra keys
    added."""
    return curve_xy([(name, series_x(xy, name), values, xy['series_units'].get(name, ''))
                     for name, values in xy['series'].items()], xy['x_label'], xy['x_unit'], xy['y_label'],
                    bool(xy.get('ordered')), **extra)


# ---- sweep plots ----
def final_value(result):
    """Last sample of a timeseries result dict (NaN when empty or missing)."""
    values = np.asarray(result['values'], dtype=np.float64) if isinstance(result, dict) else np.empty(0)
    return float(values[-1]) if values.size else math.nan


def sweep_plot_label(quantity, parameter, axis, result_series):
    """Sweep tab plot name of an analytic.sweep_quantities entry (axis: the derived series' x label; result_series:
    {key: number of its 'result' entries})."""
    kind, name, series = quantity
    if kind == 'derived':
        return f'Derived value: {name}'
    if kind == 'result':
        return f'Result: {name}' + (f' [{series}]' if result_series[name] > 1 else '')
    if kind == 'series':
        return f'Derived value vs {axis}: {name}'
    if kind == 'final':
        return f'Final value vs {parameter}: {name}'
    return f'Table column vs {parameter}: {name} {series} (by band number, else sorted per value)'


def sweep_plots(sweep):
    """[(label, quantity)] of the Sweep tab, one per analytic.sweep_quantities entry of a sweep table (in its order;
    [] without one)."""
    if not sweep:
        return []
    quantities = sweep_quantities(sweep, sweep.get('results') or [])
    result_series = {}   # key -> its number of 'result' entries (series choices)
    for kind, name, _series in quantities:
        if kind == 'result':
            result_series[name] = result_series.get(name, 0) + 1
    axis = next((xy['x_label'].lower() for xy in sweep.get('derived_series') or [] if xy), '')
    return [(sweep_plot_label(quantity, sweep['parameter'], axis, result_series), quantity)
            for quantity in quantities]


def sweep_xy(sweep, quantity_kind, name, series, units=None, temperatures=()):
    """(xy or None, value_results) of one sweep_quantities entry: scalars vs the swept parameter (derived, final), table
    bands '<column>_<k>' (series = the column), or one curve per swept value (result key and series, derived series
    name: analytic.sweep_overlay_xy; ValueError for a table the bands cannot be built from). value_results: per-value
    curves {curve name: (parameter value, that value's result)}, None for scalars and tables. units {derived value:
    unit} and temperatures (names) of model.derived_units. Curves of an absolute temperature in K are named in the
    xy's 'temperatures'."""
    parameter, parameter_values = sweep['parameter'], np.asarray(sweep['values'], dtype=np.float64)
    in_order = bool(sweep.get('continued'))
    per_value_results = list(sweep.get('results') or [])[:parameter_values.size]
    per_value_results += [None] * (parameter_values.size - len(per_value_results))
    if quantity_kind == 'table':
        tables = [(per_value or {}).get(name) for per_value in per_value_results]
        tables = [table if isinstance(table, dict) and table.get('kind') == 'table' else None for table in tables]
        bands = sweep_table_xy(parameter, parameter_values, tables, series)
        return curve_xy([(band, bands['x'], values, bands['series_units'].get(band, ''))
                         for band, values in bands['series'].items()], parameter, '', f'{name} {series}',
                        in_order), None
    if quantity_kind in ('derived', 'final'):
        if quantity_kind == 'derived':
            scalars, curve_name, unit = sweep['derived'][name], name, (units or {}).get(name, '')
            temperature = name in temperatures
        else:   # last sample of each value's timeseries (NaN where a value has none)
            results = [(per_value or {}).get(name) for per_value in per_value_results]
            scalars = [final_value(result) for result in results]
            curve_name = f'{name} (final value)'
            unit = next((result.get('unit', '') for result in results if isinstance(result, dict)), '')
            temperature = any(result.get('temperature') for result in results if isinstance(result, dict))
        xy = sweep_derived_xy(parameter, parameter_values, {curve_name: scalars}, in_order)
        values = xy['series'][curve_name]
        finite = np.isfinite(values)
        return curve_xy([(curve_name, xy['x'][finite], values[finite], unit)], parameter, '', curve_name,
                        in_order, temperatures=(curve_name,) if temperature else ()), None
    if quantity_kind == 'series':   # each value's derived_series xy, its series `name`
        results, series = list(sweep.get('derived_series') or []), name
    else:
        results = [(per_value or {}).get(name) for per_value in per_value_results]
    xy, value_indices = sweep_overlay_xy(parameter, parameter_values, results, series)
    value_results = {curve: (float(parameter_values[index]), results[index]) for curve, index in value_indices.items()}
    if xy is None:
        return None, value_results
    hot = tuple(curve for curve, (_value, result) in value_results.items() if result.get('temperature'))
    return dict(sorted_xy(xy), temperatures=hot), value_results


# ---- derived values / curves ----
def operation_text(derived, label=str):
    """Text of a DerivedValueSpec's operation with its at / point / over_time / exceeded part / fit / degree /
    window / wavelength; label: the operation key's text (str: the key, as in CSV exports; the table of the Derived
    values tab passes app_state.tree.derived_operation_text)."""
    text = label(derived.operation)
    if derived.operation == 'at':   # a source abscissa, or a field's point object
        text += f' {derived.at if derived.at is not None else derived.point}'
    if derived.operation in ROW_DERIVED_OPERATIONS:
        text += f' {derived.by}'
    if derived.operation in PASSAGES:
        text += f' {derived.level}'
    if derived.exceeded_size is not None:
        text += f' {derived.exceeded_size}'
    if derived.exceeded_fraction is not None:
        text += f' {derived.exceeded_fraction} of the selection'
    if derived.over_time:
        text += (f' ({derived.over_time} {derived.level})' if derived.over_time in PASSAGES else
                 f' ({derived.over_time} over time)')
    if derived.fit:
        text += f' {derived.fit}'
    if derived.operation in DEGREE_FIT_OPERATIONS:
        text += f' (degree {derived.degree})'
    if derived.window:
        text += f" over [{', '.join(str(bound) for bound in derived.window)}]"
    if derived.wavelength is not None:
        text += f' at λ = {derived.wavelength}'
    return text


def derived_expression_text(derived):
    """Expression column of a derived value: its expression, '<expression> of <source>' over a source."""
    if derived.source == SWEEP_SOURCE:
        return f'{derived.expression} over the sweep'
    return str(derived.expression) if derived.source is None else f'{derived.expression} of {derived.source}'


def derived_reference_check(derived, value, parameters):
    """(reference or None, reference error text or None, relative error (NaN unless both known), verdict 'passes' |
    'fails' | None (without a tolerance or before the value is known)) of a derived value; parameters: the session's,
    None = not evaluated (no session)."""
    if derived.reference is None or parameters is None:
        return None, None, math.nan, None
    try:
        reference = float(evaluate_scalar(derived.reference, parameters))
    except _REFERENCE_ERRORS as exc:
        return None, reference_problem(derived.reference, parameters, exc), math.nan, None
    relative = relative_error(value, reference)
    verdict = None
    if math.isfinite(relative) and derived.tolerance is not None:
        verdict = 'fails' if misses_tolerance(relative, derived.tolerance) else 'passes'
    return reference, None, relative, verdict


def curve_error_notes(xy, tolerances):
    """Texts of the error (max / rms of curve_error) of each curve of a derived-curve plot with a reference, judged
    against its tolerance (tolerances: {curve name: tolerance or None}, from the document)."""
    notes = []
    for curve_name, record in ((xy or {}).get('curve_error') or {}).items():
        if record.get('note'):
            notes.append(f"{curve_name}: {record['note']}")
            continue
        if not record.get('n_points'):
            notes.append(f'{curve_name}: no point to compare with its reference')
            continue
        text = f"{curve_name}: error to reference max {record['max']:.3g}, rms {record['rms']:.3g}"
        tolerance = tolerances.get(curve_name)
        if tolerance is not None:
            verdict = 'fails' if misses_tolerance(record['max'], tolerance) else 'passes'
            text += f' (tolerance {float(tolerance):.3g}: {verdict})'
        notes.append(text)
    return notes


def feature_fetcher(session):
    """fetch('physics.feature') -> the session's feature result, each fetched once (worker thread)."""
    fetched = {}

    def fetch(key):
        if key not in fetched:
            fetched[key] = session.feature_result(*split_key(key))
        return fetched[key]
    return fetch


def fetch_feature_results(session, keys):
    """{(physics, feature): 1D result dict (dft_fields: metadata only) or error text} of the given features (worker
    thread); one failing feature does not hide the others (its 'Type: message' text is listed by the panel); a result
    the study does not solve for (ResultNotSolved) is a table holding the reason. After a run the warnings of the
    results go into its log (study.tell_result_warnings)."""
    from .study import tell_result_warnings   # it imports this module
    results = {}
    for physics, feature in keys:
        try:
            results[(physics, feature)] = session.feature_result(physics, feature)
        except ResultNotSolved as exc:
            results[(physics, feature)] = {'kind': 'table', 'columns': ['feature', 'note'], 'units': ['', ''],
                                           'rows': [[feature, str(exc)]]}
        except Exception as exc:   # noqa: BLE001 - any failure of one feature is its listed error text
            results[(physics, feature)] = f'{type(exc).__name__}: {exc}'
    tell_result_warnings(session, {f'{physics}.{feature}': result for (physics, feature), result in results.items()
                                   if isinstance(result, dict)})
    return results


def evaluate_derived_curves(session, curves):
    """analytic.derived_curve_plots of DerivedCurveSpec copies over the session's feature results (each fetched once)
    and parameters (worker thread)."""
    return derived_curve_plots(curves, feature_fetcher(session), session.parameters)


def evaluate_derived_values(session, derived_specs, curves, fetch=None):
    """{name: (value, error text or None)} of DerivedValueSpec copies on the worker, in order (each reads the values
    listed above it); NaN for a failing one. A derived-curve source is built from `curves` (the document's
    DerivedCurveSpec copies, not the built spec's)."""
    curves_by_name = {curve.name: curve for curve in curves}
    fetch = fetch or feature_fetcher(session)
    values = {}
    for derived in derived_specs:
        earlier = {name: entry[0] for name, entry in values.items()}   # names of the derived values listed above
        try:
            values[derived.name] = (session.derived_value(derived, fetch, earlier, curves_by_name), None)
        except Exception as exc:   # one failing value must not hide the others; shown in its row
            values[derived.name] = (math.nan, f'{type(exc).__name__}: {exc}')
    return values
