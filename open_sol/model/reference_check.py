"""A run against the references of its model: one entry per derived value, analytic curve and derived curve (value,
reference, error, tolerance, flags) and the warning that names those missing their tolerance."""
# Read by selftest --examples (selftest_examples), by the summary of a run (api.run_pipeline) and by a study the GUI
# runs (session_warning). One convention for every tolerance (analytic.misses_tolerance): the LARGEST error, never the
# rms, and relative: a derived value to |reference| (absolute for a reference of 0), a curve to the range of the
# reference on the compared points, a curve over a sweep to |reference| at each point.
import math
from typing import NamedTuple

import numpy as np

from .across_sweep import curve_plots
from .analytic import (FFT_SERIES, RATIO_SERIES, built_parameters, curve_error,
                       feature_curve_samples, field_plane_height, is_segment_3d, line_cell_curve_values, line_endpoints,
                       line_plane, misses_tolerance, no_reference_text, parameters_with, snapshot_index, split_key,
                       sweep_curve_values, sweep_simulated, uncompared_curve)
from .derived_units import derived_units
from .expressions import error_message
from .field_data import analysis_data
from .interface_sampling import interface_line_profile, line_curve_field_keys
from .reference_parameters import missing_parameters
from .spec import reads_sweep

EXACT_ERROR = 1e-9   # below this a simulated quantity matches its reference suspiciously well
NO_REFERENCE = 'reference_unavailable'   # flag: the reference has no value at the parameters of the run (of all runs)
NO_TOLERANCE_SERIES = (FFT_SERIES, RATIO_SERIES)   # never compared: validate says so of a tolerance there


# ---- entries of a summary (summary.json keys) ----
def comparison_entries(spec, summary) -> tuple:
    """(entries of the derived values with a reference, entries of the analytic curves, then the derived curves with a
    reference) of a run summary: kind, name, error (of several runs the worst, NaN when one has none), tolerance, ratio,
    flags (over_tolerance, nonfinite, not_compared, suspicious_exact, reference_unavailable); with a sweep or parameter
    study per_value_error and, where the reference has no value in some runs, unavailable (their indices: no miss)."""
    runs = _run_table(summary)
    across = summary.get('across_sweep')
    if summary.get('parameter_study') is not None:   # its table has the values of a run, with a sweep those across it
        names = runs['error']
    else:
        names = {item.name for item in spec.run_values()} | set((across or {}).get('error') or ())
    derived = [_derived_entry(item, summary, runs, across) for item in spec.derived_values
               if item.reference is not None and item.name in names]
    curves = [_curve_entry(curve, summary, summary.get('sweep')) for curve in spec.analytic_curves
              if curve.target != 'sweep' or summary.get('parameter_study') is None]
    curves += [_derived_curve_entry(curve, summary) for curve in spec.derived_curves
               if curve.reference is not None and (summary.get('sweep') is not None or not reads_sweep(curve))]
    return derived, curves


def _run_table(summary):
    """The columns derived / reference / error over the runs of a sweep or a parameter study, None without one."""
    study = summary.get('parameter_study')
    return summary.get('sweep') or (None if study is None else study['table'])


def _derived_entry(derived, summary, runs, across=None):
    """Entry of a derived value with a reference; over several runs: value / reference / error per run, error = the
    worst of them; across: the record of the values across the sweep, one number each."""
    name = derived.name
    if across is not None and name in across['error']:
        runs, summary = None, {f'derived{key}': across[part] for key, part in (('', 'derived'), ('_reference', 'reference'),
                                                                                ('_error', 'error'))}
    if runs is not None and name in (runs.get('error') or {}):
        values, references = runs['derived'].get(name, []), runs['reference'].get(name, [])
        errors = [float(error) for error in runs['error'][name]]
        unavailable = [index for index, (value, reference) in enumerate(zip(values, references))
                       if _no_reference(value, reference)]
        error = worst_error(_without(errors, unavailable))
        all_unavailable = bool(errors) and len(unavailable) == len(errors)
    else:
        values = float(summary.get('derived', {}).get(name, math.nan))
        references = float(summary.get('derived_reference', {}).get(name, math.nan))
        errors, unavailable = None, []
        error = float(summary.get('derived_error', {}).get(name, math.nan))
        all_unavailable = _no_reference(values, references)
    reference_list = references if isinstance(references, list) else [references]
    flags = [NO_REFERENCE] if all_unavailable else _flags(
        error, derived.tolerance, exact_possible=any(float(reference) != 0.0 for reference in reference_list))
    entry = {'kind': 'derived', 'name': name, 'value': values, 'reference': references, 'error': error,
             'tolerance': derived.tolerance, 'ratio': _ratio(error, derived.tolerance), 'flags': flags}
    if errors is not None:
        entry['per_value_error'] = errors
    if unavailable:
        entry['unavailable'] = unavailable
    return entry


def _no_reference(value, reference) -> bool:
    """Whether a derived value is there and only its reference has none (validation refuses a reference that cannot be
    read: what is left has no value at these parameters)."""
    return math.isfinite(float(value)) and not math.isfinite(float(reference))


def _without(items, indices) -> list:
    return [item for index, item in enumerate(items) if index not in indices]


def _curve_entry(curve, summary, sweep):
    """Entry of an analytic curve from summary curve_error (feature targets in a sweep: per value, error = the worst
    value's max)."""
    per_value = None if sweep is None else (sweep.get('curve_error') or {}).get(curve.name)
    records = per_value if per_value else [(summary.get('curve_error') or {}).get(curve.name)
                                           or {'max': math.nan, 'rms': math.nan, 'n_points': 0,
                                               'note': 'no curve_error in the run summary'}]
    entry = _compared_entry('curve', curve.name, records, curve.tolerance)
    entry.update(target=curve.target, series=curve.series)
    if per_value:
        entry['per_value_error'] = [float(record['max']) for record in records]
    return entry


def _derived_curve_entry(curve, summary):
    """Entry of a derived curve with a reference from summary derived_curves (final results only, also in a sweep)."""
    record = (summary.get('derived_curves') or {}).get(curve.name) or {}
    error_record = record.get('curve_error') or {
        'max': math.nan, 'rms': math.nan, 'n_points': 0,
        'note': record.get('error') or 'no derived curve curve_error in the run summary'}
    return _compared_entry('derived_curve', curve.name, [error_record], curve.tolerance)


def _compared_entry(kind, name, records, tolerance):
    """Entry of curve_error records (one, or one per sweep value): error = the worst max."""
    notes = list(dict.fromkeys(record['note'] for record in records if record.get('note')))
    unavailable = [index for index, record in enumerate(records) if record.get('unavailable')]
    left = _without(records, unavailable)
    error = worst_error([float(record['max']) for record in left])
    compared = all(int(record['n_points']) > 0 for record in left)
    entry = {'kind': kind, 'name': name, 'error': error,
             'rms': worst_error([float(record['rms']) for record in left]),
             'n_points': sum(int(record['n_points']) for record in left), 'tolerance': tolerance,
             'ratio': _ratio(error, tolerance),
             'flags': ([NO_REFERENCE] if not left else
                       _flags(error, tolerance, exact_possible=True) if compared else ['not_compared']),
             'note': '; '.join(notes)}
    return {**entry, 'unavailable': unavailable} if unavailable else entry


def _flags(error, tolerance, exact_possible):
    """over_tolerance / nonfinite / suspicious_exact of one error (exact_possible False: a zero reference, where a
    tiny absolute error is expected)."""
    if not math.isfinite(error):
        return ['nonfinite']
    flags = ['over_tolerance'] if misses_tolerance(error, tolerance) else []
    if exact_possible and error < EXACT_ERROR:
        flags.append('suspicious_exact')
    return flags


def worst_error(values):
    """Largest value; NaN when there is none or any is not finite."""
    values = [float(value) for value in values]
    if not values or not all(math.isfinite(value) for value in values):
        return math.nan
    return max(values)


def _ratio(error, tolerance):
    """error / tolerance (tolerance 0: 0 for a zero error, else inf); None without a tolerance."""
    if tolerance is None:
        return None
    if not math.isfinite(error):
        return math.nan
    if tolerance == 0:
        return 0.0 if error == 0.0 else math.inf
    return error / tolerance


# ---- the warning of a run ----
def missed_tolerance_warning(spec, summary):
    """Text naming every derived value and curve of a finished run that misses its tolerance, or has no value to
    compare; None without one, and for a run that was stopped or failed (its values are not the result). In a sweep or
    parameter study the worst run and how many miss. A reference without a value is no miss: the run has told it."""
    if spec is None or summary.get('status') not in ('completed', 'partial'):
        return None
    derived, curves = comparison_entries(spec, summary)
    units = derived_units(spec, {})   # of the model alone: a GUI run and its saved report write the same text
    texts = [_derived_text(entry, summary, units.get(entry['name'], '')) for entry in derived
             if _misses(entry)]
    texts += [_curve_text(entry, summary) for entry in curves if _misses(entry)
              and entry.get('series') not in NO_TOLERANCE_SERIES]
    if not texts:
        return None
    head = ('1 result misses its tolerance' if len(texts) == 1 else f'{len(texts)} results miss their tolerance')
    return (f"{head} against the reference in the model: {'; '.join(texts)}. Look at the mesh and the time steps first "
            '(the error falls as they get finer); if it stays, the reference may not hold for these parameters')


def _misses(entry) -> bool:
    return misses_tolerance(entry['error'], entry['tolerance']) and NO_REFERENCE not in entry['flags']


def _derived_text(entry, summary, unit):
    errors, at, count = entry.get('per_value_error'), '', ''
    unit = f' {unit}' if unit else ''
    value, reference, error = entry['value'], entry['reference'], entry['error']
    if errors is not None:
        index, at, count = _worst_run(entry, summary)
        value, reference, error = (float(column[index]) for column in (value, reference, errors))
    name = f"derived value '{entry['name']}'"
    if not math.isfinite(value):
        return f"{name} has no value{at}{'' if math.isnan(reference) else f', reference {reference:.6g}{unit}'}{count}"
    kind = 'relative error' if reference != 0.0 else 'error'
    return (f"{name} is {value:.6g}{unit}{at}, reference {reference:.6g}{unit}, {kind} {error:.3g} (tolerance "
            f"{entry['tolerance']:.3g}){count}")


def _curve_text(entry, summary):
    errors, at, count, error = entry.get('per_value_error'), '', '', entry['error']
    if errors is not None:
        index, at, count = _worst_run(entry, summary)
        error = errors[index]
    name = f"{'analytic' if entry['kind'] == 'curve' else 'derived'} curve '{entry['name']}'"
    if not math.isfinite(error):
        return f"{name} could not be compared{at} ({entry['note'] or 'no point where both are finite'}){count}"
    size = (f'relative error {error:.3g}' if entry.get('target') == 'sweep'
            else f'error {error:.3g} x the range of the reference')
    return f"{name}: largest {size}{at} (tolerance {entry['tolerance']:.3g}){count}"


def _worst_run(entry, summary) -> tuple:
    """(index of the run with the largest error that misses, else of the first without one; text of that run; text of
    how many miss), the runs whose reference has no value left out."""
    errors, unavailable = entry['per_value_error'], entry.get('unavailable', ())
    missed = [index for index, error in enumerate(errors)
              if index not in unavailable and misses_tolerance(error, entry['tolerance'])]
    finite = [index for index in missed if math.isfinite(errors[index])]
    worst = max(finite, key=lambda index: errors[index]) if finite else missed[0]
    sweep, lost = summary.get('sweep'), len(missed) - len(finite)
    if sweep is None:
        runs, at = 'runs', f"in run '{summary['parameter_study']['table']['label'][worst]}'"
    else:
        runs, at = f"values of '{sweep['parameter']}'", f"at {sweep['parameter']} = {float(sweep['values'][worst]):.6g}"
    count = f", {'the worst of ' if len(missed) > 1 else ''}{len(missed)} missed in {len(errors)} {runs}"
    return worst, f' {at}', count + (f' ({lost} without a value)' if lost else '')


# ---- curve errors of a run ----
def curve_errors(spec, study_summary, fetch, line_profile) -> tuple:
    """(curve_error {name: {max, rms, n_points}}, sweep curve_error {name: [record per sweep value]}) of the spec's
    analytic curves: feature targets on the final results (fetch('physics.feature')) and per sweep value, line targets
    on line_profile(curve, parameters) (samples, start, end, centres, height, note), sweep targets over the swept
    values; a curve that cannot be compared: NaN, n_points 0 and a note."""
    parameters, sweep = built_parameters(spec, study_summary), study_summary.get('sweep')
    final, per_value = {}, {}
    for curve in spec.analytic_curves:
        missing = missing_parameters(curve, spec, parameters)
        try:
            if curve.target == 'sweep':
                if sweep is None:
                    raise ValueError('the study has no sweep')
                simulated = sweep_simulated(curve.series, sweep)
                analytic = sweep_curve_values(curve.expression, spec, sweep['values'])
                final[curve.name] = (curve_error(simulated, analytic, per_point=True)
                                     if np.isfinite(analytic).any() else
                                     uncompared_curve('reference not available: no value at any swept value',
                                                      unavailable=True))
            elif missing:
                final[curve.name] = uncompared_curve(no_reference_text(missing), unavailable=True)
            elif curve.target == 'line':
                profile = line_profile(curve, parameters)
                final[curve.name] = curve_error(profile.samples, line_cell_curve_values(
                    curve.expression, parameters, profile.start, profile.end, profile.centres, z=profile.height))
                if profile.note:
                    final[curve.name]['note'] = profile.note
            else:
                final[curve.name] = curve_error(*feature_curve_samples(curve, fetch(curve.target), parameters))
        except Exception as exc:   # text only: one curve must not cost the summary
            final[curve.name] = _uncompared_curve(exc)
        if sweep is not None and curve.target not in ('sweep', 'line'):
            per_value[curve.name] = [_value_curve_error(curve, value_results.get(curve.target),
                                                        spec, parameters_with(spec, sweep['parameter'], value))
                                     for value, value_results in zip(sweep['values'], sweep['results'])]
    return final, per_value


def _value_curve_error(curve, result, spec, parameters):
    """curve_error record of a feature-target curve on one sweep value's result (None: the value failed)."""
    try:
        if result is None:
            raise KeyError(f'no result {curve.target!r} for this sweep value')
        missing = missing_parameters(curve, spec, parameters)
        if missing:
            return uncompared_curve(no_reference_text(missing), unavailable=True)
        return curve_error(*feature_curve_samples(curve, result, parameters))
    except Exception as exc:   # text only
        return _uncompared_curve(exc)


def _uncompared_curve(exc):
    return uncompared_curve(f'{type(exc).__name__}: {error_message(exc)}')


# ---- a live session (the GUI: a headless run compares in its summary, api.run_pipeline) ----
def session_warning(spec, session, study_summary):
    """missed_tolerance_warning of a study that has just finished, from its session (None: a sweep's last value failed)
    and study summary: only what has a tolerance is read."""
    checked = spec.copy()
    checked.analytic_curves = [curve for curve in spec.analytic_curves if curve.tolerance is not None
                               and curve.series not in NO_TOLERANCE_SERIES]
    checked.derived_curves = [curve for curve in spec.derived_curves
                              if curve.reference is not None and curve.tolerance is not None]
    summary = dict(study_summary)
    if checked.analytic_curves or checked.derived_curves:
        from .result_views import feature_fetcher
        read = feature_fetcher(session)

        def fetch(key):
            if session is None:
                raise ValueError('the session of the last run is closed')
            return read(key)
        final, per_value = curve_errors(checked, study_summary, fetch,
                                        lambda curve, parameters: _session_line(session, spec, curve, parameters))
        summary['curve_error'], summary['derived_curves'] = final, {}
        if summary.get('sweep') is not None:
            summary['sweep'] = {**summary['sweep'], 'curve_error': per_value}
        for _plot, xy, errors in curve_plots(spec, study_summary.get('sweep'), fetch,
                                             built_parameters(spec, study_summary)):
            records = {} if xy is None else {name: {'curve_error': record}
                                             for name, record in xy['curve_error'].items()}
            summary['derived_curves'].update(records, **{name: {'error': text} for name, text in errors.items()})
    return missed_tolerance_warning(checked, summary)


class _Line(NamedTuple):
    samples: object
    start: tuple
    end: tuple
    centres: tuple
    height: float | None
    note: str = ''


def _session_line(session, spec, curve, parameters) -> _Line:
    """The field along a line curve, by the reads of a live Results (api.results.Results._line_profile)."""
    if session is None:
        raise ValueError('the session of the last run is closed')
    from ..viz.common import line_profile
    from .session import read_snapshot_line
    start, end = line_endpoints(curve.line, parameters)
    physics, component = split_key(curve.field, 'physics.component')
    plane, side = line_plane(curve, parameters), (curve.interface, curve.projection)
    index = None if curve.snapshot is None else snapshot_index(
        curve.snapshot, [snapshot.label for snapshot in session.snapshots])
    if index is not None:
        profile = read_snapshot_line(session, index, curve.name, curve.field, start, end, plane, curve.sampling, side,
                                     spec)
    elif is_segment_3d(curve.line):
        profile = session.segment_profile(component, start, end, physics=physics, sampling=curve.sampling)
    else:
        profile = session.cut_line_profile(component, start, end, physics=physics, plane=plane, side=side, spec=spec)
    if profile is not None:
        height = profile.start[2] if len(profile.start) > len(start) else None
        return _Line(profile.values, start, end, profile.centres[:len(start)], height)
    native, fields = bool(curve.interface) and spec.domain.coordinates != 'cartesian', []
    for key in line_curve_field_keys(curve):   # projected: the y component too
        name = split_key(key, 'physics.component')[1]
        if index is None:
            field_data = session.field(name, physics=physics, plane=plane, native=native)
        else:
            field_data = session.snapshot_field(index, name, physics=physics)
            field_data = field_data.native_cells() if native else field_data.painted()
        fields.append(analysis_data(field_data, f"line curve '{curve.name}'"))
    if curve.interface:
        _, samples, centres = interface_line_profile(
            spec, parameters, curve.interface, fields[0], start, end,
            partner_data=fields[-1] if curve.projection else None, projection=curve.projection)
    else:
        _, samples, *centres = line_profile(fields[0].values, fields[0].extent, start, end, fields[0].x_centers,
                                            fields[0].y_centers)
    return _Line(samples, start, end, tuple(centres), field_plane_height(fields[0]))
