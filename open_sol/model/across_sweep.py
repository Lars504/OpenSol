"""Derived values and curves across a parameter sweep (source SWEEP_SOURCE, curve inputs 'sweep:<name>'): computed once
from the table of the finished sweep, kept apart from the values of its points (summary 'across_sweep')."""
# The sweep poses as one 'xy' result: x = the swept parameter, its series the derived values of the points and the
# parameters that follow the swept one. So the operations over a source and the derived curve functions work on it as on
# any result. A point that failed or did not converge is NaN in every series of results: no derivative reaches across it,
# and what does read across the gap (a level, an integral, a fit) is told.
import math

import numpy as np

from .analytic import derived_curve_plots, derived_curve_result, derived_references, parameters_with, result_value
from .expressions import SWEEP_SOURCE, error_message, evaluate_scalar
from .result_views import curve_xy
from .schema import GLOBAL_DERIVED_OPERATION
from .sweep_reuse import live_parameter_names

ORDERLESS_OPERATIONS = ('max', 'min', 'mean', 'last', 'at_max', 'at_min')   # mean what they say on a path that turns back
# of the sweep table of a run of a parameter study: what its curves over the sweep are made of
SWEEP_KEPT = ('parameter', 'values', 'derived', 'failed', 'converged', 'continued')
_NAMED_POINTS = 4          # points of a sweep that a text names
_REASON_LENGTH = 90        # characters of the reason why one is left out


def left_out_points(sweep) -> list:
    """[{index, value, reason}] of the points of a sweep table whose results are not used: failed or not converged."""
    reasons = {entry['index']: 'failed: ' + _short(entry['message']) for entry in sweep.get('failed') or []}
    for index, converged in enumerate(sweep.get('converged') or []):
        if converged is False:
            reasons.setdefault(index, 'not converged')
    return [{'index': index, 'value': float(sweep['values'][index]), 'reason': reasons[index]}
            for index in sorted(reasons) if index < len(sweep['values'])]


def _short(message) -> str:
    line = str(message).strip().split('\n')[0]
    return line if len(line) <= _REASON_LENGTH else line[:_REASON_LENGTH - 3].rstrip() + '...'


def _left_out_text(sweep, left_out) -> str:
    parameter, used = sweep['parameter'], np.array(sweep['values'], dtype=np.float64)
    named = ', '.join(f"{parameter} = {point['value']:g} ({point['reason']})" for point in left_out[:_NAMED_POINTS])
    more = len(left_out) - _NAMED_POINTS
    used = np.delete(used, [point['index'] for point in left_out])
    inside = used.size and any(used.min() < point['value'] < used.max() for point in left_out)
    return (f'the values and curves across the sweep leave out {len(left_out)} of its {len(sweep["values"])} points: '
            + named + (f' and {more} more' if more > 0 else '')
            + ('. A level, an integral, a width or a fit reads across such a gap in a straight line' if inside else ''))


class SweepPoints:
    """The finished points of a sweep as the source of values and curves: result, an 'xy' dict in the order of the
    runs; parameters, those that keep their value over the sweep."""

    def __init__(self, spec, sweep):
        name, values = sweep['parameter'], np.array(sweep['values'], dtype=np.float64)
        self.left_out = left_out_points(sweep)
        gaps = [point['index'] for point in self.left_out]
        series = {}
        for key, found in (sweep.get('derived') or {}).items():
            column = np.array([math.nan if value is None else float(value) for value in found], dtype=np.float64)
            column[gaps] = math.nan
            series[str(key)] = column
        points = [parameters_with(spec, name, value) for value in values.tolist()]
        live = live_parameter_names(spec, name)
        self._live = {parameter: np.array([point.get(parameter, math.nan) for point in points], dtype=np.float64)
                      for parameter in sorted(live)}
        self.parameters = {parameter: value for parameter, value in (points[0] if points else {}).items()
                           if parameter not in live}
        self.result = {'kind': 'xy', 'x': values, 'x_label': name, 'x_unit': '', 'y_label': '',
                       'series': {**self._live, **series}}
        steps = np.sign(np.diff(values))
        self.turns_back = bool(sweep.get('continued')) and bool(np.any(steps != steps[:1]))

    def curve_parameters(self) -> dict:
        """The parameters of a curve over the sweep: those that follow it as arrays along its sorted abscissa."""
        order = np.argsort(self.result['x'], kind='stable')
        return {**self.parameters, **{name: values[order] for name, values in self._live.items()}}

    def fetch(self, key) -> dict:
        if key != SWEEP_SOURCE:
            raise ValueError(f"a curve across the sweep reads 'sweep:<name>' inputs only, got {key!r}")
        if self.turns_back:
            raise ValueError('the sweep turns back on its way (continue_previous): it is no single curve over '
                             f"{self.result['x_label']}")
        return self.result

    def value(self, derived, curves, earlier, warn) -> float:
        """One DerivedValueSpec across the sweep; earlier: {name: value} of those before it."""
        known = {**earlier, **self.parameters}
        if derived.source is None:
            return float(evaluate_scalar(derived.expression, known))
        if derived.source != SWEEP_SOURCE:
            result = derived_curve_result(curves[derived.source], self.fetch, self.curve_parameters())
        elif derived.operation in ORDERLESS_OPERATIONS:
            result = self.result
        else:
            result = self.fetch(SWEEP_SOURCE)
        return result_value(result, derived, known, warn)


def across_sweep(spec, sweep, planned=None) -> tuple:
    """(record, [texts to tell]) of the derived values of spec across its finished sweep (the sweep table): record =
    {parameter, derived {name: number}, reference, error, left_out}, None without any value or curve across it.
    planned: points the sweep was to have."""
    values, curves = spec.across_values(), {curve.name: curve for curve in spec.across_curves()}
    if not values and not curves:
        return None, []
    points, found, texts = SweepPoints(spec, sweep), {}, []
    if points.left_out:
        texts.append(_left_out_text(sweep, points.left_out))
    if planned is not None and len(sweep['values']) < planned:
        texts.append(f"the sweep stopped after {len(sweep['values'])} of {planned} points: the values and curves across "
                     'it are of these alone')
    if not sweep['values']:
        found = {derived.name: math.nan for derived in values}
    for derived in values if sweep['values'] else ():
        told = []
        try:
            value = points.value(derived, curves, found, told.append)
            if not math.isfinite(value) and not told:
                told.append('no finite number' + (': it reads points that are left out or have no value'
                                                  if derived.operation != GLOBAL_DERIVED_OPERATION else ''))
        except Exception as exc:   # text only: user input, as Session.derived_values
            value = math.nan
            told.append(error_message(exc))
        found[derived.name] = value
        texts += [f"derived value '{derived.name}' across the sweep: {text}" for text in told]
    references, errors, messages = derived_references(values, points.parameters, found)
    return {'parameter': sweep['parameter'], 'derived': found, 'reference': references, 'error': errors,
            'left_out': points.left_out}, texts + messages


def across_curve_plots(spec, sweep) -> list:
    """analytic.derived_curve_plots of the curves of spec across its finished sweep; [] without one."""
    curves = spec.across_curves()
    if not curves or not sweep or not sweep.get('values'):
        return []
    points = SweepPoints(spec, sweep)
    plots = derived_curve_plots(curves, points.fetch, points.curve_parameters())
    for _plot, xy, _errors in plots:
        if xy is not None:
            xy.update(parameters=dict(points.parameters), across=sweep['parameter'])
    return plots


def curve_plots(spec, sweep, fetch, parameters) -> list:
    """analytic.derived_curve_plots of every derived curve of spec: those of the last run, then those across the finished
    sweep."""
    return derived_curve_plots(spec.run_curves(), fetch, parameters) + across_curve_plots(spec, sweep)


def study_sweep_plots(spec, report, units=None) -> list:
    """[(derived value or curve, swept parameter, xy)] of a parameter study with a sweep in every run: each derived value
    of the points and each curve across the sweep, a line per run whose table was kept (report 'sweeps')."""
    kept = report.get('sweeps') or []
    if not kept or spec is None:
        return []
    from .parameter_study import log_axis, run_label   # a model with a parameter study has loaded it
    from .study import parameter_set_spec
    table, parameter = report['table'], kept[0]['parameter']
    values, curves, curve_specs = {}, {}, {curve.name: curve for curve in spec.across_curves()}
    for sweep in kept:
        index = sweep['run']
        if index >= len(table['label']):
            continue
        run_spec = parameter_set_spec(spec, {name: column[index] for name, column in table['parameters'].items()})
        label, points = run_label(report, index), SweepPoints(run_spec, sweep).result
        for name in sweep['derived']:
            values.setdefault(name, []).append((label, points['x'], points['series'][name], (units or {}).get(name, '')))
        for _plot, xy, _errors in across_curve_plots(run_spec, sweep):
            for name, series in ({} if xy is None else xy['curve_series']).items():
                curves.setdefault(name, []).append((label, xy['x'], xy['series'][series], curve_specs[name].unit))
    in_order = any(sweep.get('continued') for sweep in kept)
    plots = []
    for name, lines in values.items():
        plots.append((name, parameter, curve_xy(
            lines, parameter, '', name, in_order, connected=True, log_x=log_axis(np.concatenate([x for _, x, _, _ in lines])),
            log_y=log_axis(np.concatenate([y for _, _, y, _ in lines])))))
    for name, lines in curves.items():
        curve = curve_specs[name]
        plots.append((name if name not in values else f'{name}_curve', parameter, curve_xy(
            lines, parameter, '', curve.label or name, connected=True, log_x=bool(curve.log_x), log_y=bool(curve.log_y))))
    return plots


def sweep_sample_names(spec) -> frozenset:
    """What a value or curve across the sweep of spec may read per point: its derived values and the parameters that
    follow the swept one."""
    names = {derived.name for derived in spec.run_values()}
    return frozenset(names) | (live_parameter_names(spec, spec.study.sweep.parameter) if spec.study.sweep else frozenset())
