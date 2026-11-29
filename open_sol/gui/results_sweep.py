"""Results panel Sweep tab (a ResultsPanel mixin): plots of the sweep values' results (analytic.sweep_quantities)
with their analytic and reference overlays (GUI thread)."""
import math

import numpy as np
from PySide6 import QtWidgets

from ..model.analytic import (FAR_FIELD_DB_FLOOR, parameters_with, split_key, sweep_curve, sweep_derived_xy,
                              sweep_overlay_xy, sweep_quantities, sweep_table_xy)
from ..model.expressions import error_message
from ..viz.common import normalised_db
from .forms import selectable
from .plot_view import POINT_OPTIONS, SERIES_COLORS, curve_xy, dashed_pen
from .results_common import _CURVE_ERRORS, _FLUX_SERIES, _REFERENCE_PEN, _sorted_xy


def _final_value(result):
    """Last sample of a timeseries result dict (NaN when empty or missing)."""
    values = np.asarray(result['values'], dtype=np.float64) if isinstance(result, dict) else np.empty(0)
    return float(values[-1]) if values.size else math.nan


def _sweep_plot_label(quantity, parameter, axis, result_series):
    """Sweep tab plot name of an analytic.sweep_quantities entry (axis: the derived series' x label; result_series:
    {key: number of its 'result' entries}); the view keys its overlays by it."""
    kind, name, series = quantity
    if kind == 'derived':
        return f'Derived value: {name}'
    if kind == 'result':
        return f'Result: {name}' + (f' [{series}]' if result_series[name] > 1 else '')
    if kind == 'series':
        return f'Derived value vs {axis}: {name}'
    if kind == 'final':
        return f'Final value vs {parameter}: {name}'
    return f'Table column vs {parameter}: {name} {series} (sorted per value)'


class SweepTabMixin:
    """ResultsPanel part of the Sweep tab (uses the panel's _document, _current_sweep, _plot_view, _run_note,
    _analytic_curves, _curve_spec and _draw_feature_curves)."""

    def _build_sweep_tab(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        self._sweep_info = selectable(QtWidgets.QLabel('No sweep in the last study.'))
        self._sweep_view = self._plot_view(
            lambda: self._sweep_plots, overlays=self._sweep_overlays, curve_options=self._sweep_curve_options,
            note=lambda name, xy: self._run_note(), export_stem=lambda name: name or 'sweep',
            empty_text='run a sweep first')
        self._sweep_view.plot_combo.setToolTip('Quantity plotted against the swept parameter')
        layout.addWidget(self._sweep_info)
        layout.addWidget(self._sweep_view, 1)
        return tab

    # ---- sweep tab ----
    def _update_sweep_tab(self):
        """Sweep plots of the last study, or of the values done so far of a running sweep (one per
        analytic.sweep_quantities entry: derived value, 1D result series, derived series, final value and table
        column), kept for the Sweep view; references and analytic curves are drawn as its overlays."""
        sweep = self._current_sweep()
        self._sweep_plots, self._sweep_quantities, self._sweep_value_results = [], {}, {}
        errors = []
        if sweep:
            quantities = sweep_quantities(sweep, sweep.get('results') or [])
            result_series = {}   # key -> its number of 'result' entries (series choices)
            for kind, name, _series in quantities:
                if kind == 'result':
                    result_series[name] = result_series.get(name, 0) + 1
            axis = next((xy['x_label'].lower() for xy in sweep.get('derived_series') or [] if xy), '')
            for quantity in quantities:
                label = _sweep_plot_label(quantity, sweep['parameter'], axis, result_series)
                try:
                    xy = self._sweep_xy(sweep, label, *quantity)
                except ValueError as exc:
                    errors.append(f'{label}: {error_message(exc)}')
                    xy = None
                self._sweep_plots.append((label, xy))
                self._sweep_quantities[label] = quantity
            running = sweep is self._live_sweep   # _current_sweep prefers the finished table
            self._sweep_info.setText(f"Sweep over {sweep['parameter']}: {len(sweep['values'])} values"
                                     + (' done so far (running)' if running else ''))
        else:
            self._sweep_info.setText('No sweep in the last study.')
        self._sweep_view.set_error('; '.join(errors))
        self._sweep_view.request_redraw()

    def _sweep_xy(self, sweep, label, quantity_kind, name, series):
        """xy of one sweep_quantities entry: scalars vs the swept parameter (derived, final), table bands
        '<column>_<k>' (series = the column), or one curve per swept value (result key and series, derived series
        name: analytic.sweep_overlay_xy; ValueError for a table the bands cannot be built from)."""
        parameter, parameter_values = sweep['parameter'], np.asarray(sweep['values'], dtype=np.float64)
        per_value_results = list(sweep.get('results') or [])[:parameter_values.size]
        per_value_results += [None] * (parameter_values.size - len(per_value_results))
        if quantity_kind == 'table':
            tables = [(per_value or {}).get(name) for per_value in per_value_results]
            tables = [table if isinstance(table, dict) and table.get('kind') == 'table' else None for table in tables]
            bands = sweep_table_xy(parameter, parameter_values, tables, series)
            return curve_xy([(band, bands['x'], values, bands['series_units'].get(band, ''))
                             for band, values in bands['series'].items()], parameter, '', f'{name} {series}')
        if quantity_kind in ('derived', 'final'):
            if quantity_kind == 'derived':
                scalars, curve_name, unit = sweep['derived'][name], name, ''
            else:   # last sample of each value's timeseries (NaN where a value has none)
                results = [(per_value or {}).get(name) for per_value in per_value_results]
                scalars = [_final_value(result) for result in results]
                curve_name = f'{name} (final value)'
                unit = next((result.get('unit', '') for result in results if isinstance(result, dict)), '')
            xy = sweep_derived_xy(parameter, parameter_values, {curve_name: scalars})
            values = xy['series'][curve_name]
            finite = np.isfinite(values)
            return curve_xy([(curve_name, xy['x'][finite], values[finite], unit)], parameter, '', curve_name)
        if quantity_kind == 'series':   # each value's derived_series xy, its series `name`
            results, series = list(sweep.get('derived_series') or []), name
        else:
            results = [(per_value or {}).get(name) for per_value in per_value_results]
        xy, value_indices = sweep_overlay_xy(parameter, parameter_values, results, series)
        self._sweep_value_results[label] = {curve: (float(parameter_values[index]), results[index])
                                            for curve, index in value_indices.items()}
        return None if xy is None else _sorted_xy(xy)

    def _sweep_curve_options(self, name, xy, series):
        """Markers on the scalar / band plots and on one-point value curves (a pen-only one-point curve draws
        nothing)."""
        if (self._sweep_quantities.get(name, ('',))[0] not in ('result', 'series')
                or np.size(xy['series'][series]) < 2):
            return POINT_OPTIONS
        return {}

    def _sweep_overlays(self, plot, drawn):
        sweep = self._current_sweep()
        quantity = self._sweep_quantities.get(drawn.name)
        if not sweep or quantity is None:
            return
        quantity_kind, name, result_series = quantity
        report = self._sweep_view.add_error
        if quantity_kind in ('derived', 'final'):
            self._draw_sweep_curves(plot, sweep, name, report)
        elif quantity_kind == 'table':
            for series, color in drawn.drawn:
                self._draw_sweep_analytic(plot, series, color, report)
            self._draw_sweep_analytic(plot, '', SERIES_COLORS[0], report)
        elif quantity_kind == 'result' and self._analytic_curves(name):   # each value's curves at its parameters
            curve_spec, key = self._curve_spec(), split_key(name)
            value_results = self._sweep_value_results.get(drawn.name, {})
            for position, (series, color) in enumerate(drawn.drawn):
                value, result = value_results[series]
                self._draw_sweep_value_curves(plot, key, result, result_series, color, drawn.x_scale,
                                              parameters_with(curve_spec, sweep['parameter'], value),
                                              legend=position == 0, report=report)

    def _plot_sweep_curve(self, plot, label, expression, pen, report):
        """sweep_curve of expression on the Sweep plot; False (reported) when it fails."""
        try:
            x, y = sweep_curve(expression, self._curve_spec())
        except _CURVE_ERRORS as exc:
            report(f'{label}: {error_message(exc)}')
            return False
        plot.plot(x, y, pen=pen, name=label, connect='finite')
        return True

    def _draw_sweep_analytic(self, plot, series, color, report):
        """The sweep analytic curves of exactly this series, dashed in color."""
        for curve in self._analytic_curves('sweep'):
            if curve.series == series:
                self._plot_sweep_curve(plot, f'{curve.name} (analytic)', curve.expression, dashed_pen(color), report)

    def _draw_sweep_value_curves(self, plot, key, result, series, color, x_scale, parameters, legend, report):
        """Dashed curves targeting result key over one sweep value's result, in the coordinates of
        analytic.sweep_value_curve (series: the drawn xy / flux series, '' = its default)."""
        kind = result.get('kind') if isinstance(result, dict) else None
        options = {'parameters': parameters, 'legend': legend, 'report': report}
        if kind == 'flux_spectrum':
            self._draw_feature_curves(plot, key, result, color, series or _FLUX_SERIES, x_scale, **options)
        elif kind == 'timeseries':
            self._draw_feature_curves(plot, key, result, color, **options)
        elif kind == 'far_field':
            self._draw_feature_curves(
                plot, key, result, color, **options,
                transform=lambda angle, values: (np.degrees(angle), normalised_db(values, FAR_FIELD_DB_FLOOR)[1]))
        elif kind == 'xy' and result['series']:
            self._draw_feature_curves(plot, key, result, color, series or next(iter(result['series'])), x_scale,
                                      **options)

    def _draw_sweep_curves(self, plot, sweep, name, report):
        """Grey dotted reference of derived value `name` (the document's expression on analytic.sweep_curve's points,
        else the summary's per value), then the sweep analytic curves of series name or '' dashed in the next series colours."""
        drawn_reference = False
        for derived in self._document.spec.derived_values:
            if derived.name == name and derived.reference is not None:
                expression = (derived.reference if isinstance(derived.reference, str)
                              else repr(float(derived.reference)))
                drawn_reference = (self._plot_sweep_curve(plot, f'{name} reference', expression, _REFERENCE_PEN,
                                                          report) or drawn_reference)
        stored = (sweep.get('reference') or {}).get(name)
        if not drawn_reference and stored is not None:   # definition removed or failing: the run's references
            values = np.asarray(sweep['values'], dtype=np.float64)
            order = np.argsort(values)
            plot.plot(values[order], np.asarray(stored, dtype=np.float64)[order], pen=_REFERENCE_PEN,
                      name=f'{name} reference (run)', connect='finite')
        analytic = [curve for curve in self._analytic_curves('sweep') if curve.series in ('', name)]
        for position, curve in enumerate(analytic, start=1):   # colour 0 is the simulated series
            self._plot_sweep_curve(plot, f'{curve.name} (analytic)', curve.expression,
                                   dashed_pen(SERIES_COLORS[position % len(SERIES_COLORS)]), report)
