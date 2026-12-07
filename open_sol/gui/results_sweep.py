"""Results panel Sweep tab (a ResultsPanel mixin): plots of the sweep values' results (analytic.sweep_quantities)
with their analytic and reference overlays (GUI thread). The plot and overlay rules are app_state.results_tabs (shared
with the browser GUI)."""
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..app_state.results_tabs import sweep_info_text, sweep_overlay_lines, sweep_point_markers, sweep_view_plots
from ..model.analytic import parameters_with
from .forms import selectable
from .plot_view import POINT_OPTIONS
from .results_common import _REFERENCE_PEN

_DASH = QtCore.Qt.PenStyle.DashLine


class SweepTabMixin:
    """ResultsPanel part of the Sweep tab (uses the panel's _document, _current_sweep, _plot_view, _run_note,
    _analytic_curves and _curve_spec)."""

    def _build_sweep_tab(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        self._sweep_info = selectable(QtWidgets.QLabel(sweep_info_text(None, False)))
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
        """Sweep plots of the last study, or of the values done so far of a running sweep
        (app_state.results_tabs.sweep_view_plots), kept for the Sweep view; references and analytic curves are drawn
        as its overlays."""
        sweep = self._current_sweep()
        self._sweep_plots, self._sweep_quantities, self._sweep_value_results, errors = (
            sweep_view_plots(sweep) if sweep else ([], {}, {}, []))
        self._sweep_info.setText(sweep_info_text(sweep, sweep is not None and sweep is self._live_sweep))
        self._sweep_view.set_error('; '.join(errors))
        self._sweep_view.request_redraw()

    def _sweep_curve_options(self, name, xy, series):
        quantity = self._sweep_quantities.get(name, ('', '', ''))
        return POINT_OPTIONS if sweep_point_markers(quantity, xy, series) else {}

    def _sweep_overlays(self, plot, drawn):
        sweep = self._current_sweep()
        quantity = self._sweep_quantities.get(drawn.name)
        if not sweep or quantity is None:
            return
        curve_spec = self._curve_spec()
        lines, errors = sweep_overlay_lines(
            sweep, quantity, drawn.drawn, drawn.x_scale, self._sweep_value_results.get(drawn.name, {}), curve_spec,
            self._analytic_curves, self._document.spec.derived_values,
            lambda value: parameters_with(curve_spec, sweep['parameter'], value))
        for text in errors:
            self._sweep_view.add_error(text)
        for name, x, y, color, style, _series in lines:
            pen = _REFERENCE_PEN if style == 'reference' else pg.mkPen(color, width=1.5, style=_DASH)
            plot.plot(x, y, pen=pen, name=name, connect='finite')
