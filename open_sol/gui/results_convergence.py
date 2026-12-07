"""Results panel Convergence tab (a ResultsPanel mixin): the mesh refinement levels of summary 'convergence' as a
table and plots, the adapted meshes shown on the canvas and Keep adapted mesh (GUI thread)."""
from PySide6 import QtCore, QtWidgets

from ..app_state.results_study import (CONVERGENCE_EMPTY, CONVERGENCE_PLOT_TIP, CONVERGENCE_REFERENCE_SERIES,
                                       CONVERGENCE_TABLE_TIP, KEEP_MESH_TIP, NO_CONVERGENCE, adapted_mesh_estimates,
                                       can_keep_adapted_meshes, convergence_info, convergence_plots,
                                       convergence_report, convergence_table, keep_adapted_mesh_text,
                                       level_label_text, richardson_text)
from ..model.expressions import error_message
from .forms import fill_table, read_only_table, rich_tooltip, wrapped_label
from .helpers import USER_ERRORS
from .plot_view import POINT_OPTIONS, file_stem
from .results_common import _REFERENCE_PEN


class ConvergenceTabMixin:
    """ResultsPanel part of the Convergence tab (uses the panel's _study_summary, _bridge, _canvas, _document,
    _plot_view and _show_message)."""

    # ---- convergence tab (mesh refinement levels, S7.7) ----
    def _build_convergence_tab(self):
        """Mesh refinement of the last study (summary 'convergence'): stop message, one table row per level, the
        Richardson estimate, value / error plots versus the cell count and 'Keep adapted mesh'."""
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        self._convergence_info = wrapped_label(NO_CONVERGENCE, QtCore.Qt.TextFormat.PlainText)
        self._convergence_table = read_only_table((), CONVERGENCE_TABLE_TIP)
        self._convergence_view = self._plot_view(
            self._convergence_plots, curve_options=self._convergence_curve_options,
            note=lambda name, xy: self._run_note(), export_stem=lambda name: file_stem(name, 'convergence'),
            empty_text=CONVERGENCE_EMPTY)
        self._convergence_view.plot_combo.setToolTip(CONVERGENCE_PLOT_TIP)
        self._richardson_label = wrapped_label(text_format=QtCore.Qt.TextFormat.PlainText)
        self._keep_mesh_button = QtWidgets.QPushButton('Keep adapted mesh')
        self._keep_mesh_button.setToolTip(rich_tooltip(KEEP_MESH_TIP))
        self._keep_mesh_button.setEnabled(False)
        self._keep_mesh_button.clicked.connect(lambda checked=False: self._keep_adapted_meshes())
        layout.addWidget(self._convergence_info)
        layout.addWidget(self._splitter(self._convergence_table, self._convergence_view), 1)
        layout.addWidget(self._richardson_label)
        layout.addWidget(self._row(self._keep_mesh_button, None))
        return tab

    def _convergence_report(self):
        """summary 'convergence' of the last study (mesh refinement levels), None without one."""
        return convergence_report(self._study_summary)

    def _update_convergence_tab(self):
        """Fill the Convergence tab and the level label from the study summary and hand the canvas the meshes of the
        last level ('Show mesh'); empty without mesh refinement (app_state.results_study)."""
        report = self._convergence_report()
        spec = self._bridge.results_spec or self._document.spec
        table = self._convergence_table
        table.setRowCount(0)
        table.setColumnCount(0)
        self._keep_mesh_button.setEnabled(can_keep_adapted_meshes(report))
        level_text = level_label_text(self._study_summary, spec)
        self._level_label.setText(level_text)
        self._level_label.setVisible(bool(level_text))
        self._canvas.set_results_meshes(*adapted_mesh_estimates(self._bridge.results_spec, report,
                                                                self._document.registry))
        self._convergence_view.request_redraw()
        info, color = convergence_info(report)
        self._convergence_info.setText(info)
        self._convergence_info.setStyleSheet(f'color:{color};' if color else '')
        self._richardson_label.setText(richardson_text(report))
        headers, rows = convergence_table(report, spec)
        if headers:
            table.setColumnCount(len(headers))
            table.setHorizontalHeaderLabels(headers)
            fill_table(table, rows)

    def _convergence_plots(self):
        """[(name, xy)] of the Convergence view (app_state.results_study.convergence_plots)."""
        return convergence_plots(self._convergence_report(), self._bridge.results_spec or self._document.spec)

    @staticmethod
    def _convergence_curve_options(name, xy, series):
        """Reference lines (Richardson extrapolation, tolerance) grey dotted; the level values with markers."""
        return {'pen': _REFERENCE_PEN} if series in CONVERGENCE_REFERENCE_SERIES else POINT_OPTIONS

    def _keep_adapted_meshes(self):
        """'Keep adapted mesh': the last level's refined meshes become model meshes (document.keep_adapted_meshes)."""
        report = self._convergence_report()
        if report is None:
            return
        try:
            names = self._document.keep_adapted_meshes(report.get('adapted_meshes') or [])
        except USER_ERRORS as exc:
            self._show_message(f'Keep adapted mesh: {error_message(exc)}')
            return
        self._show_message(keep_adapted_mesh_text(names), error=False)
