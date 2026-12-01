"""Results panel Convergence tab (a ResultsPanel mixin): the mesh refinement levels of summary 'convergence' as a
table and plots, the adapted meshes shown on the canvas and Keep adapted mesh (GUI thread)."""
import copy

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..core.constants import TENSOR_MESH
from ..model.expressions import evaluate_parameters, error_message
from ..model.meshing import MESH_ESTIMATE_ERRORS, estimate_mesh
from ..model.spec import ModelSpec
from .forms import fill_table, read_only_table, rich_tooltip, table_number, wrapped_label
from .helpers import USER_ERRORS, format_duration
from .plot_view import POINT_OPTIONS, curve_xy, file_stem
from .results_common import _REFERENCE_PEN

# Convergence tab (mesh refinement levels, S7.7)
_NO_CONVERGENCE = 'No mesh refinement in the last study (Study settings: Mesh refinement).'
_CONVERGENCE_REFERENCE_SERIES = ('Richardson extrapolation', 'tolerance')   # drawn with _REFERENCE_PEN
_STOP_REASON_TEXTS = {'max_levels': 'maximum number of refinements reached', 'max_cells': 'maximum number of cells '
                      'reached', 'memory': 'the next level would not fit in memory', 'no_refinement': 'no further '
                      'refinement possible', 'not_finite': 'the watched value is not a finite number', 'cancelled':
                      'stopped', 'failed': 'a level failed'}
_KEEP_MESH_TIP = ("Add the meshes of the last refinement level to the model as new meshes named '<mesh>_adapted' and "
                  'run the physics of each refined mesh on them, so later runs start from the adapted mesh.\n\n'
                  'The original meshes stay in the model, unused. Undo removes the new ones again.')
_CONVERGENCE_TABLE_TIP = ('One row per mesh refinement level; level 0 is the run on the model meshes.\n\n'
                          '- Cells: every cell of the mesh, absorbing layers included (triangle meshes: elements)\n'
                          '- Relative change: change of the watched derived value from the previous level, relative '
                          'to its value; the refinement stops when it is within the tolerance')


class ConvergenceTabMixin:
    """ResultsPanel part of the Convergence tab (uses the panel's _study_summary, _bridge, _canvas, _document,
    _plot_view and _show_message)."""

    # ---- convergence tab (mesh refinement levels, S7.7) ----
    def _build_convergence_tab(self):
        """Mesh refinement of the last study (summary 'convergence'): stop message, one table row per level, the
        Richardson estimate, value / error plots versus the cell count and 'Keep adapted mesh'."""
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        self._convergence_info = wrapped_label(_NO_CONVERGENCE, QtCore.Qt.TextFormat.PlainText)
        self._convergence_table = read_only_table((), _CONVERGENCE_TABLE_TIP)
        self._convergence_view = self._plot_view(
            self._convergence_plots, curve_options=self._convergence_curve_options,
            note=lambda name, xy: self._run_note(), export_stem=lambda name: file_stem(name, 'convergence'),
            empty_text='run a study with mesh refinement first')
        self._convergence_view.plot_combo.setToolTip('The watched derived value, or the relative error estimates, '
                                                     'versus the number of cells')
        self._richardson_label = wrapped_label(text_format=QtCore.Qt.TextFormat.PlainText)
        self._keep_mesh_button = QtWidgets.QPushButton('Keep adapted mesh')
        self._keep_mesh_button.setToolTip(rich_tooltip(_KEEP_MESH_TIP))
        self._keep_mesh_button.setEnabled(False)
        self._keep_mesh_button.clicked.connect(lambda checked=False: self._keep_adapted_meshes())
        layout.addWidget(self._convergence_info)
        layout.addWidget(self._splitter(self._convergence_table, self._convergence_view), 1)
        layout.addWidget(self._richardson_label)
        layout.addWidget(self._row(self._keep_mesh_button, None))
        return tab

    def _convergence_report(self):
        """summary 'convergence' of the last study (mesh refinement levels), None without one."""
        return (self._study_summary or {}).get('convergence') or None

    def _update_convergence_tab(self):
        """Fill the Convergence tab and the level label from the study summary and hand the canvas the meshes of the
        last level ('Show mesh'); empty without mesh refinement."""
        report = self._convergence_report()
        levels = list((report or {}).get('levels') or [])
        last_level = int(levels[-1].get('level') or 0) if levels else 0
        table = self._convergence_table
        table.setRowCount(0)
        table.setColumnCount(0)
        self._keep_mesh_button.setEnabled(bool(report and last_level > 0 and report.get('adapted_meshes')))
        self._update_level_label(report, levels)
        self._canvas.set_results_meshes(*self._adapted_mesh_estimates(report, last_level))
        self._convergence_view.request_redraw()
        if report is None:
            self._convergence_info.setText(_NO_CONVERGENCE)
            self._convergence_info.setStyleSheet('')
            self._richardson_label.setText('')
            return
        target = str(report.get('target', ''))
        delta_s = report.get('delta_s') is not None   # AdaptationSpec.delta_s: the scattering-parameter stop
        refined = set(report.get('meshes') or [])
        mesh_names = list(dict.fromkeys(name for record in levels for name in (record.get('cells') or {})))
        other_names = list(dict.fromkeys(name for record in levels for name in (record.get('derived') or {})
                                         if name != target))
        headers = ['Level', *(f"Mesh '{name}' {self._cells_word(name).lower()}" + ('' if name in refined else
                                                                                    ' (fixed)')
                              for name in mesh_names),
                   *((target, 'Relative change') if target else ()),
                   *(('Largest scattering-parameter change',) if delta_s else ()), *other_names, 'Study time',
                   'Status']
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        rows = []
        for row, record in enumerate(levels):
            cells, derived = record.get('cells') or {}, record.get('derived') or {}
            rows.append([str(record.get('level', row)),
                         *(f'{int(cells[name]):,}' if cells.get(name) is not None else '' for name in mesh_names),
                         *((table_number(record.get('value'), 10), table_number(record.get('relative_change'), 3))
                           if target else ()),
                         *((table_number(record.get('delta_s'), 3),) if delta_s else ()),
                         *(table_number(derived.get(name)) for name in other_names),
                         format_duration(record.get('study_seconds')), str(record.get('status', ''))])
        fill_table(table, rows)
        method = {'adaptive': 'Adaptive', 'uniform': 'Uniform'}.get(report.get('method'), str(report.get('method')))
        meshes_text = ', '.join(f"'{name}'" for name in report.get('meshes') or [])
        watched = [f"{target} (tolerance {table_number(report.get('tolerance'), 3)})"] if target else []
        if delta_s:
            watched.append(f"the scattering parameters (largest change {table_number(report.get('delta_s'), 3)})")
        self._convergence_info.setText(
            f"{method} refinement of mesh{'es' if len(refined) > 1 else ''} {meshes_text} watching "
            f"{' and '.join(watched)}: {report.get('message', '')}")
        self._convergence_info.setStyleSheet(f"color:{'#205020' if report.get('converged') else '#9a5b00'};")
        fit = report.get('richardson')
        if fit and fit.get('order_cells') is not None:
            fit_levels = list(fit.get('levels') or [])
            levels_text = f' over levels {fit_levels[0]}–{fit_levels[-1]}' if fit_levels else ''
            text = (f"Richardson extrapolation{levels_text}: {fit['extrapolated']:.10g} ± {fit['error_estimate']:.3g} "
                    f"(relative {table_number(fit.get('relative_error_estimate'), 3)}); observed order "
                    f"{table_number(fit.get('order'), 3)} in the cell size ({fit['order_cells']:.3g} in the cell "
                    'count).')
        elif fit:   # the last change was zero
            text = f"Richardson extrapolation: the value stopped changing at {fit['extrapolated']:.10g}."
        else:
            text = f"No Richardson extrapolation: {report.get('richardson_note') or 'it needs three levels'}."
        self._richardson_label.setText(text)

    def _update_level_label(self, report, levels):
        """Label above the tabs naming the mesh refinement level (and its meshes) the results come from; hidden
        without mesh refinement."""
        if not report or not levels:
            self._level_label.hide()
            return
        last = levels[-1]
        cells = '; '.join(f"mesh '{name}' {int(count):,} {self._cells_word(name).lower()}"
                          for name, count in (last.get('cells') or {}).items() if count is not None)
        stop_reason = report.get('stop_reason', '')
        state = ('converged' if report.get('converged') else
                 f"not converged ({_STOP_REASON_TEXTS.get(stop_reason, stop_reason)})")
        if (self._study_summary or {}).get('session_live', True):
            shown = f"the results shown are those of level {last.get('level')}"
        else:
            shown = (f"level {last.get('level')} was the last one computed, but its fields are gone (a later level "
                     'failed)')
        self._level_label.setText(f'Mesh refinement {state}: {shown}, on {cells}. Every level: Convergence tab.')
        self._level_label.show()

    def _cells_word(self, mesh_name):
        """'Elements' for a triangle mesh of the results' spec, else 'Cells'."""
        spec = self._bridge.results_spec or self._document.spec
        try:
            kind = spec.mesh_by_name(mesh_name).kind
        except KeyError:
            kind = TENSOR_MESH
        return 'Cells' if kind == TENSOR_MESH else 'Elements'

    def _adapted_mesh_estimates(self, report, last_level):
        """({mesh name: estimate}, level text) of the refined meshes the results were computed on when they are not
        the model's (last level > 0), for the canvas 'Show mesh'; ({}, '') otherwise or when not estimable."""
        spec = self._bridge.results_spec
        if not report or last_level <= 0 or spec is None:
            return {}, ''
        try:
            adapted = ModelSpec.from_dict({'meshes': copy.deepcopy(list(report.get('adapted_meshes') or []))}).meshes
            by_name = {mesh_spec.name: mesh_spec for mesh_spec in adapted}
            level_spec = spec.copy()
            level_spec.meshes = [by_name.get(mesh_spec.name, mesh_spec) for mesh_spec in level_spec.meshes]
            parameters = evaluate_parameters(level_spec.parameters)
            estimates = {name: estimate_mesh(level_spec, parameters, self._document.registry, name)
                         for name in by_name}
        except MESH_ESTIMATE_ERRORS:
            return {}, ''
        return estimates, f'mesh refinement level {last_level}'

    def _convergence_plots(self):
        """[(name, xy)] of the Convergence view: the watched value (+ its Richardson extrapolation) and the relative
        error estimates (+ the tolerance) versus the cell count of the refined meshes, log axes."""
        report = self._convergence_report()
        levels = list((report or {}).get('levels') or [])
        if not levels:
            return []
        target = str(report.get('target', 'value'))
        cells = np.array([float(record.get('refined_cells') or record.get('n_cells') or np.nan) for record in levels])
        values = np.array([np.nan if record.get('value') is None else float(record['value']) for record in levels])
        refined = list(report.get('meshes') or [])
        word = 'Elements' if refined and all(self._cells_word(name) == 'Elements' for name in refined) else 'Cells'
        x_label = f'{word} in the simulated region' + (' (refined meshes)' if len(refined) > 1 else '')
        fit = report.get('richardson') or {}
        extrapolated = float(fit['extrapolated']) if fit.get('order_cells') is not None else None
        value_curves = [(target, cells, values, '')]
        if extrapolated is not None:
            value_curves.append(('Richardson extrapolation', cells, np.full(cells.size, extrapolated), ''))
        changes = np.array([np.nan if record.get('relative_change') is None else float(record['relative_change'])
                            for record in levels])
        error_curves = [('relative change from the previous level', cells, changes)]
        if extrapolated:   # set and nonzero
            error_curves.append(('relative distance to the extrapolated value', cells,
                                 np.abs(values - extrapolated) / abs(extrapolated)))
        error_curves.append(('tolerance', cells, np.full(cells.size, float(report.get('tolerance') or np.nan))))
        if report.get('delta_s') is not None:   # the scattering-parameter stop: its change and its threshold
            error_curves.append(('largest scattering-parameter change', cells,
                                 np.array([np.nan if record.get('delta_s') is None else float(record['delta_s'])
                                           for record in levels])))
        with np.errstate(invalid='ignore'):   # log axis: zero (no change) and NaN are left out
            error_curves = [(name, x, np.where(y > 0.0, y, np.nan), '1') for name, x, y in error_curves]
        return [(f'{target} versus mesh size', curve_xy(value_curves, x_label, '1', target, log_x=True)),
                ('Relative error estimate', curve_xy(error_curves, x_label, '1', 'relative error', log_x=True,
                                                     log_y=True))]

    @staticmethod
    def _convergence_curve_options(name, xy, series):
        """Reference lines (Richardson extrapolation, tolerance) grey dotted; the level values with markers."""
        return {'pen': _REFERENCE_PEN} if series in _CONVERGENCE_REFERENCE_SERIES else POINT_OPTIONS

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
        self._show_message(f"Adapted mesh kept in the model as {', '.join(names)}; the physics of the refined meshes "
                           'now run on it.', error=False)
