"""ResultsPanel: field selection, snapshots and export plus result tabs (probes, spectra, far field, DFT, curves & tables,
derived values, derived curves, sweep, line profile; hidden without content). Every curve plot is a plot_view
ResultPlotView fed from GUI-thread data; session access only via bridge.call (CPU data back). The Field, Probes /
Spectra / Far field / DFT, Sweep, Line profile and Convergence tabs are mixins (results_field, results_spectra,
results_sweep, results_profile, results_convergence); Estimation is its own widget (estimation_results)."""
import copy
import os

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..app_state.results_field import DERIVED_HEADERS, EXPORT_TABLE_TIP, curves_by_name as _curves_by_name
from ..app_state.results_field import derived_definition as _derived_definition
from ..app_state.results_field import (derived_export_table, derived_rows, raw_result_problem,
                                       evaluate_derived_with_definitions as _evaluate_derived_values)
from ..app_state.results_plots import feature_curve_lines
from ..app_state.results_tabs import (TABLE_X_TIP, XY_SERIES_TIP, curve_result_keys, keys_by_kind, table_headers,
                                      table_overlay_column,
                                      table_x_columns, xy_table_view_xy)
from ..app_state.results_text import (BUILD_FAILED_REASON as _BUILD_FAILED_REASON, RUN_DROPPED_REASON,
                                      RUN_NOTE as _RUN_NOTE, SECTORS_TIP, built_text, out_of_date_text,
                                      refinement_text, sectors_table, study_finished_text, study_lost_reason,
                                      sweep_step_text)
from ..io.model_io import export_result
from ..model.analytic import built_parameters, derived_curve_plots, is_wavelength_xy
from ..model.result_views import curve_error_notes, feature_fetcher
from ..viz.result_plots import table_cell_text
from .estimation_results import EstimationTab, estimation_curve_options, estimation_plots, estimation_report
from .forms import derived_operation_text, fill_table, read_only_table, rich_tooltip, wrapped_label
from .helpers import ask_save_path
from .plot_view import (PLOT_FILE_TYPES, POINT_OPTIONS, SERIES_COLORS, TABLE_FILE_TYPES, ResultPlotView, dashed_pen,
                        file_stem, fill_combo, write_export)
from .results_common import _PROFILE_HINT, _REFERENCE_PEN, _error_text, _key_text
from .results_convergence import ConvergenceTabMixin
from .results_field import FieldTabMixin
from .results_profile import ProfileTabMixin
from .results_spectra import SpectraTabsMixin
from .results_sweep import SweepTabMixin

_DERIVED_TABLE_SECTIONS = ('all', 'results', 'physics', 'mesh', 'parameters')   # document edits that change its rows
_CSV_FIRST_FILE_TYPES = TABLE_FILE_TYPES[::-1]   # table results: their .npz holds metadata only


# ---- worker-side helpers (run inside bridge.call on the worker thread; return CPU data) ----
def _fetch_feature_results(session, keys):
    """{(physics, feature): 1D result dict (dft_fields: metadata only) or error text} of the given features."""
    results = {}
    for physics, feature in keys:
        try:
            results[(physics, feature)] = session.feature_result(physics, feature)
        except Exception as exc:   # one failing feature must not hide the others; reported in the panel
            results[(physics, feature)] = f'{type(exc).__name__}: {exc}'
    return results


def _evaluate_derived_curves(session, curves):
    """analytic.derived_curve_plots of DerivedCurveSpec copies over the session's feature results (each fetched once)
    and parameters."""
    return derived_curve_plots(curves, feature_fetcher(session), session.parameters)


# ---- shared helpers ----
class ResultsPanel(FieldTabMixin, SpectraTabsMixin, SweepTabMixin, ProfileTabMixin, ConvergenceTabMixin,
                   QtWidgets.QWidget):
    """Results dock: field display / snapshots / export and 1D result tabs; data arrives through the WorkerBridge."""
    availability_changed = QtCore.Signal(bool)   # has_results changed (the tree's 'Results' node follows it)
    # 3D preview cut planes: True = the shown session field or its cut changed (refetch), False = colours only; every
    # code path changing the shown session field emits it
    field_view_changed = QtCore.Signal(bool)

    def __init__(self, document, bridge, canvas, parent=None):
        super().__init__(parent)
        self._document = document
        self._bridge = bridge
        self._canvas = canvas
        self._summary = None             # BuildSummary of the current session
        self._study_summary = None       # StudyFinished.summary of the last study
        self._session_parameters = None  # parameters of the worker session (fetched after Built), None until known
        self._run_active = False        # a study of the current model runs (curve views show _RUN_NOTE)
        self._results = {}               # (physics, feature) -> fetched 1D result dict
        self._live_series = {}           # (physics, feature) -> live timeseries dict
        self._fft_cache = {}             # (physics, feature) -> (result dict, sample count, remove_mean, spectrum)
        self._derived_values = {}        # derived value name -> (_derived_definition, value, error text or None)
        self._built_derived = {}         # derived value name -> _derived_definition in the spec of the last build
        self._profile = None             # profile dict shown in the Line profile tab ('curve': line curve name)
        self._profile_curve_names = []   # line analytic curves parallel to the profile combo (after its first entry)
        # (fetch key, run summary, (fields, moment, mid_run)) of the last line-curve fetch: an edit that leaves the key (curve line,
        # field, plane, snapshot, interface, projection, sampling, parameters, run) unchanged redraws without a fetch
        self._profile_fetched = None
        self._field_choices = []         # [(physics, component)] parallel to the field combo (the chosen physics)
        self._field_infos = {}           # (physics, component) -> FieldInfo of every physics
        self._field_physics = []         # physics names parallel to the physics combo of the Field tab
        self._feature_kinds = []         # [(physics, feature, result_kind)] of the current build
        self._probe_keys, self._far_field_keys, self._dft_keys = [], [], []
        self._spectrum_keys = []         # flux spectra + xy results known to be versus wavelength, in feature order
        self._xy_table_keys = []         # 'table' and the other 'xy' results (unfetched xy included), in feature order
        self._wavelength_xy_keys = set() # xy keys whose fetched result was versus wavelength (kept until replaced)
        self._ratio_notes = {}           # Spectra quantity -> ratio note text of the last ratio plots
        self._sweep_plots = []           # [(label, xy or None)] of the last study's sweep (the Sweep view's plots)
        self._sweep_quantities = {}      # sweep plot label -> its analytic.sweep_quantities (kind, name, series)
        self._sweep_value_results = {}   # 'result' / 'series' plot label -> {series: (swept value, result dict)}
        self._live_sweep = None          # SweepValueDone.sweep of the sweep still running (None: none / finished)
        self._derived_series_plots = []  # [(label, xy)] of the last run's derived_series (Derived values tab)
        self._sweep_field_value = None   # index of the sweep value whose kept snapshots the Field tab shows, or None
        self._snapshot_times = []
        self._snapshot_labels = []       # label per snapshot ('lambda = ... nm'), None for time snapshots
        self._show_next_live_frame = False
        self._follow_paused_by_view = False   # 'Follow live' unticked by a snapshot / DFT view: re-ticked on next run
        self._derived_pending = False
        self._derived_curve_plots = []   # analytic.derived_curve_plots of the last evaluation
        self._derived_curves_pending = False
        self._symmetric_override = None  # bool once the user toggled 'Symmetric limits'; None = FieldInfo.signed
        self._session_state_field = None # FieldData of show_selected_field; cleared by a build / study
        self.shown_dft_key = None        # 'physics.feature' of the DFT map last shown on the canvas (View in browser)
        self._session_lost_reason = None # why the worker holds no session for these results (banner text), or None
        self._had_results = False        # has_results at the last availability_changed
        self._plot_views = []            # every ResultPlotView of the panel (_plot_view)
        self._refinement_level = None    # mesh refinement level being computed (counted by Built), None: no such run

        self._snapshot_timer = QtCore.QTimer(self)
        self._snapshot_timer.setSingleShot(True)
        self._snapshot_timer.setInterval(150)
        self._snapshot_timer.timeout.connect(self._fetch_snapshot)
        self._replay_frames = None       # FieldData per snapshot of _replay_key (fetched on Play), or None
        self._replay_key = None          # ('physics.component', _snapshot_plane()) of _replay_frames
        self._unfolded_frames = {}       # id(frame) -> (frame, unfolded copy) of _replay_frames (Unfold mirror planes)
        self._replay_range = None        # [min, max] over every replay frame: fixed colour limits, or None
        self._replay_token = 0           # bumped when the snapshots change: drops a frame fetch still pending
        self._play_timer = QtCore.QTimer(self)
        self._play_timer.timeout.connect(self._advance_replay)

        self._stale_label = wrapped_label('Results out of date: the model changed after the last build / run.')
        self._stale_label.setStyleSheet('background:#fff3cd; color:#664d03; padding:3px;')
        self._stale_label.hide()
        self._sweep_label = wrapped_label()   # running sweep value / mesh refinement level
        self._sweep_label.hide()
        # mesh refinement: level / meshes the results come from
        self._level_label = wrapped_label(text_format=QtCore.Qt.TextFormat.PlainText)
        self._level_label.setStyleSheet('background:#e7f0fb; color:#1a3a66; padding:3px;')
        self._level_label.hide()
        self._message_label = QtWidgets.QLabel()
        self._message_label.setWordWrap(True)
        self._message_label.setTextFormat(QtCore.Qt.TextFormat.PlainText)   # error texts may contain '<...>'
        self._message_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self._tabs = QtWidgets.QTabWidget()
        self._probes_tab = self._build_probes_tab()
        self._spectra_tab = self._build_spectra_tab()
        self._far_field_tab = self._build_far_field_tab()
        self._dft_tab = self._build_dft_tab()
        self._xy_table_tab = self._build_xy_table_tab()
        self._derived_tab = self._build_derived_tab()
        self._derived_curves_tab = self._build_derived_curves_tab()
        self._sweep_tab = self._build_sweep_tab()
        self._sectors_tab = self._build_sectors_tab()
        self._convergence_tab = self._build_convergence_tab()
        self._estimation_tab = EstimationTab(document, self._plot_view(
            lambda: estimation_plots(estimation_report(self._study_summary)), curve_options=estimation_curve_options,
            note=lambda name, xy: self._run_note(), export_stem=lambda name: file_stem(name, 'estimation'),
            empty_text='run a study with parameter estimation first'))
        self._estimation_tab.message.connect(self._show_message)
        for widget, title in ((self._build_field_tab(), 'Field'), (self._probes_tab, 'Probes'),
                              (self._spectra_tab, 'Spectra'), (self._far_field_tab, 'Far field'),
                              (self._dft_tab, 'DFT'), (self._xy_table_tab, 'Curves & tables'),
                              (self._derived_tab, 'Derived values'), (self._derived_curves_tab, 'Derived curves'),
                              (self._sweep_tab, 'Sweep'), (self._sectors_tab, 'Parity sectors'),
                              (self._convergence_tab, 'Convergence'), (self._estimation_tab, 'Estimation'),
                              (self._build_profile_tab(), 'Line profile')):
            self._tabs.addTab(widget, title)
        self._update_tab_visibility()

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self._stale_label)
        layout.addWidget(self._sweep_label)
        layout.addWidget(self._level_label)
        layout.addWidget(self._tabs, 1)
        layout.addWidget(self._message_label)

        for signal, handler in ((bridge.built, self._on_built), (bridge.build_failed, self._on_build_failed),
                                (bridge.live_frame, self._on_live_frame),
                                (bridge.live_results, self._on_live_results),
                                (bridge.study_started, self._on_study_started),
                                (bridge.study_finished, self._on_study_finished),
                                (bridge.study_failed, self._on_study_failed),
                                (bridge.sweep_step, self._on_sweep_step),
                                (bridge.sweep_value_done, self._on_sweep_value_done)):
            signal.connect(self._current_only(handler))   # a job of a replaced model keeps running unseen
        document.replaced.connect(self._on_document_replaced)
        document.changed.connect(self._on_document_changed)
        canvas.profile_changed.connect(self._on_profile_changed)
        canvas.field_cut_requested.connect(self._on_canvas_cut_requested)
        self._schedule_derived_table()
        self._update_profile_choices()

    # ---- public API ----
    @property
    def has_results(self) -> bool:
        """True while a build or study of the current model left something to show."""
        return self._summary is not None or self._study_summary is not None

    def refresh(self):
        """Fetch every feature result of the current session (dft_fields: metadata only) via bridge.call; mode_shapes
        results are left to View in browser (no panel shows them; their surface stress costs a pass per resonance)."""
        if self._summary is None:
            return
        keys = tuple((physics, feature) for physics, feature, kind in self._summary.feature_results
                     if kind != 'mode_shapes')
        if keys:
            self._call(lambda session, keys=keys: _fetch_feature_results(session, keys), self._on_feature_results)

    def show_selected_field(self):
        """Fetch the selected field of the current session and show it on the canvas."""
        self._stop_replay()
        selection = self._selected_field()
        if selection is None:
            self._show_message('No fields yet: build the model first.')
            return
        physics, component = selection
        plane = self._selected_plane()
        self._call(lambda session, physics=physics, component=component, plane=plane:
                   session.canvas_field(component, physics, plane=plane), self._show_session_field)

    def fetch_cut_planes(self, on_result, on_error, max_pixels) -> str:
        """3D preview: fetch the selected field of the current session on the x, y and z cuts (the chosen cut on its
        axis, the middle window cell on the others) -> on_result([FieldData]); '' when sent, else why not."""
        selection, chosen = self._selected_field(), self._selected_plane()
        if self._summary is None or self._bridge.results_spec is None or selection is None or chosen is None:
            return 'Field cut planes: build (and run) the 3D model, then choose the field in Results.'
        if self._bridge.busy:
            return 'Field cut planes: drawn again when the running job has finished.'
        physics, component = selection
        planes = [chosen if axis == chosen[0] else (axis, centres[len(centres) // 2])
                  for axis in 'xyz' for centres in (self._plane_centres.get(axis) or [],)
                  if centres or axis == chosen[0]]
        self._call(lambda session, physics=physics, component=component, planes=planes:
                   [session.display_field(component, physics, max_pixels=max_pixels, plane=plane) for plane in planes],
                   on_result, on_error=on_error)
        return ''

    def cut_plane_colors(self) -> tuple:
        """(colormap name, symmetric about 0) chosen in the Field tab; None = the field's own."""
        return self._colormap_combo.currentData(), self._symmetric_override

    def export_field_data(self):
        """Ask for a .npz / .csv path and write the field shown on the canvas (io.model_io.export_field); a resampled
        view of the unchanged session state is refetched on the native cells (session.field, native: the (r, angle)
        cells of a polar / spherical domain)."""
        field_data = self._canvas.current_field
        if field_data is None:
            self._show_message('No field shown: show a field first.')
            return
        path = ask_save_path(self, self._document, 'Export field data',
                             f'{file_stem(f"{field_data.physics}.{field_data.component}")}.npz', TABLE_FILE_TYPES)
        if not path:
            return
        if (field_data.native_shape is not None and field_data is self._session_state_field
                and not self._bridge.busy):
            physics, component, plane = field_data.physics, field_data.component, getattr(field_data, 'plane', None)
            self._call(lambda session, physics=physics, component=component, plane=plane:
                       session.field(component, physics, plane=plane, native=True),
                       lambda native_field, path=path: self._write_field_export(native_field, path),
                       on_error=lambda error: self._show_message(f'Export failed: {_error_text(error)}'))
            return
        self._write_field_export(field_data, path)

    def export_volume_data(self):
        """3D models: ask for a .npz path and write the selected field of the current session state on every window
        cell (Session.volume, io.model_io.export_volume)."""
        selection = self._selected_field()
        if selection is None or not self._plane_centres.get('z'):
            self._show_message('Volume export needs a built 3D model: build it and select a field first.')
            return
        if self._bridge.busy:
            self._show_message('Volume export reads the current state: wait until the running job has finished.')
            return
        physics, component = selection
        path = ask_save_path(self, self._document, 'Export volume data',
                             f'{file_stem(f"{physics}.{component}")}_volume.npz', TABLE_FILE_TYPES[:1])
        if not path:
            return
        self._call(lambda session, physics=physics, component=component: session.volume(component, physics),
                   lambda volume, path=path: self._write_volume_export(volume, path),
                   on_error=lambda error: self._show_message(f'Export failed: {_error_text(error)}'))

    def _report(self, text, error):
        """write_export's report: the panel message line."""
        self._show_message(text, error=error)

    def export_image(self):
        """Write the canvas figure as shown (canvas.plot_panel.export, matplotlib) to the Figure box's export file, or,
        without one, to a .pdf / .svg / .eps / .png path asked for."""
        panel = self._canvas.plot_panel
        path = panel.export_path()
        if path:
            suffixes = [suffix for _label, suffix in PLOT_FILE_TYPES]
            if os.path.splitext(path)[1].lower() not in suffixes:
                self._show_message(f"Export file {path}: the name must end in {', '.join(suffixes)}.")
                return
        else:
            path = self._ask_figure_path()
            if not path:
                return
        write_export(panel.export, path, self._report, 'Figure')

    # ---- tab construction ----
    def _plot_view(self, plots, **options):
        """ResultPlotView of this panel: exports stamped with _export_metadata, messages to the message line."""
        view = ResultPlotView(self._document, plots, metadata=self._export_metadata, **options)
        view.message.connect(self._show_message)
        self._plot_views.append(view)
        return view

    def _build_xy_table_tab(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        self._xy_table_combo = QtWidgets.QComboBox()
        self._xy_table_combo.currentIndexChanged.connect(lambda index: self._update_xy_table_controls())
        self._table_x_combo = QtWidgets.QComboBox()   # tables: abscissa column of the plot ('' = row index)
        self._table_x_combo.setToolTip(rich_tooltip(TABLE_X_TIP))
        self._table_x_combo.currentIndexChanged.connect(lambda index: self._update_xy_plot())
        self._table_x_columns = []   # parallel to _table_x_combo
        self._xy_view = self._plot_view(
            self._xy_plots, overlays=self._xy_overlays,
            context=lambda name: self._current_key(self._xy_table_combo, self._xy_table_keys),
            curve_options=lambda name, xy, series: POINT_OPTIONS if self._xy_is_table() else {},
            note=lambda name, xy: self._run_note(), export_stem=lambda name: name or 'curves',
            extra_export_actions=lambda menu: self._add_raw_export_actions(
                menu, [key for key in (self._current_key(self._xy_table_combo, self._xy_table_keys),)
                       if key is not None]),
            leading_widgets=(self._xy_table_combo, self._table_x_combo))
        self._xy_view.series_combo.setToolTip(rich_tooltip(XY_SERIES_TIP))
        self._result_table = QtWidgets.QTableWidget(0, 0)
        self._result_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self._result_table_source = None   # the table result _result_table shows (refilled only when it changes)
        layout.addWidget(self._splitter(self._xy_view, self._result_table), 1)   # plot over the table (tables)
        return tab

    def _build_derived_tab(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        self._derived_table = QtWidgets.QTableWidget(0, 7)
        self._derived_table.setHorizontalHeaderLabels(list(DERIVED_HEADERS))
        self._derived_table.horizontalHeader().setStretchLastSection(True)
        self._derived_table.verticalHeader().hide()
        evaluate_button = QtWidgets.QPushButton('Evaluate')
        evaluate_button.clicked.connect(lambda checked=False: self._evaluate_derived())
        export_button = QtWidgets.QPushButton('Export table…')
        export_button.setToolTip(rich_tooltip(EXPORT_TABLE_TIP))
        export_button.clicked.connect(lambda checked=False: self._export_derived_table())
        layout.addWidget(self._derived_table, 1)
        layout.addWidget(self._row(None, evaluate_button, export_button, None))
        self._derived_series_view = self._plot_view(
            lambda: self._derived_series_plots, curve_options=lambda name, xy, series: POINT_OPTIONS,
            note=lambda name, xy: self._run_note('Derived values of the fields at every stored time or '
                                                 'wavelength of the last run'),
            export_stem=lambda name: 'derived_series', empty_text='run a time-dependent or frequency-domain study')
        self._derived_series_view.hide()
        layout.addWidget(self._derived_series_view, 1)
        return tab

    def _build_derived_curves_tab(self):
        self._derived_view = self._plot_view(
            lambda: [(plot, xy) for plot, xy, _errors in self._derived_curve_plots],
            curve_options=self._derived_curve_options, note=self._derived_curve_note,
            export_stem=lambda name: name or 'derived_curves', empty_text='run the study first')
        self._derived_view.plot_combo.setToolTip('Plot shown: derived curves naming the same plot are drawn together')
        return self._derived_view

    def _build_sectors_tab(self):
        """Parity sectors of the last study (summary parity_sectors): one row per sector run (status, its snapshots,
        its derived values) and the combined row."""
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        self._sectors_info = wrapped_label(sectors_table(None)[0])
        self._sectors_table = read_only_table((), SECTORS_TIP)
        layout.addWidget(self._sectors_info)
        layout.addWidget(self._sectors_table, 1)
        return tab

    def _update_sectors_tab(self):
        """Fill the Parity sectors table from the study summary (empty without parity sectors)."""
        info, headers, rows = sectors_table(self._study_summary)
        table = self._sectors_table
        table.setRowCount(0)
        self._sectors_info.setText(info)
        if not headers:
            return
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        fill_table(table, rows)

    @staticmethod
    def _row(*widgets):
        """Horizontal row of widgets; None inserts a stretch."""
        row = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        for widget in widgets:
            if widget is None:
                layout.addStretch(1)
            else:
                layout.addWidget(widget)
        return row

    @staticmethod
    def _splitter(*widgets):
        """Vertical splitter of widgets, equal stretch."""
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        for widget in widgets:
            splitter.addWidget(widget)
        return splitter

    @staticmethod
    def _feature_list():
        widget = QtWidgets.QListWidget()
        widget.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        widget.setMaximumHeight(90)
        widget.setToolTip('Select the results to plot. With none selected, all are plotted.')
        return widget

    # ---- list / combo helpers ----
    @staticmethod
    def _fill_list(widget, keys):
        widget.blockSignals(True)
        widget.clear()
        for key in keys:
            widget.addItem(_key_text(key))
        widget.blockSignals(False)

    @staticmethod
    def _fill_combo(combo, labels, select=None):
        """Refill a combo without firing signals; select = index to show (None: the previous one), the first item
        when out of range."""
        fill_combo(combo, labels, combo.currentIndex() if select is None else select)

    @classmethod
    def _fill_key_combo(cls, combo, keys, current_key, leading_labels=()):
        """Refill a combo with leading_labels + 'physics.feature' of keys; current_key stays selected when listed."""
        cls._fill_combo(combo, list(leading_labels) + [_key_text(key) for key in keys],
                        select=len(leading_labels) + keys.index(current_key) if current_key in keys else 0)

    @staticmethod
    def _selected_keys(widget, keys):
        rows = sorted(widget.row(item) for item in widget.selectedItems())
        return [keys[row] for row in rows if row < len(keys)] or list(keys)

    @staticmethod
    def _current_key(combo, keys, offset=0):
        index = combo.currentIndex() - offset
        return keys[index] if 0 <= index < len(keys) else None

    def _current_result(self, combo, keys):
        """Fetched result (dict or error text) of the combo's current key; None before a fetch or with no key."""
        return self._results.get(self._current_key(combo, keys))

    def _selected_field(self):
        index = self._field_combo.currentIndex()
        return self._field_choices[index] if 0 <= index < len(self._field_choices) else None

    def _show_message(self, text, error=True):
        self._message_label.setStyleSheet(f"color:{'#a01010' if error else '#205020'};")
        self._message_label.setText(text)

    def _on_call_error(self, error):
        self._show_message(_error_text(error))

    def _current_only(self, handler):
        """Bridge-signal slot calling handler only for events of jobs submitted since the last document replacement."""
        return lambda *args: handler(*args) if self._bridge.event_is_current else None

    def _call(self, fn, on_result, on_error=None):
        """bridge.call (dropped when the document was replaced meanwhile), errors by default to _on_call_error."""
        self._bridge.call(fn, on_result=on_result, on_error=on_error or self._on_call_error)

    # ---- curve views: shared ----
    def _redraw_views(self):
        for view in self._plot_views:
            view.request_redraw()

    def _run_note(self, text=''):
        """text, after _RUN_NOTE while a study runs (the plot then shows earlier results)."""
        return ' '.join(part for part in ((_RUN_NOTE if self._run_active else ''), text) if part)

    def _export_metadata(self):
        """(model title, parameters) of the session the results come from; None once the worker holds none (an
        export must not be stamped with the document's values)."""
        spec = self._bridge.results_spec
        if spec is None:
            return None
        return spec.title, dict(self._curve_parameters())

    def _add_raw_export_actions(self, menu, keys):
        """'Raw result: physics.feature…' actions writing the fetched result dict of each key (export_result)."""
        for key in keys:
            menu.addAction(f'Raw result: {_key_text(key)}…').triggered.connect(
                lambda checked=False, key=key: self._export_key(key))

    # ---- bridge signals ----
    def _on_built(self, summary):
        self._summary = summary
        built_spec = self._bridge.results_spec   # set by the bridge before it emits built
        self._built_derived = ({derived.name: _derived_definition(derived, _curves_by_name(built_spec))
                                for derived in built_spec.derived_values} if built_spec is not None else {})
        self._session_state_field = None
        self._fetch_session_parameters()
        self._populate_plane_combo(summary)
        self._populate_field_combo()
        self._fetch_mesh_cut_centres(show=False)   # 3D, several meshes: the shown physics' own cut positions
        self._reset_result_views(summary.feature_results)
        self._show_message(built_text(summary), error=False)
        self._update_availability()
        if self._run_active and self._refinement_level is not None:   # the next mesh refinement level was built
            self._refinement_level += 1
            self._show_refinement_progress()

    def _show_refinement_progress(self):
        """'Mesh refinement level k of at most n: <cells>' while a mesh refinement run builds / runs level k (levels
        counted by Built: one build per level)."""
        spec = self._bridge.results_spec
        adaptation = spec.study.adaptation if spec is not None else None
        if self._refinement_level is None or adaptation is None or self._summary is None:
            return
        self._sweep_label.setText(refinement_text(self._refinement_level, adaptation.max_levels, self._summary))
        self._sweep_label.show()

    def _fetch_session_parameters(self):
        """Parameters of the worker session (a swept model's Build uses the base value, not the last sweep value);
        a call refused because a sweep rebuilt meanwhile is ignored (StudyFinished fetches again)."""
        self._session_parameters = None

        def failed(error):   # other failures are shown: curves then use the built spec's parameters
            if 'session changed' not in str(error):
                self._show_message(f"Session parameters not fetched (curves use the built model's): "
                                   f'{_error_text(error)}')
        self._call(lambda session: {name: float(value) for name, value in session.parameters.items()},
                   self._on_session_parameters, on_error=failed)

    def _on_session_parameters(self, parameters):
        self._session_parameters = parameters
        self._show_results_sweep_value()   # a finished sweep's session: its last value's geometry
        self._schedule_derived_table()   # references, analytic curves and profiles follow the parameters
        self._update_all_result_views()
        if self._current_profile_curve() is not None:
            self._on_profile_choice()

    def _update_availability(self):
        if self.has_results != self._had_results:
            self._had_results = self.has_results
            self.availability_changed.emit(self._had_results)

    def _reset_result_views(self, feature_results):
        """Forget fetched / study results and refill the result lists for feature_results [(physics, feature, kind)]."""
        self._study_summary = None
        self._session_lost_reason = None
        self._results.clear()
        self._live_series.clear()
        self._fft_cache.clear()
        self._derived_values = {}
        self._feature_kinds = list(feature_results)
        by_kind = keys_by_kind(feature_results)
        self._probe_keys = by_kind.get('timeseries', [])
        self._far_field_keys = by_kind.get('far_field', [])
        self._dft_keys = by_kind.get('dft_fields', [])
        self._fill_list(self._probe_list, self._probe_keys)
        self._fill_combo(self._far_field_combo, [_key_text(key) for key in self._far_field_keys])
        self._fill_combo(self._dft_combo, [_key_text(key) for key in self._dft_keys])
        self._sort_curve_results()
        self._update_sweep_value_choices()
        self._setup_snapshot_slider([])
        self._update_all_result_views()
        self._update_sweep_tab()
        self._update_derived_series()
        self._update_sectors_tab()
        self._update_convergence_tab()
        self._estimation_tab.show_report(estimation_report(self._study_summary))
        self._schedule_derived_table()
        self._schedule_derived_curves()
        self._update_out_of_date()
        self._update_tab_visibility()

    def _sort_curve_results(self):
        """Spectra = flux spectra + xy results known to be versus wavelength; Curves & tables = tables + the other xy
        results. Refills only a list whose keys changed (selection / reference kept otherwise)."""
        spectrum_keys, xy_table_keys = curve_result_keys(self._feature_kinds, self._wavelength_xy_keys)
        if spectrum_keys != self._spectrum_keys:
            reference_key = self._current_key(self._reference_combo, self._spectrum_keys, offset=1)
            self._spectrum_keys = spectrum_keys
            self._fill_list(self._spectrum_list, spectrum_keys)
            self._fill_key_combo(self._reference_combo, spectrum_keys, reference_key, ('(none)',))
        if xy_table_keys != self._xy_table_keys:
            current_key = self._current_key(self._xy_table_combo, self._xy_table_keys)
            self._xy_table_keys = xy_table_keys
            self._fill_key_combo(self._xy_table_combo, xy_table_keys, current_key)

    def _update_tab_visibility(self):
        """Show a result tab only when the build / study / model can fill it (Field and Line profile always)."""
        sweep = self._current_sweep()
        sectors = (self._study_summary or {}).get('parity_sectors')
        for tab, content in ((self._probes_tab, self._probe_keys), (self._spectra_tab, self._spectrum_keys),
                             (self._far_field_tab, self._far_field_keys), (self._dft_tab, self._dft_keys),
                             (self._xy_table_tab, self._xy_table_keys),
                             (self._derived_tab, self._document.spec.derived_values),
                             (self._derived_curves_tab, self._document.spec.derived_curves), (self._sweep_tab, sweep),
                             (self._sectors_tab, sectors), (self._convergence_tab, self._convergence_report()),
                             (self._estimation_tab, estimation_report(self._study_summary))):
            self._tabs.setTabVisible(self._tabs.indexOf(tab), bool(content))

    def _on_build_failed(self, failed):
        self._summary = None
        self._session_parameters = None
        self._field_choices, self._field_physics = [], []
        self._fill_combo(self._field_physics_combo, [])
        self._fill_combo(self._field_combo, [])
        self._session_lost_reason = _BUILD_FAILED_REASON
        self._set_run_active(False)
        self._schedule_derived_curves()
        self._update_out_of_date()
        self._show_message(f'Build failed: {_error_text(failed)}')
        self._update_availability()
        self.field_view_changed.emit(True)

    def _set_run_active(self, active):
        """Running state of the curve views' notes; they redraw when it changes."""
        if active != self._run_active:
            self._run_active = active
            self._redraw_views()

    def _on_study_started(self):
        self._stop_replay()
        self._session_state_field = None
        if self._follow_paused_by_view:   # else the canvas would keep the previous run's field
            self._follow_live.setChecked(True)
            self._follow_paused_by_view = False
        self._show_next_live_frame = self._follow_live.isChecked()
        self._set_run_active(True)
        self._show_message('Study running…', error=False)
        spec = self._bridge.results_spec   # mesh refinement: StudyStarted follows the Built of level 0
        self._refinement_level = 0 if spec is not None and spec.study.adaptation is not None else None
        self._show_refinement_progress()

    def _on_live_frame(self, field_data):
        if not self._follow_live.isChecked():
            return
        if (field_data.physics, field_data.component) != self._selected_field():
            return                     # frame of the previous live-field choice
        if self._canvas.mode == 'field' or self._show_next_live_frame:
            self._show_next_live_frame = False
            self._show_field(field_data)

    def _on_live_results(self, results):
        self._live_series.update(results)
        self._probe_view.request_redraw(live=True)   # throttled; only while the Probes tab is shown
        self._fft_view.request_redraw(live=True)

    def _on_study_finished(self, finished):
        summary = finished.summary
        self._study_summary = summary
        self._session_state_field = None   # a field shown mid-run is not the final state
        self._sweep_label.hide()       # shown per sweep value / refinement level (each rebuilds: not hidden on built)
        self._canvas.set_sweep_value()
        self._refinement_level = None
        self._derived_values = {name: (self._built_derived.get(name), value, None)   # the run spec's definitions
                                for name, value in (summary.get('derived') or {}).items()}
        self._live_sweep = None        # the finished table replaces the live one
        self._update_sweep_value_choices()
        self._setup_snapshot_slider(summary.get('snapshot_times') or [], summary.get('snapshot_labels') or [],
                                    summary.get('live_snapshot'))
        self._schedule_derived_table()
        self._update_sweep_tab()
        self._update_derived_series()
        self._update_sectors_tab()
        self._update_convergence_tab()
        self._estimation_tab.show_report(estimation_report(summary))
        self._update_tab_visibility()
        self._update_availability()
        session_live = summary.get('session_live', True)
        if not session_live:
            self._session_lost_reason = study_lost_reason(summary)
        self._set_run_active(False)
        self._schedule_derived_curves()
        self._update_out_of_date()
        self._show_message(study_finished_text(summary), error=not session_live)
        if not session_live:
            self._session_parameters = None
            return                     # no session to fetch from: refresh / show_selected_field would only fail
        self._fetch_session_parameters()   # a sweep's session is its last value's
        self.refresh()
        if self._follow_live.isChecked():
            self.show_selected_field()
        else:   # the 3D preview's cut planes show the final state either way
            self.field_view_changed.emit(True)
        if self._current_profile_curve() is not None:   # the final state of the new run
            self._on_profile_choice()

    def _on_study_failed(self, message, traceback_text):
        self._session_state_field = None
        self._sweep_label.hide()
        self._canvas.set_sweep_value()
        self._refinement_level = None
        if self._live_sweep is not None:   # a failed sweep leaves no table to show
            self._live_sweep = None
            self._update_sweep_tab()
            self._update_tab_visibility()
        # a Compute whose build failed (BuildFailed came first): keep that banner and message
        build_failure = self._bridge.results_spec is None and self._session_lost_reason == _BUILD_FAILED_REASON
        if self._bridge.results_spec is None:   # cleared by the bridge before it emits: e.g. a GPU OOM closed it
            if not build_failure:
                self._session_lost_reason = RUN_DROPPED_REASON
            self._session_parameters = None
        self._set_run_active(False)
        self._schedule_derived_curves()
        self._update_out_of_date()
        if not build_failure:
            self._show_message(f'Study failed: {message}')

    def _on_sweep_step(self, step):
        self._sweep_label.setText(sweep_step_text(step.index, step.count, step.parameter, step.value))
        self._sweep_label.show()
        self._canvas.set_sweep_value(step.parameter, step.value)   # the geometry of this value until the study ends
        if step.index == 0 and self._live_sweep is not None:   # a new sweep: drop the previous run's partial table
            self._live_sweep = None
            self._update_sweep_tab()

    def _on_sweep_value_done(self, done):
        """Fill the Sweep tab with the values computed so far while the sweep runs."""
        self._live_sweep = done.sweep
        self._update_sweep_tab()
        self._update_tab_visibility()

    def _current_sweep(self):
        """Sweep table of the last study, else the one of the sweep still running, else None."""
        return (self._study_summary or {}).get('sweep') or self._live_sweep

    def _on_feature_results(self, results):
        errors = []
        for key, value in results.items():
            if isinstance(value, dict):
                self._results[key] = value
                if is_wavelength_xy(value):
                    self._wavelength_xy_keys.add(key)
                else:
                    self._wavelength_xy_keys.discard(key)
            else:
                errors.append(f'{_key_text(key)}: {value}')
        if errors:
            self._show_message('Some results failed: ' + '; '.join(errors))
        self._sort_curve_results()
        self._update_tab_visibility()
        self._update_all_result_views()

    def _update_all_result_views(self):
        """Refill the result-dependent controls, then redraw every curve view (coalesced; hidden views when shown)."""
        self._update_far_field_controls()
        self._update_dft_controls()
        self._update_xy_table_controls()
        self._redraw_views()

    # ---- document ----
    def _on_document_replaced(self):
        """New / opened model: forget every result of the old one (its worker session lives until the next build) and
        ignore its still running job and pending calls."""
        self._bridge.advance_generation()
        self._summary = None
        self._session_parameters = None
        self._field_choices, self._field_physics = [], []
        self._field_infos = {}
        self._fill_combo(self._field_physics_combo, [])
        self._fill_combo(self._field_combo, [])
        self._wavelength_xy_keys.clear()
        self._reset_result_views(())
        self._profile = None
        self._profile_info.setText(_PROFILE_HINT)
        self._profile_view.set_error('')
        self._profile_combo.blockSignals(True)
        self._profile_combo.setCurrentIndex(0)   # changed('all') follows and refills it
        self._profile_combo.blockSignals(False)
        self._sweep_label.hide()
        self._refinement_level = None
        self._live_sweep = None
        self._update_sweep_tab()
        self._set_run_active(False)
        self._show_message('', error=False)
        self._update_availability()
        self.field_view_changed.emit(True)

    def _on_document_changed(self, section, origin):
        self._update_out_of_date()
        if section in _DERIVED_TABLE_SECTIONS:   # rows: definitions, evaluation meshes, parameters (references)
            self._schedule_derived_table()
        if section in ('all', 'results'):   # analytic / derived curve definitions: redraw the views showing them
            self._update_profile_choices()
            self._update_all_result_views()
            self._schedule_derived_curves()

    def _update_out_of_date(self):
        # old plots / field stay visible after a failed build (results_spec None), so they count as results;
        # compared by content: a derived-value edit or an undo back to the built model is not stale
        shows_results = (self._summary is not None or bool(self._results) or bool(self._live_series)
                         or self._canvas.current_field is not None)
        built_spec = self._bridge.results_spec
        stale = not self._document.results_current(built_spec)
        self._stale_label.setText(out_of_date_text(built_spec, self._session_lost_reason))
        self._stale_label.setVisible(shows_results and stale)

    # ---- raw result export ----
    def _export_key(self, key):
        """export_result of one fetched result dict with the session's model title / parameters; a table defaults to
        .csv; a decimated live preview is refused."""
        result = self._results.get(key)
        if result is None:
            result = self._live_series.get(key)
        problem = raw_result_problem(_key_text(key), result)
        if problem:
            self._show_message(problem)
            return
        stem = file_stem(_key_text(key))
        if result.get('kind') == 'table':
            self._write_result(result, f'{stem}.csv', _CSV_FIRST_FILE_TYPES)
        else:
            self._write_result(result, f'{stem}.npz')

    def _write_result(self, result, default_name, file_types=TABLE_FILE_TYPES):
        path = ask_save_path(self, self._document, 'Export result', default_name, file_types)
        if not path:
            return
        metadata = self._export_metadata()
        if metadata is not None:   # Compare data and readers tell runs apart by these
            result = dict(result, model=metadata[0], parameters=metadata[1])
        write_export(lambda target: export_result(result, target), path, self._report, 'Result')

    # ---- curves & tables tab ----
    def _xy_table_result(self):
        """Fetched result dict of the chosen 'xy' / 'table' feature, None before it is fetched."""
        result = self._current_result(self._xy_table_combo, self._xy_table_keys)
        return result if isinstance(result, dict) else None

    def _xy_is_table(self):
        result = self._xy_table_result()
        return result is not None and result.get('kind') == 'table'

    def _current_table_x_column(self):
        """Chosen abscissa column of a table result ('' = row index)."""
        index = self._table_x_combo.currentIndex()
        return self._table_x_columns[index] if 0 <= index < len(self._table_x_columns) else ''

    def _xy_view_data(self):
        """(key, fetched result, plotted xy dict): the chosen xy result, or table_xy of the chosen table over the
        chosen column; result / xy None before a fetch."""
        key = self._current_key(self._xy_table_combo, self._xy_table_keys)
        result = self._xy_table_result()
        return key, result, xy_table_view_xy(result, self._current_table_x_column())

    def _xy_plots(self):
        key, _result, xy = self._xy_view_data()
        return [] if key is None else [(_key_text(key), xy)]

    def _update_xy_table_controls(self):
        """Column choices of a chosen table (kept, else the x_column of its first curve, else the first number
        column), its rows in the table view, then the plot."""
        result = self._xy_table_result()
        is_table = result is not None and result.get('kind') == 'table'
        key = self._current_key(self._xy_table_combo, self._xy_table_keys)
        curve_columns = [] if key is None else [curve.x_column for curve in self._analytic_curves(_key_text(key))]
        choices, preferred = (table_x_columns(result, curve_columns, self._table_x_columns,
                                              self._current_table_x_column()) if is_table else ([''], ''))
        self._table_x_columns = choices
        self._fill_combo(self._table_x_combo, ['(row)'] + choices[1:], select=choices.index(preferred))
        self._table_x_combo.setVisible(is_table)
        self._result_table.setVisible(is_table)
        self._fill_result_table(result if is_table else None)
        self._update_xy_plot()

    def _update_xy_plot(self):
        """Plot box hidden for a table without number columns, then redraw."""
        _key, result, xy = self._xy_view_data()
        plot_visible = (xy is not None and bool(xy['series'])) or result is None or result.get('kind') != 'table'
        self._xy_view.panel.setVisible(plot_visible)
        self._xy_view.request_redraw()

    def _xy_overlays(self, plot, drawn):
        """Dashed analytic curves of each drawn series (a table's: of the chosen x_column) and, with the first unit
        group, the curves of no particular series in the first series colour."""
        key, result, _xy = self._xy_view_data()
        x_column = table_overlay_column(result, self._current_table_x_column())
        report = self._xy_view.add_error
        for series, color in drawn.drawn:
            self._draw_feature_curves(plot, key, result, color, series, drawn.x_scale, any_series=False,
                                      x_column=x_column, report=report)
        if drawn.first_group:
            self._draw_feature_curves(plot, key, result, SERIES_COLORS[0], '', drawn.x_scale, x_column=x_column,
                                      report=report)

    def _fill_result_table(self, result):
        """Show a table result read-only under 'column [unit]' headers; None empties the view. Skipped while the
        view already shows this result (document edits refresh the controls, not the fetched rows)."""
        if result is self._result_table_source:
            return
        self._result_table_source = result
        headers = [] if result is None else table_headers(result)
        rows = [] if result is None else result['rows']
        table = self._result_table
        table.clear()
        table.setColumnCount(len(headers))
        table.setRowCount(len(rows))
        table.setHorizontalHeaderLabels(headers)
        for row_index, row in enumerate(rows):
            for column_index, value in enumerate(row):
                table.setItem(row_index, column_index, QtWidgets.QTableWidgetItem(table_cell_text(value)))
        table.resizeColumnsToContents()

    # ---- derived values tab ----
    def _schedule_derived_table(self):
        if not self._derived_pending:
            self._derived_pending = True
            QtCore.QTimer.singleShot(0, self._rebuild_derived_table)

    def _derived_rows(self):
        """app_state.results_field.derived_rows of the document's derived values (labelled operations)."""
        return derived_rows(self._document.spec, self._document.registry, self._derived_values,
                            self._curve_parameters(), derived_operation_text)

    def _export_derived_table(self):
        """The Derived values table as a 'table' result (.csv by default): the values of the last Evaluate."""
        try:
            table = derived_export_table(self._derived_rows())
        except ValueError as exc:
            self._show_message(str(exc))
            return
        self._write_result(table, 'derived_values.csv', _CSV_FIRST_FILE_TYPES)

    def _rebuild_derived_table(self):
        self._derived_pending = False
        rows = self._derived_rows()
        table = self._derived_table
        table.setRowCount(len(rows))
        for row, (texts, tips, _numbers) in enumerate(rows):
            for column, text in enumerate(texts):
                item = QtWidgets.QTableWidgetItem(text)
                item.setFlags(QtCore.Qt.ItemFlag.ItemIsSelectable | QtCore.Qt.ItemFlag.ItemIsEnabled)
                if tips.get(column):
                    item.setToolTip(tips[column])
                table.setItem(row, column, item)
        self._update_tab_visibility()   # Derived values follows the model's derived_values

    def _evaluate_derived(self):
        if self._summary is None:             # no session, or one built from a replaced model
            self._show_message('No results yet: build or compute first.')
            return
        derived_specs = copy.deepcopy(self._document.spec.derived_values)   # the document's current definitions
        curves = copy.deepcopy(self._document.spec.derived_curves)          # (curve sources)
        self._call(lambda session: _evaluate_derived_values(session, derived_specs, curves), self._on_derived_values)

    def _on_derived_values(self, values):
        self._derived_values = dict(values)
        self._rebuild_derived_table()

    # ---- derived curves tab ----
    def _schedule_derived_curves(self):
        if not self._derived_curves_pending:
            self._derived_curves_pending = True
            QtCore.QTimer.singleShot(0, self._evaluate_derived_curves)

    def _evaluate_derived_curves(self):
        """derived_curve_plots of the document's current derived curves on the worker; cleared without a session,
        skipped while a job runs (its Built / StudyFinished re-evaluates)."""
        self._derived_curves_pending = False
        curves = copy.deepcopy(self._document.spec.derived_curves)
        if not curves or self._summary is None or self._session_lost_reason is not None:
            self._on_derived_curves([])
            return
        if self._bridge.busy:
            return
        self._call(lambda session: _evaluate_derived_curves(session, curves), self._on_derived_curves)

    def _on_derived_curves(self, plots):
        """Keep the evaluated plots, name failing curves in the view's error line and redraw."""
        self._derived_curve_plots = list(plots)
        failures = [f'{name}: {error}' for _plot, _xy, errors in self._derived_curve_plots
                    for name, error in errors.items()]
        self._derived_view.set_error('Derived curves not drawn: ' + '; '.join(failures) if failures else '')
        self._derived_view.request_redraw()

    @staticmethod
    def _derived_curve_options(name, xy, series):
        """A derived curve's reference series grey dotted (off the series palette)."""
        return {'pen': _REFERENCE_PEN} if series in (xy.get('reference_series') or {}).values() else {}

    def _derived_curve_note(self, name, xy):
        """Run note, then the error (max / rms of curve_error) of each curve of the plot with a reference, judged
        against its self-test tolerance from the document."""
        tolerances = {curve.name: curve.tolerance for curve in self._document.spec.derived_curves}
        return self._run_note('; '.join(curve_error_notes(xy, tolerances)))

    def _update_derived_series(self):
        """Derived values tab plot of the last run's derived_series (the source-free derived values along its time or
        wavelength axis); hidden without one."""
        xy = (self._study_summary or {}).get('derived_series')
        self._derived_series_plots = [] if not xy else [('Derived values along the study', {
            **xy, 'x': np.asarray(xy['x'], dtype=np.float64),
            'series': {name: np.asarray(values, dtype=np.float64) for name, values in xy['series'].items()}})]
        self._derived_series_view.setVisible(bool(self._derived_series_plots))
        self._derived_series_view.request_redraw()

    # ---- analytic curves (document definitions, parameters of the session) ----
    def _analytic_curves(self, target):
        """The document's analytic curves on target ('physics.feature', 'sweep' or 'line')."""
        return [curve for curve in self._document.spec.analytic_curves if curve.target == target]

    def _curve_spec(self):
        """Spec of the last build (its parameters and sweep), else the document's."""
        return self._bridge.results_spec or self._document.spec

    def _curve_parameters(self):
        """Parameters of the worker session when fetched, else those of the study summary / last build."""
        if self._session_parameters is not None:
            return self._session_parameters
        return built_parameters(self._curve_spec(), self._study_summary)

    def _draw_feature_curves(self, plot, key, result, color, series='', x_scale=1.0, wavelength=None,
                             transform=None, any_series=True, frequency=None, x_column=None, parameters=None,
                             legend=True, report=None):
        """Dashed analytic curves on result key whose series is `series` (any_series: also those with series '',
        except on the ratio / FFT plot) and, unless None, whose x_column is x_column; x divided by x_scale after
        transform(x, y); parameters None = the session's; failures go to report(text)."""
        if key is None:
            return
        lines, errors = feature_curve_lines(
            self._analytic_curves(_key_text(key)), result,
            self._curve_parameters() if parameters is None else parameters, series, x_scale, wavelength, transform,
            any_series, frequency, x_column, legend)
        for text in errors:
            report(text)
        for name, x, y in lines:
            plot.plot(x, y, pen=dashed_pen(color), name=name, connect='finite')
