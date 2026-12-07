"""Results panel Field tab (a ResultsPanel mixin): field and cut plane choice, session fields shown on the canvas,
snapshots, kept sweep values, snapshot replay and the field / volume export writers (GUI thread; session reads
through bridge.call). Its rules and texts are app_state.results_field (shared with the browser GUI)."""
from PySide6 import QtCore, QtWidgets

from ..app_state.results_field import (COLORMAPS as _COLORMAPS, EXPORT_VOLUME_TIP, FIXED_LIMITS_TIP,
                                       PLANE_AXIS_LABELS as _PLANE_AXIS_LABELS, PLANE_AXIS_TIP, PLANE_POSITION_TIP,
                                       PLAY_TIP, SHOW_MESH_TIP, SWEEP_VALUE_TIP, UNFOLD_TIP, field_export_text,
                                       kept_snapshot_list, kept_snapshots, kept_sweep_values, labelled_field,
                                       nearest_index,
                                       plane_choices, replay_frames_text, replay_rate_text, results_sweep_value,
                                       snapshot_label, snapshot_plane, snapshot_solution, snapshot_start,
                                       stored_snapshot_problem, unstored_cut_message, volume_export_text)
from ..app_state.results_field import frames_range as _frames_range  # noqa: F401 (re-exported)
from ..app_state.results_text import field_choice_text, field_list_tip, physics_text
from ..core.mirror import unfold_faces, unfold_field
from ..io.model_io import export_field, export_volume
from ..model.expressions import error_message
from .forms import rich_tooltip, selectable
from .helpers import ask_save_path, remember_directory, several_meshes
from .plot_view import PLOT_FILE_TYPES, write_export
from .results_common import _error_text, _session_snapshot_field, _snapshot_field


class FieldTabMixin:
    """ResultsPanel part of the Field tab (uses the panel's _bridge, _canvas, _document, _call, _show_message,
    _report, the combo helpers and the widgets _build_field_tab makes)."""

    def _selected_plane(self):
        """(axis, position [m]) of the cut-plane selectors for 3D models, None in 2D (Session.field plane)."""
        position = self._plane_combo.currentData() if self._plane_combo.count() else None
        return None if position is None else (self._plane_axis_combo.currentData(), float(position))

    def _line_curve_plane(self):
        """Default plane of a line curve without its own: the chosen z cut, None (mid-height z) for a side cut."""
        plane = self._selected_plane()
        return plane if plane is not None and plane[0] == 'z' else None

    def _populate_plane_combo(self, summary):
        """Cut-plane axes and positions of a 3D build (window cell centres; the previous axis kept, else z, at its
        middle cell); hidden in 2D."""
        previous_axis = self._plane_axis_combo.currentData() or 'z'
        self._plane_centres = {axis: list(getattr(summary, f'{axis}_centers', ()) or ()) for axis in 'xyz'}
        self._plane_axis_combo.blockSignals(True)
        try:
            self._plane_axis_combo.clear()
            if self._plane_centres['z']:
                for axis in 'xyz':
                    self._plane_axis_combo.addItem(_PLANE_AXIS_LABELS[axis], axis)
                self._plane_axis_combo.setCurrentIndex('xyz'.index(previous_axis))
        finally:
            self._plane_axis_combo.blockSignals(False)
        self._fill_plane_positions()
        visible = bool(self._plane_centres['z'])
        for widget in (self._plane_label, self._plane_row, self._export_volume_button):
            widget.setVisible(visible)

    def _fill_plane_positions(self):
        """Position combo of the chosen cut axis: its window cell centres, the middle one selected."""
        axis = self._plane_axis_combo.currentData()
        choices = plane_choices(self._plane_centres, axis) if axis is not None else []
        self._plane_combo.blockSignals(True)
        try:
            self._plane_combo.clear()
            for text, position in choices:
                self._plane_combo.addItem(text, position)
            if choices:
                self._plane_combo.setCurrentIndex(len(choices) // 2)
        finally:
            self._plane_combo.blockSignals(False)

    def _on_plane_axis_selected(self):
        self._fill_plane_positions()
        self._on_plane_selected()

    def _on_canvas_cut_requested(self, axis, position):
        """Canvas View / cut edited in the field view: choose that cut plane (the cell centre nearest position; None =
        the current one on that axis, else the middle) as if picked here."""
        current = self._selected_plane()
        if position is None and current is not None and current[0] == axis:
            return
        if self._set_plane_choice(axis, position) and self._selected_plane() != current:
            self._on_plane_selected()

    def _set_plane_choice(self, axis, position):
        """Set the cut-plane combos (signals blocked, nothing fetched) to axis at the cell centre nearest position
        (None = the middle); False when the build has no such axis."""
        centres = self._plane_centres.get(axis) or []
        axis_index = self._plane_axis_combo.findData(axis)
        if not centres or axis_index < 0:
            return False
        self._plane_axis_combo.blockSignals(True)
        try:
            self._plane_axis_combo.setCurrentIndex(axis_index)
        finally:
            self._plane_axis_combo.blockSignals(False)
        self._fill_plane_positions()
        if position is not None:
            self._plane_combo.blockSignals(True)
            try:
                self._plane_combo.setCurrentIndex(nearest_index(centres, position))
            finally:
                self._plane_combo.blockSignals(False)
        return True

    def _on_plane_selected(self):
        """Cut plane chosen: show it in the snapshot shown (when one is), else in the session state."""
        self._update_snapshot_label()
        if self._snapshot_shown and self._snapshot_times:
            self._stop_replay()
            self._fetch_snapshot()
        elif self._summary is not None and self._selected_field() is not None:
            self.show_selected_field()
        if self._current_profile_curve() is not None:   # a line curve without its own plane follows a z cut
            self._on_profile_choice()

    def _write_volume_export(self, volume, path):
        if not write_export(lambda target: export_volume(volume, target), path, self._report):
            return
        self._show_message(volume_export_text(volume, path), error=False)

    def _write_field_export(self, field_data, path):
        """export_field plus a status message; a display resampling (snapshot, live frame) is named in it."""
        if not write_export(lambda target: export_field(field_data, target), path, self._report):
            return
        self._show_message(field_export_text(field_data, path), error=False)

    def _ask_figure_path(self):
        """Save dialog of a canvas figure file ('' when cancelled)."""
        return ask_save_path(self, self._document, 'Export figure', f'{self._canvas.mode}.pdf', PLOT_FILE_TYPES)

    def _choose_figure_path(self):
        """The Figure box's Choose…: the picked file becomes its export file."""
        path = self._ask_figure_path()
        if path:
            remember_directory(path)
            self._canvas.plot_panel.set_export_path(path)

    def _build_field_tab(self):
        tab = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(tab)
        self._field_physics_combo = QtWidgets.QComboBox()
        self._field_physics_combo.setToolTip('Physics whose fields the Field list shows')
        self._field_physics_combo.currentIndexChanged.connect(lambda index: self._on_field_physics_selected())
        form.addRow('Physics', self._field_physics_combo)
        self._field_combo = QtWidgets.QComboBox()
        self._field_combo.currentIndexChanged.connect(self._on_field_selected)
        form.addRow('Field', self._field_combo)
        self._plane_centres = {}   # 3D models: cut axis -> window cell centres [m] (BuildSummary x / y / z_centers)
        self._plane_axis_combo = QtWidgets.QComboBox()   # 3D models: axis the cut plane is normal to
        self._plane_axis_combo.setToolTip(rich_tooltip(PLANE_AXIS_TIP))
        self._plane_axis_combo.currentIndexChanged.connect(lambda index: self._on_plane_axis_selected())
        self._plane_combo = QtWidgets.QComboBox()   # 3D models: cut position of the shown field (session.field plane)
        self._plane_combo.setToolTip(PLANE_POSITION_TIP)
        self._plane_combo.currentIndexChanged.connect(lambda index: self._on_plane_selected())
        self._plane_label = QtWidgets.QLabel('Cut plane')
        self._plane_row = self._row(self._plane_axis_combo, self._plane_combo, None)
        form.addRow(self._plane_label, self._plane_row)
        self._plane_label.hide()
        self._plane_row.hide()
        self._follow_live = QtWidgets.QCheckBox('Follow live updates')
        self._follow_live.setChecked(True)
        self._follow_live.clicked.connect(self._on_follow_live_clicked)   # user clicks only, not setChecked
        show_button = QtWidgets.QPushButton('Show')
        # the user's Show selects the tree's Results node: the canvas shows the field view (it follows the tree only)
        show_button.clicked.connect(lambda checked=False: (self._canvas.show_view('field'), self.show_selected_field()))
        form.addRow(self._row(self._follow_live, None, show_button))
        self._colormap_combo = QtWidgets.QComboBox()
        self._colormap_combo.addItem('Field default', None)
        for name in _COLORMAPS:
            self._colormap_combo.addItem(name, name)
        self._colormap_combo.currentIndexChanged.connect(self._on_colormap_selected)
        form.addRow('Colormap', self._colormap_combo)
        self._symmetric_check = QtWidgets.QCheckBox('Symmetric limits about 0')
        self._symmetric_check.toggled.connect(self._on_symmetric_toggled)
        form.addRow('', self._symmetric_check)
        self._shown_field = None
        self._snapshot_shown = False   # _shown_field is a snapshot's (a cut-plane change refetches the snapshot)
        self._unfold_check = QtWidgets.QCheckBox('Unfold mirror planes')
        self._unfold_check.setToolTip(rich_tooltip(UNFOLD_TIP))
        self._unfold_check.toggled.connect(self._on_unfold_toggled)
        form.addRow('', self._unfold_check)
        self._show_mesh_check = QtWidgets.QCheckBox('Show mesh')
        self._show_mesh_check.setToolTip(rich_tooltip(SHOW_MESH_TIP))
        self._show_mesh_check.toggled.connect(self._canvas.set_show_field_mesh)
        form.addRow('', self._show_mesh_check)
        self._sweep_value_indices = [None]   # sweep value index per Sweep value combo entry (None: the session)
        self._sweep_value_combo = QtWidgets.QComboBox()
        self._sweep_value_combo.setToolTip(rich_tooltip(SWEEP_VALUE_TIP))
        self._sweep_value_combo.currentIndexChanged.connect(lambda index: self._on_sweep_value_selected())
        self._sweep_value_label = QtWidgets.QLabel('Sweep value')
        form.addRow(self._sweep_value_label, self._sweep_value_combo)
        self._sweep_value_label.hide()
        self._sweep_value_combo.hide()
        self._snapshot_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._snapshot_slider.setEnabled(False)
        self._snapshot_slider.valueChanged.connect(self._on_snapshot_moved)
        self._snapshot_label = selectable(QtWidgets.QLabel('No snapshots'))
        form.addRow('Snapshot', self._snapshot_slider)
        form.addRow('', self._snapshot_label)
        self._play_button = QtWidgets.QPushButton('Play')
        self._play_button.setCheckable(True)
        self._play_button.setToolTip(rich_tooltip(PLAY_TIP))
        self._play_button.toggled.connect(self._on_play_toggled)
        self._fps_spin = QtWidgets.QSpinBox()
        self._fps_spin.setRange(1, 60)
        self._fps_spin.setValue(10)
        self._fps_spin.setSuffix(' fps')
        self._fps_spin.valueChanged.connect(self._on_fps_changed)
        self._loop_check = QtWidgets.QCheckBox('Loop')
        self._fixed_limits_check = QtWidgets.QCheckBox('Fixed colour limits')
        self._fixed_limits_check.setChecked(True)
        self._fixed_limits_check.setToolTip(rich_tooltip(FIXED_LIMITS_TIP))
        self._fixed_limits_check.toggled.connect(self._on_fixed_limits_toggled)
        self._replay_rate_label = QtWidgets.QLabel()
        form.addRow('Replay', self._row(self._play_button, self._fps_spin, self._loop_check, None))
        form.addRow('', self._row(self._fixed_limits_check, None, self._replay_rate_label))
        export_data = QtWidgets.QPushButton('Export data…')
        export_data.clicked.connect(lambda checked=False: self.export_field_data())
        self._export_volume_button = QtWidgets.QPushButton('Export volume…')   # 3D models only
        self._export_volume_button.setToolTip(rich_tooltip(EXPORT_VOLUME_TIP))
        self._export_volume_button.clicked.connect(lambda checked=False: self.export_volume_data())
        self._export_volume_button.hide()
        browser_button = QtWidgets.QPushButton('View in browser')   # as the canvas button (MainWindow._view_in_browser)
        browser_button.setToolTip(self._canvas.browser_button_tooltip)
        browser_button.clicked.connect(lambda checked=False: self._canvas.view_in_browser_requested.emit())
        form.addRow(self._row(export_data, self._export_volume_button, browser_button, None))
        # the canvas figure's Axes / Labels / Exports tabs (Export plot = the figure as shown, matplotlib)
        figure_panel = self._canvas.plot_panel
        figure_panel.export_requested.connect(self.export_image)
        figure_panel.export_path_requested.connect(self._choose_figure_path)
        form.addRow(figure_panel)
        return tab

    def _on_follow_live_clicked(self, checked):
        self._follow_paused_by_view = False   # the user's own choice persists across runs

    def _pause_follow_live(self):
        """Untick 'Follow live' while a snapshot / DFT field is viewed; the next run re-ticks it."""
        if self._follow_live.isChecked():
            self._follow_live.setChecked(False)
            self._follow_paused_by_view = True

    # ---- field tab ----
    def _populate_field_combo(self):
        """Physics combo of the built fields (the previous choice kept, else the physics of the first primary field),
        then its field list."""
        previous = self._selected_field()
        self._field_infos = {(physics, info.name): info for physics, info in self._summary.fields}
        self._field_physics = list(dict.fromkeys(physics for physics, _info in self._summary.fields))
        if previous is not None and previous[0] in self._field_physics:
            physics = previous[0]
        else:
            physics = next((name for name, info in self._summary.fields if info.primary),
                           self._field_physics[0] if self._field_physics else None)
        self._fill_combo(self._field_physics_combo, [self._physics_text(name) for name in self._field_physics],
                         select=self._field_physics.index(physics) if physics in self._field_physics else 0)
        self._fill_field_list(previous)

    def _physics_text(self, name):
        """results_text.physics_text over the built spec (else the document's)."""
        return physics_text(self._bridge.results_spec or self._document.spec, self._document.registry, name)

    def _fill_field_list(self, previous=None):
        """Field combo of the chosen physics (previous kept when listed, else its primary field), then apply it."""
        index = self._field_physics_combo.currentIndex()
        physics = self._field_physics[index] if 0 <= index < len(self._field_physics) else None
        fields = [(name, info) for name, info in self._summary.fields if name == physics]
        self._field_choices = [(name, info.name) for name, info in fields]
        self._field_combo.setToolTip(field_list_tip(self._bridge.results_spec or self._document.spec, physics))
        labels = [field_choice_text(info) for _name, info in fields]
        if previous in self._field_choices:
            select = self._field_choices.index(previous)
        else:
            select = next((position for position, (_name, info) in enumerate(fields) if info.primary), 0)
        self._fill_combo(self._field_combo, labels, select=select)
        self._apply_field_choice()

    def _on_field_physics_selected(self):
        self._fill_field_list()
        self._update_snapshot_label()
        if not self._fetch_mesh_cut_centres():
            self.show_selected_field()

    def _fetch_mesh_cut_centres(self, show=True) -> bool:
        """3D model with several meshes: fetch the cut positions of the chosen physics' mesh (Session.cut_centers),
        refill the cut selector and (show) show the field; False (nothing fetched) otherwise."""
        spec = self._bridge.results_spec
        selection = self._selected_field()
        if spec is None or not spec.is_3d or not several_meshes(spec) or selection is None or self._bridge.busy:
            return False
        physics = selection[0]
        self._call(lambda session, physics=physics: {axis: list(session.cut_centers(axis, physics)) for axis in 'xyz'},
                   lambda centres, show=show: self._on_mesh_cut_centres(centres, show))
        return True

    def _on_mesh_cut_centres(self, centres, show):
        """Cut positions of the shown physics' mesh: refill the position combo (the axis kept), then (show) show the
        field."""
        self._plane_centres = centres
        self._fill_plane_positions()
        if show and self._summary is not None and self._selected_field() is not None:
            self.show_selected_field()

    def _apply_field_choice(self):
        """Symmetric default and live field of the selected component (no fetch)."""
        selection = self._selected_field()
        if selection is None:
            return
        info = self._field_infos.get(selection)
        self._symmetric_override = None
        self._set_symmetric_check(info is not None and info.signed)
        self._canvas.set_symmetric(None)
        self._bridge.set_live_field(*selection)

    def _set_symmetric_check(self, flag):
        self._symmetric_check.blockSignals(True)
        self._symmetric_check.setChecked(bool(flag))
        self._symmetric_check.blockSignals(False)

    def _on_symmetric_toggled(self, checked):
        self._symmetric_override = bool(checked)
        self._canvas.set_symmetric(checked)
        self.field_view_changed.emit(False)

    def _show_field(self, field_data, color_range=None, snapshot=False):
        """Show a FieldData on the canvas (color_range: fixed colour limits of a replay; snapshot: it is a snapshot's,
        so a cut-plane change refetches the snapshot), unfolded over the mirror faces when that box is ticked; the
        symmetric box follows its FieldInfo.signed until the user sets it."""
        self._shown_field = field_data   # before unfolding: replay identity checks and the unfold toggle
        self._snapshot_shown = snapshot
        if self._unfold_check.isChecked():
            field_data = self._unfolded(field_data, snapshot)
        self._canvas.show_field(field_data, color_range)
        if self._symmetric_override is None:
            self._set_symmetric_check(field_data.info.signed)

    def _unfolded(self, field_data, snapshot):
        """field_data unfolded over the mirror faces (as it is when that fails, with a message); a replay frame's
        unfolded copy is kept for the frames' lifetime (each tick would mirror the whole array again)."""
        replay = snapshot and self._replay_frames is not None and any(frame is field_data
                                                                      for frame in self._replay_frames)
        cached = self._unfolded_frames.get(id(field_data)) if replay else None
        if cached is not None and cached[0] is field_data:
            return cached[1]
        spec = self._bridge.results_spec or self._document.spec
        try:
            unfolded = unfold_field(field_data, unfold_faces(spec, field_data.physics))
        except ValueError as exc:
            self._show_message(f'Not unfolded: {exc}')
            return field_data
        if replay:
            self._unfolded_frames[id(field_data)] = (field_data, unfolded)
        return unfolded

    def _on_unfold_toggled(self, checked):
        if self._shown_field is not None:
            self._show_field(self._shown_field, snapshot=self._snapshot_shown)

    def _show_session_field(self, field_data):
        """_show_field of the current session state (session.field), titled with the snapshot holding it
        (labelled_field), remembered so export can refetch native cells."""
        field_data = labelled_field(field_data, self._study_summary, None)
        self._session_state_field = field_data
        self._show_field(field_data)
        self.field_view_changed.emit(True)

    def _on_field_selected(self, index):
        self._apply_field_choice()
        self._update_snapshot_label()
        self.show_selected_field()

    def _on_colormap_selected(self, index):
        try:
            self._canvas.set_colormap(self._colormap_combo.itemData(index))
        except ValueError as exc:
            self._show_message(str(exc))
        self.field_view_changed.emit(False)

    def _setup_snapshot_slider(self, times, labels=(), live=None):
        """Slider over the snapshots, set at `live` (index of the snapshot holding the live state, e.g. resonance 1),
        else the last."""
        self._stop_replay()
        self._replay_frames = self._replay_key = self._replay_range = None
        self._unfolded_frames.clear()
        self._replay_token += 1
        self._snapshot_times = [float(time) for time in times]
        self._snapshot_labels = list(labels)
        self._snapshot_slider.blockSignals(True)
        self._snapshot_slider.setRange(0, max(0, len(self._snapshot_times) - 1))
        self._snapshot_slider.setValue(snapshot_start(self._snapshot_times, live))
        self._snapshot_slider.setEnabled(bool(self._snapshot_times))
        self._snapshot_slider.blockSignals(False)
        self._update_snapshot_label()
        self._update_replay_rate()

    def _update_snapshot_label(self):
        selection = self._selected_field()
        physics, component = selection if selection is not None else (None, None)
        self._snapshot_label.setText(snapshot_label(
            self._snapshot_times, self._snapshot_labels, self._snapshot_slider.value(), self._study_summary, physics,
            component, self._selected_plane(), self._kept_snapshots() is not None))

    def _on_snapshot_moved(self, value):
        self._update_snapshot_label()
        if self._selected_replay_frames() is not None:   # cached by Play: shown at once, no worker call
            self._snapshot_timer.stop()
            self._show_replay_frame(value)
        else:
            self._snapshot_timer.start()

    def _snapshot_solution(self, physics, index=None) -> bool:
        """results_field.snapshot_solution of the slider's snapshot (index None), `index` or 'all'."""
        index = self._snapshot_slider.value() if index is None else index
        return snapshot_solution(self._study_summary, physics, index, self._kept_snapshots() is not None)

    def _stored_snapshot_key(self, every_snapshot=False):
        """'physics.component' of the selected field when snapshots store it or (the slider's snapshot; every_snapshot:
        all of them) keep its physics' solution, else None (message shown)."""
        selection = self._selected_field()
        if not self._snapshot_times or selection is None:
            return None
        problem = stored_snapshot_problem(self._study_summary, *selection,
                                          'all' if every_snapshot else self._snapshot_slider.value(),
                                          self._kept_snapshots() is not None)
        if problem:
            self._show_message(problem)
            return None
        return f'{selection[0]}.{selection[1]}'

    def _snapshot_plane(self, every_snapshot=False):
        """results_field.snapshot_plane of the chosen cut and field (the slider's snapshot; every_snapshot: all)."""
        selection = self._selected_field()
        return snapshot_plane(self._study_summary, self._selected_plane(), None if selection is None else selection[0],
                              'all' if every_snapshot else self._snapshot_slider.value(),
                              self._kept_snapshots() is not None)

    def _unstored_cut_refused(self, every_snapshot=False):
        """True (message shown) when the chosen vertical cut has no stored cut on its axis nor a kept solution: the
        snapshot is not shown and the cut-plane combos go back to the shown field's cut (canvas and combos stay in
        step); never a fallback to the z cut, which would switch the canvas view and refit it."""
        plane = self._selected_plane()
        if plane is None or self._snapshot_plane(every_snapshot) is not None:
            return False
        shown_plane = getattr(self._shown_field, 'plane', None)
        if shown_plane is not None and shown_plane[0] != plane[0]:
            self._set_plane_choice(shown_plane[0], float(shown_plane[1]))
            self._update_snapshot_label()
        self._show_message(unstored_cut_message(plane[0]))
        return True

    def _fetch_snapshot(self):
        key = self._stored_snapshot_key()
        if key is None or self._unstored_cut_refused():
            return
        self._pause_follow_live()
        index, plane = self._snapshot_slider.value(), self._snapshot_plane()
        kept = self._kept_snapshots()
        if kept is not None:   # host data of a kept sweep value: no worker call
            try:
                field_data = _snapshot_field(kept[index], key, plane)
            except (KeyError, IndexError) as exc:
                self._show_message(f'This snapshot of the sweep value holds no {key}: {error_message(exc)}')
                return
            self._show_field(labelled_field(field_data, self._study_summary, index, kept), snapshot=True)
            return
        summary = self._study_summary
        self._call(lambda session, index=index, key=key, plane=plane:
                   _session_snapshot_field(session, index, key, plane),
                   lambda field_data, index=index: self._show_field(labelled_field(field_data, summary, index),
                                                                    snapshot=True))

    # ---- kept sweep snapshots (SweepSpec.keep_fields) ----
    def _update_sweep_value_choices(self):
        """Field tab 'Sweep value' combo, shown when the last study kept the snapshots of every sweep value: entry 0 =
        the session (the last value), then each value with kept snapshots; resets the choice to the session."""
        choices = kept_sweep_values(self._study_summary)
        self._sweep_value_indices = [index for _label, index in choices]
        self._sweep_field_value = None
        self._fill_combo(self._sweep_value_combo, [label for label, _index in choices], select=0)
        shown = len(choices) > 1
        self._sweep_value_label.setVisible(shown)
        self._sweep_value_combo.setVisible(shown)
        self._show_results_sweep_value()

    def _show_results_sweep_value(self):
        """Hand the canvas field view the sweep value of the shown results (results_field.results_sweep_value)."""
        shown = results_sweep_value(self._study_summary, self._sweep_field_value, self._session_parameters)
        if shown is None:
            self._canvas.set_results_sweep_value()
        else:
            self._canvas.set_results_sweep_value(*shown)

    def _on_sweep_value_selected(self):
        """Point the snapshot slider at the chosen sweep value's kept snapshots (or back at the session's) and show
        the selected one."""
        index = self._sweep_value_combo.currentIndex()
        self._sweep_field_value = (self._sweep_value_indices[index]
                                   if 0 <= index < len(self._sweep_value_indices) else None)
        self._show_results_sweep_value()   # the outlines over the field follow the chosen value's geometry
        kept = self._kept_snapshots()
        if kept is None:
            summary = self._study_summary or {}
            self._setup_snapshot_slider(summary.get('snapshot_times') or [], summary.get('snapshot_labels') or [],
                                        summary.get('live_snapshot'))
        else:
            self._setup_snapshot_slider(*kept_snapshot_list(kept))
        self._fetch_snapshot()

    def _kept_snapshots(self):
        """Kept Snapshots of the sweep value chosen in the Field tab, or None (the session's snapshots)."""
        return kept_snapshots(self._study_summary, self._sweep_field_value)

    # ---- snapshot replay ----
    def _selected_replay_frames(self):
        """Cached replay frames of the selected field (on the chosen cut plane), or None."""
        selection = self._selected_field()
        if (self._replay_frames is None or selection is None
                or self._replay_key != (f'{selection[0]}.{selection[1]}', self._snapshot_plane())):
            return None
        return self._replay_frames

    def _show_replay_frame(self, index):
        self._pause_follow_live()
        color_range = self._replay_range if self._fixed_limits_check.isChecked() else None
        self._show_field(self._replay_frames[index], color_range=color_range, snapshot=True)

    def _on_fixed_limits_toggled(self, checked):
        """Redraw a shown replay frame with / without the fixed colour limits."""
        frames = self._selected_replay_frames()
        index = self._snapshot_slider.value()
        if frames is not None and index < len(frames) and self._shown_field is frames[index]:
            self._show_replay_frame(index)

    def _update_replay_rate(self):
        """'= <simulated time> per second' of the replay: median snapshot spacing x fps ('' without a time axis)."""
        self._replay_rate_label.setText(replay_rate_text(self._snapshot_times, self._fps_spin.value()))

    def _set_play_button(self, playing):
        self._play_button.blockSignals(True)
        self._play_button.setChecked(playing)
        self._play_button.setText('Pause' if playing else 'Play')
        self._play_button.blockSignals(False)

    def _stop_replay(self):
        self._play_timer.stop()
        self._set_play_button(False)

    def _on_play_toggled(self, checked):
        if not checked:
            self._stop_replay()
            return
        key = self._stored_snapshot_key(every_snapshot=True)
        if key is None or self._unstored_cut_refused(every_snapshot=True):
            if not self._snapshot_times:
                self._show_message('No snapshots to replay: run a study with an output interval first.')
            self._stop_replay()
            return
        self._set_play_button(True)
        if self._selected_replay_frames() is not None:
            self._begin_playback()
            return
        token, plane = self._replay_token, self._snapshot_plane(every_snapshot=True)
        kept = self._kept_snapshots()
        if kept is not None:   # host frames of a kept sweep value
            try:
                frames = [_snapshot_field(snapshot, key, plane) for snapshot in kept]
            except (KeyError, IndexError) as exc:
                self._on_replay_error(error_message(exc))
                return
            self._on_replay_frames([labelled_field(frame, self._study_summary, index, kept)
                                    for index, frame in enumerate(frames)], (key, plane), token)
            return
        self._show_message('Loading replay frames…', error=False)
        summary = self._study_summary
        self._call(lambda session, key=key, plane=plane: [_session_snapshot_field(session, index, key, plane)
                                                          for index in range(len(session.snapshots))],
                   lambda frames, key=key, plane=plane, token=token: self._on_replay_frames(
                       [labelled_field(frame, summary, index) for index, frame in enumerate(frames)], (key, plane),
                       token),
                   on_error=self._on_replay_error)

    def _on_replay_frames(self, frames, replay_key, token):
        if token != self._replay_token:   # the snapshots changed meanwhile
            return
        self._replay_frames = frames
        self._replay_key = replay_key
        self._unfolded_frames.clear()
        self._replay_range = _frames_range(frames)
        self._show_message(replay_frames_text(len(frames), replay_key[0]), error=False)
        if self._play_button.isChecked():
            self._begin_playback()

    def _on_replay_error(self, error):
        self._stop_replay()
        self._show_message(f'Replay failed: {_error_text(error)}')

    def _begin_playback(self):
        """Show the current frame (the first after the end) and start the frame timer."""
        index = self._snapshot_slider.value()
        if index > 0 and index >= self._snapshot_slider.maximum():
            self._snapshot_slider.setValue(0)   # _on_snapshot_moved shows it
        else:
            self._show_replay_frame(index)
        self._play_timer.start(round(1000 / self._fps_spin.value()))

    def _advance_replay(self):
        if self._selected_replay_frames() is None:
            self._stop_replay()
            return
        next_index = self._snapshot_slider.value() + 1
        if next_index > self._snapshot_slider.maximum():
            if not self._loop_check.isChecked():
                self._stop_replay()
                return
            next_index = 0
        self._snapshot_slider.setValue(next_index)

    def _on_fps_changed(self, fps):
        self._update_replay_rate()
        if self._play_timer.isActive():
            self._play_timer.setInterval(round(1000 / fps))
