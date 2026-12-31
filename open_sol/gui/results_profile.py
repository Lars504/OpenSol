"""Results panel Line profile tab (a ResultsPanel mixin): profiles along an analytic curve's line or the canvas'
drawn line, read from the session or a snapshot on the worker, and their export (GUI thread). What a line curve reads,
the profile dicts, texts, plot and raw export are app_state.results_profile's (the browser's too)."""
from PySide6 import QtWidgets

from ..app_state.results_profile import (NO_PROFILE, PROFILE_CHOICE_TIP, PROFILE_EMPTY, PROFILE_HINT,
                                         ProfileRefused, curve_profile, line_curve_fetch,
                                         profile_analytic_name, profile_choices, profile_export_stem, profile_plots,
                                         profile_result, profile_text, read_line_curve, segment_profile)
from .forms import rich_tooltip, wrapped_label
from .helpers import field_mesh_name, several_meshes
from .plot_view import SERIES_COLORS, dashed_pen


class ProfileTabMixin:
    """ResultsPanel part of the Line profile tab (uses the panel's _bridge, _canvas, _document, _call,
    _curve_parameters, _write_result and the Field tab's plane state)."""

    def _build_profile_tab(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        self._profile_info = wrapped_label(PROFILE_HINT)
        self._profile_combo = QtWidgets.QComboBox()
        self._profile_combo.setToolTip(rich_tooltip(PROFILE_CHOICE_TIP))
        self._profile_combo.currentIndexChanged.connect(self._on_profile_choice)
        draw_button = QtWidgets.QPushButton('Draw profile line')
        draw_button.clicked.connect(lambda checked=False: self._canvas.draw_profile())
        self._profile_view = self._plot_view(
            self._profile_plots, overlays=self._profile_overlays,
            export_stem=lambda name: profile_export_stem(self._profile),
            extra_export_actions=lambda menu: menu.addAction('Raw profile…').triggered.connect(
                lambda checked=False: self._export_profile()),
            leading_widgets=(self._profile_combo, draw_button), empty_text=PROFILE_EMPTY)
        layout.addWidget(self._profile_info)
        layout.addWidget(self._profile_view, 1)
        return tab

    # ---- line profile tab ----
    def _update_profile_choices(self):
        """Line profile combo: the drawn line, then the document's line curves (current choice kept by name; when the
        curve list changes while no line is drawn, the first curve)."""
        current = self._current_profile_curve()
        previous_names = self._profile_curve_names
        choices = profile_choices(self._document.spec)
        self._profile_curve_names = [name for name, _label in choices[1:]]
        labels = [label for _name, label in choices]
        if current in self._profile_curve_names:
            index = self._profile_curve_names.index(current) + 1
        elif self._profile is None and self._profile_curve_names and self._profile_curve_names != previous_names:
            index = 1
        else:
            index = 0
        changed = index != self._profile_combo.currentIndex() or self._profile_combo.count() != len(labels)
        self._fill_combo(self._profile_combo, labels, select=index)
        if changed or current is not None:
            self._on_profile_choice()

    def _current_profile_curve(self):
        """Name of the line curve chosen in the Line profile combo, None for the drawn line."""
        index = self._profile_combo.currentIndex() - 1
        return self._profile_curve_names[index] if 0 <= index < len(self._profile_curve_names) else None

    def _on_profile_choice(self, *args):
        name = self._current_profile_curve()
        if name is None:
            if self._profile is not None and self._profile.get('curve') is None:
                self._plot_profile(self._profile)
            else:
                self._profile = None
                self._profile_view.set_error('')
                self._profile_view.request_redraw()
                self._profile_info.setText(PROFILE_HINT)
            return
        if self._summary is None or self._bridge.results_spec is None:
            self._profile_info.setText(f'{name}: build or compute first (the profile reads the final state).')
            return
        curve = self._document.spec.analytic_curve(name)
        mid_run = self._run_active   # a field fetched while the study runs is not its final state
        try:
            plan = line_curve_fetch(curve, self._document.spec, self._curve_parameters(), self._study_summary,
                                    self._line_curve_plane())
        except ProfileRefused as refused:
            self._show_profile_refusal(refused)
            return
        if plan['kind'] in ('segment_snapshot', 'segment'):
            self._call(lambda session, plan=plan: read_line_curve(session, plan),
                       lambda segment, name=name, plan=plan: self._show_segment_profile(
                           name, segment, mid_run and plan['kind'] == 'segment', plan.get('moment')))
            return
        moment = plan.get('moment')
        mid_run = mid_run and plan['kind'] == 'state'
        fetch_key = None if self._run_active else plan['fetch_key']   # live state: always refetched
        if self._reuse_profile_fetch(name, fetch_key):
            return
        self._call(lambda session, plan=plan: read_line_curve(session, plan),
                   lambda fields, name=name, fetch_key=fetch_key: self._show_fetched_profile(
                       fetch_key, name, fields, moment, mid_run))

    def _show_profile_refusal(self, refused):
        if refused.error:
            self._profile_view.set_error(str(refused))
        else:
            self._profile_info.setText(str(refused))

    def _reuse_profile_fetch(self, name, fetch_key) -> bool:
        """Redraw the last fetched fields of line curve name when fetch_key matches (an expression edit): no worker
        call; False when a fetch is needed."""
        cached = self._profile_fetched
        if fetch_key is None or cached is None or cached[0] != fetch_key or cached[1] is not self._summary:
            return False   # another key, or other results (the run summary object)
        fields, moment, mid_run = cached[2]
        self._show_curve_profile(name, fields, moment, mid_run)
        return True

    def _show_fetched_profile(self, fetch_key, name, fields, moment, mid_run):
        self._profile_fetched = None if fetch_key is None else (fetch_key, self._summary, (fields, moment, mid_run))
        self._show_curve_profile(name, fields, moment, mid_run)

    def _show_curve_profile(self, name, fields, moment=None, mid_run=False):
        """Plot the fetched fields along line curve `name` (moment: its snapshot text) with its analytic curve
        dashed."""
        if name != self._current_profile_curve():
            return                     # the choice changed while the field was fetched
        curve = self._document.spec.analytic_curve(name)
        try:
            profile = curve_profile(self._document.spec, curve, self._curve_parameters(), fields, moment, mid_run,
                                    self._field_mesh(fields[0] if isinstance(fields, list) else fields))
        except ProfileRefused as refused:
            self._show_profile_refusal(refused)
            return
        self._plot_profile(profile)

    def _show_segment_profile(self, name, segment, mid_run, moment=None):
        """Plot a session.LineProfile of line curve `name` (3D segment; moment: its snapshot text) with its analytic
        curve dashed."""
        if name != self._current_profile_curve():
            return                     # the choice changed while the profile was fetched
        try:
            profile = segment_profile(self._document.spec.analytic_curve(name), segment, self._curve_parameters(),
                                      mid_run, moment)
        except ProfileRefused as refused:
            self._show_profile_refusal(refused)
            return
        self._plot_profile(profile)

    def _on_profile_changed(self, profile):
        if self._current_profile_curve() is not None:   # a drawn line replaces the chosen curve's line
            self._profile_combo.blockSignals(True)
            self._profile_combo.setCurrentIndex(0)
            self._profile_combo.blockSignals(False)
        field_data = self._canvas.current_field
        self._plot_profile(dict(profile, plane=getattr(field_data, 'plane', None),
                                axes=tuple(getattr(field_data, 'axes', ('x', 'y'))),   # start / end along them
                                mid_run=self._run_active and self._follow_live.isChecked(),
                                mesh=self._field_mesh(field_data)))

    def _field_mesh(self, field_data):
        """Mesh name of a FieldData of the results (FieldData.mesh, else its physics' mesh in the built spec); ''
        with one mesh or without a field."""
        spec = self._bridge.results_spec or self._document.spec
        if field_data is None or not several_meshes(spec):
            return ''
        return field_mesh_name(field_data, spec)

    def _plot_profile(self, profile):
        """Show a profile dict (app_state.results_profile) in the Line profile view."""
        self._profile = profile
        self._profile_info.setText(profile_text(profile))
        self._profile_view.set_error(profile.get('error', ''))
        self._profile_view.request_redraw()

    def _profile_plots(self):
        return profile_plots(self._profile)

    def _profile_overlays(self, plot, drawn):
        analytic = self._profile.get('analytic') if self._profile is not None else None
        if analytic is not None:
            plot.plot(analytic[0], analytic[1], pen=dashed_pen(SERIES_COLORS[0], width=2),
                      name=profile_analytic_name(self._profile), connect='finite')

    def _export_profile(self):
        """export_result of the shown profile with its line, plane, snapshot and resampling flag."""
        if self._profile is None:
            self._show_message(NO_PROFILE)
            return
        self._write_result(*profile_result(self._profile))
