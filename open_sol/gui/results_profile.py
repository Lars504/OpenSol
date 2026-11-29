"""Results panel Line profile tab (a ResultsPanel mixin): profiles along an analytic curve's line or the canvas'
drawn line, read from the session or a snapshot on the worker, and their export (GUI thread)."""
from PySide6 import QtWidgets

from ..model.analytic import (field_plane_height, is_segment_3d, line_curve, line_endpoints, line_plane, snapshot_index,
                              split_key)
from ..model.interface_sampling import interface_line_profile, line_curve_field_keys, projected_info
from ..model.expressions import error_message
from ..viz.common import length_unit, line_profile
from .forms import display_label, rich_tooltip, wrapped_label
from .helpers import field_mesh_name, several_meshes
from .plot_view import SERIES_COLORS, curve_xy, dashed_pen, file_stem
from .results_common import _CURVE_ERRORS, _PROFILE_HINT, _session_snapshot_field, _time_text

_DRAWN_PROFILE = '(drawn line)'   # Line profile combo entry of the canvas profile tool


def _session_field(session, field_key, plane=None, native=False):
    """Session.field of a 'physics.component' key (native cells with centres; plane: 3D cut (axis, position); native:
    the (r, angle) cells of a polar / spherical window)."""
    physics, component = split_key(field_key, 'physics.component')
    return session.field(component, physics, plane=plane, native=native)


def _session_segment_profile(session, field_key, start, end, sampling='nearest'):
    """Session.segment_profile of a 'physics.component' key along a 3D segment."""
    physics, component = split_key(field_key, 'physics.component')
    return session.segment_profile(component, start, end, physics=physics, sampling=sampling)


class ProfileTabMixin:
    """ResultsPanel part of the Line profile tab (uses the panel's _bridge, _canvas, _document, _call,
    _curve_parameters, _analytic_curves, _write_result and the Field tab's plane and snapshot state)."""

    def _build_profile_tab(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        self._profile_info = wrapped_label(_PROFILE_HINT)
        self._profile_combo = QtWidgets.QComboBox()
        self._profile_combo.setToolTip(rich_tooltip('The line drawn on the field view, or the line of an analytic '
                                                    'curve (its field from the final state, with the analytic curve '
                                                    'dashed)'))
        self._profile_combo.currentIndexChanged.connect(self._on_profile_choice)
        draw_button = QtWidgets.QPushButton('Draw profile line')
        draw_button.clicked.connect(lambda checked=False: self._canvas.set_tool('profile'))
        self._profile_view = self._plot_view(
            self._profile_plots, overlays=self._profile_overlays,
            export_stem=lambda name: f"profile_{(self._profile or {}).get('curve') or 'drawn_line'}",
            extra_export_actions=lambda menu: menu.addAction('Raw profile…').triggered.connect(
                lambda checked=False: self._export_profile()),
            leading_widgets=(self._profile_combo, draw_button), empty_text='draw a profile line on a field first')
        layout.addWidget(self._profile_info)
        layout.addWidget(self._profile_view, 1)
        return tab

    # ---- line profile tab ----
    def _update_profile_choices(self):
        """Line profile combo: the drawn line, then the document's line curves (current choice kept by name; when the
        curve list changes while no line is drawn, the first curve)."""
        current = self._current_profile_curve()
        previous_names = self._profile_curve_names
        self._profile_curve_names = [curve.name for curve in self._analytic_curves('line')]
        labels = [_DRAWN_PROFILE] + [f'{curve.name}: {curve.field}' for curve in self._analytic_curves('line')]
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
                self._profile_info.setText(_PROFILE_HINT)
            return
        if self._summary is None or self._bridge.results_spec is None:
            self._profile_info.setText(f'{name}: build or compute first (the profile reads the final state).')
            return
        curve = self._document.spec.analytic_curve(name)
        field_key = curve.field
        field_keys = line_curve_field_keys(curve)   # a projected interface curve: + the y component
        mid_run = self._run_active   # a field fetched while the study runs is not its final state
        if is_segment_3d(curve.line):   # the 3D-segment form: sampled from the volume, or the snapshot's profile
            if curve.snapshot is not None:
                labels = self._snapshot_labels + [None] * (len(self._snapshot_times) - len(self._snapshot_labels))
                try:
                    index = snapshot_index(curve.snapshot, labels[:len(self._snapshot_times)])
                except _CURVE_ERRORS as exc:
                    self._profile_info.setText(f'{name}: snapshot: {error_message(exc)}')
                    return
                moment = display_label(labels[index]) or f't = {_time_text(self._snapshot_times[index])}'
                self._call(lambda session, index=index, name=name: session.snapshots[index].segments.get(name),
                           lambda segment, name=name, moment=moment: self._show_segment_profile(name, segment, False,
                                                                                               moment))
                return
            try:
                start, end = line_endpoints(curve.line, self._curve_parameters())
            except _CURVE_ERRORS as exc:
                self._profile_view.set_error(f"Analytic curve '{name}': line: {error_message(exc)}")
                return
            self._call(lambda session, key=field_key, start=start, end=end, sampling=curve.sampling:
                       _session_segment_profile(session, key, start, end, sampling),
                       lambda segment, name=name: self._show_segment_profile(name, segment, mid_run))
            return
        if curve.snapshot is None:
            try:
                plane = line_plane(curve, self._curve_parameters())
            except _CURVE_ERRORS as exc:
                self._profile_view.set_error(f"Analytic curve '{name}': plane: {error_message(exc)}")
                return
            plane = self._line_curve_plane() if plane is None else plane   # always a z cut (or mid-height)
            # polar / spherical interface curves read the (r, angle) cells themselves (exact one-sided planes)
            native = bool(curve.interface) and self._document.spec.domain.coordinates != 'cartesian'
            fetch_key = self._profile_fetch_key(curve, plane)
            if self._reuse_profile_fetch(name, fetch_key):
                return
            self._call(lambda session, keys=field_keys, plane=plane, native=native:
                       [_session_field(session, key, plane, native) for key in keys],
                       lambda fields, name=name, fetch_key=fetch_key: self._show_fetched_profile(
                           fetch_key, name, fields, None, mid_run))
            return
        labels = self._snapshot_labels + [None] * (len(self._snapshot_times) - len(self._snapshot_labels))
        stored = (self._study_summary or {}).get('stored_fields') or []
        try:
            index = snapshot_index(curve.snapshot, labels[:len(self._snapshot_times)])
            missing = [key for key in field_keys if key not in stored
                       and not self._snapshot_solution(split_key(key, 'physics.component')[0], index)]
            if missing:
                raise ValueError(f"{', '.join(missing)} not stored in snapshots (stored: "
                                 f"{', '.join(stored) or 'none'})")
        except _CURVE_ERRORS as exc:
            self._profile_info.setText(f'{name}: snapshot: {error_message(exc)}')
            return
        moment = display_label(labels[index]) or f't = {_time_text(self._snapshot_times[index])}'
        fetch_key = self._profile_fetch_key(curve, index)
        if self._reuse_profile_fetch(name, fetch_key):
            return
        self._call(lambda session, index=index, keys=field_keys: [_session_snapshot_field(session, index, key)
                                                                  for key in keys],
                   lambda fields, name=name, moment=moment, fetch_key=fetch_key: self._show_fetched_profile(
                       fetch_key, name, fields, moment, False))

    def _profile_fetch_key(self, curve, where):
        """What a line curve's field fetch depends on (where: its plane or snapshot index); None while a study runs
        (live state: always refetched)."""
        if self._run_active:
            return None
        return (curve.name, curve.field, repr(curve.line), curve.interface, curve.projection, curve.sampling,
                repr(where), repr(self._curve_parameters()), len(self._snapshot_times))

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
        """Plot the fetched fields (line_curve_field_keys order) along line curve `name` (moment: its snapshot text)
        with its analytic curve dashed."""
        if name != self._current_profile_curve():
            return                     # the choice changed while the field was fetched
        curve = self._document.spec.analytic_curve(name)
        parameters = self._curve_parameters()
        field_data, info = fields[0], fields[0].info
        try:
            start, end = line_endpoints(curve.line, parameters)
        except _CURVE_ERRORS as exc:
            self._profile_view.set_error(f"Analytic curve '{name}': line: {error_message(exc)}")
            return
        if curve.interface:   # one-sided samples of the interface selection (igor 1.8)
            try:
                distance, samples, _ = interface_line_profile(
                    self._document.spec, parameters, curve.interface, field_data, start, end,
                    partner_data=fields[-1] if curve.projection else None, projection=curve.projection)
            except _CURVE_ERRORS as exc:
                self._profile_view.set_error(f"Analytic curve '{name}': interface: {error_message(exc)}")
                return
            if curve.projection:
                info = projected_info(info, curve.projection)
        else:
            distance, samples, _, _ = line_profile(field_data.values, field_data.extent, start, end,
                                                   field_data.x_centers, field_data.y_centers)
        profile = {'distance': distance, 'values': samples, 'info': info, 'start': start, 'end': end,
                   'curve': name, 'plane': getattr(field_data, 'plane', None), 'snapshot': moment,
                   'resampled': field_data.native_shape is not None, 'mid_run': mid_run,
                   'mesh': self._field_mesh(field_data)}
        try:
            profile['analytic'] = line_curve(curve.expression, parameters, start, end,
                                             z=field_plane_height(field_data))
        except _CURVE_ERRORS as exc:
            profile['error'] = f"Analytic curve '{name}': {error_message(exc)}"
        self._plot_profile(profile)

    def _show_segment_profile(self, name, segment, mid_run, moment=None):
        """Plot a session.LineProfile of line curve `name` (3D segment; moment: its snapshot text) with its analytic
        curve dashed."""
        if name != self._current_profile_curve():
            return                     # the choice changed while the profile was fetched
        if segment is None:            # a snapshot of a run before this curve existed
            self._profile_info.setText(f'{name}: the snapshot holds no profile of this line (compute again)')
            return
        curve = self._document.spec.analytic_curve(name)
        profile = {'distance': segment.distance, 'values': segment.values, 'info': segment.info,
                   'start': segment.start, 'end': segment.end, 'curve': name, 'plane': None, 'snapshot': moment,
                   'axes': ('x', 'y', 'z'), 'resampled': False, 'mid_run': mid_run}
        try:
            profile['analytic'] = line_curve(curve.expression, self._curve_parameters(), segment.start, segment.end)
        except _CURVE_ERRORS as exc:
            profile['error'] = f"Analytic curve '{name}': {error_message(exc)}"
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
        """Show a profile dict {'distance' [m], 'values', 'info', 'start', 'end', optional 'curve', 'analytic',
        'error', 'snapshot', 'plane', 'axes' (of start / end, default x, y), 'resampled', 'mid_run'} in the Line
        profile view."""
        self._profile = profile
        info = profile['info']
        length_scale, length_unit_text = length_unit(max(abs(value) for value in (*profile['start'], *profile['end']))
                                                     or 1e-6)
        start = ', '.join(f'{value / length_scale:.4g}' for value in profile['start'])
        end = ', '.join(f'{value / length_scale:.4g}' for value in profile['end'])
        axes = tuple(profile.get('axes') or ('x', 'y'))
        axes_text = '' if axes == ('x', 'y') else f" ({', '.join(axes)})"
        text = f'{info.label} from ({start}) to ({end}) {length_unit_text}{axes_text}'
        plane = profile.get('plane')
        if plane is not None:
            text += f' in the cut {plane[0]} = {float(plane[1]) / length_scale:.4g} {length_unit_text}'
        if profile.get('snapshot'):
            text += f" at snapshot {profile['snapshot']}"
        if profile.get('mesh'):
            text += f" on mesh '{profile['mesh']}'"
        if profile.get('mid_run'):
            text += ' (mid-run state, not the final one)'
        self._profile_info.setText(text)
        self._profile_view.set_error(profile.get('error', ''))
        self._profile_view.request_redraw()

    def _profile_extras(self):
        """Line, plane, snapshot and resampling metadata of the shown profile (exports)."""
        profile = self._profile
        extras = {'start': [float(value) for value in profile['start']],
                  'end': [float(value) for value in profile['end']], 'resampled': bool(profile.get('resampled'))}
        if profile.get('plane') is not None:
            extras[f"plane_{profile['plane'][0]}"] = float(profile['plane'][1])
        axes = tuple(profile.get('axes') or ('x', 'y'))
        if axes != ('x', 'y'):   # a side cut: start / end are (u, v) along these axes
            extras['axes'] = list(axes)
        if profile.get('snapshot'):
            extras['snapshot'] = str(profile['snapshot'])
        if profile.get('mesh'):
            extras['mesh'] = str(profile['mesh'])
        return extras

    def _profile_plots(self):
        if self._profile is None:
            return []
        info = self._profile['info']
        name = self._profile.get('curve') or 'drawn line'
        return [(name, curve_xy([(info.label, self._profile['distance'], self._profile['values'], info.unit)],
                                'Distance along the line', 'm', info.label, **self._profile_extras()))]

    def _profile_overlays(self, plot, drawn):
        analytic = self._profile.get('analytic') if self._profile is not None else None
        if analytic is not None:
            plot.plot(analytic[0], analytic[1], pen=dashed_pen(SERIES_COLORS[0], width=2),
                      name=f"{self._profile['curve']} (analytic)", connect='finite')

    def _export_profile(self):
        """export_result of the shown profile with its line, plane, snapshot and resampling flag."""
        if self._profile is None:
            self._show_message('No line profile yet: use "Draw profile line" on a field.')
            return
        info = self._profile['info']
        self._write_result({'kind': 'line_profile', 'distance': self._profile['distance'],
                            'values': self._profile['values'], 'component': info.name, 'unit': info.unit,
                            **self._profile_extras()}, f'profile_{file_stem(info.name)}.npz')
