"""Canvas sweep sliders (a ModelCanvas mixin): one slider per swept parameter above the legend, the shown sweep
value, its estimates (document.at_sweep_values) and status line, and Build mesh at that value (GUI thread)."""
from PySide6 import QtCore, QtWidgets

from ..core.constants import TETRAHEDRON_MESH
from ..model.expressions import error_message
from ..model.schema import FREE_MESH_KINDS, solver_backend
from ..model.study import sweep_values_of
from .forms import rich_tooltip
from .helpers import memory_estimate_text, several_meshes

_SWEEP_ERRORS = (ValueError, KeyError, TypeError, ArithmeticError)   # a sweep value spec / estimate that fails
_OVER_BUDGET_STYLE = 'color:#b02a37;'


def _nearest_index(values, value) -> int:
    """Index of the entry of values closest to value."""
    return min(range(len(values)), key=lambda position: abs(values[position] - value))


def _sweep_axes(spec) -> tuple:
    """((parameter, (values...)), ...) of the study's swept parameters, one canvas slider each; () without a sweep or
    when its values fail (validation reports why)."""
    if spec.study.sweep is None:
        return ()
    try:
        parameter, values = sweep_values_of(spec)
    except _SWEEP_ERRORS:
        return ()
    return ((parameter, tuple(float(value) for value in values)),)


class SweepSlidersMixin:
    """ModelCanvas part of the sweep sliders (uses the canvas' _document, _model, _mesh_store, mode,
    _schedule_refresh, _set_mode and _set_edit_message; its widgets and state are made in ModelCanvas.__init__)."""

    def _shown_sweep_value(self):
        """((parameter, value), ...) the canvas shows: the running sweep's, else in the field view the shown results'
        sweep value, else the sliders' (_sweep_value); None = the document's parameters."""
        if self._running_sweep_value is None and self.mode == 'field' and self._results_sweep_value is not None:
            return (self._results_sweep_value,)
        return self._sweep_value

    # ---- sweep sliders (one per swept parameter, above the legend) ----
    @property
    def _sweep_value(self):
        """((parameter, value), ...) the canvas shows: the running sweep's value, else the sliders' chosen values; None
        = the document's parameters."""
        if self._running_sweep_value is not None:
            return (self._running_sweep_value,)
        pairs = tuple((parameter, values[self._sweep_choice[parameter]]) for parameter, values in self._sweep_axes
                      if parameter in self._sweep_choice)
        return pairs or None

    def _value_estimates(self):
        """document.SweepValueEstimates of the shown sweep values; None at the document's parameters or when the values
        cannot be set (a running sweep's parameter gone)."""
        values = self._shown_sweep_value()
        if values is None:
            return None
        estimates = self._document.at_sweep_values(values)
        try:
            estimates.spec
        except _SWEEP_ERRORS:
            return None
        return estimates

    def _sync_sweep_controls(self):
        """Rebuild the slider rows when the swept parameters or their values changed; drop gone choices."""
        axes = _sweep_axes(self._document.spec)
        counts = dict(axes)
        self._sweep_choice = {parameter: index for parameter, index in self._sweep_choice.items()
                              if parameter in counts and index < len(counts[parameter])}
        if axes != self._sweep_axes:
            self._sweep_axes = axes
            self._rebuild_sweep_rows()
        self._sweep_box.setVisible(bool(axes))

    def _rebuild_sweep_rows(self):
        layout = self._sweep_layout
        while layout.count():
            widget = layout.takeAt(0).widget()
            if widget is not None and widget not in (self._sweep_buttons, self._sweep_status):
                widget.blockSignals(True)
                widget.deleteLater()
        self._sweep_rows = {}
        label_width = self.fontMetrics().horizontalAdvance('running value 88 of 88: -8.88888e-88')
        for row, (parameter, values) in enumerate(self._sweep_axes):
            slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            slider.setRange(0, len(values) - 1)   # one tick per sweep value; the model value is no position
            slider.setPageStep(1)
            slider.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)
            slider.setToolTip(rich_tooltip(
                f'Show the geometry, materials and mesh with {parameter} at one of its sweep values (Model values: '
                'back to the model). Only the view changes: the model, its validation and Compute keep the model '
                'value.'))
            slider.valueChanged.connect(lambda index, parameter=parameter: self._on_sweep_slider(parameter, index))
            value_label = QtWidgets.QLabel()
            value_label.setMinimumWidth(label_width)
            layout.addWidget(QtWidgets.QLabel(f'Sweep {parameter}:'), row, 0)
            layout.addWidget(slider, row, 1)
            layout.addWidget(value_label, row, 2)
            self._sweep_rows[parameter] = (slider, value_label)
        row = len(self._sweep_axes)
        layout.addWidget(self._sweep_buttons, row, 0)
        layout.addWidget(self._sweep_status, row, 1, 1, 2)
        self._update_sweep_labels()

    def _update_sweep_labels(self):
        """Value texts and handles of the sliders (at the model value: the nearest sweep value's position); a running
        sweep moves its parameter's slider and disables them all."""
        running = self._running_sweep_value
        base = self._document.parameters()
        for parameter, values in self._sweep_axes:
            slider, label = self._sweep_rows[parameter]
            slider.setEnabled(running is None)
            index = self._sweep_choice.get(parameter)
            if running is not None and running[0] == parameter:
                index = _nearest_index(values, running[1])
                text = f'running value {index + 1} of {len(values)}: {running[1]:.6g}'
            elif index is None:
                model_value = base.get(parameter)
                numeric = isinstance(model_value, (int, float))
                index = _nearest_index(values, model_value) if numeric else 0
                text = f'model value: {model_value:.6g}' if numeric else 'model value'
            else:
                text = f'value {index + 1} of {len(values)}: {values[index]:.6g}'
            slider.blockSignals(True)
            slider.setValue(index)
            slider.blockSignals(False)
            label.setText(text)
        self._sweep_reset_button.setEnabled(running is None and bool(self._sweep_choice))

    def _on_sweep_slider(self, parameter, index):
        if index == self._sweep_choice.get(parameter):
            return
        self._sweep_choice[parameter] = index
        self._update_sweep_labels()
        self._schedule_refresh()

    def _reset_sweep_choice(self):
        if self._sweep_choice:
            self._sweep_choice = {}
            self._update_sweep_labels()
            self._schedule_refresh()

    def _build_sweep_mesh(self):
        """Build mesh at the shown sweep values (the mesh store's preview) and switch to the mesh view."""
        if self._mesh_store is None or self._model.mesh_name is None:
            return
        refusal = self._mesh_store.request_preview(self._model.mesh_name, log=True, estimates=self._value_estimates())
        if refusal:
            self._set_edit_message(refusal)
        elif self.mode != 'mesh':
            self._set_mode('mesh')
        self._update_sweep_status()

    def _update_sweep_status(self):
        """Build mesh button and the size / memory line of the active mesh at the shown sweep values."""
        if not self._sweep_axes:
            return
        estimates = self._value_estimates()
        source = self._document if estimates is None else estimates
        name = self._model.mesh_name
        try:
            mesh, problem = source.mesh_estimate(name)
            memory = source.memory_estimate() if mesh is not None else None
            verdict = source.memory_verdict() if memory is not None else None
            backend = solver_backend(source.spec)
        except _SWEEP_ERRORS as exc:
            mesh, problem = None, error_message(exc)
        element = mesh is not None and mesh.kind in FREE_MESH_KINDS and self._mesh_store is not None
        self._sweep_mesh_button.setVisible(element)
        if element:
            self._sweep_mesh_button.setEnabled(self._running_sweep_value is None
                                               and not self._mesh_store.pending(name, estimates))
        where = f"Mesh '{name}'" if several_meshes(self._document.spec) else 'Mesh'
        if mesh is None:
            self._sweep_status.setText(f'{where}: {problem}')
            self._sweep_status.setStyleSheet(_OVER_BUDGET_STYLE)
            return
        if mesh.kind in FREE_MESH_KINDS:
            noun = 'tetrahedra' if mesh.kind == TETRAHEDRON_MESH else 'triangles'
            size = (f'{mesh.n_elements:,} {noun} (built)' if mesh.counts_built else
                    f'about {mesh.n_elements:,} {noun} (from the sizes; Build mesh counts them)')
        else:
            size = f'{int(mesh.n_cells):,} cells'
        over = verdict is not None and verdict.over
        memory_text = memory_estimate_text(memory, source.memory_budget, source.host_memory_budget, backend)
        self._sweep_status.setText(f'{where}: {size}. {memory_text}' + (': over the limit.' if over else '.'))
        self._sweep_status.setStyleSheet(_OVER_BUDGET_STYLE if over else '')
