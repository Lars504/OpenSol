"""Canvas sweep sliders (a ModelCanvas mixin): one slider per swept parameter above the legend, the shown sweep
value, its estimates (document.at_sweep_values) and status line, and Build mesh at that value (GUI thread). The rules
and texts are app_state.canvas_sweep's (shared with the browser canvas)."""
from PySide6 import QtCore, QtWidgets

from ..app_state.canvas_sweep import (SLIDER_TIP, chosen_sweep_value, model_values_enabled, shown_sweep_value,
                                      slider_rows, sweep_axes, sweep_status, valid_choice, value_estimates)
from .forms import rich_tooltip

_OVER_BUDGET_STYLE = 'color:#b02a37;'


class SweepSlidersMixin:
    """ModelCanvas part of the sweep sliders (uses the canvas' _document, _model, _mesh_store, mode,
    _schedule_refresh, _set_mode and _set_edit_message; its widgets and state are made in ModelCanvas.__init__)."""

    def _shown_sweep_value(self):
        """((parameter, value), ...) the canvas shows (canvas_sweep.shown_sweep_value); None = the document's
        parameters."""
        return shown_sweep_value(self._sweep_axes, self._sweep_choice, self.mode, self._running_sweep_value,
                                 self._results_sweep_value)

    # ---- sweep sliders (one per swept parameter, above the legend) ----
    @property
    def _sweep_value(self):
        """((parameter, value), ...) of the sliders (a running sweep's value first); None = the document's
        parameters."""
        return chosen_sweep_value(self._sweep_axes, self._sweep_choice, self._running_sweep_value)

    def _value_estimates(self):
        """document.SweepValueEstimates of the shown sweep values (canvas_sweep.value_estimates)."""
        return value_estimates(self._document, self._shown_sweep_value())

    def _sync_sweep_controls(self):
        """Rebuild the slider rows when the swept parameters or their values changed; drop gone choices."""
        axes = sweep_axes(self._document.spec)
        self._sweep_choice = valid_choice(self._sweep_choice, axes)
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
            slider.setToolTip(rich_tooltip(SLIDER_TIP.format(parameter=parameter)))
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
        for row in slider_rows(self._sweep_axes, self._sweep_choice, self._document.parameters(), running):
            slider, label = self._sweep_rows[row.parameter]
            slider.setEnabled(row.enabled)
            slider.blockSignals(True)
            slider.setValue(row.index)
            slider.blockSignals(False)
            label.setText(row.text)
        self._sweep_reset_button.setEnabled(model_values_enabled(self._sweep_choice, running))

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
        store = self._mesh_store.store if self._mesh_store is not None else None
        status = sweep_status(self._document, self._value_estimates(), self._model.mesh_name, store,
                              self._running_sweep_value)
        self._sweep_mesh_button.setVisible(status.build_mesh)
        if status.build_mesh:
            self._sweep_mesh_button.setEnabled(status.build_mesh_enabled)
        self._sweep_status.setText(status.text)
        self._sweep_status.setStyleSheet(_OVER_BUDGET_STYLE if status.over else '')
