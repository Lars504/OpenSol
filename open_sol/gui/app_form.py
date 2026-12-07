"""App form (`python -m open_sol.gui --app model.json`): a window over a model's app (ModelSpec.app, model.app) with
one spin box per input, Run / Stop, and the value outputs and images of the last run. Its own process, document-free:
the model is read once (edit it in the main window), runs go through its WorkerBridge (bridge.run of
model.app.app_run_spec, then bridge.call of model.app_outputs.collect_app_outputs on the worker; images are PNG files
in a temporary folder the GUI thread only loads)."""
import math
import shutil
import tempfile
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from ..model.app import app_defaults, app_run_spec, app_title, input_label, input_step, output_label, require_app
from ..model.app_outputs import collect_app_outputs
from ..model.expressions import error_message
from .forms import set_markdown

_IMAGE_WIDTH = 560          # px of a shown output image (aspect kept)
_DECIMALS = 3               # spin box decimals beyond those of the step


class AppWindow(QtWidgets.QMainWindow):
    """Form over spec.app; bridge: this process's WorkerBridge (shut down by the caller)."""

    def __init__(self, spec, bridge, model_path=None, parent=None):
        super().__init__(parent)
        self.spec = spec
        self.app = require_app(spec)
        self.bridge = bridge
        self._image_root = Path(tempfile.mkdtemp(prefix='open_sol_app_'))
        self._run_count = 0
        self._running = False
        self.setWindowTitle(app_title(spec) + (f' - {Path(model_path).name}' if model_path else ''))
        defaults = app_defaults(spec)

        inputs_box = QtWidgets.QGroupBox('Inputs')
        inputs_form = QtWidgets.QFormLayout(inputs_box)
        self._spins = {}
        for app_input in self.app.inputs:
            default = defaults[app_input.parameter]
            spin = QtWidgets.QDoubleSpinBox()
            step = input_step(app_input, default)
            spin.setDecimals(max(0, -math.floor(math.log10(step))) + _DECIMALS if step > 0 else _DECIMALS)
            spin.setRange(float(app_input.min) if app_input.min is not None else -1e300,
                          float(app_input.max) if app_input.max is not None else 1e300)
            spin.setSingleStep(step)
            spin.setValue(default)
            spin.setKeyboardTracking(False)
            if app_input.description:
                spin.setToolTip(app_input.description)
            unit = f' [{app_input.unit}]' if app_input.unit else ''
            inputs_form.addRow(input_label(app_input) + unit, spin)
            self._spins[app_input.parameter] = spin
        self.run_button = QtWidgets.QPushButton('Run')
        self.run_button.clicked.connect(self.run)
        self.stop_button = QtWidgets.QPushButton('Stop')
        self.stop_button.clicked.connect(self.bridge.stop)
        self.stop_button.setEnabled(False)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.stop_button)
        self.status_label = QtWidgets.QLabel('Set the inputs and press Run.')
        self.status_label.setWordWrap(True)

        left = QtWidgets.QVBoxLayout()
        if self.app.description:
            description = QtWidgets.QTextBrowser()
            set_markdown(description.document(), self.app.description)
            description.setMaximumHeight(160)
            left.addWidget(description)
        left.addWidget(inputs_box)
        left.addLayout(buttons)
        left.addWidget(self.status_label)
        left.addStretch(1)

        outputs_widget = QtWidgets.QWidget()
        outputs_layout = QtWidgets.QVBoxLayout(outputs_widget)
        values_box = QtWidgets.QGroupBox('Values')
        values_form = QtWidgets.QFormLayout(values_box)
        self._value_labels, self._image_labels = {}, {}
        for output in self.app.outputs:
            if output.kind == 'value':
                label = QtWidgets.QLabel('-')
                label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
                values_form.addRow(output_label(output), label)
                self._value_labels[output.name] = label
        values_box.setVisible(bool(self._value_labels))
        outputs_layout.addWidget(values_box)
        for output in self.app.outputs:
            if output.kind != 'value':
                caption = QtWidgets.QLabel(output_label(output))
                caption.setStyleSheet('font-weight: bold')
                image = QtWidgets.QLabel('(not run yet)')
                image.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                outputs_layout.addWidget(caption)
                outputs_layout.addWidget(image)
                self._image_labels[output.name] = image
        outputs_layout.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(outputs_widget)

        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        left_widget = QtWidgets.QWidget()
        left_widget.setLayout(left)
        left_widget.setMaximumWidth(420)
        layout.addWidget(left_widget)
        layout.addWidget(scroll, 1)
        self.setCentralWidget(central)
        self.resize(1100, 760)

        bridge.progress.connect(self._on_progress)
        bridge.build_failed.connect(self._on_build_failed)
        bridge.study_finished.connect(self._on_study_finished)
        bridge.study_failed.connect(self._on_study_failed)

    # ---- running ----
    def run(self):
        """Run the model at the spin box values (app_run_spec: the sweep is dropped)."""
        if self._running:
            return
        values = {name: spin.value() for name, spin in self._spins.items()}
        try:
            run_spec = app_run_spec(self.spec, values)
        except ValueError as exc:
            self._set_status(f'Cannot run: {error_message(exc)}', error=True)
            return
        self._running = True
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self._set_status('Building ...')
        self.bridge.run(run_spec)

    def _finish(self, text, error=False):
        self._running = False
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self._set_status(text, error)

    def _set_status(self, text, error=False):
        self.status_label.setText(text)
        self.status_label.setStyleSheet('color: #a00' if error else '')

    def _on_progress(self, progress):
        if self._running:
            self._set_status(f'Running: {100.0 * progress.fraction:.0f} %'
                             + (f' ({progress.message})' if progress.message else ''))

    def _on_build_failed(self, event):
        if not self._running:
            return
        issues = [issue.message for issue in event.issues if issue.level == 'error'][:5]
        self._finish('Build failed: ' + '\n'.join(issues or [event.message]), error=True)

    def _on_study_failed(self, message, _traceback):
        if self._running:
            self._finish(f'Run failed: {message}', error=True)

    def _on_study_finished(self, event):
        if not self._running:
            return
        status = (event.summary or {}).get('status', 'unknown')
        if status not in ('completed', 'partial'):
            self._finish(f'The run ended {status}.', error=True)
            return
        self._run_count += 1
        directory = self._image_root / f'run_{self._run_count}'
        self._set_status('Collecting the outputs ...')
        self.bridge.call(lambda session: collect_app_outputs(session, directory), on_result=self._show_outputs,
                         on_error=lambda message: self._finish(f'Outputs failed: {message}', error=True))

    def _show_outputs(self, collected):
        """GUI thread: the host dict of collect_app_outputs."""
        for name, label in self._value_labels.items():
            entry = collected['values'].get(name)
            if entry is None:
                label.setText('-')
                continue
            unit = f" {entry['unit']}" if entry['unit'] else ''
            reference = '' if entry['reference'] is None else f"   (reference {entry['reference']:.6g})"
            label.setText(f"{entry['value']:.6g}{unit}{reference}")
        for name, label in self._image_labels.items():
            entry = collected['images'].get(name)
            if entry is None:
                label.setPixmap(QtGui.QPixmap())
                label.setText(collected['errors'].get(name, 'no image'))
                continue
            pixmap = QtGui.QPixmap(entry['path'])
            label.setPixmap(pixmap.scaledToWidth(min(_IMAGE_WIDTH, pixmap.width()),
                                                 QtCore.Qt.TransformationMode.SmoothTransformation))
        errors = [f'{name}: {message}' for name, message in collected['errors'].items()]
        self._finish('Done.' if not errors else 'Done with errors:\n' + '\n'.join(errors), error=bool(errors))

    def closeEvent(self, event):
        if self._running:
            self.bridge.stop()
        shutil.rmtree(self._image_root, ignore_errors=True)
        super().closeEvent(event)


def run_app_window(model_path, bridge):
    """The AppWindow of a model file (ValueError / OSError when it cannot be read or declares no app)."""
    from ..io.model_io import load_model
    spec = load_model(model_path)
    return AppWindow(spec, bridge, model_path)
