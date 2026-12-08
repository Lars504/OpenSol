"""App form (`python -m open_sol.gui --app model.json`): a window over a model's app (ModelSpec.app, model.app) with
one control per input (spin box, slider, menu or check box: model.app_layout.input_control), Run / Stop, and the
value outputs and images of the last run, flat or laid out by the app layout (model.app_layout.app_layout: groups,
collapsible sections, tabs, rows, columns, output grids, text and Markdown blocks). App > Edit layout moves the layout
items (model.app_layout.edit_layout) and saves the layout into the model file. Its own process, document-free: the
model is read once (edit it in the main window), runs go through its WorkerBridge (bridge.run of
model.app.app_run_spec, then bridge.call of model.app_outputs.collect_app_outputs on the worker; images are PNG files
in a temporary folder the GUI thread only loads)."""
import dataclasses
import math
import shutil
import tempfile
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from ..model.app import app_defaults, app_run_spec, app_title, input_label, input_step, output_label, require_app
from ..model.app_layout import (DEFAULT_AREA, TAB, app_layout, edit_layout, input_control, layout_json, node_at,
                                place_node, starter_layout)
from ..model.app_outputs import collect_app_outputs
from ..model.expressions import error_message
from .forms import set_markdown

_IMAGE_WIDTH = 560          # px of a shown output image (aspect kept)
_DECIMALS = 3               # spin box decimals beyond those of the step
_SECTION_INDENT = 16        # px of a section's items under its header
_TREE_TEXT_CHARS = 40       # editor tree: characters of a text / markdown block shown


def _markdown_label(text):
    """Rich-text QLabel of Markdown text, read by gui.forms.set_markdown (QTextDocument Markdown, GitHub dialect, raw
    HTML shown as text; Qt 6 always has it, so there is no plain-text fallback)."""
    document = QtGui.QTextDocument()
    set_markdown(document, text)
    label = QtWidgets.QLabel(document.toHtml())
    label.setTextFormat(QtCore.Qt.TextFormat.RichText)
    label.setWordWrap(True)
    label.setOpenExternalLinks(True)
    label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextBrowserInteraction)
    return label


class _Section(QtWidgets.QWidget):
    """Collapsible box: a header button that shows / hides the items below it."""

    def __init__(self, title, collapsed, parent=None):
        super().__init__(parent)
        self.toggle = QtWidgets.QToolButton()
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(not collapsed)
        self.toggle.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setStyleSheet('QToolButton { border: none; font-weight: bold; }')
        self.body = QtWidgets.QWidget()
        self.body_layout = QtWidgets.QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(_SECTION_INDENT, 0, 0, 0)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toggle)
        layout.addWidget(self.body)
        self.toggle.toggled.connect(self._set_open)
        self._set_open(not collapsed)

    def _set_open(self, is_open):
        self.body.setVisible(is_open)
        self.toggle.setArrowType(QtCore.Qt.ArrowType.DownArrow if is_open else QtCore.Qt.ArrowType.RightArrow)


class AppWindow(QtWidgets.QMainWindow):
    """Form over spec.app; bridge: this process's WorkerBridge (shut down by the caller). ValueError for an invalid
    layout or input control (model.app_layout)."""

    def __init__(self, spec, bridge, model_path=None, parent=None):
        super().__init__(parent)
        self.spec = spec
        self.app = require_app(spec)
        self.bridge = bridge
        self.model_path = Path(model_path) if model_path else None
        self._image_root = Path(tempfile.mkdtemp(prefix='open_sol_app_'))
        self._run_count = 0
        self._running = False
        self.setWindowTitle(app_title(spec) + (f' - {self.model_path.name}' if self.model_path else ''))
        self._defaults = app_defaults(spec)
        self._controls = {item.parameter: input_control(item, self._defaults[item.parameter])
                          for item in self.app.inputs}
        self._layout = app_layout(self.app)
        menu = self.menuBar().addMenu('&App')
        edit_action = menu.addAction('Edit layout…')
        edit_action.setToolTip('Arrange the inputs and outputs of this app and save the arrangement into the model '
                               'file')
        edit_action.setEnabled(self.model_path is not None)
        edit_action.triggered.connect(self.edit_layout)
        self._build()
        self.resize(1100, 760)

        bridge.progress.connect(self._on_progress)
        bridge.build_failed.connect(self._on_build_failed)
        bridge.study_finished.connect(self._on_study_finished)
        bridge.study_failed.connect(self._on_study_failed)

    # ---- form ----
    def _build(self):
        """(Re)build the central widget: the flat form without a layout, else the laid-out one."""
        self._inputs, self._value_labels, self._image_labels = {}, {}, {}
        self.run_button = QtWidgets.QPushButton('Run')
        self.run_button.clicked.connect(self.run)
        self.stop_button = QtWidgets.QPushButton('Stop')
        self.stop_button.clicked.connect(self.bridge.stop)
        self.stop_button.setEnabled(False)
        self.status_label = QtWidgets.QLabel('Set the inputs and press Run.')
        self.status_label.setWordWrap(True)
        self.setCentralWidget(self._flat_form() if self._layout is None else self._laid_out_form())

    def _description_widget(self):
        description = QtWidgets.QTextBrowser()
        set_markdown(description.document(), self.app.description)
        description.setMaximumHeight(160)
        return description

    def _flat_form(self):
        """Inputs, Run / Stop and status on the left; values, then images, on the right."""
        inputs_box = QtWidgets.QGroupBox('Inputs')
        inputs_form = QtWidgets.QFormLayout(inputs_box)
        for app_input in self.app.inputs:
            unit = f' [{app_input.unit}]' if app_input.unit else ''
            inputs_form.addRow(input_label(app_input) + unit, self._input_widget(app_input))
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.stop_button)

        left = QtWidgets.QVBoxLayout()
        if self.app.description:
            left.addWidget(self._description_widget())
        left.addWidget(inputs_box)
        left.addLayout(buttons)
        left.addWidget(self.status_label)
        left.addStretch(1)

        outputs_widget = QtWidgets.QWidget()
        outputs_layout = QtWidgets.QVBoxLayout(outputs_widget)
        values_box = QtWidgets.QGroupBox('Values')
        values_form = QtWidgets.QFormLayout(values_box)
        for output in self.app.outputs:
            if output.kind == 'value':
                values_form.addRow(output_label(output), self._value_label(output.name))
        values_box.setVisible(bool(self._value_labels))
        outputs_layout.addWidget(values_box)
        for output in self.app.outputs:
            if output.kind != 'value':
                caption = QtWidgets.QLabel(output_label(output))
                caption.setStyleSheet('font-weight: bold')
                outputs_layout.addWidget(caption)
                outputs_layout.addWidget(self._image_label(output.name))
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
        return central

    def _laid_out_form(self):
        """Run / Stop and status on top, the description, then the layout items and the default area (scrolled)."""
        central = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(central)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.stop_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        layout.addWidget(self.status_label)
        if self.app.description:
            layout.addWidget(self._description_widget())
        content = QtWidgets.QWidget()
        content_layout = QtWidgets.QVBoxLayout(content)
        for node in self._layout.all_items():
            content_layout.addWidget(self._node_widget(node))
        content_layout.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)
        return central

    def _node_widget(self, node):
        """Widget of one parsed layout node (model.app_layout.LayoutNode)."""
        kind = node.kind
        if kind == 'input':
            app_input = next(item for item in self.app.inputs if item.parameter == node.name)
            row = QtWidgets.QWidget()
            row_layout = QtWidgets.QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            unit = f' [{app_input.unit}]' if app_input.unit else ''
            label = QtWidgets.QLabel(input_label(app_input) + unit)
            if app_input.description:
                label.setToolTip(app_input.description)
            row_layout.addWidget(label)
            row_layout.addWidget(self._input_widget(app_input), 1)
            return row
        if kind == 'output':
            output = next(item for item in self.app.outputs if item.name == node.name)
            box = QtWidgets.QWidget()
            if output.kind == 'value':
                box_layout = QtWidgets.QHBoxLayout(box)
                caption = QtWidgets.QLabel(output_label(output) + ':')
                box_layout.addWidget(caption)
                box_layout.addWidget(self._value_label(output.name), 1)
            else:
                box_layout = QtWidgets.QVBoxLayout(box)
                caption = QtWidgets.QLabel(output_label(output))
                caption.setStyleSheet('font-weight: bold')
                box_layout.addWidget(caption)
                box_layout.addWidget(self._image_label(output.name))
            box_layout.setContentsMargins(0, 0, 0, 0)
            return box
        if kind == 'text':
            label = QtWidgets.QLabel(node.text)
            label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            return label
        if kind == 'markdown':
            return _markdown_label(node.text)
        if kind == 'group':
            box = QtWidgets.QGroupBox(node.title)
            self._add_children(QtWidgets.QVBoxLayout(box), node.children)
            return box
        if kind == 'section':
            section = _Section(node.title, node.collapsed)
            self._add_children(section.body_layout, node.children)
            return section
        if kind == 'tabs':
            tabs = QtWidgets.QTabWidget()
            for tab in node.children:
                page = QtWidgets.QWidget()
                page_layout = QtWidgets.QVBoxLayout(page)
                self._add_children(page_layout, tab.children)
                page_layout.addStretch(1)
                tabs.addTab(page, tab.title)
            return tabs
        widget = QtWidgets.QWidget()
        if kind == 'grid':
            grid = QtWidgets.QGridLayout(widget)
            grid.setContentsMargins(0, 0, 0, 0)
            row = column = 0
            for child in node.children:
                if column + child.span > node.columns:
                    row, column = row + 1, 0
                grid.addWidget(self._node_widget(child), row, column, 1, child.span,
                               QtCore.Qt.AlignmentFlag.AlignTop)
                column += child.span
            for index in range(node.columns):
                grid.setColumnStretch(index, 1)
            return widget
        if kind == 'row':
            row_layout = QtWidgets.QHBoxLayout(widget)
            row_layout.setContentsMargins(0, 0, 0, 0)
            for child in node.children:
                row_layout.addWidget(self._node_widget(child), 1, QtCore.Qt.AlignmentFlag.AlignTop)
            return widget
        if kind == 'column':
            column_layout = QtWidgets.QVBoxLayout(widget)
            column_layout.setContentsMargins(0, 0, 0, 0)
            self._add_children(column_layout, node.children)
            return widget
        raise ValueError(f'unknown layout node kind {kind!r} at {node.where}')

    def _add_children(self, layout, children):
        for child in children:
            layout.addWidget(self._node_widget(child))

    def _input_widget(self, app_input):
        """Control of one input (its InputControl kind); registers its value getter in self._inputs."""
        name = app_input.parameter
        default = self._defaults[name]
        control = self._controls[name]
        if control.kind == 'combo':
            widget = QtWidgets.QComboBox()
            for value, label in zip(control.values, control.labels):
                widget.addItem(label or f'{value:.6g}')
            widget.setCurrentIndex(min(range(len(control.values)), key=lambda index: abs(control.values[index]
                                                                                          - default)))
            getter = lambda: control.values[widget.currentIndex()]   # noqa: E731
        elif control.kind == 'checkbox':
            widget = QtWidgets.QCheckBox()
            widget.setChecked(default == 1.0)
            getter = lambda: 1.0 if widget.isChecked() else 0.0   # noqa: E731
        elif control.kind == 'slider':
            low, high, step = float(app_input.min), float(app_input.max), float(app_input.step)
            slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            slider.setRange(0, control.n_steps)
            slider.setValue(min(control.n_steps, max(0, round((default - low) / step))))
            readout = QtWidgets.QLabel()
            readout.setMinimumWidth(80)

            def value_at(index):
                return high if index == control.n_steps else low + index * step
            slider.valueChanged.connect(lambda index: readout.setText(f'{value_at(index):.6g}'))
            readout.setText(f'{value_at(slider.value()):.6g}')
            widget = QtWidgets.QWidget()
            slider_layout = QtWidgets.QHBoxLayout(widget)
            slider_layout.setContentsMargins(0, 0, 0, 0)
            slider_layout.addWidget(slider, 1)
            slider_layout.addWidget(readout)
            getter = lambda: value_at(slider.value())   # noqa: E731
        else:   # number
            widget = QtWidgets.QDoubleSpinBox()
            step = input_step(app_input, default)
            widget.setDecimals(max(0, -math.floor(math.log10(step))) + _DECIMALS if step > 0 else _DECIMALS)
            widget.setRange(float(app_input.min) if app_input.min is not None else -1e300,
                            float(app_input.max) if app_input.max is not None else 1e300)
            widget.setSingleStep(step)
            widget.setValue(default)
            widget.setKeyboardTracking(False)
            getter = widget.value
        if app_input.description:
            widget.setToolTip(app_input.description)
        self._inputs[name] = getter
        return widget

    def _value_label(self, name):
        label = QtWidgets.QLabel('-')
        label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self._value_labels[name] = label
        return label

    def _image_label(self, name):
        image = QtWidgets.QLabel('(not run yet)')
        image.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._image_labels[name] = image
        return image

    # ---- layout editing ----
    def edit_layout(self):
        """App > Edit layout: the LayoutEditor over this app; Save writes the layout into the model file and rebuilds
        the form."""
        if self._running:
            self._set_status('Stop the run before editing the layout.', error=True)
            return
        try:
            editor = LayoutEditor(self.app, self)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, 'Edit layout', error_message(exc))
            return
        if editor.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        spec = self.spec.copy()
        spec.app.layout = editor.layout
        from ..io.model_io import save_model
        try:
            save_model(spec, self.model_path)
        except (OSError, ValueError) as exc:
            QtWidgets.QMessageBox.warning(self, 'Edit layout', f'Could not save {self.model_path}: '
                                                               f'{error_message(exc)}')
            return
        self.spec, self.app = spec, spec.app
        self._layout = app_layout(self.app)
        self._build()
        self._set_status(f'Layout saved into {self.model_path.name}.')

    # ---- running ----
    def run(self):
        """Run the model at the control values (app_run_spec: the sweep is dropped)."""
        if self._running:
            return
        values = {name: getter() for name, getter in self._inputs.items()}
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


class LayoutEditor(QtWidgets.QDialog):
    """App > Edit layout: the layout tree with Up / Down / Into the box above / Out of its box / Remove / Place moves
    (model.app_layout.edit_layout / place_node); every result is parsed again (app_layout) and refused with its
    errors when invalid, so the saved layout is always valid. `layout` holds the layout JSON after Save. ValueError
    when the app's layout (or, without one, its starter layout) does not parse."""

    _UNPLACED = 'unplaced'   # first word of the item data of the default area's entries

    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Edit layout')
        self._app = app
        self._labels = {('input', item.parameter): input_label(item) for item in app.inputs}
        self._labels.update({('output', item.name): output_label(item) for item in app.outputs})
        start = app.layout if app.layout is not None else starter_layout(app)
        self._layout = self._parsed(start)
        self.layout = None

        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderHidden(True)
        actions = QtWidgets.QHBoxLayout()
        for text, tip, slot in (
                ('Up', 'Move the item above the one before it', lambda: self._apply('up')),
                ('Down', 'Move the item below the one after it', lambda: self._apply('down')),
                ('Into box above', 'Move the item to the end of the box (group, section, tabs, row, column or '
                                   'grid) just above it', lambda: self._apply('into')),
                ('Out of box', 'Move the item out of its box, right after the box', lambda: self._apply('out')),
                ('Remove', 'Take the item out of the layout: an input or output then shows under "not placed", a '
                           'text is dropped, a box is replaced by its items', lambda: self._apply('remove')),
                ('Place', 'Put the chosen input or output that is not placed at the end of the layout',
                 self._place)):
            button = QtWidgets.QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            actions.addWidget(button)
        self.message = QtWidgets.QLabel('Choose an item, then move it.')
        self.message.setWordWrap(True)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Save
                                             | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.tree, 1)
        layout.addLayout(actions)
        layout.addWidget(self.message)
        layout.addWidget(buttons)
        self.resize(560, 620)
        self._populate(None)

    def _parsed(self, layout):
        """The AppLayout of the app with this layout JSON (ValueError listing its errors)."""
        return app_layout(dataclasses.replace(self._app, layout=layout))

    def _node_text(self, node) -> str:
        kind = node.kind
        if kind in ('input', 'output'):
            text = f'{kind.capitalize()}: {self._labels[kind, node.name]}'
        elif kind in ('text', 'markdown'):
            first = node.text.strip().splitlines()[0]
            short = first if len(first) <= _TREE_TEXT_CHARS else first[:_TREE_TEXT_CHARS] + '…'
            text = f'{kind.capitalize()}: {short}'
        elif kind == 'grid':
            text = f'Grid ({node.columns} columns)'
        elif kind == TAB:
            text = f'Tab: {node.title}'
        elif kind in ('group', 'section'):
            text = f'{kind.capitalize()}: {node.title}' + (' (starts closed)' if node.collapsed else '')
        else:
            text = kind.capitalize()
        return text + (f'  [spans {node.span} columns]' if node.span != 1 else '')

    def _populate(self, select):
        """Fill the tree from self._layout; select: the address (or unplaced entry) to select."""
        self.tree.clear()
        chosen = None

        def add(parent, node, address):
            nonlocal chosen
            item = QtWidgets.QTreeWidgetItem(parent, [self._node_text(node)])
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, ' '.join(map(str, address)))
            if address == select:
                chosen = item
            for index, child in enumerate(node.children):
                add(item, child, address + (index,))
        for index, node in enumerate(self._layout.items):
            add(self.tree, node, (index,))
        unplaced = [('input', name) for name in self._layout.unplaced_inputs]
        unplaced += [('output', name) for name in self._layout.unplaced_outputs]
        if unplaced:
            area = QtWidgets.QTreeWidgetItem(self.tree, [f'Not placed (shown in the {DEFAULT_AREA})'])
            area.setFlags(area.flags() & ~QtCore.Qt.ItemFlag.ItemIsSelectable)
            for kind, name in unplaced:
                item = QtWidgets.QTreeWidgetItem(area, [f'{kind.capitalize()}: {self._labels[kind, name]}'])
                item.setData(0, QtCore.Qt.ItemDataRole.UserRole, f'{self._UNPLACED} {kind} {name}')
        self.tree.expandAll()
        if chosen is not None:
            self.tree.setCurrentItem(chosen)

    def _selected(self):
        item = self.tree.currentItem()
        """Address tuple of the chosen layout item, (_UNPLACED, kind, name) of a not placed one, else None (item data
        is text: '0 2 1' / 'unplaced input V_frac'; names are identifiers)."""
        text = None if item is None else item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if not text:
            return None
        parts = str(text).split(' ')
        return tuple(parts) if parts[0] == self._UNPLACED else tuple(int(part) for part in parts)

    def _apply(self, operation):
        address = self._selected()
        if not address or address[0] == self._UNPLACED:
            self._show('Choose an item of the layout first (use Place for one that is not placed).', error=True)
            return
        try:
            moved = node_at(self._layout.items, address)
            items, new_address = edit_layout(self._layout.items, address, operation)
            self._layout = self._parsed(layout_json(items))
        except ValueError as exc:
            self._show(f'Not possible: {error_message(exc)}', error=True)
            return
        self._populate(new_address)
        self._show(f'{self._node_text(moved)}: done.')

    def _place(self):
        entry = self._selected()
        if not entry or entry[0] != self._UNPLACED:
            self._show('Choose an input or output under "Not placed" first.', error=True)
            return
        _, kind, name = entry
        try:
            items, new_address = place_node(self._layout.items, kind, name)
            self._layout = self._parsed(layout_json(items))
        except ValueError as exc:
            self._show(f'Not possible: {error_message(exc)}', error=True)
            return
        self._populate(new_address)
        self._show(f'{kind.capitalize()} {self._labels[kind, name]} placed at the end.')

    def _show(self, text, error=False):
        self.message.setText(text)
        self.message.setStyleSheet('color: #a00' if error else '')

    def _save(self):
        self.layout = layout_json(self._layout.items)
        self.accept()


def run_app_window(model_path, bridge):
    """The AppWindow of a model file (ValueError / OSError when it cannot be read, declares no app or has an invalid
    layout or input control)."""
    from ..io.model_io import load_model
    spec = load_model(model_path)
    return AppWindow(spec, bridge, model_path)
