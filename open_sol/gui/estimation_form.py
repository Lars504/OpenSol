"""Parameter estimation node (StudySpec.estimation): the study form's group, the node's form (a SettingsPanel mixin),
its editors and texts (GUI thread, CPU only)."""
from functools import partial

from PySide6 import QtCore, QtWidgets

from ..app_state.estimation import (  # noqa: F401 (ESTIMATION_METHOD_LABELS re-exported)
    CURVE_SIGMA as _CURVE_SIGMA, CURVES_TIP as _CURVES_TIP, DATA_FILE_SUFFIXES, DATA_TIP as _DATA_TIP,
    EDIT_ESTIMATION_TIP, ESTIMATION_FORM_INTRO, ESTIMATION_INTRO as _INTRO, ESTIMATION_METHOD_LABELS, ESTIMATION_TIP,
    INITIAL as _INITIAL, LOAD_DATA_TIP, LOWER as _LOWER, MAX_ESTIMATION_RUNS, NO_CURVE_SOURCE_HINT,
    NO_DERIVED_VALUE_HINT, PARAMETER_NAME_TIP as _PARAMETER_NAME_TIP, PARAMETERS_TIP as _PARAMETERS_TIP,
    REMOVE_ESTIMATION_TIP, ESTIMATION_REBUILDING_SETTINGS, SETTING_ROWS as _SETTING_ROWS, SOURCE_TIP as _SOURCE_TIP,
    TARGET_NAME_TIP as _TARGET_NAME_TIP, TARGET_SIGMA as _TARGET_SIGMA, TARGET_VALUE as _TARGET_VALUE,
    TARGETS_TIP as _TARGETS_TIP, UPPER as _UPPER, add_estimation_item_edit, curve_data_edit, curve_sigma_state,
    curve_source_entries, estimation_blocker, estimation_entries as _items, estimation_item, estimation_overview_text,
    estimation_setting_edit, estimation_setting_rows, estimation_toggle, estimation_value_edit, initial_placeholder,
    measured_data_info, measured_data_text, parse_measured_data, read_measured_data, remove_estimation_item_edit,
    study_estimation)
from ..model.estimation import ESTIMATION_METHODS, curve_source_problem
from .document import ESTIMATION_NODE
from .forms import (CommitLineEdit, CommitTextEdit, ExpressionEdit, IntSpinBox, NumberEdit, ValueComboBox,
                    growing_form, hint_label, mark_invalid, param_row_label, rich_tooltip, tip_label)
from .helpers import remember_directory, start_directory


# ---- editors ----
class MeasuredDataEdit(CommitTextEdit):
    """Measured samples of a curve, one 'x, y' or 'x, y, sigma' line each; commits (x, y, sigma list or None)."""

    def __init__(self, value, help_text='', parent=None):
        super().__init__(measured_data_text(*value), 'x, y  or  x, y, sigma  (one sample per line)', visible_lines=6,
                         parent=parent)
        self._help = help_text
        self.textChanged.connect(self.refresh_check)
        self.refresh_check()

    def refresh_check(self):
        value, problem = self._parse(self.toPlainText())
        info = measured_data_info(value) if value is not None else ''
        mark_invalid(self, problem)
        self.setToolTip(rich_tooltip(self._help, problem or info))

    def _text_from_value(self, value):
        return measured_data_text(*value)

    def _parse(self, text):
        return parse_measured_data(text)


class CurveSourceEdit(CommitLineEdit):
    """Source of a measured curve (a derived curve name or 'physics.feature:sample') with completion over entries;
    an unknown source is outlined in red but still committed (validation names it)."""

    def __init__(self, source, document, entries, help_text='', parent=None):
        super().__init__(source if isinstance(source, str) else '', parent)
        self._document = document
        self._help = help_text
        self.setPlaceholderText('derived curve or physics.feature:sample')
        completer = QtWidgets.QCompleter([value for value, _ in entries], self)
        completer.setCaseSensitivity(QtCore.Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(QtCore.Qt.MatchFlag.MatchContains)
        self.setCompleter(completer)
        self.refresh_check()

    def _parse(self, text):
        stripped = text.strip()
        return stripped, (None if stripped else 'a source is required')

    def _check(self, text):
        value, problem = self._parse(text)
        if problem is None:
            problem = curve_source_problem(self._document.spec, value) or None
        return problem, ''


def _with_button(editor, text, callback, tip=''):
    """Row widget: editor, then a tool button calling callback()."""
    row = QtWidgets.QWidget()
    row_layout = QtWidgets.QHBoxLayout(row)
    row_layout.setContentsMargins(0, 0, 0, 0)
    row_layout.addWidget(editor, 1)
    button = QtWidgets.QToolButton()
    button.setText(text)
    if tip:
        button.setToolTip(rich_tooltip(tip))
    button.clicked.connect(lambda _checked=False: callback())
    row_layout.addWidget(button)
    return row


def _separator():
    line = QtWidgets.QFrame()
    line.setFrameShape(QtWidgets.QFrame.Shape.HLine)
    line.setFrameShadow(QtWidgets.QFrame.Shadow.Sunken)
    return line


# ---- SettingsPanel part ----
class EstimationFormMixin:
    """SettingsPanel part of StudySpec.estimation: the study form's 'Parameter estimation' group and the form of
    ESTIMATION_NODE (uses the panel's _document, _commit, _refreshers, _context and _report)."""

    def _add_estimation_group(self, layout, spec):
        """Study form group: checkable like Parameter sweep; on, an overview and a button to the estimation node."""
        estimation = spec.study.estimation
        box = QtWidgets.QGroupBox('Parameter estimation')
        box.setCheckable(True)
        box.setChecked(estimation is not None)
        box.setToolTip(rich_tooltip(ESTIMATION_TIP))
        box.clicked.connect(self._set_estimation_enabled)
        form = growing_form(box)
        layout.addWidget(box)
        if estimation is None:
            hint = hint_label('')

            def refresh_blocker():
                if self._document.spec.study.estimation is not None:   # switched on elsewhere (tree): rebuild
                    raise KeyError('the study has a parameter estimation now')
                blocker = estimation_blocker(self._document.spec)
                hint.setText(_INTRO + (f' {blocker}' if blocker else ''))
                box.setEnabled(not blocker)
            refresh_blocker()
            self._refreshers.append(refresh_blocker)
            form.addRow(hint)
            return
        overview = hint_label(estimation_overview_text(estimation))
        self._refreshers.append(lambda: overview.setText(estimation_overview_text(
            study_estimation(self._document.spec))))
        edit_button = QtWidgets.QPushButton('Edit parameter estimation')
        edit_button.setToolTip(EDIT_ESTIMATION_TIP)
        edit_button.clicked.connect(lambda _checked=False: self._document.select(ESTIMATION_NODE))
        form.addRow(overview)
        form.addRow(edit_button)

    def _build_estimation(self, path, layout):
        """Form of ESTIMATION_NODE: estimated parameters, measured values, measured curves, search settings."""
        spec = self._document.spec
        estimation = study_estimation(spec)
        layout.addWidget(hint_label(ESTIMATION_FORM_INTRO))
        ctx = self._context()
        self._add_estimated_parameters(layout, spec, estimation, ctx)
        self._add_estimation_targets(layout, spec, estimation, ctx)
        self._add_estimation_curves(layout, estimation, ctx)
        self._add_estimation_settings(layout, estimation)
        remove_button = QtWidgets.QPushButton('Remove parameter estimation')
        remove_button.setToolTip(REMOVE_ESTIMATION_TIP)
        remove_button.clicked.connect(lambda _checked=False: self._set_estimation_enabled(False))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(remove_button)
        row.addStretch(1)
        layout.addLayout(row)
        return False

    def _add_estimated_parameters(self, layout, spec, estimation, ctx):
        box = QtWidgets.QGroupBox('Estimated parameters')
        box.setToolTip(rich_tooltip(_PARAMETERS_TIP))
        form = growing_form(box)
        names = [parameter.name for parameter in spec.parameters]
        for index, item in enumerate(_items(estimation, 'parameters')):
            if index:
                form.addRow(_separator())
            name_combo = ValueComboBox([(name, name) for name in names], item.name, _PARAMETER_NAME_TIP)
            name_combo.value_committed.connect(partial(self._set_estimation_value, 'parameters', index, 'name'))
            form.addRow(tip_label(f'Parameter {index + 1}', _PARAMETER_NAME_TIP),
                        _with_button(name_combo, 'Remove', partial(self._remove_estimation_item, 'parameters', index),
                                     'Stop estimating this parameter'))
            editors = []
            for param in (_INITIAL, _LOWER, _UPPER):
                editor = ExpressionEdit(param, getattr(item, param.name), ctx)
                editor.value_committed.connect(partial(self._set_estimation_value, 'parameters', index, param.name))
                form.addRow(param_row_label(param), editor)
                editors.append((param.name, editor))
            initial_edit = editors[0][1]
            for name, editor in editors[1:]:
                editor.setPlaceholderText('no bound')

            def refresh(index=index, name_combo=name_combo, editors=editors, initial_edit=initial_edit):
                current = estimation_item(self._document.spec, 'parameters', index)
                name_combo.set_value(current.name)
                name_combo.refresh_check()
                for attribute, editor in editors:
                    editor.set_value(getattr(current, attribute))
                    editor.refresh_check()
                initial_edit.setPlaceholderText(initial_placeholder(ctx.parameters, current.name))
            refresh()
            self._refreshers.append(refresh)
        add_button = QtWidgets.QPushButton('Add parameter')
        add_button.setToolTip('Estimate one more model parameter')
        add_button.setEnabled(len(_items(estimation, 'parameters')) < len(names))
        add_button.clicked.connect(lambda _checked=False: self._add_estimation_item('parameters'))
        form.addRow(add_button)
        layout.addWidget(box)

    def _add_estimation_targets(self, layout, spec, estimation, ctx):
        box = QtWidgets.QGroupBox('Measured values')
        box.setToolTip(rich_tooltip(_TARGETS_TIP))
        form = growing_form(box)
        entries = [(derived.name, derived.name) for derived in spec.derived_values]
        for index, item in enumerate(_items(estimation, 'targets')):
            if index:
                form.addRow(_separator())
            derived_combo = ValueComboBox(entries, item.derived, _TARGET_NAME_TIP)
            derived_combo.value_committed.connect(partial(self._set_estimation_value, 'targets', index, 'derived'))
            form.addRow(tip_label(f'Derived value {index + 1}', _TARGET_NAME_TIP),
                        _with_button(derived_combo, 'Remove', partial(self._remove_estimation_item, 'targets', index),
                                     'Remove this measured value'))
            editors = []
            for param in (_TARGET_VALUE, _TARGET_SIGMA):
                editor = ExpressionEdit(param, getattr(item, param.name), ctx)
                editor.value_committed.connect(partial(self._set_estimation_value, 'targets', index, param.name))
                form.addRow(param_row_label(param), editor)
                editors.append((param.name, editor))
            editors[1][1].setPlaceholderText('|measured value| (relative misfit)')

            def refresh(index=index, derived_combo=derived_combo, editors=editors):
                current = estimation_item(self._document.spec, 'targets', index)
                derived_combo.set_value(current.derived)
                derived_combo.refresh_check()
                for attribute, editor in editors:
                    editor.set_value(getattr(current, attribute))
                    editor.refresh_check()
            self._refreshers.append(refresh)
        if not entries:
            form.addRow(hint_label(NO_DERIVED_VALUE_HINT))
        add_button = QtWidgets.QPushButton('Add measured value')
        add_button.setToolTip('Compare one more derived value with a measured value')
        add_button.setEnabled(bool(entries))
        add_button.clicked.connect(lambda _checked=False: self._add_estimation_item('targets'))
        form.addRow(add_button)
        layout.addWidget(box)

    def _add_estimation_curves(self, layout, estimation, ctx):
        box = QtWidgets.QGroupBox('Measured curves')
        box.setToolTip(rich_tooltip(_CURVES_TIP))
        form = growing_form(box)
        entries = curve_source_entries(self._document)
        for index, item in enumerate(_items(estimation, 'curves')):
            if index:
                form.addRow(_separator())
            source_edit = CurveSourceEdit(item.source, self._document, entries, _SOURCE_TIP)
            source_edit.value_committed.connect(partial(self._set_estimation_value, 'curves', index, 'source'))
            form.addRow(tip_label(f'Model curve {index + 1}', _SOURCE_TIP),
                        _with_button(source_edit, 'Remove', partial(self._remove_estimation_item, 'curves', index),
                                     'Remove this measured curve'))
            data_edit = MeasuredDataEdit((item.x, item.y, item.sigma), _DATA_TIP)
            data_edit.value_committed.connect(partial(self._set_estimation_curve_data, index))
            load_button = QtWidgets.QPushButton('Load…')
            load_button.setToolTip(rich_tooltip(LOAD_DATA_TIP))
            load_button.clicked.connect(lambda _checked=False, index=index: self._load_estimation_curve_data(index))
            data_widget = QtWidgets.QWidget()
            data_layout = QtWidgets.QVBoxLayout(data_widget)
            data_layout.setContentsMargins(0, 0, 0, 0)
            data_layout.addWidget(data_edit)
            data_layout.addWidget(load_button, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
            form.addRow(tip_label('Measured data', _DATA_TIP), data_widget)
            sigma_edit = ExpressionEdit(_CURVE_SIGMA, None if isinstance(item.sigma, list) else item.sigma, ctx)
            sigma_edit.value_committed.connect(partial(self._set_estimation_value, 'curves', index, 'sigma'))
            form.addRow(param_row_label(_CURVE_SIGMA), sigma_edit)

            def refresh(index=index, source_edit=source_edit, data_edit=data_edit, sigma_edit=sigma_edit):
                current = estimation_item(self._document.spec, 'curves', index)
                source_edit.set_value(current.source)
                source_edit.refresh_check()
                data_edit.set_value((current.x, current.y, current.sigma))
                value, enabled, placeholder = curve_sigma_state(current)
                sigma_edit.set_value(value)
                sigma_edit.setEnabled(enabled)
                sigma_edit.setPlaceholderText(placeholder)
                sigma_edit.refresh_check()
            refresh()
            self._refreshers.append(refresh)
        if not entries:
            form.addRow(hint_label(NO_CURVE_SOURCE_HINT))
        add_button = QtWidgets.QPushButton('Add measured curve')
        add_button.setToolTip('Compare one more result or derived curve with measured samples')
        add_button.clicked.connect(lambda _checked=False: self._add_estimation_item('curves'))
        form.addRow(add_button)
        layout.addWidget(box)

    def _add_estimation_settings(self, layout, estimation):
        box = QtWidgets.QGroupBox('Search')
        form = growing_form(box)

        def tip(attribute):
            return _SETTING_ROWS[attribute][1]

        method_combo = ValueComboBox([(method, ESTIMATION_METHOD_LABELS.get(method, method))
                                      for method in ESTIMATION_METHODS], estimation.method, tip('method'))
        runs_spin = IntSpinBox(1, MAX_ESTIMATION_RUNS, estimation.max_evaluations, help_text=tip('max_evaluations'))
        # Nelder-Mead takes no derivatives: no step row (a method edit rebuilds)
        step_edit = (NumberEdit(estimation.diff_step, tip('diff_step'))
                     if 'diff_step' in estimation_setting_rows(estimation) else None)
        tolerance_edit = NumberEdit(estimation.tolerance, tip('tolerance'))
        for attribute, editor in (('method', method_combo), ('max_evaluations', runs_spin), ('diff_step', step_edit),
                                  ('tolerance', tolerance_edit)):
            if editor is None:
                continue
            editor.value_committed.connect(partial(self._set_estimation_setting, attribute))
            form.addRow(tip_label(_SETTING_ROWS[attribute][0], tip(attribute)), editor)

        def refresh():
            current = study_estimation(self._document.spec)
            method_combo.set_value(current.method)
            method_combo.refresh_check()
            runs_spin.refresh_value(current.max_evaluations)
            for editor, value in ((step_edit, current.diff_step), (tolerance_edit, current.tolerance)):
                if editor is not None:
                    editor.set_value(value)
                    editor.refresh_check()
        self._refreshers.append(refresh)
        layout.addWidget(box)

    # ---- edits ----
    def _set_estimation_enabled(self, checked):
        if self._commit('study', estimation_toggle(checked), 'Parameter estimation', rebuild=True) and checked:
            self._document.select(ESTIMATION_NODE)

    def _set_estimation_setting(self, attribute, value):
        apply, label = estimation_setting_edit(attribute, value)
        self._commit('study', apply, label, rebuild=attribute in ESTIMATION_REBUILDING_SETTINGS)

    def _set_estimation_value(self, kind, index, attribute, value):
        self._commit('study', *estimation_value_edit(kind, index, attribute, value))

    def _set_estimation_curve_data(self, index, value):
        """Store measured samples (x, y, sigma list or None)."""
        self._commit('study', *curve_data_edit(index, value))

    def _load_estimation_curve_data(self, index):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Load measured data', start_directory(self._document),
                                                        'Data files ({});;All files (*)'.format(
                                                            ' '.join(f'*{suffix}' for suffix in DATA_FILE_SUFFIXES)))
        if not path:
            return
        remember_directory(path)
        try:
            value = read_measured_data(path)
        except (OSError, ValueError) as exc:
            self._report(f'Load measured data: {exc}')
            return
        self._set_estimation_curve_data(index, value)

    def _add_estimation_item(self, kind):
        self._commit('study', *add_estimation_item_edit(self._document, kind), rebuild=True)

    def _remove_estimation_item(self, kind, index):
        self._commit('study', *remove_estimation_item_edit(kind, index), rebuild=True)
