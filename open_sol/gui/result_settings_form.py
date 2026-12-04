"""Result settings nodes (derived values, analytic and derived curves, derived plots) and the Results node: their
forms (a SettingsPanel mixin) and texts (GUI thread, CPU only)."""
from functools import partial

from PySide6 import QtCore, QtWidgets

from ..app_state.result_settings import (
    ANALYTIC_CURVES_INTRO, COMPUTED_RESULTS_INTRO, CURVE_FIELD_TIP, CURVE_INTERFACE_TIP as _CURVE_INTERFACE_TIP,
    CURVE_PROJECTION_CHOICES as _CURVE_PROJECTION_CHOICES, CURVE_PROJECTION_TIP as _CURVE_PROJECTION_TIP,
    CURVE_REBUILDING, CURVE_SAMPLING_CHOICES as _CURVE_SAMPLING_CHOICES, CURVE_SAMPLING_TIP as _CURVE_SAMPLING_TIP,
    CURVE_TARGET_TIP, DERIVED_CURVE_INPUTS_TIP as _DERIVED_CURVE_INPUTS_TIP, DERIVED_CURVE_PARAMS as _DERIVED_CURVE_PARAMS,
    DERIVED_CURVE_REBUILDING, DERIVED_CURVE_REFERENCE as _DERIVED_CURVE_REFERENCE,
    DERIVED_CURVE_TOLERANCE as _DERIVED_CURVE_TOLERANCE, DERIVED_CURVES_INTRO, DERIVED_EVALUATION_MESH_TEXT,
    DERIVED_INTERFACE_TIP as _DERIVED_INTERFACE_TIP, DERIVED_POINT_TIP as _DERIVED_POINT_TIP, DERIVED_REBUILDING,
    DERIVED_SELECTION_TITLE, DERIVED_SOURCE_TIP, DERIVED_VALUES_INTRO, RESULTS_INTRO, curve_attribute_edit, curve_form,
    curve_target_edit, curve_values, derived_attribute_edit, derived_curve_attribute_edit, derived_curve_hint,
    derived_curve_names, derived_curve_reference_values, derived_curve_values, derived_form, derived_interface_edit,
    derived_plot_text, derived_source_edit, derived_values)
from ..model.analytic import CURVE_FUNCTION_ARITY, DERIVED_CURVE_VARIABLES
from .forms import CurveInputsEdit, ParamForm, SelectionPicker, ValueComboBox, hint_label, rich_tooltip, tip_label
from .helpers import evaluation_mesh, mesh_badge_html
from .model_tree import RESULT_SETTING_ADDERS, RESULT_SETTINGS_TIPS
from .settings_widgets import _button_row, _form_layout, _group, _on_click, _slot


class ResultsFormMixin:
    """SettingsPanel part of the result settings forms and the Results node (uses the panel's _document, _commit,
    _document_op, _refreshers, _context, _add_name_row and show_results_requested)."""

    def _build_results_root(self, path, layout):
        layout.addWidget(hint_label(RESULTS_INTRO))
        buttons = []
        for kind, (label, method) in RESULT_SETTING_ADDERS.items():
            add_button = QtWidgets.QPushButton(label)
            add_button.setToolTip(rich_tooltip(RESULT_SETTINGS_TIPS[kind]))
            _on_click(add_button, partial(self._document_op, getattr(self._document, method), label))
            buttons.append(add_button)
        layout.addLayout(_button_row(*buttons))

    def _build_derived_values_root(self, path, layout):
        layout.addWidget(hint_label(DERIVED_VALUES_INTRO))
        self._add_adder_row(layout, 'derived_value')

    def _build_analytic_curves_root(self, path, layout):
        layout.addWidget(hint_label(ANALYTIC_CURVES_INTRO))
        self._add_adder_row(layout, 'analytic_curve')

    def _build_derived_curves_root(self, path, layout):
        layout.addWidget(hint_label(DERIVED_CURVES_INTRO))
        self._add_adder_row(layout, 'derived_curve')

    def _build_derived_plot(self, path, layout):
        plot = path[1]
        form = _form_layout(layout)
        self._add_name_row(form, path)
        layout.addWidget(hint_label(derived_plot_text(self._document.spec, plot)))
        self._add_button_row(layout, 'Add derived curve to this plot',
                             partial(self._document.add_derived_curve, plot),
                             RESULT_SETTINGS_TIPS['derived_curve_to_plot'])

    def _add_adder_row(self, layout, kind):
        """_add_button_row of one result-setting adder (RESULT_SETTING_ADDERS kind)."""
        label, method = RESULT_SETTING_ADDERS[kind]
        self._add_button_row(layout, label, getattr(self._document, method), RESULT_SETTINGS_TIPS[kind])

    def _add_button_row(self, layout, label, operation, tip=''):
        """Row with one button running a document operation (refused edits reported); tip: its tooltip."""
        button = QtWidgets.QPushButton(label)
        if tip:
            button.setToolTip(rich_tooltip(tip))
        _on_click(button, partial(self._document_op, operation, label))
        layout.addLayout(_button_row(button))

    def _build_computed_results(self, path, layout):
        layout.addWidget(hint_label(COMPUTED_RESULTS_INTRO))
        show_button = QtWidgets.QPushButton('Show results')
        _on_click(show_button, self.show_results_requested.emit)
        layout.addLayout(_button_row(show_button))

    def _build_derived(self, path, layout):
        name = path[1]
        spec = self._document.spec
        derived = spec.derived_value(name)
        described = derived_form(self._document, name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        source_combo = ValueComboBox(described['source_entries'], derived.source, DERIVED_SOURCE_TIP)
        source_combo.value_committed.connect(partial(self._set_derived_source, name))
        form.addRow('Source', source_combo)
        if described['interface_entries'] is not None:
            interface_combo = ValueComboBox(described['interface_entries'], described['interface'],
                                            _DERIVED_INTERFACE_TIP)
            interface_combo.value_committed.connect(partial(self._set_derived_interface, name))
            form.addRow(tip_label('Interface', _DERIVED_INTERFACE_TIP), interface_combo)
        if described['point_entries'] is not None:
            point_combo = ValueComboBox(described['point_entries'], derived.point, _DERIVED_POINT_TIP)
            point_combo.value_committed.connect(_slot(self._set_derived_attribute, name, 'point'))
            form.addRow(tip_label('Point', _DERIVED_POINT_TIP), point_combo)
        ctx = self._context(expression_names=described['expression_names'])
        values_form = ParamForm(described['params'], self._derived_values(name), ctx,
                                partial(self._set_derived_attribute, name))
        layout.addWidget(_group('Value', values_form))
        self._refreshers.append(lambda: values_form.refresh(self._derived_values(name)))
        if described['hint']:
            layout.addWidget(hint_label(described['hint']))
        if described['earlier']:
            layout.addWidget(hint_label(described['earlier']))
        if described['evaluation_mesh'] is not None:
            mesh_label = hint_label('')
            mesh_label.setTextFormat(QtCore.Qt.TextFormat.RichText)

            def refresh_mesh():
                current = self._document.spec
                mesh_name = evaluation_mesh(current, self._registry, current.derived_value(name).expression)
                mesh_label.setText(mesh_badge_html(current, mesh_name, DERIVED_EVALUATION_MESH_TEXT))
            refresh_mesh()
            self._refreshers.append(refresh_mesh)
            layout.addWidget(mesh_label)
        if described['selection_shown']:
            picker = SelectionPicker(spec, 'domain', derived.selection,
                                     _slot(self._set_derived_attribute, name, 'selection'))
            layout.addWidget(_group(DERIVED_SELECTION_TITLE, picker))
            self._refreshers.append(lambda: picker.set_selected(self._document.spec.derived_value(name).selection))

    def _build_curve(self, path, layout):
        name = path[1]
        spec = self._document.spec
        curve = spec.analytic_curve(name)
        described = curve_form(self._document, name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        target_combo = ValueComboBox(described['target_entries'], curve.target, CURVE_TARGET_TIP)
        target_combo.value_committed.connect(partial(self._set_curve_target, name))
        form.addRow('Target', target_combo)
        if described['field_entries'] is not None:
            field_combo = ValueComboBox(described['field_entries'], curve.field, CURVE_FIELD_TIP)
            field_combo.value_committed.connect(_slot(self._set_curve_attribute, name, 'field'))
            form.addRow('Field', field_combo)
            self._refreshers.append(lambda: field_combo.set_value(self._document.spec.analytic_curve(name).field))
        if described['sampling_shown']:
            sampling_combo = ValueComboBox(_CURVE_SAMPLING_CHOICES, curve.sampling, _CURVE_SAMPLING_TIP)
            sampling_combo.value_committed.connect(_slot(self._set_curve_attribute, name, 'sampling'))
            form.addRow(tip_label('Sampling', _CURVE_SAMPLING_TIP), sampling_combo)
            self._refreshers.append(lambda: sampling_combo.set_value(
                self._document.spec.analytic_curve(name).sampling))
        if described['interface_entries'] is not None:
            interface_combo = ValueComboBox(described['interface_entries'], curve.interface, _CURVE_INTERFACE_TIP)
            interface_combo.value_committed.connect(_slot(self._set_curve_attribute, name, 'interface'))
            form.addRow(tip_label('Interface', _CURVE_INTERFACE_TIP), interface_combo)
            self._refreshers.append(lambda: interface_combo.set_value(
                self._document.spec.analytic_curve(name).interface))
            projection_combo = ValueComboBox(_CURVE_PROJECTION_CHOICES, curve.projection, _CURVE_PROJECTION_TIP)
            projection_combo.value_committed.connect(_slot(self._set_curve_attribute, name, 'projection'))
            form.addRow(tip_label('Projection', _CURVE_PROJECTION_TIP), projection_combo)
            self._refreshers.append(lambda: projection_combo.set_value(
                self._document.spec.analytic_curve(name).projection))
        ctx = self._context(expression_names=described['expression_names'])
        values_form = ParamForm(described['params'], self._curve_values(name), ctx,
                                partial(self._set_curve_attribute, name))
        layout.addWidget(_group('Curve', values_form))
        self._refreshers.append(lambda: values_form.refresh(self._curve_values(name)))
        if described['hint']:
            layout.addWidget(hint_label(described['hint']))

    def _build_derived_curve(self, path, layout):
        name = path[1]
        curve = self._document.spec.derived_curve(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        inputs_edit = CurveInputsEdit(curve.inputs, _DERIVED_CURVE_INPUTS_TIP)
        inputs_edit.value_committed.connect(_slot(self._set_derived_curve_attribute, name, 'inputs'))
        form.addRow(tip_label('Inputs', _DERIVED_CURVE_INPUTS_TIP), inputs_edit)
        self._refreshers.append(lambda: inputs_edit.set_value(self._document.spec.derived_curve(name).inputs))
        ctx = self._context(expression_names=derived_curve_names(self._document.spec, name),
                            functions=CURVE_FUNCTION_ARITY)   # gradient / cumtrapz: derived-curve expressions only
        values_form = ParamForm(_DERIVED_CURVE_PARAMS, self._derived_curve_values(name), ctx,
                                partial(self._set_derived_curve_attribute, name))
        layout.addWidget(_group('Curve', values_form))
        self._refreshers.append(lambda: values_form.refresh(self._derived_curve_values(name)))
        reference_form = ParamForm((_DERIVED_CURVE_REFERENCE, _DERIVED_CURVE_TOLERANCE),
                                   self._derived_curve_reference_values(name),
                                   self._context(expression_names=frozenset(DERIVED_CURVE_VARIABLES)),
                                   partial(self._set_derived_curve_attribute, name))
        layout.addWidget(_group('Reference', reference_form))
        self._refreshers.append(lambda: reference_form.refresh(self._derived_curve_reference_values(name)))
        layout.addWidget(hint_label(derived_curve_hint(self._document)))

    def _derived_values(self, name):
        return derived_values(self._document.spec, name)

    def _curve_values(self, name):
        return curve_values(self._document.spec, name)

    def _derived_curve_values(self, name):
        return derived_curve_values(self._document.spec, name)

    def _derived_curve_reference_values(self, name):
        return derived_curve_reference_values(self._document.spec, name)

    def _set_derived_attribute(self, name, attribute, value):
        """Set one field; operation / degree edits rebuild (the fitted-quantity choices follow them)."""
        self._commit('results', derived_attribute_edit(name, attribute, value), f'Set {name} {attribute}',
                     rebuild=attribute in DERIVED_REBUILDING)

    def _set_derived_interface(self, name, interface):
        self._commit('results', derived_interface_edit(name, interface), f'Set {name} interface', rebuild=True)

    def _set_derived_source(self, name, source):
        self._commit('results', derived_source_edit(name, source), f'Set {name} source', rebuild=True)

    def _set_curve_attribute(self, name, attribute, value):
        self._commit('results', curve_attribute_edit(name, attribute, value), f'Set {name} {attribute}',
                     rebuild=attribute in CURVE_REBUILDING)

    def _set_derived_curve_attribute(self, name, attribute, value):
        self._commit('results', derived_curve_attribute_edit(name, attribute, value), f'Set {name} {attribute}',
                     rebuild=attribute in DERIVED_CURVE_REBUILDING)

    def _set_curve_target(self, name, target):
        """Retarget an analytic curve; 'line' gets a default line and field when it has none, others clear them."""
        self._commit('results', curve_target_edit(self._document, name, target), f'Set {name} target', rebuild=True)
