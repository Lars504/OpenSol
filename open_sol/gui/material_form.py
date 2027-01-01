"""Material nodes: the Materials root and the material form (a SettingsPanel mixin) with its property, frequency
dependence (dispersion poles) and crystal data editors and texts (GUI thread, CPU only)."""
from functools import partial

from PySide6 import QtCore, QtWidgets

from .. import materials as material_library
from ..app_state.material_form import (
    CRYSTAL_ANGLES_TIP as _CRYSTAL_ANGLES_TIP, CRYSTAL_ANGLE_TIPS as _CRYSTAL_ANGLE_TIPS, CRYSTAL_CUTS as _CRYSTAL_CUTS,
    CRYSTAL_CUT_TIP as _CRYSTAL_CUT_TIP, CRYSTAL_ENTRIES, CRYSTAL_ITEM_TIPS, CRYSTAL_NAME_TIP as _CRYSTAL_NAME_TIP,
    CRYSTAL_PLANE_ENTRIES, CRYSTAL_PLANE_TIP as _CRYSTAL_PLANE_TIP, CRYSTAL_TIP as _CRYSTAL_TIP, CRYSTAL_TITLE,
    DISPERSION_TITLE, INHERIT_POLES_LABEL, INHERIT_POLES_TIP as _INHERIT_POLES_TIP,
    INHERIT_WITH_CRYSTAL_TIP as _INHERIT_WITH_CRYSTAL_TIP, LIBRARY_TIP, MATERIALS_INTRO,
    NO_CRYSTAL_TEXT as _NO_CRYSTAL_TEXT, NO_POLES_TEXT as _NO_POLES_TEXT, POLE_MODEL_ENTRIES as _POLE_MODEL_ENTRIES,
    POLE_MODEL_TIP as _POLE_MODEL_TIP, PROPERTIES_HINT, UNKNOWN_PROPERTY_PARAM, add_crystal_edit, add_pole_edit,
    crystal_angle_edit, crystal_angles as _crystal_angles, crystal_cut as _crystal_cut, crystal_cut_edit,
    crystal_entry_at as _crystal_entry_at, crystal_group_shown, crystal_summary as _crystal_summary,
    crystal_value_edit, dispersion_group_shown, dispersion_inherit_edit, dispersion_state,
    inherited_placeholders as _inherited_placeholders, library_entries, library_material_of as _library_material,
    library_tips, material_library_edit, material_property_edit, material_property_groups, material_selection_edit,
    pole_error, pole_field_edit, pole_fields, pole_model_edit, property_placeholder, remove_crystal_edit,
    bool_property_value, table_placeholder,
    remove_pole_edit)
from ..materials.crystal_tensors import SAGITTAL_PLANE
from .forms import (ERROR_COLOR, HINT_COLOR, ExpressionEdit, NumberEdit, SelectionPicker, TableEdit, ValueComboBox,
                    make_param_editor,
                    error_label, growing_form, hint_label, param_row_label, rich_tooltip, tip_label)
from .settings_widgets import _button_row, _collapsible_group, _form_layout, _group, _on_click, _slot


def _set_property_placeholder(editor, param, placeholder):
    """Grey placeholder of a material property editor: the inherited value text, else the default."""
    editor.setPlaceholderText(property_placeholder(param, placeholder))


def _widen_list(combo):
    """Let the open list of a combo be as wide as its longest text (a variant's line), however narrow the box is."""
    view = combo.view()
    view.setMinimumWidth(view.sizeHintForColumn(0) + 24)   # with room for the scroll bar


class MaterialFormMixin:
    """SettingsPanel part of the Materials root and the material forms (uses the panel's _document, _commit,
    _document_op, _schedule, _refreshers, _context, _expression_edit, _add_name_row and _expanded_material_groups)."""

    def _build_materials_root(self, path, layout):
        layout.addWidget(hint_label(MATERIALS_INTRO))
        blank_button = QtWidgets.QPushButton('Add blank material')
        _on_click(blank_button, partial(self._add_material, None))
        library_combo = QtWidgets.QComboBox()
        tips = library_tips()
        for index, (name, label) in enumerate(library_entries()[1:]):   # as the tree
            library_combo.addItem(label, name)
            if tips[name]:
                library_combo.setItemData(index, rich_tooltip(tips[name]), QtCore.Qt.ItemDataRole.ToolTipRole)
        library_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        _widen_list(library_combo)
        library_button = QtWidgets.QPushButton('Add from library')
        _on_click(library_button, lambda: self._add_material(library_combo.currentData()))
        layout.addLayout(_button_row(blank_button, library_combo, library_button))

    def _build_material(self, path, layout):
        name = path[1]
        spec = self._document.spec
        material = spec.material(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        library_combo = ValueComboBox(library_entries(), material.library, LIBRARY_TIP, item_tips=library_tips())
        _widen_list(library_combo)
        library_combo.value_committed.connect(_slot(self._set_material_library, name))
        form.addRow('Library', library_combo)
        picker = SelectionPicker(spec, 'domain', material.selection, _slot(self._set_material_selection, name))
        layout.addWidget(_group('Selection', picker))
        self._refreshers.append(lambda: picker.set_selected(self._document.spec.material(name).selection))
        library_material = _library_material(material.library)
        ctx = self._context()
        self._add_material_properties(layout, name, material, ctx)
        if crystal_group_shown(self._registry, spec, material):
            self._add_crystal(layout, name, material)
        if dispersion_group_shown(self._registry, spec, material):
            self._add_dispersion(layout, name, material, library_material, ctx)

    def _add_material_properties(self, layout, material_name, material, ctx):
        """One group per present physics type (spec order), then the other registered types (collapsed unless
        expanded before or holding a value), each with its own material_properties minus names already shown;
        placeholders show the library / crystal value (refreshed in place)."""
        properties = material.properties if isinstance(material.properties, dict) else {}
        placeholder_editors = []   # (property, param, editor) of the built editors
        boxes = {}                 # physics type name -> body of its collapsible group
        groups, unknown_keys = material_property_groups(self._registry, self._document.spec, material)

        def fill(box, params):
            """The group's editors from the current material (a collapsed group builds them on its first opening, so
            selecting a material does not build ~100 validated editors)."""
            current = self._document.spec.material(material_name)
            current_properties = current.properties if isinstance(current.properties, dict) else {}
            current_placeholders = _inherited_placeholders(current)
            box_form = growing_form(box)
            for param in params:   # optional: an empty field falls back to the library / crystal / default value
                editor = self._material_property_editor(material_name, param.name, param,
                                                        current_properties.get(param.name),
                                                        current_placeholders.get(param.name), ctx,
                                                        rebuild_on_commit=False)
                placeholder_editors.append((param.name, param, editor))
                box_form.addRow(param_row_label(param), editor)

        for type_name, title, in_model, params in groups:
            if in_model:
                box = group_widget = QtWidgets.QGroupBox(title)
                fill(box, params)
            else:
                expanded = (type_name in self._expanded_material_groups
                            or any(properties.get(param.name) is not None for param in params))
                built = [expanded]

                def toggled(checked, type_name=type_name, params=params, built=built):
                    self._set_material_group_expanded(type_name, checked)
                    if checked and not built[0]:
                        built[0] = True
                        fill(boxes[type_name], params)
                group_widget, box = _collapsible_group(title, expanded, toggled)
                boxes[type_name] = box
                if expanded:
                    fill(box, params)
            layout.addWidget(group_widget)
        if unknown_keys:
            generic = UNKNOWN_PROPERTY_PARAM
            box = QtWidgets.QGroupBox('Unknown properties')
            box_form = growing_form(box)
            for key in unknown_keys:
                box_form.addRow(str(key), self._material_property_editor(material_name, key, generic,
                                                                         properties[key], None, ctx,
                                                                         rebuild_on_commit=True))
            layout.addWidget(box)
        layout.addWidget(hint_label(PROPERTIES_HINT))

        def refresh_placeholders():   # crystal and opt-out edits refresh in place
            current = _inherited_placeholders(self._document.spec.material(material_name))
            for key, param, editor in placeholder_editors:
                if param.kind == 'table':   # its columns after the library text
                    editor.setPlaceholderText(table_placeholder(param, current.get(key)))
                elif param.kind != 'bool':
                    _set_property_placeholder(editor, param, current.get(key))
        self._refreshers.append(refresh_placeholders)

    def _material_property_editor(self, material_name, key, param, value, placeholder, ctx, rebuild_on_commit):
        """ExpressionEdit, a TableEdit (one row per line; placeholder: the library text, e.g. 'N-row table
        (library)', before its columns) for a 'table' property such as the B-H curve, or a check box for a 'bool'
        merge directive (use_library_curve; unset shows its default)."""
        if param.kind == 'table':
            editor = TableEdit(param, value, ctx, placeholder=table_placeholder(param, placeholder))
        elif param.kind == 'bool':
            editor = make_param_editor(param, bool_property_value(param, value), ctx, lambda _name, _value: None)
        else:
            editor = ExpressionEdit(param, value, ctx)
            _set_property_placeholder(editor, param, placeholder)
        editor.value_committed.connect(_slot(self._set_material_property, material_name, key, rebuild_on_commit))
        self._refreshers.append(editor.refresh_check)
        return editor

    def _add_dispersion(self, layout, material_name, material, library_material, ctx):
        box = QtWidgets.QGroupBox(DISPERSION_TITLE)
        box_layout = QtWidgets.QVBoxLayout(box)
        inherit = QtWidgets.QCheckBox(INHERIT_POLES_LABEL)
        inherit.setChecked(material.dispersion is None)
        has_crystal = material_library.crystal_entry(material.dispersion) is not None
        inherit.setEnabled(not has_crystal)   # null dispersion cannot hold the crystal entry
        inherit.setToolTip(rich_tooltip(_INHERIT_POLES_TIP, _INHERIT_WITH_CRYSTAL_TIP if has_crystal else ''))
        inherit.clicked.connect(_slot(self._set_dispersion_inherit, material_name))
        box_layout.addWidget(inherit)
        inherited, library_text, error, rows = dispersion_state(material)
        if inherited:
            box_layout.addWidget(hint_label(library_text))
        elif error:
            box_layout.addWidget(error_label(error))
        else:
            for index, number, pole in rows:
                box_layout.addWidget(self._pole_editor(material_name, index, number, pole, ctx))
            if not rows:
                box_layout.addWidget(hint_label(_NO_POLES_TEXT))
            buttons = []
            for model, model_label in _POLE_MODEL_ENTRIES:
                button = QtWidgets.QPushButton(f'Add {model_label} pole')
                _on_click(button, partial(self._add_pole, material_name, model))
                buttons.append(button)
            box_layout.addLayout(_button_row(*buttons))
        layout.addWidget(box)

    def _add_crystal(self, layout, material_name, material):
        """'Crystal data' group of the material's {'model': 'crystal'} dispersion entry: crystal, cut presets, Euler
        angles, plane and the constants it sets (read-only); edits refresh in place, add / remove rebuild."""
        box = QtWidgets.QGroupBox(CRYSTAL_TITLE)
        box.setToolTip(rich_tooltip(_CRYSTAL_TIP))
        box_layout = QtWidgets.QVBoxLayout(box)
        layout.addWidget(box)
        entry = material_library.crystal_entry(material.dispersion)
        if entry is None:
            box_layout.addWidget(hint_label(_NO_CRYSTAL_TEXT))
            add_button = QtWidgets.QPushButton('Use crystal data')
            add_button.setToolTip(rich_tooltip(_CRYSTAL_TIP))
            _on_click(add_button, partial(self._add_crystal_entry, material_name))
            box_layout.addLayout(_button_row(add_button))
            return
        form = _form_layout(box_layout)
        crystal_combo = ValueComboBox(CRYSTAL_ENTRIES, entry.get('crystal'), _CRYSTAL_NAME_TIP,
                                      item_tips=CRYSTAL_ITEM_TIPS)
        crystal_combo.value_committed.connect(partial(self._set_crystal_value, material_name, 'crystal'))
        form.addRow(tip_label('Crystal', _CRYSTAL_NAME_TIP), crystal_combo)
        cut_combo = ValueComboBox(_CRYSTAL_CUTS, _crystal_cut(entry), _CRYSTAL_CUT_TIP)
        cut_combo.value_committed.connect(partial(self._set_crystal_cut, material_name))
        form.addRow(tip_label('Cut', _CRYSTAL_CUT_TIP), cut_combo)
        angle_row = QtWidgets.QHBoxLayout()
        angle_edits = []
        for index, (angle, tip) in enumerate(zip(_crystal_angles(entry), _CRYSTAL_ANGLE_TIPS)):
            angle_edit = NumberEdit(angle, f'{tip}\n\n{_CRYSTAL_ANGLES_TIP}')
            angle_edit.value_committed.connect(partial(self._set_crystal_angle, material_name, index))
            angle_row.addWidget(angle_edit)
            angle_edits.append(angle_edit)
        form.addRow(tip_label('Euler angles [deg]', _CRYSTAL_ANGLES_TIP), angle_row)
        plane_combo = ValueComboBox(CRYSTAL_PLANE_ENTRIES,
                                    entry.get('plane', SAGITTAL_PLANE), _CRYSTAL_PLANE_TIP)
        plane_combo.value_committed.connect(partial(self._set_crystal_value, material_name, 'plane'))
        form.addRow(tip_label('Model plane', _CRYSTAL_PLANE_TIP), plane_combo)
        summary_label = hint_label('')
        box_layout.addWidget(summary_label)
        remove_button = QtWidgets.QPushButton('Remove crystal data')
        _on_click(remove_button, partial(self._remove_crystal_entry, material_name))
        box_layout.addLayout(_button_row(remove_button))

        def refresh_crystal():   # KeyError (entry gone) makes refresh() rebuild
            current = _crystal_entry_at(self._document.spec, material_name)
            crystal_combo.set_value(current.get('crystal'))
            cut_combo.set_value(_crystal_cut(current))
            for angle_edit, angle in zip(angle_edits, _crystal_angles(current)):
                angle_edit.set_value(angle)
                angle_edit.refresh_check()
            plane_combo.set_value(current.get('plane', SAGITTAL_PLANE))
            text, problem = _crystal_summary(current)
            summary_label.setText(problem or text)
            summary_label.setStyleSheet(f'QLabel {{ color: {ERROR_COLOR if problem else HINT_COLOR}; }}')

        refresh_crystal()
        self._refreshers.append(refresh_crystal)

    def _pole_editor(self, material_name, index, number, pole, ctx):
        """Editor of dispersion list item `index`, titled 'Pole <number>' (crystal entries are not counted)."""
        box = QtWidgets.QGroupBox(f'Pole {number}')
        form = growing_form(box)
        model, fields = pole_fields(pole)
        if fields is None:
            form.addRow(error_label(pole_error(pole)))
        else:
            model_combo = ValueComboBox(_POLE_MODEL_ENTRIES, model, _POLE_MODEL_TIP)
            model_combo.value_committed.connect(_slot(self._set_pole_model, material_name, index, model))
            form.addRow(tip_label('Model', _POLE_MODEL_TIP), model_combo)
            for field_param in fields:
                on_commit = _slot(self._set_pole_field, material_name, index, model, field_param.name)
                value = pole.get(field_param.name)
                if field_param.kind == 'choice':   # the axis
                    editor = make_param_editor(field_param, value, ctx,
                                               lambda _name, choice, commit=on_commit: commit(choice))
                else:
                    editor = self._expression_edit(field_param, value, ctx, on_commit)
                form.addRow(param_row_label(field_param), editor)
        remove_button = QtWidgets.QPushButton('Remove pole')
        _on_click(remove_button, partial(self._remove_pole, material_name, index))
        form.addRow('', remove_button)
        return box

    def _add_material(self, library):
        self._document_op(lambda: self._document.add_material(library), 'Add material')

    def _set_material_library(self, material_name, library):
        self._commit('materials', material_library_edit(material_name, library), f'Set {material_name} library',
                     rebuild=True)

    def _set_material_property(self, material_name, key, rebuild, value):
        self._commit('materials', material_property_edit(material_name, key, value), f'Set {material_name}.{key}',
                     rebuild=rebuild)

    def _set_material_selection(self, material_name, entities):
        self._commit('materials', material_selection_edit(material_name, entities),
                     f'Select domains of {material_name}')

    def _set_material_group_expanded(self, type_name, expanded):
        """Remember (for this session) whether a '(not in the model)' property group is shown open."""
        if expanded:
            self._expanded_material_groups.add(type_name)
        else:
            self._expanded_material_groups.discard(type_name)

    def _set_dispersion_inherit(self, material_name, inherit):
        self._commit('materials', dispersion_inherit_edit(material_name, inherit), f'Set {material_name} dispersion',
                     rebuild=True)

    def _add_pole(self, material_name, model):
        self._commit('materials', add_pole_edit(material_name, model), f'Add {model} pole to {material_name}',
                     rebuild=True)

    def _remove_pole(self, material_name, index):
        self._commit('materials', remove_pole_edit(material_name, index),
                     f'Remove pole {index + 1} of {material_name}', rebuild=True)

    def _set_pole_model(self, material_name, index, old_model, new_model):
        self._commit('materials', pole_model_edit(material_name, index, old_model, new_model),
                     f'Set pole {index + 1} model of {material_name}', rebuild=True)

    def _set_pole_field(self, material_name, index, model, field_name, value):
        self._commit('materials', pole_field_edit(material_name, index, model, field_name, value),
                     f'Set pole {index + 1} {field_name} of {material_name}')

    def _add_crystal_entry(self, material_name):
        """Append the default crystal entry (YZ lithium niobate); inherited library poles become an editable copy."""
        self._commit('materials', add_crystal_edit(material_name), f'Add crystal data to {material_name}',
                     rebuild=True)

    def _remove_crystal_entry(self, material_name):
        self._commit('materials', remove_crystal_edit(material_name), f'Remove crystal data of {material_name}',
                     rebuild=True)

    def _set_crystal_value(self, material_name, key, value):
        """Set 'crystal' or 'plane' of the material's crystal entry."""
        self._commit('materials', crystal_value_edit(material_name, key, value), f'Set {material_name} crystal {key}')

    def _set_crystal_angle(self, material_name, index, value):
        self._commit('materials', crystal_angle_edit(material_name, index, value),
                     f'Set {material_name} crystal Euler angle {index + 1}')

    def _set_crystal_cut(self, material_name, cut):
        apply = crystal_cut_edit(material_name, cut)
        if apply is None:   # 'Custom angles' only names typed angles: the refresh shows the matching entry again
            self._schedule(rebuild=False)
            return
        self._commit('materials', apply, f'Set {material_name} crystal cut')
