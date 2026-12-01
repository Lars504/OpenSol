"""Material nodes: the Materials root and the material form (a SettingsPanel mixin) with its property, frequency
dependence (dispersion poles) and crystal data editors and texts (GUI thread, CPU only)."""
import numbers
from dataclasses import replace
from functools import partial

from PySide6 import QtCore, QtWidgets

from .. import materials as material_library
from ..materials.crystal_tensors import (CRYSTAL_MODEL, CRYSTALS, FULL_PIEZO_PROPERTIES, FULL_PLANE,
                                         FULL_STIFFNESS_PROPERTIES, PIEZO_PROPERTIES, PLANES, SAGITTAL_PLANE,
                                         STIFFNESS_PROPERTIES, crystal_properties, entry_settings, full_crystal,
                                         is_crystal_entry, sagittal_crystal)
from ..model.schema import Param
from ..physics.em.definition import DISPERSION_POLE_PARAMS
from ..physics.em.material_fit import NK_FIT_MODEL
from .forms import (ERROR_COLOR, HINT_COLOR, ExpressionEdit, NumberEdit, SelectionPicker, TableEdit, ValueComboBox,
                    display_number, error_label, format_number, growing_form, hint_label, param_row_label, rich_tooltip,
                    tip_label, value_text)
from .settings_widgets import _button_row, _collapsible_group, _form_layout, _group, _on_click, _slot

_POLE_MODEL_TIP = ('Kind of frequency response this pole (one term of the frequency dependence) adds.\n\n'
                   '- Drude: free electrons, as in a metal.\n'
                   '- Lorentz: one resonance, such as an absorption band.\n'
                   '- Tabulated-data fit: free-electron and resonance terms fitted to the measured optical data of '
                   'the library material over a wavelength range (silver, gold, aluminium, silicon); the check '
                   'reports how well it fits.\n\n'
                   'Switching resets the values except the damping rate.')
_POLE_MODEL_TEXTS = {'drude': 'Drude (free electrons)', 'lorentz': 'Lorentz (resonance)',
                     NK_FIT_MODEL: 'Fit to the library table of measured optical data'}
_NO_POLES_TEXT = 'No frequency dependence: the material has the same properties at every wavelength.'
_INHERIT_POLES_TIP = ('Checked: use the frequency dependence of the library material (none without a library).\n\n'
                      'Unchecked: edit your own poles (free-electron and resonance terms) below, starting from a '
                      'copy of the library ones.')
_INHERIT_WITH_CRYSTAL_TIP = 'Not available while the material uses crystal data: remove the crystal data first.'
_CRYSTAL_TIP = ('Fills the stiffness, density, piezoelectric coupling and permittivity of this material from the data '
                'of a piezoelectric crystal, turned into the axes of the model.\n\n'
                'The drawing is the plane of the wave: x is the direction the wave travels, y the surface normal. A '
                'value typed in a property field above wins over the crystal value.')
_NO_CRYSTAL_TEXT = ('No crystal data: the stiffness, piezoelectric coupling and permittivity come from the property '
                    'fields above.')
_CRYSTAL_NAME_TIP = ('Crystal whose stiffness, piezoelectric coupling, permittivity and density are used.\n\n'
                     'The values are given in the standard axes of the crystal and turned by the Euler angles below.')
_CRYSTAL_LABELS = {'lithium_niobate': 'Lithium niobate', 'zinc_oxide': 'Zinc oxide',
                   'aluminum_nitride': 'Aluminium nitride', 'quartz': 'Quartz (alpha, right-handed)',
                   'gallium_arsenide': 'Gallium arsenide'}
_CRYSTAL_CUT_TIP = ('Common substrate orientations: choosing one sets the three Euler angles.\n\n'
                    'Custom: the angles typed below match none of them.')
_CRYSTAL_CUTS = ((None, 'Custom angles'), ((0.0, 90.0, 90.0), 'Y-cut, travelling along Z (YZ)'),
                 ((90.0, 90.0, 0.0), 'X-cut, travelling along Y'),
                 ((0.0, 38.0, 0.0), '128° rotated Y-cut, travelling along X'),
                 ((0.0, 0.0, 0.0), 'Z-cut, travelling along X'))   # (euler angles [deg], label)
_CRYSTAL_ANGLES_TIP = ('Orientation of the crystal as three angles in degrees, the usual convention for surface '
                       'acoustic wave substrates: turn by the first angle about the crystal Z axis, then by the second '
                       'about the new X axis, then by the third about the new Z axis.\n\n'
                       'The turned first axis is the direction of travel (model x), the turned third axis the surface '
                       'normal (model y in 2D, model z in 3D). Plain numbers only, no parameters.')
_CRYSTAL_ANGLE_TIPS = ('First angle: about the crystal Z axis.', 'Second angle: about the new X axis.',
                       'Third angle: about the new Z axis.')
_CRYSTAL_PLANE_TIP = ('Which plane of the turned crystal the drawing shows.\n\n'
                      '- Sagittal (2D models): the plane of the direction of travel (x) and the surface normal (y); '
                      'the wave motion stays in this plane.\n'
                      '- Full 3D (3D models): all three turned axes, travel along x, the surface normal along z.')
_CRYSTAL_PLANE_LABELS = {'sagittal': 'Sagittal (direction of travel and surface normal)',
                         'full': 'Full 3D (x travel, z surface normal)'}
_DEFAULT_CRYSTAL_ENTRY = {'model': CRYSTAL_MODEL, 'crystal': 'lithium_niobate', 'euler_deg': [0.0, 90.0, 90.0],
                          'plane': 'sagittal'}
_POLE_MODEL_ENTRIES = tuple((model, {NK_FIT_MODEL: 'Tabulated-data fit'}.get(model, model.capitalize()))
                            for model in DISPERSION_POLE_PARAMS)   # (value, label)


def _library_material(library):
    """Library Material named `library`, or None."""
    return material_library.REGISTRY.get(library) if isinstance(library, str) else None


def _default_pole(model):
    return {'model': model, **{param.name: param.default for param in DISPERSION_POLE_PARAMS[model]}}


def _describe_poles(poles):
    """One line per dispersion dict ('Drude (free electrons): plasma frequency 1.37e16 rad/s, ...')."""
    lines = []
    for pole in poles:
        model = pole.get('model')
        params = {param.name: param for param in DISPERSION_POLE_PARAMS.get(model, ())}
        fields = []
        for key, value in pole.items():
            if key == 'model':
                continue
            param = params.get(key)
            label = (param.label or key) if param is not None else key
            unit = param.unit if param is not None and param.unit not in ('', '1') else ''
            number = format_number(value) if isinstance(value, numbers.Real) else str(value)
            fields.append(f'{label[:1].lower()}{label[1:]} {number} {unit}'.rstrip())
        lines.append(f"{_POLE_MODEL_TEXTS.get(model, str(model))}: {', '.join(fields)}")
    return '\n'.join(lines)


def _pole_at(spec, material_name, index, model):
    """Dispersion dict `index` of a material, still a `model` pole (KeyError otherwise)."""
    poles = spec.material(material_name).dispersion
    if (not isinstance(poles, list) or not 0 <= index < len(poles) or not isinstance(poles[index], dict)
            or poles[index].get('model') != model):
        raise KeyError(f"pole {index + 1} of material '{material_name}' changed; select the node again")
    return poles[index]


def _has_own_poles(dispersion):
    """True for a dispersion list holding a pole besides a crystal entry, or a malformed (non-list) value."""
    if dispersion is None:
        return False
    return not isinstance(dispersion, list) or any(not is_crystal_entry(pole) for pole in dispersion)


def _crystal_entry_at(spec, material_name):
    """The material's crystal dict (in the spec, mutable); KeyError when it has none."""
    entry = material_library.crystal_entry(spec.material(material_name).dispersion)
    if entry is None:
        raise KeyError(f"the crystal data of material '{material_name}' changed; select the node again")
    return entry


def _crystal_angles(entry):
    """[phi, theta, psi] of a crystal entry as stored (absent = 0, 0, 0; a malformed list gives three None)."""
    angles = entry.get('euler_deg', [0.0, 0.0, 0.0])
    return list(angles) if isinstance(angles, (list, tuple)) and len(angles) == 3 else [None, None, None]


def _crystal_cut(entry):
    """The _CRYSTAL_CUTS angles matching a crystal entry, else None (custom)."""
    angles = _crystal_angles(entry)
    if not all(isinstance(angle, numbers.Real) and not isinstance(angle, bool) for angle in angles):
        return None
    angles = tuple(float(angle) for angle in angles)
    return next((cut for cut, _label in _CRYSTAL_CUTS if cut == angles), None)


def _crystal_summary(entry):
    """(text, problem) of a crystal entry: the constants it sets in model axes, or why it does not expand."""
    try:
        if entry_settings(entry)[2] == FULL_PLANE:
            return _full_crystal_summary(full_crystal(entry)), None
        reduced = sagittal_crystal(entry)
    except (ValueError, TypeError) as exc:   # TypeError: an unhashable crystal name from a hand-edited file
        return '', str(exc)
    values = reduced.properties
    lines = ['Values in the model axes:',
             'Stiffness [GPa]: ' + ', '.join(f'{name} {values[name] / 1e9:.4g}' for name in STIFFNESS_PROPERTIES),
             'Piezoelectric coupling [C/m²]: ' + ', '.join(f'e{name[-2:]} {values[name]:.3g}'
                                                          for name in PIEZO_PROPERTIES),
             f"Relative permittivity at constant strain: xx {values['eps_dc_xx']:.4g}, yy {values['eps_dc_yy']:.4g}, "
             f"xy {values['eps_dc_xy']:.4g}",
             f"Density {values['rho']:.4g} kg/m³"]
    if reduced.monoclinic_ratio > 0.0:
        lines.append(f'Also set: c16 {reduced.c16 / 1e9:.4g} and c26 {reduced.c26 / 1e9:.4g} GPa '
                     f'({100.0 * reduced.monoclinic_ratio:.2g} % of the largest stiffness), which couple the two '
                     'in-plane directions.')
    antiplane = max(reduced.antiplane_stiffness_ratio, reduced.antiplane_piezo_ratio)
    if antiplane > 0.0:
        lines.append(f'The drawing is not a mirror plane of this crystal: its coupling to motion out of the plane '
                     f'({100.0 * antiplane:.2g} % of the largest entry) is left out.')
    lines.append(f'Data: {CRYSTALS[reduced.crystal].reference}. Check the values against the source before relying on '
                 'their last digits.')
    return '\n'.join(lines), None


def _full_crystal_summary(expanded):
    """Text of a 'full' crystal entry: its non-zero constants in the 3D model axes."""
    values = expanded.properties
    stiffness = [f'{name} {values[name] / 1e9:.4g}' for name in FULL_STIFFNESS_PROPERTIES if values[name] != 0.0]
    piezo = [f'e{name[-2:]} {values[name]:.3g}' for name in FULL_PIEZO_PROPERTIES if values[name] != 0.0]
    permittivity = [f'{name[-2:]} {values[name]:.4g}' for name in ('eps_dc_xx', 'eps_dc_yy', 'eps_dc_zz', 'eps_dc_yz',
                                                                   'eps_dc_xz', 'eps_dc_xy') if values[name] != 0.0]
    return '\n'.join(['Values in the model axes (x travel, z surface normal; zero entries left out):',
                      'Stiffness [GPa]: ' + ', '.join(stiffness),
                      'Piezoelectric coupling [C/m²]: ' + (', '.join(piezo) or 'none'),
                      'Relative permittivity at constant strain: ' + ', '.join(permittivity),
                      f"Density {values['rho']:.4g} kg/m³",
                      f'Data: {CRYSTALS[expanded.crystal].reference}. Check the values against the source before '
                      'relying on their last digits.'])


def _inherited_placeholders(material):
    """{property: grey placeholder text} of what an empty property field falls back to: the library value, else the
    value of the material's crystal entry (when it expands)."""
    library_material = _library_material(material.library)
    library_values = library_material.model_properties() if library_material is not None else {}
    texts = {key: f'{format_number(value)}  (library)' for key, value in library_values.items()}
    entry = material_library.crystal_entry(material.dispersion)
    if entry is not None:
        try:
            crystal_values = crystal_properties(entry)
        except (ValueError, TypeError):   # reported by the crystal data group
            crystal_values = {}
        texts.update((key, f'{display_number(value)}  (crystal)') for key, value in crystal_values.items())
    return texts


def _set_property_placeholder(editor, param, placeholder):
    """Grey placeholder of a material property editor: the inherited value text, else the default."""
    if placeholder is None:
        placeholder = f'{value_text(param.default)}  (default)' if param.default is not None else ''
    editor.setPlaceholderText(placeholder)


class MaterialFormMixin:
    """SettingsPanel part of the Materials root and the material forms (uses the panel's _document, _commit,
    _document_op, _schedule, _refreshers, _context, _expression_edit, _add_name_row and _expanded_material_groups)."""

    def _build_materials_root(self, path, layout):
        layout.addWidget(hint_label('Materials give properties to areas of the model. Where areas overlap, the '
                                    'material lower in the list wins.\n\n'
                                    "A material on 'all' is the background: it fills every cell no other material "
                                    'covers.\n\n'
                                    'A library material fills in measured values; you can override any of them.'))
        blank_button = QtWidgets.QPushButton('Add blank material')
        _on_click(blank_button, partial(self._add_material, None))
        library_combo = QtWidgets.QComboBox()
        for index, (key, library_material) in enumerate(sorted(material_library.REGISTRY.items())):   # as the tree
            library_combo.addItem(key)
            if library_material.summary:
                library_combo.setItemData(index, rich_tooltip(library_material.summary),
                                          QtCore.Qt.ItemDataRole.ToolTipRole)
        library_button = QtWidgets.QPushButton('Add from library')
        _on_click(library_button, lambda: self._add_material(library_combo.currentText()))
        layout.addLayout(_button_row(blank_button, library_combo, library_button))

    def _build_material(self, path, layout):
        name = path[1]
        spec = self._document.spec
        material = spec.material(name)
        form = _form_layout(layout)
        self._add_name_row(form, path)
        library_entries = [(None, '(none)')] + [(key, key) for key in sorted(material_library.REGISTRY)]
        library_combo = ValueComboBox(library_entries, material.library,
                                      'Library values are used for every property left empty below',
                                      item_tips={key: library_material.summary
                                                 for key, library_material in material_library.REGISTRY.items()})
        library_combo.value_committed.connect(_slot(self._set_material_library, name))
        form.addRow('Library', library_combo)
        picker = SelectionPicker(spec, 'domain', material.selection, _slot(self._set_material_selection, name))
        layout.addWidget(_group('Selection', picker))
        self._refreshers.append(lambda: picker.set_selected(self._document.spec.material(name).selection))
        library_material = _library_material(material.library)
        ctx = self._context()
        self._add_material_properties(layout, name, material, ctx)
        present_names = {physics.type for physics in spec.physics}
        present_types = [physics_type for physics_type in self._registry.physics_types()
                         if physics_type.name in present_names]
        if (material_library.crystal_entry(material.dispersion) is not None
                or any(param.name in PIEZO_PROPERTIES for physics_type in present_types
                       for param in physics_type.material_properties)):
            self._add_crystal(layout, name, material)
        if _has_own_poles(material.dispersion) or any(physics_type.uses_dispersion for physics_type in present_types):
            self._add_dispersion(layout, name, material, library_material, ctx)

    def _add_material_properties(self, layout, material_name, material, ctx):
        """One group per present physics type (spec order), then the other registered types (collapsed unless
        expanded before or holding a value), each with its own material_properties minus names already shown;
        placeholders show the library / crystal value (refreshed in place)."""
        properties = material.properties if isinstance(material.properties, dict) else {}
        placeholder_editors = []   # (property, param, editor) of the built editors
        boxes = {}                 # physics type name -> body of its collapsible group
        registered = {physics_type.name: physics_type for physics_type in self._registry.physics_types()}
        present_names = list(dict.fromkeys(physics.type for physics in self._document.spec.physics
                                           if physics.type in registered))
        ordered_types = [(registered[type_name], True) for type_name in present_names]
        ordered_types += [(physics_type, False) for type_name, physics_type in registered.items()
                          if type_name not in present_names]
        shown = set()

        def fill(box, params):
            """The group's editors from the current material (a collapsed group builds them on its first opening, so
            selecting a material does not build ~100 validated editors)."""
            current = self._document.spec.material(material_name)
            current_properties = current.properties if isinstance(current.properties, dict) else {}
            current_placeholders = _inherited_placeholders(current)
            box_form = growing_form(box)
            for param in params:
                optional_param = replace(param, optional=True)
                editor = self._material_property_editor(material_name, param.name, optional_param,
                                                        current_properties.get(param.name),
                                                        current_placeholders.get(param.name), ctx,
                                                        rebuild_on_commit=False)
                placeholder_editors.append((param.name, optional_param, editor))
                box_form.addRow(param_row_label(param), editor)

        for physics_type, in_model in ordered_types:
            params = [param for param in physics_type.material_properties if param.name not in shown]
            if not params:
                continue
            shown.update(param.name for param in params)
            if in_model:
                box = group_widget = QtWidgets.QGroupBox(physics_type.label)
                fill(box, params)
            else:
                expanded = (physics_type.name in self._expanded_material_groups
                            or any(properties.get(param.name) is not None for param in params))
                built = [expanded]

                def toggled(checked, type_name=physics_type.name, params=params, built=built):
                    self._set_material_group_expanded(type_name, checked)
                    if checked and not built[0]:
                        built[0] = True
                        fill(boxes[type_name], params)
                group_widget, box = _collapsible_group(f'{physics_type.label}  (not in the model)', expanded, toggled)
                boxes[physics_type.name] = box
                if expanded:
                    fill(box, params)
            layout.addWidget(group_widget)
        unknown_keys = [key for key in properties if key not in shown]
        if unknown_keys:
            generic = Param('value', 'float', None, optional=True, field_dependent=True, state_dependent=True,
                            help='Not a property of any registered physics; clear it to remove it',
                            tip='Not a property of any physics this program knows, for example from an older file.'
                                '\n\nClear the field to remove it.')
            box = QtWidgets.QGroupBox('Unknown properties')
            box_form = growing_form(box)
            for key in unknown_keys:
                box_form.addRow(str(key), self._material_property_editor(material_name, key, generic,
                                                                         properties[key], None, ctx,
                                                                         rebuild_on_commit=True))
            layout.addWidget(box)
        layout.addWidget(hint_label('An empty field uses the grey value shown in it: the library or crystal value, '
                                    'or else the default.\n\n'
                                    'A value can be an expression of parameters, position x and y, and fields of '
                                    'other physics such as the temperature.'))

        def refresh_placeholders():   # crystal edits refresh in place
            current = _inherited_placeholders(self._document.spec.material(material_name))
            for key, param, editor in placeholder_editors:
                if param.kind != 'table':   # a table keeps its column placeholder
                    _set_property_placeholder(editor, param, current.get(key))
        self._refreshers.append(refresh_placeholders)

    def _material_property_editor(self, material_name, key, param, value, placeholder, ctx, rebuild_on_commit):
        """ExpressionEdit, or a TableEdit (one row per line) for a 'table' property such as the B-H curve (it keeps its
        column placeholder: no library / crystal text, like refresh_placeholders)."""
        if param.kind == 'table':
            editor = TableEdit(param, value, ctx)
        else:
            editor = ExpressionEdit(param, value, ctx)
            _set_property_placeholder(editor, param, placeholder)
        editor.value_committed.connect(_slot(self._set_material_property, material_name, key, rebuild_on_commit))
        self._refreshers.append(editor.refresh_check)
        return editor

    def _add_dispersion(self, layout, material_name, material, library_material, ctx):
        box = QtWidgets.QGroupBox('Frequency dependence (dispersion poles)')
        box_layout = QtWidgets.QVBoxLayout(box)
        inherit = QtWidgets.QCheckBox('Use the library poles')
        inherit.setChecked(material.dispersion is None)
        has_crystal = material_library.crystal_entry(material.dispersion) is not None
        inherit.setEnabled(not has_crystal)   # null dispersion cannot hold the crystal entry
        inherit.setToolTip(rich_tooltip(_INHERIT_POLES_TIP, _INHERIT_WITH_CRYSTAL_TIP if has_crystal else ''))
        inherit.clicked.connect(_slot(self._set_dispersion_inherit, material_name))
        box_layout.addWidget(inherit)
        if material.dispersion is None:
            library_poles = library_material.dispersion_models() if library_material is not None else []
            box_layout.addWidget(hint_label(_describe_poles(library_poles) if library_poles else _NO_POLES_TEXT))
        elif not isinstance(material.dispersion, list):
            box_layout.addWidget(error_label(f'Dispersion must be a list of poles, got {material.dispersion!r}'))
        else:
            pole_count = 0
            for index, pole in enumerate(material.dispersion):
                if is_crystal_entry(pole):   # edited in the crystal data group
                    continue
                pole_count += 1
                box_layout.addWidget(self._pole_editor(material_name, index, pole_count, pole, ctx))
            if not pole_count:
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
        box = QtWidgets.QGroupBox('Crystal data (piezoelectric)')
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
        crystal_combo = ValueComboBox([(name, _CRYSTAL_LABELS.get(name, name)) for name in CRYSTALS],
                                      entry.get('crystal'), _CRYSTAL_NAME_TIP,
                                      item_tips={name: f'Crystal class {data.crystal_class}. Data: {data.reference}.'
                                                 for name, data in CRYSTALS.items()})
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
        plane_combo = ValueComboBox([(plane, _CRYSTAL_PLANE_LABELS.get(plane, plane)) for plane in PLANES],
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
        model = pole.get('model') if isinstance(pole, dict) else None
        fields = DISPERSION_POLE_PARAMS.get(model)
        if fields is None:
            form.addRow(error_label(f"Unsupported pole {pole!r}; the model must be one of "
                                    f"{', '.join(DISPERSION_POLE_PARAMS)}."))
        else:
            model_combo = ValueComboBox(_POLE_MODEL_ENTRIES, model, _POLE_MODEL_TIP)
            model_combo.value_committed.connect(_slot(self._set_pole_model, material_name, index, model))
            form.addRow(tip_label('Model', _POLE_MODEL_TIP), model_combo)
            for field_param in fields:
                editor = self._expression_edit(
                    field_param, pole.get(field_param.name), ctx,
                    _slot(self._set_pole_field, material_name, index, model, field_param.name))
                form.addRow(param_row_label(field_param), editor)
        remove_button = QtWidgets.QPushButton('Remove pole')
        _on_click(remove_button, partial(self._remove_pole, material_name, index))
        form.addRow('', remove_button)
        return box

    def _add_material(self, library):
        self._document_op(lambda: self._document.add_material(library), 'Add material')

    def _set_material_library(self, material_name, library):
        self._commit('materials', lambda spec: setattr(spec.material(material_name), 'library', library),
                     f'Set {material_name} library', rebuild=True)

    def _set_material_property(self, material_name, key, rebuild, value):
        def apply(spec):
            properties = spec.material(material_name).properties
            if value is None:
                properties.pop(key, None)
            else:
                properties[key] = value
        self._commit('materials', apply, f'Set {material_name}.{key}', rebuild=rebuild)

    def _set_material_selection(self, material_name, entities):
        self._commit('materials', lambda spec: setattr(spec.material(material_name), 'selection', entities),
                     f'Select domains of {material_name}')

    def _set_material_group_expanded(self, type_name, expanded):
        """Remember (for this session) whether a '(not in the model)' property group is shown open."""
        if expanded:
            self._expanded_material_groups.add(type_name)
        else:
            self._expanded_material_groups.discard(type_name)

    def _set_dispersion_inherit(self, material_name, inherit):
        def apply(spec):
            material = spec.material(material_name)
            if inherit:
                material.dispersion = None
            else:
                library_material = _library_material(material.library)
                material.dispersion = library_material.dispersion_models() if library_material is not None else []
        self._commit('materials', apply, f'Set {material_name} dispersion', rebuild=True)

    def _add_pole(self, material_name, model):
        def apply(spec):
            material = spec.material(material_name)
            if not isinstance(material.dispersion, list):
                raise ValueError('uncheck "Use the library poles" first')
            material.dispersion.append(_default_pole(model))
        self._commit('materials', apply, f'Add {model} pole to {material_name}', rebuild=True)

    def _remove_pole(self, material_name, index):
        def apply(spec):
            poles = spec.material(material_name).dispersion
            if not isinstance(poles, list) or not 0 <= index < len(poles):
                raise KeyError(f"pole {index + 1} of material '{material_name}' no longer exists")
            del poles[index]
        self._commit('materials', apply, f'Remove pole {index + 1} of {material_name}', rebuild=True)

    def _set_pole_model(self, material_name, index, old_model, new_model):
        def apply(spec):
            pole = _pole_at(spec, material_name, index, old_model)
            replacement = _default_pole(new_model)
            if 'gamma' in pole and 'gamma' in replacement:   # nk_fit has no damping rate
                replacement['gamma'] = pole['gamma']
            spec.material(material_name).dispersion[index] = replacement
        self._commit('materials', apply, f'Set pole {index + 1} model of {material_name}', rebuild=True)

    def _set_pole_field(self, material_name, index, model, field_name, value):
        def apply(spec):
            pole = _pole_at(spec, material_name, index, model)
            if value is None:   # an emptied optional field (eps_inf) falls back to its default
                pole.pop(field_name, None)
            else:
                pole[field_name] = value
        self._commit('materials', apply, f'Set pole {index + 1} {field_name} of {material_name}')

    def _add_crystal_entry(self, material_name):
        """Append the default crystal entry (YZ lithium niobate); inherited library poles become an editable copy."""
        def apply(spec):
            material = spec.material(material_name)
            if material_library.crystal_entry(material.dispersion) is not None:
                raise ValueError('the material already uses crystal data')
            if material.dispersion is None:
                library_material = _library_material(material.library)
                material.dispersion = library_material.dispersion_models() if library_material is not None else []
            if not isinstance(material.dispersion, list):
                raise ValueError(f'dispersion must be a list of poles, got {material.dispersion!r}')
            material.dispersion.append({**_DEFAULT_CRYSTAL_ENTRY,
                                        'euler_deg': list(_DEFAULT_CRYSTAL_ENTRY['euler_deg']),
                                        'plane': FULL_PLANE if spec.is_3d else SAGITTAL_PLANE})
        self._commit('materials', apply, f'Add crystal data to {material_name}', rebuild=True)

    def _remove_crystal_entry(self, material_name):
        def apply(spec):
            entry = _crystal_entry_at(spec, material_name)
            material = spec.material(material_name)
            material.dispersion = [pole for pole in material.dispersion if pole is not entry]
        self._commit('materials', apply, f'Remove crystal data of {material_name}', rebuild=True)

    def _set_crystal_value(self, material_name, key, value):
        """Set 'crystal' or 'plane' of the material's crystal entry."""
        def apply(spec):
            _crystal_entry_at(spec, material_name)[key] = value
        self._commit('materials', apply, f'Set {material_name} crystal {key}')

    def _set_crystal_angle(self, material_name, index, value):
        def apply(spec):
            entry = _crystal_entry_at(spec, material_name)
            angles = [0.0 if angle is None else angle for angle in _crystal_angles(entry)]
            angles[index] = value
            entry['euler_deg'] = angles
        self._commit('materials', apply, f'Set {material_name} crystal Euler angle {index + 1}')

    def _set_crystal_cut(self, material_name, cut):
        if cut is None:   # 'Custom angles' only names typed angles: the refresh shows the matching entry again
            self._schedule(rebuild=False)
            return
        def apply(spec):
            _crystal_entry_at(spec, material_name)['euler_deg'] = list(cut)
        self._commit('materials', apply, f'Set {material_name} crystal cut')
