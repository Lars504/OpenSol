"""Qt-free rules of the material forms both GUIs share (gui.material_form aliases them, web.forms_schema describes its
material form with them): property groups and placeholders, dispersion pole and crystal data texts, and the material
edits as document.mutate apply functions (section 'materials', each looks its material up by name)."""
import numbers
from dataclasses import replace

from .. import materials as material_library
from ..materials.crystal_tensors import (CRYSTAL_MODEL, CRYSTALS, FULL_PIEZO_PROPERTIES, FULL_PLANE,
                                         FULL_POCKELS_PROPERTIES, FULL_STIFFNESS_PROPERTIES, PIEZO_PROPERTIES, PLANES,
                                         SAGITTAL_PLANE,
                                         STIFFNESS_PROPERTIES, crystal_properties, entry_settings, full_crystal,
                                         is_crystal_entry, sagittal_crystal)
from ..model.schema import Param
from ..physics.em.definition import DISPERSION_POLE_PARAMS
from ..physics.em.material_fit import NK_FIT_MODEL
from .form_text import display_number, format_number, value_text

POLE_MODEL_TIP = ('Kind of frequency response this pole (one term of the frequency dependence) adds.\n\n'
                   '- Drude: free electrons, as in a metal.\n'
                   '- Lorentz: one resonance, such as an absorption band.\n'
                   '- Tabulated-data fit: free-electron and resonance terms fitted to the measured optical data of '
                   'the library material over a wavelength range (silver, gold, aluminium, silicon); the check '
                   'reports how well it fits.\n\n'
                   'Switching resets the values except the damping rate.')
POLE_MODEL_TEXTS = {'drude': 'Drude (free electrons)', 'lorentz': 'Lorentz (resonance)',
                     NK_FIT_MODEL: 'Fit to the library table of measured optical data'}
NO_POLES_TEXT = 'No frequency dependence: the material has the same properties at every wavelength.'
INHERIT_POLES_TIP = ('Checked: use the frequency dependence of the library material (none without a library).\n\n'
                      'Unchecked: edit your own poles (free-electron and resonance terms) below, starting from a '
                      'copy of the library ones.')
INHERIT_WITH_CRYSTAL_TIP = 'Not available while the material uses crystal data: remove the crystal data first.'
CRYSTAL_TIP = ('Fills the stiffness, density, piezoelectric coupling and permittivity of this material from the data '
                'of a crystal (piezoelectric or not), turned into the axes of the model.\n\n'
                'The drawing is the plane of the wave: x is the direction the wave travels, y the surface normal. A '
                'value typed in a property field above wins over the crystal value.')
NO_CRYSTAL_TEXT = ('No crystal data: the stiffness, piezoelectric coupling and permittivity come from the property '
                    'fields above.')
CRYSTAL_NAME_TIP = ('Crystal whose stiffness, piezoelectric coupling, permittivity and density are used.\n\n'
                     'The values are given in the standard axes of the crystal and turned by the Euler angles below.')
CRYSTAL_LABELS = {'lithium_niobate': 'Lithium niobate', 'zinc_oxide': 'Zinc oxide',
                   'aluminum_nitride': 'Aluminium nitride', 'quartz': 'Quartz (alpha, right-handed)',
                   'gallium_arsenide': 'Gallium arsenide', 'silicon': 'Silicon', 'germanium': 'Germanium',
                   'gallium_nitride': 'Gallium nitride', 'silicon_carbide_4h': 'Silicon carbide (4H)'}
CRYSTAL_CUT_TIP = ('Common substrate orientations: choosing one sets the three Euler angles.\n\n'
                    'Custom: the angles typed below match none of them.')
CRYSTAL_CUTS = ((None, 'Custom angles'), ((0.0, 90.0, 90.0), 'Y-cut, travelling along Z (YZ)'),
                 ((90.0, 90.0, 0.0), 'X-cut, travelling along Y'),
                 ((0.0, 38.0, 0.0), '128° rotated Y-cut, travelling along X'),
                 ((0.0, 0.0, 0.0), 'Z-cut, travelling along X'),
                 ((45.0, 0.0, 0.0), 'Cubic crystal, (100) wafer, x along <110>'),
                 ((45.0, 54.7356, 0.0), 'Cubic crystal, (111) wafer, x along <110>'))   # (euler angles [deg], label)
CRYSTAL_ANGLES_TIP = ('Orientation of the crystal as three angles in degrees, the usual convention for surface '
                       'acoustic wave substrates: turn by the first angle about the crystal Z axis, then by the second '
                       'about the new X axis, then by the third about the new Z axis.\n\n'
                       'The turned first axis is the direction of travel (model x), the turned third axis the surface '
                       'normal (model y in 2D, model z in 3D). Plain numbers only, no parameters.')
CRYSTAL_ANGLE_TIPS = ('First angle: about the crystal Z axis.', 'Second angle: about the new X axis.',
                       'Third angle: about the new Z axis.')
CRYSTAL_PLANE_TIP = ('Which plane of the turned crystal the drawing shows.\n\n'
                      '- Sagittal (2D models): the plane of the direction of travel (x) and the surface normal (y); '
                      'the wave motion stays in this plane.\n'
                      '- Full 3D (3D models): all three turned axes, travel along x, the surface normal along z.')
CRYSTAL_PLANE_LABELS = {'sagittal': 'Sagittal (direction of travel and surface normal)',
                         'full': 'Full 3D (x travel, z surface normal)'}
DEFAULT_CRYSTAL_ENTRY = {'model': CRYSTAL_MODEL, 'crystal': 'lithium_niobate', 'euler_deg': [0.0, 90.0, 90.0],
                          'plane': 'sagittal'}
POLE_MODEL_ENTRIES = tuple((model, {NK_FIT_MODEL: 'Tabulated-data fit'}.get(model, model.capitalize()))
                            for model in DISPERSION_POLE_PARAMS)   # (value, label)


def library_material_of(library):
    """Library Material named `library`, or None."""
    return material_library.REGISTRY.get(library) if isinstance(library, str) else None


def default_pole(model):
    """Pole dict of a model with its defaults; an optional field without one (axis) is left out."""
    return {'model': model, **{param.name: param.default for param in DISPERSION_POLE_PARAMS[model]
                               if param.default is not None}}


def describe_poles(poles):
    """One line per dispersion dict ('Drude (free electrons): plasma frequency 1.37e16 rad/s, ...')."""
    lines = []
    for pole in poles:
        model = pole.get('model')
        params = {param.name: param for param in DISPERSION_POLE_PARAMS.get(model, ())}
        fields = []
        for key, value in pole.items():
            param = params.get(key)
            if key == 'model' or value is None and param is not None and param.optional:
                continue
            label = (param.label or key) if param is not None else key
            unit = param.unit if param is not None and param.unit not in ('', '1') else ''
            texts = dict(param.choice_labels) if param is not None else {}
            number = format_number(value) if isinstance(value, numbers.Real) else texts.get(value, str(value))
            fields.append(f'{label[:1].lower()}{label[1:]} {number} {unit}'.rstrip())
        lines.append(f"{POLE_MODEL_TEXTS.get(model, str(model))}: {', '.join(fields)}")
    return '\n'.join(lines)


def pole_at(spec, material_name, index, model):
    """Dispersion dict `index` of a material, still a `model` pole (KeyError otherwise)."""
    poles = spec.material(material_name).dispersion
    if (not isinstance(poles, list) or not 0 <= index < len(poles) or not isinstance(poles[index], dict)
            or poles[index].get('model') != model):
        raise KeyError(f"pole {index + 1} of material '{material_name}' changed; select the node again")
    return poles[index]


def has_own_poles(dispersion):
    """True for a dispersion list holding a pole besides a crystal entry, or a malformed (non-list) value."""
    if dispersion is None:
        return False
    return not isinstance(dispersion, list) or any(not is_crystal_entry(pole) for pole in dispersion)


def crystal_entry_at(spec, material_name):
    """The material's crystal dict (in the spec, mutable); KeyError when it has none."""
    entry = material_library.crystal_entry(spec.material(material_name).dispersion)
    if entry is None:
        raise KeyError(f"the crystal data of material '{material_name}' changed; select the node again")
    return entry


def crystal_angles(entry):
    """[phi, theta, psi] of a crystal entry as stored (absent = 0, 0, 0; a malformed list gives three None)."""
    angles = entry.get('euler_deg', [0.0, 0.0, 0.0])
    return list(angles) if isinstance(angles, (list, tuple)) and len(angles) == 3 else [None, None, None]


def crystal_cut(entry):
    """The CRYSTAL_CUTS angles matching a crystal entry, else None (custom)."""
    angles = crystal_angles(entry)
    if not all(isinstance(angle, numbers.Real) and not isinstance(angle, bool) for angle in angles):
        return None
    angles = tuple(float(angle) for angle in angles)
    return next((cut for cut, _label in CRYSTAL_CUTS if cut == angles), None)


def crystal_summary(entry):
    """(text, problem) of a crystal entry: the constants it sets in model axes, or why it does not expand."""
    try:
        if entry_settings(entry)[2] == FULL_PLANE:
            return full_crystal_summary(full_crystal(entry)), None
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


def full_crystal_summary(expanded):
    """Text of a 'full' crystal entry: its non-zero constants in the 3D model axes."""
    values = expanded.properties
    stiffness = [f'{name} {values[name] / 1e9:.4g}' for name in FULL_STIFFNESS_PROPERTIES if values[name] != 0.0]
    piezo = [f'e{name[-2:]} {values[name]:.3g}' for name in FULL_PIEZO_PROPERTIES if values[name] != 0.0]
    permittivity = [f'{name[-2:]} {values[name]:.4g}' for name in ('eps_dc_xx', 'eps_dc_yy', 'eps_dc_zz', 'eps_dc_yz',
                                                                   'eps_dc_xz', 'eps_dc_xy') if values[name] != 0.0]
    pockels = [f'r{name[-2:]} {values[name] * 1e12:.3g}' for names in FULL_POCKELS_PROPERTIES for name in names
               if values.get(name)]
    return '\n'.join(['Values in the model axes (x travel, z surface normal; zero entries left out):',
                      'Stiffness [GPa]: ' + ', '.join(stiffness),
                      'Piezoelectric coupling [C/m²]: ' + (', '.join(piezo) or 'none'),
                      'Relative permittivity at constant strain: ' + ', '.join(permittivity),
                      'Electro-optic (Pockels) coefficients at constant strain [pm/V]: '
                      + (', '.join(pockels) or 'none'),
                      f"Density {values['rho']:.4g} kg/m³",
                      f'Data: {CRYSTALS[expanded.crystal].reference}. Check the values against the source before '
                      'relying on their last digits.'])


def inherited_placeholders(material):
    """{property: grey placeholder text} of what an empty property field falls back to: the library value (a table
    as 'N-row table  (library)'; none for a table the material opts out of), else the value of the material's
    crystal entry (when it expands)."""
    library_material = library_material_of(material.library)
    properties = material.properties if isinstance(material.properties, dict) else {}
    try:
        library_values = (material_library.library_properties(library_material, properties)
                          if library_material is not None else {})
    except ValueError:   # a non-bool opt-out: reported by validation
        library_values = library_material.model_properties()
    texts = {key: (f'{len(value)}-row table  (library)' if isinstance(value, list) else
                   f'{format_number(value)}  (library)') for key, value in library_values.items()}
    entry = material_library.crystal_entry(material.dispersion)
    if entry is not None:
        try:
            crystal_values = crystal_properties(entry)
        except (ValueError, TypeError):   # reported by the crystal data group
            crystal_values = {}
        texts.update((key, f'{display_number(value)}  (crystal)') for key, value in crystal_values.items())
    return texts


MATERIALS_INTRO = ('Materials give properties to areas of the model. Where areas overlap, the material lower in the list '
                   'wins.\n\n'
                   "A material on 'all' is the background: it fills every cell no other material covers.\n\n"
                   'A library material fills in measured values; you can override any of them.')
LIBRARY_TIP = 'Library values are used for every property left empty below'
PROPERTIES_HINT = ('An empty field uses the grey value shown in it: the library or crystal value, or else the '
                   'default.\n\n'
                   'A value can be an expression of parameters, position x and y, and fields of other physics such as '
                   'the temperature.')
UNKNOWN_PROPERTY_PARAM = Param('value', 'float', None, optional=True, field_dependent=True, state_dependent=True,
                               help='Not a property of any registered physics; clear it to remove it',
                               tip='Not a property of any physics this program knows, for example from an older '
                                   'file.\n\nClear the field to remove it.')
DISPERSION_TITLE = 'Frequency dependence (dispersion poles)'
INHERIT_POLES_LABEL = 'Use the library poles'
CRYSTAL_TITLE = 'Crystal data (elastic, piezoelectric)'
CRYSTAL_ENTRIES = tuple((name, CRYSTAL_LABELS.get(name, name)) for name in CRYSTALS)
CRYSTAL_ITEM_TIPS = {name: f'Crystal class {data.crystal_class}. Data: {data.reference}.'
                     for name, data in CRYSTALS.items()}
CRYSTAL_PLANE_ENTRIES = tuple((plane, CRYSTAL_PLANE_LABELS.get(plane, plane)) for plane in PLANES)


def library_label(name) -> str:
    """Text of a library entry in lists (the drop-downs, the tree's menu): a variant stands indented below its parent
    with what differs (no-break spaces: HTML drops the others)."""
    difference = material_library.REGISTRY[name].variant
    return f'\u00a0\u00a0\u00a0\u00a0{name}: {difference}' if difference else name


def library_entries() -> list:
    """(value, label) of the Library drop-down: (none), then materials.library_order (a parent before its variants)."""
    return [(None, '(none)')] + [(name, library_label(name)) for name in material_library.library_order()]


def library_tips() -> dict:
    return {key: library_material.summary for key, library_material in material_library.REGISTRY.items()}


def present_physics_types(registry, spec) -> list:
    names = {physics.type for physics in spec.physics}
    return [physics_type for physics_type in registry.physics_types() if physics_type.name in names]


def crystal_group_shown(registry, spec, material) -> bool:
    """The crystal data group: while set, or when a physics of the model has piezoelectric material properties."""
    return (material_library.crystal_entry(material.dispersion) is not None
            or any(param.name in PIEZO_PROPERTIES for physics_type in present_physics_types(registry, spec)
                   for param in physics_type.material_properties))


def dispersion_group_shown(registry, spec, material) -> bool:
    """The dispersion group: while the material has own poles, or when a physics of the model uses dispersion."""
    return has_own_poles(material.dispersion) or any(physics_type.uses_dispersion
                                                     for physics_type in present_physics_types(registry, spec))


def material_property_groups(registry, spec, material) -> tuple:
    """(groups, unknown keys) of the material property editors: one (type name, title, in model, params) per present
    physics type (spec order), then the other registered types ('(not in the model)'), each with its own
    material_properties minus names already shown; unknown keys: stored properties no type declares."""
    properties = material.properties if isinstance(material.properties, dict) else {}
    registered = {physics_type.name: physics_type for physics_type in registry.physics_types()}
    present_names = list(dict.fromkeys(physics.type for physics in spec.physics if physics.type in registered))
    ordered = [(registered[type_name], True) for type_name in present_names]
    ordered += [(physics_type, False) for type_name, physics_type in registered.items()
                if type_name not in present_names]
    shown, groups = set(), []
    for physics_type, in_model in ordered:
        params = [replace(param, optional=True) for param in physics_type.material_properties
                  if param.name not in shown]
        if not params:
            continue
        shown.update(param.name for param in params)
        groups.append((physics_type.name, physics_type.label if in_model
                       else f'{physics_type.label}  (not in the model)', in_model, params))
    return groups, [key for key in properties if key not in shown]


def property_placeholder(param, inherited) -> str:
    """Grey placeholder of a material property editor: the inherited value text, else the default."""
    if inherited is None:
        return f'{value_text(param.default)}  (default)' if param.default is not None else ''
    return inherited


def table_placeholder(param, inherited) -> str:
    """Grey placeholder of a 'table' material property editor: its columns (one row per line), after the inherited
    text ('N-row table  (library)') when an empty editor falls back to one."""
    columns = ', '.join(f'{name} [{unit}]' if unit else name for name, unit in param.columns)
    text = f'{columns}  (one row per line)'
    return text if inherited is None else f'{inherited}; empty uses it. {text}'


def bool_property_value(param, value):
    """Value a 'bool' material property editor shows: the stored bool, else (unset) its default."""
    return param.default if value is None else value


def dispersion_state(material) -> tuple:
    """(inherited, library poles text or None, error or None, own pole rows [(index, number, pole)]) of the
    dispersion group."""
    if material.dispersion is None:
        library_material = library_material_of(material.library)
        library_poles = library_material.dispersion_models() if library_material is not None else []
        return True, describe_poles(library_poles) if library_poles else NO_POLES_TEXT, None, []
    if not isinstance(material.dispersion, list):
        return False, None, f'Dispersion must be a list of poles, got {material.dispersion!r}', []
    rows, number = [], 0
    for index, pole in enumerate(material.dispersion):
        if is_crystal_entry(pole):   # edited in the crystal data group
            continue
        number += 1
        rows.append((index, number, pole))
    return False, None, None, rows


def pole_fields(pole) -> tuple:
    """(model, field Params or None) of a dispersion pole (None: unsupported, with pole_error)."""
    model = pole.get('model') if isinstance(pole, dict) else None
    return model, DISPERSION_POLE_PARAMS.get(model)


def pole_error(pole) -> str:
    return f"Unsupported pole {pole!r}; the model must be one of {', '.join(DISPERSION_POLE_PARAMS)}."


# ---- edits: apply(spec) functions of document.mutate (section 'materials') ----
def material_library_edit(material_name, library):
    return lambda spec: setattr(spec.material(material_name), 'library', library)


def material_property_edit(material_name, key, value):
    """apply setting a material property (None removes it)."""
    def apply(spec):
        properties = spec.material(material_name).properties
        if value is None:
            properties.pop(key, None)
        else:
            properties[key] = value
    return apply


def material_selection_edit(material_name, entities):
    return lambda spec: setattr(spec.material(material_name), 'selection', entities)


def dispersion_inherit_edit(material_name, inherit):
    """apply of 'Use the library poles': on, null dispersion; off, an editable copy of the library poles."""
    def apply(spec):
        material = spec.material(material_name)
        if inherit:
            if material_library.crystal_entry(material.dispersion) is not None:
                raise ValueError(INHERIT_WITH_CRYSTAL_TIP)
            material.dispersion = None
        else:
            library_material = library_material_of(material.library)
            material.dispersion = library_material.dispersion_models() if library_material is not None else []
    return apply


def add_pole_edit(material_name, model):
    def apply(spec):
        material = spec.material(material_name)
        if not isinstance(material.dispersion, list):
            raise ValueError('uncheck "Use the library poles" first')
        material.dispersion.append(default_pole(model))
    return apply


def remove_pole_edit(material_name, index):
    def apply(spec):
        poles = spec.material(material_name).dispersion
        if not isinstance(poles, list) or not 0 <= index < len(poles):
            raise KeyError(f"pole {index + 1} of material '{material_name}' no longer exists")
        del poles[index]
    return apply


def pole_model_edit(material_name, index, old_model, new_model):
    """apply switching a pole's model: the values reset except the damping rate."""
    def apply(spec):
        pole = pole_at(spec, material_name, index, old_model)
        replacement = default_pole(new_model)
        if 'gamma' in pole and 'gamma' in replacement:   # nk_fit has no damping rate
            replacement['gamma'] = pole['gamma']
        spec.material(material_name).dispersion[index] = replacement
    return apply


def pole_field_edit(material_name, index, model, field_name, value):
    def apply(spec):
        pole = pole_at(spec, material_name, index, model)
        if value is None:   # an emptied optional field (eps_inf) falls back to its default
            pole.pop(field_name, None)
        else:
            pole[field_name] = value
    return apply


def add_crystal_edit(material_name):
    """apply appending the default crystal entry (YZ lithium niobate); inherited library poles become an editable
    copy."""
    def apply(spec):
        material = spec.material(material_name)
        if material_library.crystal_entry(material.dispersion) is not None:
            raise ValueError('the material already uses crystal data')
        if material.dispersion is None:
            library_material = library_material_of(material.library)
            material.dispersion = library_material.dispersion_models() if library_material is not None else []
        if not isinstance(material.dispersion, list):
            raise ValueError(f'dispersion must be a list of poles, got {material.dispersion!r}')
        material.dispersion.append({**DEFAULT_CRYSTAL_ENTRY, 'euler_deg': list(DEFAULT_CRYSTAL_ENTRY['euler_deg']),
                                    'plane': FULL_PLANE if spec.is_3d else SAGITTAL_PLANE})
    return apply


def remove_crystal_edit(material_name):
    def apply(spec):
        entry = crystal_entry_at(spec, material_name)
        material = spec.material(material_name)
        material.dispersion = [pole for pole in material.dispersion if pole is not entry]
    return apply


def crystal_value_edit(material_name, key, value):
    """apply setting 'crystal' or 'plane' of the material's crystal entry."""
    if key not in ('crystal', 'plane'):
        raise ValueError(f'unknown crystal entry key {key!r}')

    def apply(spec):
        crystal_entry_at(spec, material_name)[key] = value
    return apply


def crystal_angle_edit(material_name, index, value):
    def apply(spec):
        entry = crystal_entry_at(spec, material_name)
        angles = [0.0 if angle is None else angle for angle in crystal_angles(entry)]
        angles[index] = value
        entry['euler_deg'] = angles
    return apply


def crystal_cut_edit(material_name, cut):
    """apply setting the Euler angles of a cut preset (None, 'Custom angles', changes nothing: returns None)."""
    if cut is None:
        return None
    cut = list(cut)

    def apply(spec):
        crystal_entry_at(spec, material_name)['euler_deg'] = cut
    return apply
