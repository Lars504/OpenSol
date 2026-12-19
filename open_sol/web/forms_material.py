"""Material forms of the browser GUI (web.forms_schema's protocol, web.forms_core): the Materials root and the
material form with its property groups, crystal data and dispersion poles (mirrors gui.material_form; texts, rules
and edits from app_state.material_form)."""
from .. import materials as material_library
from ..app_state.document import CHIP_LAYER_FEATURE, chip_layer_indices
from ..app_state.form_text import value_text
from ..app_state.material_form import (
    CRYSTAL_ANGLE_TIPS, CRYSTAL_ANGLES_TIP, CRYSTAL_CUT_TIP, CRYSTAL_CUTS, CRYSTAL_ENTRIES, CRYSTAL_ITEM_TIPS,
    CRYSTAL_NAME_TIP, CRYSTAL_PLANE_ENTRIES, CRYSTAL_PLANE_TIP, CRYSTAL_TIP, CRYSTAL_TITLE, DISPERSION_TITLE,
    INHERIT_POLES_LABEL, INHERIT_POLES_TIP, INHERIT_WITH_CRYSTAL_TIP, LIBRARY_TIP, MATERIALS_INTRO, NO_CRYSTAL_TEXT,
    NO_POLES_TEXT, POLE_MODEL_ENTRIES, POLE_MODEL_TIP, PROPERTIES_HINT, UNKNOWN_PROPERTY_PARAM, add_crystal_edit,
    add_pole_edit, crystal_angle_edit, crystal_angles, crystal_cut, crystal_cut_edit, crystal_group_shown,
    crystal_summary, crystal_value_edit, dispersion_group_shown, dispersion_inherit_edit, dispersion_state,
    inherited_placeholders, library_entries, library_tips, material_library_edit, material_property_edit,
    material_property_groups, material_selection_edit, pole_error, pole_field_edit, pole_fields, pole_model_edit,
    property_placeholder, remove_crystal_edit, remove_pole_edit, bool_property_value, table_placeholder)
from ..materials.crystal_tensors import SAGITTAL_PLANE
from ..model.expressions import error_message
from .forms_core import choice_field, plain_number, selection_field

_LIBRARY_SEARCH = 'Search materials…'


def _build_materials_root(form):
    """Intro, Add blank material, and a library drop-down whose choice adds that library material."""
    document = form.document
    form.summary = MATERIALS_INTRO
    fields = form.section()

    def add(library):
        try:
            document.add_material(library)
        except (ValueError, KeyError) as exc:
            raise type(exc)(f'Add material: {error_message(exc)}') from None
        return True
    form.button(fields, 'add.blank', 'Add blank material', lambda _value: add(None))
    entries = [(None, 'Choose a library material…')] + [(key, key) for key in sorted(material_library.REGISTRY)]
    field = choice_field('add.library', 'Add from library', entries, None, LIBRARY_TIP, item_tips=library_tips())
    field['search'] = _LIBRARY_SEARCH
    field['choices'][0]['prompt'] = True
    form.add(fields, field, lambda library: add(library) if library is not None else False)


def _chip_layers(form, material):
    """'Chip layers' section: is the material's layer etched away or the waveguide (ModelDocument.add_chip_layers), for
    each 2D physics that takes layer stacks; a hint before any physics exists, a note once the stacks are set up."""
    spec = form.spec
    if spec.is_3d or not material.selection or 'all' in material.selection:
        return
    name = material.name
    intro = ('Is the drawing a chip seen from above? Say what this layer is. The refractive indices come from the '
             'materials. It adds two effective index features under the physics: set the film thickness in each.')
    if not spec.physics:
        form.note(form.section('Chip layers', intro, key='chip'), 'chip.no_physics',
                  'Add an electromagnetic physics first.')
        return
    stacked = []
    for physics in spec.physics:
        try:
            feature_types = form.registry.physics_type(physics.type).features
        except KeyError:   # an unknown type: validation reports it
            continue
        if any(feature_type.name == CHIP_LAYER_FEATURE for feature_type in feature_types):
            stacked.append(physics)
    if not stacked:
        return
    fields = form.section('Chip layers', intro, key='chip')
    for physics in stacked:
        suffix = f' ({physics.name})' if len(stacked) > 1 else ''
        if any(feature.type == CHIP_LAYER_FEATURE for feature in physics.features):
            form.note(fields, f'chip.{physics.name}.done', f'Already set up{suffix}: change the film thicknesses in '
                                                           'the effective index features under Physics.')
            continue
        for key, text, layer_is_etched, tip in (
                ('etched', f'{name} is etched away', True,
                 'The drawn shapes are trenches: the film is thinner there and full thickness everywhere else.'),
                ('kept', f'{name} is the waveguide', False,
                 'The drawn shapes keep the full film: the film is etched everywhere else.')):
            try:
                indices = chip_layer_indices(spec, name, layer_is_etched)
            except ValueError as exc:   # both choices need the same two materials
                form.note(fields, f'chip.{physics.name}.missing', error_message(exc))
                break
            stack = ', '.join(f'{role} {indices[key_name][0]} (n = {indices[key_name][1]:.4g})' for role, key_name in (
                ('film', 'n_film'), ('cover', 'n_cover'), ('substrate', 'n_substrate')))
            tip = f'{tip}\n\nUses: {stack}. Another substrate: change its index in both features.'
            form.button(fields, f'chip.{physics.name}.{key}', text + suffix,
                        _add_chip_layers(form.document, physics.name, name, layer_is_etched), tip=tip)


def _add_chip_layers(document, physics_name, material_name, layer_is_etched):
    def apply(_value):
        document.add_chip_layers(physics_name, material_name, layer_is_etched)
        return True
    return apply


def _build_material(form):
    spec = form.spec
    name = form.path[1]
    material = spec.material(name)

    def commit(apply, label):
        return form.mutate('materials', apply, label)
    fields = form.section()
    form.name_field(fields)
    library_field = choice_field('library', 'Library', library_entries(), material.library, LIBRARY_TIP,
                                 item_tips=library_tips())
    library_field['search'] = _LIBRARY_SEARCH
    form.add(fields, library_field,
             lambda library: commit(material_library_edit(name, library), f'Set {name} library'))
    form.add(form.section('Selection'), selection_field(spec, 'selection', 'Domains', 'domain', material.selection),
             lambda entities: commit(material_selection_edit(name, entities), f'Select domains of {name}'))
    _chip_layers(form, material)
    _properties(form, name, material, commit)
    if crystal_group_shown(form.registry, spec, material):
        _crystal(form, name, material, commit)
    if dispersion_group_shown(form.registry, spec, material):
        _dispersion(form, name, material, commit)


def _properties(form, name, material, commit):
    """One section per present physics type, then the other registered types (collapsed unless holding a value),
    placeholders showing the library / crystal value; unknown stored keys last."""
    properties = material.properties if isinstance(material.properties, dict) else {}
    placeholders = inherited_placeholders(material)
    groups, unknown_keys = material_property_groups(form.registry, form.spec, material)

    def setter(key):
        return lambda value: commit(material_property_edit(name, key, value), f'Set {name}.{key}')
    for type_name, title, in_model, params in groups:
        holds_value = any(properties.get(param.name) is not None for param in params)
        fields = form.section(title, key=f'properties.{type_name}', collapsible=not in_model,
                              collapsed=not in_model and not holds_value)
        for param in params:
            raw = properties.get(param.name)
            if param.kind == 'bool':   # a merge directive (use_library_curve): unset shows its default
                raw, extra = bool_property_value(param, raw), {}
            elif param.kind == 'table':   # the library text ('N-row table  (library)') before the columns
                extra = {'placeholder': table_placeholder(param, placeholders.get(param.name))}
            else:
                extra = {'placeholder': property_placeholder(param, placeholders.get(param.name))}
            form.param(fields, param, raw, f'property.{param.name}', setter(param.name), **extra)
    if unknown_keys:
        fields = form.section('Unknown properties', key='properties.unknown')
        for key in unknown_keys:
            form.param(fields, UNKNOWN_PROPERTY_PARAM, properties[key], f'property.{key}', setter(key),
                       label=str(key))
    form.note(form.section('', key='properties.hint'), 'properties.hint', PROPERTIES_HINT)


def _crystal(form, name, material, commit):
    """'Crystal data' section of the material's crystal dispersion entry (or Use crystal data)."""
    fields = form.section(CRYSTAL_TITLE, key='crystal')
    entry = material_library.crystal_entry(material.dispersion)
    if entry is None:
        form.note(fields, 'crystal.none', NO_CRYSTAL_TEXT)
        form.button(fields, 'crystal.add', 'Use crystal data',
                    lambda _value: commit(add_crystal_edit(name), f'Add crystal data to {name}'), tip=CRYSTAL_TIP)
        return
    form.add(fields, choice_field('crystal.crystal', 'Crystal', list(CRYSTAL_ENTRIES), entry.get('crystal'),
                                  CRYSTAL_NAME_TIP, item_tips=CRYSTAL_ITEM_TIPS),
             lambda value: commit(crystal_value_edit(name, 'crystal', value), f'Set {name} crystal crystal'))

    def set_cut(cut):
        apply = crystal_cut_edit(name, cut)
        return False if apply is None else commit(apply, f'Set {name} crystal cut')   # Custom: nothing to set
    form.add(fields, choice_field('crystal.cut', 'Cut', list(CRYSTAL_CUTS), crystal_cut(entry), CRYSTAL_CUT_TIP),
             set_cut)
    for index, (angle, tip) in enumerate(zip(crystal_angles(entry), CRYSTAL_ANGLE_TIPS)):
        form.add(fields, {'key': f'crystal.angle.{index}', 'label': f'Euler angle {index + 1}', 'unit': 'deg',
                          'kind': 'number', 'value': angle, 'text': value_text(angle),
                          'tip': f'{tip}\n\n{CRYSTAL_ANGLES_TIP}',
                          'issue': None if angle is not None else 'the Euler angles must be a list of three numbers'},
                 lambda value, index=index: commit(crystal_angle_edit(name, index, value),
                                                   f'Set {name} crystal Euler angle {index + 1}'),
                 parse=plain_number())
    form.add(fields, choice_field('crystal.plane', 'Model plane', list(CRYSTAL_PLANE_ENTRIES),
                                  entry.get('plane', SAGITTAL_PLANE), CRYSTAL_PLANE_TIP),
             lambda value: commit(crystal_value_edit(name, 'plane', value), f'Set {name} crystal plane'))
    text, problem = crystal_summary(entry)
    form.note(fields, 'crystal.summary', problem or text, level='error' if problem else 'hint')
    form.button(fields, 'crystal.remove', 'Remove crystal data',
                lambda _value: commit(remove_crystal_edit(name), f'Remove crystal data of {name}'))


def _dispersion(form, name, material, commit):
    fields = form.section(DISPERSION_TITLE, key='dispersion')
    has_crystal = material_library.crystal_entry(material.dispersion) is not None
    field = form.add(fields, {'key': 'dispersion.inherit', 'label': INHERIT_POLES_LABEL, 'kind': 'bool',
                              'value': material.dispersion is None,
                              'tip': INHERIT_POLES_TIP + (f'\n\n{INHERIT_WITH_CRYSTAL_TIP}' if has_crystal else '')},
                     lambda inherit: commit(dispersion_inherit_edit(name, bool(inherit)), f'Set {name} dispersion'))
    if has_crystal:   # null dispersion cannot hold the crystal entry
        form.disable(field, INHERIT_WITH_CRYSTAL_TIP)
    inherited, library_text, error, rows = dispersion_state(material)
    if inherited:
        form.note(fields, 'dispersion.library', library_text)
        return
    if error:
        form.note(fields, 'dispersion.error', error, level='error')
        return
    ctx = form.ctx
    for index, number, pole in rows:
        key = f'pole.{index}'
        sub = form.section(f'Pole {number}', key=key, level=1)
        model, params = pole_fields(pole)
        if params is None:
            form.note(sub, f'{key}.error', pole_error(pole), level='error')
        else:
            form.add(sub, choice_field(f'{key}.model', 'Model', list(POLE_MODEL_ENTRIES), model, POLE_MODEL_TIP),
                     lambda new_model, index=index, model=model: commit(
                         pole_model_edit(name, index, model, new_model), f'Set pole {index + 1} model of {name}'))
            for param in params:
                form.param(sub, param, pole.get(param.name), f'{key}.{param.name}',
                           lambda value, index=index, model=model, field_name=param.name: commit(
                               pole_field_edit(name, index, model, field_name, value),
                               f'Set pole {index + 1} {field_name} of {name}'), ctx)
        form.button(sub, f'{key}.remove', 'Remove pole',
                    lambda _value, index=index: commit(remove_pole_edit(name, index),
                                                       f'Remove pole {index + 1} of {name}'))
    end = form.section('', key='dispersion.add', level=1)
    if not rows:
        form.note(end, 'dispersion.none', NO_POLES_TEXT)
    for model, model_label in POLE_MODEL_ENTRIES:
        form.button(end, f'pole.add.{model}', f'Add {model_label} pole',
                    lambda _value, model=model: commit(add_pole_edit(name, model), f'Add {model} pole to {name}'))


BUILDERS = {'materials': _build_materials_root, 'material': _build_material}
