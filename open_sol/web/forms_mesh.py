"""Mesh forms of the browser GUI (web.forms_schema's protocol, web.forms_core): the Meshes overview and the mesh form
with its size, refinement and per-axis editors, Build mesh of element meshes and the estimate (mirrors
gui.mesh_form; texts, rules and edits from app_state.mesh_form)."""
from functools import partial

from ..app_state.mesh_form import (
    ADD_REFINEMENT_BLOCKER, AUTOMATIC_REFINEMENT_TIP, AXIS_CELL_MODES, AXIS_CELLS_TIP, AXIS_EDGES, AXIS_MAX_RATIO,
    BAND_PARAMS, BANDS_TIP, BANDS_UNUSED_TIP, EDIT_AUTOMATIC_SIZES_TIP, MEMORY_OVERRIDE, MESH_AXES_TITLE,
    MESH_SIZE_POINTS_TIP, MESH_UNUSED_TEXT, MESH_USERS_TIP, MESHES_INTRO, REFINED_MODE_ONLY, REFINEMENT_AXIS_DX,
    REFINEMENT_AXIS_TIP, REFINEMENT_DX, REFINEMENT_MARGIN, REFINEMENT_OBJECT_TIP, REFINEMENT_WHERE_ENTRIES,
    REFINEMENT_WHERE_TIP, REFINEMENTS_TITLE, RESET_AUTOMATIC_SIZES_TIP, SEGMENT_PARAMS, SEGMENT_PROFILE_ENTRIES,
    SEGMENT_PROFILE_TIP, add_mesh_axis_edit, add_mesh_band_edit, add_mesh_segment_edit, add_refinement_edit,
    automatic_sizes_state, axis_cell_mode, element_build_status, element_build_texts, element_mesh_text,
    memory_override_edit, memory_override_offered, memory_override_value, mesh_adders, mesh_axes_hint,
    mesh_axes_shown, mesh_axis_adders, mesh_axis_cells_edit, mesh_axis_edit, mesh_axis_item_edit, mesh_badge_text,
    mesh_estimate_text, mesh_form_numbers, mesh_form_params, mesh_methods_lines, mesh_user_entries, mesh_users,
    mesh_users_edit, mesh_value_edit, mesh_values, meshes_overview_rows, refined_mode, refinement_axes,
    refinement_edit, refinement_rows, remove_mesh_axis_edit, remove_mesh_axis_item_edit, remove_refinement_edit,
    reset_automatic_offered, size_points_text, whole_model_estimate_text)
from ..app_state.mesh_texts import mesh_color
from ..app_state.node_forms import MESH_MODE_LABEL, set_mesh_mode
from ..model.expressions import error_message
from ..model.schema import FREE_MESH_KINDS
from .forms_core import choice_field, names_field


def _op(form, operation, label):
    def apply(_value):
        try:
            operation()
        except (ValueError, KeyError) as exc:
            raise type(exc)(f'{label}: {error_message(exc)}') from None
        return True
    return apply


def _build_meshes_root(form):
    """Intro, one line per mesh (swatch, kind, size, the physics on it), Add mesh buttons, the whole model's
    estimate."""
    document = form.document
    form.summary = MESHES_INTRO
    fields = form.section('Meshes')
    for name, color, default, size, users in meshes_overview_rows(document):
        form.note(fields, f'mesh.{name}', f"{name}{' (default)' if default else ''}: {size}; used by "
                                          f'{users or MESH_UNUSED_TEXT}', level='info', swatch=color)
    for kind, label, problem in mesh_adders(form.spec):
        form.button(fields, f'add.{kind}', label, _op(form, partial(document.add_mesh, kind), 'Add mesh'),
                    reason=problem)
    form.note(form.section('Estimate (whole model)'), 'estimate', whole_model_estimate_text(document))


def _build_mesh(form):
    document, spec = form.document, form.spec
    name = form.path[1]
    mesh_spec = spec.mesh_by_name(name)
    form.summary = mesh_badge_text(spec, name)
    fields = form.section()
    form.note(fields, 'badge', form.summary, level='info', swatch=mesh_color(spec, name))
    form.name_field(fields)
    form.add(fields, names_field('users', 'Used by', mesh_user_entries(form.registry, spec), mesh_users(spec, name),
                                 MESH_USERS_TIP),
             lambda checked: form.mutate('physics', mesh_users_edit(name, checked), 'Set the physics of a mesh'))
    _mesh_settings(form, name, mesh_spec)
    if mesh_spec.mode == 'auto':
        text, enabled, mode = automatic_sizes_state(document, name)
        sizes = form.section('Automatic sizes')
        form.note(sizes, 'auto.sizes', text)
        form.button(sizes, 'auto.edit', 'Edit these sizes', _mode_setter(form, name, mode),
                    tip=EDIT_AUTOMATIC_SIZES_TIP, reason='' if enabled else text)
    points_text = size_points_text(mesh_spec)
    if points_text:
        form.note(form.section('', key='size_points'), 'size_points', points_text, tip=MESH_SIZE_POINTS_TIP)
    _refinements(form, name, mesh_spec)
    if mesh_axes_shown(mesh_spec):
        _mesh_axes(form, name, mesh_spec)
    methods = mesh_methods_lines(document, mesh_spec)
    if methods:
        method_fields = form.section('Methods on this mesh')
        for index, (physics_name, type_label, text, problems) in enumerate(methods):
            form.note(method_fields, f'method.{index}', f'{physics_name} ({type_label}): {text}', level='info')
            for number, problem in enumerate(problems):
                form.note(method_fields, f'method.{index}.{number}', f'Warning: {problem}', level='warning')
    if mesh_spec.kind in FREE_MESH_KINDS:
        _element_build(form, name, mesh_spec.kind)
    estimate = form.section('Estimate')
    text, error = mesh_estimate_text(document, name)
    form.note(estimate, 'estimate', error or text, level='error' if error else 'hint')
    if memory_override_offered(document, name):
        form.param(estimate, MEMORY_OVERRIDE, memory_override_value(spec), 'memory_override',
                   lambda overridden: form.mutate(*memory_override_edit(bool(overridden))))


def _mode_setter(form, name, mode=None):
    """apply of a mesh mode edit (node_forms.set_mesh_mode): (changed, note) of the filled-in sizes."""
    def apply(value):
        try:
            return set_mesh_mode(form.document, name, mode if mode is not None else value)
        except (ValueError, KeyError) as exc:   # ExpressionError is a ValueError
            raise ValueError(f'{MESH_MODE_LABEL}: {error_message(exc)}') from None
    return apply


def _mesh_settings(form, name, mesh_spec):
    """'Mesh' section: the MESH_PARAMS fields with the derived placeholders, empty read-backs and greyed rows."""
    fields = form.section('Mesh')
    ctx = form.ctx
    form.param_fields(fields, mesh_form_params(form.spec, mesh_spec), mesh_values(mesh_spec), ctx, 'mesh.',
                      lambda attribute: (_mode_setter(form, name) if attribute == 'mode'
                                         else lambda value: form.mutate(*mesh_value_edit(name, attribute, value))))
    placeholders, empty_values, enabled = mesh_form_numbers(form.document, mesh_spec)
    by_name = {field['key'][len('mesh.'):]: field for field in fields}
    params = {param.name: param for param in mesh_form_params(form.spec, mesh_spec)}
    for attribute, text in placeholders.items():
        if attribute in by_name:
            by_name[attribute]['placeholder'] = text
    for attribute, value in empty_values.items():
        field = by_name.get(attribute)
        if field is not None and field.get('value') is None and value is not None:
            field['readback'] = ctx.readback(params[attribute], value) or ''
    for attribute, flag in enabled.items():
        if attribute in by_name and not flag:
            form.disable(by_name[attribute])


def _refinements(form, name, mesh_spec):
    spec = form.spec
    disabled = '' if refined_mode(mesh_spec) else REFINED_MODE_ONLY
    form.section(REFINEMENTS_TITLE, key='refinements', disabled=disabled)
    objects = [(geometry_object.name, geometry_object.name) for geometry_object in spec.geometry]
    for index, refinement, per_axis, where_shown in refinement_rows(spec, mesh_spec):
        object_name = refinement.object
        key = f'refinement.{index}'
        sub = form.section(f'Refinement {index + 1}', AUTOMATIC_REFINEMENT_TIP if refinement.automatic else '',
                           key=key, level=1, disabled=disabled)

        def setter(attribute, index=index, object_name=object_name):
            return lambda value: form.mutate('mesh', refinement_edit(name, index, object_name, attribute, value),
                                             f'Set refinement {index + 1} {attribute}')
        form.add(sub, choice_field(f'{key}.object', 'Object', objects, object_name, REFINEMENT_OBJECT_TIP),
                 setter('object'))
        form.param(sub, REFINEMENT_DX, refinement.dx, f'{key}.dx', setter('dx'))
        form.param(sub, REFINEMENT_MARGIN, refinement.margin, f'{key}.margin', setter('margin'),
                   placeholder='three times the cell size')
        if per_axis:
            for axis in refinement_axes(spec, refinement):
                param = REFINEMENT_AXIS_DX[axis]
                form.param(sub, param, getattr(refinement, param.name), f'{key}.{param.name}', setter(param.name),
                           placeholder='cell size', label=f'Cell size {axis}', tip=REFINEMENT_AXIS_TIP)
        if where_shown:
            form.add(sub, choice_field(f'{key}.where', 'Refine', list(REFINEMENT_WHERE_ENTRIES), refinement.where,
                                       REFINEMENT_WHERE_TIP), setter('where'))
        form.button(sub, f'{key}.remove', 'Remove',
                    lambda _value, index=index, object_name=object_name: form.mutate(
                        'mesh', remove_refinement_edit(name, index, object_name), f'Remove refinement {index + 1}'),
                    tip='Remove this refinement')
    end = form.section('', key='refinements.add', disabled=disabled)
    form.button(end, 'refinement.add', 'Add refinement',
                lambda _value: form.mutate('mesh', add_refinement_edit(name, form.document.parameters()),
                                           'Add refinement'),
                reason='' if spec.geometry else ADD_REFINEMENT_BLOCKER)
    if reset_automatic_offered(mesh_spec):
        form.button(end, 'refinement.reset', 'Reset to automatic sizes', _mode_setter(form, name, 'auto'),
                    tip=RESET_AUTOMATIC_SIZES_TIP)


def _mesh_axes(form, name, mesh_spec):
    """MeshSpec.axes: one sub-section per entry (growth ratio, cells mode, edges / segments, bands), Add buttons."""
    ctx = form.ctx
    disabled = '' if refined_mode(mesh_spec) else REFINED_MODE_ONLY
    form.section(MESH_AXES_TITLE, mesh_axes_hint(mesh_spec), key='axes', disabled=disabled)

    def commit(apply, label):
        return form.mutate('mesh', apply, label)
    for index, axis_spec in enumerate(mesh_spec.axes):
        axis = axis_spec.axis
        key = f'axis.{index}'
        sub = form.section(f'Axis {axis}', key=key, level=1, disabled=disabled)

        def setter(attribute, index=index, axis=axis):
            return lambda value: commit(mesh_axis_edit(name, index, axis, attribute, value),
                                        f'Set axis {axis} {attribute}')
        form.param(sub, AXIS_MAX_RATIO, axis_spec.max_ratio, f'{key}.max_ratio', setter('max_ratio'),
                   placeholder='the mesh maximum growth ratio')
        mode = axis_cell_mode(axis_spec)
        form.add(sub, choice_field(f'{key}.cells', 'Cells', list(AXIS_CELL_MODES), mode, AXIS_CELLS_TIP),
                 lambda value, index=index, axis=axis: commit(
                     mesh_axis_cells_edit(form.document, name, index, axis, value), f'Set axis {axis} cells'))
        if mode == 'edges':
            form.param(sub, AXIS_EDGES, axis_spec.edges, f'{key}.edges', setter('edges'), ctx)
        elif mode == 'segments':
            _axis_items(form, name, index, axis, 'segments', axis_spec.segments, disabled)
        _axis_items(form, name, index, axis, 'bands', axis_spec.bands,
                    disabled or ('' if mode == 'graded' else BANDS_UNUSED_TIP))
        end = form.section('', key=f'{key}.end', level=1, disabled=disabled)
        form.button(end, f'{key}.remove', f'Remove {axis} options',
                    lambda _value, index=index, axis=axis: commit(remove_mesh_axis_edit(name, index, axis),
                                                                  f'Remove {axis} axis options'))
    adders = mesh_axis_adders(form.spec, mesh_spec)
    if adders:
        end = form.section('', key='axes.add', disabled=disabled)
        for axis in adders:
            form.button(end, f'axis.add.{axis}', f'Add {axis} options',
                        lambda _value, axis=axis: commit(add_mesh_axis_edit(name, axis), f'Add {axis} axis options'))


def _axis_items(form, name, index, axis, list_name, items, disabled):
    """Bands or segments of one axis: a sub-section each (its fields and Remove), then the Add button."""
    noun = list_name[:-1]
    params = BAND_PARAMS if list_name == 'bands' else SEGMENT_PARAMS
    if list_name == 'bands':
        form.section('Refined bands', BANDS_TIP, key=f'axis.{index}.bands', level=2, disabled=disabled)
    for item_index, item in enumerate(items):
        key = f'axis.{index}.{list_name}.{item_index}'
        sub = form.section(f'{noun.capitalize()} {item_index + 1}', key=key, level=2, disabled=disabled)

        def setter(attribute, item_index=item_index):
            return lambda value: form.mutate('mesh', mesh_axis_item_edit(name, index, axis, list_name, item_index,
                                                                         attribute, value),
                                             f'Set axis {axis} {noun} {item_index + 1} {attribute}')
        for param in params:
            form.param(sub, param, getattr(item, param.name), f'{key}.{param.name}', setter(param.name),
                       **({'placeholder': 'axis end'} if list_name == 'segments' and param is params[0] else {}))
            if list_name == 'segments' and param is params[1]:
                form.add(sub, choice_field(f'{key}.profile', 'Spacing', list(SEGMENT_PROFILE_ENTRIES), item.profile,
                                           SEGMENT_PROFILE_TIP), setter('profile'))
        form.button(sub, f'{key}.remove', f'Remove {noun}',
                    lambda _value, item_index=item_index: form.mutate(
                        'mesh', remove_mesh_axis_item_edit(name, index, axis, list_name, item_index),
                        f'Remove {noun} {item_index + 1} of axis {axis}'))
    end = form.section('', key=f'axis.{index}.{list_name}.add', level=2, disabled=disabled)
    adder = add_mesh_band_edit if list_name == 'bands' else add_mesh_segment_edit
    form.button(end, f'axis.{index}.{list_name}.add', f'Add {noun}',
                lambda _value: form.mutate('mesh', adder(name, index, axis, form.document.parameters()),
                                           f'Add {noun} to axis {axis}'))


# ---- Build mesh (element meshes): POST /api/mesh/preview, its result kept per app in forms_state ----
def _element_build(form, name, kind):
    app = form.app
    title, tip, _noun = element_build_texts(kind)
    fields = form.section(title)
    build = app.forms_state['mesh_builds'].get(name)
    if build is not None and build['generation'] != app.document_generation:
        build = None
    key = form.document.element_mesh_key(name)[0]
    pending = build is not None and build['pending']
    current = build is not None and not pending and build['key'] == key
    status = element_build_status(kind, pending, build['failure'] if current else '',
                                  build['text'] if current else '', build is not None and not current and not pending)
    form.add(fields, {'key': 'build', 'label': '', 'kind': 'button', 'text': 'Build mesh', 'tip': tip,
                      'reason': 'Meshing…' if pending else '', 'value': True},
             None if pending else partial(_build_mesh_now, name), unlocked=True)
    form.note(fields, 'build.status', status, level='error' if current and build['failure'] else 'hint')


def _build_mesh_now(name, app, _value):
    """Unlocked apply of Build mesh: the mesh_api preview route (worker call, outside the document lock); its
    counts, quality or failure go to app.forms_state for the form's status line."""
    from .server import Request   # the server module imports the extensions: no import cycle at load time
    handler = app.find_route('POST', '/api/mesh/preview')
    if handler is None:
        raise RuntimeError('no POST /api/mesh/preview route: the mesh_api extension is not registered')
    builds = app.forms_state['mesh_builds']
    with app.doc_lock:
        generation = app.document_generation
        key, problem = app.document.element_mesh_key(name)
        if key is None:
            raise ValueError(f"Mesh '{name}' cannot be meshed: {problem}")
        builds[name] = {'generation': generation, 'key': key, 'pending': True, 'failure': '', 'text': ''}
    app.broadcast('issues', {})   # the open form shows 'Meshing…'
    try:
        result = handler(app, Request('POST', '/api/mesh/preview', {}, {'mesh': name}, None))
    except Exception as exc:
        builds[name] = {'generation': generation, 'key': key, 'pending': False, 'failure': error_message(exc),
                        'text': ''}
        app.broadcast('issues', {})
        raise
    quality = result.get('quality') or {}
    tetrahedra = 'smallest' in quality
    builds[name] = {'generation': generation, 'key': result.get('key', key), 'pending': False, 'failure': '',
                    'text': element_mesh_text(result['kind'], result['n_elements'], result['n_nodes'],
                                              smallest_quality=quality.get('smallest') if tetrahedra else None,
                                              n_poor=quality.get('n_poor') or 0 if tetrahedra else 0,
                                              min_angle=None if tetrahedra else quality.get('min_angle'))}
    app.broadcast('issues', {})
    return True, result.get('text')


BUILDERS = {'meshes': _build_meshes_root, 'mesh': _build_mesh}
