"""Declarative settings forms of the browser GUI:
GET /api/forms/node?path=<json> describes the form of one tree node, POST /api/forms/edit {path, edit, args} applies
one field edit of it through the document's mutate functions, POST /api/forms/check {path, key, text} checks
uncommitted text (protocol: web.forms_core). This module holds the routes and the model, parameter, geometry,
selection, physics, feature, coupling, solver, study and estimation builders; forms_mesh, forms_material and
forms_results the others. Texts, rules and edits come from app_state (node_forms, study_form, estimation, mesh_form,
material_form, result_settings)."""
from functools import partial

from ..app_state.document import ESTIMATION_NODE, PHYSICS_NODE
from ..app_state.estimation import (CURVE_SIGMA, CURVES_TIP, DATA_FILE_SUFFIXES, DATA_TIP, EDIT_ESTIMATION_TIP,
                                    ESTIMATION_FORM_INTRO, ESTIMATION_INTRO, ESTIMATION_METHOD_LABELS, ESTIMATION_TIP,
                                    INITIAL, LOAD_DATA_TIP, LOWER, MAX_ESTIMATION_RUNS, NO_CURVE_SOURCE_HINT,
                                    NO_DERIVED_VALUE_HINT, PARAMETER_NAME_TIP, PARAMETERS_TIP, REMOVE_ESTIMATION_TIP,
                                    SETTING_ROWS, SOURCE_TIP, TARGET_NAME_TIP, TARGET_SIGMA, TARGET_VALUE,
                                    TARGETS_TIP, UPPER, add_estimation_item_edit, curve_data_edit, curve_sigma_state,
                                    curve_source_entries, estimation_blocker, estimation_entries, estimation_overview_text, estimation_setting_edit, estimation_setting_rows,
                                    estimation_toggle, estimation_value_edit, initial_placeholder, measured_data_info,
                                    measured_data_text, parse_measured_data, read_measured_data,
                                    remove_estimation_item_edit, study_estimation)
from ..app_state.form_text import (SELECTION_KIND_LABELS, parse_stored_cuts, stored_cuts_check, stored_cuts_text,
                                   value_text)
from ..app_state.markdown_html import markdown_html
from ..app_state.mesh_texts import mesh_color
from ..app_state.node_forms import (COUPLING_EVERY_TIP, COUPLING_ROLE_TIPS, COUPLINGS_INTRO, ENABLED_TIP, MAX_EVERY, MODEL_DESCRIPTION_PLACEHOLDER, MODEL_DESCRIPTION_TIP,
                                    MODEL_TITLE_TIP, NEW_MESH_ENTRY, NEW_MESH_TIP, NO_SOLVER_TO_CHOOSE,
                                    PARAMETER_COLUMN_TIPS, PARAMETER_COLUMNS, PARAMETERS_HINT, PHYSICS_EVERY_TIP,
                                    PHYSICS_MESH_TIP, SELECTION_KIND_TIP, SELECTION_SIDE_LABELS, SELECTION_SIDE_TIP,
                                    SELECTIONS_INTRO, SOLVE_FLOW_TIP, SOLVER_COMBO_TIP, SOLVER_DEFAULT_PARAMS,
                                    SOLVER_ROLE_TIP, SOLVER_USED_BY_TIP, SOLVERS_INTRO, assigned_solver,
                                    axis_params, coupling_params, couplings_empty_hint, domain_edit, domain_params,
                                    domain_values,
                                    expression_help_text, feature_params, geometry_object_hint, model_counts,
                                    parameter_edit, parameter_value_text, physics_mesh_entries, physics_mesh_value,
                                    physics_studies_text, remove_parameters_edit, selection_hint,
                                    selection_kind_edit, shown_physics_settings, solver_default_edit,
                                    solver_default_values, solver_entries, solver_in_use_text, solver_roles_in_study,
                                    solver_used_by_text)
from ..app_state.parameter_study import (CORNER_SIGMA_TIP, MAX_SAMPLES_EDIT, MAX_SEED, METHOD_LABELS, METHOD_TIP,
                                         KEEP_RUN_FIELDS_LABEL, KEEP_RUN_FIELDS_TIP, NOMINAL_TIP, PARAMETER_STUDY_HINT, PARAMETER_STUDY_LABEL,
                                         PARAMETER_STUDY_TIP, REUSE_TIP, SAMPLES_TIP, SEED_TIP, TOLERANCE_ATTRIBUTES,
                                         VALUE_ATTRIBUTES, parameter_study_blocker, parameter_study_edit,
                                         parameter_study_preview, parameter_study_toggle, shown_tables,
                                         varied_parameters_edit)
from ..app_state.study_form import (ADAPTATION_MAX_LEVELS, ADAPTATION_METHOD_LABELS, ADAPTATION_OFF_HINT,
                                    ADAPTATION_ROWS, ADAPTATION_TIP, CUT_SAMPLES, DEFAULT_DELTA_S, MAX_SPIN_INT,
                                    STORED_CUTS, STORED_CUTS_PLACEHOLDER,
                                    STORED_FIELDS_HINT, STUDY_TYPE_TIP, SWEEP_FORM_PARAMS, SWEEP_KEEP_FIELDS_LABEL,
                                    SWEEP_KEEP_FIELDS_TIP, SWEEP_REUSE_BUILD_LABEL, SWEEP_REUSE_BUILD_TIP,
                                    SWEEP_CONTINUE_LABEL, SWEEP_CONTINUE_TIP, sweep_peak_params, sweep_peak_values,
                                    adaptation_attribute_edit, adaptation_blocker, adaptation_meshes_shown,
                                    adaptation_target_entries, adaptation_toggle, cut_samples_shown, stored_cuts_hint,
                                    stored_cuts_shown, stored_field_entries, study_type_edit, sweep_attribute_edit,
                                    sweep_form_values, sweep_off_hint, sweep_preview, sweep_row_enabled,
                                    sweep_toggle)
from ..app_state.tree import PHYSICS_GROUP_TIP, coupling_candidates, solver_candidates
from ..core.constants import TENSOR_MESH
from ..model.estimation import ESTIMATION_METHODS, curve_source_problem
from ..model.expressions import error_message
from ..model.geometry import GEOMETRY_KINDS, PRISM_KINDS, Z_PARAM_NAMES
from ..model.parameter_study import CORNERS, GRID, LIST, PARAMETER_STUDY_METHODS
from ..model.sampling import MAX_SIGMA, SAMPLING_METHODS
from ..model.schema import (ADAPTATION_METHODS, SELECTION_KINDS, SOLVER_ROLES, Param, coupling_type_accepts,
                            feature_precision_note, fill_defaults, instance_space, solver_backend, solver_grid)
from . import forms_material, forms_mesh, forms_results
from .forms_core import (Form, check_text, choice_field, edit_value, names_field, param_field, path_of, plain_number,
                         reply_of, selection_field)

_SELECTION_KIND_TEXTS = dict(SELECTION_KIND_LABELS)
# form-only Params
_PHYSICS_EVERY = Param('every', 'int', 1, label='Step every', unit='1', min=1, max=MAX_EVERY, tip=PHYSICS_EVERY_TIP)
_COUPLING_EVERY_PLACEHOLDER = 'Automatic'   # text of an empty field (0)
_PARAMETER_EXPRESSION = Param('expression', 'float', None, tip=PARAMETER_COLUMN_TIPS[1])
_PARAMETER_NAME = Param('name', 'str', '', tip=PARAMETER_COLUMN_TIPS[0])
_PARAMETER_DESCRIPTION = Param('description', 'str', '', optional=True, tip=PARAMETER_COLUMN_TIPS[3])
_PARAMETER_COLUMN_MAX_CHARS = (24, 24, 16, None)  # PARAMETER_COLUMNS; None: the description takes the remaining width


def register(app):
    app.route('GET', '/api/forms/node', lambda app, req: node_form(app, path_of(req.query.get('path'))),
              exact=True)
    app.route('POST', '/api/forms/edit', lambda app, req: edit(app, _object_body(req)), exact=True)
    app.route('POST', '/api/forms/check', lambda app, req: check(app, _object_body(req)), exact=True)
    if 'forms.js' not in app.static_scripts:
        app.static_scripts.append('forms.js')


def _object_body(req) -> dict:
    if not isinstance(req.json, dict):
        raise ValueError(f'expected a JSON object body, got {req.json!r}')
    return req.json


def node_form(app, path) -> dict:
    with app.doc_lock:
        return _build(app, path).description()


def check(app, body) -> dict:
    path = path_of(body.get('path'))
    with app.doc_lock:
        return check_text(_build(app, path), str(body.get('key')), str(body.get('text', '')))


def edit(app, body) -> dict:
    """{path, edit, args}: edit 'field' (args {key, value} or {key, text}) of the node's described form."""
    path = path_of(body.get('path'))
    kind = body.get('edit', 'field')
    args = body.get('args') or {}
    if kind != 'field':
        raise ValueError(f"unknown form edit {kind!r}; valid: field")
    if not isinstance(args, dict):
        raise ValueError(f'args must be a JSON object, got {args!r}')
    key = args.get('key')
    with app.doc_lock:
        form = _build(app, path)
        if form.fallback:
            raise KeyError(f'node {list(path)} has no described form ({form.reason})')
        setter = form.setters.get(key)
        if setter is None:
            raise KeyError(f'form of {list(path)} has no editable field {key!r}; fields: {", ".join(form.setters)}')
        return reply_of(setter.apply(edit_value(form, setter, key, args)))


def _build(app, path) -> Form:
    document = app.document
    form = Form(document, path)
    form.app = app
    builder = _BUILDERS.get(path[0])
    if builder is None:
        form.give_up(f'no described form for {path[0]!r} nodes')
        return form
    if not document.node_exists(path):
        raise KeyError(f'no node {list(path)}')
    builder(form)
    form.finish()
    return form


def _remover(form, section, mapping_of, what):
    """unknown_remover of Form.param_fields: apply removing a stored key nobody declares."""
    return lambda key: lambda _value: form.mutate(section, lambda spec: mapping_of(spec).pop(key, None),
                                                  f'Remove {what} {key}')


def _op(form, operation, label):
    """apply of a button running a document operation (refused: ValueError / KeyError -> 400 with the label)."""
    def apply(_value):
        try:
            operation()
        except (ValueError, KeyError) as exc:
            raise type(exc)(f'{label}: {error_message(exc)}') from None
        return True
    return apply


def _type_adders(form, fields, rows):
    """One row per type to add: (key, title, type info, operation) -> its title, summary and Add button."""
    for key, title, type_info, operation in rows:
        form.note(fields, f'{key}.title', title, level='title')
        summary = type_info.summary or type_info.description
        if summary:
            form.note(fields, f'{key}.summary', summary)
        form.button(fields, key, 'Add', _op(form, operation, f'Add {type_info.label}'))


# ---- model, parameters, geometry, selections ----
def _build_model(form):
    spec = form.spec
    fields = form.section()
    form.add(fields, {'key': 'title', 'label': 'Title', 'kind': 'text', 'value': spec.title,
                      'text': str(spec.title or ''), 'tip': MODEL_TITLE_TIP, 'stacked': True},
             form.set_key('title'))
    form.add(fields, {'key': 'description', 'label': 'Description', 'kind': 'markdown',
                      'value': spec.description or '', 'text': spec.description or '',
                      'html': markdown_html(spec.description or ''), 'placeholder': MODEL_DESCRIPTION_PLACEHOLDER,
                      'tip': MODEL_DESCRIPTION_TIP},
             form.set_key('description'))
    form.counts = [{'count': count, 'noun': noun} for count, noun in model_counts(spec)]


def parameter_table(form, parameters, values, errors, units, apply_of, add, remove, title=''):
    """The section of a parameter table (ParameterSpecs; the model's and a photonic circuit's): grid, Add, Remove
    selected, hint. apply_of(name, column) -> apply(text) of a cell, column 'name' | 'expression' | 'description';
    values, errors, units: {name: ...} of the evaluated ones; add(value) and remove(names) commit the buttons."""
    ctx = form.ctx
    rows = []
    for parameter in parameters:
        name = parameter.name
        value_shown, problem, base_unit_text = parameter_value_text(name, values, errors, units)
        name_cell = {'key': f'param.{name}.name', 'label': 'Name', 'kind': 'text', 'value': name, 'text': name,
                     'tip': PARAMETER_COLUMN_TIPS[0]}
        expression_cell = param_field(_PARAMETER_EXPRESSION, parameter.expression, ctx, f'param.{name}.expression')
        expression_cell.update(kind='expression', label='Expression', readback='')
        if name in errors:
            expression_cell['issue'] = str(errors[name])
        value_cell = {'key': f'param.{name}.value', 'label': 'Value', 'kind': 'readonly', 'value': value_shown,
                      'text': value_shown, 'issue': problem, 'hover': base_unit_text,
                      'tip': problem or PARAMETER_COLUMN_TIPS[2]}
        description_cell = {'key': f'param.{name}.description', 'label': 'Description', 'kind': 'text',
                            'value': parameter.description, 'text': str(parameter.description or ''),
                            'tip': PARAMETER_COLUMN_TIPS[3]}
        cells = []
        for cell, column, param in ((name_cell, 'name', _PARAMETER_NAME),
                                    (expression_cell, 'expression', _PARAMETER_EXPRESSION),
                                    (value_cell, None, None), (description_cell, 'description', _PARAMETER_DESCRIPTION)):
            form._register(cell, apply_of(name, column) if column else None, param,
                           (lambda text: text) if column else None, ctx)
            cells.append(cell)
        rows.append({'id': name, 'cells': cells})
    fields = form.section(title)
    form.add(fields, {'key': 'table', 'label': '', 'kind': 'grid', 'selectable': True, 'rows': rows,
                      'columns': [{'label': label, 'tip': tip, 'max_chars': max_chars} for label, tip, max_chars
                                  in zip(PARAMETER_COLUMNS, PARAMETER_COLUMN_TIPS, _PARAMETER_COLUMN_MAX_CHARS,
                                         strict=True)]})
    form.button(fields, 'add', 'Add parameter', add)

    def remove_names(names):
        if not isinstance(names, list):
            raise ValueError('Remove parameters: expected a list of parameter names')
        return remove(names)
    form.button(fields, 'remove', 'Remove selected', remove_names, tip='Remove the parameters whose rows are ticked',
                action='selection', grid='table', value=[])
    form.note(fields, 'hint', PARAMETERS_HINT, tip=expression_help_text())


def _build_parameters(form):
    document = form.document

    def apply_of(name, column):
        def apply(text):   # parameter_edit parses the cell text itself
            edit_args = parameter_edit(form.registry, name, column, text)
            return False if edit_args is None else form.mutate(*edit_args)
        return apply
    parameter_table(form, form.spec.parameters, document.parameters(), document.evaluation_errors(),
                    document.parameter_units(), apply_of, _op(form, document.add_parameter, 'Add parameter'),
                    lambda names: form.mutate('parameters', remove_parameters_edit(names), 'Remove parameters'))


def _build_geometry(form):
    if len(form.path) == 1:
        form.param_fields(form.section('Domain size', 'Or drag Select domain (draw tools) around the part to '
                                                      'simulate.'),
                          domain_params(form.spec), domain_values(form.spec), form.ctx, 'domain.',
                          lambda key: lambda value: form.mutate(*domain_edit(key, value)))
        return
    spec = form.spec
    name = form.path[1]
    geometry_object = spec.geometry_object(name)
    fields = form.section()
    form.name_field(fields)
    kind = GEOMETRY_KINDS.get(geometry_object.kind)
    if kind is None:
        form.readonly(fields, 'kind', 'Kind', str(geometry_object.kind),
                      issue=f"unknown geometry kind; valid: {', '.join(GEOMETRY_KINDS)}")
        return
    form.readonly(fields, 'kind', 'Kind', kind.label)
    non_domain = {other.name for other in spec.geometry
                  if other.kind not in GEOMETRY_KINDS or GEOMETRY_KINDS[other.kind].entity_kind != 'domain'}
    values = geometry_object.params if isinstance(geometry_object.params, dict) else {}
    shown = tuple(param for param in kind.params
                  if spec.is_3d or param.name not in Z_PARAM_NAMES or values.get(param.name) is not None)
    axis = values.get('axis') if spec.is_3d and geometry_object.kind in PRISM_KINDS else None
    ctx = form.context(exclude_names={name} | non_domain, geometry_object=name)
    parameters = form.section('Parameters')
    form.param_fields(parameters, axis_params(shown, axis), values, ctx, 'params.',
                      lambda key: form.set_key(f'params.{key}'),
                      unknown_remover=_remover(form, 'geometry', lambda spec: spec.geometry_object(name).params,
                                               'parameter'),
                      declared=[param.name for param in kind.params])   # a 2D object's unset z is not unknown
    hint = geometry_object_hint(spec, geometry_object)
    if hint:
        form.note(parameters, 'canvas_hint', hint)


def _build_selection(form):
    if len(form.path) == 1:
        form.summary = SELECTIONS_INTRO
        fields = form.section()
        for kind in SELECTION_KINDS:
            form.button(fields, f'add.{kind}', f'Add {kind} selection',
                        _op(form, partial(form.document.add_selection, kind), f'Add {kind} selection'))
        return
    spec = form.spec
    name = form.path[1]
    selection = spec.selection(name)
    fields = form.section()
    form.name_field(fields)
    form.add(fields, choice_field('kind', 'Kind', [(kind, _SELECTION_KIND_TEXTS.get(kind, kind))
                                                   for kind in SELECTION_KINDS], selection.kind, SELECTION_KIND_TIP),
             lambda kind: form.mutate('selections', selection_kind_edit(name, kind), f'Set {name} kind'))
    if selection.kind not in SELECTION_KINDS:
        form.note(fields, 'kind_error', f'Unknown selection kind {selection.kind!r}; choose one above.', level='error')
        return
    if selection.kind == 'interface':
        form.add(fields, choice_field('side', 'Side', list(SELECTION_SIDE_LABELS), selection.side, SELECTION_SIDE_TIP),
                 lambda side: form.mutate('selections', lambda spec: setattr(spec.selection(name), 'side', side),
                                          f'Set {name} side'))
    form.add(form.section('Entities'),
             selection_field(spec, 'entities', 'Entities', selection.kind, selection.entities, exclude=(name,)),
             lambda entities: form.mutate('selections',
                                          lambda spec: setattr(spec.selection(name), 'entities', entities),
                                          f'Select entities of {name}'))


# ---- physics, features, couplings, solvers ----
def _type_or_error(form, fields, lookup, type_name):
    """Registered type, else None after a read-only Type row naming the error."""
    try:
        return lookup(type_name)
    except KeyError as exc:
        form.readonly(fields, 'type', 'Type', str(type_name), issue=error_message(exc))
        return None


def _build_physics(form):
    spec = form.spec
    name = form.path[1]
    physics = spec.physics_by_name(name)
    fields = form.section()
    form.name_field(fields)
    physics_type = _type_or_error(form, fields, form.registry.physics_type, physics.type)
    if physics_type is None:
        return
    form.readonly(fields, 'type', 'Type', physics_type.label)
    mesh_value = physics_mesh_value(spec, name)
    mesh_field = choice_field('mesh', 'Mesh', physics_mesh_entries(form.document), mesh_value, PHYSICS_MESH_TIP,
                              item_tips={NEW_MESH_ENTRY: NEW_MESH_TIP})
    mesh_field['swatch'] = mesh_color(spec, mesh_value)

    def apply_mesh(value):
        if value == NEW_MESH_ENTRY:
            form.document.add_mesh(TENSOR_MESH, name)
        else:
            form.document.set_physics_mesh(name, value)
        return True
    form.add(fields, mesh_field, apply_mesh)
    form.param(fields, _PHYSICS_EVERY, physics.every, 'every', form.set_key('every'), label='Step every [time steps]',
               unit='')
    form.setters['every'].parse = plain_number(integer=True, minimum=1, maximum=MAX_EVERY)
    form.summary_of(physics_type)
    stored = physics.settings if isinstance(physics.settings, dict) else {}
    form.param_fields(form.section('Settings', physics_studies_text(form.registry, physics_type)),
                      shown_physics_settings(spec, physics, physics_type), stored, form.ctx, 'settings.',
                      lambda key: form.set_key(f'settings.{key}'),
                      unknown_remover=_remover(form, 'physics', lambda spec: spec.physics_by_name(name).settings,
                                               'setting'))
    if physics_type.solver_roles:
        solver_fields = form.section('Solver')
        roles = solver_roles_in_study(spec, physics_type)
        for role, solver_role in roles:
            entries, tips, disabled = solver_entries(form.registry, spec, physics_type, role, solver_role,
                                                     solver_grid(spec, physics))
            field = choice_field(f'solver.{role}', SOLVER_ROLES[role], entries, assigned_solver(spec, name, role),
                                 SOLVER_COMBO_TIP.format(role=SOLVER_ROLES[role].lower()) + '\n\n'
                                 + SOLVER_ROLE_TIP.format(role=SOLVER_ROLES[role].lower()),
                                 item_tips=tips, disabled=disabled)
            form.add(solver_fields, field,
                     lambda solver, role=role: form.document.set_physics_solver(name, role, solver) or True)
        if not roles:
            form.note(solver_fields, 'solver.none', NO_SOLVER_TO_CHOOSE)


def _build_feature(form):
    spec = form.spec
    physics_name, feature_name = form.path[1], form.path[2]
    physics = spec.physics_by_name(physics_name)
    feature = physics.feature(feature_name)
    fields = form.section()
    form.name_field(fields)
    try:
        physics_type = form.registry.physics_type(physics.type)
        feature_type = physics_type.feature_type(feature.type)
    except KeyError as exc:
        form.readonly(fields, 'type', 'Type', str(feature.type), issue=error_message(exc))
        return
    space = instance_space(physics_type, fill_defaults(physics_type.settings, physics.settings), spec)
    form.readonly(fields, 'type', 'Type', f"{feature_type.label}  ({feature_type.category.replace('_', ' ')})")
    form.add(fields, {'key': 'enabled', 'label': 'Enabled', 'kind': 'bool', 'value': feature.enabled is True,
                      'tip': ENABLED_TIP},
             lambda value: form.document.set_enabled(form.path, bool(value)) or True)
    form.summary_of(feature_type)
    form.param_fields(form.section('Parameters', feature_precision_note(feature_type)),
                      feature_params(physics, feature_type, space), feature.params, form.ctx, 'params.',
                      lambda key: form.set_key(f'params.{key}'),
                      unknown_remover=_remover(form, 'physics', lambda spec: spec.physics_by_name(physics_name)
                                               .feature(feature_name).params, 'parameter'))
    if feature_type.selection_kind is not None:
        form.add(form.section('Selection', selection_hint(feature_type)),
                 selection_field(spec, 'selection', 'Selection', feature_type.selection_kind, feature.selection,
                                 single=feature_type.max_entities == 1,
                                 allow_outer_faces=feature_type.allow_outer_faces,
                                 allow_interior=feature_type.allow_interior, object_kinds=feature_type.object_kinds,
                                 surface_kinds=feature_type.surface_kinds),
                 form.set_key('selection'))


def _build_physics_root(form):
    """Physics group form: what physics are, then the physics present or how to add the first one."""
    form.summary = PHYSICS_GROUP_TIP
    fields = form.section()
    form.button(fields, 'add', 'Add physics…', lambda _value: True, tip='Choose the physics type to add',
                action='node_menu', path=list(PHYSICS_NODE))
    if not form.spec.physics:
        form.note(fields, 'empty', 'No physics yet: the model cannot be computed until one is added.')
        return
    for physics in form.spec.physics:
        try:
            type_label = form.registry.physics_type(physics.type).label
        except KeyError:
            type_label = f'unknown type {physics.type!r}'
        form.note(fields, f'physics.{physics.name}', f'{physics.name}: {type_label}')


def _build_coupling(form):
    spec = form.spec
    if len(form.path) == 1:
        form.summary = COUPLINGS_INTRO
        fields = form.section()
        candidates = coupling_candidates(spec, form.registry)
        _type_adders(form, fields, [
            (f'add.{coupling_type.name}.{source}.{target}', f'{coupling_type.label}  ({source} → {target})',
             coupling_type, partial(form.document.add_coupling, coupling_type.name, source, target))
            for coupling_type, pairs in candidates for source, target in pairs])
        if not candidates:
            form.note(fields, 'empty', couplings_empty_hint(spec))
        return
    name = form.path[1]
    coupling = spec.coupling(name)
    fields = form.section()
    form.name_field(fields)
    coupling_type = _type_or_error(form, fields, form.registry.coupling_type, coupling.type)
    if coupling_type is None:
        return
    form.readonly(fields, 'type', 'Type', coupling_type.label)
    for role, label in (('source', 'Source'), ('target', 'Target')):
        entries = []
        for physics in spec.physics:
            if coupling_type_accepts(coupling_type, role, physics.type):
                try:
                    type_label = form.registry.physics_type(physics.type).label
                except KeyError:
                    type_label = str(physics.type)
                entries.append((physics.name, f'{physics.name}  ({type_label})'))
        form.add(fields, choice_field(role, label, entries, getattr(coupling, role), COUPLING_ROLE_TIPS[role]),
                 form.set_key(role))
    every = Param('every', 'int', 0, label='Transfer every [time steps]', unit='1', min=0, max=MAX_EVERY,
                  optional=True, tip=COUPLING_EVERY_TIP)
    field = form.param(fields, every, coupling.every or None, 'every',
                       lambda value: form.mutate('couplings', lambda spec: setattr(spec.coupling(name), 'every',
                                                                                   value or 0), f'Set {name} every'),
                       placeholder=_COUPLING_EVERY_PLACEHOLDER)
    form.setters['every'].parse = plain_number(optional=True, integer=True, minimum=0, maximum=MAX_EVERY,
                                               none_text=_COUPLING_EVERY_PLACEHOLDER)
    field['issue'] = None if isinstance(coupling.every, int) and 0 <= coupling.every <= MAX_EVERY else field['issue']
    form.add(fields, {'key': 'enabled', 'label': 'Enabled', 'kind': 'bool', 'value': coupling.enabled is True,
                      'tip': ENABLED_TIP},
             lambda value: form.document.set_enabled(form.path, bool(value)) or True)
    form.summary_of(coupling_type)
    form.param_fields(form.section('Parameters'), coupling_params(form.registry, spec, coupling, coupling_type),
                      coupling.params, form.context(expression_names=('value',)), 'params.',
                      lambda key: form.set_key(f'params.{key}'),
                      unknown_remover=_remover(form, 'couplings', lambda spec: spec.coupling(name).params,
                                               'parameter'))


def _build_solver(form):
    spec = form.spec
    if len(form.path) == 1:
        form.summary = SOLVERS_INTRO
        form.param_fields(form.section('Defaults'), SOLVER_DEFAULT_PARAMS, solver_default_values(spec), form.ctx, '',
                          lambda key: lambda value: form.mutate(*solver_default_edit(key, value)))
        in_use = form.section('In use')
        form.note(in_use, 'in_use', solver_in_use_text(form.registry, spec))
        form.button(in_use, 'solve_flow', 'Show solve flow…', lambda _value: True, tip=SOLVE_FLOW_TIP,
                    action='show_panel', panel='flow')
        add_fields = form.section('Add a solver')
        fitting = [(role, solver_type) for role, solver_type, reason in solver_candidates(spec, form.registry)
                   if not reason]
        _type_adders(form, add_fields, [
            (f'add.{solver_type.name}.{role}', f'{solver_type.label}  ({SOLVER_ROLES[role].lower()})', solver_type,
             partial(form.document.add_solver, solver_type.name)) for role, solver_type in fitting])
        if not fitting:
            form.note(add_fields, 'add.none', 'No solver type fits the physics of this model in the current study.')
        return
    name = form.path[1]
    solver = spec.solver(name)
    fields = form.section()
    form.name_field(fields)
    solver_type = _type_or_error(form, fields, form.registry.solver_type, solver.type)
    if solver_type is None:
        return
    form.readonly(fields, 'type', 'Type', solver_type.label)
    form.readonly(fields, 'used_by', 'Used by', solver_used_by_text(spec, name), SOLVER_USED_BY_TIP)
    form.summary_of(solver_type)
    backend = solver_backend(spec)
    unavailable = (solver_type.unavailable_choices(backend)
                   if solver_type.unavailable_choices is not None and backend in ('gpu', 'cpu') else None)
    form.param_fields(form.section('Settings'), solver_type.params, solver.settings, form.ctx, 'settings.',
                      lambda key: form.set_key(f'settings.{key}'), disabled_choices=unavailable,
                      unknown_remover=_remover(form, 'solvers', lambda spec: spec.solver(name).settings, 'setting'))


# ---- study: settings, stored fields, cut planes, sweep, mesh refinement, estimation ----
def _study_commit(form, apply, label):
    return form.mutate('study', apply, label)


def _build_study(form):
    spec = form.spec
    study = spec.study
    fields = form.section()
    study_types = form.registry.study_types()
    type_field = choice_field('type', 'Study type', [(study_type.name, study_type.label) for study_type in study_types],
                              study.type, STUDY_TYPE_TIP,
                              item_tips={study_type.name: study_type.summary or study_type.description
                                         for study_type in study_types})
    form.add(fields, type_field,
             lambda type_name: _study_commit(form, study_type_edit(form.registry, type_name), 'Set study type'))
    try:
        study_type = form.registry.study_type(study.type)
    except KeyError as exc:
        form.note(fields, 'type_error', error_message(exc), level='error')
        study_type = None
    else:
        form.summary_of(study_type)
        form.param_fields(form.section('Settings'), study_type.params, study.settings, form.ctx, 'settings.',
                          lambda key: form.set_key(f'settings.{key}'),
                          unknown_remover=_remover(form, 'study', lambda spec: spec.study.settings, 'setting'))
    stored = form.section('Stored fields', STORED_FIELDS_HINT)
    form.add(stored, names_field('stored_fields', 'Stored fields', stored_field_entries(spec, form.registry),
                                 study.stored_fields),
             lambda keys: _study_commit(form, lambda spec: setattr(spec.study, 'stored_fields', keys),
                                        'Set stored fields'))
    if stored_cuts_shown(spec) or cut_samples_shown(spec):   # 2D: shown only while set, to clear them
        cuts = form.section('Stored cut planes', stored_cuts_hint(spec))
        _stored_cuts_field(form, cuts)
        if cut_samples_shown(spec):
            form.param(cuts, CUT_SAMPLES, study.cut_samples, 'cut_samples',
                       lambda value: _study_commit(form, lambda spec: setattr(spec.study, 'cut_samples', value),
                                                   'Set picture points of cut planes'))
    _sweep_section(form, spec)
    _parameter_study_section(form, spec)
    _adaptation_section(form, spec)
    _estimation_group(form, spec)


def _stored_cuts_field(form, fields):
    """'axis, position; ...' text of StudySpec.stored_cuts."""
    cuts = form.spec.study.stored_cuts
    text = stored_cuts_text(cuts)
    problem, info = stored_cuts_check(STORED_CUTS, text, form.ctx)
    field = {'key': 'stored_cuts', 'label': STORED_CUTS.label, 'kind': 'list', 'value': cuts, 'text': text,
             'unit': 'm', 'tip': STORED_CUTS.tip, 'placeholder': STORED_CUTS_PLACEHOLDER, 'issue': problem,
             'readback': info}
    form.add(fields, field,
             lambda value: _study_commit(form, lambda spec: setattr(spec.study, 'stored_cuts', value),
                                         'Set stored cut planes'),
             parse=lambda text: _strict(parse_stored_cuts(text)))


def _strict(parsed):
    """value of a (value, problem) parse; ValueError with the problem."""
    value, problem = parsed
    if problem is not None:
        raise ValueError(problem)
    return value


def _sweep_section(form, spec):
    sweep = spec.study.sweep
    hint, enabled = sweep_off_hint(spec) if sweep is None else ('', True)
    fields = form.section('Parameter sweep', hint, key='sweep',
                          check=({'key': 'sweep.on', 'label': 'Parameter sweep', 'value': sweep is not None,
                                  'enabled': enabled or sweep is not None},
                                 (lambda checked: _study_commit(form, sweep_toggle(bool(checked)), 'Parameter sweep'))
                                 if enabled or sweep is not None else None),
                          disabled='' if enabled else hint)
    if sweep is None:
        return

    def set_attribute(attribute):
        return lambda value: _study_commit(form, sweep_attribute_edit(attribute, value), f'Set sweep {attribute}')
    form.add(fields, choice_field('sweep.parameter', 'Parameter', [(parameter.name, parameter.name)
                                                                    for parameter in spec.parameters],
                                  sweep.parameter), set_attribute('parameter'))
    values = sweep_form_values(sweep)
    for param in SWEEP_FORM_PARAMS:
        field = param_field(param, values[param.name], form.ctx, f'sweep.{param.name}')
        if param.name != 'spacing' and not sweep_row_enabled(sweep, param.name):
            field.update(enabled=False, issue=None)   # unused by this spacing
        form.add(fields, field, set_attribute(param.name) if field.get('enabled', True) else None, param,
                 ctx=form.ctx)
    form.note(fields, 'sweep.preview', sweep_preview(sweep, form.ctx.parameters))
    form.add(fields, {'key': 'sweep.keep_fields', 'label': SWEEP_KEEP_FIELDS_LABEL, 'kind': 'bool',
                      'value': bool(sweep.keep_fields), 'tip': SWEEP_KEEP_FIELDS_TIP}, set_attribute('keep_fields'))
    form.add(fields, {'key': 'sweep.reuse_build', 'label': SWEEP_REUSE_BUILD_LABEL, 'kind': 'bool',
                      'value': bool(sweep.reuse_build), 'tip': SWEEP_REUSE_BUILD_TIP}, set_attribute('reuse_build'))
    form.add(fields, {'key': 'sweep.continue_previous', 'label': SWEEP_CONTINUE_LABEL, 'kind': 'bool',
                      'value': bool(sweep.continue_previous), 'tip': SWEEP_CONTINUE_TIP},
             set_attribute('continue_previous'))
    form.param_fields(fields, sweep_peak_params(spec), sweep_peak_values(sweep), form.ctx, 'sweep.', set_attribute)


def _parameter_study_section(form, spec):
    """StudySpec.parameter_study: method, its numbers and its text tables (app_state.parameter_study.shown_tables)."""
    study = spec.study.parameter_study
    blocker = parameter_study_blocker(spec) if study is None else ''
    fields = form.section(PARAMETER_STUDY_LABEL, (PARAMETER_STUDY_HINT + (f' {blocker}' if blocker else ''))
                          if study is None else '', key='parameter_study',
                          check=({'key': 'parameter_study.on', 'label': PARAMETER_STUDY_LABEL,
                                  'value': study is not None, 'tip': PARAMETER_STUDY_TIP, 'enabled': not blocker},
                                 None if blocker else (lambda checked: _study_commit(
                                     form, parameter_study_toggle(bool(checked)), PARAMETER_STUDY_LABEL))),
                          disabled=blocker)
    if study is None:
        return

    def set_attribute(attribute):
        return lambda value: _study_commit(form, parameter_study_edit(attribute, value),
                                           f'Set parameter study {attribute}')

    def number(attribute, label, tip, parse, **extra):
        value = getattr(study, attribute)
        form.add(fields, {'key': f'parameter_study.{attribute}', 'label': label, 'kind': 'number', 'value': value,
                          'text': value_text(value), 'tip': tip, **extra}, set_attribute(attribute), parse=parse)
    form.add(fields, choice_field('parameter_study.method', 'Parameter sets',
                                  [(method, METHOD_LABELS[method]) for method in PARAMETER_STUDY_METHODS],
                                  study.method, METHOD_TIP), set_attribute('method'))
    if study.method in SAMPLING_METHODS:
        number('samples', 'Samples', SAMPLES_TIP, plain_number(integer=True, minimum=2, maximum=MAX_SAMPLES_EDIT))
        number('seed', 'Seed', SEED_TIP, plain_number(integer=True, minimum=0, maximum=MAX_SEED))
    if study.method == CORNERS:
        number('corner_sigma', 'All corners at ± sigma', CORNER_SIGMA_TIP,
               plain_number(optional=True, minimum=0.0, maximum=MAX_SIGMA, none_text='Off'), placeholder='Off')
    for attribute, label, text_of, parse, tip, placeholder in shown_tables(study.method):
        text = text_of(study)
        names = {'tolerances': TOLERANCE_ATTRIBUTES, 'values': VALUE_ATTRIBUTES}.get(attribute)

        def commit(value, attribute=attribute, names=names, label=label):
            apply = (parameter_study_edit(attribute, value) if names is None
                     else varied_parameters_edit(value, names))
            return _study_commit(form, apply, f'Set parameter study {label.lower()}')
        form.add(fields, {'key': f'parameter_study.{attribute}', 'label': label, 'kind': 'table', 'value': None,
                          'text': text, 'tip': tip, 'placeholder': placeholder, 'issue': parse(text)[1]},
                 commit, parse=lambda text, parse=parse: _strict(parse(text)))
    form.note(fields, 'parameter_study.preview', parameter_study_preview(study))
    if study.method not in (GRID, LIST):
        form.add(fields, {'key': 'parameter_study.nominal_run', 'label': 'Run the nominal values first',
                          'kind': 'bool', 'value': study.nominal_run is True, 'tip': NOMINAL_TIP},
                 set_attribute('nominal_run'))
    form.add(fields, {'key': 'parameter_study.keep_fields', 'label': KEEP_RUN_FIELDS_LABEL, 'kind': 'bool',
                      'value': study.keep_fields is True, 'tip': KEEP_RUN_FIELDS_TIP}, set_attribute('keep_fields'))
    form.add(fields, {'key': 'parameter_study.reuse_build', 'label': 'Keep the build between runs', 'kind': 'bool',
                      'value': study.reuse_build is True, 'tip': REUSE_TIP}, set_attribute('reuse_build'))


def _adaptation_section(form, spec):
    adaptation = spec.study.adaptation
    blocker = adaptation_blocker(spec, form.registry) if adaptation is None else ''
    toggle = (lambda checked: _study_commit(form, adaptation_toggle(form.registry, bool(checked)), 'Mesh refinement'))
    fields = form.section('Mesh refinement', (ADAPTATION_OFF_HINT + (f' {blocker}' if blocker else ''))
                          if adaptation is None else '', key='adaptation',
                          check=({'key': 'adaptation.on', 'label': 'Mesh refinement', 'value': adaptation is not None,
                                  'tip': ADAPTATION_TIP, 'enabled': not blocker}, None if blocker else toggle),
                          disabled=blocker)
    if adaptation is None:
        return

    def set_attribute(attribute):
        def apply(value):
            fn, label = adaptation_attribute_edit(attribute, value)
            return _study_commit(form, fn, label)
        return apply

    def row(attribute):
        return ADAPTATION_ROWS[attribute]
    form.add(fields, choice_field('adaptation.method', row('method')[0],
                                  [(method, ADAPTATION_METHOD_LABELS.get(method, method))
                                   for method in ADAPTATION_METHODS], adaptation.method, row('method')[1]),
             set_attribute('method'))
    form.add(fields, choice_field('adaptation.target', row('target')[0], adaptation_target_entries(spec, adaptation),
                                  adaptation.target, row('target')[1]), set_attribute('target'))
    for attribute, value, parse in (
            ('tolerance', adaptation.tolerance, plain_number()),
            ('max_levels', adaptation.max_levels, plain_number(integer=True, minimum=1, maximum=ADAPTATION_MAX_LEVELS)),
            ('growth', adaptation.growth, plain_number())):
        form.add(fields, {'key': f'adaptation.{attribute}', 'label': row(attribute)[0], 'kind': 'number',
                          'value': value, 'text': value_text(value), 'tip': row(attribute)[1]},
                 set_attribute(attribute), parse=parse)
    meshes = adaptation_meshes_shown(spec, adaptation)
    if meshes is not None:   # one mesh: shown only while set, to clear it
        form.add(fields, names_field('adaptation.meshes', row('meshes')[0], [(name, name, '') for name in meshes],
                                     adaptation.meshes, row('meshes')[1]), set_attribute('meshes'))
    form.add(fields, {'key': 'adaptation.max_cells', 'label': row('max_cells')[0], 'kind': 'number',
                      'value': adaptation.max_cells, 'text': value_text(adaptation.max_cells) if adaptation.max_cells
                      else '', 'placeholder': 'No limit', 'tip': row('max_cells')[1]},
             lambda value: set_attribute('max_cells')(value or 0),
             parse=plain_number(optional=True, integer=True, minimum=0, maximum=MAX_SPIN_INT, none_text='No limit'))
    form.add(fields, {'key': 'adaptation.delta_on', 'label': row('delta_s')[0], 'kind': 'bool',
                      'value': adaptation.delta_s is not None, 'tip': row('delta_s')[1]},
             lambda checked: set_attribute('delta_s')(DEFAULT_DELTA_S if checked else None))
    delta = DEFAULT_DELTA_S if adaptation.delta_s is None else adaptation.delta_s
    form.add(fields, {'key': 'adaptation.delta_s', 'label': 'Largest change', 'kind': 'number', 'value': delta,
                      'text': value_text(delta), 'tip': row('delta_s')[1], 'enabled': adaptation.delta_s is not None},
             set_attribute('delta_s') if adaptation.delta_s is not None else None, parse=plain_number())
    for attribute in ('anisotropic', 'keep_levels'):
        if attribute == 'anisotropic' and adaptation.method != 'adaptive':   # uniform ignores it
            continue
        form.add(fields, {'key': f'adaptation.{attribute}', 'label': row(attribute)[0], 'kind': 'bool',
                          'value': getattr(adaptation, attribute) is True, 'tip': row(attribute)[1]},
                 set_attribute(attribute))


def _estimation_group(form, spec):
    """Study form group: checkable like Parameter sweep; on, an overview and a button to the estimation node."""
    estimation = spec.study.estimation
    blocker = estimation_blocker(spec) if estimation is None else ''

    def toggle(checked):
        changed = _study_commit(form, estimation_toggle(bool(checked)), 'Parameter estimation')
        if checked:
            form.document.select(ESTIMATION_NODE)
        return changed
    fields = form.section('Parameter estimation', (ESTIMATION_INTRO + (f' {blocker}' if blocker else ''))
                          if estimation is None else '', key='estimation',
                          check=({'key': 'estimation.on', 'label': 'Parameter estimation',
                                  'value': estimation is not None, 'tip': ESTIMATION_TIP, 'enabled': not blocker},
                                 None if blocker else toggle),
                          disabled=blocker)
    if estimation is None:
        return
    form.note(fields, 'estimation.overview', estimation_overview_text(estimation))
    form.button(fields, 'estimation.edit', 'Edit parameter estimation',
                lambda _value: form.document.select(ESTIMATION_NODE) or True, tip=EDIT_ESTIMATION_TIP)


def _build_estimation(form):
    """Form of ESTIMATION_NODE: estimated parameters, measured values, measured curves, search settings."""
    spec = form.spec
    estimation = study_estimation(spec)
    form.summary = ESTIMATION_FORM_INTRO
    ctx = form.ctx

    def value_setter(kind, index, attribute):
        return lambda value: form.mutate('study', *estimation_value_edit(kind, index, attribute, value))

    def remover(kind, index):
        return lambda _value: form.mutate('study', *remove_estimation_item_edit(kind, index))

    def adder(kind):
        return lambda _value: form.mutate('study', *add_estimation_item_edit(form.document, kind))
    names = [parameter.name for parameter in spec.parameters]
    fields = form.section('Estimated parameters', PARAMETERS_TIP, key='estimation.parameters')
    for index, item in enumerate(estimation_entries(estimation, 'parameters')):
        sub = form.section(f'Parameter {index + 1}', key=f'estimation.parameters.{index}', level=1)
        form.add(sub, choice_field(f'parameters.{index}.name', 'Parameter', [(name, name) for name in names],
                                   item.name, PARAMETER_NAME_TIP), value_setter('parameters', index, 'name'))
        for param in (INITIAL, LOWER, UPPER):
            form.param(sub, param, getattr(item, param.name), f'parameters.{index}.{param.name}',
                       value_setter('parameters', index, param.name),
                       placeholder=initial_placeholder(ctx.parameters, item.name) if param is INITIAL
                       else 'no bound')
        form.button(sub, f'parameters.{index}.remove', 'Remove', remover('parameters', index),
                    tip='Stop estimating this parameter')
    fields = form.section('', key='estimation.parameters.add')
    form.button(fields, 'parameters.add', 'Add parameter', adder('parameters'),
                tip='Estimate one more model parameter',
                reason='' if len(estimation_entries(estimation, 'parameters')) < len(names)
                else 'every model parameter is estimated already')
    entries = [(derived.name, derived.name) for derived in spec.derived_values]
    form.section('Measured values', TARGETS_TIP, key='estimation.targets')
    for index, item in enumerate(estimation_entries(estimation, 'targets')):
        sub = form.section(f'Derived value {index + 1}', key=f'estimation.targets.{index}', level=1)
        form.add(sub, choice_field(f'targets.{index}.derived', 'Derived value', entries, item.derived,
                                   TARGET_NAME_TIP), value_setter('targets', index, 'derived'))
        for param in (TARGET_VALUE, TARGET_SIGMA):
            form.param(sub, param, getattr(item, param.name), f'targets.{index}.{param.name}',
                       value_setter('targets', index, param.name),
                       **({'placeholder': '|measured value| (relative misfit)'} if param is TARGET_SIGMA else {}))
        form.button(sub, f'targets.{index}.remove', 'Remove', remover('targets', index),
                    tip='Remove this measured value')
    fields = form.section('', key='estimation.targets.add')
    if not entries:
        form.note(fields, 'targets.none', NO_DERIVED_VALUE_HINT)
    form.button(fields, 'targets.add', 'Add measured value', adder('targets'),
                tip='Compare one more derived value with a measured value',
                reason='' if entries else NO_DERIVED_VALUE_HINT)
    sources = curve_source_entries(form.document)
    form.section('Measured curves', CURVES_TIP, key='estimation.curves')
    for index, item in enumerate(estimation_entries(estimation, 'curves')):
        sub = form.section(f'Model curve {index + 1}', key=f'estimation.curves.{index}', level=1)
        source = item.source if isinstance(item.source, str) else ''
        form.add(sub, {'key': f'curves.{index}.source', 'label': 'Model curve', 'kind': 'text', 'value': source,
                       'text': source, 'tip': SOURCE_TIP, 'placeholder': 'derived curve or physics.feature:sample',
                       'suggestions': [{'value': value, 'label': label} for value, label in sources],
                       'issue': curve_source_problem(spec, source) or None if source else 'a source is required'},
                 value_setter('curves', index, 'source'), parse=partial(_curve_source, spec))
        data = (item.x, item.y, item.sigma)
        parsed, problem = parse_measured_data(measured_data_text(*data))
        form.add(sub, {'key': f'curves.{index}.data', 'label': 'Measured data', 'kind': 'table', 'value': None,
                       'text': measured_data_text(*data), 'tip': DATA_TIP,
                       'placeholder': 'x, y  or  x, y, sigma  (one sample per line)',
                       'readback': measured_data_info(parsed) if parsed is not None else '', 'issue': problem},
                 lambda value, index=index: form.mutate('study', *curve_data_edit(index, value)),
                 parse=lambda text: _strict(parse_measured_data(text)))
        form.button(sub, f'curves.{index}.load', 'Load…', _load_data(form, index), tip=LOAD_DATA_TIP, action='file',
                    file={'kind': 'import', 'title': 'Load measured data', 'filter': list(DATA_FILE_SUFFIXES)})
        value, enabled, placeholder = curve_sigma_state(item)
        form.param(sub, CURVE_SIGMA, value, f'curves.{index}.sigma',
                   value_setter('curves', index, 'sigma') if enabled else None, placeholder=placeholder,
                   enabled=enabled)
        form.button(sub, f'curves.{index}.remove', 'Remove', remover('curves', index),
                    tip='Remove this measured curve')
    fields = form.section('', key='estimation.curves.add')
    if not sources:
        form.note(fields, 'curves.none', NO_CURVE_SOURCE_HINT)
    form.button(fields, 'curves.add', 'Add measured curve', adder('curves'),
                tip='Compare one more result or derived curve with measured samples')
    search = form.section('Search', key='estimation.search')

    def set_setting(attribute):
        def apply(value):
            fn, label = estimation_setting_edit(attribute, value)
            return form.mutate('study', fn, label)
        return apply
    for attribute in estimation_setting_rows(estimation):
        label, tip = SETTING_ROWS[attribute]
        value = getattr(estimation, attribute)
        if attribute == 'method':
            form.add(search, choice_field('method', label, [(method, ESTIMATION_METHOD_LABELS.get(method, method))
                                                            for method in ESTIMATION_METHODS], value, tip),
                     set_setting(attribute))
            continue
        parse = (plain_number(integer=True, minimum=1, maximum=MAX_ESTIMATION_RUNS) if attribute == 'max_evaluations'
                 else plain_number())
        form.add(search, {'key': attribute, 'label': label, 'kind': 'number', 'value': value,
                          'text': value_text(value), 'tip': tip}, set_setting(attribute), parse=parse)
    end = form.section('', key='estimation.remove')

    def remove(_value):
        return form.mutate('study', estimation_toggle(False), 'Parameter estimation')
    form.button(end, 'remove', 'Remove parameter estimation', remove, tip=REMOVE_ESTIMATION_TIP)


def _curve_source(spec, text):
    stripped = text.strip()
    if not stripped:
        raise ValueError('a source is required')
    return stripped   # an unknown source is stored and shown in red (validation names it)


def _load_data(form, index):
    """apply of Load…: read the measured samples of the picked file (path from the browser's file dialog)."""
    def apply(path):
        if not isinstance(path, str) or not path:
            raise ValueError('Load measured data: no file chosen')
        try:
            value = read_measured_data(path)
        except OSError as exc:
            raise ValueError(f'Load measured data: {exc}') from None
        return form.mutate('study', *curve_data_edit(index, value))
    return apply


_BUILDERS = {'model': _build_model, 'parameters': _build_parameters, 'geometry': _build_geometry,
             'selections': _build_selection, 'selection': _build_selection,
             'physics_list': _build_physics_root, 'physics': _build_physics, 'feature': _build_feature,
             'couplings': _build_coupling, 'coupling': _build_coupling,
             'solvers': _build_solver, 'solver': _build_solver, 'study': _build_study,
             'estimation': _build_estimation,
             **forms_mesh.BUILDERS, **forms_material.BUILDERS, **forms_results.BUILDERS}
