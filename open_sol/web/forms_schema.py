"""Declarative settings forms of the browser GUI (Qt-free mirror of gui.settings_panel's `_build_node` forms):
GET /api/forms/node?path=<json> describes the form of one tree node from the schema Params and the current spec,
POST /api/forms/edit {path, edit, args} applies one edit of it through the document's mutate functions.

Description: {path, title, summary, details, issues: [{severity, message}], sections: [{title, note, fields}]} or
{path, title, fallback: true, reason} for nodes this module does not describe (the generic editor shows them).
Field: {key, label, kind, value, text, choices: [{value, label, tip, disabled}], unit, tip, min, max, enabled, issue,
readback, placeholder, single}; kind 'number' | 'expression' | 'list' | 'table' | 'text' | 'markdown' | 'choice' |
'bool' | 'names' | 'selection' | 'readonly'. Number-like, list, table and text fields are committed as text
(args {key, text}) and parsed here by their Param kind (as gui.forms' editors parse them); the others as JSON values
(args {key, value}). A check_value problem never blocks the commit (as in the Qt forms: the value is stored and
shown in red); a parse problem does (ValueError -> 400)."""
import json
import math
import numbers
from dataclasses import replace

from ..app_state.document import harmonic_channel_names, issue_node_path, solver_users
from ..core.constants import FACE_LABELS, FACE_LABELS_3D, FACES_3D, TENSOR_MESH
from ..model.definition_helpers import DISCRETIZATION_SETTING
from ..model.expressions import ExpressionError, error_message, evaluate_scalar, referenced_names
from ..model.geometry import (GEOMETRY_KINDS, PRISM_KINDS, Z_PARAM_NAMES, boundary_entities, domain_entities,
                              interface_entities, line_entities, point_entities)
from ..model.schema import (FREE_MESH_KINDS, INTERFACE_SIDES, MESH_KINDS, MESH_PARAMS, SELECTION_KINDS, SOLVER_ROLES,
                            Param, check_value, coupling_type_accepts, feature_precision_note, fill_defaults, instance_space,
                            param_in_space, param_visible, solver_backend)
from .model_view import set_value

# ---- texts (the Qt settings_panel's wording; keep both in step until they move to a Qt-free module) ----
_ROOT_TITLES = {'model': 'Model', 'parameters': 'Parameters', 'geometry': 'Geometry: domain',
                'selections': 'Selections', 'materials': 'Materials', 'couplings': 'Couplings', 'meshes': 'Meshes',
                'solvers': 'Solvers', 'study': 'Study', 'results': 'Result settings', 'computed_results': 'Results',
                'derived_values': 'Derived values', 'analytic_curves': 'Analytic curves',
                'derived_curves': 'Derived curves', 'estimation': 'Study: parameter estimation'}
_NODE_TITLES = {'geometry': 'Geometry object', 'selection': 'Selection', 'material': 'Material',
                'physics': 'Physics', 'feature': 'Feature', 'coupling': 'Coupling', 'mesh': 'Mesh', 'solver': 'Solver',
                'derived': 'Derived value', 'curve': 'Analytic curve', 'derived_curve': 'Derived curve',
                'derived_plot': 'Derived curve plot'}
_SELECTION_KIND_LABELS = {'domain': 'Domain', 'boundary': 'Boundary', 'point': 'Point', 'line': 'Line',
                          'interface': 'Interface'}
_SELECTION_KIND_TIP = ('What the selection holds.\n\n- Domain: areas.\n- Boundary: outer edges or object outlines.\n'
                       '- Point: point objects.\n- Line: line segments.\n- Interface: the outline of objects seen '
                       'from one side, for values read just inside or just outside a material edge (derived values '
                       'and line profiles).\n\nChanging the kind drops entries that do not fit.')
_SELECTION_SIDE_TIP = ('Which side of the outline the field is read from.\n\n- Inside: from the cells inside the '
                       'objects.\n- Outside: from the cells around them.')
_PHYSICS_EVERY_TIP = ('Time-dependent studies only: this physics takes one step every so many time steps of the '
                      'fastest physics.\n\nWaves need 1. Heat coupled to waves typically uses a few hundred; leave the '
                      "coupling's 'Transfer every' on Automatic.")
_COUPLING_EVERY_TIP = ('How often the field is passed on, in time steps of the fastest physics.\n\n'
                       '0 = Automatic: each time the slower of the two physics takes a step.')
_COUPLING_ROLE_TIPS = {'source': 'Physics whose field is read.', 'target': 'Physics that receives the field.'}
_ENABLED_TIP = 'Unchecked: it stays in the model but is ignored by checks and runs.'
_PHYSICS_MESH_TIP = ('Mesh this physics runs on. Physics on different meshes exchange fields and heat sources through '
                     "their couplings automatically. 'New mesh for this physics' adds an automatic mesh sized for this "
                     'physics alone.')
_NEW_MESH_ENTRY = '<new mesh>'
_ALL_ENTRY_TIP = ('The whole simulated region.\n\n'
                  'A material on it is the background: it fills only the cells no other material covers.')
_MAX_EVERY = 1_000_000_000
_PREFIXED_UNITS = frozenset({'m', 's', 'Hz', 'W', 'V', 'A'})
_SI_PREFIXES = ((1e9, 'G'), (1e6, 'M'), (1e3, 'k'), (1.0, ''), (1e-3, 'm'), (1e-6, 'µ'), (1e-9, 'n'),
                (1e-12, 'p'), (1e-15, 'f'), (1e-18, 'a'))
_ENTITY_LISTERS = {'domain': domain_entities, 'boundary': boundary_entities, 'point': point_entities,
                   'line': line_entities, 'interface': interface_entities}
_TEXT_KINDS = frozenset({'number', 'expression', 'list', 'table', 'text', 'markdown'})   # committed as text
# form-only Params (the Qt forms use spin boxes / line edits with these ranges)
_NAME = Param('name', 'str', '', label='Name',
              tip='Name used to refer to this node elsewhere in the model; renaming updates every reference.')
_PHYSICS_EVERY = Param('every', 'int', 1, label='Step every', unit='1', min=1, max=_MAX_EVERY, tip=_PHYSICS_EVERY_TIP)
_COUPLING_EVERY = Param('every', 'int', 0, label='Transfer every', unit='1', min=0, max=_MAX_EVERY,
                        tip=_COUPLING_EVERY_TIP)
_PARAMETER_EXPRESSION = Param('expression', 'float', None,
                              tip='A number or an expression of other parameters, constants and functions, such as '
                                  '550*nm.')
_PARAMETER_DESCRIPTION = Param('description', 'str', '', optional=True,
                               tip='Free text, such as the meaning and the unit.')
_MATERIAL_UNKNOWN = Param('value', 'float', None, optional=True, field_dependent=True, state_dependent=True,
                          tip='Not a property of any physics this program knows, for example from an older file.\n\n'
                              'Clear the field to remove it.')


def register(app):
    app.route('GET', '/api/forms/node', lambda app, req: node_form(app, _path_of(req.query.get('path'))),
              exact=True)
    app.route('POST', '/api/forms/edit', lambda app, req: edit(app, req.json or {}), exact=True)
    if 'forms.js' not in app.static_scripts:
        app.static_scripts.append('forms.js')


def _path_of(raw):
    if isinstance(raw, (list, tuple)):
        parts = raw
    else:
        try:
            parts = json.loads(raw or 'null')
        except ValueError:
            raise ValueError(f'path must be a JSON list of strings, got {raw!r}') from None
    if not isinstance(parts, list) or not parts:
        raise ValueError(f'path must be a non-empty JSON list of strings, got {raw!r}')
    return tuple(str(part) for part in parts)


def node_form(app, path) -> dict:
    with app.doc_lock:
        return _build(app.document, path).description()


def edit(app, body) -> dict:
    """{path, edit, args}: edit 'field' (args {key, value} or {key, text}) of the node's described form."""
    path = _path_of(body.get('path'))
    kind = body.get('edit', 'field')
    args = body.get('args') or {}
    if kind != 'field':
        raise ValueError(f"unknown form edit {kind!r}; valid: field")
    key = args.get('key')
    with app.doc_lock:
        form = _build(app.document, path)
        if form.fallback:
            raise KeyError(f'node {list(path)} has no described form ({form.reason})')
        entry = form.setters.get(key)
        if entry is None:
            raise KeyError(f'form of {list(path)} has no field {key!r}; fields: {", ".join(form.setters)}')
        field_kind, param, apply = entry
        if 'text' in args:
            if field_kind not in _TEXT_KINDS:
                raise ValueError(f'field {key!r} takes a value, not text')
            value = _parse_text(param, field_kind, str(args['text']))
        elif 'value' in args:
            value = args['value']
        else:
            raise ValueError("args need 'value' or 'text'")
        changed = apply(value)
        return {'ok': True, 'changed': bool(changed) if changed is not None else True}


# ---- value text and parsing (gui.forms' editor rules; Qt-free copies) ----
def _format_number(value):
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return str(int(value))
    mantissa, _, exponent = repr(float(value)).partition('e')
    if mantissa.endswith('.0'):
        mantissa = mantissa[:-2]
    if not exponent:
        return mantissa
    sign = '-' if exponent.startswith('-') else ''
    return f"{mantissa}e{sign}{exponent.lstrip('+-').lstrip('0') or '0'}"


def _value_text(value):
    if value is None:
        return ''
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, numbers.Real):
        return _format_number(value)
    return str(value)


def _list_text(kind, value):
    if value is None:
        return ''
    if not isinstance(value, (list, tuple)):
        return _value_text(value)
    if kind == 'points':
        return '; '.join(', '.join(_value_text(c) for c in point) if isinstance(point, (list, tuple))
                         else _value_text(point) for point in value)
    return ', '.join(_value_text(item) for item in value)


def _table_text(value):
    if not isinstance(value, (list, tuple)):
        return _value_text(value)
    return '\n'.join(', '.join(_value_text(item) for item in row) if isinstance(row, (list, tuple))
                     else _value_text(row) for row in value)


def _number_or_text(text, integer=False):
    stripped = text.strip()
    try:
        number = float(stripped)
    except ValueError:
        return stripped
    if not math.isfinite(number):
        return stripped
    if integer and number.is_integer():
        return int(number)
    return number


def _split_top_level(text, separator):
    parts, current, depth = [], [], 0
    for char in text:
        depth += (char == '(') - (char == ')')
        if char == separator and depth == 0:
            parts.append(''.join(current).strip())
            current = []
        else:
            current.append(char)
    parts.append(''.join(current).strip())
    return parts


def _parse_text(param, field_kind, text):
    """Committed value of editor text (ValueError = the parse problem that blocks the commit)."""
    stripped = text.strip()
    optional = param is None or param.optional
    if field_kind in ('number', 'expression'):
        if not stripped:
            if optional:
                return None
            raise ValueError('a value is required')
        return _number_or_text(stripped, integer=param is not None and param.kind == 'int')
    if field_kind in ('text', 'markdown'):
        return None if (not stripped and param is not None and param.optional and param.kind == 'str') else text
    if field_kind == 'table':
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                parts = (_split_top_level(line.replace('\t', ','), ',') if (',' in line or '\t' in line)
                         else line.split())
                rows.append([_number_or_text(part) for part in parts])
        return rows
    if field_kind == 'list':
        if not stripped:
            return []
        if param.kind == 'float_list':
            return [_number_or_text(item) for item in _split_top_level(stripped, ',') if item]
        points = []
        for index, pair in enumerate(part for part in _split_top_level(stripped, ';') if part):
            coordinates = _split_top_level(pair, ',')
            if len(coordinates) != 2 or not all(coordinates):
                raise ValueError(f'point {index + 1}: expected "x, y" (points separated by ";")')
            points.append([_number_or_text(coordinates[0]), _number_or_text(coordinates[1])])
        return points
    raise ValueError(f'field kind {field_kind!r} takes no text')


def _format_quantity(value, unit, digits=6):
    if value == 0:
        return f'0 {unit}'
    magnitude = abs(value)
    scale, prefix = next(((s, p) for s, p in _SI_PREFIXES if magnitude >= s), _SI_PREFIXES[-1])
    return f'{value / scale:.{digits}g} {prefix}{unit}'


def _shown_unit(unit):
    return '' if unit == '1' else unit


def _param_tip(param):
    paragraphs = [param.tip or param.help]
    if param.kind == 'float' and param.state_dependent:
        paragraphs.append("Can be an expression of position x, y, of other physics' fields, such as the "
                          'temperature, and of time t.')
    elif param.kind == 'float' and param.field_dependent and param.time_dependent:
        paragraphs.append('Can be an expression of position x and y, or of time t (not both).')
    elif param.kind == 'float' and param.field_dependent:
        paragraphs.append('Can be an expression of position x and y.')
    elif param.kind == 'float' and param.time_dependent:
        paragraphs.append('Can be an expression of time t, for example a value that switches on or oscillates.')
    return '\n\n'.join(paragraph for paragraph in paragraphs if paragraph)


def _same(first, second):
    if isinstance(first, bool) or isinstance(second, bool):
        return first is second
    try:
        return bool(first == second)
    except (TypeError, ValueError):
        return False


# ---- context: evaluated parameters and the names an expression may use (gui.forms.FormContext) ----
class _Context:
    def __init__(self, document, expression_names=None, exclude_names=(), functions=None):
        self.spec = document.spec
        self.parameters = document.parameters()
        self.parameter_errors = document.evaluation_errors()
        self.state_names = frozenset(document.state_names())
        self.expression_names = None if expression_names is None else frozenset(expression_names)
        self.exclude_names = frozenset(exclude_names)
        self.functions = dict(functions) if functions else None

    def allowed_names(self, param):
        if param.kind == 'expression':
            return self.state_names if self.expression_names is None else self.expression_names
        return self.state_names if param.state_dependent else frozenset()

    def reference_names(self, ref_kind):
        nodes = {'material': self.spec.materials, 'geometry': self.spec.geometry, 'physics': self.spec.physics,
                 'parameter': self.spec.parameters}.get(ref_kind, ())
        return [node.name for node in nodes if node.name not in self.exclude_names]

    def problem(self, param, raw):
        """check_value's message (a failed referenced parameter named first), else None."""
        problem = check_value(param, raw, self.parameters, self.allowed_names(param),
                              functions=self.functions if param.kind == 'expression' else None)
        if problem is None:
            return None
        failed, pending = set(), [raw]
        while pending:
            item = pending.pop()
            if isinstance(item, str):
                try:
                    failed.update(referenced_names(item).intersection(self.parameter_errors))
                except ExpressionError:
                    pass
            elif isinstance(item, (list, tuple)):
                pending.extend(item)
        return f"depends on parameter '{min(failed)}', which has an error" if failed else problem

    def readback(self, param, raw):
        """'= 220 nm' of a number / parameter expression, 'depends on x, y' of a field expression, else ''."""
        if isinstance(raw, str):
            try:
                depends_on = sorted(referenced_names(raw).difference(self.parameters))
                if depends_on:
                    return 'depends on ' + ', '.join(depends_on)
                number = evaluate_scalar(raw, self.parameters)
            except (ExpressionError, ValueError, TypeError, ArithmeticError):
                return ''
        elif isinstance(raw, numbers.Real) and not isinstance(raw, bool):
            number = raw
        else:
            return ''
        if not isinstance(number, numbers.Real) or not math.isfinite(number):
            return ''
        if param.unit in _PREFIXED_UNITS:
            return f'= {_format_quantity(number, param.unit)}'
        return f'= {number:.6g} {_shown_unit(param.unit)}'.rstrip()


# ---- form under construction ----
class _Form:
    def __init__(self, document, path):
        self.document = document
        self.registry = document.registry
        self.spec = document.spec
        self.path = path
        self.title = _node_title(path)
        self.summary = ''
        self.details = ''
        self.sections = []
        self.setters = {}          # key -> (field kind, Param or None, apply(value) -> changed)
        self.fallback = False
        self.reason = ''

    def description(self) -> dict:
        if self.fallback:
            return {'path': list(self.path), 'title': self.title, 'fallback': True, 'reason': self.reason}
        issues = [{'severity': issue.level, 'message': issue.message} for issue in self.document.issues()
                  if issue_node_path(issue) == self.path]
        return {'path': list(self.path), 'title': self.title, 'summary': self.summary, 'details': self.details,
                'issues': issues, 'sections': self.sections}

    def give_up(self, reason):
        self.fallback, self.reason = True, reason

    def section(self, title='', note=''):
        section = {'title': title, 'note': note, 'fields': []}
        self.sections.append(section)
        return section['fields']

    def add(self, fields, field, apply, param=None):
        """Append a field; apply(value) commits it (None: read only)."""
        if field['key'] in self.setters or any(f['key'] == field['key'] for f in fields):
            raise RuntimeError(f"form {self.path}: duplicate field key {field['key']!r}")
        field.setdefault('enabled', apply is not None)
        fields.append(field)
        if apply is not None:
            self.setters[field['key']] = (field['kind'], param, apply)

    def readonly(self, fields, key, label, text, tip=''):
        self.add(fields, {'key': key, 'label': label, 'kind': 'readonly', 'value': text, 'text': text, 'tip': tip},
                 None)

    def mutate(self, section, fn, label):
        return self.document.mutate(section, fn, label=label)

    def set_key(self, key):
        """apply(value) of a dotted spec key of this node (model_view.set_value, the 'set' command's function)."""
        return lambda value: set_value(self.document, self.path, key, value)

    def name_field(self, fields):
        self.add(fields, {'key': 'name', 'label': 'Name', 'kind': 'text', 'value': self.path[-1],
                          'text': self.path[-1], 'tip': _NAME.tip},
                 lambda value: self.document.rename_node(self.path, str(value).strip()) or True, _NAME)

    def param_fields(self, fields, params, values, ctx, key_prefix, apply_of, disabled_choices=None):
        """One field per visible Param over the raw values dict (defaults filled); apply_of(name) -> apply."""
        values = values if isinstance(values, dict) else {}
        filled = fill_defaults(params, values)
        for param in params:
            if not param_visible(param, filled):
                continue
            self.add(fields, param_field(param, filled.get(param.name), ctx, key_prefix + param.name,
                                         (disabled_choices or {}).get(param.name)),
                     apply_of(param.name), param)
        unknown = [key for key in values if key not in {param.name for param in params}]
        for key in unknown:
            self.add(fields, {'key': key_prefix + key, 'label': str(key), 'kind': 'readonly',
                              'value': _value_text(values[key]), 'text': _value_text(values[key]),
                              'issue': 'not a setting of this type: remove it (the validation names it)'}, None)

    def summary_of(self, type_info):
        self.summary = type_info.summary or type_info.description or ''
        self.details = type_info.description if type_info.summary else ''


def param_field(param, raw, ctx, key, disabled=None) -> dict:
    """Field description of one Param over its raw stored value (default filled in)."""
    field = {'key': key, 'label': param.label or param.name, 'unit': _shown_unit(param.unit), 'tip': _param_tip(param),
             'value': raw, 'min': param.min, 'max': param.max, 'issue': None}
    kind = param.kind
    if kind in ('float', 'int', 'expression'):
        field.update(kind='expression' if kind == 'expression' or param.field_dependent or param.state_dependent
                     or param.time_dependent else 'number',
                     text=_value_text(raw), readback=ctx.readback(param, raw), integer=kind == 'int')
        if param.optional:
            field['placeholder'] = 'optional' if param.default is None else _value_text(param.default)
        field['issue'] = (None if raw is None and param.optional else ctx.problem(param, raw))
    elif kind == 'bool':
        field.update(kind='bool', issue=None if isinstance(raw, bool) else f'expected true or false, got {raw!r}')
    elif kind in ('choice', 'ref'):
        if kind == 'choice':
            texts = dict(param.choice_labels)
            entries = [(choice, texts.get(choice, str(choice))) for choice in param.choices]
            none_text = '(default)'
        else:
            entries = [(name, name) for name in ctx.reference_names(param.ref_kind)]
            raw = None if raw == '' else raw
            none_text = '(none)'
        if param.optional:
            entries.insert(0, (None, none_text))
        choices = [{'value': value, 'label': label, 'disabled': (disabled or {}).get(value)}
                   for value, label in entries]
        if not any(_same(value, raw) for value, _ in entries):
            choices.insert(0, {'value': raw, 'label': f"{_value_text(raw) or '(none)'}  (not available)",
                               'disabled': None, 'missing': True})
            field['issue'] = f"{_value_text(raw) or '(none)'} is not available"
        else:
            field['issue'] = next((c['disabled'] for c in choices if c['disabled'] and _same(c['value'], raw)), None)
        field.update(kind='choice', choices=choices, value=raw)
    elif kind == 'str':
        field.update(kind='text', text=_value_text(raw), issue=ctx.problem(param, raw))
    elif kind in ('float_list', 'points'):
        field.update(kind='list', text=_list_text(kind, raw), issue=ctx.problem(param, raw),
                     placeholder='x, y; x, y; ...' if kind == 'points' else 'a, b, c')
    elif kind == 'table':
        field.update(kind='table', text=_table_text(raw), issue=ctx.problem(param, raw),
                     columns=[{'name': name, 'unit': _shown_unit(unit)} for name, unit in param.columns])
    elif kind == 'names':
        names = (ctx.reference_names(param.ref_kind) if param.ref_kind
                 else [key for key in (raw or []) if isinstance(key, str)])
        checked = [key for key in (raw or []) if isinstance(key, str)] if isinstance(raw, (list, tuple)) else []
        choices = [{'value': name, 'label': name} for name in names]
        choices += [{'value': name, 'label': f'{name}  (not available here)', 'missing': True}
                    for name in checked if name not in names]
        field.update(kind='names', choices=choices, value=checked, issue=ctx.problem(param, raw))
    else:
        raise ValueError(f"Param '{param.name}': no form field for kind {kind!r}")
    return field


def selection_choices(spec, kind, allow_outer_faces=True, allow_interior=True, object_kinds=(), exclude=()):
    """[{value, label, tip}] a selection of `kind` may hold (gui.forms.selection_entries' rule and wording)."""
    if kind not in _ENTITY_LISTERS:
        raise ValueError(f"unknown selection kind {kind!r}; valid: {', '.join(_ENTITY_LISTERS)}")
    geometry_kind_of = {obj.name: obj.kind for obj in spec.geometry}
    entries = []
    for name in _ENTITY_LISTERS[kind](spec):
        if name == 'all':
            if not object_kinds:
                entries.append({'value': name, 'label': 'all  (entire domain)', 'tip': _ALL_ENTRY_TIP})
        elif name in FACES_3D:
            if allow_outer_faces:
                entries.append({'value': name, 'label': (FACE_LABELS_3D if spec.is_3d else FACE_LABELS)[name],
                                'tip': f"Outer {'face' if spec.is_3d else 'edge'} of the simulated region."})
        else:
            geometry_kind = geometry_kind_of.get(name)
            if (kind == 'boundary' and not allow_interior) or (object_kinds and geometry_kind not in object_kinds):
                continue
            kind_label = (GEOMETRY_KINDS[geometry_kind].label.lower() if geometry_kind in GEOMETRY_KINDS
                          else str(geometry_kind))
            label = (f'{name}  (perimeter of {kind_label})' if kind == 'boundary' else
                     f'{name}  (outline of {kind_label})' if kind == 'interface' else f'{name}  ({kind_label})')
            entries.append({'value': name, 'label': label, 'tip': ''})
    for selection in spec.selections:
        if selection.kind == kind and selection.name not in set(exclude):
            entries.append({'value': selection.name, 'label': f'{selection.name}  (named selection)',
                            'tip': ', '.join(map(str, selection.entities))})
    return entries


def _selection_field(key, label, choices, selected, single=False, tip=''):
    checked = [entity for entity in (selected or []) if isinstance(entity, str)]
    listed = {choice['value'] for choice in choices}
    missing = [entity for entity in checked if entity not in listed]
    choices = choices + [{'value': entity, 'label': f'{entity}  (not available here)', 'missing': True}
                         for entity in missing]
    return {'key': key, 'label': label, 'kind': 'selection', 'value': checked, 'choices': choices, 'single': single,
            'tip': tip, 'issue': f"not available here: {', '.join(missing)}" if missing else None}


def _node_title(path):
    if len(path) == 1:
        return _ROOT_TITLES.get(path[0], str(path[0]))
    return f"{_NODE_TITLES.get(path[0], str(path[0]))}: {' / '.join(map(str, path[1:]))}"


# ---- builders ----
def _build(document, path) -> _Form:
    form = _Form(document, path)
    builder = _BUILDERS.get(path[0])
    if builder is None:
        form.give_up(f'no described form for {path[0]!r} nodes yet')
        return form
    if not document.node_exists(path):
        raise KeyError(f'no node {list(path)}')
    builder(form)
    return form


def _build_model(form):
    spec = form.spec
    fields = form.section()
    form.add(fields, {'key': 'title', 'label': 'Title', 'kind': 'text', 'value': spec.title,
                      'text': str(spec.title or ''),
                      'tip': 'Free-text name of the model. It does not affect the simulation.'},
             form.set_key('title'))
    form.add(fields, {'key': 'description', 'label': 'Description', 'kind': 'markdown',
                      'value': spec.description or '', 'text': spec.description or '',
                      'placeholder': 'What the model shows and how to read its results',
                      'tip': 'Free text saved with the model, shown formatted as Markdown (headings, **bold**, lists, '
                             'tables). Double-click to edit. It does not affect the simulation.'},
             form.set_key('description'))
    counts = ((len(spec.parameters), 'parameter'), (len(spec.geometry), 'geometry object'),
              (len(spec.selections), 'selection'), (len(spec.materials), 'material'),
              (len(spec.physics), 'physics'), (len(spec.couplings), 'coupling'),
              (len(spec.derived_values), 'derived value'))
    form.summary = ', '.join(f"{count} {noun}{'' if count == 1 or noun == 'physics' else 's'}"
                             for count, noun in counts)


def _build_parameters(form):
    ctx = _Context(form.document)
    fields = form.section('', 'A value can be a number or an expression of other parameters, units such as nm or '
                              'fs, physical constants and functions such as sine or square root.')
    for parameter in form.spec.parameters:
        name = parameter.name
        param = replace(_PARAMETER_EXPRESSION, label=name)
        field = param_field(param, parameter.expression, ctx, f'{name}.expression')
        field['kind'] = 'expression'
        if name in ctx.parameter_errors:
            field['issue'] = str(ctx.parameter_errors[name])
        elif name in ctx.parameters:
            field['readback'] = f'= {ctx.parameters[name]:.6g}'
        if parameter.description:
            field['tip'] = f'{parameter.description}\n\n{param.tip}'

        def apply_expression(value, name=name):
            if value is None:
                raise ValueError(f"parameter '{name}': an expression is required")
            return form.mutate('parameters', lambda spec: setattr(spec.parameter(name), 'expression', value),
                               f'Set parameter {name}')

        def apply_description(value, name=name):
            return form.mutate('parameters', lambda spec: setattr(spec.parameter(name), 'description',
                                                                  value or ''), f'Describe parameter {name}')
        form.add(fields, field, apply_expression, param)
        form.add(fields, {'key': f'{name}.description', 'label': f'{name}: description', 'kind': 'text',
                          'value': parameter.description, 'text': str(parameter.description or ''),
                          'tip': _PARAMETER_DESCRIPTION.tip, 'secondary': True},
                 apply_description, _PARAMETER_DESCRIPTION)


def _build_geometry(form):
    if len(form.path) == 1:
        form.give_up('the domain form (Qt settings_panel._DOMAIN_PARAMS) has no Qt-free Params yet')
        return
    spec = form.spec
    name = form.path[1]
    geometry_object = spec.geometry_object(name)
    fields = form.section()
    form.name_field(fields)
    kind = GEOMETRY_KINDS.get(geometry_object.kind)
    if kind is None:
        form.readonly(fields, 'kind', 'Kind', str(geometry_object.kind))
        fields[-1]['issue'] = f"unknown geometry kind; valid: {', '.join(GEOMETRY_KINDS)}"
        return
    form.readonly(fields, 'kind', 'Kind', kind.label)
    non_domain = {other.name for other in spec.geometry
                  if other.kind not in GEOMETRY_KINDS or GEOMETRY_KINDS[other.kind].entity_kind != 'domain'}
    values = geometry_object.params if isinstance(geometry_object.params, dict) else {}
    shown = tuple(param for param in kind.params
                  if spec.is_3d or param.name not in Z_PARAM_NAMES or values.get(param.name) is not None)
    axis = values.get('axis') if spec.is_3d and geometry_object.kind in PRISM_KINDS else None
    note = (f'Extruded along {axis}: corner and centre labels name the shape\'s own x and y (the Qt form relabels '
            'them by model axis).' if axis in ('x', 'y') else '')
    ctx = _Context(form.document, exclude_names={name} | non_domain)
    form.param_fields(form.section('Parameters', note), shown, values, ctx, 'params.',
                      lambda key: form.set_key(f'params.{key}'))


def _build_selection(form):
    if len(form.path) == 1:
        form.summary = ('A selection is a named group of areas, edges, points or lines. Sources, materials and '
                        'results can all use the same selection, so a change in one place updates them all.')
        form.section()
        return
    spec = form.spec
    name = form.path[1]
    selection = spec.selection(name)
    fields = form.section()
    form.name_field(fields)
    kind_param = Param('kind', 'choice', SELECTION_KINDS[0], label='Kind', choices=SELECTION_KINDS,
                       choice_labels=tuple((k, _SELECTION_KIND_LABELS.get(k, k)) for k in SELECTION_KINDS),
                       tip=_SELECTION_KIND_TIP)

    def apply_kind(kind):
        def apply(spec):
            current = spec.selection(name)
            eligible = {entry['value'] for entry in selection_choices(spec, kind, exclude=(name,))}
            current.kind = kind
            current.entities = [entity for entity in current.entities if entity in eligible]
            current.side = (current.side or INTERFACE_SIDES[0]) if kind == 'interface' else ''
        return form.mutate('selections', apply, f'Set {name} kind')
    form.add(fields, param_field(kind_param, selection.kind, _Context(form.document), 'kind'), apply_kind, kind_param)
    if selection.kind not in SELECTION_KINDS:
        return
    if selection.kind == 'interface':
        side_param = Param('side', 'choice', INTERFACE_SIDES[0], label='Side', choices=INTERFACE_SIDES,
                           choice_labels=(('inside', 'Inside the objects'), ('outside', 'Outside the objects')),
                           tip=_SELECTION_SIDE_TIP)
        form.add(fields, param_field(side_param, selection.side, _Context(form.document), 'side'),
                 form.set_key('side'), side_param)
    form.add(form.section('Entities'),
             _selection_field('entities', 'Entities', selection_choices(spec, selection.kind, exclude=(name,)),
                              selection.entities),
             form.set_key('entities'))


def _build_physics(form):
    spec = form.spec
    name = form.path[1]
    physics = spec.physics_by_name(name)
    fields = form.section()
    form.name_field(fields)
    try:
        physics_type = form.registry.physics_type(physics.type)
    except KeyError as exc:
        form.readonly(fields, 'type', 'Type', str(physics.type))
        fields[-1]['issue'] = error_message(exc)
        return
    form.readonly(fields, 'type', 'Type', physics_type.label)
    mesh_value = physics.mesh
    try:
        mesh_value = spec.mesh_of(physics).name
    except KeyError:
        pass
    mesh_choices = [{'value': mesh.name, 'label': f'{mesh.name}  ({mesh.kind})'} for mesh in spec.meshes]
    mesh_choices.append({'value': _NEW_MESH_ENTRY, 'label': 'New mesh for this physics…',
                         'tip': 'Add an automatic mesh sized for this physics alone and move the physics onto it.'})
    mesh_field = {'key': 'mesh', 'label': 'Mesh', 'kind': 'choice', 'value': mesh_value, 'choices': mesh_choices,
                  'tip': _PHYSICS_MESH_TIP}
    if not any(choice['value'] == mesh_value for choice in mesh_choices):
        mesh_field['choices'] = [{'value': mesh_value, 'label': f'{mesh_value}  (not available)', 'missing': True}] \
            + mesh_choices
        mesh_field['issue'] = f'{mesh_value} is not available'

    def apply_mesh(value):
        if value == _NEW_MESH_ENTRY:
            form.document.add_mesh(TENSOR_MESH, name)
            return True
        form.document.set_physics_mesh(name, value)
        return True
    form.add(fields, mesh_field, apply_mesh)
    ctx = _Context(form.document)
    form.add(fields, param_field(_PHYSICS_EVERY, physics.every, ctx, 'every'), form.set_key('every'), _PHYSICS_EVERY)
    form.summary_of(physics_type)
    study_labels = []
    for study_name in physics_type.supported_studies:
        try:
            study_labels.append(form.registry.study_type(study_name).label)
        except KeyError:
            study_labels.append(str(study_name))
    stored = physics.settings if isinstance(physics.settings, dict) else {}
    try:
        on_elements = spec.mesh_of(physics).kind in FREE_MESH_KINDS
    except KeyError:
        on_elements = True
    shown = tuple(param for param in physics_type.settings
                  if on_elements or param.name != DISCRETIZATION_SETTING or param.name in stored)
    form.param_fields(form.section('Settings', 'Works with the study types: ' + (', '.join(study_labels) or 'none')
                                   + '.'),
                      shown, stored, ctx, 'settings.', lambda key: form.set_key(f'settings.{key}'))
    if physics_type.solver_roles:
        solver_fields = form.section('Solver', 'Pick another solver node in the desktop GUI; shown here read only.')
        assigned = physics.solvers if isinstance(physics.solvers, dict) else {}
        for role in physics_type.solver_roles:
            form.readonly(solver_fields, f'solver.{role}', SOLVER_ROLES.get(role, role),
                          assigned.get(role) or 'Automatic')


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
        form.readonly(fields, 'type', 'Type', str(feature.type))
        fields[-1]['issue'] = error_message(exc)
        return
    space = instance_space(physics_type, fill_defaults(physics_type.settings, physics.settings), spec.is_3d)
    form.readonly(fields, 'type', 'Type', f"{feature_type.label}  ({feature_type.category.replace('_', ' ')})")
    form.add(fields, {'key': 'enabled', 'label': 'Enabled', 'kind': 'bool', 'value': feature.enabled is True,
                      'tip': _ENABLED_TIP},
             lambda value: form.document.set_enabled(form.path, bool(value)) or True)
    form.summary_of(feature_type)
    params = tuple(param_in_space(param, space) for param in feature_type.params)
    channels = tuple(harmonic_channel_names(physics))
    if channels:
        params = tuple(replace(param, kind='choice', choices=channels,
                               default=param.default if param.default in channels else None)
                       if param.kind == 'str' and param.name == 'channel' else param for param in params)
    form.param_fields(form.section('Parameters', feature_precision_note(feature_type)), params, feature.params,
                      _Context(form.document), 'params.', lambda key: form.set_key(f'params.{key}'))
    if feature_type.selection_kind is not None:
        choices = selection_choices(spec, feature_type.selection_kind, feature_type.allow_outer_faces,
                                    feature_type.allow_interior, feature_type.object_kinds)
        form.add(form.section('Selection'),
                 _selection_field('selection', 'Selection', choices, feature.selection,
                                  single=feature_type.max_entities == 1),
                 form.set_key('selection'))


def _coupling_params(form, coupling, coupling_type):
    """settings_panel._coupling_params: 'source_field' / 'target_slot' text params as drop-downs."""
    def physics_type_named(physics_name):
        try:
            return form.registry.physics_type(form.spec.physics_by_name(physics_name).type)
        except KeyError:
            return None
    params = []
    for param in coupling_type.params:
        entries = ()
        if param.kind == 'str' and param.name == 'source_field':
            physics_type = physics_type_named(coupling.source)
            if physics_type is not None:
                entries = tuple((info.name, f'{info.label}  ({info.name})') for info in physics_type.state_fields)
        elif param.kind == 'str' and param.name == 'target_slot':
            physics_type = physics_type_named(coupling.target)
            if physics_type is not None:
                entries = tuple((slot, _slot_display(slot, meaning))
                                for slot, (_unit, meaning) in physics_type.source_slots.items())
        if entries:
            choices = tuple(value for value, _text in entries)
            param = replace(param, kind='choice', choices=choices,
                            default=param.default if param.default in choices else None, choice_labels=entries)
        params.append(param)
    return tuple(params)


def _slot_display(slot, meaning):
    """settings_panel._slot_display: the meaning up to the first ':', ';' or ' (', plus the slot name."""
    short = meaning
    for separator in (':', ';', ' ('):
        short = short.split(separator, 1)[0]
    short = short.strip().rstrip('.')
    return f'{short}  ({slot})' if short else slot


def _build_coupling(form):
    spec = form.spec
    name = form.path[1]
    coupling = spec.coupling(name)
    fields = form.section()
    form.name_field(fields)
    try:
        coupling_type = form.registry.coupling_type(coupling.type)
    except KeyError as exc:
        form.readonly(fields, 'type', 'Type', str(coupling.type))
        fields[-1]['issue'] = error_message(exc)
        return
    form.readonly(fields, 'type', 'Type', coupling_type.label)
    ctx = _Context(form.document)
    for role, label in (('source', 'Source'), ('target', 'Target')):
        choices = []
        for physics in spec.physics:
            if coupling_type_accepts(coupling_type, role, physics.type):
                try:
                    type_label = form.registry.physics_type(physics.type).label
                except KeyError:
                    type_label = str(physics.type)
                choices.append({'value': physics.name, 'label': f'{physics.name}  ({type_label})'})
        current = getattr(coupling, role)
        role_field = {'key': role, 'label': label, 'kind': 'choice', 'value': current, 'choices': choices,
                      'tip': _COUPLING_ROLE_TIPS[role]}
        if not any(choice['value'] == current for choice in choices):
            choices.insert(0, {'value': current, 'label': f"{current or '(none)'}  (not available)", 'missing': True})
            role_field['issue'] = f"{current or '(none)'} is not available"
        form.add(fields, role_field, form.set_key(role))
    form.add(fields, param_field(_COUPLING_EVERY, coupling.every, ctx, 'every'), form.set_key('every'),
             _COUPLING_EVERY)
    form.add(fields, {'key': 'enabled', 'label': 'Enabled', 'kind': 'bool', 'value': coupling.enabled is True,
                      'tip': _ENABLED_TIP},
             lambda value: form.document.set_enabled(form.path, bool(value)) or True)
    form.summary_of(coupling_type)
    form.param_fields(form.section('Parameters'), _coupling_params(form, coupling, coupling_type), coupling.params,
                      _Context(form.document, expression_names=('value',)), 'params.',
                      lambda key: form.set_key(f'params.{key}'))


def _build_solver(form):
    if len(form.path) == 1:
        form.give_up('the solver defaults form (backend, precision) has no Qt-free Params yet')
        return
    spec = form.spec
    name = form.path[1]
    solver = spec.solver(name)
    fields = form.section()
    form.name_field(fields)
    try:
        solver_type = form.registry.solver_type(solver.type)
    except KeyError as exc:
        form.readonly(fields, 'type', 'Type', str(solver.type))
        fields[-1]['issue'] = error_message(exc)
        return
    form.readonly(fields, 'type', 'Type', solver_type.label)
    users = solver_users(spec, name)
    form.readonly(fields, 'used_by', 'Used by',
                  ', '.join(f'{physics} ({SOLVER_ROLES.get(role, role).lower()})' for physics, role in users)
                  or 'nothing yet: pick it in the Solver group of a physics',
                  "Physics roles this solver fills. Assign it in the Solver group of a physics' settings.")
    form.summary_of(solver_type)
    backend = solver_backend(spec)
    unavailable = (solver_type.unavailable_choices(backend)
                   if solver_type.unavailable_choices is not None and backend in ('gpu', 'cpu') else None)
    form.param_fields(form.section('Settings'), solver_type.params, solver.settings, _Context(form.document),
                      'settings.', lambda key: form.set_key(f'settings.{key}'), disabled_choices=unavailable)


def _build_study(form):
    spec = form.spec
    study = spec.study
    fields = form.section()
    study_types = form.registry.study_types()
    choices = [{'value': study_type.name, 'label': study_type.label,
                'tip': study_type.summary or study_type.description} for study_type in study_types]
    type_field = {'key': 'type', 'label': 'Study type', 'kind': 'choice', 'value': study.type, 'choices': choices,
                  'tip': 'Settings that the new study type does not use are dropped'}

    def apply_type(type_name):
        known = {param.name for param in form.registry.study_type(type_name).params}

        def apply(spec):
            spec.study.type = type_name
            spec.study.settings = {key: value for key, value in spec.study.settings.items() if key in known}
        return form.mutate('study', apply, 'Set study type')
    form.add(fields, type_field, apply_type)
    try:
        study_type = form.registry.study_type(study.type)
    except KeyError as exc:
        type_field['issue'] = error_message(exc)
        return
    form.summary_of(study_type)
    form.param_fields(form.section('Settings', 'Stored fields, cut planes, sweep, mesh refinement and parameter '
                                               'estimation: edit them in the desktop GUI for now.'),
                      study_type.params, study.settings, _Context(form.document), 'settings.',
                      lambda key: form.set_key(f'settings.{key}'))


def _build_mesh(form):
    if len(form.path) == 1:
        form.give_up('the meshes overview is not described yet')
        return
    spec = form.spec
    name = form.path[1]
    mesh = spec.mesh_by_name(name)
    fields = form.section()
    form.name_field(fields)
    on_mesh = [physics.name for physics in spec.physics_on(mesh.name)]
    default = spec.meshes[0].name == mesh.name
    form.readonly(fields, 'used_by', 'Used by', ('default mesh; ' if default else '')
                  + (', '.join(on_mesh) if on_mesh else 'unused: not built'))
    values = {param.name: getattr(mesh, param.name) for param in MESH_PARAMS}
    mesh_fields = form.section('Mesh', 'Automatic sizes, refinements, axes and the memory override: desktop GUI.')
    form.param_fields(mesh_fields, MESH_PARAMS, values, _Context(form.document), '',
                      lambda key: None if key == 'mode' else form.set_key(key))
    for field in mesh_fields:
        if field['key'] == 'mode':   # mesh_form._set_mesh_mode fills in the automatic sizes: a Qt mixin rule
            field['enabled'] = False
            field['tip'] = (field.get('tip') or '') + '\n\nSwitch the mode in the desktop GUI (it fills in sizes).'
        if field['key'] == 'kind' and mesh.kind not in MESH_KINDS:
            field['issue'] = f'unknown mesh kind {mesh.kind!r}'


def _build_material(form):
    if len(form.path) == 1:
        form.summary = ('Materials give properties to areas of the model. Where areas overlap, the material lower '
                        "in the list wins.\n\nA material on 'all' is the background: it fills every cell no other "
                        'material covers.\n\nA library material fills in measured values; you can override any of '
                        'them.')
        form.section()
        return
    from .. import materials as material_library
    spec = form.spec
    name = form.path[1]
    material = spec.material(name)
    fields = form.section()
    form.name_field(fields)
    library_choices = [{'value': None, 'label': '(none)'}] + [
        {'value': key, 'label': key, 'tip': entry.summary} for key, entry in sorted(material_library.REGISTRY.items())]
    library_field = {'key': 'library', 'label': 'Library', 'kind': 'choice', 'value': material.library,
                     'choices': library_choices, 'tip': 'Library values are used for every property left empty'}
    if material.library is not None and material.library not in material_library.REGISTRY:
        library_field['choices'].insert(0, {'value': material.library, 'label': f'{material.library}  '
                                            '(not available)', 'missing': True})
        library_field['issue'] = f'{material.library} is not available'
    form.add(fields, library_field, form.set_key('library'))
    form.add(form.section('Selection'),
             _selection_field('selection', 'Domains', selection_choices(spec, 'domain'), material.selection),
             form.set_key('selection'))
    properties = material.properties if isinstance(material.properties, dict) else {}
    ctx = _Context(form.document)

    def apply_of(key):
        def apply(value):
            def change(spec):
                stored = spec.material(name).properties
                if value is None:
                    stored.pop(key, None)
                else:
                    stored[key] = value
            return form.mutate('materials', change, f'Set {name}.{key}')
        return apply
    present = list(dict.fromkeys(physics.type for physics in spec.physics))
    shown = set()
    for type_name in present:
        try:
            physics_type = form.registry.physics_type(type_name)
        except KeyError:
            continue
        params = tuple(replace(param, optional=True) for param in physics_type.material_properties
                       if param.name not in shown)
        if not params:
            continue
        shown.update(param.name for param in params)
        section = form.section(physics_type.label, 'An empty field uses the library value, or else the default.')
        for param in params:
            form.add(section, param_field(param, properties.get(param.name), ctx, f'properties.{param.name}'),
                     apply_of(param.name), param)
    other = [key for key in properties if key not in shown]
    if other:
        section = form.section('Other properties', 'Properties of physics not in the model, or unknown ones.')
        known = {param.name: param for physics_type in form.registry.physics_types()
                 for param in physics_type.material_properties}
        for key in other:
            param = replace(known.get(key, replace(_MATERIAL_UNKNOWN, label=str(key))), optional=True)
            form.add(section, param_field(param, properties[key], ctx, f'properties.{key}'), apply_of(key), param)
    if material.dispersion:
        form.section('Frequency dependence', 'This material has dispersion poles or crystal data: edit them in the '
                                             'desktop GUI.')


_BUILDERS = {'model': _build_model, 'parameters': _build_parameters, 'geometry': _build_geometry,
             'selections': _build_selection, 'selection': _build_selection,
             'materials': _build_material, 'material': _build_material,
             'physics': _build_physics, 'feature': _build_feature, 'coupling': _build_coupling,
             'solver': _build_solver, 'study': _build_study, 'mesh': _build_mesh}
# not described (fallback): the 'couplings', 'meshes' and 'solvers' roots, 'estimation', 'results',
# 'derived_values', 'derived', 'analytic_curves', 'curve', 'derived_curves', 'derived_curve', 'derived_plot',
# 'computed_results' (gui result_settings_form / estimation_form / mesh_form overview)
