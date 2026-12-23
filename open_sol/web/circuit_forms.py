"""Settings forms of the photonic circuit view: the forms protocol and texts of web.forms_core over a circuit instead of
a model. Fields come from the component catalogue, so a new component needs nothing here.

Form paths: ['circuit'] (analysis, parameters, title and description), ['instance', name], ['connection', first,
second], ['external', name]. Field keys: 'parameters.<name>' of a component, 'analysis.type' and
'analysis.<group>.<name>', 'param.<name>.<column>' of the circuit's parameter table."""
import functools
import os

from ..app_state.form_text import parse_number_or_text, same_value
from ..app_state.markdown_html import markdown_html
from ..model.expressions import evaluate_parameters, is_identifier, is_reserved_name, rename_in_expression
from ..model.schema import Param
from ..model.spec import ParameterSpec
from .circuit_document import stored_file_name
from .circuit_drawing import component_catalogue, component_types, split_reference
from .forms_core import Form, check_text, choice_field, edit_value, param_field, path_of, reply_of
from .forms_schema import parameter_table

FILE_DIALOG = {'kind': 'import', 'title': 'Choose S-parameter file',
               'filter': [*(f'.s{ports}p' for ports in range(1, 65)), '.ts']}
_NAME_RULE = 'A name is letters, digits and _, not starting with a digit.'
_NAME = Param('name', 'str', '', label='Name', tip='Name of this component on the drawing and in the results.\n\n'
                                                   'Letters, digits and underscores, not starting with a digit.')
_EXTERNAL_NAME = Param('name', 'str', '', label='Name', tip='Name of this port of the circuit in the results.')
_TITLE_TIP = 'Free-text name of the circuit. It does not affect the calculation.'
_DESCRIPTION_TIP = ('Free text saved with the circuit, shown formatted as Markdown (headings, **bold**, lists, '
                    'tables). Double-click to edit.')
_NUMERIC = frozenset({'float', 'int', 'expression', 'float_list', 'points', 'table'})     # kinds that hold expressions


# ---- parameter descriptors ----
@functools.lru_cache(maxsize=1)
def _settings() -> dict:
    """{'common' | analysis name: [catalogue param]}."""
    catalogue = component_catalogue()
    return {'common': catalogue['common_settings'], **{entry['name']: entry['params']
                                                       for entry in catalogue['analyses']}}


def _param(info) -> Param:
    """The Param a catalogue entry describes."""
    return Param(info['name'], info['kind'], info['default'], info['label'], info['unit'], min=info['min'],
                 max=info['max'], min_exclusive=info['min_exclusive'], optional=info['optional'], tip=info['tip'],
                 choices=tuple(choice['value'] for choice in info['choices']),
                 choice_labels=tuple((choice['value'], choice['label']) for choice in info['choices']),
                 columns=tuple((column['name'], column['unit']) for column in info['columns']),
                 visible_if=tuple((rule['param'], tuple(rule['values'])) for rule in info['visible_if']))


@functools.lru_cache(maxsize=1)
def _component_params() -> dict:
    """{component type: ((catalogue param, Param), ...)}."""
    return {name: tuple((info, _param(info)) for info in entry['params'])
            for name, entry in component_types().items()}


@functools.lru_cache(maxsize=1)
def _setting_params() -> dict:
    return {group: tuple(_param(info) for info in params) for group, params in _settings().items()}


# ---- the form ----
class _CircuitContent:
    """What Form and FormContext ask of a model document, answered for a circuit."""
    registry = None

    def __init__(self, circuit):
        self.spec = circuit
        self._errors = {}
        self._values = evaluate_parameters(circuit.parameters, self._errors)

    def parameters(self):
        return self._values

    def evaluation_errors(self):
        return self._errors

    def state_names(self):
        return ()


class CircuitForm(Form):
    """The form of one path of a CircuitDocument's circuit. selected: the path the page shows after the edit (a rename),
    None for the same."""

    def __init__(self, document, circuit, path, issues=()):
        super().__init__(_CircuitContent(circuit), path)
        self.circuit_document, self.selected = document, None
        self._issues = []
        _BUILDERS[path[0]](self)
        self.finish()
        fields = {field['key']: field for field in self._all_fields()}
        for issue in issues:
            place = issue_place(circuit, issue['path'])
            if tuple(place['form']) != tuple(path):
                continue
            field = fields.get(place['key'])
            if field is None or issue['level'] != 'error':              # a field shows its issue as a mistake, in red
                text = issue['message'] if place['key'] is None else f"{place['text']}: {issue['message']}"
                self._issues.append({'severity': issue['level'], 'message': text})
            elif not field.get('issue'):
                field['issue'] = issue['message']

    def _all_fields(self):
        for section in self.sections:
            for field in section['fields']:
                yield field
                for row in field.get('rows') or ():
                    yield from row['cells']

    def description(self) -> dict:
        return {'path': list(self.path), 'title': self.title, 'summary': self.summary, 'counts': [], 'details': '',
                'issues': self._issues, 'sections': self.sections}

    def change(self, label, change):
        """Commit change(circuit) as one undo step."""
        return self.circuit_document.edit(label, change) is not False

    def value_fields(self, fields, params, values, key_prefix, label, values_of):
        """param_fields whose edits keep only what differs from the default; values_of(circuit) -> the stored dict."""
        by_name = {param.name: param for param in params}

        def apply_of(name):
            return lambda value: self.change(f'Set {by_name[name].label} of {label}', lambda circuit: _set(
                values_of(circuit), by_name[name], value))
        self.param_fields(fields, params, values, self.ctx, key_prefix, apply_of, unknown_remover=lambda name: (
            lambda _value: self.change(f'Remove {name}', lambda circuit: values_of(circuit).pop(name, None))))


def _set(values, param, value):
    if same_value(value, param.default):
        values.pop(param.name, None)
    else:
        values[param.name] = value


def _build_circuit(form):
    circuit = form.spec
    form.title = 'Circuit'
    analyses = component_catalogue()['analyses']
    chosen = next((entry for entry in analyses if entry['name'] == circuit.analysis.type), None)
    fields = form.section('Analysis')

    def set_type(value):
        if value not in {entry['name'] for entry in analyses}:
            raise ValueError(f'there is no analysis {value!r}')
        return form.change('Choose analysis', lambda circuit: setattr(circuit.analysis, 'type', value))
    form.add(fields, choice_field('analysis.type', 'Calculate', [(entry['name'], entry['label']) for entry in analyses],
                                  circuit.analysis.type, item_tips={entry['name']: entry['summary']
                                                                    for entry in analyses}), set_type)
    if chosen is not None:
        form.note(fields, 'analysis.summary', chosen['summary'])
    for group in ('common', *([] if chosen is None else [chosen['name']])):
        form.value_fields(fields, _setting_params()[group], getattr(circuit.analysis, group), f'analysis.{group}.',
                          'the analysis', lambda circuit, group=group: getattr(circuit.analysis, group))

    content = form.document
    parameter_table(form, circuit.parameters, content.parameters(), content.evaluation_errors(),
                    {parameter.name: '' for parameter in circuit.parameters},
                    lambda name, column: lambda text: _edit_parameter(form, name, column, text),
                    lambda _value: form.change('Add parameter', _add_parameter),
                    lambda names: form.change('Remove parameters', lambda circuit: _remove_parameters(circuit, names)),
                    title='Parameters')

    fields = form.section('About this circuit')
    form.add(fields, {'key': 'title', 'label': 'Title', 'kind': 'text', 'value': circuit.title, 'text': circuit.title,
                      'tip': _TITLE_TIP, 'stacked': True},
             lambda value: form.change('Set title', lambda circuit: setattr(circuit, 'title', value)))
    form.add(fields, {'key': 'description', 'label': 'Description', 'kind': 'markdown', 'value': circuit.description,
                      'text': circuit.description, 'html': markdown_html(circuit.description), 'tip': _DESCRIPTION_TIP,
                      'placeholder': 'What the circuit does and how to read its results'},
             lambda value: form.change('Set description', lambda circuit: setattr(circuit, 'description', value)))


def _build_instance(form):
    circuit, name = form.spec, form.path[1]
    item = _found(circuit.instances, name)
    entry = component_types().get(item.type)
    form.title = entry['label'] if entry is not None else item.type
    fields = form.section()

    def rename(value):
        new = str(value).strip()
        if not is_identifier(new):
            raise ValueError(_NAME_RULE)
        if any(port.name == new for port in circuit.external_ports):
            raise ValueError(f'the name {new!r} is taken by an external port')
        form.selected = ['instance', new]
        return form.change(f'Rename {name}', lambda circuit: circuit.rename_instance(name, new))
    form.param(fields, _NAME, name, 'name', rename)
    if entry is None:
        form.note(fields, 'unknown', f'This program has no component {item.type!r}. Delete it, or open the file with '
                                     'the version that wrote it.', level='error')
        return
    form.summary = entry['summary']
    fields = form.section('Settings') if entry['params'] else fields

    def values_of(circuit):
        return circuit.instance(name).parameters
    plain = []
    for info, param in _component_params()[item.type]:
        if info['instance_type']:
            _instance_field(form, fields, info, param, item, values_of)
        elif info['is_file']:
            _file_field(form, fields, param, item, values_of)
        else:
            plain.append(param)
    special = {param.name for _, param in _component_params()[item.type]} - {param.name for param in plain}
    form.value_fields(fields, plain, {key: value for key, value in item.parameters.items() if key not in special},
                      'parameters.', name, values_of)


def _instance_field(form, fields, info, param, item, values_of):
    """A parameter that names another component: a choice among those of its type."""
    entries = [(other.name, other.name) for other in form.spec.instances if other.type == info['instance_type']]
    if param.optional:
        entries.insert(0, (None, '(the only one)'))
    field = choice_field(f'parameters.{param.name}', param.label, entries,
                         item.parameters.get(param.name, param.default), tip=param.tip)
    form.add(fields, field, lambda value: form.change(
        f'Set {param.label} of {item.name}', lambda circuit: _set(values_of(circuit), param, value)), param)


def _file_field(form, fields, param, item, values_of):
    """A file name with a button for the file browser, stored relative to the circuit's folder where possible."""
    key, folder = f'parameters.{param.name}', form.circuit_document.folder

    def stored(text):
        name = str(text).strip()
        if name and not os.path.isabs(name) and not folder:
            raise ValueError('The circuit is not saved yet, so it has no folder where a short file name could start. '
                             'Give the whole path, or save the circuit first.')
        return stored_file_name(name, '', folder) if name else ''

    def apply(value):
        return form.change(f'Set {param.label} of {item.name}',
                           lambda circuit: _set(values_of(circuit), param, stored(value)))
    raw = item.parameters.get(param.name, param.default)
    form.add(fields, {**param_field(param, raw, form.ctx, key), 'stacked': True}, apply, param, parse=stored,
             ctx=form.ctx)
    form.button(fields, f'{key}.browse', 'Choose file…', apply, action='file', file=FILE_DIALOG)


def _build_external(form):
    circuit, name = form.spec, form.path[1]
    port = _found(circuit.external_ports, name)
    form.title = 'External port'
    form.summary = ('A port of the whole circuit. The spectrum gives the light between it and every other port, the '
                    'data link the light that leaves here.')
    fields = form.section()

    def rename(value):
        new = str(value).strip()
        if not new:
            raise ValueError('A name is needed.')
        if new != name and any(item.name == new for item in (*circuit.instances, *circuit.external_ports)):
            raise ValueError(f'the name {new!r} is taken')
        form.selected = ['external', new]
        return form.change(f'Rename {name}', lambda circuit: setattr(_found(circuit.external_ports, name), 'name', new))
    form.param(fields, _EXTERNAL_NAME, name, 'name', rename)
    form.readonly(fields, 'port', 'Port', port_text(circuit, port.port))


def _build_connection(form):
    circuit, ends = form.spec, form.path[1:]
    if len(ends) != 2 or not any((item.first, item.second) == ends for item in circuit.connections):
        raise KeyError(f'no node {list(form.path)}')
    form.title = 'Connection'
    fields = form.section()
    for key, end in zip(('first', 'second'), ends):
        form.readonly(fields, key, {'first': 'From', 'second': 'To'}[key], port_text(circuit, end))


_BUILDERS = {'circuit': _build_circuit, 'instance': _build_instance, 'external': _build_external,
             'connection': _build_connection}


def _found(items, name):
    """The item of this name; KeyError 'no node' (the page selects something else) when it is gone."""
    for item in items:
        if item.name == name:
            return item
    raise KeyError(f'no node {name!r}')


# ---- the circuit's parameters ----
def _add_parameter(circuit):
    taken = {parameter.name for parameter in circuit.parameters}
    name = next(name for number in range(1, len(taken) + 2) if (name := f'p{number}') not in taken)
    circuit.parameters.append(ParameterSpec(name, 0.0))


def _remove_parameters(circuit, names):
    if not names:
        raise ValueError('Remove parameters: tick the rows first')
    circuit.parameters = [parameter for parameter in circuit.parameters if parameter.name not in names]


def _edit_parameter(form, name, column, text):
    if column == 'name':
        new = text.strip()
        return False if new == name else form.change(f'Rename parameter {name}',
                                                     lambda circuit: rename_parameter(circuit, name, new))
    if column == 'expression' and not text.strip():
        raise ValueError(f"Parameter '{name}': an expression is required")
    value = parse_number_or_text(text) if column == 'expression' else text
    return form.change(f'Set parameter {name}', lambda circuit: setattr(_found(circuit.parameters, name), column,
                                                                        value))


def rename_parameter(circuit, old, new):
    """Rename a parameter of the circuit and every expression that uses it."""
    if not is_identifier(new) or is_reserved_name(new):
        raise ValueError(f'{new!r} cannot be used as a name. {_NAME_RULE} Names of units, constants and functions are '
                         'taken.')
    if any(parameter.name == new for parameter in circuit.parameters):
        raise ValueError(f'the name {new!r} is taken')

    def renamed(value):
        return [renamed(item) for item in value] if isinstance(value, list) else rename_in_expression(value, old, new)

    _found(circuit.parameters, old).name = new
    for parameter in circuit.parameters:
        parameter.expression = renamed(parameter.expression)
    holders = [(item.parameters, [param for _, param in _component_params().get(item.type, ())])
               for item in circuit.instances]
    holders += [(getattr(circuit.analysis, group), params) for group, params in _setting_params().items()]
    for values, params in holders:
        for param in params:
            if param.kind in _NUMERIC and param.name in values:
                values[param.name] = renamed(values[param.name])


# ---- words and places ----
def port_text(circuit, reference) -> str:
    """'laser_1, Out' of 'laser_1.out'."""
    instance, name = split_reference(reference)
    kind = next((item.type for item in circuit.instances if item.name == instance), None)
    ports = component_types().get(kind, {'ports': ()})['ports']
    label = next((port['label'] for port in ports if port['name'] == name), name)
    return f'{instance}, {label}'


def issue_place(circuit, path) -> dict:
    """{'form': path of the form, 'key': its field or None, 'text': the place in words} of an issue path of
    check_circuit."""
    kind, rest = path[0], path[1:]
    if kind == 'instances':
        component_type = next((item.type for item in circuit.instances if item.name == rest[0]), None)
        params = _component_params().get(component_type, ())
        label = next((param.label for _, param in params if rest[1:] and param.name == rest[1]), rest[-1])
        return {'form': ['instance', rest[0]], 'key': f'parameters.{rest[1]}' if rest[1:] else None,
                'text': f'{rest[0]}: {label}' if rest[1:] else rest[0]}
    if kind == 'connections':
        item = circuit.connections[rest[0]]
        return {'form': ['connection', item.first, item.second], 'key': None,
                'text': f'{port_text(circuit, item.first)} – {port_text(circuit, item.second)}'}
    if kind == 'external_ports':
        return {'form': ['external', rest[0]], 'key': None, 'text': f'External port {rest[0]}'}
    if kind == 'parameters':
        return {'form': ['circuit'], 'key': f'param.{rest[0]}.expression', 'text': f'Parameter {rest[0]}'}
    if kind == 'analysis':
        label = next((param.label for param in _setting_params().get(rest[0], ()) if param.name == rest[1]),
                     rest[1]) if len(rest) == 2 else 'Analysis'
        return {'form': ['circuit'], 'key': f'analysis.{rest[0]}.{rest[1]}' if len(rest) == 2 else None,
                'text': label}
    raise ValueError(f'unknown place {path!r} of a circuit problem')


# ---- requests ----
def _form(document, path, checked=False):
    if path[0] not in _BUILDERS or len(path) != {'circuit': 1, 'connection': 3}.get(path[0], 2):
        raise KeyError(f'no node {list(path)}')
    circuit, issues = document.circuit, ()
    if checked:
        circuit, report = document.checked()
        issues = report['issues']
    return CircuitForm(document, circuit, path, issues)


def describe_form(document, path) -> dict:
    return _form(document, path_of(path), checked=True).description()


def check_field(document, body) -> dict:
    return check_text(_form(document, path_of(body.get('path'))), str(body.get('key')), str(body.get('text', '')))


def edit_field(document, body) -> dict:
    """Commit one field; the reply names the path to select when the edit renamed it."""
    args = body.get('args')
    if body.get('edit') != 'field' or not isinstance(args, dict):
        raise ValueError("expected {path, edit: 'field', args: {key, text | value}}")
    form = _form(document, path_of(body.get('path')))
    setter = form.setters.get(args.get('key'))
    if setter is None:
        raise KeyError(f'the form of {list(form.path)} has no editable field {args.get("key")!r}')
    reply = reply_of(setter.apply(edit_value(form, setter, args['key'], args)))
    if form.selected is not None:
        reply['selected'] = form.selected
    return reply
