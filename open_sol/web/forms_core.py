"""Core of the browser GUI's declarative settings forms (web.forms_schema registers the routes; forms_schema,
forms_mesh, forms_material and forms_results hold the node builders): the Form under construction, Param fields,
text parsing, and the edit / check endpoints' work.

Description: {path, title, summary, counts: [{count, noun}], details, issues: [{severity, message}], sections: [section]}
or {path, title, fallback: true, reason} for nodes no builder describes (forms.js shows the reason); `counts` (the
Model form's) is drawn as a row of chips above the summary, zero counts dimmed.
Section: {title, note, fields, key, level, collapsible, collapsed, check, disabled}; level indents a sub-section (a
refinement, pole, estimation item), collapsible sections remember their state per key in the browser, `check` is a
'bool' field drawn in the section header (a checkable group: sweep, mesh refinement, estimation), `disabled` a reason
the whole section is greyed out (its fields are sent disabled too).
Field: {key, label, kind, value, text, html, choices: [{value, label, tip, disabled, missing}], unit, tip, help, min, max,
enabled, reason, issue, readback, placeholder, single, swatch, level, action, suggestions, ...}; kind 'number' | 'expression' |
'list' | 'table' | 'text' | 'markdown' | 'choice' | 'bool' | 'names' | 'selection' | 'readonly' | 'note' | 'button'
| 'grid'. Number-like, list, table and text fields are committed as text (args {key, text}) and parsed here by their
Param kind (as gui.forms' editors parse them) or the field's own parse function; the others as JSON values (args
{key, value}). A 'button' commits its `value` (action 'file': the path the browser's file dialog picked, `file`
{kind, title, filter} its options; 'selection': the row ids ticked in the grid named by `grid`; 'show_results': shows
the Results panel and commits nothing; 'show_panel': shows the panel `panel` (e.g. 'flow') and commits nothing; 'node_menu': opens the tree context menu of
node `path` under the button and commits nothing); a disabled one carries its `reason`. A 'note' is a text across the row
(`level` hint / info / warning / error / title, optional `swatch` colour). `suggestions` [{value, label}] of a text
field are offered while typing (any text is accepted). A 'grid' holds rows of cell fields ({id, cells}) committed like
any field; its `columns` [{label, tip, max_chars}] are as wide as their longest text up to `max_chars` characters, a
column with max_chars null takes the remaining width. `hover` of a 'readonly' field leads its tooltip (in a grid cell it
replaces the tip). A check_value problem never blocks the commit (as in the Qt forms: the value is stored and shown in red); a
parse problem does (ValueError -> 400). An edit reply may carry a `note` (an edit side effect the Qt GUI reports in
its status bar). `search` (a hint text) of a 'choice' opens its list
under a search box over labels and tips; a choice with `prompt` ('Choose a …') is left out of that list. `stacked` puts the label above an editor across the whole row (always for 'markdown' and 'table'
fields: long texts never sit in the value column). `help` is a Param's full help text (What's This, Shift+F1; Qt setWhatsThis). POST /api/forms/check {path, key, text} answers {issue, readback} of uncommitted text (the red mark
and value read-back while typing)."""
import json
import math
from dataclasses import dataclass

from ..app_state.document import issue_node_path
from ..app_state.form_text import (EMPTY_SELECTION_HINTS, FormContext, list_text, param_tooltip, parse_list,
                                   parse_number_or_text, parse_table, same_value, selection_entries, shown_unit,
                                   table_text, value_text)
from ..app_state.node_forms import node_title
from ..model.expressions import ExpressionError, error_message
from ..model.schema import Param, fill_defaults, param_visible
from .model_view import set_value

TEXT_KINDS = frozenset({'number', 'expression', 'list', 'table', 'text', 'markdown'})   # committed as text
VALUE_KINDS = frozenset({'choice', 'bool', 'names', 'selection', 'button'})              # committed as JSON values
NAME_PARAM = Param('name', 'str', '', label='Name',
                   tip='Name used to refer to this node elsewhere in the model; renaming updates every reference.')


@dataclass
class Setter:
    kind: str
    param: object          # Param or None
    apply: object          # apply(value) -> changed | (changed, note)
    parse: object = None   # parse(text) -> value (ValueError = the parse problem), else by the Param kind
    ctx: object = None     # FormContext of the live check (expression problems, value read-back)


def path_of(raw):
    if isinstance(raw, (list, tuple)):
        parts = raw
    elif not isinstance(raw, (str, type(None))):
        raise ValueError(f'path must be a JSON list of strings, got {raw!r}')
    else:
        try:
            parts = json.loads(raw or 'null')
        except ValueError:
            raise ValueError(f'path must be a JSON list of strings, got {raw!r}') from None
    if not isinstance(parts, list) or not parts:
        raise ValueError(f'path must be a non-empty JSON list of strings, got {raw!r}')
    return tuple(str(part) for part in parts)


def parse_text(param, field_kind, text):
    """Committed value of editor text by its Param kind (ValueError = the parse problem that blocks the commit)."""
    stripped = text.strip()
    optional = param is None or param.optional
    if field_kind in ('number', 'expression'):
        if not stripped:
            if optional:
                return None
            raise ValueError('a value is required')
        return parse_number_or_text(stripped, integer=param is not None and param.kind == 'int')
    if field_kind in ('text', 'markdown'):
        return None if (not stripped and param is not None and param.optional and param.kind == 'str') else text
    if field_kind == 'table':   # gui.forms.TableEdit
        rows = parse_table(text)
        return None if param is not None and param.optional and not rows else rows
    if field_kind == 'list':
        value, problem = parse_list(param.kind, text)
        if problem is not None:
            raise ValueError(problem)
        return value
    raise ValueError(f'field kind {field_kind!r} takes no text')


def plain_number(optional=False, integer=False, minimum=None, maximum=None, none_text=''):
    """parse(text) of a plain number editor (gui.forms.NumberEdit / IntSpinBox: no expressions); empty -> None when
    optional (none_text: what an empty field means, e.g. 'No limit')."""
    def parse(text):
        stripped = text.strip()
        if not stripped or (none_text and stripped == none_text):
            if optional:
                return None
            raise ValueError('a value is required')
        try:
            value = int(stripped) if integer else float(stripped)
        except ValueError:
            raise ValueError(f"'{stripped}' is not {'a whole number' if integer else 'a number'}") from None
        if not integer and not math.isfinite(value):   # nan / inf / 1e999: bound checks pass NaN, JSON refuses them
            raise ValueError(f"'{stripped}' is not a finite number")
        if minimum is not None and value < minimum:
            raise ValueError(f'must be >= {minimum}')
        if maximum is not None and value > maximum:
            raise ValueError(f'must be <= {maximum}')
        return value
    return parse


class Form:
    """One node's form under construction: sections of fields and the setter of every editable field."""

    def __init__(self, document, path):
        self.document = document
        self.registry = document.registry
        self.spec = document.spec
        self.path = path
        self.title = node_title(path)
        self.summary = ''
        self.counts = []           # [{count, noun}]: the Model form's chips
        self.details = ''
        self.sections = []
        self.setters = {}          # key -> Setter
        self._readonly = set()     # keys of the read-only fields (keys are unique per form)
        self.fallback = False
        self.reason = ''
        self._ctx = None

    @property
    def ctx(self):
        """The plain FormContext of this form (built once)."""
        if self._ctx is None:
            self._ctx = FormContext(self.document)
        return self._ctx

    def context(self, **options):
        return FormContext(self.document, **options) if options else self.ctx

    def description(self) -> dict:
        if self.fallback:
            return {'path': list(self.path), 'title': self.title, 'fallback': True, 'reason': self.reason}
        issues = [{'severity': issue.level, 'message': issue.message} for issue in self.document.issues()
                  if issue_node_path(issue) == self.path]
        return {'path': list(self.path), 'title': self.title, 'summary': self.summary, 'counts': self.counts,
                'details': self.details, 'issues': issues, 'sections': self.sections}

    def give_up(self, reason):
        self.fallback, self.reason = True, reason

    def section(self, title='', note='', *, key=None, level=0, collapsible=False, collapsed=False, check=None,
                disabled=''):
        """Append a section and return its field list; check: (field, apply) of a header check box."""
        section = {'title': title, 'note': note, 'fields': [], 'key': key or f'{len(self.sections)}:{title}',
                   'level': level, 'collapsible': collapsible, 'collapsed': collapsed, 'disabled': disabled or ''}
        if check is not None:
            field, apply = check
            field.setdefault('kind', 'bool')
            self._register(field, apply, None, None, None)
            section['check'] = field
        self.sections.append(section)
        return section['fields']

    def _register(self, field, apply, param, parse, ctx):
        key = field['key']
        if key in self.setters or key in self._readonly:
            raise RuntimeError(f'form {self.path}: duplicate field key {key!r}')
        field.setdefault('enabled', apply is not None)
        if apply is not None:
            self.setters[key] = Setter(field['kind'], param, apply, parse, ctx)
        else:
            self._readonly.add(key)

    def add(self, fields, field, apply=None, param=None, parse=None, ctx=None):
        """Append a field; apply(value) commits it (None: read only)."""
        self._register(field, apply, param, parse, ctx)
        fields.append(field)
        return field

    def readonly(self, fields, key, label, text, tip='', **extra):
        return self.add(fields, {'key': key, 'label': label, 'kind': 'readonly', 'value': text, 'text': text,
                                 'tip': tip, **extra})

    def note(self, fields, key, text, level='hint', **extra):
        """A text block across the row (hint / info / warning / error level)."""
        return self.add(fields, {'key': key, 'label': '', 'kind': 'note', 'text': text, 'level': level, **extra})

    def button(self, fields, key, text, apply, tip='', reason='', **extra):
        """A push button; reason: why it is disabled ('' = enabled)."""
        return self.add(fields, {'key': key, 'label': '', 'kind': 'button', 'text': text, 'tip': tip,
                                 'reason': reason, 'value': extra.pop('value', True), **extra},
                        apply if not reason else None)

    def disable(self, field, reason=''):
        """Grey out a field already added (its setter is dropped: an edit of it is refused)."""
        field['enabled'] = False
        if reason:
            field['reason'] = reason
        if self.setters.pop(field['key'], None) is not None:
            self._readonly.add(field['key'])

    def finish(self):
        """After the builder: the fields of a disabled section (grid cells included, not its header check) are
        disabled with the section's reason."""
        for section in self.sections:
            if not section['disabled']:
                continue
            for field in section['fields']:
                self.disable(field, section['disabled'])
                for row in field.get('rows') or ():
                    for cell in row['cells']:
                        self.disable(cell, section['disabled'])

    def mutate(self, section, fn, label):
        return self.document.mutate(section, fn, label=label)

    def committer(self, section, apply_of, label_of):
        """apply(value) committing apply_of(value) to `section` with label_of(value) as the Undo text."""
        return lambda value: self.mutate(section, apply_of(value), label_of(value) if callable(label_of)
                                         else label_of)

    def set_key(self, key):
        """apply(value) of a dotted spec key of this node (model_view.set_value)."""
        return lambda value: set_value(self.document, self.path, key, value)

    def name_field(self, fields):
        self.add(fields, {'key': 'name', 'label': 'Name', 'kind': 'text', 'value': self.path[-1],
                          'text': self.path[-1], 'tip': NAME_PARAM.tip},
                 lambda value: self.document.rename_node(self.path, str(value).strip()) or True, NAME_PARAM)

    def param(self, fields, param, raw, key, apply, ctx=None, disabled=None, **extra):
        """One Param field over its raw value."""
        ctx = ctx or self.ctx
        field = param_field(param, raw, ctx, key, disabled)
        field.update(extra)
        return self.add(fields, field, apply, param, ctx=ctx)

    def param_fields(self, fields, params, values, ctx, key_prefix, apply_of, disabled_choices=None,
                     unknown_remover=None, declared=None):
        """One field per visible Param over the raw values dict (defaults filled); apply_of(name) -> apply;
        stored keys no Param declares (declared: the names the type declares, default those of params, e.g. a 2D
        object's unset z that is not shown) are listed read only (unknown_remover(key) -> apply: with a Remove
        button)."""
        ctx = ctx or self.ctx
        values = values if isinstance(values, dict) else {}
        filled = fill_defaults(params, values)
        for param in params:
            if not param_visible(param, filled):
                continue
            self.add(fields, param_field(param, filled.get(param.name), ctx, key_prefix + param.name,
                                         (disabled_choices or {}).get(param.name)),
                     apply_of(param.name), param, ctx=ctx)
        known = {param.name for param in params} if declared is None else set(declared)
        for key in [key for key in values if key not in known]:
            self.readonly(fields, key_prefix + key, str(key), value_text(values[key]),
                          issue='not a setting of this type: remove it (the validation names it)')
            if unknown_remover is not None:
                self.button(fields, f'{key_prefix}{key}.remove', f'Remove {key}', unknown_remover(key),
                            tip='Remove this stored key from the model')

    def summary_of(self, type_info):
        self.summary = type_info.summary or type_info.description or ''
        self.details = type_info.description if type_info.summary else ''


def param_field(param, raw, ctx, key, disabled=None) -> dict:
    """Field description of one Param over its raw stored value (default filled in)."""
    field = {'key': key, 'label': param.label or param.name, 'unit': shown_unit(param.unit), 'tip': param_tooltip(param),
             'help': param.help or None, 'value': raw, 'min': param.min, 'max': param.max, 'issue': None}
    kind = param.kind
    if kind in ('float', 'int', 'expression'):
        field.update(kind='expression' if kind == 'expression' or param.field_dependent or param.state_dependent
                     or param.time_dependent else 'number',
                     text=value_text(raw), readback=ctx.readback(param, raw), integer=kind == 'int')
        if param.optional:
            field['placeholder'] = 'optional' if param.default is None else value_text(param.default)
        field['issue'] = (None if raw is None and param.optional else ctx.problem(param, raw))
    elif kind == 'bool':
        field.update(kind='bool', issue=None if isinstance(raw, bool) else f'expected true or false, got {raw!r}')
    elif kind in ('choice', 'ref'):
        if kind == 'choice':
            texts = dict(param.choice_labels)
            entries = [(choice, texts.get(choice, str(choice))) for choice in param.choices]
            none_text = texts.get(None, '(default)')
        else:
            entries = [(name, name) for name in ctx.reference_names(param.ref_kind)]
            raw = None if raw == '' else raw
            none_text = '(none)'
        if param.optional:
            entries.insert(0, (None, none_text))
        field.update(choice_field(key, '', entries, raw, disabled=disabled))
        field['label'] = param.label or param.name
        field['tip'] = param_tooltip(param)
    elif kind in ('str', 'definitions'):
        field.update(kind='text', text=value_text(raw), issue=ctx.problem(param, raw))
    elif kind in ('float_list', 'points'):
        field.update(kind='list', text=list_text(kind, raw), issue=ctx.problem(param, raw),
                     readback=ctx.readback(param, raw),
                     placeholder='x, y; x, y; ...' if kind == 'points' else 'a, b, c')
    elif kind == 'table':
        field.update(kind='table', text=table_text(raw), issue=ctx.problem(param, raw),
                     columns=[{'name': name, 'unit': shown_unit(unit)} for name, unit in param.columns])
    elif kind == 'names':
        names = (ctx.reference_names(param.ref_kind) if param.ref_kind
                 else [key for key in (raw or []) if isinstance(key, str)])
        checked = [key for key in (raw or []) if isinstance(key, str)] if isinstance(raw, (list, tuple)) else []
        field.update(names_field(key, '', [(name, name, '') for name in names], checked))
        field.update(label=param.label or param.name, tip=param_tooltip(param), issue=ctx.problem(param, raw))
    else:
        raise ValueError(f"Param '{param.name}': no form field for kind {kind!r}")
    return field


def choice_field(key, label, entries, value, tip='', item_tips=None, disabled=None) -> dict:
    """'choice' field of (value, label) entries (gui.forms.ValueComboBox): a value not among them is shown first in red
    ('not available'), entries with a disabled reason are greyed out (the current one keeps its reason as the issue)."""
    item_tips, disabled = item_tips or {}, disabled or {}
    choices = [{'value': entry_value, 'label': entry_label, 'tip': item_tips.get(entry_value),
                'disabled': disabled.get(entry_value)} for entry_value, entry_label in entries]
    issue = None
    if not any(same_value(entry_value, value) for entry_value, _ in entries):
        choices.insert(0, {'value': value, 'label': f"{value_text(value) or '(none)'}  (not available)",
                           'disabled': None, 'missing': True})
        issue = f"{value_text(value) or '(none)'} is not available"
    else:
        issue = next((choice['disabled'] for choice in choices
                      if choice['disabled'] and same_value(choice['value'], value)), None)
    return {'key': key, 'label': label, 'kind': 'choice', 'value': value, 'choices': choices, 'tip': tip,
            'issue': issue}


def names_field(key, label, entries, checked, tip='', single=False, kind='names') -> dict:
    """Check list of (value, label, tip) entries (gui.forms.CheckList); checked names not among them in red."""
    checked = [name for name in (checked or []) if isinstance(name, str)]
    listed = {entry[0] for entry in entries}
    missing = [name for name in checked if name not in listed]
    choices = [{'value': value, 'label': text, 'tip': entry_tip or None} for value, text, entry_tip in entries]
    choices += [{'value': name, 'label': f'{name}  (not available here)', 'missing': True} for name in missing]
    return {'key': key, 'label': label, 'kind': kind, 'value': checked, 'choices': choices, 'single': single,
            'tip': tip, 'issue': f"not available here: {', '.join(missing)}" if missing else None}


def selection_field(spec, key, label, kind, selected, single=False, tip='', **entry_options) -> dict:
    """'selection' check list of form_text.selection_entries (gui.forms.SelectionPicker); hovering an entry
    highlights it in the model view (OS.highlight), domains filled (hover_fill); empty_text: shown without entries."""
    entries = selection_entries(spec, kind, **entry_options)
    return {**names_field(key, label, entries, selected, tip=tip, single=single, kind='selection'),
            'hover_fill': kind == 'domain', 'empty_text': EMPTY_SELECTION_HINTS[kind]}


# ---- endpoints' work (forms_schema registers the routes) ----
def check_text(form, key, text) -> dict:
    """{issue, readback} of uncommitted editor text of a text-like field (the parse problem, else the Param check)."""
    setter = form.setters.get(key)
    if setter is None or setter.kind not in TEXT_KINDS:
        raise KeyError(f'form of {list(form.path)} has no text field {key!r}')
    try:
        value = setter.parse(text) if setter.parse is not None else parse_text(setter.param, setter.kind, text)
    except (ValueError, ExpressionError) as exc:
        return {'issue': error_message(exc), 'readback': ''}
    param, ctx = setter.param, setter.ctx
    if param is None or ctx is None or (value is None and param.optional):
        return {'issue': None, 'readback': ''}
    return {'issue': ctx.problem(param, value), 'readback': ctx.readback(param, value) or ''}


def edit_value(form, setter, key, args):
    """The value an edit commits: parsed text of a text-like field, else the JSON value."""
    if 'text' in args:
        if setter.kind not in TEXT_KINDS:
            raise ValueError(f'field {key!r} takes a value, not text')
        text = str(args['text'])
        return setter.parse(text) if setter.parse is not None else parse_text(setter.param, setter.kind, text)
    if 'value' in args:
        return args['value']
    raise ValueError("args need 'value' or 'text'")


def reply_of(changed) -> dict:
    note = None
    if isinstance(changed, tuple):   # (changed, note) of an edit with a side-effect note
        changed, note = changed
    reply = {'ok': True, 'changed': bool(changed) if changed is not None else True}
    if note:
        reply['note'] = note
    return reply
