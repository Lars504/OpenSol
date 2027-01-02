"""Text and parse rules of the settings-form editors (web.forms_schema describes its fields with them): editor texts of
values, lists and tables and their parsing, number and quantity texts, Param labels / tooltips, FormContext (evaluated
parameters, a value's problem and readback) and the entries a selection may hold."""
import math
import numbers
from dataclasses import replace

from ..core.constants import FACE_LABELS, FACE_LABELS_3D, FACES, FACES_3D
from ..core.model_check import ERROR as MODEL_CHECK_ERROR, refusal_text
from ..model.analytic import split_curve_input
from ..model.braced_text import text_names
from ..model.expressions import ExpressionError, evaluate_scalar, is_identifier, referenced_names
from ..model.geometry import (GEOMETRY_KINDS, VARIED_KIND, boundary_entities, domain_entities, interface_entities,
                              line_entities, object_parts, point_entities, selected_parts, surface_entities,
                              value_parameters)
from ..model.schema import check_value, model_check_level, reference_names, soft_range_problem
from ..model.switches import with_switches

NO_VALUE = '–'                   # text of a missing / non-finite number
SELECTION_KIND_LABELS = (('domain', 'Domain'), ('boundary', 'Boundary'), ('point', 'Point'), ('line', 'Line'),
                         ('interface', 'Interface'))   # selection kind -> GUI text (settings Kind, model tree)
SI_PREFIXES = ((1e12, 'T'), (1e9, 'G'), (1e6, 'M'), (1e3, 'k'), (1.0, ''), (1e-3, 'm'), (1e-6, 'µ'), (1e-9, 'n'),
               (1e-12, 'p'), (1e-15, 'f'), (1e-18, 'a'))
PREFIXED_UNITS = frozenset({'m', 's', 'Hz', 'W', 'V', 'A'})   # editor readback with an SI prefix (K: no 'kK')
EMPTY_SELECTION_HINTS = {   # selection picker without entries (forms_core.selection_field)
    'domain': 'No objects to select yet: draw one on the canvas, or right-click Geometry in the model tree.',
    'boundary': 'No edges to select yet: add a geometry object first.',
    'point': 'No point objects: add one with the canvas Point tool or the model tree.',
    'line': 'No line objects: add a line segment with the canvas Line tool or the model tree.',
    'interface': 'No objects whose outline could be read yet: draw one on the canvas first.',
}
ENTITY_LISTERS = {'domain': domain_entities, 'boundary': boundary_entities, 'point': point_entities,
                  'line': line_entities, 'interface': interface_entities}
ALL_ENTRY_TIP = ('The whole simulated region.\n\n'
                 'A material on it is the background: it fills only the cells no other material covers.')


# ---- numbers ----
def format_number(value):
    """Shortest round-trip editing text of a number ('2e-06' -> '2e-6', '300.0' -> '300')."""
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return str(int(value))
    mantissa, _, exponent = repr(float(value)).partition('e')
    if mantissa.endswith('.0'):
        mantissa = mantissa[:-2]
    if not exponent:
        return mantissa
    sign = '-' if exponent.startswith('-') else ''
    return f"{mantissa}e{sign}{exponent.lstrip('+-').lstrip('0') or '0'}"


def display_label(text):
    """GUI text of a snapshot / field label: the ASCII 'lambda = <nm> nm' of core.wavelengths as 'λ = <nm> nm' (the
    results combos' wording); None / '' unchanged. Labels stay ASCII in the model (snapshot matching, files)."""
    return text.replace('lambda = ', 'λ = ') if text else text


def display_number(value):
    """Compact (6 significant digits) text of an evaluated number."""
    return f'{value:.6g}'


def format_quantity(value, unit, digits=4):
    """'12.5 ns'-style text: SI prefix (T to a, the smallest below that) and `digits` significant digits (editor
    readback: 6); NO_VALUE for None, bools and non-finite values."""
    if not isinstance(value, numbers.Real) or isinstance(value, bool) or not math.isfinite(value):
        return NO_VALUE
    if value == 0:
        return f'0 {unit}'
    magnitude = abs(value) * (1.0 + 1e-12)   # a value one rounding below a prefix step (10*100*nm) is '1 µm', not '1000 nm'
    scale, prefix = next(((scale, prefix) for scale, prefix in SI_PREFIXES if magnitude >= scale), SI_PREFIXES[-1])
    return f'{value / scale:.{digits}g} {prefix}{unit}'


def face_cell_counts_text(cells_per_face):
    """'left 15, right 15, bottom 15, top 15' of a {face: cell count} dict (absorbing layer wording); a dict with
    z faces (3D) gives 'lower x 15, upper x 15, ..., upper z 15'."""
    three_d = any(face in cells_per_face for face in FACES_3D[len(FACES):])
    labels = FACE_LABELS_3D if three_d else FACE_LABELS
    return ', '.join(f"{labels[face].lower().removesuffix(' edge').removesuffix(' face')} "
                     f"{cells_per_face.get(face, 0)}" for face in (FACES_3D if three_d else FACES))


# ---- editor texts and parsing ----
def value_text(value):
    """Editor text of a raw spec value: numbers formatted, expressions as written, None empty."""
    if value is None:
        return ''
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, numbers.Real):
        return format_number(value)
    return str(value)


def parse_number_or_text(text, integer=False):
    """Finite numeric literal -> float (int when `integer` and integral); anything else -> the stripped text."""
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


def same_value(first, second):
    """Equality of JSON scalars that keeps True distinct from 1."""
    if isinstance(first, bool) or isinstance(second, bool):
        return first is second
    try:
        return bool(first == second)
    except (TypeError, ValueError):
        return False


def split_top_level(text, separator):
    """Split on `separator` outside parentheses (so 'min(a, b), 2' keeps the call); parts stripped."""
    parts, current, depth = [], [], 0
    for char in text:
        if char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
        if char == separator and depth == 0:
            parts.append(''.join(current).strip())
            current = []
        else:
            current.append(char)
    parts.append(''.join(current).strip())
    return parts


def list_text(kind, value):
    """Editor text of a float_list ('a, b, c') or points ('x, y; x, y') value."""
    if value is None:
        return ''
    if not isinstance(value, (list, tuple)):
        return value_text(value)
    if kind == 'points':
        return '; '.join(', '.join(value_text(coordinate) for coordinate in point)
                         if isinstance(point, (list, tuple)) else value_text(point) for point in value)
    return ', '.join(value_text(item) for item in value)


def table_text(value):
    """Editor text of a 'table' value: one row per line, entries separated by ', '."""
    if not isinstance(value, (list, tuple)):
        return value_text(value)
    return '\n'.join(', '.join(value_text(item) for item in row) if isinstance(row, (list, tuple))
                     else value_text(row) for row in value)


def parse_table(text):
    """Rows of table text: one per non-empty line, entries split at top-level commas or tabs (a line with neither at
    whitespace, for pasted number columns); entries are numbers or expression text."""
    rows = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if ',' in stripped or '\t' in stripped:
            parts = split_top_level(stripped.replace('\t', ','), ',')
        else:
            parts = stripped.split()
        rows.append([parse_number_or_text(part) for part in parts])
    return rows


def parse_list(kind, text):
    """(list value, problem) of float_list / points text; items are numbers or expression text."""
    stripped = text.strip()
    if not stripped:
        return [], None
    if kind == 'float_list':
        return [parse_number_or_text(item) for item in split_top_level(stripped, ',') if item], None
    points = []
    for index, pair_text in enumerate(part for part in split_top_level(stripped, ';') if part):
        coordinates = split_top_level(pair_text, ',')
        if len(coordinates) != 2 or not all(coordinates):
            return None, f'point {index + 1}: expected "x, y" (points separated by ";")'
        points.append([parse_number_or_text(coordinates[0]), parse_number_or_text(coordinates[1])])
    return points, None


# ---- Param texts ----
# (2D face label, 3D face label) pairs, capitalised and lower case, that face_labels_3d swaps
_FACE_WORDS_3D = tuple(pair for face in FACES for pair in ((FACE_LABELS[face], FACE_LABELS_3D[face]),
                                                           (FACE_LABELS[face].lower(), FACE_LABELS_3D[face].lower())))


def face_labels_3d(param):
    """param with the 2D face names in its label and tip ('Left edge', 'right edge', ...) replaced by the 3D ones
    ('Lower x face', 'upper x face', ...): settings shared by 2D and 3D models, shown in a 3D model."""
    label, tip = param.label, param.tip
    for old, new in _FACE_WORDS_3D:
        label, tip = label.replace(old, new), tip.replace(old, new)
    return param if (label, tip) == (param.label, param.tip) else replace(param, label=label, tip=tip)


def shown_unit(unit):
    """Unit text shown next to a value: '' for the dimensionless unit '1'."""
    return '' if unit == '1' else unit


def param_label(param):
    """Form label: label (or name) plus [unit], without a unit when dimensionless ('' or '1')."""
    text = param.label or param.name
    unit = shown_unit(param.unit)
    return f'{text} [{unit}]' if unit else text


def param_tooltip(param):
    """Tooltip text of a Param (tip, else help) plus a paragraph on what a float value may reference."""
    paragraphs = [param.tip or param.help]
    if param.kind == 'float' and param.state_dependent:
        paragraphs.append("Can be an expression of position x, y, of other physics' fields, such as the "
                          'temperature, and of time t.')
    elif param.kind == 'float' and param.field_dependent and param.time_dependent:
        paragraphs.append('Can be an expression of position x and y, or of time t (not both).')
    elif param.kind == 'float' and param.field_dependent:
        paragraphs.append('Can be an expression of position x and y.')
    elif param.kind == 'float' and param.time_dependent:
        paragraphs.append('Can be an expression of time t, for example a value that switches on or oscillates, and '
                          'name a threshold switch.')
    if param.has_soft_range:
        bounds = [f'{sign} {display_number(bound)}' for sign, bound in (('at least', param.soft_min),
                                                                        ('at most', param.soft_max))
                  if bound is not None]
        paragraphs.append(f"Should be {' and '.join(bounds)}; a value beyond that runs only with 'Override model "
                          "checks' (Solvers).")
    return '\n\n'.join(paragraph for paragraph in paragraphs if paragraph)


def readback_text(param, value, parameters):
    """'= 220 nm' (SI prefix in a PREFIXED_UNITS unit) or '= value unit' of a number or parameter expression, 6
    significant digits; 'depends on ...' for a field expression (its names beyond `parameters`); '' otherwise."""
    unit = param.unit
    if isinstance(value, str):
        try:
            depends_on = sorted(referenced_names(value).difference(parameters))
            if depends_on:
                return 'depends on ' + ', '.join(depends_on)
            number = evaluate_scalar(value, parameters)
        except ExpressionError:
            return ''
    elif isinstance(value, numbers.Real) and not isinstance(value, bool):
        number = value
    else:
        return ''
    if unit in PREFIXED_UNITS:
        return f'= {format_quantity(number, unit, digits=6)}'
    return f'= {display_number(number)} {shown_unit(unit)}'.rstrip()


# ---- context ----
class FormContext:
    """Editor environment: document, evaluated parameters (+ errors of failed ones), state field names, names allowed
    in kind-'expression' params (None = the state names), their extra call names (functions: {name: (min, max)
    args}), node names hidden from ref / names choices and geometry_object: the object whose settings are edited (one
    under an array of varying copies may use the copy indices)."""

    def __init__(self, document, expression_names=None, exclude_names=(), functions=None, geometry_object=None):
        self.document = document
        self.geometry_object = geometry_object
        self.expression_names = None if expression_names is None else frozenset(expression_names)
        self.exclude_names = frozenset(exclude_names)
        self.functions = dict(functions) if functions else None
        self.parameters, self.parameter_errors, self.state_names = {}, {}, frozenset()
        self.update_from_document()

    def update_from_document(self):
        """Re-read the evaluated parameters, their errors and the state names after the spec changed."""
        self.parameters = with_switches(self.document.spec, self.document.parameters())
        self.parameter_errors = self.document.evaluation_errors()
        self.state_names = frozenset(self.document.state_names())

    def failed_parameter_problem(self, raw, param=None):
        """Message naming a failed parameter that raw (text or nested lists of texts; a text with parameters inside by
        its param) references, else None."""
        form = '' if param is None else param.parameter_text
        failed, pending = set(text_names(raw, form).intersection(self.parameter_errors)), [] if form else [raw]
        while pending:
            item = pending.pop()
            if isinstance(item, str):
                try:
                    failed.update(referenced_names(item).intersection(self.parameter_errors))
                except ExpressionError:
                    pass
            elif isinstance(item, (list, tuple)):
                pending.extend(item)
        return f"depends on parameter '{min(failed)}', which has an error" if failed else None

    def problem(self, param, raw, allowed_names=None):
        """check_value's problem of raw (a failed referenced parameter named instead), else the refusal of a value
        outside param's soft range unless the model overrides it (then readback marks it), else None; allowed_names
        None = allowed_names(param)."""
        parameters = self.parameters
        if self.geometry_object is not None:
            parameters = value_parameters(self.document.spec, self.geometry_object, parameters)
        problem = check_value(param, raw, parameters,
                              self.allowed_names(param) if allowed_names is None else allowed_names,
                              functions=self.functions if param.kind == 'expression' else None)
        if problem is None:
            soft = soft_range_problem(param, raw, self.parameters)
            if soft is None or model_check_level(self.document.spec) != MODEL_CHECK_ERROR:
                return None
            return refusal_text(MODEL_CHECK_ERROR, soft, param.soft_consequence)
        return self.failed_parameter_problem(raw, param) or problem

    def readback(self, param, raw):
        """readback_text of raw over the evaluated parameters, with the soft bound it leaves (soft_mark)."""
        return f'{readback_text(param, raw, self.parameters)} {self.soft_mark(param, raw)}'.strip()

    def soft_mark(self, param, raw):
        """'(should be >= 0)' of a value (or an item of a list / table) outside param's soft range, else ''."""
        soft = soft_range_problem(param, raw, self.parameters)
        return '' if soft is None else f"({soft.partition(',')[0]})"

    def allowed_names(self, param):
        """Names beyond parameters (and x, y) that check_value accepts for `param`."""
        if param.variables:
            return frozenset(param.variables)
        if param.kind == 'expression':
            return self.state_names if self.expression_names is None else self.expression_names
        return self.state_names if param.state_dependent else frozenset()

    def reference_names(self, ref_kind):
        """Node names a 'ref' / 'names' param of `ref_kind` may point to (spec order, exclusions removed)."""
        return [name for name in reference_names(self.document.spec, ref_kind) if name not in self.exclude_names]


# ---- selections ----
LISTED_PARTS = 200   # parts of composites offered at most (an imported layout has thousands); selected ones always are


def _part_entries(spec, kind) -> list:
    """[(entity, label, tooltip)] of the parts of composites (geometry.object_parts) a selection of `kind` may hold."""
    parts, selected = object_parts(spec), selected_parts(spec)
    kinds = {obj.name: GEOMETRY_KINDS[obj.kind] for obj in spec.geometry if obj.kind in GEOMETRY_KINDS}
    where = {'boundary': 'perimeter of ', 'interface': 'outline of '}.get(kind, '')
    entries = []
    for name, chain in parts.items() if len(parts) <= LISTED_PARTS else selected.items():
        if chain[-1] not in kinds or kinds[chain[-1]].entity_kind != 'domain':   # reported at the composite
            continue
        copies = any(kinds[item].name in ('array', VARIED_KIND) for item in chain[:-1])
        entries.append((name, f"{chain[-1]}  (part of {chain[0]}, {where}{kinds[chain[-1]].label.lower()})",
                        f'The whole shape as drawn, also where {chain[0]} cuts it away.'
                        + (' In every copy of the array.' if copies else '')))
    return entries


def selection_entries(spec, kind, allow_outer_faces=True, allow_interior=True, object_kinds=(), surface_kinds=(),
                      exclude=()):
    """[(entity, label, tooltip)] a selection of `kind` may hold: eligible outer faces / 'all' / unconsumed
    objects (filtered by object_kinds and the boundary flags) and their parts, the lines / sheets of surface_kinds,
    then named selections of the same kind."""
    if kind not in ENTITY_LISTERS:
        raise ValueError(f"unknown selection kind {kind!r}; valid: {', '.join(ENTITY_LISTERS)}")
    geometry_kind_of = {obj.name: obj.kind for obj in spec.geometry}
    entries = []
    for name in ENTITY_LISTERS[kind](spec):
        if name == 'all':
            if not object_kinds:
                entries.append((name, 'all  (entire domain)', ALL_ENTRY_TIP))
        elif name in FACES_3D:   # z_lo / z_hi are listed only for 3D models
            if allow_outer_faces:
                entries.append((name, FACE_LABELS_3D[name], 'Outer face of the simulated region.') if spec.is_3d
                               else (name, FACE_LABELS[name], 'Outer edge of the simulated region.'))
        else:
            geometry_kind = geometry_kind_of.get(name)
            if (kind == 'boundary' and not allow_interior) or (object_kinds and geometry_kind not in object_kinds):
                continue
            kind_label = (GEOMETRY_KINDS[geometry_kind].label.lower() if geometry_kind in GEOMETRY_KINDS
                          else str(geometry_kind))
            label = (f'{name}  (perimeter of {kind_label})' if kind == 'boundary' else
                     f'{name}  (outline of {kind_label})' if kind == 'interface' else f'{name}  ({kind_label})')
            entries.append((name, label, ''))
    if kind in ('domain', 'boundary', 'interface') and not object_kinds and (kind != 'boundary' or allow_interior):
        entries += _part_entries(spec, kind)
    if kind == 'boundary':
        entries += [(name, f'{name}  ({GEOMETRY_KINDS[geometry_kind_of[name]].label.lower()})',
                     'Part of an outer face, or a thin film inside the region.')
                    for name in surface_entities(spec, surface_kinds)]
    excluded = set(exclude)
    for selection in spec.selections:
        if selection.kind == kind and selection.name not in excluded:
            entries.append((selection.name, f'{selection.name}  (named selection)',
                            ', '.join(map(str, selection.entities))))
    return entries


# ---- stored cut planes and derived-curve inputs ----
def stored_cuts_text(value):
    """Editor text 'axis, position; ...' of a StudySpec.stored_cuts value."""
    if not isinstance(value, (list, tuple)):
        return value_text(value)
    return '; '.join(', '.join(value_text(item) for item in cut) if isinstance(cut, (list, tuple))
                     else value_text(cut) for cut in value)


def parse_stored_cuts(text):
    """([[axis, position], ...], None) of 'axis, position; ...' text, or (None, problem)."""
    cuts = []
    for index, cut_text in enumerate(part for part in split_top_level(text.strip(), ';') if part):
        parts = split_top_level(cut_text, ',')
        if len(parts) != 2 or parts[0].lower() not in ('x', 'y', 'z') or not parts[1]:
            return None, f'cut {index + 1}: expected "axis, position" with axis x, y or z (cuts separated by ";")'
        cuts.append([parts[0].lower(), parse_number_or_text(parts[1])])
    return cuts, None


def stored_cuts_check(param, text, ctx):
    """(problem, info) of stored-cuts text: the parse problem, else the first position check_value refuses (a failed
    referenced parameter named first), else (None, 'N cut planes')."""
    cuts, problem = parse_stored_cuts(text)
    for axis, position in cuts or ():
        if problem is None:
            problem = check_value(param, position, ctx.parameters, frozenset())
            if problem is not None:
                problem = f'cut {axis}: ' + (ctx.failed_parameter_problem(position) or problem)
    if problem is not None:
        return problem, ''
    return None, f"{len(cuts)} cut plane{'' if len(cuts) == 1 else 's'}"


def curve_inputs_text(inputs):
    """Editor text of a derived curve's inputs dict: one 'alias = reference' line each."""
    if not isinstance(inputs, dict):
        return value_text(inputs)
    return '\n'.join(f'{alias} = {value_text(reference)}' for alias, reference in inputs.items())


def parse_curve_inputs(text):
    """({alias: 'physics.feature:sample'}, None) of one 'alias = reference' line each, or (None, problem)."""
    inputs = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        alias, separator, reference = (part.strip() for part in line.partition('='))
        if not separator or not is_identifier(alias):
            return None, f"line {number}: expected 'alias = physics.feature:sample'"
        if alias in inputs:
            return None, f'line {number}: alias {alias!r} is used twice'
        try:
            split_curve_input(reference)
        except ValueError as exc:
            return None, f'line {number}: {exc}'
        inputs[alias] = reference
    return inputs, None
