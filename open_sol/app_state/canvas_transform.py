"""Canvas edits of existing geometry both GUIs share: move / nudge, rotate, scale, mirror, duplicate, copy / cut / paste,
linear and polar arrays, booleans, align / distribute, convert to polygon and the selection's properties readout (web:
web.scene_transform with static/edit_tools.js; Qt: none yet). Each operation is one undoable document edit.

Edits act in the drawing (x-y) plane of the top view; heights (z0 / z1 / z) never change. What the user wrote stays
where the edit allows: an offset folds into an expression ('w/2' moved by 1 µm -> 'w/2 + 1e-06'), so does a factor
or a sign (scale, mirror, quarter turns); an edit that would need more (an expression corner turned by 30°) or a shape
the model cannot hold afterwards (a rectangle turned by 30°: convert it to a polygon first) is refused with the
reason. Copies made by an edit keep the original's materials; a boolean or array takes over every entity list entry of
its inputs (a consumed object's bare name cannot be selected)."""
import ast
import copy
import math
import re
from dataclasses import dataclass

from ..model.expressions import error_message, evaluate_scalar
from ..model.geometry import (CAD_KIND, GEOMETRY_KINDS, POLAR_CURVE_KIND, POLYGON_KINDS, PRINTED_KIND, PRISM_KINDS,
                              SHEET_KIND, VARIED_KIND, Z_PARAM_NAMES, bounding_box, composite_inputs, consumed_objects,
                              domain_extent, plane_axes, polygon_corners, resolve_geometry, value_parameters,
                              z_param_set)
from ..model.schema import fill_defaults, resolve_values
from ..model.spec import PART_SEPARATOR, GeometrySpec
from .canvas_edit import delete_target, to_si
from .canvas_texts import SIDE_VIEW_EDIT_HINT

NUDGE_PX = 1               # an arrow key moves by the 1-2-5 step of at least this many screen pixels (Shift: 10 steps)
DUPLICATE_OFFSET_PX = 12   # Duplicate / Paste offset: the 1-2-5 step of at least this many pixels, right and down
MAX_COPIES = 1000          # objects one edit may add (explicit copies of polar arrays, arrays of points / lines)
DRAG_FACTOR_DIGITS = 4     # significant digits of a dragged scale factor
DRAG_ANGLE_DECIMALS = 1    # decimals [deg] of a dragged rotation
EDIT_ERRORS = (ValueError, KeyError, TypeError, ArithmeticError)
_GRAIN = 1e-12             # cleaned coordinates are multiples of this times the domain size
_COMBINE_KINDS = ('union', 'difference', 'intersection', PRINTED_KIND)
_CORNER_KINDS = ('rectangle', 'rounded_rectangle', 'box')
_ROUND_KINDS = ('circle', 'cylinder_z', 'sphere')
_ADD_SAFE = (ast.BinOp, ast.UnaryOp, ast.Name, ast.Constant, ast.Call, ast.Attribute, ast.Subscript)
_ATOMS = (ast.Name, ast.Constant, ast.Call, ast.Attribute, ast.Subscript)


class TransformRefused(ValueError):
    """An edit the model cannot express; the message is the canvas hint."""


# ---- affine maps of the drawing plane ----
@dataclass(frozen=True)
class Affine:
    """x' = a x + b y + tx, y' = c x + d y + ty [m]."""
    a: float = 1.0
    b: float = 0.0
    c: float = 0.0
    d: float = 1.0
    tx: float = 0.0
    ty: float = 0.0

    def apply(self, x, y) -> tuple:
        return self.a * x + self.b * y + self.tx, self.c * x + self.d * y + self.ty

    @property
    def is_translation(self) -> bool:
        return self.a == 1.0 and self.b == 0.0 and self.c == 0.0 and self.d == 1.0

    @property
    def axis_aligned(self) -> bool:
        """Axis directions map onto axis directions (scales, mirrors in x / y, quarter turns)."""
        return (self.b == 0.0 and self.c == 0.0) or (self.a == 0.0 and self.d == 0.0)

    @property
    def determinant(self) -> float:
        return self.a * self.d - self.b * self.c

    def similarity(self):
        """Uniform factor s > 0 of a rotation or reflection times s, else None."""
        determinant = self.determinant
        factor = math.sqrt(abs(determinant))
        if not factor > 0.0:
            return None
        tolerance = 1e-9 * factor
        if determinant > 0.0:
            uniform = abs(self.a - self.d) <= tolerance and abs(self.b + self.c) <= tolerance
        else:
            uniform = abs(self.a + self.d) <= tolerance and abs(self.b - self.c) <= tolerance
        return factor if uniform else None

    def followed_by(self, other) -> 'Affine':
        """other ∘ self."""
        return Affine(other.a * self.a + other.b * self.c, other.a * self.b + other.b * self.d,
                      other.c * self.a + other.d * self.c, other.c * self.b + other.d * self.d,
                      other.a * self.tx + other.b * self.ty + other.tx, other.c * self.tx + other.d * self.ty + other.ty)


def translation(dx, dy) -> Affine:
    return Affine(tx=dx, ty=dy)


def _cos_sin(angle_deg) -> tuple:
    """(cos, sin) of an angle, exact for multiples of 90°."""
    quarters = angle_deg / 90.0
    if quarters == round(quarters):
        return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[int(round(quarters)) % 4]
    radians = math.radians(angle_deg)
    return math.cos(radians), math.sin(radians)


def rotation(angle_deg, cx, cy) -> Affine:
    """Counter-clockwise turn by angle_deg about (cx, cy)."""
    cos, sin = _cos_sin(angle_deg)
    return Affine(cos, -sin, sin, cos, cx - cos * cx + sin * cy, cy - sin * cx - cos * cy)


def scaling(sx, sy, cx, cy) -> Affine:
    """Scale by (sx, sy) about (cx, cy); a negative factor also mirrors."""
    for factor in (sx, sy):
        if not (math.isfinite(factor) and factor != 0.0):
            raise TransformRefused(f'scale factors must be finite and non-zero, got {factor:g}')
    return Affine(sx, 0.0, 0.0, sy, cx - sx * cx, cy - sy * cy)


def mirror(cx, cy, angle_deg) -> Affine:
    """Reflection about the line through (cx, cy) at angle_deg from +x."""
    cos2, sin2 = _cos_sin(2.0 * angle_deg)
    return Affine(cos2, sin2, sin2, -cos2, cx - cos2 * cx - sin2 * cy, cy - sin2 * cx + cos2 * cy)


def nice_step(length) -> float:
    """Smallest 1-2-5 x 10^k step of at least `length` [m]."""
    if not (math.isfinite(length) and length > 0.0):
        raise TransformRefused('the view gives no step size: zoom the canvas first')
    base = 10.0 ** math.floor(math.log10(length))
    for multiple in (1.0, 2.0, 5.0, 10.0):
        if multiple * base >= length * (1.0 - 1e-9):
            return float(f'{multiple * base:.3g}')
    return float(f'{10.0 * base:.3g}')


# ---- expression text ----
def _number_text(value) -> str:
    return format(value, '.12g')


def _parse(text):
    try:
        return ast.parse(text, mode='eval').body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _literal(node):
    """Float of a numeric literal node ('2e-6', '-1'), else None."""
    if node is None:
        return None
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError):
        return None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _mul_safe(node) -> bool:
    """`node` binds at least as tightly as a product's operand."""
    if isinstance(node, _ATOMS + (ast.UnaryOp,)):
        return True
    return isinstance(node, ast.BinOp) and not isinstance(node.op, (ast.Add, ast.Sub))


def _segment(text, node) -> str:
    """Source of a sub-node as a product operand (parenthesised when it binds looser)."""
    part = ast.get_source_segment(text, node)
    return part if _mul_safe(node) else f'({part})'


def _clean_number(value) -> float:
    return float(_number_text(value)) + 0.0


def _plus(text, value):
    value = _clean_number(value)
    if value == 0.0:
        return text
    return f'{text} + {_number_text(value)}' if value > 0.0 else f'{text} - {_number_text(-value)}'


def fold_offset(text, delta):
    """Expression `text` plus `delta`, folded into a trailing constant ('x0 + 1e-06' + 1e-06 -> 'x0 + 2e-06')."""
    if not isinstance(text, str):
        return _clean_number(float(text) + delta)
    text = text.strip()
    if _clean_number(delta) == 0.0:
        return text
    tree = _parse(text)
    constant = _literal(tree)
    if constant is not None:
        return _clean_number(constant + delta)
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, (ast.Add, ast.Sub)):
        right = _literal(tree.right)
        if right is not None:
            return _plus(ast.get_source_segment(text, tree.left), (right if isinstance(tree.op, ast.Add) else -right)
                         + delta)
    if tree is None or not isinstance(tree, _ADD_SAFE):
        text = f'({text})'
    return _plus(text, delta)


def _negated(text):
    if not isinstance(text, str):
        return _clean_number(-float(text))
    text = text.strip()
    tree = _parse(text)
    constant = _literal(tree)
    if constant is not None:
        return _clean_number(-constant)
    if isinstance(tree, ast.UnaryOp) and isinstance(tree.op, ast.USub):
        return ast.get_source_segment(text, tree.operand)
    return f'-{text}' if tree is not None and _mul_safe(tree) else f'-({text})'


def fold_factor(text, factor):
    """Expression `text` times `factor`, folded into a constant factor ('2 * w' x 3 -> '6 * w')."""
    factor = _clean_number(factor)
    if not isinstance(text, str):
        return _clean_number(float(text) * factor)
    text = text.strip()
    if factor == 1.0:
        return text
    if factor == -1.0:
        return _negated(text)
    tree = _parse(text)
    constant = _literal(tree)
    if constant is not None:
        return _clean_number(constant * factor)
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Mult):
        for constant_node, other in ((tree.right, tree.left), (tree.left, tree.right)):
            constant = _literal(constant_node)
            if constant is not None:
                total = _clean_number(constant * factor)
                part = _segment(text, other)
                return part if total == 1.0 else f'{_number_text(total)} * {part}'
    return f'{_number_text(factor)} * {text if tree is not None and _mul_safe(tree) else f"({text})"}'


# ---- writing transformed params ----
class _Writer:
    """Transformed raw values: numbers evaluated and cleaned, expressions folded (refused where they cannot be)."""

    def __init__(self, parameters, grain):
        self.parameters = parameters
        self.grain = grain

    def value(self, raw, owner, name) -> float:
        if isinstance(raw, bool) or raw is None:
            raise TransformRefused(f"'{owner}': {name} has no value")
        try:
            return float(evaluate_scalar(raw, self.parameters))
        except EDIT_ERRORS as exc:
            raise TransformRefused(f"'{owner}': {name} = {raw!r} does not evaluate ({error_message(exc)})") from None

    def clean(self, value) -> float:
        if not math.isfinite(value):
            raise TransformRefused(f'the edit gives a non-finite value ({value})')
        if self.grain > 0.0:
            value = round(value / self.grain) * self.grain
        return _clean_number(value)

    def shifted(self, raw, delta, owner, name):
        """raw + delta (None stays None)."""
        if raw is None or delta == 0.0:
            return raw
        if isinstance(raw, str):
            return fold_offset(raw, self.clean(delta))
        return self.clean(self.value(raw, owner, name) + delta)

    def length(self, raw, factor, owner, name):
        """raw x factor (factor > 0)."""
        if factor == 1.0:
            return raw
        if isinstance(raw, str):
            return fold_factor(raw, factor)
        return self.clean(self.value(raw, owner, name) * factor)

    def angle(self, raw, offset, sign, owner, name):
        """sign x raw + offset [deg], numbers normalised to [-180, 180)."""
        if isinstance(raw, str):
            return fold_offset(raw if sign > 0 else _negated(raw), offset)
        value = sign * self.value(raw, owner, name) + offset
        return _clean_number(round((value + 180.0) % 360.0 - 180.0, 9))

    def point(self, raw_x, raw_y, affine, owner, name_x, name_y) -> tuple:
        """Raw (x', y') of the point (raw_x, raw_y) under affine."""
        new_x, new_y = affine.apply(self.value(raw_x, owner, name_x), self.value(raw_y, owner, name_y))
        return (self._row(raw_x, raw_y, affine.a, affine.b, affine.tx, new_x, owner, name_x),
                self._row(raw_x, raw_y, affine.c, affine.d, affine.ty, new_y, owner, name_y))

    def _row(self, raw_x, raw_y, factor_x, factor_y, offset, new_value, owner, name):
        feeding = [(raw, factor) for raw, factor in ((raw_x, factor_x), (raw_y, factor_y)) if factor != 0.0]
        texts = [raw for raw, _ in feeding if isinstance(raw, str)]
        if not texts:
            return self.clean(new_value)
        if len(feeding) != 1:
            raise TransformRefused(f"'{owner}': the expression {texts[0]!r} cannot be turned by this angle (only by "
                                   f"multiples of 90°); write numbers in its settings first")
        raw, factor = feeding[0]
        return fold_offset(fold_factor(raw, factor), self.clean(offset)) if isinstance(raw, str) \
            else self.clean(new_value)


def _values(obj) -> dict:
    return fill_defaults(GEOMETRY_KINDS[obj.kind].params, obj.params if isinstance(obj.params, dict) else {})


def _shifted_params(obj, dx, dy, writer) -> dict:
    """Params of a primitive moved by (dx, dy) in model x / y (prisms along x / y and vertical sheets: their plane's
    coordinates and their position along the axis); expressions fold the offset."""
    values = _values(obj)
    params = dict(obj.params)
    name = obj.name
    model_delta = {'x': dx, 'y': dy, 'z': 0.0}

    def shift(key, delta):
        if delta != 0.0 and values.get(key) is not None:
            params[key] = writer.shifted(values[key], delta, name, key)

    kind = obj.kind
    if kind in (CAD_KIND, 'point'):
        shift('x', dx)
        shift('y', dy)
        return params
    if kind == SHEET_KIND:
        normal = values.get('normal') or 'z'
        shift('position', model_delta[normal])
        plane_u, plane_v = plane_axes(normal)
        shape = 'polygon' if values.get('shape') == 'polygon' else 'rectangle'
    else:
        axis = (values.get('axis') or 'z') if kind in PRISM_KINDS else 'z'
        if axis != 'z':
            shift('z0', model_delta[axis])
            shift('z1', model_delta[axis])
        plane_u, plane_v = plane_axes(axis)
        shape = kind
    du, dv = model_delta[plane_u], model_delta[plane_v]
    if shape == POLAR_CURVE_KIND:
        shift('cx', du)
        shift('cy', dv)
    elif shape in POLYGON_KINDS:   # a spline: its points move, the curve with them
        params['points'] = [[writer.shifted(px, du, name, f'point {index + 1} x'),
                             writer.shifted(py, dv, name, f'point {index + 1} y')]
                            for index, (px, py) in enumerate(values['points'])]
    elif shape in ('rectangle', 'rounded_rectangle', 'box', 'line'):
        for key, delta in (('x0', du), ('x1', du), ('y0', dv), ('y1', dv)):
            shift(key, delta)
    elif shape in ('circle', 'ellipse', 'cylinder_z', 'sphere'):
        shift('cx', du)
        shift('cy', dv)
    else:
        raise TransformRefused(f"'{name}' ({kind}) cannot be moved on the canvas")
    return params


def _mapped_params(obj, affine, writer) -> dict:
    """Params of a primitive under a general affine map of the drawing plane; refused where the kind cannot follow."""
    values = _values(obj)
    params = dict(obj.params)
    name, kind = obj.name, obj.kind
    if kind == CAD_KIND:
        raise TransformRefused(f"'{name}' is an imported CAD solid: on the canvas it only moves (its file holds "
                               f"its shape)")
    if kind in PRISM_KINDS and (values.get('axis') or 'z') != 'z':
        raise TransformRefused(f"'{name}' is extruded along {values['axis']}: on the top view it only moves")
    if kind == SHEET_KIND and (values.get('normal') or 'z') != 'z':
        raise TransformRefused(f"'{name}' is a vertical sheet: on the top view it only moves")
    factor = affine.similarity()
    if kind in PRISM_KINDS and values.get('sidewall_angle') not in (None, 0, 0.0) \
            and (factor is None or abs(factor - 1.0) > 1e-12):
        raise TransformRefused(f"'{name}' has tilted side walls: it moves, turns and mirrors but does not scale")

    def point(key_x, key_y):
        params[key_x], params[key_y] = writer.point(values[key_x], values[key_y], affine, name, key_x, key_y)

    shape = values.get('shape') if kind == SHEET_KIND else kind
    if kind == 'point':
        point('x', 'y')
    elif kind == 'line':
        point('x0', 'y0')
        point('x1', 'y1')
    elif kind == POLAR_CURVE_KIND:
        if factor is None or abs(factor - 1.0) > 1e-12 or affine.determinant < 0.0:
            raise TransformRefused(f"'{name}' has its radius from a formula: on the canvas it moves and turns; to "
                                   f"scale or mirror it, change the formula r(phi)")
        point('cx', 'cy')
        params['angle'] = writer.angle(values['angle'], math.degrees(math.atan2(affine.c, affine.a)), 1, name,
                                       'angle')
    elif shape in POLYGON_KINDS:   # a spline maps its points (centripetal Catmull-Rom: exact for similarities)
        params['points'] = [list(writer.point(px, py, affine, name, f'point {index + 1} x', f'point {index + 1} y'))
                            for index, (px, py) in enumerate(values['points'])]
        if shape == 'polygon' and (values.get('corner_radius') or values.get('corner_radii')):
            if factor is None:
                raise TransformRefused(f"'{name}' has round corners: scale x and y by the same factor (hold Shift "
                                       f"while dragging a corner)")
            if values['corner_radii']:
                params['corner_radii'] = [writer.length(radius, factor, name, f'corner radius {index + 1}')
                                          for index, radius in enumerate(values['corner_radii'])]
            else:
                params['corner_radius'] = writer.length(values['corner_radius'], factor, name, 'corner_radius')
    elif kind in _CORNER_KINDS or shape == 'rectangle':
        if not affine.axis_aligned:
            hint = (' or convert it to a polygon first (right-click > Convert to polygon)'
                    if kind in ('rectangle', 'box') else '')
            raise TransformRefused(f"'{name}' stays aligned with the axes: turn it by a multiple of 90°{hint}")
        point('x0', 'y0')
        point('x1', 'y1')
        if kind == 'rounded_rectangle':
            if factor is None:
                raise TransformRefused(f"'{name}' has round corners: scale x and y by the same factor (hold Shift "
                                       f"while dragging a corner)")
            params['r'] = writer.length(values['r'], factor, name, 'r')
    elif kind in _ROUND_KINDS:
        if factor is None:
            raise TransformRefused(f"'{name}' is a {GEOMETRY_KINDS[kind].label.lower()}: scale x and y by the same "
                                   f"factor (hold Shift while dragging a corner)")
        point('cx', 'cy')
        params['r'] = writer.length(values['r'], factor, name, 'r')
    elif kind == 'ellipse':
        point('cx', 'cy')
        if factor is not None:
            params['a'] = writer.length(values['a'], factor, name, 'a')
            params['b'] = writer.length(values['b'], factor, name, 'b')
            turn = math.degrees(math.atan2(affine.c, affine.a))   # the turn, or twice the mirror line's angle
            params['angle'] = writer.angle(values['angle'], turn, 1 if affine.determinant > 0.0 else -1, name, 'angle')
        elif affine.b == 0.0 and affine.c == 0.0:
            quarters = writer.value(values['angle'], name, 'angle') / 90.0
            if abs(quarters - round(quarters)) > 1e-9:
                raise TransformRefused(f"'{name}' is a turned ellipse: scale x and y by the same factor (hold Shift)")
            along_x, along_y = abs(affine.a), abs(affine.d)
            if round(quarters) % 2:
                along_x, along_y = along_y, along_x
            params['a'] = writer.length(values['a'], along_x, name, 'a')
            params['b'] = writer.length(values['b'], along_y, name, 'b')
        else:
            raise TransformRefused(f"'{name}': an ellipse cannot follow this edit")
    else:
        raise TransformRefused(f"'{name}' ({kind}) cannot be transformed on the canvas")
    return params


def _transform_array(spec, obj, affine, writer, touched, visited):
    """An array under a non-translation: its lattice must stay on x / y (counts and pitches swap on quarter turns); a
    reversed lattice direction moves the base to the other end."""
    values = _values(obj)
    name = obj.name
    raws = {key: values[key] for key in ('nx', 'ny', 'pitch_x', 'pitch_y')}
    count_x, count_y = (int(writer.value(raws[key], name, key)) for key in ('nx', 'ny'))
    pitch_x, pitch_y = (writer.value(raws[key], name, key) for key in ('pitch_x', 'pitch_y'))
    if affine.b == 0.0 and affine.c == 0.0:
        new = {'nx': raws['nx'], 'ny': raws['ny'],
               'pitch_x': writer.length(raws['pitch_x'], abs(affine.a), name, 'pitch_x'),
               'pitch_y': writer.length(raws['pitch_y'], abs(affine.d), name, 'pitch_y')}
        ends = (((count_x - 1) * affine.a * pitch_x, ('nx', 'pitch_x')) if affine.a < 0.0 else (0.0, ()),
                ((count_y - 1) * affine.d * pitch_y, ('ny', 'pitch_y')) if affine.d < 0.0 else (0.0, ()))
    elif affine.a == 0.0 and affine.d == 0.0:   # quarter turn / diagonal mirror: copies along x go along y
        new = {'nx': raws['ny'], 'ny': raws['nx'],
               'pitch_x': writer.length(raws['pitch_y'], abs(affine.b), name, 'pitch_y'),
               'pitch_y': writer.length(raws['pitch_x'], abs(affine.c), name, 'pitch_x')}
        ends = (((count_y - 1) * affine.b * pitch_y, ('ny', 'pitch_y')) if affine.b < 0.0 else (0.0, ()),
                ((count_x - 1) * affine.c * pitch_x, ('nx', 'pitch_x')) if affine.c < 0.0 else (0.0, ()))
    else:
        raise TransformRefused(f"array '{name}' keeps its copies on an x-y grid: turn it by a multiple of 90°")
    for shift, keys in ends:
        if shift != 0.0 and any(isinstance(raws[key], str) for key in keys):
            raise TransformRefused(f"array '{name}': its count / pitch is an expression and the edit would move "
                                   f"its first copy by it; write numbers first")
    inputs = composite_inputs(GEOMETRY_KINDS['array'], obj.params)
    if inputs:
        _transform_object(spec, inputs[0], affine.followed_by(translation(ends[0][0], ends[1][0])), writer, touched,
                          visited)
    obj.params = {**obj.params, **new}
    touched.append(name)


def _transform_object(spec, name, affine, writer, touched, visited):
    """Apply affine to object `name` and, for composites, everything it is built from; touched collects edited names."""
    if name in visited:
        return
    visited.add(name)
    obj = spec.geometry_object(name)
    kind = GEOMETRY_KINDS.get(obj.kind)
    if kind is None:
        raise TransformRefused(f"'{name}' has an unknown kind {obj.kind!r}")
    if kind.composite:
        if kind.name == VARIED_KIND and not affine.is_translation:
            raise TransformRefused(f"'{name}' places its copies by formulas: it can be moved, but not turned, mirrored "
                                   'or scaled here; change its settings')
        if kind.name == 'array' and not affine.is_translation:
            _transform_array(spec, obj, affine, writer, touched, visited)
            return
        for item in composite_inputs(kind, obj.params):
            _transform_object(spec, item, affine, writer, touched, visited)
        return
    obj.params = (_shifted_params(obj, affine.tx, affine.ty, writer) if affine.is_translation
                  else _mapped_params(obj, affine, writer))
    touched.append(name)


def _check_objects(spec, names, parameters):
    """Every edited object must still resolve its params."""
    for name in names:
        obj = spec.geometry_object(name)
        try:
            resolve_values(GEOMETRY_KINDS[obj.kind].params, obj.params, value_parameters(spec, name, parameters))
        except EDIT_ERRORS as exc:
            raise TransformRefused(f"'{name}' would not resolve: {error_message(exc)}") from None


# ---- object trees ----
def subtree(spec, name, out=None, stack=()) -> list:
    """`name` and every object it is built from, inputs first (post-order); appended to `out`."""
    out = [] if out is None else out
    if name in stack:
        raise TransformRefused(f"composite inputs form a cycle at '{name}'")
    obj = spec.geometry_object(name)
    kind = GEOMETRY_KINDS.get(obj.kind)
    if kind is not None and kind.composite:
        for item in composite_inputs(kind, obj.params):
            if item not in out:
                subtree(spec, item, out, stack + (name,))
    if name not in out:
        out.append(name)
    return out


def top_objects(spec, names) -> list:
    """`names` without those inside another named object's tree (a composite moves its inputs itself)."""
    names = list(dict.fromkeys(names))
    inside = set()
    for name in names:
        inside.update(subtree(spec, name)[:-1])
    return [name for name in names if name not in inside]


def _copy_prefix(name) -> str:
    return re.sub(r'\d+$', '', name) or name


def _renamed_params(obj, rename) -> dict:
    """Deep copy of obj's params with composite references renamed."""
    params = copy.deepcopy(obj.params)
    kind = GEOMETRY_KINDS[obj.kind]
    if kind.composite:
        for param in kind.params:
            value = params.get(param.name)
            if param.kind == 'names' and isinstance(value, (list, tuple)):
                params[param.name] = [rename.get(item, item) for item in value]
            elif param.kind == 'ref' and isinstance(value, str):
                params[param.name] = rename.get(value, value)
    return params


def _copy_materials(spec, original, copy_name, rename):
    """The copy joins every material the original is in, and its parts those of the original's parts (a part is
    '<composite>.<part>'; the copied parts have the names `rename` gives them)."""
    for material in spec.materials:
        copies = []
        for entity in material.selection:
            top, separator, part = entity.partition(PART_SEPARATOR)
            if top == original:
                copies.append(copy_name + (separator + rename[part] if part else ''))
        material.selection.extend(copy for copy in copies if copy not in material.selection)


def _hand_over(spec, inputs, result, renames=()):
    """Every entity list naming one of `inputs` names `result` instead (once): the bare name of a consumed input cannot
    be selected; a selected part of an input becomes a part of `result` (a printed shape has none), with that of its copies
    (renames: [{object: copy}] of copies among the inputs)."""
    inputs = set(inputs)
    printed = spec.geometry_object(result).kind == PRINTED_KIND

    def replace(entities):
        out, placed = [], False
        for entity in entities:
            top, separator, part = entity.partition(PART_SEPARATOR)
            if entity in inputs or entity == result or (printed and top in inputs):
                if not placed:
                    out.append(result)
                    placed = True
            elif separator and top in inputs:
                parts = [part] + [rename[part] for rename in renames if part in rename]
                out += [name for name in (result + separator + item for item in parts) if name not in out]
            else:
                out.append(entity)
        return out
    spec._map_entity_lists(replace)


def _stripped(kind, params) -> dict:
    """Params with defaults filled and unset 3D params dropped (as document.add_geometry stores them)."""
    values = fill_defaults(GEOMETRY_KINDS[kind].params, params)
    return {key: value for key, value in values.items() if not (key in Z_PARAM_NAMES and not z_param_set(key, value))}


# ---- one edit ----
@dataclass
class _Edit:
    document: object
    model: object
    values: dict
    pixel: float
    clipboard: object
    shapes: dict
    tops: list
    writer: _Writer
    parameters: dict

    @property
    def spec(self):
        return self.document.spec


def _context(document, model, values, pixel, clipboard) -> _Edit:
    spec = document.spec
    known = {obj.name for obj in spec.geometry}
    names = [name for name in document.selected_geometry() if name in known]
    parameters = document.parameters()
    shapes = model.shapes if model.sweep_value is None else resolve_geometry(spec, parameters, errors={},
                                                                                     masks=True)
    size = max(abs(model.size_x or 0.0), abs(model.size_y or 0.0))
    return _Edit(document, model, dict(values or {}), pixel, clipboard, shapes, top_objects(spec, names),
                 _Writer(parameters, _GRAIN * size), parameters)


def _number(values, key, default=None) -> float:
    value = values.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise TransformRefused(f'{key} must be a finite number, got {value!r}')
    return float(value)


def _count(values, key, low=1) -> int:
    value = _number(values, key)
    if value != math.floor(value) or value < low:
        raise TransformRefused(f'{key} must be a whole number of at least {low}, got {value:g}')
    return int(value)


def _box(edit, names) -> tuple:
    """(x0, y0, x1, y1) [m] around the objects."""
    boxes = []
    for name in names:
        if name not in edit.shapes:
            raise TransformRefused(f"'{name}' does not resolve: fix its settings first")
        boxes.append(bounding_box(name, edit.shapes))
    return (min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes))


def _centre(edit) -> tuple:
    x0, y0, x1, y1 = _box(edit, edit.tops)
    return 0.5 * (x0 + x1), 0.5 * (y0 + y1)


def _pivot(edit) -> tuple:
    """The (cx, cy) the edit gives, else the selection's centre."""
    if 'cx' in edit.values and 'cy' in edit.values:
        return _number(edit.values, 'cx'), _number(edit.values, 'cy')
    return _centre(edit)


def _names_text(names) -> str:
    return ', '.join(names) if len(names) <= 3 else f'{", ".join(names[:3])} and {len(names) - 3} more'


def _length_text(edit, value) -> str:
    return f'{value / edit.model.scale:.6g} {edit.model.unit}'


def _drag_length(edit, value) -> float:
    """A dragged length rounded as the draw tools round (to_si at the screen pixel)."""
    if not edit.pixel:
        return edit.writer.clean(value)
    scale = edit.model.scale
    return to_si(edit.model, value / scale, edit.pixel / scale)


def transform_tops(edit, affines, label):
    """One edit: each top object (and its tree) under its affine (a dict name -> Affine, or one Affine for all)."""
    def apply(spec):
        touched, visited = [], set()
        for name in edit.tops:
            affine = affines[name] if isinstance(affines, dict) else affines
            _transform_object(spec, name, affine, edit.writer, touched, visited)
        _check_objects(spec, touched, edit.parameters)
    return edit.document.mutate('geometry', apply, label=label)


def _select(edit, names):
    if names:
        edit.document.select_geometry(names, names[-1], on_canvas=True)


def _new_names(edit, order, count, taken) -> list:
    """`count` renames {original: copy name} of the objects in `order`, avoiding `taken` (extended)."""
    renames = []
    for _ in range(count):
        rename = {}
        for name in order:
            rename[name] = edit.document.free_name(_copy_prefix(name), also_taken=taken)
            taken.append(rename[name])
        renames.append(rename)
    return renames


def _append_copies(spec, edit, order, rename, affine, touched):
    """Add copies of the objects in `order` (renamed), moved by affine; the copies of the tops join their materials."""
    for name in order:
        obj = spec.geometry_object(name)
        spec.geometry.append(GeometrySpec(rename[name], obj.kind, _renamed_params(obj, rename)))
    visited = set()
    for top in edit.tops:
        _transform_object(spec, rename[top], affine, edit.writer, touched, visited)
        _copy_materials(spec, top, rename[top], rename)


# ---- operations ----
def _move(edit):
    dx, dy = _number(edit.values, 'dx', 0.0), _number(edit.values, 'dy', 0.0)
    if edit.values.get('drag'):
        dx, dy = _drag_length(edit, dx), _drag_length(edit, dy)
    if dx == 0.0 and dy == 0.0:
        return {'note': 'Nothing moved.'}
    transform_tops(edit, translation(dx, dy), f'Move {_names_text(edit.tops)}')
    return {'note': f'Moved by ({_length_text(edit, dx)}, {_length_text(edit, dy)}).'}


_NUDGE_DIRECTIONS = {'left': (-1.0, 0.0), 'right': (1.0, 0.0), 'up': (0.0, 1.0), 'down': (0.0, -1.0)}


def _nudge(edit):
    direction = _NUDGE_DIRECTIONS.get(edit.values.get('direction'))
    if direction is None:
        raise TransformRefused(f"direction must be one of {', '.join(_NUDGE_DIRECTIONS)}")
    step = nice_step(NUDGE_PX * (edit.pixel or 0.0)) * (10.0 if edit.values.get('large') else 1.0)
    steps = _count(edit.values, 'steps') if 'steps' in edit.values else 1   # key repeats the client merged
    dx, dy = direction[0] * step * steps, direction[1] * step * steps
    transform_tops(edit, translation(dx, dy), f'Nudge {_names_text(edit.tops)}')
    return {'note': f'Moved {_length_text(edit, step * steps)} {edit.values["direction"]}.'}


def _rotate_by(edit, angle):
    cx, cy = _pivot(edit)
    transform_tops(edit, rotation(angle, cx, cy), f'Rotate {_names_text(edit.tops)} by {angle:g}°')
    return {'note': f'Rotated by {angle:g}°.'}


def _rotate(edit):
    angle = _number(edit.values, 'angle')
    if edit.values.get('drag'):
        angle = round(angle, DRAG_ANGLE_DECIMALS)
    angle = (angle + 180.0) % 360.0 - 180.0
    if angle == 0.0:
        return {'note': 'Nothing turned.'}
    return _rotate_by(edit, angle)


def _scale(edit):
    sx, sy = _number(edit.values, 'sx', 1.0), _number(edit.values, 'sy', 1.0)
    if edit.values.get('drag'):
        sx, sy = (float(f'{factor:.{DRAG_FACTOR_DIGITS}g}') for factor in (sx, sy))
    if sx == 1.0 and sy == 1.0:
        return {'note': 'Nothing scaled.'}
    cx, cy = _pivot(edit)
    transform_tops(edit, scaling(sx, sy, cx, cy), f'Scale {_names_text(edit.tops)}')
    return {'note': f'Scaled by {sx:g} x {sy:g}.'}


def _mirror_about(edit, angle, label):
    cx, cy = _pivot(edit)
    transform_tops(edit, mirror(cx, cy, angle), f'{label} {_names_text(edit.tops)}')
    return {'note': f'{label}.'}


def _mirror_line(edit):
    point = (_number(edit.values, 'x'), _number(edit.values, 'y'))
    angle = _number(edit.values, 'angle')
    transform_tops(edit, mirror(point[0], point[1], angle), f'Mirror {_names_text(edit.tops)}')
    return {'note': f'Mirrored about the line at {angle:g}°.'}


def _add_copies(edit, affines, label, finish=None, taken=()):
    """One edit adding a copy of the selection per affine; finish(spec, renames) may combine them; taken: names other
    new objects of the edit get. Returns renames."""
    spec = edit.spec
    order = []
    for top in edit.tops:
        subtree(spec, top, order)
    if len(order) * len(affines) > MAX_COPIES:
        raise TransformRefused(f'{len(order) * len(affines)} new objects exceed the limit of {MAX_COPIES}')
    renames = _new_names(edit, order, len(affines), list(taken))

    def apply(spec):
        touched = []
        for affine, rename in zip(affines, renames):
            _append_copies(spec, edit, order, rename, affine, touched)
        if finish is not None:
            finish(spec, renames)
        _check_objects(spec, touched, edit.parameters)
    edit.document.mutate('all', apply, label=label)
    return renames


def _duplicate(edit):
    step = nice_step(DUPLICATE_OFFSET_PX * (edit.pixel or 0.0))
    renames = _add_copies(edit, [translation(step, -step)], f'Duplicate {_names_text(edit.tops)}')
    _select(edit, [renames[0][top] for top in edit.tops])
    return {'note': f'Duplicated {_names_text(edit.tops)}.'}


def _copy(edit):
    spec = edit.spec
    order = []
    for top in edit.tops:
        subtree(spec, top, order)
    objects = [spec.geometry_object(name) for name in order]
    return {'clipboard': {
        'objects': [{'name': obj.name, 'kind': obj.kind, 'params': copy.deepcopy(obj.params)} for obj in objects],
        'top': list(edit.tops), 'box': list(_box(edit, edit.tops)), 'dimensions': spec.dimensions,
        'materials': {entity: [material.name for material in spec.materials if entity in material.selection]
                      for material in spec.materials for entity in material.selection
                      if entity.partition(PART_SEPARATOR)[0] in edit.tops}},
        'note': f'Copied {_names_text(edit.tops)}.'}


def _cut(edit):
    reply = _copy(edit)
    edit.document.delete_geometry(edit.tops)
    reply['note'] = f'Cut {_names_text(edit.tops)}.'
    return reply


def _clipboard_objects(edit) -> tuple:
    """(objects [GeometrySpec], tops, box, materials) of a valid clipboard for this model."""
    board = edit.clipboard
    if not isinstance(board, dict) or not isinstance(board.get('objects'), list) or not board['objects']:
        raise TransformRefused('the clipboard is empty: copy objects first (Ctrl+C)')
    objects, names = [], set()
    dimensions = edit.spec.dimensions
    for entry in board['objects']:
        if not isinstance(entry, dict) or not isinstance(entry.get('name'), str) or not isinstance(
                entry.get('params'), dict):
            raise TransformRefused('the clipboard holds no geometry objects')
        kind = GEOMETRY_KINDS.get(entry.get('kind'))
        if kind is None:
            raise TransformRefused(f"clipboard object '{entry['name']}' has an unknown kind {entry.get('kind')!r}")
        if dimensions not in kind.dimensions:
            raise TransformRefused(f"'{entry['name']}' is a {kind.label.lower()}, which {dimensions}D models cannot "
                                   f"hold")
        if dimensions != 3 and any(z_param_set(key, value) for key, value in entry['params'].items()
                                   if key in Z_PARAM_NAMES):
            raise TransformRefused(f"'{entry['name']}' was copied from a 3D model (it has heights): paste it into a "
                                   f"3D model")
        objects.append(GeometrySpec(entry['name'], kind.name, copy.deepcopy(entry['params'])))
        names.add(entry['name'])
    for obj in objects:
        kind = GEOMETRY_KINDS[obj.kind]
        if kind.composite and not set(composite_inputs(kind, obj.params)) <= names:
            raise TransformRefused(f"clipboard object '{obj.name}' is missing its inputs")
    tops = [name for name in board.get('top') or () if name in names]
    box = board.get('box')
    if not tops or not (isinstance(box, list) and len(box) == 4):
        raise TransformRefused('the clipboard is incomplete: copy the objects again')
    return objects, tops, [float(value) for value in box], board.get('materials') or {}


def _paste(edit):
    objects, tops, box, materials = _clipboard_objects(edit)
    if 'x' in edit.values and 'y' in edit.values:   # at the pointer: the copied box centred there
        dx = _drag_length(edit, _number(edit.values, 'x') - 0.5 * (box[0] + box[2]))
        dy = _drag_length(edit, _number(edit.values, 'y') - 0.5 * (box[1] + box[3]))
    else:
        dx = nice_step(DUPLICATE_OFFSET_PX * (edit.pixel or 0.0))
        dy = -dx
    taken, rename = [], {}
    for obj in objects:
        rename[obj.name] = edit.document.free_name(_copy_prefix(obj.name), also_taken=taken)
        taken.append(rename[obj.name])
    known_materials = {material.name for material in edit.spec.materials}

    def apply(spec):
        for obj in objects:
            spec.geometry.append(GeometrySpec(rename[obj.name], obj.kind, _renamed_params(obj, rename)))
        touched, visited = [], set()
        for top in tops:
            _transform_object(spec, rename[top], translation(dx, dy), edit.writer, touched, visited)
        for entity, material_names in materials.items():   # of the tops and of their selected parts
            names = [rename.get(name) for name in entity.split(PART_SEPARATOR)]
            for material_name in material_names if None not in names else ():
                if material_name in known_materials:
                    spec.material(material_name).selection.append(PART_SEPARATOR.join(names))
        _check_objects(spec, [rename[obj.name] for obj in objects], edit.parameters)
    edit.document.mutate('all', apply, label=f'Paste {_names_text([rename[top] for top in tops])}')
    _select(edit, [rename[top] for top in tops])
    return {'note': f'Pasted {_names_text([rename[top] for top in tops])}.'}


def _domain_tops(edit, what) -> bool:
    """True when every top is a domain object that composites may take (False: all are points / lines / sheets);
    refused for a mix or a CAD solid."""
    entity_kinds = set()
    for top in edit.tops:
        for name in subtree(edit.spec, top):
            if edit.spec.geometry_object(name).kind == CAD_KIND:
                raise TransformRefused(f"'{name}' is an imported CAD solid: {what} cannot include it")
        entity_kinds.add(GEOMETRY_KINDS[edit.spec.geometry_object(top).kind].entity_kind)
    if entity_kinds == {'domain'}:
        return True
    if 'domain' in entity_kinds:
        raise TransformRefused(f'select either domain objects or points / lines / sheets for {what}, not both')
    return False


def _array(edit):
    values, spec = edit.values, edit.spec
    counts = {'nx': _count(values, 'nx'), 'ny': _count(values, 'ny')}
    counts['nz'] = _count(values, 'nz') if spec.is_3d and 'nz' in values else 1
    if counts['nx'] * counts['ny'] * counts['nz'] < 2:
        raise TransformRefused('an array needs at least 2 copies')
    pitch = {key: _number(values, key, 0.0) for key in ('pitch_x', 'pitch_y')}
    x0, y0, x1, y1 = _box(edit, edit.tops)
    for count_key, key, other, size in (('nx', 'pitch_x', 'pitch_y', x1 - x0), ('ny', 'pitch_y', 'pitch_x', y1 - y0)):
        if counts[count_key] > 1 and pitch[key] == 0.0:
            raise TransformRefused(f'{key} must not be 0 with {counts[count_key]} copies')
        if counts[count_key] == 1:   # unused: any positive pitch
            pitch[key] = abs(pitch[key]) or abs(pitch[other]) or size or 1.0e-6
    pitch_z = None
    if counts['nz'] > 1:
        pitch_z = _number(values, 'pitch_z')
        if not pitch_z > 0.0:
            raise TransformRefused('pitch_z must be > 0 (copies go up from the selection)')
    first = translation(min(0.0, (counts['nx'] - 1) * pitch['pitch_x']), min(0.0, (counts['ny'] - 1) * pitch['pitch_y']))
    label = f'Array of {_names_text(edit.tops)}'
    if not _domain_tops(edit, 'an array'):
        if counts['nz'] > 1:
            raise TransformRefused('copies along z need domain objects (an array object)')
        offsets = [translation(i * pitch['pitch_x'], j * pitch['pitch_y'])
                   for j in range(counts['ny']) for i in range(counts['nx']) if i or j]
        renames = _add_copies(edit, offsets, label)
        _select(edit, list(edit.tops) + [rename[top] for rename in renames for top in edit.tops])
        return {'note': f'Added {len(offsets)} copies.'}
    taken = []
    union_name = edit.document.free_name('union', also_taken=taken) if len(edit.tops) > 1 else None
    if union_name:
        taken.append(union_name)
    array_name = edit.document.free_name('array', also_taken=taken)
    array_params = {'base': union_name or edit.tops[0], 'nx': counts['nx'], 'ny': counts['ny'],
                    'pitch_x': edit.writer.clean(abs(pitch['pitch_x'])),
                    'pitch_y': edit.writer.clean(abs(pitch['pitch_y']))}
    if counts['nz'] > 1:
        array_params.update(nz=counts['nz'], pitch_z=edit.writer.clean(pitch_z))

    def apply(spec):
        if first.tx or first.ty:   # negative pitches: the first copy at the far end
            touched, visited = [], set()
            for top in edit.tops:
                _transform_object(spec, top, first, edit.writer, touched, visited)
            _check_objects(spec, touched, edit.parameters)
        if union_name:
            spec.geometry.append(GeometrySpec(union_name, 'union', _stripped('union', {'inputs': list(edit.tops)})))
        spec.geometry.append(GeometrySpec(array_name, 'array', _stripped('array', array_params)))
        _hand_over(spec, list(edit.tops) + ([union_name] if union_name else []), array_name)
    edit.document.mutate('all', apply, label=label)
    _select(edit, [array_name])
    return {'note': f"Array '{array_name}' of {counts['nx'] * counts['ny'] * counts['nz']} copies."}


def _polar_array(edit):
    count = _count(edit.values, 'count', 2)
    total = _number(edit.values, 'angle', 360.0)
    if total == 0.0 or abs(total) > 360.0:
        raise TransformRefused(f'the total angle must be within ±360° and not 0, got {total:g}°')
    cx, cy = _number(edit.values, 'cx'), _number(edit.values, 'cy')
    step = total / count if abs(total) == 360.0 else total / (count - 1)
    affines = [rotation(step * index, cx, cy) for index in range(1, count)]
    label = f'Polar array of {_names_text(edit.tops)}'
    if not _domain_tops(edit, 'a polar array'):
        renames = _add_copies(edit, affines, label)
        _select(edit, list(edit.tops) + [rename[top] for rename in renames for top in edit.tops])
        return {'note': f'Added {count - 1} turned copies.'}
    union_name = edit.document.free_name('polar', also_taken=())

    def combine(spec, renames):
        inputs = list(edit.tops) + [rename[top] for rename in renames for top in edit.tops]
        spec.geometry.append(GeometrySpec(union_name, 'union', _stripped('union', {'inputs': inputs})))
        _hand_over(spec, inputs, union_name, renames)
    _add_copies(edit, affines, label, finish=combine, taken=(union_name,))
    _select(edit, [union_name])
    return {'note': f"Union '{union_name}' of {count} turned copies."}


def _combine(kind):
    def run(edit):
        if not _domain_tops(edit, f'a {kind}'):
            raise TransformRefused(f'only domain objects combine into a {kind}')
        tops = list(edit.tops)
        params = {'base': tops[0], 'subtract': tops[1:]} if kind == 'difference' else {'inputs': tops}
        if kind == PRINTED_KIND:
            params.update(blur=edit.values['blur'], bias=edit.values['bias'])
        name = edit.document.free_name(kind)

        def apply(spec):
            spec.geometry.append(GeometrySpec(name, kind, _stripped(kind, params)))
            _hand_over(spec, tops, name)
        edit.document.mutate('all', apply, label=f'{GEOMETRY_KINDS[kind].label} of {_names_text(tops)}')
        _select(edit, [name])
        return {'note': f"{GEOMETRY_KINDS[kind].label} '{name}' of {_names_text(tops)}."}
    return run


_ALIGN = {'align_left': (0, 'min'), 'align_center': (0, 'mid'), 'align_right': (0, 'max'),
          'align_bottom': (1, 'min'), 'align_middle': (1, 'mid'), 'align_top': (1, 'max')}


def _align(op):
    axis, where = _ALIGN[op]

    def run(edit):
        boxes = {name: _box(edit, [name]) for name in edit.tops}
        if len(edit.tops) == 1:   # one object: to the simulated region's edge / centre
            x_min, x_max, y_min, y_max = domain_extent(edit.spec, edit.parameters)
            low, high = (x_min, x_max) if axis == 0 else (y_min, y_max)
        else:
            whole = _box(edit, edit.tops)
            low, high = whole[axis], whole[axis + 2]
        affines = {}
        for name, box in boxes.items():
            own_low, own_high = box[axis], box[axis + 2]
            shift = {'min': low - own_low, 'max': high - own_high,
                     'mid': 0.5 * (low + high) - 0.5 * (own_low + own_high)}[where]
            affines[name] = translation(shift, 0.0) if axis == 0 else translation(0.0, shift)
        transform_tops(edit, affines, f'Align {_names_text(edit.tops)}')
        return {'note': 'Aligned.'}
    return run


def _distribute(axis):
    def run(edit):
        centres = {name: 0.5 * (box[axis] + box[axis + 2])
                   for name, box in ((name, _box(edit, [name])) for name in edit.tops)}
        ordered = sorted(edit.tops, key=centres.get)
        first, last = centres[ordered[0]], centres[ordered[-1]]
        gap = (last - first) / (len(ordered) - 1)
        affines = {}
        for index, name in enumerate(ordered):
            shift = first + index * gap - centres[name]
            affines[name] = translation(shift, 0.0) if axis == 0 else translation(0.0, shift)
        transform_tops(edit, affines, f'Distribute {_names_text(edit.tops)}')
        return {'note': 'Distributed evenly.'}
    return run


def _convertible(spec, name) -> bool:
    obj = spec.geometry_object(name)
    return obj.kind == 'box' or (obj.kind == 'rectangle' and isinstance(obj.params, dict))


def _convert_polygon(edit):
    names = [name for name in edit.tops if _convertible(edit.spec, name)]
    if not names:
        raise TransformRefused('only rectangles and boxes convert exactly to polygons (circles and ellipses have no '
                               'exact polygon)')

    def apply(spec):
        for name in names:
            obj = spec.geometry_object(name)
            values = _values(obj)
            params = {key: value for key, value in obj.params.items() if key in Z_PARAM_NAMES}
            if obj.kind == 'box':
                params.update(z0=values['z0'], z1=values['z1'])
            params['points'] = [[values['x0'], values['y0']], [values['x1'], values['y0']],
                                 [values['x1'], values['y1']], [values['x0'], values['y1']]]
            obj.kind, obj.params = 'polygon', _stripped('polygon', params)
        _check_objects(spec, names, edit.parameters)
    edit.document.mutate('geometry', apply, label=f'Convert {_names_text(names)} to polygons')
    return {'note': f'{_names_text(names)} now polygon{"s" if len(names) > 1 else ""}: free to turn by any angle.'}


def _select_all(edit):
    consumed = consumed_objects(edit.spec)
    names = [obj.name for obj in edit.spec.geometry if obj.name not in consumed]
    if not names:
        raise TransformRefused('the model has no geometry objects')
    _select(edit, names)
    return {'note': f'{len(names)} objects selected.'}


def _delete(edit):
    operation, label = delete_target(edit.document)
    if operation is None:
        raise TransformRefused(label)
    operation()
    return {'note': label}


SELECT_DOMAIN_LABEL = 'Select domain'


def select_domain(document, model, x0, y0, x1, y1) -> str:
    """One undoable edit making the box (x0, y0)-(x1, y1) [m] the simulated region: every geometry object moves by
    (-x0, -y0) (expressions fold the offset, heights stay) and the domain takes the box's width / height. Returns the
    note; TransformRefused on a polar / spherical domain or an object that cannot move."""
    spec = document.spec
    if model.domain_map is not None:
        raise TransformRefused(f'{SELECT_DOMAIN_LABEL}: a polar or spherical domain is not a box: set its sizes in '
                               f'the Geometry settings')
    x0, x1 = sorted((float(x0), float(x1)))
    y0, y1 = sorted((float(y0), float(y1)))
    if not (x1 > x0 and y1 > y0):
        raise TransformRefused(f'{SELECT_DOMAIN_LABEL}: the region has zero width or height')
    parameters = document.parameters()
    writer = _Writer(parameters, _GRAIN * max(x1 - x0, y1 - y0))
    tops = top_objects(spec, [obj.name for obj in spec.geometry])
    shift = translation(-x0, -y0)

    def apply(spec):
        touched, visited = [], set()
        for name in tops:
            _transform_object(spec, name, shift, writer, touched, visited)
        _check_objects(spec, touched, parameters)
        spec.domain.size_x = writer.clean(x1 - x0)
        spec.domain.size_y = writer.clean(y1 - y0)
    try:
        document.mutate('all', apply, label=SELECT_DOMAIN_LABEL)
    except EDIT_ERRORS as exc:
        raise TransformRefused(f'{SELECT_DOMAIN_LABEL}: {error_message(exc)}') from None
    edit = _Edit(document, model, {}, None, None, {}, [], writer, parameters)
    note = (f'Simulated region {_length_text(edit, x1 - x0)} × {_length_text(edit, y1 - y0)}; the geometry moved by '
            f'({_length_text(edit, -x0)}, {_length_text(edit, -y0)}) so the region starts at (0, 0).')
    if spec.physics:
        note += ' Positions typed in physics settings (sources, ports, probes) did not move: check them.'
    return note


# ---- the operations the GUIs offer ----
@dataclass(frozen=True)
class EditField:
    """A typed value of an edit dialog."""
    key: str
    label: str
    kind: str            # 'length' [m] | 'angle' [deg] | 'count' | 'factor'
    tip: str = ''
    only_3d: bool = False


@dataclass(frozen=True)
class EditOp:
    """A canvas edit: menu / palette label, tooltip, glyph, shortcut, dialog fields, selection it needs."""
    name: str
    label: str
    tip: str
    icon: str = ''       # app.css data-icon glyph of a palette button ('' = menu entry only)
    keys: tuple = ()     # shortcut texts: 'Ctrl+D', 'Shift+R', 'R'
    fields: tuple = ()   # EditField: the dialog asks for them first
    minimum: int = 1     # selected top objects needed
    plane: bool = True   # acts in the top view's x-y plane only


_CENTRE_FIELDS = (EditField('cx', 'Centre x', 'length', 'Point the edit turns / scales about.'),
                  EditField('cy', 'Centre y', 'length'))
EDIT_OPS = (
    EditOp('move', 'Move…', 'Move the selection by a typed offset.\n\nOr drag it on the canvas (Shift: along one '
           'axis only); the arrow keys nudge it by one small step, Shift+arrow by 10.', 'e-move', ('Drag', 'Arrows'),
           (EditField('dx', 'Offset x', 'length'), EditField('dy', 'Offset y', 'length'))),
    EditOp('rotate', 'Rotate…', 'Turn the selection counter-clockwise about a point.\n\nOr drag the round handle '
           'above it (Shift: 15° steps). Rectangles and arrays turn by multiples of 90° only: convert a rectangle to '
           'a polygon to turn it freely.', 'e-rotate', (),
           (EditField('angle', 'Angle', 'angle', 'Counter-clockwise; negative turns clockwise.'),) + _CENTRE_FIELDS),
    EditOp('rotate_left', 'Rotate 90° left', 'Turn the selection a quarter turn counter-clockwise about its centre.',
           keys=('R',)),
    EditOp('rotate_right', 'Rotate 90° right', 'Turn the selection a quarter turn clockwise about its centre.',
           keys=('Shift+R',)),
    EditOp('scale', 'Scale…', 'Scale the selection about a point.\n\nOr drag a corner / side handle (Shift: keep '
           'the proportions). Circles and rounded corners need the same factor in x and y.', 'e-scale', (),
           (EditField('sx', 'Factor x', 'factor'), EditField('sy', 'Factor y', 'factor')) + _CENTRE_FIELDS),
    EditOp('mirror_x', 'Mirror left-right', 'Mirror the selection about the vertical line through its centre.',
           keys=('H',)),
    EditOp('mirror_y', 'Mirror up-down', 'Mirror the selection about the horizontal line through its centre.',
           keys=('V',)),
    EditOp('mirror_line', 'Mirror about a line…', 'Mirror the selection about a line through a point.', fields=(
        EditField('x', 'Point x', 'length'), EditField('y', 'Point y', 'length'),
        EditField('angle', 'Line angle', 'angle', 'Angle of the line from +x: 0 = horizontal, 90 = vertical.'))),
    EditOp('duplicate', 'Duplicate', 'Copy the selection next to itself; the copies keep its materials.',
           'e-duplicate', ('Ctrl+D',)),
    EditOp('copy', 'Copy', 'Copy the selection to the canvas clipboard.', keys=('Ctrl+C',)),
    EditOp('cut', 'Cut', 'Copy the selection to the canvas clipboard and delete it.', keys=('Ctrl+X',)),
    EditOp('paste', 'Paste', 'Add the clipboard objects (under the pointer when it is over the canvas).',
           keys=('Ctrl+V',), minimum=0),
    EditOp('array', 'Linear array…', 'Repeat the selection on a grid.\n\nDomain objects become one array object '
           '(fast, any number of copies); points and lines get copies. A negative pitch repeats to the left / down.',
           fields=(EditField('nx', 'Copies along x', 'count'), EditField('ny', 'Copies along y', 'count'),
                   EditField('pitch_x', 'Pitch x', 'length'), EditField('pitch_y', 'Pitch y', 'length'),
                   EditField('nz', 'Copies along z', 'count', only_3d=True),
                   EditField('pitch_z', 'Pitch z', 'length', only_3d=True))),
    EditOp('polar_array', 'Polar array…', 'Repeat the selection turned about a centre.\n\nA total of 360° spreads '
           'the copies round the full circle, less spreads them from the selection to that angle. Domain objects '
           'join one union.', fields=(
               EditField('count', 'Copies', 'count', 'Number of copies, the selection included.'),
               EditField('angle', 'Total angle', 'angle'), EditField('cx', 'Centre x', 'length'),
               EditField('cy', 'Centre y', 'length'))),
    EditOp('union', 'Union', 'Combine the selected domain objects into one.', 'e-union', ('U',), minimum=2,
           plane=False),
    EditOp('difference', 'Difference', 'Cut the other selected objects out of the first one selected.', keys=('D',),
           minimum=2, plane=False),
    EditOp('intersection', 'Intersection', 'Keep where all selected objects overlap.', keys=('I',), minimum=2,
           plane=False),
    EditOp(PRINTED_KIND, 'Print (lithography)…', 'Replace the selected objects by the shape a mask with them prints: '
           'corners rounded and line ends pulled back by the exposure blur, then an etch offset.', plane=False, fields=(
               EditField('blur', 'Blur length', 'length', 'Corners become round over about this length.'),
               EditField('bias', 'Etch offset', 'length', 'Every edge moves outward by it; negative: inward.'))),
    EditOp('align_left', 'Align left', 'Line up left edges (one object: with the simulated region).'),
    EditOp('align_center', 'Align centres (x)', 'Line up horizontal centres.'),
    EditOp('align_right', 'Align right', 'Line up right edges.'),
    EditOp('align_top', 'Align top', 'Line up top edges.'),
    EditOp('align_middle', 'Align middles (y)', 'Line up vertical centres.'),
    EditOp('align_bottom', 'Align bottom', 'Line up bottom edges.'),
    EditOp('distribute_x', 'Distribute horizontally', 'Space the centres evenly between the outermost two.',
           minimum=3),
    EditOp('distribute_y', 'Distribute vertically', 'Space the centres evenly between the outermost two.',
           minimum=3),
    EditOp('convert_polygon', 'Convert to polygon', 'Turn rectangles and boxes into polygons with the same corners, '
           'which can then turn by any angle.', plane=False),
    EditOp('select_all', 'Select all', 'Select every geometry object.', keys=('Ctrl+A',), minimum=0, plane=False),
    EditOp('delete', 'Delete', 'Delete the selection.', 'clear', ('Del',), plane=False),
)
EDIT_OPS_BY_NAME = {op.name: op for op in EDIT_OPS}
_HANDLERS = {
    'move': _move, 'nudge': _nudge, 'rotate': _rotate, 'rotate_left': lambda edit: _rotate_by(edit, 90.0),
    'rotate_right': lambda edit: _rotate_by(edit, -90.0), 'scale': _scale,
    'mirror_x': lambda edit: _mirror_about(edit, 90.0, 'Mirror left-right'),
    'mirror_y': lambda edit: _mirror_about(edit, 0.0, 'Mirror up-down'), 'mirror_line': _mirror_line,
    'duplicate': _duplicate, 'copy': _copy, 'cut': _cut, 'paste': _paste, 'array': _array,
    'polar_array': _polar_array, **{kind: _combine(kind) for kind in _COMBINE_KINDS},
    **{op: _align(op) for op in _ALIGN}, 'distribute_x': _distribute(0), 'distribute_y': _distribute(1),
    'convert_polygon': _convert_polygon, 'select_all': _select_all, 'delete': _delete}
_NUDGE_OP = EditOp('nudge', 'Nudge', 'Arrow keys', minimum=1)
# palette (icon-only buttons; a group opens a menu) and right-click menu: op names, groups (label, icon, entries),
# None = separator
EDIT_PALETTE = ('move', 'rotate', 'scale', ('Mirror', 'e-mirror', ('mirror_x', 'mirror_y', 'mirror_line')),
                'duplicate', ('Array', 'e-array', ('array', 'polar_array')),
                ('Combine', 'e-union', _COMBINE_KINDS),
                ('Align', 'e-align', ('align_left', 'align_center', 'align_right', None, 'align_top', 'align_middle',
                                      'align_bottom', None, 'distribute_x', 'distribute_y')), 'delete')
EDIT_MENU = ('move', 'rotate', 'rotate_left', 'rotate_right', 'scale',
             ('Mirror', '', ('mirror_x', 'mirror_y', 'mirror_line')), None,
             'duplicate', 'copy', 'cut', 'paste', None,
             ('Array', '', ('array', 'polar_array')), ('Combine', '', _COMBINE_KINDS),
             ('Align', '', ('align_left', 'align_center', 'align_right', None, 'align_top', 'align_middle',
                            'align_bottom', None, 'distribute_x', 'distribute_y')),
             'convert_polygon', None, 'select_all', 'delete')


def run_edit(document, model, op, values=None, pixel=None, clipboard=None) -> dict:
    """Apply canvas edit `op` to the selected geometry -> {'note': text, 'clipboard'?: dict}. values: the op's fields
    [m / deg / counts] (+ drag: rounded as a drag); pixel: metres per screen pixel. Raises TransformRefused with the
    canvas hint ('Rotate: ...')."""
    handler = _HANDLERS.get(op)
    if handler is None:
        raise ValueError(f"unknown edit {op!r}; valid: {', '.join(_HANDLERS)}")
    spec_op = _NUDGE_OP if op == 'nudge' else EDIT_OPS_BY_NAME[op]
    label = spec_op.label.rstrip('…')
    try:
        edit = _context(document, model, values, pixel, clipboard)
        reason = _refusal(edit, spec_op)
        if reason:
            raise TransformRefused(reason)
        return handler(edit) or {}
    except EDIT_ERRORS as exc:
        raise TransformRefused(f'{label}: {error_message(exc)}') from None


def _refusal(edit, spec_op) -> str:
    """Why `spec_op` cannot run on the selection ('' = it can)."""
    if spec_op.plane and edit.model.view != 'xy':
        return SIDE_VIEW_EDIT_HINT
    count = len(edit.tops)
    if count < spec_op.minimum:
        if spec_op.minimum == 1:
            return 'select geometry objects first (click one; Shift+click adds more)'
        return f'select at least {spec_op.minimum} objects (Shift+click adds to the selection)'
    if spec_op.name in _COMBINE_KINDS:
        for top in edit.tops:
            obj = edit.spec.geometry_object(top)
            if GEOMETRY_KINDS[obj.kind].entity_kind != 'domain' or obj.kind == CAD_KIND:
                return f"'{top}' is not a domain object that can be combined"
    if spec_op.name == 'convert_polygon' and not any(_convertible(edit.spec, top) for top in edit.tops):
        return 'select a rectangle or a box'
    return ''


# ---- what the GUI shows ----
def _defaults(edit) -> dict:
    """Dialog field values [m / deg / counts] for the selection."""
    if edit.tops and all(top in edit.shapes for top in edit.tops):
        x0, y0, x1, y1 = _box(edit, edit.tops)
    else:
        x0 = y0 = x1 = y1 = 0.0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    try:
        x_min, x_max, y_min, y_max = domain_extent(edit.spec, edit.parameters)
        domain_centre = (0.5 * (x_min + x_max), 0.5 * (y_min + y_max))
    except EDIT_ERRORS:
        domain_centre = (cx, cy)
    fallback = 10.0 * (edit.pixel or 1e-8)

    def pitch(size):
        return nice_step(1.5 * size) if size > 0.0 else nice_step(fallback)
    return {'move': {'dx': 0.0, 'dy': 0.0}, 'rotate': {'angle': 90.0, 'cx': cx, 'cy': cy},
            'scale': {'sx': 1.0, 'sy': 1.0, 'cx': cx, 'cy': cy},
            'mirror_line': {'x': cx, 'y': cy, 'angle': 90.0},
            PRINTED_KIND: {'blur': nice_step(0.05 * min(x1 - x0, y1 - y0) or fallback), 'bias': 0.0},
            'array': {'nx': 3, 'ny': 1, 'pitch_x': pitch(x1 - x0), 'pitch_y': pitch(y1 - y0), 'nz': 1,
                      'pitch_z': pitch(x1 - x0)},
            'polar_array': {'count': 6, 'angle': 360.0, 'cx': domain_centre[0], 'cy': domain_centre[1]}}


def _keys_json(text) -> dict:
    parts = text.split('+')
    return {'text': text, 'key': parts[-1].lower(), 'ctrl': 'Ctrl' in parts[:-1], 'shift': 'Shift' in parts[:-1]}


def _entries_json(entries) -> list:
    out = []
    for entry in entries:
        if entry is None:
            out.append(None)
        elif isinstance(entry, str):
            out.append({'op': entry})
        else:
            label, icon, members = entry
            out.append({'label': label, 'icon': icon, 'entries': _entries_json(members)})
    return out


def edit_menu(document, model, pixel=None) -> dict:
    """What the canvas edit tools show for the selection: {tops, box [m] | null, readout [lines], ops {name: {label,
    tip, icon, keys [{text, key, ctrl, shift}], key_text, fields [{key, label, kind, tip, value}], reason, minimum}},
    palette, menu, free_rotation}."""
    edit = _context(document, model, None, pixel, None)
    defaults = _defaults(edit)
    three_d = edit.spec.is_3d
    ops = {}
    for op in EDIT_OPS:
        try:
            reason = _refusal(edit, op)
        except EDIT_ERRORS as exc:
            reason = error_message(exc)
        fields = [{'key': field.key, 'label': field.label, 'kind': field.kind, 'tip': field.tip,
                   'value': defaults.get(op.name, {}).get(field.key)}
                  for field in op.fields if three_d or not field.only_3d]
        ops[op.name] = {'label': op.label, 'tip': op.tip, 'icon': op.icon, 'keys': [_keys_json(key) for key in op.keys
                        if key not in ('Drag', 'Arrows')], 'key_text': ', '.join(op.keys), 'fields': fields,
                        'reason': reason, 'minimum': op.minimum}
    box = None
    if edit.tops and all(top in edit.shapes for top in edit.tops):
        box = [float(value) for value in _box(edit, edit.tops)]
    return {'tops': list(edit.tops), 'box': box, 'readout': selection_readout(edit), 'ops': ops,
            'palette': _entries_json(EDIT_PALETTE), 'menu': _entries_json(EDIT_MENU),
            'free_rotation': box is not None and _turnable(edit)}


def _turnable(edit) -> bool:
    """False when the selection turns by quarter turns only (a rectangle, array or CAD solid among it): the rotate
    handle then snaps to 90°."""
    for top in edit.tops:
        for name in subtree(edit.spec, top):
            kind = edit.spec.geometry_object(name).kind
            if kind in _CORNER_KINDS or kind in ('array', VARIED_KIND, CAD_KIND) or (
                    kind == SHEET_KIND and _values(edit.spec.geometry_object(name)).get('shape') != 'polygon'):
                return False
    return True


def selection_readout(edit) -> list:
    """Lines of the properties readout: names, x / y range, size, centre and the one object's own measures."""
    if not edit.tops:
        return []
    scale, unit = edit.model.scale, edit.model.unit

    def number(value):
        return f'{value / scale:.6g}'
    tops = edit.tops
    if len(tops) == 1:
        kind = edit.spec.geometry_object(tops[0]).kind
        lines = [f'{tops[0]}: {GEOMETRY_KINDS[kind].label.lower()}']
    else:
        lines = [f'{len(tops)} objects: {_names_text(tops)}']
    missing = [top for top in tops if top not in edit.shapes]
    if missing:
        return lines + [f'{_names_text(missing)} does not resolve']
    x0, y0, x1, y1 = _box(edit, tops)
    lines += [f'x {number(x0)} … {number(x1)} {unit}, y {number(y0)} … {number(y1)} {unit}',
              f'size {number(x1 - x0)} × {number(y1 - y0)} {unit}, centre ({number(0.5 * (x0 + x1))}, '
              f'{number(0.5 * (y0 + y1))})']
    if len(tops) == 1:
        shape = edit.shapes[tops[0]]
        values = shape.values
        if shape.kind in _ROUND_KINDS:
            lines.append(f"radius {number(values['r'])} {unit}")
        elif shape.kind == 'ellipse':
            lines.append(f"semi-axes {number(values['a'])}, {number(values['b'])} {unit}, turned {values['angle']:g}°")
        elif shape.kind == 'rounded_rectangle':
            lines.append(f"corner radius {number(values['r'])} {unit}")
        elif shape.kind == 'polygon':
            lines.append(f"{len(polygon_corners(values))} corners")
        elif shape.kind == 'line':
            length = math.hypot(values['x1'] - values['x0'], values['y1'] - values['y0'])
            angle = math.degrees(math.atan2(values['y1'] - values['y0'], values['x1'] - values['x0']))
            lines.append(f'length {number(length)} {unit}, at {angle:.4g}°')
        elif shape.kind == 'array':
            lines.append(f"{values['nx']} × {values['ny']} copies, pitch {number(values['pitch_x'])} × "
                         f"{number(values['pitch_y'])} {unit}")
    return lines
