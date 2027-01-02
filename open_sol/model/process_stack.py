"""Reusable process stacks: what a fabrication process makes of the layers of a chip layout (material, height,
thickness, sidewall angle per layer, films without a mask, etched regions), and the 3D model of an in-memory
model.fab_layout Layout built with one (`process_stack_model`; no files here: io.stack_io reads and writes them).

The file is JSON; to_dict / from_dict are its two directions, unknown keys are errors. A generic example:

    {"format": "process_stack", "version": 1, "title": "Rib waveguides, 220 nm silicon, 130 nm deep rib etch",
     "length_unit": "um",
     "z_window": [-1.0, 1.5], "margin": [0.0, 1.5],
     "ignore_layers": ["10/0"],
     "materials": {"heater": {"properties": {"sigma_dc": 1.8e6, "k": 20.0}}},
     "layers": [
       {"name": "oxide", "material": "silica", "z": -2.0, "thickness": 5.0},
       {"name": "slab", "mask": "1/0 or 2/0", "material": "silicon", "z": 0.0, "thickness": 0.09,
        "sidewall_angle": 8.0},
       {"name": "rib", "mask": "1/0 and not 2/0", "material": "silicon", "z": 0.09, "thickness": 0.13,
        "sidewall_angle": 8.0, "bias": -0.01265},
       {"name": "wire", "mask": "11/0", "material": "heater", "z": 2.0, "thickness": 0.1}]}

- length_unit (LENGTH_UNITS) is the unit of every length of the file; angles are degrees, material properties SI.
- layers: painted in list order, a later one wins where two overlap. So a film comes before what is buried in it (the
  oxide above holds the silicon). z is the bottom, any sign: the model's window decides where it lands.
- mask: the drawn shapes as an expression of layout layers with and / or / not and brackets ('1/0 and not 2/0' = layer
  1/0 minus the regions drawn on 2/0: a layer that draws trenches). null = a film over the whole window; 'not 3/0' = a
  film opened where 3/0 is drawn. Names with spaces or brackets, or called and / or / not, go in quotes. A layer the
  layout does not have counts as empty.
- sidewall_angle [deg] tilts the walls from the vertical, as model.geometry has it: 0 = vertical, positive = the
  material narrows toward the top (|angle| < 90; walls quoted as 82 deg from the horizontal are 8 here). Every wall
  of the entry tilts, holes and trenches included (they widen toward the top).
- width_at: the height where the shapes have their drawn size, 'bottom' (default), 'middle' or 'top'.
  It counts within the entry: where two stacked entries share a wall (rib on slab above), the upper one starts at its
  drawn size again, a ledge of thickness x tan(sidewall_angle) of the lower one; a bias of minus that gives one wall.
- bias: every edge moved outward by this length (negative inward), so a line gets wider by twice the bias.
- blur, threshold: what the lithography makes of the mask (model.lithography): the shapes of the mask expression,
  blurred by a Gaussian of this standard deviation, are kept where the image reaches the threshold (0 .. 1; 0.5 keeps
  straight edges in place), before bias and walls: round corners, pulled-back line ends, lost details. blur 0
  (default) = as drawn.
- steps: null = smooth tilted walls (tapered prisms), refused where details close or merge on the way; a number = a
  staircase of that many vertical steps, each the exact offset at its mid-height, which follows such details.
- material: a name of `materials` (library / properties / dispersion as in a model file) or a library material.
- background: material of everything the layers leave free (null: vacuum). Used by new models only.
- margin: space between the used shapes and the window's sides in a new model, one number or [x, y]; negative cuts the
  layout, so waveguides run out through the window (null: a tenth of the layout's largest extent).
- z_window: [bottom, top] of a new model's window in stack heights (null: all imported layers, plus the margin beyond
  an end that is no film). Films are cut at the window; the bottom of the window is z = 0 of the model.
- ignore_layers: layout layers that are known and not built (labels, outlines); others are reported.

Everything is planar: no conformal deposition, and one angle per entry."""
import math
import numbers
import re
from dataclasses import dataclass, field, fields
from decimal import Decimal

import numpy as np

from .expressions import error_message, is_identifier
from .geometry import domain_size, domain_size_z
from .layout_import import (DEFAULT_MARGIN, _outside_domain, _region_objects, _unique, check_sidewall_angle,
                            layer_material_name)
from .lithography import printed_region
from .polygon_booleans import boolean, box_ring, loops
from .polygon_offset import check_taper, offset_region, tidied_rings
from .reference_parameters import model_parameters
from .spec import (DomainSpec, GeometrySpec, MaterialSpec, ModelSpec, RESERVED_ENTITY_NAMES, _from_plain,
                   _to_plain)

STACK_FORMAT = 'process_stack'
STACK_VERSION = 1
LENGTH_UNITS = {'m': '1', 'mm': '1e-3', 'um': '1e-6', 'nm': '1e-9'}   # [m], as decimal text (exact sums of heights)
WIDTH_REFERENCES = {'bottom': 0.0, 'middle': 0.5, 'top': 1.0}         # height of the drawn size over the thickness
UNLISTED_CHOICES = ('warn', 'ignore', 'error')
_STEEP = 45.0   # [deg] a tilt above this is noted: perhaps an angle from the horizontal
_MASK_WORDS = ('and', 'or', 'not')
_MASK_TOKEN = re.compile(r"""\s*(?:'([^']*)'|"([^"]*)"|([()])|([^\s()'"]+))""")


# ---- the stack ----
@dataclass
class StackLayer:
    """One entry of a process stack (module header); lengths in the stack's length_unit."""
    name: str                       # an identifier: the name of its objects
    material: str
    z: float                        # bottom
    thickness: float
    mask: str | None = None
    sidewall_angle: float = 0.0
    width_at: str = 'bottom'
    bias: float = 0.0
    steps: int | None = None
    blur: float = 0.0
    threshold: float = 0.5


@dataclass
class ProcessStack:
    """A process stack (module header). layers: StackLayer entries, lowest paint priority first; check() is called by
    every user of a stack, so one built in Python is refused as a wrong file is."""
    length_unit: str
    layers: list
    title: str = ''
    materials: dict = field(default_factory=dict)       # name -> {library, properties, dispersion}
    background: str | None = None
    margin: float | list | None = None
    z_window: list | None = None
    ignore_layers: list = field(default_factory=list)

    def __post_init__(self):
        for name in ('margin', 'z_window'):
            if isinstance(getattr(self, name), tuple):   # lists, as read back from a file
                setattr(self, name, list(getattr(self, name)))

    def to_dict(self) -> dict:
        """The file's JSON object; entries at their default are left out (a layer's mask is always written)."""
        self.check()
        data = {'format': STACK_FORMAT, 'version': STACK_VERSION}
        for name, value in _set_fields(self, always=('length_unit',)).items():
            data[name] = value if name != 'layers' else [
                _set_fields(layer, always=('name', 'mask', 'material', 'z', 'thickness')) for layer in self.layers]
        return _to_plain(data, 'process stack')

    @classmethod
    def from_dict(cls, data) -> 'ProcessStack':
        """The checked stack of a to_dict() object; ValueError naming the place for anything unknown or wrong."""
        if not isinstance(data, dict):
            raise ValueError(f'process stack: expected an object, got {type(data).__name__}')
        if data.get('format') != STACK_FORMAT:
            raise ValueError(f"not a process stack file: its 'format' must be '{STACK_FORMAT}', got "
                             f"{data.get('format')!r}")
        version = data.get('version')
        if isinstance(version, bool) or version != STACK_VERSION:
            raise ValueError(f"process stack: unsupported 'version' {version!r} (supported: {STACK_VERSION})")
        stack = _from_plain(cls, {key: value for key, value in data.items() if key not in ('format', 'version')},
                            'process stack')
        if not isinstance(stack.layers, list):
            raise ValueError(f'process stack.layers: expected a list, got {type(stack.layers).__name__}')
        stack.layers = [_from_plain(StackLayer, item, f'process stack.layers[{index}]')
                        for index, item in enumerate(stack.layers)]
        stack.check()
        return stack

    def material_spec(self, name) -> MaterialSpec:
        """A fresh MaterialSpec of a name of `materials` or of the library, without a selection; ValueError else."""
        from ..materials import REGISTRY

        if name in self.materials:
            where = f"process stack.materials['{name}']"
            item = self.materials[name]
            for key in ('name', 'selection'):
                if isinstance(item, dict) and key in item:
                    raise ValueError(f"{where}: unknown keys ['{key}']; allowed: ['dispersion', 'library', "
                                     "'properties']")
            if not is_identifier(name):
                raise ValueError(f'{where}: a material name has letters, digits and _, not starting with a digit')
            material = _from_plain(MaterialSpec, {**item, 'name': name} if isinstance(item, dict) else item, where)
            if material.library not in (None, '') and material.library not in REGISTRY:
                raise ValueError(f"{where}: unknown library material {material.library!r}; available: "
                                 f"{', '.join(REGISTRY)}")
            return material
        if name in REGISTRY:
            return MaterialSpec(name, library=name)
        raise ValueError(f"unknown material {name!r}: neither in the stack's materials "
                         f"({', '.join(self.materials) or 'none'}) nor in the library ({', '.join(REGISTRY)})")

    def check(self) -> None:
        """ValueError for the first thing wrong with the stack, naming the entry."""
        if self.length_unit not in LENGTH_UNITS:
            raise ValueError(f"process stack: length_unit must be one of {', '.join(LENGTH_UNITS)}, got "
                             f'{self.length_unit!r}')
        if not isinstance(self.materials, dict):
            raise ValueError('process stack.materials: expected an object of name -> material')
        for name in self.materials:
            self.material_spec(name)
        if not self.layers:
            raise ValueError('process stack: it has no layers')
        names, used = set(), set()
        for layer in self.layers:
            used |= self._check_layer(layer)
            if layer.name in names:
                raise ValueError(f"process stack: two layers are named '{layer.name}'")
            names.add(layer.name)
        if self.background is not None:
            try:
                self.material_spec(self.background)
            except ValueError as exc:
                raise ValueError(f'process stack: background: {exc}') from exc
        margins = self.margin if isinstance(self.margin, list) else [self.margin] * 2
        if self.margin is not None and not (len(margins) == 2 and all(map(_is_number, margins))):
            raise ValueError(f'process stack: margin must be a number, [x, y] or null, got {self.margin!r}')
        window = self.z_window
        if window is not None and not (isinstance(window, list) and len(window) == 2 and all(map(_is_number, window))
                                       and window[0] < window[1]):
            raise ValueError(f'process stack: z_window must be [bottom, top] with top above bottom, got {window!r}')
        if not isinstance(self.ignore_layers, list) or not all(isinstance(name, str) for name in self.ignore_layers):
            raise ValueError(f'process stack: ignore_layers must be a list of layer names, got {self.ignore_layers!r}')
        both = sorted(used & set(self.ignore_layers))
        if both:
            raise ValueError(f"process stack: {', '.join(map(repr, both))} is both ignored and in a mask")

    def _check_layer(self, layer) -> set:
        """The layout layers of a checked entry's mask."""
        where = f"process stack layer '{layer.name}'"
        if not is_identifier(layer.name) or layer.name in RESERVED_ENTITY_NAMES:
            raise ValueError(f'{where}: a name has letters, digits and _, does not start with a digit and is none of '
                             f"{', '.join(RESERVED_ENTITY_NAMES)}")
        for key in ('z', 'thickness', 'sidewall_angle', 'bias', 'blur', 'threshold'):
            if not _is_number(getattr(layer, key)):
                raise ValueError(f'{where}: {key} must be a finite number, got {getattr(layer, key)!r}')
        if not layer.thickness > 0.0:
            raise ValueError(f'{where}: thickness must be > 0, got {layer.thickness!r}')
        if layer.blur < 0.0 or not 0.0 < layer.threshold < 1.0:
            raise ValueError(f'{where}: blur must be >= 0 and threshold between 0 and 1, got {layer.blur!r} and '
                             f'{layer.threshold!r}')
        check_sidewall_angle(layer.name, layer.sidewall_angle)
        if layer.width_at not in WIDTH_REFERENCES:
            raise ValueError(f"{where}: width_at must be one of {', '.join(WIDTH_REFERENCES)}, got {layer.width_at!r}")
        if layer.steps is not None and not (isinstance(layer.steps, int) and not isinstance(layer.steps, bool)
                                            and layer.steps >= 1):
            raise ValueError(f'{where}: steps must be a whole number of at least 1 or null, got {layer.steps!r}')
        try:
            self.material_spec(layer.material)
            mask = None if layer.mask is None else parse_mask(layer.mask)
        except ValueError as exc:
            raise ValueError(f'{where}: {exc}') from exc
        if mask is None and (layer.sidewall_angle or layer.bias or layer.blur or layer.steps is not None):
            raise ValueError(f'{where}: a film (no mask) has no walls: leave out sidewall_angle, bias, blur and steps')
        return mask_layers(mask)


def _set_fields(item, always) -> dict:
    """{name: value} of a dataclass's fields that are in always or differ from their default."""
    default = {f.name: f.default_factory() if callable(f.default_factory) else f.default for f in fields(item)}
    return {name: getattr(item, name) for name in default
            if name in always or getattr(item, name) != default[name]}


def _is_number(value) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)


# ---- masks ----
def layer_reference(name) -> str:
    """A layout layer name as a mask writes it (in quotes when it needs them)."""
    if re.fullmatch(r"""[^\s()'"]+""", name) and name not in _MASK_WORDS:
        return name
    for quote in ("'", '"'):
        if quote not in name:
            return f'{quote}{name}{quote}'
    raise ValueError(f'the layer name {name!r} holds both kinds of quotes: a mask cannot name it')


def parse_mask(text) -> tuple:
    """The nested tuples ('layer', name) | ('not', a) | ('and', a, b) | ('or', a, b) of a mask expression (not binds
    stronger than and, and stronger than or); ValueError quoting the mask."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'mask must name layout layers (null for a film without a mask), got {text!r}')
    tokens, position = [], 0
    text_end = len(text.rstrip())
    while position < text_end:
        match = _MASK_TOKEN.match(text, position)
        if match is None:
            raise ValueError(f'mask {text!r}: a quote is not closed')
        single, double, bracket, word = match.groups()
        if bracket is not None or word in _MASK_WORDS:
            tokens.append((bracket or word, None))
        else:
            tokens.append(('layer', next(name for name in (single, double, word) if name is not None)))
        position = match.end()
    tokens.reverse()   # popped from the end

    def ahead():
        return tokens[-1][0] if tokens else 'the end'

    def operand():
        kind = ahead()
        if kind not in ('layer', 'not', '('):
            raise ValueError(f'mask {text!r}: a layer name is missing before {kind}')
        token = tokens.pop()
        if kind == 'layer':
            return token
        if kind == 'not':
            return ('not', operand())
        inner = joined('or')
        if ahead() != ')':
            raise ValueError(f"mask {text!r}: ')' is missing before {_token_text(tokens)}")
        tokens.pop()
        return inner

    def joined(word):
        part = operand if word == 'and' else lambda: joined('and')
        node = part()
        while ahead() == word:
            tokens.pop()
            node = (word, node, part())
        return node

    node = joined('or')
    if tokens:
        raise ValueError(f"mask {text!r}: expected and / or before {_token_text(tokens)} (a layer name with spaces "
                         'goes in quotes)')
    return node


def _token_text(tokens) -> str:
    return 'the end' if not tokens else repr(tokens[-1][1] or tokens[-1][0])


def mask_layers(node) -> set:
    """Layout layer names of a parse_mask result (None: a film)."""
    if node is None:
        return set()
    if node[0] == 'layer':
        return {node[1]}
    return set().union(*map(mask_layers, node[1:]))


def mask_fills_window(node) -> bool:
    """True for a mask (parse_mask result) that covers the window where its layers draw nothing ('not 3/0', a film)."""
    return _mask_region(node, {})[1]


def unlisted_layers(stack, names) -> list:
    """The layout layer names the stack neither uses in a mask nor ignores."""
    used = set().union(*(mask_layers(parse_mask(entry.mask)) for entry in stack.layers if entry.mask is not None))
    return [name for name in names if name not in used and name not in stack.ignore_layers]


def _mask_region(node, regions) -> tuple:
    """(rings, outside) of a mask over regions {layer: loops}: the region inside the rings, or with outside everything
    but it (a film: everything)."""
    if node is None:
        return [], True
    if node[0] == 'layer':
        return list(regions.get(node[1], ())), False
    if node[0] == 'not':
        rings, outside = _mask_region(node[1], regions)
        return rings, not outside
    flip = node[0] == 'or'   # a or b = not (not a and not b)
    (rings_a, outside_a), (rings_b, outside_b) = (_mask_region(part, regions) for part in node[1:])
    outside_a, outside_b = outside_a != flip, outside_b != flip
    if outside_a and outside_b:
        region = boolean([rings_a, rings_b])
    elif outside_a:
        region = boolean([rings_b], [rings_a])
    elif outside_b:
        region = boolean([rings_a], [rings_b])
    else:
        region = boolean([rings_a, rings_b], mode='all')
    return loops(region), (outside_a and outside_b) != flip


# ---- the model ----
@dataclass
class _Imported:
    """One stack entry on its way into the model: rings [m] in layout coordinates, z interval [m] of the model."""
    entry: StackLayer
    rings: list
    outside: bool
    z0: float = 0.0
    z1: float = 0.0
    region: list = field(default_factory=list)   # the section at the bottom (films: none)

    @property
    def film(self) -> bool:
        return self.entry.mask is None

    def overlaps(self, other) -> bool:
        return self.z0 < other.z1 and other.z0 < self.z1


def process_stack_model(layout, stack, base=None, offset=None, margin=None, unlisted='warn',
                        title='Imported layout') -> tuple:
    """(ModelSpec, records [{layer (the stack entry), mask, material, objects, z0, z1 [m], sidewall_angle [deg]}],
    notes) of an in-memory Layout (plane layers) built with a ProcessStack: a 3D model, no files involved. Without base
    a new model whose window is set by the stack (margin [m], one number or (x, y), overrides the stack's); with base
    (a 3D Cartesian ModelSpec; a copy is changed) the layers are added at their layout coordinates and stack heights
    moved by offset (dx, dy[, dz]) [m], painted over what the model holds. unlisted: layout layers the stack does not
    name are noted ('warn'), passed over ('ignore') or refused ('error'). ValueError for whatever does not fit."""
    stack.check()
    if unlisted not in UNLISTED_CHOICES:
        raise ValueError(f"unlisted must be one of {', '.join(UNLISTED_CHOICES)}, got {unlisted!r}")
    notes = list(layout.notes)
    unit = Decimal(LENGTH_UNITS[stack.length_unit])
    imported = _masked_entries(layout, stack, float(unit), unlisted, notes)
    drawn = [ring for item in imported for ring in item.rings]
    points = np.concatenate(drawn)
    lower, upper = points.min(axis=0), points.max(axis=0)
    if base is None:
        if offset is not None:
            raise ValueError('offset moves a layout added to a model: a new model of a process stack is placed by its '
                             'margin and z_window')
        spec = ModelSpec(title=title)
        shift, z_shift = _new_window(spec, stack, imported, lower, upper, margin, unit)
        size = np.array([spec.domain.size_x, spec.domain.size_y, spec.domain.size_z])
        spec.description = (f"Built from a layout with the process stack '{stack.title or 'untitled'}': stack height "
                            f'z = 0 lies at z = {float(z_shift):g} m of the model.')
    else:
        if margin is not None:
            raise ValueError('margin sizes a new model: leave it out when adding to a model')
        spec = base.copy()
        size = _base_window(spec)
        moves = [0.0, 0.0] if offset is None else [float(value) for value in offset]
        if len(moves) not in (2, 3):
            raise ValueError(f'offset must be (dx, dy) or (dx, dy, dz), got {tuple(offset)!r}')
        shift, z_shift = np.array(moves[:2]), _decimal(moves[2] if len(moves) == 3 else 0.0)
    for item in imported:
        item.z0 = float(_decimal(item.entry.z) * unit + z_shift)
        item.z1 = float((_decimal(item.entry.z) + _decimal(item.entry.thickness)) * unit + z_shift)

    taken = ({item.name for item in spec.geometry} | {item.name for item in spec.selections}
             | set(RESERVED_ENTITY_NAMES))
    built, objects = [], []
    for item in imported:
        tops = (_film(spec, item, size, taken) if item.film
                else _patterned(spec, item, shift, size, float(unit), taken))
        if not tops:
            notes.append(f"stack layer '{item.entry.name}' leaves no material inside the window: not built")
            continue
        built.append(item)
        objects.append(tops)
    if not built:
        raise ValueError('no layer of the process stack leaves material inside the window')
    shaped = [item for item in built if not item.film]
    if shaped:
        heights = min(item.z0 for item in shaped), max(item.z1 for item in shaped)
        # a new model's window cuts the sides on purpose (a negative margin)
        notes += (_cut_notes(shaped, size[2]) if base is None
                  else _outside_domain(spec, lower + shift, upper + shift, heights))
    notes += _priority_notes(built) + [
        f"stack layer '{item.entry.name}': its walls tilt {item.entry.sidewall_angle:g} deg from the vertical (an "
        'angle from the horizontal is 90 minus that)' for item in built if abs(item.entry.sidewall_angle) > _STEEP]
    names = _paint(spec, stack, built, objects, notes)
    if stack.background is not None:
        if base is None:
            material = stack.material_spec(stack.background)
            material.name = _unique('background', {item.name for item in spec.materials})
            material.selection = ['all']
            spec.materials.insert(0, material)
        else:
            notes.append("the stack's background is for new models: this model keeps its own")
    records = [{'layer': item.entry.name, 'mask': item.entry.mask, 'material': name, 'objects': len(tops),
                'z0': item.z0, 'z1': item.z1, 'sidewall_angle': float(item.entry.sidewall_angle)}
               for item, name, tops in zip(built, names, objects)]
    return spec, records, notes


def _decimal(value) -> Decimal:
    """The number as written, so heights that are equal in the file are equal floats in the model."""
    return Decimal(repr(float(value)))


def _masked_entries(layout, stack, unit, unlisted, notes) -> list:
    """_Imported of every entry with shapes in the layout, films included; layers missing on either side noted."""
    regions = {layer.name: layer.loops for layer in layout.layers if layer.triangles is None}
    solids = {layer.name for layer in layout.layers} - set(regions)
    masks = [None if entry.mask is None else parse_mask(entry.mask) for entry in stack.layers]
    used = set().union(*map(mask_layers, masks))
    present = ', '.join(repr(layer.name) for layer in layout.layers) or 'none'
    if used & solids:
        raise ValueError(f"layer '{min(used & solids)}' is a solid (STL): a process stack takes plane layers")
    if not used & set(regions):
        raise ValueError(f"no layer of the process stack is in the layout (stack: "
                         f"{', '.join(map(repr, sorted(used))) or 'only films'}; layout: {present})")
    missing = sorted(used - set(regions))
    if missing:
        notes.append(f"layers of the process stack that the layout does not have, taken as empty: {', '.join(missing)} "
                     f'(layout: {present})')
    extra = unlisted_layers(stack, [layer.name for layer in layout.layers])
    if extra and unlisted != 'ignore':
        text = f"layers of the layout that the process stack does not name: {', '.join(extra)}"
        if unlisted == 'error':
            raise ValueError(text + ' (list them in ignore_layers, or add them to the stack)')
        notes.append(text + ': not imported')
    result = []
    for entry, mask in zip(stack.layers, masks):
        rings, outside = _mask_region(mask, regions)
        if rings and entry.blur:   # of a 'not' mask the opening prints: where its image exceeds 1 - threshold
            drawn = rings
            try:
                rings = printed_region(rings, entry.blur * unit,
                                       1.0 - entry.threshold if outside else entry.threshold)
            except ValueError as exc:
                raise ValueError(f"stack layer '{entry.name}': blur: {error_message(exc)}") from exc
            if not rings:
                notes.append(f"stack layer '{entry.name}': none of its {len(drawn)} mask outlines survives the blur of "
                             f'{entry.blur * unit:g} m')
        if rings or outside:
            result.append(_Imported(entry, rings, outside))
        elif mask_layers(mask) & set(regions):   # else the missing layers are noted already
            notes.append(f"stack layer '{entry.name}': its mask {entry.mask!r} leaves no shape: not built")
    if not any(item.rings for item in result):
        raise ValueError("the masks of the process stack leave no shape of this layout")
    return result


def _new_window(spec, stack, imported, lower, upper, margin, unit) -> tuple:
    """Set the domain of a new model: ((dx, dy) [m], Decimal dz [m]) that move the layout and the stack heights."""
    if margin is None:
        margin = (None if stack.margin is None else np.asarray(stack.margin, dtype=np.float64) * float(unit))
    pad = np.broadcast_to(DEFAULT_MARGIN * float(np.max(upper - lower)) if margin is None
                          else np.asarray(margin, dtype=np.float64), (2,))
    if not np.all(np.isfinite(pad)):
        raise ValueError(f'margin must be finite, got {margin!r}')
    size = upper - lower + 2.0 * pad
    if not np.all(size > 0.0):
        raise ValueError(f'the margin ({pad[0]:g}, {pad[1]:g}) m cuts away the whole layout of '
                         f'{upper[0] - lower[0]:g} x {upper[1] - lower[1]:g} m')
    z_lo, z_hi = height_window(stack, imported, float(pad.max()), unit)
    spec.domain = DomainSpec(size_x=float(size[0]), size_y=float(size[1]), size_z=float(z_hi - z_lo))
    return pad - lower, -z_lo


def height_window(stack, imported, margin, unit) -> tuple:
    """(bottom, top) of a new model in stack heights [Decimal m]: the stack's z_window, else every entry plus the margin
    [m] beyond an end that is no film."""
    if stack.z_window is not None:
        z_lo, z_hi = (_decimal(value) * unit for value in stack.z_window)
    else:
        beyond = _decimal(max(margin, 0.0))
        bottoms = [(_decimal(item.entry.z) * unit, item.film) for item in imported]
        tops = [((_decimal(item.entry.z) + _decimal(item.entry.thickness)) * unit, item.film) for item in imported]
        z_lo, z_hi = min(z for z, _ in bottoms), max(z for z, _ in tops)
        if not any(film for z, film in bottoms if z == z_lo):
            z_lo -= beyond
        if not any(film for z, film in tops if z == z_hi):
            z_hi += beyond
    return z_lo, z_hi


def edge_growth(item, unit):
    """Function of the height t [m] above an entry's bottom: how far its edges lie outside the drawn ones [m], bias +
    (width_at thickness - t) tan(sidewall_angle)."""
    entry, height = item.entry, item.z1 - item.z0
    bias, slope = float(entry.bias) * unit, math.tan(math.radians(entry.sidewall_angle))
    return lambda t: bias + (WIDTH_REFERENCES[entry.width_at] * height - t) * slope


def _base_window(spec) -> np.ndarray:
    """Window sizes (x, y, z) [m] of the model the stack is added to; ValueError unless it is 3D and Cartesian."""
    if spec.dimensions != 3:
        raise ValueError(f'a process stack builds a 3D model: this model is {spec.dimensions}D')
    if spec.domain.coordinates != 'cartesian':
        raise ValueError(f'a process stack needs a Cartesian model, not {spec.domain.coordinates} coordinates')
    values = model_parameters(spec)
    return np.array([*domain_size(spec, values), domain_size_z(spec, values)])


def _film(spec, item, size, taken) -> list:
    """The box of a film over the window, cut at the window's z range; [] when it lies outside."""
    z0, z1 = max(item.z0, 0.0), min(item.z1, float(size[2]))
    if not z1 > z0:
        return []
    name = _unique(item.entry.name, taken)
    spec.geometry.append(GeometrySpec(name, 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': float(size[0]),
                                                          'y1': float(size[1]), 'z0': z0, 'z1': z1}))
    return [name]


def _patterned(spec, item, shift, size, unit, taken) -> list:
    """The prisms of an entry with a mask (top-level object names), item.region set to its section at the bottom
    (edge_growth)."""
    entry = item.entry
    if item.z1 <= 0.0 or item.z0 >= size[2]:
        return []
    height, slope = item.z1 - item.z0, math.tan(math.radians(entry.sidewall_angle))
    bias, growth = float(entry.bias) * unit, edge_growth(item, unit)
    rings = [ring + shift for ring in item.rings]
    if item.outside:   # the window less the shapes; walls at the window's own edge stay beyond it at every height
        reach = 2.0 * max(abs(growth(0.0)), abs(growth(height)))
        frame = box_ring(-reach, -reach, size[0] + reach, size[1] + reach)
        rings = loops(boolean([[frame]], [rings]))
    if not rings:
        return []

    def prisms(region, z0, z1, angle):
        return _region_objects(spec, entry.name, region, {'z0': z0, 'z1': z1}, taken, angle)

    try:
        item.region = offset_region(rings, growth(0.0)) if slope or bias else rings
        if not slope:
            return prisms(item.region, item.z0, item.z1, 0.0) if item.region else []
        if entry.steps is None:
            if not item.region:
                raise ValueError('nothing is left of its shapes at the bottom')
            check_taper(item.region, height * slope, offset_region(rings, growth(height)))
            return prisms(item.region, item.z0, item.z1, entry.sidewall_angle)
        tops, edges = [], np.linspace(item.z0, item.z1, entry.steps + 1).tolist()
        for index in range(entry.steps):
            region = offset_region(rings, growth((index + 0.5) / entry.steps * height))
            tops += prisms(region, edges[index], edges[index + 1], 0.0)
        return tops
    except ValueError as exc:
        advice = (": give the layer 'steps' (e.g. 10) to approximate its walls by a staircase that follows such "
                  'details, or lower the angle' if slope and entry.steps is None else '')
        raise ValueError(f"stack layer '{entry.name}': walls tilted by {entry.sidewall_angle:g} deg over {height:g} m, "
                         f'bias {bias:g} m, do not fit its shapes: {error_message(exc)}{advice}') from exc


def _cut_notes(shaped, size_z) -> list:
    """Notes of the patterned entries that reach out of a new model's z window."""
    names = [item.entry.name for item in shaped if item.z0 < 0.0 or item.z1 > size_z]
    return [f"the z window cuts the patterned stack layers {', '.join(names)}"] if names else []


def _priority_notes(built) -> list:
    """Notes where the paint order hides something: an entry wholly under a later film, shapes of two patterned
    entries of different materials that overlap."""
    notes = []
    for index, item in enumerate(built):
        for later in built[index + 1:]:
            if later.entry.material == item.entry.material or not item.overlaps(later):
                continue
            if later.film:
                if later.z0 <= item.z0 and later.z1 >= item.z1:
                    notes.append(f"stack layer '{item.entry.name}' is painted over completely by the later film "
                                 f"'{later.entry.name}': list a film before what is buried in it")
                    break
            elif not item.film and _regions_overlap(item.region, later.region):
                notes.append(f"stack layers '{item.entry.name}' and '{later.entry.name}' overlap: the later one, "
                             f"'{later.entry.name}', wins there")
    return notes


def _regions_overlap(first, second) -> bool:
    if not first or not second:
        return False
    corners = [np.concatenate(rings) for rings in (first, second)]
    lower = np.maximum(corners[0].min(axis=0), corners[1].min(axis=0))
    upper = np.minimum(corners[0].max(axis=0), corners[1].max(axis=0))
    if not np.all(upper > lower):
        return False
    return bool(tidied_rings(loops(boolean([first, second], mode='all'))))


def _paint(spec, stack, built, objects, notes) -> list:
    """Append the materials of the entries so that painting material by material keeps the entry order: an entry joins
    the last material of its name unless an entry painted in between shares its heights, else it gets one of its own
    ('silica_2'). The material name of each entry."""
    kept = {item.name for item in spec.materials}
    taken, blocks, names = set(kept), [], []   # blocks: (MaterialSpec, stack material, its entries) in paint order
    for item, tops in zip(built, objects):
        for material, key, entries in reversed(blocks):
            if key == item.entry.material:
                material.selection += tops
                entries.append(item)
                break
            if any(item.overlaps(other) for other in entries):
                material = None
                break
        else:
            material = None
        if material is None:
            key = item.entry.material
            material = stack.material_spec(key)
            material.name = _unique(key, taken)
            material.selection = list(tops)
            blocks.append((material, key, [item]))
            spec.materials.append(material)
            if key in kept:
                notes.append(f"the model already has a material '{key}': that of the stack is named "
                             f"'{material.name}' and paints over it")
            elif material.name != key:
                notes.append(f"material '{key}' is painted twice, before and after another layer: the second is named "
                             f"'{material.name}'")
        names.append(material.name)
    return names


# ---- stacks from plain answers ----
def stack_of_layers(rows, definitions=None, margin=None, ignore_layers=(), title='', length_unit='um') -> tuple:
    """(ProcessStack, names of materials without any definition) of one entry per layout layer: rows [(layout layer,
    material, z0, z1 [m], sidewall angle [deg])], lowest paint priority first. A material takes its definition from
    definitions {name: MaterialSpec}, else the library, else an empty one (to be filled in the file)."""
    from ..materials import REGISTRY

    unit = Decimal(LENGTH_UNITS[length_unit])
    layers, materials, undefined, taken = [], {}, [], set(RESERVED_ENTITY_NAMES)
    for layout_layer, material, z0, z1, angle in rows:
        layers.append(StackLayer(
            _unique(layer_material_name(layout_layer), taken), material, z=float(_decimal(z0) / unit),
            thickness=float((_decimal(z1) - _decimal(z0)) / unit), mask=layer_reference(layout_layer),
            sidewall_angle=float(angle)))
        if material in materials or material in undefined:
            continue
        known = (definitions or {}).get(material)
        if known is not None:
            plain = _to_plain(known, f"material '{material}'")
            materials[material] = {key: plain[key] for key in ('library', 'properties', 'dispersion')
                                   if plain[key] not in (None, {}, '')}
        elif material not in REGISTRY:
            materials[material] = {}
            undefined.append(material)
    stack = ProcessStack(length_unit, layers, title=title, materials=materials,
                         margin=None if margin is None else float(_decimal(margin) / unit),
                         ignore_layers=list(ignore_layers))
    stack.check()
    return stack, undefined
